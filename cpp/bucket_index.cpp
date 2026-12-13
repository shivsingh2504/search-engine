#include "bucket_index.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>

#if defined(_MSC_VER)
#include <xmmintrin.h>
#endif

namespace lsh {
namespace {

void prefetch(const void* address) {
#if defined(_MSC_VER)
    _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#else
    __builtin_prefetch(address);
#endif
}

// How many rows ahead of the one being scored to request from memory.
constexpr std::size_t kPrefetchDistance = 16;

// Rows kept from the int8 pass for exact float rescoring.
constexpr std::size_t kRescore = 64;

float dot(const float* a, const float* b, std::size_t n) {
    // Independent accumulators let the compiler overlap the multiply-adds.
    float s[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (std::size_t j = 0; j < 8; ++j) {
            s[j] += a[i + j] * b[i + j];
        }
    }
    for (; i < n; ++i) {
        s[0] += a[i] * b[i];
    }
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

std::int32_t dot_int8(const std::int8_t* a, const std::int8_t* b, std::size_t n) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += std::int32_t{a[i]} * std::int32_t{b[i]};
    }
    return sum;
}

// Symmetric int8 quantization of one row; returns the scale (value per step).
float quantize(const float* row, std::size_t dim, std::int8_t* out) {
    float largest = 0;
    for (std::size_t i = 0; i < dim; ++i) {
        largest = std::max(largest, std::fabs(row[i]));
    }
    const float scale = largest > 0 ? largest / 127.0f : 1.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        out[i] = static_cast<std::int8_t>(std::lround(row[i] / scale));
    }
    return scale;
}

// Keeps the k best (highest score, then lowest row); the heap top is the worst.
class TopK {
public:
    explicit TopK(std::size_t k) : k_(k) { heap_.reserve(k); }

    void offer(float score, std::uint32_t row) {
        const Entry entry{score, row};
        if (heap_.size() < k_) {
            heap_.push_back(entry);
            std::push_heap(heap_.begin(), heap_.end(), better);
        } else if (better(entry, heap_.front())) {
            std::pop_heap(heap_.begin(), heap_.end(), better);
            heap_.back() = entry;
            std::push_heap(heap_.begin(), heap_.end(), better);
        }
    }

    std::vector<std::uint32_t> rows() const {
        std::vector<std::uint32_t> rows;
        rows.reserve(heap_.size());
        for (const Entry& entry : heap_) {
            rows.push_back(entry.second);
        }
        return rows;
    }

    void write(BucketSearchResult& result) {
        std::sort(heap_.begin(), heap_.end(), better);
        result.indices.resize(heap_.size());
        result.scores.resize(heap_.size());
        for (std::size_t i = 0; i < heap_.size(); ++i) {
            result.indices[i] = heap_[i].second;
            result.scores[i] = heap_[i].first;
        }
    }

private:
    using Entry = std::pair<float, std::uint32_t>;

    static bool better(const Entry& a, const Entry& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    }

    std::size_t k_;
    std::vector<Entry> heap_;
};

// A set of bit flips for one table, as positions in that table's bits sorted
// by flip cost (Lv et al., "Multi-Probe LSH", 2007).
struct Probe {
    float cost;
    std::uint32_t table;
    std::uint32_t positions;  // bit i set: flip the i-th cheapest bit
    std::uint32_t last;       // highest set position
};

struct CheaperLast {
    bool operator()(const Probe& a, const Probe& b) const {
        return a.cost > b.cost;
    }
};

}  // namespace

BucketIndex::BucketIndex(
    const float* vectors, std::size_t count, std::size_t dim,
    const std::uint32_t* codes, std::size_t tables, std::size_t bits)
    : vectors_(vectors), count_(count), dim_(dim), tables_(tables), bits_(bits) {
    if (vectors == nullptr || codes == nullptr) {
        throw std::invalid_argument("Vectors and codes cannot be null.");
    }
    if (count == 0 || dim == 0) {
        throw std::invalid_argument("The index needs at least one vector of dimension >= 1.");
    }
    if (count >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("The bucket index supports fewer than 2^32 rows.");
    }
    if (tables == 0 || bits == 0 || bits > 24) {
        throw std::invalid_argument("tables must be >= 1 and bits between 1 and 24.");
    }

    buckets_ = std::size_t{1} << bits;
    offsets_.assign(tables * (buckets_ + 1), 0);
    rows_.resize(tables * count);
    seen_.assign((count + 63) / 64, 0);

    quantized_.resize(count * dim);
    scales_.resize(count);
    for (std::size_t row = 0; row < count; ++row) {
        scales_[row] = quantize(vectors + row * dim, dim, quantized_.data() + row * dim);
    }

    // Counting sort per table: bucket sizes, prefix sums, then rows in order.
    for (std::size_t t = 0; t < tables; ++t) {
        const std::uint32_t* table_codes = codes + t * count;
        std::uint32_t* offsets = offsets_.data() + t * (buckets_ + 1);
        for (std::size_t row = 0; row < count; ++row) {
            if (table_codes[row] >= buckets_) {
                throw std::invalid_argument("A code is not below 2^bits.");
            }
            ++offsets[table_codes[row] + 1];
        }
        std::partial_sum(offsets, offsets + buckets_ + 1, offsets);
        std::vector<std::uint32_t> next(offsets, offsets + buckets_);
        std::uint32_t* rows = rows_.data() + t * count;
        for (std::size_t row = 0; row < count; ++row) {
            rows[next[table_codes[row]]++] = static_cast<std::uint32_t>(row);
        }
    }
}

std::size_t BucketIndex::table_bytes() const noexcept {
    return (offsets_.size() + rows_.size()) * sizeof(std::uint32_t) +
           seen_.size() * sizeof(std::uint64_t);
}

std::size_t BucketIndex::quantized_bytes() const noexcept {
    return quantized_.size() * sizeof(std::int8_t) + scales_.size() * sizeof(float);
}

BucketSearchResult BucketIndex::search(
    const float* query, const float* projections, std::size_t k,
    std::size_t extra_probes, std::size_t max_candidates) const {
    if (query == nullptr || projections == nullptr) {
        throw std::invalid_argument("Query and projections cannot be null.");
    }
    if (k == 0) {
        throw std::invalid_argument("k must be at least 1.");
    }
    k = std::min(k, count_);
    if (max_candidates == 0) {
        max_candidates = std::numeric_limits<std::size_t>::max();
    }

    std::lock_guard<std::mutex> lock(mutex_);

    // Phase 1 marks the unique rows of the probed buckets in a bitset small
    // enough to stay in cache; phase 2 walks the bitset, so rows are scored
    // in ascending memory order.
    std::size_t found = 0;
    auto collect_bucket = [&](std::size_t table, std::uint32_t code) {
        const std::uint32_t* offsets = offsets_.data() + table * (buckets_ + 1);
        const std::uint32_t* rows = rows_.data() + table * count_;
        for (std::uint32_t i = offsets[code]; i < offsets[code + 1]; ++i) {
            const std::uint32_t row = rows[i];
            const std::uint64_t bit = std::uint64_t{1} << (row & 63);
            std::uint64_t& word = seen_[row >> 6];
            if (!(word & bit)) {
                word |= bit;
                ++found;
            }
        }
    };

    // The query's own code per table, and its bits ordered by flip cost
    // |projection|: the closer the query is to a hyperplane, the more likely
    // its neighbors fall on the other side.
    std::vector<std::uint32_t> codes(tables_, 0);
    std::vector<std::uint8_t> order(tables_ * bits_);
    std::vector<float> costs(tables_ * bits_);
    for (std::size_t t = 0; t < tables_; ++t) {
        const float* p = projections + t * bits_;
        std::uint8_t* table_order = order.data() + t * bits_;
        for (std::size_t b = 0; b < bits_; ++b) {
            if (p[b] >= 0) {
                codes[t] |= std::uint32_t{1} << b;
            }
            table_order[b] = static_cast<std::uint8_t>(b);
        }
        std::sort(table_order, table_order + bits_, [p](std::uint8_t a, std::uint8_t b) {
            return std::fabs(p[a]) < std::fabs(p[b]);
        });
        for (std::size_t i = 0; i < bits_; ++i) {
            costs[t * bits_ + i] = std::fabs(p[table_order[i]]);
        }
    }

    for (std::size_t t = 0; t < tables_; ++t) {
        collect_bucket(t, codes[t]);
    }

    // Probe nearby buckets across all tables, cheapest flip set first. Each
    // popped set yields two successors ("shift" and "expand"), so every set
    // is generated exactly once and in increasing cost.
    std::priority_queue<Probe, std::vector<Probe>, CheaperLast> probes;
    for (std::size_t t = 0; t < tables_; ++t) {
        probes.push({costs[t * bits_], static_cast<std::uint32_t>(t), 1u, 0u});
    }
    for (std::size_t i = 0;
         i < extra_probes && !probes.empty() && found < max_candidates;
         ++i) {
        const Probe probe = probes.top();
        probes.pop();
        const float* table_costs = costs.data() + std::size_t{probe.table} * bits_;
        const std::uint32_t next = probe.last + 1;
        if (next < bits_) {
            const std::uint32_t next_bit = std::uint32_t{1} << next;
            probes.push({probe.cost + table_costs[next], probe.table,
                         probe.positions | next_bit, next});
            probes.push({probe.cost - table_costs[probe.last] + table_costs[next],
                         probe.table,
                         (probe.positions & ~(std::uint32_t{1} << probe.last)) | next_bit,
                         next});
        }

        const std::uint8_t* table_order = order.data() + std::size_t{probe.table} * bits_;
        std::uint32_t flips = 0;
        for (std::uint32_t positions = probe.positions; positions != 0;
             positions &= positions - 1) {
            flips |= std::uint32_t{1} << table_order[std::countr_zero(positions)];
        }
        collect_bucket(probe.table, codes[probe.table] ^ flips);
    }

    TopK top(k);
    BucketSearchResult result;
    if (found < k) {
        // Fallback: too few rows to fill k, so scan exactly.
        result.fallback = true;
        result.candidates = count_;
        std::fill(seen_.begin(), seen_.end(), 0);
        for (std::size_t row = 0; row < count_; ++row) {
            top.offer(dot(query, vectors_ + row * dim_, dim_),
                      static_cast<std::uint32_t>(row));
        }
        top.write(result);
        return result;
    }

    std::vector<std::uint32_t>& candidates = candidates_;
    candidates.clear();
    for (std::size_t w = 0; w < seen_.size(); ++w) {
        for (std::uint64_t word = seen_[w]; word != 0; word &= word - 1) {
            candidates.push_back(
                static_cast<std::uint32_t>(w * 64 + std::countr_zero(word)));
        }
        seen_[w] = 0;
    }
    result.candidates = candidates.size();

    // Score every candidate with the int8 rows, requesting rows a few
    // iterations early so several memory reads overlap; then rescore the best
    // few with the float rows so the returned order and scores are exact.
    std::vector<std::int8_t> query8(dim_);
    quantize(query, dim_, query8.data());
    TopK approximate(std::max(k, kRescore));
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (i + kPrefetchDistance < candidates.size()) {
            const std::int8_t* ahead =
                quantized_.data() + std::size_t{candidates[i + kPrefetchDistance]} * dim_;
            // A row may straddle one more cache line than dim_ / 64.
            for (std::size_t offset = 0; offset < dim_; offset += 64) {
                prefetch(ahead + offset);
            }
            prefetch(ahead + dim_ - 1);
        }
        const std::uint32_t row = candidates[i];
        approximate.offer(
            scales_[row] * static_cast<float>(dot_int8(
                query8.data(), quantized_.data() + std::size_t{row} * dim_, dim_)),
            row);
    }
    for (const std::uint32_t row : approximate.rows()) {
        top.offer(dot(query, vectors_ + std::size_t{row} * dim_, dim_), row);
    }

    top.write(result);
    return result;
}

}  // namespace lsh
