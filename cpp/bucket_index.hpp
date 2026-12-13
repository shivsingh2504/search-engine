#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace lsh {

struct BucketSearchResult {
    std::vector<std::int64_t> indices;
    std::vector<float> scores;
    std::size_t candidates = 0;  // unique rows scored
    bool fallback = false;       // true when an exact scan replaced the probes
};

// Multi-table random-hyperplane LSH. Each table maps a `bits`-wide code to
// the rows with that code. A search scores the rows in the query's bucket of
// every table, then in nearby buckets in order of how close the query lies to
// the hyperplanes that separate them, so it reads only a fraction of the rows.
// Those rows are scored with an int8 copy of the vectors, and the best are
// rescored with the float vectors.
class BucketIndex {
public:
    // vectors: count x dim, row-major, unit length; not copied, so they must
    // outlive the index. codes: tables x count, each below 2^bits.
    BucketIndex(const float* vectors, std::size_t count, std::size_t dim,
                const std::uint32_t* codes, std::size_t tables,
                std::size_t bits);

    // projections: tables x bits dot products of the query with the
    // hyperplanes; their signs are the query's codes. extra_probes nearby
    // buckets are probed after the query's own bucket in each table, stopping
    // early once max_candidates rows were scored (0 means no limit).
    BucketSearchResult search(const float* query, const float* projections,
                              std::size_t k, std::size_t extra_probes,
                              std::size_t max_candidates) const;

    std::size_t size() const noexcept { return count_; }
    std::size_t tables() const noexcept { return tables_; }
    std::size_t bits() const noexcept { return bits_; }

    // Bucket offsets, row lists, and the per-row visited marks.
    std::size_t table_bytes() const noexcept;

    // The int8 copy of the vectors and its per-row scales.
    std::size_t quantized_bytes() const noexcept;

private:
    const float* vectors_;
    std::size_t count_;
    std::size_t dim_;
    std::size_t tables_;
    std::size_t bits_;
    std::size_t buckets_;
    std::vector<std::uint32_t> offsets_;  // tables x (buckets + 1)
    std::vector<std::uint32_t> rows_;     // tables x count, grouped by bucket
    std::vector<std::int8_t> quantized_;  // count x dim, scored first
    std::vector<float> scales_;           // per-row int8 scale

    // Search marks the rows it finds in this bitset and lists them in
    // candidates_; the mutex makes concurrent searches safe.
    mutable std::vector<std::uint64_t> seen_;
    mutable std::vector<std::uint32_t> candidates_;
    mutable std::mutex mutex_;
};

}  // namespace lsh
