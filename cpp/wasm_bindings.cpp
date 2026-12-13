#include "bucket_index.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <emscripten/emscripten.h>

namespace {

struct WasmBucketIndex {
    std::vector<float> vectors;
    std::vector<float> hyperplanes;
    std::unique_ptr<lsh::BucketIndex> index;
    std::size_t count = 0;
    std::size_t dimensions = 0;
    std::size_t tables = 0;
    std::size_t bits = 0;
};

float dot(const float* a, const float* b, std::size_t dimensions) {
    float sums[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= dimensions; i += 8) {
        for (std::size_t j = 0; j < 8; ++j) sums[j] += a[i + j] * b[i + j];
    }
    for (; i < dimensions; ++i) sums[0] += a[i] * b[i];
    return ((sums[0] + sums[1]) + (sums[2] + sums[3])) +
           ((sums[4] + sums[5]) + (sums[6] + sums[7]));
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE void* bucket_create(
    const float* vectors, std::uint32_t count, std::uint32_t dimensions,
    const float* hyperplanes, std::uint32_t tables, std::uint32_t bits) {
    if (vectors == nullptr || hyperplanes == nullptr || count == 0 ||
        dimensions == 0 || tables == 0 || bits == 0 || bits > 24) {
        return nullptr;
    }
    try {
        auto handle = std::make_unique<WasmBucketIndex>();
        handle->count = count;
        handle->dimensions = dimensions;
        handle->tables = tables;
        handle->bits = bits;
        handle->vectors.assign(vectors, vectors + std::size_t{count} * dimensions);
        handle->hyperplanes.assign(
            hyperplanes, hyperplanes + std::size_t{tables} * bits * dimensions);

        std::vector<std::uint32_t> codes(std::size_t{tables} * count);
        for (std::size_t table = 0; table < tables; ++table) {
            for (std::size_t row = 0; row < count; ++row) {
                const float* vector = handle->vectors.data() + row * dimensions;
                std::uint32_t code = 0;
                for (std::size_t bit = 0; bit < bits; ++bit) {
                    const float* plane = handle->hyperplanes.data() +
                        (table * bits + bit) * dimensions;
                    if (dot(vector, plane, dimensions) >= 0) {
                        code |= std::uint32_t{1} << bit;
                    }
                }
                codes[table * count + row] = code;
            }
        }
        handle->index = std::make_unique<lsh::BucketIndex>(
            handle->vectors.data(), count, dimensions, codes.data(), tables, bits);
        return handle.release();
    } catch (...) {
        return nullptr;
    }
}

EMSCRIPTEN_KEEPALIVE void bucket_destroy(void* opaque) {
    delete static_cast<WasmBucketIndex*>(opaque);
}

EMSCRIPTEN_KEEPALIVE std::int32_t bucket_search(
    void* opaque, const float* query, std::uint32_t k,
    std::uint32_t extra_probes, std::uint32_t max_candidates,
    std::uint32_t* out_rows, float* out_scores,
    std::uint32_t* out_candidates, std::uint32_t* out_fallback) {
    if (opaque == nullptr || query == nullptr || out_rows == nullptr ||
        out_scores == nullptr || out_candidates == nullptr ||
        out_fallback == nullptr || k == 0) {
        return -1;
    }
    auto& handle = *static_cast<WasmBucketIndex*>(opaque);
    try {
        std::vector<float> projections(handle.tables * handle.bits);
        for (std::size_t table = 0; table < handle.tables; ++table) {
            for (std::size_t bit = 0; bit < handle.bits; ++bit) {
                const float* plane = handle.hyperplanes.data() +
                    (table * handle.bits + bit) * handle.dimensions;
                projections[table * handle.bits + bit] =
                    dot(query, plane, handle.dimensions);
            }
        }
        const auto result = handle.index->search(
            query, projections.data(), k, extra_probes, max_candidates);
        *out_candidates = static_cast<std::uint32_t>(result.candidates);
        *out_fallback = result.fallback ? 1u : 0u;
        for (std::size_t i = 0; i < result.indices.size(); ++i) {
            out_rows[i] = static_cast<std::uint32_t>(result.indices[i]);
            out_scores[i] = result.scores[i];
        }
        return static_cast<std::int32_t>(result.indices.size());
    } catch (...) {
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE std::int32_t bucket_exact_search(
    void* opaque, const float* query, std::uint32_t k,
    std::uint32_t* out_rows, float* out_scores) {
    if (opaque == nullptr || query == nullptr || out_rows == nullptr ||
        out_scores == nullptr || k == 0) {
        return -1;
    }
    auto& handle = *static_cast<WasmBucketIndex*>(opaque);
    struct Hit { float score; std::uint32_t row; };
    const auto better = [](const Hit& a, const Hit& b) {
        return a.score > b.score || (a.score == b.score && a.row < b.row);
    };
    try {
        std::vector<Hit> hits;
        hits.reserve(handle.count);
        for (std::size_t row = 0; row < handle.count; ++row) {
            hits.push_back({dot(query, handle.vectors.data() + row * handle.dimensions,
                                handle.dimensions), static_cast<std::uint32_t>(row)});
        }
        const std::size_t result_count = std::min<std::size_t>(k, handle.count);
        std::partial_sort(hits.begin(), hits.begin() + result_count, hits.end(), better);
        for (std::size_t i = 0; i < result_count; ++i) {
            out_rows[i] = hits[i].row;
            out_scores[i] = hits[i].score;
        }
        return static_cast<std::int32_t>(result_count);
    } catch (...) {
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE std::uint32_t bucket_vector_bytes(void* opaque) {
    const auto* handle = static_cast<WasmBucketIndex*>(opaque);
    return handle ? static_cast<std::uint32_t>(handle->vectors.size() * sizeof(float)) : 0;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t bucket_hyperplane_bytes(void* opaque) {
    const auto* handle = static_cast<WasmBucketIndex*>(opaque);
    return handle ? static_cast<std::uint32_t>(handle->hyperplanes.size() * sizeof(float)) : 0;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t bucket_table_bytes(void* opaque) {
    const auto* handle = static_cast<WasmBucketIndex*>(opaque);
    return handle ? static_cast<std::uint32_t>(handle->index->table_bytes()) : 0;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t bucket_quantized_bytes(void* opaque) {
    const auto* handle = static_cast<WasmBucketIndex*>(opaque);
    return handle ? static_cast<std::uint32_t>(handle->index->quantized_bytes()) : 0;
}

}  // extern "C"
