#pragma once

#include <cstdint>

namespace segment_min_csr_tiling {
constexpr uint32_t kBlockBytes = 32;
constexpr uint32_t kCompareCols = 64;
constexpr uint32_t kSegmentsPerBatch = 128;
constexpr uint32_t kPointerBufferBytes = kSegmentsPerBatch * sizeof(int64_t) + kBlockBytes;
}  // namespace segment_min_csr_tiling

struct SegmentMinCsrTilingData {
    uint32_t segments;
    uint32_t srcRows;
    uint32_t cols;
    uint32_t alignedCols;
    uint32_t segmentsPerCore;
    uint32_t tileRows;
};

static_assert(sizeof(SegmentMinCsrTilingData) <= 24, "Tiling data exceeds 24 bytes");
