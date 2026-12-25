#pragma once

#include <cstddef>
#include <cstdint>

struct SegmentMinCsrTilingData {
    uint32_t edges;
    uint32_t width;
    uint32_t rows;
    uint32_t rowsPerGroup;
    uint32_t rowBlocks;
    uint32_t colBlocks;
    uint32_t queryBatch;
    uint32_t sourceGroup;
    uint32_t queryOwner;
    uint32_t tableGroup;
    uint64_t l2BypassOffset;
    uint32_t bucketId;
    uint32_t userWsBytes;
};

static_assert(offsetof(SegmentMinCsrTilingData, tableGroup) == 36);
static_assert(offsetof(SegmentMinCsrTilingData, l2BypassOffset) == 40);
static_assert(offsetof(SegmentMinCsrTilingData, bucketId) == 48);
static_assert(offsetof(SegmentMinCsrTilingData, userWsBytes) == 52);
static_assert(sizeof(SegmentMinCsrTilingData) == 56);

namespace segment_min_fallback {
constexpr uint32_t kLeaf = 128;
constexpr uint32_t kCheckpointMaxEdges = 500000;
constexpr uint32_t kCheckpointUbLeaves = 512;
constexpr uint32_t kCheckpointAlignment = 4096;
constexpr uint32_t kMaxRmqEdges = 262144;
constexpr uint32_t kMaxRmqBytes = 16U * 1024 * 1024;
constexpr uint32_t kHubListBytes = 4096;
constexpr uint32_t kHubRecordBytes = 16;
constexpr uint32_t kControlBytes = 32;
} // namespace segment_min_fallback
