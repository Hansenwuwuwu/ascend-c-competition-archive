#pragma once
#include <cstdint>
struct BallQueryTilingData {
    uint64_t totalQueries;
    uint64_t numPoints;
    uint64_t numQueries;
    uint64_t nsample;
    uint32_t cachePoints;
    uint32_t queryGroupSize;
    float radiusSquared;
    uint32_t reserved;
};
static_assert(sizeof(BallQueryTilingData)==48,"tiling ABI");
