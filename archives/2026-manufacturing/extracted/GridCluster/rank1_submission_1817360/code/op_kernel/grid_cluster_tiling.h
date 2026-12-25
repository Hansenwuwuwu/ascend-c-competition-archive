#pragma once

#include <cstdint>

struct GridClusterTilingData {
    int64_t N;
    int64_t perBlocks;
    int32_t remBlocks;
    int32_t D;
    int32_t usedCores;
    int32_t alignPts;
};

struct alignas(64) GridClusterCoreSlot {
    int64_t nStart;
    int64_t nCount;
    int64_t N;
    int32_t D;
    int32_t usedCores;
    int64_t pad[4];
};
static_assert(sizeof(GridClusterCoreSlot) == 64u, "64B slot");

struct GridClusterTilingBuf {
    GridClusterCoreSlot slots[40];
};
