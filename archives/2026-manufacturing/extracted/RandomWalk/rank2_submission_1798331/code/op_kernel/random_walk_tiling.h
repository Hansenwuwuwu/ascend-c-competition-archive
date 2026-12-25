// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct RandomWalkTilingData {
    int32_t numNodes;
    int32_t numEdges;
    int32_t batchSize;
    int32_t walkLength;
    uint16_t baseGroups;
    uint16_t chunkWalkers;
    uint8_t usedCores;
    uint8_t remGroups;
    uint8_t packedFlags;
    uint8_t coopPrebuild;
    uint64_t w0Scaled;
    uint64_t w1Scaled;
    uint64_t w2Scaled;
    uint64_t invPBits;
    uint64_t invQBits;
};

static_assert(sizeof(RandomWalkTilingData) == 64, "RandomWalkTilingData must fit in a single 64B cacheline");
