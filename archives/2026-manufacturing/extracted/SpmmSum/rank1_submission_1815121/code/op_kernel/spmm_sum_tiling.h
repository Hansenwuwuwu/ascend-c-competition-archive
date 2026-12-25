// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct SpmmSumTilingData {
    uint32_t rows;
    uint32_t features;
    uint32_t edges;
    uint32_t columns;
    uint32_t rowsPerBlock;
    uint32_t featureTile;
    uint32_t sharedEdges;
    uint32_t producerEdges;
    uint32_t scratchRows;
    uint32_t regularRowsPerBlock;
    uint32_t savedRowsPerBlock;
    uint32_t rowGroups;
    uint32_t columnParallelEdgeTile;
};
