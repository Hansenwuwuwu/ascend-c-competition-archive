// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

constexpr uint32_t CDIV_FLAG_STREAM_A         = 1U;  // Disable L2 read cache on streaming dividend (>=16MB)
constexpr uint32_t CDIV_FLAG_STREAM_B         = 2U;  // Disable L2 read cache on streaming divisor  (>=16MB)
constexpr uint32_t CDIV_FLAG_PARTIAL_BYPASS_O = 4U;  // On >=100MB output, bypass L2 write on first 30% cores so hot 88MB stays in 96MB L2!

struct ComplexDivTilingData {
    uint64_t totalElems;        // Total output elements
    uint64_t baseUnitsPerCore;  // 1D: 32B-blocks/core; 2D: rows (or grid work-items)/core
    uint32_t remUnits;          // Cores < remUnits receive +1 unit
    uint32_t outN;              // Normalized 2D rows
    uint32_t outM;              // Normalized 2D cols
    uint32_t pathMode;          // 0..8 (+20 when 2D grid-split across (row, colChunk))
    uint32_t blockDim;          // Active cores
    uint32_t rowsPerTile;       // Multi-row batch count (0 = large-M col streaming)
    uint32_t rowPitchElems;     // UB 32B/64B-padded row pitch in elements
    uint32_t nTiles0;           // Precomputed tile count for cores with baseUnitsPerCore
    uint32_t nTiles1;           // Precomputed tile count for cores with baseUnitsPerCore + 1
    uint32_t colChunkShift;     // Grid-split: log2(colChunksPerRow)
    uint32_t colChunkElems;     // Grid-split: elements per col chunk (32B-aligned)
    uint32_t flags;             // Asymmetric L2 flags (NEVER disable L2 write on gmO!)
};
