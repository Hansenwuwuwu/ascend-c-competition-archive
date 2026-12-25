#pragma once

#include "kernel_tiling/kernel_tiling.h"

struct GatherCooTilingData {
    uint32_t rows;        // M
    uint32_t length;      // E
    uint32_t width;       // coalesced elements per row (or original K for BYPASS / SRC_TILED)
    uint32_t writeGroup;  // partition group (or L2 flags bit0=bypassOut, bit1=bypassSrc on AIC128)
    uint32_t aicTiles;    // AIC128: tiles per AIC; BYPASS: L2 flags (bit0=bypassOut, bit1=bypassSrc)
    uint32_t aicBase;     // AIC128: start row of AIC region; BYPASS/SRC_TILED: element bytes (1/2/4)
    uint32_t aicRowsTile; // AIC128: rows per AIC tile (128 / 256 / 512)
    uint32_t aicNumCores; // AIC128: number of AICs (16 or 20)
};
