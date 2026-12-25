#pragma once

#include <cstdint>

enum ComplexDivRoute : uint8_t {
    CD_ROUTE_LINEAR = 0,
    CD_ROUTE_ROW_BCAST = 1,
    CD_ROUTE_COL_BCAST = 2
};

enum ComplexDivFlags : uint8_t {
    CD_FLAG_NONE        = 0U,
    CD_FLAG_SPLIT_COL   = 1U << 0,
    CD_FLAG_L2_BYPASS_R = 1U << 1,
    CD_FLAG_L2_BYPASS_W = 1U << 2
};

enum ComplexDivMaskBits : uint8_t {
    CD_MASK_AROW = 1U << 0,
    CD_MASK_BROW = 1U << 1,
    CD_MASK_ACOL = 1U << 2,
    CD_MASK_BCOL = 1U << 3,
    CD_MASK_ASC  = 1U << 4,
    CD_MASK_BSC  = 1U << 5
};

// Compact 32-byte tiling payload (read in 4 x uint64_t loads; host-precomputed baseG/remG -> ZERO 64-bit div on device!)
// Shape-class fast paths use only the first 8 bytes (SetDataSize(8U)).
struct ComplexDivTilingData {
    uint64_t elements;   // +0  (also carries packed 8B metadata on shape-class fast paths)
    uint32_t rows;       // +8
    uint32_t cols;       // +12
    uint32_t wgUnit;     // +16
    uint32_t baseG;      // +20 (totalGroups / cores -> ZERO device division!)
    uint8_t remG;        // +24 (totalGroups % cores, 0..39)
    uint8_t route;       // +25
    uint8_t flags;       // +26
    uint8_t mask;        // +27 (CD_MASK_* bits)
    uint32_t reserved;   // +28
};
static_assert(sizeof(ComplexDivTilingData) == 32U, "ComplexDivTilingData must be 32 bytes");
