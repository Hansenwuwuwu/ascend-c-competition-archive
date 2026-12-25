#pragma once
#include <cstdint>

// Compact 16-byte tiling descriptor (ZERO 1280B per-core buffer!):
//   - N==1 scalar: SetDataSize(0U)
//   - Fixed-chunk specialized classes: SetDataSize(8U) -> ONLY last core (b == nBlk - 1) reads points (N)!
//     All full cores (0 .. nBlk - 2) do ZERO tiling reads (Cycle-0 pos/sz/st/en DMA)!
//   - General paths (MICRO_* / GEN_*): SetDataSize(16U)
struct GridClusterTilingData {
    uint32_t points;    // +0:  total N
    uint32_t packed;    // +4:  reserved / 8B alignment
    uint32_t dims;      // +8:  D (2 or 3)
    uint32_t blkAlign;  // +12: lo16 = blockDim (1..40), hi16 = alignGroup (1 or 64)
};
static_assert(sizeof(GridClusterTilingData) == 16U, "GridClusterTilingData must be 16 bytes");
