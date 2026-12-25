// Tiling结构体定义的头文件 - v9.0 (32B alignas(8) compact, 4x uint64_t zero-overhead read)
#pragma once

#include <cstdint>

struct alignas(8) RadiusTilingData {
    uint32_t N;              // x point count
    uint32_t M;              // y point count
    uint32_t numBatches;     // min(Rx, Ry) - 1
    uint32_t maxNeighbors;   // K = max_num_neighbors
    float    r;              // search radius r (clamped >= 0)
    float    r2;             // r * r
    uint32_t flags;          // bit0: ignore_same, bit1: rZero, bit2: ownLines, [8..15]: D, [16..19]: gx, [20..23]: gy, [24..27]: gz
    uint32_t totalOutElems;  // E = M * K
};
