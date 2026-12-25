// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct GridClusterTilingData {
    uint32_t totalN;
    uint32_t mainPts;   // 64-aligned pts/core for N>=64; dimD (2 or 3) for N<64
};
