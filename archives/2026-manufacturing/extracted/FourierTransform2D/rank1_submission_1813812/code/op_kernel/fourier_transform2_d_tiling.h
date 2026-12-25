// Tiling结构体定义的头文件 (16B compact)
#pragma once
#include <cstdint>

struct FourierTransform2DTilingData {
    uint32_t B;
    uint16_t N;
    uint16_t M;
    uint16_t inverse;      // 0 = forward, 1 = inverse
    uint16_t numAiv;       // Total AIV count
    float invNM;           // 1.0f / (N * M)
};
