// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct CylinderQueryTilingData {
    int32_t B;
    int32_t N;
    int32_t M;
    int32_t nsample;
    float radius;
    float radius2;
    float hmin;
    float hmax;
    int32_t totalQueries;
    int32_t usedCores;
    int32_t coresPerBatch;
};
