// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct GatherCooTilingData {
    uint32_t rowBytes;
    uint32_t rows;
    uint32_t rowsPerCore;
    uint32_t tileRows;
    uint32_t tableBytes;
};
