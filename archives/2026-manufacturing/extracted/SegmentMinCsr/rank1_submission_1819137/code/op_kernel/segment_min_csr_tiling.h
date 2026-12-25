// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct SegmentMinCsrTilingData {
    uint64_t edges;
    uint64_t rows;
    uint64_t cols;
    uint32_t summaryRows;
};
