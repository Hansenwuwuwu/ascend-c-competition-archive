#pragma once
#include <cstdint>
struct SpmmSumTilingData {
    uint32_t rows, features, featureTiles, delayTicks;
    uint32_t columns, edges, mode, tileWidth;
};

struct SmallScalarPlan {
    SpmmSumTilingData dimensions;
    uint32_t offsets[128];
};
static_assert(sizeof(SpmmSumTilingData)==32,"aligned index table");
