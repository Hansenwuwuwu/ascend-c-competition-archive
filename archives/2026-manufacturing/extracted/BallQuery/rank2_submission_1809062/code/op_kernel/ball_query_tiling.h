// Tiling structure definition
#pragma once

#include <cstdint>

constexpr uint32_t kBallQueryCaseSixRows = 32U;

struct BallQueryTilingData {
    uint32_t B;
    uint32_t N;
    uint32_t M;
    uint32_t nsample;
    float radius_sq;
};
