#pragma once

#include <cstdint>

struct FourierTransform2DTilingData {
    uint32_t B;
    uint32_t N;
    uint32_t M;
    uint32_t numCores;
    uint16_t tileR1;
    uint16_t tileR2;
    uint16_t inverse;
    uint16_t subMode;
};
static_assert(sizeof(FourierTransform2DTilingData) == 24);

constexpr uint16_t kPacked512SubMode = 16U;
constexpr uint16_t kNarrowFastSubMode = 17U;
