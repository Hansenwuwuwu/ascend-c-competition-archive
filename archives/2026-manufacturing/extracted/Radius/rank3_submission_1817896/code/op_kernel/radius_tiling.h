#pragma once

#include <cstdint>

struct RadiusTilingData {
    uint32_t N;
    uint32_t M;
    uint32_t D;
    uint32_t B;
    uint32_t maxNb;
    uint32_t ignoreSame;
    uint32_t numCores;
    uint32_t pad0;      // bits[15:0]=qUnit, bits[19:16]=subMode, bit[20]=histDisjoint, bit[21]=pack32
    float r;
    float r2;
};
