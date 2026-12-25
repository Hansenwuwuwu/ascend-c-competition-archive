#pragma once

#include <cstdint>

constexpr uint32_t COMPLEX_ABS_MEDIUM_LENGTH = 262144U;
constexpr uint32_t COMPLEX_ABS_STATIC_LENGTH = 524288U;
constexpr uint64_t COMPLEX_ABS_MAX_LENGTH = 1ULL << 32;

struct ComplexAbsTilingData {
    uint32_t length;
};

constexpr uint32_t COMPLEX_ABS_PATH_SCALAR = 0;
constexpr uint32_t COMPLEX_ABS_PATH_91 = 1;
constexpr uint32_t COMPLEX_ABS_PATH_4096 = 2;
constexpr uint32_t COMPLEX_ABS_PATH_5141 = 3;
constexpr uint32_t COMPLEX_ABS_PATH_64005 = 4;
constexpr uint32_t COMPLEX_ABS_PATH_MEDIUM = 5;
constexpr uint32_t COMPLEX_ABS_PATH_LARGE = 6;
constexpr uint32_t COMPLEX_ABS_PATH_GEN_MIX = 7;
