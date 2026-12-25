#pragma once

#include <cstdint>

namespace ComplexExpMath {

constexpr uint64_t kFraction64 = (uint64_t{1} << 52) - 1;
constexpr uint64_t kSign64 = uint64_t{1} << 63;

__aicore__ __attribute__((always_inline)) inline uint32_t Bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}

__aicore__ __attribute__((always_inline)) inline float Float(uint32_t bits) {
    return __builtin_bit_cast(float, bits);
}

__aicore__ inline float Pow2(int exponent) {
    return Float(static_cast<uint32_t>(exponent + 127) << 23);
}

__aicore__ __attribute__((noinline)) inline uint64_t WidenFloat(uint32_t bits) {
    const uint64_t sign = static_cast<uint64_t>(bits >> 31) << 63;
    const uint32_t fraction = bits & 0x7fffffU;
    const uint32_t exponent = (bits >> 23) & 255U;
    if (exponent != 0) {
        return sign | (static_cast<uint64_t>(exponent + 896) << 52) |
            (static_cast<uint64_t>(fraction) << 29);
    }
    if (fraction == 0) {
        return sign;
    }
    const uint32_t normalized = Bits(static_cast<float>(static_cast<int32_t>(fraction)));
    return sign | (static_cast<uint64_t>((normalized >> 23) + 747) << 52) |
        (static_cast<uint64_t>(normalized & 0x7fffffU) << 29);
}

struct Scaled {
    float value;
    int power;
};

__aicore__ __attribute__((noinline)) inline Scaled ExpScale(uint64_t input) {
    const bool negative = (input & kSign64) != 0;
    const int exponent = static_cast<int>((input >> 52) & 2047U) - 1023;
    if (exponent < -25) {
        return {1.0f, 0};
    }
    if (exponent >= 11) {
        return {1.0f, negative ? -4096 : 4096};
    }
    const uint64_t fraction = input & kFraction64;
    const float unit = Pow2(exponent - 23);
    float hi = static_cast<int32_t>((fraction >> 29) + (1U << 23)) * unit;
    float lo = static_cast<int32_t>(fraction & ((1U << 29) - 1)) * (unit * 0x1p-29f);
    if (negative) {
        hi = -hi;
        lo = -lo;
    }

    const float q = hi * 1.4426950408889634f;
    const int n = static_cast<int>(q + (q < 0 ? -0.5f : 0.5f));
    // n*ln2Hi is exact for the supported reduction interval.
    constexpr float ln2Hi = 0.693115234375f;
    constexpr float ln2Lo = 0.00003194618494530942f;
    const float r = (hi - n * ln2Hi) + (lo - n * ln2Lo);
    const float p = 0.5f + r * (0.166666666667f + r * (0.041666666667f +
        r * (0.008333333333f + r * (0.001388888889f +
        r * (0.000198412698f + r * 0.000024801587f)))));
    return {1.0f + (r + r * r * p), n};
}

__aicore__ inline uint64_t RoundShift(uint64_t mantissa, int shift) {
    if (shift > 53) {
        return 0;
    }
    const uint64_t half = uint64_t{1} << (shift - 1);
    return (mantissa + half - 1 + ((mantissa >> shift) & 1U)) >> shift;
}

template <bool Wide>
__aicore__ inline uint64_t Pack(Scaled exponential, Scaled component, bool clampOverflow = false) {
    constexpr int bias = Wide ? 1023 : 127;
    constexpr int fractionBits = Wide ? 52 : 23;
    constexpr uint64_t infinity = static_cast<uint64_t>(2 * bias + 1) << fractionBits;
    const uint32_t bits = Bits(exponential.value * component.value);
    const uint64_t sign = static_cast<uint64_t>(bits >> 31) << (Wide ? 63 : 31);
    if ((bits & 0x7fffffffU) == 0) {
        return sign;
    }
    const int exponent = static_cast<int>((bits >> 23) & 255U) - 127 +
        exponential.power + component.power;
    const uint64_t fraction = static_cast<uint64_t>(bits & 0x7fffffU) << (fractionBits - 23);
    if (exponent > bias) {
        return sign | (infinity - clampOverflow);
    }
    if (exponent <= -bias) {
        return sign | RoundShift((uint64_t{1} << fractionBits) | fraction, 1 - bias - exponent);
    }
    return sign | (static_cast<uint64_t>(exponent + bias) << fractionBits) | fraction;
}

} // namespace ComplexExpMath
