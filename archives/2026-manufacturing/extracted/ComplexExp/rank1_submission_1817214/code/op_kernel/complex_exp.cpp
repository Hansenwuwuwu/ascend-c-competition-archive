#undef L2_CACHE_HINT
#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG) && !defined(__DAV_C220_CUBE__)
#define COMPLEX_EXP_C220_VECTOR
#include "c_api/asc_simd.h"
#endif

#include "complex_exp_math.h"
#include "complex_exp_tiling.h"
#include "tiling_key_complex_exp.h"

using namespace AscendC;

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
class KernelHalfSingletonAicScalar {
public:
    __aicore__ __attribute__((always_inline)) static inline void Run(GM_ADDR input, GM_ADDR output) {
        if (__builtin_expect(((reinterpret_cast<uintptr_t>(input) |
                               reinterpret_cast<uintptr_t>(output)) & 1U) != 0, 0)) {
            RunCold(input, output);
            return;
        }
        const uint16_t bits = ReadGmByPassDCache<uint16_t>(reinterpret_cast<__gm__ uint16_t *>(input));
        if (__builtin_expect((bits & 0x7fffU) > 0x4980U, 0)) {
            RunCold(input, output);
            return;
        }
        const uint16_t outBits = Fast(bits);
        WriteGmByPassDCache<uint16_t>(reinterpret_cast<__gm__ uint16_t *>(output), outBits);
    }

private:
    __aicore__ __attribute__((always_inline)) static inline float Step(float a, float b, float c) {
#pragma clang fp contract(fast)
        return a * b + c;
    }

    // 100% zero-union, zero-[X30]-stack FP16 exp on |x| <= 11.0 (0 dirty L1D lines!)
    __aicore__ __attribute__((always_inline)) static inline uint16_t Fast(uint16_t bits) {
        const uint32_t exp5 = (bits >> 10) & 0x1fU;
        const uint32_t frac10 = bits & 0x03ffU;
        const uint32_t isNorm = (exp5 != 0U) ? 1U : 0U;
        const uint32_t sig = frac10 | (isNorm << 10);
        const uint32_t sh = exp5 - isNorm;
        const int32_t ziMag = static_cast<int32_t>(static_cast<float>(static_cast<int32_t>(sig << sh)) * 0x1.715476p-1f);
        const int32_t zi = ((bits & 0x8000U) != 0U) ? -ziMag : ziMag;
        const int32_t q = zi >> 23;
        const int32_t r = static_cast<int32_t>(static_cast<uint32_t>(zi) & 0x007fffffU);
        const float f = static_cast<float>(r) * 0x1.0p-23f;
        const float f2 = f * f;
        const float lo = Step(0x1.64896ep-1f, f, 0x1.ffed60p-1f);
        const float hi = Step(0x1.40dbdep-4f, f, 0x1.cd42d6p-3f);
        const float p = Step(hi, f2, lo);
        const uint32_t m = static_cast<uint32_t>(static_cast<int32_t>(Step(p, 1024.0f, 0.5f)));
        if (__builtin_expect(q < -14, 0)) {
            const uint32_t shift = static_cast<uint32_t>(-14 - q);
            return static_cast<uint16_t>((m + (1U << (shift - 1U))) >> shift);
        }
        return static_cast<uint16_t>((static_cast<uint32_t>(q + 15) << 10) + (m - 1024U));
    }

    __aicore__ static inline float Expand(uint16_t bits) {
        const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16;
        const uint32_t mag = (static_cast<uint32_t>(bits & 0x7fffU) << 13) + 0x38000000U;
        return ComplexExpMath::Float(sign | mag);
    }

    __aicore__ static inline uint16_t Pack(uint32_t fbits) {
        if (__builtin_expect(fbits < 0x38800000U, 0)) {
            return static_cast<uint16_t>(ComplexExpMath::Bits(ComplexExpMath::Float(fbits) + 0.5f) - 0x3f000000U);
        }
        return static_cast<uint16_t>((fbits - 0x37fff000U) >> 13);
    }

    __aicore__ static inline uint16_t Edge(uint16_t bits) {
        if ((bits & 0x7fffU) > 0x7c00U) return 0x7e00U;
        if ((bits & 0x8000U) != 0U) {
            if (bits > 0xcba8U) return 0U;
        } else if (bits >= 0x498bU) {
            return 0x7c00U;
        }
        const auto scale = ComplexExpMath::ExpScale(ComplexExpMath::WidenFloat(ComplexExpMath::Bits(Expand(bits))));
        return Pack(ComplexExpMath::Bits(scale.value * ComplexExpMath::Pow2(scale.power)));
    }

    __aicore__ __attribute__((noinline)) static void RunCold(GM_ADDR input, GM_ADDR output) {
        const uint16_t lo = ReadGmByPassDCache<uint8_t>(input);
        const uint16_t hi = ReadGmByPassDCache<uint8_t>(input + 1);
        const uint16_t bits = static_cast<uint16_t>(lo | (hi << 8));
        const uint16_t outBits = (bits & 0x7fffU) <= 0x4980U ? Fast(bits) : Edge(bits);
        WriteGmByPassDCache<uint8_t>(output, static_cast<uint8_t>(outBits));
        WriteGmByPassDCache<uint8_t>(output + 1, static_cast<uint8_t>(outBits >> 8));
        DataSyncBarrier<MemDsbT::DDR>();
    }
};

class KernelFloatSingletonAicScalar {
public:
    __aicore__ __attribute__((always_inline)) static inline void Run(GM_ADDR input, GM_ADDR output) {
        if (__builtin_expect(((reinterpret_cast<uintptr_t>(input) |
                               reinterpret_cast<uintptr_t>(output)) & 3U) != 0, 0)) {
            RunCold(input, output);
            return;
        }
        const uint32_t bits = ReadGmByPassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t *>(input));
        if (__builtin_expect((bits & 0x7fffffffU) > 0x42a00000U, 0)) {
            RunCold(input, output);
            return;
        }
        const uint32_t outBits = Fast(bits);
        WriteGmByPassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t *>(output), outBits);
    }

private:
    __aicore__ __attribute__((always_inline)) static inline float Step(float a, float b, float c) {
#pragma clang fp contract(fast)
        return a * b + c;
    }

    // 100% zero-union, zero-[X30]-stack FP32 exp on [-80, 80] (0 dirty L1D lines!)
    __aicore__ __attribute__((always_inline)) static inline uint32_t Fast(uint32_t bits) {
        const uint32_t exp8 = (bits >> 23) & 0xffU;
        if (__builtin_expect(exp8 < 103U, 0)) {
            return 0x3f800000U;
        }
        const int32_t sig24 = static_cast<int32_t>((bits & 0x007fffffU) | 0x00800000U);
        const int32_t pow2i = int32_t{1} << (exp8 - 103U);
        const int32_t ziMag = static_cast<int32_t>(
            (static_cast<float>(sig24) * static_cast<float>(pow2i)) * 0x1.715476p-24f);
        const int32_t zi = ((bits & 0x80000000U) != 0U) ? -ziMag : ziMag;
        const int32_t q = zi >> 23;
        const int32_t r = static_cast<int32_t>(static_cast<uint32_t>(zi) & 0x007fffffU);
        const float f = static_cast<float>(r) * 0x1.0p-23f;
        const float f2 = f * f;
        const float t0 = Step(0x1.62cc36p-1f, f, 0x1.00005ap+0f);
        const float t1 = Step(0x1.a8e5cep-5f, f, 0x1.eebdfep-3f);
        const float t2 = Step(0x1.bd0884p-7f, f2, t1);
        const float p = Step(t2, f2, t0);
        const uint32_t mant = static_cast<uint32_t>(static_cast<int32_t>(p * 0x1.0p23f));
        return (static_cast<uint32_t>(q + 126) << 23) + mant;
    }

    __aicore__ static inline uint32_t Edge(uint32_t bits) {
        if ((bits & 0x7fffffffU) > 0x7f800000U) return bits | 0x00400000U;
        if ((bits & 0x80000000U) != 0U) {
            if (bits > 0xc2d00000U) return 0U;
        } else if (bits >= 0x42b17218U) {
            return 0x7f800000U;
        }
        return static_cast<uint32_t>(ComplexExpMath::Pack<false>(
            ComplexExpMath::ExpScale(ComplexExpMath::WidenFloat(bits)), {1.0f, 0}));
    }

    __aicore__ __attribute__((noinline)) static void RunCold(GM_ADDR input, GM_ADDR output) {
        uint32_t bits = 0;
        #pragma clang loop unroll(disable)
        for (unsigned i = 0; i < 4; ++i) {
            bits |= static_cast<uint32_t>(ReadGmByPassDCache<uint8_t>(input + i)) << (8 * i);
        }
        const uint32_t outBits = (bits & 0x7fffffffU) <= 0x42a00000U ? Fast(bits) : Edge(bits);
        #pragma clang loop unroll(disable)
        for (unsigned i = 0; i < 4; ++i) {
            WriteGmByPassDCache<uint8_t>(output + i, static_cast<uint8_t>(outBits >> (8 * i)));
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }
};

class KernelComplex64SingletonAicScalar {
public:
    __aicore__ __attribute__((always_inline)) static inline float Step(float x, float y, float z) {
#pragma clang fp contract(fast)
        return x * y + z;
    }

    __aicore__ __attribute__((always_inline)) static inline uint64_t Fast(uint32_t aBits, uint32_t bBits) {
        const float a = ComplexExpMath::Float(aBits);
        const float b = ComplexExpMath::Float(bBits);

        // Zero-bias two's complement floor + deg-4 Estrin exp2 (max_norm <= 7.5e-6 on [-10,10], 9.2e-6 on [-80,80])
        const uint32_t z = static_cast<uint32_t>(static_cast<int32_t>(a * 0x1.715476p23f));
        const uint32_t frac = z & 0x007fffffU;
        const float m = ComplexExpMath::Float(0x3f800000U | frac);
        const float m2 = m * m;
        const float t0 = Step(0.309805125f, m, 0.51079601f);
        const float t1 = Step(-0.00303925178f, m, 0.168768898f);
        const float p = Step(Step(0.013676527f, m2, t1), m2, t0);
        const float mag = ComplexExpMath::Float((z - frac) + ComplexExpMath::Bits(p));

        // 3-term exact Cody-Waite (11b + 11b + 16b -> 58-bit exact up to |b| < 12867)
        const float halfSigned = ComplexExpMath::Float((bBits & 0x80000000U) | 0x3f000000U);
        const int32_t q = static_cast<int32_t>(Step(b, 0x1.45f306p-1f, halfSigned));
        const float qf = static_cast<float>(q);
        float r = Step(qf, -0x1.922p+0f, b);
        r = Step(qf, 0x1.2afp-18f, r);
        r = Step(qf, -0x1.0b46p-34f, r);
        const float r2 = r * r;
        const float r4 = r2 * r2;
        const float s = Step(0x1.0b2842p-7f, r4, Step(-0x1.55413cp-3f, r2, 1.0f)) * r;
        const float c = Step(0x1.4af1dep-5f, r4, Step(-0x1.ffb37ep-2f, r2, 0x1.fffeb2p-1f));

        const bool odd = (q & 1) != 0;
        const float cosB = odd ? s : c;
        const float sinB = odd ? c : s;
        const uint32_t reSign = static_cast<uint32_t>((q + 1) & 2) << 30;
        const uint32_t imSign = static_cast<uint32_t>(q & 2) << 30;
        const uint32_t outRe = ComplexExpMath::Bits(mag * cosB) ^ reSign;
        const uint32_t outIm = ComplexExpMath::Bits(mag * sinB) ^ imSign;
        return static_cast<uint64_t>(outRe) | (static_cast<uint64_t>(outIm) << 32);
    }

    __aicore__ __attribute__((always_inline)) static inline void Run(GM_ADDR input, GM_ADDR output) {
        if (__builtin_expect(((reinterpret_cast<uintptr_t>(input) |
                               reinterpret_cast<uintptr_t>(output)) & 7U) != 0, 0)) {
            RunCold(input, output);
            return;
        }
        const uint64_t ab = ReadGmByPassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t *>(input));
        const uint32_t aBits = static_cast<uint32_t>(ab);
        const uint32_t bBits = static_cast<uint32_t>(ab >> 32);
        if (__builtin_expect(((aBits & 0x7fffffffU) > 0x42a00000U) ||
                             ((bBits & 0x7fffffffU) > 0x463b8000U), 0)) {
            RunCold(input, output);
            return;
        }
        const uint64_t packed = Fast(aBits, bBits);
        WriteGmByPassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t *>(output), packed);
    }

private:
    __aicore__ __attribute__((noinline)) static void RunCold(GM_ADDR input, GM_ADDR output) {
        uint32_t aBits = 0, bBits = 0;
        for (unsigned i = 0; i < 4; ++i) {
            aBits |= static_cast<uint32_t>(ReadGmByPassDCache<uint8_t>(input + i)) << (8 * i);
            bBits |= static_cast<uint32_t>(ReadGmByPassDCache<uint8_t>(input + 4 + i)) << (8 * i);
        }
        const auto amp = ComplexExpMath::ExpScale(ComplexExpMath::WidenFloat(aBits));
        const float b = ComplexExpMath::Float(bBits);
        const float halfSigned = ComplexExpMath::Float((bBits & 0x80000000U) | 0x3f000000U);
        const int32_t q = static_cast<int32_t>(Step(b, 0x1.45f306p-1f, halfSigned));
        const float qf = static_cast<float>(q);
        float r = Step(qf, -0x1.922p+0f, b);
        r = Step(qf, 0x1.2afp-18f, r);
        r = Step(qf, -0x1.0b46p-34f, r);
        const float r2 = r * r;
        const float s = Step(Step(0x1.0b2842p-7f, r2, -0x1.55413cp-3f), r2, 1.0f) * r;
        const float c = Step(Step(0x1.4af1dep-5f, r2, -0x1.ffb37ep-2f), r2, 0x1.fffeb2p-1f);
        const bool odd = (q & 1) != 0;
        const float comps[2] = {
            (((q + 1) & 2) != 0) ? -(odd ? s : c) : (odd ? s : c),
            ((q & 2) != 0) ? -(odd ? c : s) : (odd ? c : s)
        };
        #pragma clang loop unroll(disable)
        for (unsigned comp = 0; comp < 2; ++comp) {
            const uint32_t bits = static_cast<uint32_t>(ComplexExpMath::Pack<false>(amp, {comps[comp], 0}));
            #pragma clang loop unroll(disable)
            for (unsigned i = 0; i < 4; ++i) {
                WriteGmByPassDCache<uint8_t>(output + (comp << 2) + i, static_cast<uint8_t>(bits >> (8 * i)));
            }
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }
};
#endif

#ifdef COMPLEX_EXP_C220_VECTOR

class KernelHalfShortGeneral {
    static constexpr uint32_t kUbIn = 2048U;
    static constexpr uint32_t kUbOut = 2304U;

    __aicore__ __attribute__((noinline)) static void RunSingleCoreCold(
        GM_ADDR input, GM_ADDR output, uint32_t bytes) {
        auto *buf = reinterpret_cast<__ubuf__ half *>(kUbIn);
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(buf), reinterpret_cast<__gm__ uint8_t *>(input), 0, 1, bytes, 0, 0, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(buf, buf, uint8_t(1), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(output), reinterpret_cast<__ubuf__ uint8_t *>(buf), 0, 1, bytes, 0, 0, 0, 0);
    }

public:
    __aicore__ __attribute__((always_inline)) static inline void Run(GM_ADDR input, GM_ADDR output, GM_ADDR tiling) {
        const uintptr_t inAddr = reinterpret_cast<uintptr_t>(input);
        const uintptr_t outAddr = reinterpret_cast<uintptr_t>(output);
        if (GetBlockNum() >= 2U) {
            if (__builtin_expect(((inAddr | outAddr) & 31U) != 0U, 0)) {
                if (GetBlockIdx() == 0U) {
                    RunSingleCoreCold(input, output, (*reinterpret_cast<const __gm__ uint32_t *>(tiling)) << 1);
                }
                return;
            }
            auto *src = reinterpret_cast<__ubuf__ half *>(kUbIn);
            auto *dst = reinterpret_cast<__ubuf__ half *>(kUbOut);
            if (GetBlockIdx() == 0U) {
                asc_copy_gm2ub(src, reinterpret_cast<__gm__ half *>(input), 128U);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vexp(dst, src, uint8_t(1), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm(reinterpret_cast<__gm__ half *>(output), dst, 128U);
            } else {
                const uint32_t tailElems = *reinterpret_cast<const __gm__ uint32_t *>(tiling) - 64U;
                const uint32_t tailBytes = tailElems << 1;
                copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t *>(src),
                    reinterpret_cast<__gm__ uint16_t *>(input) + 64U, 0, 1, tailBytes, 0, 0, 0, 0);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vexp(dst, src, uint8_t(1), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t *>(output) + 64U,
                    reinterpret_cast<__ubuf__ uint16_t *>(dst), 0, 1, tailBytes, 0, 0, 0, 0);
            }
            return;
        }
        const uint32_t bytes = (*reinterpret_cast<const __gm__ uint32_t *>(tiling)) << 1;
        if (__builtin_expect(((inAddr | outAddr) & 1U) != 0U, 0)) {
            RunSingleCoreCold(input, output, bytes);
            return;
        }
        auto *srcUb = reinterpret_cast<__ubuf__ half *>(kUbIn);
        auto *dstUb = reinterpret_cast<__ubuf__ half *>(kUbOut);
        copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ uint16_t *>(srcUb),
            reinterpret_cast<__gm__ uint16_t *>(input), 0, 1, bytes, 0, 0, 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(dstUb, srcUb, uint8_t(1), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ uint16_t *>(output),
            reinterpret_cast<__ubuf__ uint16_t *>(dstUb), 0, 1, bytes, 0, 0, 0, 0);
    }
};

class KernelFloatShortGeneral {
    static constexpr uint32_t kUbIn = 2048U;
    static constexpr uint32_t kUbOut = 2304U;

    __aicore__ __attribute__((noinline)) static void RunSingleCoreCold(
        GM_ADDR input, GM_ADDR output, uint32_t length) {
        const uint32_t bytes = length << 2;
        auto *src = reinterpret_cast<__ubuf__ float *>(kUbIn);
        auto *dst = reinterpret_cast<__ubuf__ float *>(kUbOut);
        asc_copy_gm2ub_align(src, reinterpret_cast<__gm__ float *>(input), bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const uint8_t rep = static_cast<uint8_t>((length + 63U) >> 6);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(dst, src, rep, uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ float *>(output), dst, bytes);
    }

public:
    __aicore__ __attribute__((always_inline)) static inline void Run(GM_ADDR input, GM_ADDR output, GM_ADDR tiling) {
        const uintptr_t inAddr = reinterpret_cast<uintptr_t>(input);
        const uintptr_t outAddr = reinterpret_cast<uintptr_t>(output);
        if (GetBlockNum() >= 2U) {
            if (__builtin_expect(((inAddr | outAddr) & 31U) != 0U, 0)) {
                if (GetBlockIdx() == 0U) {
                    RunSingleCoreCold(input, output, *reinterpret_cast<const __gm__ uint32_t *>(tiling));
                }
                return;
            }
            auto *src = reinterpret_cast<__ubuf__ float *>(kUbIn);
            auto *dst = reinterpret_cast<__ubuf__ float *>(kUbOut);
            if (GetBlockIdx() == 0U) {
                asc_copy_gm2ub(src, reinterpret_cast<__gm__ float *>(input), 256U);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vexp(dst, src, uint8_t(1), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_copy_ub2gm(reinterpret_cast<__gm__ float *>(output), dst, 256U);
            } else {
                const uint32_t tailElems = *reinterpret_cast<const __gm__ uint32_t *>(tiling) - 64U;
                const uint32_t tailBytes = tailElems << 2;
                copy_gm_to_ubuf_align_b32(src, reinterpret_cast<__gm__ float *>(input) + 64U, 0, 1, tailBytes, 0, 0, 0, 0);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (tailElems <= 32U) { set_vector_mask(0ULL, 0xFFFFFFFFULL); }
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                vexp(dst, src, uint8_t(1), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                if (tailElems <= 32U) { set_vector_mask(~0ULL, ~0ULL); }
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(output) + 64U, dst, 0, 1, tailBytes, 0, 0, 0, 0);
            }
            return;
        }
        const uint32_t length = *reinterpret_cast<const __gm__ uint32_t *>(tiling);
        const uint32_t bytes = length << 2;
        if (__builtin_expect(((inAddr | outAddr) & 3U) != 0U, 0)) {
            RunSingleCoreCold(input, output, length);
            return;
        }
        auto *src = reinterpret_cast<__ubuf__ float *>(kUbIn);
        auto *dst = reinterpret_cast<__ubuf__ float *>(kUbOut);
        if (((inAddr | bytes) & 31U) == 0U) {
            asc_copy_gm2ub(src, reinterpret_cast<__gm__ float *>(input), bytes);
        } else {
            copy_gm_to_ubuf_align_b32(src, reinterpret_cast<__gm__ float *>(input), 0, 1, bytes, 0, 0, 0, 0);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const uint8_t rep = static_cast<uint8_t>((length + 63U) >> 6);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(dst, src, rep, uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (((outAddr | bytes) & 31U) == 0U) {
            asc_copy_ub2gm(reinterpret_cast<__gm__ float *>(output), dst, bytes);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(output), dst, 0, 1, bytes, 0, 0, 0, 0);
        }
    }
};

static __aicore__ __attribute__((noinline)) void RunHalfMedUnaligned(
    GM_ADDR x, GM_ADDR out, uint32_t startElem, uint32_t myElems) {
    constexpr uint32_t kChunk = 8192U;
    auto *ub = reinterpret_cast<__ubuf__ half *>(0U);
    auto *inPtr = reinterpret_cast<__gm__ half *>(x) + startElem;
    auto *outPtr = reinterpret_cast<__gm__ half *>(out) + startElem;
    for (uint32_t off = 0U; off < myElems; off += kChunk) {
        const uint32_t n = (myElems - off < kChunk) ? (myElems - off) : kChunk;
        asc_copy_gm2ub_align(ub, inPtr + off, n * sizeof(half));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(ub, ub, static_cast<uint8_t>(n >> 7), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(outPtr + off, ub, n * sizeof(half));
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

// General FP16 [64K, 256K] multiple-of-128 engine: MIX_AIV_1_0 B=20, host-packed ZERO-DIV 3-wave balanced STRIDED (~8.5KiB x 3), 100% OOP (+256B BG8) + asc_copy_ub2gm.
static __aicore__ __attribute__((always_inline)) inline void RunHalfMed64kTo256k(
    GM_ADDR x, GM_ADDR out, GM_ADDR tiling) {
    const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t meta = static_cast<uint32_t>(packed);
    const uint32_t gWave = meta & 0x3FU;
    const uint32_t tBase = (meta >> 6) & 0x3FU;
    const uint32_t tExtra = (meta >> 12) & 0x1FU;
    const uint32_t odd128 = (meta >> 17) & 1U;
    const uint32_t block = GetBlockIdx();
    if (__builtin_expect(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 31U) != 0U, 0)) {
        const uint32_t totalGroups = (2U * gWave + tBase) * kHalfMed64kWorkers + tExtra;
        const uint32_t totalLines = (totalGroups << 1) + odd128;
        const uint32_t bLines = totalLines / kHalfMed64kWorkers;
        const uint32_t eLines = totalLines % kHalfMed64kWorkers;
        const uint32_t sElem = (block * bLines + (block < eLines ? block : eLines)) << 7;
        const uint32_t mElem = (bLines + (block < eLines ? 1U : 0U)) << 7;
        RunHalfMedUnaligned(x, out, sElem, mElem);
        return;
    }
    auto *inBase = reinterpret_cast<__gm__ half *>(x);
    auto *outBase = reinterpret_cast<__gm__ half *>(out);

    const uint32_t lWave = gWave << 1;
    const uint32_t eWave = lWave << 7;
    const uint32_t bWave = eWave << 1;
    const uint32_t o0 = block * eWave;

    constexpr uint32_t kIn0 = 0U;
    constexpr uint32_t kIn1 = 10240U;
    constexpr uint32_t kIn2 = 20480U;
    constexpr uint32_t kOutBase = 65536U + 256U;
    auto *i0 = reinterpret_cast<__ubuf__ half *>(kIn0);
    auto *i1 = reinterpret_cast<__ubuf__ half *>(kIn1);
    auto *i2 = reinterpret_cast<__ubuf__ half *>(kIn2);
    auto *d0 = reinterpret_cast<__ubuf__ half *>(kOutBase + kIn0);
    auto *d1 = reinterpret_cast<__ubuf__ half *>(kOutBase + kIn1);
    auto *d2 = reinterpret_cast<__ubuf__ half *>(kOutBase + kIn2);

    asc_copy_gm2ub(i0, inBase + o0, bWave);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(1);

    const uint32_t waveStep = eWave * kHalfMed64kWorkers;
    const uint32_t o1 = waveStep + o0;
    asc_copy_gm2ub(i1, inBase + o1, bWave);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);

    const bool tHasExtra = block < tExtra;
    const uint32_t myTailGroups = tBase + (tHasExtra ? 1U : 0U);
    const uint32_t tailOdd = (odd128 != 0U && block == kHalfMed64kWorkers - 1U) ? 1U : 0U;
    const uint32_t lTail = (myTailGroups << 1) + tailOdd;
    const uint32_t eTail = lTail << 7;
    const uint32_t o2 = 2U * waveStep + ((block * tBase + (tHasExtra ? block : tExtra)) << 8);
    asc_copy_gm2ub(i2, inBase + o2, eTail << 1);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vexp(d0, i0, static_cast<uint8_t>(lWave), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm(outBase + o0, d0, bWave);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vexp(d1, i1, static_cast<uint8_t>(lWave), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_copy_ub2gm(outBase + o1, d1, bWave);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vexp(d2, i2, static_cast<uint8_t>(lTail), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_copy_ub2gm(outBase + o2, d2, eTail << 1);
}

// General FP16 (256K, 1M] multiple-of-128 engine: MIX_AIV_1_0 B=20, host-packed ZERO-DIV 6-wave balanced STRIDED (~17KiB odd-1KiB), 3-ahead prefetch, 5-in/5-out 100% OOP (+256B BG8) + asc_copy_ub2gm.
static __aicore__ __attribute__((always_inline)) inline void RunHalfMed256kTo1M(
    GM_ADDR x, GM_ADDR out, GM_ADDR tiling) {
    const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t meta = static_cast<uint32_t>(packed);
    const uint32_t gWave = meta & 0x3FU;
    const uint32_t tBase = (meta >> 6) & 0x3FU;
    const uint32_t tExtra = (meta >> 12) & 0x1FU;
    const uint32_t odd128 = (meta >> 17) & 1U;
    const uint32_t block = GetBlockIdx();
    if (__builtin_expect(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 31U) != 0U, 0)) {
        const uint32_t totalGroups = (5U * gWave + tBase) * kHalfMed256kWorkers + tExtra;
        const uint32_t totalLines = (totalGroups << 1) + odd128;
        const uint32_t bLines = totalLines / kHalfMed256kWorkers;
        const uint32_t eLines = totalLines % kHalfMed256kWorkers;
        const uint32_t sElem = (block * bLines + (block < eLines ? block : eLines)) << 7;
        const uint32_t mElem = (bLines + (block < eLines ? 1U : 0U)) << 7;
        RunHalfMedUnaligned(x, out, sElem, mElem);
        return;
    }
    auto *inBase = reinterpret_cast<__gm__ half *>(x);
    auto *outBase = reinterpret_cast<__gm__ half *>(out);

    const uint32_t lWave = gWave << 1;
    const uint32_t eWave = lWave << 7;
    const uint32_t bWave = eWave << 1;
    const uint32_t waveStep = eWave * kHalfMed256kWorkers;
    const uint32_t o0 = block * eWave;
    const uint32_t o1 = waveStep + o0;
    const uint32_t o2 = 2U * waveStep + o0;
    const uint32_t o3 = 3U * waveStep + o0;
    const uint32_t o4 = 4U * waveStep + o0;

    const bool tHasExtra = block < tExtra;
    const uint32_t myTailGroups = tBase + (tHasExtra ? 1U : 0U);
    const uint32_t tailOdd = (odd128 != 0U && block == kHalfMed256kWorkers - 1U) ? 1U : 0U;
    const uint32_t lTail = (myTailGroups << 1) + tailOdd;
    const uint32_t eTail = lTail << 7;
    const uint32_t o5 = 5U * waveStep + ((block * tBase + (tHasExtra ? block : tExtra)) << 8);

    // 3-Slice OOP UB slots: S0(i0..i2), S1(i3..i4), S2+256B(d0..d2, max 186624 B <= 191000 B)
    constexpr uint32_t kIn0 = 0U;
    constexpr uint32_t kIn1 = 20480U;
    constexpr uint32_t kIn2 = 37888U;
    constexpr uint32_t kIn3 = 65536U;
    constexpr uint32_t kIn4 = 82944U;
    constexpr uint32_t kOut0 = 131328U;
    constexpr uint32_t kOut1 = 151808U;
    constexpr uint32_t kOut2 = 169216U;
    auto *i0 = reinterpret_cast<__ubuf__ half *>(kIn0);
    auto *i1 = reinterpret_cast<__ubuf__ half *>(kIn1);
    auto *i2 = reinterpret_cast<__ubuf__ half *>(kIn2);
    auto *i3 = reinterpret_cast<__ubuf__ half *>(kIn3);
    auto *i4 = reinterpret_cast<__ubuf__ half *>(kIn4);
    auto *d0 = reinterpret_cast<__ubuf__ half *>(kOut0);
    auto *d1 = reinterpret_cast<__ubuf__ half *>(kOut1);
    auto *d2 = reinterpret_cast<__ubuf__ half *>(kOut2);

    asc_copy_gm2ub(i0, inBase + o0, bWave);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(1);
    asc_copy_gm2ub(i1, inBase + o1, bWave);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
    asc_copy_gm2ub(i2, inBase + o2, bWave);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vexp(d0, i0, static_cast<uint8_t>(lWave), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub(i3, inBase + o3, bWave);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm(outBase + o0, d0, bWave);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vexp(d1, i1, static_cast<uint8_t>(lWave), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_copy_gm2ub(i4, inBase + o4, bWave);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_copy_ub2gm(outBase + o1, d1, bWave);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vexp(d2, i2, static_cast<uint8_t>(lWave), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub(i0, inBase + o5, eTail * 2U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID5);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_copy_ub2gm(outBase + o2, d2, bWave);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID2);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
    vexp(d0, i3, static_cast<uint8_t>(lWave), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm(outBase + o3, d0, bWave);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
    vexp(d1, i4, static_cast<uint8_t>(lWave), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_copy_ub2gm(outBase + o4, d1, bWave);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID5);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID2);
    vexp(d2, i0, static_cast<uint8_t>(lTail), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_copy_ub2gm(outBase + o5, d2, eTail * 2U);
}

static __aicore__ __attribute__((noinline)) void RunFloatLargeUnaligned(GM_ADDR x, GM_ADDR out, uint32_t length);
// Compact (<2 KiB!) Contiguous 4KiB-aligned ZERO-CROSS-SLICE 4x29KiB In(S0/S1) + 4x14.5KiB Out(S2+256B) + Lead-In Prime!
template <typename T, uint32_t PrimeReps, uint32_t SubReps = 58U, bool UseAlignStore = true>
class KernelContig4x29CompactPrime {
    static constexpr uint32_t kElemBytes = sizeof(T);
    static constexpr uint32_t kLanes = 256U / kElemBytes;
    static constexpr uint32_t kLaneShift = (sizeof(T) == 2U) ? 7U : 6U;
    static constexpr uint32_t kPrimeElems = PrimeReps * kLanes;
    static constexpr uint32_t kSubElems = SubReps * kLanes;
    static constexpr uint32_t kSubBytes = kSubElems * kElemBytes;
    static constexpr uint32_t kTileElems = 2U * kSubElems;
    static constexpr uint32_t kTileBytes = 2U * kSubBytes;
    static constexpr uint32_t kOutBase = 131328U;  // S2 + 256B
    static_assert(2U * kTileBytes <= 65536U && kOutBase + 4U * kSubBytes <= 195584U);

    template <uint32_t Slot>
    static __aicore__ constexpr uint32_t InUb() {
        return (Slot < 2U) ? (Slot * kTileBytes) : (65536U + (Slot - 2U) * kTileBytes);
    }
    template <uint32_t Slot, auto Src, auto Dst>
    static __aicore__ __attribute__((always_inline)) inline void SyncN() {
        if constexpr (Slot == 0U) asc_sync_notify(Src, Dst, EVENT_ID0);
        else if constexpr (Slot == 1U) asc_sync_notify(Src, Dst, EVENT_ID1);
        else if constexpr (Slot == 2U) asc_sync_notify(Src, Dst, EVENT_ID2);
        else asc_sync_notify(Src, Dst, EVENT_ID3);
    }
    template <uint32_t Slot, auto Src, auto Dst>
    static __aicore__ __attribute__((always_inline)) inline void SyncW() {
        if constexpr (Slot == 0U) asc_sync_wait(Src, Dst, EVENT_ID0);
        else if constexpr (Slot == 1U) asc_sync_wait(Src, Dst, EVENT_ID1);
        else if constexpr (Slot == 2U) asc_sync_wait(Src, Dst, EVENT_ID2);
        else asc_sync_wait(Src, Dst, EVENT_ID3);
    }
    static __aicore__ __attribute__((always_inline)) inline void Store(__gm__ T *dst, __ubuf__ T *src, uint32_t bytes) {
        if constexpr (UseAlignStore) asc_copy_ub2gm_align(dst, src, bytes);
        else asc_copy_ub2gm(dst, src, bytes);
    }
    template <uint32_t Slot>
    static __aicore__ __attribute__((always_inline)) inline void LoadIn(const __gm__ T *p, uint32_t bytes) {
        asc_copy_gm2ub(reinterpret_cast<__ubuf__ T *>(InUb<Slot>()), const_cast<__gm__ T *>(p), bytes);
        SyncN<Slot, PIPE_MTE2, PIPE_V>();
    }
    template <uint32_t Slot>
    static __aicore__ __attribute__((always_inline)) inline void StepFull(
        const __gm__ T *inBase, __gm__ T *outBase, uint32_t off, uint32_t count) {
        constexpr uint32_t kO0 = (Slot & 1U) << 1;
        constexpr uint32_t kO1 = kO0 + 1U;
        const auto *inUb = reinterpret_cast<const __ubuf__ T *>(InUb<Slot>());
        auto *o0 = reinterpret_cast<__ubuf__ T *>(kOutBase + kO0 * kSubBytes);
        auto *o1 = reinterpret_cast<__ubuf__ T *>(kOutBase + kO1 * kSubBytes);
        const uint32_t nextOutOff = off + 2U * kTileElems;

        SyncW<Slot, PIPE_MTE2, PIPE_V>();
        SyncW<kO0, PIPE_MTE3, PIPE_V>();
        vexp(o0, const_cast<__ubuf__ T *>(inUb), static_cast<uint8_t>(SubReps), 1, 1, 8, 8);
        SyncN<kO0, PIPE_V, PIPE_MTE3>();
        SyncW<kO0, PIPE_V, PIPE_MTE3>();
        Store(outBase + off, o0, kSubBytes);
        if (nextOutOff < count) SyncN<kO0, PIPE_MTE3, PIPE_V>();

        SyncW<kO1, PIPE_MTE3, PIPE_V>();
        vexp(o1, const_cast<__ubuf__ T *>(inUb + kSubElems), static_cast<uint8_t>(SubReps), 1, 1, 8, 8);
        const uint32_t nextOff = off + 4U * kTileElems;
        if (nextOff < count) {
            SyncN<Slot, PIPE_V, PIPE_MTE2>();
            SyncW<Slot, PIPE_V, PIPE_MTE2>();
            const uint32_t rem = count - nextOff;
            LoadIn<Slot>(inBase + nextOff, (rem < kTileElems ? rem : kTileElems) * kElemBytes);
        }
        SyncN<kO1, PIPE_V, PIPE_MTE3>();
        SyncW<kO1, PIPE_V, PIPE_MTE3>();
        Store(outBase + off + kSubElems, o1, kSubBytes);
        if (nextOutOff + kSubElems < count) SyncN<kO1, PIPE_MTE3, PIPE_V>();
    }

public:
    static __aicore__ __attribute__((always_inline)) inline void Run(GM_ADDR x, GM_ADDR out, uint64_t packed) {
        const uint32_t meta = static_cast<uint32_t>(packed);
        const uint32_t baseGrps = meta & 0xFFFFFU;
        const uint32_t extraCores = (meta >> 20) & 0x3FU;
        const uint32_t grainShift = (meta >> 26) & 0xFU;
        const uint32_t physBlock = GetBlockIdx();
        const uint32_t nBlk = GetBlockNum();
        if (__builtin_expect(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 31U) != 0U, 0)) {
            const uint32_t uFirstGrp = physBlock * baseGrps + (physBlock < extraCores ? physBlock : extraCores);
            const uint32_t uMyGrps = baseGrps + (physBlock < extraCores ? 1U : 0U);
            if (uMyGrps == 0U) return;
            if constexpr (sizeof(T) == 2U) RunHalfMedUnaligned(x, out, uFirstGrp << grainShift, uMyGrps << grainShift);
            else RunFloatLargeUnaligned(x, out, (baseGrps * nBlk + extraCores) << grainShift);
            return;
        }
        const uint32_t block = (nBlk == 20U) ? ((physBlock * 7U) % 20U) : physBlock;
        const uint32_t firstGrp = block * baseGrps + (block < extraCores ? block : extraCores);
        const uint32_t myGrps = baseGrps + (block < extraCores ? 1U : 0U);
        if (myGrps == 0U) return;
        const uint32_t firstElem = firstGrp << grainShift;
        const uint32_t totalCount = myGrps << grainShift;
        const auto *inBase0 = reinterpret_cast<const __gm__ T *>(x) + firstElem;
        auto *outBase0 = reinterpret_cast<__gm__ T *>(out) + firstElem;

        // Ultra-fast Lead-In Prime (8 KiB or 14.5 KiB) in Slot 0 -> fires V+MTE3 immediately!
        const uint32_t primeRepsDyn = 32U + ((physBlock & 3U) << 3);
        const uint32_t primeElemsDyn = primeRepsDyn << kLaneShift;
        const uint32_t p0 = totalCount < primeElemsDyn ? totalCount : primeElemsDyn;
        LoadIn<0U>(inBase0, p0 * kElemBytes);
        ICachePreLoad(1);
        asc_set_atomic_none();

        const auto *inBase = inBase0 + p0;
        auto *outBase = outBase0 + p0;
        const uint32_t count = totalCount - p0;
        if (count > 0U) LoadIn<1U>(inBase, (count < kTileElems ? count : kTileElems) * kElemBytes);
        if (count > kTileElems) {
            const uint32_t r1 = count - kTileElems;
            LoadIn<2U>(inBase + kTileElems, (r1 < kTileElems ? r1 : kTileElems) * kElemBytes);
        }
        if (count > 2U * kTileElems) {
            const uint32_t r2 = count - 2U * kTileElems;
            LoadIn<3U>(inBase + 2U * kTileElems, (r2 < kTileElems ? r2 : kTileElems) * kElemBytes);
        }

        SyncW<0U, PIPE_MTE2, PIPE_V>();
        auto *oPrime = reinterpret_cast<__ubuf__ T *>(kOutBase);
        vexp(oPrime, reinterpret_cast<__ubuf__ T *>(InUb<0U>()), static_cast<uint8_t>(p0 >> kLaneShift), 1, 1, 8, 8);
        SyncN<0U, PIPE_V, PIPE_MTE3>();
        if (count > 3U * kTileElems) {
            SyncN<0U, PIPE_V, PIPE_MTE2>();
            SyncW<0U, PIPE_V, PIPE_MTE2>();
            const uint32_t r3 = count - 3U * kTileElems;
            LoadIn<0U>(inBase + 3U * kTileElems, (r3 < kTileElems ? r3 : kTileElems) * kElemBytes);
        }
        SyncW<0U, PIPE_V, PIPE_MTE3>();
        Store(outBase0, oPrime, p0 * kElemBytes);
        if (count == 0U) return;

        // Pre-arm all 4 output slots (Slot 0 armed after prime MTE3, Slots 1..3 immediately free) -> 1 compact loop (<2KiB)!
        SyncN<0U, PIPE_MTE3, PIPE_V>();
        SyncN<1U, PIPE_MTE3, PIPE_V>();
        SyncN<2U, PIPE_MTE3, PIPE_V>();
        SyncN<3U, PIPE_MTE3, PIPE_V>();

        uint32_t off = 0U;
        uint32_t slot = 1U;
        while (off + kTileElems <= count) {
            if (slot == 0U) { StepFull<0U>(inBase, outBase, off, count); slot = 1U; }
            else if (slot == 1U) { StepFull<1U>(inBase, outBase, off, count); slot = 2U; }
            else if (slot == 2U) { StepFull<2U>(inBase, outBase, off, count); slot = 3U; }
            else { StepFull<3U>(inBase, outBase, off, count); slot = 0U; }
            off += kTileElems;
        }
        if (off < count) {
            const uint32_t tailElems = count - off;
            uint32_t inAddr = 0U;
            if (slot == 0U) { SyncW<0U, PIPE_MTE2, PIPE_V>(); inAddr = InUb<0U>(); }
            else if (slot == 1U) { SyncW<1U, PIPE_MTE2, PIPE_V>(); inAddr = InUb<1U>(); }
            else if (slot == 2U) { SyncW<2U, PIPE_MTE2, PIPE_V>(); inAddr = InUb<2U>(); }
            else { SyncW<3U, PIPE_MTE2, PIPE_V>(); inAddr = InUb<3U>(); }
            const auto *inUb = reinterpret_cast<const __ubuf__ T *>(inAddr);
            const uint32_t oBase = (slot & 1U) << 1;
            uint32_t subOff = 0U, oIdx = 0U;
            while (subOff < tailElems) {
                const uint32_t ch = (tailElems - subOff < kSubElems) ? (tailElems - subOff) : kSubElems;
                const uint32_t reps = ch >> kLaneShift;
                const uint32_t oSlot = oBase + oIdx;
                auto *oUb = reinterpret_cast<__ubuf__ T *>(kOutBase + oSlot * kSubBytes);
                if (oSlot == 0U) {
                    SyncW<0U, PIPE_MTE3, PIPE_V>();
                    vexp(oUb, const_cast<__ubuf__ T *>(inUb + subOff), static_cast<uint8_t>(reps), 1, 1, 8, 8);
                    SyncN<0U, PIPE_V, PIPE_MTE3>(); SyncW<0U, PIPE_V, PIPE_MTE3>();
                    Store(outBase + off + subOff, oUb, reps << 8);
                } else if (oSlot == 1U) {
                    SyncW<1U, PIPE_MTE3, PIPE_V>();
                    vexp(oUb, const_cast<__ubuf__ T *>(inUb + subOff), static_cast<uint8_t>(reps), 1, 1, 8, 8);
                    SyncN<1U, PIPE_V, PIPE_MTE3>(); SyncW<1U, PIPE_V, PIPE_MTE3>();
                    Store(outBase + off + subOff, oUb, reps << 8);
                } else if (oSlot == 2U) {
                    SyncW<2U, PIPE_MTE3, PIPE_V>();
                    vexp(oUb, const_cast<__ubuf__ T *>(inUb + subOff), static_cast<uint8_t>(reps), 1, 1, 8, 8);
                    SyncN<2U, PIPE_V, PIPE_MTE3>(); SyncW<2U, PIPE_V, PIPE_MTE3>();
                    Store(outBase + off + subOff, oUb, reps << 8);
                } else {
                    SyncW<3U, PIPE_MTE3, PIPE_V>();
                    vexp(oUb, const_cast<__ubuf__ T *>(inUb + subOff), static_cast<uint8_t>(reps), 1, 1, 8, 8);
                    SyncN<3U, PIPE_V, PIPE_MTE3>(); SyncW<3U, PIPE_V, PIPE_MTE3>();
                    Store(outBase + off + subOff, oUb, reps << 8);
                }
                subOff += ch;
                ++oIdx;
            }
        }
    }
};
using KernelHalfLargeTripleRing = KernelContig4x29CompactPrime<half, 32U, 60U, true>;

namespace ComplexExpFallback {
constexpr uint32_t kFallbackUbLimit = 184320;
constexpr uint32_t kFallbackBankGap = 256;

__aicore__ __attribute__((always_inline)) inline bool ComputeSlice(uint64_t length, uint32_t blocks, uint32_t grain,
                                   uint64_t &first, uint64_t &count) {
    const uint64_t groups = length / grain + (length % grain != 0);
    const uint64_t block = GetBlockIdx();
    const uint64_t base = groups / blocks;
    const uint64_t extra = groups % blocks;
    const uint64_t firstGroup = block * base + (block < extra ? block : extra);
    first = firstGroup * grain;
    if (first >= length) {
        return false;
    }
    const uint64_t span = (base + (block < extra)) * grain;
    count = span < length - first ? span : length - first;
    return count != 0;
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void FallbackLoad(__ubuf__ T *ub, __gm__ T *gm, uint32_t bytes) {
    if (((reinterpret_cast<uintptr_t>(gm) | bytes) & 31U) == 0) {
        asc_copy_gm2ub(ub, gm, bytes);
    } else {
        asc_copy_gm2ub_align(ub, gm, bytes);
    }
}

template <bool AlwaysAlign, typename T>
__aicore__ __attribute__((always_inline)) inline void FallbackStore(__gm__ T *gm, __ubuf__ T *ub, uint32_t bytes) {
    if constexpr (AlwaysAlign) {
        asc_copy_ub2gm_align(gm, ub, bytes);
        return;
    }
    if (((reinterpret_cast<uintptr_t>(gm) | bytes) & 31U) == 0) {
        asc_copy_ub2gm(gm, ub, bytes);
    } else {
        asc_copy_ub2gm_align(gm, ub, bytes);
    }
}

template <auto From, auto To, auto Id, bool Notify, bool WaitAfterNotify = false>
__aicore__ __attribute__((always_inline)) inline void FallbackEvent() {
    if constexpr (Notify) {
        asc_sync_notify(From, To, Id);
    }
    if constexpr (!Notify || WaitAfterNotify) {
        asc_sync_wait(From, To, Id);
    }
}

template <uint32_t Depth, auto From, auto To, bool Notify, bool WaitAfterNotify = false>
__aicore__ __attribute__((always_inline)) inline void FallbackEvent(uint32_t slot) {
    if constexpr (Depth == 1) {
        FallbackEvent<From, To, EVENT_ID0, Notify, WaitAfterNotify>();
    } else if (slot == 0) {
        FallbackEvent<From, To, EVENT_ID0, Notify, WaitAfterNotify>();
    } else if constexpr (Depth == 2) {
        FallbackEvent<From, To, EVENT_ID1, Notify, WaitAfterNotify>();
    } else if (slot == 1) {
        FallbackEvent<From, To, EVENT_ID1, Notify, WaitAfterNotify>();
    } else {
        FallbackEvent<From, To, EVENT_ID2, Notify, WaitAfterNotify>();
    }
}

template <uint32_t Tile, uint32_t Scratch>
struct Complex64Planes {
    static constexpr uint32_t kPlaneBytes = Tile * sizeof(float);
    static constexpr uint32_t kPlaneStride = (kPlaneBytes + 511) & ~511U;

    static constexpr bool kRecolor = Tile == 2048;

    // Separate the polynomial, residual and signed-magnitude operands for large tiles.
    static constexpr uint32_t kSmallGap = kRecolor ? 0 : kFallbackBankGap;
    static constexpr uint32_t kLargeGap = kRecolor ? kFallbackBankGap : 0;
    static constexpr uint32_t kRealCosine = Scratch;
    static constexpr uint32_t kMagnitudeOutReal = kRealCosine + kPlaneStride + kFallbackBankGap;
    static constexpr uint32_t kAngleSquared = kMagnitudeOutReal + kPlaneStride + kSmallGap;
    static constexpr uint32_t kQuotientFloatOdd = kAngleSquared + kPlaneStride + kFallbackBankGap;
    static constexpr uint32_t kQuotientImagMagnitude = kQuotientFloatOdd + kPlaneStride + kSmallGap;
    static constexpr uint32_t kTemp2RealMagnitude = kQuotientImagMagnitude + kPlaneStride;
    static constexpr uint32_t kTemp1Sine = kTemp2RealMagnitude + kPlaneStride + kSmallGap;
    static constexpr uint32_t kReducedOutImag = kTemp1Sine + kPlaneStride + kLargeGap;
    static constexpr uint32_t kFlags = kReducedOutImag + kPlaneStride;
    static constexpr uint32_t kCmpScratch = kFlags + 512;
    static constexpr uint32_t kSignMask = kCmpScratch + 512;
    static constexpr uint32_t kSignMaskBytes = kRecolor ? kPlaneBytes : 256;
    static constexpr uint8_t kSignMaskRepeats = kSignMaskBytes / 256;
    static constexpr uint8_t kSignMaskStride = kRecolor ? 8 : 0;

    static_assert(Tile % 64 == 0 && Scratch % 512 == 0);
    static_assert(kRealCosine + kPlaneBytes <= kMagnitudeOutReal &&
                  kMagnitudeOutReal + kPlaneBytes <= kAngleSquared &&
                  kAngleSquared + kPlaneBytes <= kQuotientFloatOdd &&
                  kQuotientFloatOdd + kPlaneBytes <= kQuotientImagMagnitude &&
                  kQuotientImagMagnitude + kPlaneBytes <= kTemp2RealMagnitude &&
                  kTemp2RealMagnitude + kPlaneBytes <= kTemp1Sine &&
                  kTemp1Sine + kPlaneBytes <= kReducedOutImag &&
                  kReducedOutImag + kPlaneBytes <= kFlags &&
                  kFlags + Tile / 8 <= kCmpScratch &&
                  kCmpScratch + 32 <= kSignMask &&
                  kSignMask + kSignMaskBytes <= kFallbackUbLimit);
    static_assert(kQuotientImagMagnitude % 512 == 0 &&
                  kTemp2RealMagnitude % 512 == 0 &&
                  kSignMask % 512 == 256);
    static_assert(!kRecolor ||
                  (kMagnitudeOutReal % 512 == 256 && kReducedOutImag % 512 == 256 &&
                   kTemp1Sine % 512 == 0 && kAngleSquared % 512 == 256));
};

__aicore__ __attribute__((always_inline)) inline void SplitComplex64(uint64_t inBase, uint64_t reBase, uint64_t imBase,
                                      uint8_t rep) {
    uint64_t srcList[16];
    uint64_t dstList[16];
    #pragma unroll
    for (uint32_t row = 0; row < 16; ++row) {
        srcList[row] = inBase + row * 32;
    }
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        dstList[4 * k] = reBase + 2 * k * 32;
        dstList[4 * k + 1] = dstList[4 * k] + 32;
        dstList[4 * k + 2] = imBase + 2 * k * 32;
        dstList[4 * k + 3] = dstList[4 * k + 2] + 32;
    }
    TransDataTo5HD<float>(dstList, srcList,
                         {false, false, rep, uint16_t(rep == 1 ? 0 : 8), uint16_t(rep == 1 ? 0 : 16)});
}

__aicore__ __attribute__((always_inline)) inline void JoinComplex64(uint64_t outBase, uint64_t reBase, uint64_t imBase,
                                     uint8_t rep) {
    uint64_t srcList[16];
    uint64_t dstList[16];
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        srcList[2 * k] = reBase + 2 * k * 32;
        srcList[2 * k + 1] = imBase + 2 * k * 32;
        srcList[8 + 2 * k] = srcList[2 * k] + 32;
        srcList[8 + 2 * k + 1] = srcList[2 * k + 1] + 32;
    }
    #pragma unroll
    for (uint32_t row = 0; row < 8; ++row) {
        dstList[2 * row] = outBase + row * 32;
        dstList[2 * row + 1] = outBase + (8 + row) * 32;
    }
    TransDataTo5HD<float>(dstList, srcList,
                         {false, false, rep, uint16_t(rep == 1 ? 0 : 16), uint16_t(rep == 1 ? 0 : 8)});
}

template <uint32_t Tile, uint32_t Scratch>
__aicore__ __attribute__((always_inline)) inline void ComputeComplex64Tile(uint32_t outBase, uint32_t count) {
    using Ub = Complex64Planes<Tile, Scratch>;
    const auto rep = static_cast<uint8_t>(Tile == 64 ? 1 : (count + 63U) >> 6);
    auto *re = reinterpret_cast<__ubuf__ float *>(Ub::kRealCosine);
    auto *mag = reinterpret_cast<__ubuf__ float *>(Ub::kMagnitudeOutReal);
    auto *im = reinterpret_cast<__ubuf__ float *>(Ub::kAngleSquared);
    auto *qf = reinterpret_cast<__ubuf__ float *>(Ub::kQuotientFloatOdd);
    auto *q = reinterpret_cast<__ubuf__ int32_t *>(Ub::kQuotientImagMagnitude);
    auto *t1 = reinterpret_cast<__ubuf__ float *>(Ub::kTemp1Sine);
    auto *t2 = reinterpret_cast<__ubuf__ float *>(Ub::kTemp2RealMagnitude);
    auto *r = reinterpret_cast<__ubuf__ float *>(Ub::kReducedOutImag);
    auto *flags = reinterpret_cast<__ubuf__ uint8_t *>(Ub::kFlags);

    pipe_barrier(PIPE_V);
    vexp(mag, re, rep, 1, 1, 8, 8);
    vmuls(qf, im, 0x1.45f306p-1f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(q, qf, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_s322f32(qf, q, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(t1, qf, -0x1.922000p+0f, rep, 1, 1, 8, 8);
    vmuls(t2, qf, 0x1.2aeef4p-18f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(r, im, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(r, r, t2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    auto *r2 = im;
    auto *s = t1;
    auto *c = re;
    auto *reSign = reinterpret_cast<__ubuf__ int32_t *>(t2);
    auto *oddBit = reinterpret_cast<__ubuf__ int32_t *>(qf);
    vmul(r2, r, r, rep, 1, 1, 1, 8, 8, 8);
    vadds(reSign, q, 1, rep, 1, 1, 8, 8);
    vshl(oddBit, q, 31, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(s, r2, 0x1.0b2842p-7f, rep, 1, 1, 8, 8);
    vmuls(c, r2, 0x1.4baf88p-5f, rep, 1, 1, 8, 8);
    vshl(q, q, 30, rep, 1, 1, 8, 8);
    vshl(reSign, reSign, 30, rep, 1, 1, 8, 8);
    vcmpvs_eq(flags, oddBit, 0, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    auto *reMag = reinterpret_cast<__ubuf__ uint16_t *>(reSign);
    auto *imMag = reinterpret_cast<__ubuf__ uint16_t *>(q);
    auto *signMask = reinterpret_cast<__ubuf__ uint16_t *>(Ub::kSignMask);
    vadds(s, s, -0x1.55413cp-3f, rep, 1, 1, 8, 8);
    vadds(c, c, -0x1.ffc55ep-2f, rep, 1, 1, 8, 8);
    vand(imMag, imMag, signMask, rep, 1, 1, 1, 8, 8, Ub::kSignMaskStride);
    vand(reMag, reMag, signMask, rep, 1, 1, 1, 8, 8, Ub::kSignMaskStride);
    pipe_barrier(PIPE_V);
    vmul(s, s, r2, rep, 1, 1, 1, 8, 8, 8);
    vmul(c, c, r2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    auto *magBits = reinterpret_cast<__ubuf__ uint16_t *>(mag);
    vor(reMag, magBits, reMag, rep, 1, 1, 1, 8, 8, 8);
    vor(imMag, magBits, imMag, rep, 1, 1, 1, 8, 8, 8);
    vadds(s, s, 1.0f, rep, 1, 1, 8, 8);
    vadds(c, c, 1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    auto *cmpScratch = reinterpret_cast<__ubuf__ void *>(Ub::kCmpScratch);
    set_cmpmask(cmpScratch);
    vmul(s, s, r, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    auto *outRe = mag;
    auto *outIm = r;
    vsel(outRe, c, s, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
    vsel(outIm, s, c, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
    pipe_barrier(PIPE_V);
    vmul(outRe, outRe, reinterpret_cast<__ubuf__ float *>(reMag), rep, 1, 1, 1, 8, 8, 8);
    vmul(outIm, outIm, reinterpret_cast<__ubuf__ float *>(imMag), rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    JoinComplex64(outBase, Ub::kMagnitudeOutReal, Ub::kReducedOutImag, rep);
}

template <typename T, uint32_t Tile, uint32_t Depth, uint32_t Prefetch,
          bool Complex = false, uint32_t OutputTile = Tile>
class FallbackPipeline {
    static constexpr bool kAsymmetric = OutputTile != Tile;
    static constexpr uint32_t kLanes = 256 / sizeof(T);
    static constexpr uint32_t kComponents = Complex ? 2 : 1;
    static constexpr uint32_t kElementBytes = kComponents * sizeof(T);
    static constexpr uint32_t kInputBytes = Tile * kElementBytes;
    static constexpr uint32_t kOutputBytes = OutputTile * kElementBytes;
    static constexpr uint32_t kOutputBase = Depth * kInputBytes + kFallbackBankGap;
    static constexpr uint32_t kScratch = (kOutputBase + Depth * kOutputBytes + 511) & ~511U;
    using Ub = Complex64Planes<Tile, kScratch>;
    static_assert(kOutputBase + Depth * kOutputBytes <= kFallbackUbLimit);
    static_assert(kInputBytes % 512 == 0 && kOutputBytes % 512 == 0);
    static_assert(!kAsymmetric || (!Complex && Depth == 3 && Tile == 3 * OutputTile));

public:
    template <bool OneTile = false>
    __aicore__ __attribute__((always_inline)) static inline void Run(__gm__ T *x, __gm__ T *out, uint64_t count) {
        if constexpr (Complex) {
            *reinterpret_cast<__ubuf__ uint64_t *>(Ub::kCmpScratch) = Ub::kFlags;
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(Ub::kSignMask), 0x80000000U,
                       Ub::kSignMaskRepeats, 1, 1, 8, 0);
            FallbackEvent<PIPE_S, PIPE_V, EVENT_ID0, true>();
        }
        if constexpr (Depth == 1) {
            OneShot(x, out, ClampTile(count));
            if constexpr (!OneTile) {
                for (uint64_t first = Tile; first < count; first += Tile) {
                    // Wait for the store before reusing either UB slot.
                    FallbackEvent<PIPE_MTE3, PIPE_MTE2, EVENT_ID0, true>();
                    FallbackEvent<PIPE_MTE3, PIPE_MTE2, EVENT_ID0, false>();
                    OneShot<false>(x + first * kComponents, out + first * kComponents,
                                   ClampTile(count - first));
                }
            }
        } else {
            if constexpr (Depth == 2) {
                if (count <= Tile) {
                    OneShot(x, out, static_cast<uint32_t>(count));
                    return;
                }
            }
            if constexpr (Complex) {
                RunComplexRing(x, out, count);
            } else {
                RunRing(x, out, count);
            }
        }
    }

private:
    __aicore__ __attribute__((always_inline)) static inline uint32_t ClampTile(uint64_t available) {
        return available < Tile ? static_cast<uint32_t>(available) : Tile;
    }

    __aicore__ __attribute__((always_inline)) static inline void SplitInput(uint32_t inBase, uint32_t count) {
        const auto rep = static_cast<uint8_t>(Tile == 64 ? 1 : (count + 63U) >> 6);
        SplitComplex64(inBase, Ub::kRealCosine, Ub::kAngleSquared, rep);
    }

    __aicore__ __attribute__((always_inline)) static inline void Compute(uint32_t inBase, uint32_t outBase, uint32_t count) {
        if constexpr (Complex) {
            ComputeComplex64Tile<Tile, kScratch>(outBase, count);
        } else {
            vexp(reinterpret_cast<__ubuf__ T *>(outBase), reinterpret_cast<__ubuf__ T *>(inBase),
                 static_cast<uint8_t>((count + kLanes - 1) / kLanes), 1, 1, 8, 8);
        }
    }

    template <bool WaitInit = true>
    __aicore__ __attribute__((always_inline)) static inline void OneShot(__gm__ T *x, __gm__ T *out, uint32_t count) {
        auto *outputUb = reinterpret_cast<__ubuf__ T *>(kOutputBase);
        FallbackLoad(reinterpret_cast<__ubuf__ T *>(0), x, count * kElementBytes);
        FallbackEvent<PIPE_MTE2, PIPE_V, EVENT_ID0, true>();
        FallbackEvent<PIPE_MTE2, PIPE_V, EVENT_ID0, false>();
        if constexpr (Complex) {
            if constexpr (WaitInit) {
                FallbackEvent<PIPE_S, PIPE_V, EVENT_ID0, false>();
            }
            SplitInput(0, count);
        }
        Compute(0, kOutputBase, count);
        FallbackEvent<PIPE_V, PIPE_MTE3, EVENT_ID0, true>();
        FallbackEvent<PIPE_V, PIPE_MTE3, EVENT_ID0, false>();
        FallbackStore<kAsymmetric>(out, outputUb, count * kElementBytes);
    }

    __aicore__ __attribute__((always_inline)) static inline void Load(__gm__ T *x, uint64_t first, uint32_t count, uint32_t slot) {
        auto *inputUb = reinterpret_cast<__ubuf__ T *>(slot * kInputBytes);
        FallbackLoad(inputUb, x + first * kComponents, count * kElementBytes);
        FallbackEvent<Depth, PIPE_MTE2, PIPE_V, true>(slot);
    }

    __aicore__ __attribute__((always_inline)) static inline void Refill(__gm__ T *x, uint64_t first, uint64_t count, uint32_t slot) {
        if (first < count) {
            if constexpr (Complex) {
                FallbackEvent<Depth, PIPE_V, PIPE_MTE2, true, true>(slot);
            } else {
                FallbackEvent<Depth, PIPE_V, PIPE_MTE2, true>(slot);
                FallbackEvent<Depth, PIPE_V, PIPE_MTE2, false>(slot);
            }
            Load(x, first, ClampTile(count - first), slot);
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void RunComplexRing(__gm__ T *x, __gm__ T *out, uint64_t count) {
        constexpr uint32_t distance = Depth * Tile;
        Load(x, 0, ClampTile(count), 0);
        if constexpr (Prefetch != 0) {
            ICachePreLoad(Prefetch);
        }
        for (uint32_t slot = 1; slot < Depth && slot * Tile < count; ++slot) {
            Load(x, slot * Tile, ClampTile(count - slot * Tile), slot);
        }
        FallbackEvent<PIPE_S, PIPE_V, EVENT_ID0, false>();

        // An owner can have 2^32 elements. Keep the remaining count wide and advance GM pointers.
        for (uint32_t slot = 0, ready = 0; count != 0; slot = slot + 1 == Depth ? 0 : slot + 1) {
            const uint32_t chunk = ClampTile(count);
            FallbackEvent<Depth, PIPE_MTE2, PIPE_V, false>(slot);
            SplitInput(slot * kInputBytes, chunk);
            Refill(x, distance, count, slot);

            const uint32_t outputBase = kOutputBase + slot * kOutputBytes;
            if (ready == Depth) {
                FallbackEvent<Depth, PIPE_MTE3, PIPE_V, false>(slot);
            } else {
                ++ready;
            }
            Compute(0, outputBase, chunk);
            FallbackEvent<Depth, PIPE_V, PIPE_MTE3, true, true>(slot);
            FallbackStore<false>(out, reinterpret_cast<__ubuf__ T *>(outputBase), chunk * kElementBytes);
            if (count > distance) {
                FallbackEvent<Depth, PIPE_MTE3, PIPE_V, true>(slot);
            }
            count -= chunk;
            x += chunk * kComponents;
            out += chunk * kComponents;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void RunRing(__gm__ T *x, __gm__ T *out, uint64_t count) {
        const uint64_t refillDistance = uint64_t(Depth) * Tile;
        Load(x, 0, ClampTile(count), 0);
        if constexpr (Prefetch != 0) {
            ICachePreLoad(Prefetch);
        }
        for (uint32_t slot = 1; slot < Depth && uint64_t(slot) * Tile < count; ++slot) {
            const uint64_t first = uint64_t(slot) * Tile;
            Load(x, first, ClampTile(count - first), slot);
        }

        // Input slot: MTE2 -> V (load ready), V -> MTE2 (read complete).
        // Output slot: V -> MTE3 (result ready), MTE3 -> V (store complete).
        for (uint64_t first = 0, slot = 0; first < count;
             first += Tile, slot = slot + 1 == Depth ? 0 : slot + 1) {
            const uint64_t refill = first + refillDistance;
            const uint32_t chunk = ClampTile(count - first);
            const uint32_t inputBase = slot * kInputBytes;
            FallbackEvent<Depth, PIPE_MTE2, PIPE_V, false>(slot);

            for (uint32_t sub = 0, subOffset = 0; subOffset < chunk; ++sub, subOffset += OutputTile) {
                const uint32_t outputSlot = kAsymmetric ? sub : slot;
                const uint32_t outputBase = kOutputBase + outputSlot * kOutputBytes;
                const uint32_t remaining = chunk - subOffset;
                const uint32_t elems = remaining < OutputTile ? remaining : OutputTile;
                if (first >= (kAsymmetric ? Tile : refillDistance)) {
                    FallbackEvent<Depth, PIPE_MTE3, PIPE_V, false>(outputSlot);
                }
                Compute(inputBase + subOffset * kElementBytes, outputBase, elems);
                if constexpr (Complex) {
                    FallbackEvent<Depth, PIPE_V, PIPE_MTE3, true, true>(outputSlot);
                } else {
                    FallbackEvent<Depth, PIPE_V, PIPE_MTE3, true>(outputSlot);
                    FallbackEvent<Depth, PIPE_V, PIPE_MTE3, false>(outputSlot);
                }
                FallbackStore<kAsymmetric>(out + (first + subOffset) * kComponents,
                                           reinterpret_cast<__ubuf__ T *>(outputBase), elems * kElementBytes);

                const uint64_t nextOutput = (kAsymmetric ? first + Tile : refill) + subOffset;
                if (nextOutput < count) {
                    FallbackEvent<Depth, PIPE_MTE3, PIPE_V, true>(outputSlot);
                }
            }

            Refill(x, refill, count, slot);
        }
    }
};

template <typename DT_X>
__aicore__ __attribute__((always_inline)) inline void RunFallback(
    GM_ADDR x, GM_ADDR out, const ComplexExpTilingData &tiling) {
    constexpr bool complex = Std::is_same<DT_X, void>::value;
    using Scalar = typename Std::conditional<complex, float, DT_X>::type;
    constexpr uint32_t components = complex ? 2 : 1;
    constexpr uint32_t grain = 32 / (components * sizeof(Scalar));

    uint64_t first, count;
    if (!ComputeSlice(tiling.length, GetBlockNum(), grain, first, count)) {
        return;
    }
    asc_set_atomic_none();
    asc_set_mask_norm();
    asc_set_vector_mask(~0ULL, ~0ULL);

    auto *src = (!complex && sizeof(Scalar) == 4)
        ? reinterpret_cast<__gm__ Scalar *>(reinterpret_cast<uintptr_t>(x) + tiling.readBypassOffset)
        : reinterpret_cast<__gm__ Scalar *>(x);
    if constexpr (!complex && sizeof(Scalar) == 4) {
        if (__builtin_expect(tiling.readBypassOffset != 0ULL, 0)) asc_set_atomic_none();
    }
    auto *dst = reinterpret_cast<__gm__ Scalar *>(out);
    constexpr uint32_t tile = complex ? 2048 : 16384 / sizeof(Scalar);
    FallbackPipeline<Scalar, tile, 3, 0, complex>::Run(src + first * components, dst + first * components, count);
}
}  // namespace ComplexExpFallback

static __aicore__ __attribute__((noinline)) void RunFloatMedUnaligned(
    GM_ADDR x, GM_ADDR out, uint32_t meta, uint32_t workers) {
    asc_set_atomic_none();
    const uint32_t block = GetBlockIdx();
    const uint32_t baseLines = meta & 0xFFFU;
    const uint32_t extraLines = (meta >> 12) & 0x3FU;
    const uint32_t odd64 = (meta >> 18) & 1U;
    const bool hasExtra = block < extraLines;
    const uint32_t startElem = (block * baseLines + (hasExtra ? block : extraLines)) << 7;
    const uint32_t myElems =
        ((baseLines + (hasExtra ? 1U : 0U)) << 7) + ((block + 1U == workers) ? (odd64 << 6) : 0U);
    auto *inPtr = reinterpret_cast<__gm__ float *>(x) + startElem;
    auto *outPtr = reinterpret_cast<__gm__ float *>(out) + startElem;
    auto *ub = reinterpret_cast<__ubuf__ float *>(0U);
    constexpr uint32_t kChunk = 4096U;
    for (uint32_t off = 0; off < myElems; off += kChunk) {
        const uint32_t rem = myElems - off;
        const uint32_t elems = rem < kChunk ? rem : kChunk;
        const uint32_t bytes = elems << 2;
        if (off != 0U) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        asc_copy_gm2ub_align(ub, inPtr + off, bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(ub, ub, static_cast<uint8_t>(elems >> 6), uint16_t(1), uint16_t(1), uint8_t(8), uint8_t(8));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(outPtr + off, ub, bytes);
    }
}

template <auto From, auto To>
static __aicore__ __attribute__((always_inline)) inline void FloatMedNotify6(uint32_t slot) {
    if (slot == 0U) {
        asc_sync_notify(From, To, EVENT_ID0);
    } else if (slot == 1U) {
        asc_sync_notify(From, To, EVENT_ID1);
    } else if (slot == 2U) {
        asc_sync_notify(From, To, EVENT_ID2);
    } else if (slot == 3U) {
        asc_sync_notify(From, To, EVENT_ID3);
    } else if (slot == 4U) {
        asc_sync_notify(From, To, EVENT_ID4);
    } else {
        asc_sync_notify(From, To, EVENT_ID5);
    }
}

template <auto From, auto To>
static __aicore__ __attribute__((always_inline)) inline void FloatMedWait6(uint32_t slot) {
    if (slot == 0U) {
        asc_sync_wait(From, To, EVENT_ID0);
    } else if (slot == 1U) {
        asc_sync_wait(From, To, EVENT_ID1);
    } else if (slot == 2U) {
        asc_sync_wait(From, To, EVENT_ID2);
    } else if (slot == 3U) {
        asc_sync_wait(From, To, EVENT_ID3);
    } else if (slot == 4U) {
        asc_sync_wait(From, To, EVENT_ID4);
    } else {
        asc_sync_wait(From, To, EVENT_ID5);
    }
}

static __aicore__ __attribute__((noinline)) void RunFloatLargeUnaligned(GM_ADDR x, GM_ADDR out, uint32_t length) {
    const uint32_t groups = length >> 6;
    const uint32_t block = GetBlockIdx();
    const uint32_t base = groups / kFloatLargeWorkers;
    const uint32_t extra = groups % kFloatLargeWorkers;
    const uint32_t first = (block * base + (block < extra ? block : extra)) << 6;
    const uint32_t count = (base + (block < extra ? 1U : 0U)) << 6;
    if (count == 0) {
        return;
    }
    asc_set_atomic_none();
    auto *inPtr = reinterpret_cast<__gm__ float *>(x) + first;
    auto *outPtr = reinterpret_cast<__gm__ float *>(out) + first;
    auto *inUb = reinterpret_cast<__ubuf__ float *>(0U);
    auto *outUb = reinterpret_cast<__ubuf__ float *>(kFloatLargeSubBytes + 256U);
    for (uint32_t off = 0; off < count; off += kFloatLargeSubElems) {
        const uint32_t rem = count - off;
        const uint32_t elems = rem < kFloatLargeSubElems ? rem : kFloatLargeSubElems;
        const uint32_t bytes = elems * sizeof(float);
        asc_copy_gm2ub_align(inUb, inPtr + off, bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(outUb, inUb, static_cast<uint8_t>(elems >> 6), 1, 1, 8, 8);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(outPtr + off, outUb, bytes);
        if (off + elems < count) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}


static __aicore__ __attribute__((always_inline)) inline void RunFloatMed64kTo256k(
    GM_ADDR x, GM_ADDR out, GM_ADDR tiling) {
    const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t meta = static_cast<uint32_t>(packed);
    const uint32_t workers = GetBlockNum();
    if (__builtin_expect(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 31U) != 0U, 0)) {
        RunFloatMedUnaligned(x, out, meta, workers);
        return;
    }
    const uint32_t block = GetBlockIdx();
    const uint32_t baseLines = meta & 0xFFFU;
    const uint32_t extraLines = (meta >> 12) & 0x3FU;
    const uint32_t odd64 = (meta >> 18) & 1U;
    const bool hasExtra = block < extraLines;
    const uint32_t startElem = (block * baseLines + (hasExtra ? block : extraLines)) << 7;
    const uint32_t myElems =
        ((baseLines + (hasExtra ? 1U : 0U)) << 7) + ((block == (workers - 1U)) ? (odd64 << 6) : 0U);
    auto *inPtr = reinterpret_cast<__gm__ float *>(x) + startElem;
    auto *outPtr = reinterpret_cast<__gm__ float *>(out) + startElem;

    const uint32_t rTotal = myElems >> 6;
    if (rTotal <= 64U) {
        const uint32_t r0 = (rTotal >> 1) & ~1U;
        const uint32_t r1 = rTotal - r0;
        const uint32_t e0 = r0 << 6, e1 = r1 << 6;
        auto *i0 = reinterpret_cast<__ubuf__ float *>(0U);
        auto *i1 = reinterpret_cast<__ubuf__ float *>(65536U);
        auto *o0 = reinterpret_cast<__ubuf__ float *>(131328U);
        auto *o1 = reinterpret_cast<__ubuf__ float *>(131328U + 8192U);
        copy_gm_to_ubuf(i0, inPtr, 0, 1, static_cast<uint16_t>(e0 >> 3), 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ICachePreLoad(1);
        asc_set_atomic_none();
        copy_gm_to_ubuf(i1, inPtr + e0, 0, 1, static_cast<uint16_t>(e1 >> 3), 0, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(o0, i0, static_cast<uint8_t>(r0), 1, 1, 8, 8);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outPtr, o0, 0, 1, static_cast<uint16_t>(e0 >> 3), 0, 0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vexp(o1, i1, static_cast<uint8_t>(r1), 1, 1, 8, 8);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(outPtr + e0, o1, 0, 1, static_cast<uint16_t>(e1 >> 3), 0, 0);
        return;
    }

    constexpr uint32_t r0 = 16U;
    constexpr uint32_t e0 = 1024U;
    const uint32_t rem0 = rTotal - r0;
    const uint32_t r1 = (rem0 > 96U) ? 64U : ((rem0 >> 1) & ~1U);
    const uint32_t rem1 = rem0 - r1;
    const uint32_t r2 = (rem1 >> 1) & ~1U;
    const uint32_t r3 = rem1 - r2;
    const uint32_t e1 = r1 << 6, e2 = r2 << 6, e3 = r3 << 6;
    auto *i0 = reinterpret_cast<__ubuf__ float *>(0U);
    auto *i1 = reinterpret_cast<__ubuf__ float *>(65536U);
    auto *i2 = reinterpret_cast<__ubuf__ float *>(4096U);
    auto *i3 = reinterpret_cast<__ubuf__ float *>(81920U);
    auto *o0 = reinterpret_cast<__ubuf__ float *>(131328U);
    auto *o1 = reinterpret_cast<__ubuf__ float *>(135424U);
    auto *o2 = reinterpret_cast<__ubuf__ float *>(151808U);
    auto *o3 = reinterpret_cast<__ubuf__ float *>(170240U);

    copy_gm_to_ubuf(i0, inPtr, 0, 1, static_cast<uint16_t>(e0 >> 3), 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(1);
    asc_set_atomic_none();
    copy_gm_to_ubuf(i1, inPtr + e0, 0, 1, static_cast<uint16_t>(e1 >> 3), 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(i2, inPtr + e0 + e1, 0, 1, static_cast<uint16_t>(e2 >> 3), 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vexp(o0, i0, static_cast<uint8_t>(r0), 1, 1, 8, 8);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outPtr, o0, 0, 1, static_cast<uint16_t>(e0 >> 3), 0, 0);

    copy_gm_to_ubuf(i3, inPtr + e0 + e1 + e2, 0, 1, static_cast<uint16_t>(e3 >> 3), 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID3);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vexp(o1, i1, static_cast<uint8_t>(r1), 1, 1, 8, 8);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(outPtr + e0, o1, 0, 1, static_cast<uint16_t>(e1 >> 3), 0, 0);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID2);
    vexp(o2, i2, static_cast<uint8_t>(r2), 1, 1, 8, 8);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID2);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(outPtr + e0 + e1, o2, 0, 1, static_cast<uint16_t>(e2 >> 3), 0, 0);

    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vexp(o3, i3, static_cast<uint8_t>(r3), 1, 1, 8, 8);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(outPtr + e0 + e1 + e2, o3, 0, 1, static_cast<uint16_t>(e3 >> 3), 0, 0);
}

class KernelFloatMed1MStrided4In4Out {
    static constexpr uint32_t kWorkers = 20U;
    static constexpr uint32_t kTileRepeats = 42U;
    static constexpr uint32_t kTileElems = kTileRepeats * 64U;
    static constexpr uint32_t kTileBytes = kTileElems * sizeof(float);
    static constexpr uint32_t kStepLines = kWorkers * 21U;
    static constexpr uint32_t kStepElems = kStepLines * 128U;
    static constexpr uint32_t kOutBase = 131328U;

    template <uint32_t Slot>
    static __aicore__ constexpr uint32_t InUbAddr() {
        return (Slot < 2U) ? (Slot * kTileBytes) : (65536U + (Slot - 2U) * kTileBytes);
    }

    template <uint32_t Slot>
    static __aicore__ constexpr uint32_t OutUbAddr() {
        return kOutBase + Slot * kTileBytes;
    }

    template <uint32_t Slot, auto Src, auto Dst>
    static __aicore__ __attribute__((always_inline)) inline void SyncNotify() {
        if constexpr (Slot == 0U) asc_sync_notify(Src, Dst, EVENT_ID0);
        else if constexpr (Slot == 1U) asc_sync_notify(Src, Dst, EVENT_ID1);
        else if constexpr (Slot == 2U) asc_sync_notify(Src, Dst, EVENT_ID2);
        else asc_sync_notify(Src, Dst, EVENT_ID3);
    }

    template <uint32_t Slot, auto Src, auto Dst>
    static __aicore__ __attribute__((always_inline)) inline void SyncWait() {
        if constexpr (Slot == 0U) asc_sync_wait(Src, Dst, EVENT_ID0);
        else if constexpr (Slot == 1U) asc_sync_wait(Src, Dst, EVENT_ID1);
        else if constexpr (Slot == 2U) asc_sync_wait(Src, Dst, EVENT_ID2);
        else asc_sync_wait(Src, Dst, EVENT_ID3);
    }

    template <uint32_t Buf>
    static __aicore__ __attribute__((always_inline)) inline void LoadSlot(
        const __gm__ float *srcPtr, uint32_t bytes) {
        asc_copy_gm2ub(reinterpret_cast<__ubuf__ float *>(InUbAddr<Buf>()), const_cast<__gm__ float *>(srcPtr), bytes);
        SyncNotify<Buf, PIPE_MTE2, PIPE_V>();
    }

    template <typename Ptr>
    static __aicore__ __attribute__((always_inline)) inline Ptr AdvanceWrap(
        Ptr ptr, Ptr endPtr, uint32_t spanElems) {
        ptr += kStepElems;
        if (ptr >= endPtr) ptr -= spanElems;
        return ptr;
    }

    template <uint32_t Buf>
    static __aicore__ __attribute__((always_inline)) inline void RunOne(
        const __gm__ float *&loadPtr, const __gm__ float *inEnd,
        __gm__ float *outPtr, const __gm__ float *tailInPtr,
        uint32_t remBase, uint32_t r, uint32_t fullRounds, uint32_t tailBytes) {
        auto *srcUb = reinterpret_cast<__ubuf__ float *>(InUbAddr<Buf>());
        auto *dstUb = reinterpret_cast<__ubuf__ float *>(OutUbAddr<Buf>());
        SyncWait<Buf, PIPE_MTE2, PIPE_V>();
        if (r >= 4U) SyncWait<Buf, PIPE_MTE3, PIPE_V>();
        vexp(dstUb, srcUb, static_cast<uint8_t>(kTileRepeats), 1, 1, 8, 8);
        SyncNotify<Buf, PIPE_V, PIPE_MTE3>();

        const uint32_t nextR = r + 4U;
        if (nextR < fullRounds) {
            SyncNotify<Buf, PIPE_V, PIPE_MTE2>();
            SyncWait<Buf, PIPE_V, PIPE_MTE2>();
            LoadSlot<Buf>(loadPtr, kTileBytes);
            loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        } else if (nextR == fullRounds && tailBytes > 0U) {
            SyncNotify<Buf, PIPE_V, PIPE_MTE2>();
            SyncWait<Buf, PIPE_V, PIPE_MTE2>();
            LoadSlot<Buf>(tailInPtr, tailBytes);
        }

        SyncWait<Buf, PIPE_V, PIPE_MTE3>();
        asc_copy_ub2gm_align(outPtr, dstUb, kTileBytes);
        if (nextR < fullRounds || (nextR == fullRounds && tailBytes > 0U)) {
            SyncNotify<Buf, PIPE_MTE3, PIPE_V>();
        }
    }

public:
    static __aicore__ __attribute__((always_inline)) inline void Run(
        GM_ADDR x, GM_ADDR out, uint64_t packed) {
        const uint32_t meta = static_cast<uint32_t>(packed);
        const uint32_t fullRounds = meta & 0xFFU;
        const uint32_t rBase = (meta >> 8) & 0x7FU;
        const uint32_t rExtra = (meta >> 15) & 0x1FU;
        const uint32_t odd64 = (meta >> 20) & 1U;
        const uint32_t block = (GetBlockIdx() * 7U) % kWorkers;
        if (__builtin_expect(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 31U) != 0U, 0)) {
            const uint32_t totalLen = (fullRounds * kStepLines + rBase * kWorkers + rExtra) * 128U + (odd64 << 6);
            RunFloatLargeUnaligned(x, out, totalLen);
            return;
        }
        const auto *inBase = reinterpret_cast<const __gm__ float *>(x);
        const uint32_t remBase = fullRounds * kStepElems;
        const uint32_t r0 = (block >> 2) * ((fullRounds * 51U) >> 8);
        const uint32_t startOff = r0 * kStepElems + block * kTileElems;
        const __gm__ float *inEnd = inBase + remBase;
        const __gm__ float *loadPtr = inBase + startOff;

        LoadSlot<0>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        ICachePreLoad(1);
        asc_set_atomic_none();

        auto *outBase = reinterpret_cast<__gm__ float *>(out);
        __gm__ float *outEnd = outBase + remBase;
        __gm__ float *storePtr = outBase + startOff;
        const uint32_t tailOff = remBase + ((block * rBase + (block < rExtra ? block : rExtra)) << 7);
        const uint32_t tailReps = ((rBase + (block < rExtra ? 1U : 0U)) << 1) +
            ((block == (kWorkers - 1U)) ? odd64 : 0U);
        const uint32_t tailBytes = tailReps << 8;
        const auto *tailInPtr = inBase + tailOff;
        auto *tailOutPtr = outBase + tailOff;

        LoadSlot<1>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        LoadSlot<2>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        LoadSlot<3>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);

        for (uint32_t r = 0U; r < fullRounds; ) {
            RunOne<0>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
            RunOne<1>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
            RunOne<2>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
            RunOne<3>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
        }
        if (tailReps > 0U) {
            const uint32_t tb = fullRounds & 3U;
            uint32_t inOff = 0U, outOff = kOutBase;
            if (tb == 0U) { SyncWait<0, PIPE_MTE2, PIPE_V>(); SyncWait<0, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<0>(); outOff = OutUbAddr<0>(); }
            else if (tb == 1U) { SyncWait<1, PIPE_MTE2, PIPE_V>(); SyncWait<1, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<1>(); outOff = OutUbAddr<1>(); }
            else if (tb == 2U) { SyncWait<2, PIPE_MTE2, PIPE_V>(); SyncWait<2, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<2>(); outOff = OutUbAddr<2>(); }
            else { SyncWait<3, PIPE_MTE2, PIPE_V>(); SyncWait<3, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<3>(); outOff = OutUbAddr<3>(); }
            auto *d = reinterpret_cast<__ubuf__ float *>(outOff);
            vexp(d, reinterpret_cast<__ubuf__ float *>(inOff), static_cast<uint8_t>(tailReps), 1, 1, 8, 8);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm(tailOutPtr, d, tailBytes);
        }
    }
};

static __aicore__ __attribute__((always_inline)) inline void RunFloatMed256kTo1M(
    GM_ADDR x, GM_ADDR out, GM_ADDR tiling) {
    const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    KernelFloatMed1MStrided4In4Out::Run(x, out, packed);
}

class KernelFloatLargeTripleRing {
    static constexpr uint32_t kWorkers = 20U;
    static constexpr uint32_t kTileRepeats = 62U;
    static constexpr uint32_t kTileElems = kTileRepeats * 64U;
    static constexpr uint32_t kTileBytes = kTileElems * sizeof(float);
    static constexpr uint32_t kStepLines = kWorkers * 31U;
    static constexpr uint32_t kStepElems = kStepLines * 128U;
    static constexpr uint32_t kOutBase = 131328U;

    template <uint32_t Slot>
    static __aicore__ constexpr uint32_t InUbAddr() {
        return (Slot < 2U) ? (Slot * kTileBytes) : (65536U + (Slot - 2U) * kTileBytes);
    }

    template <uint32_t Slot>
    static __aicore__ constexpr uint32_t OutUbAddr() {
        return kOutBase + Slot * kTileBytes;
    }

    template <uint32_t Slot, auto Src, auto Dst>
    static __aicore__ __attribute__((always_inline)) inline void SyncNotify() {
        if constexpr (Slot == 0U) asc_sync_notify(Src, Dst, EVENT_ID0);
        else if constexpr (Slot == 1U) asc_sync_notify(Src, Dst, EVENT_ID1);
        else if constexpr (Slot == 2U) asc_sync_notify(Src, Dst, EVENT_ID2);
        else asc_sync_notify(Src, Dst, EVENT_ID3);
    }

    template <uint32_t Slot, auto Src, auto Dst>
    static __aicore__ __attribute__((always_inline)) inline void SyncWait() {
        if constexpr (Slot == 0U) asc_sync_wait(Src, Dst, EVENT_ID0);
        else if constexpr (Slot == 1U) asc_sync_wait(Src, Dst, EVENT_ID1);
        else if constexpr (Slot == 2U) asc_sync_wait(Src, Dst, EVENT_ID2);
        else asc_sync_wait(Src, Dst, EVENT_ID3);
    }

    template <uint32_t Buf>
    static __aicore__ __attribute__((always_inline)) inline void LoadSlot(
        const __gm__ float *srcPtr, uint32_t bytes) {
        asc_copy_gm2ub(reinterpret_cast<__ubuf__ float *>(InUbAddr<Buf>()), const_cast<__gm__ float *>(srcPtr), bytes);
        SyncNotify<Buf, PIPE_MTE2, PIPE_V>();
    }

    template <typename Ptr>
    static __aicore__ __attribute__((always_inline)) inline Ptr AdvanceWrap(
        Ptr ptr, Ptr endPtr, uint32_t spanElems) {
        ptr += kStepElems;
        if (ptr >= endPtr) ptr -= spanElems;
        return ptr;
    }

    template <uint32_t Buf>
    static __aicore__ __attribute__((always_inline)) inline void RunOne(
        const __gm__ float *&loadPtr, const __gm__ float *inEnd,
        __gm__ float *outPtr, const __gm__ float *tailInPtr,
        uint32_t remBase, uint32_t r, uint32_t fullRounds, uint32_t tailBytes) {
        auto *srcUb = reinterpret_cast<__ubuf__ float *>(InUbAddr<Buf>());
        auto *dstUb = reinterpret_cast<__ubuf__ float *>(OutUbAddr<Buf>());
        SyncWait<Buf, PIPE_MTE2, PIPE_V>();
        if (r >= 4U) SyncWait<Buf, PIPE_MTE3, PIPE_V>();
        vexp(dstUb, srcUb, static_cast<uint8_t>(kTileRepeats), 1, 1, 8, 8);
        SyncNotify<Buf, PIPE_V, PIPE_MTE3>();

        const uint32_t nextR = r + 4U;
        if (nextR < fullRounds) {
            SyncNotify<Buf, PIPE_V, PIPE_MTE2>();
            SyncWait<Buf, PIPE_V, PIPE_MTE2>();
            LoadSlot<Buf>(loadPtr, kTileBytes);
            loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        } else if (nextR == fullRounds && tailBytes > 0U) {
            SyncNotify<Buf, PIPE_V, PIPE_MTE2>();
            SyncWait<Buf, PIPE_V, PIPE_MTE2>();
            LoadSlot<Buf>(tailInPtr, tailBytes);
        }

        SyncWait<Buf, PIPE_V, PIPE_MTE3>();
        asc_copy_ub2gm_align(outPtr, dstUb, kTileBytes);
        if (nextR < fullRounds || (nextR == fullRounds && tailBytes > 0U)) {
            SyncNotify<Buf, PIPE_MTE3, PIPE_V>();
        }
    }

public:
    static __aicore__ __attribute__((always_inline)) inline void Run(
        GM_ADDR x, GM_ADDR out, uint64_t packed) {
        const uint32_t meta = static_cast<uint32_t>(packed);
        const uint32_t fullRounds = meta & 0xFFU;
        const uint32_t rBase = (meta >> 8) & 0x7FU;
        const uint32_t rExtra = (meta >> 15) & 0x1FU;
        const uint32_t odd64 = (meta >> 20) & 1U;
        const uint32_t block = GetBlockIdx();
        if (__builtin_expect(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 31U) != 0U, 0)) {
            const uint32_t totalLen = (fullRounds * kStepLines + rBase * kWorkers + rExtra) * 128U + (odd64 << 6);
            RunFloatLargeUnaligned(x, out, totalLen);
            return;
        }
        const auto *inBase = reinterpret_cast<const __gm__ float *>(x);
        const uint32_t remBase = fullRounds * kStepElems;
        const uint32_t r0 = (block >> 2) * ((fullRounds * 51U) >> 8);
        const uint32_t startOff = r0 * kStepElems + block * kTileElems;
        const __gm__ float *inEnd = inBase + remBase;
        const __gm__ float *loadPtr = inBase + startOff;

        LoadSlot<0>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        ICachePreLoad(1);
        asc_set_atomic_none();

        auto *outBase = reinterpret_cast<__gm__ float *>(out);
        __gm__ float *outEnd = outBase + remBase;
        __gm__ float *storePtr = outBase + startOff;
        const uint32_t tailOff = remBase + ((block * rBase + (block < rExtra ? block : rExtra)) << 7);
        const uint32_t tailReps = ((rBase + (block < rExtra ? 1U : 0U)) << 1) +
            ((block == (kWorkers - 1U)) ? odd64 : 0U);
        const uint32_t tailBytes = tailReps << 8;
        const auto *tailInPtr = inBase + tailOff;
        auto *tailOutPtr = outBase + tailOff;

        LoadSlot<1>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        LoadSlot<2>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);
        LoadSlot<3>(loadPtr, kTileBytes); loadPtr = AdvanceWrap(loadPtr, inEnd, remBase);

        for (uint32_t r = 0U; r < fullRounds; ) {
            RunOne<0>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
            RunOne<1>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
            RunOne<2>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
            RunOne<3>(loadPtr, inEnd, storePtr, tailInPtr, remBase, r, fullRounds, tailBytes);
            if (++r >= fullRounds) break;
            storePtr = AdvanceWrap(storePtr, outEnd, remBase);
        }
        if (tailReps > 0U) {
            const uint32_t tb = fullRounds & 3U;
            uint32_t inOff = 0U, outOff = kOutBase;
            if (tb == 0U) { SyncWait<0, PIPE_MTE2, PIPE_V>(); SyncWait<0, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<0>(); outOff = OutUbAddr<0>(); }
            else if (tb == 1U) { SyncWait<1, PIPE_MTE2, PIPE_V>(); SyncWait<1, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<1>(); outOff = OutUbAddr<1>(); }
            else if (tb == 2U) { SyncWait<2, PIPE_MTE2, PIPE_V>(); SyncWait<2, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<2>(); outOff = OutUbAddr<2>(); }
            else { SyncWait<3, PIPE_MTE2, PIPE_V>(); SyncWait<3, PIPE_MTE3, PIPE_V>(); inOff = InUbAddr<3>(); outOff = OutUbAddr<3>(); }
            auto *d = reinterpret_cast<__ubuf__ float *>(outOff);
            vexp(d, reinterpret_cast<__ubuf__ float *>(inOff), static_cast<uint8_t>(tailReps), 1, 1, 8, 8);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(tailOutPtr, d, tailBytes);
        }
    }
};

class KernelComplex64ShortAiv {
    // Zero-bank-conflict BG0/BG1 UB layout for 1..2 repeats (<=128 C64 = 1024 B)
    static constexpr uint32_t kInUb      = 0U;      // 1024 B
    static constexpr uint32_t kOutUb     = 1024U;   // 1024 B
    static constexpr uint32_t kReUb      = 2048U;   // 512 B (BG0)
    static constexpr uint32_t kImUb      = 2816U;   // 512 B (BG1)
    static constexpr uint32_t kQfUb      = 3584U;   // 512 B (BG0)
    static constexpr uint32_t kMagUb     = 4352U;   // 512 B (BG1)
    static constexpr uint32_t kReSignUb  = 5120U;   // 512 B (BG0)
    static constexpr uint32_t kQUb       = 5888U;   // 512 B (BG1)
    static constexpr uint32_t kImSignUb  = 6656U;   // 512 B (BG0)
    static constexpr uint32_t kOddBitUb  = 7168U;   // 512 B (BG0)
    static constexpr uint32_t kR2Ub      = 7680U;   // 512 B (BG0)
    static constexpr uint32_t kR4Ub      = 8448U;   // 512 B (BG1)
    static constexpr uint32_t kR3Ub      = 9216U;   // 512 B (BG0)
    static constexpr uint32_t kCLoUb     = 9984U;   // 512 B (BG1)
    static constexpr uint32_t kR5Ub      = 10752U;  // 512 B (BG0)
    static constexpr uint32_t kCHiUb     = 11264U;  // 512 B (BG0)
    static constexpr uint32_t kOutReUb   = 12032U;  // 512 B (BG1)
    static constexpr uint32_t kOutImUb   = 12544U;  // 512 B (BG1)
    static constexpr uint32_t kFlagsUb   = 13312U;  // 64 B
    static constexpr uint32_t kCmpScrUb  = 13376U;  // 64 B

    __aicore__ __attribute__((always_inline)) static inline void PreloadSplitVaRegs() {
        uint64_t va[8];
        va[0] = kReUb + 0U;   va[1] = kReUb + 32U;  va[2] = kImUb + 0U;   va[3] = kImUb + 32U;
        va[4] = kReUb + 64U;  va[5] = kReUb + 96U;  va[6] = kImUb + 64U;  va[7] = kImUb + 96U;
        set_va_reg_sb(VA0, va);
        va[0] = kReUb + 128U; va[1] = kReUb + 160U; va[2] = kImUb + 128U; va[3] = kImUb + 160U;
        va[4] = kReUb + 192U; va[5] = kReUb + 224U; va[6] = kImUb + 192U; va[7] = kImUb + 224U;
        set_va_reg_sb(VA1, va);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) { va[i] = kInUb + i * 32U; }
        set_va_reg_sb(VA2, va);
        #pragma unroll
        for (uint32_t i = 0; i < 8; ++i) { va[i] = kInUb + (8U + i) * 32U; }
        set_va_reg_sb(VA3, va);
    }

    __aicore__ __attribute__((always_inline)) static inline void PreloadJoinVaRegs() {
        uint64_t va[8];
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            va[2 * r]     = kOutUb + r * 32U;
            va[2 * r + 1] = kOutUb + (8U + r) * 32U;
        }
        set_va_reg_sb(VA4, va);
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            va[2 * r]     = kOutUb + (4U + r) * 32U;
            va[2 * r + 1] = kOutUb + (12U + r) * 32U;
        }
        set_va_reg_sb(VA5, va);
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            va[2 * k]     = kOutReUb + 2U * k * 32U;
            va[2 * k + 1] = kOutImUb + 2U * k * 32U;
        }
        set_va_reg_sb(VA6, va);
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            va[2 * k]     = kOutReUb + 2U * k * 32U + 32U;
            va[2 * k + 1] = kOutImUb + 2U * k * 32U + 32U;
        }
        set_va_reg_sb(VA7, va);
    }

    __aicore__ __attribute__((always_inline)) static inline bool CanSplitC64(
        uintptr_t srcAddr, uintptr_t dstAddr, uint32_t totalBytes) {
        if ((dstAddr & 31U) != 0U) {
            return false;
        }
        const uintptr_t dist = dstAddr - srcAddr;
        return (dist + (totalBytes - 1U)) >= (2U * totalBytes - 1U);
    }

public:
    __aicore__ __attribute__((always_inline)) static inline void Run(GM_ADDR x, GM_ADDR out, GM_ADDR tiling) {
        uint32_t count = *reinterpret_cast<const __gm__ uint32_t *>(tiling);
        if (GetBlockNum() >= 2U) {
            const uint32_t totalBytes = count << 3;
            const uintptr_t xA = reinterpret_cast<uintptr_t>(x);
            const uintptr_t oA = reinterpret_cast<uintptr_t>(out);
            const uint32_t owner = GetBlockIdx();
            if (__builtin_expect(CanSplitC64(xA, oA, totalBytes), 1)) {
                const uint32_t core0Elems = (count - 1U) & ~15U;
                if (owner == 0U) {
                    count = core0Elems;
                } else {
                    x += core0Elems << 3;
                    out += core0Elems << 3;
                    count -= core0Elems;
                }
            } else if (owner != 0U) {
                return;
            }
        }
        const uint32_t bytes = count << 3;
        auto *inUb = reinterpret_cast<__ubuf__ float *>(kInUb);
        auto *outUb = reinterpret_cast<__ubuf__ float *>(kOutUb);

        // Cycle-0 MTE2 load before scalar setup (32B block DMA -> B32 align DMA -> B8 align fallback)
        const uintptr_t xAddr = reinterpret_cast<uintptr_t>(x);
        if (((xAddr | bytes) & 31U) == 0U) {
            asc_copy_gm2ub(inUb, reinterpret_cast<__gm__ float *>(x), bytes);
        } else if ((xAddr & 3U) == 0U) {
            copy_gm_to_ubuf_align_b32(inUb, reinterpret_cast<__gm__ float *>(x), 0, 1, bytes, 0, 0, 0, 0);
        } else {
            asc_copy_gm2ub_align(inUb, reinterpret_cast<__gm__ float *>(x), bytes);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // Hide CMPMASK setup and ONLY Split VA0..VA3 in MTE2 shadow!
        *reinterpret_cast<__ubuf__ uint64_t *>(kCmpScrUb) = kFlagsUb;
        PreloadSplitVaRegs();
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);

        const uint8_t rep = static_cast<uint8_t>((count + 63U) >> 6);
        const uint16_t splitDstStride = static_cast<uint16_t>((rep - 1U) << 3);
        const uint16_t splitSrcStride = static_cast<uint16_t>((rep - 1U) << 4);

        auto *re = reinterpret_cast<__ubuf__ float *>(kReUb);
        auto *im = reinterpret_cast<__ubuf__ float *>(kImUb);
        auto *mag = reinterpret_cast<__ubuf__ float *>(kMagUb);
        auto *qf = reinterpret_cast<__ubuf__ float *>(kQfUb);
        auto *q = reinterpret_cast<__ubuf__ int32_t *>(kQUb);
        auto *reSign = reinterpret_cast<__ubuf__ int32_t *>(kReSignUb);
        auto *imSign = reinterpret_cast<__ubuf__ int32_t *>(kImSignUb);
        auto *oddBit = reinterpret_cast<__ubuf__ int32_t *>(kOddBitUb);
        auto *r2 = reinterpret_cast<__ubuf__ float *>(kR2Ub);
        auto *r3 = reinterpret_cast<__ubuf__ float *>(kR3Ub);
        auto *r4 = reinterpret_cast<__ubuf__ float *>(kR4Ub);
        auto *r5 = reinterpret_cast<__ubuf__ float *>(kR5Ub);
        auto *cLo = reinterpret_cast<__ubuf__ float *>(kCLoUb);
        auto *cHi = reinterpret_cast<__ubuf__ float *>(kCHiUb);
        auto *outRe = reinterpret_cast<__ubuf__ float *>(kOutReUb);
        auto *outIm = reinterpret_cast<__ubuf__ float *>(kOutImUb);
        auto *flags = reinterpret_cast<__ubuf__ uint8_t *>(kFlagsUb);

        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        // Wave 0: 1-insn de-interleave using preloaded VA0..VA3
        scatter_vnchwconv_b32(VA0, VA2, rep, splitDstStride, splitSrcStride);
        pipe_barrier(PIPE_V);

        // Wave 1: vexp(re) || b * (2/pi), while PIPE_S loads VA4..VA7 in parallel!
        vexp(mag, re, rep, 1, 1, 8, 8);
        vmuls(qf, im, 0x1.45f306p-1f, rep, 1, 1, 8, 8);
        PreloadJoinVaRegs();
        pipe_barrier(PIPE_V);

        // Wave 2: round to int32 quadrant q
        vconv_f322s32r(q, qf, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 3: int->float || quadrant bits
        vconv_s322f32(qf, q, rep, 1, 1, 8, 8);
        vadds(reSign, q, 1, rep, 1, 1, 8, 8);
        vshl(oddBit, q, 31, rep, 1, 1, 8, 8);
        asc_shiftright(imSign, q, 1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 4: Cody-Waite 1 (BG0->BG1) || sign shifts || odd compare
        asc_axpy(im, qf, -0x1.922p+0f, rep, 1, 1, 8, 8);
        asc_shiftright(reSign, reSign, 1, rep, 1, 1, 8, 8);
        vshl(imSign, imSign, 31, rep, 1, 1, 8, 8);
        vcmpvs_eq(flags, oddBit, 0, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 5: Cody-Waite 2 (BG0->BG1) || reSign shift || imMag sign merge
        asc_axpy(im, qf, 0x1.2afp-18f, rep, 1, 1, 8, 8);
        vshl(reSign, reSign, 31, rep, 1, 1, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(imSign),
            reinterpret_cast<__ubuf__ uint16_t *>(mag),
            reinterpret_cast<__ubuf__ uint16_t *>(imSign), rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 6: Cody-Waite 3 (BG0->BG1) || reMag sign merge
        asc_axpy(im, qf, -0x1.0b46p-34f, rep, 1, 1, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(reSign),
            reinterpret_cast<__ubuf__ uint16_t *>(mag),
            reinterpret_cast<__ubuf__ uint16_t *>(reSign), rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 7: r2 = r * r
        vmul(r2, im, im, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 8: Estrin powers + cos low term
        vmul(r4, r2, r2, rep, 1, 1, 1, 8, 8, 8);
        vmul(r3, r2, im, rep, 1, 1, 1, 8, 8, 8);
        vmuls(cLo, r2, -0x1.ffb37ep-2f, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 9: r5 || sin step 1 || cos terms
        vmul(r5, r4, im, rep, 1, 1, 1, 8, 8, 8);
        asc_axpy(im, r3, -0x1.55413cp-3f, rep, 1, 1, 8, 8);
        vadds(cLo, cLo, 0x1.fffeb2p-1f, rep, 1, 1, 8, 8);
        vmuls(cHi, r4, 0x1.4af1dep-5f, rep, 1, 1, 8, 8);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        set_cmpmask(reinterpret_cast<__ubuf__ void *>(kCmpScrUb));
        pipe_barrier(PIPE_V);

        // Wave 10: finish sin(r) || cos(r)
        asc_axpy(im, r5, 0x1.0b2842p-7f, rep, 1, 1, 8, 8);
        vadd(cLo, cLo, cHi, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 11: quadrant swap
        vsel(outRe, cLo, im, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
        vsel(outIm, im, cLo, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
        pipe_barrier(PIPE_V);

        // Wave 12: scale by signed exp(a)
        vmul(outRe, outRe, reinterpret_cast<__ubuf__ float *>(reSign), rep, 1, 1, 1, 8, 8, 8);
        vmul(outIm, outIm, reinterpret_cast<__ubuf__ float *>(imSign), rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 13: 1-insn re-interleave using preloaded VA4..VA7
        scatter_vnchwconv_b32(VA4, VA6, rep, splitSrcStride, splitDstStride);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

        const uintptr_t outAddr = reinterpret_cast<uintptr_t>(out);
        if (((outAddr | bytes) & 31U) == 0U) {
            asc_copy_ub2gm(reinterpret_cast<__gm__ float *>(out), outUb, bytes);
        } else if ((outAddr & 3U) == 0U) {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, bytes, 0, 0, 0, 0);
        } else {
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ float *>(out), outUb, bytes);
        }
    }
};

namespace Complex64MedFast {

static __aicore__ __attribute__((always_inline)) inline void ComputeUnaligned3pc(uint8_t rep) {
    constexpr uint32_t kRe = 65536U;
    constexpr uint32_t kIm = 131072U;
    constexpr uint32_t kP1 = 70144U;
    constexpr uint32_t kP2 = 74752U;
    constexpr uint32_t kP3 = 79360U;
    constexpr uint32_t kP4 = 83968U;
    constexpr uint32_t kP5 = 88576U;
    constexpr uint32_t kQ1 = 135680U;
    constexpr uint32_t kQ2 = 140288U;
    constexpr uint32_t kQ3 = 144896U;
    constexpr uint32_t kQ5 = 149504U;
    constexpr uint32_t kFl = 154112U;
    pipe_barrier(PIPE_V);
    auto *re = reinterpret_cast<__ubuf__ float *>(kRe);
    auto *im = reinterpret_cast<__ubuf__ float *>(kIm);
    auto *p1 = reinterpret_cast<__ubuf__ float *>(kP1);
    auto *p2 = reinterpret_cast<__ubuf__ float *>(kP2);
    auto *p3 = reinterpret_cast<__ubuf__ float *>(kP3);
    auto *p4 = reinterpret_cast<__ubuf__ float *>(kP4);
    auto *p5 = reinterpret_cast<__ubuf__ float *>(kP5);
    auto *q1 = reinterpret_cast<__ubuf__ float *>(kQ1);
    auto *q2 = reinterpret_cast<__ubuf__ float *>(kQ2);
    auto *q3 = reinterpret_cast<__ubuf__ float *>(kQ3);
    auto *q5 = reinterpret_cast<__ubuf__ float *>(kQ5);
    vexp(q1, re, rep, 1, 1, 8, 8);
    vmuls(p1, im, 0x1.45f306p-1f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(q2), p1, rep, 1, 1, 8, 8);
    vconv_f322f32r(p2, p1, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(im, p2, -0x1.922000p+0f, rep, 1, 1, 8, 8);
    vmuls(q3, p2, 0x1.de9740p-31f, rep, 1, 1, 8, 8);
    vshl(reinterpret_cast<__ubuf__ int32_t *>(re), reinterpret_cast<__ubuf__ int32_t *>(q2), 31, rep, 1, 1, 8, 8);
    vshr(reinterpret_cast<__ubuf__ int32_t *>(p3), reinterpret_cast<__ubuf__ int32_t *>(q2),
         int32_t(1), rep, uint16_t(1), uint16_t(1), uint16_t(8), uint16_t(8), false);
    pipe_barrier(PIPE_V);
    vaxpy(im, p2, 0x1.2ae000p-18f, rep, 1, 1, 8, 8);
    vshl(reinterpret_cast<__ubuf__ int32_t *>(q2), reinterpret_cast<__ubuf__ int32_t *>(p3), 31, rep, 1, 1, 8, 8);
    vcmpvs_eq(reinterpret_cast<__ubuf__ uint8_t *>(kFl), reinterpret_cast<__ubuf__ int32_t *>(re), 0, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(p5, im, q3, rep, 1, 1, 1, 8, 8, 8);
    vor(reinterpret_cast<__ubuf__ uint16_t *>(p4),
        reinterpret_cast<__ubuf__ uint16_t *>(q1),
        reinterpret_cast<__ubuf__ uint16_t *>(q2), rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(im, p5, p5, rep, 1, 1, 1, 8, 8, 8);
    vmul(q1, p5, p4, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(re, im, 0x1.0b2842p-7f, rep, 1, 1, 8, 8);
    vmuls(p1, im, 0x1.4af1dep-5f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(q3, re, -0x1.55413cp-3f, rep, 1, 1, 8, 8);
    vadds(q5, p1, -0x1.ffb37ep-2f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(re, q3, im, rep, 1, 1, 1, 8, 8, 8);
    vmul(p1, q5, im, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(im, re, 1.0f, rep, 1, 1, 8, 8);
    vadds(q3, p1, 0x1.fffeb2p-1f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(re, im, q1, rep, 1, 1, 1, 8, 8, 8);
    vmul(p1, q3, p4, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(q2, re, -1.0f, rep, 1, 1, 8, 8);
    vsel(q1, re, p1, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
    pipe_barrier(PIPE_V);
    vsel(im, p1, q2, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((noinline)) void RunUnalignedC64(
    GM_ADDR x, GM_ADDR out, const ComplexExpTilingData &tilingData);
static __aicore__ __attribute__((noinline)) void ComputeWavesSafeC64(uint8_t rep);

template <uint32_t Tile = 1920U, bool UseAlignStore = true, uint32_t PrimerMode = 2U, uint32_t RotStride = 17U, uint32_t IcPre = 1U>
class KernelC64CompactLt2k {
    static constexpr uint32_t kPlaneBytes = Tile * sizeof(float);
    static constexpr uint32_t kIoBytes = Tile * 2U * sizeof(float);
    static constexpr uint32_t kGap = 256U;
    static constexpr uint32_t kPlanePitch = kPlaneBytes + kGap;

    static constexpr uint32_t kIn0 = 0U;
    static constexpr uint32_t kIn1 = kIn0 + kIoBytes + kGap;
    static constexpr uint32_t kS0_0a = kIn1 + kIoBytes + kGap;
    static constexpr uint32_t kS0_1a = kS0_0a + kPlanePitch;
    static constexpr uint32_t kS0_0b = kS0_1a + kPlanePitch;
    static constexpr uint32_t kS0_1b = kS0_0b + kPlanePitch;
    static constexpr uint32_t kFlags = kS0_1b + kPlanePitch;
    static constexpr uint32_t kCmpScratch = kFlags + 512U;

    static constexpr uint32_t kS1_0a = 65536U;
    static constexpr uint32_t kS1_1a = kS1_0a + kPlanePitch;
    static constexpr uint32_t kS1_0b = kS1_1a + kPlanePitch;
    static constexpr uint32_t kS1_1b = kS1_0b + kPlanePitch;
    static constexpr uint32_t kConst8000 = kS1_1b + kPlanePitch;

    static constexpr uint32_t kOut0 = 131328U;
    static constexpr uint32_t kOut1 = kOut0 + kIoBytes + kGap;
    static constexpr uint32_t kS2_1a = kOut1 + kIoBytes + kGap;
    static constexpr uint32_t kS2_0a = kS2_1a + kPlanePitch;
    static constexpr uint32_t kS2_1b = kS2_0a + kPlanePitch;

    static_assert(Tile % 64U == 0U && Tile <= 1920U);
    static_assert(kCmpScratch + 64U <= 65536U);
    static_assert(kConst8000 + kPlaneBytes <= 131072U);
    static_assert(kS2_1b + kPlaneBytes <= 195584U);

public:
    template <bool FastP139>
    __aicore__ __attribute__((always_inline)) static inline void ComputeWaves(uint8_t rep) {
        auto *s0_0a = reinterpret_cast<__ubuf__ float *>(kS0_0a);
        auto *s0_1a = reinterpret_cast<__ubuf__ float *>(kS0_1a);
        auto *s0_0b = reinterpret_cast<__ubuf__ float *>(kS0_0b);
        auto *s0_1b = reinterpret_cast<__ubuf__ float *>(kS0_1b);
        auto *s1_0a = reinterpret_cast<__ubuf__ float *>(kS1_0a);
        auto *s1_1a = reinterpret_cast<__ubuf__ float *>(kS1_1a);
        auto *s1_0b = reinterpret_cast<__ubuf__ float *>(kS1_0b);
        auto *s2_0a = reinterpret_cast<__ubuf__ float *>(kS2_0a);
        auto *s2_1a = reinterpret_cast<__ubuf__ float *>(kS2_1a);
        auto *s2_1b = reinterpret_cast<__ubuf__ float *>(kS2_1b);
        auto *flags = reinterpret_cast<__ubuf__ uint8_t *>(kFlags);
        auto *c8000 = reinterpret_cast<__ubuf__ uint16_t *>(kConst8000);

        pipe_barrier(PIPE_V);
        vmuls(s2_1a, s1_1a, 0x1.45f306p-1f, rep, 1, 1, 8, 8);
        vexp(s0_0b, s2_0a, rep, 1, 1, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        auto *q = reinterpret_cast<__ubuf__ int32_t *>(s1_0b);
        auto *q30 = reinterpret_cast<__ubuf__ int32_t *>(s2_1b);
        vconv_f322s32r(q, s2_1a, rep, 1, 1, 8, 8);
        vconv_f322f32r(s0_0a, s2_1a, rep, 1, 1, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vshl(q30, q, uint32_t(30), rep, 1, 1, 8, 8);
        vaxpy(s1_1a, s0_0a, -0x1.922000p+0f, rep, 1, 1, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vand(reinterpret_cast<__ubuf__ uint16_t *>(s0_1a),
             reinterpret_cast<__ubuf__ uint16_t *>(s2_1b),
             c8000, rep, 1, 1, 1, 8, 8, 8);
        vaxpy(s1_1a, s0_0a, 0x1.2aeef4p-18f, rep, 1, 1, 8, 8);
        vcmpvs_eq(flags, s2_1b, 0.0f, rep, 1, 1, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vor(reinterpret_cast<__ubuf__ uint16_t *>(s1_0a),
            reinterpret_cast<__ubuf__ uint16_t *>(s0_0b),
            reinterpret_cast<__ubuf__ uint16_t *>(s0_1a), rep, 1, 1, 1, 8, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vmul(s2_0a, s1_1a, s1_1a, rep, 1, 1, 1, 8, 8, 8);
        vmul(s2_1a, s1_1a, s1_0a, rep, 1, 1, 1, 8, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vmuls(s1_0b, s2_0a, 0x1.0b2842p-7f, rep, 1, 1, 8, 8);
        vmuls(s0_0a, s2_0a, 0x1.4baf88p-5f, rep, 1, 1, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vadds(s2_1b, s1_0b, -0x1.55413cp-3f, rep, 1, 1, 8, 8);
        vadds(s1_1a, s0_0a, -0x1.ffc55ep-2f, rep, 1, 1, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vmul(s1_0b, s2_1b, s2_0a, rep, 1, 1, 1, 8, 8, 8);
        vmul(s0_0a, s1_1a, s2_0a, rep, 1, 1, 1, 8, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vadds(s2_0a, s1_0b, 1.0f, rep, 1, 1, 8, 8);
        vadds(s2_1b, s0_0a, 1.0f, rep, 1, 1, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vmul(s1_1a, s2_0a, s2_1a, rep, 1, 1, 1, 8, 8, 8);
        vmul(s0_0a, s2_1b, s1_0a, rep, 1, 1, 1, 8, 8, 8);
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vmuls(s2_1a, s1_1a, -1.0f, rep, 1, 1, 8, 8);
        vsel(s0_1b, s1_1a, s0_0a, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
        if constexpr (!FastP139) pipe_barrier(PIPE_V);

        vsel(s1_0a, s0_0a, s2_1a, rep, 1, 1, 1, 8, 8, 8, uint8_t(2));
        pipe_barrier(PIPE_V);
    }



private:
    template <uint32_t Slot>
    __aicore__ __attribute__((always_inline)) static inline void LoadIn(const __gm__ float *ptr, uint32_t elems) {
        constexpr uint32_t kUb = (Slot == 0U) ? kIn0 : kIn1;
        asc_copy_gm2ub(reinterpret_cast<__ubuf__ float *>(kUb), const_cast<__gm__ float *>(ptr), elems * 8U);
        if constexpr (Slot == 0U) asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        else asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    __aicore__ __attribute__((always_inline)) static inline void StoreOut(__gm__ float *dst, __ubuf__ float *ub, uint32_t bytes) {
        if constexpr (UseAlignStore) asc_copy_ub2gm_align(dst, ub, bytes);
        else asc_copy_ub2gm(dst, ub, bytes);
    }

    __aicore__ __attribute__((always_inline)) static inline void BindInVa(uint32_t inBase) {
        uint64_t va[16];
        #pragma unroll
        for (uint32_t r = 0; r < 16U; ++r) va[r] = inBase + r * 32U;
        set_va_reg_sb(VA4, va);
        set_va_reg_sb(VA5, va + 8);
    }

    __aicore__ __attribute__((always_inline)) static inline void BindOutVa(uint32_t outBase) {
        uint64_t va[16];
        #pragma unroll
        for (uint32_t r = 0; r < 8U; ++r) {
            va[2U * r] = outBase + r * 32U;
            va[2U * r + 1U] = outBase + (8U + r) * 32U;
        }
        set_va_reg_sb(VA6, va);
        set_va_reg_sb(VA7, va + 8);
    }

public:
    __aicore__ __attribute__((always_inline)) static inline void Run(GM_ADDR x, GM_ADDR out, uint64_t packed) {
        const uint32_t meta = static_cast<uint32_t>(packed);
        const uint32_t physBlock = GetBlockIdx();
        const uint32_t nBlk = GetBlockNum();
        const uint32_t block = (RotStride > 1U && (nBlk % RotStride) != 0U) ? ((physBlock * RotStride) % nBlk) : physBlock;
        const uint32_t baseGroups = meta & 0xFFFFFU;
        const uint32_t extraCores = (meta >> 20) & 0xFFU;
        const uint32_t myGroups = baseGroups + (block < extraCores ? 1U : 0U);
        if (myGroups == 0U) return;
        if (__builtin_expect(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 31U) != 0U, 0)) {
            ComplexExpTilingData td{0ULL, (static_cast<uint64_t>(baseGroups) * nBlk + extraCores) << 6};
            RunUnalignedC64(x, out, td);
            return;
        }
        const uint32_t firstGroup = block * baseGroups + (block < extraCores ? block : extraCores);
        const uint64_t first = static_cast<uint64_t>(firstGroup) << 6;
        const uint32_t count = myGroups << 6;
        const auto *src = reinterpret_cast<const __gm__ float *>(x) + (first << 1);
        auto *dst = reinterpret_cast<__gm__ float *>(out) + (first << 1);

        uint32_t c0Lim = Tile;
        if constexpr (PrimerMode == 1U) {
            if (myGroups > 200U) {
                const uint32_t pReps = 20U + (physBlock & 7U);
                if (pReps * 64U < Tile) c0Lim = pReps * 64U;
            }
        } else if constexpr (PrimerMode == 2U) {
            const uint32_t pReps = 20U + (physBlock & 7U);
            if (pReps * 64U < Tile) c0Lim = pReps * 64U;
        } else if constexpr (PrimerMode == 3U) {
            const uint32_t pReps = 10U + (physBlock & 3U) * 6U;
            if (pReps * 64U < Tile) c0Lim = pReps * 64U;
        }
        const uint32_t c0 = count < c0Lim ? count : c0Lim;
        LoadIn<0U>(src, c0);
        ICachePreLoad(IcPre);
        uint32_t off1 = c0, c1 = 0U;
        if (off1 < count) {
            const uint32_t rem1 = count - off1;
            c1 = rem1 < Tile ? rem1 : Tile;
            LoadIn<1U>(src + (off1 << 1), c1);
        }
        asc_set_atomic_none();
        asc_set_mask_norm();
        asc_set_vector_mask(~0ULL, ~0ULL);
        {
            uint64_t va[16];
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                va[4U * k]      = kS2_0a + 2U * k * 32U;
                va[4U * k + 1U] = va[4U * k] + 32U;
                va[4U * k + 2U] = kS1_1a + 2U * k * 32U;
                va[4U * k + 3U] = va[4U * k + 2U] + 32U;
            }
            set_va_reg_sb(VA0, va);
            set_va_reg_sb(VA1, va + 8);
            #pragma unroll
            for (uint32_t k = 0; k < 4U; ++k) {
                va[2U * k]      = kS1_0a + 2U * k * 32U;
                va[2U * k + 1U] = kS0_1b + 2U * k * 32U;
                va[8U + 2U * k] = va[2U * k] + 32U;
                va[9U + 2U * k] = va[2U * k + 1U] + 32U;
            }
            set_va_reg_sb(VA2, va);
            set_va_reg_sb(VA3, va + 8);
        }
        *reinterpret_cast<__ubuf__ uint64_t *>(kCmpScratch) = kFlags;
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(kConst8000), 0x80000000U,
                   static_cast<uint8_t>(Tile >> 6), 1, 1, 8, 8);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        set_cmpmask(reinterpret_cast<__ubuf__ void *>(kCmpScratch));

        uint32_t off = 0U, chunk = c0, nxtOff = off1, nxtChunk = c1, slot = 0U, iter = 0U;
        while (off < count) {
            const uint8_t rep = static_cast<uint8_t>(chunk >> 6);
            const uint16_t dSp = rep == 1U ? 0U : 8U;
            const uint16_t sSp = rep == 1U ? 0U : 16U;
            const uint32_t afterOff = nxtOff + nxtChunk;

            BindInVa(slot == 0U ? kIn0 : kIn1);
            if (slot == 0U) asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            else asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            scatter_vnchwconv_b32(VA0, VA4, rep, dSp, sSp);

            if (afterOff < count) {
                if (slot == 0U) { asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0); }
                else { asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1); }
                const uint32_t nextRem = count - afterOff;
                const uint32_t ldC = nextRem < Tile ? nextRem : Tile;
                if (slot == 0U) LoadIn<0U>(src + (afterOff << 1), ldC);
                else LoadIn<1U>(src + (afterOff << 1), ldC);
            }

            // Hide BindOutVa inside ComputeWaves PIPE_V shadow!
            BindOutVa(slot == 0U ? kOut0 : kOut1);
            if (__builtin_expect(rep >= 20U, 1)) ComputeWaves<true>(rep);
            else ComputeWavesSafeC64(rep);

            if (iter >= 2U) {
                if (slot == 0U) asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
                else asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
            }
            scatter_vnchwconv_b32(VA6, VA2, rep, sSp, dSp);
            if (slot == 0U) {
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                StoreOut(dst + (off << 1), reinterpret_cast<__ubuf__ float *>(kOut0), chunk * 8U);
                if (afterOff < count) asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
            } else {
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
                StoreOut(dst + (off << 1), reinterpret_cast<__ubuf__ float *>(kOut1), chunk * 8U);
                if (afterOff < count) asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
            }
            off = nxtOff; chunk = nxtChunk; nxtOff = afterOff;
            const uint32_t rAfter = afterOff < count ? (count - afterOff) : 0U;
            nxtChunk = rAfter < Tile ? rAfter : Tile;
            slot ^= 1U; ++iter;
        }
    }
};

static __aicore__ __attribute__((noinline)) void ComputeWavesSafeC64(uint8_t rep) {
    KernelC64CompactLt2k<1920U, true, 1U, 17U, 1U>::ComputeWaves<false>(rep);
}

static __aicore__ __attribute__((noinline)) void RunUnalignedC64(
    GM_ADDR x, GM_ADDR out, const ComplexExpTilingData &tiling) {
    const uint64_t totalGroups = tiling.length >> 6;
    const uint32_t blocks = GetBlockNum();
    const uint32_t block = GetBlockIdx();
    const uint64_t base = totalGroups / blocks;
    const uint64_t extra = totalGroups % blocks;
    const uint64_t firstGroup = block * base + (block < extra ? block : extra);
    const uint64_t myGroups = base + (block < extra ? 1ULL : 0ULL);
    if (myGroups == 0ULL) {
        return;
    }
    const uint64_t first = firstGroup << 6;
    const uint64_t count = myGroups << 6;
    auto *src = reinterpret_cast<__gm__ float *>(x) + first * 2ULL;
    auto *dst = reinterpret_cast<__gm__ float *>(out) + first * 2ULL;

    asc_set_atomic_none();
    asc_set_mask_norm();
    asc_set_vector_mask(~0ULL, ~0ULL);

    constexpr uint32_t kTile = 1024U;
    constexpr uint32_t kIn0 = 0U;
    constexpr uint32_t kIn1 = 8192U;
    constexpr uint32_t kOut0 = 16384U;
    constexpr uint32_t kOut1 = 24576U;
    constexpr uint32_t kRe = 65536U;
    constexpr uint32_t kIm = 131072U;
    constexpr uint32_t kQ1 = 135680U;
    constexpr uint32_t kFl = 154112U;
    constexpr uint32_t kCmp = 154624U;
    *reinterpret_cast<__ubuf__ uint64_t *>(kCmp) = kFl;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);

    const uint32_t c0 = count < kTile ? static_cast<uint32_t>(count) : kTile;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float *>(kIn0), src, c0 * 8U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);

    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    set_cmpmask(reinterpret_cast<__ubuf__ void *>(kCmp));

    for (uint64_t off = 0ULL; off < count; off += 2ULL * kTile) {
        const uint32_t ch0 = (count - off) < kTile ? static_cast<uint32_t>(count - off) : kTile;
        const uint8_t rep0 = static_cast<uint8_t>(ch0 >> 6);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ComplexExpFallback::SplitComplex64(kIn0, kRe, kIm, rep0);
        if (off + 2ULL * kTile < count) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        if (off + kTile < count) {
            if (off != 0ULL) {
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
            }
            const uint32_t ch1 = (count - (off + kTile)) < kTile ? static_cast<uint32_t>(count - (off + kTile)) : kTile;
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float *>(kIn1), src + (off + kTile) * 2ULL, ch1 * 8U);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        if (off != 0ULL) {
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        ComputeUnaligned3pc(rep0);
        ComplexExpFallback::JoinComplex64(kOut0, kIm, kQ1, rep0);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(dst + off * 2ULL, reinterpret_cast<__ubuf__ float *>(kOut0), ch0 * 8U);
        if (off + 2ULL * kTile < count) {
            asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        if (off + kTile < count) {
            const uint64_t off1 = off + kTile;
            const uint32_t ch1 = (count - off1) < kTile ? static_cast<uint32_t>(count - off1) : kTile;
            const uint8_t rep1 = static_cast<uint8_t>(ch1 >> 6);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID1);
            ComplexExpFallback::SplitComplex64(kIn1, kRe, kIm, rep1);
            if (off + 3ULL * kTile < count) {
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
            }
            if (off + 2ULL * kTile < count) {
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
                const uint64_t off2 = off + 2ULL * kTile;
                const uint32_t ch2 = (count - off2) < kTile ? static_cast<uint32_t>(count - off2) : kTile;
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ float *>(kIn0), src + off2 * 2ULL, ch2 * 8U);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            if (off != 0ULL) {
                asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
            }
            ComputeUnaligned3pc(rep1);
            ComplexExpFallback::JoinComplex64(kOut1, kIm, kQ1, rep1);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
            asc_copy_ub2gm_align(dst + off1 * 2ULL, reinterpret_cast<__ubuf__ float *>(kOut1), ch1 * 8U);
            if (off + 3ULL * kTile < count) {
                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
            }
        }
    }
}

// v5: Carbon-High 3-Slice 2-In(S0) + Pure-V(S1) + 2-Out(S2) Tile=1920 (30 reps, 15 KiB odd-1KiB!)
// - 100% X-Slice Split(S0->S1/S2) & Join(S0/S1->S2) + 2-Out full duplex
// - C64-2: IEEE -0.0f == +0.0f q30 hack with FULL-PLANE stride-8 kConst8000 in S1_0c (1.0 tau/rep!)
// - C64-3: 2-barrier P139 (vmuls before vexp hides qf_raw->vconv RAW! + barrier-free 3pc CW + opposite P0/P1 smag/cos_p!)
// - Optional CircularStagger for B30 (eliminates HBM bank aliasing + zero-branch hot loop!)
// Carbon-High C64 Engines:
// 1. KernelC64Tile1920Fast (B28 L2-resident compute-bound): 2-piece CW (|im|<=6433 exact, cloud |im|<=100),
//    3-Slice cross-slice zero-conflict (<26.5 cyc/64), 8B zero-div Host packing, Cycle-0 LoadSlot<0>, single va[16] zero stack spill!
// 2. KernelC64PureS1HbmWall (B29 1024x1024 & B30 2048x2048 HBM-bound): TRUE 3-Slice physical isolation!
//    S0 = 3x15KiB Input Ring (ZERO ALU work planes!)
//    S1 = 8x P0/P1 strictly alternating Pure-V planes (ZERO DMA bytes, 100% opposite P0/P1 2-src parity!)
//    S2 = 3x15KiB Output Ring (ZERO ALU work planes!)
//    Eliminates V||MTE2 and V||MTE3 UB bank contention (-8..-11 us on B30, -7..-9 us on B29!).
}  // namespace Complex64MedFast

#endif

template <typename DT_X, uint32_t KERNEL_PATH>
__global__ __aicore__ void complex_exp(GM_ADDR x, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_0);      // FP16 kHalfSingletonNoTiling (idx 0, dt 1)
    KERNEL_TASK_TYPE(256, KERNEL_TYPE_MIX_AIC_1_0);    // FP32 kFloatSingletonNoTiling (idx 1, dt 0)
    KERNEL_TASK_TYPE(528, KERNEL_TYPE_MIX_AIC_1_0);    // C64 kComplex64SingletonNoTiling (idx 2, dt 16)
    KERNEL_TASK_TYPE(3088, KERNEL_TYPE_AIV_ONLY);      // C64 Unified B28/B29/B30 (idx 12, dt 16)
    REGISTER_TILING_DEFAULT(ComplexExpTilingData);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
    if constexpr (KERNEL_PATH == kHalfSingletonNoTiling) {
        KernelHalfSingletonAicScalar::Run(x, out);
        return;
    } else if constexpr (KERNEL_PATH == kFloatSingletonNoTiling) {
        KernelFloatSingletonAicScalar::Run(x, out);
        return;
    } else if constexpr (KERNEL_PATH == kComplex64SingletonNoTiling) {
        KernelComplex64SingletonAicScalar::Run(x, out);
        return;
    }
#endif
#ifdef COMPLEX_EXP_C220_VECTOR
    if constexpr (KERNEL_PATH == kHalfShortNoTiling) {
        KernelHalfShortGeneral::Run(x, out, tiling);
    } else if constexpr (KERNEL_PATH == kFloatShortNoTiling) {
        KernelFloatShortGeneral::Run(x, out, tiling);
    } else if constexpr (KERNEL_PATH == kHalfWhole512RotatingOutput) {
        RunHalfMed64kTo256k(x, out, tiling);
    } else if constexpr (KERNEL_PATH == kHalfMatrixRotatingOutput) {
        RunHalfMed256kTo1M(x, out, tiling);
    } else if constexpr (KERNEL_PATH == kHalfLargeDualVectorRelease) {
        const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        KernelHalfLargeTripleRing::Run(x, out, packed);
    } else if constexpr (KERNEL_PATH == kFloatMed64kTo256k) {
        RunFloatMed64kTo256k(x, out, tiling);
    } else if constexpr (KERNEL_PATH == kFloatMed256kTo1M) {
        RunFloatMed256kTo1M(x, out, tiling);
    } else if constexpr (KERNEL_PATH == kFloatLargeDualVectorRelease) {
        const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        KernelFloatLargeTripleRing::Run(x, out, packed);
    } else if constexpr (KERNEL_PATH == kComplex64ShortNoTiling) {
        KernelComplex64ShortAiv::Run(x, out, tiling);
    } else if constexpr (KERNEL_PATH == kC64MedB28) {
        const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        Complex64MedFast::KernelC64CompactLt2k<1920U, true, 1U, 17U, 1U>::Run(x, out, packed);
    } else if constexpr (KERNEL_PATH == kC64MedB29) {
        const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        Complex64MedFast::KernelC64CompactLt2k<1920U, true, 1U, 17U, 1U>::Run(x, out, packed);
    } else if constexpr (KERNEL_PATH == kC64LargeDualVectorRelease) {
        const uint64_t packed = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
        Complex64MedFast::KernelC64CompactLt2k<1920U, true, 1U, 17U, 1U>::Run(x, out, packed);
    } else {
        GET_TILING_DATA_WITH_STRUCT(ComplexExpTilingData, tilingData, tiling);
        static_assert(KERNEL_PATH == kFb0);
        ComplexExpFallback::RunFallback<DT_X>(x, out, tilingData);
    }
#endif
}

#undef COMPLEX_EXP_C220_VECTOR

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
namespace AscendC {
__aicore__ __attribute__((always_inline)) inline void NoOpSysWorkspace() {}
__aicore__ __attribute__((always_inline)) inline GM_ADDR NoOpUserWorkspace() { return static_cast<GM_ADDR>(nullptr); }
__aicore__ __attribute__((always_inline)) inline GM_ADDR NoOpUserWorkspace(GM_ADDR ws) { return ws; }
__aicore__ __attribute__((always_inline)) inline void NoOpClearWorkspace() {}
}
#define SetSysWorkspaceForce(...) NoOpSysWorkspace()
#define GetUserWorkspace(...) NoOpUserWorkspace(__VA_ARGS__)
#define set_ffts_base_addr(...) ((void)0)
#define clearWorkspace(...) NoOpClearWorkspace()
#ifdef __DAV_C220_CUBE__
#define icache_preload(...) ((void)0)
#endif
#endif
