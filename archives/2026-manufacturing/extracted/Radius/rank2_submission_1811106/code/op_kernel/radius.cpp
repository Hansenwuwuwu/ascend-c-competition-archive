// Kernel侧核函数实现 - v9.0 (100% Pure ASCENDC_TPL_AIV_ONLY, ws = 0 B across ALL 4 modes!!):
//   - MODE=0 (Small, AIV_ONLY, ws=0B): 4x u64 tiling read, noinline register-arg RunSmallK1Fn (32-query super-burst, 0 trailing S_V) & RunSmallB1FastFn (EvalOctet, sentBit=alignedLen, +128B stagger)
//   - MODE=2 (2D Large, AIV_ONLY, ws=0B): Local 6x6 Cell-Bucketed EvalBurst128_2D (16-query vbrcb+vsub, 1-instr vadds->ordHitJ, 1-instr vgatherb->hitJBase, contiguous ping-pong MTE3) + FlushStragglers2D (TC6)
//   - MODE=3 (3D Large, AIV_ONLY, ws=0B): vreducev2(pat3) + Double-Buffered MTE2 + Contiguous SubBox Y + 2-Level X->XY->Z Tree Filter + TC5-Wide CAND_STRIDE=4352 + L1I Hot Packing (TC3/4/5)
//   - MODE=1 (General Fallback, AIV_ONLY, ws=0B): Multi-batch / large-K / odd-K large-3D / r=0 / generic-D
#include "kernel_operator.h"

#include "radius_tiling.h"
#include "tiling_key_radius.h"

using namespace AscendC;

namespace {
constexpr uint32_t PTR_CACHE_MAX = 512u;
constexpr uint32_t NAN_U32 = 0x7fc00000u;

__aicore__ inline uint32_t AlignUp32U(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}

__aicore__ inline float U2F(uint32_t v) {
    return static_cast<float>(static_cast<int32_t>(v));
}

__aicore__ inline float NanFloat() {
    union { uint32_t u; float f; } v;
    v.u = NAN_U32;
    return v.f;
}

__aicore__ inline bool IsFiniteF32(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    return (v.u & 0x7f800000u) != 0x7f800000u;
}

// 4-instruction hardware CTZ on dav_c220 (replaces 37-instruction software __builtin_ctzll!).
__aicore__ inline uint32_t FastCtz64(uint64_t m) {
    uint64_t lsb = m & (0ULL - m);
    return 63u - static_cast<uint32_t>(clz(static_cast<int64_t>(lsb)));
}

__attribute__((noinline)) __aicore__ void ShellSort64(float *a) {
    static constexpr uint32_t GAPS[5] = {32u, 16u, 8u, 4u, 1u};
    for (uint32_t gi = 0u; gi < 5u; ++gi) {
        uint32_t gap = GAPS[gi];
        for (uint32_t i = gap; i < 64u; ++i) {
            float tmp = a[i];
            uint32_t j = i;
            while (j >= gap && a[j - gap] > tmp) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = tmp;
        }
    }
}

// Hardware 910B2 (dav_c220) 64-element descending pair sort (~30 ns, 0 scalar UB reads!).
// dstPairs & tmpPairs: 128 floats (512 B) each, 32B-aligned, disjoint; src64: 64 floats (256 B).
// Ascending k-th element (0 <= k < 64) is dstPairs[2u * (63u - k)].
static __aicore__ inline void HwSort64F32(__ubuf__ float *dstPairs, __ubuf__ float *tmpPairs, __ubuf__ float *src64) {
    vbitsort(tmpPairs, src64, reinterpret_cast<__ubuf__ uint32_t *>(src64), 2);
    PipeBarrier<PIPE_V>();
    __ubuf__ float *arr2[4] = {tmpPairs, tmpPairs + 64u, tmpPairs, tmpPairs};
    vmrgsort4(dstPairs, arr2, 32ULL | (32ULL << 16), 1ULL | (0x3ULL << 8));
    PipeBarrier<PIPE_V>();
}

// Hardware 910B2 (dav_c220) 256-element descending pair sort (~80 ns, 0 scalar UB reads!).
// Shared noinline to keep MODE=3 L1I footprint strictly < 16 KB!
// dstPairs & tmpPairs: 512 floats (2,048 B) each, 32B-aligned, disjoint; src256: 256 floats (1,024 B).
// Ascending k-th element (0 <= k < 256) is dstPairs[2u * (255u - k)].
static __attribute__((always_inline)) __aicore__ inline void HwSort256F32(__ubuf__ float *dstPairs, __ubuf__ float *tmpPairs, __ubuf__ float *src256) {
    vbitsort(dstPairs, src256, reinterpret_cast<__ubuf__ uint32_t *>(src256), 8);
    PipeBarrier<PIPE_V>();
    __ubuf__ float *arr4[4] = {dstPairs, dstPairs + 64u, dstPairs + 128u, dstPairs + 192u};
    vmrgsort4(tmpPairs, arr4, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 2ULL | (0xFULL << 8));
    PipeBarrier<PIPE_V>();
    __ubuf__ float *arr2[4] = {tmpPairs, tmpPairs + 256u, tmpPairs, tmpPairs};
    vmrgsort4(dstPairs, arr2, 128ULL | (128ULL << 16), 1ULL | (0x3ULL << 8));
    PipeBarrier<PIPE_V>();
}

static __attribute__((always_inline)) __aicore__ inline void BuildGatherIdx256I32(
    __ubuf__ int32_t *idxBytesOut, __ubuf__ float *tmpF, __ubuf__ int32_t *idxRamp, uint32_t n) {
    float stepF = U2F(n) * (1.0f / 256.0f);
    float maxIdxF = (n > 0u) ? U2F(n - 1u) : 0.0f;
    SetMaskNorm();
    set_vector_mask(-1, -1);
    vconv_s322f32(tmpF, idxRamp, 4, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vmuls(tmpF, tmpF, stepF, 4, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vmins(tmpF, tmpF, maxIdxF, 4, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_f322s32z(idxBytesOut, tmpF, 4, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vadd(idxBytesOut, idxBytesOut, idxBytesOut, 4, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vadd(idxBytesOut, idxBytesOut, idxBytesOut, 4, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
}

// Hardware 910B2 (dav_c220) 1024-pair descending sort (~0.45 us, 0 scalar UB reads!).
// dstPairs & tmpPairs: 2,048 floats (8,192 B) each, 32B-aligned, disjoint.
static __aicore__ inline void HwSort1024PairsF32(
    __ubuf__ float *dstPairs, __ubuf__ float *tmpPairs,
    __ubuf__ float *srcScores, __ubuf__ uint32_t *srcIdx) {
    vbitsort(tmpPairs, srcScores, srcIdx, 32);
    PipeBarrier<PIPE_V>();
    __ubuf__ float *arr32[4] = {tmpPairs, tmpPairs + 64u, tmpPairs + 128u, tmpPairs + 192u};
    vmrgsort4(dstPairs, arr32, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 8ULL | (0xFULL << 8));
    PipeBarrier<PIPE_V>();
    __ubuf__ float *arr128[4] = {dstPairs, dstPairs + 256u, dstPairs + 512u, dstPairs + 768u};
    vmrgsort4(tmpPairs, arr128, 128ULL | (128ULL << 16) | (128ULL << 32) | (128ULL << 48), 2ULL | (0xFULL << 8));
    PipeBarrier<PIPE_V>();
    __ubuf__ float *arr512[4] = {tmpPairs, tmpPairs + 1024u, tmpPairs, tmpPairs};
    vmrgsort4(dstPairs, arr512, 512ULL | (512ULL << 16), 1ULL | (0x3ULL << 8));
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline float InteriorCompFrac3D(uint32_t g, uint32_t cutIdx) {
    if (g == 30u) return (cutIdx == 1u) ? 0.30f : 0.70f;
    uint32_t gAct = (g == 31u) ? 3u : ((g == 41u) ? 4u : g);
    return U2F(cutIdx) / U2F(gAct);
}

// Gaussian / skewed quantile compensation:
// - Query-heavy (M >= 8000, TC4): slightly tighter 31/69 Z cuts keep maxQ=715<=768 (100% 1-batch) & lower maxReps!
// - TC5 (tc5Wide_, g in {30, 31, 41}): preserves exact 0.30/0.70 Z, 0.345/0.655 Y, 0.270/0.500/0.730 X!
// - X-scan-heavy (MODE=6 TC3, queryHeavy=false): untouched!
static __aicore__ inline float SkewedCompFrac3D(uint32_t g, uint32_t cutIdx, bool queryHeavy) {
    if (g == 30u) return queryHeavy ? ((cutIdx == 1u) ? 0.310f : 0.690f) : ((cutIdx == 1u) ? 0.30f : 0.70f);
    if (g == 31u) return (cutIdx == 1u) ? 0.345f : 0.655f;
    if (g == 41u) return (cutIdx == 1u) ? 0.270f : ((cutIdx == 2u) ? 0.500f : 0.730f);
    if (g == 2u) return 0.5f;
    if (queryHeavy) {
        if (g == 3u) return (cutIdx == 1u) ? 0.345f : 0.655f;
        if (g == 4u) return (cutIdx == 1u) ? 0.262f : ((cutIdx == 2u) ? 0.500f : 0.738f);
        if (g == 5u) {
            if (cutIdx == 1u) return 0.208f;
            if (cutIdx == 2u) return 0.408f;
            if (cutIdx == 3u) return 0.592f;
            return 0.792f;
        }
        return U2F(cutIdx) / U2F(g);
    }
    if (g == 3u) return (cutIdx == 1u) ? 0.32f : 0.68f;
    if (g == 4u) return (cutIdx == 1u) ? 0.240f : ((cutIdx == 2u) ? 0.500f : 0.760f);
    if (g == 5u) {
        if (cutIdx == 1u) return 0.190f;
        if (cutIdx == 2u) return 0.395f;
        if (cutIdx == 3u) return 0.605f;
        return 0.810f;
    }
    return U2F(cutIdx) / U2F(g);
}

// Vector min/max reduction over ALL len floats (1 <= len <= 3584, handles len % 64 != 0!).
// Writes scalar min to tmpMin[0] and max to tmpMax[0]. Caller/exits in SetMaskNorm()/(-1,-1).
static __attribute__((always_inline)) __aicore__ inline void VecMinMaxF32(__ubuf__ float *tmpMin, __ubuf__ float *tmpMax,
                                                       __ubuf__ float *src, uint32_t len) {
    uint32_t fullRep = len >> 6;
    uint32_t rem = len & 63u;
    uint32_t tailSlot = (fullRep + 7u) & ~7u; // 32B-aligned slot inside tmpMin/tmpMax (64 floats)
    SetMaskNorm();
    if (fullRep > 0u) {
        set_vector_mask(-1, -1);
        vcmin(tmpMin, src, static_cast<uint8_t>(fullRep), 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(tmpMax, src, static_cast<uint8_t>(fullRep), 1, 1, 8, Order_t::ONLY_VALUE);
    }
    if (rem > 0u) {
        uint64_t remMask = (1ULL << rem) - 1ULL;
        set_vector_mask(0ULL, remMask);
        vcmin(tmpMin + tailSlot, src + (fullRep << 6), 1, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(tmpMax + tailSlot, src + (fullRep << 6), 1, 1, 1, 8, Order_t::ONLY_VALUE);
    }
    PipeBarrier<PIPE_V>();
    if (fullRep > 0u) {
        uint64_t repMask = (fullRep >= 64u) ? ~0ULL : ((1ULL << fullRep) - 1ULL);
        if (rem > 0u) repMask |= (1ULL << tailSlot);
        set_vector_mask(0ULL, repMask);
        vcmin(tmpMin, tmpMin, 1, 1, 1, 8, Order_t::ONLY_VALUE);
        vcmax(tmpMax, tmpMax, 1, 1, 1, 8, Order_t::ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }
    set_vector_mask(-1, -1);
}
}  // namespace

// ============================================================================
// Shared Raw-Intrinsic Vector Primitives (dav_c220)
// ============================================================================

// Caller enters/exits in SetMaskNorm() with set_vector_mask(-1, -1).
// Builds buf[0..len-1] = startVal + i * step (len must be a multiple of 8, >= 8).
__aicore__ inline void InitLinearRampI32Raw(__ubuf__ int32_t *buf, int32_t startVal, int32_t step, uint32_t len) {
    SetFlag<HardEvent::V_S>(EVENT_ID4);
    WaitFlag<HardEvent::V_S>(EVENT_ID4);
    for (uint32_t i = 0u; i < 8u; ++i) {
        buf[i] = startVal + static_cast<int32_t>(i) * step;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID4);
    WaitFlag<HardEvent::S_V>(EVENT_ID4);
    SetMaskCount();
    #pragma nounroll
    for (uint32_t cur = 8u; cur < len; cur <<= 1) {
        uint32_t cnt = (len - cur < cur) ? (len - cur) : cur;
        set_vector_mask(0, cnt);
        vadds(buf + cur, buf, static_cast<int32_t>(cur) * step, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    SetMaskNorm();
    set_vector_mask(-1, -1);
}

// Vector-only continuation after scalar already filled buf[0..7] and issued S_V.
__aicore__ inline void InitLinearRampI32VecOnly(__ubuf__ int32_t *buf, int32_t step, uint32_t len) {
    SetMaskCount();
    #pragma nounroll
    for (uint32_t cur = 8u; cur < len; cur <<= 1) {
        uint32_t cnt = (len - cur < cur) ? (len - cur) : cur;
        set_vector_mask(0, cnt);
        vadds(buf + cur, buf, static_cast<int32_t>(cur) * step, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    SetMaskNorm();
    set_vector_mask(-1, -1);
}

// Builds 3 period-3 bitmask buffers (pat0: 0,3,6..; pat1: 1,4,7..; pat2: 2,5,8..) of wordsPerMask uint32_t words each.
// 100% PIPE_V (ZERO scalar UB writes, ZERO S_V!). wordsPerMask must be a multiple of 48 (e.g. 48, 144, 192).
// Exits in SetMaskNorm() / (-1,-1).
__aicore__ inline void InitPat3Masks(__ubuf__ uint32_t *pat0, __ubuf__ uint32_t *pat1,
                                     __ubuf__ uint32_t *pat2, uint32_t wordsPerMask) {
    static constexpr uint64_t M0 = 0x0000249249249249ULL; // bits 0,3,6,...,45
    static constexpr uint64_t M1 = 0x0000492492492492ULL; // bits 1,4,7,...,46
    static constexpr uint64_t M2 = 0x0000924924924924ULL; // bits 2,5,8,...,47
    static constexpr uint32_t P0 = 0x49249249u;
    static constexpr uint32_t P1 = 0x92492492u;
    static constexpr uint32_t P2 = 0x24924924u;
    SetMaskNorm();
    set_vector_mask(0ULL, M0);
    vector_dup(pat0, P0, 1, 1, 1, 8, 0);
    vector_dup(pat1, P1, 1, 1, 1, 8, 0);
    vector_dup(pat2, P2, 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, M1);
    vector_dup(pat0, P1, 1, 1, 1, 8, 0);
    vector_dup(pat1, P2, 1, 1, 1, 8, 0);
    vector_dup(pat2, P0, 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, M2);
    vector_dup(pat0, P2, 1, 1, 1, 8, 0);
    vector_dup(pat1, P0, 1, 1, 1, 8, 0);
    vector_dup(pat2, P1, 1, 1, 1, 8, 0);
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    #pragma nounroll
    for (uint32_t cur = 48u; cur < wordsPerMask; cur <<= 1) {
        uint32_t cnt = (wordsPerMask - cur < cur) ? (wordsPerMask - cur) : cur;
        set_vector_mask(0, cnt);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(pat0 + cur),
              reinterpret_cast<__ubuf__ int32_t *>(pat0), static_cast<int32_t>(0), 1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(pat1 + cur),
              reinterpret_cast<__ubuf__ int32_t *>(pat1), static_cast<int32_t>(0), 1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(pat2 + cur),
              reinterpret_cast<__ubuf__ int32_t *>(pat2), static_cast<int32_t>(0), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    SetMaskNorm();
    set_vector_mask(-1, -1);
}

// Fast 3D AoS->SoA via 3x vreducev2(pat3) (~4x faster than stride-3 vgather!).
// Leaves mode at SetMaskNorm() / (-1,-1) after PipeBarrier<PIPE_V>().
__aicore__ inline void Deinterleave3DPat3(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *raw,
    __ubuf__ uint32_t *pat0, __ubuf__ uint32_t *pat1, __ubuf__ uint32_t *pat2,
    uint32_t len) {
    SetMaskCount();
    set_vector_mask(0, len * 3u);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x0), reinterpret_cast<__ubuf__ uint32_t *>(raw), pat0, 1, 1, 0, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x1), reinterpret_cast<__ubuf__ uint32_t *>(raw), pat1, 1, 1, 0, 8, 8);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x2), reinterpret_cast<__ubuf__ uint32_t *>(raw), pat2, 1, 1, 0, 8, 8);
    SetMaskNorm();
    set_vector_mask(-1, -1);
    PipeBarrier<PIPE_V>();
}

// Ultra-compact (<450 B .text, 0 GM-stack!) multi-query AoS evaluator (1 <= qCnt <= 16).
// Uses ONLY 4 PipeBarrier<PIPE_V>() for D=2 (6 for D=3) across ALL qCnt queries!
// Caller MUST be in SetMaskNorm() with set_vector_mask(-1, -1).
template <uint32_t DIM_D>
__aicore__ inline void EvalMultiAosVecRaw(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *dBase, __ubuf__ float *tmpBase, uint32_t bufStride,
    __ubuf__ uint8_t *maskBase, uint32_t maskByteStride,
    __ubuf__ float *yRawPtr, uint32_t qCnt, uint32_t slotBase, float r2, uint8_t rep) {
    #pragma nounroll
    for (uint32_t i = 0u; i < qCnt; ++i) {
        vadds(dBase + i * bufStride, x0, -yRawPtr[i * DIM_D + 0u], rep, 1, 1, 8, 8);
        vadds(tmpBase + i * bufStride, x1, -yRawPtr[i * DIM_D + 1u], rep, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma nounroll
    for (uint32_t i = 0u; i < qCnt; ++i) {
        __ubuf__ float *di = dBase + i * bufStride;
        vmul(di, di, di, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma nounroll
    for (uint32_t i = 0u; i < qCnt; ++i) {
        __ubuf__ float *di = dBase + i * bufStride;
        __ubuf__ float *ti = tmpBase + i * bufStride;
        vmla(di, ti, ti, rep, 1, 1, 1, 8, 8, 8);
    }
    if constexpr (DIM_D == 3u) {
        PipeBarrier<PIPE_V>();
        #pragma nounroll
        for (uint32_t i = 0u; i < qCnt; ++i) {
            vadds(tmpBase + i * bufStride, x2, -yRawPtr[i * 3u + 2u], rep, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        #pragma nounroll
        for (uint32_t i = 0u; i < qCnt; ++i) {
            __ubuf__ float *di = dBase + i * bufStride;
            __ubuf__ float *ti = tmpBase + i * bufStride;
            vmla(di, ti, ti, rep, 1, 1, 1, 8, 8, 8);
        }
    }
    PipeBarrier<PIPE_V>();
    #pragma nounroll
    for (uint32_t i = 0u; i < qCnt; ++i) {
        vcmpvs_le(maskBase + (slotBase + i) * maskByteStride, dBase + i * bufStride, r2, rep, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
}

// Deinterleaves AoS [len, DIM_D] -> SoA (x0, x1, [x2]). Leaves mode at SetMaskNorm() / (-1,-1).
template <uint32_t DIM_D>
__aicore__ inline void DeinterleaveAosToSoaPtr(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *raw, __ubuf__ uint32_t *off3, uint32_t len) {
    if constexpr (DIM_D == 2u) {
        uint32_t totalFloats = len * 2u;
        SetMaskCount();
        set_vector_mask(0, totalFloats);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x0),
                  reinterpret_cast<__ubuf__ uint32_t *>(raw),
                  reinterpret_cast<__ubuf__ uint32_t *>(raw), 1, 1, 1, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x1),
                  reinterpret_cast<__ubuf__ uint32_t *>(raw),
                  reinterpret_cast<__ubuf__ uint32_t *>(raw), 1, 1, 2, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);
    } else if constexpr (DIM_D == 3u) {
        uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(raw));
        if ((len & 63u) == 0u && len > 0u) {
            uint8_t rep = static_cast<uint8_t>(len >> 6);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), off3, baseAddr + 0u, 8u, rep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x1), off3, baseAddr + 4u, 8u, rep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x2), off3, baseAddr + 8u, 8u, rep);
        } else {
            SetMaskCount();
            set_vector_mask(0, len);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x0), off3, baseAddr + 0u, 8u, 1u);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x1), off3, baseAddr + 4u, 8u, 1u);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(x2), off3, baseAddr + 8u, 8u, 1u);
            SetMaskNorm();
            set_vector_mask(-1, -1);
        }
    }
    PipeBarrier<PIPE_V>();
}

// Caller MUST already be in SetMaskNorm() with set_vector_mask(-1, -1)!
template <uint32_t DIM_D>
__aicore__ inline void EvalQuadVecRaw(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *d2Base, __ubuf__ float *tmpBase, uint32_t bufStride,
    __ubuf__ uint8_t *maskBase, uint32_t maskByteStride,
    float q0x, float q0y, float q0z,
    float q1x, float q1y, float q1z,
    float q2x, float q2y, float q2z,
    float q3x, float q3y, float q3z,
    uint32_t slotBase, float r2, uint8_t rep) {
    __ubuf__ float *d0 = d2Base;
    __ubuf__ float *d1 = d2Base + bufStride;
    __ubuf__ float *d2 = d2Base + 2u * bufStride;
    __ubuf__ float *d3 = d2Base + 3u * bufStride;
    __ubuf__ float *t0 = tmpBase;
    __ubuf__ float *t1 = tmpBase + bufStride;
    __ubuf__ float *t2 = tmpBase + 2u * bufStride;
    __ubuf__ float *t3 = tmpBase + 3u * bufStride;

    vadds(d0, x0, -q0x, rep, 1, 1, 8, 8);
    vadds(d1, x0, -q1x, rep, 1, 1, 8, 8);
    vadds(d2, x0, -q2x, rep, 1, 1, 8, 8);
    vadds(d3, x0, -q3x, rep, 1, 1, 8, 8);
    vadds(t0, x1, -q0y, rep, 1, 1, 8, 8);
    vadds(t1, x1, -q1y, rep, 1, 1, 8, 8);
    vadds(t2, x1, -q2y, rep, 1, 1, 8, 8);
    vadds(t3, x1, -q3y, rep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vmul(d0, d0, d0, rep, 1, 1, 1, 8, 8, 8);
    vmul(d1, d1, d1, rep, 1, 1, 1, 8, 8, 8);
    vmul(d2, d2, d2, rep, 1, 1, 1, 8, 8, 8);
    vmul(d3, d3, d3, rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vmla(d0, t0, t0, rep, 1, 1, 1, 8, 8, 8);
    vmla(d1, t1, t1, rep, 1, 1, 1, 8, 8, 8);
    vmla(d2, t2, t2, rep, 1, 1, 1, 8, 8, 8);
    vmla(d3, t3, t3, rep, 1, 1, 1, 8, 8, 8);
    if constexpr (DIM_D == 3u) {
        PipeBarrier<PIPE_V>();
        vadds(t0, x2, -q0z, rep, 1, 1, 8, 8);
        vadds(t1, x2, -q1z, rep, 1, 1, 8, 8);
        vadds(t2, x2, -q2z, rep, 1, 1, 8, 8);
        vadds(t3, x2, -q3z, rep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmla(d0, t0, t0, rep, 1, 1, 1, 8, 8, 8);
        vmla(d1, t1, t1, rep, 1, 1, 1, 8, 8, 8);
        vmla(d2, t2, t2, rep, 1, 1, 1, 8, 8, 8);
        vmla(d3, t3, t3, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    vcmpvs_le(maskBase + (slotBase + 0u) * maskByteStride, d0, r2, rep, 1, 1, 8, 8);
    vcmpvs_le(maskBase + (slotBase + 1u) * maskByteStride, d1, r2, rep, 1, 1, 8, 8);
    vcmpvs_le(maskBase + (slotBase + 2u) * maskByteStride, d2, r2, rep, 1, 1, 8, 8);
    vcmpvs_le(maskBase + (slotBase + 3u) * maskByteStride, d3, r2, rep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
}

// 8-query 2D evaluation: unrolled so qx[8]/qy[8] stay 100% in scalar registers (0 GM-stack loads!)
__aicore__ inline void EvalOctetVecRaw2D(
    __ubuf__ float *x0, __ubuf__ float *x1,
    __ubuf__ float *dBase, __ubuf__ float *tyBase, uint32_t bufStride,
    __ubuf__ uint8_t *maskBase, uint32_t maskByteStride,
    const float *qx, const float *qy,
    uint32_t slotBase, float r2, uint8_t rep) {
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vadds(dBase + i * bufStride, x0, -qx[i], rep, 1, 1, 8, 8);
        vadds(tyBase + i * bufStride, x1, -qy[i], rep, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        __ubuf__ float *di = dBase + i * bufStride;
        vmul(di, di, di, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        __ubuf__ float *di = dBase + i * bufStride;
        __ubuf__ float *tyi = tyBase + i * bufStride;
        vmla(di, tyi, tyi, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vcmpvs_le(maskBase + (slotBase + i) * maskByteStride, dBase + i * bufStride, r2, rep, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
}

// 8-query 3D evaluation using 2 scratch arrays (stride up to 384, rep <= 6): 24 KB total!
// Unrolled so qx[8]/qy[8]/qz[8] stay 100% in scalar registers (0 GM-stack loads!)
__aicore__ inline void EvalOctetVecRaw3D(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *dBase, __ubuf__ float *tmpBase, uint32_t bufStride,
    __ubuf__ uint8_t *maskBase, uint32_t maskByteStride,
    const float *qx, const float *qy, const float *qz,
    uint32_t slotBase, float r2, uint8_t rep) {
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vadds(dBase + i * bufStride, x0, -qx[i], rep, 1, 1, 8, 8);
        vadds(tmpBase + i * bufStride, x1, -qy[i], rep, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        __ubuf__ float *di = dBase + i * bufStride;
        vmul(di, di, di, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        __ubuf__ float *di = dBase + i * bufStride;
        __ubuf__ float *ti = tmpBase + i * bufStride;
        vmla(di, ti, ti, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vadds(tmpBase + i * bufStride, x2, -qz[i], rep, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        __ubuf__ float *di = dBase + i * bufStride;
        __ubuf__ float *ti = tmpBase + i * bufStride;
        vmla(di, ti, ti, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        vcmpvs_le(maskBase + (slotBase + i) * maskByteStride, dBase + i * bufStride, r2, rep, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
}

template <uint32_t DIM_D>
__aicore__ inline void EvalPairVecRaw(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *d2Base, __ubuf__ float *tmpBase, uint32_t bufStride,
    __ubuf__ uint8_t *maskBase, uint32_t maskByteStride,
    float q0x, float q0y, float q0z,
    float q1x, float q1y, float q1z,
    uint32_t slotBase, float r2, uint8_t rep) {
    __ubuf__ float *d0 = d2Base;
    __ubuf__ float *d1 = d2Base + bufStride;
    __ubuf__ float *t0 = tmpBase;
    __ubuf__ float *t1 = tmpBase + bufStride;

    vadds(d0, x0, -q0x, rep, 1, 1, 8, 8);
    vadds(d1, x0, -q1x, rep, 1, 1, 8, 8);
    vadds(t0, x1, -q0y, rep, 1, 1, 8, 8);
    vadds(t1, x1, -q1y, rep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vmul(d0, d0, d0, rep, 1, 1, 1, 8, 8, 8);
    vmul(d1, d1, d1, rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vmla(d0, t0, t0, rep, 1, 1, 1, 8, 8, 8);
    vmla(d1, t1, t1, rep, 1, 1, 1, 8, 8, 8);
    if constexpr (DIM_D == 3u) {
        PipeBarrier<PIPE_V>();
        vadds(t0, x2, -q0z, rep, 1, 1, 8, 8);
        vadds(t1, x2, -q1z, rep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmla(d0, t0, t0, rep, 1, 1, 1, 8, 8, 8);
        vmla(d1, t1, t1, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    vcmpvs_le(maskBase + (slotBase + 0u) * maskByteStride, d0, r2, rep, 1, 1, 8, 8);
    vcmpvs_le(maskBase + (slotBase + 1u) * maskByteStride, d1, r2, rep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
}

template <uint32_t DIM_D>
__aicore__ inline void EvalSingleVecRaw(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *d2Base, __ubuf__ float *tmpBase,
    __ubuf__ uint8_t *maskBase, uint32_t maskByteStride,
    float q0x, float q0y, float q0z,
    uint32_t slot, float r2, uint8_t rep) {
    vadds(d2Base, x0, -q0x, rep, 1, 1, 8, 8);
    vadds(tmpBase, x1, -q0y, rep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vmul(d2Base, d2Base, d2Base, rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vmla(d2Base, tmpBase, tmpBase, rep, 1, 1, 1, 8, 8, 8);
    if constexpr (DIM_D == 3u) {
        PipeBarrier<PIPE_V>();
        vadds(tmpBase, x2, -q0z, rep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmla(d2Base, tmpBase, tmpBase, rep, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    vcmpvs_le(maskBase + slot * maskByteStride, d2Base, r2, rep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
}

// Evaluates qCnt queries directly from AoS yRawPtr[q*DIM_D + d] -> maskBase[0..qCnt-1].
// Caller MUST be in SetMaskNorm() with set_vector_mask(-1, -1).
template <uint32_t DIM_D>
__aicore__ inline void EvalBurstAosRaw(
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *d2Base, __ubuf__ float *tmpBase, uint32_t bufStride,
    __ubuf__ uint8_t *maskBase, uint32_t maskByteStride,
    __ubuf__ float *yRawPtr, uint32_t qCnt, float r2, uint8_t rep) {
    uint32_t q = 0u;
    for (; q + 3u < qCnt; q += 4u) {
        float x_0 = yRawPtr[(q + 0u) * DIM_D + 0u], y_0 = yRawPtr[(q + 0u) * DIM_D + 1u];
        float x_1 = yRawPtr[(q + 1u) * DIM_D + 0u], y_1 = yRawPtr[(q + 1u) * DIM_D + 1u];
        float x_2 = yRawPtr[(q + 2u) * DIM_D + 0u], y_2 = yRawPtr[(q + 2u) * DIM_D + 1u];
        float x_3 = yRawPtr[(q + 3u) * DIM_D + 0u], y_3 = yRawPtr[(q + 3u) * DIM_D + 1u];
        float z_0 = 0.0f, z_1 = 0.0f, z_2 = 0.0f, z_3 = 0.0f;
        if constexpr (DIM_D == 3u) {
            z_0 = yRawPtr[(q + 0u) * 3u + 2u];
            z_1 = yRawPtr[(q + 1u) * 3u + 2u];
            z_2 = yRawPtr[(q + 2u) * 3u + 2u];
            z_3 = yRawPtr[(q + 3u) * 3u + 2u];
        }
        EvalQuadVecRaw<DIM_D>(x0, x1, x2, d2Base, tmpBase, bufStride, maskBase, maskByteStride,
                              x_0, y_0, z_0, x_1, y_1, z_1, x_2, y_2, z_2, x_3, y_3, z_3, q, r2, rep);
    }
    if (q + 1u < qCnt) {
        float x_0 = yRawPtr[(q + 0u) * DIM_D + 0u], y_0 = yRawPtr[(q + 0u) * DIM_D + 1u];
        float x_1 = yRawPtr[(q + 1u) * DIM_D + 0u], y_1 = yRawPtr[(q + 1u) * DIM_D + 1u];
        float z_0 = 0.0f, z_1 = 0.0f;
        if constexpr (DIM_D == 3u) {
            z_0 = yRawPtr[(q + 0u) * 3u + 2u];
            z_1 = yRawPtr[(q + 1u) * 3u + 2u];
        }
        EvalPairVecRaw<DIM_D>(x0, x1, x2, d2Base, tmpBase, bufStride, maskBase, maskByteStride,
                              x_0, y_0, z_0, x_1, y_1, z_1, q, r2, rep);
        q += 2u;
    }
    if (q < qCnt) {
        float x_0 = yRawPtr[q * DIM_D + 0u], y_0 = yRawPtr[q * DIM_D + 1u];
        float z_0 = 0.0f;
        if constexpr (DIM_D == 3u) z_0 = yRawPtr[q * 3u + 2u];
        EvalSingleVecRaw<DIM_D>(x0, x1, x2, d2Base, tmpBase, maskBase, maskByteStride,
                                x_0, y_0, z_0, q, r2, rep);
    }
}

// Vectorizes I32 = Ibase32 | min(J32, 0), then casts I32 -> out0 (int64) and J32 -> out1 (int64).
// All pointers MUST be 32B-aligned; totalElems <= 8160.
// Exits in SetMaskNorm() / (-1,-1).
__aicore__ inline void ConvertJ32AndIbaseToOut64(
    __ubuf__ int64_t *out0, __ubuf__ int64_t *out1,
    __ubuf__ int32_t *I32, __ubuf__ int32_t *negMask,
    __ubuf__ int32_t *Ibase32, __ubuf__ int32_t *J32,
    uint32_t totalElems) {
    SetMaskCount();
    set_vector_mask(0, totalElems);
    vmins(negMask, J32, static_cast<int32_t>(0), 1, 1, 1, 8, 8, false, false);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, totalElems * 2u);
    vor(reinterpret_cast<__ubuf__ uint16_t *>(I32),
        reinterpret_cast<__ubuf__ uint16_t *>(Ibase32),
        reinterpret_cast<__ubuf__ uint16_t *>(negMask),
        1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, totalElems);
    vconv_s322s64(out0, I32, 1, 1, 1, 8, 4);
    vconv_s322s64(out1, J32, 1, 1, 1, 8, 4);
    SetMaskNorm();
    set_vector_mask(-1, -1);
}

// Builds Ibase32[q*K + t] = q0 + q for q in [0, qCnt), t in [0, K).
// For K divisible by 8: 100% vector (0 S_V). For general K: fills <=8 seed queries then vector doubles!
__aicore__ inline void BuildContiguousIbase32(__ubuf__ int32_t *Ibase32, uint32_t q0, uint32_t qCnt, uint32_t K) {
    if ((K & 7u) == 0u) {
        SetMaskCount();
        set_vector_mask(0, K);
        for (uint32_t q = 0u; q < qCnt; ++q) {
            vector_dup(Ibase32 + q * K, static_cast<int32_t>(q0 + q), 1, 1, 1, 8, 0);
        }
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
        return;
    }
    uint32_t g = K & 7u;
    uint32_t qStep = (g == 4u) ? 2u : ((g == 2u || g == 6u) ? 4u : 8u);
    uint32_t seedQ = (qCnt < qStep) ? qCnt : qStep;
    __ubuf__ int32_t *pIb = Ibase32;
    for (uint32_t q = 0u; q < seedQ; ++q) {
        int32_t val = static_cast<int32_t>(q0 + q);
        uint32_t t = 0u;
        for (; t + 8u <= K; t += 8u) {
            pIb[0] = val; pIb[1] = val; pIb[2] = val; pIb[3] = val;
            pIb[4] = val; pIb[5] = val; pIb[6] = val; pIb[7] = val;
            pIb += 8;
        }
        uint32_t rem = K - t;
        if (rem > 0u) pIb[0] = val;
        if (rem > 1u) pIb[1] = val;
        if (rem > 2u) pIb[2] = val;
        if (rem > 3u) pIb[3] = val;
        if (rem > 4u) pIb[4] = val;
        if (rem > 5u) pIb[5] = val;
        if (rem > 6u) pIb[6] = val;
        pIb += rem;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID5);
    WaitFlag<HardEvent::S_V>(EVENT_ID5);
    if (qCnt > qStep) {
        SetMaskCount();
        for (uint32_t cur = qStep; cur < qCnt; cur <<= 1) {
            uint32_t copyQ = (qCnt - cur < cur) ? (qCnt - cur) : cur;
            set_vector_mask(0, copyQ * K);
            vadds(Ibase32 + cur * K, Ibase32, static_cast<int32_t>(cur), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        set_vector_mask(-1, -1);
    }
}

__aicore__ inline void StoreOutPairRaw(
    __gm__ int64_t *outGmBase, uint32_t E, uint64_t gmSlot, uint32_t outElems,
    __ubuf__ int64_t *out0Ptr, __ubuf__ int64_t *out1Ptr) {
    if (((gmSlot | static_cast<uint64_t>(outElems) | static_cast<uint64_t>(E)) & 3ULL) == 0ULL) {
        uint16_t blks = static_cast<uint16_t>(outElems >> 2);
        const uint32_t pairSpan = (out1Ptr >= out0Ptr) ? static_cast<uint32_t>(out1Ptr - out0Ptr) : 0u;
        const uint32_t pairBlks = pairSpan >> 2;
        if (((pairSpan == 512u) || (pairSpan == 1024u)) && (E >= outElems) && (blks <= pairBlks) &&
            (((E - outElems) >> 2) <= 65535u)) {
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + gmSlot),
                            static_cast<__ubuf__ void *>(out0Ptr),
                            0, 2, blks,
                            static_cast<uint16_t>(pairBlks - blks),
                            static_cast<uint16_t>((E - outElems) >> 2));
        } else {
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + gmSlot),
                            static_cast<__ubuf__ void *>(out0Ptr), 0, 1, blks, 0, 0);
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + static_cast<uint64_t>(E) + gmSlot),
                            static_cast<__ubuf__ void *>(out1Ptr), 0, 1, blks, 0, 0);
        }
    } else {
        uint32_t bytes = outElems * 8u;
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t *>(outGmBase + gmSlot),
                                  reinterpret_cast<__ubuf__ int32_t *>(out0Ptr), 0, 1, bytes, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t *>(outGmBase + static_cast<uint64_t>(E) + gmSlot),
                                  reinterpret_cast<__ubuf__ int32_t *>(out1Ptr), 0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void StoreOutPairFast(
    __gm__ int64_t *outGmBase, GlobalTensor<int64_t> &outGm,
    uint32_t E, uint64_t gmSlot, uint32_t outElems,
    __ubuf__ int64_t *out0Ptr, __ubuf__ int64_t *out1Ptr,
    LocalTensor<int64_t> &out0T, LocalTensor<int64_t> &out1T) {
    (void)outGm; (void)out0T; (void)out1T;
    StoreOutPairRaw(outGmBase, E, gmSlot, outElems, out0Ptr, out1Ptr);
}

// ============================================================================
// MODE 4 (D=2 B=2 K=1, TC2/TC8) & MODE 5 (D=3 B=1 K in {8,16,32,64}, TC1/TC7/TC13)
// ============================================================================
template <typename T>
static __aicore__ inline __ubuf__ T *SmallUbPtr(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ T *>(static_cast<uint64_t>(byteOff));
}

// 1-Wave MTE2 Hybrid MODE=4 leaf (M<=124, M%4==0, N<=128):
//   - Single MTE2 wave at cycle 0 (zero 2-wave stall!)
//   - Pure-batch cores skip bMask + vand completely AND use 1-repeat when batch fits in [0..63] or [64..127]!
//   - ZERO SetMaskCount in jHalf/Ibase32/vconv_s322s64, BG-disjoint sentVec, ZERO trailing MTE3->S!
template <typename DT_X, uint32_t DIM_D>
static __aicore__ inline void RunSmallK1Fn(
    GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
    uint32_t nx, uint32_t M, uint32_t yStart, uint32_t qCnt, float r2) {
    if constexpr (DIM_D != 2u) {
        return;
    } else {
        const uint32_t yEnd = yStart + qCnt;
        const uint32_t xTot = nx * 2u;
        const uint32_t yTot = qCnt * 2u;

        constexpr uint32_t OFF_OUT0    = 0u;      // 1,024 B (128 i64; 32 blocks)
        constexpr uint32_t OFF_OUT1    = 1024u;   // 1,024 B (128 i64; 32 blocks after OFF_OUT0!)
        constexpr uint32_t OFF_XRAW    = 2048u;   // 1,024 B (128*2 f32)
        constexpr uint32_t OFF_YRAW    = 3072u;   // 1,024 B (128*2 f32)
        constexpr uint32_t OFF_XHALF   = 4096u;   //   512 B (128*2 f16)
        constexpr uint32_t OFF_YHALF   = 4608u;   //   512 B (128*2 f16)
        constexpr uint32_t OFF_PTRX    = 5120u;   //    32 B (3 i64)
        constexpr uint32_t OFF_PTRY    = 5152u;   //    32 B (3 i64)
        constexpr uint32_t OFF_JHALF   = 5632u;   //   256 B (%1024=512 BG2, 128 half)
        constexpr uint32_t OFF_SENTVEC = 5888u;   //   256 B (%1024=768 BG3, disjoint from selected & jHalf!)
        constexpr uint32_t OFF_MINOUT  = 6144u;   //   256 B (128 half)
        constexpr uint32_t OFF_NEGONE  = 6400u;   //   512 B (128 i32 = -1)
        constexpr uint32_t OFF_IBASE32 = 6912u;   //   512 B (128 i32)
        constexpr uint32_t OFF_OUT0_32 = 7424u;   //   512 B (128 i32)
        constexpr uint32_t OFF_OUT1_32 = 7936u;   //   512 B (128 i32)
        constexpr uint32_t OFF_SEL0    = 8448u;   //   256 B
        constexpr uint32_t OFF_BMASK   = 8704u;   // 2,048 B (128 rows * 16 B)
        constexpr uint32_t OFF_MASK    = 10752u;  // 2,048 B (128 rows * 16 B)
        constexpr uint32_t OFF_X0      = 13312u;  //   512 B (%1024=0   BG0, 128 f32)
        constexpr uint32_t OFF_X1      = 13824u;  //   512 B (%1024=512 BG2, 128 f32)
        constexpr uint32_t OFF_YBRC    = 14592u;  // 8,192 B (%1024=256 BG1, 128 queries * 2 * 32 B)
        constexpr uint32_t OFF_D2      = 23296u;  // 65,536 B (%1024=768 BG3, 128*128 f32)
        constexpr uint32_t OFF_TMP     = 89088u;  // 65,536 B (%1024=0   BG0, 128*128 f32)

        half sentinel = static_cast<half>(2048.0f);
        __gm__ DT_X *xGmBase = reinterpret_cast<__gm__ DT_X *>(x);
        __gm__ DT_X *yGmBase = reinterpret_cast<__gm__ DT_X *>(y);
        __gm__ int64_t *outGmBase = reinterpret_cast<__gm__ int64_t *>(out);

        __ubuf__ float *xRawPtr    = SmallUbPtr<float>(OFF_XRAW);
        __ubuf__ float *yRawPtr    = SmallUbPtr<float>(OFF_YRAW);
        __ubuf__ float *x0         = SmallUbPtr<float>(OFF_X0);
        __ubuf__ float *x1         = SmallUbPtr<float>(OFF_X1);
        __ubuf__ float *yBrc       = SmallUbPtr<float>(OFF_YBRC);
        __ubuf__ float *d2Ptr      = SmallUbPtr<float>(OFF_D2);
        __ubuf__ float *tmpPtr     = SmallUbPtr<float>(OFF_TMP);
        __ubuf__ half *jHalf       = SmallUbPtr<half>(OFF_JHALF);
        __ubuf__ half *sentVec     = SmallUbPtr<half>(OFF_SENTVEC);
        __ubuf__ half *minOut      = SmallUbPtr<half>(OFF_MINOUT);
        __ubuf__ int32_t *negOneV  = SmallUbPtr<int32_t>(OFF_NEGONE);
        __ubuf__ int32_t *Ibase32  = SmallUbPtr<int32_t>(OFF_IBASE32);
        __ubuf__ int32_t *out0_32  = SmallUbPtr<int32_t>(OFF_OUT0_32);
        __ubuf__ int32_t *out1_32  = SmallUbPtr<int32_t>(OFF_OUT1_32);
        __ubuf__ uint64_t *bMask   = SmallUbPtr<uint64_t>(OFF_BMASK);
        __ubuf__ uint8_t *mPtr0    = SmallUbPtr<uint8_t>(OFF_MASK);
        __ubuf__ uint32_t *selPtr0 = SmallUbPtr<uint32_t>(OFF_SEL0);
        __ubuf__ int64_t *pX       = SmallUbPtr<int64_t>(OFF_PTRX);
        __ubuf__ int64_t *pY       = SmallUbPtr<int64_t>(OFF_PTRY);
        __ubuf__ int64_t *out0     = SmallUbPtr<int64_t>(OFF_OUT0);
        __ubuf__ int64_t *out1     = SmallUbPtr<int64_t>(OFF_OUT1);

        // 1) Fire ALL 4 MTE2 loads back-to-back in ONE wave at cycle 0 (plain copy_gm_to_ubuf when 32B-aligned!)
        copy_gm_to_ubuf_align_b32(SmallUbPtr<int32_t>(OFF_PTRX), reinterpret_cast<__gm__ int32_t *>(ptr_x), 0, 1, 24u, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(SmallUbPtr<int32_t>(OFF_PTRY), reinterpret_cast<__gm__ int32_t *>(ptr_y), 0, 1, 24u, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        if constexpr (sizeof(DT_X) == 4) {
            if (((yStart | qCnt) & 3u) == 0u) {
                copy_gm_to_ubuf(yRawPtr, yGmBase + static_cast<uint64_t>(yStart) * 2u, 0, 1, static_cast<uint16_t>((yTot * 4u) >> 5), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b32(yRawPtr, yGmBase + static_cast<uint64_t>(yStart) * 2u, 0, 1, yTot * 4u, 0, 0, 0, 0);
            }
            if ((nx & 3u) == 0u) {
                copy_gm_to_ubuf(xRawPtr, xGmBase, 0, 1, static_cast<uint16_t>((xTot * 4u) >> 5), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b32(xRawPtr, xGmBase, 0, 1, xTot * 4u, 0, 0, 0, 0);
            }
        } else {
            if (((yStart | qCnt) & 7u) == 0u) {
                copy_gm_to_ubuf(SmallUbPtr<half>(OFF_YHALF), yGmBase + static_cast<uint64_t>(yStart) * 2u, 0, 1, static_cast<uint16_t>((yTot * 2u) >> 5), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b16(SmallUbPtr<half>(OFF_YHALF), yGmBase + static_cast<uint64_t>(yStart) * 2u, 0, 1, yTot * 2u, 0, 0, 0, 0);
            }
            if ((nx & 7u) == 0u) {
                copy_gm_to_ubuf(SmallUbPtr<half>(OFF_XHALF), xGmBase, 0, 1, static_cast<uint16_t>((xTot * 2u) >> 5), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b16(SmallUbPtr<half>(OFF_XHALF), xGmBase, 0, 1, xTot * 2u, 0, 0, 0, 0);
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // 2) Overlapped behind MTE2: seed jHalf + Ibase32 + constants (ZERO SetMaskCount!)
        __ubuf__ uint64_t *seed = reinterpret_cast<__ubuf__ uint64_t *>(jHalf);
        seed[0] = 0x420040003c000000ULL;
        seed[1] = 0x4700460045004400ULL;
        seed[2] = 0x4980490048804800ULL;
        seed[3] = 0x4b804b004a804a00ULL;
        set_flag(PIPE_S, PIPE_V, EVENT_ID4);

        const uint8_t qRep64 = (qCnt > 64u) ? 2u : 1u;
        vector_dup(sentVec, sentinel, 1, 1, 1, 8, 0);
        vector_dup(minOut, sentinel, 1, 1, 1, 8, 0);
        vector_dup(negOneV, static_cast<int32_t>(-1), qRep64, 1, 1, 8, 0);
        vector_dup(selPtr0, static_cast<uint32_t>(reinterpret_cast<uint64_t>(mPtr0)), 1, 1, 1, 8, 0);

        wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(jHalf + 16u, jHalf, static_cast<half>(16.0f), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(jHalf + 32u, jHalf, static_cast<half>(32.0f), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, ~0ULL);
        vadds(jHalf + 64u, jHalf, static_cast<half>(64.0f), 1, 1, 1, 8, 8);
        vconv_f162s32r(Ibase32, jHalf, 1, 1, 1, 8, 4);
        if (qCnt > 64u) {
            PipeBarrier<PIPE_V>();
            vadds(Ibase32 + 64u, Ibase32, static_cast<int32_t>(64), 1, 1, 1, 8, 8);
        }
        if (yStart > 0u) {
            PipeBarrier<PIPE_V>();
            vadds(Ibase32, Ibase32, static_cast<int32_t>(yStart), qRep64, 1, 1, 8, 8);
        }

        // 3) Read ptr_x/ptr_y from UB (overlapped with xRaw/yRaw MTE2!)
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        const int64_t rpx1 = pX[1], rpy1 = pY[1];
        const uint32_t px1 = (rpx1 <= 0) ? 0u : ((rpx1 >= static_cast<int64_t>(nx)) ? nx : static_cast<uint32_t>(rpx1));
        const uint32_t py1 = (rpy1 <= 0) ? 0u : ((rpy1 >= static_cast<int64_t>(M))  ? M  : static_cast<uint32_t>(rpy1));
        const uint64_t m0Lo = (px1 == 0u) ? 0ULL : ((px1 >= 64u) ? ~0ULL : ((1ULL << px1) - 1ULL));
        const uint64_t m0Hi = (px1 <= 64u) ? 0ULL : ((px1 >= 128u) ? ~0ULL : ((1ULL << (px1 - 64u)) - 1ULL));
        const uint64_t mAllLo = (nx >= 64u) ? ~0ULL : ((1ULL << nx) - 1ULL);
        const uint64_t mAllHi = (nx <= 64u) ? 0ULL : ((nx >= 128u) ? ~0ULL : ((1ULL << (nx - 64u)) - 1ULL));
        const uint64_t m1Lo = mAllLo & ~m0Lo;
        const uint64_t m1Hi = mAllHi & ~m0Hi;
        const uint32_t cut = (py1 <= yStart) ? 0u : ((py1 >= yEnd) ? qCnt : (py1 - yStart));
        const bool pureB0 = (cut == qCnt);
        const bool pureB1 = (cut == 0u);
        const bool isPure = pureB0 || pureB1;
        if (!isPure) {
            for (uint32_t q = 0u; q < cut; ++q) {
                bMask[2u * q] = m0Lo;
                bMask[2u * q + 1u] = m0Hi;
            }
            for (uint32_t q = cut; q < qCnt; ++q) {
                bMask[2u * q] = m1Lo;
                bMask[2u * q + 1u] = m1Hi;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        }

        // 4) Receive xRaw/yRaw -> cast + deinterleave X + broadcast Y
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        SetMaskCount();
        if constexpr (sizeof(DT_X) == 2) {
            set_vector_mask(0, yTot);
            vconv_f162f32(yRawPtr, SmallUbPtr<half>(OFF_YHALF), 1, 1, 1, 8, 4);
            set_vector_mask(0, xTot);
            vconv_f162f32(xRawPtr, SmallUbPtr<half>(OFF_XHALF), 1, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
        }
        set_vector_mask(0, xTot);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x0),
                  reinterpret_cast<__ubuf__ uint32_t *>(xRawPtr),
                  reinterpret_cast<__ubuf__ uint32_t *>(xRawPtr), 1, 1, 1, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(x1),
                  reinterpret_cast<__ubuf__ uint32_t *>(xRawPtr),
                  reinterpret_cast<__ubuf__ uint32_t *>(xRawPtr), 1, 1, 2, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);

        const uint8_t q8 = static_cast<uint8_t>(qCnt);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBrc),
              reinterpret_cast<__ubuf__ uint32_t *>(yRawPtr), 1u, 8u,
              static_cast<uint8_t>(yTot >> 3));
        PipeBarrier<PIPE_V>();

        __ubuf__ half *selected = reinterpret_cast<__ubuf__ half *>(tmpPtr);

        if (isPure) {
            const uint64_t vLo = pureB0 ? m0Lo : m1Lo;
            const uint64_t vHi = pureB0 ? m0Hi : m1Hi;
            if ((vLo | vHi) != 0ULL) {
                if (vHi == 0ULL || vLo == 0ULL) {
                    // 1-REPEAT PURE-BATCH ROCKET! (ZERO bMask, ZERO vand, HALF vector compute!)
                    const bool hiHalf = (vLo == 0ULL);
                    const uint64_t vMask = hiHalf ? vHi : vLo;
                    __ubuf__ float *x0h = hiHalf ? (x0 + 64u) : x0;
                    __ubuf__ float *x1h = hiHalf ? (x1 + 64u) : x1;
                    if (~vMask != 0ULL) {
                        set_vector_mask(0ULL, ~vMask);
                        vector_dup(x0h, NanFloat(), 1, 1, 1, 8, 0);
                        vector_dup(x1h, 0.0f, 1, 1, 1, 8, 0);
                    }
                    set_vector_mask(0ULL, ~0ULL);
                    if (hiHalf) {
                        vadds(jHalf, jHalf + 64u, static_cast<half>(0.0f), 1, 1, 1, 8, 8);
                    } else {
                        vadds(jHalf + 64u, jHalf, static_cast<half>(0.0f), 1, 1, 1, 8, 8);
                    }
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();
                    vsub(d2Ptr,  x0h, yBrc,      q8, 1, 1, 0, 8, 0, 2);
                    vsub(tmpPtr, x1h, yBrc + 8u, q8, 1, 1, 0, 8, 0, 2);
                    PipeBarrier<PIPE_V>();
                    vmul(d2Ptr, d2Ptr, d2Ptr, q8, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmla(d2Ptr, tmpPtr, tmpPtr, q8, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vcmpvs_le(mPtr0, d2Ptr, r2, q8, 1, 1, 8, 8);
                    set_cmpmask(reinterpret_cast<__ubuf__ float *>(selPtr0));
                    PipeBarrier<PIPE_V>();
                    vsel(selected, jHalf, sentVec, static_cast<uint8_t>((q8 + 1u) >> 1), 1, 1, 1, 8, 0, 0, 2);
                    PipeBarrier<PIPE_V>();
                    set_vector_mask(0ULL, ~0ULL);
                    vcmin(minOut, selected, q8, 1, 1, 4, Order_t::ONLY_VALUE);
                } else {
                    // 2-REPEAT PURE-BATCH (ZERO bMask, ZERO vand!)
                    if (~vLo != 0ULL) {
                        set_vector_mask(0ULL, ~vLo);
                        vector_dup(x0, NanFloat(), 1, 1, 1, 8, 0);
                        vector_dup(x1, 0.0f, 1, 1, 1, 8, 0);
                    }
                    if (~vHi != 0ULL) {
                        set_vector_mask(0ULL, ~vHi);
                        vector_dup(x0 + 64u, NanFloat(), 1, 1, 1, 8, 0);
                        vector_dup(x1 + 64u, 0.0f, 1, 1, 1, 8, 0);
                    }
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();
                    const uint8_t totRep = static_cast<uint8_t>(qCnt * 2u);
                    vsub(d2Ptr,        x0,       yBrc,      q8, 1, 1, 0, 16, 0, 2);
                    vsub(d2Ptr + 64u,  x0 + 64u, yBrc,      q8, 1, 1, 0, 16, 0, 2);
                    vsub(tmpPtr,       x1,       yBrc + 8u, q8, 1, 1, 0, 16, 0, 2);
                    vsub(tmpPtr + 64u, x1 + 64u, yBrc + 8u, q8, 1, 1, 0, 16, 0, 2);
                    PipeBarrier<PIPE_V>();
                    vmul(d2Ptr, d2Ptr, d2Ptr, totRep, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmla(d2Ptr, tmpPtr, tmpPtr, totRep, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vcmpvs_le(mPtr0, d2Ptr, r2, totRep, 1, 1, 8, 8);
                    set_cmpmask(reinterpret_cast<__ubuf__ float *>(selPtr0));
                    PipeBarrier<PIPE_V>();
                    vsel(selected, jHalf, sentVec, q8, 1, 1, 1, 8, 0, 0, 2);
                    PipeBarrier<PIPE_V>();
                    vcmin(minOut, selected, q8, 1, 1, 8, Order_t::ONLY_VALUE);
                }
            }
        } else {
            // Mixed-batch core: zero X tail for initcheck, then 2-rep compute + vand(bMask)
            if (nx < 128u) {
                if (nx < 64u) {
                    set_vector_mask(0ULL, ~mAllLo);
                    vector_dup(x0, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(x1, 0.0f, 1, 1, 1, 8, 0);
                    set_vector_mask(-1, -1);
                    vector_dup(x0 + 64u, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(x1 + 64u, 0.0f, 1, 1, 1, 8, 0);
                } else {
                    set_vector_mask(0ULL, ~mAllHi);
                    vector_dup(x0 + 64u, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(x1 + 64u, 0.0f, 1, 1, 1, 8, 0);
                    set_vector_mask(-1, -1);
                }
            }
            PipeBarrier<PIPE_V>();
            const uint8_t totRep = static_cast<uint8_t>(qCnt * 2u);
            vsub(d2Ptr,        x0,       yBrc,      q8, 1, 1, 0, 16, 0, 2);
            vsub(d2Ptr + 64u,  x0 + 64u, yBrc,      q8, 1, 1, 0, 16, 0, 2);
            vsub(tmpPtr,       x1,       yBrc + 8u, q8, 1, 1, 0, 16, 0, 2);
            vsub(tmpPtr + 64u, x1 + 64u, yBrc + 8u, q8, 1, 1, 0, 16, 0, 2);
            PipeBarrier<PIPE_V>();
            vmul(d2Ptr, d2Ptr, d2Ptr, totRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(d2Ptr, tmpPtr, tmpPtr, totRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vcmpvs_le(mPtr0, d2Ptr, r2, totRep, 1, 1, 8, 8);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            PipeBarrier<PIPE_V>();
            if (qCnt <= 16u) {
                // At blockDim=5 (qCnt=16): 16*8 = 128 u16 = 1 Norm repeat (ZERO SetMaskCount/SetMaskNorm!)
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mPtr0),
                     reinterpret_cast<__ubuf__ uint16_t *>(mPtr0),
                     reinterpret_cast<__ubuf__ uint16_t *>(bMask), 1, 1, 1, 1, 8, 8, 8);
            } else {
                SetMaskCount();
                set_vector_mask(0, qCnt * 8u);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mPtr0),
                     reinterpret_cast<__ubuf__ uint16_t *>(mPtr0),
                     reinterpret_cast<__ubuf__ uint16_t *>(bMask), 1, 1, 1, 1, 8, 8, 8);
                SetMaskNorm();
                set_vector_mask(-1, -1);
            }
            set_cmpmask(reinterpret_cast<__ubuf__ float *>(selPtr0));
            PipeBarrier<PIPE_V>();
            vsel(selected, jHalf, sentVec, q8, 1, 1, 1, 8, 0, 0, 2);
            PipeBarrier<PIPE_V>();
            vcmin(minOut, selected, q8, 1, 1, 8, Order_t::ONLY_VALUE);
        }
        PipeBarrier<PIPE_V>();

        // 5) Final int32 -> int64 + 1-inst 2-burst MTE3 emit (ZERO SetMaskCount, ZERO trailing MTE3->S!)
        set_vector_mask(-1, -1);
        vcmpvs_lt(mPtr0, minOut, sentinel, 1, 1, 1, 8, 8);
        vconv_f162s32r(out1_32, minOut, qRep64, 1, 1, 8, 4);
        set_cmpmask(reinterpret_cast<__ubuf__ float *>(selPtr0));
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ float *>(out1_32),
             reinterpret_cast<__ubuf__ float *>(out1_32),
             reinterpret_cast<__ubuf__ float *>(negOneV), qRep64, 1, 1, 1, 8, 8, 0, 2);
        vsel(reinterpret_cast<__ubuf__ float *>(out0_32),
             reinterpret_cast<__ubuf__ float *>(Ibase32),
             reinterpret_cast<__ubuf__ float *>(negOneV), qRep64, 1, 1, 1, 8, 8, 0, 2);
        PipeBarrier<PIPE_V>();
        const uint8_t rep32 = static_cast<uint8_t>((qCnt + 31u) >> 5);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(out0, out0_32, rep32, 1, 1, 8, 4);
        vconv_s322s64(out1, out1_32, rep32, 1, 1, 8, 4);
        set_vector_mask(-1, -1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        uint16_t blks = static_cast<uint16_t>(qCnt >> 2);
        copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + static_cast<uint64_t>(yStart)),
                        static_cast<__ubuf__ void *>(out0),
                        0, 2, blks,
                        static_cast<uint16_t>(32u - blks),
                        static_cast<uint16_t>((M - qCnt) >> 2));
    }
}

constexpr uint32_t SMALL_B1_Y_BLOCKS = 138240u;
constexpr uint32_t SMALL_B1_MASK_STRIDE = 64u;
constexpr uint32_t SMALL_B1_SOA_STRIDE = 576u;
static_assert(SMALL_B1_Y_BLOCKS + 512u * 3u * 32u <= 192u * 1024u,
              "Broadcast blocks must fit in UB even when a single core owns all queries.");

// The compacted lists reuse the distance panel. Define the K slots read by
// the pack operation after all distances have been consumed, even for zero hits.
static __aicore__ inline void InitSmallB1Results(
    __ubuf__ int32_t *scratch, uint32_t queries, uint64_t kMask) {
    SetMaskNorm();
    set_vector_mask(0ULL, kMask);
    vector_dup(scratch, static_cast<int32_t>(-1), static_cast<uint8_t>(queries),
               1, 1, static_cast<uint8_t>(SMALL_B1_SOA_STRIDE >> 3), 0);
    PipeBarrier<PIPE_V>();
}

template <uint32_t DIM_D>
static __aicore__ inline void EvalSmallB1Panel(
    __ubuf__ float *dx, __ubuf__ float *dy,
    __ubuf__ float *x0, __ubuf__ float *x1, __ubuf__ float *x2,
    __ubuf__ float *yBlocks, __ubuf__ uint8_t *mask,
    uint32_t queries, uint8_t xRepeats, float r2) {
    const uint8_t queryRepeats = static_cast<uint8_t>(queries);
    const uint8_t rowBlocks = xRepeats * 8u;
    const uint8_t panelRepeats = static_cast<uint8_t>(queries * xRepeats);
    if constexpr (DIM_D == 3u) {
        if (panelRepeats <= 65u) {
            // 3-plane BG-staggered (dx=%1024=768, dy3=%1024=128, dz3=%1024=384) disjoint from x0/1/2 (0/256/512) & yBlocks (0)!
            __ubuf__ float *dy3 = SmallUbPtr<float>(52352u); // %1024 = 128, 16,640 B -> 68,992 B
            __ubuf__ float *dz3 = SmallUbPtr<float>(69248u); // %1024 = 384, 16,640 B -> 85,888 B <= 109,568 B!
            for (uint32_t tile = 0u; tile < xRepeats; ++tile) {
                uint32_t off = tile * 64u;
                vsub(dx  + off, x0 + off, yBlocks,       queryRepeats, 1, 1, 0, rowBlocks, 0, 3u);
                vsub(dy3 + off, x1 + off, yBlocks + 8u,  queryRepeats, 1, 1, 0, rowBlocks, 0, 3u);
                vsub(dz3 + off, x2 + off, yBlocks + 16u, queryRepeats, 1, 1, 0, rowBlocks, 0, 3u);
            }
            PipeBarrier<PIPE_V>();
            vmul(dx, dx, dx, panelRepeats, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(dx, dy3, dy3, panelRepeats, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(dx, dz3, dz3, panelRepeats, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            if (xRepeats == 8u) {
                vcmpvs_le(mask, dx, r2, panelRepeats, 1, 1, 8, 8);
            } else {
                const uint32_t rowF32 = static_cast<uint32_t>(xRepeats) * 64u;
                uint32_t q = 0u;
                for (; q + 4u <= queries; q += 4u) {
                    vcmpvs_le(mask + (q + 0u) * SMALL_B1_MASK_STRIDE, dx + (q + 0u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
                    vcmpvs_le(mask + (q + 1u) * SMALL_B1_MASK_STRIDE, dx + (q + 1u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
                    vcmpvs_le(mask + (q + 2u) * SMALL_B1_MASK_STRIDE, dx + (q + 2u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
                    vcmpvs_le(mask + (q + 3u) * SMALL_B1_MASK_STRIDE, dx + (q + 3u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
                }
                for (; q < queries; ++q) {
                    vcmpvs_le(mask + q * SMALL_B1_MASK_STRIDE, dx + q * rowF32, r2, xRepeats, 1, 1, 8, 8);
                }
            }
            PipeBarrier<PIPE_V>();
            return;
        }
    }
    uint32_t tile = 0u;
    for (; tile + 4u <= xRepeats; tile += 4u) {
        vsub(dx + (tile + 0u) * 64u, x0 + (tile + 0u) * 64u, yBlocks, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        vsub(dx + (tile + 1u) * 64u, x0 + (tile + 1u) * 64u, yBlocks, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        vsub(dx + (tile + 2u) * 64u, x0 + (tile + 2u) * 64u, yBlocks, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        vsub(dx + (tile + 3u) * 64u, x0 + (tile + 3u) * 64u, yBlocks, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
    }
    for (; tile < xRepeats; ++tile) {
        vsub(dx + tile * 64u, x0 + tile * 64u, yBlocks, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
    }
    PipeBarrier<PIPE_V>();
    vmul(dx, dx, dx, panelRepeats, 1, 1, 1, 8, 8, 8);
    tile = 0u;
    for (; tile + 4u <= xRepeats; tile += 4u) {
        vsub(dy + (tile + 0u) * 64u, x1 + (tile + 0u) * 64u, yBlocks + 8u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        vsub(dy + (tile + 1u) * 64u, x1 + (tile + 1u) * 64u, yBlocks + 8u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        vsub(dy + (tile + 2u) * 64u, x1 + (tile + 2u) * 64u, yBlocks + 8u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        vsub(dy + (tile + 3u) * 64u, x1 + (tile + 3u) * 64u, yBlocks + 8u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
    }
    for (; tile < xRepeats; ++tile) {
        vsub(dy + tile * 64u, x1 + tile * 64u, yBlocks + 8u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
    }
    PipeBarrier<PIPE_V>();
    vmla(dx, dy, dy, panelRepeats, 1, 1, 1, 8, 8, 8);
    if constexpr (DIM_D == 3u) {
        PipeBarrier<PIPE_V>();
        tile = 0u;
        for (; tile + 4u <= xRepeats; tile += 4u) {
            vsub(dy + (tile + 0u) * 64u, x2 + (tile + 0u) * 64u, yBlocks + 16u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
            vsub(dy + (tile + 1u) * 64u, x2 + (tile + 1u) * 64u, yBlocks + 16u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
            vsub(dy + (tile + 2u) * 64u, x2 + (tile + 2u) * 64u, yBlocks + 16u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
            vsub(dy + (tile + 3u) * 64u, x2 + (tile + 3u) * 64u, yBlocks + 16u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        }
        for (; tile < xRepeats; ++tile) {
            vsub(dy + tile * 64u, x2 + tile * 64u, yBlocks + 16u, queryRepeats, 1, 1, 0, rowBlocks, 0, DIM_D);
        }
        PipeBarrier<PIPE_V>();
        vmla(dx, dy, dy, panelRepeats, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    if (xRepeats == 8u) {
        // 8 * 8 B = 64 B == SMALL_B1_MASK_STRIDE -> ONE single vector compare for ALL queries (TC13)!
        vcmpvs_le(mask, dx, r2, panelRepeats, 1, 1, 8, 8);
    } else {
        const uint32_t rowF32 = static_cast<uint32_t>(xRepeats) * 64u;
        uint32_t q = 0u;
        for (; q + 4u <= queries; q += 4u) {
            vcmpvs_le(mask + (q + 0u) * SMALL_B1_MASK_STRIDE, dx + (q + 0u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
            vcmpvs_le(mask + (q + 1u) * SMALL_B1_MASK_STRIDE, dx + (q + 1u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
            vcmpvs_le(mask + (q + 2u) * SMALL_B1_MASK_STRIDE, dx + (q + 2u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
            vcmpvs_le(mask + (q + 3u) * SMALL_B1_MASK_STRIDE, dx + (q + 3u) * rowF32, r2, xRepeats, 1, 1, 8, 8);
        }
        for (; q < queries; ++q) {
            vcmpvs_le(mask + q * SMALL_B1_MASK_STRIDE, dx + q * rowF32, r2, xRepeats, 1, 1, 8, 8);
        }
    }
    PipeBarrier<PIPE_V>();
}

template <uint32_t DIM_D>
inline __attribute__((noinline, section(".text.cold"))) __aicore__ void RunSmallB1MultiChunkCold(
    __gm__ int64_t *outGmBase, uint32_t nx, uint32_t yStart, uint32_t qCnt, uint32_t K, uint32_t E,
    uint8_t evalRep, uint32_t subCap, uint32_t maxQb, uint64_t kPackMask, float r2,
    bool ignoreSame) {
    constexpr uint32_t SOA_STRIDE = SMALL_B1_SOA_STRIDE;
    constexpr uint32_t MSTRIDE = SMALL_B1_MASK_STRIDE;
    constexpr uint32_t MAX_QB = 32u;
    __ubuf__ float *x0 = SmallUbPtr<float>(22528u);
    __ubuf__ float *x1 = x0 + SOA_STRIDE;
    __ubuf__ float *x2 = (DIM_D == 3u) ? (x1 + SOA_STRIDE) : x1;
    __ubuf__ float *yBlocks = SmallUbPtr<float>(SMALL_B1_Y_BLOCKS);
    __ubuf__ float *d2Ptr = SmallUbPtr<float>(35584u);
    __ubuf__ float *tmpPtr = SmallUbPtr<float>(68736u);
    __ubuf__ uint8_t *maskPtr = SmallUbPtr<uint8_t>(109568u);
    __ubuf__ int32_t *idxRamp = SmallUbPtr<int32_t>(112640u);
    __ubuf__ int32_t *scratchJ = SmallUbPtr<int32_t>(35584u);
    __ubuf__ int32_t *J32 = SmallUbPtr<int32_t>(114944u);
    __ubuf__ int32_t *Ibase32 = SmallUbPtr<int32_t>(119040u);
    __ubuf__ int32_t *I32 = SmallUbPtr<int32_t>(123136u);
    __ubuf__ int32_t *negMask = SmallUbPtr<int32_t>(127232u);
    __ubuf__ int64_t *out0Ptr = SmallUbPtr<int64_t>(0u);
    __ubuf__ int64_t *out1Ptr = SmallUbPtr<int64_t>(8192u);

    const uint8_t kBlks = static_cast<uint8_t>(K >> 3);
    const uint16_t kRepStride = static_cast<uint16_t>(K);

    #pragma nounroll
    for (uint32_t qOff = 0u; qOff < qCnt; qOff += maxQb) {
        uint32_t qb = (qCnt - qOff > maxQb) ? maxQb : (qCnt - qOff);
        for (uint32_t sub = 0u; sub < qb; sub += subCap) {
            uint32_t sb = (qb - sub > subCap) ? subCap : (qb - sub);
            EvalSmallB1Panel<DIM_D>(d2Ptr, tmpPtr, x0, x1, x2, yBlocks + (qOff + sub) * DIM_D * 8u,
                                     maskPtr + sub * MSTRIDE, sb, evalRep, r2);
        }
        if (__builtin_expect(ignoreSame && (yStart + qOff) < nx, 0)) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
            __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(maskPtr);
            constexpr uint32_t M64_STRIDE = MSTRIDE >> 3;
            uint32_t lim = nx - (yStart + qOff);
            if (lim > qb) lim = qb;
            for (uint32_t b = 0u; b < lim; ++b) {
                uint32_t qi = yStart + qOff + b;
                m64[b * M64_STRIDE + (qi >> 6)] &= ~(1ULL << (qi & 63u));
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        }
        InitSmallB1Results(scratchJ, qb, kPackMask);
        SetMaskCount();
        set_vector_mask(0, nx);
        for (uint32_t b = 0u; b < qb; ++b) {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratchJ + b * SOA_STRIDE),
                      reinterpret_cast<__ubuf__ uint32_t *>(idxRamp),
                      reinterpret_cast<__ubuf__ uint32_t *>(maskPtr + b * MSTRIDE), 1, 1, 0, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        SetMaskNorm();
        set_vector_mask(0ULL, kPackMask);
        vadds(J32, scratchJ, static_cast<int32_t>(0),
              static_cast<uint8_t>(qb), 1, 1,
              kBlks,
              static_cast<uint8_t>(SOA_STRIDE >> 3));
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(I32, idxRamp, static_cast<int32_t>(yStart + qOff), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(-1, -1);
        uint8_t bRep = static_cast<uint8_t>((qb + 7u) >> 3);
        for (uint32_t kb = 0u; kb < kBlks; ++kb) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + kb * 8u),
                  reinterpret_cast<__ubuf__ uint32_t *>(I32), kBlks, kRepStride, bRep);
        }
        PipeBarrier<PIPE_V>();
        if (qOff > 0u) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        uint32_t outElems = qb * K;
        ConvertJ32AndIbaseToOut64(out0Ptr, out1Ptr, I32, negMask, Ibase32, J32, outElems);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        uint64_t gmSlot = static_cast<uint64_t>(yStart + qOff) * K;
        StoreOutPairRaw(outGmBase, E, gmSlot, outElems, out0Ptr, out1Ptr);
        if (qOff + maxQb < qCnt) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
}

template <typename DT_X, uint32_t DIM_D>
static __aicore__ inline void RunSmallB1FastFn(
    GM_ADDR x, GM_ADDR y, GM_ADDR out,
    uint64_t nKE, uint64_t yRange, float r2, bool ignoreSame) {
    const uint32_t nx = static_cast<uint32_t>(nKE & 0xFFFFULL);
    const uint32_t K = static_cast<uint32_t>((nKE >> 16) & 0xFFFFULL);
    const uint32_t E = static_cast<uint32_t>(nKE >> 32);
    const uint32_t yStart = static_cast<uint32_t>(yRange & 0xFFFFFFFFULL);
    const uint32_t yEnd = static_cast<uint32_t>(yRange >> 32);
    const uint32_t qCnt = yEnd - yStart;
    const uint32_t alignedLen = (nx + 63u) & ~63u;
    const uint32_t xTot = nx * DIM_D;
    const uint32_t yTot = qCnt * DIM_D;

    constexpr uint32_t SOA_STRIDE = SMALL_B1_SOA_STRIDE;
    constexpr uint32_t MSTRIDE = SMALL_B1_MASK_STRIDE;
    constexpr uint32_t MAX_QB = 32u;

    constexpr uint32_t OFF_OUT0    = 0u;       // 8,192 B (1,024 i64)
    constexpr uint32_t OFF_OUT1    = 8192u;    // 8,192 B (1,024 i64)
    constexpr uint32_t OFF_XRAW    = 16384u;   // 6,144 B
    constexpr uint32_t OFF_XSOA    = 22528u;   // 6,912 B (%1024: x0=0, x1=256, x2=512)
    constexpr uint32_t OFF_YRAW    = 29440u;   // 6,144 B
    constexpr uint32_t OFF_D2      = 35584u;   // 32,768 B (%1024=768, BG6! Aliases SCRATCHJ 32*576*4=73,728B -> 109,312B!)
    constexpr uint32_t OFF_TMP     = 68736u;   // 32,768 B (%1024=128, BG1 -> ends 101,504B <= OFF_MASK!)
    constexpr uint32_t OFF_MASK    = 109568u;  // 32 * 64 = 2,048 B (>= 109,312 B!)
    constexpr uint32_t OFF_IDXRAMP = 112640u;  // 576 * 4 = 2,304 B
    constexpr uint32_t OFF_J32     = 114944u;  // 1,024 * 4 = 4,096 B
    constexpr uint32_t OFF_IBASE32 = 119040u;  // 1,024 * 4 = 4,096 B
    constexpr uint32_t OFF_I32     = 123136u;  // 1,024 * 4 = 4,096 B
    constexpr uint32_t OFF_NEGMASK = 127232u;  // 1,024 * 4 = 4,096 B
    constexpr uint32_t OFF_PAT0    = 131328u;  // 256 B (single 64-word period-3 table; offsets 0, 16, 8!)
    constexpr uint32_t OFF_XHALF   = 131584u;  // 3,072 B
    constexpr uint32_t OFF_YHALF   = 134656u;  // 3,072 B (ends 137,728 <= 138,240 SMALL_B1_Y_BLOCKS!)

    __gm__ DT_X *xGmBase = reinterpret_cast<__gm__ DT_X *>(x);
    __gm__ DT_X *yGmBase = reinterpret_cast<__gm__ DT_X *>(y);
    __gm__ int64_t *outGmBase = reinterpret_cast<__gm__ int64_t *>(out);

    __ubuf__ float *xRawPtr = SmallUbPtr<float>(OFF_XRAW);
    __ubuf__ float *x0 = SmallUbPtr<float>(OFF_XSOA);
    __ubuf__ float *x1 = x0 + SOA_STRIDE;
    __ubuf__ float *x2 = (DIM_D == 3u) ? (x1 + SOA_STRIDE) : x1;
    __ubuf__ float *yRawPtr = SmallUbPtr<float>(OFF_YRAW);
    __ubuf__ float *yBlocks = SmallUbPtr<float>(SMALL_B1_Y_BLOCKS);
    __ubuf__ float *d2Ptr = SmallUbPtr<float>(OFF_D2);
    __ubuf__ float *tmpPtr = SmallUbPtr<float>(OFF_TMP);
    __ubuf__ uint8_t *maskPtr = SmallUbPtr<uint8_t>(OFF_MASK);
    __ubuf__ int32_t *idxRamp = SmallUbPtr<int32_t>(OFF_IDXRAMP);
    __ubuf__ int32_t *scratchJ = SmallUbPtr<int32_t>(OFF_D2);
    __ubuf__ int32_t *J32 = SmallUbPtr<int32_t>(OFF_J32);
    __ubuf__ int32_t *Ibase32 = SmallUbPtr<int32_t>(OFF_IBASE32);
    __ubuf__ int32_t *I32 = SmallUbPtr<int32_t>(OFF_I32);
    __ubuf__ int32_t *negMask = SmallUbPtr<int32_t>(OFF_NEGMASK);
    __ubuf__ int64_t *out0Ptr = SmallUbPtr<int64_t>(OFF_OUT0);
    __ubuf__ int64_t *out1Ptr = SmallUbPtr<int64_t>(OFF_OUT1);

    // 1) Fire X & Y MTE2 in ONE single wave at cycle 0!
    if constexpr (sizeof(DT_X) == 4) {
        const uint32_t yBytes = yTot * 4u;
        const uint32_t xBytes = xTot * 4u;
        if ((((yStart * DIM_D * 4u) | yBytes) & 31u) == 0u) {
            copy_gm_to_ubuf(yRawPtr, yGmBase + static_cast<uint64_t>(yStart) * DIM_D, 0, 1, static_cast<uint16_t>(yBytes >> 5), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(yRawPtr, yGmBase + static_cast<uint64_t>(yStart) * DIM_D, 0, 1, yBytes, 0, 0, 0, 0);
        }
        if ((xBytes & 31u) == 0u) {
            copy_gm_to_ubuf(xRawPtr, xGmBase, 0, 1, static_cast<uint16_t>(xBytes >> 5), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(xRawPtr, xGmBase, 0, 1, xBytes, 0, 0, 0, 0);
        }
    } else {
        const uint32_t yBytes = yTot * 2u;
        const uint32_t xBytes = xTot * 2u;
        if ((((yStart * DIM_D * 2u) | yBytes) & 31u) == 0u) {
            copy_gm_to_ubuf(SmallUbPtr<half>(OFF_YHALF), yGmBase + static_cast<uint64_t>(yStart) * DIM_D, 0, 1, static_cast<uint16_t>(yBytes >> 5), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(SmallUbPtr<half>(OFF_YHALF), yGmBase + static_cast<uint64_t>(yStart) * DIM_D, 0, 1, yBytes, 0, 0, 0, 0);
        }
        if ((xBytes & 31u) == 0u) {
            copy_gm_to_ubuf(SmallUbPtr<half>(OFF_XHALF), xGmBase, 0, 1, static_cast<uint16_t>(xBytes >> 5), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(SmallUbPtr<half>(OFF_XHALF), xGmBase, 0, 1, xBytes, 0, 0, 0, 0);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    // 2) Overlapped behind MTE2: seed idxRamp + merged pat3/idxRamp barriers + tail-only x0/1/2 zero!
    __ubuf__ uint64_t *ir64 = reinterpret_cast<__ubuf__ uint64_t *>(idxRamp);
    ir64[0] = 0x0000000100000000ULL;
    ir64[1] = 0x0000000300000002ULL;
    ir64[2] = 0x0000000500000004ULL;
    ir64[3] = 0x0000000700000006ULL;
    ir64[4] = 0x0000000900000008ULL;
    ir64[5] = 0x0000000b0000000aULL;
    ir64[6] = 0x0000000d0000000cULL;
    ir64[7] = 0x0000000f0000000eULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);

    if (nx < alignedLen) {
        const uint32_t tailOff = alignedLen - 64u;
        vector_dup(x0 + tailOff, 0.0f, 1, 1, 1, 8, 0);
        vector_dup(x1 + tailOff, 0.0f, 1, 1, 1, 8, 0);
        if constexpr (DIM_D == 3u) vector_dup(x2 + tailOff, 0.0f, 1, 1, 1, 8, 0);
    }

    static constexpr uint64_t M0 = 0x9249249249249249ULL;
    static constexpr uint64_t M1 = 0x2492492492492492ULL;
    static constexpr uint64_t M2 = 0x4924924924924924ULL;
    static constexpr uint32_t P0 = 0x49249249u, P1 = 0x92492492u, P2 = 0x24924924u;
    __ubuf__ uint32_t *patP = SmallUbPtr<uint32_t>(OFF_PAT0);

    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    if constexpr (DIM_D == 3u) {
        set_vector_mask(0ULL, M0);
        vector_dup(patP, P0, 1, 1, 1, 8, 0);
    }
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(idxRamp + 16u, idxRamp, static_cast<int32_t>(16), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    if constexpr (DIM_D == 3u) {
        set_vector_mask(0ULL, M1);
        vector_dup(patP, P1, 1, 1, 1, 8, 0);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(idxRamp + 32u, idxRamp, static_cast<int32_t>(32), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    if constexpr (DIM_D == 3u) {
        set_vector_mask(0ULL, M2);
        vector_dup(patP, P2, 1, 1, 1, 8, 0);
    }
    // Hide I32 + Ibase32 (vbrcb) completely behind in-flight MTE2 (ZERO critical-path latency on TC1/7/13!)
    const uint64_t kPackMask = (K == 64u) ? ~0ULL : ((1ULL << K) - 1ULL);
    const uint8_t evalRep = static_cast<uint8_t>(alignedLen >> 6);
    const uint32_t outCapQ = 1024u / K;
    const uint32_t maxQb = (outCapQ < MAX_QB) ? outCapQ : MAX_QB;
    const uint32_t planeCap = 8192u / alignedLen;
    const uint32_t subCap = (planeCap < maxQb) ? planeCap : maxQb;
    const uint8_t kBlks = static_cast<uint8_t>(K >> 3);
    const uint16_t kRepStride = static_cast<uint16_t>(K);
    const bool fastSingleChunk = (qCnt <= subCap);
    const uint32_t qPad = ((qCnt + 3u) & ~3u);
    const bool canPad64 = fastSingleChunk && ((qPad * K) <= 1024u) && (qPad <= MAX_QB);
    const uint32_t qWork = canPad64 ? qPad : qCnt;

    if (fastSingleChunk) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(I32, idxRamp, static_cast<int32_t>(yStart), 1, 1, 1, 8, 8);
    }
    set_vector_mask(-1, -1);
    if (nx > 64u) {
        vadds(idxRamp + 64u, idxRamp, static_cast<int32_t>(64), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    } else if (fastSingleChunk) {
        PipeBarrier<PIPE_V>();
    }
    if (fastSingleChunk) {
        uint8_t bRep = static_cast<uint8_t>((qWork + 7u) >> 3);
        uint32_t kb = 0u;
        for (; kb + 2u <= kBlks; kb += 2u) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + (kb + 0u) * 8u),
                  reinterpret_cast<__ubuf__ uint32_t *>(I32), kBlks, kRepStride, bRep);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + (kb + 1u) * 8u),
                  reinterpret_cast<__ubuf__ uint32_t *>(I32), kBlks, kRepStride, bRep);
        }
        if (kb < kBlks) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + kb * 8u),
                  reinterpret_cast<__ubuf__ uint32_t *>(I32), kBlks, kRepStride, bRep);
        }
    }
    if (nx > 128u) {
        vadds(idxRamp + 128u, idxRamp, static_cast<int32_t>(128), 2, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    if (nx > 256u) {
        vadds(idxRamp + 256u, idxRamp, static_cast<int32_t>(256), 4, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (sizeof(DT_X) == 2) {
        SetMaskCount();
        set_vector_mask(0, yTot);
        vconv_f162f32(yRawPtr, SmallUbPtr<half>(OFF_YHALF), 1, 1, 1, 8, 4);
        set_vector_mask(0, xTot);
        vconv_f162f32(xRawPtr, SmallUbPtr<half>(OFF_XHALF), 1, 1, 1, 8, 4);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
    }
    if ((yTot & 7u) != 0u) {
        set_vector_mask(0ULL, 0xFFULL & (~0ULL << (yTot & 7u)));
        vector_dup(yRawPtr + (yTot & ~7u), 0.0f, 1, 1, 1, 8, 0);
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
    }
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yBlocks),
          reinterpret_cast<__ubuf__ uint32_t *>(yRawPtr), 1u, 8u,
          static_cast<uint8_t>((yTot + 7u) >> 3));
    if constexpr (DIM_D == 2u) {
        DeinterleaveAosToSoaPtr<2u>(x0, x1, x1, xRawPtr, nullptr, nx);
    } else {
        __ubuf__ uint32_t *p = SmallUbPtr<uint32_t>(OFF_PAT0);
        Deinterleave3DPat3(x0, x1, x2, xRawPtr, p, p + 16u, p + 8u, nx);
    }

    if (__builtin_expect(!fastSingleChunk, 0)) {
        RunSmallB1MultiChunkCold<DIM_D>(outGmBase, nx, yStart, qCnt, K, E, evalRep, subCap, maxQb, kPackMask, r2, ignoreSame);
        return;
    }

    EvalSmallB1Panel<DIM_D>(d2Ptr, tmpPtr, x0, x1, x2, yBlocks, maskPtr, qCnt, evalRep, r2);

    if (__builtin_expect(ignoreSame && yStart < nx, 0)) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
        __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(maskPtr);
        constexpr uint32_t M64_STRIDE = MSTRIDE >> 3;
        uint32_t lim = nx - yStart;
        if (lim > qCnt) lim = qCnt;
        for (uint32_t b = 0u; b < lim; ++b) {
            uint32_t qi = yStart + b;
            m64[b * M64_STRIDE + (qi >> 6)] &= ~(1ULL << (qi & 63u));
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    }

    InitSmallB1Results(scratchJ, qWork, kPackMask);
    SetMaskCount();
    set_vector_mask(0, nx);
    uint32_t b = 0u;
    for (; b + 4u <= qCnt; b += 4u) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratchJ + (b + 0u) * SOA_STRIDE),
                  reinterpret_cast<__ubuf__ uint32_t *>(idxRamp),
                  reinterpret_cast<__ubuf__ uint32_t *>(maskPtr + (b + 0u) * MSTRIDE), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratchJ + (b + 1u) * SOA_STRIDE),
                  reinterpret_cast<__ubuf__ uint32_t *>(idxRamp),
                  reinterpret_cast<__ubuf__ uint32_t *>(maskPtr + (b + 1u) * MSTRIDE), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratchJ + (b + 2u) * SOA_STRIDE),
                  reinterpret_cast<__ubuf__ uint32_t *>(idxRamp),
                  reinterpret_cast<__ubuf__ uint32_t *>(maskPtr + (b + 2u) * MSTRIDE), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratchJ + (b + 3u) * SOA_STRIDE),
                  reinterpret_cast<__ubuf__ uint32_t *>(idxRamp),
                  reinterpret_cast<__ubuf__ uint32_t *>(maskPtr + (b + 3u) * MSTRIDE), 1, 1, 0, 8, 8);
    }
    for (; b < qCnt; ++b) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratchJ + b * SOA_STRIDE),
                  reinterpret_cast<__ubuf__ uint32_t *>(idxRamp),
                  reinterpret_cast<__ubuf__ uint32_t *>(maskPtr + b * MSTRIDE), 1, 1, 0, 8, 8);
    }
    PipeBarrier<PIPE_V>();

    SetMaskNorm();
    set_vector_mask(0ULL, kPackMask);
    vadds(J32, scratchJ, static_cast<int32_t>(0),
          static_cast<uint8_t>(qWork), 1, 1,
          kBlks,
          static_cast<uint8_t>(SOA_STRIDE >> 3));
    PipeBarrier<PIPE_V>();

    const uint32_t outElems = qCnt * K;
    const uint32_t workElems = qWork * K;
    if ((workElems & 63u) == 0u) {
        set_vector_mask(-1, -1);
        const uint8_t rep64 = static_cast<uint8_t>(workElems >> 6);
        const uint8_t rep32 = static_cast<uint8_t>((outElems + 31u) >> 5);
        vmins(negMask, J32, static_cast<int32_t>(0), rep64, 1, 1, 8, 8, false, false);
        PipeBarrier<PIPE_V>();
        vor(reinterpret_cast<__ubuf__ uint16_t *>(I32),
            reinterpret_cast<__ubuf__ uint16_t *>(Ibase32),
            reinterpret_cast<__ubuf__ uint16_t *>(negMask),
            rep64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(out0Ptr, I32, rep32, 1, 1, 8, 4);
        vconv_s322s64(out1Ptr, J32, rep32, 1, 1, 8, 4);
        set_vector_mask(-1, -1);
    } else {
        ConvertJ32AndIbaseToOut64(out0Ptr, out1Ptr, I32, negMask, Ibase32, J32, outElems);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

    const uint64_t gmSlot = static_cast<uint64_t>(yStart) * K;
    const uint16_t blks = static_cast<uint16_t>(outElems >> 2);
    copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + gmSlot),
                    static_cast<__ubuf__ void *>(out0Ptr),
                    0, 2, blks,
                    static_cast<uint16_t>(256u - blks),
                    static_cast<uint16_t>((E - outElems) >> 2));
}

template <typename DT_X, uint32_t DIM_D>
class KernelRadiusSmall {
public:
    static constexpr uint32_t TILE_X = 512u;
    static constexpr uint32_t SOA_STRIDE = 576u;      // 512 + 64 (multiple of 64)
    static constexpr uint32_t SCRATCH_STRIDE = 576u;  // 576 / 8 = 72 <= 255
    static constexpr uint32_t MASK_BYTE_STRIDE = 96u; // 64B real + 32B sentinel 0xFF
    static constexpr uint32_t MASK_U64_STRIDE = 12u;
    static constexpr uint32_t MAX_QB = 16u;
    static constexpr uint32_t OUT_CAP = 1024u;

    static constexpr uint32_t OFF_OUT0     = 0u;
    static constexpr uint32_t OFF_OUT1     = OFF_OUT0 + OUT_CAP * 8u;
    static constexpr uint32_t OFF_XRAW     = OFF_OUT1 + OUT_CAP * 8u;
    static constexpr uint32_t OFF_XSOA     = OFF_XRAW + TILE_X * DIM_D * 4u;
    static constexpr uint32_t OFF_D2       = OFF_XSOA + SOA_STRIDE * DIM_D * 4u;
    static constexpr uint32_t OFF_TMP      = OFF_D2 + 4u * SOA_STRIDE * 4u;
    static constexpr uint32_t OFF_MASK     = OFF_TMP + 4u * SOA_STRIDE * 4u;
    static constexpr uint32_t OFF_YRAW     = OFF_MASK + MAX_QB * MASK_BYTE_STRIDE;
    static constexpr uint32_t OFF_IDXRAMP  = OFF_YRAW + 256u;
    static constexpr uint32_t OFF_SCRATCHJ = OFF_IDXRAMP + SOA_STRIDE * 4u;
    static constexpr uint32_t OFF_J32      = OFF_SCRATCHJ + MAX_QB * SCRATCH_STRIDE * 4u;
    static constexpr uint32_t OFF_IBASE32  = OFF_J32 + OUT_CAP * 4u;
    static constexpr uint32_t OFF_I32      = OFF_IBASE32 + OUT_CAP * 4u;
    static constexpr uint32_t OFF_NEGMASK  = OFF_I32 + OUT_CAP * 4u;
    static constexpr uint32_t OFF_JPACKOFF = OFF_NEGMASK + OUT_CAP * 4u;
    static constexpr uint32_t OFF_XHALF    = OFF_JPACKOFF + OUT_CAP * 4u;
    static constexpr uint32_t OFF_YHALF    = OFF_XHALF + ((sizeof(DT_X) == 2) ? (TILE_X * DIM_D * 2u) : 0u);
    static constexpr uint32_t OFF_OFF3     = OFF_YHALF + ((sizeof(DT_X) == 2) ? 256u : 0u);
    static constexpr uint32_t OFF_PTRX     = OFF_OFF3 + ((DIM_D == 3u) ? (TILE_X * 4u) : 0u);
    static constexpr uint32_t OFF_PTRY     = OFF_PTRX + PTR_CACHE_MAX * 8u;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
                                uint32_t N, uint32_t M, uint32_t numBatches, uint32_t K,
                                float r2, bool ignoreSame, uint32_t E) {
        N_ = N; M_ = M; numBatches_ = numBatches; K_ = K;
        r2_ = r2; ignoreSame_ = ignoreSame; E_ = E;
        xGmBase_ = reinterpret_cast<__gm__ DT_X *>(x);
        yGmBase_ = reinterpret_cast<__gm__ DT_X *>(y);
        ptrXGmBase_ = reinterpret_cast<__gm__ int64_t *>(ptr_x);
        ptrYGmBase_ = reinterpret_cast<__gm__ int64_t *>(ptr_y);
        outGmBase_ = reinterpret_cast<__gm__ int64_t *>(out);
        ptrCached_ = (numBatches_ > 1u && (numBatches_ + 1u <= PTR_CACHE_MAX));
    }

    template <typename T>
    static __aicore__ inline __ubuf__ T *Ptr(uint32_t byteOff) {
        return reinterpret_cast<__ubuf__ T *>(static_cast<uint64_t>(byteOff));
    }

    __aicore__ inline uint32_t GetPtrX(uint32_t idx) {
        if (idx == 0u) return 0u;
        if (idx >= numBatches_) return N_;
        int64_t v = ptrCached_ ? Ptr<int64_t>(OFF_PTRX)[idx] : ptrXGmBase_[idx];
        if (v < 0) return 0u;
        if (v > static_cast<int64_t>(N_)) return N_;
        return static_cast<uint32_t>(v);
    }

    __aicore__ inline uint32_t GetPtrY(uint32_t idx) {
        if (idx == 0u) return 0u;
        if (idx >= numBatches_) return M_;
        int64_t v = ptrCached_ ? Ptr<int64_t>(OFF_PTRY)[idx] : ptrYGmBase_[idx];
        if (v < 0) return 0u;
        if (v > static_cast<int64_t>(M_)) return M_;
        return static_cast<uint32_t>(v);
    }

    __aicore__ inline uint32_t FindFirstBatch(uint32_t yStart) {
        uint32_t lo = 0u, hi = numBatches_;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (GetPtrY(mid + 1u) <= yStart) lo = mid + 1u;
            else hi = mid;
        }
        return lo;
    }

    // Isolated cold general MODE=0 engine (odd-K / multi-batch K>1)
    __attribute__((noinline, section(".text.cold"))) __aicore__ void RunSmallGeneral(uint32_t yStart, uint32_t yEnd) {
        const uint32_t nx = N_;
        const uint32_t alignedLen = (nx + 63u) & ~63u;
        const uint8_t rep = static_cast<uint8_t>(alignedLen >> 6);
        const uint32_t nWords = alignedLen >> 6;

        __ubuf__ float *xRawPtr = Ptr<float>(OFF_XRAW);
        __ubuf__ float *x0 = Ptr<float>(OFF_XSOA);
        __ubuf__ float *x1 = x0 + SOA_STRIDE;
        __ubuf__ float *x2 = (DIM_D == 3u) ? (x1 + SOA_STRIDE) : x1;
        __ubuf__ float *d2Ptr = Ptr<float>(OFF_D2);
        __ubuf__ float *tmpPtr = Ptr<float>(OFF_TMP);
        __ubuf__ uint8_t *maskPtr = Ptr<uint8_t>(OFF_MASK);
        __ubuf__ float *yRawPtr = Ptr<float>(OFF_YRAW);
        __ubuf__ int32_t *idxRamp = Ptr<int32_t>(OFF_IDXRAMP);
        __ubuf__ int32_t *scratchJ = Ptr<int32_t>(OFF_SCRATCHJ);
        __ubuf__ int32_t *J32 = Ptr<int32_t>(OFF_J32);
        __ubuf__ int32_t *Ibase32 = Ptr<int32_t>(OFF_IBASE32);
        __ubuf__ int32_t *I32 = Ptr<int32_t>(OFF_I32);
        __ubuf__ int32_t *negMask = Ptr<int32_t>(OFF_NEGMASK);
        __ubuf__ uint32_t *jPackOff = Ptr<uint32_t>(OFF_JPACKOFF);
        __ubuf__ int64_t *out0Ptr = Ptr<int64_t>(OFF_OUT0);
        __ubuf__ int64_t *out1Ptr = Ptr<int64_t>(OFF_OUT1);
        __ubuf__ uint32_t *off3Ptr = (DIM_D == 3u) ? Ptr<uint32_t>(OFF_OFF3) : nullptr;

        uint32_t qbCap = OUT_CAP / K_;
        if (qbCap > MAX_QB) qbCap = MAX_QB;
        uint32_t firstQCnt = (yEnd - yStart > qbCap) ? qbCap : (yEnd - yStart);
        uint32_t xTot = nx * DIM_D;
        uint32_t yTot0 = firstQCnt * DIM_D;
        bool needMaskClip = (numBatches_ > 1u) || ignoreSame_;
        bool kMult8 = ((K_ & 7u) == 0u);

        // 1) Fire ALL raw align MTE2 loads back-to-back in ONE wave!
        if (ptrCached_) {
            uint32_t pBytes = (numBatches_ + 1u) * 8u;
            copy_gm_to_ubuf_align_b32(Ptr<int32_t>(OFF_PTRX), reinterpret_cast<__gm__ int32_t *>(ptrXGmBase_), 0, 1, pBytes, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32(Ptr<int32_t>(OFF_PTRY), reinterpret_cast<__gm__ int32_t *>(ptrYGmBase_), 0, 1, pBytes, 0, 0, 0, 0);
        }
        if constexpr (sizeof(DT_X) == 4) {
            copy_gm_to_ubuf_align_b32(yRawPtr, yGmBase_ + static_cast<uint64_t>(yStart) * DIM_D, 0, 1, yTot0 * 4u, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
            copy_gm_to_ubuf_align_b32(xRawPtr, xGmBase_, 0, 1, xTot * 4u, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            if (ptrCached_) set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            copy_gm_to_ubuf_align_b16(Ptr<half>(OFF_YHALF), yGmBase_ + static_cast<uint64_t>(yStart) * DIM_D, 0, 1, yTot0 * 2u, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b16(Ptr<half>(OFF_XHALF), xGmBase_, 0, 1, xTot * 2u, 0, 0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        // 2) OVERLAPPED WITH IN-FLIGHT MTE2:
        SetMaskCount();
        set_vector_mask(0, (firstQCnt * MASK_BYTE_STRIDE) >> 2);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(maskPtr), static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
        if (nx < alignedLen) {
            set_vector_mask(0, 64u);
            vector_dup(x0 + (alignedLen - 64u), NanFloat(), 1, 1, 1, 8, 0);
        }
        set_vector_mask(0, K_);
        vector_dup(idxRamp + alignedLen, static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
        if (kMult8 && K_ != 8u && K_ != 16u) {
            for (uint32_t q = 0u; q < firstQCnt; ++q) {
                vector_dup(Ibase32 + q * K_, static_cast<int32_t>(yStart + q), 1, 1, 1, 8, 0);
            }
        }

        for (uint32_t i = 0u; i < 8u; ++i) idxRamp[i] = static_cast<int32_t>(i);
        if constexpr (DIM_D == 3u) {
            __ubuf__ int32_t *o3 = reinterpret_cast<__ubuf__ int32_t *>(off3Ptr);
            for (uint32_t i = 0u; i < 8u; ++i) o3[i] = static_cast<int32_t>(i * 12u);
        }
        uint32_t qStepIbase = 0u;
        if (!kMult8) {
            uint32_t g = K_ & 7u;
            qStepIbase = (g == 4u) ? 2u : ((g == 2u || g == 6u) ? 4u : 8u);
            uint32_t seedQ = (firstQCnt < qStepIbase) ? firstQCnt : qStepIbase;
            __ubuf__ uint32_t *pOff = jPackOff;
            __ubuf__ int32_t *pIb = Ibase32;
            for (uint32_t q = 0u; q < seedQ; ++q) {
                uint32_t rowBase = q * SCRATCH_STRIDE * 4u;
                int32_t val = static_cast<int32_t>(yStart + q);
                uint32_t t = 0u;
                for (; t + 8u <= K_; t += 8u) {
                    uint32_t rb = rowBase + t * 4u;
                    pOff[0] = rb + 0u;  pIb[0] = val; pOff[1] = rb + 4u;  pIb[1] = val;
                    pOff[2] = rb + 8u;  pIb[2] = val; pOff[3] = rb + 12u; pIb[3] = val;
                    pOff[4] = rb + 16u; pIb[4] = val; pOff[5] = rb + 20u; pIb[5] = val;
                    pOff[6] = rb + 24u; pIb[6] = val; pOff[7] = rb + 28u; pIb[7] = val;
                    pOff += 8; pIb += 8;
                }
                uint32_t rem = K_ - t;
                uint32_t rb = rowBase + t * 4u;
                if (rem > 0u) { pOff[0] = rb + 0u;  pIb[0] = val; }
                if (rem > 1u) { pOff[1] = rb + 4u;  pIb[1] = val; }
                if (rem > 2u) { pOff[2] = rb + 8u;  pIb[2] = val; }
                if (rem > 3u) { pOff[3] = rb + 12u; pIb[3] = val; }
                if (rem > 4u) { pOff[4] = rb + 16u; pIb[4] = val; }
                if (rem > 5u) { pOff[5] = rb + 20u; pIb[5] = val; }
                if (rem > 6u) { pOff[6] = rb + 24u; pIb[6] = val; }
                pOff += rem; pIb += rem;
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID4);

        InitLinearRampI32VecOnly(idxRamp, 1, alignedLen);
        if (K_ == 8u || K_ == 16u) {
            SetMaskCount();
            set_vector_mask(0, 16u);
            vadds(I32, idxRamp, static_cast<int32_t>(yStart), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            set_vector_mask(-1, -1);
            uint8_t bRep = static_cast<uint8_t>((firstQCnt + 7u) >> 3);
            if (K_ == 8u) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32),
                      reinterpret_cast<__ubuf__ uint32_t *>(I32), 1u, 8u, bRep);
            } else {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + 0u),
                      reinterpret_cast<__ubuf__ uint32_t *>(I32), 2u, 16u, bRep);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + 8u),
                      reinterpret_cast<__ubuf__ uint32_t *>(I32), 2u, 16u, bRep);
            }
            PipeBarrier<PIPE_V>();
        }
        if constexpr (DIM_D == 3u) {
            uint32_t initLen = (nx + 63u) & ~63u;
            if (initLen < 64u) initLen = 64u;
            InitLinearRampI32VecOnly(reinterpret_cast<__ubuf__ int32_t *>(off3Ptr), 12, initLen);
        }
        if (!kMult8) {
            if (firstQCnt > qStepIbase) {
                SetMaskCount();
                for (uint32_t cur = qStepIbase; cur < firstQCnt; cur <<= 1) {
                    uint32_t copyQ = (firstQCnt - cur < cur) ? (firstQCnt - cur) : cur;
                    set_vector_mask(0, copyQ * K_);
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(jPackOff + cur * K_),
                          reinterpret_cast<__ubuf__ int32_t *>(jPackOff),
                          static_cast<int32_t>(cur * SCRATCH_STRIDE * 4u), 1, 1, 1, 8, 8);
                    vadds(Ibase32 + cur * K_, Ibase32, static_cast<int32_t>(cur), 1, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
            }
            uint32_t jPackTotal = firstQCnt * K_;
            uint32_t jPackAligned = (jPackTotal + 63u) & ~63u;
            if (jPackTotal < jPackAligned) {
                SetMaskNorm();
                set_vector_mask(0ULL, ~((1ULL << (jPackTotal & 63u)) - 1ULL));
                vector_dup(reinterpret_cast<__ubuf__ int32_t *>(jPackOff + (jPackAligned - 64u)),
                           static_cast<int32_t>(0), 1, 1, 1, 8, 0);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
        }

        // 3) Wait X (+ YHalf if fp16) -> Cast + Deinterleave X -> SoA
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (sizeof(DT_X) == 2) {
            SetMaskCount();
            set_vector_mask(0, yTot0);
            vconv_f162f32(yRawPtr, Ptr<half>(OFF_YHALF), 1, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
            set_vector_mask(0, xTot);
            vconv_f162f32(xRawPtr, Ptr<half>(OFF_XHALF), 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
        DeinterleaveAosToSoaPtr<DIM_D>(x0, x1, x2, xRawPtr, off3Ptr, nx);

        if constexpr (sizeof(DT_X) == 4) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        } else {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
            if (ptrCached_) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        }

        const uint64_t packMaskLo = (K_ >= 64u) ? ~0ULL : ((1ULL << K_) - 1ULL);
        const uint32_t sentinelTotal = alignedLen + K_;
        uint32_t rollingB = (numBatches_ > 1u) ? FindFirstBatch(yStart) : 0u;

        for (uint32_t q0 = yStart; q0 < yEnd; q0 += qbCap) {
            uint32_t qCnt = (yEnd - q0 > qbCap) ? qbCap : (yEnd - q0);
            uint32_t outElems = qCnt * K_;
            if (q0 > yStart) {
                if constexpr (sizeof(DT_X) == 4) {
                    copy_gm_to_ubuf_align_b32(yRawPtr, yGmBase_ + static_cast<uint64_t>(q0) * DIM_D, 0, 1, qCnt * DIM_D * 4u, 0, 0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                } else {
                    copy_gm_to_ubuf_align_b16(Ptr<half>(OFF_YHALF), yGmBase_ + static_cast<uint64_t>(q0) * DIM_D, 0, 1, qCnt * DIM_D * 2u, 0, 0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                }
                if (needMaskClip) {
                    SetMaskCount();
                    set_vector_mask(0, (qCnt * MASK_BYTE_STRIDE) >> 2);
                    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(maskPtr), static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                }
                if (!kMult8) {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                }
                if (K_ == 8u || K_ == 16u) {
                    SetMaskCount();
                    set_vector_mask(0, 16u);
                    vadds(I32, idxRamp, static_cast<int32_t>(q0), 1, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    uint8_t bRep = static_cast<uint8_t>((qCnt + 7u) >> 3);
                    if (K_ == 8u) {
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32),
                              reinterpret_cast<__ubuf__ uint32_t *>(I32), 1u, 8u, bRep);
                    } else {
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + 0u),
                              reinterpret_cast<__ubuf__ uint32_t *>(I32), 2u, 16u, bRep);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + 8u),
                              reinterpret_cast<__ubuf__ uint32_t *>(I32), 2u, 16u, bRep);
                    }
                    PipeBarrier<PIPE_V>();
                } else {
                    BuildContiguousIbase32(Ibase32, q0, qCnt, K_);
                }
                if constexpr (sizeof(DT_X) == 4) {
                    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                } else {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    SetMaskCount();
                    set_vector_mask(0, qCnt * DIM_D);
                    vconv_f162f32(yRawPtr, Ptr<half>(OFF_YHALF), 1, 1, 1, 8, 4);
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
                }
            }

            SetMaskNorm();
            set_vector_mask(-1, -1);
            EvalBurstAosRaw<DIM_D>(x0, x1, x2, d2Ptr, tmpPtr, SOA_STRIDE,
                                   maskPtr, MASK_BYTE_STRIDE, yRawPtr, qCnt, r2_, rep);

            if (needMaskClip) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
                __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(maskPtr);
                if (numBatches_ == 1u) {
                    for (uint32_t q = 0u; q < qCnt; ++q) {
                        uint32_t qi = q0 + q;
                        if (qi < nx) m64[q * MASK_U64_STRIDE + (qi >> 6)] &= ~(1ULL << (qi & 63u));
                    }
                } else {
                    for (uint32_t q = 0u; q < qCnt; ++q) {
                        uint32_t qi = q0 + q;
                        while (rollingB < numBatches_ && GetPtrY(rollingB + 1u) <= qi) ++rollingB;
                        __ubuf__ uint64_t *rowM = m64 + q * MASK_U64_STRIDE;
                        uint32_t px0 = 0u, px1 = 0u;
                        bool validQ = false;
                        if (rollingB < numBatches_ && qi >= GetPtrY(rollingB)) {
                            px0 = GetPtrX(rollingB);
                            px1 = GetPtrX(rollingB + 1u);
                            validQ = (px0 < px1);
                        }
                        if (!validQ) {
                            for (uint32_t w = 0u; w < nWords; ++w) rowM[w] = 0ULL;
                        } else {
                            for (uint32_t w = 0u; w < nWords; ++w) {
                                uint32_t wLo = w << 6, wHi = wLo + 64u;
                                if (px1 <= wLo || px0 >= wHi) {
                                    rowM[w] = 0ULL;
                                } else {
                                    uint32_t s = (px0 > wLo) ? (px0 - wLo) : 0u;
                                    uint32_t e = (px1 < wHi) ? (px1 - wLo) : 64u;
                                    uint64_t hiM = (e == 64u) ? ~0ULL : ((1ULL << e) - 1ULL);
                                    uint64_t loM = ~((1ULL << s) - 1ULL);
                                    rowM[w] &= (hiM & loM);
                                }
                            }
                            if (ignoreSame_ && qi >= px0 && qi < px1) {
                                rowM[qi >> 6] &= ~(1ULL << (qi & 63u));
                            }
                        }
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID3);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            }

            SetMaskCount();
            set_vector_mask(0, sentinelTotal);
            for (uint32_t q = 0u; q < qCnt; ++q) {
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(scratchJ + q * SCRATCH_STRIDE),
                          reinterpret_cast<__ubuf__ uint32_t *>(idxRamp),
                          reinterpret_cast<__ubuf__ uint32_t *>(maskPtr + q * MASK_BYTE_STRIDE),
                          1, 1, 0, 8, 8);
            }
            PipeBarrier<PIPE_V>();

            if (kMult8) {
                SetMaskNorm();
                set_vector_mask(0ULL, packMaskLo);
                vadds(J32, scratchJ, static_cast<int32_t>(0),
                      static_cast<uint8_t>(qCnt), 1, 1,
                      static_cast<uint8_t>(K_ >> 3),
                      static_cast<uint8_t>(SCRATCH_STRIDE >> 3));
            } else {
                set_vector_mask(0, outElems);
                uint32_t scratchBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(scratchJ));
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(J32), jPackOff, scratchBase, 8u, 1u);
            }
            PipeBarrier<PIPE_V>();

            ConvertJ32AndIbaseToOut64(out0Ptr, out1Ptr, I32, negMask, Ibase32, J32, outElems);

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            StoreOutPairRaw(outGmBase_, E_, static_cast<uint64_t>(q0) * K_, outElems, out0Ptr, out1Ptr);
            if (q0 + qbCap < yEnd) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                if constexpr (sizeof(DT_X) == 4) {
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
                } else {
                    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
                }
            }
        }
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
    }

    __gm__ DT_X *xGmBase_ = nullptr;
    __gm__ DT_X *yGmBase_ = nullptr;
    __gm__ int64_t *ptrXGmBase_ = nullptr;
    __gm__ int64_t *ptrYGmBase_ = nullptr;
    __gm__ int64_t *outGmBase_ = nullptr;

    uint32_t N_ = 0, M_ = 0, numBatches_ = 0, K_ = 0, E_ = 0;
    float r2_ = 0.0f;
    bool ignoreSame_ = false, ptrCached_ = false;
    uint32_t blkIdx_ = 0, blkNum_ = 1;
};

// ============================================================================
// MODE 2 (DIM_D=2, TC6): 100% Pure AIV_ONLY (ws=0B, ZERO MIX_AIV, ZERO SyncAll, ZERO vgather in Eval!)
//   - Contiguous 4-query-aligned Y partition -> 2x4KB contiguous MTE3 emit (race-free for ALL 1 <= K <= 16!)
//   - Ring-staggered Full In-UB X[0..c0Len) (C0_CAP=6144, covers full N=5000 on TC6!)
//   - Local 8x8 Quantile Grid (64-pt ShellSort64 + 1-pass counting sort + tight per-cell BBox -> Uniform & Gaussian!)
//   - 2-Stage Hierarchical X filter (8 X-strips -> 64 tight cell boxes) over X_SLICE=2048 (99% finish on Slice 0!)
//   - Constant cellX/cellY/cellJ16 pointers per cell, pre-filled sentBits32 in qMask (0 vgather, 0 vor!), in-UB stragglers!
// ============================================================================
// Cold Legacy 2D cell evaluator (K > 4 or ignoreSame_): non-member .text.cold -> keeps MODE=2 hot L1I < 7 KB!
static __attribute__((noinline, section(".text.cold"))) __aicore__ void EvalCellLegacy2DCold(
    __ubuf__ float *evX, __ubuf__ float *evY, __ubuf__ int32_t *evJ32,
    __ubuf__ float *ordY0, __ubuf__ float *ordY1, __ubuf__ int32_t *ordOrig,
    __ubuf__ int16_t *ordHit16, __ubuf__ float *brcBuf,
    __ubuf__ int16_t *cellJ16, __ubuf__ float *cellJF,
    __ubuf__ float *candX, __ubuf__ float *candY,
    __ubuf__ uint8_t *qMask, __ubuf__ uint8_t *ignMask,
    uint32_t firstCnt, uint8_t cRep, uint32_t aligned,
    uint32_t qCnt, uint32_t yOff, uint32_t hBase,
    uint32_t K, float r2, bool ignoreSame,
    uint32_t evalPktC1, uint32_t evalPkt, uint32_t htStrideC1, uint32_t htStrideOther) {
    __ubuf__ int16_t *hitTmp16 = reinterpret_cast<__ubuf__ int16_t *>(candY);
    SetMaskCount();
    set_vector_mask(0, K);
    vector_dup(cellJ16 + aligned, static_cast<int16_t>(-1), 1, 1, 1, 8, 0);
    set_vector_mask(0, firstCnt);
    vconv_s322s16(cellJ16, evJ32, 1, 1, 1, 4, 8);
    if (__builtin_expect(ignoreSame, 0)) {
        vconv_s322f32(cellJF, evJ32, 1, 1, 1, 8, 8);
    }
    SetMaskNorm();
    PipeBarrier<PIPE_V>();

    if (firstCnt < aligned) {
        uint32_t padStart = firstCnt & ~63u;
        uint64_t padMask = ~((1ULL << (firstCnt & 63u)) - 1ULL);
        set_vector_mask(0ULL, padMask);
        vector_dup(evX + padStart, NanFloat(), 1, 1, 1, 8, 0);
        if (__builtin_expect(ignoreSame, 0)) {
            vector_dup(cellJF + padStart, -1.0f, 1, 1, 1, 8, 0);
        }
    }
    set_vector_mask(-1, -1);
    PipeBarrier<PIPE_V>();

    const uint32_t pktStep = (cRep == 1u) ? evalPktC1 : evalPkt;
    const uint32_t htStride = (cRep == 1u) ? htStrideC1 : htStrideOther;
    #pragma nounroll
    for (uint32_t p = 0u; p < qCnt; p += pktStep) {
        uint32_t qb = (qCnt - p > pktStep) ? pktStep : (qCnt - p);
        uint8_t qb8 = static_cast<uint8_t>(qb);
        uint8_t totRep = static_cast<uint8_t>(qb * static_cast<uint32_t>(cRep));

        if (__builtin_expect(cRep == 1u, 1)) {
            uint32_t yPos = yOff + p;
            uint32_t yOffAligned = yPos & ~7u;
            uint32_t lead = yPos & 7u;
            uint8_t brcRep = static_cast<uint8_t>((qb + lead + 7u) >> 3);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcBuf),
                  reinterpret_cast<__ubuf__ uint32_t *>(ordY0 + yOffAligned), 8u, 64u, brcRep);
            PipeBarrier<PIPE_V>();
            vadd(candX, brcBuf + lead * 64u, evX, qb8, 1, 0, 1, 8, 8, 0);
            PipeBarrier<PIPE_V>();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcBuf),
                  reinterpret_cast<__ubuf__ uint32_t *>(ordY1 + yOffAligned), 8u, 64u, brcRep);
            PipeBarrier<PIPE_V>();
            vadd(candY, brcBuf + lead * 64u, evY, qb8, 1, 0, 1, 8, 8, 0);
            PipeBarrier<PIPE_V>();
        } else {
            __ubuf__ float *ny0 = ordY0 + yOff + p;
            __ubuf__ float *ny1 = ordY1 + yOff + p;
            uint32_t b = 0u;
            #pragma nounroll
            for (; b + 4u <= qb; b += 4u) {
                float x0 = ny0[b + 0u], y0v = ny1[b + 0u];
                float x1 = ny0[b + 1u], y1v = ny1[b + 1u];
                float x2 = ny0[b + 2u], y2v = ny1[b + 2u];
                float x3 = ny0[b + 3u], y3v = ny1[b + 3u];
                vadds(candX + (b + 0u) * aligned, evX, x0,  cRep, 1, 1, 8, 8);
                vadds(candY + (b + 0u) * aligned, evY, y0v, cRep, 1, 1, 8, 8);
                vadds(candX + (b + 1u) * aligned, evX, x1,  cRep, 1, 1, 8, 8);
                vadds(candY + (b + 1u) * aligned, evY, y1v, cRep, 1, 1, 8, 8);
                vadds(candX + (b + 2u) * aligned, evX, x2,  cRep, 1, 1, 8, 8);
                vadds(candY + (b + 2u) * aligned, evY, y2v, cRep, 1, 1, 8, 8);
                vadds(candX + (b + 3u) * aligned, evX, x3,  cRep, 1, 1, 8, 8);
                vadds(candY + (b + 3u) * aligned, evY, y3v, cRep, 1, 1, 8, 8);
            }
            for (; b < qb; ++b) {
                float vx = ny0[b], vy = ny1[b];
                vadds(candX + b * aligned, evX, vx, cRep, 1, 1, 8, 8);
                vadds(candY + b * aligned, evY, vy, cRep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
        }
        vmul(candX, candX, candX, totRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vmla(candX, candY, candY, totRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        uint32_t b = 0u;
        #pragma nounroll
        for (; b + 4u <= qb; b += 4u) {
            vcmpvs_le(qMask + (b + 0u) * 32u, candX + (b + 0u) * aligned, r2, cRep, 1, 1, 8, 8);
            vcmpvs_le(qMask + (b + 1u) * 32u, candX + (b + 1u) * aligned, r2, cRep, 1, 1, 8, 8);
            vcmpvs_le(qMask + (b + 2u) * 32u, candX + (b + 2u) * aligned, r2, cRep, 1, 1, 8, 8);
            vcmpvs_le(qMask + (b + 3u) * 32u, candX + (b + 3u) * aligned, r2, cRep, 1, 1, 8, 8);
        }
        for (; b < qb; ++b) {
            vcmpvs_le(qMask + b * 32u, candX + b * aligned, r2, cRep, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(ignoreSame, 0)) {
            #pragma nounroll
            for (uint32_t j = 0u; j < qb; ++j) {
                vcmpvs_ne(ignMask + j * 32u, cellJF, static_cast<float>(ordOrig[yOff + p + j]), cRep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            uint8_t imRep = static_cast<uint8_t>((qb + 7u) >> 3);
            uint64_t im = (cRep == 1u) ? 0x000F000F000F000FULL
                        : ((cRep == 2u) ? 0x00FF00FF00FF00FFULL : 0x0FFF0FFF0FFF0FFFULL);
            set_vector_mask(im, im);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                 reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                 reinterpret_cast<__ubuf__ uint16_t *>(ignMask), imRep, 1, 1, 1, 8, 8, 8);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }

        SetMaskCount();
        set_vector_mask(0, aligned + K);
        b = 0u;
        #pragma nounroll
        for (; b + 4u <= qb; b += 4u) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + (b + 0u) * htStride),
                      reinterpret_cast<__ubuf__ uint16_t *>(cellJ16),
                      reinterpret_cast<__ubuf__ uint16_t *>(qMask + (b + 0u) * 32u), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + (b + 1u) * htStride),
                      reinterpret_cast<__ubuf__ uint16_t *>(cellJ16),
                      reinterpret_cast<__ubuf__ uint16_t *>(qMask + (b + 1u) * 32u), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + (b + 2u) * htStride),
                      reinterpret_cast<__ubuf__ uint16_t *>(cellJ16),
                      reinterpret_cast<__ubuf__ uint16_t *>(qMask + (b + 2u) * 32u), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + (b + 3u) * htStride),
                      reinterpret_cast<__ubuf__ uint16_t *>(cellJ16),
                      reinterpret_cast<__ubuf__ uint16_t *>(qMask + (b + 3u) * 32u), 1, 1, 0, 8, 8);
        }
        for (; b < qb; ++b) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + b * htStride),
                      reinterpret_cast<__ubuf__ uint16_t *>(cellJ16),
                      reinterpret_cast<__ubuf__ uint16_t *>(qMask + b * 32u), 1, 1, 0, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        SetMaskNorm();
        set_vector_mask(0ULL, 0xFFULL);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ordHit16 + (hBase + p) * 16u),
              reinterpret_cast<__ubuf__ int32_t *>(hitTmp16),
              static_cast<int32_t>(0), qb8, 1, 1, 1, static_cast<uint8_t>(htStride >> 4));
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
    }
}

template <typename DT_X>
class KernelRadiusVoxel2D {
public:
    static constexpr uint32_t GRID_G          = 7u;                   // 7x7 fallback for K != 4
    static constexpr uint32_t GRID_CELLS      = GRID_G * GRID_G;
    static constexpr uint32_t X_SLICE0_MAX    = 2048u;                // Covers xResident=1920 (0% secondary HBM reload on TC6!)
    static constexpr uint32_t X_STREAM_TILE   = 2048u;                // Rare Slice 1+ streaming tile (only active cells!)
    static constexpr uint32_t Q_CHUNK         = 1024u;                // Covers full 834 (48c) / 1000 (40c) in 1 pass!
    static constexpr uint32_t ORD_CAP         = 1536u;                // >= 1024 + 64*7 (supports GRID_G up to 8!)
    static constexpr uint32_t CELL_CAP        = 192u;                 // Dynamic cRep in {1,2,3} -> 0 overflow!
    static constexpr uint32_t HIT_TMP_STRIDE  = 224u;                 // 448 B = 14 blocks (cRep in {2,3})
    static constexpr uint32_t HIT_TMP_STRIDE_C1 = 128u;               // 256 B = 8 blocks (cRep == 1, 48*256 == 12,288 B!)
    static constexpr uint32_t EVAL_PKT        = 16u;                  // cRep in {2,3}: 16*192*4 = 12,288 B
    static constexpr uint32_t EVAL_PKT_C1     = 48u;                  // cRep == 1: 48*64*4 = 12,288 B -> 1 burst/cell!

    // Persistent Slice 0 X + Ramp + Constant Masks (0 .. 23,296 B)
    static constexpr uint32_t OFF_CX0         = 0u;                   // 6,144 B (1536 f32)
    static constexpr uint32_t OFF_CX1         = OFF_CX0 + X_SLICE0_MAX * 4u;  // 6,144 B
    static constexpr uint32_t OFF_XRAMP       = OFF_CX1 + X_SLICE0_MAX * 4u;  // 8,192 B (2048 i32)
    static constexpr uint32_t OFF_QMASK1      = OFF_XRAMP + X_STREAM_TILE * 4u;// 20,480 (1,536 B = 48*32 B, word2=sent!)
    static constexpr uint32_t OFF_QMASK2      = OFF_QMASK1 + 1536u;   // 22,016 (512 B, word4=sent!)
    static constexpr uint32_t OFF_QMASK3      = OFF_QMASK2 + 512u;    // 22,528 (512 B, word6=sent!)
    static constexpr uint32_t OFF_KMASK_LAST  = OFF_QMASK3 + 512u;    // 23,040 (256 B = 128 u16)

    // Persistent Chunk Buffers (22,272 .. 80,384 B) — ZERO GM STACK ARRAYS!
    static constexpr uint32_t OFF_ORDY0       = OFF_KMASK_LAST + 256u;// 22,272 (6,144 B = 1536 f32, pre-negated!)
    static constexpr uint32_t OFF_ORDY1       = OFF_ORDY0 + ORD_CAP * 4u;   // 28,416 (6,144 B, pre-negated!)
    static constexpr uint32_t OFF_ORDORIG     = OFF_ORDY1 + ORD_CAP * 4u;   // 34,560 (6,144 B = 1536 i32)
    static constexpr uint32_t OFF_ORIG2ORD    = OFF_ORDORIG + ORD_CAP * 4u; // 40,704 (4,096 B = 1024 u32 hitIdx<<5!)
    static constexpr uint32_t OFF_HIT2YOFF    = OFF_ORIG2ORD + Q_CHUNK * 4u;// 44,800 (2,048 B = 1024 u16 yOff!)
    static constexpr uint32_t OFF_CELLMETA    = OFF_HIT2YOFF + Q_CHUNK * 2u;// 46,848 (768 B: supports up to 64 cells!)
    static constexpr uint32_t OFF_ORDHIT16    = OFF_CELLMETA + 768u;        // 47,616 (32,768 B = 1024*16 i16!)
    static constexpr uint32_t OFF_WORK        = OFF_ORDHIT16 + Q_CHUNK * 32u;// 80,384 B (115.7 KB FREE!)

    // Cell metadata layout inside OFF_CELLMETA (768 B in UB! Supports GRID_G <= 8 -> 64 cells!)
    static constexpr uint32_t OFF_CM_YOFF     = OFF_CELLMETA + 0u;    // 64 u16 = 128 B
    static constexpr uint32_t OFF_CM_HSTART   = OFF_CELLMETA + 128u;  // 64 u16 = 128 B
    static constexpr uint32_t OFF_CM_CNT      = OFF_CELLMETA + 256u;  // 64 u16 = 128 B
    static constexpr uint32_t OFF_CM_USTART   = OFF_CELLMETA + 384u;  // 64 u16 = 128 B
    static constexpr uint32_t OFF_CM_ULEN     = OFF_CELLMETA + 512u;  // 64 u16 = 128 B
    static constexpr uint32_t OFF_CM_QXCUT    = OFF_CELLMETA + 640u;  // 16 f32 = 64 B (uses [0..GRID_G])
    static constexpr uint32_t OFF_CM_QYCUT    = OFF_CELLMETA + 704u;  // 16 f32 = 64 B (uses [0..GRID_G])

    // Overlay A: Process() Slice-0 X load scratch (80,384 .. 98,816 B)
    static constexpr uint32_t OFF_LOAD_RAW    = OFF_WORK;                          // 12,288 B (1536*2*4)
    static constexpr uint32_t OFF_LOAD_HALF   = OFF_LOAD_RAW + X_SLICE0_MAX * 8u;  // 6,144 B (1536*2*2)

    // Overlay B0: Fast Uniform Grid Binning / Vector Quantile Binning of Y (80,384 .. 122,880 B)
    static constexpr uint32_t OFF_B0_Y0       = OFF_WORK;             // 4,096 B
    static constexpr uint32_t OFF_B0_Y1       = OFF_B0_Y0 + 4096u;    // 4,096 B
    static constexpr uint32_t OFF_B0_RAW      = OFF_B0_Y1 + 4096u;    // 8,192 B
    static constexpr uint32_t OFF_B0_HALF     = OFF_B0_RAW + 8192u;   // 4,096 B
    static constexpr uint32_t OFF_B0_STY0     = OFF_B0_HALF + 4096u;  // 4,096 B (also gxF/gxI in Uniform fast-bin!)
    static constexpr uint32_t OFF_B0_STY1     = OFF_B0_STY0 + 4096u;  // 4,096 B (also gyF/gyI in Uniform fast-bin!)
    static constexpr uint32_t OFF_B0_STORIG   = OFF_B0_STY1 + 4096u;  // 4,096 B (also cidI in Uniform fast-bin!)
    static constexpr uint32_t OFF_B0_MX       = OFF_B0_STORIG + 4096u;// 2,048 B (up to 8 * 256 B)
    static constexpr uint32_t OFF_B0_MY       = OFF_B0_MX + 2048u;    // 2,048 B
    static constexpr uint32_t OFF_B0_MTMP     = OFF_B0_MY + 2048u;    // 256 B
    static constexpr uint32_t OFF_B0_MM       = OFF_B0_MTMP + 256u;   // 1,024 B (min/max + sample64)
    static constexpr uint32_t OFF_B0_SCR      = OFF_B0_MM + 1024u;    // 4,096 B
    static constexpr uint32_t OFF_B0_WPOS     = OFF_B0_SCR + 4096u;   // 256 B (64 u16 counting-sort write cursors!)
    static constexpr uint32_t OFF_B0_END      = OFF_B0_WPOS + 256u;   // 122,880 B

    // Overlay B: Slice-0 + Lazy Stream X_TILE=2048 + EvalBurst16 (CELL_CAP=192) (80,384 .. 179,456 B << 192 KB!)
    static constexpr uint32_t OFF_STREAM_X0   = OFF_WORK;                           // 80,384 (8,192 B)
    static constexpr uint32_t OFF_STREAM_X1   = OFF_STREAM_X0 + X_STREAM_TILE * 4u; // 88,576 (8,192 B)
    static constexpr uint32_t OFF_SX0         = OFF_STREAM_X1 + X_STREAM_TILE * 4u; // 96,768 (8,192 B; aliases STREAM_RAW!)
    static constexpr uint32_t OFF_SX1         = OFF_SX0 + X_STREAM_TILE * 4u;       // 104,960 (8,192 B)
    static constexpr uint32_t OFF_SJ          = OFF_SX1 + X_STREAM_TILE * 4u;       // 113,152 (8,192 B; aliases STREAM_HALF!)
    static constexpr uint32_t OFF_STREAM_RAW  = OFF_SX0;                            // 16,384 B (2048*2*4)
    static constexpr uint32_t OFF_STREAM_HALF = OFF_SJ;                             // 8,192 B  (2048*2*2)
    static constexpr uint32_t OFF_T0          = OFF_SJ + X_STREAM_TILE * 4u;        // 121,344 (8,192 B — survives EvalBurst16!)
    static constexpr uint32_t OFF_T1          = OFF_T0 + X_STREAM_TILE * 4u;        // 129,536 (8,192 B)
    static constexpr uint32_t OFF_T2          = OFF_T1 + X_STREAM_TILE * 4u;        // 137,728 (8,192 B -> ends 145,920!)
    static constexpr uint32_t OFF_CELLX       = OFF_T2 + X_STREAM_TILE * 4u;        // 145,920 (768 B = 192 f32)
    static constexpr uint32_t OFF_CELLY       = OFF_CELLX + 768u;                   // 146,688 (768 B)
    static constexpr uint32_t OFF_CELLJ16     = OFF_CELLY + 768u;                   // 147,456 (512 B >= 208*2)
    static constexpr uint32_t OFF_CELLJ32     = OFF_CELLJ16 + 512u;                 // 147,968 (768 B)
    static constexpr uint32_t OFF_CELLJF      = OFF_CELLJ32 + 768u;                 // 768 B
    static constexpr uint32_t OFF_IGNMASK     = OFF_CELLJF + 768u;                  // 1,536 B = 48*32 B
    static constexpr uint32_t OFF_M0          = OFF_IGNMASK + 1536u;                // 256 B
    static constexpr uint32_t OFF_M1          = OFF_M0 + 256u;                      // 256 B
    static constexpr uint32_t OFF_YMLO        = OFF_M1 + 256u;                      // 2,048 B (8 * 256 B batched Y-cell masks!)
    static constexpr uint32_t OFF_YMHI        = OFF_YMLO + 2048u;                   // 2,048 B (8 * 256 B batched Y-cell hi!)
    static constexpr uint32_t OFF_UORD        = OFF_YMHI + 2048u;                   // 2,048 B = 1024 u16 in UB!
    static constexpr uint32_t OFF_UCNT        = OFF_UORD + 2048u;                   // 152,576 (1,024 B = 1024 u8 in UB!)
    static constexpr uint32_t OFF_CELLU_ORD   = OFF_UCNT + 1024u;                   // 153,600 (256 B = 128 u16 in UB!)
    static constexpr uint32_t OFF_CELLU_CNT   = OFF_CELLU_ORD + 256u;               // 153,856 (256 B = 128 u8 in UB!)
    static constexpr uint32_t OFF_CANDX       = ((OFF_CELLU_CNT + 256u) + 1023u) & ~1023u; // BG0, 12,288 B
    static constexpr uint32_t OFF_CANDY       = OFF_CANDX + 12288u + 256u;          // BG2, 12,288 B; aliases hitTmp16!
    static constexpr uint32_t OFF_CELLBASE    = OFF_CANDY + 12288u;                 // 5,888 B (1472 i32 cellBaseByte!)
    static constexpr uint32_t POOL_BYTES      = 196096u;                            // Full 192 KB UB pool!
    static_assert(OFF_CELLBASE + 5888u <= POOL_BYTES, "MODE=2 Legacy Overlay B exceeds POOL_BYTES!");

    // Underfull scan vector scratch (reuses dead OFF_CANDX = 12,288 B!)
    static constexpr uint32_t OFF_LAST16      = OFF_CANDX;                          // 1,024 B (512 i16)
    static constexpr uint32_t OFF_LASTJF      = OFF_CANDX + 1024u;                  // 768 B (192 f32)
    static constexpr uint32_t OFF_UNDER_IDX   = OFF_CANDX + 1792u;                  // 512 B (128 u32)

    // Overlay C: Stage 5 Unpermute (vgatherb) + Ping-Pong 2x4KB Contiguous MTE3 Emit (80,384 .. 147,456 B!)
    static constexpr uint32_t OFF_CHUNKHIT16  = OFF_WORK;                           // 80,384 (32,768 B = 1024*16 i16!)
    static constexpr uint32_t OFF_S5_OUT0A    = OFF_CHUNKHIT16 + 32768u;            // 113,152 (4,096 B)
    static constexpr uint32_t OFF_S5_OUT1A    = OFF_S5_OUT0A + 4096u;               // 117,248 (4,096 B)
    static constexpr uint32_t OFF_S5_OUT0B    = OFF_S5_OUT1A + 4096u;               // 121,344 (4,096 B)
    static constexpr uint32_t OFF_S5_OUT1B    = OFF_S5_OUT0B + 4096u;               // 125,440 (4,096 B)
    static constexpr uint32_t OFF_S5_KMASK    = OFF_S5_OUT1B + 4096u;               // 129,536 (256 B)
    static constexpr uint32_t OFF_S5_J32F     = OFF_S5_KMASK + 256u;                // 129,792 (2,048 B)
    static constexpr uint32_t OFF_S5_SLICE16  = OFF_S5_J32F + 2048u;                // 131,840 (1,024 B)
    static constexpr uint32_t OFF_S5_J32      = OFF_S5_SLICE16 + 1024u;             // 132,864 (2,048 B)
    static constexpr uint32_t OFF_S5_IBASE    = OFF_S5_J32 + 2048u;                 // 134,912 (2,048 B)
    static constexpr uint32_t OFF_S5_I32      = OFF_S5_IBASE + 2048u;               // 136,960 (2,048 B)
    static constexpr uint32_t OFF_S5_IRELOFF  = OFF_S5_I32 + 2048u;                 // 139,008 (4,096 B: also vbrcb tmp8 128*8!)
    static constexpr uint32_t OFF_S5_CHUNKQ   = OFF_S5_IRELOFF + 4096u;             // 143,104 (4,096 B)
    static constexpr uint32_t OFF_S5_PATK     = OFF_S5_CHUNKQ + 4096u;              // 147,200 (256 B -> ends 147,456 << POOL_BYTES!)

    // Overlay 3 (ProcessStreaming2D general fallback: 0 .. 49,024 B << POOL_BYTES!)
    static constexpr uint32_t STRAG_TILE      = 512u;
    static constexpr uint32_t STRAG_SOA       = 512u;
    static constexpr uint32_t STRAG_MSTRIDE   = 64u;
    static constexpr uint32_t OFF_S_RAMP      = 17024u;
    static constexpr uint32_t OFF_S_FX0       = OFF_S_RAMP + STRAG_TILE * 4u;
    static constexpr uint32_t OFF_S_FX1       = OFF_S_FX0 + STRAG_SOA * 4u;
    static constexpr uint32_t OFF_S_FJ        = OFF_S_FX1 + STRAG_SOA * 4u;
    static constexpr uint32_t OFF_S_MASK      = OFF_S_FJ + STRAG_SOA * 4u;
    static constexpr uint32_t OFF_S_SCRATCH   = OFF_S_MASK + 1024u;
    static constexpr uint32_t OFF_S_RAW       = OFF_S_SCRATCH;
    static constexpr uint32_t OFF_S_X0        = OFF_S_RAW + STRAG_TILE * 2u * 4u;
    static constexpr uint32_t OFF_S_X1        = OFF_S_X0 + STRAG_SOA * 4u;
    static constexpr uint32_t OFF_S_D2        = OFF_S_X1 + STRAG_SOA * 4u;
    static constexpr uint32_t OFF_S_TMP       = OFF_S_D2 + 4u * STRAG_SOA * 4u + 128u;
    static constexpr uint32_t OFF_S_OUT0      = OFF_S_SCRATCH;
    static constexpr uint32_t OFF_S_OUT1      = OFF_S_OUT0 + 4096u;
    static constexpr uint32_t OVERLAY_S_END   = OFF_S_TMP + 4u * STRAG_SOA * 4u;

    static_assert(GRID_G >= 4u && GRID_G <= 8u, "MODE=2 GRID_G must be in 4..8!");
    static_assert(Q_CHUNK + GRID_CELLS * 7u <= ORD_CAP, "MODE=2 ORD_CAP too small for GRID_G!");
    static_assert(POOL_BYTES <= 196096u, "MODE=2 POOL_BYTES exceeds 192KB UB!");
    static_assert(OFF_LOAD_HALF + X_SLICE0_MAX * 4u <= POOL_BYTES, "MODE=2 Overlay A exceeds POOL_BYTES!");
    static_assert(OFF_B0_END <= POOL_BYTES, "MODE=2 Overlay B0 exceeds POOL_BYTES!");
    static_assert(OFF_S5_PATK + 256u <= POOL_BYTES, "MODE=2 Stage 5 exceeds POOL_BYTES!");
    static_assert(OVERLAY_S_END <= POOL_BYTES, "MODE=2 Streaming overlay exceeds POOL_BYTES!");
    static_assert((OFF_CANDX & 31u) == 0u && (OFF_CANDY & 31u) == 0u && (OFF_ORDHIT16 & 31u) == 0u &&
                  (OFF_CHUNKHIT16 & 31u) == 0u, "MODE=2 UB buffers must be 32B-aligned!");

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
                                const RadiusTilingData &td) {
        (void)ptr_x;
        (void)ptr_y;
        N_ = td.N;
        M_ = td.M;
        K_ = td.maxNeighbors;
        r_ = td.r;
        r2_ = td.r2;
        ignoreSame_ = (td.flags & 1u) != 0u;
        E_ = td.totalOutElems;
        kStride_ = (K_ <= 8u) ? 8u : 16u;
        blkIdx_ = GetBlockIdx();
        blkNum_ = GetBlockNum();

        xGm_.SetGlobalBuffer((__gm__ DT_X *)x, static_cast<uint64_t>(N_) * 2u);
        yGm_.SetGlobalBuffer((__gm__ DT_X *)y, static_cast<uint64_t>(M_) * 2u);
        outGm_.SetGlobalBuffer((__gm__ int64_t *)out, static_cast<uint64_t>(E_) * 2u);
        outGmBase_ = reinterpret_cast<__gm__ int64_t *>(out);

        pipe_.InitBuffer(poolBuf_, POOL_BYTES);
        poolBase_ = reinterpret_cast<__ubuf__ uint8_t *>(poolBuf_.Get<uint8_t>().GetPhyAddr());
    }

    __aicore__ inline void Process() {
        // 4-query-aligned contiguous partition of M_ across blkNum_ cores (100% race-free for ALL K!)
        uint32_t totalGroups = (M_ + 3u) >> 2;
        uint32_t baseG = totalGroups / blkNum_;
        uint32_t remG = totalGroups % blkNum_;
        uint32_t gStart = blkIdx_ * baseG + (blkIdx_ < remG ? blkIdx_ : remG);
        uint32_t gCnt = baseG + (blkIdx_ < remG ? 1u : 0u);
        uint32_t yStart = gStart << 2;
        uint32_t yEnd = (gStart + gCnt) << 2;
        if (yStart > M_) yStart = M_;
        if (yEnd > M_) yEnd = M_;
        if (yStart >= yEnd) return;

        const bool useLocalGrid = (K_ >= 1u && K_ <= 16u) && (N_ >= 512u) && (N_ <= 32767u)
                               && (!ignoreSame_ || (M_ <= 16777216u));
        if (!useLocalGrid) {
            ProcessStreaming2D(yStart, yEnd);
            return;
        }
        const uint32_t localQueries = yEnd - yStart;
        const bool shortFits = K_ == 4u && !ignoreSame_ && localQueries <= 128u && N_ <= 8192u &&
                               r2_ >= 1.17549435e-38f && r2_ <= 3.40282346e38f;
        // Checking four box faces for every query/reference pair costs more than a
        // shared directory once a partition has enough work and moderate occupancy.
        const bool compareShort = shortFits && N_ * localQueries >= 327680u;
        if (shortFits && !compareShort && SolveShortK4(yStart, localQueries)) return;

        // LAZY Slice 0: Dual-Stream Async MTE2 Prefetch of X[0..xSlice0) + first Y chunk overlapped with xRamp init!
        const uint32_t wantSlice0 = (K_ <= 2u) ? 1024u : ((K_ == 4u && !ignoreSame_) ? 1472u : 1536u);
        const uint32_t xSlice0 = (N_ < wantSlice0) ? N_ : wantSlice0;
        const bool tryDir8x8 = (K_ == 4u) && (!ignoreSame_);
        const uint32_t yLen0 = (yEnd - yStart > Q_CHUNK) ? Q_CHUNK : (yEnd - yStart);
        bool y0Prefetched = false;

        if (tryDir8x8 && (yLen0 >= 64u || compareShort)) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            uint32_t xTot = xSlice0 * 2u;
            uint32_t yTot = yLen0 * 2u;
            __gm__ DT_X *xPtr = const_cast<__gm__ DT_X *>(xGm_.GetPhyAddr());
            __gm__ DT_X *yPtr = const_cast<__gm__ DT_X *>(yGm_.GetPhyAddr()) + static_cast<uint64_t>(yStart) * 2u;
            if constexpr (sizeof(DT_X) == 4) {
                copy_gm_to_ubuf_align_b32(Ptr<int32_t>(OFF_LOAD_RAW), reinterpret_cast<__gm__ int32_t *>(xPtr),
                                          0, 1, xTot * 4u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                copy_gm_to_ubuf_align_b32(Ptr<int32_t>(D7_WORK), reinterpret_cast<__gm__ int32_t *>(yPtr),
                                          0, 1, yTot * 4u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                copy_gm_to_ubuf_align_b16(Ptr<half>(OFF_LOAD_HALF), xPtr, 0, 1, xTot * 2u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                copy_gm_to_ubuf_align_b16(Ptr<half>(D7_WORK + 8192u), yPtr, 0, 1, yTot * 2u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            // Overlapped behind BOTH in-flight X & Y MTE2 transfers!
            InitLinearRampI32Raw(Ptr<int32_t>(OFF_XRAMP), 0, 1, X_STREAM_TILE);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (sizeof(DT_X) == 2) {
                SetMaskCount();
                set_vector_mask(0, xTot);
                vconv_f162f32(Ptr<float>(OFF_LOAD_RAW), Ptr<half>(OFF_LOAD_HALF), 1, 1, 1, 8, 4);
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
            }
            DeinterleaveAosToSoaPtr<2u>(Ptr<float>(OFF_CX0), Ptr<float>(OFF_CX1), Ptr<float>(OFF_CX1),
                                        Ptr<float>(OFF_LOAD_RAW), nullptr, xSlice0);
            y0Prefetched = true;
        } else {
            Load2DToSoa(xGm_, 0u, xSlice0, Ptr<float>(OFF_CX0), Ptr<float>(OFF_CX1), OFF_LOAD_RAW, OFF_LOAD_HALF);
            InitLinearRampI32Raw(Ptr<int32_t>(OFF_XRAMP), 0, 1, X_STREAM_TILE);
        }

        uint32_t fallbackStart = yEnd;
        for (uint32_t qChunk0 = yStart; qChunk0 < yEnd; qChunk0 += Q_CHUNK) {
            uint32_t yLen = (yEnd - qChunk0 > Q_CHUNK) ? Q_CHUNK : (yEnd - qChunk0);
            bool usePf = y0Prefetched && (qChunk0 == yStart);
            if (!tryDir8x8 || !SolveChunkDir8x8Tier32K4(qChunk0, yLen, xSlice0, usePf, compareShort)) {
                fallbackStart = qChunk0;
                break;
            }
        }

        if (fallbackStart < yEnd) {
            PipeBarrier<PIPE_ALL>();
            ProcessStreaming2D(fallbackStart, yEnd);
        }
    }

private:
    // Short query partitions can keep the complete reference cloud in UB.
    // A continuous prefix settles dense rows. The rectangle pass considers the
    // first 64 feasible references per row and detects every truncated answer.
    template <bool Indexed>
    __aicore__ inline uint32_t AddShortMaskHits(
        uint64_t bits, uint32_t base, __ubuf__ int32_t *indices, uint32_t query,
        __ubuf__ int64_t *rowI, __ubuf__ int64_t *rowJ, uint32_t count) {
        while (bits && count < 4u) {
            const uint64_t bit = bits & (0ULL - bits);
            bits ^= bit;
            const uint32_t lane = 63u - static_cast<uint32_t>(clz(static_cast<int64_t>(bit)));
            uint32_t j = base + lane;
            if constexpr (Indexed) j = static_cast<uint32_t>(indices[lane]);
            rowI[count] = static_cast<int64_t>(query);
            rowJ[count++] = static_cast<int64_t>(j);
        }
        return count;
    }

    __aicore__ inline void ShortDistanceMask(
        __ubuf__ float *dx, __ubuf__ float *dy, __ubuf__ uint8_t *mask, uint8_t rows) {
        vmul(dx, dx, dx, rows, 1, 1, 1, 8, 8, 8);
        vmul(dy, dy, dy, rows, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(dx, dx, dy, rows, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vcmpvs_le(mask, dx, r2_, rows, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    __attribute__((noinline)) __aicore__ bool SolveShortK4(
        uint32_t qStart, uint32_t nq) {
        constexpr uint32_t maxX = 8192u;
        constexpr uint32_t prefix = 128u;
        constexpr uint32_t soaStride = maxX + 256u;
        constexpr uint32_t rawOff = 69632u;
        constexpr uint32_t halfOff = 135168u;
        constexpr uint32_t maskOff = 103424u;
        constexpr uint32_t maskBank = 8448u; // 8 aligned masks of up to (8192 + 64) bits
        constexpr uint32_t arenaOff = maskOff + 4u * maskBank;
        static_assert(arenaOff + (maxX + 64u + 7u * 64u) * 4u <= 174080u,
                      "Short K4 index arena overlaps output");
        __ubuf__ float *qx = Ptr<float>(0u);
        __ubuf__ float *qy = Ptr<float>(512u);
        __ubuf__ float *cx = Ptr<float>(1024u);
        __ubuf__ float *cy = Ptr<float>(1024u + soaStride * 4u + 256u);
        __ubuf__ int64_t *outI = Ptr<int64_t>(184320u);
        __ubuf__ int64_t *outJ = Ptr<int64_t>(188416u);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        uint8_t qReps = static_cast<uint8_t>((nq + 63u) >> 6);
        vector_dup(qx, 0.0f, qReps, 1, 1, 8, 0);
        vector_dup(qy, 0.0f, qReps, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        Load2DToSoa(yGm_, qStart, nq, qx, qy, rawOff, halfOff);
        Load2DToSoa(xGm_, 0u, prefix, cx, cy, rawOff, halfOff);

        __ubuf__ float *dx = Ptr<float>(rawOff);
        __ubuf__ float *dy = Ptr<float>(rawOff + 16640u);
        __ubuf__ float *bx = Ptr<float>(112640u);
        __ubuf__ float *by = Ptr<float>(114944u);
        __ubuf__ uint64_t *mPrefix = Ptr<uint64_t>(174080u);
        bool allFull = true;
        for (uint32_t q = 0u; q < nq && allFull; q += 64u) {
            uint8_t rows = static_cast<uint8_t>((nq - q < 64u) ? nq - q : 64u);
            uint8_t br = static_cast<uint8_t>((rows + 7u) >> 3);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bx), reinterpret_cast<__ubuf__ uint32_t *>(qx + q), 1, 8, br);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(by), reinterpret_cast<__ubuf__ uint32_t *>(qy + q), 1, 8, br);
            PipeBarrier<PIPE_V>();
            for (uint32_t w = 0u; w < 2u; ++w) {
                vsub(dx, cx + w * 64u, bx, rows, 1, 1, 0, 8, 0, 1);
                vsub(dy, cy + w * 64u, by, rows, 1, 1, 0, 8, 0, 1);
                PipeBarrier<PIPE_V>();
                ShortDistanceMask(dx, dy, reinterpret_cast<__ubuf__ uint8_t *>(mPrefix + w * 64u), rows);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            for (uint32_t i = 0u; i < rows; ++i) {
                uint32_t row = q + i;
                __ubuf__ int64_t *ri = outI + row * 4u;
                __ubuf__ int64_t *rj = outJ + row * 4u;
                uint32_t n = AddShortMaskHits<false>(mPrefix[i], 0u, nullptr, qStart + row, ri, rj, 0u);
                if (n < 4u) n = AddShortMaskHits<false>(mPrefix[64u + i], 64u, nullptr, qStart + row, ri, rj, n);
                if (n < 4u) { allFull = false; break; }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        }
        if (!allFull) {
            Load2DToSoa(xGm_, prefix, N_ - prefix, cx + prefix, cy + prefix, rawOff, halfOff);
            const uint32_t alignX = (N_ + 63u) & ~63u;
            const uint8_t xr = static_cast<uint8_t>(alignX >> 6);
            const uint32_t maskStride = ((alignX + 64u + 255u) >> 8) * 32u;
            __ubuf__ int32_t *ramp = Ptr<int32_t>(rawOff);
            InitLinearRampI32Raw(ramp, 0, 1, alignX);
            float nanVal = NanFloat();
            if (N_ < alignX) {
                set_vector_mask(0ULL, ~((1ULL << (N_ & 63u)) - 1ULL));
                vector_dup(cx + (N_ & ~63u), nanVal, 1, 1, 1, 8, 0);
                vector_dup(cy + (N_ & ~63u), nanVal, 1, 1, 1, 8, 0);
                set_vector_mask(-1, -1);
            }
            vector_dup(cx + alignX, nanVal, 1, 1, 1, 8, 0);
            vector_dup(cy + alignX, nanVal, 1, 1, 1, 8, 0);
            vector_dup(ramp + alignX, static_cast<int32_t>(alignX), 1, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
            __ubuf__ uint8_t *mxl = Ptr<uint8_t>(maskOff);
            __ubuf__ uint8_t *mxh = Ptr<uint8_t>(maskOff + maskBank);
            __ubuf__ uint8_t *myl = Ptr<uint8_t>(maskOff + 2u * maskBank);
            __ubuf__ uint8_t *myh = Ptr<uint8_t>(maskOff + 3u * maskBank);
            __ubuf__ int32_t *arena = Ptr<int32_t>(arenaOff);
            __ubuf__ uint32_t *offsets = Ptr<uint32_t>(maskOff);
            dx = Ptr<float>(maskOff + maskBank);
            dy = Ptr<float>(maskOff + 2u * maskBank);
            bx = Ptr<float>(maskOff + 3u * maskBank);
            by = bx + 64u;
            for (uint32_t q = 0u; q < nq; q += 8u) {
                uint8_t rows = static_cast<uint8_t>((nq - q < 8u) ? nq - q : 8u);
                for (uint32_t i = 0u; i < rows; ++i) {
                    float x = qx[q + i], y = qy[q + i];
                    float px = r_ + 1e-6f * (r_ + (x < 0 ? -x : x));
                    float py = r_ + 1e-6f * (r_ + (y < 0 ? -y : y));
                    uint32_t off = i * maskStride;
                    vcmpvs_ge(mxl + off, cx, x - px, xr, 1, 1, 8, 8);
                    vcmpvs_le(mxh + off, cx, x + px, xr, 1, 1, 8, 8);
                    vcmpvs_ge(myl + off, cy, y - py, xr, 1, 1, 8, 8);
                    vcmpvs_le(myh + off, cy, y + py, xr, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                // stride includes the sentinel word and can exceed the real mask by up to 32 B.
                // Keep each AND limited to the words the comparisons produced.
                SetMaskCount();
                set_vector_mask(0, alignX >> 4);
                for (uint32_t i = 0u; i < rows; ++i) {
                    uint32_t off = i * maskStride;
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mxl + off), reinterpret_cast<__ubuf__ uint16_t *>(mxl + off),
                         reinterpret_cast<__ubuf__ uint16_t *>(mxh + off), 1, 1, 1, 1, 8, 8, 8);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(myl + off), reinterpret_cast<__ubuf__ uint16_t *>(myl + off),
                         reinterpret_cast<__ubuf__ uint16_t *>(myh + off), 1, 1, 1, 1, 8, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 0u; i < rows; ++i) {
                    uint32_t off = i * maskStride;
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mxl + off), reinterpret_cast<__ubuf__ uint16_t *>(mxl + off),
                         reinterpret_cast<__ubuf__ uint16_t *>(myl + off), 1, 1, 1, 1, 8, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                uint64_t wordMask = 3ULL << ((alignX & 255u) >> 5);
                set_vector_mask(0ULL, wordMask);
                vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(mxl + ((alignX >> 3) & ~31u)),
                           0xffffffffu, rows, 1, 1, static_cast<uint8_t>(maskStride >> 5), 0);
                SetMaskCount();
                set_vector_mask(0, alignX + 64u);
                PipeBarrier<PIPE_V>();
                for (uint32_t i = 0u; i < rows; ++i) {
                    // Each write may extend into the following row. Its first 64 indices stay valid.
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(arena + i * 64u),
                              reinterpret_cast<__ubuf__ uint32_t *>(ramp),
                              reinterpret_cast<__ubuf__ uint32_t *>(mxl + i * maskStride), 1, 1, 0, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
                SetMaskNorm();
                set_vector_mask(-1, -1);
                vshl(offsets, reinterpret_cast<__ubuf__ uint32_t *>(arena), 2u, rows, 1, 1, 8, 8);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(bx), reinterpret_cast<__ubuf__ uint32_t *>(qx + q), 1, 8, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(by), reinterpret_cast<__ubuf__ uint32_t *>(qy + q), 1, 8, 1);
                PipeBarrier<PIPE_V>();
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(dx), offsets, static_cast<uint32_t>(reinterpret_cast<uint64_t>(cx)), 8, rows);
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(dy), offsets, static_cast<uint32_t>(reinterpret_cast<uint64_t>(cy)), 8, rows);
                PipeBarrier<PIPE_V>();
                vsub(dx, dx, bx, rows, 1, 1, 0, 8, 8, 1);
                vsub(dy, dy, by, rows, 1, 1, 0, 8, 8, 1);
                PipeBarrier<PIPE_V>();
                ShortDistanceMask(dx, dy, reinterpret_cast<__ubuf__ uint8_t *>(mPrefix), rows);
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                for (uint32_t i = 0u; i < rows; ++i) {
                    uint32_t row = q + i;
                    __ubuf__ int64_t *ri = outI + 4u * row, *rj = outJ + 4u * row;
                    __ubuf__ int32_t *indices = arena + i * 64u;
                    uint32_t n = AddShortMaskHits<true>(mPrefix[i], 0u, indices, qStart + row, ri, rj, 0u);
                    if (n < 4u && static_cast<uint32_t>(indices[63]) != alignX) {
                        SetFlag<HardEvent::S_V>(EVENT_ID4);
                        WaitFlag<HardEvent::S_V>(EVENT_ID4);
                        return false;
                    }
                    for (; n < 4u; ++n) { ri[n] = -1; rj[n] = -1; }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        StoreOutPairRaw(outGmBase_, E_, static_cast<uint64_t>(qStart) * 4u, nq * 4u, outI, outJ);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        return true;
    }

    __attribute__((noinline, cold)) __aicore__ void InitLegacyMasks2D() {
        const uint32_t sentBits32 = (1u << K_) - 1u;
        SetMaskNorm();
        set_vector_mask(-1, -1);
        vector_dup(Ptr<uint32_t>(OFF_QMASK1), 0u, 6, 1, 1, 8, 0);
        vector_dup(Ptr<uint32_t>(OFF_QMASK2), 0u, 2, 1, 1, 8, 0);
        vector_dup(Ptr<uint32_t>(OFF_QMASK3), 0u, 2, 1, 1, 8, 0);
        vector_dup(Ptr<uint16_t>(OFF_KMASK_LAST), static_cast<uint16_t>(1u << (K_ - 1u)), 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0x0404040404040404ULL);
        vector_dup(Ptr<uint32_t>(OFF_QMASK1), sentBits32, 6, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x1010101010101010ULL);
        vector_dup(Ptr<uint32_t>(OFF_QMASK2), sentBits32, 2, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x4040404040404040ULL);
        vector_dup(Ptr<uint32_t>(OFF_QMASK3), sentBits32, 2, 1, 1, 8, 0);
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
    }

    // ---- v11.0 Candidate 2E: Single <6.6KB L1I Original-Order 7x7 + 7-Barrier Dir + Fast CheckUnif256 + BG-Staggered FP16-Lag! ----
    static constexpr uint32_t D7_G         = 7u;
    static constexpr uint32_t D7_CELLS     = D7_G * D7_G;
    static constexpr uint32_t D7_DIR_BYTES = (D7_G == 8u) ? 16384u : 13312u; // %1024 == 0!
    static constexpr uint32_t D7_ORIGY0    = 24576u;                  //  4,096 B (after 2048*8 CX0/1 + 8192 XRAMP)
    static constexpr uint32_t D7_ORIGY1    = D7_ORIGY0 + 4096u;       //  4,096 B (1024 f32, pre-negated)
    static constexpr uint32_t D7_QBLOCKOFF = D7_ORIGY1 + 4096u;       // 64 queries x 8 directory block offsets
    static constexpr uint32_t D7_CIDBASEB  = D7_QBLOCKOFF + 2048u;     // 1,024 i32 cell offsets in bytes
    static constexpr uint32_t D7_DIRX      = D7_CIDBASEB + 4096u + 256u; // 39,168 (&511==256, opposite of dX[0]!)
    static constexpr uint32_t D7_DIRY      = D7_DIRX + D7_DIR_BYTES + 256u; // (%1024==256, BG1!)
    static constexpr uint32_t D7_DIRJ      = D7_DIRY + D7_DIR_BYTES;
    static constexpr uint32_t D7_LANERAMP  = D7_DIRJ + D7_DIR_BYTES;
    static constexpr uint32_t D7_QFP16RAMP = D7_LANERAMP + 16384u;
    static constexpr uint32_t D7_DUMMYMASK = D7_QFP16RAMP + 16384u;
    static constexpr uint32_t D7_SHIFT12M  = D7_DUMMYMASK + 1024u;
    static constexpr uint32_t D7_PAT0F     = D7_SHIFT12M + 1280u;
    static constexpr uint32_t D7_K3MASK    = D7_PAT0F + 256u;
    static constexpr uint32_t D7_LASTJ32   = D7_K3MASK + 256u;
    static constexpr uint32_t D7_QXCUT     = D7_LASTJ32 + 4096u;
    static constexpr uint32_t D7_QYCUT     = D7_QXCUT + 64u;
    static constexpr uint32_t D7_WORK      = (D7_QYCUT + 64u + 1023u) & ~1023u; // %1024==0 (BG0)
    static constexpr uint32_t D7_ULISTALL  = D7_WORK + 24832u;        // Stage 3/Repair uListAll (disjoint from out0B/1B!)
    static constexpr uint32_t D7_CELLBASE8 = D7_WORK + 62528u;        // 128 queries x 8 copies of each cell offset
    static constexpr uint32_t D7_BLOCKSTEP = D7_CELLBASE8 + 4096u;    // Eight 32-byte offsets within a cell
    static_assert(OFF_XRAMP + X_STREAM_TILE * 4u <= D7_ORIGY0, "D7_ORIGY0 overlaps OFF_XRAMP!");
    static_assert(D7_QYCUT + 64u <= D7_WORK, "D7 persistent buffers overlap D7_WORK!");
    static_assert(D7_BLOCKSTEP + 32u <= POOL_BYTES, "D7 work overlay exceeds 192KB UB!");
    static_assert(POOL_BYTES <= 196096u, "MODE=2 POOL_BYTES exceeds 192KB UB!");

    __aicore__ inline void EvalRepairArrays2D(
        __ubuf__ float *ax0, __ubuf__ float *ax1, uint32_t jOffBase, uint32_t arrLen,
        uint32_t &remU, __ubuf__ uint16_t *uListAll, __ubuf__ float *origY0, __ubuf__ float *origY1,
        __ubuf__ float *rD2, __ubuf__ float *rTmp, __ubuf__ uint8_t *rMask,
        __ubuf__ int32_t *rHits, __ubuf__ uint8_t *rCnt, __ubuf__ uint16_t *rAct) {
        for (uint32_t sOff = 0u; sOff < arrLen && remU > 0u; sOff += 1536u) {
            uint32_t sLen = (arrLen - sOff > 1536u) ? 1536u : (arrLen - sOff);
            uint32_t al = (sLen + 63u) & ~63u;
            uint8_t rep = static_cast<uint8_t>(al >> 6);
            uint32_t wLim = static_cast<uint32_t>(rep);
            uint64_t lastM = ((sLen & 63u) == 0u) ? ~0ULL : ((1ULL << (sLen & 63u)) - 1ULL);
            uint32_t jSliceBase = jOffBase + sOff;

            uint32_t newRem = 0u;
            for (uint32_t u0 = 0u; u0 < remU; u0 += 4u) {
                uint32_t ub = (remU - u0 > 4u) ? 4u : (remU - u0);
                uint8_t totR = static_cast<uint8_t>(ub * static_cast<uint32_t>(rep));
                SetMaskNorm();
                set_vector_mask(-1, -1);
                for (uint32_t b = 0u; b < ub; ++b) {
                    uint32_t slot = static_cast<uint32_t>(rAct[u0 + b]);
                    uint32_t absQ = static_cast<uint32_t>(uListAll[slot]);
                    float nx = origY0[absQ], ny = origY1[absQ];
                    vadds(rD2  + b * al, ax0 + sOff, nx, rep, 1, 1, 8, 8);
                    vadds(rTmp + b * al, ax1 + sOff, ny, rep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                vmul(rD2, rD2, rD2, totR, 1, 1, 1, 8, 8, 8);
                vmul(rTmp, rTmp, rTmp, totR, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadd(rD2, rD2, rTmp, totR, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                for (uint32_t b = 0u; b < ub; ++b) {
                    vcmpvs_le(rMask + b * 256u, rD2 + b * al, r2_, rep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                for (uint32_t b = 0u; b < ub; ++b) {
                    uint32_t slot = static_cast<uint32_t>(rAct[u0 + b]);
                    uint32_t cur = static_cast<uint32_t>(rCnt[slot]);
                    __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(rMask + b * 256u);
                    __ubuf__ int32_t *row = rHits + slot * 4u;
                    for (uint32_t w = 0u; w < wLim && cur < 4u; ++w) {
                        uint64_t m = m64[w];
                        if (w + 1u == wLim) m &= lastM;
                        if (m == 0ULL) continue;
                        uint32_t jBaseW = jSliceBase + (w << 6);
                        while (m != 0ULL && cur < 4u) {
                            uint64_t l0 = m & (0ULL - m);
                            m ^= l0;
                            row[cur++] = static_cast<int32_t>(jBaseW + (63u - static_cast<uint32_t>(clz(static_cast<int64_t>(l0)))));
                        }
                    }
                    rCnt[slot] = static_cast<uint8_t>(cur);
                    if (cur < 4u) rAct[newRem++] = static_cast<uint16_t>(slot);
                }
                if (u0 + 4u < remU || newRem > 0u) {
                    SetFlag<HardEvent::S_V>(EVENT_ID4);
                    WaitFlag<HardEvent::S_V>(EVENT_ID4);
                }
            }
            remU = newRem;
        }
    }

    __aicore__ inline bool CheckUnifAxis2D(
        __ubuf__ float *src, float mn, float sp, uint32_t yLen, uint8_t qRep,
        __ubuf__ uint8_t *mChk, __ubuf__ uint32_t *scrChk) {
        __ubuf__ uint8_t *mChk2 = mChk + 256u;
        SetMaskNorm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(mChk,  src, mn + 0.25f * sp, qRep, 1, 1, 8, 8);
        vcmpvs_ge(mChk2, src, mn + 0.75f * sp, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, yLen);
        vreducev2(scrChk, reinterpret_cast<__ubuf__ uint32_t *>(src),
                  reinterpret_cast<__ubuf__ uint32_t *>(mChk), 1, 1, 0, 8, 8);
        uint32_t q1 = static_cast<uint32_t>(get_rsvd_cnt());
        vreducev2(scrChk, reinterpret_cast<__ubuf__ uint32_t *>(src),
                  reinterpret_cast<__ubuf__ uint32_t *>(mChk2), 1, 1, 0, 8, 8);
        uint32_t q3 = static_cast<uint32_t>(get_rsvd_cnt());
        SetMaskNorm();
        set_vector_mask(-1, -1);
        uint32_t mid = (yLen > q1 + q3) ? (yLen - q1 - q3) : 0u;
        return (q1 * 6u >= yLen) && (q1 * 3u <= yLen) &&
               (q3 * 6u >= yLen) && (q3 * 3u <= yLen) &&
               (mid * 10u >= yLen * 4u) && (mid * 10u <= yLen * 6u);
    }


    __attribute__((noinline, cold)) __aicore__ void RepairDeferredDir8x8K4Cold(
        uint32_t qChunk0, uint32_t xSlice0, uint32_t totU,
        __ubuf__ uint16_t *uListAll, __ubuf__ float *origY0, __ubuf__ float *origY1,
        bool bankBusy0, bool bankBusy1) {
        // Runs OVERLAPPED with Wave 6/7 MTE3 (out0B/1B at D7_WORK + 0..16,384)!
        // D7_DIRX..D7_DIRX+69,888 (34,816..104,704) & D7_WORK + 28,672..57,344 are 100% DISJOINT from out0B/1B & uListAll!
        __ubuf__ float *cx0     = Ptr<float>(OFF_CX0);
        __ubuf__ float *cx1     = Ptr<float>(OFF_CX1);
        __ubuf__ float *rD2     = Ptr<float>(D7_DIRX);              // 24,576 B (4 * 1536 f32, BG0! 34,816..59,392)
        __ubuf__ float *rTmp    = Ptr<float>(D7_DIRX + 24832u);     // 24,576 B (4 * 1536 f32, BG1! 59,648..84,224)
        __ubuf__ uint8_t *rMask = Ptr<uint8_t>(D7_DIRX + 49408u);   //  1,024 B (4 * 256 B; 84,224..85,248)
        __ubuf__ int32_t *rHits = Ptr<int32_t>(D7_DIRX + 50432u);   // 16,384 B (1024 * 4 i32; 85,248..101,632)
        __ubuf__ uint8_t *rCnt  = Ptr<uint8_t>(D7_DIRX + 66816u);   //  1,024 B (101,632..102,656)
        __ubuf__ uint16_t *rAct = Ptr<uint16_t>(D7_DIRX + 67840u);  //  2,048 B (102,656..104,704 <= D7_WORK 124,928!)
        __ubuf__ float *rX0     = Ptr<float>(D7_WORK + 28672u);     //  4,096 B (1024 f32)
        __ubuf__ float *rX1     = Ptr<float>(D7_WORK + 32768u);     //  4,096 B (1024 f32)
        __ubuf__ int64_t *o0Row = Ptr<int64_t>(D7_WORK + 36864u);   //  4,096 B
        __ubuf__ int64_t *o1Row = Ptr<int64_t>(D7_WORK + 40960u);   //  4,096 B (raw/half at +45,056/+53,248 -> ends +57,344!)
        static_assert(D7_DIRX + 69888u <= D7_WORK, "Repair buffers overlap D7_WORK!");
        static_assert(D7_ULISTALL + 2048u <= D7_WORK + 28672u, "uListAll overlaps repair rX0!");
        static_assert(D7_WORK + 57344u <= POOL_BYTES, "Repair Load2DToSoa scratch exceeds POOL_BYTES!");

        for (uint32_t i = 0u; i < totU; ++i) {
            rAct[i] = static_cast<uint16_t>(i);
            rCnt[i] = 0u;
            rHits[i * 4u + 0u] = -1;
            rHits[i * 4u + 1u] = -1;
            rHits[i * 4u + 2u] = -1;
            rHits[i * 4u + 3u] = -1;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);

        uint32_t remU = totU;
        EvalRepairArrays2D(cx0, cx1, 0u, xSlice0, remU, uListAll, origY0, origY1, rD2, rTmp, rMask, rHits, rCnt, rAct);
        for (uint32_t xBase = xSlice0; xBase < N_ && remU > 0u; xBase += 1024u) {
            uint32_t tLen = (N_ - xBase > 1024u) ? 1024u : (N_ - xBase);
            Load2DToSoa(xGm_, xBase, tLen, rX0, rX1, D7_WORK + 45056u, D7_WORK + 53248u);
            EvalRepairArrays2D(rX0, rX1, xBase, tLen, remU, uListAll, origY0, origY1, rD2, rTmp, rMask, rHits, rCnt, rAct);
        }

        // Drain final Wave 6/7 MTE3 strictly BEFORE overwriting repaired rows in outGmBase_!
        if (bankBusy0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (bankBusy1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        PipeBarrier<PIPE_MTE3>();

        for (uint32_t b0 = 0u; b0 < totU; b0 += 128u) {
            uint32_t bN = (totU - b0 > 128u) ? 128u : (totU - b0);
            for (uint32_t i = 0u; i < bN; ++i) {
                uint32_t slot = b0 + i;
                int64_t gi = static_cast<int64_t>(qChunk0 + static_cast<uint32_t>(uListAll[slot]));
                __ubuf__ int32_t *row = rHits + slot * 4u;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    int32_t jv = row[k];
                    o0Row[i * 4u + k] = (jv >= 0) ? gi : -1LL;
                    o1Row[i * 4u + k] = static_cast<int64_t>(jv);
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
            for (uint32_t i = 0u; i < bN; ++i) {
                uint64_t gmSlot = static_cast<uint64_t>(qChunk0 + static_cast<uint32_t>(uListAll[b0 + i])) * 4u;
                copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + gmSlot),
                                static_cast<__ubuf__ void *>(o0Row + i * 4u), 0, 1, 1, 0, 0);
                copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + static_cast<uint64_t>(E_) + gmSlot),
                                static_cast<__ubuf__ void *>(o1Row + i * 4u), 0, 1, 1, 0, 0);
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
    }

    // ---- v11.0 CANDIDATE 2E: Single <6.6KB L1I Original-Order 7x7 + 7-Barrier Dir + Fast CheckUnif256 + BG-Staggered FP16-Lag! ----
    #include "radius_tc6_tier32.h"

    template <typename T>
    __aicore__ inline __ubuf__ T *Ptr(uint32_t byteOff) {
        return reinterpret_cast<__ubuf__ T *>(poolBase_ + byteOff);
    }

    __aicore__ inline void Load2DToSoa(GlobalTensor<DT_X> &gm, uint32_t offsetPts, uint32_t len,
                                       __ubuf__ float *dst0, __ubuf__ float *dst1,
                                       uint32_t rawByteOff, uint32_t halfByteOff) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        uint32_t tot = len * 2u;
        __gm__ DT_X *gmPtr = const_cast<__gm__ DT_X *>(gm.GetPhyAddr()) + static_cast<uint64_t>(offsetPts) * 2u;
        if constexpr (sizeof(DT_X) == 4) {
            copy_gm_to_ubuf_align_b32(Ptr<int32_t>(rawByteOff), reinterpret_cast<__gm__ int32_t *>(gmPtr),
                                      0, 1, tot * 4u, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            copy_gm_to_ubuf_align_b16(Ptr<half>(halfByteOff), gmPtr,
                                      0, 1, tot * 2u, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetMaskCount();
            set_vector_mask(0, tot);
            vconv_f162f32(Ptr<float>(rawByteOff), Ptr<half>(halfByteOff), 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
        DeinterleaveAosToSoaPtr<2u>(dst0, dst1, dst1, Ptr<float>(rawByteOff), nullptr, len);
    }

    // In-UB 64-pt ShellSort (cold, ZERO GM stack arrays!)
    static __attribute__((noinline, section(".text.cold"))) __aicore__ void ShellSort64Ub(__ubuf__ float *a) {
        static constexpr uint32_t GAPS[5] = {32u, 16u, 8u, 4u, 1u};
        for (uint32_t gi = 0u; gi < 5u; ++gi) {
            uint32_t gap = GAPS[gi];
            for (uint32_t i = gap; i < 64u; ++i) {
                float tmp = a[i];
                uint32_t j = i;
                while (j >= gap && a[j - gap] > tmp) {
                    a[j] = a[j - gap];
                    j -= gap;
                }
                a[j] = tmp;
            }
        }
    }

    // Compute GRID_G balanced cuts [min, c1..c_{G-1}, max] into UB cutsOut[0..GRID_G]; returns true iff uniform!
    __attribute__((noinline, section(".text.cold"))) __aicore__ bool ComputeCutsGUb(
        __ubuf__ float *src, uint32_t n, __ubuf__ float *cutsOut, float &spanOut) {
        __ubuf__ float *mm = Ptr<float>(OFF_B0_MM);
        __ubuf__ uint32_t *scr = Ptr<uint32_t>(OFF_B0_SCR);
        __ubuf__ uint8_t *mTmp = Ptr<uint8_t>(OFF_B0_MTMP);

        VecMinMaxF32(mm, mm + 64u, src, n);
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        float mn = mm[0], mx = mm[64];
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);

        float fullSpan = mx - mn;
        bool isUniform = (n >= 64u && fullSpan > 0.0f);
        if (isUniform) {
            uint8_t rep = static_cast<uint8_t>((n + 63u) >> 6);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            vcmpvs_lt(mTmp, src, mn + 0.25f * fullSpan, rep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, n);
            vreducev2(scr, reinterpret_cast<__ubuf__ uint32_t *>(src),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp), 1, 1, 0, 8, 8);
            uint32_t q1 = static_cast<uint32_t>(get_rsvd_cnt());

            SetMaskNorm();
            set_vector_mask(-1, -1);
            vcmpvs_ge(mTmp, src, mn + 0.75f * fullSpan, rep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, n);
            vreducev2(scr, reinterpret_cast<__ubuf__ uint32_t *>(src),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp), 1, 1, 0, 8, 8);
            uint32_t q3 = static_cast<uint32_t>(get_rsvd_cnt());
            SetMaskNorm();
            set_vector_mask(-1, -1);

            uint32_t mid = (n > q1 + q3) ? (n - q1 - q3) : 0u;
            isUniform = (q1 * 6u >= n) && (q1 * 3u <= n) &&
                        (q3 * 6u >= n) && (q3 * 3u <= n) &&
                        (mid * 10u >= n * 4u) && (mid * 10u <= n * 6u);
        }

        cutsOut[0] = mn;
        cutsOut[GRID_G] = mx;
        if (isUniform) {
            spanOut = fullSpan;
            float invG = 1.0f / U2F(GRID_G);
            for (uint32_t k = 1u; k < GRID_G; ++k) {
                cutsOut[k] = mn + (U2F(k) * invG) * fullSpan;
            }
            return true;
        }
        __ubuf__ float *samp = mm + 128u;
        __ubuf__ float *dstP = Ptr<float>(OFF_B0_SCR);
        __ubuf__ float *tmpP = dstP + 128u;
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        for (uint32_t i = 0u; i < 64u; i += 4u) {
            uint32_t i0 = ((i + 0u) * n) >> 6; if (i0 >= n) i0 = n - 1u;
            uint32_t i1 = ((i + 1u) * n) >> 6; if (i1 >= n) i1 = n - 1u;
            uint32_t i2 = ((i + 2u) * n) >> 6; if (i2 >= n) i2 = n - 1u;
            uint32_t i3 = ((i + 3u) * n) >> 6; if (i3 >= n) i3 = n - 1u;
            float v0 = src[i0], v1 = src[i1], v2 = src[i2], v3 = src[i3];
            samp[i + 0u] = v0; samp[i + 1u] = v1; samp[i + 2u] = v2; samp[i + 3u] = v3;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        HwSort64F32(dstP, tmpP, samp);
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        spanOut = dstP[2u * (63u - 60u)] - dstP[2u * (63u - 3u)];
        for (uint32_t k = 1u; k < GRID_G; ++k) {
            uint32_t qIdx = (k * 64u) / GRID_G;
            cutsOut[k] = dstP[2u * (63u - qIdx)];
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        return false;
    }

    // Build GRID_G disjoint bitmasks mBase[0..GRID_G-1] from src[0..len) using cuts[1..GRID_G-1] (100% PIPE_V!)
    static __aicore__ inline void BuildMasksG(
        __ubuf__ uint8_t *mBase, __ubuf__ uint8_t *mTmp,
        __ubuf__ float *src, __ubuf__ float *cuts, uint8_t rep, uint32_t maskU16) {
        SetMaskNorm();
        set_vector_mask(-1, -1);
        #pragma nounroll
        for (uint32_t k = 0u; k + 1u < GRID_G; ++k) {
            float cv = cuts[k + 1u];
            vcmpvs_lt(mBase + k * 256u, src, cv, rep, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, maskU16);
        vnot(reinterpret_cast<__ubuf__ uint16_t *>(mBase + (GRID_G - 1u) * 256u),
             reinterpret_cast<__ubuf__ uint16_t *>(mBase + (GRID_G - 2u) * 256u), 1, 1, 1, 8, 8);
        #pragma nounroll
        for (uint32_t k = GRID_G - 2u; k >= 1u; --k) {
            vnot(reinterpret_cast<__ubuf__ uint16_t *>(mTmp),
                 reinterpret_cast<__ubuf__ uint16_t *>(mBase + (k - 1u) * 256u), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mBase + k * 256u),
                 reinterpret_cast<__ubuf__ uint16_t *>(mBase + k * 256u),
                 reinterpret_cast<__ubuf__ uint16_t *>(mTmp), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
    }

    // Cold in-UB continuation for rare <1% queries still < K_ after Slice 0 (384-elem 6-repeat chunks -> 6x fewer V_S!)
    __attribute__((noinline, section(".text.cold"))) __aicore__ void ContinueQueriesOnArrays2D(
        __ubuf__ float *ax0, __ubuf__ float *ax1, __ubuf__ int32_t *aJ, uint32_t aLen,
        __ubuf__ uint16_t *underOrd, __ubuf__ uint8_t *underCnt, uint32_t &uCnt) {
        if (aLen == 0u || uCnt == 0u) return;
        __ubuf__ float *ordY0      = Ptr<float>(OFF_ORDY0);
        __ubuf__ float *ordY1      = Ptr<float>(OFF_ORDY1);
        __ubuf__ int32_t *ordOrig  = Ptr<int32_t>(OFF_ORDORIG);
        __ubuf__ uint16_t *hit2YOff= Ptr<uint16_t>(OFF_HIT2YOFF);
        __ubuf__ int16_t *ordHit16 = Ptr<int16_t>(OFF_ORDHIT16);
        __ubuf__ float *candX      = Ptr<float>(OFF_CANDX);
        __ubuf__ float *candY      = Ptr<float>(OFF_CANDY);
        __ubuf__ uint8_t *tmpMask  = Ptr<uint8_t>(OFF_IGNMASK);
        __ubuf__ uint64_t *m64     = reinterpret_cast<__ubuf__ uint64_t *>(tmpMask);

        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);

        static constexpr uint32_t CONT_TILE = 384u; // 6 reps * 8 queries * 4B = 12,288 B == OFF_CANDX!
        for (uint32_t aOff = 0u; aOff < aLen && uCnt > 0u; aOff += CONT_TILE) {
            uint32_t len = (aLen - aOff > CONT_TILE) ? CONT_TILE : (aLen - aOff);
            uint32_t aligned = (len + 63u) & ~63u;
            uint8_t cRep = static_cast<uint8_t>(aligned >> 6);
            uint32_t wLim = static_cast<uint32_t>(cRep);
            uint64_t lastMask = ((len & 63u) == 0u) ? ~0ULL : ((1ULL << (len & 63u)) - 1ULL);
            __ubuf__ float *px0 = ax0 + aOff;
            __ubuf__ float *px1 = ax1 + aOff;
            __ubuf__ int32_t *pj = aJ + aOff;

            uint32_t newU = 0u;
            for (uint32_t p = 0u; p < uCnt; p += 8u) {
                uint32_t qb = (uCnt - p > 8u) ? 8u : (uCnt - p);
                uint8_t totRep = static_cast<uint8_t>(qb * static_cast<uint32_t>(cRep));
                SetMaskNorm();
                set_vector_mask(-1, -1);
                #pragma nounroll
                for (uint32_t b = 0u; b < qb; ++b) {
                    uint32_t yOff = hit2YOff[underOrd[p + b]];
                    float vx = ordY0[yOff], vy = ordY1[yOff];
                    vadds(candX + b * aligned, px0, vx, cRep, 1, 1, 8, 8);
                    vadds(candY + b * aligned, px1, vy, cRep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                vmul(candX, candX, candX, totRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vmla(candX, candY, candY, totRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                #pragma nounroll
                for (uint32_t b = 0u; b < qb; ++b) {
                    vcmpvs_le(tmpMask + b * 64u, candX + b * aligned, r2_, cRep, 1, 1, 8, 8);
                }
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);

                for (uint32_t b = 0u; b < qb; ++b) {
                    uint16_t oi = underOrd[p + b];
                    uint32_t cur = underCnt[p + b];
                    int32_t gi = ordOrig[hit2YOff[oi]];
                    __ubuf__ int16_t *dstRow = ordHit16 + static_cast<uint32_t>(oi) * 16u;
                    int32_t lastHit = (cur > 0u) ? static_cast<int32_t>(dstRow[cur - 1u]) : -1;
                    __ubuf__ uint64_t *rowM = m64 + b * 8u;
                    for (uint32_t w = 0u; w < wLim && cur < K_; ++w) {
                        uint64_t m = rowM[w];
                        if (w + 1u == wLim) m &= lastMask;
                        if (m == 0ULL) continue;
                        uint32_t baseW = w << 6;
                        while (m != 0ULL && cur < K_) {
                            uint64_t l0 = m & (0ULL - m);
                            m ^= l0;
                            uint32_t bit = baseW + (63u - static_cast<uint32_t>(clz(static_cast<int64_t>(l0))));
                            int32_t jv = pj[bit];
                            if (jv > lastHit && (!ignoreSame_ || jv != gi)) {
                                dstRow[cur++] = static_cast<int16_t>(jv);
                                lastHit = jv;
                            }
                        }
                    }
                    if (cur < K_) {
                        underOrd[newU] = oi;
                        underCnt[newU] = static_cast<uint8_t>(cur);
                        ++newU;
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
            }
            uCnt = newU;
        }
    }

    // Cold per-cell active streaming over in-UB Slice 0 (if anyOverflow) + GM X[xSlice0 .. N_)!
    __attribute__((noinline, section(".text.cold"))) __aicore__ void StreamRemainingXPerCell2D(
        uint32_t xSlice0, uint32_t gUnderN, bool anyOverflow) {
        __ubuf__ float *cx0        = Ptr<float>(OFF_CX0);
        __ubuf__ float *cx1        = Ptr<float>(OFF_CX1);
        __ubuf__ int32_t *xRamp    = Ptr<int32_t>(OFF_XRAMP);
        __ubuf__ uint16_t *cellHSt = Ptr<uint16_t>(OFF_CM_HSTART);
        __ubuf__ uint16_t *cellCnt = Ptr<uint16_t>(OFF_CM_CNT);
        __ubuf__ uint16_t *cellUSt = Ptr<uint16_t>(OFF_CM_USTART);
        __ubuf__ uint16_t *cellULn = Ptr<uint16_t>(OFF_CM_ULEN);
        __ubuf__ float *qxCut      = Ptr<float>(OFF_CM_QXCUT);
        __ubuf__ float *qyCut      = Ptr<float>(OFF_CM_QYCUT);

        __ubuf__ float *streamX0   = Ptr<float>(OFF_STREAM_X0);
        __ubuf__ float *streamX1   = Ptr<float>(OFF_STREAM_X1);
        __ubuf__ float *sx0        = Ptr<float>(OFF_SX0);
        __ubuf__ float *sx1        = Ptr<float>(OFF_SX1);
        __ubuf__ int32_t *sJ       = Ptr<int32_t>(OFF_SJ);
        __ubuf__ float *t0         = Ptr<float>(OFF_T0);
        __ubuf__ float *t1         = Ptr<float>(OFF_T1);
        __ubuf__ int32_t *t2       = Ptr<int32_t>(OFF_T2);
        __ubuf__ uint8_t *m0       = Ptr<uint8_t>(OFF_M0);
        __ubuf__ uint8_t *m1       = Ptr<uint8_t>(OFF_M1);
        __ubuf__ uint16_t *uOrd    = Ptr<uint16_t>(OFF_UORD);
        __ubuf__ uint8_t *uCnt     = Ptr<uint8_t>(OFF_UCNT);

        // uOrd[0..gUnderN) is ALREADY in ascending oi order -> linear O(gUnderN + GRID_CELLS) cell range scan!
        uint32_t pos = 0u;
        for (uint32_t c = 0u; c < GRID_CELLS; ++c) {
            uint32_t cEnd = static_cast<uint32_t>(cellHSt[c]) + static_cast<uint32_t>(cellCnt[c]);
            uint32_t st = pos;
            while (pos < gUnderN && static_cast<uint32_t>(uOrd[pos]) < cEnd) ++pos;
            cellUSt[c] = static_cast<uint16_t>(st);
            cellULn[c] = static_cast<uint16_t>(pos - st);
        }

        uint32_t remActive = gUnderN;
        uint32_t startX = anyOverflow ? 0u : xSlice0;
        for (uint32_t xBase = startX; xBase < N_ && remActive > 0u; ) {
            __ubuf__ float *curX0;
            __ubuf__ float *curX1;
            uint32_t xLen;
            if (xBase == 0u) {
                curX0 = cx0;
                curX1 = cx1;
                xLen = xSlice0;
            } else {
                xLen = (N_ - xBase > X_STREAM_TILE) ? X_STREAM_TILE : (N_ - xBase);
                Load2DToSoa(xGm_, xBase, xLen, streamX0, streamX1, OFF_STREAM_RAW, OFF_STREAM_HALF);
                curX0 = streamX0;
                curX1 = streamX1;
            }

            uint8_t xRep = static_cast<uint8_t>(((xLen + 63u) & ~63u) >> 6);
            uint32_t xMaskU16 = static_cast<uint32_t>(xRep) * 4u;

            for (uint32_t gx = 0u; gx < GRID_G && remActive > 0u; ++gx) {
                uint32_t stripAct = 0u;
                for (uint32_t gy = 0u; gy < GRID_G; ++gy) stripAct += cellULn[gx * GRID_G + gy];
                if (stripAct == 0u) continue;

                float xLo = qxCut[gx], xHi = qxCut[gx + 1u];
                float sAbs = (xLo < 0.0f ? -xLo : xLo) + (xHi < 0.0f ? -xHi : xHi) + (qxCut[GRID_G] - qxCut[0]);
                float sPad = r_ + 1e-5f * sAbs + 1e-6f * r_;

                SetMaskNorm();
                set_vector_mask(-1, -1);
                vcmpvs_ge(m0, curX0, xLo - sPad, xRep, 1, 1, 8, 8);
                vcmpvs_le(m1, curX0, xHi + sPad, xRep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                set_vector_mask(0, xMaskU16);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(m0),
                     reinterpret_cast<__ubuf__ uint16_t *>(m0),
                     reinterpret_cast<__ubuf__ uint16_t *>(m1), 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                set_vector_mask(0, xLen);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sx0),
                          reinterpret_cast<__ubuf__ uint32_t *>(curX0),
                          reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
                uint32_t stripLen = static_cast<uint32_t>(get_rsvd_cnt());
                if (stripLen == 0u) {
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    continue;
                }
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sx1),
                          reinterpret_cast<__ubuf__ uint32_t *>(curX1),
                          reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sJ),
                          reinterpret_cast<__ubuf__ uint32_t *>(xRamp),
                          reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
                PipeBarrier<PIPE_V>();
                if (xBase > 0u) {
                    set_vector_mask(0, stripLen);
                    vadds(sJ, sJ, static_cast<int32_t>(xBase), 1, 1, 1, 8, 8);
                }
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();

                uint8_t stripRep = static_cast<uint8_t>((stripLen + 63u) >> 6);
                uint32_t stripMaskU16 = static_cast<uint32_t>(stripRep) * 4u;

                for (uint32_t gy = 0u; gy < GRID_G; ++gy) {
                    uint32_t c = gx * GRID_G + gy;
                    uint32_t cLenU = cellULn[c];
                    if (cLenU == 0u) continue;

                    float yLo = qyCut[gy], yHi = qyCut[gy + 1u];
                    float yAbs = (yLo < 0.0f ? -yLo : yLo) + (yHi < 0.0f ? -yHi : yHi) + (qyCut[GRID_G] - qyCut[0]);
                    float cPad = r_ + 1e-5f * yAbs + 1e-6f * r_;

                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    vcmpvs_ge(m0, sx1, yLo - cPad, stripRep, 1, 1, 8, 8);
                    vcmpvs_le(m1, sx1, yHi + cPad, stripRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    SetMaskCount();
                    set_vector_mask(0, stripMaskU16);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(m0),
                         reinterpret_cast<__ubuf__ uint16_t *>(m0),
                         reinterpret_cast<__ubuf__ uint16_t *>(m1), 1, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    set_vector_mask(0, stripLen);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(t0),
                              reinterpret_cast<__ubuf__ uint32_t *>(sx0),
                              reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
                    uint32_t hit = static_cast<uint32_t>(get_rsvd_cnt());
                    if (hit > 0u) {
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(t1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(sx1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(t2),
                                  reinterpret_cast<__ubuf__ uint32_t *>(sJ),
                                  reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
                        PipeBarrier<PIPE_V>();
                    }
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    if (hit > 0u) {
                        uint32_t stU = cellUSt[c];
                        uint32_t oldLen = cLenU;
                        ContinueQueriesOnArrays2D(t0, t1, t2, hit, uOrd + stU, uCnt + stU, cLenU);
                        cellULn[c] = static_cast<uint16_t>(cLenU);
                        remActive -= (oldLen - cLenU);
                    }
                }
            }
            xBase += xLen;
        }
    }

    // Cold Skewed / Gaussian Quantile Overlay B0 Binning (outlined outside SolveChunkLocalGrid2D hot L1I!)
    __attribute__((noinline, section(".text.cold"))) __aicore__ uint32_t BinSkewedOverlayB0(uint32_t yLen) {
        __ubuf__ int32_t *xRamp    = Ptr<int32_t>(OFF_XRAMP);
        __ubuf__ float *ordY0      = Ptr<float>(OFF_ORDY0);
        __ubuf__ float *ordY1      = Ptr<float>(OFF_ORDY1);
        __ubuf__ int32_t *ordOrig  = Ptr<int32_t>(OFF_ORDORIG);
        __ubuf__ uint32_t *orig2Ord= Ptr<uint32_t>(OFF_ORIG2ORD);
        __ubuf__ uint16_t *hit2YOff= Ptr<uint16_t>(OFF_HIT2YOFF);
        __ubuf__ uint16_t *cellYOff= Ptr<uint16_t>(OFF_CM_YOFF);
        __ubuf__ uint16_t *cellHSt = Ptr<uint16_t>(OFF_CM_HSTART);
        __ubuf__ uint16_t *cellCnt = Ptr<uint16_t>(OFF_CM_CNT);
        __ubuf__ float *qxCut      = Ptr<float>(OFF_CM_QXCUT);
        __ubuf__ float *qyCut      = Ptr<float>(OFF_CM_QYCUT);
        __ubuf__ float *b0Y0       = Ptr<float>(OFF_B0_Y0);
        __ubuf__ float *b0Y1       = Ptr<float>(OFF_B0_Y1);
        __ubuf__ float *stY0       = Ptr<float>(OFF_B0_STY0);
        __ubuf__ float *stY1       = Ptr<float>(OFF_B0_STY1);
        __ubuf__ int32_t *stOrig   = Ptr<int32_t>(OFF_B0_STORIG);
        __ubuf__ uint8_t *mXBase   = Ptr<uint8_t>(OFF_B0_MX);
        __ubuf__ uint8_t *mYBase   = Ptr<uint8_t>(OFF_B0_MY);
        __ubuf__ uint8_t *mBinTmp  = Ptr<uint8_t>(OFF_B0_MTMP);

        const uint8_t qRep = static_cast<uint8_t>(((yLen + 63u) & ~63u) >> 6);
        const uint32_t qMaskU16 = static_cast<uint32_t>(qRep) * 4u;
        SetMaskNorm();
        set_vector_mask(-1, -1);
        vector_dup(ordY0, 0.0f, static_cast<uint8_t>(ORD_CAP >> 6), 1, 1, 8, 0);
        vector_dup(ordY1, 0.0f, static_cast<uint8_t>(ORD_CAP >> 6), 1, 1, 8, 0);
        BuildMasksG(mXBase, mBinTmp, b0Y0, qxCut, qRep, qMaskU16);

        uint32_t stagedY = 0u;
        uint32_t compactH = 0u;
        for (uint32_t gx = 0u; gx < GRID_G; ++gx) {
            SetMaskCount();
            set_vector_mask(0, yLen);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(stY0),
                      reinterpret_cast<__ubuf__ uint32_t *>(b0Y0),
                      reinterpret_cast<__ubuf__ uint32_t *>(mXBase + gx * 256u), 1, 1, 0, 8, 8);
            uint32_t stLen = static_cast<uint32_t>(get_rsvd_cnt());
            if (stLen == 0u) {
                for (uint32_t gy = 0u; gy < GRID_G; ++gy) {
                    uint32_t c = gx * GRID_G + gy;
                    cellYOff[c] = static_cast<uint16_t>(stagedY);
                    cellHSt[c] = static_cast<uint16_t>(compactH);
                    cellCnt[c] = 0u;
                }
                continue;
            }
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(stY1),
                      reinterpret_cast<__ubuf__ uint32_t *>(b0Y1),
                      reinterpret_cast<__ubuf__ uint32_t *>(mXBase + gx * 256u), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(stOrig),
                      reinterpret_cast<__ubuf__ uint32_t *>(xRamp),
                      reinterpret_cast<__ubuf__ uint32_t *>(mXBase + gx * 256u), 1, 1, 0, 8, 8);
            PipeBarrier<PIPE_V>();

            uint8_t stRep = static_cast<uint8_t>(((stLen + 63u) & ~63u) >> 6);
            uint32_t stMaskU16 = static_cast<uint32_t>(stRep) * 4u;
            BuildMasksG(mYBase, mBinTmp, stY1, qyCut, stRep, stMaskU16);

            SetMaskCount();
            for (uint32_t gy = 0u; gy < GRID_G; ++gy) {
                uint32_t c = gx * GRID_G + gy;
                set_vector_mask(0, stLen);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ordY0 + stagedY),
                          reinterpret_cast<__ubuf__ uint32_t *>(stY0),
                          reinterpret_cast<__ubuf__ uint32_t *>(mYBase + gy * 256u), 1, 1, 0, 8, 8);
                uint32_t cCnt = static_cast<uint32_t>(get_rsvd_cnt());
                cellYOff[c] = static_cast<uint16_t>(stagedY);
                cellHSt[c] = static_cast<uint16_t>(compactH);
                cellCnt[c] = static_cast<uint16_t>(cCnt);
                if (cCnt == 0u) continue;
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ordY1 + stagedY),
                          reinterpret_cast<__ubuf__ uint32_t *>(stY1),
                          reinterpret_cast<__ubuf__ uint32_t *>(mYBase + gy * 256u), 1, 1, 0, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ordOrig + stagedY),
                          reinterpret_cast<__ubuf__ uint32_t *>(stOrig),
                          reinterpret_cast<__ubuf__ uint32_t *>(mYBase + gy * 256u), 1, 1, 0, 8, 8);
                stagedY += AlignUp32U(cCnt, 8u);
                compactH += cCnt;
            }
            PipeBarrier<PIPE_V>();
        }

        SetMaskCount();
        set_vector_mask(0, stagedY);
        vmuls(ordY0, ordY0, -1.0f, 1, 1, 1, 8, 8);
        vmuls(ordY1, ordY1, -1.0f, 1, 1, 1, 8, 8);
        SetMaskNorm();
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(ordY0 + AlignUp32U(stagedY, 8u), 0.0f, 1, 1, 1, 8, 0);
        vector_dup(ordY1 + AlignUp32U(stagedY, 8u), 0.0f, 1, 1, 1, 8, 0);
        set_vector_mask(-1, -1);

        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        for (uint32_t c = 0u; c < GRID_CELLS; ++c) {
            uint32_t cnt = cellCnt[c];
            if (cnt == 0u) continue;
            uint32_t yOff = cellYOff[c];
            uint32_t hBase = cellHSt[c];
            uint32_t k = 0u;
            for (; k + 4u <= cnt; k += 4u) {
                uint32_t o0 = static_cast<uint32_t>(ordOrig[yOff + k + 0u]);
                uint32_t o1 = static_cast<uint32_t>(ordOrig[yOff + k + 1u]);
                uint32_t o2 = static_cast<uint32_t>(ordOrig[yOff + k + 2u]);
                uint32_t o3 = static_cast<uint32_t>(ordOrig[yOff + k + 3u]);
                orig2Ord[o0] = (hBase + k + 0u) << 5;
                orig2Ord[o1] = (hBase + k + 1u) << 5;
                orig2Ord[o2] = (hBase + k + 2u) << 5;
                orig2Ord[o3] = (hBase + k + 3u) << 5;
                hit2YOff[hBase + k + 0u] = static_cast<uint16_t>(yOff + k + 0u);
                hit2YOff[hBase + k + 1u] = static_cast<uint16_t>(yOff + k + 1u);
                hit2YOff[hBase + k + 2u] = static_cast<uint16_t>(yOff + k + 2u);
                hit2YOff[hBase + k + 3u] = static_cast<uint16_t>(yOff + k + 3u);
            }
            for (; k < cnt; ++k) {
                uint32_t orig = static_cast<uint32_t>(ordOrig[yOff + k]);
                orig2Ord[orig] = (hBase + k) << 5;
                hit2YOff[hBase + k] = static_cast<uint16_t>(yOff + k);
            }
        }
        uint32_t yLenAlign8 = AlignUp32U(yLen, 8u);
        for (uint32_t k = yLen; k < yLenAlign8; ++k) orig2Ord[k] = 0u;
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        return stagedY;
    }

    // Fallback Local GxG Vector-Binned Solver (K != 4 / ignoreSame / skewed / Gaussian)
    __attribute__((noinline, cold)) __aicore__ bool SolveChunkLocalGrid2D(
        uint32_t qChunk0, uint32_t yLen, uint32_t xSlice0) {
        __ubuf__ float *cx0        = Ptr<float>(OFF_CX0);
        __ubuf__ float *cx1        = Ptr<float>(OFF_CX1);
        __ubuf__ int32_t *xRamp    = Ptr<int32_t>(OFF_XRAMP);
        __ubuf__ float *ordY0      = Ptr<float>(OFF_ORDY0);
        __ubuf__ float *ordY1      = Ptr<float>(OFF_ORDY1);
        __ubuf__ int32_t *ordOrig  = Ptr<int32_t>(OFF_ORDORIG);
        __ubuf__ uint32_t *orig2Ord= Ptr<uint32_t>(OFF_ORIG2ORD);
        __ubuf__ uint16_t *hit2YOff= Ptr<uint16_t>(OFF_HIT2YOFF);
        __ubuf__ uint16_t *cellYOff= Ptr<uint16_t>(OFF_CM_YOFF);
        __ubuf__ uint16_t *cellHSt = Ptr<uint16_t>(OFF_CM_HSTART);
        __ubuf__ uint16_t *cellCnt = Ptr<uint16_t>(OFF_CM_CNT);
        __ubuf__ float *qxCut      = Ptr<float>(OFF_CM_QXCUT);
        __ubuf__ float *qyCut      = Ptr<float>(OFF_CM_QYCUT);
        __ubuf__ int16_t *ordHit16 = Ptr<int16_t>(OFF_ORDHIT16);

        // ---- Overlay B0: Load Y + 100% Pure PIPE_V GxG Quantile Binning ----
        __ubuf__ float *b0Y0       = Ptr<float>(OFF_B0_Y0);
        __ubuf__ float *b0Y1       = Ptr<float>(OFF_B0_Y1);
        __ubuf__ float *stY0       = Ptr<float>(OFF_B0_STY0);
        __ubuf__ float *stY1       = Ptr<float>(OFF_B0_STY1);
        __ubuf__ int32_t *stOrig   = Ptr<int32_t>(OFF_B0_STORIG);
        __ubuf__ uint8_t *mXBase   = Ptr<uint8_t>(OFF_B0_MX);
        __ubuf__ uint8_t *mYBase   = Ptr<uint8_t>(OFF_B0_MY);
        __ubuf__ uint8_t *mBinTmp  = Ptr<uint8_t>(OFF_B0_MTMP);

        Load2DToSoa(yGm_, qChunk0, yLen, b0Y0, b0Y1, OFF_B0_RAW, OFF_B0_HALF);
        const bool useGlobalVecCtz = (!ignoreSame_) && (K_ <= 4u);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        if (__builtin_expect(!useGlobalVecCtz, 0)) {
            uint8_t hitDupRep = static_cast<uint8_t>((yLen + 7u) >> 3);
            vector_dup(ordHit16, static_cast<int16_t>(-1), hitDupRep, 1, 1, 8, 0);
        }

        float spX = 0.0f, spY = 0.0f;
        bool unifX = ComputeCutsGUb(b0Y0, yLen, qxCut, spX);
        bool unifY = ComputeCutsGUb(b0Y1, yLen, qyCut, spY);
        if (spX <= 1.5f * r_ && spY <= 1.5f * r_) {
            return false; // Collapsed cloud -> clean streaming fallback!
        }

        const uint8_t qRep = static_cast<uint8_t>(((yLen + 63u) & ~63u) >> 6);
        const uint32_t qAligned = static_cast<uint32_t>(qRep) << 6;
        if (yLen < qAligned) {
            SetMaskNorm();
            uint64_t padM = ~((1ULL << (yLen & 63u)) - 1ULL);
            set_vector_mask(0ULL, padM);
            vector_dup(b0Y0 + (yLen & ~63u), 0.0f, 1, 1, 1, 8, 0);
            vector_dup(b0Y1 + (yLen & ~63u), 0.0f, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
        uint32_t stagedY = 0u;

        if (__builtin_expect(unifX && unifY, 1)) {
            // FAST PATH (TC6 Uniform): 100% Hardware vbitsort+vmrgsort4 Binning + Inverse Perm (~2 us, 0 scalar loops!)
            __ubuf__ float *sortA     = Ptr<float>(OFF_B0_RAW);              // 8,192 B (2048 f32)
            __ubuf__ float *gxF       = Ptr<float>(OFF_B0_HALF);             // 4,096 B (1024 f32)
            __ubuf__ float *gyF       = Ptr<float>(OFF_B0_STY0);             // 4,096 B (1024 f32)
            __ubuf__ float *sortB     = Ptr<float>(OFF_B0_STY1);             // 8,192 B (OFF_B0_STY1 + OFF_B0_STORIG!)
            __ubuf__ int32_t *gxI     = Ptr<int32_t>(OFF_B0_RAW);            // 4,096 B
            __ubuf__ int32_t *gyI     = Ptr<int32_t>(OFF_B0_SCR);            // 4,096 B
            __ubuf__ uint32_t *shiftM = Ptr<uint32_t>(OFF_B0_MY);            // 256 B
            __ubuf__ uint8_t *diffM   = Ptr<uint8_t>(OFF_B0_MX);             // 256 B

            float mnX = qxCut[0], mnY = qyCut[0];
            float scaleX = U2F(GRID_G) / spX;
            float scaleY = U2F(GRID_G) / spY;
            float maxBinF = U2F(GRID_G - 1u);
            float gridGF = U2F(GRID_G);

            SetMaskNorm();
            set_vector_mask(-1, -1);
            vadds(gxF, b0Y0, -mnX, qRep, 1, 1, 8, 8);
            vadds(gyF, b0Y1, -mnY, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmuls(gxF, gxF, scaleX, qRep, 1, 1, 8, 8);
            vmuls(gyF, gyF, scaleY, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmaxs(gxF, gxF, 0.0f, qRep, 1, 1, 8, 8);
            vmaxs(gyF, gyF, 0.0f, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmins(gxF, gxF, maxBinF, qRep, 1, 1, 8, 8);
            vmins(gyF, gyF, maxBinF, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(gxI, gxF, qRep, 1, 1, 8, 8);
            vconv_f322s32z(gyI, gyF, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_s322f32(gxF, gxI, qRep, 1, 1, 8, 8);
            vconv_s322f32(gyF, gyI, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmuls(gxF, gxF, gridGF, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(gxF, gxF, gyF, qRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            // Build negCidF[0..1023] in gyF: -cid for [0..yLen), -1000.0f for [yLen..1023]!
            vector_dup(gyF, -1000.0f, 16, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, yLen);
            vmuls(gyF, gxF, -1.0f, 1, 1, 1, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            // 1) Hardware sort ALL 1024 (negCid, orig) pairs (~0.45 us!) -> sortB!
            HwSort1024PairsF32(sortB, sortA, gyF, reinterpret_cast<__ubuf__ uint32_t *>(xRamp));

            // 2) Deinterleave sortB -> sortedNegCid (OFF_B0_RAW) + ordOrig (OFF_ORDORIG)
            __ubuf__ float *sortedNegCid = sortA;
            SetMaskCount();
            set_vector_mask(0, 2048u);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sortedNegCid),
                      reinterpret_cast<__ubuf__ uint32_t *>(sortB),
                      reinterpret_cast<__ubuf__ uint32_t *>(sortB), 1, 1, 1, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(ordOrig),
                      reinterpret_cast<__ubuf__ uint32_t *>(sortB),
                      reinterpret_cast<__ubuf__ uint32_t *>(sortB), 1, 1, 2, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            // 3) 1-step vector boundary extractor -> <= 63 (endPos, endCid) pairs (ONLY 1 get_rsvd_cnt!)
            vector_dup(shiftM, 0xFFFFFFFFu, 1, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 1ULL);
            vector_dup(shiftM, 0xFFFFFFFEu, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            SetMaskCount();
            set_vector_mask(0, yLen);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(gyF),
                      reinterpret_cast<__ubuf__ uint32_t *>(sortedNegCid), shiftM, 1, 1, 0, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            vsub(gxF, sortedNegCid, gyF, qRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vcmpvs_ne(diffM, gxF, 0.0f, qRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();

            __ubuf__ int32_t *endPos = Ptr<int32_t>(OFF_B0_SCR);
            __ubuf__ float *endCid   = Ptr<float>(OFF_B0_SCR + 1024u);
            uint32_t nBnd = 0u;
            if (yLen > 1u) {
                SetMaskCount();
                set_vector_mask(0, yLen - 1u);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(endPos),
                          reinterpret_cast<__ubuf__ uint32_t *>(xRamp),
                          reinterpret_cast<__ubuf__ uint32_t *>(diffM), 1, 1, 0, 8, 8);
                nBnd = static_cast<uint32_t>(get_rsvd_cnt());
                if (nBnd > 0u) {
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(endCid),
                              reinterpret_cast<__ubuf__ uint32_t *>(sortedNegCid),
                              reinterpret_cast<__ubuf__ uint32_t *>(diffM), 1, 1, 0, 8, 8);
                }
                SetMaskNorm();
                set_vector_mask(-1, -1);
            }

            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            for (uint32_t c = 0u; c < GRID_CELLS; ++c) {
                cellCnt[c] = 0u;
                cellHSt[c] = 0u;
                cellYOff[c] = 0u;
            }
            uint32_t prevEnd = 0u;
            for (uint32_t k = 0u; k < nBnd; ++k) {
                uint32_t c = static_cast<uint32_t>(-static_cast<int32_t>(endCid[k]));
                uint32_t e = static_cast<uint32_t>(endPos[k]) + 1u;
                cellHSt[c] = static_cast<uint16_t>(prevEnd);
                cellYOff[c] = static_cast<uint16_t>(prevEnd);
                cellCnt[c] = static_cast<uint16_t>(e - prevEnd);
                prevEnd = e;
            }
            {
                uint32_t cLast = static_cast<uint32_t>(-static_cast<int32_t>(sortedNegCid[yLen - 1u]));
                cellHSt[cLast] = static_cast<uint16_t>(prevEnd);
                cellYOff[cLast] = static_cast<uint16_t>(prevEnd);
                cellCnt[cLast] = static_cast<uint16_t>(yLen - prevEnd);
            }
            stagedY = yLen;
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);

            // 4) Gather pre-negated ordY0/ordY1 (2x16 repeats = 0.7 us!) + hit2YOff + HwSort inverse orig2Ord!
            __ubuf__ uint32_t *byteOff = reinterpret_cast<__ubuf__ uint32_t *>(gyF);
            vmuls(b0Y0, b0Y0, -1.0f, qRep, 1, 1, 8, 8);
            vmuls(b0Y1, b0Y1, -1.0f, qRep, 1, 1, 8, 8);
            vadd(reinterpret_cast<__ubuf__ int32_t *>(byteOff), ordOrig, ordOrig, qRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(reinterpret_cast<__ubuf__ int32_t *>(byteOff),
                 reinterpret_cast<__ubuf__ int32_t *>(byteOff),
                 reinterpret_cast<__ubuf__ int32_t *>(byteOff), qRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            uint32_t b0Y0Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b0Y0));
            uint32_t b0Y1Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b0Y1));
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(ordY0), byteOff, b0Y0Addr, 8u, qRep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(ordY1), byteOff, b0Y1Addr, 8u, qRep);
            vconv_s322s16(reinterpret_cast<__ubuf__ int16_t *>(hit2YOff), xRamp, 16, 1, 1, 4, 8);
            set_vector_mask(0ULL, 0xFFULL);
            vector_dup(ordY0 + (static_cast<uint32_t>(qRep) << 6), 0.0f, 1, 1, 1, 8, 0);
            vector_dup(ordY1 + (static_cast<uint32_t>(qRep) << 6), 0.0f, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            // Build inverse perm orig2Ord[orig] = pos << 5 via HwSort1024PairsF32 (0 scalar reads, initcheck-clean!)
            __ubuf__ float *posF = sortA;
            __ubuf__ uint32_t *posShl5 = Ptr<uint32_t>(OFF_B0_SCR);
            vector_dup(gyF, -10000.0f, 16, 1, 1, 8, 0);
            vconv_s322f32(posF, xRamp, 16, 1, 1, 8, 8);
            SetMaskCount();
            set_vector_mask(0, yLen);
            vconv_s322f32(gxF, ordOrig, 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmuls(gyF, gxF, -1.0f, 1, 1, 1, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            vmuls(posF, posF, 32.0f, 16, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t *>(posShl5), posF, 16, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();

            HwSort1024PairsF32(sortB, sortA, gyF, posShl5);
            SetMaskCount();
            set_vector_mask(0, 2048u);
            vreducev2(orig2Ord, reinterpret_cast<__ubuf__ uint32_t *>(sortB),
                      reinterpret_cast<__ubuf__ uint32_t *>(sortB), 1, 1, 2, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            // Make ordY0/ordY1/ordOrig/hit2YOff 100% visible to PIPE_S for EvalBurst16!
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
        } else {
            stagedY = BinSkewedOverlayB0(yLen);
        }

        if (__builtin_expect(ignoreSame_ && qChunk0 > 0u, 0)) {
            SetMaskCount();
            set_vector_mask(0, stagedY);
            vadds(ordOrig, ordOrig, static_cast<int32_t>(qChunk0), 1, 1, 1, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
        }

        // ---- Overlay B: 2-Stage Hierarchical X Filter (G X-strips -> G*G Y-ONLY cells!) + EvalBurst16 (CELL_CAP=192!) ----
        __ubuf__ float *sx0        = Ptr<float>(OFF_SX0);
        __ubuf__ float *sx1        = Ptr<float>(OFF_SX1);
        __ubuf__ int32_t *sJ       = Ptr<int32_t>(OFF_SJ);
        __ubuf__ float *t0         = Ptr<float>(OFF_T0);
        __ubuf__ float *t1         = Ptr<float>(OFF_T1);
        __ubuf__ int32_t *t2       = Ptr<int32_t>(OFF_T2);
        __ubuf__ float *cellX      = Ptr<float>(OFF_CELLX);
        __ubuf__ float *cellY      = Ptr<float>(OFF_CELLY);
        __ubuf__ int16_t *cellJ16  = Ptr<int16_t>(OFF_CELLJ16);
        __ubuf__ int32_t *cellJ32  = Ptr<int32_t>(OFF_CELLJ32);
        __ubuf__ float *cellJF     = Ptr<float>(OFF_CELLJF);
        __ubuf__ uint8_t *qMask1   = Ptr<uint8_t>(OFF_QMASK1);
        __ubuf__ uint8_t *qMask2   = Ptr<uint8_t>(OFF_QMASK2);
        __ubuf__ uint8_t *qMask3   = Ptr<uint8_t>(OFF_QMASK3);
        __ubuf__ uint8_t *ignMask  = Ptr<uint8_t>(OFF_IGNMASK);
        __ubuf__ uint8_t *m0       = Ptr<uint8_t>(OFF_M0);
        __ubuf__ uint8_t *m1       = Ptr<uint8_t>(OFF_M1);
        __ubuf__ float *candX      = Ptr<float>(OFF_CANDX);
        __ubuf__ float *candY      = Ptr<float>(OFF_CANDY);
        __ubuf__ int16_t *hitTmp16 = Ptr<int16_t>(OFF_CANDY);
        __ubuf__ int16_t *last16   = Ptr<int16_t>(OFF_LAST16);
        __ubuf__ float *lastJF     = Ptr<float>(OFF_LASTJF);
        __ubuf__ uint32_t *underIdx= Ptr<uint32_t>(OFF_UNDER_IDX);
        __ubuf__ uint16_t *kMaskLast= Ptr<uint16_t>(OFF_KMASK_LAST);
        __ubuf__ uint16_t *cellUOrd = Ptr<uint16_t>(OFF_CELLU_ORD);
        __ubuf__ uint8_t *cellUCnt  = Ptr<uint8_t>(OFF_CELLU_CNT);

        const uint8_t s0Rep = static_cast<uint8_t>(((xSlice0 + 63u) & ~63u) >> 6);
        const uint32_t s0MaskU16 = static_cast<uint32_t>(s0Rep) * 4u;
        bool anyOverflow = false;

        // Global 62-bit Vector-CTZ Fast Path (K<=4 && !ignoreSame_ -> 100% of TC6/TC12!):
        static constexpr uint32_t M_CAP = 1472u; // >= 1024 + 64*7 = 1,472 (23 reps of 64)
        __ubuf__ uint8_t *flatMaskAll  = Ptr<uint8_t>(OFF_ORDHIT16 + 0u);     // 11,776 B (inside dead ordHit16!)
        __ubuf__ uint8_t *validMask    = Ptr<uint8_t>(OFF_ORDHIT16 + 11776u); // 256 B (2048 bits >= 1472)
        __ubuf__ uint16_t *cellMOff    = Ptr<uint16_t>(OFF_ORDHIT16 + 12032u);// 128 B (64 u16)
        __ubuf__ int32_t *cellJTab     = Ptr<int32_t>(OFF_ORDHIT16 + 12288u); // 64*256 = 16,384 B -> ends 28,672 << 32,768!
        __ubuf__ int32_t *cellBaseByte = Ptr<int32_t>(OFF_CELLBASE);          // 5,888 B (disjoint at top of UB!)
        uint32_t mTot = 0u;

        if (__builtin_expect(useGlobalVecCtz, 1)) {
            SetMaskNorm();
            set_vector_mask(-1, -1);
            vector_dup(cellJTab, static_cast<int32_t>(-1), static_cast<uint8_t>(GRID_CELLS), 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(flatMaskAll), 0u, static_cast<uint8_t>(M_CAP >> 5), 1, 1, 8, 0);
            vector_dup(cellBaseByte, static_cast<int32_t>(0), static_cast<uint8_t>(M_CAP >> 6), 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(validMask), 0u, 1, 1, 1, 8, 0);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            __ubuf__ uint64_t *vm64 = reinterpret_cast<__ubuf__ uint64_t *>(validMask);
            for (uint32_t c = 0u; c < GRID_CELLS; ++c) {
                uint32_t qc = cellCnt[c];
                cellMOff[c] = static_cast<uint16_t>(mTot);
                if (qc == 0u) continue;
                uint32_t p = mTot;
                uint32_t end = p + qc;
                while (p < end) {
                    uint32_t w = p >> 6;
                    uint32_t bit = p & 63u;
                    uint32_t avail = 64u - bit;
                    uint32_t run = (end - p < avail) ? (end - p) : avail;
                    uint64_t bits = (run == 64u) ? ~0ULL : (((1ULL << run) - 1ULL) << bit);
                    vm64[w] |= bits;
                    p += run;
                }
                mTot += AlignUp32U(qc, 8u);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        }

        for (uint32_t gx = 0u; gx < GRID_G; ++gx) {
            uint32_t stripQSum = 0u;
            for (uint32_t gy = 0u; gy < GRID_G; ++gy) stripQSum += cellCnt[gx * GRID_G + gy];
            if (stripQSum == 0u) continue;

            float xLo = qxCut[gx], xHi = qxCut[gx + 1u];
            float sAbs = (xLo < 0.0f ? -xLo : xLo) + (xHi < 0.0f ? -xHi : xHi) + (qxCut[GRID_G] - qxCut[0]);
            float sPad = r_ + 1e-5f * sAbs + 1e-6f * r_;

            SetMaskNorm();
            set_vector_mask(-1, -1);
            vcmpvs_ge(m0, cx0, xLo - sPad, s0Rep, 1, 1, 8, 8);
            vcmpvs_le(m1, cx0, xHi + sPad, s0Rep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, s0MaskU16);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(m0),
                 reinterpret_cast<__ubuf__ uint16_t *>(m0),
                 reinterpret_cast<__ubuf__ uint16_t *>(m1), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, xSlice0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sx0),
                      reinterpret_cast<__ubuf__ uint32_t *>(cx0),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            uint32_t stripLen = static_cast<uint32_t>(get_rsvd_cnt());
            if (stripLen == 0u) {
                SetMaskNorm();
                set_vector_mask(-1, -1);
                continue;
            }
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sx1),
                      reinterpret_cast<__ubuf__ uint32_t *>(cx1),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(sJ),
                      reinterpret_cast<__ubuf__ uint32_t *>(xRamp),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            uint8_t stripRep = static_cast<uint8_t>((stripLen + 63u) >> 6);
            uint32_t stripMaskU16 = static_cast<uint32_t>(stripRep) * 4u;
            __ubuf__ uint8_t *ymLo = Ptr<uint8_t>(OFF_YMLO);
            __ubuf__ uint8_t *ymHi = Ptr<uint8_t>(OFF_YMHI);
            float yFullSpan = qyCut[GRID_G] - qyCut[0];

            // Cut C: Batch-generate ALL GRID_G Y-cell masks ONCE per X-strip (72 -> 12 barriers!)
            SetMaskNorm();
            set_vector_mask(-1, -1);
            #pragma nounroll
            for (uint32_t gy = 0u; gy < GRID_G; ++gy) {
                if (cellCnt[gx * GRID_G + gy] == 0u) continue;
                float yLo = qyCut[gy], yHi = qyCut[gy + 1u];
                float yAbs = (yLo < 0.0f ? -yLo : yLo) + (yHi < 0.0f ? -yHi : yHi) + yFullSpan;
                float cPad = r_ + 1e-5f * yAbs + 1e-6f * r_;
                vcmpvs_ge(ymLo + gy * 256u, sx1, yLo - cPad, stripRep, 1, 1, 8, 8);
                vcmpvs_le(ymHi + gy * 256u, sx1, yHi + cPad, stripRep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, stripMaskU16);
            #pragma nounroll
            for (uint32_t gy = 0u; gy < GRID_G; ++gy) {
                if (cellCnt[gx * GRID_G + gy] == 0u) continue;
                vand(reinterpret_cast<__ubuf__ uint16_t *>(ymLo + gy * 256u),
                     reinterpret_cast<__ubuf__ uint16_t *>(ymLo + gy * 256u),
                     reinterpret_cast<__ubuf__ uint16_t *>(ymHi + gy * 256u), 1, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t gy = 0u; gy < GRID_G; ++gy) {
                uint32_t c = gx * GRID_G + gy;
                uint32_t qCnt = cellCnt[c];
                if (qCnt == 0u) continue;
                uint32_t yOff = cellYOff[c];
                uint32_t hBase = cellHSt[c];

                SetMaskCount();
                set_vector_mask(0, stripLen);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(t0),
                          reinterpret_cast<__ubuf__ uint32_t *>(sx0),
                          reinterpret_cast<__ubuf__ uint32_t *>(ymLo + gy * 256u), 1, 1, 0, 8, 8);
                uint32_t hit = static_cast<uint32_t>(get_rsvd_cnt());
                if (hit == 0u) {
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    continue;
                }
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(t1),
                          reinterpret_cast<__ubuf__ uint32_t *>(sx1),
                          reinterpret_cast<__ubuf__ uint32_t *>(ymLo + gy * 256u), 1, 1, 0, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(t2),
                          reinterpret_cast<__ubuf__ uint32_t *>(sJ),
                          reinterpret_cast<__ubuf__ uint32_t *>(ymLo + gy * 256u), 1, 1, 0, 8, 8);
                PipeBarrier<PIPE_V>();

                // Cut A: Global 62-bit VecCtz fast path (K<=4 && !ignoreSame_) vs cRep<=3 vreducev2 path
                const uint32_t firstCap = useGlobalVecCtz ? 62u : ((K_ <= 4u) ? 64u : CELL_CAP);
                if (hit > firstCap) anyOverflow = true;
                uint32_t firstCnt = (hit < firstCap) ? hit : firstCap;
                uint8_t cRep = (firstCnt <= 64u) ? 1u : ((firstCnt <= 128u) ? 2u : 3u);
                uint32_t aligned = static_cast<uint32_t>(cRep) << 6;
                __ubuf__ uint8_t *qMask = (cRep == 1u) ? qMask1 : ((cRep == 2u) ? qMask2 : qMask3);
                __ubuf__ float *evX = t0;
                __ubuf__ float *evY = t1;
                __ubuf__ int32_t *evJ32 = t2;
                __ubuf__ float *brcBuf = Ptr<float>(OFF_STREAM_X0); // 16,384 B >= 55*256 B, FREE during Slice 0!

                if (__builtin_expect(useGlobalVecCtz, 1)) {
                    uint32_t mOff = cellMOff[c];
                    set_vector_mask(0, firstCnt);
                    vadds(cellJTab + c * 64u, evJ32, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
                    set_vector_mask(0, AlignUp32U(qCnt, 8u));
                    vector_dup(cellBaseByte + mOff, static_cast<int32_t>(c * 256u), 1, 1, 1, 8, 0);
                    SetMaskNorm();
                    uint64_t padMask = ~((1ULL << firstCnt) - 1ULL); // always includes lanes 62, 63!
                    set_vector_mask(0ULL, padMask);
                    vector_dup(evX, NanFloat(), 1, 1, 1, 8, 0);
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();

                    #pragma nounroll
                    for (uint32_t p = 0u; p < qCnt; p += EVAL_PKT_C1) {
                        uint32_t qb = (qCnt - p > EVAL_PKT_C1) ? EVAL_PKT_C1 : (qCnt - p);
                        uint8_t qb8 = static_cast<uint8_t>(qb);
                        uint32_t yPos = yOff + p;
                        uint32_t yAlign = yPos & ~7u;
                        uint32_t yLead  = yPos & 7u;
                        uint8_t bRep = static_cast<uint8_t>((yLead + qb + 7u) >> 3);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcBuf),
                              reinterpret_cast<__ubuf__ uint32_t *>(ordY0 + yAlign), 8u, 64u, bRep);
                        PipeBarrier<PIPE_V>();
                        vadd(candX, brcBuf + yLead * 64u, evX, qb8, 1, 0, 1, 8, 8, 0);
                        PipeBarrier<PIPE_V>();
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcBuf),
                              reinterpret_cast<__ubuf__ uint32_t *>(ordY1 + yAlign), 8u, 64u, bRep);
                        PipeBarrier<PIPE_V>();
                        vadd(candY, brcBuf + yLead * 64u, evY, qb8, 1, 0, 1, 8, 8, 0);
                        PipeBarrier<PIPE_V>();
                        vmul(candX, candX, candX, qb8, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vmla(candX, candY, candY, qb8, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vcmpvs_le(flatMaskAll + (mOff + p) * 8u, candX, r2_, qb8, 1, 1, 8, 8);
                        PipeBarrier<PIPE_V>();
                    }
                    continue;
                }

                EvalCellLegacy2DCold(
                    evX, evY, evJ32, ordY0, ordY1, ordOrig, ordHit16, brcBuf,
                    cellJ16, cellJF, candX, candY, qMask, ignMask,
                    firstCnt, cRep, aligned, qCnt, yOff, hBase,
                    K_, r2_, ignoreSame_, EVAL_PKT_C1, EVAL_PKT, HIT_TMP_STRIDE_C1, HIT_TMP_STRIDE);
            } // gy
        } // gx

        // ONE-SHOT Compact-First + Bank-Group-Free Global 62-bit Vector-CTZ (qRep<=16 -> -25% CTZ+vgather & 0 BG conflicts!)
        __ubuf__ int16_t *compK16B = Ptr<int16_t>(OFF_WORK + 51200u);         // 8,192 B (abs 131,584..139,776, disjoint from t0!)
        if (__builtin_expect(useGlobalVecCtz && mTot > 0u, 1)) {
            uint8_t ctzRep = static_cast<uint8_t>((yLen + 63u) >> 6);         // <= 16 (vs mRep=22 -> -27% on ALL CTZ+vgather!)
            __ubuf__ int32_t *w0Tmp    = Ptr<int32_t>(OFF_WORK + 0u);         // 5,632 B (1408 i32)
            __ubuf__ int32_t *w1Tmp    = Ptr<int32_t>(OFF_WORK + 5888u);      // 5,632 B
            // 4,352 B stride (%1024 = 256) rotates strictly across BG0->BG1->BG2->BG3 -> ZERO bank-group conflicts!
            __ubuf__ int32_t *w0       = Ptr<int32_t>(OFF_WORK + 12288u);     // BG0 (4,096 B used)
            __ubuf__ int32_t *w1       = Ptr<int32_t>(OFF_WORK + 16640u);     // BG1
            __ubuf__ int32_t *a0       = Ptr<int32_t>(OFF_WORK + 20992u);     // BG2
            __ubuf__ int32_t *a1       = Ptr<int32_t>(OFF_WORK + 25344u);     // BG3
            __ubuf__ int32_t *t0v      = Ptr<int32_t>(OFF_WORK + 29696u);     // BG0
            __ubuf__ int32_t *t1v      = Ptr<int32_t>(OFF_WORK + 34048u);     // BG1
            __ubuf__ int32_t *bOff     = Ptr<int32_t>(OFF_WORK + 38400u);     // BG2
            __ubuf__ int32_t *cBaseCmp = Ptr<int32_t>(OFF_WORK + 42752u);     // BG3
            __ubuf__ int32_t *zeroI    = Ptr<int32_t>(OFF_WORK + 59392u);     // 256 B
            __ubuf__ int32_t *const63  = Ptr<int32_t>(OFF_WORK + 59648u);     // 256 B
            __ubuf__ uint32_t *mask7F  = Ptr<uint32_t>(OFF_WORK + 59904u);    // 256 B
            __ubuf__ uint8_t *m0v      = Ptr<uint8_t>(OFF_WORK + 60160u);     // 256 B
            __ubuf__ uint8_t *m1v      = Ptr<uint8_t>(OFF_WORK + 60416u);     // 256 B
            __ubuf__ uint32_t *selPtr0 = Ptr<uint32_t>(OFF_WORK + 60672u);    // 256 B
            __ubuf__ uint32_t *selPtr1 = Ptr<uint32_t>(OFF_WORK + 60928u);    // 256 B
            // 16-Way Batched Direct vtranspose into ordHit16 (matIn pre-filled -1 -> 48c initcheck-clean & -0.6 us!)
            __ubuf__ int16_t *matIn    = Ptr<int16_t>(OFF_WORK + 61440u);     // 8,192 B (16 * 16x16 i16)

            const uint32_t m0Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(m0v));
            const uint32_t m1Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(m1v));
            const uint32_t cellJTabAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cellJTab));

            SetMaskNorm();
            set_vector_mask(-1, -1);
            vector_dup(w0, static_cast<int32_t>(0), ctzRep, 1, 1, 8, 0);
            vector_dup(w1, static_cast<int32_t>(0), ctzRep, 1, 1, 8, 0);
            vector_dup(cBaseCmp, static_cast<int32_t>(0), ctzRep, 1, 1, 8, 0);
            vector_dup(zeroI, static_cast<int32_t>(0), 1, 1, 1, 8, 0);
            vector_dup(const63, static_cast<int32_t>(63), 1, 1, 1, 8, 0);
            vector_dup(mask7F, 0x7FFFFFFFu, 1, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(m0v), 0u, 1, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(m1v), 0u, 1, 1, 1, 8, 0);
            vector_dup(selPtr0, m0Addr, 1, 1, 1, 8, 0);
            vector_dup(selPtr1, m1Addr, 1, 1, 1, 8, 0);
            vector_dup(matIn, static_cast<int16_t>(-1), 32, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();

            // Deinterleave flatMaskAll (mTot*2 u32) -> (w0Tmp, w1Tmp), then COMPACT ONCE (mTot -> yLen <= 1024)!
            SetMaskCount();
            set_vector_mask(0, mTot * 2u);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(w0Tmp),
                      reinterpret_cast<__ubuf__ uint32_t *>(flatMaskAll),
                      reinterpret_cast<__ubuf__ uint32_t *>(flatMaskAll), 1, 1, 1, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(w1Tmp),
                      reinterpret_cast<__ubuf__ uint32_t *>(flatMaskAll),
                      reinterpret_cast<__ubuf__ uint32_t *>(flatMaskAll), 1, 1, 2, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, mTot);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(w0),
                      reinterpret_cast<__ubuf__ uint32_t *>(w0Tmp),
                      reinterpret_cast<__ubuf__ uint32_t *>(validMask), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(w1),
                      reinterpret_cast<__ubuf__ uint32_t *>(w1Tmp),
                      reinterpret_cast<__ubuf__ uint32_t *>(validMask), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(cBaseCmp),
                      reinterpret_cast<__ubuf__ uint32_t *>(cellBaseByte),
                      reinterpret_cast<__ubuf__ uint32_t *>(validMask), 1, 1, 0, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            vshr(reinterpret_cast<__ubuf__ uint32_t *>(a0),
                 reinterpret_cast<__ubuf__ uint32_t *>(w0), 31u, ctzRep, 1, 1, 8, 8, false);
            vadd(w1, w1, w1, ctzRep, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(w0),
                 reinterpret_cast<__ubuf__ uint16_t *>(w0),
                 reinterpret_cast<__ubuf__ uint16_t *>(mask7F), ctzRep, 1, 1, 1, 8, 8, 0);
            PipeBarrier<PIPE_V>();
            vor(reinterpret_cast<__ubuf__ uint16_t *>(w1),
                reinterpret_cast<__ubuf__ uint16_t *>(w1),
                reinterpret_cast<__ubuf__ uint16_t *>(a0), ctzRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t k = 0u; k < K_; ++k) {
                vsub(a0, zeroI, w0, ctzRep, 1, 1, 1, 8, 0, 8);
                vsub(a1, zeroI, w1, ctzRep, 1, 1, 1, 8, 0, 8);
                PipeBarrier<PIPE_V>();
                vand(reinterpret_cast<__ubuf__ uint16_t *>(t0v),
                     reinterpret_cast<__ubuf__ uint16_t *>(w0),
                     reinterpret_cast<__ubuf__ uint16_t *>(a0), ctzRep, 1, 1, 1, 8, 8, 8);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(t1v),
                     reinterpret_cast<__ubuf__ uint16_t *>(w1),
                     reinterpret_cast<__ubuf__ uint16_t *>(a1), ctzRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vconv_s322f32(reinterpret_cast<__ubuf__ float *>(a0), t0v, ctzRep, 1, 1, 8, 8);
                vconv_s322f32(reinterpret_cast<__ubuf__ float *>(a1), t1v, ctzRep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vcmpvs_ne(m0v, reinterpret_cast<__ubuf__ float *>(a0), 0.0f, ctzRep, 1, 1, 8, 8);
                vcmpvs_ne(m1v, reinterpret_cast<__ubuf__ float *>(a1), 0.0f, ctzRep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vshr(reinterpret_cast<__ubuf__ uint32_t *>(a0),
                     reinterpret_cast<__ubuf__ uint32_t *>(a0), 23u, ctzRep, 1, 1, 8, 8, false);
                vshr(reinterpret_cast<__ubuf__ uint32_t *>(a1),
                     reinterpret_cast<__ubuf__ uint32_t *>(a1), 23u, ctzRep, 1, 1, 8, 8, false);
                PipeBarrier<PIPE_V>();
                vadds(a0, a0, static_cast<int32_t>(-127), ctzRep, 1, 1, 8, 8);
                vadds(a1, a1, static_cast<int32_t>(-96), ctzRep, 1, 1, 8, 8);
                set_cmpmask(reinterpret_cast<__ubuf__ float *>(selPtr1));
                PipeBarrier<PIPE_V>();
                vsel(reinterpret_cast<__ubuf__ float *>(a1),
                     reinterpret_cast<__ubuf__ float *>(a1),
                     reinterpret_cast<__ubuf__ float *>(const63), ctzRep, 1, 1, 1, 8, 8, 0, 2);
                set_cmpmask(reinterpret_cast<__ubuf__ float *>(selPtr0));
                PipeBarrier<PIPE_V>();
                vsel(reinterpret_cast<__ubuf__ float *>(a0),
                     reinterpret_cast<__ubuf__ float *>(a0),
                     reinterpret_cast<__ubuf__ float *>(a1), ctzRep, 1, 1, 1, 8, 8, 8, 2);
                vsel(reinterpret_cast<__ubuf__ float *>(bOff),
                     reinterpret_cast<__ubuf__ float *>(zeroI),
                     reinterpret_cast<__ubuf__ float *>(t1v), ctzRep, 1, 1, 1, 8, 0, 8, 2);
                PipeBarrier<PIPE_V>();
                vsub(w0, w0, t0v, ctzRep, 1, 1, 1, 8, 8, 8);
                vsub(w1, w1, bOff, ctzRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadd(bOff, a0, a0, ctzRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadd(bOff, bOff, bOff, ctzRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadd(bOff, bOff, cBaseCmp, ctzRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(a0),
                        reinterpret_cast<__ubuf__ uint32_t *>(bOff), cellJTabAddr, 8u, ctzRep);
                PipeBarrier<PIPE_V>();
                vconv_s322s16(compK16B + k * 1024u, a0, ctzRep, 1, 1, 4, 8);
                PipeBarrier<PIPE_V>();
            }

            // compK16B[k] is ALREADY compacted [0..yLen-1] -> Direct 16-Way Batched vtranspose into ordHit16!
            // Also writes -1 into tail rows [yLen .. totalG*16 - 1] (48c initcheck-clean, deletes 64-iter vadds copy!)
            set_vector_mask(0ULL, 0xFFULL);
            const uint32_t totalG = (yLen + 15u) >> 4;
            #pragma nounroll
            for (uint32_t g0 = 0u; g0 < totalG; g0 += 16u) {
                uint32_t nMat = (totalG - g0 > 16u) ? 16u : (totalG - g0);
                uint8_t nMat8 = static_cast<uint8_t>(nMat);
                #pragma nounroll
                for (uint32_t k = 0u; k < K_; ++k) {
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(matIn + k * 16u),
                          reinterpret_cast<__ubuf__ int32_t *>(compK16B + k * 1024u + g0 * 16u),
                          static_cast<int32_t>(0), nMat8, 1, 1, 16, 1);
                }
                PipeBarrier<PIPE_V>();
                #pragma nounroll
                for (uint32_t m = 0u; m < nMat; ++m) {
                    vtranspose(reinterpret_cast<__ubuf__ uint16_t *>(ordHit16 + (g0 + m) * 256u),
                               reinterpret_cast<__ubuf__ uint16_t *>(matIn + m * 256u));
                }
                PipeBarrier<PIPE_V>();
            }
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }

        // ONE-SHOT global post-Slice-0 vector underfull scan over ALL yLen<=1024 queries + Batched In-UB Fast Repair!
        if (xSlice0 < N_ || anyOverflow) {
            __ubuf__ uint16_t *uOrd = Ptr<uint16_t>(OFF_UORD);
            __ubuf__ uint8_t *uCnt  = Ptr<uint8_t>(OFF_UCNT);
            __ubuf__ float *lastAllF    = candX; // 4,096 B <= 12,288 B
            __ubuf__ uint32_t *uIdxAll  = reinterpret_cast<__ubuf__ uint32_t *>(t0); // 4,096 B <= 6,144 B
            uint8_t uRep = static_cast<uint8_t>((yLen + 63u) >> 6);

            SetMaskNorm();
            set_vector_mask(-1, -1);
            vector_dup(lastAllF, 0.0f, uRep, 1, 1, 8, 0);
            __ubuf__ int16_t *lastSrc16;
            if (__builtin_expect(useGlobalVecCtz && mTot > 0u, 1)) {
                lastSrc16 = compK16B + (K_ - 1u) * 1024u;
                PipeBarrier<PIPE_V>();
                SetMaskCount();
            } else {
                __ubuf__ uint16_t *kMaskBig = reinterpret_cast<__ubuf__ uint16_t *>(t1);
                __ubuf__ int16_t *lastAll16 = reinterpret_cast<__ubuf__ int16_t *>(candY);
                vector_dup(kMaskBig, static_cast<uint16_t>(1u << (K_ - 1u)), 8, 1, 1, 8, 0);
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                set_vector_mask(0, yLen * 16u);
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(lastAll16),
                          reinterpret_cast<__ubuf__ uint16_t *>(ordHit16),
                          kMaskBig, 1, 1, 0, 8, 8);
                PipeBarrier<PIPE_V>();
                lastSrc16 = lastAll16;
            }
            set_vector_mask(0, yLen);
            vconv_s162f32(lastAllF, lastSrc16, 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            vcmpvs_lt(m0, lastAllF, 0.0f, uRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, yLen);
            vreducev2(uIdxAll, reinterpret_cast<__ubuf__ uint32_t *>(xRamp),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            uint32_t nU = static_cast<uint32_t>(get_rsvd_cnt());
            SetMaskNorm();
            set_vector_mask(-1, -1);
            if (nU > 0u) {
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                if (__builtin_expect(nU <= 64u && anyOverflow, 1)) {
                    // Batched In-UB Slice-0 Repair: ALL nU<=64 queries in ONE PIPE_V wave + ONE V_S + ONE S_V!
                    // mR at OFF_WORK + 12288 (64*256=16,384 B -> ends 109,056 << OFF_T0=121,344 = uIdxAll!)
                    __ubuf__ float *d2R   = Ptr<float>(OFF_WORK + 0u);
                    __ubuf__ float *tmpR  = Ptr<float>(OFF_WORK + 8192u);
                    __ubuf__ uint8_t *mR  = Ptr<uint8_t>(OFF_WORK + 16384u);
                    const uint32_t wLimR = static_cast<uint32_t>(s0Rep);
                    const uint64_t lastMaskR = ((xSlice0 & 63u) == 0u) ? ~0ULL : ((1ULL << (xSlice0 & 63u)) - 1ULL);
                    #pragma nounroll
                    for (uint32_t k = 0u; k < nU; ++k) {
                        uint32_t oi = uIdxAll[k];
                        uint32_t yIdx = hit2YOff[oi];
                        float nx = ordY0[yIdx], ny = ordY1[yIdx];
                        SetMaskNorm();
                        set_vector_mask(-1, -1);
                        vector_dup(d2R, r2_ + 1.0f, s0Rep, 1, 1, 8, 0);
                        PipeBarrier<PIPE_V>();
                        SetMaskCount();
                        set_vector_mask(0, xSlice0);
                        vadds(d2R, cx0, nx, 1, 1, 1, 8, 8);
                        vadds(tmpR, cx1, ny, 1, 1, 1, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vmul(d2R, d2R, d2R, 1, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vmla(d2R, tmpR, tmpR, 1, 1, 1, 1, 8, 8, 8);
                        SetMaskNorm();
                        set_vector_mask(-1, -1);
                        PipeBarrier<PIPE_V>();
                        vcmpvs_le(mR + k * 256u, d2R, r2_, s0Rep, 1, 1, 8, 8);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    uint32_t remU = 0u;
                    for (uint32_t k = 0u; k < nU; ++k) {
                        uint32_t oi = uIdxAll[k];
                        int32_t gi = ordOrig[hit2YOff[oi]];
                        __ubuf__ uint64_t *mR64 = reinterpret_cast<__ubuf__ uint64_t *>(mR + k * 256u);
                        __ubuf__ int16_t *row = ordHit16 + oi * 16u;
                        uint32_t cur = 0u;
                        for (uint32_t w = 0u; w < wLimR && cur < K_; ++w) {
                            uint64_t m = mR64[w];
                            if (w + 1u == wLimR) m &= lastMaskR;
                            if (m == 0ULL) continue;
                            uint32_t jBaseW = w << 6;
                            while (m != 0ULL && cur < K_) {
                                uint64_t l0 = m & (0ULL - m);
                                m ^= l0;
                                uint32_t jv = jBaseW + (63u - static_cast<uint32_t>(clz(static_cast<int64_t>(l0))));
                                if (!ignoreSame_ || static_cast<int32_t>(jv) != gi) {
                                    row[cur++] = static_cast<int16_t>(jv);
                                }
                            }
                        }
                        for (uint32_t t = cur; t < K_; ++t) row[t] = static_cast<int16_t>(-1);
                        if (cur < K_) {
                            uOrd[remU] = static_cast<uint16_t>(oi);
                            uCnt[remU] = static_cast<uint8_t>(cur);
                            ++remU;
                        }
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID4);
                    WaitFlag<HardEvent::S_V>(EVENT_ID4);
                    if (__builtin_expect(remU > 0u && xSlice0 < N_, 0)) {
                        if (remU <= 32u) {
                            // Direct stream X[xSlice0..N_) ONLY for the <=32 surviving queries (0 cell re-filtering!)
                            __ubuf__ float *streamX0 = Ptr<float>(OFF_STREAM_X0);
                            __ubuf__ float *streamX1 = Ptr<float>(OFF_STREAM_X1);
                            __ubuf__ int32_t *sJBuf  = Ptr<int32_t>(OFF_SJ);
                            for (uint32_t xB = xSlice0; xB < N_ && remU > 0u; xB += X_STREAM_TILE) {
                                uint32_t xL = (N_ - xB > X_STREAM_TILE) ? X_STREAM_TILE : (N_ - xB);
                                Load2DToSoa(xGm_, xB, xL, streamX0, streamX1, OFF_STREAM_RAW, OFF_STREAM_HALF);
                                SetMaskCount();
                                set_vector_mask(0, xL);
                                vadds(sJBuf, xRamp, static_cast<int32_t>(xB), 1, 1, 1, 8, 8);
                                SetMaskNorm();
                                set_vector_mask(-1, -1);
                                PipeBarrier<PIPE_V>();
                                ContinueQueriesOnArrays2D(streamX0, streamX1, sJBuf, xL, uOrd, uCnt, remU);
                            }
                        } else {
                            StreamRemainingXPerCell2D(xSlice0, remU, false);
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < nU; ++k) {
                        uint32_t oi = uIdxAll[k];
                        __ubuf__ int16_t *row = ordHit16 + oi * 16u;
                        uint32_t cur = 0u;
                        while (cur < K_ && row[cur] >= 0) ++cur;
                        uOrd[k] = static_cast<uint16_t>(oi);
                        uCnt[k] = static_cast<uint8_t>(cur);
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID4);
                    WaitFlag<HardEvent::S_V>(EVENT_ID4);
                    StreamRemainingXPerCell2D(xSlice0, nU, anyOverflow);
                }
            }
        }

        // ---- Stage 5: 1-instr vgatherb Unpermute (ordHit16 -> chunkHit16) + Ping-Pong 2x4KB Contiguous MTE3 Emit! ----
        __ubuf__ int16_t *chunkHit16  = Ptr<int16_t>(OFF_CHUNKHIT16);
        __ubuf__ int64_t *out0Bank[2] = {Ptr<int64_t>(OFF_S5_OUT0A), Ptr<int64_t>(OFF_S5_OUT0B)};
        __ubuf__ int64_t *out1Bank[2] = {Ptr<int64_t>(OFF_S5_OUT1A), Ptr<int64_t>(OFF_S5_OUT1B)};
        __ubuf__ uint16_t *kMask16    = Ptr<uint16_t>(OFF_S5_KMASK);
        __ubuf__ float *J32_f         = Ptr<float>(OFF_S5_J32F);
        __ubuf__ int16_t *sliceJ16    = Ptr<int16_t>(OFF_S5_SLICE16);
        __ubuf__ int32_t *J32         = Ptr<int32_t>(OFF_S5_J32);
        __ubuf__ int32_t *Ibase32     = Ptr<int32_t>(OFF_S5_IBASE);
        __ubuf__ int32_t *I32         = Ptr<int32_t>(OFF_S5_I32);
        __ubuf__ uint32_t *iRelOff    = Ptr<uint32_t>(OFF_S5_IRELOFF);
        __ubuf__ int32_t *chunkQId    = Ptr<int32_t>(OFF_S5_CHUNKQ);
        __ubuf__ uint32_t *patK32     = Ptr<uint32_t>(OFF_S5_PATK);

        const uint32_t ordHitAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(ordHit16));
        const uint32_t chunkQIdAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(chunkQId));
        const uint32_t emitQ = (K_ <= 4u) ? 128u : ((K_ <= 8u) ? 64u : 32u);
        const bool kFast8_16 = (K_ == 8u || K_ == 16u);
        const bool kFast2_7  = (K_ >= 2u && K_ <= 7u);
        const uint16_t kBlks8 = static_cast<uint16_t>(K_ >> 3);
        const uint32_t sentBits32 = (1u << K_) - 1u;

        SetMaskNorm();
        set_vector_mask(-1, -1);
        vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(chunkHit16), orig2Ord, ordHitAddr,
                 8u, 1u, static_cast<uint8_t>((yLen + 7u) >> 3));
        SetMaskCount();
        set_vector_mask(0, AlignUp32U(yLen, 8u));
        vadds(chunkQId, xRamp, static_cast<int32_t>(qChunk0), 1, 1, 1, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        if (K_ < 16u) {
            vector_dup(kMask16, static_cast<uint16_t>(sentBits32), 1, 1, 1, 8, 0);
        }
        if (kFast2_7) {
            uint32_t patK = sentBits32 * 0x01010101u;
            vector_dup(patK32, patK, 1, 1, 1, 8, 0);
        } else if (!kFast8_16 && K_ != 1u) {
            vector_dup(iRelOff, 0u, 8, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            uint32_t g = K_ & 7u;
            uint32_t qStep = (g == 4u) ? 2u : ((g == 2u || g == 6u) ? 4u : 8u);
            for (uint32_t q = 0u; q < qStep; ++q) {
                uint32_t baseSlot = q * K_;
                uint32_t iByte = q * 4u;
                for (uint32_t t = 0u; t < K_; ++t) iRelOff[baseSlot + t] = iByte;
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            SetMaskCount();
            #pragma nounroll
            for (uint32_t curQ = qStep; curQ < emitQ; curQ <<= 1) {
                set_vector_mask(0, curQ * K_);
                vadds(reinterpret_cast<__ubuf__ int32_t *>(iRelOff + curQ * K_),
                      reinterpret_cast<__ubuf__ int32_t *>(iRelOff),
                      static_cast<int32_t>(curQ * 4u), 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
        }
        PipeBarrier<PIPE_V>();

        bool bankBusy[2] = {false, false};
        uint32_t pp = 0u;

        #pragma nounroll
        for (uint32_t e0 = 0u; e0 < yLen; e0 += emitQ) {
            uint32_t eb = (yLen - e0 > emitQ) ? emitQ : (yLen - e0);
            uint32_t eElems = eb * K_;
            uint8_t convRep = static_cast<uint8_t>((eElems + 63u) >> 6);

            if (bankBusy[pp]) {
                WaitFlag<HardEvent::MTE3_V>(pp == 0u ? EVENT_ID2 : EVENT_ID3);
                bankBusy[pp] = false;
            }

            __ubuf__ int16_t *j16Src = chunkHit16 + e0 * 16u;
            if (K_ < 16u) {
                SetMaskCount();
                set_vector_mask(0, eb * 16u);
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(sliceJ16),
                          reinterpret_cast<__ubuf__ uint16_t *>(j16Src),
                          kMask16, 1, 1, 0, 8, 8);
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
                j16Src = sliceJ16;
            }

            SetMaskCount();
            set_vector_mask(0, eElems);
            vconv_s162f32(J32_f, j16Src, 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            __ubuf__ int32_t *iSrcPtr = Ibase32;
            if (K_ == 1u) {
                iSrcPtr = chunkQId + e0;
            } else if (kFast2_7) {
                uint8_t gRep = static_cast<uint8_t>((eb + 7u) >> 3);
                vbrcb(iRelOff, reinterpret_cast<__ubuf__ uint32_t *>(chunkQId + e0), 1u, 8u, gRep);
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                set_vector_mask(0, eb * 8u);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32), iRelOff, patK32, 1, 1, 0, 8, 8);
                SetMaskNorm();
                set_vector_mask(-1, -1);
            } else if (kFast8_16) {
                uint8_t gRep = static_cast<uint8_t>((eb + 7u) >> 3);
                for (uint16_t kb = 0u; kb < kBlks8; ++kb) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + static_cast<uint32_t>(kb) * 8u),
                          reinterpret_cast<__ubuf__ uint32_t *>(chunkQId + e0),
                          kBlks8, static_cast<uint16_t>(kBlks8 * 8u), gRep);
                }
            } else {
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32), iRelOff,
                        chunkQIdAddr + e0 * 4u, 8u, convRep);
            }
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, eElems);
            vconv_f322s32z(J32, J32_f, 1, 1, 1, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            ConvertJ32AndIbaseToOut64(out0Bank[pp], out1Bank[pp], I32, I32, iSrcPtr, J32, eElems);
            event_t ev = (pp == 0u) ? EVENT_ID2 : EVENT_ID3;
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            StoreOutPairRaw(outGmBase_, E_, static_cast<uint64_t>(qChunk0 + e0) * K_,
                            eElems, out0Bank[pp], out1Bank[pp]);
            SetFlag<HardEvent::MTE3_V>(ev);
            bankBusy[pp] = true;
            pp ^= 1u;
        }

        if (bankBusy[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (bankBusy[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        return true;
    }

    // FastCtz64 general fallback for K in 17..32 or N > 32767 or degenerate/collapsed 2D clouds
    __attribute__((noinline, section(".text.cold"))) __aicore__ void ProcessStreaming2D(uint32_t yStart, uint32_t yEnd) {
        __ubuf__ float *sx0 = Ptr<float>(OFF_S_FX0);
        __ubuf__ float *sx1 = Ptr<float>(OFF_S_FX1);
        __ubuf__ float *d2Ptr = Ptr<float>(OFF_S_D2);
        __ubuf__ float *tmpPtr = Ptr<float>(OFF_S_TMP);
        __ubuf__ uint8_t *qMaskBase = Ptr<uint8_t>(OFF_S_MASK + 768u);
        __ubuf__ int64_t *out0Ptr = Ptr<int64_t>(OFF_S_OUT0);
        __ubuf__ int64_t *out1Ptr = Ptr<int64_t>(OFF_S_OUT1);

        constexpr uint32_t QB = 16u;
        float qx[QB], qy[QB];
        uint8_t qCntArr[QB];
        uint16_t act[QB];
        int32_t hits[QB][32];

        for (uint32_t q0 = yStart; q0 < yEnd; q0 += QB) {
            uint32_t qB = (yEnd - q0 > QB) ? QB : (yEnd - q0);
            Load2DToSoa(yGm_, q0, qB, sx0, sx1, OFF_S_RAW, OFF_S_X0);
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            uint32_t actCnt = qB;
            for (uint32_t i = 0u; i < qB; ++i) {
                qx[i] = sx0[i];
                qy[i] = sx1[i];
                qCntArr[i] = 0u;
                act[i] = static_cast<uint16_t>(i);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);

            for (uint32_t xBase = 0u; xBase < N_ && actCnt > 0u; xBase += STRAG_TILE) {
                uint32_t xLen = (N_ - xBase > STRAG_TILE) ? STRAG_TILE : (N_ - xBase);
                Load2DToSoa(xGm_, xBase, xLen, sx0, sx1, OFF_S_RAW, OFF_S_X0);
                uint32_t wLim = (xLen + 63u) >> 6;
                uint8_t xRep = static_cast<uint8_t>(wLim);
                uint64_t lastMask = ((xLen & 63u) == 0u) ? ~0ULL : ((1ULL << (xLen & 63u)) - 1ULL);

                uint32_t newAct = 0u;
                SetMaskNorm();
                set_vector_mask(-1, -1);
                #pragma nounroll
                for (uint32_t idx = 0u; idx < actCnt; idx += 4u) {
                    uint32_t batch = (actCnt - idx >= 4u) ? 4u : (actCnt - idx);
                    uint16_t id[4];
                    for (uint32_t b = 0u; b < batch; ++b) id[b] = act[idx + b];
                    for (uint32_t b = batch; b < 4u; ++b) id[b] = id[0];

                    EvalQuadVecRaw<2u>(sx0, sx1, sx1, d2Ptr, tmpPtr, STRAG_SOA,
                                       qMaskBase, STRAG_MSTRIDE,
                                       qx[id[0]], qy[id[0]], 0.0f, qx[id[1]], qy[id[1]], 0.0f,
                                       qx[id[2]], qy[id[2]], 0.0f, qx[id[3]], qy[id[3]], 0.0f, 0u, r2_, xRep);

                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    #pragma nounroll
                    for (uint32_t b = 0u; b < batch; ++b) {
                        uint16_t s = id[b];
                        uint32_t cur = qCntArr[s];
                        int32_t gi = static_cast<int32_t>(q0 + s);
                        __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(qMaskBase + b * STRAG_MSTRIDE);
                        for (uint32_t w = 0u; w < wLim && cur < K_; ++w) {
                            uint64_t m = m64[w];
                            if (w + 1u == wLim) m &= lastMask;
                            if (m == 0ULL) continue;
                            uint32_t jBaseW = xBase + (w << 6);
                            while (m != 0ULL && cur < K_) {
                                uint64_t l0 = m & (0ULL - m);
                                m ^= l0;
                                uint32_t jv = jBaseW + (63u - static_cast<uint32_t>(clz(static_cast<int64_t>(l0))));
                                if (!ignoreSame_ || static_cast<int32_t>(jv) != gi) {
                                    hits[s][cur++] = static_cast<int32_t>(jv);
                                }
                            }
                        }
                        qCntArr[s] = static_cast<uint8_t>(cur);
                        if (cur < K_) act[newAct++] = s;
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID4);
                    WaitFlag<HardEvent::S_V>(EVENT_ID4);
                }
                actCnt = newAct;
            }

            uint32_t totalE = qB * K_;
            for (uint32_t i = 0u; i < qB; ++i) {
                int64_t gi = static_cast<int64_t>(q0 + i);
                uint32_t cur = qCntArr[i];
                for (uint32_t t = 0u; t < K_; ++t) {
                    if (t < cur) {
                        out0Ptr[i * K_ + t] = gi;
                        out1Ptr[i * K_ + t] = static_cast<int64_t>(hits[i][t]);
                    } else {
                        out0Ptr[i * K_ + t] = -1;
                        out1Ptr[i * K_ + t] = -1;
                    }
                }
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
            StoreOutPairRaw(outGmBase_, E_, static_cast<uint64_t>(q0) * K_, totalE, out0Ptr, out1Ptr);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> poolBuf_;
    __ubuf__ uint8_t *poolBase_ = nullptr;

    GlobalTensor<DT_X> xGm_, yGm_;
    GlobalTensor<int64_t> outGm_;
    __gm__ int64_t *outGmBase_ = nullptr;

    uint32_t N_ = 0, M_ = 0, K_ = 0, E_ = 0, kStride_ = 8u;
    float r_ = 0.0f, r2_ = 0.0f;
    bool ignoreSame_ = false, isUnifCloud_ = false;
    uint32_t blkIdx_ = 0, blkNum_ = 1;
};

// ============================================================================
// MODE 3 (DIM_D=3, TC3/4/5): Pure AIV_ONLY (ws=0B) v9.2 3D Spatial Owner
//   - 3x vreducev2(pat3) AoS->SoA + Double-Buffered MTE2 (rawBuf[0/1] ping-pong, TILE=1536!)
//   - Contiguous Sub-Box myY0/1/2/Q Reordering -> ZERO idBuf indirection + 1-instr vadds hit writeback!
//   - Dynamic TC5-Wide UB mode (K==16 && M<=8192 -> CAND_STRIDE=4352, SUB_TILE=2752, flushThresh=2688!)
//   - TC3 numSub=1 (totalQ<=40) + TC4 sz=6 (totalQ>=180)
//   - Non-template .text.cold helpers + inlined DecodeRaw3DToSoa & FilterRange1D -> < 8.5 KB hot Phase-2 L1I!
// ============================================================================
static constexpr uint32_t MAX_SUB_3D = 24u;

static __aicore__ inline void ComputePaddedBox3D(
    float r, float mnX, float mxX, float mnY, float mxY, float mnZ, float mxZ,
    float &xLo, float &xHi, float &yLo, float &yHi, float &zLo, float &zHi) {
    float absM = (mnX < 0.0f ? -mnX : mnX) + (mxX < 0.0f ? -mxX : mxX)
               + (mnY < 0.0f ? -mnY : mnY) + (mxY < 0.0f ? -mxY : mxY)
               + (mnZ < 0.0f ? -mnZ : mnZ) + (mxZ < 0.0f ? -mxZ : mxZ);
    float pad = r + 1e-5f * absM + 1e-6f * r;
    xLo = mnX - pad; xHi = mxX + pad;
    yLo = mnY - pad; yHi = mxY + pad;
    zLo = mnZ - pad; zHi = mxZ + pad;
}


inline __attribute__((noinline, section(".text.cold"))) __aicore__ void WriteOwnedChunkCold(
    __gm__ int64_t *outGmBase, uint32_t totalSlots, uint32_t spanBegin, uint32_t spanEnd,
    __ubuf__ int64_t *carryPtr, uint32_t flat, uint32_t count,
    __ubuf__ int64_t *srcPtr, __ubuf__ int64_t *stagePtr, bool fillMinusOne) {
    uint32_t dst = (flat > spanBegin) ? flat : spanBegin;
    const uint32_t stop = (flat + count < spanEnd) ? (flat + count) : spanEnd;
    if (dst >= stop) return;

    uint32_t pos = dst - flat;
    while (dst < stop && (dst & 3u) != 0u) {
        carryPtr[dst & 3u] = fillMinusOne ? static_cast<int64_t>(-1) : srcPtr[pos];
        ++pos;
        ++dst;
        if ((dst & 3u) == 0u) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + (dst - 4u)),
                            static_cast<__ubuf__ void *>(carryPtr), 0, 1, 1, 0, 0);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        }
    }

    uint32_t bulk = (stop - dst) & ~3u;
    if (bulk > 0u) {
        if (fillMinusOne) {
            uint32_t initLen = (bulk > 512u) ? 512u : bulk;
            for (uint32_t t = 0u; t < initLen; ++t) stagePtr[t] = static_cast<int64_t>(-1);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
            while (bulk > 0u) {
                uint32_t cur = (bulk > 512u) ? 512u : bulk;
                copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + dst),
                                static_cast<__ubuf__ void *>(stagePtr),
                                0, 1, static_cast<uint16_t>(cur >> 2), 0, 0);
                dst += cur;
                pos += cur;
                bulk -= cur;
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        } else if ((pos & 3u) == 0u) {
            while (bulk > 0u) {
                uint32_t cur = (bulk > 512u) ? 512u : bulk;
                copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + dst),
                                static_cast<__ubuf__ void *>(srcPtr + pos),
                                0, 1, static_cast<uint16_t>(cur >> 2), 0, 0);
                dst += cur;
                pos += cur;
                bulk -= cur;
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        } else {
            while (bulk > 0u) {
                uint32_t cur = (bulk > 512u) ? 512u : bulk;
                for (uint32_t t = 0u; t < cur; ++t) stagePtr[t] = srcPtr[pos + t];
                SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
                copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase + dst),
                                static_cast<__ubuf__ void *>(stagePtr),
                                0, 1, static_cast<uint16_t>(cur >> 2), 0, 0);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
                dst += cur;
                pos += cur;
                bulk -= cur;
            }
        }
    }

    while (dst < stop) {
        carryPtr[dst & 3u] = fillMinusOne ? static_cast<int64_t>(-1) : srcPtr[pos];
        ++pos;
        ++dst;
    }

    if (stop == totalSlots && (stop & 3u) != 0u) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ int32_t *>(outGmBase + (stop & ~3u)),
            reinterpret_cast<__ubuf__ int32_t *>(carryPtr),
            0, 1, (stop & 3u) * 8u, 0, 0, 0, 0);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    }
}

template <typename DT_X, uint32_t DIM_D>
class KernelRadiusGeneral {
public:
    static constexpr uint32_t TILE_X = 1024u;
    static constexpr uint32_t SOA_STRIDE = 1088u;        // 1024 + 64 (multiple of 64; 1088>>3 = 136 <= 255)
    static constexpr uint32_t SCRATCH_STRIDE = 1088u;
    static constexpr uint32_t MASK_BYTE_STRIDE = 160u;   // 128 B real + 32 B sentinel (multiple of 32 B)
    static constexpr uint32_t MASK_U64_STRIDE = 20u;     // 160 / 8
    static constexpr uint32_t MAX_QB = 16u;
    static constexpr uint32_t OUT_CHUNK = 1024u;
    static constexpr uint32_t GEN_TILE_X = 256u;
    static constexpr uint32_t PAT3_WORDS = 96u;          // 96 * 4 = 384 B = 3072 bits = 1024 * 3

    // Persistent UB map for DIM_D in {2, 3} (all 32B-aligned, strictly <= 196,096 B)
    static constexpr uint32_t OFF_PTRX      = 0u;
    static constexpr uint32_t OFF_PTRY      = OFF_PTRX + PTR_CACHE_MAX * 8u;
    static constexpr uint32_t OFF_ICARRY    = OFF_PTRY + PTR_CACHE_MAX * 8u;
    static constexpr uint32_t OFF_JCARRY    = OFF_ICARRY + 32u;
    static constexpr uint32_t OFF_PAT0      = OFF_JCARRY + 32u;
    static constexpr uint32_t OFF_PAT1      = OFF_PAT0 + PAT3_WORDS * 4u;
    static constexpr uint32_t OFF_PAT2      = OFF_PAT1 + PAT3_WORDS * 4u;
    static constexpr uint32_t OFF_BASERAMP  = OFF_PAT2 + PAT3_WORDS * 4u;
    static constexpr uint32_t OFF_XSOA      = OFF_BASERAMP + TILE_X * 4u;
    static constexpr uint32_t OFF_XRAW      = OFF_XSOA + 3u * SOA_STRIDE * 4u;
    static constexpr uint32_t OFF_XHALF     = OFF_XRAW + TILE_X * 3u * 4u;
    static constexpr uint32_t OFF_OUT0      = OFF_XHALF + TILE_X * 3u * 2u;
    static constexpr uint32_t OFF_OUT1      = OFF_OUT0 + OUT_CHUNK * 8u;
    static constexpr uint32_t OFF_STAGE     = OFF_OUT1 + OUT_CHUNK * 8u;
    static constexpr uint32_t OFF_OVERLAY   = (OFF_STAGE + 4096u + 255u) & ~255u;

    // Overlay A: Prefix-512 UB-Resident First-K Early-Exit Path 1A (1 <= segXLen <= 3584, K <= 64)
    static constexpr uint32_t A_CHUNK_X         = 1792u;  // 512 Prefix + 1280 Rem window (fits 1792 in UB at once!)
    static constexpr uint32_t A_PREFIX_X        = 512u;
    static constexpr uint32_t A_REM_CHUNK_X     = 1280u;  // 20*64 -> dstRepStr=160 <= 255!
    static constexpr uint32_t A_MAX_X           = 3584u;
    static constexpr uint32_t A_MAX_QGRP        = 64u;
    static constexpr uint32_t A_MASK_STRIDE     = 480u;   // 3840 bits >= 3584 + 64 (mult of 32 B)
    static constexpr uint32_t A_MASK_U64_STRIDE = 60u;    // 480 / 8
    static constexpr uint32_t A_SCR16_STRIDE    = 3648u;  // 3584 + 64 (mult of 64 i16, >>4 = 228 <= 255!)
    static constexpr uint32_t A_PRE16_STRIDE    = 576u;   // 512 + 64 (mult of 64 i16, >>4 = 36 <= 255!)

    static constexpr uint32_t A_XSOA            = OFF_OVERLAY;                                      // 21,504 B (3*1792*4, BG0)
    static constexpr uint32_t A_QY0             = A_XSOA + 3u * A_CHUNK_X * 4u;                     //    256 B
    static constexpr uint32_t A_QY1             = A_QY0 + 256u;                                     //    256 B
    static constexpr uint32_t A_QY2             = A_QY1 + 256u;                                     //    256 B
    static constexpr uint32_t A_YRAW            = A_QY2 + 256u;                                     //    768 B (also uQy0/1/2!)
    static constexpr uint32_t A_YHALF           = A_YRAW + 768u;                                    //    512 B (64*3 f16)
    static constexpr uint32_t A_BRCY0           = ((A_YHALF + 512u + 255u) & ~511u) + 256u;         //    256 B (%512==256 BG1)
    static constexpr uint32_t A_BRCY1           = A_BRCY0 + 512u;                                   //    256 B (BG1)
    static constexpr uint32_t A_BRCY2           = A_BRCY1 + 512u;                                   //    256 B (BG1)
    static constexpr uint32_t A_IDXRAMP16       = A_BRCY2 + 256u;                                   //  7,296 B (3648 i16)
    static constexpr uint32_t A_IDXRAMP512      = A_IDXRAMP16 + A_SCR16_STRIDE * 2u;                //  1,152 B (576 i16)
    static constexpr uint32_t A_MASK            = A_IDXRAMP512 + A_PRE16_STRIDE * 2u;               // 30,720 B (64*480 B)
    static constexpr uint32_t A_RESJ16          = A_MASK + A_MAX_QGRP * A_MASK_STRIDE;              //  8,192 B (64*64 i16)
    static constexpr uint32_t A_JPACKOFF        = A_RESJ16 + 64u * 64u * 2u;                        //  4,096 B (1024 u32)
    // Eval panel (BG1/BG0 separated, max chunk <= 1280 -> 4*1280*4 = 20,480 B >= 8*512*4 = 16,384 B!):
    static constexpr uint32_t A_D2              = ((A_JPACKOFF + OUT_CHUNK * 4u + 255u) & ~511u) + 256u; // 20,480 B (BG1)
    static constexpr uint32_t A_TMP             = ((A_D2 + 4u * A_REM_CHUNK_X * 4u) + 511u) & ~511u;     // 20,480 B (BG0)
    static constexpr uint32_t A_END             = A_TMP + 4u * A_REM_CHUNK_X * 4u;
    // Extract & Emit aliases (disjoint from A_RESJ16/A_MASK/A_XSOA; A_SCRATCHJ16 used during vreducev2, A_FSCR.. during emit):
    static constexpr uint32_t A_SCRATCHJ16      = A_D2;                                             // 29,184 B (4*3648 i16)
    static constexpr uint32_t A_FSCR            = A_D2;                                             // 16,384 B (64*64 f32)
    static constexpr uint32_t A_FTMP            = A_FSCR + 64u * 64u * 4u;                          //  4,096 B
    static constexpr uint32_t A_J32             = A_FTMP + OUT_CHUNK * 4u;                          //  4,096 B
    static constexpr uint32_t A_IBASE32         = A_J32 + OUT_CHUNK * 4u;                           //  4,096 B
    static constexpr uint32_t A_I32             = A_IBASE32 + OUT_CHUNK * 4u;                       //  4,096 B
    static constexpr uint32_t A_NEGMASK         = A_I32 + OUT_CHUNK * 4u;                           //  4,096 B
    static constexpr uint32_t A_EMIT_END        = A_NEGMASK + OUT_CHUNK * 4u;

    // Overlay B: Path 1B (segXLen > 1024, K <= 64, L1D-Cached Cell-Shared 16-Bin Engine!)
    static constexpr uint32_t B_MAX_QGRP    = 192u;  // 192 * 32 * 4 = 24 KB -> fits all 167 queries on TC13 in 1 pass!
    static constexpr uint32_t B_MAX_QB      = 32u;   // 32-query cell bursts -> 1 V_S/S_V per octant!
    static constexpr uint32_t B_CELL_MSTRIDE = 128u; // 1024 bits per query (16 u64 words)
    static constexpr uint32_t B_HITJ        = OFF_OVERLAY;                       // 24,576 B (6,144 i32)
    static constexpr uint32_t B_QY0         = B_HITJ + 24576u;                   //    768 B (192 f32)
    static constexpr uint32_t B_QY1         = B_QY0 + 768u;                      //    768 B
    static constexpr uint32_t B_QY2         = B_QY1 + 768u;                      //    768 B
    static constexpr uint32_t B_YRAW        = B_QY2 + 768u;                      //  2,304 B (192 * 3 f32)
    static constexpr uint32_t B_YHALF       = B_YRAW + 2304u;                    //  1,152 B (192 * 3 f16)
    static constexpr uint32_t B_TILEIDX     = B_YHALF + 1152u;                   //  4,096 B
    static constexpr uint32_t B_VALIDM      = B_TILEIDX + TILE_X * 4u;           //    128 B
    static constexpr uint32_t B_CANDM       = B_VALIDM + 128u;                   //    128 B
    static constexpr uint32_t B_TMPM        = B_CANDM + 128u;                    //    128 B
    static constexpr uint32_t B_TMPM2       = B_TMPM + 128u;                     //    128 B
    static constexpr uint32_t B_LTBM        = B_TMPM2 + 128u;                    //  6,144 B
    static constexpr uint32_t B_GEBM        = B_LTBM + 3u * 16u * 128u;          //  6,144 B
    static constexpr uint32_t B_CANDX       = B_GEBM + 3u * 16u * 128u;          //  4,096 B
    static constexpr uint32_t B_CANDY       = B_CANDX + TILE_X * 4u;             //  4,096 B
    static constexpr uint32_t B_CANDZ       = B_CANDY + TILE_X * 4u;             //  4,096 B
    static constexpr uint32_t B_CANDJ       = B_CANDZ + TILE_X * 4u;             //  4,096 B
    static constexpr uint32_t B_D2          = B_CANDJ + TILE_X * 4u;             // 16,384 B
    static constexpr uint32_t B_TMP         = B_D2 + 4u * TILE_X * 4u;           // 16,384 B
    static constexpr uint32_t B_CELLMASK    = B_TMP + 4u * TILE_X * 4u;          //  4,096 B (32 * 128 B)
    static constexpr uint32_t B_END         = B_CELLMASK + B_MAX_QB * B_CELL_MSTRIDE;
    // Emit buffers (live ONLY after X-tile loop finishes -> safely alias B_D2..B_D2+16384!)
    static constexpr uint32_t B_JPACK       = B_D2;
    static constexpr uint32_t B_IBASE32     = B_JPACK + OUT_CHUNK * 4u;
    static constexpr uint32_t B_I32         = B_IBASE32 + OUT_CHUNK * 4u;
    static constexpr uint32_t B_NEGMASK     = B_I32 + OUT_CHUNK * 4u;
    static_assert(B_NEGMASK + OUT_CHUNK * 4u <= B_END, "Overlay B emit aliases overflow");

    // Overlay C: Large K > 64 single-query streaming path
    static constexpr uint32_t C_D2          = OFF_OVERLAY;
    static constexpr uint32_t C_TMP         = C_D2 + SOA_STRIDE * 4u;
    static constexpr uint32_t C_MASK        = C_TMP + SOA_STRIDE * 4u;
    static constexpr uint32_t C_YRAW        = C_MASK + 160u;
    static constexpr uint32_t C_YHALF       = C_YRAW + 64u;
    static constexpr uint32_t C_END         = C_YHALF + 64u;

    static constexpr uint32_t POOL_BYTES    = 196096u;

    static_assert(A_END <= POOL_BYTES, "Overlay A eval exceeds POOL_BYTES");
    static_assert(A_SCRATCHJ16 + 4u * A_SCR16_STRIDE * 2u <= POOL_BYTES, "Overlay A scratch exceeds POOL_BYTES");
    static_assert(A_EMIT_END <= POOL_BYTES, "Overlay A emit exceeds POOL_BYTES");
    static_assert(B_END <= POOL_BYTES, "Overlay B exceeds POOL_BYTES");
    static_assert(C_END <= POOL_BYTES, "Overlay C exceeds POOL_BYTES");
    static_assert(POOL_BYTES <= 196096u, "MODE=1 POOL_BYTES exceeds 192KB UB limit");
    static_assert((OFF_OVERLAY & 31u) == 0u && (B_LTBM & 31u) == 0u && (B_GEBM & 31u) == 0u, "UB alignment check");

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
                                const RadiusTilingData &td) {
        N_ = td.N;
        M_ = td.M;
        numBatches_ = td.numBatches;
        K_ = td.maxNeighbors;
        r_ = td.r;
        r2_ = td.r2;
        ignoreSame_ = (td.flags & 1u) != 0u;
        rZero_ = (td.flags & 2u) != 0u;
        ownLines_ = (td.flags & 4u) != 0u;
        D_ = (DIM_D != 0u) ? DIM_D : ((td.flags >> 8) & 0xFFu);
        E_ = td.totalOutElems;
        blkIdx_ = GetBlockIdx();
        blkNum_ = GetBlockNum();

        if (K_ == 0u || M_ == 0u) return;

        outGm_.SetGlobalBuffer((__gm__ int64_t *)out, static_cast<uint64_t>(E_) * 2u);
        outGmBase_ = reinterpret_cast<__gm__ int64_t *>(out);
        if (rZero_ || N_ == 0u || numBatches_ == 0u) {
            pipe_.InitBuffer(out0Buf_, 4096u * sizeof(int64_t));
            return;
        }

        xGm_.SetGlobalBuffer((__gm__ DT_X *)x, static_cast<uint64_t>(N_) * D_);
        yGm_.SetGlobalBuffer((__gm__ DT_X *)y, static_cast<uint64_t>(M_) * D_);
        ptrXGm_.SetGlobalBuffer((__gm__ int64_t *)ptr_x, numBatches_ + 1u);
        ptrYGm_.SetGlobalBuffer((__gm__ int64_t *)ptr_y, numBatches_ + 1u);
        xGmBase_ = reinterpret_cast<__gm__ DT_X *>(x);
        yGmBase_ = reinterpret_cast<__gm__ DT_X *>(y);
        ptrXGmBase_ = reinterpret_cast<__gm__ int64_t *>(ptr_x);
        ptrYGmBase_ = reinterpret_cast<__gm__ int64_t *>(ptr_y);

        ptrCached_ = (numBatches_ > 1u && (numBatches_ + 1u <= PTR_CACHE_MAX));

        if constexpr (DIM_D == 2u || DIM_D == 3u) {
            pipe_.InitBuffer(poolBuf_, POOL_BYTES);
            poolBase_ = reinterpret_cast<__ubuf__ uint8_t *>(poolBuf_.Get<uint8_t>().GetPhyAddr());
        } else {
            pipe_.InitBuffer(out0Buf_, OUT_CHUNK * sizeof(int64_t));
            pipe_.InitBuffer(out1Buf_, OUT_CHUNK * sizeof(int64_t));
            if (ptrCached_) {
                uint32_t ptrBytes = ((numBatches_ + 1u) * sizeof(int64_t) + 31u) & ~31u;
                pipe_.InitBuffer(ptrXBuf_, ptrBytes);
                pipe_.InitBuffer(ptrYBuf_, ptrBytes);
            }
            genTileX_ = (12288u / D_) & ~63u;
            if (genTileX_ < 64u) genTileX_ = 64u;
            if (genTileX_ > GEN_TILE_X) genTileX_ = GEN_TILE_X;
            uint32_t xElems = (genTileX_ * D_ + 63u) & ~63u;
            uint32_t yElems = (D_ + 63u) & ~63u;
            pipe_.InitBuffer(xRawBuf_, xElems * sizeof(float));
            pipe_.InitBuffer(yRawBuf_, yElems * sizeof(float));
            if constexpr (sizeof(DT_X) == 2) {
                pipe_.InitBuffer(xHalfBuf_, xElems * sizeof(half));
                pipe_.InitBuffer(yHalfBuf_, yElems * sizeof(half));
            }
        }
    }

    __attribute__((noinline)) __aicore__ void Process() {
        if (K_ == 0u || M_ == 0u) return;
        if (rZero_ || N_ == 0u || numBatches_ == 0u) {
            FillAllMinusOne();
            return;
        }

        if constexpr (DIM_D == 2u || DIM_D == 3u) {
            if (ptrCached_) {
                uint32_t pBytes = (numBatches_ + 1u) * 8u;
                copy_gm_to_ubuf_align_b32(Ptr<int32_t>(OFF_PTRX),
                                          reinterpret_cast<__gm__ int32_t *>(ptrXGmBase_),
                                          0, 1, pBytes, 0, 0, 0, 0);
                copy_gm_to_ubuf_align_b32(Ptr<int32_t>(OFF_PTRY),
                                          reinterpret_cast<__gm__ int32_t *>(ptrYGmBase_),
                                          0, 1, pBytes, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
        } else {
            if (ptrCached_) {
                LocalTensor<int64_t> px = ptrXBuf_.Get<int64_t>();
                LocalTensor<int64_t> py = ptrYBuf_.Get<int64_t>();
                DataCopyExtParams cp{1, static_cast<uint32_t>((numBatches_ + 1u) * sizeof(int64_t)), 0, 0, 0};
                DataCopyPadExtParams<int64_t> pp{false, 0, 0, 0};
                DataCopyPad(px, ptrXGm_, cp, pp);
                DataCopyPad(py, ptrYGm_, cp, pp);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
        }

        // Align yStart/yEnd to 4 queries when K_%4 != 0 to guarantee 32B race-free GM writes.
        // For multi-batch (B>1, K%4==0, !ownLines_), weight queries by per-batch X length to eliminate 2x batch imbalance!
        uint32_t yStart = 0u, yEnd = 0u;
        if ((K_ & 3u) == 0u) {
            bool weightedOk = false;
            if (ptrCached_ && numBatches_ > 1u && !ownLines_ && blkNum_ > 1u && M_ >= blkNum_) {
                uint64_t totalW = 0ULL;
                uint32_t prevY = 0u;
                bool mono = true;
                for (uint32_t b = 0u; b < numBatches_; ++b) {
                    uint32_t py0 = GetPtrY(b), py1 = GetPtrY(b + 1u);
                    if (py0 != prevY || py1 < py0) { mono = false; break; }
                    uint32_t ny = py1 - py0;
                    uint32_t px0 = GetPtrX(b), px1 = GetPtrX(b + 1u);
                    uint32_t nx = (px1 > px0) ? (px1 - px0) : 0u;
                    uint32_t w = (nx == 0u) ? 32u : ((K_ <= 8u && nx > 512u) ? (256u + 512u + ((nx - 512u) * 3u) / 4u) : (192u + nx));
                    totalW += static_cast<uint64_t>(ny) * static_cast<uint64_t>(w);
                    prevY = py1;
                }
                if (mono && prevY == M_ && totalW > 0ULL) {
                    uint32_t cuts[2] = {0u, M_};
                    for (uint32_t side = 0u; side < 2u; ++side) {
                        uint32_t cid = blkIdx_ + side;
                        if (cid == 0u) { cuts[side] = 0u; continue; }
                        if (cid >= blkNum_) { cuts[side] = M_; continue; }
                        uint64_t tgt = (totalW * static_cast<uint64_t>(cid)) / static_cast<uint64_t>(blkNum_);
                        uint64_t acc = 0ULL;
                        uint32_t res = M_;
                        for (uint32_t b = 0u; b < numBatches_; ++b) {
                            uint32_t py0 = GetPtrY(b), py1 = GetPtrY(b + 1u);
                            uint32_t ny = py1 - py0;
                            if (ny == 0u) continue;
                            uint32_t px0 = GetPtrX(b), px1 = GetPtrX(b + 1u);
                            uint32_t nx = (px1 > px0) ? (px1 - px0) : 0u;
                            uint32_t w = (nx == 0u) ? 32u : ((K_ <= 8u && nx > 512u) ? (256u + 512u + ((nx - 512u) * 3u) / 4u) : (192u + nx));
                            uint64_t bw = static_cast<uint64_t>(ny) * static_cast<uint64_t>(w);
                            if (acc + bw > tgt) {
                                uint32_t off = static_cast<uint32_t>((tgt - acc) / static_cast<uint64_t>(w));
                                res = py0 + ((off < ny) ? off : ny);
                                break;
                            }
                            acc += bw;
                        }
                        cuts[side] = res;
                    }
                    yStart = cuts[0];
                    yEnd = cuts[1];
                    weightedOk = true;
                }
            }
            if (!weightedOk) {
                uint32_t base = M_ / blkNum_, rem = M_ % blkNum_;
                yStart = blkIdx_ * base + (blkIdx_ < rem ? blkIdx_ : rem);
                yEnd = yStart + base + (blkIdx_ < rem ? 1u : 0u);
            }
        } else {
            uint32_t totalG = (M_ + 3u) >> 2;
            uint32_t baseG = totalG / blkNum_, remG = totalG % blkNum_;
            uint32_t g0 = blkIdx_ * baseG + (blkIdx_ < remG ? blkIdx_ : remG);
            uint32_t gCnt = baseG + (blkIdx_ < remG ? 1u : 0u);
            yStart = g0 << 2;
            yEnd = (g0 + gCnt) << 2;
            if (yStart >= M_) return;
            if (yEnd > M_) yEnd = M_;
        }
        if (yStart >= yEnd) return;

        if constexpr (DIM_D == 2u || DIM_D == 3u) {
            SetMaskNorm();
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(Ptr<int32_t>(OFF_ICARRY), static_cast<int32_t>(0), 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            if constexpr (DIM_D == 3u) {
                InitPat3Masks(Ptr<uint32_t>(OFF_PAT0), Ptr<uint32_t>(OFF_PAT1), Ptr<uint32_t>(OFF_PAT2), PAT3_WORDS);
            }
            InitLinearRampI32Raw(Ptr<int32_t>(OFF_BASERAMP), 0, 1, TILE_X);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            if (ownLines_) {
                ProcessPairedLines(yStart, yEnd);
            } else {
                ProcessSpecialized(yStart, yEnd);
            }
        } else {
            ProcessGenericD(yStart, yEnd);
        }
    }

private:
    template <typename T>
    __aicore__ inline __ubuf__ T *Ptr(uint32_t byteOff) {
        return reinterpret_cast<__ubuf__ T *>(poolBase_ + byteOff);
    }

    struct OwnedSpan {
        uint32_t begin;
        uint32_t end;
        uint32_t carry;
    };

    __aicore__ inline uint32_t JCut(uint32_t iSlot) {
        const uint32_t total = 2u * E_;
        if (iSlot == E_) return total;
        const uint32_t bias = (iSlot == 0u) ? 3u : 2u;
        const uint32_t cut = (E_ + iSlot + bias) & ~3u;
        return (cut < total) ? cut : total;
    }

    __attribute__((noinline, cold, minsize)) __aicore__ void ProcessPairedLines(uint32_t yStart, uint32_t yEnd) {
        iSpan_ = {yStart * K_, yEnd * K_, OFF_ICARRY};
        jSpan_ = {JCut(iSpan_.begin), JCut(iSpan_.end), OFF_JCARRY};
        const uint32_t jLo = jSpan_.begin - E_;
        const uint32_t jHi = jSpan_.end - E_;
        const uint32_t lo = (iSpan_.begin < jLo) ? iSpan_.begin : jLo;
        const uint32_t hi = (iSpan_.end > jHi) ? iSpan_.end : jHi;
        uint32_t qStart = lo / K_;
        uint32_t qEnd = (hi + K_ - 1u) / K_;
        if (qEnd > M_) qEnd = M_;
        ProcessSpecialized(qStart, qEnd);

        if (yEnd == M_ && (E_ & 3u) != 0u) {
            iSpan_.end = iSpan_.begin;
            jSpan_ = {E_, JCut(0u), OFF_ICARRY};
            uint32_t prefix = jSpan_.end - E_;
            uint32_t qNeed = (prefix + K_ - 1u) / K_;
            if (qNeed > M_) qNeed = M_;
            ProcessSpecialized(0u, qNeed);
        }
    }

    __attribute__((noinline, cold, minsize)) __aicore__ void FillAllMinusOne() {
        uint64_t total = static_cast<uint64_t>(E_) * 2u;
        uint64_t chunk = 4096u;
        uint64_t totalChunks = (total + chunk - 1u) / chunk;
        uint64_t cStart = (totalChunks * blkIdx_) / blkNum_;
        uint64_t cEnd = (totalChunks * (blkIdx_ + 1u)) / blkNum_;
        if (cStart >= cEnd) return;
        LocalTensor<int64_t> buf = out0Buf_.Get<int64_t>();
        SetMaskCount();
        set_vector_mask(0, 8192u);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(buf.GetPhyAddr()), static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint64_t c = cStart; c < cEnd; ++c) {
            uint64_t off = c * chunk;
            uint64_t rem = total - off;
            uint32_t cur = (rem > chunk) ? static_cast<uint32_t>(chunk) : static_cast<uint32_t>(rem);
            DataCopyExtParams cp{1, static_cast<uint32_t>(cur * sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(outGm_[off], buf, cp);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __attribute__((noinline, cold)) __aicore__ int64_t ReadUncachedBoundary(
        const GlobalTensor<int64_t> &gm, uint32_t idx) {
        return gm.GetValue(idx);
    }

    __aicore__ inline int64_t ReadBoundary(uint32_t ubOff, TBuf<TPosition::VECCALC> &genBuf,
                                           const GlobalTensor<int64_t> &gm, uint32_t idx) {
        if (!ptrCached_) return ReadUncachedBoundary(gm, idx);
        if constexpr (DIM_D == 2u || DIM_D == 3u) {
            (void)genBuf;
            return Ptr<int64_t>(ubOff)[idx];
        } else {
            (void)ubOff;
            return genBuf.Get<int64_t>().GetValue(idx);
        }
    }

    __aicore__ inline uint32_t GetPtrX(uint32_t idx) {
        if (idx == 0u) return 0u;
        if (idx >= numBatches_) return N_;
        int64_t v = ReadBoundary(OFF_PTRX, ptrXBuf_, ptrXGm_, idx);
        if (v < 0) return 0u;
        if (v > static_cast<int64_t>(N_)) return N_;
        return static_cast<uint32_t>(v);
    }

    __aicore__ inline uint32_t GetPtrY(uint32_t idx) {
        if (idx == 0u) return 0u;
        if (idx >= numBatches_) return M_;
        int64_t v = ReadBoundary(OFF_PTRY, ptrYBuf_, ptrYGm_, idx);
        if (v < 0) return 0u;
        if (v > static_cast<int64_t>(M_)) return M_;
        return static_cast<uint32_t>(v);
    }

    __aicore__ inline uint32_t FindFirstBatch(uint32_t yStart) {
        uint32_t lo = 0u, hi = numBatches_;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (GetPtrY(mid + 1u) <= yStart) lo = mid + 1u;
            else hi = mid;
        }
        return lo;
    }

    __aicore__ inline void EmitOutPair(uint32_t gmSlot, uint32_t outElems,
                                       __ubuf__ int64_t *out0Ptr, __ubuf__ int64_t *out1Ptr) {
        if (!ownLines_) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            StoreOutPairRaw(outGmBase_, E_, static_cast<uint64_t>(gmSlot), outElems, out0Ptr, out1Ptr);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        } else {
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WriteOwnedChunkCold(outGmBase_, 2u * E_, iSpan_.begin, iSpan_.end, Ptr<int64_t>(iSpan_.carry),
                                gmSlot, outElems, out0Ptr, Ptr<int64_t>(OFF_STAGE), false);
            WriteOwnedChunkCold(outGmBase_, 2u * E_, jSpan_.begin, jSpan_.end, Ptr<int64_t>(jSpan_.carry),
                                E_ + gmSlot, outElems, out1Ptr, Ptr<int64_t>(OFF_STAGE), false);
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
    }

    __attribute__((noinline, cold, minsize)) __aicore__ void FillRangeMinusOne(uint32_t qStart, uint32_t qEnd) {
        if (qStart >= qEnd) return;
        uint64_t slotStart = static_cast<uint64_t>(qStart) * K_;
        uint64_t totalSlots = static_cast<uint64_t>(qEnd - qStart) * K_;
        if constexpr (DIM_D == 2u || DIM_D == 3u) {
            if (ownLines_) {
                uint32_t flat = static_cast<uint32_t>(slotStart);
                uint32_t cnt = static_cast<uint32_t>(totalSlots);
                WriteOwnedChunkCold(outGmBase_, 2u * E_, iSpan_.begin, iSpan_.end, Ptr<int64_t>(iSpan_.carry),
                                    flat, cnt, Ptr<int64_t>(OFF_OUT0), Ptr<int64_t>(OFF_STAGE), true);
                WriteOwnedChunkCold(outGmBase_, 2u * E_, jSpan_.begin, jSpan_.end, Ptr<int64_t>(jSpan_.carry),
                                    E_ + flat, cnt, Ptr<int64_t>(OFF_OUT0), Ptr<int64_t>(OFF_STAGE), true);
                return;
            }
            __ubuf__ int64_t *buf = Ptr<int64_t>(OFF_OUT0);
            uint32_t fillLen = (totalSlots > OUT_CHUNK) ? OUT_CHUNK : static_cast<uint32_t>(totalSlots);
            SetMaskCount();
            set_vector_mask(0, fillLen * 2u);
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(buf), static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            uint64_t off = 0u;
            while (off < totalSlots) {
                uint32_t cur = (totalSlots - off > OUT_CHUNK) ? OUT_CHUNK : static_cast<uint32_t>(totalSlots - off);
                StoreOutPairRaw(outGmBase_, E_, slotStart + off, cur, buf, buf);
                off += cur;
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        } else {
            LocalTensor<int64_t> buf = out0Buf_.Get<int64_t>();
            uint32_t fillLen = (totalSlots > OUT_CHUNK) ? OUT_CHUNK : static_cast<uint32_t>(totalSlots);
            SetMaskCount();
            set_vector_mask(0, fillLen * 2u);
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(buf.GetPhyAddr()), static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            uint64_t off = 0u;
            while (off < totalSlots) {
                uint32_t cur = (totalSlots - off > OUT_CHUNK) ? OUT_CHUNK : static_cast<uint32_t>(totalSlots - off);
                StoreOutPairFast(outGmBase_, outGm_, E_, slotStart + off, cur,
                                 reinterpret_cast<__ubuf__ int64_t *>(buf.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ int64_t *>(buf.GetPhyAddr()), buf, buf);
                off += cur;
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void DeinterleaveSafe(__ubuf__ float *dst0, __ubuf__ float *dst1, __ubuf__ float *dst2,
                                            __ubuf__ float *raw, uint32_t len) {
        if constexpr (DIM_D == 2u) {
            SetMaskCount();
            set_vector_mask(0, len * 2u);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst0),
                      reinterpret_cast<__ubuf__ uint32_t *>(raw),
                      reinterpret_cast<__ubuf__ uint32_t *>(raw), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst1),
                      reinterpret_cast<__ubuf__ uint32_t *>(raw),
                      reinterpret_cast<__ubuf__ uint32_t *>(raw), 1, 1, 2, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        } else {
            SetMaskCount();
            set_vector_mask(0, len * 3u);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst0),
                      reinterpret_cast<__ubuf__ uint32_t *>(raw),
                      Ptr<uint32_t>(OFF_PAT0), 1, 1, 0, 8, 8);
            PipeBarrier<PIPE_V>();
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst1),
                      reinterpret_cast<__ubuf__ uint32_t *>(raw),
                      Ptr<uint32_t>(OFF_PAT1), 1, 1, 0, 8, 8);
            PipeBarrier<PIPE_V>();
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst2),
                      reinterpret_cast<__ubuf__ uint32_t *>(raw),
                      Ptr<uint32_t>(OFF_PAT2), 1, 1, 0, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
    }

    // Inline raw MTE2 + cast + deinterleave X[xOff..xOff+len) into OFF_XSOA (x0, x1, [x2]).
    // tailMode: 0 = zero [len..alignedLen), 1 = NaN x0 + zero x1/x2 on [len..alignedLen), 2 = NaN ALL axes on [len..1024)
    __aicore__ inline void LoadXTileRawToSoa(uint32_t xOff, uint32_t len, uint32_t tailMode) {
        __ubuf__ float *xRaw = Ptr<float>(OFF_XRAW);
        __ubuf__ float *x0 = Ptr<float>(OFF_XSOA);
        __ubuf__ float *x1 = x0 + SOA_STRIDE;
        __ubuf__ float *x2 = (DIM_D == 3u) ? (x1 + SOA_STRIDE) : x1;
        uint32_t tot = len * DIM_D;

        if constexpr (sizeof(DT_X) == 4) {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t *>(xRaw),
                                      reinterpret_cast<__gm__ int32_t *>(xGmBase_ + static_cast<uint64_t>(xOff) * DIM_D),
                                      0, 1, tot * 4u, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            __ubuf__ half *xHalf = Ptr<half>(OFF_XHALF);
            copy_gm_to_ubuf_align_b16(xHalf,
                                      xGmBase_ + static_cast<uint64_t>(xOff) * DIM_D,
                                      0, 1, tot * 2u, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            SetMaskCount();
            set_vector_mask(0, tot);
            vconv_f162f32(xRaw, xHalf, 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }

        DeinterleaveSafe(x0, x1, x2, xRaw, len);

        const uint32_t used = len & 63u;
        const uint32_t alignedLen = (len + 63u) & ~63u;
        if (used != 0u) {
            const uint32_t tail = len - used;
            float v0 = (tailMode == 0u) ? 0.0f : NanFloat();
            float vOther = (tailMode == 2u) ? NanFloat() : 0.0f;
            SetMaskNorm();
            set_vector_mask(0ULL, ~0ULL << used);
            vector_dup(x0 + tail, v0, 1, 1, 1, 8, 0);
            vector_dup(x1 + tail, vOther, 1, 1, 1, 8, 0);
            if constexpr (DIM_D == 3u) vector_dup(x2 + tail, vOther, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
        if (tailMode == 2u && alignedLen < TILE_X) {
            uint8_t remRep = static_cast<uint8_t>((TILE_X - alignedLen) >> 6);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            vector_dup(x0 + alignedLen, NanFloat(), remRep, 1, 1, 8, 0);
            vector_dup(x1 + alignedLen, NanFloat(), remRep, 1, 1, 8, 0);
            if constexpr (DIM_D == 3u) vector_dup(x2 + alignedLen, NanFloat(), remRep, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void LoadYRawToPtr(uint32_t q0, uint32_t qCnt, __ubuf__ float *yRawPtr, __ubuf__ half *yHalfPtr) {
        uint32_t tot = qCnt * DIM_D;
        if constexpr (sizeof(DT_X) == 4) {
            (void)yHalfPtr;
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t *>(yRawPtr),
                                      reinterpret_cast<__gm__ int32_t *>(yGmBase_ + static_cast<uint64_t>(q0) * DIM_D),
                                      0, 1, tot * 4u, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        } else {
            copy_gm_to_ubuf_align_b16(yHalfPtr,
                                      yGmBase_ + static_cast<uint64_t>(q0) * DIM_D,
                                      0, 1, tot * 2u, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            SetMaskCount();
            set_vector_mask(0, tot);
            vconv_f162f32(yRawPtr, yHalfPtr, 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }
    }

    // Load X[xOff .. xOff + chunkLen) into A_XSOA + dstOff (dstOff in {0, 512}, dstOff + chunkLen <= A_CHUNK_X).
    __aicore__ inline void LoadXChunkTo1AOffset(uint32_t xOff, uint32_t chunkLen, uint32_t dstOff) {
        __ubuf__ float *xRaw = Ptr<float>(OFF_XRAW);
        __ubuf__ float *x0 = Ptr<float>(A_XSOA) + dstOff;
        __ubuf__ float *x1 = Ptr<float>(A_XSOA) + A_CHUNK_X + dstOff;
        __ubuf__ float *x2 = (DIM_D == 3u) ? (Ptr<float>(A_XSOA) + 2u * A_CHUNK_X + dstOff) : x1;
        for (uint32_t sub = 0u; sub < chunkLen; sub += TILE_X) {
            uint32_t subLen = (chunkLen - sub > TILE_X) ? TILE_X : (chunkLen - sub);
            uint32_t tot = subLen * DIM_D;
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if constexpr (sizeof(DT_X) == 4) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t *>(xRaw),
                                          reinterpret_cast<__gm__ int32_t *>(xGmBase_ + static_cast<uint64_t>(xOff + sub) * DIM_D),
                                          0, 1, tot * 4u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                __ubuf__ half *xHalf = Ptr<half>(OFF_XHALF);
                copy_gm_to_ubuf_align_b16(xHalf,
                                          xGmBase_ + static_cast<uint64_t>(xOff + sub) * DIM_D,
                                          0, 1, tot * 2u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                SetMaskCount();
                set_vector_mask(0, tot);
                vconv_f162f32(xRaw, xHalf, 1, 1, 1, 8, 4);
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
            }
            DeinterleaveSafe(x0 + sub, x1 + sub, x2 + sub, xRaw, subLen);
        }
        const uint32_t used = chunkLen & 63u;
        if (used != 0u) {
            const uint32_t tail = chunkLen - used;
            float nanVal = NanFloat();
            SetMaskNorm();
            set_vector_mask(0ULL, ~0ULL << used);
            vector_dup(x0 + tail, nanVal, 1, 1, 1, 8, 0);
            vector_dup(x1 + tail, 0.0f, 1, 1, 1, 8, 0);
            if constexpr (DIM_D == 3u) vector_dup(x2 + tail, 0.0f, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void EvalChunkPath1A(
        __ubuf__ float *cx0, __ubuf__ float *cx1, __ubuf__ float *cx2,
        __ubuf__ float *ey0, __ubuf__ float *ey1, __ubuf__ float *ey2,
        __ubuf__ float *brcY0, __ubuf__ float *brcY1, __ubuf__ float *brcY2,
        __ubuf__ float *d2Ptr, __ubuf__ float *tmpPtr, __ubuf__ uint8_t *maskPtr,
        uint32_t cLen, uint32_t maskOff, uint32_t nEval, bool directQ, const uint8_t *qMap) {
        const uint32_t cAligned = (cLen + 63u) & ~63u;
        const uint8_t rep = static_cast<uint8_t>(cAligned >> 6);
        const uint8_t dstRepStr = static_cast<uint8_t>(rep << 3);
        const uint32_t maxB = (rep <= 10u) ? 8u : 4u;
        SetMaskNorm();
        set_vector_mask(-1, -1);
        #pragma nounroll
        for (uint32_t p = 0u; p < nEval; p += maxB) {
            const uint32_t burst = (nEval - p > maxB) ? maxB : (nEval - p);
            const uint8_t b8 = static_cast<uint8_t>(burst);
            const uint8_t totRep = static_cast<uint8_t>(burst * static_cast<uint32_t>(rep));
            uint32_t brcOff = 0u;
            if ((p & 7u) == 0u) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY0),
                      reinterpret_cast<__ubuf__ uint32_t *>(ey0 + p), 1, 8, 1);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY1),
                      reinterpret_cast<__ubuf__ uint32_t *>(ey1 + p), 1, 8, 1);
                if constexpr (DIM_D == 3u) {
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY2),
                          reinterpret_cast<__ubuf__ uint32_t *>(ey2 + p), 1, 8, 1);
                }
                PipeBarrier<PIPE_V>();
            } else {
                brcOff = 32u;
            }
            for (uint32_t r = 0u; r < static_cast<uint32_t>(rep); ++r) {
                vadd(d2Ptr  + r * 64u, cx0 + r * 64u, brcY0 + brcOff, b8, 1, 1, 0, dstRepStr, 0, 1);
                vadd(tmpPtr + r * 64u, cx1 + r * 64u, brcY1 + brcOff, b8, 1, 1, 0, dstRepStr, 0, 1);
            }
            PipeBarrier<PIPE_V>();
            vmul(d2Ptr, d2Ptr, d2Ptr, totRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(d2Ptr, tmpPtr, tmpPtr, totRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            if constexpr (DIM_D == 3u) {
                for (uint32_t r = 0u; r < static_cast<uint32_t>(rep); ++r) {
                    vadd(tmpPtr + r * 64u, cx2 + r * 64u, brcY2 + brcOff, b8, 1, 1, 0, dstRepStr, 0, 1);
                }
                PipeBarrier<PIPE_V>();
                vmla(d2Ptr, tmpPtr, tmpPtr, totRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t b = 0u; b < burst; ++b) {
                uint32_t qIdx = directQ ? (p + b) : static_cast<uint32_t>(qMap[p + b]);
                vcmpvs_le(maskPtr + qIdx * A_MASK_STRIDE + maskOff,
                          d2Ptr + b * cAligned, r2_, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    // Path 1A: 1 <= segXLen <= 3584, K <= 64 — Prefix-512 UB-Resident First-K Early-Exit + Pure-Vector vbrcb+vadd!
    __attribute__((noinline, hot, aligned(64))) __aicore__ void ProcessPath1A(
        uint32_t curQ, uint32_t segEnd, uint32_t px0, uint32_t px1) {
        const uint32_t segXLen = px1 - px0;
        const uint32_t alignedTotal = (segXLen + 63u) & ~63u;
        const uint32_t sentinelTotal = alignedTotal + K_;
        const bool hasSuffix = (segXLen > A_PREFIX_X);
        const bool usePrefixExit = hasSuffix && (K_ <= 8u);
        const bool suffixFitsUb = (segXLen <= A_CHUNK_X);
        const bool kMult8 = ((K_ & 7u) == 0u);
        const uint64_t packMaskLo = (K_ >= 64u) ? ~0ULL : ((1ULL << K_) - 1ULL);
        uint32_t emitCap = OUT_CHUNK / K_;
        if (emitCap > A_MAX_QGRP) emitCap = A_MAX_QGRP;

        __ubuf__ float *x0           = Ptr<float>(A_XSOA);
        __ubuf__ float *x1           = x0 + A_CHUNK_X;
        __ubuf__ float *x2           = (DIM_D == 3u) ? (x1 + A_CHUNK_X) : x1;
        __ubuf__ float *qy0          = Ptr<float>(A_QY0);
        __ubuf__ float *qy1          = Ptr<float>(A_QY1);
        __ubuf__ float *qy2          = (DIM_D == 3u) ? Ptr<float>(A_QY2) : qy1;
        __ubuf__ float *yRawPtr      = Ptr<float>(A_YRAW);
        __ubuf__ float *uQy0         = yRawPtr;
        __ubuf__ float *uQy1         = yRawPtr + 64u;
        __ubuf__ float *uQy2         = (DIM_D == 3u) ? (yRawPtr + 128u) : uQy1;
        __ubuf__ half *yHalfPtr      = Ptr<half>(A_YHALF);
        __ubuf__ float *brcY0        = Ptr<float>(A_BRCY0);
        __ubuf__ float *brcY1        = Ptr<float>(A_BRCY1);
        __ubuf__ float *brcY2        = Ptr<float>(A_BRCY2);
        __ubuf__ int16_t *idxRamp16  = Ptr<int16_t>(A_IDXRAMP16);
        __ubuf__ int16_t *idxRamp512 = Ptr<int16_t>(A_IDXRAMP512);
        __ubuf__ uint8_t *maskPtr    = Ptr<uint8_t>(A_MASK);
        __ubuf__ uint64_t *mask64    = reinterpret_cast<__ubuf__ uint64_t *>(maskPtr);
        __ubuf__ int16_t *resJ16     = Ptr<int16_t>(A_RESJ16);
        __ubuf__ uint32_t *jPackOff  = Ptr<uint32_t>(A_JPACKOFF);
        __ubuf__ float *d2Ptr        = Ptr<float>(A_D2);
        __ubuf__ float *tmpPtr       = Ptr<float>(A_TMP);
        __ubuf__ int16_t *scratchJ16 = Ptr<int16_t>(A_SCRATCHJ16);
        __ubuf__ float *fScr         = Ptr<float>(A_FSCR);
        __ubuf__ float *fTmp         = Ptr<float>(A_FTMP);
        __ubuf__ int32_t *J32        = Ptr<int32_t>(A_J32);
        __ubuf__ int32_t *Ibase32    = Ptr<int32_t>(A_IBASE32);
        __ubuf__ int32_t *I32        = Ptr<int32_t>(A_I32);
        __ubuf__ int32_t *negMask    = Ptr<int32_t>(A_NEGMASK);
        __ubuf__ int64_t *out0Ptr    = Ptr<int64_t>(OFF_OUT0);
        __ubuf__ int64_t *out1Ptr    = Ptr<int64_t>(OFF_OUT1);

        // Build 16-bit relative index ramp [0 .. alignedTotal - 1] + K_ copies of -1
        SetMaskNorm();
        set_vector_mask(-1, -1);
        const uint8_t r0 = static_cast<uint8_t>(((alignedTotal < 1024u) ? alignedTotal : 1024u) >> 6);
        vconv_s322s16(idxRamp16, Ptr<int32_t>(OFF_BASERAMP), r0, 1, 1, 4, 8);
        SetMaskCount();
        if (alignedTotal > 1024u) {
            PipeBarrier<PIPE_V>();
            uint32_t n1 = (alignedTotal > 2048u) ? 1024u : (alignedTotal - 1024u);
            set_vector_mask(0, n1);
            vadds(idxRamp16 + 1024u, idxRamp16, static_cast<int16_t>(1024), 1, 1, 1, 8, 8);
            if (alignedTotal > 2048u) {
                PipeBarrier<PIPE_V>();
                set_vector_mask(0, alignedTotal - 2048u);
                vadds(idxRamp16 + 2048u, idxRamp16, static_cast<int16_t>(2048), 1, 1, 1, 8, 8);
            }
        }
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, K_);
        vector_dup(idxRamp16 + alignedTotal, static_cast<int16_t>(-1), 1, 1, 1, 8, 0);
        if (usePrefixExit) {
            set_vector_mask(0, A_PREFIX_X);
            vadds(idxRamp512, idxRamp16, static_cast<int16_t>(0), 1, 1, 1, 8, 8);
            set_vector_mask(0, K_);
            vector_dup(idxRamp512 + A_PREFIX_X, static_cast<int16_t>(-1), 1, 1, 1, 8, 0);
        }
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();

        // Prebuild vgather offset table for non-multiple-of-8 K (into fScr rows of 64 floats = 256 B)
        if (!kMult8) {
            uint32_t maxQ = (segEnd - curQ < emitCap) ? (segEnd - curQ) : emitCap;
            SetFlag<HardEvent::V_S>(EVENT_ID5);
            WaitFlag<HardEvent::V_S>(EVENT_ID5);
            uint32_t idx = 0u;
            for (uint32_t q = 0u; q < maxQ; ++q) {
                uint32_t rowBase = q * 256u;
                for (uint32_t k = 0u; k < K_; ++k) {
                    jPackOff[idx++] = rowBase + k * 4u;
                }
            }
            uint32_t alignedPack = (idx + 63u) & ~63u;
            for (uint32_t p = idx; p < alignedPack; ++p) jPackOff[p] = 0u;
            SetFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
        }

        // Load ONLY Prefix-512 (or entire segXLen if <= 512) into A_XSOA[0..prefixLen) ONCE per batch!
        const uint32_t prefixLen = hasSuffix ? A_PREFIX_X : segXLen;
        LoadXChunkTo1AOffset(px0, prefixLen, 0u);
        bool suffixLoaded = false;

        uint8_t unsatQ[A_MAX_QGRP];

        for (uint32_t q0 = curQ; q0 < segEnd; q0 += A_MAX_QGRP) {
            const uint32_t qCnt = (segEnd - q0 > A_MAX_QGRP) ? A_MAX_QGRP : (segEnd - q0);

            if (q0 > curQ) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
            uint32_t yTot = qCnt * DIM_D;
            if constexpr (sizeof(DT_X) == 4) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t *>(yRawPtr),
                                          reinterpret_cast<__gm__ int32_t *>(yGmBase_ + static_cast<uint64_t>(q0) * DIM_D),
                                          0, 1, yTot * 4u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                copy_gm_to_ubuf_align_b16(yHalfPtr,
                                          yGmBase_ + static_cast<uint64_t>(q0) * DIM_D,
                                          0, 1, yTot * 2u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                SetMaskCount();
                set_vector_mask(0, yTot);
                vconv_f162f32(yRawPtr, yHalfPtr, 1, 1, 1, 8, 4);
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
            }
            DeinterleaveSafe(qy0, qy1, qy2, yRawPtr, qCnt);
            SetMaskNorm();
            if ((qCnt & 63u) != 0u) {
                set_vector_mask(0ULL, ~((1ULL << (qCnt & 63u)) - 1ULL));
                vector_dup(qy0, 0.0f, 1, 1, 1, 8, 0);
                vector_dup(qy1, 0.0f, 1, 1, 1, 8, 0);
                if constexpr (DIM_D == 3u) vector_dup(qy2, 0.0f, 1, 1, 1, 8, 0);
                PipeBarrier<PIPE_V>();
            }
            set_vector_mask(-1, -1);
            vmuls(qy0, qy0, -1.0f, 1, 1, 1, 8, 8);
            vmuls(qy1, qy1, -1.0f, 1, 1, 1, 8, 8);
            if constexpr (DIM_D == 3u) vmuls(qy2, qy2, -1.0f, 1, 1, 1, 8, 8);

            // Pre-fill A_MASK with 0xFF so sentinel bits are 1
            SetMaskCount();
            set_vector_mask(0, qCnt * (A_MASK_STRIDE >> 2));
            vector_dup(reinterpret_cast<__ubuf__ int32_t *>(maskPtr), static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            // 1) Evaluate Prefix-512 (or entire segXLen if <= 512) from UB-resident A_XSOA[0..prefixLen)
            EvalChunkPath1A(x0, x1, x2, qy0, qy1, qy2, brcY0, brcY1, brcY2,
                            d2Ptr, tmpPtr, maskPtr, prefixLen, 0u, qCnt, true, nullptr);

            const uint32_t prefixEnd = px0 + prefixLen;
            if (ignoreSame_ && q0 < prefixEnd && (q0 + qCnt) > px0) {
                SetFlag<HardEvent::V_S>(EVENT_ID3);
                WaitFlag<HardEvent::V_S>(EVENT_ID3);
                for (uint32_t q = 0u; q < qCnt; ++q) {
                    uint32_t qi = q0 + q;
                    if (qi >= px0 && qi < prefixEnd) {
                        uint32_t rel = qi - px0;
                        mask64[q * A_MASK_U64_STRIDE + (rel >> 6)] &= ~(1ULL << (rel & 63u));
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID3);
                WaitFlag<HardEvent::S_V>(EVENT_ID3);
            }

            // 2) Extract Prefix hits when no suffix OR Prefix-512 early-exit is active (K <= 8)
            if (!hasSuffix || usePrefixExit) {
                const uint32_t preVecLen = hasSuffix ? (A_PREFIX_X + K_) : sentinelTotal;
                __ubuf__ int16_t *preRamp = hasSuffix ? idxRamp512 : idxRamp16;
                const uint8_t preScrRep = static_cast<uint8_t>(A_PRE16_STRIDE >> 4);
                for (uint32_t b0 = 0u; b0 < qCnt; b0 += 4u) {
                    const uint32_t nb = (qCnt - b0 > 4u) ? 4u : (qCnt - b0);
                    SetMaskCount();
                    set_vector_mask(0, preVecLen);
                    for (uint32_t b = 0u; b < nb; ++b) {
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(scratchJ16 + b * A_PRE16_STRIDE),
                                  reinterpret_cast<__ubuf__ uint16_t *>(preRamp),
                                  reinterpret_cast<__ubuf__ uint16_t *>(maskPtr + (b0 + b) * A_MASK_STRIDE),
                                  1, 1, 0, 8, 8);
                    }
                    PipeBarrier<PIPE_V>();
                    SetMaskNorm();
                    set_vector_mask(0ULL, packMaskLo);
                    vadds(resJ16 + b0 * 64u, scratchJ16, static_cast<int16_t>(0),
                          static_cast<uint8_t>(nb), 1, 1, 4, preScrRep);
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();
                }
            }

            // 3) Remaining X chunks [512..segXLen): First-K early-exit when K <= 8, direct single-pass vreducev2 when K > 8!
            if (hasSuffix) {
                uint32_t nUnsat = qCnt;
                bool allUnsat = true;
                if (usePrefixExit) {
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    nUnsat = 0u;
                    for (uint32_t q = 0u; q < qCnt; ++q) {
                        if (resJ16[q * 64u + (K_ - 1u)] < 0) {
                            unsatQ[nUnsat++] = static_cast<uint8_t>(q);
                        }
                    }
                    allUnsat = (nUnsat == qCnt);
                    if (nUnsat > 0u && !allUnsat) {
                        for (uint32_t i = 0u; i < nUnsat; ++i) {
                            uint32_t q = unsatQ[i];
                            uQy0[i] = qy0[q];
                            uQy1[i] = qy1[q];
                            if constexpr (DIM_D == 3u) uQy2[i] = qy2[q];
                        }
                        uint32_t uPad = (nUnsat + 7u) & ~7u;
                        for (uint32_t i = nUnsat; i < uPad; ++i) {
                            uQy0[i] = 0.0f;
                            uQy1[i] = 0.0f;
                            if constexpr (DIM_D == 3u) uQy2[i] = 0.0f;
                        }
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID4);
                    WaitFlag<HardEvent::S_V>(EVENT_ID4);
                }

                if (nUnsat > 0u) {
                    __ubuf__ float *ey0 = allUnsat ? qy0 : uQy0;
                    __ubuf__ float *ey1 = allUnsat ? qy1 : uQy1;
                    __ubuf__ float *ey2 = allUnsat ? qy2 : uQy2;
                    for (uint32_t cOff = px0 + A_PREFIX_X; cOff < px1; cOff += A_REM_CHUNK_X) {
                        const uint32_t cLen = (px1 - cOff > A_REM_CHUNK_X) ? A_REM_CHUNK_X : (px1 - cOff);
                        if (!suffixFitsUb || !suffixLoaded) {
                            LoadXChunkTo1AOffset(cOff, cLen, A_PREFIX_X);
                            if (suffixFitsUb) suffixLoaded = true;
                        }
                        const uint32_t maskOff = (cOff - px0) >> 3;
                        EvalChunkPath1A(x0 + A_PREFIX_X, x1 + A_PREFIX_X, x2 + A_PREFIX_X,
                                        ey0, ey1, ey2, brcY0, brcY1, brcY2,
                                        d2Ptr, tmpPtr, maskPtr, cLen, maskOff, nUnsat, allUnsat, unsatQ);
                    }
                    if (ignoreSame_ && q0 < px1 && (q0 + qCnt) > (px0 + A_PREFIX_X)) {
                        SetFlag<HardEvent::V_S>(EVENT_ID3);
                        WaitFlag<HardEvent::V_S>(EVENT_ID3);
                        for (uint32_t i = 0u; i < nUnsat; ++i) {
                            uint32_t q = allUnsat ? i : static_cast<uint32_t>(unsatQ[i]);
                            uint32_t qi = q0 + q;
                            if (qi >= px0 + A_PREFIX_X && qi < px1) {
                                uint32_t rel = qi - px0;
                                mask64[q * A_MASK_U64_STRIDE + (rel >> 6)] &= ~(1ULL << (rel & 63u));
                            }
                        }
                        SetFlag<HardEvent::S_V>(EVENT_ID3);
                        WaitFlag<HardEvent::S_V>(EVENT_ID3);
                    }
                    const uint8_t fullScrRep = static_cast<uint8_t>(A_SCR16_STRIDE >> 4);
                    for (uint32_t i0 = 0u; i0 < nUnsat; i0 += 4u) {
                        const uint32_t nb = (nUnsat - i0 > 4u) ? 4u : (nUnsat - i0);
                        SetMaskCount();
                        set_vector_mask(0, sentinelTotal);
                        for (uint32_t b = 0u; b < nb; ++b) {
                            uint32_t qIdx = allUnsat ? (i0 + b) : static_cast<uint32_t>(unsatQ[i0 + b]);
                            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(scratchJ16 + b * A_SCR16_STRIDE),
                                      reinterpret_cast<__ubuf__ uint16_t *>(idxRamp16),
                                      reinterpret_cast<__ubuf__ uint16_t *>(maskPtr + qIdx * A_MASK_STRIDE),
                                      1, 1, 0, 8, 8);
                        }
                        PipeBarrier<PIPE_V>();
                        SetMaskNorm();
                        set_vector_mask(0ULL, packMaskLo);
                        if (allUnsat) {
                            vadds(resJ16 + i0 * 64u, scratchJ16, static_cast<int16_t>(0),
                                  static_cast<uint8_t>(nb), 1, 1, 4, fullScrRep);
                        } else {
                            for (uint32_t b = 0u; b < nb; ++b) {
                                uint32_t qIdx = static_cast<uint32_t>(unsatQ[i0 + b]);
                                vadds(resJ16 + qIdx * 64u, scratchJ16 + b * A_SCR16_STRIDE,
                                      static_cast<int16_t>(0), 1, 1, 1, 4, 4);
                            }
                        }
                        set_vector_mask(-1, -1);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            // 4) Vector Emit from resJ16[0..qCnt-1] (ONE strided vconv_s162f32 per emit batch!)
            for (uint32_t eq = 0u; eq < qCnt; eq += emitCap) {
                const uint32_t eCnt = (qCnt - eq > emitCap) ? emitCap : (qCnt - eq);
                const uint32_t outElems = eCnt * K_;

                SetMaskNorm();
                set_vector_mask(0ULL, packMaskLo);
                if (kMult8) {
                    vconv_s162f32(fTmp, resJ16 + eq * 64u, static_cast<uint8_t>(eCnt),
                                  1, 1, static_cast<uint8_t>(K_ >> 3), 4);
                } else {
                    vconv_s162f32(fScr, resJ16 + eq * 64u, static_cast<uint8_t>(eCnt),
                                  1, 1, 8, 4);
                }
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();

                if (!kMult8) {
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    uint8_t gRep = static_cast<uint8_t>((outElems + 63u) >> 6);
                    uint32_t fScrAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fScr));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(fTmp), jPackOff, fScrAddr, 8u, gRep);
                    PipeBarrier<PIPE_V>();
                }

                SetMaskCount();
                set_vector_mask(0, outElems);
                vconv_f322s32z(J32, fTmp, 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                if (px0 > 0u) {
                    vmins(negMask, J32, static_cast<int32_t>(0), 1, 1, 1, 8, 8, false, false);
                    PipeBarrier<PIPE_V>();
                    vadds(J32, J32, static_cast<int32_t>(px0), 1, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    set_vector_mask(0, outElems * 2u);
                    vor(reinterpret_cast<__ubuf__ uint16_t *>(J32),
                        reinterpret_cast<__ubuf__ uint16_t *>(J32),
                        reinterpret_cast<__ubuf__ uint16_t *>(negMask), 1, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
                SetMaskNorm();
                set_vector_mask(-1, -1);

                if (!kMult8) {
                    SetFlag<HardEvent::V_S>(EVENT_ID5);
                    WaitFlag<HardEvent::V_S>(EVENT_ID5);
                }
                BuildContiguousIbase32(Ibase32, q0 + eq, eCnt, K_);
                ConvertJ32AndIbaseToOut64(out0Ptr, out1Ptr, I32, negMask, Ibase32, J32, outElems);
                EmitOutPair((q0 + eq) * K_, outElems, out0Ptr, out1Ptr);
            }
        }

        // Clean exit sync before caller switches batch/overlay
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::V_S>(EVENT_ID5);
        WaitFlag<HardEvent::V_S>(EVENT_ID5);
        SetFlag<HardEvent::S_V>(EVENT_ID5);
        WaitFlag<HardEvent::S_V>(EVENT_ID5);
    }

    __attribute__((noinline, minsize)) __aicore__ void EmitGroupPath1B(
        uint32_t q0, uint32_t qCnt, uint32_t kStride) {
        const bool packedJ = (K_ == kStride);
        const bool kMult8 = ((K_ & 7u) == 0u);
        __ubuf__ int32_t *hitJ = Ptr<int32_t>(B_HITJ);
        __ubuf__ int32_t *jPack = Ptr<int32_t>(B_JPACK);
        __ubuf__ int32_t *Ibase32 = Ptr<int32_t>(B_IBASE32);
        __ubuf__ int32_t *I32 = Ptr<int32_t>(B_I32);
        __ubuf__ int32_t *negMask = Ptr<int32_t>(B_NEGMASK);
        __ubuf__ int64_t *out0Ptr = Ptr<int64_t>(OFF_OUT0);
        __ubuf__ int64_t *out1Ptr = Ptr<int64_t>(OFF_OUT1);

        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        PipeBarrier<PIPE_V>();

        uint32_t outChunkQ = OUT_CHUNK / K_;
        if (outChunkQ > qCnt) outChunkQ = qCnt;
        for (uint32_t qs = 0u; qs < qCnt; qs += outChunkQ) {
            uint32_t qb = (qCnt - qs > outChunkQ) ? outChunkQ : (qCnt - qs);
            uint32_t outElems = qb * K_;
            if ((!packedJ || !kMult8) && qs > 0u) {
                SetFlag<HardEvent::V_S>(EVENT_ID5);
                WaitFlag<HardEvent::V_S>(EVENT_ID5);
            }
            __ubuf__ int32_t *jSrc = hitJ + qs * kStride;
            if (!packedJ) {
                __ubuf__ int32_t *dstP = jPack;
                for (uint32_t q = 0u; q < qb; ++q) {
                    __ubuf__ int32_t *srcRow = hitJ + (qs + q) * kStride;
                    for (uint32_t k = 0u; k < K_; ++k) {
                        dstP[k] = srcRow[k];
                    }
                    dstP += K_;
                }
                SetFlag<HardEvent::S_V>(EVENT_ID5);
                WaitFlag<HardEvent::S_V>(EVENT_ID5);
                jSrc = jPack;
            }
            BuildContiguousIbase32(Ibase32, q0 + qs, qb, K_);
            ConvertJ32AndIbaseToOut64(out0Ptr, out1Ptr, I32, negMask, Ibase32, jSrc, outElems);
            EmitOutPair((q0 + qs) * K_, outElems, out0Ptr, out1Ptr);
        }
    }

    // Path 1B: segXLen > 1024, K <= 64 — L1D-Cached Cell-Shared 16-Bin Spatial Engine (Q_GRP<=192, QB<=32)!
    __attribute__((noinline, minsize)) __aicore__ void ProcessPath1B(
        uint32_t curQ, uint32_t segEnd, uint32_t px0, uint32_t px1) {
        const uint32_t kStride = AlignUp32U(K_, 8u);
        uint32_t qGrpCap = 6144u / kStride;
        if (qGrpCap > B_MAX_QGRP) qGrpCap = B_MAX_QGRP;
        const bool rFin = IsFiniteF32(r_) && IsFiniteF32(r2_);

        __ubuf__ float *x0 = Ptr<float>(OFF_XSOA);
        __ubuf__ float *x1 = x0 + SOA_STRIDE;
        __ubuf__ float *x2 = (DIM_D == 3u) ? (x1 + SOA_STRIDE) : x1;
        __ubuf__ float *xAxis[3] = {x0, x1, x2};

        __ubuf__ int32_t *hitJ = Ptr<int32_t>(B_HITJ);
        __ubuf__ float *qy0 = Ptr<float>(B_QY0);
        __ubuf__ float *qy1 = Ptr<float>(B_QY1);
        __ubuf__ float *qy2 = Ptr<float>(B_QY2);
        __ubuf__ float *yRaw = Ptr<float>(B_YRAW);
        __ubuf__ half *yHalf = Ptr<half>(B_YHALF);
        __ubuf__ int32_t *tileIdxRamp = Ptr<int32_t>(B_TILEIDX);

        __ubuf__ uint16_t *validMask = Ptr<uint16_t>(B_VALIDM);
        __ubuf__ uint16_t *candMask  = Ptr<uint16_t>(B_CANDM);
        __ubuf__ uint16_t *tmpM      = Ptr<uint16_t>(B_TMPM);
        __ubuf__ uint16_t *tmpM2     = Ptr<uint16_t>(B_TMPM2);

        __ubuf__ float *candX = Ptr<float>(B_CANDX);
        __ubuf__ float *candY = Ptr<float>(B_CANDY);
        __ubuf__ float *candZ = Ptr<float>(B_CANDZ);
        __ubuf__ int32_t *candJ = Ptr<int32_t>(B_CANDJ);
        __ubuf__ float *d2 = Ptr<float>(B_D2);
        __ubuf__ float *tmp = Ptr<float>(B_TMP);
        __ubuf__ uint8_t *cellMask = Ptr<uint8_t>(B_CELLMASK);
        __ubuf__ uint64_t *cellMask64 = reinterpret_cast<__ubuf__ uint64_t *>(cellMask);

        // One-time init of validMask, scratch masks, and Lt[a][0] = 0
        SetMaskNorm();
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(validMask, static_cast<uint16_t>(0xFFFFu), 1, 1, 1, 8, 0);
        vector_dup(candMask, static_cast<uint16_t>(0u), 1, 1, 1, 8, 0);
        vector_dup(tmpM, static_cast<uint16_t>(0u), 1, 1, 1, 8, 0);
        vector_dup(tmpM2, static_cast<uint16_t>(0u), 1, 1, 1, 8, 0);
        for (uint32_t a = 0u; a < DIM_D; ++a) {
            vector_dup(Ptr<uint16_t>(B_LTBM + a * 2048u), static_cast<uint16_t>(0u), 1, 1, 1, 8, 0);
        }
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();

        // L1D-cached scalar arrays (1-cycle L1D hits vs 10-cycle UB bus reads!)
        static constexpr uint32_t MAX_CELLS = 16u;
        float sqy0[B_MAX_QGRP];
        float sqy1[B_MAX_QGRP];
        float sqy2[B_MAX_QGRP];
        uint8_t hitCnt[B_MAX_QGRP];
        uint8_t qCell[B_MAX_QGRP];
        uint8_t cellList[B_MAX_QGRP];
        uint16_t cellOff[MAX_CELLS];
        uint16_t cellCnt[MAX_CELLS];
        float cMin[MAX_CELLS][3];
        float cMax[MAX_CELLS][3];
        float cut[3][17];
        float mn[3], mx[3], invStep[3];

        for (uint32_t q0 = curQ; q0 < segEnd; q0 += qGrpCap) {
            uint32_t qCnt = (segEnd - q0 > qGrpCap) ? qGrpCap : (segEnd - q0);

            if (q0 > curQ) {
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }

            // Initialize hitJ[0..qCnt*kStride) = -1 in PIPE_V
            SetMaskCount();
            set_vector_mask(0, qCnt * kStride);
            vector_dup(hitJ, static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
            SetMaskNorm();
            set_vector_mask(-1, -1);

            // Load query group Y[q0..q0+qCnt) -> SoA qy0, qy1, [qy2]
            uint32_t yTot = qCnt * DIM_D;
            if constexpr (sizeof(DT_X) == 4) {
                copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t *>(yRaw),
                                          reinterpret_cast<__gm__ int32_t *>(yGmBase_ + static_cast<uint64_t>(q0) * DIM_D),
                                          0, 1, yTot * 4u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                copy_gm_to_ubuf_align_b16(yHalf,
                                          yGmBase_ + static_cast<uint64_t>(q0) * DIM_D,
                                          0, 1, yTot * 2u, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                SetMaskCount();
                set_vector_mask(0, yTot);
                vconv_f162f32(yRaw, yHalf, 1, 1, 1, 8, 4);
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
            }
            DeinterleaveSafe(qy0, qy1, qy2, yRaw, qCnt);
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);

            // Copy qy0/1/2 ONCE into L1D scalar cache + compute query min/max
            float qMn0 = qy0[0], qMx0 = qMn0;
            float qMn1 = qy1[0], qMx1 = qMn1;
            float qMn2 = (DIM_D == 3u) ? qy2[0] : 0.0f, qMx2 = qMn2;
            bool allQFin = true;
            for (uint32_t q = 0u; q < qCnt; ++q) {
                float v0 = qy0[q], v1 = qy1[q];
                sqy0[q] = v0; sqy1[q] = v1;
                if (!IsFiniteF32(v0) || !IsFiniteF32(v1)) allQFin = false;
                if (v0 < qMn0) qMn0 = v0; if (v0 > qMx0) qMx0 = v0;
                if (v1 < qMn1) qMn1 = v1; if (v1 > qMx1) qMx1 = v1;
                if constexpr (DIM_D == 3u) {
                    float v2 = qy2[q];
                    sqy2[q] = v2;
                    if (!IsFiniteF32(v2)) allQFin = false;
                    if (v2 < qMn2) qMn2 = v2; if (v2 > qMx2) qMx2 = v2;
                } else {
                    sqy2[q] = 0.0f;
                }
                hitCnt[q] = 0u;
            }

            uint32_t numCells = 1u;
            if (allQFin && qCnt >= 16u) {
                numCells = (DIM_D == 3u) ? 8u : 9u;
            }
            for (uint32_t c = 0u; c < numCells; ++c) cellCnt[c] = 0u;

            if (numCells == 1u) {
                for (uint32_t q = 0u; q < qCnt; ++q) qCell[q] = 0u;
                cellCnt[0] = static_cast<uint16_t>(qCnt);
            } else if constexpr (DIM_D == 3u) {
                float mid0 = 0.5f * (qMn0 + qMx0);
                float mid1 = 0.5f * (qMn1 + qMx1);
                float mid2 = 0.5f * (qMn2 + qMx2);
                for (uint32_t q = 0u; q < qCnt; ++q) {
                    uint32_t c = ((sqy0[q] >= mid0) ? 1u : 0u)
                               | ((sqy1[q] >= mid1) ? 2u : 0u)
                               | ((sqy2[q] >= mid2) ? 4u : 0u);
                    qCell[q] = static_cast<uint8_t>(c);
                    ++cellCnt[c];
                }
            } else {
                float sp0 = qMx0 - qMn0, sp1 = qMx1 - qMn1;
                float t0a = qMn0 + sp0 * (1.0f / 3.0f), t0b = qMn0 + sp0 * (2.0f / 3.0f);
                float t1a = qMn1 + sp1 * (1.0f / 3.0f), t1b = qMn1 + sp1 * (2.0f / 3.0f);
                for (uint32_t q = 0u; q < qCnt; ++q) {
                    float vx = sqy0[q], vy = sqy1[q];
                    uint32_t bx = (vx >= t0b) ? 2u : ((vx >= t0a) ? 1u : 0u);
                    uint32_t by = (vy >= t1b) ? 2u : ((vy >= t1a) ? 1u : 0u);
                    uint32_t c = by * 3u + bx;
                    qCell[q] = static_cast<uint8_t>(c);
                    ++cellCnt[c];
                }
            }

            uint16_t offAcc = 0u;
            for (uint32_t c = 0u; c < numCells; ++c) {
                cellOff[c] = offAcc;
                offAcc = static_cast<uint16_t>(offAcc + cellCnt[c]);
                cellCnt[c] = 0u;
            }
            for (uint32_t q = 0u; q < qCnt; ++q) {
                uint32_t c = qCell[q];
                cellList[cellOff[c] + cellCnt[c]++] = static_cast<uint8_t>(q);
            }

            uint32_t cFinMask = 0u;
            for (uint32_t c = 0u; c < numCells; ++c) {
                uint32_t n = cellCnt[c];
                if (n == 0u) continue;
                uint32_t off = cellOff[c];
                uint32_t qf = cellList[off];
                float lx = sqy0[qf], hx = lx, ly = sqy1[qf], hy = ly, lz = sqy2[qf], hz = lz;
                bool fin = IsFiniteF32(lx) && IsFiniteF32(ly) && (DIM_D == 2u || IsFiniteF32(lz));
                for (uint32_t i = 1u; i < n; ++i) {
                    uint32_t qiL = cellList[off + i];
                    float vx = sqy0[qiL], vy = sqy1[qiL];
                    if (!IsFiniteF32(vx) || !IsFiniteF32(vy)) { fin = false; break; }
                    if (vx < lx) lx = vx; if (vx > hx) hx = vx;
                    if (vy < ly) ly = vy; if (vy > hy) hy = vy;
                    if constexpr (DIM_D == 3u) {
                        float vz = sqy2[qiL];
                        if (!IsFiniteF32(vz)) { fin = false; break; }
                        if (vz < lz) lz = vz; if (vz > hz) hz = vz;
                    }
                }
                cMin[c][0] = lx; cMax[c][0] = hx;
                cMin[c][1] = ly; cMax[c][1] = hy;
                cMin[c][2] = lz; cMax[c][2] = hz;
                if (fin) cFinMask |= (1u << c);
            }

            uint32_t totalActive = qCnt;

            // Outer loop over X tiles of size 1024 shared across all active cells
            for (uint32_t xOff = px0; xOff < px1 && totalActive > 0u; xOff += TILE_X) {
                uint32_t tileLen = (px1 - xOff > TILE_X) ? TILE_X : (px1 - xOff);

                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                LoadXTileRawToSoa(xOff, tileLen, 2u);

                // Build tileIdxRamp = xOff + 0..1023 and compute per-axis min/max in d2
                SetMaskNorm();
                set_vector_mask(-1, -1);
                vadds(tileIdxRamp, Ptr<int32_t>(OFF_BASERAMP), static_cast<int32_t>(xOff), 16, 1, 1, 8, 8);
                for (uint32_t a = 0u; a < DIM_D; ++a) {
                    VecMinMaxF32(d2 + a * 128u, d2 + a * 128u + 64u, xAxis[a], tileLen);
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);

                uint32_t axFinMask = 0u, axBinMask = 0u;
                for (uint32_t a = 0u; a < DIM_D; ++a) {
                    mn[a] = d2[a * 128u];
                    mx[a] = d2[a * 128u + 64u];
                    invStep[a] = 0.0f;
                    if (IsFiniteF32(mn[a]) && IsFiniteF32(mx[a])) {
                        axFinMask |= (1u << a);
                        if (rFin && (mx[a] > mn[a])) {
                            float span = mx[a] - mn[a];
                            if (IsFiniteF32(span) && (span > 2.0f * r_)) {
                                float step = span * 0.0625f;
                                float invS = 16.0f / span;
                                if (step > 0.0f && IsFiniteF32(invS) && invS > 0.0f) {
                                    axBinMask |= (1u << a);
                                    invStep[a] = invS;
                                    cut[a][0] = mn[a];
                                    for (uint32_t k = 1u; k < 16u; ++k) {
                                        cut[a][k] = mn[a] + (U2F(k) * 0.0625f) * span;
                                    }
                                    cut[a][16] = mx[a];
                                }
                            }
                        }
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);

                // Build 16-bin cumulative bitmaps Lt[a][1..15] and Ge[a][0..15] = ~Lt[a][0..15] ONCE per X-tile
                SetMaskNorm();
                set_vector_mask(-1, -1);
                for (uint32_t a = 0u; a < DIM_D; ++a) {
                    if ((axBinMask & (1u << a)) == 0u) continue;
                    __ubuf__ uint8_t *ltBase = Ptr<uint8_t>(B_LTBM + a * 2048u);
                    __ubuf__ uint16_t *geBase = Ptr<uint16_t>(B_GEBM + a * 2048u);
                    for (uint32_t k = 1u; k < 16u; ++k) {
                        vcmpvs_lt(ltBase + k * 128u, xAxis[a], cut[a][k], 16, 1, 1, 8, 8);
                    }
                    PipeBarrier<PIPE_V>();
                    vnot(geBase, reinterpret_cast<__ubuf__ uint16_t *>(ltBase), 8, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                }

                // Process each non-empty spatial cell (<= 8 in 3D, <= 9 in 2D)
                for (uint32_t c = 0u; c < numCells; ++c) {
                    uint32_t cN = cellCnt[c];
                    if (cN == 0u) continue;
                    uint32_t cOff = cellOff[c];
                    bool cFin = (cFinMask & (1u << c)) != 0u;

                    __ubuf__ uint16_t *ms[6];
                    uint32_t nm = 0u;
                    bool reject = false;
                    if (cFin) {
                        for (uint32_t a = 0u; a < DIM_D; ++a) {
                            float cl = cMin[c][a], ch = cMax[c][a];
                            if ((axFinMask & (1u << a)) != 0u) {
                                if (ch < mn[a]) {
                                    float d = mn[a] - ch;
                                    if (d * d > r2_) { reject = true; break; }
                                } else if (cl > mx[a]) {
                                    float d = cl - mx[a];
                                    if (d * d > r2_) { reject = true; break; }
                                }
                            }
                            if ((axBinMask & (1u << a)) != 0u) {
                                float fl = (cl - r_ - mn[a]) * invStep[a];
                                uint32_t lo = (fl > 0.0f) ? ((fl >= 15.0f) ? 15u : static_cast<uint32_t>(static_cast<int32_t>(fl))) : 0u;
                                float fh = (ch + r_ - mn[a]) * invStep[a];
                                uint32_t hi = (fh < 16.0f) ? ((fh <= 0.0f) ? 1u : (static_cast<uint32_t>(static_cast<int32_t>(fh)) + 1u)) : 16u;
                                while (lo > 0u) {
                                    float d = cl - cut[a][lo];
                                    if (d > 0.0f && d * d > r2_) break;
                                    --lo;
                                }
                                while (hi < 16u) {
                                    float d = cut[a][hi] - ch;
                                    if (d > 0.0f && d * d > r2_) break;
                                    ++hi;
                                }
                                if (lo > 0u) ms[nm++] = Ptr<uint16_t>(B_GEBM + a * 2048u + lo * 128u);
                                if (hi < 16u) ms[nm++] = Ptr<uint16_t>(B_LTBM + a * 2048u + hi * 128u);
                            }
                        }
                    }
                    if (reject) continue;

                    __ubuf__ float *evalX0 = x0;
                    __ubuf__ float *evalX1 = x1;
                    __ubuf__ float *evalX2 = x2;
                    uint32_t evalLen = tileLen;
                    bool useFiltered = (nm > 0u);

                    if (useFiltered) {
                        __ubuf__ uint16_t *useMask = ms[0];
                        if (nm >= 2u) {
                            SetMaskNorm();
                            set_vector_mask(0ULL, ~0ULL);
                            vand(candMask, ms[0], ms[1], 1, 1, 1, 1, 8, 8, 8);
                            if (nm >= 4u) vand(tmpM, ms[2], ms[3], 1, 1, 1, 1, 8, 8, 8);
                            if (nm >= 6u) vand(tmpM2, ms[4], ms[5], 1, 1, 1, 1, 8, 8, 8);
                            PipeBarrier<PIPE_V>();
                            if (nm == 3u) {
                                vand(candMask, candMask, ms[2], 1, 1, 1, 1, 8, 8, 8);
                                PipeBarrier<PIPE_V>();
                            } else if (nm >= 4u) {
                                vand(candMask, candMask, tmpM, 1, 1, 1, 1, 8, 8, 8);
                                PipeBarrier<PIPE_V>();
                                if (nm == 5u) {
                                    vand(candMask, candMask, ms[4], 1, 1, 1, 1, 8, 8, 8);
                                    PipeBarrier<PIPE_V>();
                                } else if (nm == 6u) {
                                    vand(candMask, candMask, tmpM2, 1, 1, 1, 1, 8, 8, 8);
                                    PipeBarrier<PIPE_V>();
                                }
                            }
                            useMask = candMask;
                        }

                        SetMaskCount();
                        set_vector_mask(0, tileLen);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(candX),
                                  reinterpret_cast<__ubuf__ uint32_t *>(x0),
                                  reinterpret_cast<__ubuf__ uint32_t *>(useMask), 1, 1, 0, 8, 8);
                        uint32_t rsvd = static_cast<uint32_t>(get_rsvd_cnt());
                        if (rsvd == 0u) {
                            SetMaskNorm();
                            set_vector_mask(-1, -1);
                            continue;
                        }
                        PipeBarrier<PIPE_V>();
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(candY),
                                  reinterpret_cast<__ubuf__ uint32_t *>(x1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(useMask), 1, 1, 0, 8, 8);
                        PipeBarrier<PIPE_V>();
                        if constexpr (DIM_D == 3u) {
                            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(candZ),
                                      reinterpret_cast<__ubuf__ uint32_t *>(x2),
                                      reinterpret_cast<__ubuf__ uint32_t *>(useMask), 1, 1, 0, 8, 8);
                            PipeBarrier<PIPE_V>();
                        }
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(candJ),
                                  reinterpret_cast<__ubuf__ uint32_t *>(tileIdxRamp),
                                  reinterpret_cast<__ubuf__ uint32_t *>(useMask), 1, 1, 0, 8, 8);
                        SetMaskNorm();
                        set_vector_mask(-1, -1);
                        PipeBarrier<PIPE_V>();

                        if ((rsvd & 63u) != 0u) {
                            uint32_t tailBase = rsvd & ~63u;
                            set_vector_mask(0ULL, ~((1ULL << (rsvd & 63u)) - 1ULL));
                            vector_dup(candX + tailBase, NanFloat(), 1, 1, 1, 8, 0);
                            vector_dup(candY + tailBase, 0.0f, 1, 1, 1, 8, 0);
                            if constexpr (DIM_D == 3u) vector_dup(candZ + tailBase, 0.0f, 1, 1, 1, 8, 0);
                            set_vector_mask(-1, -1);
                            PipeBarrier<PIPE_V>();
                        }
                        evalX0 = candX;
                        evalX1 = candY;
                        evalX2 = candZ;
                        evalLen = rsvd;
                    }

                    // 3) Batched EvalQuadVecRaw directly from L1D sqy0/1/2 (bursts of <= 32 -> 1 V_S/S_V per octant!)
                    uint32_t evalA64 = (evalLen + 63u) & ~63u;
                    uint8_t eRep = static_cast<uint8_t>(evalA64 >> 6);
                    uint32_t numWords = evalA64 >> 6;
                    uint32_t remBits = evalLen & 63u;
                    uint64_t lastMask = (remBits == 0u) ? ~0ULL : ((1ULL << remBits) - 1ULL);
                    bool anyFinished = false;

                    for (uint32_t s = 0u; s < cN; s += B_MAX_QB) {
                        uint32_t qb = (cN - s > B_MAX_QB) ? B_MAX_QB : (cN - s);
                        SetMaskNorm();
                        set_vector_mask(-1, -1);
                        uint32_t b = 0u;
                        for (; b + 4u <= qb; b += 4u) {
                            uint32_t i0 = cellList[cOff + s + b + 0u];
                            uint32_t i1 = cellList[cOff + s + b + 1u];
                            uint32_t i2 = cellList[cOff + s + b + 2u];
                            uint32_t i3 = cellList[cOff + s + b + 3u];
                            EvalQuadVecRaw<DIM_D>(evalX0, evalX1, evalX2, d2, tmp, TILE_X,
                                                  cellMask, B_CELL_MSTRIDE,
                                                  sqy0[i0], sqy1[i0], sqy2[i0],
                                                  sqy0[i1], sqy1[i1], sqy2[i1],
                                                  sqy0[i2], sqy1[i2], sqy2[i2],
                                                  sqy0[i3], sqy1[i3], sqy2[i3],
                                                  b, r2_, eRep);
                        }
                        if (b + 2u <= qb) {
                            uint32_t i0 = cellList[cOff + s + b + 0u];
                            uint32_t i1 = cellList[cOff + s + b + 1u];
                            EvalPairVecRaw<DIM_D>(evalX0, evalX1, evalX2, d2, tmp, TILE_X,
                                                  cellMask, B_CELL_MSTRIDE,
                                                  sqy0[i0], sqy1[i0], sqy2[i0],
                                                  sqy0[i1], sqy1[i1], sqy2[i1],
                                                  b, r2_, eRep);
                            b += 2u;
                        }
                        if (b < qb) {
                            uint32_t i0 = cellList[cOff + s + b];
                            EvalSingleVecRaw<DIM_D>(evalX0, evalX1, evalX2, d2, tmp,
                                                    cellMask, B_CELL_MSTRIDE,
                                                    sqy0[i0], sqy1[i0], sqy2[i0],
                                                    b, r2_, eRep);
                        }

                        SetFlag<HardEvent::V_S>(EVENT_ID4);
                        WaitFlag<HardEvent::V_S>(EVENT_ID4);

                        for (uint32_t bb = 0u; bb < qb; ++bb) {
                            uint32_t q = cellList[cOff + s + bb];
                            uint32_t curC = hitCnt[q];
                            if (curC >= K_) continue;
                            uint32_t qi = q0 + q;
                            __ubuf__ int32_t *dstRow = hitJ + q * kStride;
                            uint32_t wBase = bb * (B_CELL_MSTRIDE >> 3);

                            bool checkSelf = ignoreSame_ && (qi >= xOff) && (qi < xOff + tileLen);
                            if (useFiltered) {
                                for (uint32_t w = 0u; w < numWords; ++w) {
                                    uint64_t bits = cellMask64[wBase + w];
                                    if (w + 1u == numWords) bits &= lastMask;
                                    if (bits == 0ULL) continue;
                                    uint32_t idxBase = w << 6;
                                    if (!checkSelf) {
                                        do {
                                            uint32_t bit = FastCtz64(bits);
                                            bits &= (bits - 1ULL);
                                            dstRow[curC++] = candJ[idxBase + bit];
                                            if (curC == K_) break;
                                        } while (bits != 0ULL);
                                    } else {
                                        do {
                                            uint32_t bit = FastCtz64(bits);
                                            bits &= (bits - 1ULL);
                                            int32_t j = candJ[idxBase + bit];
                                            if (static_cast<uint32_t>(j) == qi) continue;
                                            dstRow[curC++] = j;
                                            if (curC == K_) break;
                                        } while (bits != 0ULL);
                                    }
                                    if (curC == K_) break;
                                }
                            } else {
                                for (uint32_t w = 0u; w < numWords; ++w) {
                                    uint64_t bits = cellMask64[wBase + w];
                                    if (w + 1u == numWords) bits &= lastMask;
                                    if (bits == 0ULL) continue;
                                    uint32_t idxBase = xOff + (w << 6);
                                    if (!checkSelf) {
                                        do {
                                            uint32_t bit = FastCtz64(bits);
                                            bits &= (bits - 1ULL);
                                            dstRow[curC++] = static_cast<int32_t>(idxBase + bit);
                                            if (curC == K_) break;
                                        } while (bits != 0ULL);
                                    } else {
                                        do {
                                            uint32_t bit = FastCtz64(bits);
                                            bits &= (bits - 1ULL);
                                            uint32_t j = idxBase + bit;
                                            if (j == qi) continue;
                                            dstRow[curC++] = static_cast<int32_t>(j);
                                            if (curC == K_) break;
                                        } while (bits != 0ULL);
                                    }
                                    if (curC == K_) break;
                                }
                            }
                            hitCnt[q] = static_cast<uint8_t>(curC);
                            if (curC >= K_) anyFinished = true;
                        }

                        SetFlag<HardEvent::S_V>(EVENT_ID4);
                        WaitFlag<HardEvent::S_V>(EVENT_ID4);
                    }

                    if (anyFinished) {
                        uint32_t kept = 0u;
                        for (uint32_t i = 0u; i < cN; ++i) {
                            uint8_t q = cellList[cOff + i];
                            if (hitCnt[q] < K_) {
                                cellList[cOff + kept] = q;
                                ++kept;
                            } else {
                                --totalActive;
                            }
                        }
                        cellCnt[c] = static_cast<uint16_t>(kept);
                        if (kept > 0u && cFin) {
                            uint32_t qf = cellList[cOff];
                            float lx = sqy0[qf], hx = lx, ly = sqy1[qf], hy = ly, lz = sqy2[qf], hz = lz;
                            for (uint32_t i = 1u; i < kept; ++i) {
                                uint32_t qiL = cellList[cOff + i];
                                float vx = sqy0[qiL], vy = sqy1[qiL];
                                if (vx < lx) lx = vx; if (vx > hx) hx = vx;
                                if (vy < ly) ly = vy; if (vy > hy) hy = vy;
                                if constexpr (DIM_D == 3u) {
                                    float vz = sqy2[qiL];
                                    if (vz < lz) lz = vz; if (vz > hz) hz = vz;
                                }
                            }
                            cMin[c][0] = lx; cMax[c][0] = hx;
                            cMin[c][1] = ly; cMax[c][1] = hy;
                            cMin[c][2] = lz; cMax[c][2] = hz;
                        }
                    }
                }
            }

            EmitGroupPath1B(q0, qCnt, kStride);
        }

        // Clean exit sync before caller switches batch/overlay
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
    }

    // Large K > 64 streaming single-query path (keeps K = 128, 132, 133, ... passing!)
    __attribute__((noinline, minsize, section(".text.cold"))) __aicore__ void ProcessLargeKCold(
        uint32_t curQ, uint32_t segEnd, uint32_t px0, uint32_t px1) {
        __ubuf__ float *x0 = Ptr<float>(OFF_XSOA);
        __ubuf__ float *x1 = x0 + SOA_STRIDE;
        __ubuf__ float *x2 = (DIM_D == 3u) ? (x1 + SOA_STRIDE) : x1;
        __ubuf__ float *d2Ptr = Ptr<float>(C_D2);
        __ubuf__ float *tmpPtr = Ptr<float>(C_TMP);
        __ubuf__ uint8_t *maskPtr = Ptr<uint8_t>(C_MASK);
        __ubuf__ uint64_t *mask64 = reinterpret_cast<__ubuf__ uint64_t *>(maskPtr);
        __ubuf__ float *yRawPtr = Ptr<float>(C_YRAW);
        __ubuf__ half *yHalfPtr = Ptr<half>(C_YHALF);
        __ubuf__ int64_t *out0Ptr = Ptr<int64_t>(OFF_OUT0);
        __ubuf__ int64_t *out1Ptr = Ptr<int64_t>(OFF_OUT1);

        uint32_t residentOff = 0xFFFFFFFFu;
        for (uint32_t qi = curQ; qi < segEnd; ++qi) {
            LoadYRawToPtr(qi, 1u, yRawPtr, yHalfPtr);
            float qx0 = yRawPtr[0], qy0 = yRawPtr[1];
            float qz0 = (DIM_D == 3u) ? yRawPtr[2] : 0.0f;

            int64_t gi = static_cast<int64_t>(qi);
            uint64_t qSlotBase = static_cast<uint64_t>(qi) * K_;
            uint32_t written = 0u, bufCnt = 0u;

            for (uint32_t xOff = px0; xOff < px1 && written + bufCnt < K_; xOff += TILE_X) {
                uint32_t tileLen = (px1 - xOff > TILE_X) ? TILE_X : (px1 - xOff);
                uint32_t alignedLen = (tileLen + 63u) & ~63u;
                uint8_t rep = static_cast<uint8_t>(alignedLen >> 6);
                uint32_t numWords = alignedLen >> 6;
                uint32_t remBits = tileLen & 63u;
                uint64_t lastMask = (remBits == 0u) ? ~0ULL : ((1ULL << remBits) - 1ULL);

                if (residentOff != xOff) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    LoadXTileRawToSoa(xOff, tileLen, 0u);
                    residentOff = xOff;
                }

                SetMaskNorm();
                set_vector_mask(-1, -1);
                EvalSingleVecRaw<DIM_D>(x0, x1, x2, d2Ptr, tmpPtr, maskPtr, MASK_BYTE_STRIDE,
                                        qx0, qy0, qz0, 0u, r2_, rep);
                SetFlag<HardEvent::V_S>(EVENT_ID3);
                WaitFlag<HardEvent::V_S>(EVENT_ID3);

                uint32_t selfWord = (ignoreSame_ && qi >= xOff && qi < xOff + tileLen)
                                  ? ((qi - xOff) >> 6) : 0xFFFFFFFFu;
                uint64_t selfMask = (ignoreSame_ && qi >= xOff && qi < xOff + tileLen)
                                  ? ~(1ULL << ((qi - xOff) & 63u)) : ~0ULL;

                for (uint32_t w = 0u; w < numWords && written + bufCnt < K_; ++w) {
                    uint64_t bits = mask64[w];
                    if (w + 1u == numWords) bits &= lastMask;
                    if (w == selfWord) bits &= selfMask;
                    if (bits == 0ULL) continue;
                    uint32_t jBase = xOff + (w << 6);
                    do {
                        uint32_t bit = FastCtz64(bits);
                        bits &= (bits - 1ULL);
                        out0Ptr[bufCnt] = gi;
                        out1Ptr[bufCnt] = static_cast<int64_t>(jBase + bit);
                        ++bufCnt;
                        if (bufCnt == OUT_CHUNK) {
                            SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
                            WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
                            StoreOutPairRaw(outGmBase_, E_, qSlotBase + written, bufCnt, out0Ptr, out1Ptr);
                            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
                            written += bufCnt;
                            bufCnt = 0u;
                            if (written >= K_) break;
                        }
                    } while (bits != 0ULL && written + bufCnt < K_);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID3);
                WaitFlag<HardEvent::S_V>(EVENT_ID3);
            }

            while (written + bufCnt < K_) {
                out0Ptr[bufCnt] = -1;
                out1Ptr[bufCnt] = -1;
                ++bufCnt;
                if (bufCnt == OUT_CHUNK) {
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
                    StoreOutPairRaw(outGmBase_, E_, qSlotBase + written, bufCnt, out0Ptr, out1Ptr);
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
                    written += bufCnt;
                    bufCnt = 0u;
                }
            }
            if (bufCnt > 0u) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
                StoreOutPairRaw(outGmBase_, E_, qSlotBase + written, bufCnt, out0Ptr, out1Ptr);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            }
            if constexpr (sizeof(DT_X) == 4) {
                SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
            } else {
                SetFlag<HardEvent::S_V>(EVENT_ID1);
                WaitFlag<HardEvent::S_V>(EVENT_ID1);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
        }
    }

    __attribute__((noinline)) __aicore__ void ProcessSpecialized(uint32_t yStart, uint32_t yEnd) {
        uint32_t b = FindFirstBatch(yStart), curQ = yStart;
        while (curQ < yEnd) {
            if (b >= numBatches_) { FillRangeMinusOne(curQ, yEnd); break; }
            uint32_t py0 = GetPtrY(b), py1 = GetPtrY(b + 1u);
            if (py1 <= curQ) { ++b; continue; }
            if (curQ < py0) {
                uint32_t gapEnd = (py0 < yEnd) ? py0 : yEnd;
                FillRangeMinusOne(curQ, gapEnd);
                curQ = gapEnd;
                continue;
            }
            uint32_t segEnd = (py1 < yEnd) ? py1 : yEnd;
            uint32_t px0 = GetPtrX(b), px1 = GetPtrX(b + 1u);
            if (px0 >= px1) {
                FillRangeMinusOne(curQ, segEnd);
            } else if (K_ <= 64u && (px1 - px0 <= A_CHUNK_X || (px1 - px0 <= A_MAX_X && (segEnd - curQ) <= 256u))) {
                ProcessPath1A(curQ, segEnd, px0, px1);
            } else {
                ProcessLargeKCold(curQ, segEnd, px0, px1);
            }
            curQ = segEnd;
            ++b;
        }
    }

    __aicore__ inline void FlushOutChunkGen(uint64_t gmSlot, uint32_t count) {
        if (count == 0u) return;
        LocalTensor<int64_t> out0 = out0Buf_.Get<int64_t>();
        LocalTensor<int64_t> out1 = out1Buf_.Get<int64_t>();
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        StoreOutPairFast(outGmBase_, outGm_, E_, gmSlot, count,
                         reinterpret_cast<__ubuf__ int64_t *>(out0.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ int64_t *>(out1.GetPhyAddr()), out0, out1);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    }

    __attribute__((noinline, minsize)) __aicore__ void ProcessGenericD(uint32_t yStart, uint32_t yEnd) {
        LocalTensor<float> xRaw = xRawBuf_.Get<float>();
        LocalTensor<float> yRaw = yRawBuf_.Get<float>();
        LocalTensor<int64_t> out0 = out0Buf_.Get<int64_t>();
        LocalTensor<int64_t> out1 = out1Buf_.Get<int64_t>();
        __ubuf__ float *xPtr = reinterpret_cast<__ubuf__ float *>(xRaw.GetPhyAddr());
        __ubuf__ float *yPtr = reinterpret_cast<__ubuf__ float *>(yRaw.GetPhyAddr());
        __ubuf__ int64_t *out0Ptr = reinterpret_cast<__ubuf__ int64_t *>(out0.GetPhyAddr());
        __ubuf__ int64_t *out1Ptr = reinterpret_cast<__ubuf__ int64_t *>(out1.GetPhyAddr());

        uint32_t b = FindFirstBatch(yStart), curQ = yStart;
        while (curQ < yEnd) {
            if (b >= numBatches_) { FillRangeMinusOne(curQ, yEnd); break; }
            uint32_t py0 = GetPtrY(b), py1 = GetPtrY(b + 1u);
            if (py1 <= curQ) { ++b; continue; }
            if (curQ < py0) {
                uint32_t gapEnd = (py0 < yEnd) ? py0 : yEnd;
                FillRangeMinusOne(curQ, gapEnd);
                curQ = gapEnd;
                continue;
            }
            uint32_t segEnd = (py1 < yEnd) ? py1 : yEnd;
            uint32_t px0 = GetPtrX(b), px1 = GetPtrX(b + 1u);
            if (px0 >= px1) {
                FillRangeMinusOne(curQ, segEnd);
            } else {
                for (uint32_t qi = curQ; qi < segEnd; ++qi) {
                    if constexpr (sizeof(DT_X) == 4) {
                        DataCopyExtParams cp{1, static_cast<uint32_t>(D_ * sizeof(float)), 0, 0, 0};
                        DataCopyPadExtParams<float> pp{false, 0, 0, 0.0f};
                        DataCopyPad(yRaw, yGm_[static_cast<uint64_t>(qi) * D_], cp, pp);
                        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
                    } else {
                        LocalTensor<half> yHalf = yHalfBuf_.Get<half>();
                        DataCopyExtParams cp{1, static_cast<uint32_t>(D_ * sizeof(half)), 0, 0, 0};
                        DataCopyPadExtParams<half> pp{false, 0, 0, static_cast<half>(0.0f)};
                        DataCopyPad(yHalf, yGm_[static_cast<uint64_t>(qi) * D_], cp, pp);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        SetMaskCount();
                        set_vector_mask(0, D_);
                        vconv_f162f32(yPtr, reinterpret_cast<__ubuf__ half *>(yHalf.GetPhyAddr()), 1, 1, 1, 8, 4);
                        SetMaskNorm();
                        set_vector_mask(-1, -1);
                        SetFlag<HardEvent::V_S>(EVENT_ID1);
                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    }

                    int64_t gi = static_cast<int64_t>(qi);
                    uint64_t qSlotBase = static_cast<uint64_t>(qi) * K_;
                    uint32_t written = 0u, bufCnt = 0u;

                    for (uint32_t xOff = px0; xOff < px1 && written + bufCnt < K_; xOff += genTileX_) {
                        uint32_t tileLen = (px1 - xOff > genTileX_) ? genTileX_ : (px1 - xOff);
                        uint32_t tot = tileLen * D_;
                        if constexpr (sizeof(DT_X) == 4) {
                            DataCopyExtParams cp{1, static_cast<uint32_t>(tot * sizeof(float)), 0, 0, 0};
                            DataCopyPadExtParams<float> pp{false, 0, 0, 0.0f};
                            DataCopyPad(xRaw, xGm_[static_cast<uint64_t>(xOff) * D_], cp, pp);
                            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                        } else {
                            LocalTensor<half> xHalf = xHalfBuf_.Get<half>();
                            DataCopyExtParams cp{1, static_cast<uint32_t>(tot * sizeof(half)), 0, 0, 0};
                            DataCopyPadExtParams<half> pp{false, 0, 0, static_cast<half>(0.0f)};
                            DataCopyPad(xHalf, xGm_[static_cast<uint64_t>(xOff) * D_], cp, pp);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                            SetMaskCount();
                            set_vector_mask(0, tot);
                            vconv_f162f32(xPtr, reinterpret_cast<__ubuf__ half *>(xHalf.GetPhyAddr()), 1, 1, 1, 8, 4);
                            SetMaskNorm();
                            set_vector_mask(-1, -1);
                            SetFlag<HardEvent::V_S>(EVENT_ID0);
                            WaitFlag<HardEvent::V_S>(EVENT_ID0);
                        }

                        for (uint32_t t = 0u; t < tileLen && written + bufCnt < K_; ++t) {
                            uint32_t j = xOff + t;
                            if (ignoreSame_ && j == qi) continue;
                            float d2v = 0.0f;
                            uint32_t xBase = t * D_;
                            for (uint32_t d = 0u; d < D_; ++d) {
                                float diff = xPtr[xBase + d] - yPtr[d];
                                d2v += diff * diff;
                            }
                            if (d2v <= r2_) {
                                out0Ptr[bufCnt] = gi;
                                out1Ptr[bufCnt] = static_cast<int64_t>(j);
                                ++bufCnt;
                                if (bufCnt == OUT_CHUNK) {
                                    FlushOutChunkGen(qSlotBase + written, bufCnt);
                                    written += bufCnt;
                                    bufCnt = 0u;
                                }
                            }
                        }
                        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    }
                    while (written + bufCnt < K_) {
                        out0Ptr[bufCnt] = -1;
                        out1Ptr[bufCnt] = -1;
                        ++bufCnt;
                        if (bufCnt == OUT_CHUNK) {
                            FlushOutChunkGen(qSlotBase + written, bufCnt);
                            written += bufCnt;
                            bufCnt = 0u;
                        }
                    }
                    if (bufCnt > 0u) FlushOutChunkGen(qSlotBase + written, bufCnt);
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
                }
            }
            curQ = segEnd;
            ++b;
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> poolBuf_;
    TBuf<TPosition::VECCALC> xRawBuf_, yRawBuf_, out0Buf_, out1Buf_, xHalfBuf_, yHalfBuf_, ptrXBuf_, ptrYBuf_;

    GlobalTensor<DT_X> xGm_, yGm_;
    GlobalTensor<int64_t> ptrXGm_, ptrYGm_, outGm_;
    __gm__ DT_X *xGmBase_ = nullptr;
    __gm__ DT_X *yGmBase_ = nullptr;
    __gm__ int64_t *ptrXGmBase_ = nullptr;
    __gm__ int64_t *ptrYGmBase_ = nullptr;
    __gm__ int64_t *outGmBase_ = nullptr;
    __ubuf__ uint8_t *poolBase_ = nullptr;

    uint32_t N_ = 0, M_ = 0, numBatches_ = 0, K_ = 0, D_ = 3, E_ = 0, genTileX_ = 64u;
    float r_ = 0.0f, r2_ = 0.0f;
    bool ignoreSame_ = false, rZero_ = false, ownLines_ = false, ptrCached_ = false;
    uint32_t blkIdx_ = 0, blkNum_ = 1;
    OwnedSpan iSpan_{0u, 0u, OFF_ICARRY};
    OwnedSpan jSpan_{0u, 0u, OFF_JCARRY};
};

// ============================================================================
// Shared Static Cold 3D Helpers (used by MODE=6 & MODE=7)
// ============================================================================
static __attribute__((noinline, minsize)) __aicore__ void EmitSelfHitFix3DCold(
    __ubuf__ int32_t *jSrc, __ubuf__ int32_t *hitExtra, __ubuf__ uint8_t *eqM,
    __ubuf__ int32_t *vShifted, __ubuf__ int32_t *vExtraBrc,
    __ubuf__ int32_t *vIdx, __ubuf__ uint8_t *vScratch, __ubuf__ int32_t *idxRamp,
    uint32_t qOff, uint32_t qB, uint32_t K, uint32_t nSelf) {
    const uint32_t totalE = qB * K;
    if (K == 8u && nSelf > 4u && (qB & 7u) == 0u) {
        const uint32_t dRep = totalE >> 6;
        const uint8_t dRep8 = static_cast<uint8_t>(dRep);
        const uint32_t qAlign = qOff & ~7u;
        const uint32_t qLead  = qOff & 7u;
        const uint8_t bRep = static_cast<uint8_t>((qLead + qB + 7u) >> 3);
        __ubuf__ uint64_t *eqM64 = reinterpret_cast<__ubuf__ uint64_t *>(eqM);
        __ubuf__ uint64_t *shM64 = reinterpret_cast<__ubuf__ uint64_t *>(vScratch);
        __ubuf__ uint32_t *selPtr = reinterpret_cast<__ubuf__ uint32_t *>(vScratch + 256u);
        const uint32_t shMAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(shM64));
        const uint32_t jSrcAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(jSrc));

        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        for (uint32_t w = 0u; w < dRep; ++w) {
            uint64_t x = eqM64[w];
            shM64[w] = (((0x8080808080808080ULL - (x & 0x7F7F7F7F7F7F7F7FULL)) ^ 0x8080808080808080ULL) | x);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);

        SetMaskNorm();
        set_vector_mask(-1, -1);
        vector_dup(selPtr, shMAddr, 1, 1, 1, 8, 0);
        vadds(vIdx, idxRamp, static_cast<int32_t>(1), dRep8, 1, 1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(vExtraBrc),
              reinterpret_cast<__ubuf__ uint32_t *>(hitExtra + qAlign), 1, 8, bRep);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0x8080808080808080ULL);
        vadds(vIdx, idxRamp, static_cast<int32_t>(0), dRep8, 1, 1, 8, 8);
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
        vadd(vIdx, vIdx, vIdx, dRep8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(vIdx, vIdx, vIdx, dRep8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(vShifted),
                reinterpret_cast<__ubuf__ uint32_t *>(vIdx), jSrcAddr, 8u, dRep8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0x8080808080808080ULL);
        vadds(vShifted, vExtraBrc + qLead * 8u, static_cast<int32_t>(0), dRep8, 1, 1, 8, 8);
        set_vector_mask(-1, -1);
        set_cmpmask(reinterpret_cast<__ubuf__ float *>(selPtr));
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ float *>(jSrc),
             reinterpret_cast<__ubuf__ float *>(vShifted),
             reinterpret_cast<__ubuf__ float *>(jSrc), dRep8, 1, 1, 1, 8, 8, 8, 2);
        PipeBarrier<PIPE_V>();
        return;
    }

    SetFlag<HardEvent::V_S>(EVENT_ID4);
    WaitFlag<HardEvent::V_S>(EVENT_ID4);
    __ubuf__ uint64_t *eqM64 = reinterpret_cast<__ubuf__ uint64_t *>(eqM);
    const uint32_t nWords = (totalE + 63u) >> 6;
    for (uint32_t w = 0u; w < nWords; ++w) {
        uint64_t m = eqM64[w];
        while (m != 0ULL) {
            uint64_t l0 = m & (0ULL - m);
            m ^= l0;
            uint32_t bit = (w << 6) + (63u - static_cast<uint32_t>(clz(static_cast<int64_t>(l0))));
            if (bit >= totalE) break;
            uint32_t q = (K == 8u) ? (bit >> 3) : ((K == 16u) ? (bit >> 4) : (bit / K));
            uint32_t k = (K == 8u) ? (bit & 7u) : ((K == 16u) ? (bit & 15u) : (bit % K));
            __ubuf__ int32_t *row = jSrc + q * K;
            for (uint32_t t = k; t + 1u < K; ++t) row[t] = row[t + 1u];
            row[K - 1u] = hitExtra[qOff + q];
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID4);
    WaitFlag<HardEvent::S_V>(EVENT_ID4);
}

inline __attribute__((noinline, minsize, section(".text.cold"))) __aicore__ void ComputeAxisBoundsSkewed3D(
    __ubuf__ float *samples, uint32_t n, uint32_t g, uint32_t bIdx,
    __ubuf__ float *sortBuf, __ubuf__ int32_t *idxRamp, bool queryHeavy,
    float &loOut, float &hiOut, float &spanOut) {
    // sortBuf layout (>= 5,120 B in UB): [0..255] samp256, [256..767] dstPairs, [768..1279] tmpPairs
    __ubuf__ float *samp256  = sortBuf;
    __ubuf__ float *dstPairs = sortBuf + 256u;
    __ubuf__ float *tmpPairs = sortBuf + 768u;
    __ubuf__ float *src256   = samples;

    if (n != 256u) {
        __ubuf__ int32_t *tmpI = reinterpret_cast<__ubuf__ int32_t *>(tmpPairs);
        BuildGatherIdx256I32(tmpI, dstPairs, idxRamp, n);
        uint32_t samplesAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(samples));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(samp256),
                reinterpret_cast<__ubuf__ uint32_t *>(tmpI), samplesAddr, 8u, 4u);
        PipeBarrier<PIPE_V>();
        src256 = samp256;
    }

    HwSort256F32(dstPairs, tmpPairs, src256);

    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    // dstPairs is descending: ascending index k in [0..255] lives at dstPairs[2u * (255u - k)]
    uint32_t gAct = (g == 30u || g == 31u) ? 3u : ((g == 41u) ? 4u : g);
    spanOut = dstPairs[2u * (255u - 239u)] - dstPairs[2u * (255u - 16u)];
    if (bIdx > 0u) {
        int32_t ki = static_cast<int32_t>(SkewedCompFrac3D(g, bIdx, queryHeavy) * 256.0f + 0.5f);
        uint32_t k = (ki <= 0) ? 0u : static_cast<uint32_t>(ki);
        if (k >= 256u) k = 255u;
        loOut = dstPairs[2u * (255u - k)];
    } else {
        loOut = 0.0f;
    }
    if (bIdx + 1u < gAct) {
        int32_t ki = static_cast<int32_t>(SkewedCompFrac3D(g, bIdx + 1u, queryHeavy) * 256.0f + 0.5f);
        uint32_t k = (ki <= 0) ? 0u : static_cast<uint32_t>(ki);
        if (k >= 256u) k = 255u;
        hiOut = dstPairs[2u * (255u - k)];
    } else {
        hiOut = 0.0f;
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
}


#include "radius_smallm3d.h"
#include "radius_unif3d_bitmap.h"

// ============================================================================
// Entry Point (ALL MODES: ws = 0 B!!)
// ============================================================================
template <typename DT_X, uint32_t DIM_D, uint32_t MODE>
__global__ __aicore__ void radius(
    GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    REGISTER_TILING_DEFAULT(RadiusTilingData);

    if constexpr (MODE == 4u && DIM_D == 2u) {
        const __gm__ uint64_t *tw = reinterpret_cast<const __gm__ uint64_t *>(tiling);
        const uint64_t nm = tw[0];
        const uint32_t N = static_cast<uint32_t>(nm);
        const uint32_t M = static_cast<uint32_t>(nm >> 32);
        union { uint32_t u; float f; } r2;
        r2.u = static_cast<uint32_t>(tw[2] >> 32);

        set_atomic_none();
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        set_mov_pad_val(0ULL);

        const uint32_t block = GetBlockIdx();
        const uint32_t blkNum = GetBlockNum();
        const uint32_t groups = M >> 2;
        const uint32_t base = groups / blkNum;
        const uint32_t remainder = groups % blkNum;
        const uint32_t yStart = (block * base + (block < remainder ? block : remainder)) << 2;
        const uint32_t qCnt = (base + static_cast<uint32_t>(block < remainder)) << 2;
        if (qCnt == 0u) return;
        RunSmallK1Fn<DT_X, DIM_D>(x, y, ptr_x, ptr_y, out, N, M, yStart, qCnt, r2.f);
        return;
    }

    if constexpr (MODE == 5u && DIM_D == 3u) {
        const __gm__ uint64_t *tw = reinterpret_cast<const __gm__ uint64_t *>(tiling);
        uint64_t w0 = tw[0];
        uint64_t w1 = tw[1];
        uint64_t w2 = tw[2];
        uint64_t w3 = tw[3];
        uint32_t N = static_cast<uint32_t>(w0);
        uint32_t M = static_cast<uint32_t>(w0 >> 32);
        uint32_t K = static_cast<uint32_t>(w1 >> 32);
        union { uint32_t u; float f; } r2u;
        r2u.u = static_cast<uint32_t>(w2 >> 32);
        float r2 = r2u.f;
        uint32_t flags = static_cast<uint32_t>(w3);
        uint32_t E = static_cast<uint32_t>(w3 >> 32);
        bool ignoreSame = (flags & 1u) != 0u;

        set_atomic_none();
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        set_mov_pad_val(0ULL);

        uint32_t blkIdx = GetBlockIdx();
        uint32_t blkNum = GetBlockNum();
        uint32_t base = M / blkNum, rem = M % blkNum;
        uint32_t yStart = blkIdx * base + (blkIdx < rem ? blkIdx : rem);
        uint32_t yEnd = yStart + base + (blkIdx < rem ? 1u : 0u);
        if (yStart >= yEnd) return;
        uint64_t yRange = static_cast<uint64_t>(yStart) | (static_cast<uint64_t>(yEnd) << 32);
        uint64_t nKE = static_cast<uint64_t>(N)
                     | (static_cast<uint64_t>(K) << 16)
                     | (static_cast<uint64_t>(E) << 32);
        RunSmallB1FastFn<DT_X, DIM_D>(x, y, out, nKE, yRange, r2, ignoreSame);
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(RadiusTilingData, tiling_data, tiling);

    if constexpr (MODE == 2u && DIM_D == 2u) {
        KernelRadiusVoxel2D<DT_X> op;
        op.Init(x, y, ptr_x, ptr_y, out, tiling_data);
        op.Process();
    } else if constexpr (MODE == 6u && DIM_D == 3u) {
        KernelRadiusVoxel3DSmallM<DT_X> op;
        op.Init(x, y, ptr_x, ptr_y, out, tiling_data);
        op.Process();
    } else if constexpr ((MODE == 7u || MODE == 8u) && DIM_D == 3u) {
        KernelRadiusUnif3DBitmap<DT_X, (MODE == 7u)> op;
        op.Init(x, y, ptr_x, ptr_y, out, tiling_data);
        op.Process();
    } else {
        KernelRadiusGeneral<DT_X, DIM_D> op;
        op.Init(x, y, ptr_x, ptr_y, out, tiling_data);
        op.Process();
    }
}
