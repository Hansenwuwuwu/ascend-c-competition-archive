#include "kernel_operator.h"
#include "complex_abs_tiling.h"
#include <cstddef>

static_assert(sizeof(ComplexAbsTilingData) == 24);
static_assert(offsetof(ComplexAbsTilingData, length) == 0);
static_assert(offsetof(ComplexAbsTilingData, per_core) == 8);
static_assert(offsetof(ComplexAbsTilingData, tile) == 16);

#include "tiling_key_complex_abs.h"

using namespace AscendC;

// Compute |a + bi| = sqrt(a^2 + b^2) for a preloaded UB chunk of n <= 4096 complex64 elements.
template <event_t EV, bool ALIGNED_ONLY = false>
__aicore__ inline void ComputeChunkConstEv(
    __gm__ float *dst, __ubuf__ float *x, __ubuf__ float *y, uint32_t n) {
    wait_flag(PIPE_MTE2, PIPE_V, EV);
    const uint32_t reps32 = (n + 31U) >> 5U;
    const uint32_t reps64 = (n + 63U) >> 6U;
    vmul(x, x, x, reps32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcpadd(y, x, reps32, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vsqrt(y, y, reps64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    if constexpr (ALIGNED_ONLY) {
        copy_ubuf_to_gm(dst, y, 0, 1, n >> 3U, 0, 0);
    } else if ((n & 7U) == 0U) {
        copy_ubuf_to_gm(dst, y, 0, 1, n >> 3U, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, y, 0, 1, n * 4U, 0, 0, 0, 0);
    }
}

// Mode 0: Single-core fast path for small tensors (length <= 2048, reps32 <= 64).
__aicore__ inline void ComputeSingleCoreSmall(GM_ADDR src, GM_ADDR out, uint32_t n) {
    if (n == 0U) return;
    __gm__ float *s = reinterpret_cast<__gm__ float *>(src);
    __gm__ float *d = reinterpret_cast<__gm__ float *>(out);
    __ubuf__ float *x = reinterpret_cast<__ubuf__ float *>(0);
    __ubuf__ float *y = x + 4096U;
    copy_gm_to_ubuf(x, s, 0, 1, (n + 3U) >> 2U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    ComputeChunkConstEv<EVENT_ID2, false>(d, x, y, n);
}

// Mode 1: Full-burst single-tile engine for any per-core count <= 8192.
__aicore__ inline void ComputeOneTile8K(GM_ADDR src, GM_ADDR out, uint64_t begin, uint32_t cur) {
    __gm__ float *s = reinterpret_cast<__gm__ float *>(src) + begin * 2ULL;
    __gm__ float *d = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *x = reinterpret_cast<__ubuf__ float *>(0);
    __ubuf__ float *y = x + 16384U;
    copy_gm_to_ubuf(x, s, 0, 1, (cur + 3U) >> 2U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    const uint32_t reps32 = (cur + 31U) >> 5U;
    const uint32_t reps64 = (cur + 63U) >> 6U;
    const uint32_t r0 = (reps32 > 128U) ? 128U : reps32;
    vmul(x, x, x, r0, 1, 1, 1, 8, 8, 8);
    if (reps32 > 128U) {
        vmul(x + 8192U, x + 8192U, x + 8192U, reps32 - 128U, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vcpadd(y, x, r0, 1, 1, 8);
    if (reps32 > 128U) {
        vcpadd(y + 4096U, x + 8192U, reps32 - 128U, 1, 1, 8);
    }
    pipe_barrier(PIPE_V);
    vsqrt(y, y, reps64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    if ((cur & 7U) == 0U) {
        copy_ubuf_to_gm(d, y, 0, 1, cur >> 3U, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(d, y, 0, 1, cur * 4U, 0, 0, 0, 0);
    }
}

// Mode 2: Dynamic 5-tile dedicated-UB pipeline with compile-time event IDs (zero switch tables,
// zero UB buffer reuse) for any per-core count <= 15680.
__aicore__ inline void ComputeDedicatedUB5Tile(GM_ADDR src, GM_ADDR out, uint64_t begin, uint32_t count) {
    __gm__ float *s = reinterpret_cast<__gm__ float *>(src) + begin * 2ULL;
    __gm__ float *d = reinterpret_cast<__gm__ float *>(out) + begin;
    uint32_t tile = ((count + 4U) / 5U + 63U) & ~63U;
    if (tile < 256U) tile = 256U;
    if (tile > 4096U) tile = 4096U;
    const uint32_t xStride = ((count + 7U) & ~7U) * 2U;
    __ubuf__ float *x0 = reinterpret_cast<__ubuf__ float *>(0);
    __ubuf__ float *y0 = x0 + xStride;

    const uint32_t c0 = (count > tile) ? tile : count;
    const uint32_t o1 = c0;
    const uint32_t c1 = (o1 < count) ? ((count - o1 > tile) ? tile : (count - o1)) : 0U;
    const uint32_t o2 = o1 + c1;
    const uint32_t c2 = (o2 < count) ? ((count - o2 > tile) ? tile : (count - o2)) : 0U;
    const uint32_t o3 = o2 + c2;
    const uint32_t c3 = (o3 < count) ? ((count - o3 > tile) ? tile : (count - o3)) : 0U;
    const uint32_t o4 = o3 + c3;
    const uint32_t c4 = (o4 < count) ? (count - o4) : 0U;

    copy_gm_to_ubuf(x0, s, 0, 1, (c0 + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (c1 > 0U) { copy_gm_to_ubuf(x0 + o1 * 2U, s + o1 * 2U, 0, 1, (c1 + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
    if (c2 > 0U) { copy_gm_to_ubuf(x0 + o2 * 2U, s + o2 * 2U, 0, 1, (c2 + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); }
    if (c3 > 0U) { copy_gm_to_ubuf(x0 + o3 * 2U, s + o3 * 2U, 0, 1, (c3 + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5); }
    if (c4 > 0U) { copy_gm_to_ubuf(x0 + o4 * 2U, s + o4 * 2U, 0, 1, (c4 + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6); }

    ComputeChunkConstEv<EVENT_ID2, false>(d, x0, y0, c0);
    if (c1 > 0U) ComputeChunkConstEv<EVENT_ID3, false>(d + o1, x0 + o1 * 2U, y0 + o1, c1);
    if (c2 > 0U) ComputeChunkConstEv<EVENT_ID4, false>(d + o2, x0 + o2 * 2U, y0 + o2, c2);
    if (c3 > 0U) ComputeChunkConstEv<EVENT_ID5, false>(d + o3, x0 + o3 * 2U, y0 + o3, c3);
    if (c4 > 0U) ComputeChunkConstEv<EVENT_ID6, false>(d + o4, x0 + o4 * 2U, y0 + o4, c4);
}

// Single-slot step of the 4-in 4-out UB streaming ring with compile-time event ID.
template <event_t EV>
__aicore__ inline void StepRingSlot4x3840(
    __gm__ float *s, __gm__ float *d, __ubuf__ float *x, __ubuf__ float *y,
    uint32_t &procOff, uint32_t &loadOff, uint32_t count, uint32_t cur, bool waitPrevOut) {
    constexpr uint32_t STEADY_TILE = 3840U;
    const uint32_t r32 = (cur + 31U) >> 5U;
    const uint32_t r64 = (cur + 63U) >> 6U;
    wait_flag(PIPE_MTE2, PIPE_V, EV);
    vmul(x, x, x, r32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (waitPrevOut) {
        wait_flag(PIPE_MTE3, PIPE_V, EV);
    }
    vcpadd(y, x, r32, 1, 1, 8);
    pipe_barrier(PIPE_V);

    const bool refill = (loadOff < count);
    if (refill) {
        uint32_t nextCur = count - loadOff;
        if (nextCur > STEADY_TILE) nextCur = STEADY_TILE;
        set_flag(PIPE_V, PIPE_MTE2, EV);
        wait_flag(PIPE_V, PIPE_MTE2, EV);
        copy_gm_to_ubuf(x, s + loadOff * 2ULL, 0, 1, (nextCur + 3U) >> 2U, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EV);
        loadOff += nextCur;
    }

    vsqrt(y, y, r64, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EV);
    wait_flag(PIPE_V, PIPE_MTE3, EV);
    if ((cur & 7U) == 0U) {
        copy_ubuf_to_gm(d + procOff, y, 0, 1, cur >> 3U, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(d + procOff, y, 0, 1, cur * 4U, 0, 0, 0, 0);
    }
    if (refill) {
        set_flag(PIPE_MTE3, PIPE_V, EV);
    }
    procOff += cur;
}

// Mode 3: Dynamic 4-in 4-out 180 KiB UB ring (1536 warm-up + 3840 steady tiles) unrolled by 4
// with compile-time event IDs (EVENT_ID2..5) for arbitrary per-core count.
__aicore__ inline void ComputeDynamicRing4x3840(GM_ADDR src, GM_ADDR out, uint64_t begin, uint32_t count) {
    constexpr uint32_t FIRST_TILE = 1536U;
    constexpr uint32_t STEADY_TILE = 3840U;
    __gm__ float *s = reinterpret_cast<__gm__ float *>(src) + begin * 2ULL;
    __gm__ float *d = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *x0 = reinterpret_cast<__ubuf__ float *>(0);
    __ubuf__ float *x1 = x0 + 7680U;
    __ubuf__ float *x2 = x0 + 15360U;
    __ubuf__ float *x3 = x0 + 23040U;
    __ubuf__ float *y0 = x0 + 30720U;
    __ubuf__ float *y1 = y0 + 3840U;
    __ubuf__ float *y2 = y0 + 7680U;
    __ubuf__ float *y3 = y0 + 11520U;

    uint32_t loadOff = 0U;
    uint32_t cur = (count < FIRST_TILE) ? count : FIRST_TILE;
    copy_gm_to_ubuf(x0, s, 0, 1, (cur + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); loadOff += cur;
    if (loadOff < count) {
        cur = (count - loadOff < STEADY_TILE) ? (count - loadOff) : STEADY_TILE;
        copy_gm_to_ubuf(x1, s + loadOff * 2ULL, 0, 1, (cur + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); loadOff += cur;
    }
    if (loadOff < count) {
        cur = (count - loadOff < STEADY_TILE) ? (count - loadOff) : STEADY_TILE;
        copy_gm_to_ubuf(x2, s + loadOff * 2ULL, 0, 1, (cur + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); loadOff += cur;
    }
    if (loadOff < count) {
        cur = (count - loadOff < STEADY_TILE) ? (count - loadOff) : STEADY_TILE;
        copy_gm_to_ubuf(x3, s + loadOff * 2ULL, 0, 1, (cur + 3U) >> 2U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5); loadOff += cur;
    }

    uint32_t procOff = 0U;
    for (uint32_t wave = 0U; procOff < count; ++wave) {
        const bool wp = (wave > 0U);
        const uint32_t t0 = (wave == 0U) ? FIRST_TILE : STEADY_TILE;
        cur = (count - procOff < t0) ? (count - procOff) : t0;
        StepRingSlot4x3840<EVENT_ID2>(s, d, x0, y0, procOff, loadOff, count, cur, wp);
        if (procOff < count) {
            cur = (count - procOff < STEADY_TILE) ? (count - procOff) : STEADY_TILE;
            StepRingSlot4x3840<EVENT_ID3>(s, d, x1, y1, procOff, loadOff, count, cur, wp);
        }
        if (procOff < count) {
            cur = (count - procOff < STEADY_TILE) ? (count - procOff) : STEADY_TILE;
            StepRingSlot4x3840<EVENT_ID4>(s, d, x2, y2, procOff, loadOff, count, cur, wp);
        }
        if (procOff < count) {
            cur = (count - procOff < STEADY_TILE) ? (count - procOff) : STEADY_TILE;
            StepRingSlot4x3840<EVENT_ID5>(s, d, x3, y3, procOff, loadOff, count, cur, wp);
        }
    }
}

// Mode 4: Full-192KiB-UB 2-in 2-out streaming engine (TILE = 7680, 60 KiB in / 30 KiB out)
// avoiding 32/64 KiB bank aliasing on large HBM streams.
__aicore__ inline void StepT7680(
    __gm__ float *s, __gm__ float *d, __ubuf__ float *x, __ubuf__ float *y,
    uint64_t off, uint32_t cur, event_t ev) {
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    copy_gm_to_ubuf(x, s + off * 2ULL, 0, 1, (cur + 3U) >> 2U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    const uint32_t calc = (cur + 63U) & ~63U;
    const uint32_t reps = calc >> 5U;
    if (reps <= 128U) {
        vmul(x, x, x, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE3, PIPE_V, ev);
        vcpadd(y, x, reps, 1, 1, 8);
    } else {
        vmul(x, x, x, 128, 1, 1, 1, 8, 8, 8);
        vmul(x + 8192U, x + 8192U, x + 8192U, reps - 128U, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE3, PIPE_V, ev);
        vcpadd(y, x, 128, 1, 1, 8);
        vcpadd(y + 4096U, x + 8192U, reps - 128U, 1, 1, 8);
    }
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE2, ev);
    vsqrt(y, y, calc >> 6U, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    if ((cur & 7U) == 0U) {
        copy_ubuf_to_gm(d + off, y, 0, 1, cur >> 3U, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(d + off, y, 0, 1, cur * 4U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_V, ev);
}

__aicore__ inline void ContigT7680(GM_ADDR src, GM_ADDR out, uint64_t length, uint64_t perCore) {
    constexpr uint32_t TILE = 7680U;
    const uint64_t begin = uint64_t(GetBlockIdx()) * perCore;
    if (begin >= length) return;
    const uint64_t totalRem = length - begin;
    const uint64_t count = (totalRem > perCore) ? perCore : totalRem;
    __gm__ float *s = reinterpret_cast<__gm__ float *>(src) + begin * 2ULL;
    __gm__ float *d = reinterpret_cast<__gm__ float *>(out) + begin;
    __ubuf__ float *x0 = reinterpret_cast<__ubuf__ float *>(0);
    __ubuf__ float *x1 = x0 + 16384U;
    __ubuf__ float *y0 = x0 + 32768U;
    __ubuf__ float *y1 = y0 + 8192U;
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    uint64_t off = 0ULL;
    for (; off + TILE < count; off += TILE * 2ULL) {
        StepT7680(s, d, x0, y0, off, TILE, EVENT_ID2);
        const uint64_t rem1 = count - (off + TILE);
        const uint32_t cur1 = (rem1 > TILE) ? TILE : uint32_t(rem1);
        StepT7680(s, d, x1, y1, off + TILE, cur1, EVENT_ID3);
    }
    if (off < count) {
        StepT7680(s, d, x0, y0, off, uint32_t(count - off), EVENT_ID2);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
}

template <typename DT_SRC, uint32_t KERNEL_MODE>
__global__ __aicore__ void complex_abs(GM_ADDR src, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(ComplexAbsTilingData);
    icache_preload(1);
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    if constexpr (KERNEL_MODE == 0U) {
        const uint32_t length = *reinterpret_cast<const __gm__ uint32_t *>(tiling);
        ComputeSingleCoreSmall(src, out, length);
        return;
    } else if constexpr (KERNEL_MODE == 4U) {
        const auto *td = reinterpret_cast<const __gm__ uint64_t *>(tiling);
        ContigT7680(src, out, td[0], td[1]);
        return;
    } else {
        const auto *td = reinterpret_cast<const __gm__ uint32_t *>(tiling);
        const uint32_t length = td[0];
        const uint32_t perCore = td[1];
        const uint32_t begin = uint32_t(GetBlockIdx()) * perCore;
        if (begin >= length) return;
        const uint32_t rem = length - begin;
        const uint32_t count = (rem > perCore) ? perCore : rem;
        if constexpr (KERNEL_MODE == 1U) {
            ComputeOneTile8K(src, out, begin, count);
        } else if constexpr (KERNEL_MODE == 2U) {
            ComputeDedicatedUB5Tile(src, out, begin, count);
        } else {
            ComputeDynamicRing4x3840(src, out, begin, count);
        }
        return;
    }
}
