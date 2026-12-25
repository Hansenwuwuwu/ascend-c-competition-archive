// Generic 512B/row <=2MiB Medium-Table Software-Pipelined 2-Check Quad Coalescing Engine (MODE 9).
// Uses bitwise-OR pair checks (g01|g23) [dstStride=0] and (g02|g13) [dstStride=16] plus 75%-taken
// middle bridge (g12) on the proven 6x24KiB UB ring (zero PIPE_V row copy, wflg=0) with software-
// pipelined 2x u64 UB prefetch -> ~454 MTE2 cmds vs 528 in a single compact j+=4 loop body!
#pragma once

#include "kernel_operator.h"
#include "gather_coo_tiling.h"

namespace gather_med512_v2 {

__aicore__ inline void Copy512QuadC1C2(__ubuf__ uint8_t *dp, __gm__ uint8_t *src, uint64_t p01, uint64_t p23) {
    const uint32_t x0 = static_cast<uint32_t>(p01);
    const uint32_t x1 = static_cast<uint32_t>(p01 >> 32);
    const uint32_t x2 = static_cast<uint32_t>(p23);
    const uint32_t x3 = static_cast<uint32_t>(p23 >> 32);
    const uint32_t g01 = (x1 - x0 - 512U) >> 5;
    const uint32_t g23 = (x3 - x2 - 512U) >> 5;
    if ((g01 | g23) <= 65535U) {
        copy_gm_to_ubuf(dp,         src + x0, 0, 2, 16, static_cast<uint16_t>(g01), 0);
        copy_gm_to_ubuf(dp + 1024U, src + x2, 0, 2, 16, static_cast<uint16_t>(g23), 0);
    } else {
        const uint32_t g02 = (x2 - x0 - 512U) >> 5;
        const uint32_t g13 = (x3 - x1 - 512U) >> 5;
        if ((g02 | g13) <= 65535U) {
            copy_gm_to_ubuf(dp,        src + x0, 0, 2, 16, static_cast<uint16_t>(g02), 16);
            copy_gm_to_ubuf(dp + 512U, src + x1, 0, 2, 16, static_cast<uint16_t>(g13), 16);
        } else if (g01 <= 65535U) {
            copy_gm_to_ubuf(dp,         src + x0, 0, 2, 16, static_cast<uint16_t>(g01), 0);
            copy_gm_to_ubuf(dp + 1024U, src + x2, 0, 1, 16, 0, 0);
            copy_gm_to_ubuf(dp + 1536U, src + x3, 0, 1, 16, 0, 0);
        } else if (g23 <= 65535U) {
            copy_gm_to_ubuf(dp,         src + x0, 0, 1, 16, 0, 0);
            copy_gm_to_ubuf(dp + 512U,  src + x1, 0, 1, 16, 0, 0);
            copy_gm_to_ubuf(dp + 1024U, src + x2, 0, 2, 16, static_cast<uint16_t>(g23), 0);
        } else {
            copy_gm_to_ubuf(dp, src + x0, 0, 1, 16, 0, 0);
            const uint32_t g12 = (x2 - x1 - 512U) >> 5;
            if (__builtin_expect(g12 <= 65535U, 1)) {
                copy_gm_to_ubuf(dp + 512U, src + x1, 0, 2, 16, static_cast<uint16_t>(g12), 0);
            } else {
                copy_gm_to_ubuf(dp + 512U,  src + x1, 0, 1, 16, 0, 0);
                copy_gm_to_ubuf(dp + 1024U, src + x2, 0, 1, 16, 0, 0);
            }
            copy_gm_to_ubuf(dp + 1536U, src + x3, 0, 1, 16, 0, 0);
        }
    }
}

__aicore__ inline void RunMed512Engine(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    icache_preload(3);
    const uint32_t cid = static_cast<uint32_t>(get_block_idx());
    const uint32_t g = cid >> 3;
    const uint32_t eCount = (g == 0U) ? 704U : ((g == 1U) ? 688U : 656U);
    const uint64_t startRow = static_cast<uint64_t>(cid) * static_cast<uint64_t>(eCount) +
                              ((g == 0U) ? 0ULL : ((g == 1U) ? 128ULL : 640ULL));

    __gm__ uint8_t *const srcBase   = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ uint8_t *const outBase   = reinterpret_cast<__gm__ uint8_t *>(out);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);

    constexpr uint32_t hRows      = 48U;
    constexpr uint32_t batch      = 48U;
    constexpr uint32_t slotStride = (batch << 9) + 160U;  // 24,736 B (6 slots = 148,416 B)
    constexpr uint32_t idxUbBytes = 2816U;                // 704 u32s (> 656 + 4 lookahead)
    const uint32_t idxCount = eCount - hRows;
    __gm__ int32_t *const p0Gm   = idxBaseGm + startRow;
    __gm__ int32_t *const loadGm = p0Gm + hRows;

    __ubuf__ uint32_t *const offBuf   = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint8_t  *const dataBase = reinterpret_cast<__ubuf__ uint8_t  *>(idxUbBytes);

    const event_t evs[6] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    __gm__ uint64_t *const p0Pre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0Gm) & ~63ULL);
    dc_preload(p0Pre, 0U);
    dc_preload(p0Pre, 64U);
    dc_preload(p0Pre, 128U);

    if (__builtin_expect((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL, 1)) {
        copy_gm_to_ubuf(offBuf, loadGm, 0, 1, static_cast<uint16_t>(idxCount >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(offBuf),
                                 reinterpret_cast<__gm__ uint8_t *>(loadGm), 0, 1, idxCount * 4U, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vshl(offBuf, offBuf, 9U, 11, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);

    // Startup head (48 rows = 24 KiB) directly into slot 0 with pair coalescing
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    __ubuf__ uint8_t *dp0 = dataBase;
    if (__builtin_expect((reinterpret_cast<uint64_t>(p0Gm) & 7ULL) == 0ULL, 1)) {
        __gm__ uint64_t *const p0u = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0Gm) & ~7ULL);
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0U; j < (hRows >> 1); j += 2U) {
            uint64_t p01 = p0u[j];
            uint64_t p23 = p0u[j + 1U];
            uint32_t r0 = static_cast<uint32_t>(p01), r1 = static_cast<uint32_t>(p01 >> 32);
            uint32_t r2 = static_cast<uint32_t>(p23), r3 = static_cast<uint32_t>(p23 >> 32);
            if (r0 < r1) {
                copy_gm_to_ubuf(dp0, srcBase + (r0 << 9), 0, 2, 16, static_cast<uint16_t>((r1 - r0 - 1U) << 4), 0);
            } else {
                copy_gm_to_ubuf(dp0,        srcBase + (r0 << 9), 0, 1, 16, 0, 0);
                copy_gm_to_ubuf(dp0 + 512U, srcBase + (r1 << 9), 0, 1, 16, 0, 0);
            }
            if (r2 < r3) {
                copy_gm_to_ubuf(dp0 + 1024U, srcBase + (r2 << 9), 0, 2, 16, static_cast<uint16_t>((r3 - r2 - 1U) << 4), 0);
            } else {
                copy_gm_to_ubuf(dp0 + 1024U, srcBase + (r2 << 9), 0, 1, 16, 0, 0);
                copy_gm_to_ubuf(dp0 + 1536U, srcBase + (r3 << 9), 0, 1, 16, 0, 0);
            }
            dp0 += 2048U;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0U; j < hRows; ++j) {
            copy_gm_to_ubuf(dp0, srcBase + (static_cast<uint32_t>(p0Gm[j]) << 9), 0, 1, 16, 0, 0);
            dp0 += 512U;
        }
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outBase + (startRow << 9), dataBase, 0, 1, static_cast<uint16_t>(hRows << 4), 0, 0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

    uint32_t slot = 1U;
    #pragma clang loop unroll(disable)
    for (uint32_t subOff = hRows; subOff < eCount; subOff += batch) {
        uint32_t curB = eCount - subOff;
        if (curB > batch) {
            curB = batch;
        }
        __ubuf__ uint8_t *const slotBase = dataBase + slot * slotStride;
        __ubuf__ uint8_t *dp = slotBase;
        __ubuf__ uint32_t *const pOff = offBuf + (subOff - hRows);
        const event_t ev = evs[slot];
        wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        uint64_t p01 = *reinterpret_cast<__ubuf__ uint64_t *>(pOff);
        uint64_t p23 = *reinterpret_cast<__ubuf__ uint64_t *>(pOff + 2U);
        #pragma clang loop unroll(disable)
        for (uint32_t j = 0U; j < curB; j += 4U) {
            uint64_t n01 = *reinterpret_cast<__ubuf__ uint64_t *>(pOff + j + 4U);
            uint64_t n23 = *reinterpret_cast<__ubuf__ uint64_t *>(pOff + j + 6U);
            Copy512QuadC1C2(dp, srcBase, p01, p23);
            p01 = n01;
            p23 = n23;
            dp += 2048U;
        }
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(subOff)) << 9),
                        slotBase, 0, 1, static_cast<uint16_t>(curB << 4), 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        if (++slot == 6U) {
            slot = 0U;
        }
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
}

}  // namespace gather_med512_v2
