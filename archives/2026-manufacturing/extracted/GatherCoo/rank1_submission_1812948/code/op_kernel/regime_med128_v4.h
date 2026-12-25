// Generic 128B/row Medium-Table Asymmetric Double-Buffered W=448 Hardware-Sorted Engine (MODE 31).
// Combines the W=448 spatial coalescing law (~9 rows = 1.1 KiB avg gap, 3.6 rows/4KB-page) with
// zero-bubble asymmetric 128 + 448 + tail pipelining and 100% disjoint double-buffered sBuf/outBuf:
//   - Fast 1-stage 128-row startup chunk (~0.14us Sort1) eliminates unsorted HROWS GM/uTLB pollution
//     and hides Sort1(448) completely behind chunk-0 MTE2.
//   - Giant 448-row middle chunk (nPairs=224 <= 255 -> single vgatherb call!) maximizes L2/4KB-page
//     spatial coalescing while keeping exact 2-stage 4-way vmrgsort4 depth.
//   - Disjoint outBuf0 (56 KiB) + outBuf1 (16 KiB) eliminates MTE3->vgatherb serialization on the
//     tiny final tail drain (~0.14us).
//   - 100% AIV_ONLY, zero workspace, 0 relocations, elem/all32 offset safe, 0 safety_audit errors.
#pragma once

#include "kernel_operator.h"
#include "gather_coo_tiling.h"

namespace gather_med128_v4 {

__aicore__ inline void EmitNat128Pair1(__ubuf__ uint8_t *dst, __gm__ uint8_t *srcBase, uint32_t a, uint32_t d) {
    if (static_cast<int32_t>(d) >= 0) {
        copy_gm_to_ubuf(dst, srcBase + a, 0, 2, 4, static_cast<uint16_t>(d), 0);
    } else {
        copy_gm_to_ubuf(dst,        srcBase + a, 0, 1, 4, 0, 0);
        copy_gm_to_ubuf(dst + 128U, srcBase + a, 0, 1, 4, 0, 0);
    }
}

__aicore__ inline void EmitSortedStaggeredV4(__ubuf__ uint8_t *sortedBuf, __gm__ uint8_t *srcBase,
                                             __ubuf__ uint32_t *minOff, __ubuf__ uint32_t *blkGap,
                                             uint32_t nPairs, uint32_t startP) {
    #pragma clang loop unroll(disable)
    for (uint32_t seg = 0U; seg < 2U; ++seg) {
        uint32_t p    = (seg == 0U) ? startP : 0U;
        uint32_t pEnd = (seg == 0U) ? nPairs : startP;
        __ubuf__ uint8_t *dp = sortedBuf + (p << 8);
        #pragma clang loop unroll(disable)
        for (; p + 4U <= pEnd; p += 4U) {
            uint64_t m01 = *reinterpret_cast<__ubuf__ uint64_t *>(minOff + p);
            uint64_t g01 = *reinterpret_cast<__ubuf__ uint64_t *>(blkGap + p);
            uint64_t m23 = *reinterpret_cast<__ubuf__ uint64_t *>(minOff + p + 2U);
            uint64_t g23 = *reinterpret_cast<__ubuf__ uint64_t *>(blkGap + p + 2U);
            uint32_t a0 = static_cast<uint32_t>(m01), a1 = static_cast<uint32_t>(m01 >> 32);
            uint32_t d0 = static_cast<uint32_t>(g01), d1 = static_cast<uint32_t>(g01 >> 32);
            uint32_t a2 = static_cast<uint32_t>(m23), a3 = static_cast<uint32_t>(m23 >> 32);
            uint32_t d2 = static_cast<uint32_t>(g23), d3 = static_cast<uint32_t>(g23 >> 32);
            if (__builtin_expect(static_cast<int32_t>(d0 | d1 | d2 | d3) >= 0, 1)) {
                copy_gm_to_ubuf(dp,        srcBase + a0, 0, 2, 4, static_cast<uint16_t>(d0), 0);
                copy_gm_to_ubuf(dp + 256U, srcBase + a1, 0, 2, 4, static_cast<uint16_t>(d1), 0);
                copy_gm_to_ubuf(dp + 512U, srcBase + a2, 0, 2, 4, static_cast<uint16_t>(d2), 0);
                copy_gm_to_ubuf(dp + 768U, srcBase + a3, 0, 2, 4, static_cast<uint16_t>(d3), 0);
            } else {
                EmitNat128Pair1(dp,        srcBase, a0, d0);
                EmitNat128Pair1(dp + 256U, srcBase, a1, d1);
                EmitNat128Pair1(dp + 512U, srcBase, a2, d2);
                EmitNat128Pair1(dp + 768U, srcBase, a3, d3);
            }
            dp += 1024U;
        }
        #pragma clang loop unroll(disable)
        for (; p < pEnd; ++p) {
            EmitNat128Pair1(dp, srcBase, minOff[p], blkGap[p]);
            dp += 256U;
        }
    }
}

// 2-Stage full 4-way hardware sort for nBlk in [1..16] (up to 512 rows in exact 2 merge stages!).
__aicore__ inline __ubuf__ float *SortProps512(__ubuf__ float *propA, __ubuf__ float *propB,
                                               __ubuf__ float *keyF32, __ubuf__ uint32_t *valU32,
                                               uint32_t nBlk) {
    vbitsort(propA, keyF32, valU32, static_cast<uint8_t>(nBlk));
    pipe_barrier(PIPE_V);
    if (nBlk <= 1U) {
        return propA;
    }
    if (nBlk <= 4U) {
        __ubuf__ float *a[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        uint64_t cm = 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48);
        uint64_t vb = (1ULL << nBlk) - 1ULL;
        vmrgsort4(propB, a, cm, 1ULL | (vb << 8));
        pipe_barrier(PIPE_V);
        return propB;
    }
    const uint32_t nGrp = (nBlk + 3U) >> 2;
    #pragma clang loop unroll(disable)
    for (uint32_t g = 0U; g < nGrp; ++g) {
        uint32_t kg = (g + 1U < nGrp) ? 4U : (nBlk - (g << 2));
        __ubuf__ float *pSrc = propA + (g << 8);
        __ubuf__ float *ag[4] = {pSrc, pSrc + 64U, pSrc + 128U, pSrc + 192U};
        uint64_t vbg = (1ULL << kg) - 1ULL;
        vmrgsort4(propB + (g << 8), ag, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 1ULL | (vbg << 8));
    }
    pipe_barrier(PIPE_V);
    {
        uint64_t c0 = 128ULL;
        uint64_t c1 = (nGrp > 2U) ? 128ULL : static_cast<uint64_t>((nBlk - 4U) << 5);
        uint64_t c2 = (nGrp > 3U) ? 128ULL : ((nGrp == 3U) ? static_cast<uint64_t>((nBlk - 8U) << 5) : 0ULL);
        uint64_t c3 = (nGrp == 4U) ? static_cast<uint64_t>((nBlk - 12U) << 5) : 0ULL;
        uint64_t cm = c0 | (c1 << 16) | (c2 << 32) | (c3 << 48);
        uint64_t vb = (1ULL << nGrp) - 1ULL;
        __ubuf__ float *m[4] = {propB, propB + 256U, propB + 512U, propB + 768U};
        vmrgsort4(propA, m, cm, 1ULL | (vb << 8));
    }
    pipe_barrier(PIPE_V);
    return propA;
}

__aicore__ inline void RunMed128UnalignedColdV4(__gm__ uint8_t *srcBase, __gm__ int32_t *idxBaseGm,
                                                __gm__ uint8_t *outBase, uint64_t startRow, uint32_t eCount) {
    __ubuf__ uint8_t *tmpUb = reinterpret_cast<__ubuf__ uint8_t *>(0U);
    __gm__ int32_t *pIdx = idxBaseGm + startRow;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < eCount; ++i) {
        uint64_t r = static_cast<uint32_t>(pIdx[i]);
        copy_gm_to_ubuf_align_b8(tmpUb, srcBase + (r << 7), 0, 1, 128, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(outBase + ((startRow + static_cast<uint64_t>(i)) << 7), tmpUb, 0, 1, 128, 0, 0, 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
}

__aicore__ inline void RunMed128DirectSortRing(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(6);
    uint64_t startRow = 0ULL;
    uint32_t eCount = 0U;
    if (!UnpackCoreRangeSmall<false>(tp, startRow, eCount)) {
        return;
    }

    __gm__ uint8_t *const srcBase   = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase   = reinterpret_cast<__gm__ uint8_t *>(out);

    if (__builtin_expect(((reinterpret_cast<uint64_t>(srcBase) | reinterpret_cast<uint64_t>(outBase)) & 31ULL) != 0ULL, 0)) {
        RunMed128UnalignedColdV4(srcBase, idxBaseGm, outBase, startRow, eCount);
        return;
    }

    constexpr uint32_t CAP0 = 448U;  // 56 KiB giant middle window (nPairs=224 <= 255 -> 1x vgatherb!)
    constexpr uint32_t CAP1 = 128U;  // 16 KiB fast startup + tiny tail drain

    const uint32_t cid        = static_cast<uint32_t>(get_block_idx());
    const uint32_t evenRows   = eCount & ~1U;
    const bool     hasTailRow = ((eCount & 1U) != 0U);

    // UB layout (total = 188,992 B << 192,512 B; 100% disjoint double-buffered sBuf0/1 + outBuf0/1!):
    __ubuf__ int32_t  *const ramp128   = reinterpret_cast<__ubuf__ int32_t  *>(0U);      //    256 B
    __ubuf__ uint32_t *const posU32    = reinterpret_cast<__ubuf__ uint32_t *>(256U);    //  2,048 B
    __ubuf__ uint32_t *const ubOffU32  = reinterpret_cast<__ubuf__ uint32_t *>(2304U);   //  2,048 B
    __ubuf__ int32_t  *const constKey  = reinterpret_cast<__ubuf__ int32_t  *>(4352U);   //  2,048 B
    __ubuf__ uint32_t *const rawIdx    = reinterpret_cast<__ubuf__ uint32_t *>(6400U);   //  3,072 B (768 u32)
    __ubuf__ uint32_t *const minOff0   = reinterpret_cast<__ubuf__ uint32_t *>(9472U);   //  1,024 B
    __ubuf__ uint32_t *const minOff1   = reinterpret_cast<__ubuf__ uint32_t *>(10496U);  //  1,024 B
    __ubuf__ uint32_t *const blkGap0   = reinterpret_cast<__ubuf__ uint32_t *>(11520U);  //  1,024 B
    __ubuf__ uint32_t *const blkGap1   = reinterpret_cast<__ubuf__ uint32_t *>(12544U);  //  1,024 B
    __ubuf__ uint32_t *const sPos0     = reinterpret_cast<__ubuf__ uint32_t *>(13568U);  //  2,048 B
    __ubuf__ uint32_t *const sPos1     = reinterpret_cast<__ubuf__ uint32_t *>(15616U);  //  2,048 B
    __ubuf__ uint32_t *const invPerm   = reinterpret_cast<__ubuf__ uint32_t *>(17664U);  //  2,048 B
    __ubuf__ float    *const scoreF32  = reinterpret_cast<__ubuf__ float    *>(19712U);  //  2,048 B
    __ubuf__ float    *const propA     = reinterpret_cast<__ubuf__ float    *>(21760U);  //  4,096 B
    __ubuf__ float    *const propB     = reinterpret_cast<__ubuf__ float    *>(25856U);  //  4,096 B
    __ubuf__ uint32_t *const sortedRow = reinterpret_cast<__ubuf__ uint32_t *>(29952U);  //  2,048 B
    __ubuf__ uint32_t *const evenR     = reinterpret_cast<__ubuf__ uint32_t *>(32000U);  //  1,024 B
    __ubuf__ uint32_t *const oddR      = reinterpret_cast<__ubuf__ uint32_t *>(33024U);  //  1,024 B
    __ubuf__ uint32_t *const exp0      = reinterpret_cast<__ubuf__ uint32_t *>(34048U);  //  7,168 B (28 x 256B)
    __ubuf__ uint32_t *const exp1      = reinterpret_cast<__ubuf__ uint32_t *>(21760U);  //  aliases propA+propB (8,192 B!)
    __ubuf__ uint8_t  *const sBuf0     = reinterpret_cast<__ubuf__ uint8_t  *>(41216U);  // 57,504 B (448*128 + 160)
    __ubuf__ uint8_t  *const outBuf0   = reinterpret_cast<__ubuf__ uint8_t  *>(98720U);  // 57,344 B (448*128)
    __ubuf__ uint8_t  *const sBuf1     = reinterpret_cast<__ubuf__ uint8_t  *>(156064U); // 16,544 B (128*128 + 160)
    __ubuf__ uint8_t  *const outBuf1   = reinterpret_cast<__ubuf__ uint8_t  *>(172608U); // 16,384 B (128*128, end=188,992!)

    if (evenRows > 0U) {
        __gm__ int32_t *const loadGm = idxBaseGm + startRow;
        if ((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL && ((evenRows & 7U) == 0U)) {
            copy_gm_to_ubuf(rawIdx, loadGm, 0, 1, static_cast<uint16_t>(evenRows >> 3), 0, 0);
        } else {
            CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), loadGm, evenRows);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 0)  = 0x0000002000000000ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 2)  = 0x0000006000000040ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 4)  = 0x0000002000000000ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ramp128 + 6)  = 0x0000006000000040ULL;

        *reinterpret_cast<__ubuf__ uint64_t *>(posU32 + 0)   = 0x0000000100000000ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(posU32 + 2)   = 0x0000000300000002ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(posU32 + 4)   = 0x0000000500000004ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(posU32 + 6)   = 0x0000000700000006ULL;

        *reinterpret_cast<__ubuf__ uint64_t *>(ubOffU32 + 0) = 0x0000000000000080ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ubOffU32 + 2) = 0x0000010000000180ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ubOffU32 + 4) = 0x0000020000000280ULL;
        *reinterpret_cast<__ubuf__ uint64_t *>(ubOffU32 + 6) = 0x0000030000000380ULL;

        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);

        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 8),    reinterpret_cast<__ubuf__ int32_t *>(posU32),   8,    1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 16),   reinterpret_cast<__ubuf__ int32_t *>(posU32),   16,   1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 24),   reinterpret_cast<__ubuf__ int32_t *>(posU32),   24,   1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 8),  reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 1024, 1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 16), reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 2048, 1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 24), reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 3072, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 32),   reinterpret_cast<__ubuf__ int32_t *>(posU32),   32,   1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 32), reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 4096, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 64),    reinterpret_cast<__ubuf__ int32_t *>(posU32),   64,    1, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 64),  reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 8192,  1, 1, 1, 8, 8);
        vsub(constKey, reinterpret_cast<__ubuf__ int32_t *>(posU32), reinterpret_cast<__ubuf__ int32_t *>(posU32), 7, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 128),   reinterpret_cast<__ubuf__ int32_t *>(posU32),   128,   2, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 128), reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 16384, 2, 1, 1, 8, 8);
        vadds(constKey, constKey, static_cast<int32_t>(0x4B000000U + 447U), 7, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 256),   reinterpret_cast<__ubuf__ int32_t *>(posU32),   256,   3, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 256), reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 32768, 3, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        const event_t mteEv[2]  = {EVENT_ID0, EVENT_ID1};
        const event_t sEv[2]    = {EVENT_ID0, EVENT_ID1};
        const event_t freeEv[2] = {EVENT_ID1, EVENT_ID2};
        const event_t outEv[2]  = {EVENT_ID4, EVENT_ID5};
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);

        uint32_t curOff = 0U;
        uint32_t curB   = 0U;
        uint32_t nxtOff = 0U;
        uint32_t mSlot  = (evenRows > CAP0) ? 0U : 1U;  // >448: start on slot 1 (128), then slot 0 (448), then slot 1 (tail)!
        uint32_t nxtB   = (evenRows > CAP0) ? CAP1 : evenRows;
        uint32_t step   = 0U;

        #pragma clang loop unroll(disable)
        while (curB > 0U || nxtB > 0U) {
            const uint32_t nxtMSlot = mSlot ^ 1U;
            __ubuf__ uint32_t *const curMin = (mSlot == 0U) ? minOff0 : minOff1;
            __ubuf__ uint32_t *const curGap = (mSlot == 0U) ? blkGap0 : blkGap1;
            __ubuf__ uint32_t *const curPos = (mSlot == 0U) ? sPos0   : sPos1;
            __ubuf__ uint8_t  *const curSB  = (mSlot == 0U) ? sBuf0   : sBuf1;
            __ubuf__ uint8_t  *const curOB  = (mSlot == 0U) ? outBuf0 : outBuf1;

            // Enqueue Sort1(nxtB) + Sort2(curB) on PIPE_V BEFORE Emit(curB) so PIPE_V runs
            // 100% in parallel while PIPE_S issues EmitSortedStaggeredV4(curB) onto MTE2!
            #pragma clang loop unroll(disable)
            for (uint32_t sp = 0U; sp < 2U; ++sp) {
                const uint32_t nRows = (sp == 0U) ? nxtB : curB;
                if (nRows == 0U) {
                    continue;
                }
                const uint32_t nPairs = nRows >> 1;
                const uint32_t pad32  = (nRows + 31U) & ~31U;
                const uint32_t nBlk   = pad32 >> 5;
                const uint8_t  eRpts  = static_cast<uint8_t>((pad32 + 63U) >> 6);
                __ubuf__ uint32_t *valIn = posU32;

                set_mask_norm();
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                if (sp == 0U) {
                    wait_flag(PIPE_S, PIPE_V, freeEv[nxtMSlot]);
                    const uint32_t full64 = nRows >> 6;
                    const uint32_t rem64  = nRows & 63U;
                    if (rem64 != 0U) {
                        vsub(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
                             reinterpret_cast<__ubuf__ int32_t *>(posU32),
                             reinterpret_cast<__ubuf__ int32_t *>(posU32), eRpts, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    if (full64 > 0U) {
                        vadds(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
                              reinterpret_cast<__ubuf__ int32_t *>(rawIdx + nxtOff),
                              static_cast<int32_t>(0x4B000000U), static_cast<uint8_t>(full64), 1, 1, 8, 8);
                    }
                    if (rem64 > 0U) {
                        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
                        vadds(reinterpret_cast<__ubuf__ int32_t *>(scoreF32) + (full64 << 6),
                              reinterpret_cast<__ubuf__ int32_t *>(rawIdx + nxtOff) + (full64 << 6),
                              static_cast<int32_t>(0x4B000000U), 1, 1, 1, 8, 8);
                        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    }
                    pipe_barrier(PIPE_V);
                } else {
                    valIn = ubOffU32;
                    vsub(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
                         constKey, reinterpret_cast<__ubuf__ int32_t *>(curPos), eRpts, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }

                __ubuf__ float *finalProp = SortProps512(propA, propB, scoreF32, valIn, nBlk);

                if (sp == 0U) {
                    __ubuf__ uint32_t *const nxtMin = (nxtMSlot == 0U) ? minOff0 : minOff1;
                    __ubuf__ uint32_t *const nxtGap = (nxtMSlot == 0U) ? blkGap0 : blkGap1;
                    __ubuf__ uint32_t *const nxtPos = (nxtMSlot == 0U) ? sPos0   : sPos1;
                    const uint8_t pRpts = static_cast<uint8_t>((nPairs + 63U) >> 6);

                    set_mask_count();
                    set_vector_mask(0ULL, static_cast<uint64_t>(pad32 * 2U));
                    vreducev2(sortedRow, reinterpret_cast<__ubuf__ uint32_t *>(finalProp),
                              reinterpret_cast<__ubuf__ uint32_t *>(finalProp), 1, 1, 1, 8, 8);
                    vreducev2(nxtPos, reinterpret_cast<__ubuf__ uint32_t *>(finalProp),
                              reinterpret_cast<__ubuf__ uint32_t *>(finalProp), 1, 1, 2, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, static_cast<uint64_t>(nRows));
                    vreducev2(evenR, sortedRow, sortedRow, 1, 1, 1, 8, 8);
                    vreducev2(oddR,  sortedRow, sortedRow, 1, 1, 2, 8, 8);
                    pipe_barrier(PIPE_V);

                    set_mask_norm();
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vsub(reinterpret_cast<__ubuf__ int32_t *>(nxtGap),
                         reinterpret_cast<__ubuf__ int32_t *>(evenR),
                         reinterpret_cast<__ubuf__ int32_t *>(oddR), pRpts, 1, 1, 1, 8, 8, 8);
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(nxtMin),
                          reinterpret_cast<__ubuf__ int32_t *>(oddR),
                          -static_cast<int32_t>(0x4B000000U), pRpts, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vshl(nxtGap, nxtGap, 2U, pRpts, 1, 1, 8, 8);
                    vshl(nxtMin, nxtMin, 7U, pRpts, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(nxtGap),
                          reinterpret_cast<__ubuf__ int32_t *>(nxtGap), -4, pRpts, 1, 1, 8, 8);
                    set_flag(PIPE_V, PIPE_S, sEv[nxtMSlot]);
                } else {
                    const uint8_t brcbRpt = static_cast<uint8_t>((nPairs + 7U) >> 3);
                    set_mask_count();
                    set_vector_mask(0ULL, static_cast<uint64_t>(nRows * 2U));
                    vreducev2(invPerm, reinterpret_cast<__ubuf__ uint32_t *>(finalProp),
                              reinterpret_cast<__ubuf__ uint32_t *>(finalProp), 1, 1, 2, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, static_cast<uint64_t>(nRows));
                    vreducev2(evenR, invPerm, invPerm, 1, 1, 1, 8, 8);
                    vreducev2(oddR,  invPerm, invPerm, 1, 1, 2, 8, 8);
                    pipe_barrier(PIPE_V);

                    set_mask_norm();
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vbrcb(exp0, evenR, 1, 8, brcbRpt);
                    vbrcb(exp1, oddR,  1, 8, brcbRpt);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
                    vadds(reinterpret_cast<__ubuf__ int32_t *>(exp0),
                          reinterpret_cast<__ubuf__ int32_t *>(exp1), 0, brcbRpt, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                    vadd(reinterpret_cast<__ubuf__ int32_t *>(exp0),
                         reinterpret_cast<__ubuf__ int32_t *>(exp0), ramp128, brcbRpt, 1, 1, 0, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                }
            }

            if (curB > 0U) {
                const uint32_t curPairs = curB >> 1;
                wait_flag(PIPE_V, PIPE_S, sEv[mSlot]);
                wait_flag(PIPE_V, PIPE_MTE2, mteEv[mSlot]);
                uint32_t startP = 0U;
                if (curPairs == 224U) {
                    startP = ((cid * 7U + step * 11U) & 124U) + (((cid ^ step) & 1U) ? 96U : 0U);
                } else if (curPairs >= 64U) {
                    startP = (cid * 11U + step * 7U) & 60U;
                } else if (curPairs >= 32U) {
                    startP = (cid * 11U + step * 7U) & 28U;
                }
                EmitSortedStaggeredV4(curSB, srcBase, curMin, curGap, curPairs, startP);
                set_flag(PIPE_S, PIPE_V, freeEv[mSlot]);
                set_flag(PIPE_MTE2, PIPE_V, mteEv[mSlot]);
                wait_flag(PIPE_MTE2, PIPE_V, mteEv[mSlot]);
                wait_flag(PIPE_MTE3, PIPE_V, outEv[mSlot]);
                vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(curOB), exp0,
                         static_cast<uint32_t>(reinterpret_cast<uint64_t>(curSB)), 8, 1, static_cast<uint8_t>(curPairs));
                set_flag(PIPE_V, PIPE_MTE2, mteEv[mSlot]);
                set_flag(PIPE_V, PIPE_MTE3, outEv[mSlot]);
                wait_flag(PIPE_V, PIPE_MTE3, outEv[mSlot]);
                copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(curOff)) << 7),
                                curOB, 0, 1, static_cast<uint16_t>(curB << 2), 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, outEv[mSlot]);
            }

            curOff = nxtOff;
            curB   = nxtB;
            mSlot  = nxtMSlot;
            nxtOff += nxtB;
            uint32_t leftNxt = evenRows - nxtOff;
            uint32_t nxtCap  = (mSlot == 0U) ? CAP1 : CAP0;
            nxtB = (leftNxt > nxtCap) ? nxtCap : leftNxt;
            ++step;
        }

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    }

    if (hasTailRow) {
        pipe_barrier(PIPE_ALL);
        uint64_t rLast = static_cast<uint32_t>(idxBaseGm[startRow + static_cast<uint64_t>(evenRows)]);
        copy_gm_to_ubuf(sBuf1, srcBase + (rLast << 7), 0, 1, 4, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(evenRows)) << 7), sBuf1, 0, 1, 4, 0, 0);
    }
}

}  // namespace gather_med128_v4
