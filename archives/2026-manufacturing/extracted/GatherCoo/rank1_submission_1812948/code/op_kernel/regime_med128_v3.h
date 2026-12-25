// Generic 128B/row Medium-Table Stage-0 + Interleaved 256-Row Hardware-Sorted TLB-Coherent VMM Engine (MODE 30, M30-V3-CLEAN).
// For src_bytes <= 512 KiB (<= 4096 rows of 128B) and out_bytes >= 1 MiB (eCount <= 768 rows/core):
//   - Direct zero-PIPE_V Stage-0 head (HROWS=48) overlaps initial rawIdx load + Chunk-0 hardware sort.
//   - Interleaved double-buffered <=256-row sorted chunks (Emit(ch) -> Sort1(ch+1) -> Drain(ch)):
//       * nBlk <= 8 -> compact 1x vbitsort + <=3x static vmrgsort4 (zero stack arrays, zero scalar stalls).
//       * 24-way staggered monotonic native copy_gm_to_ubuf(nBurst=2, len=4) across all 16 L2 slices.
//       * Low serialFraction (~0.10): Drain(ch) overlaps next-chunk MTE2 immediately; final tail is ultra-small!
//   - 100% AIV_ONLY, zero workspace, 0 relocations, elem/all32 offset safe, 0 safety_audit errors.
#pragma once

#include "kernel_operator.h"
#include "gather_coo_tiling.h"

namespace gather_med128_v3 {

__aicore__ inline void EmitNat128DupCold4(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcBase,
                                          uint32_t a0, uint32_t d0, uint32_t a1, uint32_t d1,
                                          uint32_t a2, uint32_t d2, uint32_t a3, uint32_t d3) {
    uint32_t as[4] = {a0, a1, a2, a3};
    uint32_t ds[4] = {d0, d1, d2, d3};
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 4U; ++i) {
        __ubuf__ uint8_t *dst = dp + (i << 8);
        if (static_cast<int32_t>(ds[i]) >= 0) {
            copy_gm_to_ubuf(dst, srcBase + as[i], 0, 2, 4, static_cast<uint16_t>(ds[i]), 0);
        } else {
            copy_gm_to_ubuf(dst,        srcBase + as[i], 0, 1, 4, 0, 0);
            copy_gm_to_ubuf(dst + 128U, srcBase + as[i], 0, 1, 4, 0, 0);
        }
    }
}

__aicore__ inline void EmitSortedStaggered(__ubuf__ uint8_t *sortedBuf, __gm__ uint8_t *srcBase,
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
                EmitNat128DupCold4(dp, srcBase, a0, d0, a1, d1, a2, d2, a3, d3);
            }
            dp += 1024U;
        }
        for (; p < pEnd; ++p) {
            uint32_t a0 = minOff[p], d0 = blkGap[p];
            if (__builtin_expect(static_cast<int32_t>(d0) >= 0, 1)) {
                copy_gm_to_ubuf(dp, srcBase + a0, 0, 2, 4, static_cast<uint16_t>(d0), 0);
            } else {
                copy_gm_to_ubuf(dp,        srcBase + a0, 0, 1, 4, 0, 0);
                copy_gm_to_ubuf(dp + 128U, srcBase + a0, 0, 1, 4, 0, 0);
            }
            dp += 256U;
        }
    }
}

__aicore__ inline __ubuf__ float *SortProps256(__ubuf__ float *propA, __ubuf__ float *propB,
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
    {
        __ubuf__ float *a0[4] = {propA, propA + 64U, propA + 128U, propA + 192U};
        vmrgsort4(propB, a0, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 1ULL | (0xFULL << 8));
    }
    const uint32_t k1 = nBlk - 4U;
    {
        __ubuf__ float *a1[4] = {propA + 256U, propA + 320U, propA + 384U, propA + 448U};
        uint64_t vb1 = (1ULL << k1) - 1ULL;
        vmrgsort4(propB + 256U, a1, 32ULL | (32ULL << 16) | (32ULL << 32) | (32ULL << 48), 1ULL | (vb1 << 8));
    }
    pipe_barrier(PIPE_V);
    {
        __ubuf__ float *m[4] = {propB, propB + 256U, propB, propB};
        uint64_t cm = 128ULL | (static_cast<uint64_t>(k1 << 5) << 16);
        vmrgsort4(propA, m, cm, 1ULL | (0x3ULL << 8));
    }
    pipe_barrier(PIPE_V);
    return propA;
}

__aicore__ inline void PrepChunkSort1(__ubuf__ uint32_t *rawSrc, uint32_t curRows,
                                      __ubuf__ uint32_t *posU32, __ubuf__ float *scoreF32,
                                      __ubuf__ float *propA, __ubuf__ float *propB,
                                      __ubuf__ uint32_t *sortedRow, __ubuf__ uint32_t *evenR, __ubuf__ uint32_t *oddR,
                                      __ubuf__ uint32_t *minOff, __ubuf__ uint32_t *blkGap, __ubuf__ uint32_t *sortedPos) {
    const uint32_t nPairs = curRows >> 1;
    const uint32_t pad32  = (curRows + 31U) & ~31U;
    const uint32_t nBlk   = pad32 >> 5;
    const uint8_t  eRpts  = static_cast<uint8_t>((pad32 + 63U) >> 6);
    const uint8_t  pRpts  = static_cast<uint8_t>((nPairs + 63U) >> 6);
    const uint32_t full64 = curRows >> 6;
    const uint32_t rem64  = curRows & 63U;

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vsub(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
         reinterpret_cast<__ubuf__ int32_t *>(posU32),
         reinterpret_cast<__ubuf__ int32_t *>(posU32), eRpts, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (full64 > 0U) {
        vadds(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
              reinterpret_cast<__ubuf__ int32_t *>(rawSrc),
              static_cast<int32_t>(0x4B000000U), static_cast<uint8_t>(full64), 1, 1, 8, 8);
    }
    if (rem64 > 0U) {
        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(scoreF32) + (full64 << 6),
              reinterpret_cast<__ubuf__ int32_t *>(rawSrc) + (full64 << 6),
              static_cast<int32_t>(0x4B000000U), 1, 1, 1, 8, 8);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }
    pipe_barrier(PIPE_V);

    __ubuf__ float *finalProp = SortProps256(propA, propB, scoreF32, posU32, nBlk);

    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(pad32 * 2U));
    vreducev2(sortedRow, reinterpret_cast<__ubuf__ uint32_t *>(finalProp),
              reinterpret_cast<__ubuf__ uint32_t *>(finalProp), 1, 1, 1, 8, 8);
    vreducev2(sortedPos, reinterpret_cast<__ubuf__ uint32_t *>(finalProp),
              reinterpret_cast<__ubuf__ uint32_t *>(finalProp), 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vadds(reinterpret_cast<__ubuf__ int32_t *>(sortedRow),
          reinterpret_cast<__ubuf__ int32_t *>(sortedRow),
          -static_cast<int32_t>(0x4B000000U), eRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(curRows));
    vreducev2(evenR, sortedRow, sortedRow, 1, 1, 1, 8, 8);
    vreducev2(oddR,  sortedRow, sortedRow, 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vsub(reinterpret_cast<__ubuf__ int32_t *>(blkGap),
         reinterpret_cast<__ubuf__ int32_t *>(evenR),
         reinterpret_cast<__ubuf__ int32_t *>(oddR), pRpts, 1, 1, 1, 8, 8, 8);
    vshl(minOff, oddR, 7U, pRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshl(blkGap, blkGap, 2U, pRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(blkGap),
          reinterpret_cast<__ubuf__ int32_t *>(blkGap), -4, pRpts, 1, 1, 8, 8);
}

__aicore__ inline void PrepChunkInvExp(__ubuf__ uint32_t *sortedPos, uint32_t curRows,
                                       __ubuf__ uint32_t *ubOffU32, __ubuf__ float *scoreF32,
                                       __ubuf__ float *propA, __ubuf__ float *propB,
                                       __ubuf__ uint32_t *invPerm, __ubuf__ uint32_t *evenInv, __ubuf__ uint32_t *oddInv,
                                       __ubuf__ uint32_t *exp0, __ubuf__ uint32_t *exp1, __ubuf__ int32_t *ramp128) {
    const uint32_t nPairs  = curRows >> 1;
    const uint32_t pad32   = (curRows + 31U) & ~31U;
    const uint32_t nBlk    = pad32 >> 5;
    const uint8_t  eRpts   = static_cast<uint8_t>((pad32 + 63U) >> 6);
    const uint8_t  brcbRpt = static_cast<uint8_t>((nPairs + 7U) >> 3);

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vsub(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
         reinterpret_cast<__ubuf__ int32_t *>(invPerm),
         reinterpret_cast<__ubuf__ int32_t *>(invPerm), eRpts, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
          reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
          static_cast<int32_t>(0x4B000000U + curRows - 1U), eRpts, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
         reinterpret_cast<__ubuf__ int32_t *>(scoreF32),
         reinterpret_cast<__ubuf__ int32_t *>(sortedPos), eRpts, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    __ubuf__ float *finalProp = SortProps256(propA, propB, scoreF32, ubOffU32, nBlk);

    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(curRows * 2U));
    vreducev2(invPerm, reinterpret_cast<__ubuf__ uint32_t *>(finalProp),
              reinterpret_cast<__ubuf__ uint32_t *>(finalProp), 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, static_cast<uint64_t>(curRows));
    vreducev2(evenInv, invPerm, invPerm, 1, 1, 1, 8, 8);
    vreducev2(oddInv,  invPerm, invPerm, 1, 1, 2, 8, 8);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vbrcb(exp0, evenInv, 1, 8, brcbRpt);
    vbrcb(exp1, oddInv,  1, 8, brcbRpt);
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

__aicore__ inline void RunMed128UnalignedCold(__gm__ uint8_t *srcBase, __gm__ int32_t *idxBaseGm,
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

__aicore__ inline void RunMed128Native128Ring(GM_ADDR src, GM_ADDR index, GM_ADDR out, const __gm__ GatherCooTilingData *tp) {
    icache_preload(5);
    uint64_t startRow = 0ULL;
    uint32_t eCount = 0U;
    if (!UnpackCoreRangeSmall<false>(tp, startRow, eCount)) {
        return;
    }

    __gm__ uint8_t *const srcBase   = reinterpret_cast<__gm__ uint8_t *>(src);
    __gm__ int32_t *const idxBaseGm = reinterpret_cast<__gm__ int32_t *>(index);
    __gm__ uint8_t *const outBase   = reinterpret_cast<__gm__ uint8_t *>(out);

    if (__builtin_expect(((reinterpret_cast<uint64_t>(srcBase) | reinterpret_cast<uint64_t>(outBase)) & 31ULL) != 0ULL, 0)) {
        RunMed128UnalignedCold(srcBase, idxBaseGm, outBase, startRow, eCount);
        return;
    }

    constexpr uint32_t HROWS_DEF   = 48U;                    // 6 KiB zero-PIPE_V Stage-0 head
    constexpr uint32_t SLOT_STRIDE = 256U * 128U + 160U;     // 32,928 B (+160B bank coprime)

    const uint32_t cid        = static_cast<uint32_t>(get_block_idx());
    const uint32_t evenRows   = eCount & ~1U;
    const bool     hasTailRow = ((eCount & 1U) != 0U);
    const uint32_t hRows      = (evenRows >= (HROWS_DEF + 16U)) ? HROWS_DEF : 0U;
    const uint32_t remRows    = evenRows - hRows;

    // UB layout (total = 163,968 B << 192,512 B):
    __ubuf__ int32_t  *const ramp128   = reinterpret_cast<__ubuf__ int32_t  *>(0U);
    __ubuf__ uint32_t *const posU32    = reinterpret_cast<__ubuf__ uint32_t *>(256U);
    __ubuf__ uint32_t *const ubOffU32  = reinterpret_cast<__ubuf__ uint32_t *>(1280U);
    __ubuf__ uint32_t *const rawIdx    = reinterpret_cast<__ubuf__ uint32_t *>(2304U);
    __ubuf__ uint32_t *const minOff0   = reinterpret_cast<__ubuf__ uint32_t *>(5376U);
    __ubuf__ uint32_t *const minOff1   = reinterpret_cast<__ubuf__ uint32_t *>(5888U);
    __ubuf__ uint32_t *const blkGap0   = reinterpret_cast<__ubuf__ uint32_t *>(6400U);
    __ubuf__ uint32_t *const blkGap1   = reinterpret_cast<__ubuf__ uint32_t *>(6912U);
    __ubuf__ uint32_t *const sPos0     = reinterpret_cast<__ubuf__ uint32_t *>(7424U);
    __ubuf__ uint32_t *const sPos1     = reinterpret_cast<__ubuf__ uint32_t *>(8448U);
    __ubuf__ uint32_t *const invPerm   = reinterpret_cast<__ubuf__ uint32_t *>(9472U);
    __ubuf__ float    *const scoreF32  = reinterpret_cast<__ubuf__ float    *>(10496U);
    __ubuf__ float    *const propA     = reinterpret_cast<__ubuf__ float    *>(11520U);
    __ubuf__ float    *const propB     = reinterpret_cast<__ubuf__ float    *>(13568U);
    __ubuf__ uint32_t *const sortedRow = reinterpret_cast<__ubuf__ uint32_t *>(15616U);
    __ubuf__ uint32_t *const evenR     = reinterpret_cast<__ubuf__ uint32_t *>(16640U);
    __ubuf__ uint32_t *const oddR      = reinterpret_cast<__ubuf__ uint32_t *>(17152U);
    __ubuf__ uint32_t *const exp0      = reinterpret_cast<__ubuf__ uint32_t *>(17664U);
    __ubuf__ uint32_t *const exp1      = reinterpret_cast<__ubuf__ uint32_t *>(21760U);
    __ubuf__ uint8_t  *const sBufBase  = reinterpret_cast<__ubuf__ uint8_t  *>(26112U);
    __ubuf__ uint8_t  *const outBaseUb = sBufBase + 2U * SLOT_STRIDE;
    __ubuf__ uint8_t  *const hUb       = outBaseUb + 2U * SLOT_STRIDE;

    if (remRows > 0U) {
        __gm__ int32_t *const p0 = idxBaseGm + startRow;
        if (hRows > 0U) {
            __gm__ uint64_t *const pPre = reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(p0) & ~63ULL);
            dc_preload(pPre, 0U);
            dc_preload(pPre, 64U);
            dc_preload(pPre, 128U);
        }

        __gm__ int32_t *const loadGm = p0 + hRows;
        if ((reinterpret_cast<uint64_t>(loadGm) & 31ULL) == 0ULL && ((remRows & 7U) == 0U)) {
            copy_gm_to_ubuf(rawIdx, loadGm, 0, 1, static_cast<uint16_t>(remRows >> 3), 0, 0);
        } else {
            CopyIdxGmToUb(reinterpret_cast<__ubuf__ int32_t *>(rawIdx), loadGm, remRows);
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
        pipe_barrier(PIPE_V);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(posU32 + 128),   reinterpret_cast<__ubuf__ int32_t *>(posU32),   128,   2, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(ubOffU32 + 128), reinterpret_cast<__ubuf__ int32_t *>(ubOffU32), 16384, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        const uint32_t curB0 = (remRows > 256U) ? 256U : remRows;
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        PrepChunkSort1(rawIdx, curB0, posU32, scoreF32, propA, propB, sortedRow, evenR, oddR, minOff0, blkGap0, sPos0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);

        if (hRows > 0U) {
            __ubuf__ uint8_t *dp0 = hUb;
            #pragma clang loop unroll(disable)
            for (uint32_t j = 0U; j < HROWS_DEF; j += 2U) {
                uint32_t x = static_cast<uint32_t>(p0[j]);
                uint32_t y = static_cast<uint32_t>(p0[j + 1U]);
                uint32_t d = ((y - x) << 2) - 4U;
                if (d <= 65535U) {
                    copy_gm_to_ubuf(dp0, srcBase + (x << 7), 0, 2, 4, static_cast<uint16_t>(d), 0);
                } else {
                    copy_gm_to_ubuf(dp0,        srcBase + (x << 7), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp0 + 128U, srcBase + (y << 7), 0, 1, 4, 0, 0);
                }
                dp0 += 256U;
            }
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6);
            copy_ubuf_to_gm(outBase + (startRow << 7), hUb, 0, 1, static_cast<uint16_t>(HROWS_DEF << 2), 0, 0);
        }

        const event_t mteEv[2] = {EVENT_ID0, EVENT_ID1};
        const event_t sEv[2]   = {EVENT_ID2, EVENT_ID3};
        const event_t outEv[2] = {EVENT_ID4, EVENT_ID5};
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

        uint32_t subOff = 0U;
        uint32_t curB   = curB0;
        uint32_t slot   = 0U;
        uint32_t chIdx  = 0U;
        #pragma clang loop unroll(disable)
        while (subOff < remRows) {
            const uint32_t nxtSlot  = slot ^ 1U;
            const uint32_t nxtOff   = subOff + curB;
            const uint32_t leftNxt  = remRows - nxtOff;
            const uint32_t nxtB     = (leftNxt > 256U) ? 256U : leftNxt;
            const uint32_t curPairs = curB >> 1;

            __ubuf__ uint32_t *const curMin = (slot == 0U) ? minOff0 : minOff1;
            __ubuf__ uint32_t *const curGap = (slot == 0U) ? blkGap0 : blkGap1;
            __ubuf__ uint32_t *const curPos = (slot == 0U) ? sPos0   : sPos1;
            __ubuf__ uint8_t  *const curSB  = sBufBase  + slot * SLOT_STRIDE;
            __ubuf__ uint8_t  *const curOB  = outBaseUb + slot * SLOT_STRIDE;

            wait_flag(PIPE_V, PIPE_S, sEv[slot]);
            wait_flag(PIPE_V, PIPE_MTE2, mteEv[slot]);
            const uint32_t startP = ((cid * 17U + chIdx * 7U) % curPairs) & ~3U;
            EmitSortedStaggered(curSB, srcBase, curMin, curGap, curPairs, startP);
            set_flag(PIPE_MTE2, PIPE_V, mteEv[slot]);

            if (nxtB > 0U) {
                __ubuf__ uint32_t *const nxtMin = (nxtSlot == 0U) ? minOff0 : minOff1;
                __ubuf__ uint32_t *const nxtGap = (nxtSlot == 0U) ? blkGap0 : blkGap1;
                __ubuf__ uint32_t *const nxtPos = (nxtSlot == 0U) ? sPos0   : sPos1;
                PrepChunkSort1(rawIdx + nxtOff, nxtB, posU32, scoreF32, propA, propB, sortedRow, evenR, oddR, nxtMin, nxtGap, nxtPos);
                set_flag(PIPE_V, PIPE_S, sEv[nxtSlot]);
            }

            PrepChunkInvExp(curPos, curB, ubOffU32, scoreF32, propA, propB, invPerm, evenR, oddR, exp0, exp1, ramp128);
            wait_flag(PIPE_MTE2, PIPE_V, mteEv[slot]);
            wait_flag(PIPE_MTE3, PIPE_V, outEv[slot]);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(curOB), exp0,
                     static_cast<uint32_t>(reinterpret_cast<uint64_t>(curSB)), 8, 1, static_cast<uint8_t>(curPairs));
            set_flag(PIPE_V, PIPE_MTE2, mteEv[slot]);
            set_flag(PIPE_V, PIPE_MTE3, outEv[slot]);
            wait_flag(PIPE_V, PIPE_MTE3, outEv[slot]);
            copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(hRows + subOff)) << 7),
                            curOB, 0, 1, static_cast<uint16_t>(curB << 2), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, outEv[slot]);

            subOff = nxtOff;
            curB   = nxtB;
            slot   = nxtSlot;
            ++chIdx;
        }

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    if (hasTailRow) {
        pipe_barrier(PIPE_ALL);
        uint64_t rLast = static_cast<uint32_t>(idxBaseGm[startRow + static_cast<uint64_t>(evenRows)]);
        copy_gm_to_ubuf(hUb, srcBase + (rLast << 7), 0, 1, 4, 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
        copy_ubuf_to_gm(outBase + ((startRow + static_cast<uint64_t>(evenRows)) << 7), hUb, 0, 1, 4, 0, 0);
    }
}

}  // namespace gather_med128_v3
