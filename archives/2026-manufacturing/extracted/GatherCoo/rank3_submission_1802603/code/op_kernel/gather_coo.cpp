#ifndef L2_CACHE_HINT
#define L2_CACHE_HINT 1
#endif
#include "kernel_operator.h"

namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}

#include "gather_coo_tiling.h"
#include "tiling_key_gather_coo.h"

using namespace AscendC;

template <typename T>
__aicore__ inline __gm__ T *ApplyOutL2(__gm__ T *p, bool bypass) {
    return __builtin_expect(bypass, 0) ? AscendC::L2CacheAlter(p, AscendC::CacheMode::CACHE_MODE_DISABLE) : p;
}

#ifdef __DAV_C220_VEC__

template <uint32_t N>
__aicore__ inline void WaitMte3ToMte2(uint32_t slot) {
    if (slot == 0U)      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    else if (slot == 1U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    else if constexpr (N > 2U) {
        if (slot == 2U)      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        else if (slot == 3U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        else if constexpr (N > 4U) {
            if (slot == 4U)      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            else if (slot == 5U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            else if constexpr (N > 6U) {
                if (slot == 6U) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
                else            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            }
        }
    }
}

template <uint32_t N>
__aicore__ inline void SyncMte2ToMte3(uint32_t slot) {
    if (slot == 0U)      { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0); }
    else if (slot == 1U) { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1); }
    else if constexpr (N > 2U) {
        if (slot == 2U)      { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2); }
        else if (slot == 3U) { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3); }
        else if constexpr (N > 4U) {
            if (slot == 4U)      { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID4); }
            else if (slot == 5U) { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID5); }
            else if constexpr (N > 6U) {
                if (slot == 6U) { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID6); }
                else            { set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7); wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7); }
            }
        }
    }
}

template <uint32_t N>
__aicore__ inline void SetMte3ToMte2(uint32_t slot) {
    if (slot == 0U)      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    else if (slot == 1U) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    else if constexpr (N > 2U) {
        if (slot == 2U)      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        else if (slot == 3U) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        else if constexpr (N > 4U) {
            if (slot == 4U)      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            else if (slot == 5U) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            else if constexpr (N > 6U) {
                if (slot == 6U) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
                else            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            }
        }
    }
}

__aicore__ inline void FastC1_Vgatherb_1c_NoPre(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    __ubuf__ uint32_t *srcUb = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *idxUb = reinterpret_cast<__ubuf__ uint32_t *>(4096U + 256U);
    __ubuf__ uint32_t *outUb = reinterpret_cast<__ubuf__ uint32_t *>(16384U);
    copy_gm_to_ubuf(idxUb, reinterpret_cast<__gm__ uint32_t *>(index), 0, 1, 32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(srcUb, reinterpret_cast<__gm__ uint32_t *>(src), 0, 1, 128, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    set_mask_norm(); set_vector_mask(-1, -1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(idxUb), reinterpret_cast<__ubuf__ int32_t *>(idxUb), 32, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(outUb, idxUb, 0U, 8, 1, 32);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t *>(out), outUb, 0, 1, 256, 0, 0);
}

__aicore__ inline void FastC2_4c_VcopyFast(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t rowStart = core * 32U;

    __ubuf__ uint64_t *idx64 = reinterpret_cast<__ubuf__ uint64_t *>(0U);
    __ubuf__ uint32_t *srcUb = reinterpret_cast<__ubuf__ uint32_t *>(512U);
    __ubuf__ uint32_t *outUb = reinterpret_cast<__ubuf__ uint32_t *>(65536U + 256U);

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint32_t *>(idx64),
                    reinterpret_cast<__gm__ uint32_t *>(index) + rowStart, 0, 1, 4, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(srcUb, reinterpret_cast<__gm__ uint32_t *>(src), 0, 1, 512, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_mask_norm(); set_vector_mask(-1, -1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    for (uint32_t j = 0U; j < 32U; j += 4U) {
        const uint64_t p0 = idx64[j >> 1], p1 = idx64[(j >> 1) + 1U];
        vcopy(outUb + (j + 0U) * 64U, srcUb + static_cast<uint32_t>(p0 & 0xFFFFFFFFULL) * 64U, 1, 1, 1, 8, 8);
        vcopy(outUb + (j + 1U) * 64U, srcUb + static_cast<uint32_t>(p0 >> 32) * 64U,           1, 1, 1, 8, 8);
        vcopy(outUb + (j + 2U) * 64U, srcUb + static_cast<uint32_t>(p1 & 0xFFFFFFFFULL) * 64U, 1, 1, 1, 8, 8);
        vcopy(outUb + (j + 3U) * 64U, srcUb + static_cast<uint32_t>(p1 >> 32) * 64U,           1, 1, 1, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t *>(out) + rowStart * 64U, outUb, 0, 1, 256, 0, 0);
}

__aicore__ inline void CopyPairC3LegacyNb2(__ubuf__ uint32_t *dp, __gm__ uint32_t *srcGm,
                                           uint64_t r0, uint64_t r1) {
    if (r0 < r1) {
        copy_gm_to_ubuf(dp, srcGm + r0 * 128U, 0, 2, 16, static_cast<uint16_t>((r1 - r0 - 1ULL) * 16ULL), 0);
    } else {
        copy_gm_to_ubuf(dp,        srcGm + r0 * 128U, 0, 1, 16, 0, 0);
        copy_gm_to_ubuf(dp + 128U, srcGm + r1 * 128U, 0, 1, 16, 0, 0);
    }
}

__aicore__ inline void CopyPairC4LegacyNb2(__ubuf__ uint32_t *dp, __gm__ uint32_t *srcGm,
                                           uint64_t r0, uint64_t r1) {
    const uint64_t diff = r1 - r0 - 1ULL;
    if (diff <= 16383ULL) {
        copy_gm_to_ubuf(dp, srcGm + r0 * 32U, 0, 2, 4, static_cast<uint16_t>(diff << 2), 0);
    } else {
        copy_gm_to_ubuf(dp,       srcGm + r0 * 32U, 0, 1, 4, 0, 0);
        copy_gm_to_ubuf(dp + 32U, srcGm + r1 * 32U, 0, 1, 4, 0, 0);
    }
}

__aicore__ inline void FastC3_24c_Id64_LegNb2(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    ICachePreLoad(4);
    constexpr uint32_t K_U32 = 128U;
    constexpr uint16_t BLKS_PER_ROW = 16U;
    constexpr uint32_t BATCH_ROWS = 32U;
    constexpr uint32_t SLOT_U32 = BATCH_ROWS * K_U32;
    constexpr uint32_t IDX_RES = 4096U;
    constexpr uint32_t FIRST_IDX_ELEMS = 40U;
    constexpr uint32_t NUM_SLOTS = 6U;

    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    // 8*684 + 16*682 = 16384 (all even -> id64 8B-aligned)
    const uint32_t rowStart = (core < 8U) ? (core * 684U) : (5472U + (core - 8U) * 682U);
    const uint32_t numRows  = (core < 8U) ? 684U : 682U;
    const uint32_t firstRows = 8U + (core & 3U) * 8U;

    __gm__ uint32_t *srcGm = reinterpret_cast<__gm__ uint32_t *>(src);
    __gm__ uint32_t *outPtr = reinterpret_cast<__gm__ uint32_t *>(out) + static_cast<uint64_t>(rowStart) * K_U32;
    __ubuf__ uint32_t *idxUb = reinterpret_cast<__ubuf__ uint32_t *>(0U);

    const uint32_t idxAligned = rowStart & ~7U;
    const uint32_t idxSub = rowStart - idxAligned;
    const uint32_t remIdxElems = idxSub + numRows - FIRST_IDX_ELEMS;
    __gm__ uint32_t *idxGmBase = reinterpret_cast<__gm__ uint32_t *>(index) + idxAligned;
    copy_gm_to_ubuf(idxUb, idxGmBase, 0, 1, static_cast<uint16_t>(FIRST_IDX_ELEMS / 8U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    copy_gm_to_ubuf(idxUb + FIRST_IDX_ELEMS, idxGmBase + FIRST_IDX_ELEMS, 0, 1,
                    static_cast<uint16_t>((remIdxElems * 4U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

    const __ubuf__ uint64_t *id64 = reinterpret_cast<const __ubuf__ uint64_t *>(idxUb + idxSub);
    __ubuf__ uint32_t *baseUb = reinterpret_cast<__ubuf__ uint32_t *>(IDX_RES);
    __ubuf__ uint32_t *dst = baseUb;
    // Small-tail 2KB drain on C3: reserve final 12 rows as 8 + 4 (2KB tail vs 16KB tail!)
    const uint32_t bodyEnd = numRows - 12U;
    const uint32_t bodyTiles = 1U + (bodyEnd - firstRows + BATCH_ROWS - 1U) / BATCH_ROWS;
    const uint32_t totalTiles = bodyTiles + 2U;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

    uint32_t slot = 0U, absRow = 0U;
    for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
        if (ti == 1U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        uint32_t curBatch;
        if (ti == 0U) curBatch = firstRows;
        else if (ti < bodyTiles) { const uint32_t left = bodyEnd - absRow; curBatch = (left < BATCH_ROWS) ? left : BATCH_ROWS; }
        else if (ti == bodyTiles) curBatch = 8U;
        else curBatch = 4U;
        if (ti >= NUM_SLOTS) WaitMte3ToMte2<NUM_SLOTS>(slot);
        const __ubuf__ uint64_t *ip = id64 + (absRow >> 1);
        __ubuf__ uint32_t *dp = dst;
        uint32_t rem = curBatch;
        while (rem >= 8U) {
            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
            CopyPairC3LegacyNb2(dp + 0U * K_U32, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32);
            CopyPairC3LegacyNb2(dp + 2U * K_U32, srcGm, p1 & 0xFFFFFFFFULL, p1 >> 32);
            CopyPairC3LegacyNb2(dp + 4U * K_U32, srcGm, p2 & 0xFFFFFFFFULL, p2 >> 32);
            CopyPairC3LegacyNb2(dp + 6U * K_U32, srcGm, p3 & 0xFFFFFFFFULL, p3 >> 32);
            ip += 4U; dp += 8U * K_U32; rem -= 8U;
        }
        while (rem >= 2U) {
            const uint64_t p0 = ip[0];
            CopyPairC3LegacyNb2(dp, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32);
            ip += 1U; dp += 2U * K_U32; rem -= 2U;
        }
        SyncMte2ToMte3<NUM_SLOTS>(slot);
        copy_ubuf_to_gm(outPtr + static_cast<uint64_t>(absRow) * K_U32, dst, 0, 1,
                        static_cast<uint16_t>(curBatch * BLKS_PER_ROW), 0, 0);
        if (ti + NUM_SLOTS < totalTiles) SetMte3ToMte2<NUM_SLOTS>(slot);
        absRow += curBatch;
        if (slot == 5U) { slot = 0U; dst = baseUb; } else { ++slot; dst += SLOT_U32; }
    }
}

__aicore__ inline void FastC4_LegacyNb2_20c(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    ICachePreLoad(2);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    // 4 * 208 + 16 * 204 = 4096 (all multiples of 4 -> idxSub in {0, 4} -> id64 8B-aligned!)
    const uint32_t rowStart = (core < 4U) ? (core * 208U) : (832U + (core - 4U) * 204U);
    const uint32_t numRows  = (core < 4U) ? 208U : 204U;
    __gm__ uint32_t *srcGm = reinterpret_cast<__gm__ uint32_t *>(src);
    __gm__ uint32_t *outGm = reinterpret_cast<__gm__ uint32_t *>(out) + static_cast<uint64_t>(rowStart) * 32U;
    __ubuf__ uint32_t *idxUb = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *outUb = reinterpret_cast<__ubuf__ uint32_t *>(4096U);

    constexpr uint32_t FIRST_IDX = 32U;
    const uint32_t idxAligned = rowStart & ~7U;
    const uint32_t idxSub = rowStart - idxAligned;
    const uint32_t remElems = idxSub + numRows - FIRST_IDX;
    const uint16_t remBlks = static_cast<uint16_t>((remElems * 4U + 31U) / 32U);
    __gm__ uint32_t *idxGmBase = reinterpret_cast<__gm__ uint32_t *>(index) + idxAligned;
    copy_gm_to_ubuf(idxUb, idxGmBase, 0, 1, static_cast<uint16_t>(FIRST_IDX / 8U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    copy_gm_to_ubuf(idxUb + FIRST_IDX, idxGmBase + FIRST_IDX, 0, 1, remBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

    const __ubuf__ uint64_t *id64 = reinterpret_cast<const __ubuf__ uint64_t *>(idxUb + idxSub);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    for (uint32_t t = 0U; t < 4U; ++t) {
        if (t == 1U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        const uint32_t lo = (t == 0U) ? 0U : ((t == 1U) ? 16U : ((t == 2U) ? 76U : 188U));
        const uint32_t hi = (t == 0U) ? 16U : ((t == 1U) ? 76U : ((t == 2U) ? 188U : numRows));
        uint32_t rem = hi - lo;
        const __ubuf__ uint64_t *ip = id64 + (lo >> 1);
        __ubuf__ uint32_t *dp = outUb + lo * 32U;
        while (rem >= 8U) {
            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
            CopyPairC4LegacyNb2(dp + 0U * 32U, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32);
            CopyPairC4LegacyNb2(dp + 2U * 32U, srcGm, p1 & 0xFFFFFFFFULL, p1 >> 32);
            CopyPairC4LegacyNb2(dp + 4U * 32U, srcGm, p2 & 0xFFFFFFFFULL, p2 >> 32);
            CopyPairC4LegacyNb2(dp + 6U * 32U, srcGm, p3 & 0xFFFFFFFFULL, p3 >> 32);
            ip += 4U; dp += 256U; rem -= 8U;
        }
        while (rem >= 4U) {
            const uint64_t p0 = ip[0], p1 = ip[1];
            CopyPairC4LegacyNb2(dp + 0U * 32U, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32);
            CopyPairC4LegacyNb2(dp + 2U * 32U, srcGm, p1 & 0xFFFFFFFFULL, p1 >> 32);
            ip += 2U; dp += 128U; rem -= 4U;
        }
        SyncMte2ToMte3<4U>(t);
        copy_ubuf_to_gm(outGm + lo * 32U, outUb + lo * 32U, 0, 1, static_cast<uint16_t>((hi - lo) * 4U), 0, 0);
    }
}

__aicore__ inline void CopyPairC5DupNb2(__ubuf__ uint32_t *dst, uint32_t o, __gm__ uint32_t *srcGm,
                                        uint64_t r0, uint64_t r1,
                                        __ubuf__ uint16_t *dupUb, uint32_t &nDup) {
    __ubuf__ uint32_t *dp = dst + o;
    if (r0 == r1) {
        copy_gm_to_ubuf(dp, srcGm + r0 * 32U, 0, 1, 4, 0, 0);
        dupUb[nDup++] = static_cast<uint16_t>(o);
    } else {
        const uint64_t diff = r1 - r0 - 1ULL;
        if (diff <= 16383ULL) {
            copy_gm_to_ubuf(dp, srcGm + r0 * 32U, 0, 2, 4, static_cast<uint16_t>(diff << 2), 0);
        } else {
            copy_gm_to_ubuf(dp,       srcGm + r0 * 32U, 0, 1, 4, 0, 0);
            copy_gm_to_ubuf(dp + 32U, srcGm + r1 * 32U, 0, 1, 4, 0, 0);
        }
    }
}

template <uint32_t NUM_TILES>
__aicore__ inline void FastC5_Aiv_4s320_V147(GM_ADDR src, GM_ADDR index, GM_ADDR out, GM_ADDR workspace) {
    (void)workspace;
    ICachePreLoad(4);
    constexpr uint32_t aicRows = NUM_TILES * 128U;
    constexpr uint32_t aicBase = 200000U - 16U * aicRows;
    constexpr uint32_t aivLo = ((aicBase / 32U) & ~3U);
    constexpr uint32_t aivHi = aivLo + 4U;
    constexpr uint32_t nHi   = (aicBase - 32U * aivLo) / 4U;
    static_assert(nHi * aivHi + (32U - nHi) * aivLo == aicBase, "AIV split mismatch");

    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t rowStart = (aivIdx < nHi) ? (aivIdx * aivHi) : (nHi * aivHi + (aivIdx - nHi) * aivLo);
    const uint32_t numRows  = (aivIdx < nHi) ? aivHi : aivLo;
    constexpr uint32_t K_U32 = 32U;
    constexpr uint32_t BATCH_ROWS = 320U;
    constexpr uint32_t SLOT_U32 = BATCH_ROWS * K_U32;
    constexpr uint32_t IDX_RES = 24576U;
    const uint32_t firstRows = 64U + (aivIdx & 3U) * 64U;
    constexpr uint32_t FIRST_IDX = 264U;

    __gm__ uint32_t *srcGm = reinterpret_cast<__gm__ uint32_t *>(src);
    __gm__ uint32_t *outGm = reinterpret_cast<__gm__ uint32_t *>(out) + static_cast<uint64_t>(rowStart) * K_U32;
    __ubuf__ uint32_t *idxUb = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    const uint32_t idxAligned = rowStart & ~7U;
    const uint32_t idxSub = rowStart - idxAligned;
    __gm__ uint32_t *idxGmBase = reinterpret_cast<__gm__ uint32_t *>(index) + idxAligned;

    __ubuf__ int8_t *iUb = reinterpret_cast<__ubuf__ int8_t *>(188416U);
    if ((aivIdx & 1U) == 0U) {
        set_mask_norm(); set_vector_mask(-1, -1);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(iUb), 0U, 4, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
    copy_gm_to_ubuf(idxUb, idxGmBase, 0, 1, static_cast<uint16_t>(FIRST_IDX / 8U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const uint32_t remIdxElems = idxSub + numRows - FIRST_IDX;
    copy_gm_to_ubuf(idxUb + FIRST_IDX, idxGmBase + FIRST_IDX, 0, 1,
                    static_cast<uint16_t>((remIdxElems * 4U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

    if ((aivIdx & 1U) == 0U) {
        const uint32_t g = aivIdx >> 1;
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t d = 0U; d < 32U; ++d) {
            iUb[(d >> 4) * 512U + (d & 15U) * 32U + d] = 1;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const uint64_t aicOutOff = static_cast<uint64_t>(aicBase + g * aicRows) * 128U;
        copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t *>(out) + aicOutOff, iUb, 0, 1, 32, 0, 0);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
    } else {
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
    }
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    __ubuf__ uint16_t *dupUb = reinterpret_cast<__ubuf__ uint16_t *>(20480U);

    const __ubuf__ uint64_t *id64 = reinterpret_cast<const __ubuf__ uint64_t *>(idxUb + idxSub);
    __ubuf__ uint32_t *baseUb = reinterpret_cast<__ubuf__ uint32_t *>(IDX_RES);
    __ubuf__ uint32_t *dst = baseUb;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

    const uint32_t bodyEnd = numRows - 96U;
    const uint32_t bodyTiles = 1U + (bodyEnd - firstRows + BATCH_ROWS - 1U) / BATCH_ROWS;
    const uint32_t totalTiles = bodyTiles + 2U;

    uint32_t slot = 0U, absRow = 0U;
    for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
        if (ti == 1U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        uint32_t curBatch;
        if (ti == 0U) curBatch = firstRows;
        else if (ti < bodyTiles) { const uint32_t left = bodyEnd - absRow; curBatch = (left < BATCH_ROWS) ? left : BATCH_ROWS; }
        else if (ti == bodyTiles) curBatch = 64U;
        else curBatch = 32U;
        if (ti >= 4U) WaitMte3ToMte2<4U>(slot);
        const __ubuf__ uint64_t *ip = id64 + (absRow >> 1);
        uint32_t o = 0U, nDup = 0U;
        uint32_t rem = curBatch;
        while (rem >= 16U) {
            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
            CopyPairC5DupNb2(dst, o + 0U  * 32U, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32, dupUb, nDup);
            CopyPairC5DupNb2(dst, o + 2U  * 32U, srcGm, p1 & 0xFFFFFFFFULL, p1 >> 32, dupUb, nDup);
            CopyPairC5DupNb2(dst, o + 4U  * 32U, srcGm, p2 & 0xFFFFFFFFULL, p2 >> 32, dupUb, nDup);
            CopyPairC5DupNb2(dst, o + 6U  * 32U, srcGm, p3 & 0xFFFFFFFFULL, p3 >> 32, dupUb, nDup);
            const uint64_t p4 = ip[4], p5 = ip[5], p6 = ip[6], p7 = ip[7];
            CopyPairC5DupNb2(dst, o + 8U  * 32U, srcGm, p4 & 0xFFFFFFFFULL, p4 >> 32, dupUb, nDup);
            CopyPairC5DupNb2(dst, o + 10U * 32U, srcGm, p5 & 0xFFFFFFFFULL, p5 >> 32, dupUb, nDup);
            CopyPairC5DupNb2(dst, o + 12U * 32U, srcGm, p6 & 0xFFFFFFFFULL, p6 >> 32, dupUb, nDup);
            CopyPairC5DupNb2(dst, o + 14U * 32U, srcGm, p7 & 0xFFFFFFFFULL, p7 >> 32, dupUb, nDup);
            ip += 8U; o += 512U; rem -= 16U;
        }
        while (rem >= 4U) {
            const uint64_t p0 = ip[0], p1 = ip[1];
            CopyPairC5DupNb2(dst, o + 0U * 32U, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32, dupUb, nDup);
            CopyPairC5DupNb2(dst, o + 2U * 32U, srcGm, p1 & 0xFFFFFFFFULL, p1 >> 32, dupUb, nDup);
            ip += 2U; o += 128U; rem -= 4U;
        }
        if (nDup != 0U) {
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            for (uint32_t k = 0U; k < nDup; ++k) {
                const uint32_t off = dupUb[k];
                vadds(reinterpret_cast<__ubuf__ int32_t *>(dst + off + 32U),
                      reinterpret_cast<__ubuf__ int32_t *>(dst + off), 0, 1, 1, 1, 8, 8);
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        }
        SyncMte2ToMte3<4U>(slot);
        copy_ubuf_to_gm(outGm + static_cast<uint64_t>(absRow) * 32U, dst, 0, 1,
                        static_cast<uint16_t>(curBatch * 4U), 0, 0);
        if (ti + 4U < totalTiles) SetMte3ToMte2<4U>(slot);
        absRow += curBatch;
        if (slot == 3U) { slot = 0U; dst = baseUb; } else { ++slot; dst += SLOT_U32; }
    }
}

__aicore__ inline void CopyPairC6Nb2(__ubuf__ uint32_t *dp, __gm__ uint32_t *srcGm,
                                     uint64_t r0, uint64_t r1) {
    const uint64_t diff = r1 - r0 - 1ULL;
    if (diff <= 2047ULL) {
        copy_gm_to_ubuf(dp, srcGm + r0 * 256U, 0, 2, 32, static_cast<uint16_t>(diff << 5), 0);
    } else {
        copy_gm_to_ubuf(dp,        srcGm + r0 * 256U, 0, 1, 32, 0, 0);
        copy_gm_to_ubuf(dp + 256U, srcGm + r1 * 256U, 0, 1, 32, 0, 0);
    }
}

// C6 (20K x 256 fp32, E=50K): exact v62 28 AIV_ONLY 4-slot straight-line NoBar (37.994 us live PB!)
__aicore__ inline void FastC6_V62_28c_4s_NoBar(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    ICachePreLoad(4);
    constexpr uint32_t K_U32 = 256U;
    constexpr uint16_t BLKS_PER_ROW = 32U;
    constexpr uint32_t BATCH_ROWS = 16U;
    constexpr uint32_t SLOT_BYTES = BATCH_ROWS * K_U32 * 4U;
    constexpr uint32_t IDX_RES = 8192U;
    constexpr uint32_t FIRST_IDX = 32U;

    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    if (core >= 28U) return;
    // Exact v62 partition of 50000 across 28 cores: 20 * 1786 + 8 * 1785 = 50000
    const uint32_t rowStart = (core < 20U) ? (core * 1786U) : (35720U + (core - 20U) * 1785U);
    const uint32_t numRows  = (core < 20U) ? 1786U : 1785U;
    const uint32_t firstRows = 4U + (core & 3U) * 4U;

    __gm__ uint32_t *srcGm = reinterpret_cast<__gm__ uint32_t *>(src);
    __gm__ uint32_t *outGm = reinterpret_cast<__gm__ uint32_t *>(out) + static_cast<uint64_t>(rowStart) * K_U32;
    __ubuf__ uint32_t *idxUb = reinterpret_cast<__ubuf__ uint32_t *>(0U);

    const uint32_t idxAligned = rowStart & ~7U;
    const uint32_t idxSub = rowStart - idxAligned;
    const uint32_t remIdxElems = idxSub + numRows - FIRST_IDX;
    __gm__ uint32_t *idxGmBase = reinterpret_cast<__gm__ uint32_t *>(index) + idxAligned;
    copy_gm_to_ubuf(idxUb, idxGmBase, 0, 1, static_cast<uint16_t>(FIRST_IDX / 8U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    copy_gm_to_ubuf(idxUb + FIRST_IDX, idxGmBase + FIRST_IDX, 0, 1,
                    static_cast<uint16_t>((remIdxElems * 4U + 31U) / 32U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

    __ubuf__ uint32_t *outUb[4] = {
        reinterpret_cast<__ubuf__ uint32_t *>(IDX_RES + 0U * SLOT_BYTES),
        reinterpret_cast<__ubuf__ uint32_t *>(IDX_RES + 1U * SLOT_BYTES),
        reinterpret_cast<__ubuf__ uint32_t *>(IDX_RES + 2U * SLOT_BYTES),
        reinterpret_cast<__ubuf__ uint32_t *>(IDX_RES + 3U * SLOT_BYTES),
    };
    const uint32_t totalTiles = 1U + (numRows - firstRows + BATCH_ROWS - 1U) / BATCH_ROWS;
    __ubuf__ uint32_t *id = idxUb + idxSub;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

    uint32_t slot = 0U;
    for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
        if (ti == 1U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        const uint32_t absRow = (ti == 0U) ? 0U : (firstRows + (ti - 1U) * BATCH_ROWS);
        const uint32_t curBatch = (ti == 0U) ? firstRows : ((numRows - absRow < BATCH_ROWS) ? (numRows - absRow) : BATCH_ROWS);
        if (ti >= 4U) WaitMte3ToMte2<4U>(slot);
        __ubuf__ uint32_t *dp = outUb[slot];
        __ubuf__ uint32_t *ip = id + absRow;
        uint32_t rem = curBatch;

        while (rem >= 16U) {
            const uint64_t r0 = ip[0],  r1 = ip[1],  r2 = ip[2],  r3 = ip[3];
            const uint64_t r4 = ip[4],  r5 = ip[5],  r6 = ip[6],  r7 = ip[7];
            copy_gm_to_ubuf(dp + 0U  * K_U32, srcGm + (r0 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 1U  * K_U32, srcGm + (r1 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 2U  * K_U32, srcGm + (r2 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 3U  * K_U32, srcGm + (r3 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 4U  * K_U32, srcGm + (r4 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 5U  * K_U32, srcGm + (r5 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 6U  * K_U32, srcGm + (r6 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 7U  * K_U32, srcGm + (r7 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            const uint64_t r8  = ip[8],  r9  = ip[9],  r10 = ip[10], r11 = ip[11];
            const uint64_t r12 = ip[12], r13 = ip[13], r14 = ip[14], r15 = ip[15];
            copy_gm_to_ubuf(dp + 8U  * K_U32, srcGm + (r8  << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 9U  * K_U32, srcGm + (r9  << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 10U * K_U32, srcGm + (r10 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 11U * K_U32, srcGm + (r11 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 12U * K_U32, srcGm + (r12 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 13U * K_U32, srcGm + (r13 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 14U * K_U32, srcGm + (r14 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            copy_gm_to_ubuf(dp + 15U * K_U32, srcGm + (r15 << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            ip += 16U; dp += 16U * K_U32; rem -= 16U;
        }
        while (rem > 0U) {
            copy_gm_to_ubuf(dp, srcGm + (static_cast<uint64_t>(*ip++) << 8), 0, 1, BLKS_PER_ROW, 0, 0);
            dp += K_U32; --rem;
        }
        SyncMte2ToMte3<4U>(slot);
        copy_ubuf_to_gm(outGm + static_cast<uint64_t>(absRow) * K_U32, outUb[slot], 0, 1,
                        static_cast<uint16_t>(curBatch * BLKS_PER_ROW), 0, 0);
        if (ti + 4U < totalTiles) SetMte3ToMte2<4U>(slot);
        slot = (slot + 1U) & 3U;
    }
}

__aicore__ inline void FastC7_128x8_B2(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t rowStart = core * 128U;

    __ubuf__ uint32_t *srcUb = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint32_t *idxUb = reinterpret_cast<__ubuf__ uint32_t *>(2048U);
    __ubuf__ int32_t *colOff = reinterpret_cast<__ubuf__ int32_t *>(3584U + 256U);
    __ubuf__ int32_t *expMap = reinterpret_cast<__ubuf__ int32_t *>(4096U);
    __ubuf__ uint32_t *expIdx = reinterpret_cast<__ubuf__ uint32_t *>(65536U);
    __ubuf__ uint32_t *offUb = reinterpret_cast<__ubuf__ uint32_t *>(73728U + 256U);
    __ubuf__ uint32_t *outUb = reinterpret_cast<__ubuf__ uint32_t *>(131072U);

    copy_gm_to_ubuf(idxUb, reinterpret_cast<__gm__ uint32_t *>(index) + rowStart, 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(srcUb, reinterpret_cast<__gm__ uint32_t *>(src), 0, 1, 64, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    set_mask_norm(); set_vector_mask(-1, -1);
    colOff[0] = 0; colOff[1] = 4; colOff[2] = 8;  colOff[3] = 12;
    colOff[4] = 0; colOff[5] = 4; colOff[6] = 8;  colOff[7] = 12;
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t b = i * 4;
        expMap[b] = b; expMap[b + 1] = b; expMap[b + 2] = b; expMap[b + 3] = b;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    vadds(expMap + 64U, expMap, 64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(expMap + 128U, expMap, 128, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(expMap + 256U, expMap, 256, 4, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    vmuls(reinterpret_cast<__ubuf__ int32_t *>(idxUb), reinterpret_cast<__ubuf__ int32_t *>(idxUb),
          16, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(expIdx, reinterpret_cast<__ubuf__ uint32_t *>(expMap), 2048U, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(reinterpret_cast<__ubuf__ int32_t *>(offUb), reinterpret_cast<__ubuf__ int32_t *>(expIdx),
         colOff, 8, 1, 1, 0, 8, 8, 0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgather(outUb, offUb, 0U, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t *>(out) + rowStart * 4U, outUb, 0, 1, 64, 0, 0);
}

__aicore__ inline void FastC8_2c_Vgatherb_NoPre(GM_ADDR src, GM_ADDR index, GM_ADDR out) {
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t rowStart = core * 64U;
    __ubuf__ uint32_t *srcUb  = reinterpret_cast<__ubuf__ uint32_t *>(0U);             // 8192 B
    __ubuf__ uint32_t *idxUb  = reinterpret_cast<__ubuf__ uint32_t *>(8192U);          // 256 B
    __ubuf__ int32_t  *colBg0 = reinterpret_cast<__ubuf__ int32_t  *>(9216U);          // BG0
    __ubuf__ int32_t  *colBg1 = reinterpret_cast<__ubuf__ int32_t  *>(9216U + 256U);   // BG1
    __ubuf__ uint32_t *patUb  = reinterpret_cast<__ubuf__ uint32_t *>(9728U);          // 256 B
    __ubuf__ uint32_t *brcbUb = reinterpret_cast<__ubuf__ uint32_t *>(12288U);         // 2048 B (BG0)
    __ubuf__ uint32_t *expUb  = reinterpret_cast<__ubuf__ uint32_t *>(16384U);         // 1024 B (BG0)
    __ubuf__ uint32_t *offUb  = reinterpret_cast<__ubuf__ uint32_t *>(20480U + 256U);  // 1024 B (BG1)
    __ubuf__ uint32_t *outUb  = reinterpret_cast<__ubuf__ uint32_t *>(24576U);         // 8192 B

    copy_gm_to_ubuf(idxUb, reinterpret_cast<__gm__ uint32_t *>(index) + rowStart, 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(srcUb, reinterpret_cast<__gm__ uint32_t *>(src), 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    __ubuf__ uint64_t *c0 = reinterpret_cast<__ubuf__ uint64_t *>(colBg0);
    __ubuf__ uint64_t *c1 = reinterpret_cast<__ubuf__ uint64_t *>(colBg1);
    c0[0] = c1[0] = (32ULL << 32) | 0ULL;
    c0[1] = c1[1] = (96ULL << 32) | 64ULL;
    c0[2] = c1[2] = (32ULL << 32) | 0ULL;
    c0[3] = c1[3] = (96ULL << 32) | 64ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);

    vector_dup(patUb, 0x0F0F0F0FU, 1, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vmuls(reinterpret_cast<__ubuf__ int32_t *>(idxUb), reinterpret_cast<__ubuf__ int32_t *>(idxUb),
          128, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbrcb(brcbUb, idxUb, 1, 8, 8);
    pipe_barrier(PIPE_V);
    SetMaskCount();
    set_vector_mask(0ULL, 512ULL);
    vreducev2(expUb, brcbUb, patUb, 1, 1, 0, 8, 0);
    SetMaskNorm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    vadd(reinterpret_cast<__ubuf__ int32_t *>(offUb), reinterpret_cast<__ubuf__ int32_t *>(expUb),
         colBg1, 2, 1, 1, 0, 16, 16, 0);
    vadd(reinterpret_cast<__ubuf__ int32_t *>(offUb) + 64U, reinterpret_cast<__ubuf__ int32_t *>(expUb) + 64U,
         colBg0, 2, 1, 1, 0, 16, 16, 0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vgatherb(outUb, offUb, 0U, 8, 1, 32);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t *>(out) + rowStart * 32U, outUb, 0, 1, 256, 0, 0);
}

__aicore__ inline uint32_t GcGcd32(uint32_t a, uint32_t b) {
    while (b != 0U) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// --- Helper: Raw Align DMA Intrinsics (zero DataCopyPad wrapper overhead!) ---
template <typename Bits>
__aicore__ inline void CopyGmToUbAlign(__ubuf__ Bits *dst, __gm__ Bits *src,
                                       uint16_t nBurst, uint32_t lenBytes, uint32_t srcGapBytes) {
    if constexpr (sizeof(Bits) == 4U) {
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)dst, (__gm__ void *)src, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    } else if constexpr (sizeof(Bits) == 2U) {
        copy_gm_to_ubuf_align_b16((__ubuf__ void *)dst, (__gm__ void *)src, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    } else {
        copy_gm_to_ubuf_align_b8((__ubuf__ void *)dst, (__gm__ void *)src, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    }
}

template <typename Bits>
__aicore__ inline void CopyUbToGmAlign(__gm__ Bits *dst, __ubuf__ Bits *src,
                                       uint16_t nBurst, uint32_t lenBytes) {
    if constexpr (sizeof(Bits) == 4U) {
        copy_ubuf_to_gm_align_b32((__gm__ void *)dst, (__ubuf__ void *)src, 0, nBurst, lenBytes, 0, 0, 0, 0);
    } else if constexpr (sizeof(Bits) == 2U) {
        copy_ubuf_to_gm_align_b16((__gm__ void *)dst, (__ubuf__ void *)src, 0, nBurst, lenBytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8((__gm__ void *)dst, (__ubuf__ void *)src, 0, nBurst, lenBytes, 0, 0, 0, 0);
    }
}

template <typename Bits>
__aicore__ inline void StoreGenOut(__gm__ Bits *outGm, __ubuf__ Bits *outUb,
                                   uint64_t gmElemOff, uint32_t outBytes) {
    const uint64_t gmByteOff = gmElemOff * static_cast<uint64_t>(sizeof(Bits));
    if (((gmByteOff & 31ULL) == 0ULL) && ((outBytes & 31U) == 0U)) {
        copy_ubuf_to_gm(outGm + gmElemOff, outUb, 0, 1, static_cast<uint16_t>(outBytes >> 5), 0, 0);
    } else {
        CopyUbToGmAlign<Bits>(outGm + gmElemOff, outUb, 1U, outBytes);
    }
}

__aicore__ inline void VaddsExact(__ubuf__ int32_t *dst, __ubuf__ int32_t *src, int32_t val, uint32_t n) {
    uint32_t full = n >> 6;
    uint32_t off = 0U;
    while (full > 0U) {
        const uint32_t r = (full > 255U) ? 255U : full;
        vadds(dst + off, src + off, val, static_cast<uint8_t>(r), 1, 1, 8, 8);
        off += r << 6;
        full -= r;
    }
    const uint32_t tail = n & 63U;
    if (tail > 0U) {
        set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
        vadds(dst + off, src + off, val, 1, 1, 1, 8, 8);
        set_vector_mask(-1, -1);
    }
}

template <uint32_t ROW_SHIFT, uint16_t BLKS>
__aicore__ inline void EmitAlignedRowsShift(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcGm,
                                            const __ubuf__ uint32_t *ip32, uint32_t rem) {
    constexpr uint32_t RB = 1U << ROW_SHIFT;
    if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
        const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
        while (rem >= 8U) {
            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
            copy_gm_to_ubuf(dp + 0U * RB, srcGm + ((p0 & 0xFFFFFFFFULL) << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            copy_gm_to_ubuf(dp + 1U * RB, srcGm + ((p0 >> 32)           << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            copy_gm_to_ubuf(dp + 2U * RB, srcGm + ((p1 & 0xFFFFFFFFULL) << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            copy_gm_to_ubuf(dp + 3U * RB, srcGm + ((p1 >> 32)           << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            copy_gm_to_ubuf(dp + 4U * RB, srcGm + ((p2 & 0xFFFFFFFFULL) << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            copy_gm_to_ubuf(dp + 5U * RB, srcGm + ((p2 >> 32)           << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            copy_gm_to_ubuf(dp + 6U * RB, srcGm + ((p3 & 0xFFFFFFFFULL) << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            copy_gm_to_ubuf(dp + 7U * RB, srcGm + ((p3 >> 32)           << ROW_SHIFT), 0, 1, BLKS, 0, 0);
            ip += 4U; dp += 8U * RB; rem -= 8U;
        }
        ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
    }
    while (rem >= 2U) {
        const uint64_t r0 = ip32[0], r1 = ip32[1];
        copy_gm_to_ubuf(dp + 0U * RB, srcGm + (r0 << ROW_SHIFT), 0, 1, BLKS, 0, 0);
        copy_gm_to_ubuf(dp + 1U * RB, srcGm + (r1 << ROW_SHIFT), 0, 1, BLKS, 0, 0);
        ip32 += 2U; dp += 2U * RB; rem -= 2U;
    }
    if (rem > 0U) {
        const uint64_t r0 = ip32[0];
        copy_gm_to_ubuf(dp, srcGm + (r0 << ROW_SHIFT), 0, 1, BLKS, 0, 0);
    }
}

template <uint32_t ROW_SHIFT, uint32_t K_SHIFT>
__aicore__ inline void CopyPairAlignShiftDupNb2(__ubuf__ uint32_t *dp, uint32_t rowIdx, __gm__ uint32_t *srcGm,
                                                uint64_t r0, uint64_t r1,
                                                __ubuf__ uint16_t *dupUb, uint32_t &nDup) {
    constexpr uint32_t LEN_B = 1U << ROW_SHIFT;
    constexpr uint64_t MAX_DIFF = 0x7FFFFFFFULL >> ROW_SHIFT;
    if (r0 == r1) {
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp, (__gm__ void *)(srcGm + (r0 << K_SHIFT)),
                                  0, 1, LEN_B, 0, 0, 0, 0);
        dupUb[nDup++] = static_cast<uint16_t>(rowIdx);
    } else {
        const uint64_t diff = r1 - r0 - 1ULL;
        if (diff <= MAX_DIFF) {
            copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp, (__gm__ void *)(srcGm + (r0 << K_SHIFT)),
                                      0, 2, LEN_B, 0, 0, static_cast<uint32_t>(diff << ROW_SHIFT), 0);
        } else {
            copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp,        (__gm__ void *)(srcGm + (r0 << K_SHIFT)),
                                      0, 1, LEN_B, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b32((__ubuf__ void *)(dp + 8U), (__gm__ void *)(srcGm + (r1 << K_SHIFT)),
                                      0, 1, LEN_B, 0, 0, 0, 0);
        }
    }
}

template <typename Bits>
__aicore__ inline void CopyPairAlignDupNb2(__ubuf__ Bits *dp, uint32_t rowIdx, __gm__ Bits *srcGm,
                                           uint64_t r0, uint64_t r1, uint32_t K, uint32_t rowBytes,
                                           uint32_t stride32Elems, uint64_t maxDiff,
                                           __ubuf__ uint16_t *dupUb, uint32_t &nDup) {
    if (r0 == r1) {
        CopyGmToUbAlign<Bits>(dp, srcGm + r0 * K, 1U, rowBytes, 0U);
        dupUb[nDup++] = static_cast<uint16_t>(rowIdx);
    } else {
        const uint64_t diff = r1 - r0 - 1ULL;
        if (diff <= maxDiff) {
            CopyGmToUbAlign<Bits>(dp, srcGm + r0 * K, 2U, rowBytes, static_cast<uint32_t>(diff * rowBytes));
        } else {
            CopyGmToUbAlign<Bits>(dp,                 srcGm + r0 * K, 1U, rowBytes, 0U);
            CopyGmToUbAlign<Bits>(dp + stride32Elems, srcGm + r1 * K, 1U, rowBytes, 0U);
        }
    }
}

// --- Regime A (Vector Half of MIX_AIC_1_2, 16/20 AIC + 32/40 AIV, dedicated 128B zero-branch!) ---
__aicore__ inline void RunGenAicAlign_Vec(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                          const GatherCooTilingData &tiling) {
    ICachePreLoad(4);
    const uint32_t numAic = tiling.aicNumCores;
    const uint32_t numAiv = numAic * 2U;
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aivIdx >= numAiv) return;

    const uint32_t aicRows = tiling.aicTiles * 128U;
    const uint32_t aicBase = tiling.aicBase;

    const uint32_t alignedTotal = aicBase & ~3U;
    const uint32_t baseG = (alignedTotal >> 2) / numAiv;
    const uint32_t remG  = (alignedTotal >> 2) % numAiv;
    const uint32_t gStart = (aivIdx < remG) ? (aivIdx * (baseG + 1U)) : (remG * (baseG + 1U) + (aivIdx - remG) * baseG);
    const uint32_t gCnt   = (aivIdx < remG) ? (baseG + 1U) : baseG;
    const uint32_t rowStart = gStart << 2;
    const uint32_t numRows  = (gCnt << 2) + ((aivIdx == numAiv - 1U) ? (aicBase & 3U) : 0U);

    constexpr uint32_t K_U32 = 32U;
    constexpr uint32_t BATCH_ROWS = 320U;
    constexpr uint32_t SLOT_CAP  = 40960U; // 4 x 40960 B = 163840 B (24576 .. 188416)
    const uint32_t idxChunk = (numRows <= 5120U) ? 5120U : 2560U;

    const bool bypassOut = (tiling.writeGroup & 1U) != 0U;
    const bool bypassSrc = (tiling.writeGroup & 2U) != 0U;
    __gm__ uint32_t *srcGm = ApplyOutL2(reinterpret_cast<__gm__ uint32_t *>(src), bypassSrc);
    __gm__ uint32_t *idxGm = reinterpret_cast<__gm__ uint32_t *>(index);
    __gm__ uint32_t *outGm = ApplyOutL2(reinterpret_cast<__gm__ uint32_t *>(out), bypassOut) + static_cast<uint64_t>(rowStart) * K_U32;

    __ubuf__ uint32_t *idxSlot[2] = {
        reinterpret_cast<__ubuf__ uint32_t *>(0U),
        reinterpret_cast<__ubuf__ uint32_t *>(12288U),
    };
    __ubuf__ uint32_t *outRing[4] = {
        reinterpret_cast<__ubuf__ uint32_t *>(24576U + 0U * SLOT_CAP),
        reinterpret_cast<__ubuf__ uint32_t *>(24576U + 1U * SLOT_CAP),
        reinterpret_cast<__ubuf__ uint32_t *>(24576U + 2U * SLOT_CAP),
        reinterpret_cast<__ubuf__ uint32_t *>(24576U + 3U * SLOT_CAP),
    };

    // Start iUb zeroing first, then overlap idxSlot MTE2 prefetch with iUb diag + GM write!
    __ubuf__ int8_t *iUb = reinterpret_cast<__ubuf__ int8_t *>(188416U);
    if ((aivIdx & 1U) == 0U) {
        set_mask_norm();
        set_vector_mask(-1, -1);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(iUb), 0U, 4, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }

    const uint32_t totalChunks = (numRows + idxChunk - 1U) / idxChunk;
    const event_t idxEv[2] = {EVENT_ID6, EVENT_ID7};
    if (numRows > 0U) {
        const uint32_t cl0 = (numRows < idxChunk) ? numRows : idxChunk;
        const uint32_t ga0 = rowStart & ~7U;
        const uint32_t sub0 = rowStart - ga0;
        const uint32_t tot0 = sub0 + cl0;
        const uint32_t lead0 = (tot0 < 264U) ? tot0 : 264U;
        copy_gm_to_ubuf(idxSlot[0], idxGm + ga0, 0, 1, static_cast<uint16_t>((lead0 * 4U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        if (tot0 > lead0) {
            copy_gm_to_ubuf(idxSlot[0] + lead0, idxGm + ga0 + lead0, 0, 1,
                            static_cast<uint16_t>(((tot0 - lead0) * 4U + 31U) / 32U), 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        if (totalChunks > 1U) {
            const uint32_t rem1 = numRows - idxChunk;
            const uint32_t cl1 = (rem1 < idxChunk) ? rem1 : idxChunk;
            const uint32_t gs1 = rowStart + idxChunk;
            const uint32_t ga1 = gs1 & ~7U;
            const uint32_t sub1 = gs1 - ga1;
            copy_gm_to_ubuf(idxSlot[1], idxGm + ga1, 0, 1, static_cast<uint16_t>(((sub1 + cl1) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
        }
    }

    if ((aivIdx & 1U) == 0U) {
        const uint32_t g = aivIdx >> 1;
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t d = 0U; d < 32U; ++d) {
            iUb[(d >> 4) * 512U + (d & 15U) * 32U + d] = 1;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const uint64_t aicOutOff = static_cast<uint64_t>(aicBase + g * aicRows) * 128ULL;
        copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t *>(out) + aicOutOff, iUb, 0, 1, 32, 0, 0);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
    } else {
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
    }

    if (numRows == 0U) return;

    const uint32_t staggerFirst = 32U + (aivIdx & 7U) * 32U;
    uint32_t totalTilesAll = 0U;
    for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
        const uint32_t cr = ci * idxChunk;
        const uint32_t cl = (numRows - cr < idxChunk) ? (numRows - cr) : idxChunk;
        if (ci == 0U && cl > staggerFirst) {
            totalTilesAll += 1U + (cl - staggerFirst + BATCH_ROWS - 1U) / BATCH_ROWS;
        } else {
            totalTilesAll += (cl + BATCH_ROWS - 1U) / BATCH_ROWS;
        }
    }

    uint32_t slot = 0U, tileGlobal = 0U;
    for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
        const uint32_t sIdx = ci & 1U;
        const uint32_t cr = ci * idxChunk;
        const uint32_t cl = (numRows - cr < idxChunk) ? (numRows - cr) : idxChunk;
        const uint32_t gs = rowStart + cr;
        const uint32_t sub = gs - (gs & ~7U);
        const __ubuf__ uint32_t *idBase = idxSlot[sIdx] + sub;

        if (ci == 0U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        else          wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);

        uint32_t off = 0U, localTile = 0U;
        while (off < cl) {
            if (ci == 0U && localTile == 1U) {
                wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
            }
            const uint32_t want = (ci == 0U && localTile == 0U && cl > staggerFirst) ? staggerFirst : BATCH_ROWS;
            const uint32_t cb = (cl - off < want) ? (cl - off) : want;

            if (tileGlobal >= 4U) WaitMte3ToMte2<4U>(slot);
            __ubuf__ uint32_t *dst = outRing[slot];
            __ubuf__ uint32_t *dp = dst;
            const __ubuf__ uint32_t *ip32 = idBase + off;
            uint32_t rem = cb;

            if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 16U) {
                const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                while (rem >= 16U) {
                    const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                    copy_gm_to_ubuf(dp + 0U  * 32U, srcGm + ((p0 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 1U  * 32U, srcGm + ((p0 >> 32)           << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 2U  * 32U, srcGm + ((p1 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 3U  * 32U, srcGm + ((p1 >> 32)           << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 4U  * 32U, srcGm + ((p2 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 5U  * 32U, srcGm + ((p2 >> 32)           << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 6U  * 32U, srcGm + ((p3 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 7U  * 32U, srcGm + ((p3 >> 32)           << 5), 0, 1, 4, 0, 0);
                    const uint64_t p4 = ip[4], p5 = ip[5], p6 = ip[6], p7 = ip[7];
                    copy_gm_to_ubuf(dp + 8U  * 32U, srcGm + ((p4 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 9U  * 32U, srcGm + ((p4 >> 32)           << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 10U * 32U, srcGm + ((p5 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 11U * 32U, srcGm + ((p5 >> 32)           << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 12U * 32U, srcGm + ((p6 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 13U * 32U, srcGm + ((p6 >> 32)           << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 14U * 32U, srcGm + ((p7 & 0xFFFFFFFFULL) << 5), 0, 1, 4, 0, 0);
                    copy_gm_to_ubuf(dp + 15U * 32U, srcGm + ((p7 >> 32)           << 5), 0, 1, 4, 0, 0);
                    ip += 8U; dp += 512U; rem -= 16U;
                }
                ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
            }
            while (rem >= 4U) {
                const uint64_t r0 = ip32[0], r1 = ip32[1], r2 = ip32[2], r3 = ip32[3];
                copy_gm_to_ubuf(dp + 0U * 32U, srcGm + (r0 << 5), 0, 1, 4, 0, 0);
                copy_gm_to_ubuf(dp + 1U * 32U, srcGm + (r1 << 5), 0, 1, 4, 0, 0);
                copy_gm_to_ubuf(dp + 2U * 32U, srcGm + (r2 << 5), 0, 1, 4, 0, 0);
                copy_gm_to_ubuf(dp + 3U * 32U, srcGm + (r3 << 5), 0, 1, 4, 0, 0);
                ip32 += 4U; dp += 128U; rem -= 4U;
            }
            while (rem > 0U) {
                const uint64_t r0 = ip32[0];
                copy_gm_to_ubuf(dp, srcGm + (r0 << 5), 0, 1, 4, 0, 0);
                ip32 += 1U; dp += 32U; rem -= 1U;
            }
            SyncMte2ToMte3<4U>(slot);
            copy_ubuf_to_gm(outGm + static_cast<uint64_t>(cr + off) * 32U, dst, 0, 1,
                            static_cast<uint16_t>(cb * 4U), 0, 0);
            if (tileGlobal + 4U < totalTilesAll) SetMte3ToMte2<4U>(slot);

            off += cb;
            ++localTile;
            ++tileGlobal;
            slot = (slot + 1U) & 3U;
        }
        if (ci == 0U && localTile <= 1U) {
            wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        }
        if (ci + 2U < totalChunks) {
            set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
            wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
            const uint32_t nCr = (ci + 2U) * idxChunk;
            const uint32_t nCl = (numRows - nCr < idxChunk) ? (numRows - nCr) : idxChunk;
            const uint32_t nGs = rowStart + nCr;
            const uint32_t nGa = nGs & ~7U;
            const uint32_t nSub = nGs - nGa;
            copy_gm_to_ubuf(idxSlot[sIdx], idxGm + nGa, 0, 1,
                            static_cast<uint16_t>(((nSub + nCl) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

// Dedicated compact 32B/64B MIX_AIC Vector half (Probe R8c: 1.33x-1.78x on large 32B/64B!)
template <uint32_t SHIFT, uint16_t BLKS>
__aicore__ inline void RunGenAic32_64_Vec(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                          const GatherCooTilingData &tiling) {
    ICachePreLoad(4);
    constexpr uint32_t RB = 1U << SHIFT;
    const uint32_t numAic = tiling.aicNumCores;
    const uint32_t numAiv = numAic * 2U;
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aivIdx >= numAiv) return;
    const uint32_t aicRows = tiling.aicTiles * tiling.aicRowsTile;
    const uint32_t aicBase = tiling.aicBase;
    const bool bypassOut = (tiling.writeGroup & 1U) != 0U;
    const bool bypassSrc = (tiling.writeGroup & 2U) != 0U;

    if ((aivIdx & 1U) == 0U) {
        const uint32_t g = aivIdx >> 1;
        __ubuf__ int8_t *iUb = reinterpret_cast<__ubuf__ int8_t *>(192512U);
        set_mask_norm(); set_vector_mask(-1, -1);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(iUb), 0U, 4, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t d = 0U; d < 32U; ++d) iUb[((d >> 4) << 9) + ((d & 15U) << 5) + d] = 1;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const uint64_t aicOutOff = static_cast<uint64_t>(aicBase + g * aicRows) << SHIFT;
        copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t *>(out) + aicOutOff, iUb, 0, 1, 32, 0, 0);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
    } else {
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
    }

    const uint32_t base = aicBase / numAiv, rem = aicBase % numAiv;
    const uint32_t rowStart = aivIdx * base + ((aivIdx < rem) ? aivIdx : rem);
    const uint32_t numRows  = base + ((aivIdx < rem) ? 1U : 0U);
    if (numRows == 0U) return;

    constexpr uint32_t IDX_CHUNK = 2040U;
    constexpr uint32_t SLOT_CAP  = 40960U;
    constexpr uint32_t BATCH     = 256U;
    const uint32_t firstLead = 16U + (aivIdx & 3U) * 8U;

    __gm__ uint8_t  *srcGm = ApplyOutL2(reinterpret_cast<__gm__ uint8_t *>(src), bypassSrc);
    __gm__ uint32_t *idxGm = reinterpret_cast<__gm__ uint32_t *>(index);
    __gm__ uint8_t  *outGm = ApplyOutL2(reinterpret_cast<__gm__ uint8_t *>(out), bypassOut) +
                             (static_cast<uint64_t>(rowStart) << SHIFT);
    __ubuf__ uint32_t *idxSlot[2] = { reinterpret_cast<__ubuf__ uint32_t *>(0U), reinterpret_cast<__ubuf__ uint32_t *>(8192U) };
    __ubuf__ uint8_t *outRing[4] = {
        reinterpret_cast<__ubuf__ uint8_t *>(24576U + 0U * SLOT_CAP),
        reinterpret_cast<__ubuf__ uint8_t *>(24576U + 1U * SLOT_CAP),
        reinterpret_cast<__ubuf__ uint8_t *>(24576U + 2U * SLOT_CAP),
        reinterpret_cast<__ubuf__ uint8_t *>(24576U + 3U * SLOT_CAP),
    };
    const uint32_t totalChunks = (numRows + IDX_CHUNK - 1U) / IDX_CHUNK;
    const event_t idxEv[2] = {EVENT_ID6, EVENT_ID7};
    {
        const uint32_t cl0 = (numRows < IDX_CHUNK) ? numRows : IDX_CHUNK;
        const uint32_t ga0 = rowStart & ~7U, sub0 = rowStart - ga0, tot0 = sub0 + cl0;
        const uint32_t lead0 = (tot0 < 64U) ? tot0 : 64U;
        copy_gm_to_ubuf(idxSlot[0], idxGm + ga0, 0, 1, static_cast<uint16_t>((lead0 * 4U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        if (tot0 > lead0) {
            copy_gm_to_ubuf(idxSlot[0] + lead0, idxGm + ga0 + lead0, 0, 1,
                            static_cast<uint16_t>(((tot0 - lead0) * 4U + 31U) / 32U), 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
    }
    if (totalChunks > 1U) {
        const uint32_t cl1 = (numRows - IDX_CHUNK < IDX_CHUNK) ? (numRows - IDX_CHUNK) : IDX_CHUNK;
        const uint32_t gs1 = rowStart + IDX_CHUNK, ga1 = gs1 & ~7U, sub1 = gs1 - ga1;
        copy_gm_to_ubuf(idxSlot[1], idxGm + ga1, 0, 1, static_cast<uint16_t>(((sub1 + cl1) * 4U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
    }
    uint32_t totalTilesAll = 0U;
    for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
        const uint32_t cr = ci * IDX_CHUNK, cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
        totalTilesAll += (ci == 0U && cl > firstLead) ? (1U + (cl - firstLead + BATCH - 1U) / BATCH) : ((cl + BATCH - 1U) / BATCH);
    }
    uint32_t slot = 0U, tileGlobal = 0U;
    for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
        const uint32_t sIdx = ci & 1U, cr = ci * IDX_CHUNK, cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
        const uint32_t gs = rowStart + cr, sub = gs - (gs & ~7U);
        const __ubuf__ uint32_t *idBase = idxSlot[sIdx] + sub;
        if (ci == 0U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        else          wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
        uint32_t off = 0U, lt = 0U;
        while (off < cl) {
            if (ci == 0U && lt == 1U) wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
            const uint32_t want = (ci == 0U && lt == 0U && cl > firstLead) ? firstLead : BATCH;
            const uint32_t cb = (cl - off < want) ? (cl - off) : want;
            if (tileGlobal >= 4U) WaitMte3ToMte2<4U>(slot);
            __ubuf__ uint8_t *dp = outRing[slot];
            const __ubuf__ uint32_t *ip32 = idBase + off;
            uint32_t rem = cb;
            if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                while (rem >= 8U) {
                    const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                    copy_gm_to_ubuf(dp + 0U * RB, srcGm + ((p0 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0);
                    copy_gm_to_ubuf(dp + 1U * RB, srcGm + ((p0 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0);
                    copy_gm_to_ubuf(dp + 2U * RB, srcGm + ((p1 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0);
                    copy_gm_to_ubuf(dp + 3U * RB, srcGm + ((p1 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0);
                    copy_gm_to_ubuf(dp + 4U * RB, srcGm + ((p2 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0);
                    copy_gm_to_ubuf(dp + 5U * RB, srcGm + ((p2 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0);
                    copy_gm_to_ubuf(dp + 6U * RB, srcGm + ((p3 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0);
                    copy_gm_to_ubuf(dp + 7U * RB, srcGm + ((p3 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0);
                    ip += 4U; dp += 8U * RB; rem -= 8U;
                }
                ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
            }
            while (rem > 0U) {
                copy_gm_to_ubuf(dp, srcGm + (static_cast<uint64_t>(*ip32++) << SHIFT), 0, 1, BLKS, 0, 0);
                dp += RB; --rem;
            }
            SyncMte2ToMte3<4U>(slot);
            copy_ubuf_to_gm(outGm + (static_cast<uint64_t>(cr + off) << SHIFT), outRing[slot], 0, 1,
                            static_cast<uint16_t>(cb * BLKS), 0, 0);
            if (tileGlobal + 4U < totalTilesAll) SetMte3ToMte2<4U>(slot);
            off += cb; ++lt; ++tileGlobal; slot = (slot + 1U) & 3U;
        }
        if (ci == 0U && lt <= 1U) wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        if (ci + 2U < totalChunks) {
            set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]); wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
            const uint32_t nCr = (ci + 2U) * IDX_CHUNK, nCl = (numRows - nCr < IDX_CHUNK) ? (numRows - nCr) : IDX_CHUNK;
            const uint32_t nGs = rowStart + nCr, nGa = nGs & ~7U, nSub = nGs - nGa;
            copy_gm_to_ubuf(idxSlot[sIdx], idxGm + nGa, 0, 1, static_cast<uint16_t>(((nSub + nCl) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
        }
    }
    pipe_barrier(PIPE_MTE3);
}


__aicore__ inline void CopyGmToUbAlignRt(__ubuf__ uint8_t *dst, __gm__ uint8_t *src,
                                         uint16_t nBurst, uint32_t lenBytes, uint32_t srcGapBytes, uint32_t eb) {
    if (eb == 4U) {
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)dst, (__gm__ void *)src, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    } else if (eb == 2U) {
        copy_gm_to_ubuf_align_b16((__ubuf__ void *)dst, (__gm__ void *)src, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    } else {
        copy_gm_to_ubuf_align_b8((__ubuf__ void *)dst, (__gm__ void *)src, 0, nBurst, lenBytes, 0, 0, srcGapBytes, 0);
    }
}

__aicore__ inline void CopyUbToGmAlignRt(__gm__ uint8_t *dst, __ubuf__ uint8_t *src,
                                         uint16_t nBurst, uint32_t lenBytes, uint32_t eb) {
    if (eb == 4U) {
        copy_ubuf_to_gm_align_b32((__gm__ void *)dst, (__ubuf__ void *)src, 0, nBurst, lenBytes, 0, 0, 0, 0);
    } else if (eb == 2U) {
        copy_ubuf_to_gm_align_b16((__gm__ void *)dst, (__ubuf__ void *)src, 0, nBurst, lenBytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b8((__gm__ void *)dst, (__ubuf__ void *)src, 0, nBurst, lenBytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void IssueSrcTileRt(__ubuf__ uint8_t *dstPtr, __gm__ uint8_t *srcGm8,
                                      uint32_t M, uint32_t rowBytes, uint32_t tileRows, uint32_t ti, uint32_t eb) {
    const uint32_t lo = ti * tileRows;
    const uint32_t curRows = (M - lo < tileRows) ? (M - lo) : tileRows;
    const uint32_t bytes = curRows * rowBytes;
    if ((bytes & 31U) == 0U) {
        copy_gm_to_ubuf(dstPtr, srcGm8 + static_cast<uint64_t>(lo) * rowBytes, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        CopyGmToUbAlignRt(dstPtr, srcGm8 + static_cast<uint64_t>(lo) * rowBytes, 1U, bytes, 0U, eb);
    }
    if (curRows < tileRows) set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
    else                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void StoreGenOutRt(__gm__ uint8_t *outGm8, __ubuf__ uint8_t *outUb8,
                                     uint64_t gmByteOff, uint32_t outBytes, uint32_t eb) {
    if (((gmByteOff & 31ULL) == 0ULL) && ((outBytes & 31U) == 0U)) {
        copy_ubuf_to_gm(outGm8 + gmByteOff, outUb8, 0, 1, static_cast<uint16_t>(outBytes >> 5), 0, 0);
    } else {
        CopyUbToGmAlignRt(outGm8 + gmByteOff, outUb8, 1U, outBytes, eb);
    }
}

__aicore__ inline __attribute__((noinline)) void RunSrcTiledCore(
    GM_ADDR src, GM_ADDR index, GM_ADDR out,
    uint32_t M, uint32_t K, uint32_t eb, uint32_t begin, uint32_t numRows) {
    const uint32_t rowBytes = K * eb;
    const uint32_t wg32 = 32U / GcGcd32(32U, rowBytes);
    __gm__ uint8_t  *srcGm8 = reinterpret_cast<__gm__ uint8_t  *>(src);
    __gm__ uint32_t *idxGm  = reinterpret_cast<__gm__ uint32_t *>(index);
    __gm__ uint8_t  *outGm8 = reinterpret_cast<__gm__ uint8_t  *>(out);

    set_mask_norm(); set_vector_mask(-1, -1);

    if (eb == 1U) {
        // 112 KB RAW-u16 Zero-WS (K==1: outBatch=8192; K in {3,5,6,7}: outBatch<=6144/K)
        const uint32_t padFront = wg32, rowAlign = wg32;
        const uint32_t padBack  = ((32U + K - 1U) / K + rowAlign - 1U) / rowAlign * rowAlign;
        const uint32_t tileRows = ((114688U - (padFront + padBack) * K) / K / rowAlign) * rowAlign;
        const uint32_t numSrcTiles = (M + tileRows - 1U) / tileRows;
        const uint32_t maxElems = (K == 1U) ? 8192U : 6144U;
        uint32_t outBatch = ((maxElems / K) / wg32) * wg32;
        if (outBatch == 0U) outBatch = wg32;

        __ubuf__ uint8_t  *srcRaw   = reinterpret_cast<__ubuf__ uint8_t  *>(0U);
        __ubuf__ uint16_t *acc16    = reinterpret_cast<__ubuf__ uint16_t *>(114688U);
        __ubuf__ uint16_t *odd16    = reinterpret_cast<__ubuf__ uint16_t *>((K == 1U) ? 176128U : 126976U);
        __ubuf__ int32_t  *idxEven  = reinterpret_cast<__ubuf__ int32_t  *>((K == 1U) ? 131072U : 139264U);
        __ubuf__ int32_t  *offI     = reinterpret_cast<__ubuf__ int32_t  *>((K == 1U) ? 167936U : 163840U);
        __ubuf__ uint16_t *tmp16    = reinterpret_cast<__ubuf__ uint16_t *>((K == 1U) ? 163840U : 176128U);
        constexpr uint32_t IDXRAW_OFF = 182272U;
        __ubuf__ uint32_t *idxRaw   = reinterpret_cast<__ubuf__ uint32_t *>(IDXRAW_OFF);
        __ubuf__ int32_t  *colOdd   = reinterpret_cast<__ubuf__ int32_t  *>(190464U);
        __ubuf__ uint32_t *evenMask = reinterpret_cast<__ubuf__ uint32_t *>(195584U);
        __ubuf__ uint32_t *oddMask  = reinterpret_cast<__ubuf__ uint32_t *>(195840U);
        const uint32_t subE = (K == 1U) ? 2048U : 3072U;

        vector_dup(evenMask, 0xFFFFFFFEU, 1, 1, 1, 8, 8);
        vector_dup(oddMask,  1U,          1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(0U), 0U, 1, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>((padFront + tileRows) * K), 0U, 1, 1, 1, 8, 8);

        const uint32_t unit64 = (K > 1U) ? ((64U / GcGcd32(64U, K)) * K) : 64U;
        const uint32_t m0 = (K > 1U) ? (8U / GcGcd32(8U, K)) : 1U;
        const uint32_t chunkR = (K > 1U) ? ((256U / m0) * m0) : 1U;
        if (K > 1U) {
            for (uint32_t i = 0U; i < unit64; ++i) colOdd[i] = static_cast<int32_t>(i % K);
            set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);

        for (uint32_t oo = 0U; oo < numRows; oo += outBatch) {
            const uint32_t cb = (numRows - oo < outBatch) ? (numRows - oo) : outBatch;
            const uint32_t gs = begin + oo;
            __ubuf__ uint32_t *ldDst = (K == 1U) ? reinterpret_cast<__ubuf__ uint32_t *>(idxEven) : idxRaw;
            if ((gs & 7U) == 0U) copy_gm_to_ubuf(ldDst, idxGm + gs, 0, 1, static_cast<uint16_t>((cb*4U+31U)>>5), 0, 0);
            else copy_gm_to_ubuf_align_b32((__ubuf__ void *)ldDst, (__gm__ void *)(idxGm + gs), 0, 1, cb << 2, 0,0,0,0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

            const uint32_t totE = cb * K, padE = (totE + 127U) & ~127U;
            if (K > 1U) {
                const uint32_t cb64 = (cb + 63U) & ~63U;
                if (cb < cb64) {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                    for (uint32_t i = cb; i < cb64; ++i) idxRaw[i] = 0U;
                    set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
                }
                vmuls(reinterpret_cast<__ubuf__ int32_t *>(idxRaw), reinterpret_cast<__ubuf__ int32_t *>(idxRaw),
                      static_cast<int32_t>(K), static_cast<uint8_t>(cb64 >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (oo > 0U) { set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4); }
                uint32_t p = 0U;
                for (uint32_t j = 0U; j < m0; ++j)
                    for (uint32_t c = 0U; c < K; ++c) offI[p++] = static_cast<int32_t>(j << 2);
                set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
                uint32_t built = m0;
                while (built < chunkR) {
                    const uint32_t addR = (chunkR - built < built) ? (chunkR - built) : built;
                    VaddsExact(offI + built * K, offI, static_cast<int32_t>(built << 2), addR * K);
                    pipe_barrier(PIPE_V); built += addR;
                }
                for (uint32_t ro = 0U; ro < cb; ro += chunkR) {
                    const uint32_t nr = (cb - ro < chunkR) ? (cb - ro) : chunkR;
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(idxEven + ro * K),
                            reinterpret_cast<__ubuf__ uint32_t *>(offI), IDXRAW_OFF + (ro << 2), 8,
                            static_cast<uint8_t>((nr * K + 63U) >> 6));
                }
                pipe_barrier(PIPE_V);
            }
            if (totE < padE) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
                for (uint32_t i = totE; i < padE; ++i) idxEven[i] = 0;
                set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
            }
            if (K > 1U) {
                for (uint32_t eo = 0U; eo < padE; eo += unit64) {
                    const uint32_t ne = (padE - eo < unit64) ? (padE - eo) : unit64;
                    vadd(idxEven + eo, idxEven + eo, colOdd, static_cast<uint8_t>(ne >> 6), 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
            }
            for (uint32_t eo = 0U; eo < padE; eo += subE) {
                const uint32_t ne = (padE - eo < subE) ? (padE - eo) : subE;
                const uint8_t r32 = static_cast<uint8_t>(ne >> 6);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(offI), reinterpret_cast<__ubuf__ uint16_t *>(idxEven + eo),
                     reinterpret_cast<__ubuf__ uint16_t *>(oddMask), r32, 1, 1, 0, 8, 8, 0);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(idxEven + eo), reinterpret_cast<__ubuf__ uint16_t *>(idxEven + eo),
                     reinterpret_cast<__ubuf__ uint16_t *>(evenMask), r32, 1, 1, 0, 8, 8, 0); pipe_barrier(PIPE_V);
                vreducev2(odd16 + eo, reinterpret_cast<__ubuf__ uint16_t *>(offI),
                          reinterpret_cast<__ubuf__ uint16_t *>(offI), r32, 1, 1, 8, 0); pipe_barrier(PIPE_V);
            }

            for (uint32_t si = 0U; si < numSrcTiles; ++si) {
                const uint32_t lo = si * tileRows, cur = (M - lo < tileRows) ? (M - lo) : tileRows;
                const uint32_t cB = cur * K;
                if ((cB & 31U) == 0U) copy_gm_to_ubuf(srcRaw + padFront * K, srcGm8 + static_cast<uint64_t>(lo) * K, 0, 1, static_cast<uint16_t>(cB >> 5), 0, 0);
                else copy_gm_to_ubuf_align_b8((__ubuf__ void *)(srcRaw + padFront * K), (__gm__ void *)(srcGm8 + static_cast<uint64_t>(lo) * K), 0, 1, cB, 0,0,0,0);
                if (cur < tileRows) {
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                    for (uint32_t b = 0U; b < 32U; ++b) srcRaw[padFront * K + cB + b] = 0U;
                    set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
                } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
                const int32_t shB = (static_cast<int32_t>(padFront) - static_cast<int32_t>(lo)) * static_cast<int32_t>(K);
                const int32_t hiB = static_cast<int32_t>(padFront * K + ((cB + 1U) & ~1U));
                for (uint32_t eo = 0U; eo < padE; eo += subE) {
                    const uint32_t ne = (padE - eo < subE) ? (padE - eo) : subE;
                    const uint8_t r32 = static_cast<uint8_t>(ne >> 6), r16 = static_cast<uint8_t>(ne >> 7);
                    vadds(offI, idxEven + eo, shB, r32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmaxs(offI, offI, 0, r32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmins(offI, offI, hiB, r32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vgather((si == 0U) ? (acc16 + eo) : tmp16, reinterpret_cast<__ubuf__ uint32_t *>(offI), 0U, 8, r16);
                    if (si > 0U) { pipe_barrier(PIPE_V); vor(acc16 + eo, acc16 + eo, tmp16, r16, 1,1,1, 8,8,8); }
                    pipe_barrier(PIPE_V);
                }
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            }

            for (uint32_t eo = 0U; eo < padE; eo += 4096U) {
                const uint32_t ne = (padE - eo < 4096U) ? (padE - eo) : 4096U;
                const uint8_t r16 = static_cast<uint8_t>(ne >> 7);
                __ubuf__ uint16_t *mLo = reinterpret_cast<__ubuf__ uint16_t *>(0U);
                __ubuf__ uint16_t *mHi = reinterpret_cast<__ubuf__ uint16_t *>(8192U);
                __ubuf__ uint16_t *l16 = reinterpret_cast<__ubuf__ uint16_t *>(16384U);
                __ubuf__ uint16_t *h16 = reinterpret_cast<__ubuf__ uint16_t *>(24576U);
                vadds(reinterpret_cast<__ubuf__ int16_t *>(mLo), reinterpret_cast<__ubuf__ int16_t *>(odd16 + eo), static_cast<int16_t>(-1), r16, 1,1, 8,8);
                vshl(l16, acc16 + eo, 8U, r16, 1,1, 8,8);
                vshr(h16, acc16 + eo, 8U, r16, 1,1, 8,8, false); pipe_barrier(PIPE_V);
                vshr(l16, l16, 8U, r16, 1,1, 8,8, false);
                vnot(mHi, mLo, r16, 1,1, 8,8); pipe_barrier(PIPE_V);
                vand(l16, l16, mLo, r16, 1,1,1, 8,8,8);
                vand(h16, h16, mHi, r16, 1,1,1, 8,8,8); pipe_barrier(PIPE_V);
                vor(mLo, l16, h16, r16, 1,1,1, 8,8,8); pipe_barrier(PIPE_V);
                vconv_s162f16(reinterpret_cast<__ubuf__ half *>(l16), reinterpret_cast<__ubuf__ int16_t *>(mLo), r16, 1,1, 8,8); pipe_barrier(PIPE_V);
                vconv_f162u8(reinterpret_cast<__ubuf__ uint8_t *>(32768U) + eo, reinterpret_cast<__ubuf__ half *>(l16), r16, 1,1, 4,8); pipe_barrier(PIPE_V);
            }
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(0U), 0U, 1, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            StoreGenOutRt(outGm8, reinterpret_cast<__ubuf__ uint8_t *>(32768U), static_cast<uint64_t>(gs) * K, totE, 1U);
            if (oo + outBatch < numRows) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            }
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // eb == 2U or 4U: unified 100 KB shards
    const uint32_t padFront = wg32, rowAlign = wg32;
    const uint32_t padBack = ((256U + rowBytes - 1U) / rowBytes + rowAlign - 1U) / rowAlign * rowAlign;
    const uint32_t tileRows = ((102400U - (padFront + padBack) * rowBytes) / rowBytes / rowAlign) * rowAlign;
    const uint32_t numSrcTiles = (M + tileRows - 1U) / tileRows;
    uint32_t outBatch = ((8192U / K) / wg32) * wg32;
    if (outBatch == 0U) outBatch = wg32;

    const uint32_t outBytesCap = (eb == 4U) ? 32768U : 16384U;
    const uint32_t idxByteOff  = 102400U + outBytesCap;
    const uint32_t idxUbOff    = idxByteOff + 32768U;
    const uint32_t subElems    = (eb == 4U) ? 3072U : 4096U;

    __ubuf__ uint8_t  *srcTile8  = reinterpret_cast<__ubuf__ uint8_t  *>(0U);
    __ubuf__ uint32_t *outTile32 = reinterpret_cast<__ubuf__ uint32_t *>(102400U);
    __ubuf__ uint16_t *outTile16 = reinterpret_cast<__ubuf__ uint16_t *>(102400U);
    __ubuf__ int32_t  *idxByte   = reinterpret_cast<__ubuf__ int32_t  *>(idxByteOff);
    __ubuf__ uint32_t *idxUb     = reinterpret_cast<__ubuf__ uint32_t *>(idxUbOff);
    __ubuf__ int32_t  *offUbI    = reinterpret_cast<__ubuf__ int32_t  *>(idxUbOff);
    __ubuf__ uint32_t *offUbU    = reinterpret_cast<__ubuf__ uint32_t *>(idxUbOff);
    __ubuf__ uint32_t *tmpUb32   = reinterpret_cast<__ubuf__ uint32_t *>(idxUbOff + subElems * 4U);
    __ubuf__ uint16_t *tmpUb16   = reinterpret_cast<__ubuf__ uint16_t *>(idxUbOff + subElems * 4U);
    __ubuf__ uint32_t *patExp    = reinterpret_cast<__ubuf__ uint32_t *>(195584U);
    __ubuf__ int32_t  *colOffPerm= reinterpret_cast<__ubuf__ int32_t  *>(195840U);

    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(0U), 0U, static_cast<uint8_t>((padFront * rowBytes + 255U) >> 8), 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>((padFront + tileRows) * rowBytes), 0U, 1U, 1, 1, 8, 8);
    if (K == 2U)      vector_dup(patExp, 0x03030303U, 1, 1, 1, 8, 8);
    else if (K == 4U) vector_dup(patExp, 0x0F0F0F0FU, 1, 1, 1, 8, 8);
    const bool pow2K = (K == 1U || K == 2U || K == 4U || K == 8U);
    if (K > 1U && pow2K) {
        for (uint32_t i = 0U; i < 64U; ++i) colOffPerm[i] = static_cast<int32_t>((i % K) * eb);
        set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);

    for (uint32_t outOff = 0U; outOff < numRows; outOff += outBatch) {
        const uint32_t cb = (numRows - outOff < outBatch) ? (numRows - outOff) : outBatch;
        const uint32_t gs = begin + outOff;
        __ubuf__ uint32_t *idxDst = (K == 1U) ? reinterpret_cast<__ubuf__ uint32_t *>(idxByte) : idxUb;
        if ((gs & 7U) == 0U) copy_gm_to_ubuf(idxDst, idxGm + gs, 0, 1, static_cast<uint16_t>((cb * 4U + 31U) >> 5), 0, 0);
        else copy_gm_to_ubuf_align_b32((__ubuf__ void *)idxDst, (__gm__ void *)(idxGm + gs), 0, 1, cb << 2, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        IssueSrcTileRt(srcTile8 + padFront * rowBytes, srcGm8, M, rowBytes, tileRows, 0U, eb);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        const uint32_t cbElems = cb * K, alignM = (eb == 4U) ? 63U : 127U;
        const uint32_t cbElemsPad = (cbElems + alignM) & ~alignM;
        const uint8_t rep32All = static_cast<uint8_t>(cbElemsPad >> 6);
        __ubuf__ int32_t *colOffOdd = reinterpret_cast<__ubuf__ int32_t *>(102400U + 14336U);
        uint32_t unit64 = 64U;

        if (K == 2U || K == 4U) {
            __ubuf__ uint32_t *brcbBuf = outTile32;
            for (uint32_t ro = 0U; ro < cb; ro += 256U) {
                const uint32_t nr = (cb - ro < 256U) ? (cb - ro) : 256U, nr8 = (nr + 7U) & ~7U;
                vbrcb(brcbBuf, idxUb + ro, 1, 8, static_cast<uint8_t>(nr8 >> 3)); pipe_barrier(PIPE_V);
                SetMaskCount(); set_vector_mask(0ULL, static_cast<uint64_t>(nr8) << 3);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(idxByte + ro * K), brcbBuf, patExp, 1, 1, 0, 8, 0);
                SetMaskNorm(); set_vector_mask(-1, -1); pipe_barrier(PIPE_V);
            }
        } else if (K == 8U) {
            for (uint32_t ro = 0U; ro < cb; ro += 1024U) {
                const uint32_t nr = (cb - ro < 1024U) ? (cb - ro) : 1024U, nr8 = (nr + 7U) & ~7U;
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(idxByte + ro * 8U), idxUb + ro, 1, 8, static_cast<uint8_t>(nr8 >> 3));
            }
            pipe_barrier(PIPE_V);
        } else if (K > 1U) {
            if (outOff > 0U) { set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4); }
            __ubuf__ int32_t *eMap = reinterpret_cast<__ubuf__ int32_t *>(102400U);
            const uint32_t m0 = 8U / GcGcd32(8U, K), chunkR = (512U / m0) * m0;
            unit64 = (64U / GcGcd32(64U, K)) * K;
            uint32_t p = 0U;
            for (uint32_t j = 0U; j < m0; ++j) for (uint32_t c = 0U; c < K; ++c) eMap[p++] = static_cast<int32_t>(j << 2);
            for (uint32_t i = 0U; i < unit64; ++i) colOffOdd[i] = static_cast<int32_t>((i % K) * eb);
            set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
            uint32_t built = m0;
            while (built < chunkR) {
                const uint32_t addR = (chunkR - built < built) ? (chunkR - built) : built;
                VaddsExact(eMap + built * K, eMap, static_cast<int32_t>(built << 2), addR * K);
                pipe_barrier(PIPE_V); built += addR;
            }
            for (uint32_t ro = 0U; ro < cb; ro += chunkR) {
                const uint32_t nr = (cb - ro < chunkR) ? (cb - ro) : chunkR;
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(idxByte + ro * K),
                        reinterpret_cast<__ubuf__ uint32_t *>(eMap), idxUbOff + (ro << 2), 8,
                        static_cast<uint8_t>((nr * K + 63U) >> 6));
            }
            pipe_barrier(PIPE_V);
        }
        if (cbElems < cbElemsPad) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
            for (uint32_t i = cbElems; i < cbElemsPad; ++i) idxByte[i] = 0;
            set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
        }
        vmuls(idxByte, idxByte, static_cast<int32_t>(rowBytes), rep32All, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        if (K > 1U) {
            if (pow2K) vadd(idxByte, idxByte, colOffPerm, rep32All, 1, 1, 1, 8, 8, 0);
            else for (uint32_t eo = 0U; eo < cbElemsPad; eo += unit64) {
                const uint32_t ne = (cbElemsPad - eo < unit64) ? (cbElemsPad - eo) : unit64;
                vadd(idxByte + eo, idxByte + eo, colOffOdd, static_cast<uint8_t>(ne >> 6), 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }

        for (uint32_t ti = 0U; ti < numSrcTiles; ++ti) {
            const uint32_t lo = ti * tileRows, curRows = (M - lo < tileRows) ? (M - lo) : tileRows;
            if (curRows < tileRows) {
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                __ubuf__ uint8_t *zPtr = srcTile8 + (padFront + curRows) * rowBytes;
                for (uint32_t b = 0U; b < rowBytes + 4U; ++b) zPtr[b] = 0U;
                set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            } else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }

            const int32_t shiftLoBytes = (static_cast<int32_t>(padFront) - static_cast<int32_t>(lo)) * static_cast<int32_t>(rowBytes);
            const int32_t hiBytes = static_cast<int32_t>((padFront + curRows) * rowBytes);
            for (uint32_t eo = 0U; eo < cbElems; eo += subElems) {
                const uint32_t ne = (cbElems - eo < subElems) ? (cbElems - eo) : subElems;
                const uint32_t padNe = (ne + alignM) & ~alignM;
                const uint8_t rep32 = static_cast<uint8_t>(padNe >> 6), rep16 = static_cast<uint8_t>(padNe >> 7);
                vadds(offUbI, idxByte + eo, shiftLoBytes, rep32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vmaxs(offUbI, offUbI, 0, rep32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vmins(offUbI, offUbI, hiBytes, rep32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                if (eb == 4U) {
                    __ubuf__ uint32_t *outCur = outTile32 + eo;
                    vgather((ti == 0U) ? outCur : tmpUb32, offUbU, 0U, 8, rep32);
                    if (ti > 0U) { pipe_barrier(PIPE_V); vor(reinterpret_cast<__ubuf__ uint16_t *>(outCur), reinterpret_cast<__ubuf__ uint16_t *>(outCur), reinterpret_cast<__ubuf__ uint16_t *>(tmpUb32), rep32, 1,1,1, 8,8,8); }
                } else {
                    __ubuf__ uint16_t *outCur = outTile16 + eo;
                    vgather((ti == 0U) ? outCur : tmpUb16, offUbU, 0U, 8, rep16);
                    if (ti > 0U) { pipe_barrier(PIPE_V); vor(outCur, outCur, tmpUb16, rep16, 1,1,1, 8,8,8); }
                }
                pipe_barrier(PIPE_V);
            }
            if (ti + 1U < numSrcTiles) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                IssueSrcTileRt(srcTile8 + padFront * rowBytes, srcGm8, M, rowBytes, tileRows, ti + 1U, eb);
            }
        }

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        StoreGenOutRt(outGm8, reinterpret_cast<__ubuf__ uint8_t *>(102400U), static_cast<uint64_t>(gs) * rowBytes, cb * rowBytes, eb);
        if (outOff + outBatch < numRows) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// COMPACT GENERAL KERNEL 4: NON-TEMPLATED REGIME D1 (UNALIGNED <= 2048 B, B4/B2/B1!)
// ============================================================================
template <uint32_t ROW_SHIFT>
__aicore__ inline void CopyPairAlignShiftNb2(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcGm8, uint64_t r0, uint64_t r1) {
    constexpr uint32_t LEN_B = 1U << ROW_SHIFT;
    constexpr uint64_t MAX_DIFF = 0x7FFFFFFFULL >> ROW_SHIFT;
    const uint64_t diff = r1 - r0 - 1ULL;
    if (diff <= MAX_DIFF) {
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp, (__gm__ void *)(srcGm8 + (r0 << ROW_SHIFT)),
                                  0, 2, LEN_B, 0, 0, static_cast<uint32_t>(diff << ROW_SHIFT), 0);
    } else {
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp,         (__gm__ void *)(srcGm8 + (r0 << ROW_SHIFT)), 0, 1, LEN_B, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)(dp + 32U), (__gm__ void *)(srcGm8 + (r1 << ROW_SHIFT)), 0, 1, LEN_B, 0, 0, 0, 0);
    }
}

template <uint32_t ROW_SHIFT>
__aicore__ inline void EmitD1ShiftNb2(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcGm8,
                                      const __ubuf__ uint32_t *ip32, uint32_t rem) {
    if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
        const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
        while (rem >= 8U) {
            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
            CopyPairAlignShiftNb2<ROW_SHIFT>(dp + 0U * 32U, srcGm8, p0 & 0xFFFFFFFFULL, p0 >> 32);
            CopyPairAlignShiftNb2<ROW_SHIFT>(dp + 2U * 32U, srcGm8, p1 & 0xFFFFFFFFULL, p1 >> 32);
            CopyPairAlignShiftNb2<ROW_SHIFT>(dp + 4U * 32U, srcGm8, p2 & 0xFFFFFFFFULL, p2 >> 32);
            CopyPairAlignShiftNb2<ROW_SHIFT>(dp + 6U * 32U, srcGm8, p3 & 0xFFFFFFFFULL, p3 >> 32);
            ip += 4U; dp += 256U; rem -= 8U;
        }
        ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
    }
    while (rem >= 2U) {
        CopyPairAlignShiftNb2<ROW_SHIFT>(dp, srcGm8, ip32[0], ip32[1]);
        ip32 += 2U; dp += 64U; rem -= 2U;
    }
    if (rem > 0U) {
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp, (__gm__ void *)(srcGm8 + (static_cast<uint64_t>(ip32[0]) << ROW_SHIFT)),
                                  0, 1, 1U << ROW_SHIFT, 0, 0, 0, 0);
    }
}

__aicore__ inline void CopyPairAlignRtNb2(__ubuf__ uint8_t *dp, __gm__ uint8_t *srcGm8,
                                          uint64_t r0, uint64_t r1, uint32_t rowBytes,
                                          uint32_t stride32B, uint64_t maxDiff, uint32_t eb) {
    const uint64_t diff = r1 - r0 - 1ULL;
    if (diff <= maxDiff) {
        CopyGmToUbAlignRt(dp, srcGm8 + r0 * rowBytes, 2U, rowBytes, static_cast<uint32_t>(diff * rowBytes), eb);
    } else {
        CopyGmToUbAlignRt(dp,             srcGm8 + r0 * rowBytes, 1U, rowBytes, 0U, eb);
        CopyGmToUbAlignRt(dp + stride32B, srcGm8 + r1 * rowBytes, 1U, rowBytes, 0U, eb);
    }
}



// --- Standalone Key 16: 112 KB Raw-u16 Zero-Workspace Src-Tiled Entry ---
__aicore__ inline void RunSrcTiledEntry(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                        const GatherCooTilingData &tiling) {
    ICachePreLoad(4);
    const uint32_t M  = tiling.rows;
    const uint32_t E  = tiling.length;
    const uint32_t K  = tiling.width;
    const uint32_t pg = tiling.writeGroup;
    const uint32_t EB = tiling.aicBase;
    const uint32_t groups = (E + pg - 1U) / pg;
    const uint32_t core   = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t cores  = static_cast<uint32_t>(GetBlockNum());
    if (core >= cores) return;
    const uint32_t gLo   = static_cast<uint32_t>((static_cast<uint64_t>(groups) * core) / cores);
    const uint32_t gHi   = static_cast<uint32_t>((static_cast<uint64_t>(groups) * (core + 1U)) / cores);
    const uint32_t begin = gLo * pg;
    const uint32_t end   = (gHi * pg < E) ? (gHi * pg) : E;
    if (begin >= end) return;
    RunSrcTiledCore(src, index, out, M, K, EB, begin, end - begin);
}

// --- Standalone Key 15: Lean L2-Bypass Streaming Kernel (Regime C + 6-slot D2 + Chunked Fallback) ---
__aicore__ inline void RunGeneralBypassAiv(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                           const GatherCooTilingData &tiling) {
    ICachePreLoad(4);
    const uint32_t E  = tiling.length;
    const uint32_t K  = tiling.width;
    const uint32_t pg = tiling.writeGroup;
    const uint32_t flags = tiling.aicTiles;
    const uint32_t EB = tiling.aicBase;
    const uint32_t rowBytes = K * EB;
    const bool bypassOut = (flags & 1U) != 0U;
    const bool bypassSrc = (flags & 2U) != 0U;

    const uint32_t groups = (E + pg - 1U) / pg;
    const uint32_t core   = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t cores  = static_cast<uint32_t>(GetBlockNum());
    if (core >= cores) return;
    const uint32_t gLo   = static_cast<uint32_t>((static_cast<uint64_t>(groups) * core) / cores);
    const uint32_t gHi   = static_cast<uint32_t>((static_cast<uint64_t>(groups) * (core + 1U)) / cores);
    const uint32_t begin = gLo * pg;
    const uint32_t end   = (gHi * pg < E) ? (gHi * pg) : E;
    if (begin >= end) return;
    const uint32_t numRows = end - begin;

    __gm__ uint8_t  *srcB = ApplyOutL2(reinterpret_cast<__gm__ uint8_t *>(src), bypassSrc);
    __gm__ uint32_t *idxGm = reinterpret_cast<__gm__ uint32_t *>(index);
    __gm__ uint8_t  *outB = ApplyOutL2(reinterpret_cast<__gm__ uint8_t *>(out), bypassOut);
    const bool aligned32 = ((rowBytes & 31U) == 0U);

    // Sub-path 1: 32B-aligned rowBytes <= 16384 B (exact v168a Regime C streaming ring + L2 bypass!)
    if (aligned32 && rowBytes <= 16384U) {
        const uint32_t K32 = rowBytes >> 2;
        const uint16_t blksPerRow = static_cast<uint16_t>(rowBytes >> 5);
        __gm__ uint32_t *srcGm = reinterpret_cast<__gm__ uint32_t *>(srcB);
        __gm__ uint32_t *outGm = reinterpret_cast<__gm__ uint32_t *>(outB);

        constexpr uint32_t IDX_CHUNK = 2048U;
        const bool useSixSlots = (rowBytes >= 2048U);
        const uint32_t numSlots = useSixSlots ? 6U : 4U;
        const uint32_t slotCap  = useSixSlots ? 27648U : 40960U;
        uint32_t batch = slotCap / rowBytes;
        if (batch > 256U) batch = 256U;
        if (batch >= 16U) batch &= ~15U;
        else if (batch >= 4U) batch &= ~3U;
        if (batch == 0U) batch = 1U;

        __ubuf__ uint32_t *idxSlot[2] = {
            reinterpret_cast<__ubuf__ uint32_t *>(0U),
            reinterpret_cast<__ubuf__ uint32_t *>(12288U),
        };
        __ubuf__ uint32_t *outRing[6] = {
            reinterpret_cast<__ubuf__ uint32_t *>(24576U + 0U * slotCap),
            reinterpret_cast<__ubuf__ uint32_t *>(24576U + 1U * slotCap),
            reinterpret_cast<__ubuf__ uint32_t *>(24576U + 2U * slotCap),
            reinterpret_cast<__ubuf__ uint32_t *>(24576U + 3U * slotCap),
            reinterpret_cast<__ubuf__ uint32_t *>(24576U + 4U * slotCap),
            reinterpret_cast<__ubuf__ uint32_t *>(24576U + 5U * slotCap),
        };

        const uint32_t totalChunks = (numRows + IDX_CHUNK - 1U) / IDX_CHUNK;
        const event_t idxEv[2] = {EVENT_ID6, EVENT_ID7};
        {
            const uint32_t cl0 = (numRows < IDX_CHUNK) ? numRows : IDX_CHUNK;
            const uint32_t ga0 = begin & ~7U;
            const uint32_t sub0 = begin - ga0;
            const uint32_t tot0 = sub0 + cl0;
            const uint32_t lead0 = (tot0 < 64U) ? tot0 : 64U;
            copy_gm_to_ubuf(idxSlot[0], idxGm + ga0, 0, 1, static_cast<uint16_t>((lead0 * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            if (tot0 > lead0) {
                copy_gm_to_ubuf(idxSlot[0] + lead0, idxGm + ga0 + lead0, 0, 1,
                                static_cast<uint16_t>(((tot0 - lead0) * 4U + 31U) / 32U), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        }
        if (totalChunks > 1U) {
            const uint32_t rem1 = numRows - IDX_CHUNK;
            const uint32_t cl1 = (rem1 < IDX_CHUNK) ? rem1 : IDX_CHUNK;
            const uint32_t gs1 = begin + IDX_CHUNK;
            const uint32_t ga1 = gs1 & ~7U;
            const uint32_t sub1 = gs1 - ga1;
            copy_gm_to_ubuf(idxSlot[1], idxGm + ga1, 0, 1,
                            static_cast<uint16_t>(((sub1 + cl1) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
        }

        const uint32_t firstLead = (batch >= 48U) ? (16U + (core & 3U) * 8U)
                                 : (batch >= 24U) ? (4U  + (core & 3U) * 4U)
                                                  : batch;
        uint32_t totalTilesAll = 0U;
        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            if (ci == 0U && cl > firstLead) {
                totalTilesAll += 1U + (cl - firstLead + batch - 1U) / batch;
            } else {
                totalTilesAll += (cl + batch - 1U) / batch;
            }
        }

        uint32_t slot = 0U, tileGlobal = 0U;
        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t sIdx = ci & 1U;
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            const uint32_t gs = begin + cr;
            const uint32_t sub = gs - (gs & ~7U);
            const __ubuf__ uint32_t *idBase = idxSlot[sIdx] + sub;

            if (ci == 0U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            else          wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);

            uint32_t off = 0U, localTile = 0U;
            while (off < cl) {
                if (ci == 0U && localTile == 1U) wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
                const uint32_t want = (ci == 0U && localTile == 0U && cl > firstLead) ? firstLead : batch;
                const uint32_t cb = (cl - off < want) ? (cl - off) : want;

                if (tileGlobal >= numSlots) {
                    if (useSixSlots) WaitMte3ToMte2<6U>(slot);
                    else             WaitMte3ToMte2<4U>(slot);
                }
                __ubuf__ uint32_t *dst = outRing[slot];
                __ubuf__ uint8_t  *dstB = reinterpret_cast<__ubuf__ uint8_t *>(dst);
                const __ubuf__ uint32_t *ip32 = idBase + off;

                if (rowBytes == 32U)        EmitAlignedRowsShift<5U,  1U>(dstB, srcB, ip32, cb);
                else if (rowBytes == 64U)   EmitAlignedRowsShift<6U,  2U>(dstB, srcB, ip32, cb);
                else if (rowBytes == 128U)  EmitAlignedRowsShift<7U,  4U>(dstB, srcB, ip32, cb);
                else if (rowBytes == 256U)  EmitAlignedRowsShift<8U,  8U>(dstB, srcB, ip32, cb);
                else if (rowBytes == 512U)  EmitAlignedRowsShift<9U,  16U>(dstB, srcB, ip32, cb);
                else if (rowBytes == 1024U) EmitAlignedRowsShift<10U, 32U>(dstB, srcB, ip32, cb);
                else {
                    __ubuf__ uint32_t *dp = dst;
                    uint32_t rem = cb;
                    if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                        const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                        while (rem >= 8U) {
                            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                            copy_gm_to_ubuf(dp + 0U * K32, srcGm + (p0 & 0xFFFFFFFFULL) * K32, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 1U * K32, srcGm + (p0 >> 32)           * K32, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 2U * K32, srcGm + (p1 & 0xFFFFFFFFULL) * K32, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 3U * K32, srcGm + (p1 >> 32)           * K32, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 4U * K32, srcGm + (p2 & 0xFFFFFFFFULL) * K32, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 5U * K32, srcGm + (p2 >> 32)           * K32, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 6U * K32, srcGm + (p3 & 0xFFFFFFFFULL) * K32, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 7U * K32, srcGm + (p3 >> 32)           * K32, 0, 1, blksPerRow, 0, 0);
                            ip += 4U; dp += 8U * K32; rem -= 8U;
                        }
                        ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
                    }
                    while (rem >= 2U) {
                        const uint64_t r0 = ip32[0], r1 = ip32[1];
                        copy_gm_to_ubuf(dp + 0U * K32, srcGm + r0 * K32, 0, 1, blksPerRow, 0, 0);
                        copy_gm_to_ubuf(dp + 1U * K32, srcGm + r1 * K32, 0, 1, blksPerRow, 0, 0);
                        ip32 += 2U; dp += 2U * K32; rem -= 2U;
                    }
                    if (rem > 0U) {
                        const uint64_t r0 = ip32[0];
                        copy_gm_to_ubuf(dp, srcGm + r0 * K32, 0, 1, blksPerRow, 0, 0);
                    }
                }

                if (useSixSlots) SyncMte2ToMte3<6U>(slot);
                else             SyncMte2ToMte3<4U>(slot);
                copy_ubuf_to_gm(outGm + static_cast<uint64_t>(begin + cr + off) * K32, dst,
                                0, 1, static_cast<uint16_t>(cb * blksPerRow), 0, 0);
                if (tileGlobal + numSlots < totalTilesAll) {
                    if (useSixSlots) SetMte3ToMte2<6U>(slot);
                    else             SetMte3ToMte2<4U>(slot);
                }

                off += cb;
                ++localTile;
                ++tileGlobal;
                ++slot;
                if (slot == numSlots) slot = 0U;
            }
            if (ci == 0U && localTile <= 1U) wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
            if (ci + 2U < totalChunks) {
                set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                const uint32_t nCr = (ci + 2U) * IDX_CHUNK;
                const uint32_t nCl = (numRows - nCr < IDX_CHUNK) ? (numRows - nCr) : IDX_CHUNK;
                const uint32_t nGs = begin + nCr;
                const uint32_t nGa = nGs & ~7U;
                const uint32_t nSub = nGs - nGa;
                copy_gm_to_ubuf(idxSlot[sIdx], idxGm + nGa, 0, 1,
                                static_cast<uint16_t>(((nSub + nCl) * 4U + 31U) / 32U), 0, 0);
                set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
            }
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Sub-path 2: Unaligned rowBytes <= 27648 B — 6-slot align ring + L2 bypass (x13 1.35x + all unaligned knapsack!)
    const uint32_t stride32Bytes = (rowBytes + 31U) & ~31U;
    if (stride32Bytes <= 27648U) {
        constexpr uint32_t IDX_CHUNK = 2048U;
        constexpr uint32_t SLOT_CAP  = 27648U;
        uint32_t batch = SLOT_CAP / stride32Bytes;
        if (batch > 256U) batch = 256U;
        if (batch >= 16U) batch &= ~15U;
        else if (batch >= 4U) batch &= ~3U;
        if (batch == 0U) batch = 1U;

        __ubuf__ uint32_t *idxSlot[2] = {
            reinterpret_cast<__ubuf__ uint32_t *>(0U),
            reinterpret_cast<__ubuf__ uint32_t *>(12288U),
        };
        __ubuf__ uint8_t *outRing[6] = {
            reinterpret_cast<__ubuf__ uint8_t *>(24576U + 0U * SLOT_CAP),
            reinterpret_cast<__ubuf__ uint8_t *>(24576U + 1U * SLOT_CAP),
            reinterpret_cast<__ubuf__ uint8_t *>(24576U + 2U * SLOT_CAP),
            reinterpret_cast<__ubuf__ uint8_t *>(24576U + 3U * SLOT_CAP),
            reinterpret_cast<__ubuf__ uint8_t *>(24576U + 4U * SLOT_CAP),
            reinterpret_cast<__ubuf__ uint8_t *>(24576U + 5U * SLOT_CAP),
        };

        const uint32_t totalChunks = (numRows + IDX_CHUNK - 1U) / IDX_CHUNK;
        const event_t idxEv[2] = {EVENT_ID6, EVENT_ID7};
        {
            const uint32_t cl0 = (numRows < IDX_CHUNK) ? numRows : IDX_CHUNK;
            const uint32_t ga0 = begin & ~7U;
            const uint32_t sub0 = begin - ga0;
            const uint32_t tot0 = sub0 + cl0;
            const uint32_t lead0 = (tot0 < 64U) ? tot0 : 64U;
            copy_gm_to_ubuf(idxSlot[0], idxGm + ga0, 0, 1, static_cast<uint16_t>((lead0 * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            if (tot0 > lead0) {
                copy_gm_to_ubuf(idxSlot[0] + lead0, idxGm + ga0 + lead0, 0, 1,
                                static_cast<uint16_t>(((tot0 - lead0) * 4U + 31U) / 32U), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        }
        if (totalChunks > 1U) {
            const uint32_t rem1 = numRows - IDX_CHUNK;
            const uint32_t cl1 = (rem1 < IDX_CHUNK) ? rem1 : IDX_CHUNK;
            const uint32_t gs1 = begin + IDX_CHUNK;
            const uint32_t ga1 = gs1 & ~7U;
            const uint32_t sub1 = gs1 - ga1;
            copy_gm_to_ubuf(idxSlot[1], idxGm + ga1, 0, 1,
                            static_cast<uint16_t>(((sub1 + cl1) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
        }

        const uint32_t firstLead = (batch >= 48U) ? (16U + (core & 3U) * 8U) : batch;
        uint32_t totalTilesAll = 0U;
        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            if (ci == 0U && cl > firstLead) {
                totalTilesAll += 1U + (cl - firstLead + batch - 1U) / batch;
            } else {
                totalTilesAll += (cl + batch - 1U) / batch;
            }
        }

        uint32_t slot = 0U, tileGlobal = 0U;
        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t sIdx = ci & 1U;
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            const uint32_t gs = begin + cr;
            const uint32_t sub = gs - (gs & ~7U);
            const __ubuf__ uint32_t *idBase = idxSlot[sIdx] + sub;

            if (ci == 0U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            else          wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);

            uint32_t off = 0U, localTile = 0U;
            while (off < cl) {
                if (ci == 0U && localTile == 1U) wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
                const uint32_t want = (ci == 0U && localTile == 0U && cl > firstLead) ? firstLead : batch;
                const uint32_t cb = (cl - off < want) ? (cl - off) : want;

                if (tileGlobal >= 6U) WaitMte3ToMte2<6U>(slot);
                __ubuf__ uint8_t *dst = outRing[slot];
                __ubuf__ uint8_t *dp = dst;
                const __ubuf__ uint32_t *ip32 = idBase + off;
                uint32_t rem = cb;
                while (rem >= 2U) {
                    const uint64_t r0 = ip32[0], r1 = ip32[1];
                    CopyGmToUbAlignRt(dp,                 srcB + r0 * rowBytes, 1U, rowBytes, 0U, EB);
                    CopyGmToUbAlignRt(dp + stride32Bytes, srcB + r1 * rowBytes, 1U, rowBytes, 0U, EB);
                    ip32 += 2U; dp += 2U * stride32Bytes; rem -= 2U;
                }
                if (rem > 0U) {
                    const uint64_t r0 = ip32[0];
                    CopyGmToUbAlignRt(dp, srcB + r0 * rowBytes, 1U, rowBytes, 0U, EB);
                }

                SyncMte2ToMte3<6U>(slot);
                CopyUbToGmAlignRt(outB + static_cast<uint64_t>(begin + cr + off) * rowBytes,
                                  dst, static_cast<uint16_t>(cb), rowBytes, EB);
                if (tileGlobal + 6U < totalTilesAll) SetMte3ToMte2<6U>(slot);

                off += cb;
                ++localTile;
                ++tileGlobal;
                slot = (slot == 5U) ? 0U : (slot + 1U);
            }
            if (ci == 0U && localTile <= 1U) wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
            if (ci + 2U < totalChunks) {
                set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                const uint32_t nCr = (ci + 2U) * IDX_CHUNK;
                const uint32_t nCl = (numRows - nCr < IDX_CHUNK) ? (numRows - nCr) : IDX_CHUNK;
                const uint32_t nGs = begin + nCr;
                const uint32_t nGa = nGs & ~7U;
                const uint32_t nSub = nGs - nGa;
                copy_gm_to_ubuf(idxSlot[sIdx], idxGm + nGa, 0, 1,
                                static_cast<uint16_t>(((nSub + nCl) * 4U + 31U) / 32U), 0, 0);
                set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
            }
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Sub-path 3: Safe 2-slot chunked streaming for ultra-wide rows (rowBytes > 27648 B)
    constexpr uint32_t CHUNK_B = 65536U;
    __ubuf__ uint32_t *idxUb = reinterpret_cast<__ubuf__ uint32_t *>(0U);
    __ubuf__ uint8_t  *buf[2] = {
        reinterpret_cast<__ubuf__ uint8_t *>(24576U),
        reinterpret_cast<__ubuf__ uint8_t *>(24576U + CHUNK_B),
    };
    constexpr uint32_t IDX_BLK = 2048U;
    uint32_t slot = 0U, step = 0U;
    for (uint32_t cr = 0U; cr < numRows; cr += IDX_BLK) {
        const uint32_t cl = (numRows - cr < IDX_BLK) ? (numRows - cr) : IDX_BLK;
        const uint32_t gs = begin + cr;
        const uint32_t ga = gs & ~7U;
        const uint32_t sub = gs - ga;
        copy_gm_to_ubuf(idxUb, idxGm + ga, 0, 1, static_cast<uint16_t>(((sub + cl) * 4U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        for (uint32_t i = 0U; i < cl; ++i) {
            const uint64_t r = idxUb[sub + i];
            const uint64_t sOff = r * rowBytes;
            const uint64_t oOff = static_cast<uint64_t>(gs + i) * rowBytes;
            for (uint32_t bo = 0U; bo < rowBytes; bo += CHUNK_B) {
                const uint32_t cur = (rowBytes - bo < CHUNK_B) ? (rowBytes - bo) : CHUNK_B;
                const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                if (step >= 2U) wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
                if ((cur & 31U) == 0U) {
                    copy_gm_to_ubuf(buf[slot], srcB + sOff + bo, 0, 1, static_cast<uint16_t>(cur >> 5), 0, 0);
                } else {
                    CopyGmToUbAlignRt(buf[slot], srcB + sOff + bo, 1U, cur, 0U, EB);
                }
                set_flag(PIPE_MTE2, PIPE_MTE3, ev);
                wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
                if ((cur & 31U) == 0U) {
                    copy_ubuf_to_gm(outB + oOff + bo, buf[slot], 0, 1, static_cast<uint16_t>(cur >> 5), 0, 0);
                } else {
                    CopyUbToGmAlignRt(outB + oOff + bo, buf[slot], 1U, cur, EB);
                }
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
                slot ^= 1U;
                ++step;
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
    }
    if (step >= 1U) wait_flag(PIPE_MTE3, PIPE_MTE2, ((step - 1U) & 1U) ? EVENT_ID1 : EVENT_ID0);
    if (step >= 2U) wait_flag(PIPE_MTE3, PIPE_MTE2, ((step - 2U) & 1U) ? EVENT_ID1 : EVENT_ID0);
    pipe_barrier(PIPE_MTE3);
}

// --- Regime B/C/D Unified Generalized Vector Dispatcher (v168) ---
template <typename Bits>
__aicore__ inline void RunGeneralV168(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                      const GatherCooTilingData &tiling) {
    ICachePreLoad(4);
    const uint32_t M = tiling.rows;
    const uint32_t E = tiling.length;
    const uint32_t K = tiling.width;
    const uint32_t pg = tiling.writeGroup;
    constexpr uint32_t EB = static_cast<uint32_t>(sizeof(Bits));
    const uint32_t rowBytes = K * EB;

    const uint32_t groups = (E + pg - 1U) / pg;
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t cores = static_cast<uint32_t>(GetBlockNum());
    if (core >= cores) return;
    const uint32_t gLo = static_cast<uint32_t>((static_cast<uint64_t>(groups) * core) / cores);
    const uint32_t gHi = static_cast<uint32_t>((static_cast<uint64_t>(groups) * (core + 1U)) / cores);
    const uint32_t begin = gLo * pg;
    const uint32_t end = (gHi * pg < E) ? (gHi * pg) : E;
    if (begin >= end) return;
    const uint32_t numRows = end - begin;

    __gm__ Bits *srcGm = reinterpret_cast<__gm__ Bits *>(src);
    __gm__ uint32_t *idxGm = reinterpret_cast<__gm__ uint32_t *>(index);
    __gm__ Bits *outGm = reinterpret_cast<__gm__ Bits *>(out);

    const uint64_t srcBytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(rowBytes);
    const bool aligned32 = ((rowBytes & 31U) == 0U);
    const uint64_t resLimit = 131072ULL;
    const bool widthOk = aligned32 ? (rowBytes <= 16384U)
                                   : ((EB == 1U && srcBytes > 65536ULL) ? (K <= 1024U) : (K <= 2048U));
    const bool residentSrc = widthOk && (srcBytes <= resLimit) &&
                             ((E >= 16U && static_cast<uint64_t>(E) * 2ULL >= M) ||
                              (srcBytes <= 4096ULL && E >= 8U));

    // ========================================================================
    // REGIME B: PURE-PIPE_V UB-RESIDENT GATHER (UP TO 128 KB SRC FOR ALL DTYPES!)
    // ========================================================================
    if (residentSrc) {
        set_mask_norm();
        set_vector_mask(-1, -1);

        constexpr bool isOddU8 = (EB == 1U);
        const bool unpackU8  = isOddU8 && !aligned32 && (srcBytes <= 65536ULL);
        const bool byteSelU8 = isOddU8 && !aligned32 && (srcBytes >  65536ULL);
        const uint32_t srcBytes32 = static_cast<uint32_t>(srcBytes);
        const uint32_t srcSpan = unpackU8
            ? (((srcBytes32 << 1) + 255U) & ~255U)
            : ((srcBytes32 + 255U) & ~255U);

        // Dynamic UB layout strictly bounded <= 196608 B:
        //   [0 .. srcSpan):                  srcUb (or unpacked half srcUb16 <= 131072 B)
        //   [srcSpan .. srcSpan+4096):       idxSlot[0..1] (2 x 2048 B = 512 int32 each; IDX_CHUNK=384)
        //   [srcSpan+4096 .. srcSpan+30720): aux (26624 B: expMap 8K, colOff 8K, offUb+consts 8K, idxScaled 2K)
        //   [srcSpan+30720 .. 196608):       outSlot[0..1] (2 x outCap, outCap >= 17408 B!)
        const uint32_t idx0Off = srcSpan;
        const uint32_t idx1Off = srcSpan + 2048U;
        const uint32_t aux0Off = srcSpan + 4096U;
        const uint32_t aux1Off = srcSpan + 12288U;
        const uint32_t aux2Off = srcSpan + 20480U;
        const uint32_t idxScOff = srcSpan + 28672U;
        const uint32_t outCap = ((196608U - (srcSpan + 30720U)) / 2U) & ~255U;
        const uint32_t out0Off = srcSpan + 30720U;
        const uint32_t out1Off = out0Off + outCap;

        __ubuf__ Bits *srcUb = reinterpret_cast<__ubuf__ Bits *>(0U);
        __ubuf__ uint32_t *idxSlot[2] = {
            reinterpret_cast<__ubuf__ uint32_t *>(idx0Off),
            reinterpret_cast<__ubuf__ uint32_t *>(idx1Off),
        };
        __ubuf__ int32_t *aux0I = reinterpret_cast<__ubuf__ int32_t *>(aux0Off);
        __ubuf__ int32_t *aux1I = reinterpret_cast<__ubuf__ int32_t *>(aux1Off);
        __ubuf__ uint32_t *aux2U = reinterpret_cast<__ubuf__ uint32_t *>(aux2Off);
        __ubuf__ int32_t *idxScI = reinterpret_cast<__ubuf__ int32_t *>(idxScOff);
        __ubuf__ Bits *outSlot[2] = {
            reinterpret_cast<__ubuf__ Bits *>(out0Off),
            reinterpret_cast<__ubuf__ Bits *>(out1Off),
        };

        // Load src into UB (for oddU8 <= 64KB, temporarily load to 131072U then vconv_u82f16 -> 0U)
        if (unpackU8) {
            __ubuf__ uint8_t *tmpSrc8 = reinterpret_cast<__ubuf__ uint8_t *>(131072U);
            if ((srcBytes32 & 31U) == 0U) {
                copy_gm_to_ubuf(tmpSrc8, reinterpret_cast<__gm__ uint8_t *>(srcGm), 0, 1,
                                static_cast<uint16_t>(srcBytes32 >> 5), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b8((__ubuf__ void *)tmpSrc8, (__gm__ void *)srcGm, 0, 1, srcBytes32, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            __ubuf__ half *srcUb16 = reinterpret_cast<__ubuf__ half *>(0U);
            uint32_t remRep = (srcBytes32 + 127U) >> 7;
            uint32_t elemOff = 0U;
            while (remRep > 0U) {
                const uint32_t r = (remRep > 255U) ? 255U : remRep;
                vconv_u82f16(srcUb16 + elemOff, tmpSrc8 + elemOff, static_cast<uint8_t>(r), 1, 1, 8, 4);
                elemOff += r << 7;
                remRep -= r;
            }
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        } else {
            if ((srcBytes32 & 31U) == 0U) {
                copy_gm_to_ubuf(srcUb, srcGm, 0, 1, static_cast<uint16_t>(srcBytes32 >> 5), 0, 0);
            } else {
                CopyGmToUbAlign<Bits>(srcUb, srcGm, 1U, srcBytes32, 0U);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        }

        // Pre-zero idxSlot[0..1] in vector cycles -> ZERO scalar tail zeroing loop!
        constexpr uint32_t IDX_CHUNK = 384U; // multiple of 32, 64, 128; +128 guard = 512 ints = 2048 B
        const uint32_t totalChunks = (numRows + IDX_CHUNK - 1U) / IDX_CHUNK;
        const uint8_t zeroRep0 = (totalChunks == 1U && numRows <= 64U) ? 2U : 8U;
        vector_dup(idxSlot[0], 0U, zeroRep0, 1, 1, 8, 8);
        if (totalChunks > 1U) vector_dup(idxSlot[1], 0U, 8, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

        // Prefetch first 1..2 chunks of indices (aligned to offset 0!)
        const event_t idxEv[2] = {EVENT_ID4, EVENT_ID5};
        {
            const uint32_t cl0 = (numRows < IDX_CHUNK) ? numRows : IDX_CHUNK;
            if (((begin & 7U) == 0U) && ((cl0 & 7U) == 0U)) {
                copy_gm_to_ubuf(idxSlot[0], idxGm + begin, 0, 1, static_cast<uint16_t>(cl0 >> 3), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b32((__ubuf__ void *)idxSlot[0], (__gm__ void *)(idxGm + begin),
                                          0, 1, cl0 << 2, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
            set_flag(PIPE_MTE2, PIPE_V, idxEv[0]);
        }
        if (totalChunks > 1U) {
            const uint32_t rem1 = numRows - IDX_CHUNK;
            const uint32_t cl1 = (rem1 < IDX_CHUNK) ? rem1 : IDX_CHUNK;
            if ((((begin + IDX_CHUNK) & 7U) == 0U) && ((cl1 & 7U) == 0U)) {
                copy_gm_to_ubuf(idxSlot[1], idxGm + begin + IDX_CHUNK, 0, 1, static_cast<uint16_t>(cl1 >> 3), 0, 0);
            } else {
                copy_gm_to_ubuf_align_b32((__ubuf__ void *)idxSlot[1], (__gm__ void *)(idxGm + begin + IDX_CHUNK),
                                          0, 1, cl1 << 2, 0, 0, 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
            set_flag(PIPE_MTE2, PIPE_V, idxEv[1]);
        }

        const uint32_t effEB = unpackU8 ? 2U : EB;
        const uint32_t effRowBytes = K * effEB;
        uint32_t mode = 9U;
        if (aligned32) {
            if (rowBytes == 32U)       mode = 0U;
            else if (rowBytes == 64U)  mode = 1U;
            else if (rowBytes == 128U) mode = 2U;
            else if (rowBytes == 256U) mode = 3U;
            else                       mode = 4U;
        } else {
            if (K == 1U)                     mode = 5U;
            else if (K == 2U)                mode = 6U;
            else if (K == 4U)                mode = 7U;
            else if (K == 8U && effEB <= 2U) mode = 8U;
            else                             mode = 9U;
        }

        const uint32_t usableOut = outCap - 256U;
        uint32_t outBatch = usableOut / rowBytes;
        if (outBatch > IDX_CHUNK) outBatch = IDX_CHUNK;
        if (mode == 1U && outBatch > 256U) outBatch = 256U;
        else if (mode == 2U && outBatch > 128U) outBatch = 128U;
        else if (mode == 3U && outBatch > 64U)  outBatch = 64U;
        else if (mode == 6U && outBatch > 256U) outBatch = 256U;
        else if (mode == 7U && outBatch > 256U) outBatch = 256U;
        else if (mode == 8U && outBatch > 256U) outBatch = 256U;
        else if (mode == 9U) {
            const uint32_t lim = (byteSelU8 ? 1024U : 2048U) / K;
            if (outBatch > lim) outBatch = lim;
        }
        if (unpackU8) {
            const uint32_t limU8 = 2048U / K;
            if (outBatch > limU8) outBatch = limU8;
        } else if (byteSelU8) {
            const uint32_t limBS = 1024U / K;
            if (outBatch > limBS) outBatch = limBS;
        }
        if (aligned32 && (rowBytes >> 5) * outBatch > 2040U) {
            outBatch = 2040U / (rowBytes >> 5);
        }
        const uint32_t wg32 = 32U / GcGcd32(32U, rowBytes);
        const uint32_t alignRows = (wg32 > 8U) ? wg32 : 8U;
        if (outBatch >= alignRows) outBatch = (outBatch / alignRows) * alignRows;
        else if (outBatch >= wg32) outBatch = (outBatch / wg32) * wg32;
        if (outBatch == 0U) outBatch = 1U;

        // Precompute constants once per core (overlapped with MTE2 src+idx loads!)
        __ubuf__ uint16_t *patEven16 = reinterpret_cast<__ubuf__ uint16_t *>(aux2Off + 7424U); // 256 B (byteSelU8)
        __ubuf__ int32_t  *colConst  = reinterpret_cast<__ubuf__ int32_t  *>(aux2Off + 7680U); // 256 B
        __ubuf__ uint32_t *patConst  = reinterpret_cast<__ubuf__ uint32_t *>(aux2Off + 7936U); // 256 B
        if (byteSelU8) {
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(patEven16), 0x55555555U, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if (mode == 1U || mode == 2U || mode == 3U || mode == 6U || mode == 7U || mode == 8U) {
            const uint32_t step = (mode <= 3U) ? 32U : effEB;
            const uint32_t perRow = (mode == 1U || mode == 6U) ? 2U
                                  : (mode == 2U || mode == 7U) ? 4U : 8U;
            for (uint32_t i = 0U; i < 8U; ++i) {
                colConst[i] = static_cast<int32_t>((i % perRow) * step);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
            if (mode == 1U || mode == 6U) {
                vector_dup(patConst, 0x03030303U, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            } else if (mode == 2U || mode == 7U) {
                vector_dup(patConst, 0x0F0F0F0FU, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        } else if (mode == 9U) {
            // Vector-doubled expMap (aux0I) & colOff (aux1I) — ONLY m0*K scalar writes!
            const uint32_t m0 = 8U / GcGcd32(8U, K);
            const uint32_t seedRows = (m0 < outBatch) ? m0 : outBatch;
            uint32_t p = 0U;
            for (uint32_t j = 0U; j < seedRows; ++j) {
                const int32_t jb = static_cast<int32_t>(j << 2);
                for (uint32_t c = 0U; c < K; ++c) {
                    aux0I[p] = jb;
                    aux1I[p] = static_cast<int32_t>(c * effEB);
                    ++p;
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
            uint32_t built = seedRows;
            while (built < outBatch) {
                const uint32_t addR = (outBatch - built < built) ? (outBatch - built) : built;
                const uint32_t nE = addR * K;
                VaddsExact(aux0I + built * K, aux0I, static_cast<int32_t>(built << 2), nE);
                VaddsExact(aux1I + built * K, aux1I, 0, nE);
                pipe_barrier(PIPE_V);
                built += addR;
            }
            const uint32_t totMax = outBatch * K;
            const uint32_t alignM = (effEB == 4U) ? 63U : 127U;
            const uint32_t padMax = (totMax + alignM) & ~alignM;
            const uint32_t maxLim = byteSelU8 ? 1024U : 2048U;
            if (padMax > totMax) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                for (uint32_t i = totMax; i < padMax && i < maxLim; ++i) {
                    aux0I[i] = 0;
                    aux1I[i] = 0;
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID6);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
            }
        }

        if (!unpackU8) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        }

        const event_t outFreeEv[2] = {EVENT_ID0, EVENT_ID1};
        uint32_t sOut = 0U, tileIdx = 0U;

        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t sIdx = ci & 1U;
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
            wait_flag(PIPE_MTE2, PIPE_V, idxEv[sIdx]);

            // Pre-scale entire chunk indices in PIPE_V once if mode != 4!
            if (mode != 4U) {
                const uint32_t clPad64 = (cl + 63U) & ~63U;
                const int32_t scaleVal = static_cast<int32_t>(effRowBytes);
                vmuls(idxScI, reinterpret_cast<__ubuf__ int32_t *>(idxSlot[sIdx]), scaleVal,
                      static_cast<uint8_t>(clPad64 >> 6), 1, 1, 8, 8);
                if (clPad64 < 512U && !(totalChunks == 1U && numRows <= 64U)) {
                    const uint32_t gRep = (512U - clPad64) >> 6;
                    if (gRep > 0U) vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(idxScI + clPad64), 0U,
                                              static_cast<uint8_t>(gRep), 1, 1, 8, 8);
                } else if (totalChunks == 1U && numRows <= 64U) {
                    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(idxScI + 64U), 0U, 1, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
            }

            for (uint32_t off = 0U; off < cl; off += outBatch) {
                const uint32_t cb = (cl - off < outBatch) ? (cl - off) : outBatch;
                if (tileIdx >= 2U) {
                    wait_flag(PIPE_MTE3, PIPE_V, outFreeEv[sOut]);
                }

                __ubuf__ uint32_t *curScU = reinterpret_cast<__ubuf__ uint32_t *>(idxScI + off);
                uint32_t curScByteOff = idxScOff + (off << 2);
                if (mode != 4U && ((off & 7U) != 0U)) {
                    __ubuf__ uint32_t *scScratch = reinterpret_cast<__ubuf__ uint32_t *>(idxScI + IDX_CHUNK);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
                    for (uint32_t j = 0U; j < cb; ++j) scScratch[j] = curScU[j];
                    for (uint32_t j = cb; j < 128U; ++j) scScratch[j] = 0U;
                    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
                    curScU = scScratch;
                    curScByteOff = idxScOff + (IDX_CHUNK << 2);
                }

                __ubuf__ Bits *dstOut = outSlot[sOut];
                __ubuf__ uint16_t *dstU16 = unpackU8
                    ? reinterpret_cast<__ubuf__ uint16_t *>(reinterpret_cast<__ubuf__ uint8_t *>(dstOut) + 4096U)
                    : reinterpret_cast<__ubuf__ uint16_t *>(dstOut);
                __ubuf__ uint32_t *byteSelOff = nullptr;

                if (mode == 0U) {
                    const uint32_t cbPad = (cb + 7U) & ~7U;
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(dstOut), curScU, 0U, 8, 1,
                             static_cast<uint8_t>(cbPad >> 3));
                } else if (mode == 1U || mode == 2U) {
                    const uint32_t cbPad8 = (cb + 7U) & ~7U;
                    const uint32_t mult = (mode == 1U) ? 2U : 4U;
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(aux0I), curScU, 1, 8,
                          static_cast<uint8_t>(cbPad8 >> 3));
                    pipe_barrier(PIPE_V);
                    SetMaskCount();
                    set_vector_mask(0ULL, static_cast<uint64_t>(cbPad8) << 3);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(aux1I),
                              reinterpret_cast<__ubuf__ uint32_t *>(aux0I),
                              patConst, 1, 1, 0, 8, 0);
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    pipe_barrier(PIPE_V);
                    const uint32_t blksTot = cb * mult;
                    const uint32_t repAdd = (blksTot + 63U) >> 6;
                    vadd(aux1I, aux1I, colConst, static_cast<uint8_t>(repAdd), 1, 1, 0, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(dstOut),
                             reinterpret_cast<__ubuf__ uint32_t *>(aux1I), 0U, 8, 1,
                             static_cast<uint8_t>((blksTot + 7U) >> 3));
                } else if (mode == 3U) {
                    const uint32_t cbPad8 = (cb + 7U) & ~7U;
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(aux0I), curScU, 1, 8,
                          static_cast<uint8_t>(cbPad8 >> 3));
                    pipe_barrier(PIPE_V);
                    const uint32_t blksTot = cb << 3;
                    vadd(aux0I, aux0I, colConst, static_cast<uint8_t>((blksTot + 63U) >> 6), 1, 1, 0, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(dstOut),
                             reinterpret_cast<__ubuf__ uint32_t *>(aux0I), 0U, 8, 1,
                             static_cast<uint8_t>(cb));
                } else if (mode == 4U) {
                    const uint16_t blksPerRow = static_cast<uint16_t>(rowBytes >> 5);
                    for (uint32_t j = 0U; j < cb; ++j) {
                        const uint32_t r = idxSlot[sIdx][off + j];
                        copy_ubuf_to_ubuf(dstOut + j * K, srcUb + r * K, 0, 1, blksPerRow, 0, 0);
                    }
                } else if (mode == 5U) {
                    if constexpr (EB == 4U) {
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(dstOut), curScU, 0U, 8,
                                static_cast<uint8_t>((cb + 63U) >> 6));
                    } else if (byteSelU8) {
                        byteSelOff = curScU;
                    } else {
                        vgather(dstU16, curScU, 0U, 8, static_cast<uint8_t>((cb + 127U) >> 7));
                    }
                } else if (mode == 6U || mode == 7U || mode == 8U) {
                    const uint32_t mult = (mode == 6U) ? 2U : ((mode == 7U) ? 4U : 8U);
                    const uint32_t totE = cb * mult;
                    const uint32_t padE = (effEB == 4U) ? ((totE + 63U) & ~63U) : ((totE + 127U) & ~127U);
                    const uint32_t cbPad8 = ((padE / mult) + 7U) & ~7U;
                    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(aux0I), curScU, 1, 8,
                          static_cast<uint8_t>(cbPad8 >> 3));
                    pipe_barrier(PIPE_V);
                    __ubuf__ int32_t *offI = aux0I;
                    if (mode != 8U) {
                        SetMaskCount();
                        set_vector_mask(0ULL, static_cast<uint64_t>(cbPad8) << 3);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(aux1I),
                                  reinterpret_cast<__ubuf__ uint32_t *>(aux0I),
                                  patConst, 1, 1, 0, 8, 0);
                        SetMaskNorm();
                        set_vector_mask(-1, -1);
                        pipe_barrier(PIPE_V);
                        offI = aux1I;
                    }
                    const uint32_t repAdd = padE >> 6;
                    vadd(offI, offI, colConst, static_cast<uint8_t>(repAdd), 1, 1, 0, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                    if constexpr (EB == 4U) {
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(dstOut),
                                reinterpret_cast<__ubuf__ uint32_t *>(offI), 0U, 8,
                                static_cast<uint8_t>(padE >> 6));
                    } else if (byteSelU8) {
                        byteSelOff = reinterpret_cast<__ubuf__ uint32_t *>(offI);
                    } else {
                        vgather(dstU16, reinterpret_cast<__ubuf__ uint32_t *>(offI), 0U, 8,
                                static_cast<uint8_t>(padE >> 7));
                    }
                } else {
                    // Mode 9: general unaligned via vector-doubled expMap (aux0I) + colOff (aux1I)
                    const uint32_t totE = cb * K;
                    const uint32_t padE = (effEB == 4U) ? ((totE + 63U) & ~63U) : ((totE + 127U) & ~127U);
                    const uint32_t rep32 = padE >> 6;
                    vgather(aux2U, reinterpret_cast<__ubuf__ uint32_t *>(aux0I), curScByteOff, 8,
                            static_cast<uint8_t>(rep32));
                    pipe_barrier(PIPE_V);
                    vadd(reinterpret_cast<__ubuf__ int32_t *>(aux2U),
                         reinterpret_cast<__ubuf__ int32_t *>(aux2U),
                         aux1I, static_cast<uint8_t>(rep32), 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    if constexpr (EB == 4U) {
                        vgather(reinterpret_cast<__ubuf__ uint32_t *>(dstOut), aux2U, 0U, 8,
                                static_cast<uint8_t>(padE >> 6));
                    } else if (byteSelU8) {
                        byteSelOff = aux2U;
                    } else {
                        vgather(dstU16, aux2U, 0U, 8, static_cast<uint8_t>(padE >> 7));
                    }
                }

                if (byteSelU8) {
                    // Pure-PIPE_V byte-select from 1x-size <=128KB uint8 srcUb via 16-bit vgather!
                    const uint32_t totE = cb * K;
                    const uint32_t padE = (totE + 127U) & ~127U; // <= 1024
                    const uint8_t rep32 = static_cast<uint8_t>(padE >> 6);
                    const uint8_t rep16 = static_cast<uint8_t>(padE >> 7);
                    __ubuf__ uint8_t  *baseB  = reinterpret_cast<__ubuf__ uint8_t  *>(dstOut);
                    __ubuf__ uint32_t *evenOf = reinterpret_cast<__ubuf__ uint32_t *>(baseB + 1024U);  // 4096 B
                    __ubuf__ int32_t  *odd32  = reinterpret_cast<__ubuf__ int32_t  *>(baseB + 5120U);  // 4096 B
                    __ubuf__ uint16_t *tmp16  = reinterpret_cast<__ubuf__ uint16_t *>(baseB + 9216U);  // 2048 B
                    __ubuf__ uint16_t *lo16   = reinterpret_cast<__ubuf__ uint16_t *>(baseB + 11264U); // 2048 B
                    __ubuf__ uint16_t *maskLo = reinterpret_cast<__ubuf__ uint16_t *>(baseB + 13312U); // 2048 B
                    __ubuf__ uint16_t *maskHi = reinterpret_cast<__ubuf__ uint16_t *>(baseB + 15360U); // 2048 B
                    __ubuf__ uint16_t *hi16   = reinterpret_cast<__ubuf__ uint16_t *>(evenOf);         // dead after vgather
                    __ubuf__ half     *resF16 = reinterpret_cast<__ubuf__ half     *>(odd32);          // dead after vreducev2

                    vshr(evenOf, byteSelOff, 1U, rep32, 1, 1, 8, 8, false);
                    pipe_barrier(PIPE_V);
                    vshl(evenOf, evenOf, 1U, rep32, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vsub(odd32, reinterpret_cast<__ubuf__ int32_t *>(byteSelOff),
                         reinterpret_cast<__ubuf__ int32_t *>(evenOf), rep32, 1, 1, 1, 8, 8, 8);
                    vgather(tmp16, evenOf, 0U, 8, rep16);
                    pipe_barrier(PIPE_V);

                    SetMaskCount();
                    set_vector_mask(0ULL, static_cast<uint64_t>(padE) << 1);
                    vreducev2(maskHi, reinterpret_cast<__ubuf__ uint16_t *>(odd32), patEven16, 1, 1, 0, 8, 0);
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    pipe_barrier(PIPE_V);

                    vshl(lo16, tmp16, 8U, rep16, 1, 1, 8, 8);
                    vshr(hi16, tmp16, 8U, rep16, 1, 1, 8, 8, false);
                    vadds(reinterpret_cast<__ubuf__ int16_t *>(maskLo),
                          reinterpret_cast<__ubuf__ int16_t *>(maskHi),
                          static_cast<int16_t>(-1), rep16, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);

                    vshr(lo16, lo16, 8U, rep16, 1, 1, 8, 8, false);
                    vnot(maskHi, maskLo, rep16, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);

                    vand(lo16, lo16, maskLo, rep16, 1, 1, 1, 8, 8, 8);
                    vand(hi16, hi16, maskHi, rep16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    vor(tmp16, lo16, hi16, rep16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    vconv_s162f16(resF16, reinterpret_cast<__ubuf__ int16_t *>(tmp16), rep16, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vconv_f162u8(reinterpret_cast<__ubuf__ uint8_t *>(dstOut), resF16, rep16, 1, 1, 4, 8);
                } else if (unpackU8) {
                    pipe_barrier(PIPE_V);
                    const uint32_t totE = cb * K;
                    vconv_f162u8(reinterpret_cast<__ubuf__ uint8_t *>(dstOut),
                                 reinterpret_cast<__ubuf__ half *>(dstU16),
                                 static_cast<uint8_t>((totE + 127U) >> 7), 1, 1, 4, 8);
                }

                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                StoreGenOut<Bits>(outGm, dstOut, static_cast<uint64_t>(begin + cr + off) * K, cb * rowBytes);
                set_flag(PIPE_MTE3, PIPE_V, outFreeEv[sOut]);
                sOut ^= 1U;
                ++tileIdx;
            }

            if (ci + 2U < totalChunks) {
                const uint32_t nCr = (ci + 2U) * IDX_CHUNK;
                const uint32_t nCl = (numRows - nCr < IDX_CHUNK) ? (numRows - nCr) : IDX_CHUNK;
                if (nCl < IDX_CHUNK && mode != 4U) {
                    vector_dup(idxSlot[sIdx], 0U, 8, 1, 1, 8, 8);
                }
                set_flag(PIPE_V, PIPE_MTE2, idxEv[sIdx]);
                set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                wait_flag(PIPE_V, PIPE_MTE2, idxEv[sIdx]);
                wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                if ((((begin + nCr) & 7U) == 0U) && ((nCl & 7U) == 0U)) {
                    copy_gm_to_ubuf(idxSlot[sIdx], idxGm + begin + nCr, 0, 1, static_cast<uint16_t>(nCl >> 3), 0, 0);
                } else {
                    copy_gm_to_ubuf_align_b32((__ubuf__ void *)idxSlot[sIdx], (__gm__ void *)(idxGm + begin + nCr),
                                              0, 1, nCl << 2, 0, 0, 0, 0);
                }
                set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
                set_flag(PIPE_MTE2, PIPE_V, idxEv[sIdx]);
            }
        }
        if (tileIdx >= 1U) wait_flag(PIPE_MTE3, PIPE_V, outFreeEv[(tileIdx - 1U) & 1U]);
        if (tileIdx >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outFreeEv[(tileIdx - 2U) & 1U]);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // ========================================================================
    // REGIME C: 32B-ALIGNED ROWBYTES (32 .. 16384 B) — ZERO-BRANCH SHIFT-ONLY RING!
    // 6-slot ring for >=512B (overlap MTE2+MTE3 from tile 0!), 4-slot 40KB ring for <512B!
    // ========================================================================
    if (aligned32 && rowBytes <= 16384U) {
        const uint16_t blksPerRow = static_cast<uint16_t>(rowBytes >> 5);
        constexpr uint32_t IDX_CHUNK = 2048U;  // 8192 B + 32 B pad <= 12288 B per slot
        const bool useSixSlots = (rowBytes >= 2048U);
        const uint32_t numSlots = useSixSlots ? 6U : 4U;
        const uint32_t slotCap  = useSixSlots ? 27648U : 40960U;
        uint32_t batch = slotCap / rowBytes;
        if (batch > 256U) batch = 256U;
        if (batch >= 16U) batch &= ~15U;
        else if (batch >= 4U) batch &= ~3U;
        if (batch == 0U) batch = 1U;

        __ubuf__ uint32_t *idxSlot[2] = {
            reinterpret_cast<__ubuf__ uint32_t *>(0U),
            reinterpret_cast<__ubuf__ uint32_t *>(12288U),
        };
        __ubuf__ Bits *outRing[6] = {
            reinterpret_cast<__ubuf__ Bits *>(24576U + 0U * slotCap),
            reinterpret_cast<__ubuf__ Bits *>(24576U + 1U * slotCap),
            reinterpret_cast<__ubuf__ Bits *>(24576U + 2U * slotCap),
            reinterpret_cast<__ubuf__ Bits *>(24576U + 3U * slotCap),
            reinterpret_cast<__ubuf__ Bits *>(24576U + 4U * slotCap),
            reinterpret_cast<__ubuf__ Bits *>(24576U + 5U * slotCap),
        };

        const uint32_t totalChunks = (numRows + IDX_CHUNK - 1U) / IDX_CHUNK;
        const event_t idxEv[2] = {EVENT_ID6, EVENT_ID7};
        {
            const uint32_t cl0 = (numRows < IDX_CHUNK) ? numRows : IDX_CHUNK;
            const uint32_t ga0 = begin & ~7U;
            const uint32_t sub0 = begin - ga0;
            const uint32_t tot0 = sub0 + cl0;
            const uint32_t lead0 = (tot0 < 64U) ? tot0 : 64U;
            copy_gm_to_ubuf(idxSlot[0], idxGm + ga0, 0, 1, static_cast<uint16_t>((lead0 * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            if (tot0 > lead0) {
                copy_gm_to_ubuf(idxSlot[0] + lead0, idxGm + ga0 + lead0, 0, 1,
                                static_cast<uint16_t>(((tot0 - lead0) * 4U + 31U) / 32U), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        }
        if (totalChunks > 1U) {
            const uint32_t rem1 = numRows - IDX_CHUNK;
            const uint32_t cl1 = (rem1 < IDX_CHUNK) ? rem1 : IDX_CHUNK;
            const uint32_t gs1 = begin + IDX_CHUNK;
            const uint32_t ga1 = gs1 & ~7U;
            const uint32_t sub1 = gs1 - ga1;
            copy_gm_to_ubuf(idxSlot[1], idxGm + ga1, 0, 1,
                            static_cast<uint16_t>(((sub1 + cl1) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
        }

        const uint32_t firstLead = (batch >= 48U) ? (16U + (core & 3U) * 8U)
                                 : (batch >= 24U) ? (4U  + (core & 3U) * 4U)
                                                  : batch;
        uint32_t totalTilesAll = 0U;
        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            if (ci == 0U && cl > firstLead) {
                totalTilesAll += 1U + (cl - firstLead + batch - 1U) / batch;
            } else {
                totalTilesAll += (cl + batch - 1U) / batch;
            }
        }

        __gm__ uint8_t *srcBytesGm = reinterpret_cast<__gm__ uint8_t *>(src);
        uint32_t slot = 0U, tileGlobal = 0U;
        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t sIdx = ci & 1U;
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            const uint32_t gs = begin + cr;
            const uint32_t sub = gs - (gs & ~7U);
            const __ubuf__ uint32_t *idBase = idxSlot[sIdx] + sub;

            if (ci == 0U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
            else          wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);

            uint32_t off = 0U, localTile = 0U;
            while (off < cl) {
                if (ci == 0U && localTile == 1U) {
                    wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
                }
                const uint32_t want = (ci == 0U && localTile == 0U && cl > firstLead) ? firstLead : batch;
                const uint32_t cb = (cl - off < want) ? (cl - off) : want;

                if (tileGlobal >= numSlots) {
                    if (useSixSlots) WaitMte3ToMte2<6U>(slot);
                    else             WaitMte3ToMte2<4U>(slot);
                }
                __ubuf__ Bits *dst = outRing[slot];
                __ubuf__ uint8_t *dstB = reinterpret_cast<__ubuf__ uint8_t *>(dst);
                const __ubuf__ uint32_t *ip32 = idBase + off;

                if (rowBytes == 32U)        EmitAlignedRowsShift<5U,  1U>(dstB, srcBytesGm, ip32, cb);
                else if (rowBytes == 64U)   EmitAlignedRowsShift<6U,  2U>(dstB, srcBytesGm, ip32, cb);
                else if (rowBytes == 128U)  EmitAlignedRowsShift<7U,  4U>(dstB, srcBytesGm, ip32, cb);
                else if (rowBytes == 256U)  EmitAlignedRowsShift<8U,  8U>(dstB, srcBytesGm, ip32, cb);
                else if (rowBytes == 512U)  EmitAlignedRowsShift<9U,  16U>(dstB, srcBytesGm, ip32, cb);
                else if (rowBytes == 1024U) EmitAlignedRowsShift<10U, 32U>(dstB, srcBytesGm, ip32, cb);
                else {
                    __ubuf__ Bits *dp = dst;
                    uint32_t rem = cb;
                    if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                        const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                        while (rem >= 8U) {
                            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                            copy_gm_to_ubuf(dp + 0U * K, srcGm + (p0 & 0xFFFFFFFFULL) * K, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 1U * K, srcGm + (p0 >> 32)           * K, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 2U * K, srcGm + (p1 & 0xFFFFFFFFULL) * K, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 3U * K, srcGm + (p1 >> 32)           * K, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 4U * K, srcGm + (p2 & 0xFFFFFFFFULL) * K, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 5U * K, srcGm + (p2 >> 32)           * K, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 6U * K, srcGm + (p3 & 0xFFFFFFFFULL) * K, 0, 1, blksPerRow, 0, 0);
                            copy_gm_to_ubuf(dp + 7U * K, srcGm + (p3 >> 32)           * K, 0, 1, blksPerRow, 0, 0);
                            ip += 4U; dp += 8U * K; rem -= 8U;
                        }
                        ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
                    }
                    while (rem >= 2U) {
                        const uint64_t r0 = ip32[0], r1 = ip32[1];
                        copy_gm_to_ubuf(dp + 0U * K, srcGm + r0 * K, 0, 1, blksPerRow, 0, 0);
                        copy_gm_to_ubuf(dp + 1U * K, srcGm + r1 * K, 0, 1, blksPerRow, 0, 0);
                        ip32 += 2U; dp += 2U * K; rem -= 2U;
                    }
                    if (rem > 0U) {
                        const uint64_t r0 = ip32[0];
                        copy_gm_to_ubuf(dp, srcGm + r0 * K, 0, 1, blksPerRow, 0, 0);
                    }
                }

                if (useSixSlots) SyncMte2ToMte3<6U>(slot);
                else             SyncMte2ToMte3<4U>(slot);
                copy_ubuf_to_gm(outGm + static_cast<uint64_t>(begin + cr + off) * K, dst,
                                0, 1, static_cast<uint16_t>(cb * blksPerRow), 0, 0);
                if (tileGlobal + numSlots < totalTilesAll) {
                    if (useSixSlots) SetMte3ToMte2<6U>(slot);
                    else             SetMte3ToMte2<4U>(slot);
                }

                off += cb;
                ++localTile;
                ++tileGlobal;
                ++slot;
                if (slot == numSlots) slot = 0U;
            }
            if (ci == 0U && localTile <= 1U) {
                wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
            }
            if (ci + 2U < totalChunks) {
                set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                const uint32_t nCr = (ci + 2U) * IDX_CHUNK;
                const uint32_t nCl = (numRows - nCr < IDX_CHUNK) ? (numRows - nCr) : IDX_CHUNK;
                const uint32_t nGs = begin + nCr;
                const uint32_t nGa = nGs & ~7U;
                const uint32_t nSub = nGs - nGa;
                copy_gm_to_ubuf(idxSlot[sIdx], idxGm + nGa, 0, 1,
                                static_cast<uint16_t>(((nSub + nCl) * 4U + 31U) / 32U), 0, 0);
                set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
            }
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // ========================================================================
    // REGIME D1: UNALIGNED & NARROW (rowBytes <= 2048 B)
    // 4-SLOT MTE2 ALIGN RING (shift-only 2-way nb2+dup for 4B/8B/16B, 2-way maxDiff nb2+dup general!)
    // + Vector-Doubled vgather/vconv + Contiguous MTE3!
    // ========================================================================
    const uint32_t stride32Bytes = (rowBytes + 31U) & ~31U;
    const uint32_t stride32Elems = stride32Bytes / EB;
    const uint16_t strideBlks = static_cast<uint16_t>(stride32Bytes >> 5);

    if (rowBytes <= 2048U) {
        set_mask_norm();
        set_vector_mask(-1, -1);

        constexpr uint32_t IDX_CHUNK = 2016U; // multiple of 32!
        constexpr uint32_t MAP_OFF   = 16384U; // 16384 B = 4096 uint32s
        constexpr uint32_t DUP_OFF   = 32768U; // 2048 B = 1024 uint16s
        constexpr uint32_t STG_BASE  = 34816U;

        constexpr uint32_t STG_CAP = (EB == 1U) ? 20480U : 24576U; // 4-slot MTE2 ring!
        constexpr uint32_t STG_HALF_OFF = 116736U; // for EB==1: 40960 B (covers 20480 B)
        constexpr uint32_t OUT_HALF_OFF = 157696U; // for EB==1: 8192 B (4096 halfs)
        constexpr uint32_t OUT0_OFF = (EB == 1U) ? 165888U : 133120U;
        constexpr uint32_t OUT_CAP  = (EB == 1U) ? 8192U   : 30720U;
        constexpr uint32_t OUT1_OFF = OUT0_OFF + OUT_CAP;

        uint32_t cbMax = STG_CAP / stride32Bytes;
        const uint32_t limOut = (OUT_CAP - 256U) / rowBytes;
        if (cbMax > limOut) cbMax = limOut;
        const uint32_t limMap = 4096U / K;
        if (cbMax > limMap) cbMax = limMap;
        if (cbMax > 512U) cbMax = 512U;
        const uint32_t wg32 = 32U / GcGcd32(32U, rowBytes);
        if (cbMax >= wg32) cbMax = (cbMax / wg32) * wg32;
        if (cbMax == 0U) cbMax = 1U;

        __ubuf__ uint32_t *idxSlot[2] = {
            reinterpret_cast<__ubuf__ uint32_t *>(0U),
            reinterpret_cast<__ubuf__ uint32_t *>(8192U),
        };
        __ubuf__ int32_t  *compactMapI = reinterpret_cast<__ubuf__ int32_t  *>(MAP_OFF);
        __ubuf__ uint32_t *compactMapU = reinterpret_cast<__ubuf__ uint32_t *>(MAP_OFF);
        __ubuf__ uint16_t *dupUb       = reinterpret_cast<__ubuf__ uint16_t *>(DUP_OFF);
        __ubuf__ Bits *stageSlot[4] = {
            reinterpret_cast<__ubuf__ Bits *>(STG_BASE + 0U * STG_CAP),
            reinterpret_cast<__ubuf__ Bits *>(STG_BASE + 1U * STG_CAP),
            reinterpret_cast<__ubuf__ Bits *>(STG_BASE + 2U * STG_CAP),
            reinterpret_cast<__ubuf__ Bits *>(STG_BASE + 3U * STG_CAP),
        };
        const uint32_t stageByteOff[4] = {
            STG_BASE + 0U * STG_CAP, STG_BASE + 1U * STG_CAP,
            STG_BASE + 2U * STG_CAP, STG_BASE + 3U * STG_CAP,
        };
        __ubuf__ half *stageHalf = reinterpret_cast<__ubuf__ half *>(STG_HALF_OFF);
        __ubuf__ half *outHalf   = reinterpret_cast<__ubuf__ half *>(OUT_HALF_OFF);
        __ubuf__ Bits *outSlot[2] = {
            reinterpret_cast<__ubuf__ Bits *>(OUT0_OFF),
            reinterpret_cast<__ubuf__ Bits *>(OUT1_OFF),
        };

        const uint32_t totalChunks = (numRows + IDX_CHUNK - 1U) / IDX_CHUNK;
        const event_t idxEv[2] = {EVENT_ID6, EVENT_ID7};
        {
            const uint32_t cl0 = (numRows < IDX_CHUNK) ? numRows : IDX_CHUNK;
            const uint32_t ga0 = begin & ~7U;
            const uint32_t sub0 = begin - ga0;
            copy_gm_to_ubuf(idxSlot[0], idxGm + ga0, 0, 1, static_cast<uint16_t>(((sub0 + cl0) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        }
        if (totalChunks > 1U) {
            const uint32_t rem1 = numRows - IDX_CHUNK;
            const uint32_t cl1 = (rem1 < IDX_CHUNK) ? rem1 : IDX_CHUNK;
            const uint32_t gs1 = begin + IDX_CHUNK;
            const uint32_t ga1 = gs1 & ~7U;
            const uint32_t sub1 = gs1 - ga1;
            copy_gm_to_ubuf(idxSlot[1], idxGm + ga1, 0, 1,
                            static_cast<uint16_t>(((sub1 + cl1) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
        }

        // Vector-doubled compactMap build (overlapped with idxSlot MTE2 loads!)
        constexpr uint32_t effEB = (EB == 1U) ? 2U : EB;
        const uint32_t effStrideB = (EB == 1U) ? (stride32Bytes << 1) : stride32Bytes;
        const uint32_t m0 = 8U / GcGcd32(8U, K);
        const uint32_t seedRows = (m0 < cbMax) ? m0 : cbMax;
        {
            uint32_t p = 0U;
            for (uint32_t j = 0U; j < seedRows; ++j) {
                const int32_t baseB = static_cast<int32_t>(j * effStrideB);
                for (uint32_t c = 0U; c < K; ++c) {
                    compactMapI[p++] = baseB + static_cast<int32_t>(c * effEB);
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            uint32_t built = seedRows;
            while (built < cbMax) {
                const uint32_t addR = (cbMax - built < built) ? (cbMax - built) : built;
                VaddsExact(compactMapI + built * K, compactMapI, static_cast<int32_t>(built * effStrideB), addR * K);
                pipe_barrier(PIPE_V);
                built += addR;
            }
            const uint32_t totMax = cbMax * K;
            const uint32_t alignM = (effEB == 4U) ? 63U : 127U;
            const uint32_t padMax = (totMax + alignM) & ~alignM;
            if (padMax > totMax) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID5);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                for (uint32_t i = totMax; i < padMax && i < 4096U; ++i) compactMapI[i] = 0;
                set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            }
        }

        const uint64_t maxDiff = static_cast<uint64_t>(0x7FFFFFFFU / rowBytes);
        const event_t stgEv[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
        const event_t outEv[2] = {EVENT_ID4, EVENT_ID5};
        uint32_t tileIdx = 0U;

        for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
            const uint32_t sIdx = ci & 1U;
            const uint32_t cr = ci * IDX_CHUNK;
            const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
            const uint32_t gs = begin + cr;
            const uint32_t sub = gs - (gs & ~7U);
            const __ubuf__ uint32_t *idBase = idxSlot[sIdx] + sub;

            wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);

            for (uint32_t off = 0U; off < cl; off += cbMax) {
                const uint32_t cb = (cl - off < cbMax) ? (cl - off) : cbMax;
                const uint32_t sStg = tileIdx & 3U;
                const uint32_t sOut = tileIdx & 1U;

                if (tileIdx >= 4U) {
                    wait_flag(PIPE_V, PIPE_MTE2, stgEv[sStg]);
                }

                __ubuf__ Bits *dst = stageSlot[sStg];
                __ubuf__ Bits *dp = dst;
                const __ubuf__ uint32_t *ip32 = idBase + off;
                uint32_t rem = cb, rowIdx = 0U, nDup = 0U;

                if constexpr (EB == 4U) {
                    if (K == 4U) {
                        __ubuf__ uint32_t *dp32 = reinterpret_cast<__ubuf__ uint32_t *>(dp);
                        __gm__ uint32_t *s32 = reinterpret_cast<__gm__ uint32_t *>(srcGm);
                        if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                            const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                            while (rem >= 8U) {
                                const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                                CopyPairAlignShiftDupNb2<4U, 2U>(dp32 + 0U * 8U, rowIdx + 0U, s32, p0 & 0xFFFFFFFFULL, p0 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<4U, 2U>(dp32 + 2U * 8U, rowIdx + 2U, s32, p1 & 0xFFFFFFFFULL, p1 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<4U, 2U>(dp32 + 4U * 8U, rowIdx + 4U, s32, p2 & 0xFFFFFFFFULL, p2 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<4U, 2U>(dp32 + 6U * 8U, rowIdx + 6U, s32, p3 & 0xFFFFFFFFULL, p3 >> 32, dupUb, nDup);
                                ip += 4U; dp32 += 64U; rowIdx += 8U; rem -= 8U;
                            }
                            ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
                        }
                        while (rem >= 2U) {
                            CopyPairAlignShiftDupNb2<4U, 2U>(dp32, rowIdx, s32, ip32[0], ip32[1], dupUb, nDup);
                            ip32 += 2U; dp32 += 16U; rowIdx += 2U; rem -= 2U;
                        }
                        if (rem > 0U) {
                            const uint64_t r0 = ip32[0];
                            copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp32, (__gm__ void *)(s32 + (r0 << 2)), 0, 1, 16U, 0, 0, 0, 0);
                        }
                    } else if (K == 2U) {
                        __ubuf__ uint32_t *dp32 = reinterpret_cast<__ubuf__ uint32_t *>(dp);
                        __gm__ uint32_t *s32 = reinterpret_cast<__gm__ uint32_t *>(srcGm);
                        if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                            const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                            while (rem >= 8U) {
                                const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                                CopyPairAlignShiftDupNb2<3U, 1U>(dp32 + 0U * 8U, rowIdx + 0U, s32, p0 & 0xFFFFFFFFULL, p0 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<3U, 1U>(dp32 + 2U * 8U, rowIdx + 2U, s32, p1 & 0xFFFFFFFFULL, p1 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<3U, 1U>(dp32 + 4U * 8U, rowIdx + 4U, s32, p2 & 0xFFFFFFFFULL, p2 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<3U, 1U>(dp32 + 6U * 8U, rowIdx + 6U, s32, p3 & 0xFFFFFFFFULL, p3 >> 32, dupUb, nDup);
                                ip += 4U; dp32 += 64U; rowIdx += 8U; rem -= 8U;
                            }
                            ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
                        }
                        while (rem >= 2U) {
                            CopyPairAlignShiftDupNb2<3U, 1U>(dp32, rowIdx, s32, ip32[0], ip32[1], dupUb, nDup);
                            ip32 += 2U; dp32 += 16U; rowIdx += 2U; rem -= 2U;
                        }
                        if (rem > 0U) {
                            const uint64_t r0 = ip32[0];
                            copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp32, (__gm__ void *)(s32 + (r0 << 1)), 0, 1, 8U, 0, 0, 0, 0);
                        }
                    } else if (K == 1U) {
                        __ubuf__ uint32_t *dp32 = reinterpret_cast<__ubuf__ uint32_t *>(dp);
                        __gm__ uint32_t *s32 = reinterpret_cast<__gm__ uint32_t *>(srcGm);
                        if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                            const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                            while (rem >= 8U) {
                                const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                                CopyPairAlignShiftDupNb2<2U, 0U>(dp32 + 0U * 8U, rowIdx + 0U, s32, p0 & 0xFFFFFFFFULL, p0 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<2U, 0U>(dp32 + 2U * 8U, rowIdx + 2U, s32, p1 & 0xFFFFFFFFULL, p1 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<2U, 0U>(dp32 + 4U * 8U, rowIdx + 4U, s32, p2 & 0xFFFFFFFFULL, p2 >> 32, dupUb, nDup);
                                CopyPairAlignShiftDupNb2<2U, 0U>(dp32 + 6U * 8U, rowIdx + 6U, s32, p3 & 0xFFFFFFFFULL, p3 >> 32, dupUb, nDup);
                                ip += 4U; dp32 += 64U; rowIdx += 8U; rem -= 8U;
                            }
                            ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
                        }
                        while (rem >= 2U) {
                            CopyPairAlignShiftDupNb2<2U, 0U>(dp32, rowIdx, s32, ip32[0], ip32[1], dupUb, nDup);
                            ip32 += 2U; dp32 += 16U; rowIdx += 2U; rem -= 2U;
                        }
                        if (rem > 0U) {
                            const uint64_t r0 = ip32[0];
                            copy_gm_to_ubuf_align_b32((__ubuf__ void *)dp32, (__gm__ void *)(s32 + r0), 0, 1, 4U, 0, 0, 0, 0);
                        }
                    } else {
                        if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                            const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                            while (rem >= 8U) {
                                const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                                CopyPairAlignDupNb2<Bits>(dp + 0U * stride32Elems, rowIdx + 0U, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                                CopyPairAlignDupNb2<Bits>(dp + 2U * stride32Elems, rowIdx + 2U, srcGm, p1 & 0xFFFFFFFFULL, p1 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                                CopyPairAlignDupNb2<Bits>(dp + 4U * stride32Elems, rowIdx + 4U, srcGm, p2 & 0xFFFFFFFFULL, p2 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                                CopyPairAlignDupNb2<Bits>(dp + 6U * stride32Elems, rowIdx + 6U, srcGm, p3 & 0xFFFFFFFFULL, p3 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                                ip += 4U; dp += 8U * stride32Elems; rowIdx += 8U; rem -= 8U;
                            }
                            ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
                        }
                        while (rem >= 2U) {
                            CopyPairAlignDupNb2<Bits>(dp, rowIdx, srcGm, ip32[0], ip32[1], K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                            ip32 += 2U; dp += 2U * stride32Elems; rowIdx += 2U; rem -= 2U;
                        }
                        if (rem > 0U) {
                            const uint64_t r0 = ip32[0];
                            CopyGmToUbAlign<Bits>(dp, srcGm + r0 * K, 1U, rowBytes, 0U);
                        }
                    }
                } else {
                    if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                        const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                        while (rem >= 8U) {
                            const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                            CopyPairAlignDupNb2<Bits>(dp + 0U * stride32Elems, rowIdx + 0U, srcGm, p0 & 0xFFFFFFFFULL, p0 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                            CopyPairAlignDupNb2<Bits>(dp + 2U * stride32Elems, rowIdx + 2U, srcGm, p1 & 0xFFFFFFFFULL, p1 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                            CopyPairAlignDupNb2<Bits>(dp + 4U * stride32Elems, rowIdx + 4U, srcGm, p2 & 0xFFFFFFFFULL, p2 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                            CopyPairAlignDupNb2<Bits>(dp + 6U * stride32Elems, rowIdx + 6U, srcGm, p3 & 0xFFFFFFFFULL, p3 >> 32, K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                            ip += 4U; dp += 8U * stride32Elems; rowIdx += 8U; rem -= 8U;
                        }
                        ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
                    }
                    while (rem >= 2U) {
                        CopyPairAlignDupNb2<Bits>(dp, rowIdx, srcGm, ip32[0], ip32[1], K, rowBytes, stride32Elems, maxDiff, dupUb, nDup);
                        ip32 += 2U; dp += 2U * stride32Elems; rowIdx += 2U; rem -= 2U;
                    }
                    if (rem > 0U) {
                        const uint64_t r0 = ip32[0];
                        CopyGmToUbAlign<Bits>(dp, srcGm + r0 * K, 1U, rowBytes, 0U);
                    }
                }
                set_flag(PIPE_MTE2, PIPE_V, stgEv[sStg]);

                if (tileIdx >= 2U) {
                    wait_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                }
                wait_flag(PIPE_MTE2, PIPE_V, stgEv[sStg]);
                if (nDup != 0U) {
                    for (uint32_t k = 0U; k < nDup; ++k) {
                        const uint32_t j = dupUb[k];
                        copy_ubuf_to_ubuf(dst + (j + 1U) * stride32Elems, dst + j * stride32Elems, 0, 1, strideBlks, 0, 0);
                    }
                    pipe_barrier(PIPE_V);
                }

                if constexpr (EB == 4U) {
                    const uint8_t rep = static_cast<uint8_t>((cb * K + 63U) >> 6);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(outSlot[sOut]),
                            compactMapU, stageByteOff[sStg], 8, rep);
                } else if constexpr (EB == 2U) {
                    const uint8_t rep = static_cast<uint8_t>((cb * K + 127U) >> 7);
                    vgather(reinterpret_cast<__ubuf__ uint16_t *>(outSlot[sOut]),
                            compactMapU, stageByteOff[sStg], 8, rep);
                } else {
                    const uint8_t u2fRep = static_cast<uint8_t>((cb * stride32Bytes + 127U) >> 7);
                    vconv_u82f16(stageHalf, reinterpret_cast<__ubuf__ uint8_t *>(dst), u2fRep, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    const uint8_t rep16 = static_cast<uint8_t>((cb * K + 127U) >> 7);
                    vgather(reinterpret_cast<__ubuf__ uint16_t *>(outHalf), compactMapU, STG_HALF_OFF, 8, rep16);
                    pipe_barrier(PIPE_V);
                    vconv_f162u8(reinterpret_cast<__ubuf__ uint8_t *>(outSlot[sOut]), outHalf, rep16, 1, 1, 4, 8);
                }
                set_flag(PIPE_V, PIPE_MTE2, stgEv[sStg]);
                set_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                wait_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);

                StoreGenOut<Bits>(outGm, outSlot[sOut], static_cast<uint64_t>(begin + cr + off) * K, cb * rowBytes);
                set_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                ++tileIdx;
            }

            if (ci + 2U < totalChunks) {
                set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
                const uint32_t nCr = (ci + 2U) * IDX_CHUNK;
                const uint32_t nCl = (numRows - nCr < IDX_CHUNK) ? (numRows - nCr) : IDX_CHUNK;
                const uint32_t nGs = begin + nCr;
                const uint32_t nGa = nGs & ~7U;
                const uint32_t nSub = nGs - nGa;
                copy_gm_to_ubuf(idxSlot[sIdx], idxGm + nGa, 0, 1,
                                static_cast<uint16_t>(((nSub + nCl) * 4U + 31U) / 32U), 0, 0);
                set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
            }
        }
        const uint32_t dStg = (tileIdx < 4U) ? tileIdx : 4U;
        for (uint32_t d = 0U; d < dStg; ++d) {
            wait_flag(PIPE_V, PIPE_MTE2, stgEv[(tileIdx - 1U - d) & 3U]);
        }
        const uint32_t dOut = (tileIdx < 2U) ? tileIdx : 2U;
        for (uint32_t d = 0U; d < dOut; ++d) {
            wait_flag(PIPE_MTE3, PIPE_V, outEv[(tileIdx - 1U - d) & 1U]);
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // ========================================================================
    // REGIME D2: WIDE UNALIGNED (rowBytes > 2048 B) — ZERO-BRANCH 4-SLOT ALIGN RING!
    // ========================================================================
    constexpr uint32_t IDX_CHUNK = 2048U;  // multiple of 32!
    constexpr uint32_t SLOT_CAP  = 40960U; // 4 x 40960 B = 163840 B (24576 .. 188416)
    uint32_t batch = SLOT_CAP / stride32Bytes;
    if (batch > 256U) batch = 256U;
    if (batch >= 16U) batch &= ~15U;
    else if (batch >= 4U) batch &= ~3U;
    if (batch == 0U) batch = 1U;

    __ubuf__ uint32_t *idxSlot[2] = {
        reinterpret_cast<__ubuf__ uint32_t *>(0U),
        reinterpret_cast<__ubuf__ uint32_t *>(12288U),
    };
    __ubuf__ Bits *outRing[4] = {
        reinterpret_cast<__ubuf__ Bits *>(24576U + 0U * SLOT_CAP),
        reinterpret_cast<__ubuf__ Bits *>(24576U + 1U * SLOT_CAP),
        reinterpret_cast<__ubuf__ Bits *>(24576U + 2U * SLOT_CAP),
        reinterpret_cast<__ubuf__ Bits *>(24576U + 3U * SLOT_CAP),
    };

    const uint32_t totalChunks = (numRows + IDX_CHUNK - 1U) / IDX_CHUNK;
    const event_t idxEv[2] = {EVENT_ID6, EVENT_ID7};
    {
        const uint32_t cl0 = (numRows < IDX_CHUNK) ? numRows : IDX_CHUNK;
        const uint32_t ga0 = begin & ~7U;
        const uint32_t sub0 = begin - ga0;
        const uint32_t tot0 = sub0 + cl0;
        const uint32_t lead0 = (tot0 < 64U) ? tot0 : 64U;
        copy_gm_to_ubuf(idxSlot[0], idxGm + ga0, 0, 1, static_cast<uint16_t>((lead0 * 4U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        if (tot0 > lead0) {
            copy_gm_to_ubuf(idxSlot[0] + lead0, idxGm + ga0 + lead0, 0, 1,
                            static_cast<uint16_t>(((tot0 - lead0) * 4U + 31U) / 32U), 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
    }
    if (totalChunks > 1U) {
        const uint32_t rem1 = numRows - IDX_CHUNK;
        const uint32_t cl1 = (rem1 < IDX_CHUNK) ? rem1 : IDX_CHUNK;
        const uint32_t gs1 = begin + IDX_CHUNK;
        const uint32_t ga1 = gs1 & ~7U;
        const uint32_t sub1 = gs1 - ga1;
        copy_gm_to_ubuf(idxSlot[1], idxGm + ga1, 0, 1,
                        static_cast<uint16_t>(((sub1 + cl1) * 4U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, idxEv[1]);
    }

    const uint32_t firstLead = (batch >= 48U) ? (16U + (core & 3U) * 8U) : batch;
    uint32_t totalTilesAll = 0U;
    for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
        const uint32_t cr = ci * IDX_CHUNK;
        const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
        if (ci == 0U && cl > firstLead) {
            totalTilesAll += 1U + (cl - firstLead + batch - 1U) / batch;
        } else {
            totalTilesAll += (cl + batch - 1U) / batch;
        }
    }

    uint32_t slot = 0U, tileGlobal = 0U;
    for (uint32_t ci = 0U; ci < totalChunks; ++ci) {
        const uint32_t sIdx = ci & 1U;
        const uint32_t cr = ci * IDX_CHUNK;
        const uint32_t cl = (numRows - cr < IDX_CHUNK) ? (numRows - cr) : IDX_CHUNK;
        const uint32_t gs = begin + cr;
        const uint32_t sub = gs - (gs & ~7U);
        const __ubuf__ uint32_t *idBase = idxSlot[sIdx] + sub;

        if (ci == 0U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
        else          wait_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);

        uint32_t off = 0U, localTile = 0U;
        while (off < cl) {
            if (ci == 0U && localTile == 1U) {
                wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
            }
            const uint32_t want = (ci == 0U && localTile == 0U && cl > firstLead) ? firstLead : batch;
            const uint32_t cb = (cl - off < want) ? (cl - off) : want;

            if (tileGlobal >= 4U) WaitMte3ToMte2<4U>(slot);
            __ubuf__ Bits *dst = outRing[slot];
            __ubuf__ Bits *dp = dst;
            const __ubuf__ uint32_t *ip32 = idBase + off;
            uint32_t rem = cb;

            if (((reinterpret_cast<uintptr_t>(ip32) & 7U) == 0U) && rem >= 8U) {
                const __ubuf__ uint64_t *ip = reinterpret_cast<const __ubuf__ uint64_t *>(ip32);
                while (rem >= 8U) {
                    const uint64_t p0 = ip[0], p1 = ip[1], p2 = ip[2], p3 = ip[3];
                    CopyGmToUbAlign<Bits>(dp + 0U * stride32Elems, srcGm + (p0 & 0xFFFFFFFFULL) * K, 1U, rowBytes, 0U);
                    CopyGmToUbAlign<Bits>(dp + 1U * stride32Elems, srcGm + (p0 >> 32)           * K, 1U, rowBytes, 0U);
                    CopyGmToUbAlign<Bits>(dp + 2U * stride32Elems, srcGm + (p1 & 0xFFFFFFFFULL) * K, 1U, rowBytes, 0U);
                    CopyGmToUbAlign<Bits>(dp + 3U * stride32Elems, srcGm + (p1 >> 32)           * K, 1U, rowBytes, 0U);
                    CopyGmToUbAlign<Bits>(dp + 4U * stride32Elems, srcGm + (p2 & 0xFFFFFFFFULL) * K, 1U, rowBytes, 0U);
                    CopyGmToUbAlign<Bits>(dp + 5U * stride32Elems, srcGm + (p2 >> 32)           * K, 1U, rowBytes, 0U);
                    CopyGmToUbAlign<Bits>(dp + 6U * stride32Elems, srcGm + (p3 & 0xFFFFFFFFULL) * K, 1U, rowBytes, 0U);
                    CopyGmToUbAlign<Bits>(dp + 7U * stride32Elems, srcGm + (p3 >> 32)           * K, 1U, rowBytes, 0U);
                    ip += 4U; dp += 8U * stride32Elems; rem -= 8U;
                }
                ip32 = reinterpret_cast<const __ubuf__ uint32_t *>(ip);
            }
            while (rem >= 2U) {
                const uint64_t r0 = ip32[0], r1 = ip32[1];
                CopyGmToUbAlign<Bits>(dp + 0U * stride32Elems, srcGm + r0 * K, 1U, rowBytes, 0U);
                CopyGmToUbAlign<Bits>(dp + 1U * stride32Elems, srcGm + r1 * K, 1U, rowBytes, 0U);
                ip32 += 2U; dp += 2U * stride32Elems; rem -= 2U;
            }
            if (rem > 0U) {
                const uint64_t r0 = ip32[0];
                CopyGmToUbAlign<Bits>(dp, srcGm + r0 * K, 1U, rowBytes, 0U);
            }

            SyncMte2ToMte3<4U>(slot);
            CopyUbToGmAlign<Bits>(outGm + static_cast<uint64_t>(begin + cr + off) * K, dst,
                                  static_cast<uint16_t>(cb), rowBytes);
            if (tileGlobal + 4U < totalTilesAll) SetMte3ToMte2<4U>(slot);

            off += cb;
            ++localTile;
            ++tileGlobal;
            slot = (slot + 1U) & 3U;
        }
        if (ci == 0U && localTile <= 1U) {
            wait_flag(PIPE_MTE2, PIPE_S, idxEv[0]);
        }
        if (ci + 2U < totalChunks) {
            set_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
            wait_flag(PIPE_S, PIPE_MTE2, idxEv[sIdx]);
            const uint32_t nCr = (ci + 2U) * IDX_CHUNK;
            const uint32_t nCl = (numRows - nCr < IDX_CHUNK) ? (numRows - nCr) : IDX_CHUNK;
            const uint32_t nGs = begin + nCr;
            const uint32_t nGa = nGs & ~7U;
            const uint32_t nSub = nGs - nGa;
            copy_gm_to_ubuf(idxSlot[sIdx], idxGm + nGa, 0, 1,
                            static_cast<uint16_t>(((nSub + nCl) * 4U + 31U) / 32U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, idxEv[sIdx]);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

#else

__aicore__ inline void CopyPairAic128Nb2(__cbuf__ int8_t *dst, __gm__ int8_t *srcGm,
                                         uint64_t r0, uint64_t r1) {
    const uint64_t diff = r1 - r0 - 1ULL;
    if (diff <= 16383ULL) {
        copy_gm_to_cbuf(dst, srcGm + (r0 << 7), (int8_t)0, (uint16_t)2, (uint16_t)4,
                        static_cast<uint16_t>(diff << 2), (uint16_t)0, (pad_t)0);
    } else {
        copy_gm_to_cbuf(dst,        srcGm + (r0 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(dst + 128U, srcGm + (r1 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    }
}

__aicore__ inline void GatherAic128_SPipe2_V140(__cbuf__ int8_t *l1A, __gm__ int8_t *srcGm,
                                                const __gm__ uint64_t *tIdx64) {
    dc_preload(const_cast<__gm__ uint64_t *>(tIdx64), (int16_t)64);
    uint64_t a0 = tIdx64[0], a1 = tIdx64[1], a2 = tIdx64[2], a3 = tIdx64[3];
    uint64_t a4 = tIdx64[4], a5 = tIdx64[5], a6 = tIdx64[6], a7 = tIdx64[7];
    for (uint32_t j = 0U; j < 96U; j += 32U) {
        const uint32_t k = (j >> 1);
        if (j < 64U) dc_preload(const_cast<__gm__ uint64_t *>(tIdx64 + k + 24U), (int16_t)0);
        const uint64_t b0 = tIdx64[k + 8U],  b1 = tIdx64[k + 9U],  b2 = tIdx64[k + 10U], b3 = tIdx64[k + 11U];
        CopyPairAic128Nb2(l1A + (j + 0U)  * 128U, srcGm, a0 & 0xFFFFFFFFULL, a0 >> 32);
        CopyPairAic128Nb2(l1A + (j + 2U)  * 128U, srcGm, a1 & 0xFFFFFFFFULL, a1 >> 32);
        CopyPairAic128Nb2(l1A + (j + 4U)  * 128U, srcGm, a2 & 0xFFFFFFFFULL, a2 >> 32);
        CopyPairAic128Nb2(l1A + (j + 6U)  * 128U, srcGm, a3 & 0xFFFFFFFFULL, a3 >> 32);

        const uint64_t b4 = tIdx64[k + 12U], b5 = tIdx64[k + 13U], b6 = tIdx64[k + 14U], b7 = tIdx64[k + 15U];
        CopyPairAic128Nb2(l1A + (j + 8U)  * 128U, srcGm, a4 & 0xFFFFFFFFULL, a4 >> 32);
        CopyPairAic128Nb2(l1A + (j + 10U) * 128U, srcGm, a5 & 0xFFFFFFFFULL, a5 >> 32);
        CopyPairAic128Nb2(l1A + (j + 12U) * 128U, srcGm, a6 & 0xFFFFFFFFULL, a6 >> 32);
        CopyPairAic128Nb2(l1A + (j + 14U) * 128U, srcGm, a7 & 0xFFFFFFFFULL, a7 >> 32);

        a0 = tIdx64[k + 16U]; a1 = tIdx64[k + 17U]; a2 = tIdx64[k + 18U]; a3 = tIdx64[k + 19U];
        CopyPairAic128Nb2(l1A + (j + 16U) * 128U, srcGm, b0 & 0xFFFFFFFFULL, b0 >> 32);
        CopyPairAic128Nb2(l1A + (j + 18U) * 128U, srcGm, b1 & 0xFFFFFFFFULL, b1 >> 32);
        CopyPairAic128Nb2(l1A + (j + 20U) * 128U, srcGm, b2 & 0xFFFFFFFFULL, b2 >> 32);
        CopyPairAic128Nb2(l1A + (j + 22U) * 128U, srcGm, b3 & 0xFFFFFFFFULL, b3 >> 32);

        a4 = tIdx64[k + 20U]; a5 = tIdx64[k + 21U]; a6 = tIdx64[k + 22U]; a7 = tIdx64[k + 23U];
        CopyPairAic128Nb2(l1A + (j + 24U) * 128U, srcGm, b4 & 0xFFFFFFFFULL, b4 >> 32);
        CopyPairAic128Nb2(l1A + (j + 26U) * 128U, srcGm, b5 & 0xFFFFFFFFULL, b5 >> 32);
        CopyPairAic128Nb2(l1A + (j + 28U) * 128U, srcGm, b6 & 0xFFFFFFFFULL, b6 >> 32);
        CopyPairAic128Nb2(l1A + (j + 30U) * 128U, srcGm, b7 & 0xFFFFFFFFULL, b7 >> 32);
    }
    const uint64_t b0 = tIdx64[56U], b1 = tIdx64[57U], b2 = tIdx64[58U], b3 = tIdx64[59U];
    CopyPairAic128Nb2(l1A + 96U  * 128U, srcGm, a0 & 0xFFFFFFFFULL, a0 >> 32);
    CopyPairAic128Nb2(l1A + 98U  * 128U, srcGm, a1 & 0xFFFFFFFFULL, a1 >> 32);
    CopyPairAic128Nb2(l1A + 100U * 128U, srcGm, a2 & 0xFFFFFFFFULL, a2 >> 32);
    CopyPairAic128Nb2(l1A + 102U * 128U, srcGm, a3 & 0xFFFFFFFFULL, a3 >> 32);

    const uint64_t b4 = tIdx64[60U], b5 = tIdx64[61U], b6 = tIdx64[62U], b7 = tIdx64[63U];
    CopyPairAic128Nb2(l1A + 104U * 128U, srcGm, a4 & 0xFFFFFFFFULL, a4 >> 32);
    CopyPairAic128Nb2(l1A + 106U * 128U, srcGm, a5 & 0xFFFFFFFFULL, a5 >> 32);
    CopyPairAic128Nb2(l1A + 108U * 128U, srcGm, a6 & 0xFFFFFFFFULL, a6 >> 32);
    CopyPairAic128Nb2(l1A + 110U * 128U, srcGm, a7 & 0xFFFFFFFFULL, a7 >> 32);

    CopyPairAic128Nb2(l1A + 112U * 128U, srcGm, b0 & 0xFFFFFFFFULL, b0 >> 32);
    CopyPairAic128Nb2(l1A + 114U * 128U, srcGm, b1 & 0xFFFFFFFFULL, b1 >> 32);
    CopyPairAic128Nb2(l1A + 116U * 128U, srcGm, b2 & 0xFFFFFFFFULL, b2 >> 32);
    CopyPairAic128Nb2(l1A + 118U * 128U, srcGm, b3 & 0xFFFFFFFFULL, b3 >> 32);
    CopyPairAic128Nb2(l1A + 120U * 128U, srcGm, b4 & 0xFFFFFFFFULL, b4 >> 32);
    CopyPairAic128Nb2(l1A + 122U * 128U, srcGm, b5 & 0xFFFFFFFFULL, b5 >> 32);
    CopyPairAic128Nb2(l1A + 124U * 128U, srcGm, b6 & 0xFFFFFFFFULL, b6 >> 32);
    CopyPairAic128Nb2(l1A + 126U * 128U, srcGm, b7 & 0xFFFFFFFFULL, b7 >> 32);
}

template <uint32_t NUM_TILES>
__aicore__ inline void FastC5_Aic_SPipe2_EarlyL0B_V153(GM_ADDR src, GM_ADDR index, GM_ADDR out, GM_ADDR workspace) {
    (void)workspace;
    ICachePreLoad(4);
    const uint32_t aic  = static_cast<uint32_t>(GetBlockIdx());
    constexpr uint32_t aicRows = NUM_TILES * 128U;
    constexpr uint32_t aicBase = 200000U - 16U * aicRows;
    const uint32_t rowStart = aicBase + aic * aicRows;

    __gm__ int8_t   *srcGm = reinterpret_cast<__gm__ int8_t *>(src);
    __gm__ uint32_t *idxGm = reinterpret_cast<__gm__ uint32_t *>(index) + rowStart;
    __gm__ int8_t   *outGm = reinterpret_cast<__gm__ int8_t *>(out) + static_cast<uint64_t>(rowStart) * 128U;

    __cbuf__ int8_t *l1B    = reinterpret_cast<__cbuf__ int8_t *>(0U);
    __cbuf__ int8_t *l1Base = reinterpret_cast<__cbuf__ int8_t *>(4096U);
    __ca__   int8_t *l0A0   = reinterpret_cast<__ca__   int8_t *>(0U);
    __ca__   int8_t *l0A1   = reinterpret_cast<__ca__   int8_t *>(16384U);
    __cb__   int8_t *l0B    = reinterpret_cast<__cb__   int8_t *>(0U);
    __cc__  int32_t *l0C0   = reinterpret_cast<__cc__  int32_t *>(0U);
    __cc__  int32_t *l0C1   = reinterpret_cast<__cc__  int32_t *>(65536U);

    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ int8_t *>(131072U),
                    reinterpret_cast<__gm__ int8_t *>(idxGm),
                    (int8_t)0, (uint16_t)1, static_cast<uint16_t>(NUM_TILES * 16U),
                    (uint16_t)0, (uint16_t)0, (pad_t)0);
    set_nd_para(1ULL);
    set_quant_pre((1ULL << 46) | 0x3F800000ULL);

    GatherAic128_SPipe2_V140(l1Base + 0U * 16384U, srcGm, reinterpret_cast<const __gm__ uint64_t *>(idxGm + 0U));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    CrossCoreWaitFlag(0);
    copy_gm_to_cbuf(l1B, outGm, (int8_t)0, (uint16_t)1, (uint16_t)32, (uint16_t)0, (uint16_t)0, (pad_t)0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    load_cbuf_to_cb(l0B, l1B, (uint16_t)0, (uint8_t)2, (uint16_t)1, (uint16_t)0, (uint8_t)0, false, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(l0A0, l1Base + 0U * 16384U, (uint16_t)0, (uint8_t)32, (uint16_t)1, (uint16_t)0, (uint8_t)0, false, inc);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C0, l0A0, l0B, (uint16_t)512, (uint16_t)32, (uint16_t)32, (uint8_t)0, false, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    copy_matrix_cc_to_gm(outGm, l0C0,
                         (uint8_t)0, (uint16_t)32, (uint16_t)512, (uint32_t)32, (uint16_t)512,
                         (uint8_t)0, QuantMode_t::REQ8, (uint8_t)0, false, true);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

    GatherAic128_SPipe2_V140(l1Base + 1U * 16384U, srcGm, reinterpret_cast<const __gm__ uint64_t *>(idxGm + 128U));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    GatherAic128_SPipe2_V140(l1Base + 2U * 16384U, srcGm, reinterpret_cast<const __gm__ uint64_t *>(idxGm + 256U));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    GatherAic128_SPipe2_V140(l1Base + 3U * 16384U, srcGm, reinterpret_cast<const __gm__ uint64_t *>(idxGm + 384U));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    GatherAic128_SPipe2_V140(l1Base + 0U * 16384U, srcGm, reinterpret_cast<const __gm__ uint64_t *>(idxGm + 512U));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    for (uint32_t ti = 1U; ti < NUM_TILES; ++ti) {
        const uint32_t cSlot = ti & 3U;
        const bool isOdd = (ti & 1U) != 0U;
        __cbuf__ int8_t *l1A = l1Base + cSlot * 16384U;
        __ca__   int8_t *l0A = isOdd ? l0A1 : l0A0;
        __cc__  int32_t *l0C = isOdd ? l0C1 : l0C0;
        const uint32_t tileOff = ti * 128U;

        if (cSlot == 0U)      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        else if (cSlot == 1U) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        else if (cSlot == 2U) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        else                  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

        if (ti >= 2U) {
            if (isOdd) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            else       wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        load_cbuf_to_ca(l0A, l1A, (uint16_t)0, (uint8_t)32, (uint16_t)1, (uint16_t)0, (uint8_t)0, false, inc);
        if (ti + 4U < NUM_TILES) {
            if (cSlot == 0U)      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            else if (cSlot == 1U) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            else if (cSlot == 2U) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            else                  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        }
        if (isOdd) { set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1); }
        else       { set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0); }

        if (ti >= 2U) {
            if (isOdd) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            else       wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        mad(l0C, l0A, l0B, (uint16_t)512, (uint16_t)32, (uint16_t)32, (uint8_t)0, false, false, true);
        if (ti + 2U < NUM_TILES) {
            if (isOdd) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            else       set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (isOdd) { set_flag(PIPE_M, PIPE_FIX, EVENT_ID1); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); }
        else       { set_flag(PIPE_M, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); }

        copy_matrix_cc_to_gm(outGm + static_cast<uint64_t>(tileOff) * 128U, l0C,
                             (uint8_t)0, (uint16_t)32, (uint16_t)512, (uint32_t)32, (uint16_t)512,
                             (uint8_t)0, QuantMode_t::REQ8, (uint8_t)0, false, true);
        if (ti + 2U < NUM_TILES) {
            if (isOdd) set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            else       set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }

        if (ti + 4U < NUM_TILES) {
            if (cSlot == 0U)      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            else if (cSlot == 1U) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            else if (cSlot == 2U) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            else                  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            GatherAic128_SPipe2_V140(l1A, srcGm, reinterpret_cast<const __gm__ uint64_t *>(idxGm + (ti + 4U) * 128U));
            if (cSlot == 0U)      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            else if (cSlot == 1U) set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            else if (cSlot == 2U) set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            else                  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
    }
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
}

__aicore__ inline void GatherAic128_Ld32_DcPre_V150(__cbuf__ int8_t *l1A, __gm__ int8_t *srcGm,
                                                    const __gm__ uint32_t *tIdx) {
    dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint32_t *>(tIdx)), (int16_t)64);
    uint64_t a0 = tIdx[0], a1 = tIdx[1], a2 = tIdx[2], a3 = tIdx[3];
    uint64_t a4 = tIdx[4], a5 = tIdx[5], a6 = tIdx[6], a7 = tIdx[7];
    for (uint32_t j = 0U; j < 112U; j += 16U) {
        if (j < 96U) dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint32_t *>(tIdx + j + 32U)), (int16_t)0);
        const uint64_t b0 = tIdx[j + 8U],  b1 = tIdx[j + 9U],  b2 = tIdx[j + 10U], b3 = tIdx[j + 11U];
        const uint64_t b4 = tIdx[j + 12U], b5 = tIdx[j + 13U], b6 = tIdx[j + 14U], b7 = tIdx[j + 15U];
        copy_gm_to_cbuf(l1A + (j + 0U)  * 128U, srcGm + (a0 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 1U)  * 128U, srcGm + (a1 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 2U)  * 128U, srcGm + (a2 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 3U)  * 128U, srcGm + (a3 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 4U)  * 128U, srcGm + (a4 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 5U)  * 128U, srcGm + (a5 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 6U)  * 128U, srcGm + (a6 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 7U)  * 128U, srcGm + (a7 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);

        a0 = tIdx[j + 16U]; a1 = tIdx[j + 17U]; a2 = tIdx[j + 18U]; a3 = tIdx[j + 19U];
        a4 = tIdx[j + 20U]; a5 = tIdx[j + 21U]; a6 = tIdx[j + 22U]; a7 = tIdx[j + 23U];
        copy_gm_to_cbuf(l1A + (j + 8U)  * 128U, srcGm + (b0 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 9U)  * 128U, srcGm + (b1 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 10U) * 128U, srcGm + (b2 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 11U) * 128U, srcGm + (b3 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 12U) * 128U, srcGm + (b4 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 13U) * 128U, srcGm + (b5 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 14U) * 128U, srcGm + (b6 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
        copy_gm_to_cbuf(l1A + (j + 15U) * 128U, srcGm + (b7 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    }
    const uint64_t b0 = tIdx[120U], b1 = tIdx[121U], b2 = tIdx[122U], b3 = tIdx[123U];
    const uint64_t b4 = tIdx[124U], b5 = tIdx[125U], b6 = tIdx[126U], b7 = tIdx[127U];
    copy_gm_to_cbuf(l1A + 112U * 128U, srcGm + (a0 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 113U * 128U, srcGm + (a1 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 114U * 128U, srcGm + (a2 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 115U * 128U, srcGm + (a3 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 116U * 128U, srcGm + (a4 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 117U * 128U, srcGm + (a5 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 118U * 128U, srcGm + (a6 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 119U * 128U, srcGm + (a7 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 120U * 128U, srcGm + (b0 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 121U * 128U, srcGm + (b1 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 122U * 128U, srcGm + (b2 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 123U * 128U, srcGm + (b3 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 124U * 128U, srcGm + (b4 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 125U * 128U, srcGm + (b5 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 126U * 128U, srcGm + (b6 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
    copy_gm_to_cbuf(l1A + 127U * 128U, srcGm + (b7 << 7), (int8_t)0, (uint16_t)1, (uint16_t)4, (uint16_t)0, (uint16_t)0, (pad_t)0);
}

__aicore__ inline void RunGenAicAlign_Cube(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                           const GatherCooTilingData &tiling) {
    ICachePreLoad(4);
    const uint32_t numAic = tiling.aicNumCores;
    const uint32_t aic = static_cast<uint32_t>(GetBlockIdx());
    if (aic >= numAic) return;
    const uint32_t numTiles = tiling.aicTiles;
    const uint32_t aicRows  = numTiles * 128U;
    const uint32_t rowStart = tiling.aicBase + aic * aicRows;

    const bool bypassOut = (tiling.writeGroup & 1U) != 0U;
    const bool bypassSrc = (tiling.writeGroup & 2U) != 0U;
    __gm__ int8_t   *srcGm    = ApplyOutL2(reinterpret_cast<__gm__ int8_t *>(src), bypassSrc);
    __gm__ uint32_t *idxGm    = reinterpret_cast<__gm__ uint32_t *>(index) + rowStart;
    __gm__ int8_t   *outGmRaw = reinterpret_cast<__gm__ int8_t *>(out) + static_cast<uint64_t>(rowStart) * 128ULL;
    __gm__ int8_t   *outGm    = ApplyOutL2(reinterpret_cast<__gm__ int8_t *>(out), bypassOut) + static_cast<uint64_t>(rowStart) * 128ULL;

    __cbuf__ int8_t *l1B    = reinterpret_cast<__cbuf__ int8_t *>(0U);
    __cbuf__ int8_t *l1Base = reinterpret_cast<__cbuf__ int8_t *>(4096U);
    __ca__   int8_t *l0A0   = reinterpret_cast<__ca__   int8_t *>(0U);
    __ca__   int8_t *l0A1   = reinterpret_cast<__ca__   int8_t *>(16384U);
    __cb__   int8_t *l0B    = reinterpret_cast<__cb__   int8_t *>(0U);
    __cc__  int32_t *l0C0   = reinterpret_cast<__cc__  int32_t *>(0U);
    __cc__  int32_t *l0C1   = reinterpret_cast<__cc__  int32_t *>(65536U);

    set_nd_para(1ULL);
    set_quant_pre((1ULL << 46) | 0x3F800000ULL);

    GatherAic128_Ld32_DcPre_V150(l1Base + 0U * 16384U, srcGm, idxGm + 0U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    CrossCoreWaitFlag(0);
    copy_gm_to_cbuf(l1B, outGmRaw, (int8_t)0, (uint16_t)1, (uint16_t)32, (uint16_t)0, (uint16_t)0, (pad_t)0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    load_cbuf_to_cb(l0B, l1B, (uint16_t)0, (uint8_t)2, (uint16_t)1, (uint16_t)0, (uint8_t)0, false, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(l0A0, l1Base + 0U * 16384U, (uint16_t)0, (uint8_t)32, (uint16_t)1, (uint16_t)0, (uint8_t)0, false, inc);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C0, l0A0, l0B, (uint16_t)512, (uint16_t)32, (uint16_t)32, (uint8_t)0, false, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    copy_matrix_cc_to_gm(outGm, l0C0,
                         (uint8_t)0, (uint16_t)32, (uint16_t)512, (uint32_t)32, (uint16_t)512,
                         (uint8_t)0, QuantMode_t::REQ8, (uint8_t)0, false, true);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

    GatherAic128_Ld32_DcPre_V150(l1Base + 1U * 16384U, srcGm, idxGm + 128U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    GatherAic128_Ld32_DcPre_V150(l1Base + 2U * 16384U, srcGm, idxGm + 256U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    GatherAic128_Ld32_DcPre_V150(l1Base + 3U * 16384U, srcGm, idxGm + 384U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    GatherAic128_Ld32_DcPre_V150(l1Base + 0U * 16384U, srcGm, idxGm + 512U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    for (uint32_t ti = 1U; ti < numTiles; ++ti) {
        const uint32_t cSlot = ti & 3U;
        const bool isOdd = (ti & 1U) != 0U;
        __cbuf__ int8_t *l1A = l1Base + cSlot * 16384U;
        __ca__   int8_t *l0A = isOdd ? l0A1 : l0A0;
        __cc__  int32_t *l0C = isOdd ? l0C1 : l0C0;
        const uint64_t tileOffBytes = static_cast<uint64_t>(ti) * 16384ULL;

        if (cSlot == 0U)      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        else if (cSlot == 1U) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        else if (cSlot == 2U) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        else                  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

        if (ti >= 2U) {
            if (isOdd) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            else       wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        load_cbuf_to_ca(l0A, l1A, (uint16_t)0, (uint8_t)32, (uint16_t)1, (uint16_t)0, (uint8_t)0, false, inc);
        if (ti + 4U < numTiles) {
            if (cSlot == 0U)      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            else if (cSlot == 1U) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            else if (cSlot == 2U) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            else                  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        }
        if (isOdd) { set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1); }
        else       { set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0); }

        if (ti >= 2U) {
            if (isOdd) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            else       wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        mad(l0C, l0A, l0B, (uint16_t)512, (uint16_t)32, (uint16_t)32, (uint8_t)0, false, false, true);
        if (ti + 2U < numTiles) {
            if (isOdd) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            else       set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (isOdd) { set_flag(PIPE_M, PIPE_FIX, EVENT_ID1); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); }
        else       { set_flag(PIPE_M, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); }

        copy_matrix_cc_to_gm(outGm + tileOffBytes, l0C,
                             (uint8_t)0, (uint16_t)32, (uint16_t)512, (uint32_t)32, (uint16_t)512,
                             (uint8_t)0, QuantMode_t::REQ8, (uint8_t)0, false, true);
        if (ti + 2U < numTiles) {
            if (isOdd) set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            else       set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }

        if (ti + 4U < numTiles) {
            if (cSlot == 0U)      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            else if (cSlot == 1U) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            else if (cSlot == 2U) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            else                  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            GatherAic128_Ld32_DcPre_V150(l1A, srcGm, idxGm + (ti + 4U) * 128U);
            if (cSlot == 0U)      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            else if (cSlot == 1U) set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            else if (cSlot == 2U) set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            else                  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
    }
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
}

template <uint32_t SHIFT, uint16_t BLKS, uint32_t TILE_ROWS>
__aicore__ inline void GatherTileAic32_64(__cbuf__ int8_t *l1A, __gm__ int8_t *srcGm,
                                          const __gm__ uint32_t *idxGm) {
    constexpr uint32_t RB = 1U << SHIFT;
    __cbuf__ int8_t *d = l1A;
    uint32_t rem = TILE_ROWS;
    if (((reinterpret_cast<uintptr_t>(idxGm) & 7U) == 0U)) {
        const __gm__ uint64_t *p64 = reinterpret_cast<const __gm__ uint64_t *>(idxGm);
        while (rem >= 8U) {
            const uint64_t q0 = p64[0], q1 = p64[1], q2 = p64[2], q3 = p64[3];
            copy_gm_to_cbuf(d + 0U * RB, srcGm + ((q0 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            copy_gm_to_cbuf(d + 1U * RB, srcGm + ((q0 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            copy_gm_to_cbuf(d + 2U * RB, srcGm + ((q1 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            copy_gm_to_cbuf(d + 3U * RB, srcGm + ((q1 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            copy_gm_to_cbuf(d + 4U * RB, srcGm + ((q2 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            copy_gm_to_cbuf(d + 5U * RB, srcGm + ((q2 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            copy_gm_to_cbuf(d + 6U * RB, srcGm + ((q3 & 0xFFFFFFFFULL) << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            copy_gm_to_cbuf(d + 7U * RB, srcGm + ((q3 >> 32)           << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
            p64 += 4U; d += 8U * RB; rem -= 8U;
        }
        return;
    }
    while (rem >= 4U) {
        const uint64_t r0 = idxGm[0], r1 = idxGm[1], r2 = idxGm[2], r3 = idxGm[3];
        copy_gm_to_cbuf(d + 0U * RB, srcGm + (r0 << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
        copy_gm_to_cbuf(d + 1U * RB, srcGm + (r1 << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
        copy_gm_to_cbuf(d + 2U * RB, srcGm + (r2 << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
        copy_gm_to_cbuf(d + 3U * RB, srcGm + (r3 << SHIFT), 0, 1, BLKS, 0, 0, (pad_t)0);
        idxGm += 4U; d += 4U * RB; rem -= 4U;
    }
}

template <uint32_t SHIFT, uint16_t BLKS, uint32_t TILE_ROWS>
__aicore__ inline void RunGenAic32_64_Cube(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                           const GatherCooTilingData &tiling) {
    ICachePreLoad(4);
    const uint32_t numAic = tiling.aicNumCores;
    const uint32_t aic = static_cast<uint32_t>(GetBlockIdx());
    if (aic >= numAic) return;
    const uint32_t numTiles = tiling.aicTiles;
    const uint32_t aicRows  = numTiles * TILE_ROWS;
    const uint32_t rowStart = tiling.aicBase + aic * aicRows;
    const bool bypassOut = (tiling.writeGroup & 1U) != 0U;
    const bool bypassSrc = (tiling.writeGroup & 2U) != 0U;

    __gm__ int8_t   *srcGm    = ApplyOutL2(reinterpret_cast<__gm__ int8_t *>(src), bypassSrc);
    __gm__ uint32_t *idxGm    = reinterpret_cast<__gm__ uint32_t *>(index) + rowStart;
    __gm__ int8_t   *outGmRaw = reinterpret_cast<__gm__ int8_t *>(out) + (static_cast<uint64_t>(rowStart) << SHIFT);
    __gm__ int8_t   *outGmFix = ApplyOutL2(reinterpret_cast<__gm__ int8_t *>(out), bypassOut) + (static_cast<uint64_t>(rowStart) << SHIFT);

    __cbuf__ int8_t *l1B    = reinterpret_cast<__cbuf__ int8_t *>(0U);
    __cbuf__ int8_t *l1Base = reinterpret_cast<__cbuf__ int8_t *>(4096U);
    __ca__   int8_t *l0A0   = reinterpret_cast<__ca__   int8_t *>(0U);
    __ca__   int8_t *l0A1   = reinterpret_cast<__ca__   int8_t *>(16384U);
    __cb__   int8_t *l0B    = reinterpret_cast<__cb__   int8_t *>(0U);
    __cc__  int32_t *l0C0   = reinterpret_cast<__cc__  int32_t *>(0U);
    __cc__  int32_t *l0C1   = reinterpret_cast<__cc__  int32_t *>(65536U);

    const uint32_t idxWarmStart = rowStart & ~7U;
    const uint32_t idxWarmBytes = (((aicRows + (rowStart - idxWarmStart)) * 4U) < 262144U)
        ? ((aicRows + (rowStart - idxWarmStart)) * 4U) : 262144U;
    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ int8_t *>(131072U),
                    reinterpret_cast<__gm__ int8_t *>(reinterpret_cast<__gm__ uint32_t *>(index) + idxWarmStart),
                    0, 1, static_cast<uint16_t>((idxWarmBytes + 31U) >> 5), 0, 0, (pad_t)0);
    set_nd_para(1ULL);
    set_quant_pre((1ULL << 46) | 0x3F800000ULL);

    for (uint32_t p = 0U; p < 4U; ++p) {
        GatherTileAic32_64<SHIFT, BLKS, TILE_ROWS>(l1Base + p * 16384U, srcGm, idxGm + p * TILE_ROWS);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(p));
    }

    CrossCoreWaitFlag(0);
    copy_gm_to_cbuf(l1B, outGmRaw, 0, 1, 32, 0, 0, (pad_t)0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7); wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    load_cbuf_to_cb(l0B, l1B, 0, 2, 1, 0, 0, false, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    for (uint32_t ti = 0U; ti < numTiles; ++ti) {
        const uint32_t cSlot = ti & 3U;
        const bool isOdd = (ti & 1U) != 0U;
        const event_t slotEv = static_cast<event_t>(cSlot);
        const event_t oeEv   = isOdd ? EVENT_ID1 : EVENT_ID0;
        __cbuf__ int8_t *l1A = l1Base + cSlot * 16384U;
        __ca__   int8_t *l0A = isOdd ? l0A1 : l0A0;
        __cc__  int32_t *l0C = isOdd ? l0C1 : l0C0;

        wait_flag(PIPE_MTE2, PIPE_MTE1, slotEv);
        if (ti >= 2U) wait_flag(PIPE_M, PIPE_MTE1, oeEv);
        load_cbuf_to_ca(l0A, l1A, 0, 32, 1, 0, 0, false, inc);
        if (ti + 4U < numTiles) set_flag(PIPE_MTE1, PIPE_MTE2, slotEv);
        set_flag(PIPE_MTE1, PIPE_M, oeEv); wait_flag(PIPE_MTE1, PIPE_M, oeEv);

        if (ti >= 2U) wait_flag(PIPE_FIX, PIPE_M, oeEv);
        mad(l0C, l0A, l0B, 512, 32, 32, 0, false, false, true);
        if (ti + 2U < numTiles) set_flag(PIPE_M, PIPE_MTE1, oeEv);
        set_flag(PIPE_M, PIPE_FIX, oeEv); wait_flag(PIPE_M, PIPE_FIX, oeEv);

        copy_matrix_cc_to_gm(outGmFix + static_cast<uint64_t>(ti) * 16384ULL, l0C,
                             0, 32, 512, 32, 512, 0, QuantMode_t::REQ8, 0, false, true);
        if (ti + 2U < numTiles) set_flag(PIPE_FIX, PIPE_M, oeEv);

        if (ti + 4U < numTiles) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, slotEv);
            GatherTileAic32_64<SHIFT, BLKS, TILE_ROWS>(l1A, srcGm, idxGm + (ti + 4U) * TILE_ROWS);
            set_flag(PIPE_MTE2, PIPE_MTE1, slotEv);
        }
    }
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
}

#endif

template <uint32_t GC_PATH>
__global__ __aicore__ void gather_coo(GM_ADDR src, GM_ADDR index, GM_ADDR out,
                                      GM_ADDR workspace, GM_ADDR tiling) {
#ifdef __DAV_C220_VEC__
    if constexpr (GC_PATH == GC_PATH_C1_FP32_128X8) {
        FastC1_Vgatherb_1c_NoPre(src, index, out);
    } else if constexpr (GC_PATH == GC_PATH_C2_FP32_64X64) {
        FastC2_4c_VcopyFast(src, index, out);
    } else if constexpr (GC_PATH == GC_PATH_C3_FP32_K128) {
        FastC3_24c_Id64_LegNb2(src, index, out);
    } else if constexpr (GC_PATH == GC_PATH_C4_FP32_8192X32) {
        FastC4_LegacyNb2_20c(src, index, out);
    } else if constexpr (GC_PATH == GC_PATH_C5_FP32_K32) {
        FastC5_Aiv_4s320_V147<29U>(src, index, out, workspace);
    } else if constexpr (GC_PATH == GC_PATH_C6_FP32_K256) {
        FastC6_V62_28c_4s_NoBar(src, index, out);
    } else if constexpr (GC_PATH == GC_PATH_C7_FP16_128X8) {
        FastC7_128x8_B2(src, index, out);
    } else if constexpr (GC_PATH == GC_PATH_C8_FP16_64X64) {
        FastC8_2c_Vgatherb_NoPre(src, index, out);
    } else {
        (void)workspace;
        REGISTER_TILING_DEFAULT(GatherCooTilingData);
        GET_TILING_DATA_WITH_STRUCT(GatherCooTilingData, tilingData, tiling);
        if constexpr (GC_PATH == GC_PATH_GEN_AIC128) {
            if (tilingData.aicRowsTile == 128U)      RunGenAicAlign_Vec(src, index, out, tilingData);
            else if (tilingData.aicRowsTile == 256U) RunGenAic32_64_Vec<6U, 2U>(src, index, out, tilingData);
            else                                     RunGenAic32_64_Vec<5U, 1U>(src, index, out, tilingData);
        } else if constexpr (GC_PATH == GC_PATH_GEN_AIV_BYPASS) {
            RunGeneralBypassAiv(src, index, out, tilingData);
        } else if constexpr (GC_PATH == GC_PATH_GEN_SRC_TILED) {
            RunSrcTiledEntry(src, index, out, tilingData);
        } else if constexpr (GC_PATH == GC_PATH_GEN_MIX_B4 || GC_PATH == GC_PATH_GEN_AIV_B4) {
            RunGeneralV168<uint32_t>(src, index, out, tilingData);
        } else if constexpr (GC_PATH == GC_PATH_GEN_MIX_B2 || GC_PATH == GC_PATH_GEN_AIV_B2) {
            RunGeneralV168<uint16_t>(src, index, out, tilingData);
        } else if constexpr (GC_PATH == GC_PATH_GEN_MIX_B1 || GC_PATH == GC_PATH_GEN_AIV_B1) {
            RunGeneralV168<uint8_t>(src, index, out, tilingData);
        }
    }
#else
    if constexpr (GC_PATH == GC_PATH_C5_FP32_K32) {
        (void)tiling;
        FastC5_Aic_SPipe2_EarlyL0B_V153<29U>(src, index, out, workspace);
    } else if constexpr (GC_PATH == GC_PATH_GEN_AIC128) {
        (void)workspace;
        REGISTER_TILING_DEFAULT(GatherCooTilingData);
        GET_TILING_DATA_WITH_STRUCT(GatherCooTilingData, tilingData, tiling);
        if (tilingData.aicRowsTile == 128U)      RunGenAicAlign_Cube(src, index, out, tilingData);
        else if (tilingData.aicRowsTile == 256U) RunGenAic32_64_Cube<6U, 2U, 256U>(src, index, out, tilingData);
        else                                     RunGenAic32_64_Cube<5U, 1U, 512U>(src, index, out, tilingData);
    } else {
        (void)src; (void)index; (void)out; (void)workspace; (void)tiling;
    }
#endif
}
