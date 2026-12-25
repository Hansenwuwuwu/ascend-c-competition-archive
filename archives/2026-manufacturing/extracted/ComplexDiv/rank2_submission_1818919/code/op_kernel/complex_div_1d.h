// 1D Contiguous Kernels: Mode 0 (SAME), Mode 1 (SCALAR_B), Mode 2 (SCALAR_A)
// - MTE2 prefetch issued BEFORE scalar GM reads & vector_dup (overlaps prologue on tiny shapes!)
// - Zero inner-loop set_va_reg_sb (VA0..VA7 preloaded once in prologue -> zero S_DRAIN stalls!)
// - 100% 3-Macro-Bank isolated ubMerge in MB1 (reusing dead {a,b}/{c,d} -> ZERO MB2 contention with MTE3!)
// - Zero %512 UB bank conflicts, zero PIPE_ALL, zero runtime UDIV, <=16 GPRs per function!
#pragma once

#include "complex_div_common.h"

namespace ComplexDiv1D {

using namespace AscendC;
using namespace ComplexDivCommon;

template <typename RealT>
__aicore__ inline void RunReal1D_Same(
    const __gm__ RealT *gmA, const __gm__ RealT *gmB, __gm__ RealT *gmO,
    uint64_t startElem, uint64_t myElems, uint32_t nTiles) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t TILE_ELEMS = 21504U / ELEM_B;  // 3-stage 21KB (0x5400 % 512 == 0!)

    __ubuf__ RealT *ubA[3] = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x05400U), UbPtr<RealT>(0x0A800U)};
    __ubuf__ RealT *ubB[3] = {UbPtr<RealT>(0x10100U), UbPtr<RealT>(0x15500U), UbPtr<RealT>(0x1A900U)};
    __ubuf__ RealT *ubC[3] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x25400U), UbPtr<RealT>(0x2A800U)};

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint64_t pOff = static_cast<uint64_t>(p) * TILE_ELEMS;
        uint32_t pCur = static_cast<uint32_t>((pOff + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - pOff));
        LoadBytes(ubA[p], gmA + startElem + pOff, pCur * ELEM_B);
        LoadBytes(ubB[p], gmB + startElem + pOff, pCur * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }
    uint32_t s = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t ev = static_cast<event_t>(s);
        uint64_t off = static_cast<uint64_t>(t) * TILE_ELEMS;
        uint32_t cur = static_cast<uint32_t>((off + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - off));
        uint8_t rep = static_cast<uint8_t>((cur + VEC_ELEMS - 1U) >> VEC_SHIFT);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 3U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        vdiv(ubC[s], ubA[s], ubB[s], rep, 1, 1, 1, 8, 8, 8);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        StoreBytes(gmO + startElem + off, ubC[s], cur * ELEM_B);
        if (t + 3U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint64_t nOff = static_cast<uint64_t>(t + 3U) * TILE_ELEMS;
            uint32_t nCur = static_cast<uint32_t>((nOff + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - nOff));
            LoadBytes(ubA[s], gmA + startElem + nOff, nCur * ELEM_B);
            LoadBytes(ubB[s], gmB + startElem + nOff, nCur * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
        if (++s == 3U) {
            s = 0U;
        }
    }
}

template <typename RealT>
__aicore__ inline void RunReal1D_ScalarB(
    const __gm__ RealT *gmA, const __gm__ RealT *gmB, __gm__ RealT *gmO,
    uint64_t startElem, uint64_t myElems, uint32_t nTiles) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t TILE_ELEMS = 32768U / ELEM_B;  // 3-in / 2-out 32KB (exact C6 pipeline!)

    __ubuf__ RealT *ubS    = UbPtr<RealT>(0x00100U);
    __ubuf__ RealT *ubA[3] = {UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x10000U), UbPtr<RealT>(0x18000U)};
    __ubuf__ RealT *ubC[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint64_t pOff = static_cast<uint64_t>(p) * TILE_ELEMS;
        uint32_t pCur = static_cast<uint32_t>((pOff + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - pOff));
        LoadBytes(ubA[p], gmA + startElem + pOff, pCur * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    RealT bVal = *gmB;
    vector_dup(ubS, bVal, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    uint32_t sa = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t evA = static_cast<event_t>(sa);
        uint32_t sc = t & 1U;
        event_t evC = static_cast<event_t>(sc);
        uint64_t off = static_cast<uint64_t>(t) * TILE_ELEMS;
        uint32_t cur = static_cast<uint32_t>((off + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - off));
        uint8_t rep = static_cast<uint8_t>((cur + VEC_ELEMS - 1U) >> VEC_SHIFT);

        wait_flag(PIPE_MTE2, PIPE_V, evA);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evC);
        }
        vdiv(ubC[sc], ubA[sa], ubS, rep, 1, 1, 0, 8, 8, 0);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evA);
        }
        set_flag(PIPE_V, PIPE_MTE3, evC);
        wait_flag(PIPE_V, PIPE_MTE3, evC);
        StoreBytes(gmO + startElem + off, ubC[sc], cur * ELEM_B);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evC);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evA);
            uint64_t nOff = static_cast<uint64_t>(t + 3U) * TILE_ELEMS;
            uint32_t nCur = static_cast<uint32_t>((nOff + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - nOff));
            LoadBytes(ubA[sa], gmA + startElem + nOff, nCur * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, evA);
        }
        if (++sa == 3U) {
            sa = 0U;
        }
    }
}

template <typename RealT>
__aicore__ inline void RunReal1D_ScalarA(
    const __gm__ RealT *gmA, const __gm__ RealT *gmB, __gm__ RealT *gmO,
    uint64_t startElem, uint64_t myElems, uint32_t nTiles) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t TILE_ELEMS = 32768U / ELEM_B;  // 3-in / 2-out 32KB (exact C6 pipeline!)

    __ubuf__ RealT *ubS    = UbPtr<RealT>(0x00100U);
    __ubuf__ RealT *ubB[3] = {UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x10000U), UbPtr<RealT>(0x18000U)};
    __ubuf__ RealT *ubC[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint64_t pOff = static_cast<uint64_t>(p) * TILE_ELEMS;
        uint32_t pCur = static_cast<uint32_t>((pOff + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - pOff));
        LoadBytes(ubB[p], gmB + startElem + pOff, pCur * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    RealT aVal = *gmA;
    vector_dup(ubS, aVal, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    uint32_t sb = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t evB = static_cast<event_t>(sb);
        uint32_t sc = t & 1U;
        event_t evC = static_cast<event_t>(sc);
        uint64_t off = static_cast<uint64_t>(t) * TILE_ELEMS;
        uint32_t cur = static_cast<uint32_t>((off + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - off));
        uint8_t rep = static_cast<uint8_t>((cur + VEC_ELEMS - 1U) >> VEC_SHIFT);

        wait_flag(PIPE_MTE2, PIPE_V, evB);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evC);
        }
        vdiv(ubC[sc], ubS, ubB[sb], rep, 1, 0, 1, 8, 0, 8);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evB);
        }
        set_flag(PIPE_V, PIPE_MTE3, evC);
        wait_flag(PIPE_V, PIPE_MTE3, evC);
        StoreBytes(gmO + startElem + off, ubC[sc], cur * ELEM_B);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evC);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evB);
            uint64_t nOff = static_cast<uint64_t>(t + 3U) * TILE_ELEMS;
            uint32_t nCur = static_cast<uint32_t>((nOff + TILE_ELEMS <= myElems) ? TILE_ELEMS : (myElems - nOff));
            LoadBytes(ubB[sb], gmB + startElem + nOff, nCur * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, evB);
        }
        if (++sb == 3U) {
            sb = 0U;
        }
    }
}

template <typename RealT, uint32_t Mode>
__aicore__ inline void RunReal1D_Tiny(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
    if (GetBlockIdx() != 0U || td.totalElems == 0ULL) {
        return;
    }
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    uint32_t cur = static_cast<uint32_t>(td.totalElems);
    uint8_t rep = static_cast<uint8_t>((cur + VEC_ELEMS - 1U) >> VEC_SHIFT);

    SetFullMask<RealT>();
    const __gm__ RealT *gmA = reinterpret_cast<const __gm__ RealT *>(dividend);
    const __gm__ RealT *gmB = reinterpret_cast<const __gm__ RealT *>(divisor);
    __gm__ RealT *gmO = reinterpret_cast<__gm__ RealT *>(out);
    __ubuf__ RealT *ubA = UbPtr<RealT>(0x00000U);
    __ubuf__ RealT *ubB = UbPtr<RealT>(0x10100U);
    __ubuf__ RealT *ubC = UbPtr<RealT>(0x20000U);

    if constexpr (Mode == 0U) {
        LoadBytes(ubA, gmA, cur * ELEM_B);
        LoadBytes(ubB, gmB, cur * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vdiv(ubC, ubA, ubB, rep, 1, 1, 1, 8, 8, 8);
    } else if constexpr (Mode == 1U) {
        LoadBytes(ubA, gmA, cur * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if constexpr (ELEM_B == 4U) {
            float invB = 1.0f / static_cast<float>(*gmB);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmuls(reinterpret_cast<__ubuf__ float *>(ubC),
                  reinterpret_cast<__ubuf__ float *>(ubA), invB, rep, 1, 1, 8, 8);
        } else {
            RealT bVal = *gmB;
            vector_dup(ubB, bVal, 1U, 1U, 1U, 8U, 0U);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            pipe_barrier(PIPE_V);
            vdiv(ubC, ubA, ubB, rep, 1, 1, 0, 8, 8, 0);
        }
    } else {
        LoadBytes(ubB, gmB, cur * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RealT aVal = *gmA;
        vector_dup(ubA, aVal, 1U, 1U, 1U, 8U, 0U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        vdiv(ubC, ubA, ubB, rep, 1, 0, 1, 8, 0, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytes(gmO, ubC, cur * ELEM_B);
}

template <typename RealT, uint32_t Mode>
__aicore__ inline void RunReal1D_Mode(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= td.blockDim || td.totalElems == 0ULL) {
        return;
    }
    constexpr uint32_t ALIGN_SHIFT = (sizeof(RealT) == 2U) ? 4U : 3U;
    uint64_t myBlocks = td.baseUnitsPerCore + (coreIdx < td.remUnits ? 1ULL : 0ULL);
    uint64_t startBlock = static_cast<uint64_t>(coreIdx) * td.baseUnitsPerCore +
                          (coreIdx < td.remUnits ? static_cast<uint64_t>(coreIdx) : static_cast<uint64_t>(td.remUnits));
    uint64_t startElem = startBlock << ALIGN_SHIFT;
    if (myBlocks == 0ULL || startElem >= td.totalElems) {
        return;
    }
    uint64_t myElems = myBlocks << ALIGN_SHIFT;
    if (startElem + myElems > td.totalElems) {
        myElems = td.totalElems - startElem;
    }
    uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;

    SetFullMask<RealT>();
    const __gm__ RealT *gmA = reinterpret_cast<const __gm__ RealT *>(dividend);
    const __gm__ RealT *gmB = reinterpret_cast<const __gm__ RealT *>(divisor);
    __gm__ RealT *gmO = reinterpret_cast<__gm__ RealT *>(out);
    if ((td.flags & CDIV_FLAG_STREAM_A) != 0U) {
        gmA = L2CacheAlter<RealT, CacheRwMode::READ>(const_cast<__gm__ RealT *>(gmA), CacheMode::CACHE_MODE_DISABLE);
    }
    if ((td.flags & CDIV_FLAG_STREAM_B) != 0U) {
        gmB = L2CacheAlter<RealT, CacheRwMode::READ>(const_cast<__gm__ RealT *>(gmB), CacheMode::CACHE_MODE_DISABLE);
    }

    if constexpr (Mode == 0U) {
        RunReal1D_Same<RealT>(gmA, gmB, gmO, startElem, myElems, nTiles);
    } else if constexpr (Mode == 1U) {
        RunReal1D_ScalarB<RealT>(gmA, gmB, gmO, startElem, myElems, nTiles);
    } else {
        RunReal1D_ScalarA<RealT>(gmA, gmB, gmO, startElem, myElems, nTiles);
    }
}

// ============================================================================
// Complex64 1D Kernels (Zero S_DRAIN + MB1 ubMerge -> Zero MB2 MTE3 Contention!)
// ============================================================================
__aicore__ inline void RunC64_1D_Same(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint64_t startElem, uint64_t myElems, uint32_t nTiles) {
    constexpr uint32_t TILE_C = 2048U;
    __ubuf__ float *ubX[2] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U)};
    __ubuf__ float *ubY[2] = {UbPtr<float>(0x10000U), UbPtr<float>(0x14000U)};
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint64_t pOff = static_cast<uint64_t>(p) * TILE_C;
        uint32_t pCur = static_cast<uint32_t>((pOff + TILE_C <= myElems) ? TILE_C : (myElems - pOff));
        LoadBytes(ubX[p], gmA + (startElem + pOff) * 2ULL, pCur * 8U);
        LoadBytes(ubY[p], gmB + (startElem + pOff) * 2ULL, pCur * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    // ubMerge = 0x18000 (MB1, reuses dead {a=0x18000, b=0x1A000} -> ZERO MB2 contention with MTE3!)
    Preload1StepVA(UbPtr<float>(0x18000U), UbPtr<float>(0x1A000U), UbPtr<float>(0x1C000U), UbPtr<float>(0x18000U), UbPtr<float>(0x08000U), UbPtr<float>(0x0A000U));
    vector_dup(UbPtr<float>(0x0E100U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 1U;
        event_t ev = static_cast<event_t>(s);
        uint64_t off = static_cast<uint64_t>(t) * TILE_C;
        uint32_t cur = static_cast<uint32_t>((off + TILE_C <= myElems) ? TILE_C : (myElems - off));
        uint16_t curBlks = static_cast<uint16_t>((cur + 3U) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((cur + 63U) >> 6);
        uint16_t halfBlks = static_cast<uint16_t>(rep1) << 3U;

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        copy_ubuf_to_ubuf(UbPtr<float>(0x1C000U), ubY[s], 0, 1U, curBlks, 0U, 0U);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);
        copy_ubuf_to_ubuf(UbPtr<float>(0x28100U), UbPtr<float>(0x18000U), 0, 1U, halfBlks, 0U, 0U);
        copy_ubuf_to_ubuf(UbPtr<float>(0x2A100U), UbPtr<float>(0x1A000U), 0, 1U, halfBlks, 0U, 0U);
        copy_ubuf_to_ubuf(UbPtr<float>(0x1C000U), ubX[s], 0, 1U, curBlks, 0U, 0U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x28100U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x18000U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x1A000U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x2A100U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x1A000U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x28100U), UbPtr<float>(0x18000U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        vdiv(UbPtr<float>(0x2A100U), UbPtr<float>(0x0E100U), UbPtr<float>(0x0C000U), rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x08000U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        copy_ubuf_to_ubuf(ubO[s], UbPtr<float>(0x18000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        StoreBytes(gmO + (startElem + off) * 2ULL, ubO[s], cur * 8U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint64_t nOff = static_cast<uint64_t>(t + 2U) * TILE_C;
            uint32_t nCur = static_cast<uint32_t>((nOff + TILE_C <= myElems) ? TILE_C : (myElems - nOff));
            LoadBytes(ubX[s], gmA + (startElem + nOff) * 2ULL, nCur * 8U);
            LoadBytes(ubY[s], gmB + (startElem + nOff) * 2ULL, nCur * 8U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}

__aicore__ inline void RunC64_1D_ScalarB(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint64_t startElem, uint64_t myElems, uint32_t nTiles) {
    constexpr uint32_t TILE_C = 2048U;
    __ubuf__ float *ubX[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint64_t pOff = static_cast<uint64_t>(p) * TILE_C;
        uint32_t pCur = static_cast<uint32_t>((pOff + TILE_C <= myElems) ? TILE_C : (myElems - pOff));
        LoadBytes(ubX[p], gmA + (startElem + pOff) * 2ULL, pCur * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    float u0 = (*gmB) / ((*gmB) * (*gmB) + (*(gmB + 1)) * (*(gmB + 1)));
    float v0 = (*(gmB + 1)) / ((*gmB) * (*gmB) + (*(gmB + 1)) * (*(gmB + 1)));
    Preload1StepVA(UbPtr<float>(0x10000U), UbPtr<float>(0x12000U), UbPtr<float>(0x18000U), UbPtr<float>(0x28000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));

    uint32_t sx = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t evX = static_cast<event_t>(sx);
        uint32_t so = t & 1U;
        event_t evO = static_cast<event_t>(so);
        uint64_t off = static_cast<uint64_t>(t) * TILE_C;
        uint32_t cur = static_cast<uint32_t>((off + TILE_C <= myElems) ? TILE_C : (myElems - off));
        uint16_t curBlks = static_cast<uint16_t>(((cur + 3U) >> 2U));
        uint8_t rep1 = static_cast<uint8_t>((cur + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, evX);
        copy_ubuf_to_ubuf(UbPtr<float>(0x18000U), ubX[sx], 0, 1U, curBlks, 0U, 0U);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evX);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        vmuls(UbPtr<float>(0x0C000U), UbPtr<float>(0x10000U), u0, rep1, 1, 1, 8, 8);
        vmuls(UbPtr<float>(0x0E000U), UbPtr<float>(0x12000U), u0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(UbPtr<float>(0x0C000U), UbPtr<float>(0x12000U), v0,  rep1, 1, 1, 8, 8);
        vaxpy(UbPtr<float>(0x0E000U), UbPtr<float>(0x10000U), -v0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[so], UbPtr<float>(0x28000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreBytes(gmO + (startElem + off) * 2ULL, ubO[so], cur * 8U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evX);
            uint64_t nOff = static_cast<uint64_t>(t + 3U) * TILE_C;
            uint32_t nCur = static_cast<uint32_t>((nOff + TILE_C <= myElems) ? TILE_C : (myElems - nOff));
            LoadBytes(ubX[sx], gmA + (startElem + nOff) * 2ULL, nCur * 8U);
            set_flag(PIPE_MTE2, PIPE_V, evX);
        }
        if (++sx == 3U) {
            sx = 0U;
        }
    }
}

__aicore__ inline void RunC64_1D_ScalarA(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint64_t startElem, uint64_t myElems, uint32_t nTiles) {
    constexpr uint32_t TILE_C = 2048U;
    __ubuf__ float *ubY[3]  = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *re      = UbPtr<float>(0x0C000U);
    __ubuf__ float *im      = UbPtr<float>(0x0E000U);
    __ubuf__ float *ubMerge = UbPtr<float>(0x10000U);  // MB1, reuses dead {c=0x10100, d=0x12100} (exact H18 layout!)
    __ubuf__ float *c       = UbPtr<float>(0x10100U);
    __ubuf__ float *d       = UbPtr<float>(0x12100U);
    __ubuf__ float *tmp     = UbPtr<float>(0x14100U);
    __ubuf__ float *den     = UbPtr<float>(0x16100U);
    __ubuf__ float *ubSplit = UbPtr<float>(0x18200U);
    __ubuf__ float *one8    = UbPtr<float>(0x1C300U);
    __ubuf__ float *ubO[2]  = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint64_t pOff = static_cast<uint64_t>(p) * TILE_C;
        uint32_t pCur = static_cast<uint32_t>((pOff + TILE_C <= myElems) ? TILE_C : (myElems - pOff));
        LoadBytes(ubY[p], gmB + (startElem + pOff) * 2ULL, pCur * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    float a0 = *gmA;
    float b0 = *(gmA + 1);
    float negA0 = -a0;
    Preload1StepVA(c, d, ubSplit, ubMerge, re, im);
    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    uint32_t sy = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t evY = static_cast<event_t>(sy);
        uint32_t so = t & 1U;
        event_t evO = static_cast<event_t>(so);
        uint64_t off = static_cast<uint64_t>(t) * TILE_C;
        uint32_t cur = static_cast<uint32_t>((off + TILE_C <= myElems) ? TILE_C : (myElems - off));
        uint16_t curBlks = static_cast<uint16_t>((cur + 3U) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((cur + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, evY);
        copy_ubuf_to_ubuf(ubSplit, ubY[sy], 0, 1U, curBlks, 0U, 0U);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evY);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        vmul(tmp, c, c, rep1, 1, 1, 1, 8, 8, 8);
        vmuls(re, c, a0, rep1, 1, 1, 8, 8);
        vmuls(im, c, b0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vmla(tmp, d, d, rep1, 1, 1, 1, 8, 8, 8);
        vaxpy(re, d, b0, rep1, 1, 1, 8, 8);
        vaxpy(im, d, negA0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vdiv(den, one8, tmp, rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);

        vmul(re, re, den, rep1, 1, 1, 1, 8, 8, 8);
        vmul(im, im, den, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[so], ubMerge, 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreBytes(gmO + (startElem + off) * 2ULL, ubO[so], cur * 8U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evY);
            uint64_t nOff = static_cast<uint64_t>(t + 3U) * TILE_C;
            uint32_t nCur = static_cast<uint32_t>((nOff + TILE_C <= myElems) ? TILE_C : (myElems - nOff));
            LoadBytes(ubY[sy], gmB + (startElem + nOff) * 2ULL, nCur * 8U);
            set_flag(PIPE_MTE2, PIPE_V, evY);
        }
        if (++sy == 3U) {
            sy = 0U;
        }
    }
}

template <uint32_t Mode>
__aicore__ inline void RunC64_1D_Tiny(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
    if (GetBlockIdx() != 0U || td.totalElems == 0ULL) {
        return;
    }
    uint32_t cur = static_cast<uint32_t>(td.totalElems);
    uint8_t rep1 = static_cast<uint8_t>((cur + 63U) >> 6);

    set_vector_mask(0ULL, ~0ULL);
    const __gm__ float *gmA = reinterpret_cast<const __gm__ float *>(dividend);
    const __gm__ float *gmB = reinterpret_cast<const __gm__ float *>(divisor);
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out);
    __ubuf__ float *ubX = UbPtr<float>(0x00000U);
    __ubuf__ float *ubY = UbPtr<float>(0x10000U);
    __ubuf__ float *ubO = UbPtr<float>(0x20000U);

    if constexpr (Mode == 0U) {
        LoadBytes(ubX, gmA, cur * 8U);
        LoadBytes(ubY, gmB, cur * 8U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        Preload1StepVA(UbPtr<float>(0x28100U), UbPtr<float>(0x2A100U), ubY, ubO, UbPtr<float>(0x08000U), UbPtr<float>(0x0A000U));
        vector_dup(UbPtr<float>(0x0E100U), 1.0f, 1U, 1U, 1U, 8U, 0U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        SplitComplex1Step(UbPtr<float>(0x18000U), UbPtr<float>(0x1A000U), ubX, rep1);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x28100U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x18000U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x1A000U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x2A100U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x1A000U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x2C100U), UbPtr<float>(0x18000U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x2C100U), rep1, 1, 1, 1, 8, 8, 8);
        vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x0E100U), UbPtr<float>(0x0C000U), rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x08000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
    } else if constexpr (Mode == 1U) {
        LoadBytes(ubX, gmA, cur * 8U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        float c0 = *gmB;
        float d0 = *(gmB + 1);
        float invD = 1.0f / (c0 * c0 + d0 * d0);
        float u0 = c0 * invD;
        float v0 = d0 * invD;
        Preload1StepVA(UbPtr<float>(0x18100U), UbPtr<float>(0x1A100U), ubX, ubO, UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);
        vmuls(UbPtr<float>(0x0C000U), UbPtr<float>(0x18100U), u0, rep1, 1, 1, 8, 8);
        vmuls(UbPtr<float>(0x0E000U), UbPtr<float>(0x1A100U), u0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(UbPtr<float>(0x0C000U), UbPtr<float>(0x1A100U), v0,  rep1, 1, 1, 8, 8);
        vaxpy(UbPtr<float>(0x0E000U), UbPtr<float>(0x18100U), -v0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
    } else {
        LoadBytes(ubY, gmB, cur * 8U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        float a0 = *gmA;
        float b0 = *(gmA + 1);
        Preload1StepVA(UbPtr<float>(0x28100U), UbPtr<float>(0x2A100U), ubY, ubO, UbPtr<float>(0x08000U), UbPtr<float>(0x0A000U));
        vector_dup(UbPtr<float>(0x0E100U), 1.0f, 1U, 1U, 1U, 8U, 0U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x28100U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
        vmuls(UbPtr<float>(0x08000U), UbPtr<float>(0x28100U), a0, rep1, 1, 1, 8, 8);
        vmuls(UbPtr<float>(0x0A000U), UbPtr<float>(0x28100U), b0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x2A100U), UbPtr<float>(0x2A100U), rep1, 1, 1, 1, 8, 8, 8);
        vaxpy(UbPtr<float>(0x08000U), UbPtr<float>(0x2A100U), b0,  rep1, 1, 1, 8, 8);
        vaxpy(UbPtr<float>(0x0A000U), UbPtr<float>(0x2A100U), -a0, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x0E100U), UbPtr<float>(0x0C000U), rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x08000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreBytes(gmO, ubO, cur * 8U);
}

template <uint32_t Mode>
__aicore__ inline void RunC64_1D_Mode(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= td.blockDim || td.totalElems == 0ULL) {
        return;
    }
    uint64_t myBlocks = td.baseUnitsPerCore + (coreIdx < td.remUnits ? 1ULL : 0ULL);
    uint64_t startBlock = static_cast<uint64_t>(coreIdx) * td.baseUnitsPerCore +
                          (coreIdx < td.remUnits ? static_cast<uint64_t>(coreIdx) : static_cast<uint64_t>(td.remUnits));
    uint64_t startElem = startBlock << 2U;
    if (myBlocks == 0ULL || startElem >= td.totalElems) {
        return;
    }
    uint64_t myElems = myBlocks << 2U;
    if (startElem + myElems > td.totalElems) {
        myElems = td.totalElems - startElem;
    }
    uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;

    set_vector_mask(0ULL, ~0ULL);
    const __gm__ float *gmA = reinterpret_cast<const __gm__ float *>(dividend);
    const __gm__ float *gmB = reinterpret_cast<const __gm__ float *>(divisor);
    __gm__ float *gmO = reinterpret_cast<__gm__ float *>(out);
    if ((td.flags & CDIV_FLAG_STREAM_A) != 0U) {
        gmA = L2CacheAlter<float, CacheRwMode::READ>(const_cast<__gm__ float *>(gmA), CacheMode::CACHE_MODE_DISABLE);
    }
    if ((td.flags & CDIV_FLAG_STREAM_B) != 0U) {
        gmB = L2CacheAlter<float, CacheRwMode::READ>(const_cast<__gm__ float *>(gmB), CacheMode::CACHE_MODE_DISABLE);
    }

    if constexpr (Mode == 0U) {
        RunC64_1D_Same(gmA, gmB, gmO, startElem, myElems, nTiles);
    } else if constexpr (Mode == 1U) {
        RunC64_1D_ScalarB(gmA, gmB, gmO, startElem, myElems, nTiles);
    } else {
        RunC64_1D_ScalarA(gmA, gmB, gmO, startElem, myElems, nTiles);
    }
}

}  // namespace ComplexDiv1D
