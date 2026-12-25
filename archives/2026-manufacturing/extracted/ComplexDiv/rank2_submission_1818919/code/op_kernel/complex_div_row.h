// Row Broadcast Kernels: Mode 3/23 (ROW_B: [N,M]/[1,M]), Mode 4/24 (ROW_A: [1,M]/[N,M])
// - 4-Stage 16KB 100% 3-MB Isolated Pipeline for Real RowB, RowA, RowMulti & RowLargeM!
// - Dual-Gear (4-Stage 16KB / 2-Stage 32KB) Zero-%512-Conflict 1D Contiguous Burst for Unaligned Row!
// - 100% MB1-Isolated ubMerge across all C64 Row kernels (Zero MB2 3-port contention with MTE3!)
#pragma once

#include "complex_div_common.h"

namespace ComplexDivRow {

using namespace AscendC;
using namespace ComplexDivCommon;

__aicore__ inline void RunF32_RowB_Aligned3Stage(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowsPerTile, uint32_t nTiles) {
    uint8_t  repPerRow  = static_cast<uint8_t>(outM >> 6);
    uint16_t blksPerRow = static_cast<uint16_t>(outM >> 3);

    __ubuf__ float *ubA[4] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U), UbPtr<float>(0x0C000U)};
    __ubuf__ float *ubInv  = UbPtr<float>(0x10100U);  // 16KB ALONE in MB1 (%512==256)
    __ubuf__ float *ubB    = UbPtr<float>(0x14200U);  // 16KB prologue in MB1
    __ubuf__ float *one    = UbPtr<float>(0x18300U);  // 256B prologue in MB1
    __ubuf__ float *ubC[4] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U), UbPtr<float>(0x28000U), UbPtr<float>(0x2C000U)};

    const __gm__ float *myA = gmA + static_cast<uint64_t>(rStart) * outM;
    __gm__ float *myO = gmO + static_cast<uint64_t>(rStart) * outM;

    copy_gm_to_ubuf(ubB, const_cast<__gm__ float *>(gmB), 0, 1U, blksPerRow, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    uint32_t preN = (nTiles < 4U) ? nTiles : 4U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        copy_gm_to_ubuf(ubA[p], const_cast<__gm__ float *>(myA + static_cast<uint64_t>(r0) * outM),
                        0, 1U, static_cast<uint16_t>(curR * blksPerRow), 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    vector_dup(one, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    pipe_barrier(PIPE_V);
    vdiv(ubInv, one, ubB, repPerRow, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
    if (repRows > 1U) {
        ReplicateUbRow(ubInv, outM * 4U, repRows);
    }

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 3U;
        event_t ev = static_cast<event_t>(s);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 4U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        vmul(ubC[s], ubA[s], ubInv, static_cast<uint8_t>(curR * repPerRow), 1, 1, 1, 8, 8, 8);
        if (t + 4U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(myO + static_cast<uint64_t>(r0) * outM, ubC[s],
                        0, 1U, static_cast<uint16_t>(curR * blksPerRow), 0U, 0U);
        if (t + 4U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint32_t nr0 = (t + 4U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            copy_gm_to_ubuf(ubA[s], const_cast<__gm__ float *>(myA + static_cast<uint64_t>(nr0) * outM),
                            0, 1U, static_cast<uint16_t>(nextR * blksPerRow), 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}

__aicore__ inline void RunF32_RowA_Aligned3Stage(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowsPerTile, uint32_t nTiles) {
    uint8_t  repPerRow  = static_cast<uint8_t>(outM >> 6);
    uint16_t blksPerRow = static_cast<uint16_t>(outM >> 3);

    __ubuf__ float *ubB[4] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U), UbPtr<float>(0x0C000U)};
    __ubuf__ float *ubA    = UbPtr<float>(0x10100U);  // 16KB ALONE in MB1 (%512==256)
    __ubuf__ float *ubC[4] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U), UbPtr<float>(0x28000U), UbPtr<float>(0x2C000U)};

    const __gm__ float *myB = gmB + static_cast<uint64_t>(rStart) * outM;
    __gm__ float *myO = gmO + static_cast<uint64_t>(rStart) * outM;

    copy_gm_to_ubuf(ubA, const_cast<__gm__ float *>(gmA), 0, 1U, blksPerRow, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    uint32_t preN = (nTiles < 4U) ? nTiles : 4U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        copy_gm_to_ubuf(ubB[p], const_cast<__gm__ float *>(myB + static_cast<uint64_t>(r0) * outM),
                        0, 1U, static_cast<uint16_t>(curR * blksPerRow), 0U, 0U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
    if (repRows > 1U) {
        ReplicateUbRow(ubA, outM * 4U, repRows);
    }

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 3U;
        event_t ev = static_cast<event_t>(s);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 4U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        vdiv(ubC[s], ubA, ubB[s], static_cast<uint8_t>(curR * repPerRow), 1, 1, 1, 8, 8, 8);
        if (t + 4U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        copy_ubuf_to_gm(myO + static_cast<uint64_t>(r0) * outM, ubC[s],
                        0, 1U, static_cast<uint16_t>(curR * blksPerRow), 0U, 0U);
        if (t + 4U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint32_t nr0 = (t + 4U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            copy_gm_to_ubuf(ubB[s], const_cast<__gm__ float *>(myB + static_cast<uint64_t>(nr0) * outM),
                            0, 1U, static_cast<uint16_t>(nextR * blksPerRow), 0U, 0U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}

// Dual-Gear (4-Stage 16KB / 2-Stage 32KB) 100% 3-MB Isolated Multi-Row Kernel!
template <typename RealT, bool IsRowB>
__aicore__ inline void RunReal_RowMulti(
    const __gm__ RealT *gmMat, const __gm__ RealT *gmRow, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;

    __ubuf__ RealT *ubBcast  = UbPtr<RealT>(0x10100U);  // Up to 30KB ALONE in MB1 (%512==256)
    __ubuf__ RealT *ubTmpRow = UbPtr<RealT>(0x18200U);  // Up to 16KB prologue in MB1
    __ubuf__ RealT *one8     = UbPtr<RealT>(0x1FA00U);  // 256B prologue in MB1
    bool use4Stage = (rowsPerTile * rowPitch * ELEM_B <= 16384U);

    LoadRows2D<ELEM_B>(ubTmpRow, gmRow, 1U, outM, rowPitch);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    if (use4Stage) {
        __ubuf__ RealT *ubIn4[4] = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x04000U), UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x0C000U)};
        uint32_t preN = (nTiles < 4U) ? nTiles : 4U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t r0 = p * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            LoadRows2D<ELEM_B>(ubIn4[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM, curR, outM, rowPitch);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }
    } else {
        __ubuf__ RealT *ubIn2[2] = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U)};
        uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t r0 = p * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            LoadRows2D<ELEM_B>(ubIn2[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM, curR, outM, rowPitch);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }
    }

    if constexpr (IsRowB) {
        vector_dup(one8, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    pipe_barrier(PIPE_V);

    if constexpr (IsRowB) {
        uint8_t rowRep = static_cast<uint8_t>((rowPitch + VEC_ELEMS - 1U) >> VEC_SHIFT);
        vdiv(ubBcast, one8, ubTmpRow, rowRep, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
    } else {
        copy_ubuf_to_ubuf(ubBcast, ubTmpRow, 0, 1U, static_cast<uint16_t>((rowPitch * ELEM_B) >> 5), 0U, 0U);
        pipe_barrier(PIPE_V);
    }
    uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
    if (repRows > 1U) {
        ReplicateUbRow(ubBcast, rowPitch * ELEM_B, repRows);
    }

    if (use4Stage) {
        __ubuf__ RealT *ubIn[4]  = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x04000U), UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x0C000U)};
        __ubuf__ RealT *ubOut[4] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x24000U), UbPtr<RealT>(0x28000U), UbPtr<RealT>(0x2C000U)};
        for (uint32_t t = 0U; t < nTiles; ++t) {
            uint32_t s = t & 3U;
            event_t ev = static_cast<event_t>(s);
            uint32_t r0 = t * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            uint8_t rep = static_cast<uint8_t>((curR * rowPitch + VEC_ELEMS - 1U) >> VEC_SHIFT);

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (t >= 4U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            if constexpr (IsRowB) {
                vmul(ubOut[s], ubIn[s], ubBcast, rep, 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(ubOut[s], ubBcast, ubIn[s], rep, 1, 1, 1, 8, 8, 8);
            }
            if (t + 4U < nTiles) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreRows2D<ELEM_B>(gmO + static_cast<uint64_t>(rStart + r0) * outM, ubOut[s], curR, outM, rowPitch);
            if (t + 4U < nTiles) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
                wait_flag(PIPE_V, PIPE_MTE2, ev);
                uint32_t nr0 = (t + 4U) * rowsPerTile;
                uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
                LoadRows2D<ELEM_B>(ubIn[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM, nextR, outM, rowPitch);
                set_flag(PIPE_MTE2, PIPE_V, ev);
            }
        }
    } else {
        __ubuf__ RealT *ubIn[2]  = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U)};
        __ubuf__ RealT *ubOut[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};
        for (uint32_t t = 0U; t < nTiles; ++t) {
            uint32_t s = t & 1U;
            event_t ev = static_cast<event_t>(s);
            uint32_t r0 = t * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            uint8_t rep = static_cast<uint8_t>((curR * rowPitch + VEC_ELEMS - 1U) >> VEC_SHIFT);

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (t >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            if constexpr (IsRowB) {
                vmul(ubOut[s], ubIn[s], ubBcast, rep, 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(ubOut[s], ubBcast, ubIn[s], rep, 1, 1, 1, 8, 8, 8);
            }
            if (t + 2U < nTiles) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreRows2D<ELEM_B>(gmO + static_cast<uint64_t>(rStart + r0) * outM, ubOut[s], curR, outM, rowPitch);
            if (t + 2U < nTiles) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
                wait_flag(PIPE_V, PIPE_MTE2, ev);
                uint32_t nr0 = (t + 2U) * rowsPerTile;
                uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
                LoadRows2D<ELEM_B>(ubIn[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM, nextR, outM, rowPitch);
                set_flag(PIPE_MTE2, PIPE_V, ev);
            }
        }
    }
}

// 4-Stage 16KB 100% 3-MB Isolated Large-M Column-Streaming Kernel
template <typename RealT, bool IsRowB>
__aicore__ inline void RunReal_RowLargeM(
    const __gm__ RealT *gmMat, const __gm__ RealT *gmRow, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t cStart, uint32_t cEnd) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t TILE_ELEMS = 16384U / ELEM_B;

    __ubuf__ RealT *ubIn[4]  = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x04000U), UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x0C000U)};
    __ubuf__ RealT *ubB0     = UbPtr<RealT>(0x10100U);  // 16KB, MB1 (%512==256)
    __ubuf__ RealT *ubB1     = UbPtr<RealT>(0x14200U);  // 16KB, MB1 (%512==0? Wait: 0x14100 is %512==256!)
    __ubuf__ RealT *one8     = UbPtr<RealT>(0x18300U);
    __ubuf__ RealT *ubOut[4] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x24000U), UbPtr<RealT>(0x28000U), UbPtr<RealT>(0x2C000U)};
    ubB1 = UbPtr<RealT>(0x14100U);

    if constexpr (IsRowB) {
        vector_dup(one8, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);
    }

    for (uint32_t col = cStart; col < cEnd; col += TILE_ELEMS) {
        uint32_t cur = (col + TILE_ELEMS <= cEnd) ? TILE_ELEMS : (cEnd - col);
        uint32_t bytes = cur * ELEM_B;
        uint8_t rep = static_cast<uint8_t>((cur + VEC_ELEMS - 1U) >> VEC_SHIFT);

        LoadBytes(ubB0, gmRow + col, bytes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        if constexpr (IsRowB) {
            vdiv(ubB1, one8, ubB0, rep, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
        }

        uint32_t preN = (rCnt < 4U) ? rCnt : 4U;
        for (uint32_t p = 0U; p < preN; ++p) {
            LoadBytes(ubIn[p], gmMat + static_cast<uint64_t>(rStart + p) * outM + col, bytes);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }
        for (uint32_t ri = 0U; ri < rCnt; ++ri) {
            uint32_t s = ri & 3U;
            event_t ev = static_cast<event_t>(s);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (ri >= 4U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            if constexpr (IsRowB) {
                vmul(ubOut[s], ubIn[s], ubB1, rep, 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(ubOut[s], ubB0, ubIn[s], rep, 1, 1, 1, 8, 8, 8);
            }
            if (ri + 4U < rCnt) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreBytes(gmO + static_cast<uint64_t>(rStart + ri) * outM + col, ubOut[s], bytes);
            if (ri + 4U < rCnt) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
                wait_flag(PIPE_V, PIPE_MTE2, ev);
                LoadBytes(ubIn[s], gmMat + static_cast<uint64_t>(rStart + ri + 4U) * outM + col, bytes);
                set_flag(PIPE_MTE2, PIPE_V, ev);
            }
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    }
}

// Dual-Gear (4-Stage 16KB / 2-Stage 32KB) Zero-%512-Conflict 1D Burst Engine for Unaligned Real Row Broadcast!
template <typename RealT, bool IsRowB>
__aicore__ inline void RunReal_RowUnaligned1D(
    const __gm__ RealT *gmMat, const __gm__ RealT *gmRow, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowsPerTile, uint32_t nTiles,
    uint32_t rowGroup, uint32_t kGroups) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;

    __ubuf__ RealT *ubRowExp = UbPtr<RealT>(0x10100U);  // 32KB in MB1, %512==256 (ZERO %512 conflict with ubIn!)
    __ubuf__ RealT *ubRawRow = UbPtr<RealT>(0x18200U);  // 15KB prologue in MB1
    __ubuf__ RealT *ubRawInv = UbPtr<RealT>(0x1BE00U);  // 15KB prologue in MB1
    __ubuf__ RealT *one8     = UbPtr<RealT>(0x1FA00U);  // 256B prologue in MB1
    __ubuf__ uint32_t *ubIdx = UbPtr<uint32_t>(0x20000U);  // 64KB prologue scratch in MB2 before ubOut!

    uint32_t rowBytes = outM * ELEM_B;
    uint32_t grpElems = rowGroup * outM;
    bool use4Stage = (rowsPerTile * rowBytes <= 16384U);

    LoadBytes(ubRawRow, gmRow, rowBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    if (use4Stage) {
        __ubuf__ RealT *ubIn4[4] = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x04000U), UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x0C000U)};
        uint32_t preN = (nTiles < 4U) ? nTiles : 4U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t r0 = p * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            LoadBytes(ubIn4[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM, curR * rowBytes);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }
    } else {
        __ubuf__ RealT *ubIn2[2] = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U)};
        uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t r0 = p * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            LoadBytes(ubIn2[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM, curR * rowBytes);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }
    }

    if constexpr (IsRowB) {
        vector_dup(one8, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
    }
    uint8_t repGrp = static_cast<uint8_t>((grpElems + VEC_ELEMS - 1U) >> VEC_SHIFT);
    uint32_t padGrp = static_cast<uint32_t>(repGrp) << VEC_SHIFT;
    uint32_t padGrpI32 = (padGrp + 63U) & ~63U;
    BuildModRampIdx(reinterpret_cast<__ubuf__ int32_t *>(ubIdx), rowGroup, outM, static_cast<int32_t>(ELEM_B), padGrpI32);
    SetFullMask<RealT>();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    pipe_barrier(PIPE_V);

    __ubuf__ RealT *srcRow = ubRawRow;
    if constexpr (IsRowB) {
        uint8_t repM = static_cast<uint8_t>((outM + VEC_ELEMS - 1U) >> VEC_SHIFT);
        vdiv(ubRawInv, one8, ubRawRow, repM, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        srcRow = ubRawInv;
    }
    GatherElems<RealT>(ubRowExp, srcRow, ubIdx, repGrp);
    pipe_barrier(PIPE_V);
    if (kGroups > 1U) {
        ReplicateUbRow(ubRowExp, grpElems * ELEM_B, kGroups);
    }

    if (use4Stage) {
        __ubuf__ RealT *ubIn[4]  = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x04000U), UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x0C000U)};
        __ubuf__ RealT *ubOut[4] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x24000U), UbPtr<RealT>(0x28000U), UbPtr<RealT>(0x2C000U)};
        for (uint32_t t = 0U; t < nTiles; ++t) {
            uint32_t s = t & 3U;
            event_t ev = static_cast<event_t>(s);
            uint32_t r0 = t * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            uint8_t rep = static_cast<uint8_t>((curR * outM + VEC_ELEMS - 1U) >> VEC_SHIFT);

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (t >= 4U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            if constexpr (IsRowB) {
                vmul(ubOut[s], ubIn[s], ubRowExp, rep, 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(ubOut[s], ubRowExp, ubIn[s], rep, 1, 1, 1, 8, 8, 8);
            }
            if (t + 4U < nTiles) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreBytes(gmO + static_cast<uint64_t>(rStart + r0) * outM, ubOut[s], curR * rowBytes);
            if (t + 4U < nTiles) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
                wait_flag(PIPE_V, PIPE_MTE2, ev);
                uint32_t nr0 = (t + 4U) * rowsPerTile;
                uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
                LoadBytes(ubIn[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM, nextR * rowBytes);
                set_flag(PIPE_MTE2, PIPE_V, ev);
            }
        }
    } else {
        __ubuf__ RealT *ubIn[2]  = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U)};
        __ubuf__ RealT *ubOut[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};
        for (uint32_t t = 0U; t < nTiles; ++t) {
            uint32_t s = t & 1U;
            event_t ev = static_cast<event_t>(s);
            uint32_t r0 = t * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            uint8_t rep = static_cast<uint8_t>((curR * outM + VEC_ELEMS - 1U) >> VEC_SHIFT);

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (t >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            if constexpr (IsRowB) {
                vmul(ubOut[s], ubIn[s], ubRowExp, rep, 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(ubOut[s], ubRowExp, ubIn[s], rep, 1, 1, 1, 8, 8, 8);
            }
            if (t + 2U < nTiles) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreBytes(gmO + static_cast<uint64_t>(rStart + r0) * outM, ubOut[s], curR * rowBytes);
            if (t + 2U < nTiles) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
                wait_flag(PIPE_V, PIPE_MTE2, ev);
                uint32_t nr0 = (t + 2U) * rowsPerTile;
                uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
                LoadBytes(ubIn[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM, nextR * rowBytes);
                set_flag(PIPE_MTE2, PIPE_V, ev);
            }
        }
    }
}

template <typename RealT, uint32_t K>
__aicore__ inline void RunRealRow_Key(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= td.blockDim || td.totalElems == 0ULL) {
        return;
    }
    uint64_t myUnits = td.baseUnitsPerCore + (coreIdx < td.remUnits ? 1ULL : 0ULL);
    uint64_t myStart = static_cast<uint64_t>(coreIdx) * td.baseUnitsPerCore +
                       (coreIdx < td.remUnits ? static_cast<uint64_t>(coreIdx) : static_cast<uint64_t>(td.remUnits));
    if (myUnits == 0ULL) {
        return;
    }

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

    if constexpr (K == 21U || K == 22U) {
        constexpr uint32_t ALIGN_SHIFT = (sizeof(RealT) == 2U) ? 4U : 3U;
        uint32_t cStart = static_cast<uint32_t>(myStart << ALIGN_SHIFT);
        if (cStart >= td.outM) {
            return;
        }
        uint32_t cSpan = static_cast<uint32_t>(myUnits << ALIGN_SHIFT);
        uint32_t cEnd = (cStart + cSpan <= td.outM) ? (cStart + cSpan) : td.outM;
        if constexpr (K == 21U) {
            RunReal_RowLargeM<RealT, true>(gmA, gmB, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else {
            RunReal_RowLargeM<RealT, false>(gmB, gmA, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        }
    } else if constexpr (K == 17U || K == 18U) {
        uint32_t rowGroup = td.colChunkShift;
        uint32_t rStart = static_cast<uint32_t>(myStart) * rowGroup;
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits) * rowGroup;
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 17U) {
            RunReal_RowUnaligned1D<RealT, true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        } else {
            RunReal_RowUnaligned1D<RealT, false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        }
    } else {
        uint32_t rStart = static_cast<uint32_t>(myStart);
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits);
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 13U) {
            RunReal_RowMulti<RealT, true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 14U) {
            RunReal_RowMulti<RealT, false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 15U) {
            if constexpr (sizeof(RealT) == 4U) {
                RunF32_RowB_Aligned3Stage(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles);
            }
        } else if constexpr (K == 16U) {
            if constexpr (sizeof(RealT) == 4U) {
                RunF32_RowA_Aligned3Stage(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles);
            }
        } else if constexpr (K == 19U) {
            RunReal_RowLargeM<RealT, true>(gmA, gmB, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 20U) {
            RunReal_RowLargeM<RealT, false>(gmB, gmA, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        }
    }
}

// ============================================================================
// Complex64 Row Broadcast Kernels (100% MB1 ubMerge -> Zero MB2 MTE3 Contention!)
// ============================================================================
__aicore__ inline void RunC64_RowB_Multi24K(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    __ubuf__ float *ubX[2] = {UbPtr<float>(0x00000U), UbPtr<float>(0x06000U)};
    __ubuf__ float *re     = UbPtr<float>(0x0C000U);
    __ubuf__ float *im     = UbPtr<float>(0x0F000U);
    __ubuf__ float *tmp    = UbPtr<float>(0x12000U);
    __ubuf__ float *a      = UbPtr<float>(0x15000U);
    __ubuf__ float *b      = UbPtr<float>(0x18000U);
    __ubuf__ float *u      = UbPtr<float>(0x1B100U);
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x26000U)};
    __ubuf__ float *v      = UbPtr<float>(0x2C100U);
    __ubuf__ float *one8   = UbPtr<float>(0x2F200U);

    // Use ubO[0] (24KB) as prologue row scratch before tile loop writes ubO!
    __ubuf__ float *ubRow  = UbPtr<float>(0x20000U);

    LoadRows2D<8U>(ubRow, gmB, 1U, outM, rowPitch);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadRows2D<8U>(ubX[p], gmA + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR, outM, rowPitch);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);

    if ((rowPitch & 63U) == 0U) {
        uint8_t rowRep = static_cast<uint8_t>(rowPitch >> 6);
        SplitComplex1Step(u, v, ubRow, rowRep);
        pipe_barrier(PIPE_V);
        vmul(tmp, u, u, rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(tmp, v, v, rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(a, one8, tmp, rowRep, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(u, u, a, rowRep, 1, 1, 1, 8, 8, 8);
        vmul(v, v, a, rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(u, rowPitch * 4U, repRows);
            ReplicateUbRow(v, rowPitch * 4U, repRows);
        }
    } else {
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(ubRow, rowPitch * 8U, repRows);
        }
        uint8_t fullRep = static_cast<uint8_t>((repRows * rowPitch + 63U) >> 6);
        SplitComplex1Step(u, v, ubRow, fullRep);
        pipe_barrier(PIPE_V);
        vmul(tmp, u, u, fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(tmp, v, v, fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(a, one8, tmp, fullRep, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(u, u, a, fullRep, 1, 1, 1, 8, 8, 8);
        vmul(v, v, a, fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 1U;
        event_t ev = static_cast<event_t>(s);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint8_t rep1 = static_cast<uint8_t>((curR * rowPitch + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        SplitComplex1Step(a, b, ubX[s], rep1);
        pipe_barrier(PIPE_V);
        vmul(re,  a, u, rep1, 1, 1, 1, 8, 8, 8);
        vmul(im,  b, u, rep1, 1, 1, 1, 8, 8, 8);
        vmul(tmp, a, v, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(re, b,  v,   rep1, 1, 1, 1, 8, 8, 8);
        vsub(im, im, tmp, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        MergeComplex1Step(ubO[s], re, im, rep1);

        if (t + 2U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, ubO[s], curR, outM, rowPitch);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint32_t nr0 = (t + 2U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            LoadRows2D<8U>(ubX[s], gmA + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR, outM, rowPitch);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}


__aicore__ inline void RunC64_RowA_Multi24K(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    __ubuf__ float *ubY[2] = {UbPtr<float>(0x00000U), UbPtr<float>(0x06000U)};
    __ubuf__ float *re     = UbPtr<float>(0x0C000U);
    __ubuf__ float *im     = UbPtr<float>(0x0F000U);
    __ubuf__ float *tmp    = UbPtr<float>(0x12000U);
    __ubuf__ float *c      = UbPtr<float>(0x15000U);
    __ubuf__ float *d      = UbPtr<float>(0x18000U);
    __ubuf__ float *aRow   = UbPtr<float>(0x1B100U);
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x26000U)};
    __ubuf__ float *bRow   = UbPtr<float>(0x2C100U);
    __ubuf__ float *one8   = UbPtr<float>(0x2F200U);

    __ubuf__ float *ubRow  = UbPtr<float>(0x20000U);

    LoadRows2D<8U>(ubRow, gmA, 1U, outM, rowPitch);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadRows2D<8U>(ubY[p], gmB + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR, outM, rowPitch);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    pipe_barrier(PIPE_V);

    if ((rowPitch & 63U) == 0U) {
        uint8_t rowRep = static_cast<uint8_t>(rowPitch >> 6);
        SplitComplex1Step(aRow, bRow, ubRow, rowRep);
        pipe_barrier(PIPE_V);
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(aRow, rowPitch * 4U, repRows);
            ReplicateUbRow(bRow, rowPitch * 4U, repRows);
        }
    } else {
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(ubRow, rowPitch * 8U, repRows);
        }
        uint8_t fullRep = static_cast<uint8_t>((repRows * rowPitch + 63U) >> 6);
        SplitComplex1Step(aRow, bRow, ubRow, fullRep);
        pipe_barrier(PIPE_V);
    }

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 1U;
        event_t ev = static_cast<event_t>(s);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint8_t rep1 = static_cast<uint8_t>((curR * rowPitch + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        SplitComplex1Step(c, d, ubY[s], rep1);
        pipe_barrier(PIPE_V);
        vmul(tmp, c,    c,   rep1, 1, 1, 1, 8, 8, 8);
        vmul(re,  aRow, c,   rep1, 1, 1, 1, 8, 8, 8);
        vmul(im,  bRow, c,   rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(tmp, d,    d,   rep1, 1, 1, 1, 8, 8, 8);
        vmla(re,  bRow, d,   rep1, 1, 1, 1, 8, 8, 8);
        vmul(c,   aRow, d,   rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(im,  im,   c,   rep1, 1, 1, 1, 8, 8, 8);
        vdiv(d,   one8, tmp, rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(re,  re,   d,   rep1, 1, 1, 1, 8, 8, 8);
        vmul(im,  im,   d,   rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        MergeComplex1Step(ubO[s], re, im, rep1);

        if (t + 2U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, ubO[s], curR, outM, rowPitch);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint32_t nr0 = (t + 2U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            LoadRows2D<8U>(ubY[s], gmB + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR, outM, rowPitch);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}


__aicore__ inline void RunC64_RowB_Multi(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    if (rowPitch > 2048U) {
        RunC64_RowB_Multi24K(gmA, gmB, gmO, rStart, rCnt, outM, rowPitch, rowsPerTile, nTiles);
        return;
    }
    __ubuf__ float *ubX[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    LoadRows2D<8U>(UbPtr<float>(0x18000U), gmB, 1U, outM, rowPitch);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadRows2D<8U>(ubX[p], gmA + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR, outM, rowPitch);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    vector_dup(UbPtr<float>(0x1C200U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);

    if ((rowPitch & 63U) == 0U) {
        uint8_t rowRep = static_cast<uint8_t>(rowPitch >> 6);
        SplitComplex1Step(UbPtr<float>(0x14100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x18000U), rowRep);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x16100U), UbPtr<float>(0x14100U), UbPtr<float>(0x14100U), rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x16100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x2C100U), rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(UbPtr<float>(0x10000U), UbPtr<float>(0x1C200U), UbPtr<float>(0x16100U), rowRep, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x14100U), UbPtr<float>(0x10000U), rowRep, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x2C100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x10000U), rowRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(UbPtr<float>(0x14100U), rowPitch * 4U, repRows);
            ReplicateUbRow(UbPtr<float>(0x2C100U), rowPitch * 4U, repRows);
        }
    } else {
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(UbPtr<float>(0x18000U), rowPitch * 8U, repRows);
        }
        uint8_t fullRep = static_cast<uint8_t>((repRows * rowPitch + 63U) >> 6);
        SplitComplex1Step(UbPtr<float>(0x14100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x18000U), fullRep);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x16100U), UbPtr<float>(0x14100U), UbPtr<float>(0x14100U), fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x16100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x2C100U), fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(UbPtr<float>(0x10000U), UbPtr<float>(0x1C200U), UbPtr<float>(0x16100U), fullRep, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x14100U), UbPtr<float>(0x10000U), fullRep, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x2C100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x10000U), fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    // ubMerge = 0x10000 (MB1, reuses dead {a=0x10000, b=0x12000} -> ZERO MB2 contention!)
    Preload1StepVA(UbPtr<float>(0x10000U), UbPtr<float>(0x12000U), UbPtr<float>(0x18000U), UbPtr<float>(0x10000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));

    uint32_t sx = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t evX = static_cast<event_t>(sx);
        uint32_t so = t & 1U;
        event_t evO = static_cast<event_t>(so);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint16_t curBlks = static_cast<uint16_t>((curR * rowPitch) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((curR * rowPitch + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, evX);
        copy_ubuf_to_ubuf(UbPtr<float>(0x18000U), ubX[sx], 0, 1U, curBlks, 0U, 0U);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evX);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x10000U), UbPtr<float>(0x14100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x12000U), UbPtr<float>(0x14100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x16100U), UbPtr<float>(0x10000U), UbPtr<float>(0x2C100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x12000U), UbPtr<float>(0x2C100U), rep1, 1, 1, 1, 8, 8, 8);
        vsub(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[so], UbPtr<float>(0x10000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, ubO[so], curR, outM, rowPitch);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evX);
            uint32_t nr0 = (t + 3U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            LoadRows2D<8U>(ubX[sx], gmA + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR, outM, rowPitch);
            set_flag(PIPE_MTE2, PIPE_V, evX);
        }
        if (++sx == 3U) {
            sx = 0U;
        }
    }
}

__aicore__ inline void RunC64_RowA_Multi(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    if (rowPitch > 2048U) {
        RunC64_RowA_Multi24K(gmA, gmB, gmO, rStart, rCnt, outM, rowPitch, rowsPerTile, nTiles);
        return;
    }
    __ubuf__ float *ubY[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    LoadRows2D<8U>(UbPtr<float>(0x18200U), gmA, 1U, outM, rowPitch);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadRows2D<8U>(ubY[p], gmB + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR, outM, rowPitch);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    vector_dup(UbPtr<float>(0x1C300U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);

    if ((rowPitch & 63U) == 0U) {
        uint8_t rowRep = static_cast<uint8_t>(rowPitch >> 6);
        SplitComplex1Step(UbPtr<float>(0x28000U), UbPtr<float>(0x2A000U), UbPtr<float>(0x18200U), rowRep);
        pipe_barrier(PIPE_V);
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(UbPtr<float>(0x28000U), rowPitch * 4U, repRows);
            ReplicateUbRow(UbPtr<float>(0x2A000U), rowPitch * 4U, repRows);
        }
    } else {
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(UbPtr<float>(0x18200U), rowPitch * 8U, repRows);
        }
        uint8_t fullRep = static_cast<uint8_t>((repRows * rowPitch + 63U) >> 6);
        SplitComplex1Step(UbPtr<float>(0x28000U), UbPtr<float>(0x2A000U), UbPtr<float>(0x18200U), fullRep);
        pipe_barrier(PIPE_V);
    }

    // ubMerge = 0x10000 (MB1, reuses dead {c=0x10100, d=0x12100} -> ZERO MB2 contention!)
    Preload1StepVA(UbPtr<float>(0x10100U), UbPtr<float>(0x12100U), UbPtr<float>(0x18200U), UbPtr<float>(0x10000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));

    uint32_t sy = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t evY = static_cast<event_t>(sy);
        uint32_t so = t & 1U;
        event_t evO = static_cast<event_t>(so);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint16_t curBlks = static_cast<uint16_t>((curR * rowPitch) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((curR * rowPitch + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, evY);
        copy_ubuf_to_ubuf(UbPtr<float>(0x18200U), ubY[sy], 0, 1U, curBlks, 0U, 0U);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evY);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x10100U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x28000U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x2A000U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x14100U), UbPtr<float>(0x12100U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
        vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x2A000U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x10100U), UbPtr<float>(0x28000U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        vdiv(UbPtr<float>(0x16100U), UbPtr<float>(0x1C300U), UbPtr<float>(0x14100U), rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[so], UbPtr<float>(0x10000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, ubO[so], curR, outM, rowPitch);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evY);
            uint32_t nr0 = (t + 3U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            LoadRows2D<8U>(ubY[sy], gmB + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR, outM, rowPitch);
            set_flag(PIPE_MTE2, PIPE_V, evY);
        }
        if (++sy == 3U) {
            sy = 0U;
        }
    }
}

__aicore__ inline void InitRowB_Half(__ubuf__ float *ubX, uint32_t h, uint8_t rh) {
    __ubuf__ float *uh  = UbPtr<float>(0x28000U) + h * 2048U;  // MB2 (%512==0, read-only in loop!)
    __ubuf__ float *vh  = UbPtr<float>(0x2C000U) + h * 2048U;  // MB2 (%512==0, read-only in loop!)
    __ubuf__ float *tmp = UbPtr<float>(0x10100U);              // MB1 (%512==256)
    __ubuf__ float *den = UbPtr<float>(0x14100U);              // MB1 (%512==256)
    SplitComplex1Step(uh, vh, ubX, rh);
    pipe_barrier(PIPE_V);
    vmul(tmp, uh, uh, rh, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(tmp, vh, vh, rh, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(den, UbPtr<float>(0x1C300U), tmp, rh, 1, 0, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(uh, uh, den, rh, 1, 1, 1, 8, 8, 8);
    vmul(vh, vh, den, rh, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunC64_RowB_2Half4K(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM) {
    __ubuf__ float *ubX[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    uint32_t remM = outM - 2048U;
    uint8_t repH1 = static_cast<uint8_t>((remM + 63U) >> 6);
    uint16_t blksH1 = static_cast<uint16_t>((remM + 3U) >> 2U);

    LoadBytes(ubX[0], gmB, 2048U * 8U);
    LoadBytes(ubX[1], gmB + 4096ULL, remM * 8U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vector_dup(UbPtr<float>(0x1C300U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);
    InitRowB_Half(ubX[0], 0U, 32U);
    InitRowB_Half(ubX[1], 1U, repH1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

    uint32_t totalTiles = rCnt << 1U;
    uint32_t preN = (totalTiles < 3U) ? totalTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t ph = p & 1U;
        LoadBytes(ubX[p], gmA + (static_cast<uint64_t>(rStart + (p >> 1U)) * outM + (ph ? 2048U : 0U)) * 2ULL,
                  (ph ? remM : 2048U) * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    // Exact symmetric layout to H18: a=0x10100, b=0x12100, ubSplit=0x18200, ubMerge=0x10000 (MB1 -> ZERO MB2 conflict!)
    Preload1StepVA(UbPtr<float>(0x10100U), UbPtr<float>(0x12100U), UbPtr<float>(0x18200U), UbPtr<float>(0x10000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));

    uint32_t sx = 0U;
    for (uint32_t t = 0U; t < totalTiles; ++t) {
        event_t evX = static_cast<event_t>(sx);
        uint32_t h = t & 1U;
        event_t evO = static_cast<event_t>(h);
        uint32_t col = h ? 2048U : 0U;
        uint32_t cur = h ? remM : 2048U;
        uint16_t curBlks = h ? blksH1 : 512U;
        uint8_t rep1 = h ? repH1 : 32U;
        __ubuf__ float *uh = UbPtr<float>(0x28000U) + (h << 11U);
        __ubuf__ float *vh = UbPtr<float>(0x2C000U) + (h << 11U);

        wait_flag(PIPE_MTE2, PIPE_V, evX);
        copy_ubuf_to_ubuf(UbPtr<float>(0x18200U), ubX[sx], 0, 1U, curBlks, 0U, 0U);
        if (t + 3U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evX);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x10100U), uh, rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x12100U), uh, rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x10100U), vh, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x12100U), vh, rep1, 1, 1, 1, 8, 8, 8);
        vsub(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x14100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[h], UbPtr<float>(0x10000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreBytes(gmO + (static_cast<uint64_t>(rStart + (t >> 1U)) * outM + col) * 2ULL, ubO[h], cur * 8U);
        if (t + 2U < totalTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < totalTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evX);
            uint32_t nt = t + 3U;
            uint32_t nh = nt & 1U;
            LoadBytes(ubX[sx], gmA + (static_cast<uint64_t>(rStart + (nt >> 1U)) * outM + (nh ? 2048U : 0U)) * 2ULL,
                      (nh ? remM : 2048U) * 8U);
            set_flag(PIPE_MTE2, PIPE_V, evX);
        }
        if (++sx == 3U) {
            sx = 0U;
        }
    }
}

__aicore__ inline void RunC64_RowA_2Half4K(
    const __gm__ float *gmA, const __gm__ float *gmB, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM) {
    __ubuf__ float *ubY[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    uint32_t remM = outM - 2048U;
    uint8_t repH1 = static_cast<uint8_t>((remM + 63U) >> 6);
    uint16_t blksH1 = static_cast<uint16_t>((remM + 3U) >> 2U);

    LoadBytes(ubY[0], gmA, 2048U * 8U);
    LoadBytes(ubY[1], gmA + 4096ULL, remM * 8U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    vector_dup(UbPtr<float>(0x1C300U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);
    SplitComplex1Step(UbPtr<float>(0x28000U), UbPtr<float>(0x2C000U), ubY[0], 32U);
    SplitComplex1Step(UbPtr<float>(0x28000U) + 2048U, UbPtr<float>(0x2C000U) + 2048U, ubY[1], repH1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);

    uint32_t totalTiles = rCnt << 1U;
    uint32_t preN = (totalTiles < 3U) ? totalTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t ph = p & 1U;
        LoadBytes(ubY[p], gmB + (static_cast<uint64_t>(rStart + (p >> 1U)) * outM + (ph ? 2048U : 0U)) * 2ULL,
                  (ph ? remM : 2048U) * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    Preload1StepVA(UbPtr<float>(0x10100U), UbPtr<float>(0x12100U), UbPtr<float>(0x18200U), UbPtr<float>(0x10000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));

    uint32_t sy = 0U;
    for (uint32_t t = 0U; t < totalTiles; ++t) {
        event_t evY = static_cast<event_t>(sy);
        uint32_t h = t & 1U;
        event_t evO = static_cast<event_t>(h);
        uint32_t col = h ? 2048U : 0U;
        uint32_t cur = h ? remM : 2048U;
        uint16_t curBlks = h ? blksH1 : 512U;
        uint8_t rep1 = h ? repH1 : 32U;
        __ubuf__ float *ah = UbPtr<float>(0x28000U) + (h << 11U);
        __ubuf__ float *bh = UbPtr<float>(0x2C000U) + (h << 11U);

        wait_flag(PIPE_MTE2, PIPE_V, evY);
        copy_ubuf_to_ubuf(UbPtr<float>(0x18200U), ubY[sy], 0, 1U, curBlks, 0U, 0U);
        if (t + 3U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evY);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x10100U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0C000U), ah, UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0E000U), bh, UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x14100U), UbPtr<float>(0x12100U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
        vmla(UbPtr<float>(0x0C000U), bh, UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x10100U), ah, UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
        vdiv(UbPtr<float>(0x16100U), UbPtr<float>(0x1C300U), UbPtr<float>(0x14100U), rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[h], UbPtr<float>(0x10000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreBytes(gmO + (static_cast<uint64_t>(rStart + (t >> 1U)) * outM + col) * 2ULL, ubO[h], cur * 8U);
        if (t + 2U < totalTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < totalTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evY);
            uint32_t nt = t + 3U;
            uint32_t nh = nt & 1U;
            LoadBytes(ubY[sy], gmB + (static_cast<uint64_t>(rStart + (nt >> 1U)) * outM + (nh ? 2048U : 0U)) * 2ULL,
                      (nh ? remM : 2048U) * 8U);
            set_flag(PIPE_MTE2, PIPE_V, evY);
        }
        if (++sy == 3U) {
            sy = 0U;
        }
    }
}

template <bool IsRowB>
__aicore__ inline void RunC64_RowLargeM(
    const __gm__ float *gmMat, const __gm__ float *gmRow, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t cStart, uint32_t cEnd) {
    constexpr uint32_t TILE_C = 2048U;
    __ubuf__ float *ubIn[2] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U)};
    __ubuf__ float *ubO[2]  = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    vector_dup(UbPtr<float>(0x0E100U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    for (uint32_t col = cStart; col < cEnd; col += TILE_C) {
        uint32_t cur = (col + TILE_C <= cEnd) ? TILE_C : (cEnd - col);
        uint32_t bytes = cur * 8U;
        uint16_t curBlks = static_cast<uint16_t>((cur + 3U) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((cur + 63U) >> 6);

        LoadBytes(UbPtr<float>(0x10000U), gmRow + col * 2ULL, bytes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        SplitComplex1Step(UbPtr<float>(0x18100U), UbPtr<float>(0x1A100U), UbPtr<float>(0x10000U), rep1);
        pipe_barrier(PIPE_V);
        if constexpr (IsRowB) {
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x18100U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x1A100U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x0E100U), UbPtr<float>(0x0C000U), rep1, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x18100U), UbPtr<float>(0x18100U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x1A100U), UbPtr<float>(0x1A100U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        // ubMerge = 0x14000 (MB1, reuses dead {a=0x14000, b=0x16000} -> ZERO MB2 contention!)
        Preload1StepVA(UbPtr<float>(0x14000U), UbPtr<float>(0x16000U), UbPtr<float>(0x10000U), UbPtr<float>(0x14000U), UbPtr<float>(0x08000U), UbPtr<float>(0x0A000U));

        uint32_t preN = (rCnt < 2U) ? rCnt : 2U;
        for (uint32_t p = 0U; p < preN; ++p) {
            LoadBytes(ubIn[p], gmMat + (static_cast<uint64_t>(rStart + p) * outM + col) * 2ULL, bytes);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }

        for (uint32_t ri = 0U; ri < rCnt; ++ri) {
            uint32_t s = ri & 1U;
            event_t ev = static_cast<event_t>(s);
            wait_flag(PIPE_MTE2, PIPE_V, ev);
            copy_ubuf_to_ubuf(UbPtr<float>(0x10000U), ubIn[s], 0, 1U, curBlks, 0U, 0U);
            if (ri + 2U < rCnt) {
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            pipe_barrier(PIPE_V);
            scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
            pipe_barrier(PIPE_V);

            if constexpr (IsRowB) {
                vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x14000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x16000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x28100U), UbPtr<float>(0x14000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x16000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
                vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x14000U), UbPtr<float>(0x14000U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x18100U), UbPtr<float>(0x14000U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x1A100U), UbPtr<float>(0x14000U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x16000U), UbPtr<float>(0x16000U), rep1, 1, 1, 1, 8, 8, 8);
                vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x1A100U), UbPtr<float>(0x16000U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x28100U), UbPtr<float>(0x18100U), UbPtr<float>(0x16000U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x28100U), rep1, 1, 1, 1, 8, 8, 8);
                vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x0E100U), UbPtr<float>(0x0C000U), rep1, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x08000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
            pipe_barrier(PIPE_V);
            if (ri >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            copy_ubuf_to_ubuf(ubO[s], UbPtr<float>(0x14000U), 0, 1U, curBlks, 0U, 0U);

            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreBytes(gmO + (static_cast<uint64_t>(rStart + ri) * outM + col) * 2ULL, ubO[s], bytes);
            if (ri + 2U < rCnt) {
                set_flag(PIPE_MTE3, PIPE_V, ev);
                wait_flag(PIPE_V, PIPE_MTE2, ev);
                LoadBytes(ubIn[s], gmMat + (static_cast<uint64_t>(rStart + ri + 2U) * outM + col) * 2ULL, bytes);
                set_flag(PIPE_MTE2, PIPE_V, ev);
            }
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
}

template <bool IsRowB>
__aicore__ inline void RunC64_RowUnaligned1D(
    const __gm__ float *gmMat, const __gm__ float *gmRow, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowsPerTile, uint32_t nTiles,
    uint32_t rowGroup, uint32_t kGroups) {
    __ubuf__ float *ubX[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    uint32_t rowBytes = outM * 8U;
    uint32_t grpFloats = rowGroup * outM * 2U;

    LoadBytes(UbPtr<float>(0x0C000U), gmRow, rowBytes);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    uint32_t preN = (nTiles < 3U) ? nTiles : 3U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadBytes(ubX[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR * rowBytes);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    uint8_t repGrpF = static_cast<uint8_t>((grpFloats + 63U) >> 6);
    uint32_t padGrpF = static_cast<uint32_t>(repGrpF) << 6U;
    BuildModRampIdx(UbPtr<int32_t>(0x20000U), rowGroup, outM * 2U, 4, padGrpF);
    vector_dup(UbPtr<float>(0x1C300U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    pipe_barrier(PIPE_V);

    GatherElems<float>(UbPtr<float>(0x24000U), UbPtr<float>(0x0C000U), UbPtr<uint32_t>(0x20000U), repGrpF);
    pipe_barrier(PIPE_V);
    if (kGroups > 1U) {
        ReplicateUbRow(UbPtr<float>(0x24000U), rowGroup * rowBytes, kGroups);
    }
    uint8_t fullRep = static_cast<uint8_t>((rowsPerTile * outM + 63U) >> 6);
    if constexpr (IsRowB) {
        SplitComplex1Step(UbPtr<float>(0x14100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x24000U), fullRep);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x16100U), UbPtr<float>(0x14100U), UbPtr<float>(0x14100U), fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(UbPtr<float>(0x16100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x2C100U), fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(UbPtr<float>(0x10000U), UbPtr<float>(0x1C300U), UbPtr<float>(0x16100U), fullRep, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x14100U), UbPtr<float>(0x10000U), fullRep, 1, 1, 1, 8, 8, 8);
        vmul(UbPtr<float>(0x2C100U), UbPtr<float>(0x2C100U), UbPtr<float>(0x10000U), fullRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        Preload1StepVA(UbPtr<float>(0x10000U), UbPtr<float>(0x12000U), UbPtr<float>(0x18200U), UbPtr<float>(0x10000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));
    } else {
        SplitComplex1Step(UbPtr<float>(0x28000U), UbPtr<float>(0x2A000U), UbPtr<float>(0x24000U), fullRep);
        pipe_barrier(PIPE_V);
        Preload1StepVA(UbPtr<float>(0x10100U), UbPtr<float>(0x12100U), UbPtr<float>(0x18200U), UbPtr<float>(0x10000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));
    }

    uint32_t sx = 0U;
    for (uint32_t t = 0U; t < nTiles; ++t) {
        event_t evX = static_cast<event_t>(sx);
        uint32_t so = t & 1U;
        event_t evO = static_cast<event_t>(so);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint16_t curBlks = static_cast<uint16_t>((curR * outM + 3U) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((curR * outM + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, evX);
        copy_ubuf_to_ubuf(UbPtr<float>(0x18200U), ubX[sx], 0, 1U, curBlks, 0U, 0U);
        if (t + 3U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, evX);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        if constexpr (IsRowB) {
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x10000U), UbPtr<float>(0x14100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x12000U), UbPtr<float>(0x14100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x16100U), UbPtr<float>(0x10000U), UbPtr<float>(0x2C100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x12000U), UbPtr<float>(0x2C100U), rep1, 1, 1, 1, 8, 8, 8);
            vsub(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x10100U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x28000U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x2A000U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x14100U), UbPtr<float>(0x12100U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
            vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x2A000U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x10100U), UbPtr<float>(0x28000U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
            vdiv(UbPtr<float>(0x16100U), UbPtr<float>(0x1C300U), UbPtr<float>(0x14100U), rep1, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0E000U), UbPtr<float>(0x0E000U), UbPtr<float>(0x16100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, evO);
        }
        copy_ubuf_to_ubuf(ubO[so], UbPtr<float>(0x10000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, evO);
        wait_flag(PIPE_V, PIPE_MTE3, evO);
        StoreBytes(gmO + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, ubO[so], curR * rowBytes);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, evO);
        }
        if (t + 3U < nTiles) {
            wait_flag(PIPE_V, PIPE_MTE2, evX);
            uint32_t nr0 = (t + 3U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            LoadBytes(ubX[sx], gmMat + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR * rowBytes);
            set_flag(PIPE_MTE2, PIPE_V, evX);
        }
        if (++sx == 3U) {
            sx = 0U;
        }
    }
}

template <uint32_t K>
__aicore__ inline void RunC64Row_Key(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= td.blockDim || td.totalElems == 0ULL) {
        return;
    }
    uint64_t myUnits = td.baseUnitsPerCore + (coreIdx < td.remUnits ? 1ULL : 0ULL);
    uint64_t myStart = static_cast<uint64_t>(coreIdx) * td.baseUnitsPerCore +
                       (coreIdx < td.remUnits ? static_cast<uint64_t>(coreIdx) : static_cast<uint64_t>(td.remUnits));
    if (myUnits == 0ULL) {
        return;
    }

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

    if constexpr (K == 21U || K == 22U) {
        uint32_t cStart = static_cast<uint32_t>(myStart << 2U);
        if (cStart >= td.outM) {
            return;
        }
        uint32_t cSpan = static_cast<uint32_t>(myUnits << 2U);
        uint32_t cEnd = (cStart + cSpan <= td.outM) ? (cStart + cSpan) : td.outM;
        if constexpr (K == 21U) {
            RunC64_RowLargeM<true>(gmA, gmB, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else {
            RunC64_RowLargeM<false>(gmB, gmA, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        }
    } else if constexpr (K == 17U || K == 18U) {
        uint32_t rowGroup = td.colChunkShift;
        uint32_t rStart = static_cast<uint32_t>(myStart) * rowGroup;
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits) * rowGroup;
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 17U) {
            RunC64_RowUnaligned1D<true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        } else {
            RunC64_RowUnaligned1D<false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        }
    } else {
        uint32_t rStart = static_cast<uint32_t>(myStart);
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits);
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 13U) {
            RunC64_RowB_Multi(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 14U) {
            RunC64_RowA_Multi(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 15U) {
            RunC64_RowB_2Half4K(gmA, gmB, gmO, rStart, rCnt, td.outM);
        } else if constexpr (K == 16U) {
            RunC64_RowA_2Half4K(gmA, gmB, gmO, rStart, rCnt, td.outM);
        } else if constexpr (K == 19U) {
            RunC64_RowLargeM<true>(gmA, gmB, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 20U) {
            RunC64_RowLargeM<false>(gmB, gmA, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        }
    }
}

}  // namespace ComplexDivRow
