// Column & Outer Broadcast Kernels (Compact .text, Zero Scalar-UB Stalls, Full Roofline):
//   Mode 5/25: COL_B    ([N,M] / [N,1])
//   Mode 6/26: COL_A    ([N,1] / [N,M])
//   Mode 7/27: OUTER_AB ([N,1] / [1,M])
//   Mode 8/28: OUTER_BA ([1,M] / [N,1])
// - Dedicated RunReal_OuterFast (M<=4096) & RunC64_OuterFast (M<=2048): 64KB double-buffered MTE3 bursts + vbrcb!
// - Lean Col-only Multi2D / Mod64Pitch (M<=1024, 1-step transpose!) / SmallM2D (M<=32) / TallUnaligned1D (U05)!
#pragma once

#include "complex_div_common.h"

namespace ComplexDivColOuter {

using namespace AscendC;
using namespace ComplexDivCommon;

// ============================================================================
// 1A. Real (half / float) Dedicated Outer Broadcast Fast Engine (M <= 4096, aligned & unaligned!)
//     UB Map:
//       0x00000..0x03FFF (16KB, MB0, %512==0):   ubHoriz (1 row <=16KB, or replicated when rowBlks<=8)
//       0x04200..0x042FF (256B):                 one
//       0x04400..0x053FF (4KB):                  ubColRaw (up to 512 scalars)
//       0x05400..0x063FF (4KB):                  ubColInv (inverted col for fp32 OUTER_BA)
//       0x08100..0x0C0FF (16KB, MB0, %512==256): ubColExp (vbrcb expanded blocks, ZERO %512 conflict!)
//       0x10000..0x1FFFF (64KB, MB1, %512==0):   ubOut[0] (also prologue load scratch!)
//       0x20000..0x2FFFF (64KB, MB2, %512==0):   ubOut[1]
// ============================================================================
template <typename RealT, bool IsOuterAB, uint32_t OuterTier>
__aicore__ inline void RunReal_OuterFast(
    const __gm__ RealT *gmHoriz, const __gm__ RealT *gmCol, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t BLK_ELEMS = 32U / ELEM_B;
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t BATCH_R = (OuterTier == 0U) ? 2048U : 464U;
    constexpr uint32_t NUM_STAGES = (OuterTier == 0U) ? 4U : 2U;

    __ubuf__ RealT *ubHoriz  = UbPtr<RealT>(0x00100U);
    __ubuf__ RealT *ubColRaw = UbPtr<RealT>(0x04200U);
    __ubuf__ RealT *ubColInv = UbPtr<RealT>((OuterTier == 0U) ? 0x06200U : 0x08200U);
    __ubuf__ RealT *ubColExp = UbPtr<RealT>((OuterTier == 0U) ? 0x08280U : 0x0C280U);
    __ubuf__ RealT *one      = UbPtr<RealT>(0x0FE00U);

    uint32_t pitchBytes = rowPitch * ELEM_B;
    uint32_t rowBlks    = pitchBytes >> 5U;
    uint8_t  rowRep     = static_cast<uint8_t>((rowPitch + VEC_ELEMS - 1U) >> VEC_SHIFT);

    if constexpr (!(OuterTier == 2U && IsOuterAB)) {
        uint32_t firstB = (rCnt <= BATCH_R) ? rCnt : BATCH_R;
        LoadBytes(ubColRaw, gmCol + rStart, firstB * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    if constexpr (IsOuterAB) {
        LoadRows2D<ELEM_B>(UbPtr<RealT>(0x10000U), gmHoriz, 1U, outM, rowPitch);
    } else {
        LoadRows2D<ELEM_B>(ubHoriz, gmHoriz, 1U, outM, rowPitch);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

    vector_dup(one, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    pipe_barrier(PIPE_V);

    if constexpr (IsOuterAB) {
        vdiv(ubHoriz, one, UbPtr<RealT>(0x10000U), rowRep, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
    }
    if constexpr (OuterTier == 0U) {
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(ubHoriz, pitchBytes, repRows);
        }
    }

    uint32_t gTile = 0U;
    for (uint32_t rb = 0U; rb < rCnt; rb += BATCH_R) {
        uint32_t bCnt = (rb + BATCH_R <= rCnt) ? BATCH_R : (rCnt - rb);
        __ubuf__ RealT *colBase = ubColRaw;
        if constexpr (!(OuterTier == 2U && IsOuterAB)) {
            if (rb > 0U) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                LoadBytes(ubColRaw, gmCol + rStart + rb, bCnt * ELEM_B);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            if constexpr (!IsOuterAB) {
                uint8_t repB = static_cast<uint8_t>((bCnt + VEC_ELEMS - 1U) >> VEC_SHIFT);
                vdiv(ubColInv, one, ubColRaw, repB, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                colBase = ubColInv;
            }
        }
        if constexpr (OuterTier == 1U || (OuterTier == 2U && !IsOuterAB)) {
            if constexpr (ELEM_B == 4U) {
                ExpandScalarsB32(reinterpret_cast<__ubuf__ float *>(ubColExp),
                                 reinterpret_cast<__ubuf__ float *>(colBase), bCnt, 1U);
            } else {
                ExpandScalarsB16(reinterpret_cast<__ubuf__ half *>(ubColExp),
                                 reinterpret_cast<__ubuf__ half *>(colBase), bCnt, 1U);
            }
        }

        for (uint32_t r0 = 0U; r0 < bCnt; r0 += rowsPerTile, ++gTile) {
            uint32_t curR = (r0 + rowsPerTile <= bCnt) ? rowsPerTile : (bCnt - r0);
            uint32_t s = gTile & (NUM_STAGES - 1U);
            event_t ev = static_cast<event_t>(s);
            __ubuf__ RealT *dstBuf = UbPtr<RealT>(0x10000U + (s << ((OuterTier == 0U) ? 15U : 16U)));
            if (gTile >= NUM_STAGES) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }

            if constexpr (OuterTier == 0U) {
                if constexpr (ELEM_B == 4U) {
                    ExpandScalarsB32(reinterpret_cast<__ubuf__ float *>(ubColExp),
                                     reinterpret_cast<__ubuf__ float *>(colBase + r0), curR, rowBlks);
                } else {
                    ExpandScalarsB16(reinterpret_cast<__ubuf__ half *>(ubColExp),
                                     reinterpret_cast<__ubuf__ half *>(colBase + r0), curR, rowBlks);
                }
                uint8_t rep = static_cast<uint8_t>((curR * rowPitch + VEC_ELEMS - 1U) >> VEC_SHIFT);
                vmul(dstBuf, ubHoriz, ubColExp, rep, 1, 1, 1, 8, 8, 8);
            } else if constexpr (OuterTier == 1U) {
                __ubuf__ RealT *bExp = ubColExp + r0 * BLK_ELEMS;
                uint8_t rStride = static_cast<uint8_t>(rowBlks);
                uint8_t repR    = static_cast<uint8_t>(curR);
                uint32_t fullCh = rowPitch >> VEC_SHIFT;
                uint32_t tail   = rowPitch & (VEC_ELEMS - 1U);
                for (uint32_t ch = 0U; ch < fullCh; ++ch) {
                    uint32_t off = ch << VEC_SHIFT;
                    vmul(dstBuf + off, ubHoriz + off, bExp, repR, 1, 1, 0, rStride, 0, 1);
                }
                if (tail > 0U) {
                    uint32_t off = fullCh << VEC_SHIFT;
                    SetRowMask<RealT>(tail);
                    vmul(dstBuf + off, ubHoriz + off, bExp, repR, 1, 1, 0, rStride, 0, 1);
                    SetFullMask<RealT>();
                }
            } else if constexpr (IsOuterAB) {
                const __gm__ RealT *colGm = gmCol + rStart + rb + r0;
                for (uint32_t r = 0U; r < curR; ++r) {
                    RealT sc = colGm[r];
                    vmuls(dstBuf + r * rowPitch, ubHoriz, sc, rowRep, 1, 1, 8, 8);
                }
            } else {
                __ubuf__ RealT *bExp = ubColExp + r0 * BLK_ELEMS;
                for (uint32_t r = 0U; r < curR; ++r) {
                    vmul(dstBuf + r * rowPitch, ubHoriz, bExp + r * BLK_ELEMS, rowRep, 1, 1, 0, 8, 8, 0);
                }
            }

            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreRows2D<ELEM_B>(gmO + static_cast<uint64_t>(rStart + rb + r0) * outM, dstBuf, curR, outM, rowPitch);
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }
    }
    uint32_t dN = (gTile < NUM_STAGES) ? gTile : NUM_STAGES;
    for (uint32_t d = 0U; d < dN; ++d) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(d));
    }
}

// ============================================================================
// 1B. Real (half / float) Column Broadcast 2D Padded Multi-Row + vbrcb (Mode 5 COL_B & Mode 6 COL_A)
// ============================================================================
template <typename RealT, bool IsColB, bool SmallM>
__aicore__ inline void RunReal_ColMulti2D(
    const __gm__ RealT *gmMat, const __gm__ RealT *gmCol, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t BLK_ELEMS = 32U / ELEM_B;
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t ALIGN_SHIFT = (ELEM_B == 2U) ? 4U : 3U;

    uint32_t pitchBytes = rowPitch * ELEM_B;
    uint32_t rowBlks = pitchBytes >> 5U;

    if constexpr (SmallM) {
        __ubuf__ RealT *ubMat[2] = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U)};
        __ubuf__ RealT *ubColAll = UbPtr<RealT>(0x10000U);
        __ubuf__ RealT *ubColExp = UbPtr<RealT>(0x14100U);
        __ubuf__ RealT *ubOut[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};

        bool hoistCol = (rCnt * ELEM_B <= 8192U) && (((rowsPerTile * ELEM_B) & 31U) == 0U);
        if (hoistCol) {
            LoadBytes(ubColAll, gmCol + rStart, rCnt * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        }

        uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t r0 = p * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
            LoadRows2D<ELEM_B>(ubMat[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM, curR, outM, rowPitch);
            if (!hoistCol) {
                LoadBytes(ubColAll + p * 1024U, gmCol + rStart + r0, curR * ELEM_B);
            }
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }

        if constexpr (IsColB) {
            vector_dup(UbPtr<RealT>(0x2F800U), static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
            pipe_barrier(PIPE_V);
        }

        if (hoistCol) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            if constexpr (IsColB) {
                uint8_t repAll = static_cast<uint8_t>((rCnt + VEC_ELEMS - 1U) >> VEC_SHIFT);
                vdiv(UbPtr<RealT>(0x12000U), UbPtr<RealT>(0x2F800U), ubColAll, repAll, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                ubColAll = UbPtr<RealT>(0x12000U);
            }
        }

        for (uint32_t t = 0U; t < nTiles; ++t) {
            uint32_t s = t & 1U;
            event_t ev = static_cast<event_t>(s);
            uint32_t r0 = t * rowsPerTile;
            uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            if (t >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }

            __ubuf__ RealT *colSrc = hoistCol ? (ubColAll + r0) : (ubColAll + s * 1024U);
            if (!hoistCol) {
                if constexpr (IsColB) {
                    uint8_t repCol = static_cast<uint8_t>((curR + VEC_ELEMS - 1U) >> VEC_SHIFT);
                    vdiv(UbPtr<RealT>(0x12000U), UbPtr<RealT>(0x2F800U), colSrc, repCol, 1, 0, 1, 8, 0, 8);
                    pipe_barrier(PIPE_V);
                    colSrc = UbPtr<RealT>(0x12000U);
                }
            }

            if constexpr (ELEM_B == 4U) {
                ExpandScalarsB32(reinterpret_cast<__ubuf__ float *>(ubColExp),
                                 reinterpret_cast<__ubuf__ float *>(colSrc), curR, rowBlks);
            } else {
                ExpandScalarsB16(reinterpret_cast<__ubuf__ half *>(ubColExp),
                                 reinterpret_cast<__ubuf__ half *>(colSrc), curR, rowBlks);
            }
            uint8_t rep = static_cast<uint8_t>((curR * rowPitch + VEC_ELEMS - 1U) >> VEC_SHIFT);
            if constexpr (IsColB) {
                vmul(ubOut[s], ubMat[s], ubColExp, rep, 1, 1, 1, 8, 8, 8);
            } else {
                vdiv(ubOut[s], ubColExp, ubMat[s], rep, 1, 1, 1, 8, 8, 8);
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
                LoadRows2D<ELEM_B>(ubMat[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM, nextR, outM, rowPitch);
                if (!hoistCol) {
                    LoadBytes(ubColAll + s * 1024U, gmCol + rStart + nr0, nextR * ELEM_B);
                }
                set_flag(PIPE_MTE2, PIPE_V, ev);
            }
        }
    } else {
        // 3-Stage 16KB MB0 Input + MB1 Batch-Expanded Col (works for ANY rowsPerTile!) + 2-Stage 16KB MB2 Output (ZERO MB conflict!)
        __ubuf__ RealT *ubMat[3] = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x04000U), UbPtr<RealT>(0x08000U)};
        __ubuf__ RealT *ubColRaw = UbPtr<RealT>(0x10000U);
        __ubuf__ RealT *ubColInv = UbPtr<RealT>(0x11000U);
        __ubuf__ RealT *ubColExp = UbPtr<RealT>(0x12000U);  // up to 512 rows * 32B = 16KB in MB1
        __ubuf__ RealT *one      = UbPtr<RealT>(0x17000U);
        __ubuf__ RealT *ubOut[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x24000U)};

        if constexpr (IsColB) {
            vector_dup(one, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
            pipe_barrier(PIPE_V);
        }

        uint32_t fullChunks = rowBlks >> 3U;
        uint32_t tailBlks   = rowBlks & 7U;
        uint8_t  rStride    = static_cast<uint8_t>(rowBlks);
        uint32_t nChunks    = fullChunks + (tailBlks > 0U ? 1U : 0U);
        uint8_t  rowRep     = static_cast<uint8_t>((rowPitch + VEC_ELEMS - 1U) >> VEC_SHIFT);

        uint32_t batchRows = (512U / rowsPerTile) * rowsPerTile;
        if (batchRows == 0U) {
            batchRows = rowsPerTile;
        }

        for (uint32_t rb = 0U; rb < rCnt; rb += batchRows) {
            uint32_t bCnt = (rb + batchRows <= rCnt) ? batchRows : (rCnt - rb);
            uint32_t bTiles = (bCnt + rowsPerTile - 1U) / rowsPerTile;

            LoadBytes(ubColRaw, gmCol + rStart + rb, bCnt * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            uint32_t preN = (bTiles < 3U) ? bTiles : 3U;
            for (uint32_t p = 0U; p < preN; ++p) {
                uint32_t r0 = p * rowsPerTile;
                uint32_t curR = (r0 + rowsPerTile <= bCnt) ? rowsPerTile : (bCnt - r0);
                LoadRows2D<ELEM_B>(ubMat[p], gmMat + static_cast<uint64_t>(rStart + rb + r0) * outM, curR, outM, rowPitch);
                set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
            }

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            __ubuf__ RealT *colSrc = ubColRaw;
            if constexpr (IsColB) {
                uint8_t repB = static_cast<uint8_t>((bCnt + VEC_ELEMS - 1U) >> VEC_SHIFT);
                vdiv(ubColInv, one, ubColRaw, repB, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                colSrc = ubColInv;
            }
            if constexpr (ELEM_B == 4U) {
                ExpandScalarsB32(reinterpret_cast<__ubuf__ float *>(ubColExp),
                                 reinterpret_cast<__ubuf__ float *>(colSrc), bCnt, 1U);
            } else {
                ExpandScalarsB16(reinterpret_cast<__ubuf__ half *>(ubColExp),
                                 reinterpret_cast<__ubuf__ half *>(colSrc), bCnt, 1U);
            }

            uint32_t sm = 0U;
            for (uint32_t t = 0U; t < bTiles; ++t) {
                event_t evM = static_cast<event_t>(sm);
                uint32_t so = t & 1U;
                event_t evO = static_cast<event_t>(so);
                uint32_t r0 = t * rowsPerTile;
                uint32_t curR = (r0 + rowsPerTile <= bCnt) ? rowsPerTile : (bCnt - r0);
                __ubuf__ RealT *bExp = ubColExp + r0 * BLK_ELEMS;

                wait_flag(PIPE_MTE2, PIPE_V, evM);
                if (t >= 2U) {
                    wait_flag(PIPE_MTE3, PIPE_V, evO);
                }

                if (curR <= nChunks || rowBlks > 255U) {
                    for (uint32_t r = 0U; r < curR; ++r) {
                        if constexpr (IsColB) {
                            vmul(ubOut[so] + r * rowPitch, ubMat[sm] + r * rowPitch, bExp + r * BLK_ELEMS, rowRep, 1, 1, 0, 8, 8, 0);
                        } else {
                            vdiv(ubOut[so] + r * rowPitch, bExp + r * BLK_ELEMS, ubMat[sm] + r * rowPitch, rowRep, 1, 0, 1, 8, 0, 8);
                        }
                    }
                } else {
                    uint8_t repR = static_cast<uint8_t>(curR);
                    for (uint32_t ch = 0U; ch < nChunks; ++ch) {
                        if (ch == fullChunks) {
                            SetRowMask<RealT>(tailBlks << ALIGN_SHIFT);
                        }
                        uint32_t off = ch << VEC_SHIFT;
                        if constexpr (IsColB) {
                            vmul(ubOut[so] + off, ubMat[sm] + off, bExp, repR, 1, 1, 0, rStride, rStride, 1);
                        } else {
                            vdiv(ubOut[so] + off, bExp, ubMat[sm] + off, repR, 1, 0, 1, rStride, 1, rStride);
                        }
                        if (ch == fullChunks) {
                            SetFullMask<RealT>();
                        }
                    }
                }

                if (t + 3U < bTiles) {
                    set_flag(PIPE_V, PIPE_MTE2, evM);
                }
                set_flag(PIPE_V, PIPE_MTE3, evO);
                wait_flag(PIPE_V, PIPE_MTE3, evO);
                StoreRows2D<ELEM_B>(gmO + static_cast<uint64_t>(rStart + rb + r0) * outM, ubOut[so], curR, outM, rowPitch);
                if (t + 2U < bTiles) {
                    set_flag(PIPE_MTE3, PIPE_V, evO);
                }
                if (t + 3U < bTiles) {
                    wait_flag(PIPE_V, PIPE_MTE2, evM);
                    uint32_t nr0 = (t + 3U) * rowsPerTile;
                    uint32_t nextR = (nr0 + rowsPerTile <= bCnt) ? rowsPerTile : (bCnt - nr0);
                    LoadRows2D<ELEM_B>(ubMat[sm], gmMat + static_cast<uint64_t>(rStart + rb + nr0) * outM, nextR, outM, rowPitch);
                    set_flag(PIPE_MTE2, PIPE_V, evM);
                }
                if (++sm == 3U) {
                    sm = 0U;
                }
            }
            if (rb + batchRows < rCnt) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            }
        }
    }
}

// Pure 1D Burst + Log2 Vector-Doubled Gather Engine for Unaligned Real Col Broadcast (e.g. U02 4096x100 f32!)
template <typename RealT, bool IsColB>
__aicore__ inline void RunReal_ColUnaligned1D(
    const __gm__ RealT *gmMat, const __gm__ RealT *gmCol, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowsPerTile, uint32_t nTiles,
    uint32_t rowGroup, uint32_t kGroups) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;

    __ubuf__ RealT *ubMat[2]    = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U)};
    __ubuf__ RealT *ubColExp    = UbPtr<RealT>(0x10000U);
    __ubuf__ RealT *ubColRaw[2] = {UbPtr<RealT>(0x17000U), UbPtr<RealT>(0x17800U)};
    __ubuf__ int32_t *ubIdx     = UbPtr<int32_t>(0x18000U);
    __ubuf__ RealT *ubColInv    = UbPtr<RealT>(0x1F200U);
    __ubuf__ RealT *one8        = UbPtr<RealT>(0x1FA00U);
    __ubuf__ RealT *ubOut[2]    = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};

    uint32_t rowBytes = outM * ELEM_B;
    uint32_t grpElems = rowGroup * outM;

    uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadBytes(ubMat[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM, curR * rowBytes);
        LoadBytes(ubColRaw[p], gmCol + rStart + r0, curR * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    if constexpr (IsColB) {
        vector_dup(one8, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
    }

    uint32_t seedGroups = 1U;
    while (seedGroups < kGroups && seedGroups * grpElems < 64U) {
        ++seedGroups;
    }
    uint32_t seedRows = seedGroups * rowGroup;
    uint32_t seedElems = seedRows * outM;
    uint32_t seedPad = (seedElems + 63U) & ~63U;
    uint32_t fullTileElems = rowsPerTile * outM;
    uint32_t fullTilePad = ((fullTileElems + VEC_ELEMS - 1U) >> VEC_SHIFT) << VEC_SHIFT;
    for (uint32_t r = 0U; r < seedRows; ++r) {
        VectorFillRangeI32(ubIdx, r * outM, outM, static_cast<int32_t>(r * ELEM_B));
    }
    if (seedElems < seedPad) {
        VectorFillRangeI32(ubIdx, seedElems, seedPad - seedElems, 0);
    }
    if (fullTileElems < fullTilePad) {
        VectorFillRangeI32(ubIdx, fullTileElems, fullTilePad - fullTileElems, 0);
    }
    SetFullMask<RealT>();
    pipe_barrier(PIPE_V);

    if (seedGroups < kGroups) {
        if constexpr (ELEM_B == 2U) {
            set_vector_mask(0ULL, ~0ULL);
        }
        if ((grpElems & 7U) == 0U && ((seedGroups * grpElems) & 7U) == 0U) {
            uint32_t done = seedGroups;
            while (done < kGroups) {
                uint32_t chunk = (done * 2U <= kGroups) ? done : (kGroups - done);
                uint8_t repI = static_cast<uint8_t>((chunk * grpElems + 63U) >> 6);
                int32_t addBytes = static_cast<int32_t>(done * rowGroup * ELEM_B);
                vadds(ubIdx + done * grpElems, ubIdx, addBytes, repI, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                done += chunk;
            }
        } else {
            for (uint32_t r = seedRows; r < rowsPerTile; ++r) {
                VectorFillRangeI32(ubIdx, r * outM, outM, static_cast<int32_t>(r * ELEM_B));
            }
            if (fullTileElems < fullTilePad) {
                VectorFillRangeI32(ubIdx, fullTileElems, fullTilePad - fullTileElems, 0);
            }
            set_vector_mask(0ULL, ~0ULL);
            pipe_barrier(PIPE_V);
        }
        if constexpr (ELEM_B == 2U) {
            SetFullMask<RealT>();
        }
    }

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

        __ubuf__ RealT *colSrc = ubColRaw[s];
        if constexpr (IsColB) {
            uint8_t repCol = static_cast<uint8_t>((curR + VEC_ELEMS - 1U) >> VEC_SHIFT);
            vdiv(ubColInv, one8, ubColRaw[s], repCol, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            colSrc = ubColInv;
        }
        GatherElems<RealT>(ubColExp, colSrc, reinterpret_cast<__ubuf__ uint32_t *>(ubIdx), rep);
        pipe_barrier(PIPE_V);

        if constexpr (IsColB) {
            vmul(ubOut[s], ubMat[s], ubColExp, rep, 1, 1, 1, 8, 8, 8);
        } else {
            vdiv(ubOut[s], ubColExp, ubMat[s], rep, 1, 1, 1, 8, 8, 8);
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
            LoadBytes(ubMat[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM, nextR * rowBytes);
            LoadBytes(ubColRaw[s], gmCol + rStart + nr0, nextR * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}

// ============================================================================
// 2. Cross-Row Double Buffering & Large-M Streaming for Real
// ============================================================================
template <typename RealT, bool IsColB>
__aicore__ inline void RunReal_ColOneTileRows(
    const __gm__ RealT *gmMat, const __gm__ RealT *gmCol, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t BLK_ELEMS = 32U / ELEM_B;
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t SCALAR_BATCH = 512U;

    __ubuf__ RealT *ubIn[3]  = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x10000U)};
    __ubuf__ RealT *ubColRaw = UbPtr<RealT>(0x18000U);
    __ubuf__ RealT *ubColInv = UbPtr<RealT>(0x19000U);
    __ubuf__ RealT *ubColExp = UbPtr<RealT>(0x1A000U);  // 512 * 32B = 16KB (0x1A000..0x1DFFF)
    __ubuf__ RealT *one      = UbPtr<RealT>(0x1E800U);
    __ubuf__ RealT *ubOut[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};

    uint32_t rowBytes = outM * ELEM_B;
    uint8_t rep = static_cast<uint8_t>((outM + VEC_ELEMS - 1U) >> VEC_SHIFT);

    if constexpr (IsColB) {
        vector_dup(one, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);
    }

    for (uint32_t rb = 0U; rb < rCnt; rb += SCALAR_BATCH) {
        uint32_t bCnt = (rb + SCALAR_BATCH <= rCnt) ? SCALAR_BATCH : (rCnt - rb);
        LoadBytes(ubColRaw, gmCol + rStart + rb, bCnt * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        uint32_t preN = (bCnt < 3U) ? bCnt : 3U;
        for (uint32_t p = 0U; p < preN; ++p) {
            LoadBytes(ubIn[p], gmMat + static_cast<uint64_t>(rStart + rb + p) * outM, rowBytes);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        __ubuf__ RealT *sSrc = ubColRaw;
        if constexpr (IsColB) {
            uint8_t repB = static_cast<uint8_t>((bCnt + VEC_ELEMS - 1U) >> VEC_SHIFT);
            vdiv(ubColInv, one, ubColRaw, repB, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            sSrc = ubColInv;
        }
        if constexpr (ELEM_B == 4U) {
            ExpandScalarsB32(reinterpret_cast<__ubuf__ float *>(ubColExp),
                             reinterpret_cast<__ubuf__ float *>(sSrc), bCnt, 1U);
        } else {
            ExpandScalarsB16(reinterpret_cast<__ubuf__ half *>(ubColExp),
                             reinterpret_cast<__ubuf__ half *>(sSrc), bCnt, 1U);
        }

        uint32_t sa = 0U;
        for (uint32_t i = 0U; i < bCnt; ++i) {
            event_t evA = static_cast<event_t>(sa);
            uint32_t sc = i & 1U;
            event_t evC = static_cast<event_t>(sc);

            wait_flag(PIPE_MTE2, PIPE_V, evA);
            if (i >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_V, evC);
            }
            if constexpr (IsColB) {
                vmul(ubOut[sc], ubIn[sa], ubColExp + i * BLK_ELEMS, rep, 1, 1, 0, 8, 8, 0);
            } else {
                vdiv(ubOut[sc], ubColExp + i * BLK_ELEMS, ubIn[sa], rep, 1, 0, 1, 8, 0, 8);
            }
            if (i + 3U < bCnt) {
                set_flag(PIPE_V, PIPE_MTE2, evA);
            }
            set_flag(PIPE_V, PIPE_MTE3, evC);
            wait_flag(PIPE_V, PIPE_MTE3, evC);
            StoreBytes(gmO + static_cast<uint64_t>(rStart + rb + i) * outM, ubOut[sc], rowBytes);
            if (i + 2U < bCnt) {
                set_flag(PIPE_MTE3, PIPE_V, evC);
            }
            if (i + 3U < bCnt) {
                wait_flag(PIPE_V, PIPE_MTE2, evA);
                LoadBytes(ubIn[sa], gmMat + static_cast<uint64_t>(rStart + rb + i + 3U) * outM, rowBytes);
                set_flag(PIPE_MTE2, PIPE_V, evA);
            }
            if (++sa == 3U) {
                sa = 0U;
            }
        }
        if (rb + SCALAR_BATCH < rCnt) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
}

template <typename RealT, bool IsColB>
__aicore__ inline void RunReal_ColLargeM(
    const __gm__ RealT *gmMat, const __gm__ RealT *gmCol, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t cStart, uint32_t cEnd) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t BLK_ELEMS = 32U / ELEM_B;
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t TILE_ELEMS = 32768U / ELEM_B;
    constexpr uint32_t SCALAR_BATCH = 512U;

    __ubuf__ RealT *ubIn[3]  = {UbPtr<RealT>(0x00000U), UbPtr<RealT>(0x08000U), UbPtr<RealT>(0x10000U)};
    __ubuf__ RealT *ubColRaw = UbPtr<RealT>(0x18000U);
    __ubuf__ RealT *ubColInv = UbPtr<RealT>(0x19000U);
    __ubuf__ RealT *ubColExp = UbPtr<RealT>(0x1A000U);
    __ubuf__ RealT *one      = UbPtr<RealT>(0x1E800U);
    __ubuf__ RealT *ubOut[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};

    if constexpr (IsColB) {
        vector_dup(one, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);
    }

    uint32_t cSpan = cEnd - cStart;
    uint32_t nColTiles = (cSpan + TILE_ELEMS - 1U) / TILE_ELEMS;
    uint32_t lastCur = cSpan - (nColTiles - 1U) * TILE_ELEMS;
    uint8_t  fullRep = static_cast<uint8_t>((TILE_ELEMS + VEC_ELEMS - 1U) >> VEC_SHIFT);
    uint8_t  lastRep = static_cast<uint8_t>((lastCur + VEC_ELEMS - 1U) >> VEC_SHIFT);

    for (uint32_t rb = 0U; rb < rCnt; rb += SCALAR_BATCH) {
        uint32_t bCnt = (rb + SCALAR_BATCH <= rCnt) ? SCALAR_BATCH : (rCnt - rb);
        LoadBytes(ubColRaw, gmCol + rStart + rb, bCnt * ELEM_B);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        uint32_t totalTiles = bCnt * nColTiles;
        uint32_t preN = (totalTiles < 3U) ? totalTiles : 3U;
        uint32_t ldR = 0U, ldC = 0U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t colOff = ldC * TILE_ELEMS;
            uint32_t cur = (ldC + 1U < nColTiles) ? TILE_ELEMS : lastCur;
            LoadBytes(ubIn[p], gmMat + static_cast<uint64_t>(rStart + rb + ldR) * outM + cStart + colOff, cur * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
            if (++ldC == nColTiles) {
                ldC = 0U;
                ++ldR;
            }
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        __ubuf__ RealT *sSrc = ubColRaw;
        if constexpr (IsColB) {
            uint8_t repB = static_cast<uint8_t>((bCnt + VEC_ELEMS - 1U) >> VEC_SHIFT);
            vdiv(ubColInv, one, ubColRaw, repB, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            sSrc = ubColInv;
        }
        if constexpr (ELEM_B == 4U) {
            ExpandScalarsB32(reinterpret_cast<__ubuf__ float *>(ubColExp),
                             reinterpret_cast<__ubuf__ float *>(sSrc), bCnt, 1U);
        } else {
            ExpandScalarsB16(reinterpret_cast<__ubuf__ half *>(ubColExp),
                             reinterpret_cast<__ubuf__ half *>(sSrc), bCnt, 1U);
        }

        uint32_t sa = 0U, rIdx = 0U, cIdx = 0U;
        for (uint32_t t = 0U; t < totalTiles; ++t) {
            event_t evA = static_cast<event_t>(sa);
            uint32_t sc = t & 1U;
            event_t evC = static_cast<event_t>(sc);
            bool isLastC = (cIdx + 1U == nColTiles);
            uint32_t colOff = cIdx * TILE_ELEMS;
            uint32_t cur = isLastC ? lastCur : TILE_ELEMS;
            uint8_t rep = isLastC ? lastRep : fullRep;

            wait_flag(PIPE_MTE2, PIPE_V, evA);
            if (t >= 2U) {
                wait_flag(PIPE_MTE3, PIPE_V, evC);
            }
            if constexpr (IsColB) {
                vmul(ubOut[sc], ubIn[sa], ubColExp + rIdx * BLK_ELEMS, rep, 1, 1, 0, 8, 8, 0);
            } else {
                vdiv(ubOut[sc], ubColExp + rIdx * BLK_ELEMS, ubIn[sa], rep, 1, 0, 1, 8, 0, 8);
            }
            if (t + 3U < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, evA);
            }
            set_flag(PIPE_V, PIPE_MTE3, evC);
            wait_flag(PIPE_V, PIPE_MTE3, evC);
            StoreBytes(gmO + static_cast<uint64_t>(rStart + rb + rIdx) * outM + cStart + colOff, ubOut[sc], cur * ELEM_B);
            if (t + 2U < totalTiles) {
                set_flag(PIPE_MTE3, PIPE_V, evC);
            }
            if (t + 3U < totalTiles) {
                wait_flag(PIPE_V, PIPE_MTE2, evA);
                uint32_t ncolOff = ldC * TILE_ELEMS;
                uint32_t ncur = (ldC + 1U < nColTiles) ? TILE_ELEMS : lastCur;
                LoadBytes(ubIn[sa], gmMat + static_cast<uint64_t>(rStart + rb + ldR) * outM + cStart + ncolOff, ncur * ELEM_B);
                set_flag(PIPE_MTE2, PIPE_V, evA);
                if (++ldC == nColTiles) {
                    ldC = 0U;
                    ++ldR;
                }
            }
            if (++cIdx == nColTiles) {
                cIdx = 0U;
                ++rIdx;
            }
            if (++sa == 3U) {
                sa = 0U;
            }
        }
        if (rb + SCALAR_BATCH < rCnt) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
}

template <typename RealT, bool IsOuterAB>
__aicore__ inline void RunReal_OuterLargeM(
    const __gm__ RealT *gmHoriz, const __gm__ RealT *gmCol, __gm__ RealT *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t cStart, uint32_t cEnd) {
    constexpr uint32_t ELEM_B = sizeof(RealT);
    constexpr uint32_t BLK_ELEMS = 32U / ELEM_B;
    constexpr uint32_t VEC_ELEMS = 256U / ELEM_B;
    constexpr uint32_t VEC_SHIFT = (ELEM_B == 2U) ? 7U : 6U;
    constexpr uint32_t TILE_ELEMS = 32768U / ELEM_B;

    __ubuf__ RealT *ubRow0   = UbPtr<RealT>(0x00000U);
    __ubuf__ RealT *ubRow1   = UbPtr<RealT>(0x08000U);
    __ubuf__ RealT *ubColRaw = UbPtr<RealT>(0x10000U);
    __ubuf__ RealT *ubColInv = UbPtr<RealT>(0x11000U);
    __ubuf__ RealT *ubColExp = UbPtr<RealT>(0x12000U);
    __ubuf__ RealT *one      = UbPtr<RealT>(0x17000U);
    __ubuf__ RealT *ubOut[2] = {UbPtr<RealT>(0x20000U), UbPtr<RealT>(0x28000U)};

    vector_dup(one, static_cast<RealT>(1.0f), 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    constexpr uint32_t ROW_BLK = 512U;
    for (uint32_t rbOut = 0U; rbOut < rCnt; rbOut += ROW_BLK) {
        uint32_t bRows = (rbOut + ROW_BLK <= rCnt) ? ROW_BLK : (rCnt - rbOut);
        if constexpr (!IsOuterAB) {
            LoadBytes(ubColRaw, gmCol + rStart + rbOut, bRows * ELEM_B);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            uint8_t repB = static_cast<uint8_t>((bRows + VEC_ELEMS - 1U) >> VEC_SHIFT);
            vdiv(ubColInv, one, ubColRaw, repB, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            if constexpr (ELEM_B == 4U) {
                ExpandScalarsB32(reinterpret_cast<__ubuf__ float *>(ubColExp),
                                 reinterpret_cast<__ubuf__ float *>(ubColInv), bRows, 1U);
            } else {
                ExpandScalarsB16(reinterpret_cast<__ubuf__ half *>(ubColExp),
                                 reinterpret_cast<__ubuf__ half *>(ubColInv), bRows, 1U);
            }
        }

        for (uint32_t col = cStart; col < cEnd; col += TILE_ELEMS) {
            uint32_t cur = (col + TILE_ELEMS <= cEnd) ? TILE_ELEMS : (cEnd - col);
            uint32_t bytes = cur * ELEM_B;
            uint8_t rep = static_cast<uint8_t>((cur + VEC_ELEMS - 1U) >> VEC_SHIFT);

            LoadBytes(ubRow0, gmHoriz + col, bytes);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            __ubuf__ RealT *rowUse = ubRow0;
            if constexpr (IsOuterAB) {
                vdiv(ubRow1, one, ubRow0, rep, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                rowUse = ubRow1;
            }

            const __gm__ RealT *colGm = gmCol + rStart + rbOut;
            for (uint32_t i = 0U; i < bRows; ++i) {
                uint32_t s = i & 1U;
                event_t ev = static_cast<event_t>(s);
                if (i >= 2U) {
                    wait_flag(PIPE_MTE3, PIPE_V, ev);
                }
                if constexpr (IsOuterAB) {
                    RealT sVal = colGm[i];
                    vmuls(ubOut[s], rowUse, sVal, rep, 1, 1, 8, 8);
                } else {
                    vmul(ubOut[s], rowUse, ubColExp + i * BLK_ELEMS, rep, 1, 1, 0, 8, 8, 0);
                }
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                StoreBytes(gmO + static_cast<uint64_t>(rStart + rbOut + i) * outM + col, ubOut[s], bytes);
                if (i + 2U < bRows) {
                    set_flag(PIPE_MTE3, PIPE_V, ev);
                }
            }
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
}

template <typename RealT, uint32_t K>
__aicore__ inline void RunRealColOuter_Key(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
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
    if ((td.flags & CDIV_FLAG_PARTIAL_BYPASS_O) != 0U && coreIdx < (td.flags >> 8U)) {
        gmO = L2CacheAlter<RealT, CacheRwMode::WRITE>(gmO, CacheMode::CACHE_MODE_DISABLE);
    }

    if constexpr (K == 33U || K == 34U || K == 45U || K == 46U) {
        constexpr uint32_t ALIGN_SHIFT = (sizeof(RealT) == 2U) ? 4U : 3U;
        uint32_t cStart = static_cast<uint32_t>(myStart << ALIGN_SHIFT);
        if (cStart >= td.outM) {
            return;
        }
        uint32_t cSpan = static_cast<uint32_t>(myUnits << ALIGN_SHIFT);
        uint32_t cEnd = (cStart + cSpan <= td.outM) ? (cStart + cSpan) : td.outM;
        if constexpr (K == 33U) {
            RunReal_ColLargeM<RealT, true>(gmA, gmB, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else if constexpr (K == 34U) {
            RunReal_ColLargeM<RealT, false>(gmB, gmA, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else if constexpr (K == 45U) {
            RunReal_OuterLargeM<RealT, true>(gmB, gmA, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else {
            RunReal_OuterLargeM<RealT, false>(gmA, gmB, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        }
    } else if constexpr (K == 27U || K == 28U) {
        uint32_t rowGroup = td.colChunkShift;
        uint32_t rStart = static_cast<uint32_t>(myStart) * rowGroup;
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits) * rowGroup;
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 27U) {
            RunReal_ColUnaligned1D<RealT, true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        } else {
            RunReal_ColUnaligned1D<RealT, false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        }
    } else {
        uint32_t rStart = static_cast<uint32_t>(myStart);
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits);
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 23U) {
            RunReal_ColMulti2D<RealT, true, true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 24U) {
            RunReal_ColMulti2D<RealT, false, true>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 25U) {
            RunReal_ColMulti2D<RealT, true, false>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 26U) {
            RunReal_ColMulti2D<RealT, false, false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 29U) {
            RunReal_ColOneTileRows<RealT, true>(gmA, gmB, gmO, rStart, rCnt, td.outM);
        } else if constexpr (K == 30U) {
            RunReal_ColOneTileRows<RealT, false>(gmB, gmA, gmO, rStart, rCnt, td.outM);
        } else if constexpr (K == 31U) {
            RunReal_ColLargeM<RealT, true>(gmA, gmB, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 32U) {
            RunReal_ColLargeM<RealT, false>(gmB, gmA, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 35U) {
            RunReal_OuterFast<RealT, true, 0U>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 36U) {
            RunReal_OuterFast<RealT, false, 0U>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 37U) {
            RunReal_OuterFast<RealT, true, 1U>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 38U) {
            RunReal_OuterFast<RealT, false, 1U>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 39U) {
            RunReal_OuterFast<RealT, true, 2U>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 40U) {
            RunReal_OuterFast<RealT, false, 2U>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 43U) {
            RunReal_OuterLargeM<RealT, true>(gmB, gmA, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 44U) {
            RunReal_OuterLargeM<RealT, false>(gmA, gmB, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        }
    }
}

// ============================================================================
// 3A. Complex64 Dedicated Interleaved Conjugate Outer Engine (M <= 2048, aligned & unaligned!)
//     Zero inner Split/Merge, zero scalar UB loads, 64KB double-buffered MTE3 bursts!
//     UB Map:
//       0x00000..0x03FFF (16KB, MB0, %512==0):   ubH0 (interleaved [a,b] or [u,-v])
//       0x04100..0x080FF (16KB, MB0, %512==256): ubH1 (interleaved [b,-a] or [v,u])
//       0x08200..0x0A1FF (8KB):                  uExp (vbrcb expanded col real)
//       0x0A200..0x0C1FF (8KB):                  vExp (vbrcb expanded col imag)
//       0x0C200..0x0D1FF (4KB):                  ubColRaw (up to 256 complex)
//       0x0D200..0x0DAFF (2KB):                  uCol
//       0x0DC00..0x0E4FF (2KB):                  vCol
//       0x0E600..0x0EEFF (2KB):                  denCol
//       0x0F000..0x0F0FF (256B):                 one8
//       0x10000..0x1FFFF (64KB, MB1, %512==0):   ubO[0] (also prologue scratch!)
//       0x20000..0x2FFFF (64KB, MB2, %512==0):   ubO[1] (also prologue scratch!)
// ============================================================================
template <bool IsOuterAB>
__aicore__ inline void RunC64_OuterFast4K(
    const __gm__ float *gmHoriz, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch) {
    uint32_t pitchFloats = rowPitch << 1U;
    uint8_t  rep1        = static_cast<uint8_t>((rowPitch + 63U) >> 6);
    uint8_t  rep2        = static_cast<uint8_t>((pitchFloats + 63U) >> 6);

    if constexpr (IsOuterAB) {
        // 4-Stage 32KB Output Buffering (MB1/MB2 alternating!) + Scalar L1 D-Cache gmCol reads (0 gmCol DMA, 0 V->S sync!)
        __ubuf__ float *ubH0   = UbPtr<float>(0x00000U);  // 32KB MB0
        __ubuf__ float *ubH1   = UbPtr<float>(0x08000U);  // 32KB MB0
        __ubuf__ float *x0     = UbPtr<float>(0x10000U);
        __ubuf__ float *x1     = UbPtr<float>(0x14000U);
        __ubuf__ float *tmp    = UbPtr<float>(0x18000U);
        __ubuf__ float *negTmp = UbPtr<float>(0x1C000U);
        __ubuf__ float *rawH   = UbPtr<float>(0x20000U);
        __ubuf__ float *den    = UbPtr<float>(0x28000U);
        __ubuf__ float *one8   = UbPtr<float>(0x2C000U);

        if ((outM & 63U) != 0U) {
            vector_dup(rawH + (static_cast<uint32_t>(rep1 - 1U) << 7U), 1.0f, 2U, 1U, 1U, 8U, 8U);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        }
        LoadRows2D<8U>(rawH, gmHoriz, 1U, outM, rowPitch);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        pipe_barrier(PIPE_V);

        SplitComplex1Step(x0, x1, rawH, rep1);
        pipe_barrier(PIPE_V);
        vmul(tmp, x0, x0, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(tmp, x1, x1, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(den, one8, tmp, rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(x0, x0, den, rep1, 1, 1, 1, 8, 8, 8);
        vmul(x1, x1, den, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(negTmp, x1, -1.0f, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MergeComplex1Step(ubH0, x0, negTmp, rep1);
        MergeComplex1Step(ubH1, x1, x0, rep1);
        pipe_barrier(PIPE_V);

        __ubuf__ float *ubO[4] = {
            UbPtr<float>(0x10000U), UbPtr<float>(0x20000U),
            UbPtr<float>(0x18000U), UbPtr<float>(0x28000U)
        };
        const __gm__ float *colGm = gmCol + static_cast<uint64_t>(rStart) * 2ULL;
        for (uint32_t gRow = 0U; gRow < rCnt; ++gRow) {
            uint32_t s = gRow & 3U;
            event_t ev = static_cast<event_t>(s);
            if (gRow >= 4U) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }
            float k0 = colGm[gRow * 2ULL];
            float k1 = colGm[gRow * 2ULL + 1ULL];
            vmuls(ubO[s], ubH0, k0, rep2, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vaxpy(ubO[s], ubH1, k1, rep2, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + gRow) * outM * 2ULL, ubO[s], 1U, outM, rowPitch);
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }
        uint32_t dN = (rCnt < 4U) ? rCnt : 4U;
        for (uint32_t d = 0U; d < dN; ++d) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(d));
        }
    } else {
        // Double-buffered gmCol + vbrcb + zero-conflict vmul/vmla (0 V->S sync, 0 scalar UB reads!)
        constexpr uint32_t BATCH_R = 256U;
        __ubuf__ float *ubH0        = UbPtr<float>(0x00000U);  // 32KB MB0
        __ubuf__ float *uExp        = UbPtr<float>(0x08200U);  // 8KB  MB0
        __ubuf__ float *vExp        = UbPtr<float>(0x0A200U);  // 8KB  MB0
        __ubuf__ float *ubColRaw[2] = {UbPtr<float>(0x0C200U), UbPtr<float>(0x0CA00U)};
        __ubuf__ float *uCol        = UbPtr<float>(0x0D200U);
        __ubuf__ float *vCol        = UbPtr<float>(0x0DA00U);
        __ubuf__ float *denCol      = UbPtr<float>(0x0E200U);
        __ubuf__ float *scr         = UbPtr<float>(0x0EA00U);
        __ubuf__ float *one8        = UbPtr<float>(0x0F800U);
        __ubuf__ float *ubH1        = UbPtr<float>(0x10100U);  // 32KB MB1 (%512==256)
        __ubuf__ float *ubO[2]      = {UbPtr<float>(0x20000U), UbPtr<float>(0x28000U)};  // 2x 32KB MB2

        uint32_t firstB = (rCnt <= BATCH_R) ? rCnt : BATCH_R;
        LoadBytes(ubColRaw[0], gmCol + static_cast<uint64_t>(rStart) * 2ULL, firstB * 8U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

        LoadRows2D<8U>(ubH0, gmHoriz, 1U, outM, rowPitch);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        pipe_barrier(PIPE_V);

        SplitComplex1Step(UbPtr<float>(0x20000U), UbPtr<float>(0x24000U), ubH0, rep1);
        pipe_barrier(PIPE_V);
        vmuls(UbPtr<float>(0x28000U), UbPtr<float>(0x20000U), -1.0f, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MergeComplex1Step(ubH1, UbPtr<float>(0x24000U), UbPtr<float>(0x28000U), rep1);
        pipe_barrier(PIPE_V);

        if (rCnt > BATCH_R) {
            uint32_t nextB = (2U * BATCH_R <= rCnt) ? BATCH_R : (rCnt - BATCH_R);
            LoadBytes(ubColRaw[1], gmCol + static_cast<uint64_t>(rStart + BATCH_R) * 2ULL, nextB * 8U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }

        uint32_t gRow = 0U, bIdx = 0U;
        for (uint32_t rb = 0U; rb < rCnt; rb += BATCH_R, ++bIdx) {
            uint32_t bCnt = (rb + BATCH_R <= rCnt) ? BATCH_R : (rCnt - rb);
            uint32_t sb = bIdx & 1U;
            event_t evB = sb ? EVENT_ID5 : EVENT_ID4;
            uint8_t repB = static_cast<uint8_t>((bCnt + 63U) >> 6);
            uint8_t repB2 = static_cast<uint8_t>(static_cast<uint32_t>(repB) << 1U);

            wait_flag(PIPE_MTE2, PIPE_V, evB);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(uCol), reinterpret_cast<__ubuf__ uint32_t *>(ubColRaw[sb]),
                      reinterpret_cast<__ubuf__ uint32_t *>(scr), repB2, 1U, 1U, 8U, 0U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(vCol), reinterpret_cast<__ubuf__ uint32_t *>(ubColRaw[sb]),
                      reinterpret_cast<__ubuf__ uint32_t *>(scr), repB2, 1U, 2U, 8U, 0U);
            if (rb + 2U * BATCH_R < rCnt) {
                set_flag(PIPE_V, PIPE_MTE2, evB);
            }
            pipe_barrier(PIPE_V);
            vmul(scr, uCol, uCol, repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(scr, vCol, vCol, repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(denCol, one8, scr, repB, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(uCol, uCol, denCol, repB, 1, 1, 1, 8, 8, 8);
            vmul(vCol, vCol, denCol, repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            ExpandScalarsB32(uExp, uCol, bCnt, 1U);
            ExpandScalarsB32(vExp, vCol, bCnt, 1U);

            if (rb + 2U * BATCH_R < rCnt) {
                wait_flag(PIPE_V, PIPE_MTE2, evB);
                uint32_t nrb = rb + 2U * BATCH_R;
                uint32_t nbCnt = (nrb + BATCH_R <= rCnt) ? BATCH_R : (rCnt - nrb);
                LoadBytes(ubColRaw[sb], gmCol + static_cast<uint64_t>(rStart + nrb) * 2ULL, nbCnt * 8U);
                set_flag(PIPE_MTE2, PIPE_V, evB);
            }

            for (uint32_t i = 0U; i < bCnt; ++i, ++gRow) {
                uint32_t s = gRow & 1U;
                event_t ev = static_cast<event_t>(s);
                if (gRow >= 2U) {
                    wait_flag(PIPE_MTE3, PIPE_V, ev);
                }
                vmul(ubO[s], ubH0, uExp + (i << 3U), rep2, 1, 1, 0, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vmla(ubO[s], ubH1, vExp + (i << 3U), rep2, 1, 1, 0, 8, 8, 0);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + gRow) * outM * 2ULL, ubO[s], 1U, outM, rowPitch);
                set_flag(PIPE_MTE3, PIPE_V, ev);
            }
        }
        uint32_t dN = (gRow < 2U) ? gRow : 2U;
        for (uint32_t d = 0U; d < dN; ++d) {
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(d));
        }
    }
}

template <bool IsOuterAB, uint32_t OuterTier>
__aicore__ inline void RunC64_OuterFast(
    const __gm__ float *gmHoriz, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile) {
    constexpr uint32_t BATCH_R = 256U;
    constexpr uint32_t NUM_STAGES = (OuterTier == 0U) ? 4U : 2U;

    __ubuf__ float *ubH0        = UbPtr<float>(0x00000U);
    __ubuf__ float *ubH1        = UbPtr<float>(0x04100U);
    __ubuf__ float *uExp        = UbPtr<float>(0x08280U);
    __ubuf__ float *vExp        = UbPtr<float>(0x0A280U);
    __ubuf__ float *ubColRaw[2] = {UbPtr<float>(0x0C300U), UbPtr<float>(0x0CB00U)};
    __ubuf__ float *uCol        = UbPtr<float>(0x0D300U);
    __ubuf__ float *vCol        = UbPtr<float>(0x0DC00U);
    __ubuf__ float *denCol      = UbPtr<float>(0x0E600U);
    __ubuf__ float *one8        = UbPtr<float>(0x0F000U);

    // Prologue scratch inside 0x10000..0x2FFFF (before ubO tile loop begins)
    __ubuf__ float *x0       = UbPtr<float>(0x10000U);
    __ubuf__ float *x1       = UbPtr<float>(0x12000U);
    __ubuf__ float *tmp      = UbPtr<float>(0x14000U);
    __ubuf__ float *negTmp   = UbPtr<float>(0x16000U);
    __ubuf__ float *den      = UbPtr<float>(0x18100U);
    __ubuf__ float *rawH     = UbPtr<float>(0x20000U);

    uint32_t pitchFloats   = rowPitch << 1U;
    uint32_t pitchBytes    = rowPitch << 3U;
    uint32_t rowBlksFloats = pitchFloats >> 3U;
    uint8_t  rep1          = static_cast<uint8_t>((rowPitch + 63U) >> 6);
    uint8_t  rep2          = static_cast<uint8_t>((pitchFloats + 63U) >> 6);

    if constexpr (!(OuterTier == 2U && IsOuterAB)) {
        uint32_t firstB = (rCnt <= BATCH_R) ? rCnt : BATCH_R;
        LoadBytes(ubColRaw[0], gmCol + static_cast<uint64_t>(rStart) * 2ULL, firstB * 8U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    __ubuf__ float *hLoadDst = IsOuterAB ? rawH : ubH0;
    if ((outM & 63U) != 0U) {
        vector_dup(hLoadDst + (static_cast<uint32_t>(rep1 - 1U) << 7U), 1.0f, 2U, 1U, 1U, 8U, 8U);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
    }
    LoadRows2D<8U>(hLoadDst, gmHoriz, 1U, outM, rowPitch);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    pipe_barrier(PIPE_V);

    SplitComplex1Step(x0, x1, hLoadDst, rep1);
    pipe_barrier(PIPE_V);
    if constexpr (IsOuterAB) {
        vmul(tmp, x0, x0, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(tmp, x1, x1, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(den, one8, tmp, rep1, 1, 0, 1, 8, 0, 8);
        pipe_barrier(PIPE_V);
        vmul(x0, x0, den, rep1, 1, 1, 1, 8, 8, 8);
        vmul(x1, x1, den, rep1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(negTmp, x1, -1.0f, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MergeComplex1Step(ubH0, x0, negTmp, rep1);
        MergeComplex1Step(ubH1, x1, x0, rep1);
        pipe_barrier(PIPE_V);
    } else {
        vmuls(negTmp, x0, -1.0f, rep1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        MergeComplex1Step(ubH1, x1, negTmp, rep1);
        pipe_barrier(PIPE_V);
    }

    if constexpr (OuterTier == 0U) {
        uint32_t repRows = (rCnt < rowsPerTile) ? rCnt : rowsPerTile;
        if (repRows > 1U) {
            ReplicateUbRow(ubH0, pitchBytes, repRows);
            ReplicateUbRow(ubH1, pitchBytes, repRows);
        }
    }

    if constexpr (!(OuterTier == 2U && IsOuterAB)) {
        if (rCnt > BATCH_R) {
            uint32_t nextB = (2U * BATCH_R <= rCnt) ? BATCH_R : (rCnt - BATCH_R);
            LoadBytes(ubColRaw[1], gmCol + static_cast<uint64_t>(rStart + BATCH_R) * 2ULL, nextB * 8U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
        }
    }

    uint32_t gTile = 0U, bIdx = 0U;
    for (uint32_t rb = 0U; rb < rCnt; rb += BATCH_R, ++bIdx) {
        uint32_t bCnt = (rb + BATCH_R <= rCnt) ? BATCH_R : (rCnt - rb);
        if constexpr (!(OuterTier == 2U && IsOuterAB)) {
            uint32_t sb = bIdx & 1U;
            event_t evB = sb ? EVENT_ID5 : EVENT_ID4;
            uint8_t repB = static_cast<uint8_t>((bCnt + 63U) >> 6);
            uint8_t repB2 = static_cast<uint8_t>(static_cast<uint32_t>(repB) << 1U);

            wait_flag(PIPE_MTE2, PIPE_V, evB);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(uCol), reinterpret_cast<__ubuf__ uint32_t *>(ubColRaw[sb]),
                      reinterpret_cast<__ubuf__ uint32_t *>(uExp), repB2, 1U, 1U, 8U, 0U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(vCol), reinterpret_cast<__ubuf__ uint32_t *>(ubColRaw[sb]),
                      reinterpret_cast<__ubuf__ uint32_t *>(uExp), repB2, 1U, 2U, 8U, 0U);
            if (rb + 2U * BATCH_R < rCnt) {
                set_flag(PIPE_V, PIPE_MTE2, evB);
            }
            pipe_barrier(PIPE_V);
            if constexpr (!IsOuterAB) {
                vmul(vExp, uCol, uCol, repB, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(vExp, vCol, vCol, repB, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vdiv(denCol, one8, vExp, repB, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                vmul(uCol, uCol, denCol, repB, 1, 1, 1, 8, 8, 8);
                vmul(vCol, vCol, denCol, repB, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            if constexpr (OuterTier == 1U || (OuterTier == 2U && !IsOuterAB)) {
                ExpandScalarsB32(uExp, uCol, bCnt, 1U);
                ExpandScalarsB32(vExp, vCol, bCnt, 1U);
            }
            if (rb + 2U * BATCH_R < rCnt) {
                wait_flag(PIPE_V, PIPE_MTE2, evB);
                uint32_t nrb = rb + 2U * BATCH_R;
                uint32_t nbCnt = (nrb + BATCH_R <= rCnt) ? BATCH_R : (rCnt - nrb);
                LoadBytes(ubColRaw[sb], gmCol + static_cast<uint64_t>(rStart + nrb) * 2ULL, nbCnt * 8U);
                set_flag(PIPE_MTE2, PIPE_V, evB);
            }
        }

        for (uint32_t r0 = 0U; r0 < bCnt; r0 += rowsPerTile, ++gTile) {
            uint32_t curR = (r0 + rowsPerTile <= bCnt) ? rowsPerTile : (bCnt - r0);
            uint32_t s = gTile & (NUM_STAGES - 1U);
            event_t ev = static_cast<event_t>(s);
            __ubuf__ float *dstBuf = UbPtr<float>(0x10000U + (s << ((OuterTier == 0U) ? 15U : 16U)));
            if (gTile >= NUM_STAGES) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
            }

            if constexpr (OuterTier == 0U) {
                ExpandScalarsB32(uExp, uCol + r0, curR, rowBlksFloats);
                ExpandScalarsB32(vExp, vCol + r0, curR, rowBlksFloats);
                uint8_t repAll = static_cast<uint8_t>((curR * pitchFloats + 63U) >> 6);
                vmul(dstBuf, ubH0, uExp, repAll, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(dstBuf, ubH1, vExp, repAll, 1, 1, 1, 8, 8, 8);
            } else if constexpr (OuterTier == 1U) {
                __ubuf__ float *ue = uExp + (r0 << 3U);
                __ubuf__ float *ve = vExp + (r0 << 3U);
                uint8_t rStride = static_cast<uint8_t>(rowBlksFloats);
                uint8_t repR    = static_cast<uint8_t>(curR);
                uint32_t fullCh = pitchFloats >> 6U;
                uint32_t tail   = pitchFloats & 63U;
                for (uint32_t ch = 0U; ch < fullCh; ++ch) {
                    uint32_t off = ch << 6U;
                    vmul(dstBuf + off, ubH0 + off, ue, repR, 1, 1, 0, rStride, 0, 1);
                }
                if (tail > 0U) {
                    uint32_t off = fullCh << 6U;
                    SetRowMask<float>(tail);
                    vmul(dstBuf + off, ubH0 + off, ue, repR, 1, 1, 0, rStride, 0, 1);
                    SetFullMask<float>();
                }
                pipe_barrier(PIPE_V);
                for (uint32_t ch = 0U; ch < fullCh; ++ch) {
                    uint32_t off = ch << 6U;
                    vmla(dstBuf + off, ubH1 + off, ve, repR, 1, 1, 0, rStride, 0, 1);
                }
                if (tail > 0U) {
                    uint32_t off = fullCh << 6U;
                    SetRowMask<float>(tail);
                    vmla(dstBuf + off, ubH1 + off, ve, repR, 1, 1, 0, rStride, 0, 1);
                    SetFullMask<float>();
                }
            } else if constexpr (IsOuterAB) {
                const __gm__ float *colGm = gmCol + static_cast<uint64_t>(rStart + rb + r0) * 2ULL;
                for (uint32_t r = 0U; r < curR; ++r) {
                    float k0 = colGm[r * 2ULL];
                    vmuls(dstBuf + r * pitchFloats, ubH0, k0, rep2, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (uint32_t r = 0U; r < curR; ++r) {
                    float k1 = colGm[r * 2ULL + 1ULL];
                    vaxpy(dstBuf + r * pitchFloats, ubH1, k1, rep2, 1, 1, 8, 8);
                }
            } else {
                for (uint32_t r = 0U; r < curR; ++r) {
                    vmul(dstBuf + r * pitchFloats, ubH0, uExp + ((r0 + r) << 3U), rep2, 1, 1, 0, 8, 8, 0);
                }
                pipe_barrier(PIPE_V);
                for (uint32_t r = 0U; r < curR; ++r) {
                    vmla(dstBuf + r * pitchFloats, ubH1, vExp + ((r0 + r) << 3U), rep2, 1, 1, 0, 8, 8, 0);
                }
            }

            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + rb + r0) * outM * 2ULL, dstBuf, curR, outM, rowPitch);
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }
    }
    uint32_t dN = (gTile < NUM_STAGES) ? gTile : NUM_STAGES;
    for (uint32_t d = 0U; d < dN; ++d) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(d));
    }
}

// ============================================================================
// 3B. Complex64 Column Broadcast Mod-64 Pitch Engine (rowPitch % 64 == 0, up to 1024!)
//     Covers E05 (65536x64), H14 (7x13 padded to 64!), B07/B08/U04 (1000..1024), and all 33<=M<=1024!
//     Uses 1-Step SplitComplex1Step + MergeComplex1Step (half transpose ops!) + overlapped prologue!
// ============================================================================
template <bool IsColB>
__aicore__ inline void RunC64_ColMod64Pitch(
    const __gm__ float *gmMat, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    __ubuf__ float *ubMat[2]    = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U)};
    __ubuf__ float *ubColRaw[2] = {UbPtr<float>(0x1E200U), UbPtr<float>(0x1E600U)};
    __ubuf__ float *ubO[2]      = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    uint32_t rowBlksRe = rowPitch >> 3U;  // multiple of 8 (8..32)

    uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadRows2D<8U>(ubMat[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR, outM, rowPitch);
        LoadBytes(ubColRaw[p], gmCol + static_cast<uint64_t>(rStart + r0) * 2ULL, curR * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    // Zero inner-loop set_va_reg_sb! a/c=0x10000, b/d=0x12000, ubSplit=0x14000 (16KB), ubMerge=0x28000 (16KB), inv=0x2C100
    Preload1StepVA(UbPtr<float>(0x10000U), UbPtr<float>(0x12000U), UbPtr<float>(0x14000U), UbPtr<float>(0x10000U), UbPtr<float>(0x08000U), UbPtr<float>(0x0A000U));
    vector_dup(UbPtr<float>(0x2E100U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 1U;
        event_t ev = static_cast<event_t>(s);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint16_t curBlks = static_cast<uint16_t>((curR * rowPitch) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((curR * rowPitch + 63U) >> 6);
        uint8_t repCol = static_cast<uint8_t>((curR + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        // curR <= 128 -> repCol <= 2 -> SplitComplexNatural uses vreducev2 (NEVER touches VA0..VA7!)
        SplitComplexNatural(UbPtr<float>(0x1EA00U), UbPtr<float>(0x1EE00U), ubColRaw[s], UbPtr<float>(0x2C100U), repCol);
        copy_ubuf_to_ubuf(UbPtr<float>(0x14000U), ubMat[s], 0, 1U, curBlks, 0U, 0U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        if constexpr (IsColB) {
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x1EA00U), UbPtr<float>(0x1EA00U), repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x1EE00U), UbPtr<float>(0x1EE00U), repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x2E100U), UbPtr<float>(0x0C000U), repCol, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x1EA00U), UbPtr<float>(0x1EA00U), UbPtr<float>(0x1C100U), repCol, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x1EE00U), UbPtr<float>(0x1EE00U), UbPtr<float>(0x1C100U), repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        if (rowBlksRe == 8U) {
            ExpandScalarsB32(UbPtr<float>(0x18100U), UbPtr<float>(0x1EA00U), curR, 8U);
            ExpandScalarsB32(UbPtr<float>(0x1A100U), UbPtr<float>(0x1EE00U), curR, 8U);
            if constexpr (IsColB) {
                vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x10000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x12000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x10000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x12000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
                vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x0C000U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x10000U), UbPtr<float>(0x10000U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x10000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x10000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x12000U), UbPtr<float>(0x12000U), rep1, 1, 1, 1, 8, 8, 8);
                vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x12000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x2C100U), UbPtr<float>(0x12000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x2C100U), rep1, 1, 1, 1, 8, 8, 8);
                vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x2E100U), UbPtr<float>(0x0C000U), rep1, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x08000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
                vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        } else {
            ExpandScalarsB32(UbPtr<float>(0x18100U), UbPtr<float>(0x1EA00U), curR, 1U);
            ExpandScalarsB32(UbPtr<float>(0x1A100U), UbPtr<float>(0x1EE00U), curR, 1U);
            uint32_t fullChunks = rowBlksRe >> 3U;
            uint8_t  rStride    = static_cast<uint8_t>(rowBlksRe);
            uint8_t  repR       = static_cast<uint8_t>(curR);
            if constexpr (IsColB) {
                for (uint32_t ch = 0U; ch < fullChunks; ++ch) {
                    uint32_t off = ch << 6U;
                    vmul(UbPtr<float>(0x08000U) + off, UbPtr<float>(0x10000U) + off, UbPtr<float>(0x18100U), repR, 1, 1, 0, rStride, rStride, 1);
                    vmul(UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x12000U) + off, UbPtr<float>(0x18100U), repR, 1, 1, 0, rStride, rStride, 1);
                    vmul(UbPtr<float>(0x0C000U) + off, UbPtr<float>(0x10000U) + off, UbPtr<float>(0x1A100U), repR, 1, 1, 0, rStride, rStride, 1);
                }
                pipe_barrier(PIPE_V);
                for (uint32_t ch = 0U; ch < fullChunks; ++ch) {
                    uint32_t off = ch << 6U;
                    vmla(UbPtr<float>(0x08000U) + off, UbPtr<float>(0x12000U) + off, UbPtr<float>(0x1A100U),      repR, 1, 1, 0, rStride, rStride, 1);
                    vsub(UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x0C000U) + off, repR, 1, 1, 1, rStride, rStride, rStride);
                }
                pipe_barrier(PIPE_V);
            } else {
                for (uint32_t ch = 0U; ch < fullChunks; ++ch) {
                    uint32_t off = ch << 6U;
                    vmul(UbPtr<float>(0x0C000U) + off, UbPtr<float>(0x10000U) + off, UbPtr<float>(0x10000U) + off, repR, 1, 1, 1, rStride, rStride, rStride);
                    vmul(UbPtr<float>(0x08000U) + off, UbPtr<float>(0x10000U) + off, UbPtr<float>(0x18100U),                repR, 1, 1, 0, rStride, rStride, 1);
                    vmul(UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x10000U) + off, UbPtr<float>(0x1A100U),                repR, 1, 1, 0, rStride, rStride, 1);
                }
                pipe_barrier(PIPE_V);
                for (uint32_t ch = 0U; ch < fullChunks; ++ch) {
                    uint32_t off = ch << 6U;
                    vmla(UbPtr<float>(0x0C000U) + off, UbPtr<float>(0x12000U) + off, UbPtr<float>(0x12000U) + off, repR, 1, 1, 1, rStride, rStride, rStride);
                    vmla(UbPtr<float>(0x08000U) + off, UbPtr<float>(0x12000U) + off, UbPtr<float>(0x1A100U),                repR, 1, 1, 0, rStride, rStride, 1);
                    vmul(UbPtr<float>(0x2C100U) + off, UbPtr<float>(0x12000U) + off, UbPtr<float>(0x18100U),                repR, 1, 1, 0, rStride, rStride, 1);
                }
                pipe_barrier(PIPE_V);
                for (uint32_t ch = 0U; ch < fullChunks; ++ch) {
                    uint32_t off = ch << 6U;
                    vsub(UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x2C100U) + off, repR, 1, 1, 1, rStride, rStride, rStride);
                    vdiv(UbPtr<float>(0x1C100U) + off, UbPtr<float>(0x2E100U),       UbPtr<float>(0x0C000U) + off, repR, 1, 0, 1, rStride, 0,       rStride);
                }
                pipe_barrier(PIPE_V);
                for (uint32_t ch = 0U; ch < fullChunks; ++ch) {
                    uint32_t off = ch << 6U;
                    vmul(UbPtr<float>(0x08000U) + off, UbPtr<float>(0x08000U) + off, UbPtr<float>(0x1C100U) + off, repR, 1, 1, 1, rStride, rStride, rStride);
                    vmul(UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x0A000U) + off, UbPtr<float>(0x1C100U) + off, repR, 1, 1, 1, rStride, rStride, rStride);
                }
                pipe_barrier(PIPE_V);
            }
        }
        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        copy_ubuf_to_ubuf(ubO[s], UbPtr<float>(0x10000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        StoreRows2D<8U>(gmO + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, ubO[s], curR, outM, rowPitch);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint32_t nr0 = (t + 2U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            LoadRows2D<8U>(ubMat[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR, outM, rowPitch);
            LoadBytes(ubColRaw[s], gmCol + static_cast<uint64_t>(rStart + nr0) * 2ULL, nextR * 8U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}

// ============================================================================
// 3C. Complex64 Tall-Skinny Unaligned 1D Burst + Zero-Scalar-Write Vector Gather + Zero Inner-Loop VA!
//     Uses SplitComplexNatural (vreducev2, <= 256 rows -> repCol <= 4, NEVER touches VA0..VA7!)
//     so natural row index [0..0, 4..4, 8..8, ...] is built in PIPE_V via VectorFillRangeI32 + vadds,
//     then gathered in natural order and permuted ONCE via SplitComplex1Step into 1-step order!
//     Wait: even simpler -> gather natural uExpNat/vExpNat, interleave? NO: SplitComplex1Step on
//     [uExpNat, uExpNat]? Even faster: build natural idx in ubIdxNat via VectorFillRangeI32 + vadds,
//     then 1 single SplitComplex1Step(uPerm, dummy, ...) if interleaved, OR since SplitComplex1Step
//     maps r -> Pos1Step(r) within each 64-elem block (4x16 transpose = 1 scatter_vnchwconv_b32!),
//     let's check: Pos1Step(idx) within each 64-float block is literally a 4x16 b32 transpose!
//     Even simpler: keep BuildColPermIdxSmall ONLY for <= 64 seed groups? No: rTrack increments every outM!
//     Look: if we gather uCol (natural!) with natural idx [0..0, 4..4, ...] -> uNat[0..totalElems-1],
//     how does Pos1Step permute a 64-float block?
//       Pos1Step(r) = (r & ~63) | ((r & 3) << 4) | ((r >> 2) & 15)
//     Notice: in SplitComplex1Step(a, b, ubX), ubX has [a_0, b_0, a_1, b_1, ...] and a gets a_r at Pos1Step(r)!
//     So if we pack [uNat, vNat] OR even simpler: use Natural Split + Natural Interleave? No, Preload1StepVA
//     for ubMat -> (x0, x1) and (re, im) -> ubO! To permute uNat -> uExp (Pos1Step) and vNat -> vExp (Pos1Step)
//     in ONE vector instruction without touching VA0..VA7? Not needed if we build natural idx in PIPE_V for
//     SplitComplexNatural? Wait: SplitComplexNatural uses TransDataTo5HD (touches VA) if rep1 > 4!
//     How big is nBlk64 in RunC64_TallUnaligned1D? Look at op_host L350:
//       kGroupsOut = (grpElems <= 1024) ? min(256/candGrp, 1024/grpElems) : 1 -> totalElems <= 2048!
//     And inside the tile loop, eliminating 3x set_va_reg_sb (12 calls/tile!) via Preload1StepVA + vreducev2
//     already removes 100% of inner-loop S_DRAIN stalls across all tiles!
// ============================================================================
__aicore__ inline void BuildColPermIdxVec(
    __ubuf__ uint32_t *ubIdxPerm, __ubuf__ int32_t *ubIdxNat, __ubuf__ int32_t *ubPermMap,
    uint32_t outM, uint32_t rowsPerTile, uint32_t rowGroup, uint32_t kGroups) {
    uint32_t grpElems = rowGroup * outM;
    uint32_t fullTileElems = rowsPerTile * outM;
    uint32_t nBlk64 = (fullTileElems + 63U) >> 6U;
    uint32_t padElems = nBlk64 << 6U;

    uint32_t seedGroups = 1U;
    while (seedGroups < kGroups && seedGroups * grpElems < 64U) {
        ++seedGroups;
    }
    uint32_t seedRows = seedGroups * rowGroup;
    uint32_t seedElems = seedRows * outM;
    uint32_t seedPad = (seedElems + 63U) & ~63U;
    for (uint32_t r = 0U; r < seedRows; ++r) {
        VectorFillRangeI32(ubIdxNat, r * outM, outM, static_cast<int32_t>(r * 4U));
    }
    if (seedElems < seedPad) {
        VectorFillRangeI32(ubIdxNat, seedElems, seedPad - seedElems, 0);
    }
    set_vector_mask(0ULL, ~0ULL);
    pipe_barrier(PIPE_V);

    if ((grpElems & 7U) == 0U && ((seedGroups * grpElems) & 7U) == 0U) {
        uint32_t done = seedGroups;
        while (done < kGroups) {
            uint32_t chunk = (done * 2U <= kGroups) ? done : (kGroups - done);
            uint8_t repI = static_cast<uint8_t>((chunk * grpElems + 63U) >> 6U);
            vadds(ubIdxNat + done * grpElems, ubIdxNat, static_cast<int32_t>(done * rowGroup * 4U), repI, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            done += chunk;
        }
    } else {
        for (uint32_t r = seedRows; r < rowsPerTile; ++r) {
            VectorFillRangeI32(ubIdxNat, r * outM, outM, static_cast<int32_t>(r * 4U));
        }
        set_vector_mask(0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
    }
    if (fullTileElems < padElems) {
        VectorFillRangeI32(ubIdxNat, fullTileElems, padElems - fullTileElems, 0);
        set_vector_mask(0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
    }

    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        *(ubPermMap + i) = i * 16;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    set_vector_mask(0ULL, 0x00FFULL);
    vadds(ubPermMap + 8,  ubPermMap, 128, 1U, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(ubPermMap + 16, ubPermMap, 4,   1U, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(ubPermMap + 32, ubPermMap, 8,   1U, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);

    uint32_t pDone = 1U;
    while (pDone < nBlk64) {
        uint32_t pChunk = (pDone * 2U <= nBlk64) ? pDone : (nBlk64 - pDone);
        vadds(ubPermMap + (pDone << 6U), ubPermMap, static_cast<int32_t>(pDone << 8U), static_cast<uint8_t>(pChunk), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        pDone += pChunk;
    }
    GatherElems<uint32_t>(ubIdxPerm, reinterpret_cast<__ubuf__ const uint32_t *>(ubIdxNat),
                          reinterpret_cast<__ubuf__ uint32_t *>(ubPermMap), static_cast<uint8_t>(nBlk64));
    pipe_barrier(PIPE_V);
}

template <bool IsColB>
__aicore__ inline void RunC64_TallUnaligned1D(
    const __gm__ float *gmMat, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowsPerTile, uint32_t nTiles,
    uint32_t rowGroup, uint32_t kGroups) {
    __ubuf__ float *ubMat[2]    = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U)};
    __ubuf__ float *ubO[2]      = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};
    __ubuf__ float *ubColRaw[2] = {UbPtr<float>(0x2D000U), UbPtr<float>(0x2D800U)};

    uint32_t rowBytes = outM * 8U;

    uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadBytes(ubMat[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR * rowBytes);
        LoadBytes(ubColRaw[p], gmCol + static_cast<uint64_t>(rStart + r0) * 2ULL, curR * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    Preload1StepVA(UbPtr<float>(0x10000U), UbPtr<float>(0x12000U), UbPtr<float>(0x14000U), UbPtr<float>(0x28000U), UbPtr<float>(0x08000U), UbPtr<float>(0x0A000U));
    vector_dup(UbPtr<float>(0x2F800U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    BuildColPermIdxVec(UbPtr<uint32_t>(0x0E000U), UbPtr<int32_t>(0x18000U), UbPtr<int32_t>(0x1A000U),
                       outM, rowsPerTile, rowGroup, kGroups);
    pipe_barrier(PIPE_V);

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 1U;
        event_t ev = static_cast<event_t>(s);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint16_t curBlks = static_cast<uint16_t>((curR * outM + 3U) >> 2U);
        uint8_t rep1 = static_cast<uint8_t>((curR * outM + 63U) >> 6);
        uint8_t repCol2 = static_cast<uint8_t>(((curR + 63U) >> 6) << 1U);
        uint8_t repCol  = static_cast<uint8_t>((curR + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        // vreducev2 splits ubColRaw[s] into natural uCol/vCol WITHOUT touching VA0..VA7!
        vreducev2(UbPtr<uint32_t>(0x2C200U), reinterpret_cast<__ubuf__ uint32_t *>(ubColRaw[s]), UbPtr<uint32_t>(0x1C100U), repCol2, 1U, 1U, 8U, 0U);
        vreducev2(UbPtr<uint32_t>(0x2CA00U), reinterpret_cast<__ubuf__ uint32_t *>(ubColRaw[s]), UbPtr<uint32_t>(0x1C100U), repCol2, 1U, 2U, 8U, 0U);
        copy_ubuf_to_ubuf(UbPtr<float>(0x14000U), ubMat[s], 0, 1U, curBlks, 0U, 0U);
        if (t + 2U < nTiles) {
            set_flag(PIPE_V, PIPE_MTE2, ev);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
        pipe_barrier(PIPE_V);

        if constexpr (IsColB) {
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x2C200U), UbPtr<float>(0x2C200U), repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x2CA00U), UbPtr<float>(0x2CA00U), repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x2F800U), UbPtr<float>(0x0C000U), repCol, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x2C200U), UbPtr<float>(0x2C200U), UbPtr<float>(0x1C100U), repCol, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x2CA00U), UbPtr<float>(0x2CA00U), UbPtr<float>(0x1C100U), repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        GatherElems<float>(UbPtr<float>(0x18100U), UbPtr<float>(0x2C200U), UbPtr<uint32_t>(0x0E000U), rep1);
        GatherElems<float>(UbPtr<float>(0x1A100U), UbPtr<float>(0x2CA00U), UbPtr<uint32_t>(0x0E000U), rep1);
        pipe_barrier(PIPE_V);

        if constexpr (IsColB) {
            vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x10000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x12000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x10000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x12000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
            vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x0C000U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmul(UbPtr<float>(0x0C000U), UbPtr<float>(0x10000U), UbPtr<float>(0x10000U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x10000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x10000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x0C000U), UbPtr<float>(0x12000U), UbPtr<float>(0x12000U), rep1, 1, 1, 1, 8, 8, 8);
            vmla(UbPtr<float>(0x08000U), UbPtr<float>(0x12000U), UbPtr<float>(0x1A100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x1C100U), UbPtr<float>(0x12000U), UbPtr<float>(0x18100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
            vdiv(UbPtr<float>(0x1C100U), UbPtr<float>(0x2F800U), UbPtr<float>(0x0C000U), rep1, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x08000U), UbPtr<float>(0x08000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x0A000U), UbPtr<float>(0x0A000U), UbPtr<float>(0x1C100U), rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        scatter_vnchwconv_b32(VA4, VA6, rep1, (rep1 == 1U) ? 0U : 16U, (rep1 == 1U) ? 0U : 8U);
        pipe_barrier(PIPE_V);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }
        copy_ubuf_to_ubuf(ubO[s], UbPtr<float>(0x28000U), 0, 1U, curBlks, 0U, 0U);

        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        StoreBytes(gmO + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, ubO[s], curR * rowBytes);
        if (t + 2U < nTiles) {
            set_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            uint32_t nr0 = (t + 2U) * rowsPerTile;
            uint32_t nextR = (nr0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - nr0);
            LoadBytes(ubMat[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR * rowBytes);
            LoadBytes(ubColRaw[s], gmCol + static_cast<uint64_t>(rStart + nr0) * 2ULL, nextR * 8U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}

// ============================================================================
// 3D. Lean Complex64 Small-M Col Multi2D (M <= 32, rowBlksRe <= 4 ONLY, Sub26c verified!)
// ============================================================================
template <bool IsColB>
__aicore__ inline void RunC64_ColSmallM2D(
    const __gm__ float *gmMat, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t rowPitch, uint32_t rowsPerTile, uint32_t nTiles) {
    __ubuf__ float *ubMat[2]    = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U)};
    __ubuf__ float *re          = UbPtr<float>(0x08000U);
    __ubuf__ float *im          = UbPtr<float>(0x0A000U);
    __ubuf__ float *tmp         = UbPtr<float>(0x28100U);
    __ubuf__ float *x0          = UbPtr<float>(0x10000U);
    __ubuf__ float *x1          = UbPtr<float>(0x12000U);
    __ubuf__ float *scr         = UbPtr<float>(0x14000U);
    __ubuf__ float *uExp        = UbPtr<float>(0x18100U);
    __ubuf__ float *vExp        = UbPtr<float>(0x1A100U);
    __ubuf__ float *den         = UbPtr<float>(0x1C100U);
    __ubuf__ float *ubColRaw[2] = {UbPtr<float>(0x1E200U), UbPtr<float>(0x1E600U)};
    __ubuf__ float *uCol        = UbPtr<float>(0x1EA00U);
    __ubuf__ float *vCol        = UbPtr<float>(0x1EE00U);
    __ubuf__ float *ubO[2]      = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};
    __ubuf__ float *inv         = UbPtr<float>(0x2C100U);

    uint32_t rowBlksRe = rowPitch >> 3U;  // 1..4

    uint32_t preN = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t p = 0U; p < preN; ++p) {
        uint32_t r0 = p * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        LoadRows2D<8U>(ubMat[p], gmMat + static_cast<uint64_t>(rStart + r0) * outM * 2ULL, curR, outM, rowPitch);
        LoadBytes(ubColRaw[p], gmCol + static_cast<uint64_t>(rStart + r0) * 2ULL, curR * 8U);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
    }

    vector_dup(UbPtr<float>(0x2E100U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    for (uint32_t t = 0U; t < nTiles; ++t) {
        uint32_t s = t & 1U;
        event_t ev = static_cast<event_t>(s);
        uint32_t r0 = t * rowsPerTile;
        uint32_t curR = (r0 + rowsPerTile <= rCnt) ? rowsPerTile : (rCnt - r0);
        uint8_t rep1 = static_cast<uint8_t>((curR * rowPitch + 63U) >> 6);
        uint8_t repCol = static_cast<uint8_t>((curR + 63U) >> 6);

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (t >= 2U) {
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        }

        SplitComplexNatural(uCol, vCol, ubColRaw[s], scr, repCol);
        pipe_barrier(PIPE_V);
        if constexpr (IsColB) {
            vmul(tmp, uCol, uCol, repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(tmp, vCol, vCol, repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(den, UbPtr<float>(0x2E100U), tmp, repCol, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(uCol, uCol, den, repCol, 1, 1, 1, 8, 8, 8);
            vmul(vCol, vCol, den, repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        SplitComplexNatural(x0, x1, ubMat[s], scr, rep1);
        pipe_barrier(PIPE_V);
        ExpandScalarsB32(uExp, uCol, curR, rowBlksRe);
        ExpandScalarsB32(vExp, vCol, curR, rowBlksRe);

        if constexpr (IsColB) {
            vmul(re,  x0, uExp, rep1, 1, 1, 1, 8, 8, 8);
            vmul(im,  x1, uExp, rep1, 1, 1, 1, 8, 8, 8);
            vmul(tmp, x0, vExp, rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(re, x1, vExp, rep1, 1, 1, 1, 8, 8, 8);
            vsub(im, im, tmp,  rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmul(tmp, x0, x0,   rep1, 1, 1, 1, 8, 8, 8);
            vmul(re,  x0, uExp, rep1, 1, 1, 1, 8, 8, 8);
            vmul(im,  x0, vExp, rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(tmp, x1, x1,   rep1, 1, 1, 1, 8, 8, 8);
            vmla(re,  x1, vExp, rep1, 1, 1, 1, 8, 8, 8);
            vmul(inv, x1, uExp, rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(im,  im, inv, rep1, 1, 1, 1, 8, 8, 8);
            vdiv(den, UbPtr<float>(0x2E100U), tmp, rep1, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(re,  re, den, rep1, 1, 1, 1, 8, 8, 8);
            vmul(im,  im, den, rep1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        InterleaveComplex(ubO[s], re, im, scr, rep1);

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
            LoadRows2D<8U>(ubMat[s], gmMat + static_cast<uint64_t>(rStart + nr0) * outM * 2ULL, nextR, outM, rowPitch);
            LoadBytes(ubColRaw[s], gmCol + static_cast<uint64_t>(rStart + nr0) * 2ULL, nextR * 8U);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        }
    }
}

// ============================================================================
// 4. Complex64 ColOneTileRows (ALL M = 257..4096 via 16KB 3-in/2-out Preload1StepVA!)
//    Zero inner-loop set_va_reg_sb for BOTH M <= 2048 AND M = 2049..4096 (e.g. 4096x4096 ColB/ColA)!
// ============================================================================
template <bool IsColB>
__aicore__ inline void RunC64_ColOneTileRows(
    const __gm__ float *gmMat, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM) {
    constexpr uint32_t SCALAR_BATCH = 256U;
    __ubuf__ float *ubIn[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2]  = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    vector_dup(UbPtr<float>(0x1E800U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    bool twoHalf = (outM > 2048U);
    uint32_t remM = twoHalf ? (outM - 2048U) : outM;
    uint16_t blks0 = twoHalf ? 512U : static_cast<uint16_t>((outM + 3U) >> 2U);
    uint16_t blks1 = static_cast<uint16_t>((remM + 3U) >> 2U);
    uint8_t  rep0  = twoHalf ? 32U : static_cast<uint8_t>((outM + 63U) >> 6);
    uint8_t  rep1H = static_cast<uint8_t>((remM + 63U) >> 6);

    for (uint32_t rb = 0U; rb < rCnt; rb += SCALAR_BATCH) {
        uint32_t bCnt = (rb + SCALAR_BATCH <= rCnt) ? SCALAR_BATCH : (rCnt - rb);
        uint8_t repB = static_cast<uint8_t>((bCnt + 63U) >> 6);
        LoadBytes(UbPtr<float>(0x1D000U), gmCol + static_cast<uint64_t>(rStart + rb) * 2ULL, bCnt * 8U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        SplitComplexNatural(UbPtr<float>(0x1D800U), UbPtr<float>(0x1DC00U), UbPtr<float>(0x1D000U), UbPtr<float>(0x18200U), repB);
        pipe_barrier(PIPE_V);
        if constexpr (IsColB) {
            vmul(UbPtr<float>(0x1E000U), UbPtr<float>(0x1D800U), UbPtr<float>(0x1D800U), repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x1E000U), UbPtr<float>(0x1DC00U), UbPtr<float>(0x1DC00U), repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(UbPtr<float>(0x1E400U), UbPtr<float>(0x1E800U), UbPtr<float>(0x1E000U), repB, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x1D800U), UbPtr<float>(0x1D800U), UbPtr<float>(0x1E400U), repB, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x1DC00U), UbPtr<float>(0x1DC00U), UbPtr<float>(0x1E400U), repB, 1, 1, 1, 8, 8, 8);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID3);
        Preload1StepVA(UbPtr<float>(0x10100U), UbPtr<float>(0x12100U), UbPtr<float>(0x18200U), UbPtr<float>(0x28000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));
        wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

        uint32_t totalTiles = twoHalf ? (bCnt << 1U) : bCnt;
        uint32_t preN = (totalTiles < 3U) ? totalTiles : 3U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t rIdx = twoHalf ? (p >> 1U) : p;
            uint32_t col  = (twoHalf && (p & 1U)) ? 2048U : 0U;
            uint32_t cur  = twoHalf ? ((p & 1U) ? remM : 2048U) : outM;
            LoadBytes(ubIn[p], gmMat + (static_cast<uint64_t>(rStart + rb + rIdx) * outM + col) * 2ULL, cur * 8U);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
        }

        uint32_t sx = 0U;
        for (uint32_t t = 0U; t < totalTiles; ++t) {
            event_t evX = static_cast<event_t>(sx);
            uint32_t so = t & 1U;
            event_t evO = static_cast<event_t>(so);
            uint32_t rIdx = twoHalf ? (t >> 1U) : t;
            uint32_t h    = twoHalf ? (t & 1U) : 0U;
            uint32_t col  = h ? 2048U : 0U;
            uint32_t cur  = twoHalf ? (h ? remM : 2048U) : outM;
            uint16_t curBlks = h ? blks1 : blks0;
            uint8_t  rep1    = h ? rep1H : rep0;
            float s0 = *(UbPtr<float>(0x1D800U) + rIdx);
            float s1 = *(UbPtr<float>(0x1DC00U) + rIdx);

            wait_flag(PIPE_MTE2, PIPE_V, evX);
            copy_ubuf_to_ubuf(UbPtr<float>(0x18200U), ubIn[sx], 0, 1U, curBlks, 0U, 0U);
            if (t + 3U < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, evX);
            }
            pipe_barrier(PIPE_V);
            scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
            pipe_barrier(PIPE_V);

            if constexpr (IsColB) {
                vmuls(UbPtr<float>(0x0C000U), UbPtr<float>(0x10100U), s0, rep1, 1, 1, 8, 8);
                vmuls(UbPtr<float>(0x0E000U), UbPtr<float>(0x12100U), s0, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vaxpy(UbPtr<float>(0x0C000U), UbPtr<float>(0x12100U), s1,  rep1, 1, 1, 8, 8);
                vaxpy(UbPtr<float>(0x0E000U), UbPtr<float>(0x10100U), -s1, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x10100U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
                vmuls(UbPtr<float>(0x0C000U), UbPtr<float>(0x10100U), s0, rep1, 1, 1, 8, 8);
                vmuls(UbPtr<float>(0x0E000U), UbPtr<float>(0x10100U), s1, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(UbPtr<float>(0x14100U), UbPtr<float>(0x12100U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
                vaxpy(UbPtr<float>(0x0C000U), UbPtr<float>(0x12100U), s1,  rep1, 1, 1, 8, 8);
                vaxpy(UbPtr<float>(0x0E000U), UbPtr<float>(0x12100U), -s0, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vdiv(UbPtr<float>(0x16100U), UbPtr<float>(0x1E800U), UbPtr<float>(0x14100U), rep1, 1, 0, 1, 8, 0, 8);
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
            copy_ubuf_to_ubuf(ubO[so], UbPtr<float>(0x28000U), 0, 1U, curBlks, 0U, 0U);

            set_flag(PIPE_V, PIPE_MTE3, evO);
            wait_flag(PIPE_V, PIPE_MTE3, evO);
            StoreBytes(gmO + (static_cast<uint64_t>(rStart + rb + rIdx) * outM + col) * 2ULL, ubO[so], cur * 8U);
            if (t + 2U < totalTiles) {
                set_flag(PIPE_MTE3, PIPE_V, evO);
            }
            if (t + 3U < totalTiles) {
                wait_flag(PIPE_V, PIPE_MTE2, evX);
                uint32_t nt   = t + 3U;
                uint32_t nr   = twoHalf ? (nt >> 1U) : nt;
                uint32_t nh   = twoHalf ? (nt & 1U) : 0U;
                uint32_t ncol = nh ? 2048U : 0U;
                uint32_t ncur = twoHalf ? (nh ? remM : 2048U) : outM;
                LoadBytes(ubIn[sx], gmMat + (static_cast<uint64_t>(rStart + rb + nr) * outM + ncol) * 2ULL, ncur * 8U);
                set_flag(PIPE_MTE2, PIPE_V, evX);
            }
            if (++sx == 3U) {
                sx = 0U;
            }
        }
        if (rb + SCALAR_BATCH < rCnt) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
}

template <bool IsColB>
__aicore__ inline void RunC64_ColLargeM(
    const __gm__ float *gmMat, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t cStart, uint32_t cEnd) {
    constexpr uint32_t TILE_C = 2048U;
    constexpr uint32_t SCALAR_BATCH = 256U;

    __ubuf__ float *ubIn[3] = {UbPtr<float>(0x00000U), UbPtr<float>(0x04000U), UbPtr<float>(0x08000U)};
    __ubuf__ float *ubO[2]  = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};

    vector_dup(UbPtr<float>(0x1E800U), 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    uint32_t cSpan = cEnd - cStart;
    uint32_t nColTiles = (cSpan + TILE_C - 1U) >> 11U;
    uint32_t lastCur = cSpan - ((nColTiles - 1U) << 11U);
    uint16_t lastBlks = static_cast<uint16_t>((lastCur + 3U) >> 2U);
    uint8_t  lastRep  = static_cast<uint8_t>((lastCur + 63U) >> 6U);

    for (uint32_t rb = 0U; rb < rCnt; rb += SCALAR_BATCH) {
        uint32_t bCnt = (rb + SCALAR_BATCH <= rCnt) ? SCALAR_BATCH : (rCnt - rb);
        if constexpr (IsColB) {
            uint8_t repB = static_cast<uint8_t>((bCnt + 63U) >> 6);
            uint8_t repB2 = static_cast<uint8_t>(static_cast<uint32_t>(repB) << 1U);
            LoadBytes(UbPtr<float>(0x1D000U), gmCol + static_cast<uint64_t>(rStart + rb) * 2ULL, bCnt * 8U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            vreducev2(UbPtr<uint32_t>(0x1D800U), UbPtr<uint32_t>(0x1D000U), UbPtr<uint32_t>(0x18200U), repB2, 1U, 1U, 8U, 0U);
            vreducev2(UbPtr<uint32_t>(0x1DC00U), UbPtr<uint32_t>(0x1D000U), UbPtr<uint32_t>(0x18200U), repB2, 1U, 2U, 8U, 0U);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x1E000U), UbPtr<float>(0x1D800U), UbPtr<float>(0x1D800U), repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(UbPtr<float>(0x1E000U), UbPtr<float>(0x1DC00U), UbPtr<float>(0x1DC00U), repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(UbPtr<float>(0x1E400U), UbPtr<float>(0x1E800U), UbPtr<float>(0x1E000U), repB, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(UbPtr<float>(0x1D800U), UbPtr<float>(0x1D800U), UbPtr<float>(0x1E400U), repB, 1, 1, 1, 8, 8, 8);
            vmul(UbPtr<float>(0x1DC00U), UbPtr<float>(0x1DC00U), UbPtr<float>(0x1E400U), repB, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_S, EVENT_ID3);
            Preload1StepVA(UbPtr<float>(0x10100U), UbPtr<float>(0x12100U), UbPtr<float>(0x18200U), UbPtr<float>(0x28000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));
            wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
        } else {
            Preload1StepVA(UbPtr<float>(0x10100U), UbPtr<float>(0x12100U), UbPtr<float>(0x18200U), UbPtr<float>(0x28000U), UbPtr<float>(0x0C000U), UbPtr<float>(0x0E000U));
        }

        uint32_t totalTiles = bCnt * nColTiles;
        uint32_t preN = (totalTiles < 3U) ? totalTiles : 3U;
        uint32_t ldR = 0U, ldC = 0U;
        for (uint32_t p = 0U; p < preN; ++p) {
            uint32_t colOff = ldC << 11U;
            uint32_t cur = (ldC + 1U < nColTiles) ? TILE_C : lastCur;
            LoadBytes(ubIn[p], gmMat + (static_cast<uint64_t>(rStart + rb + ldR) * outM + cStart + colOff) * 2ULL, cur * 8U);
            set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(p));
            if (++ldC == nColTiles) {
                ldC = 0U;
                ++ldR;
            }
        }

        uint32_t sx = 0U, rIdx = 0U, cIdx = 0U;
        for (uint32_t t = 0U; t < totalTiles; ++t) {
            event_t evX = static_cast<event_t>(sx);
            uint32_t so = t & 1U;
            event_t evO = static_cast<event_t>(so);
            bool isLastC = (cIdx + 1U == nColTiles);
            uint32_t colOff  = cIdx << 11U;
            uint32_t cur     = isLastC ? lastCur : TILE_C;
            uint16_t curBlks = isLastC ? lastBlks : 512U;
            uint8_t  rep1    = isLastC ? lastRep : 32U;

            float s0, s1;
            if constexpr (IsColB) {
                s0 = *(UbPtr<float>(0x1D800U) + rIdx);
                s1 = *(UbPtr<float>(0x1DC00U) + rIdx);
            } else {
                const __gm__ float *colGm = gmCol + static_cast<uint64_t>(rStart + rb + rIdx) * 2ULL;
                s0 = colGm[0];
                s1 = colGm[1];
            }

            wait_flag(PIPE_MTE2, PIPE_V, evX);
            copy_ubuf_to_ubuf(UbPtr<float>(0x18200U), ubIn[sx], 0, 1U, curBlks, 0U, 0U);
            if (t + 3U < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, evX);
            }
            pipe_barrier(PIPE_V);
            scatter_vnchwconv_b32(VA0, VA2, rep1, (rep1 == 1U) ? 0U : 8U, (rep1 == 1U) ? 0U : 16U);
            pipe_barrier(PIPE_V);

            if constexpr (IsColB) {
                vmuls(UbPtr<float>(0x0C000U), UbPtr<float>(0x10100U), s0, rep1, 1, 1, 8, 8);
                vmuls(UbPtr<float>(0x0E000U), UbPtr<float>(0x12100U), s0, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vaxpy(UbPtr<float>(0x0C000U), UbPtr<float>(0x12100U), s1,  rep1, 1, 1, 8, 8);
                vaxpy(UbPtr<float>(0x0E000U), UbPtr<float>(0x10100U), -s1, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                vmul(UbPtr<float>(0x14100U), UbPtr<float>(0x10100U), UbPtr<float>(0x10100U), rep1, 1, 1, 1, 8, 8, 8);
                vmuls(UbPtr<float>(0x0C000U), UbPtr<float>(0x10100U), s0, rep1, 1, 1, 8, 8);
                vmuls(UbPtr<float>(0x0E000U), UbPtr<float>(0x10100U), s1, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(UbPtr<float>(0x14100U), UbPtr<float>(0x12100U), UbPtr<float>(0x12100U), rep1, 1, 1, 1, 8, 8, 8);
                vaxpy(UbPtr<float>(0x0C000U), UbPtr<float>(0x12100U), s1,  rep1, 1, 1, 8, 8);
                vaxpy(UbPtr<float>(0x0E000U), UbPtr<float>(0x12100U), -s0, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vdiv(UbPtr<float>(0x16100U), UbPtr<float>(0x1E800U), UbPtr<float>(0x14100U), rep1, 1, 0, 1, 8, 0, 8);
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
            copy_ubuf_to_ubuf(ubO[so], UbPtr<float>(0x28000U), 0, 1U, curBlks, 0U, 0U);

            set_flag(PIPE_V, PIPE_MTE3, evO);
            wait_flag(PIPE_V, PIPE_MTE3, evO);
            StoreBytes(gmO + (static_cast<uint64_t>(rStart + rb + rIdx) * outM + cStart + colOff) * 2ULL, ubO[so], cur * 8U);
            if (t + 2U < totalTiles) {
                set_flag(PIPE_MTE3, PIPE_V, evO);
            }
            if (t + 3U < totalTiles) {
                wait_flag(PIPE_V, PIPE_MTE2, evX);
                uint32_t ncolOff = ldC << 11U;
                uint32_t ncur = (ldC + 1U < nColTiles) ? TILE_C : lastCur;
                LoadBytes(ubIn[sx], gmMat + (static_cast<uint64_t>(rStart + rb + ldR) * outM + cStart + ncolOff) * 2ULL, ncur * 8U);
                set_flag(PIPE_MTE2, PIPE_V, evX);
                if (++ldC == nColTiles) {
                    ldC = 0U;
                    ++ldR;
                }
            }
            if (++cIdx == nColTiles) {
                cIdx = 0U;
                ++rIdx;
            }
            if (++sx == 3U) {
                sx = 0U;
            }
        }
        if (rb + SCALAR_BATCH < rCnt) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
}

template <bool IsOuterAB>
__aicore__ inline void RunC64_OuterLargeM(
    const __gm__ float *gmHoriz, const __gm__ float *gmCol, __gm__ float *gmO,
    uint32_t rStart, uint32_t rCnt, uint32_t outM, uint32_t cStart, uint32_t cEnd) {
    constexpr uint32_t TILE_C = 2048U;

    __ubuf__ float *ubH0   = UbPtr<float>(0x00000U);  // 16KB MB0
    __ubuf__ float *ubH1   = UbPtr<float>(0x04100U);  // 16KB MB0 (%512==256)
    __ubuf__ float *uExp   = UbPtr<float>(0x08200U);  // 8KB  MB0 (up to 256*8 floats)
    __ubuf__ float *vExp   = UbPtr<float>(0x0A200U);  // 8KB  MB0
    __ubuf__ float *one8   = UbPtr<float>(0x0E100U);
    __ubuf__ float *tmp    = UbPtr<float>(0x10000U);
    __ubuf__ float *negTmp = UbPtr<float>(0x12000U);
    __ubuf__ float *x0     = UbPtr<float>(0x18000U);
    __ubuf__ float *x1     = UbPtr<float>(0x1A000U);
    __ubuf__ float *den    = UbPtr<float>(0x1C100U);
    __ubuf__ float *ubO[2] = {UbPtr<float>(0x20000U), UbPtr<float>(0x24000U)};
    __ubuf__ float *uBuf   = UbPtr<float>(0x29000U);
    __ubuf__ float *vBuf   = UbPtr<float>(0x2A000U);

    vector_dup(one8, 1.0f, 1U, 1U, 1U, 8U, 0U);
    pipe_barrier(PIPE_V);

    constexpr uint32_t ROW_BLK = 256U;
    for (uint32_t rbOut = 0U; rbOut < rCnt; rbOut += ROW_BLK) {
        uint32_t bRows = (rbOut + ROW_BLK <= rCnt) ? ROW_BLK : (rCnt - rbOut);
        if constexpr (!IsOuterAB) {
            uint8_t repB = static_cast<uint8_t>((bRows + 63U) >> 6);
            uint8_t repB2 = static_cast<uint8_t>(static_cast<uint32_t>(repB) << 1U);
            LoadBytes(UbPtr<float>(0x28000U), gmCol + static_cast<uint64_t>(rStart + rbOut) * 2ULL, bRows * 8U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(uBuf), UbPtr<uint32_t>(0x28000U), UbPtr<uint32_t>(0x14000U), repB2, 1U, 1U, 8U, 0U);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(vBuf), UbPtr<uint32_t>(0x28000U), UbPtr<uint32_t>(0x14000U), repB2, 1U, 2U, 8U, 0U);
            pipe_barrier(PIPE_V);
            vmul(tmp, uBuf, uBuf, repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmla(tmp, vBuf, vBuf, repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vdiv(den, one8, tmp, repB, 1, 0, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vmul(uBuf, uBuf, den, repB, 1, 1, 1, 8, 8, 8);
            vmul(vBuf, vBuf, den, repB, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            ExpandScalarsB32(uExp, uBuf, bRows, 1U);
            ExpandScalarsB32(vExp, vBuf, bRows, 1U);
        }

        for (uint32_t col = cStart; col < cEnd; col += TILE_C) {
            uint32_t cur = (col + TILE_C <= cEnd) ? TILE_C : (cEnd - col);
            uint32_t bytes = cur * 8U;
            uint8_t rep1 = static_cast<uint8_t>((cur + 63U) >> 6);
            uint8_t rep2 = static_cast<uint8_t>((cur * 2U + 63U) >> 6);

            __ubuf__ float *hLoadDst = IsOuterAB ? UbPtr<float>(0x14000U) : ubH0;
            if ((cur & 63U) != 0U) {
                vector_dup(hLoadDst + (static_cast<uint32_t>(rep1 - 1U) << 7U), 1.0f, 2U, 1U, 1U, 8U, 8U);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            }
            LoadBytes(hLoadDst, gmHoriz + col * 2ULL, bytes);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            SplitComplex1Step(x0, x1, hLoadDst, rep1);
            pipe_barrier(PIPE_V);

            if constexpr (IsOuterAB) {
                vmul(tmp, x0, x0, rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmla(tmp, x1, x1, rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vdiv(den, one8, tmp, rep1, 1, 0, 1, 8, 0, 8);
                pipe_barrier(PIPE_V);
                vmul(x0, x0, den, rep1, 1, 1, 1, 8, 8, 8);
                vmul(x1, x1, den, rep1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmuls(negTmp, x1, -1.0f, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                MergeComplex1Step(ubH0, x0, negTmp, rep1);
                MergeComplex1Step(ubH1, x1, x0, rep1);
                pipe_barrier(PIPE_V);
            } else {
                vmuls(negTmp, x0, -1.0f, rep1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                MergeComplex1Step(ubH1, x1, negTmp, rep1);
                pipe_barrier(PIPE_V);
            }

            const __gm__ float *colGm = gmCol + static_cast<uint64_t>(rStart + rbOut) * 2ULL;
            for (uint32_t i = 0U; i < bRows; ++i) {
                uint32_t s = i & 1U;
                event_t ev = static_cast<event_t>(s);
                if (i >= 2U) {
                    wait_flag(PIPE_MTE3, PIPE_V, ev);
                }
                if constexpr (IsOuterAB) {
                    float k0 = colGm[i * 2ULL];
                    float k1 = colGm[i * 2ULL + 1ULL];
                    vmuls(ubO[s], ubH0, k0, rep2, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vaxpy(ubO[s], ubH1, k1, rep2, 1, 1, 8, 8);
                } else {
                    vmul(ubO[s], ubH0, uExp + (i << 3U), rep2, 1, 1, 0, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                    vmla(ubO[s], ubH1, vExp + (i << 3U), rep2, 1, 1, 0, 8, 8, 0);
                }
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                StoreBytes(gmO + (static_cast<uint64_t>(rStart + rbOut + i) * outM + col) * 2ULL, ubO[s], bytes);
                if (i + 2U < bRows) {
                    set_flag(PIPE_MTE3, PIPE_V, ev);
                }
            }
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
}

template <uint32_t K>
__aicore__ inline void RunC64ColOuter_Key(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, const ComplexDivTilingData &td) {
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
    if ((td.flags & CDIV_FLAG_PARTIAL_BYPASS_O) != 0U && coreIdx < (td.flags >> 8U)) {
        gmO = L2CacheAlter<float, CacheRwMode::WRITE>(gmO, CacheMode::CACHE_MODE_DISABLE);
    }

    if constexpr (K == 33U || K == 34U || K == 45U || K == 46U) {
        uint32_t cStart = static_cast<uint32_t>(myStart << 2U);
        if (cStart >= td.outM) {
            return;
        }
        uint32_t cSpan = static_cast<uint32_t>(myUnits << 2U);
        uint32_t cEnd = (cStart + cSpan <= td.outM) ? (cStart + cSpan) : td.outM;
        if constexpr (K == 33U) {
            RunC64_ColLargeM<true>(gmA, gmB, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else if constexpr (K == 34U) {
            RunC64_ColLargeM<false>(gmB, gmA, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else if constexpr (K == 45U) {
            RunC64_OuterLargeM<true>(gmB, gmA, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        } else {
            RunC64_OuterLargeM<false>(gmA, gmB, gmO, 0U, td.outN, td.outM, cStart, cEnd);
        }
    } else if constexpr (K == 27U || K == 28U) {
        uint32_t rowGroup = td.colChunkShift;
        uint32_t rStart = static_cast<uint32_t>(myStart) * rowGroup;
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits) * rowGroup;
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 27U) {
            RunC64_TallUnaligned1D<true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        } else {
            RunC64_TallUnaligned1D<false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowsPerTile, nTiles, rowGroup, td.colChunkElems);
        }
    } else {
        uint32_t rStart = static_cast<uint32_t>(myStart);
        if (rStart >= td.outN) {
            return;
        }
        uint32_t rSpan = static_cast<uint32_t>(myUnits);
        uint32_t rCnt = (rStart + rSpan <= td.outN) ? rSpan : (td.outN - rStart);
        uint32_t nTiles = (coreIdx < td.remUnits) ? td.nTiles1 : td.nTiles0;
        if constexpr (K == 23U) {
            RunC64_ColSmallM2D<true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 24U) {
            RunC64_ColSmallM2D<false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 25U) {
            RunC64_ColMod64Pitch<true>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 26U) {
            RunC64_ColMod64Pitch<false>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile, nTiles);
        } else if constexpr (K == 29U) {
            RunC64_ColOneTileRows<true>(gmA, gmB, gmO, rStart, rCnt, td.outM);
        } else if constexpr (K == 30U) {
            RunC64_ColOneTileRows<false>(gmB, gmA, gmO, rStart, rCnt, td.outM);
        } else if constexpr (K == 31U) {
            RunC64_ColLargeM<true>(gmA, gmB, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 32U) {
            RunC64_ColLargeM<false>(gmB, gmA, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 35U) {
            RunC64_OuterFast<true, 0U>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 36U) {
            RunC64_OuterFast<false, 0U>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 37U) {
            RunC64_OuterFast<true, 1U>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 38U) {
            RunC64_OuterFast<false, 1U>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 39U) {
            RunC64_OuterFast<true, 2U>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 40U) {
            RunC64_OuterFast<false, 2U>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems, td.rowsPerTile);
        } else if constexpr (K == 41U) {
            RunC64_OuterFast4K<true>(gmB, gmA, gmO, rStart, rCnt, td.outM, td.rowPitchElems);
        } else if constexpr (K == 42U) {
            RunC64_OuterFast4K<false>(gmA, gmB, gmO, rStart, rCnt, td.outM, td.rowPitchElems);
        } else if constexpr (K == 43U) {
            RunC64_OuterLargeM<true>(gmB, gmA, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        } else if constexpr (K == 44U) {
            RunC64_OuterLargeM<false>(gmA, gmB, gmO, rStart, rCnt, td.outM, 0U, td.outM);
        }
    }
}

}  // namespace ComplexDivColOuter
