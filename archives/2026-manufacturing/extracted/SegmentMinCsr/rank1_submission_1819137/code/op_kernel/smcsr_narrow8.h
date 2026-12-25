#pragma once

#include "smcsr_common.h"

namespace smcsr {

class Narrow8Kernel : private Narrow8Layout {
    static constexpr uint32_t FLAG_LEFT = 1U << 31;
    static constexpr uint32_t FLAG_RIGHT = 1U << 30;
    static constexpr uint32_t FLAG_SHORT = 1U << 29;
    static constexpr uint32_t ROW_MASK = 0xffffU;

    __ubuf__ uint32_t* cmpAddrPtr[3] = {};

    __aicore__ static inline uint32_t TableOffset(uint32_t count, uint32_t level, uint32_t width) {
        return level * (count + 1U) + 1U - width;
    }

    __aicore__ static inline uint32_t UbOff(const __ubuf__ void* p) {
        return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
    }

    __aicore__ static inline void CopyRow32(__ubuf__ float* dst, const __ubuf__ float* src) {
        copy_ubuf_to_ubuf((__ubuf__ void*)dst, (__ubuf__ void*)const_cast<__ubuf__ float*>(src), 0, 1, 1, 0, 0);
    }

    __aicore__ static inline void Mask64() {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ static inline void Mask128() {
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ inline void BindCmpMask(uint32_t slot) {
        set_cmpmask(cmpAddrPtr[slot]);
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline void IssueCoarseSlabLoad(__ubuf__ float* dst, const __gm__ float* xGm,
                                                      uint32_t blk, uint32_t endCoarse, uint32_t edges,
                                                      event_t evt) {
        constexpr uint32_t slabCoarse = 4U;
        const uint32_t groups = endCoarse - blk < slabCoarse ? endCoarse - blk : slabCoarse;
        const uint32_t pos = blk * coarseRows;
        const uint32_t totalRows = groups * coarseRows;
        const uint32_t validRows = edges - pos < totalRows ? edges - pos : totalRows;
        copy_gm_to_ubuf(dst, const_cast<__gm__ float*>(xGm + static_cast<uint64_t>(pos) * COLS),
                        0, 1, static_cast<uint16_t>(validRows), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, evt);
    }

    __aicore__ inline void PublishFine32AndCoarse256(const __gm__ float* xGm, __gm__ float* gmCoarse,
                                                     __gm__ float* gmFine, uint32_t edges, uint32_t groups,
                                                     uint32_t coarseM, uint32_t fineM,
                                                     uint32_t firstCoarse, uint32_t endCoarse,
                                                     __ubuf__ uint8_t* mask, __ubuf__ float* workF,
                                                     __ubuf__ int16_t* sent16, float& sentinelF, float& gp1F) {
        constexpr uint32_t slabCoarse = 4U;
        constexpr uint32_t maxFinePkts = 256U, maxCoarsePkts = 32U;

        auto* minTmp = workF + 16384U;
        auto* slabPosF = workF + 35584U;

        // Build rowIdx16, fineBaseVec, sentinelF, gp1F & slabPosF with ZERO soft-float!
        {
            auto* tiPtr = reinterpret_cast<__ubuf__ int32_t*>(minTmp);
            auto* tmpF = minTmp + 64U;
            auto* rowF = minTmp + 128U;
            auto* halfTmp = reinterpret_cast<__ubuf__ half*>(minTmp + 384U);
            auto* base16 = reinterpret_cast<__ubuf__ int16_t*>(minTmp + 512U);
            auto* rowIdx16 = reinterpret_cast<__ubuf__ int16_t*>(workF + 26624U);
            auto* fineBaseVec = workF + 30720U;

            for (int32_t i = 0; i < 32; ++i) tiPtr[i] = i;
            tiPtr[32] = static_cast<int32_t>(edges);
            tiPtr[33] = static_cast<int32_t>(groups + 1U);
            const uint32_t numSlabs = firstCoarse < endCoarse
                ? ((endCoarse - firstCoarse + slabCoarse - 1U) / slabCoarse) : 0U;
            const uint32_t preSlabs = numSlabs < 30U ? numSlabs : 30U;
            for (uint32_t s = 0; s < preSlabs; ++s) {
                tiPtr[34U + s] = static_cast<int32_t>((firstCoarse + s * slabCoarse) * coarseRows);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

            set_mask_norm();
            Mask128();
            vector_dup(sent16, int16_t{32767}, 1, 1, 1, 8, 0);
            Mask64();
            vconv_s322f32(tmpF, tiPtr, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(slabPosF, tmpF, 0.0f, 1, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            if (firstCoarse < endCoarse) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rowF),
                      reinterpret_cast<__ubuf__ uint32_t*>(tmpF), 1, 8, 4);
                pipe_barrier(PIPE_V);
                vmuls(tmpF, tmpF, 32.0f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_f322f16r(halfTmp, rowF, 4, 1, 1, 4, 8);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(fineBaseVec),
                      reinterpret_cast<__ubuf__ uint32_t*>(tmpF), 1, 8, 4);
                pipe_barrier(PIPE_V);
                Mask128();
                vconv_f162s16z(base16, halfTmp, 2, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                Mask64();
                for (uint32_t q = 0; q < 4U; ++q) {
                    vor(rowIdx16 + q * 2048U, base16 + q * 64U, base16 + q * 64U, 32, 1, 1, 1, 4, 0, 0);
                }
                pipe_barrier(PIPE_V);
            }
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            sentinelF = slabPosF[32];
            gp1F = slabPosF[33];
        }

        if (firstCoarse < endCoarse) {
            auto* bank0 = workF;
            auto* bank1 = workF + 8192U;
            auto* minRep = workF + 20480U;
            auto* sel16 = reinterpret_cast<__ubuf__ int16_t*>(workF + 22528U);
            auto* rowIdx16 = reinterpret_cast<__ubuf__ int16_t*>(workF + 26624U);
            auto* fineBaseVec = workF + 30720U;
            auto* fineOut = workF + 30976U;
            auto* coarseOut = workF + 35072U;

            auto* t0 = minTmp;
            auto* t1 = minTmp + 256U;
            auto* t2 = minTmp + 512U;
            auto* t3 = minTmp + 768U;
            auto* s0 = reinterpret_cast<__ubuf__ int16_t*>(minTmp + 1024U);
            auto* s1 = reinterpret_cast<__ubuf__ int16_t*>(minTmp + 1280U);
            auto* tmpF = minTmp + 2048U;

            union { uint32_t bits; float value; } inf;
            inf.bits = 0x7f800000U;

            uint32_t fineFlushStart = firstCoarse * 8U;
            uint32_t coarseFlushStart = firstCoarse;
            uint32_t fineSlot = 0U, coarseSlot = 0U;
            uint32_t curBank = 0U, slabIdx = 0U;

            for (uint32_t blk = firstCoarse; blk < endCoarse; blk += slabCoarse, ++slabIdx) {
                const uint32_t groups = endCoarse - blk < slabCoarse ? endCoarse - blk : slabCoarse;
                const uint32_t nf = groups * 8U;
                const uint32_t pos = blk * coarseRows;
                const uint32_t validRows = edges - pos < 1024U ? edges - pos : 1024U;
                const event_t curEvt = curBank ? EVENT_ID2 : EVENT_ID1;
                const event_t nxtEvt = curBank ? EVENT_ID1 : EVENT_ID2;
                auto* cur = curBank ? bank1 : bank0;
                auto* nxt = curBank ? bank0 : bank1;

                wait_flag(PIPE_MTE2, PIPE_V, curEvt);
                if (blk + slabCoarse < endCoarse) {
                    if (blk > firstCoarse) wait_flag(PIPE_V, PIPE_MTE2, nxtEvt);
                    IssueCoarseSlabLoad(nxt, xGm, blk + slabCoarse, endCoarse, edges, nxtEvt);
                }

                set_mask_norm();
                Mask64();
                if (validRows < 1024U) {
                    const uint32_t remEl = (1024U - validRows) * COLS;
                    const uint32_t fullR = remEl >> 6;
                    const uint32_t tailEl = remEl & 63U;
                    auto* padP = cur + validRows * COLS;
                    if (fullR) vector_dup(padP, inf.value, static_cast<uint8_t>(fullR), 1, 1, 8, 0);
                    if (tailEl) {
                        set_vector_mask(0ULL, (uint64_t{1} << tailEl) - 1ULL);
                        vector_dup(padP + (fullR << 6), inf.value, 1, 1, 1, 8, 0);
                        Mask64();
                    }
                    pipe_barrier(PIPE_V);
                }

                // 32 fine blocks x 32 rows -> 32 fine blocks x 8 rows
                vmin(minTmp,       cur,        cur + 128U, 32, 1, 1, 1, 16, 32, 32);
                vmin(minTmp + 64U, cur + 64U,  cur + 192U, 32, 1, 1, 1, 16, 32, 32);
                pipe_barrier(PIPE_V);
                vmin(minRep, minTmp, minTmp + 64U, 32, 1, 1, 1, 8, 16, 16);
                pipe_barrier(PIPE_V);

                // Cross-block horizontal pack: 32 fine blocks x 8 rows -> compact t0[0..255] in 28 reps!
                vmin(t0, minRep + 0U,  minRep + 32U, 4, 1, 8, 8, 8, 64, 64);
                vmin(t1, minRep + 8U,  minRep + 40U, 4, 1, 8, 8, 8, 64, 64);
                vmin(t2, minRep + 16U, minRep + 48U, 4, 1, 8, 8, 8, 64, 64);
                vmin(t3, minRep + 24U, minRep + 56U, 4, 1, 8, 8, 8, 64, 64);
                pipe_barrier(PIPE_V);
                vmin(t0, t0, t2, 4, 1, 1, 1, 8, 8, 8);
                vmin(t1, t1, t3, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmin(t0, t0, t1, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                // ZERO 96-rep Copy broadcast! Direct src1BlkStride=0, src1RepStride=1 compare!
                vcmpv_eq(mask + 0U,   cur + 0U,   t0, 32, 1, 1, 0, 8, 32, 1);
                vcmpv_eq(mask + 256U, cur + 64U,  t0, 32, 1, 1, 0, 8, 32, 1);
                vcmpv_eq(mask + 512U, cur + 128U, t0, 32, 1, 1, 0, 8, 32, 1);
                vcmpv_eq(mask + 768U, cur + 192U, t0, 32, 1, 1, 0, 8, 32, 1);
                set_flag(PIPE_V, PIPE_MTE2, curEvt);
                pipe_barrier(PIPE_V);

                Mask128();
                vsel(reinterpret_cast<__ubuf__ half*>(sel16),
                     reinterpret_cast<__ubuf__ half*>(rowIdx16),
                     reinterpret_cast<__ubuf__ half*>(sent16),
                     64, 1, 1, 1, 8, 8, 0, uint8_t{2});
                pipe_barrier(PIPE_V);

                vmin(sel16,         sel16,         sel16 + 2048U, 16, 1, 1, 1, 8, 8, 8);
                vmin(sel16 + 4096U, sel16 + 4096U, sel16 + 6144U, 16, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmin(sel16,         sel16,         sel16 + 4096U, 16, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                // Cross-block horizontal int16 pack: 32 fine blocks x 4 blks -> compact s0[0..511] in 12 reps!
                vmin(s0, sel16 + 0U,  sel16 + 32U, 4, 1, 4, 4, 8, 32, 32);
                vmin(s1, sel16 + 16U, sel16 + 48U, 4, 1, 4, 4, 8, 32, 32);
                pipe_barrier(PIPE_V);
                vmin(s0, s0, s1, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                // Full-width 8-rep Cast + 4-rep val copy + 4-rep final Min + 4-rep base offset add!
                Mask64();
                auto* fDst = fineOut + fineSlot * WORDS;
                float posF = slabIdx < 30U ? slabPosF[34U + slabIdx]
                                           : static_cast<float>(static_cast<int32_t>(pos));
                vconv_s162f32(tmpF, s0, 8, 1, 1, 8, 4);
                vadds(fDst, t0, 0.0f, 4, 2, 1, 16, 8);
                vadds(tmpF + 512U, fineBaseVec, posF, 4, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmin(fDst + COLS, tmpF, tmpF + COLS, 4, 2, 2, 2, 16, 16, 16);
                pipe_barrier(PIPE_V);
                vadd(fDst + COLS, fDst + COLS, tmpF + 512U, 4, 2, 2, 1, 16, 16, 8);
                pipe_barrier(PIPE_V);

                // 3-step Coarse fold (32 fine pkts -> 4 coarse pkts)
                __ubuf__ float* cSrc = fDst;
                #pragma unroll(1)
                for (uint32_t s = 0; s < 3U; ++s) {
                    __ubuf__ float* cDst = (s == 2U) ? (coarseOut + coarseSlot * WORDS)
                                                     : ((s == 0U) ? minTmp : (minTmp + 512U));
                    const uint8_t fReps = (s == 0U) ? uint8_t{2} : uint8_t{1};
                    if (s == 2U) set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vcmpv_lt(mask, cSrc + WORDS, cSrc, fReps, 1, 4, 4, 8, 32, 32);
                    pipe_barrier(PIPE_V);
                    vsel(cDst,        cSrc + WORDS,        cSrc,        fReps, 2, 4, 4, 16, 32, 32, uint8_t{2});
                    vsel(cDst + COLS, cSrc + WORDS + COLS, cSrc + COLS, fReps, 2, 4, 4, 16, 32, 32, uint8_t{2});
                    pipe_barrier(PIPE_V);
                    cSrc = cDst;
                }
                Mask64();

                fineSlot += nf;
                coarseSlot += groups;

                if (fineSlot + 32U > maxFinePkts || coarseSlot + slabCoarse > maxCoarsePkts ||
                    blk + groups == endCoarse) {
                    const uint32_t validFine = fineFlushStart < fineM
                        ? (fineM - fineFlushStart < fineSlot ? fineM - fineFlushStart : fineSlot) : 0U;
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    if (validFine) {
                        copy_ubuf_to_gm(gmFine + static_cast<uint64_t>(fineFlushStart) * WORDS, fineOut,
                                        0, 1, static_cast<uint16_t>(validFine * 2U), 0, 0);
                    }
                    copy_ubuf_to_gm(gmCoarse + static_cast<uint64_t>(coarseFlushStart) * WORDS, coarseOut,
                                    0, 1, static_cast<uint16_t>(coarseSlot * 2U), 0, 0);
                    if (blk + groups < endCoarse) {
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    }
                    fineFlushStart += fineSlot;
                    coarseFlushStart += coarseSlot;
                    fineSlot = 0U;
                    coarseSlot = 0U;
                }
                curBank ^= 1U;
            }
            const uint32_t batches = (endCoarse - firstCoarse + slabCoarse - 1U) / slabCoarse;
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            if (batches > 1U) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        }

        // Non-blocking bare-CCE FFTS barrier #1 (flag 14)!
        pipe_barrier(PIPE_MTE3);
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        if (firstCoarse < endCoarse) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }

    __aicore__ inline void Merge3Candidates(__ubuf__ uint8_t* mask, __ubuf__ float* vals, __ubuf__ float* ids,
                                            __ubuf__ float* cand, __ubuf__ float* candIds,
                                            uint32_t sufAddr, uint32_t topAddr, uint32_t preAddr,
                                            __ubuf__ uint32_t* oSuf, __ubuf__ uint32_t* oLo,
                                            __ubuf__ uint32_t* oHi, __ubuf__ uint32_t* oPre,
                                            uint8_t repeats) {
        Mask128();
        vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(vals), oSuf, sufAddr,       8, 1, repeats);
        vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(ids),  oSuf, sufAddr + 32U, 8, 1, repeats);
        pipe_barrier(PIPE_V);
        const uint32_t addrs[3] = {topAddr, topAddr, preAddr};
        __ubuf__ uint32_t* const offs[3] = {oLo, oHi, oPre};
        #pragma unroll(1)
        for (uint32_t s = 0; s < 3U; ++s) {
            Mask128();
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(cand),    offs[s], addrs[s],       8, 1, repeats);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(candIds), offs[s], addrs[s] + 32U, 8, 1, repeats);
            pipe_barrier(PIPE_V);
            Mask64();
            vcmpv_lt(mask, cand, vals, repeats, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsel(vals, cand,    vals, repeats, 1, 1, 1, 8, 8, 8, uint8_t{2});
            vsel(ids,  candIds, ids,  repeats, 1, 1, 1, 8, 8, 8, uint8_t{2});
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void LoadAndBuildGroupIndex(__ubuf__ uint8_t* mask0, __ubuf__ int64_t* ptrs,
                                                  uint32_t rows, __ubuf__ float* pre, __ubuf__ float* suf,
                                                  __ubuf__ float* upper, __ubuf__ float* scratch,
                                                  __ubuf__ uint32_t* failedPtr,
                                                  const __gm__ float* gmCoarse, uint32_t coarseM,
                                                  uint32_t groups, uint32_t paddedM,
                                                  uint32_t sentinelSlot, float sentinelF, float gp1F) {
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;

        const uint32_t vecRows = (rows + ROW - 1U) / ROW * ROW;
        const auto vReps = static_cast<uint8_t>(vecRows >> 6);
        auto* sI32 = reinterpret_cast<__ubuf__ int32_t*>(scratch);
        auto* lower = scratch;
        auto* upperF = scratch + 512U;
        auto* first = sI32 + 1024U;
        auto* last = sI32 + 1536U;
        auto* lo = sI32 + 2048U;
        auto* hi = sI32 + 2560U;
        auto* gFirst = sI32 + 3072U;
        auto* gLast = sI32 + 3584U;
        auto* length = sI32 + 4096U;
        auto* level = sI32 + 4608U;
        auto* power = sI32 + 5120U;
        auto* table = sI32 + 5632U;
        auto* work = scratch + 5632U;
        // NOTE: scratch is 24KB = 6144 floats; work uses 5632..6143 (512 floats). Use mask0+1024 for small 64-i32 const vecs!
        auto* zeroIV = reinterpret_cast<__ubuf__ int32_t*>(mask0 + 1024U);
        auto* oneIV = reinterpret_cast<__ubuf__ int32_t*>(mask0 + 1280U);
        auto* maxCmIV = reinterpret_cast<__ubuf__ int32_t*>(mask0 + 1536U);

        // =========================================================================
        // HIDDEN INSIDE FFTS #1: Pad pre tail + Precompute Part A (ptrs -> length)
        // =========================================================================
        set_mask_norm();
        Mask64();
        const uint32_t padPkts = paddedM + 1U - coarseM;
        {
            const uint32_t padEl = padPkts * WORDS;
            const uint32_t fullR = padEl >> 6;
            const uint32_t tailEl = padEl & 63U;
            auto* pPad = pre + coarseM * WORDS;
            if (fullR) vector_dup(pPad, inf.value, static_cast<uint8_t>(fullR), 1, 1, 8, 0);
            if (tailEl) {
                set_vector_mask(0ULL, (uint64_t{1} << tailEl) - 1ULL);
                vector_dup(pPad + (fullR << 6), inf.value, 1, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFULL);
            vector_dup(pPad + COLS, sentinelF, static_cast<uint8_t>(padPkts), 1, 1, 2, 0);
            Mask64();
        }

        if (rows) {
            // Ensure Phase 1 PIPE_V is 100% done with scratch before scalar writes gFirst[0..7]!
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            // Build rowIdSeq [0..vecRows-1] in gFirst via 0..7 + doubling vadds (zero CreateVecIndex bloat!)
            for (int32_t i = 0; i < 8; ++i) gFirst[i] = i;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            set_vector_mask(0ULL, 0xFFULL);
            vadds(gFirst + 8U, gFirst, int32_t{8}, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(gFirst + 16U, gFirst, int32_t{16}, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadds(gFirst + 32U, gFirst, int32_t{32}, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            Mask64();
            for (uint32_t step = 64U; step < vecRows; step <<= 1) {
                const uint32_t cnt = (vecRows - step < step) ? (vecRows - step) : step;
                vadds(gFirst + step, gFirst, static_cast<int32_t>(step),
                      static_cast<uint8_t>(cnt >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            Mask128();
            vor(reinterpret_cast<__ubuf__ int16_t*>(failedPtr),
                reinterpret_cast<__ubuf__ int16_t*>(gFirst),
                reinterpret_cast<__ubuf__ int16_t*>(gFirst), vReps, 1, 1, 1, 8, 8, 8);
            Mask64();
            vector_dup(zeroIV, int32_t{0}, 1, 1, 1, 8, 0);
            vector_dup(oneIV, int32_t{1}, 1, 1, 1, 8, 0);
            vector_dup(maxCmIV, static_cast<int32_t>(coarseM - 1U), 1, 1, 1, 8, 0);
            if (rows < vecRows) {
                vector_dup(length + (vecRows - 64U), int32_t{0}, 1, 1, 1, 8, 0);
                vector_dup(level + (vecRows - 64U), int32_t{0}, 1, 1, 1, 8, 0);
            }
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(gFirst),
                 reinterpret_cast<__ubuf__ uint32_t*>(gFirst), uint32_t{3}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            const uint32_t ptrAddr = UbOff(ptrs);
            const uint32_t fullR = rows >> 6;
            const uint32_t tailR = rows & 63U;
            if (fullR) {
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(length),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst), ptrAddr, 8U, static_cast<uint8_t>(fullR));
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(level),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst), ptrAddr + 8U, 8U, static_cast<uint8_t>(fullR));
            }
            if (tailR) {
                set_vector_mask(0ULL, (uint64_t{1} << tailR) - 1ULL);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(length + (fullR << 6)),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst + (fullR << 6)), ptrAddr, 8U, 1U);
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(level + (fullR << 6)),
                        reinterpret_cast<__ubuf__ uint32_t*>(gFirst + (fullR << 6)), ptrAddr + 8U, 8U, 1U);
                Mask64();
            }
            pipe_barrier(PIPE_V);

            vconv_s322f32(lower, length, vReps, 1, 1, 8, 8);
            vconv_s322f32(upperF, level, vReps, 1, 1, 8, 8);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(first),
                 reinterpret_cast<__ubuf__ uint32_t*>(length), coarseShift, vReps, 1, 1, 8, 8, false);
            vadds(last, level, int32_t{-1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmin(first, first, maxCmIV, vReps, 1, 1, 1, 8, 8, 0);
            vmax(last, last, zeroIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(last),
                 reinterpret_cast<__ubuf__ uint32_t*>(last), coarseShift, vReps, 1, 1, 8, 8, false);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(gFirst),
                 reinterpret_cast<__ubuf__ uint32_t*>(first), groupShift, vReps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(gLast),
                 reinterpret_cast<__ubuf__ uint32_t*>(last), groupShift, vReps, 1, 1, 8, 8, false);
            vadds(gFirst, gFirst, int32_t{1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmin(gFirst, gFirst, gLast, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(length, gLast, gFirst, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmin(gLast, length, oneIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vmax(length, length, oneIV, vReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
        }

        // Wait FFTS #1 and IMMEDIATELY launch 50KB gmCoarse L2 read!
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag_dev(14);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(pre, const_cast<__gm__ float*>(gmCoarse), 0, 1,
                        static_cast<uint16_t>(coarseM * 2U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        // =========================================================================
        // HIDDEN INSIDE 50KB gmCoarse MTE2: Precompute Part B (log2 -> lo/hi offs)!
        // =========================================================================
        if (rows) {
            const int32_t sentBytes = static_cast<int32_t>(sentinelSlot * packetBytes);
            vconv_s322f32(work, length, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vshr(reinterpret_cast<__ubuf__ uint32_t*>(level),
                 reinterpret_cast<__ubuf__ uint32_t*>(work), 23U, vReps, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(work),
                 reinterpret_cast<__ubuf__ uint32_t*>(level), 23U, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(level, level, int32_t{-127}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(power, work, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_s322f32(work, level, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(work, work, gp1F, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(table, work, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(table, table, power, vReps, 1, 1, 1, 8, 8, 8);
            vsub(hi, length, power, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(table, table, int32_t{1}, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(lo, table, gFirst, vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(hi, lo, hi, vReps, 1, 1, 1, 8, 8, 8);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(first),
                 reinterpret_cast<__ubuf__ uint32_t*>(first), 6U, vReps, 1, 1, 8, 8);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(last),
                 reinterpret_cast<__ubuf__ uint32_t*>(last), 6U, vReps, 1, 1, 8, 8);
            vsub(gLast, zeroIV, gLast, vReps, 1, 1, 1, 8, 0, 8);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(lo),
                 reinterpret_cast<__ubuf__ uint32_t*>(lo), 6U, vReps, 1, 1, 8, 8);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(hi),
                 reinterpret_cast<__ubuf__ uint32_t*>(hi), 6U, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(lo, lo, -sentBytes, vReps, 1, 1, 8, 8);
            vadds(hi, hi, -sentBytes, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            Mask128();
            vand(reinterpret_cast<__ubuf__ int16_t*>(lo), reinterpret_cast<__ubuf__ int16_t*>(lo),
                 reinterpret_cast<__ubuf__ int16_t*>(gLast), vReps, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(hi), reinterpret_cast<__ubuf__ int16_t*>(hi),
                 reinterpret_cast<__ubuf__ int16_t*>(gLast), vReps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            Mask64();
            vadds(lo, lo, sentBytes, vReps, 1, 1, 8, 8);
            vadds(hi, hi, sentBytes, vReps, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        // Wait for gmCoarse MTE2 (mostly hidden!) -> build pre/suf + upper sparse table
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_ubuf_to_ubuf(suf, pre, 0, 1, static_cast<uint16_t>((paddedM + 1U) * 2U), 0, 0);
        pipe_barrier(PIPE_V);

        auto* mask1 = mask0 + 2048U;
        const auto gReps = static_cast<uint8_t>(groups);

        Mask64();
        vcmpv_lt(mask0, pre + WORDS, pre, gReps, 1, 4, 4, 8, 32, 32);
        pipe_barrier(PIPE_V);
        vsel(pre + WORDS,        pre + WORDS,        pre,        gReps, 4, 4, 4, 32, 32, 32, uint8_t{2});
        vsel(pre + WORDS + COLS, pre + WORDS + COLS, pre + COLS, gReps, 4, 4, 4, 32, 32, 32, uint8_t{2});
        vsel(suf,                suf + WORDS,        suf,        gReps, 4, 4, 4, 32, 32, 32, uint8_t{2});
        vsel(suf + COLS,         suf + WORDS + COLS, suf + COLS, gReps, 4, 4, 4, 32, 32, 32, uint8_t{2});
        pipe_barrier(PIPE_V);

        const auto g2Reps = static_cast<uint8_t>((groups + 1U) >> 1);
        #pragma unroll(1)
        for (uint32_t j = 0; j < 2U; ++j) {
            vcmpv_lt(mask0, pre + (2U + j) * WORDS, pre + WORDS,      g2Reps, 1, 8, 8, 8, 64, 64);
            vcmpv_le(mask1, suf + j * WORDS,        suf + 2U * WORDS, g2Reps, 1, 8, 8, 8, 64, 64);
            pipe_barrier(PIPE_V);
            vsel(pre + (2U + j) * WORDS,        pre + (2U + j) * WORDS,        pre + WORDS,        g2Reps, 8, 8, 8, 64, 64, 64, uint8_t{2});
            vsel(pre + (2U + j) * WORDS + COLS, pre + (2U + j) * WORDS + COLS, pre + WORDS + COLS, g2Reps, 8, 8, 8, 64, 64, 64, uint8_t{2});
            BindCmpMask(2U);
            vsel(suf + j * WORDS,        suf + j * WORDS,        suf + 2U * WORDS,        g2Reps, 8, 8, 8, 64, 64, 64, uint8_t{2});
            vsel(suf + j * WORDS + COLS, suf + j * WORDS + COLS, suf + 2U * WORDS + COLS, g2Reps, 8, 8, 8, 64, 64, 64, uint8_t{2});
            BindCmpMask(0U);
        }

        #pragma unroll(1)
        for (uint32_t half = 4U; half < localGroup; half <<= 1) {
            const auto reps = static_cast<uint8_t>(groups * (localGroup / (2U * half)));
            const uint8_t step = static_cast<uint8_t>(4U * half);
            if (half == 4U) set_vector_mask(0ULL, 0xFFFFFFFFULL);
            else Mask64();
            const uint32_t pR = half * WORDS, pL = (half - 1U) * WORDS;
            vcmpv_lt(mask0, pre + pR, pre + pL, reps, 1, 2, 0, 8, step, step);
            vcmpv_le(mask1, suf,      suf + pR, reps, 1, 2, 0, 8, step, step);
            pipe_barrier(PIPE_V);
            vsel(pre + pR,        pre + pR,        pre + pL,        reps, 2, 2, 0, step, step, step, uint8_t{2});
            vsel(pre + pR + COLS, pre + pR + COLS, pre + pL + COLS, reps, 2, 2, 0, step, step, step, uint8_t{2});
            BindCmpMask(2U);
            vsel(suf,        suf,        suf + pR,        reps, 2, 2, 0, step, step, step, uint8_t{2});
            vsel(suf + COLS, suf + COLS, suf + pR + COLS, reps, 2, 2, 0, step, step, step, uint8_t{2});
            BindCmpMask(0U);
        }
        Mask64();

        // Extract upper[0..groups-1] from suf[g*localGroup] (16 floats/pkt = 2 blks -> mask 0xFFFF)
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(upper, suf, 0.0f, gReps, 1, 1, 2, static_cast<uint8_t>(2U * localGroup));
        pipe_barrier(PIPE_V);
        uint32_t prev = 0U, next = groups;
        for (uint32_t w = 2U; w <= groups; w <<= 1) {
            const uint32_t valid = groups - w + 1U;
            auto* dstU = upper + next * WORDS;
            auto* lftU = upper + prev * WORDS;
            auto* rgtU = upper + (prev + (w >> 1)) * WORDS;
            for (uint32_t done = 0U; done < valid; ) {
                const uint32_t rem = valid - done;
                const uint32_t chunk = (rem >= 8U) ? (rem & ~7U) : rem;
                const uint8_t reps = (chunk >= 8U) ? static_cast<uint8_t>(chunk >> 3) : uint8_t{1};
                const uint32_t off = done * WORDS;
                if (chunk < 8U) set_vector_mask(0ULL, (uint64_t{1} << (chunk * COLS)) - 1ULL);
                else Mask64();
                vcmpv_lt(mask0, rgtU + off, lftU + off, reps, 1, 2, 2, 8, 16, 16);
                pipe_barrier(PIPE_V);
                vsel(dstU + off,        rgtU + off,        lftU + off,        reps, 2, 2, 2, 16, 16, 16, uint8_t{2});
                vsel(dstU + off + COLS, rgtU + off + COLS, lftU + off + COLS, reps, 2, 2, 2, 16, 16, 16, uint8_t{2});
                pipe_barrier(PIPE_V);
                done += chunk;
            }
            prev = next;
            next += valid;
        }
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(upper + next * WORDS,        inf.value, 1, 1, 1, 8, 0);
        vector_dup(upper + next * WORDS + COLS, sentinelF, 1, 1, 1, 8, 0);
        Mask64();
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline uint32_t VectorGroupEnvelopes256(LocalTensor<uint8_t>& ubAnchor, __ubuf__ uint8_t* ub,
                                                       __ubuf__ uint8_t* mask, uint32_t rows, float sentinelF,
                                                       __ubuf__ float* pre, __ubuf__ float* suf,
                                                       __ubuf__ float* upper, __ubuf__ float* out,
                                                       __ubuf__ float* ids, __ubuf__ float* scratch,
                                                       __ubuf__ uint32_t* failedPtr) {
        constexpr uint32_t batch = 128U, plane = batch * COLS;
        constexpr uint32_t maskBytesPerBatch = plane / 8U;
        const uint32_t vecRows = (rows + ROW - 1U) / ROW * ROW;
        const auto vReps = static_cast<uint8_t>(vecRows >> 6);
        auto* sU32 = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
        auto* lower = scratch;
        auto* upperF = scratch + 512U;
        auto* first = sU32 + 1024U;
        auto* last = sU32 + 1536U;
        auto* lo = sU32 + 2048U;
        auto* hi = sU32 + 2560U;
        auto* v1 = scratch + 3072U;
        auto* i1 = scratch + 4096U;
        auto* rowIdSeq = sU32 + 5120U;

        const uint32_t preAddr = UbOff(pre), sufAddr = UbOff(suf), topAddr = UbOff(upper);
        auto* belowEnd = mask + 256U;
        auto* nonempty = mask + 512U;
        auto* batchMisses = mask + 1024U;
        auto* zeroVec = reinterpret_cast<__ubuf__ float*>(mask + 2048U);
        auto* sentVec = reinterpret_cast<__ubuf__ float*>(mask + 2304U);

        Mask128();
        vor(reinterpret_cast<__ubuf__ int16_t*>(rowIdSeq),
            reinterpret_cast<__ubuf__ int16_t*>(failedPtr),
            reinterpret_cast<__ubuf__ int16_t*>(failedPtr), vReps, 1, 1, 1, 8, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ int16_t*>(batchMisses), int16_t{0}, 2, 1, 1, 8, 0);
        Mask64();
        vector_dup(zeroVec, 0.0f,      1, 1, 1, 8, 0);
        vector_dup(sentVec, sentinelF, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        for (uint32_t pos = 0U; pos < rows; pos += batch) {
            const uint32_t n = rows - pos < batch ? rows - pos : batch;
            const auto reps = static_cast<uint8_t>((n + 7U) >> 3);
            auto* oV = out + pos * COLS;
            auto* oI = ids + pos * COLS;

            Merge3Candidates(mask, oV, oI, v1, i1, sufAddr, topAddr, preAddr,
                             first + pos, lo + pos, hi + pos, last + pos, reps);

            Mask64();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(v1),
                  reinterpret_cast<__ubuf__ uint32_t*>(lower + pos), 1, 8, reps);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(i1),
                  reinterpret_cast<__ubuf__ uint32_t*>(upperF + pos), 1, 8, reps);
            pipe_barrier(PIPE_V);
            vcmpv_lt(nonempty, v1, i1, reps, 1, 1, 1, 8, 8, 8);
            vcmpv_ge(mask,     oI, v1, reps, 1, 1, 1, 8, 8, 8);
            vcmpv_lt(belowEnd, oI, i1, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            BindCmpMask(1U);
            vsel(oV, oV, zeroVec, reps, 1, 1, 1, 8, 8, 0, uint8_t{2});
            vsel(oI, oI, sentVec, reps, 1, 1, 1, 8, 8, 0, uint8_t{2});
            auto* bits16 = reinterpret_cast<__ubuf__ int16_t*>(mask);
            auto* misses16 = reinterpret_cast<__ubuf__ int16_t*>(batchMisses + (pos >> 7) * maskBytesPerBatch);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vand(bits16, bits16, reinterpret_cast<__ubuf__ int16_t*>(belowEnd), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vnot(bits16, bits16, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vand(misses16, bits16, reinterpret_cast<__ubuf__ int16_t*>(nonempty), 1, 1, 1, 1, 8, 8, 8);
            BindCmpMask(0U);
        }

        // Vectorized miss compaction via Cast<half,u8> + vcmpv_gt + vreducev2 (ZERO scalar scan!)
        auto* tmpH = reinterpret_cast<__ubuf__ half*>(v1);
        auto* zeroH = reinterpret_cast<__ubuf__ half*>(i1);
        auto* rowMissBit = mask + 256U;
        const uint32_t tmpHOff = UbOff(tmpH) - UbOff(ub);
        const uint32_t colMOff = UbOff(batchMisses) - UbOff(ub);
        Mask128();
        vector_dup(zeroH, static_cast<half>(0.0f), 1, 1, 1, 8, 0);
        auto tmpHT = ubAnchor[tmpHOff].ReinterpretCast<half>();
        auto colMT = ubAnchor[colMOff].ReinterpretCast<uint8_t>();
        Cast(tmpHT, colMT, RoundMode::CAST_NONE, vecRows);
        pipe_barrier(PIPE_V);
        Mask128();
        vcmpv_gt(rowMissBit, tmpH, zeroH, static_cast<uint8_t>(vecRows >> 7), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(rows));
        vreducev2(failedPtr, rowIdSeq, reinterpret_cast<__ubuf__ uint32_t*>(rowMissBit), 1, 1, 0, 8, 0);
        const uint32_t failed = static_cast<uint32_t>(get_rsvd_cnt());
        set_mask_norm();
        Mask64();
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        return failed;
    }

    __aicore__ inline void ResolveCoarseMissesWithFine32(__ubuf__ uint8_t* mask, const __ubuf__ int64_t* ptrAddr,
                                                         uint32_t failed, float sentinelF, uint32_t groups,
                                                         uint32_t paddedM, uint32_t sentinelSlot,
                                                         const __gm__ float* gmCoarse, const __gm__ float* gmFine,
                                                         __ubuf__ float* pre, __ubuf__ float* suf,
                                                         __ubuf__ float* upper, __ubuf__ float* outPtr,
                                                         __ubuf__ float* idsPtr, __ubuf__ float* scratch,
                                                         __ubuf__ uint32_t* failedPtr) {
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;

        const uint32_t preSentB = paddedM * packetBytes;
        const uint32_t uppSentB = sentinelSlot * packetBytes;
        const uint32_t preAddr = UbOff(pre), sufAddr = UbOff(suf), topAddr = UbOff(upper);

        auto* cInV = scratch + 512U;
        auto* cInI = scratch + 576U;
        auto* bPtr = reinterpret_cast<__ubuf__ int32_t*>(scratch + 640U);
        auto* ePtr = bPtr + 8U;
        auto* pSuf = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 704U);
        auto* pLo = pSuf + 8U;
        auto* pHi = pLo + 8U;
        auto* pPre = pHi + 8U;
        auto* slotBuf = scratch + 768U;
        auto* foldTmp = scratch + 2816U;
        auto* vIn = scratch + 3840U;
        auto* iIn = vIn + 64U;
        auto* lv = iIn + 64U;
        auto* li = lv + 64U;
        auto* rv = li + 64U;
        auto* ri = rv + 64U;
        auto* lowVec = ri + 64U;
        auto* highVec = lowVec + 64U;
        auto* lowF = highVec + 64U;
        auto* highF = lowF + 64U;

        auto* leftIn = mask + 256U;
        auto* rightIn = mask + 512U;
        auto* needL = mask + 768U;
        auto* needR = mask + 1024U;

        uint32_t rJ[8], rRow[8], rB[8], rE[8];
        uint32_t rareInL[4], rareCnt[4];
        uint8_t rareOwner[4];

        for (uint32_t off = 0U; off < failed; ) {
            uint32_t n = 0U, rareN = 0U;
            while (off < failed) {
                const uint32_t r = failedPtr[off];
                const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                if ((b >> fineShift) == ((e - 1U) >> fineShift)) {
                    failedPtr[off] = r | FLAG_SHORT;
                    set_vector_mask(0ULL, 0xFFULL);
                    vector_dup(outPtr + r * COLS, inf.value, 1, 1, 1, 8, 0);
                    vector_dup(idsPtr + r * COLS, sentinelF, 1, 1, 1, 8, 0);
                    Mask64();
                    ++off;
                    continue;
                }
                const uint32_t bL = b >> coarseShift, bR = (e - 1U) >> coarseShift;
                bool isRare = false;
                uint32_t sB = preSentB, loB = uppSentB, hiB = uppSentB, pB = preSentB;
                if (bL + 1U < bR) {
                    const uint32_t inL = bL + 1U, inR = bR - 1U;
                    const uint32_t gL = inL >> groupShift, gR = inR >> groupShift;
                    if (gL < gR) {
                        sB = inL * packetBytes;
                        pB = inR * packetBytes;
                        const uint32_t gap = gR - gL - 1U;
                        if (gap) {
                            const uint32_t lvGap = FloorLog(gap);
                            const uint32_t wGap = 1U << lvGap;
                            const uint32_t tbl = TableOffset(groups, lvGap, wGap);
                            loB = (tbl + gL + 1U) * packetBytes;
                            if (gap != wGap) hiB = (tbl + gR - wGap) * packetBytes;
                        }
                    } else if (inL == (gL << groupShift)) {
                        pB = inR * packetBytes;
                    } else if (inR == ((gL << groupShift) + localGroup - 1U)) {
                        sB = inL * packetBytes;
                    } else {
                        isRare = true;
                    }
                }
                const uint32_t needSlots = isRare ? 2U : 1U;
                if (n + rareN + needSlots > 8U) break;
                rJ[n] = off; rRow[n] = r; rB[n] = b; rE[n] = e;
                bPtr[n] = static_cast<int32_t>(b);
                ePtr[n] = static_cast<int32_t>(e);
                pSuf[n] = sB; pLo[n] = loB; pHi[n] = hiB; pPre[n] = pB;
                if (isRare) {
                    rareInL[rareN] = bL + 1U;
                    rareCnt[rareN] = (bR - 1U) - (bL + 1U) + 1U;
                    rareOwner[rareN] = static_cast<uint8_t>(n);
                    ++rareN;
                }
                ++n;
                ++off;
            }
            if (!n) continue;
            for (uint32_t k = n; k < 8U; ++k) {
                bPtr[k] = 0; ePtr[k] = 0;
                pSuf[k] = preSentB; pLo[k] = uppSentB; pHi[k] = uppSentB; pPre[k] = preSentB;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

            Merge3Candidates(mask, cInV, cInI, vIn, iIn, sufAddr, topAddr, preAddr, pSuf, pLo, pHi, pPre, 1);

            const uint32_t totalSlots = n + rareN;
            Mask64();
            vector_dup(slotBuf, inf.value, static_cast<uint8_t>(totalSlots * 4U), 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            vector_dup(slotBuf + COLS, sentinelF, static_cast<uint8_t>(totalSlots * 2U), 2, 1, 16, 0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

            // DRIP-8 split: Left gmFine DMAs (<=8) -> overlap vconv/vbrcb -> Right + Rare DMAs (<=8)!
            for (uint32_t k = 0U; k < n; ++k) {
                const uint32_t b = rB[k], e = rE[k];
                const uint32_t bL = b >> coarseShift, bR = (e - 1U) >> coarseShift;
                const uint32_t fL = b >> fineShift, fR = (e - 1U) >> fineShift;
                const uint32_t lCnt = (bL == bR) ? (fR - fL) : (((bL + 1U) << 3) - fL);
                copy_gm_to_ubuf(slotBuf + k * 16U * WORDS,
                                const_cast<__gm__ float*>(gmFine + static_cast<uint64_t>(fL) * WORDS),
                                0, 1, static_cast<uint16_t>(lCnt * 2U), 0, 0);
            }
            Mask64();
            vconv_s322f32(lowF,  bPtr, 1, 1, 1, 8, 8);
            vconv_s322f32(highF, ePtr, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(lowVec),  reinterpret_cast<__ubuf__ uint32_t*>(lowF),  1, 8, 1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(highVec), reinterpret_cast<__ubuf__ uint32_t*>(highF), 1, 8, 1);
            for (uint32_t k = 0U; k < n; ++k) {
                const uint32_t b = rB[k], e = rE[k];
                const uint32_t bL = b >> coarseShift, bR = (e - 1U) >> coarseShift;
                const uint32_t fR = (e - 1U) >> fineShift;
                const uint32_t rStart = (bL == bR) ? fR : (bR << 3);
                const uint32_t rCnt = (bL == bR) ? 1U : (fR - rStart + 1U);
                copy_gm_to_ubuf(slotBuf + (k * 16U + 16U - rCnt) * WORDS,
                                const_cast<__gm__ float*>(gmFine + static_cast<uint64_t>(rStart) * WORDS),
                                0, 1, static_cast<uint16_t>(rCnt * 2U), 0, 0);
            }
            for (uint32_t q = 0U; q < rareN; ++q) {
                copy_gm_to_ubuf(slotBuf + (n + q) * 16U * WORDS,
                                const_cast<__gm__ float*>(gmCoarse + static_cast<uint64_t>(rareInL[q]) * WORDS),
                                0, 1, static_cast<uint16_t>(rareCnt[q] * 2U), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            pipe_barrier(PIPE_V);

            const auto nReps = static_cast<uint8_t>(n);
            set_vector_mask(0ULL, 0xFFULL);
            vadds(lv, slotBuf,                  0.0f, nReps, 1, 1, 1, 32);
            vadds(li, slotBuf + COLS,           0.0f, nReps, 1, 1, 1, 32);
            vadds(rv, slotBuf + 15U * WORDS,    0.0f, nReps, 1, 1, 1, 32);
            vadds(ri, slotBuf + 15U * WORDS + COLS, 0.0f, nReps, 1, 1, 1, 32);
            pipe_barrier(PIPE_V);
            vector_dup(slotBuf,                      inf.value, nReps, 1, 1, 32, 0);
            vector_dup(slotBuf + COLS,               sentinelF, nReps, 1, 1, 32, 0);
            vector_dup(slotBuf + 15U * WORDS,        inf.value, nReps, 1, 1, 32, 0);
            vector_dup(slotBuf + 15U * WORDS + COLS, sentinelF, nReps, 1, 1, 32, 0);
            pipe_barrier(PIPE_V);

            __ubuf__ float* cSrc = slotBuf;
            __ubuf__ float* cDst = foldTmp;
            uint32_t fReps = totalSlots;
            Mask64();
            #pragma unroll(1)
            for (uint32_t s = 0U; s < 3U; ++s) {
                const auto r8 = static_cast<uint8_t>(fReps);
                vcmpv_lt(mask, cSrc + WORDS, cSrc, r8, 1, 4, 4, 8, 32, 32);
                pipe_barrier(PIPE_V);
                vsel(cDst,        cSrc + WORDS,        cSrc,        r8, 2, 4, 4, 16, 32, 32, uint8_t{2});
                vsel(cDst + COLS, cSrc + WORDS + COLS, cSrc + COLS, r8, 2, 4, 4, 16, 32, 32, uint8_t{2});
                pipe_barrier(PIPE_V);
                __ubuf__ float* swp = cSrc; cSrc = cDst; cDst = swp;
                fReps = (fReps + 1U) >> 1;
            }

            if (rareN) {
                auto* rSrc = foldTmp + n * 2U * WORDS;
                vcmpv_lt(mask, rSrc + WORDS, rSrc, 1, 1, 4, 4, 8, 32, 32);
                pipe_barrier(PIPE_V);
                vsel(slotBuf,        rSrc + WORDS,        rSrc,        1, 2, 4, 4, 16, 32, 32, uint8_t{2});
                vsel(slotBuf + COLS, rSrc + WORDS + COLS, rSrc + COLS, 1, 2, 4, 4, 16, 32, 32, uint8_t{2});
                pipe_barrier(PIPE_V);
                for (uint32_t q = 0U; q < rareN; ++q) {
                    const uint32_t ownerOff = static_cast<uint32_t>(rareOwner[q]) * COLS;
                    CopyRow32(cInV + ownerOff, slotBuf + q * WORDS);
                    CopyRow32(cInI + ownerOff, slotBuf + q * WORDS + COLS);
                }
                pipe_barrier(PIPE_V);
            }

            auto* rFineV = slotBuf + 128U;
            auto* rFineI = slotBuf + 192U;
            set_vector_mask(0ULL, 0xFFULL);
            vadds(vIn,    foldTmp,                0.0f, nReps, 1, 1, 1, 4);
            vadds(iIn,    foldTmp + COLS,         0.0f, nReps, 1, 1, 1, 4);
            vadds(rFineV, foldTmp + WORDS,        0.0f, nReps, 1, 1, 1, 4);
            vadds(rFineI, foldTmp + WORDS + COLS, 0.0f, nReps, 1, 1, 1, 4);
            pipe_barrier(PIPE_V);

            Mask64();
            vcmpv_lt(mask, cInV, vIn, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsel(vIn, cInV, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            vsel(iIn, cInI, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            pipe_barrier(PIPE_V);
            vcmpv_lt(mask, rFineV, vIn, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsel(vIn, rFineV, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            vsel(iIn, rFineI, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            pipe_barrier(PIPE_V);

            auto* pick16 = reinterpret_cast<__ubuf__ int16_t*>(mask);
            auto* left16 = reinterpret_cast<__ubuf__ int16_t*>(leftIn);
            auto* right16 = reinterpret_cast<__ubuf__ int16_t*>(rightIn);
            auto* needL16 = reinterpret_cast<__ubuf__ int16_t*>(needL);
            auto* needR16 = reinterpret_cast<__ubuf__ int16_t*>(needR);

            vcmpv_ge(leftIn,  li, lowVec,  1, 1, 1, 1, 8, 8, 8);
            vcmpv_lt(rightIn, ri, highVec, 1, 1, 1, 1, 8, 8, 8);
            vcmpv_le(mask,    lv, vIn,     1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(pick16, pick16, left16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsel(vIn, lv, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            vsel(iIn, li, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            pipe_barrier(PIPE_V);

            vcmpv_lt(mask, rv, vIn, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(pick16, pick16, right16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsel(vIn, rv, vIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            vsel(iIn, ri, iIn, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
            pipe_barrier(PIPE_V);

            vcmpv_le(needL, lv, vIn, 1, 1, 1, 1, 8, 8, 8);
            vcmpv_lt(needR, rv, vIn, 1, 1, 1, 1, 8, 8, 8);
            vnot(left16,  left16,  1, 1, 1, 8, 8);
            vnot(right16, right16, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vand(needL16, needL16, left16,  1, 1, 1, 1, 8, 8, 8);
            vand(needR16, needR16, right16, 1, 1, 1, 1, 8, 8, 8);
            for (uint32_t k = 0U; k < n; ++k) {
                const uint32_t dstOff = rRow[k] * COLS;
                CopyRow32(outPtr + dstOff, vIn + k * COLS);
                CopyRow32(idsPtr + dstOff, iIn + k * COLS);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t flags = 0U;
                if (needL[k]) flags |= FLAG_LEFT;
                if (needR[k]) flags |= FLAG_RIGHT;
                failedPtr[rJ[k]] = rRow[k] | flags;
            }
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void SweepEdgesCompact32(__ubuf__ uint8_t* mask, const __ubuf__ int64_t* ptrAddr,
                                               uint32_t failed, const __gm__ float* xGm,
                                               __ubuf__ float* outPtr, __ubuf__ float* idsPtr,
                                               const __ubuf__ uint32_t* failedPtr, __ubuf__ float* tailArea) {
        auto* bank0 = tailArea;
        auto* bank1 = tailArea + 256U;
        auto* rowIdx32F = tailArea + 512U;
        auto* edgeIdx = tailArea + 768U;
        auto* bTmpI = reinterpret_cast<__ubuf__ int32_t*>(tailArea + 1024U);
        auto* bTmpF = tailArea + 1088U;
        auto* mEQ = mask + 256U;
        auto* mIdxLT = mask + 512U;
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;

        bool builtIdx = false;
        uint32_t j = 0U;
        uint32_t eR[32], eB[32], eC[32];

        while (j < failed) {
            uint32_t nE = 0U;
            while (j < failed && nE + 2U <= 32U) {
                const uint32_t entry = failedPtr[j++];
                if (!(entry & (FLAG_LEFT | FLAG_RIGHT | FLAG_SHORT))) continue;
                const uint32_t r = entry & ROW_MASK;
                const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                const uint32_t fL = b >> fineShift, fR = (e - 1U) >> fineShift;
                if (entry & FLAG_SHORT) {
                    eR[nE] = r; eB[nE] = b; eC[nE++] = e - b;
                } else {
                    if (entry & FLAG_LEFT) {
                        const uint32_t sp = (fL + 1U) << fineShift;
                        if (sp > b) { eR[nE] = r; eB[nE] = b; eC[nE++] = sp - b; }
                    }
                    if (entry & FLAG_RIGHT) {
                        const uint32_t rs = fR << fineShift;
                        if (e > rs) { eR[nE] = r; eB[nE] = rs; eC[nE++] = e - rs; }
                    }
                }
            }
            if (!nE) break;

            for (uint32_t i = 0U; i < nE; ++i) bTmpI[i] = static_cast<int32_t>(eB[i]);
            if (!builtIdx) {
                for (int32_t i = 0; i < 32; ++i) bTmpI[32 + i] = i;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            Mask64();
            vconv_s322f32(bTmpF, bTmpI, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if (!builtIdx) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rowIdx32F),
                      reinterpret_cast<__ubuf__ uint32_t*>(bTmpF + 32U), 1, 8, 4);
                builtIdx = true;
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

            uint32_t curBank = 0U, infBank = 0U, infIdx = 0U;
            bool hasInflight = false, needWait[2] = {false, false};
            for (uint32_t idx = 0U; idx <= nE; ++idx) {
                const bool hasNew = (idx < nE);
                if (hasNew) {
                    const event_t evt = curBank ? EVENT_ID2 : EVENT_ID1;
                    if (needWait[curBank]) {
                        wait_flag(PIPE_V, PIPE_MTE2, evt);
                        needWait[curBank] = false;
                    }
                    copy_gm_to_ubuf(curBank ? bank1 : bank0,
                                    const_cast<__gm__ float*>(xGm + static_cast<uint64_t>(eB[idx]) * COLS),
                                    0, 1, static_cast<uint16_t>(eC[idx]), 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, evt);
                }

                if (hasInflight) {
                    const event_t evt = infBank ? EVENT_ID2 : EVENT_ID1;
                    auto* cur = infBank ? bank1 : bank0;
                    const uint32_t infR = eR[infIdx], infC = eC[infIdx];
                    float infBF = bTmpF[infIdx];
                    wait_flag(PIPE_MTE2, PIPE_V, evt);
                    const uint32_t p2 = (infC <= 1U) ? 1U : (1U << (FloorLog(infC - 1U) + 1U));
                    if (infC < p2) {
                        const uint32_t remEl = (p2 - infC) * COLS;
                        const uint32_t fullR = remEl >> 6;
                        const uint32_t tailEl = remEl & 63U;
                        auto* padP = cur + infC * COLS;
                        Mask64();
                        if (fullR) vector_dup(padP, inf.value, static_cast<uint8_t>(fullR), 1, 1, 8, 0);
                        if (tailEl) {
                            set_vector_mask(0ULL, (uint64_t{1} << tailEl) - 1ULL);
                            vector_dup(padP + (fullR << 6), inf.value, 1, 1, 1, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                    }
                    Mask64();
                    vadds(edgeIdx, rowIdx32F, infBF, static_cast<uint8_t>((p2 + 7U) >> 3), 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    for (uint32_t span = (p2 >> 1) * COLS; span >= COLS; span >>= 1) {
                        const uint8_t reps = (span >= 64U) ? static_cast<uint8_t>(span >> 6) : uint8_t{1};
                        if (span < 64U) set_vector_mask(0ULL, (uint64_t{1} << span) - 1ULL);
                        else Mask64();
                        vcmpv_lt(mask, cur + span, cur, reps, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vsel(cur,     cur + span,     cur,     reps, 1, 1, 1, 8, 8, 8, uint8_t{2});
                        vsel(edgeIdx, edgeIdx + span, edgeIdx, reps, 1, 1, 1, 8, 8, 8, uint8_t{2});
                        pipe_barrier(PIPE_V);
                    }
                    auto* oV = outPtr + infR * COLS;
                    auto* oI = idsPtr + infR * COLS;
                    set_vector_mask(0ULL, 0xFFULL);
                    vcmpv_lt(mask,   cur,     oV, 1, 1, 1, 1, 8, 8, 8);
                    vcmpv_eq(mEQ,    cur,     oV, 1, 1, 1, 1, 8, 8, 8);
                    vcmpv_lt(mIdxLT, edgeIdx, oI, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    Mask64();
                    auto* mLT16 = reinterpret_cast<__ubuf__ int16_t*>(mask);
                    auto* mEQ16 = reinterpret_cast<__ubuf__ int16_t*>(mEQ);
                    vand(mEQ16, mEQ16, reinterpret_cast<__ubuf__ int16_t*>(mIdxLT), 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vor(mLT16, mLT16, mEQ16, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFULL);
                    vsel(oV, cur,     oV, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                    vsel(oI, edgeIdx, oI, 1, 1, 1, 1, 8, 8, 8, uint8_t{2});
                    Mask64();
                    set_flag(PIPE_V, PIPE_MTE2, evt);
                    pipe_barrier(PIPE_V);
                    needWait[infBank] = true;
                }

                if (hasNew) {
                    infIdx = idx; infBank = curBank;
                    hasInflight = true;
                    curBank ^= 1U;
                } else {
                    hasInflight = false;
                }
            }
            if (needWait[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            if (needWait[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        }
    }

    __aicore__ inline void CommitResults(LocalTensor<uint8_t>& ubAnchor, __ubuf__ uint8_t* ub,
                                         __ubuf__ uint8_t* zMask, uint32_t start, uint32_t rows,
                                         uint32_t usedSummaryRows, const __gm__ float* xGm,
                                         __gm__ float* yGm, __gm__ int64_t* argGm,
                                         __ubuf__ float* vals, __ubuf__ float* ids, __ubuf__ float* tailArea) {
        const uint32_t elements = rows * COLS, offset = start * COLS;
        const uint32_t directory = usedSummaryRows * COLS;
        const uint32_t protectedCount = offset >= directory ? 0U :
            (directory - offset < elements ? directory - offset : elements);
        auto* expanded = reinterpret_cast<__ubuf__ int64_t*>(tailArea);
        if (elements) {
            const uint32_t rounded = (elements + ROW - 1U) / ROW * ROW;
            const auto zReps = static_cast<uint8_t>(rounded >> 6);
            auto* sMask = zMask + 1024U;
            auto* zeroVec = reinterpret_cast<__ubuf__ float*>(zMask + 2048U);
            auto* sentVec = reinterpret_cast<__ubuf__ float*>(zMask + 2304U);
            auto* zMask16 = reinterpret_cast<__ubuf__ int16_t*>(zMask);
            auto* sMask16 = reinterpret_cast<__ubuf__ int16_t*>(sMask);

            set_mask_norm();
            Mask128();
            vector_dup(zMask16, int16_t{0}, 2, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            Mask64();
            vcmpv_eq(zMask, vals, zeroVec, zReps, 1, 1, 1, 8, 8, 0);
            vcmpv_lt(sMask, ids,  sentVec, zReps, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            Mask128();
            vand(zMask16, zMask16, sMask16, 2, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            // Vector-fold 512B zMask into 32B sMask (4 uint64 loads instead of 63!) without clobbering zMask!
            vor(sMask16, zMask16, zMask16 + 128U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            Mask64();
            vor(sMask16, sMask16, sMask16 + 64U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vor(sMask16, sMask16, sMask16 + 32U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFULL);
            vor(sMask16, sMask16, sMask16 + 16U, 1, 1, 1, 1, 8, 8, 8);
            Mask64();
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

            // Overlap Cast(float -> int64) with V_S check!
            const uint32_t expOff = UbOff(expanded) - UbOff(ub);
            const uint32_t idsOff = UbOff(ids) - UbOff(ub);
            auto expT = ubAnchor[expOff].ReinterpretCast<int64_t>();
            auto idsT = ubAnchor[idsOff].ReinterpretCast<float>();
            Cast(expT, idsT, RoundMode::CAST_TRUNC, elements);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const auto* s64 = reinterpret_cast<const __ubuf__ uint64_t*>(sMask);
            const uint64_t anyZero = s64[0] | s64[1] | s64[2] | s64[3];
            if (anyZero) {
                const auto* m64 = reinterpret_cast<const __ubuf__ uint64_t*>(zMask);
                const uint32_t nWords = rounded >> 6;
                const auto* origPtr = reinterpret_cast<const __gm__ uint32_t*>(xGm);
                auto* rawV = reinterpret_cast<__ubuf__ uint32_t*>(vals);
                for (uint32_t w = 0U; w < nWords; ++w) {
                    uint64_t hits = m64[w];
                    const uint32_t base = w << 6;
                    if (elements - base < ROW) hits &= (uint64_t{1} << (elements - base)) - 1ULL;
                    while (hits) {
                        const uint32_t at = base + static_cast<uint32_t>(GetSFFValue<1>(hits));
                        const uint32_t winner = static_cast<uint32_t>(static_cast<int32_t>(ids[at]));
                        rawV[at] = origPtr[winner * COLS + (at & (COLS - 1U))];
                        hits &= hits - 1ULL;
                    }
                }
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            }
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(yGm + offset, vals, 0, 1, static_cast<uint16_t>(elements >> 3), 0, 0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if (elements > protectedCount) {
                copy_ubuf_to_gm(argGm + offset + protectedCount, expanded + protectedCount,
                                0, 1, static_cast<uint16_t>((elements - protectedCount) >> 2), 0, 0);
            }
        }
        // FFTS barrier #2 (flag 8) was ALREADY fired after P3b -> ~0 us wait!
        wait_flag_dev(8);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        if (protectedCount) {
            copy_ubuf_to_gm(argGm + offset, expanded, 0, 1, static_cast<uint16_t>(protectedCount >> 2), 0, 0);
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& data) {
        const uint32_t edges = static_cast<uint32_t>(data.edges);
        const uint32_t totalRows = static_cast<uint32_t>(data.rows);
        const uint32_t coarseM = (edges + coarseRows - 1U) / coarseRows;
        const uint32_t fineM = (edges + fineRows - 1U) / fineRows;
        const uint32_t groups = (coarseM + localGroup - 1U) / localGroup;
        const uint32_t paddedM = ((groups + 1U) & ~1U) * localGroup;
        const uint32_t sentinelSlot = static_cast<uint32_t>(SparseCount(groups));
        const uint32_t upperEntries = sentinelSlot + 1U;
        const uint32_t core = GetBlockIdx(), cores = GetBlockNum();

        const auto* xGm = reinterpret_cast<const __gm__ float*>(src);
        auto* yGm = reinterpret_cast<__gm__ float*>(out);
        const auto* ptrGm = reinterpret_cast<const __gm__ int64_t*>(indptr);
        auto* argGm = reinterpret_cast<__gm__ int64_t*>(argOut);
        auto* scratchBase = reinterpret_cast<__gm__ float*>(argOut);
        auto* gmCoarse = scratchBase;
        auto* gmFine = scratchBase + static_cast<uint64_t>(coarseM) * WORDS;

        constexpr uint32_t rowGroup = ROW / COLS;
        const uint32_t totalGroups = (totalRows + rowGroup - 1U) / rowGroup;
        const uint32_t first = totalGroups * core / cores;
        const uint32_t last = totalGroups * (core + 1U) / cores;
        const uint32_t start = first * rowGroup;
        const uint32_t stop = last * rowGroup < totalRows ? last * rowGroup : totalRows;
        const uint32_t rows = stop - start;
        const uint32_t staged = (last > first ? last - first : 1U) * rowGroup;

        // ZERO TPipe! Direct bare UB pointer via ubAnchor!
        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, ubBudget);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());
        const uint32_t ptrBytes = static_cast<uint32_t>(PointerBytes(rows));
        const uint32_t workBase = static_cast<uint32_t>(Align256(maskBytes + cmpAddrBytes + ptrBytes));
        auto* mask = ub;
        auto* cmpAddr = reinterpret_cast<__ubuf__ uint32_t*>(ub + maskBytes);
        auto* sent16 = reinterpret_cast<__ubuf__ int16_t*>(ub + maskBytes + 256U);
        auto* ptrs = reinterpret_cast<__ubuf__ int64_t*>(ub + maskBytes + cmpAddrBytes);
        auto* workF = reinterpret_cast<__ubuf__ float*>(ub + workBase);

        const uint32_t ptrAligned = rows ? ((rows + 1U) & ~3U) : 0U;
        if (ptrAligned) {
            copy_gm_to_ubuf(ptrs, const_cast<__gm__ int64_t*>(ptrGm + start),
                            0, 1, static_cast<uint16_t>(ptrAligned >> 2), 0, 0);
        }

        const uint32_t firstCoarse = coarseM * core / cores;
        const uint32_t endCoarse = coarseM * (core + 1U) / cores;
        if (firstCoarse < endCoarse) {
            IssueCoarseSlabLoad(workF, xGm, firstCoarse, endCoarse, edges, EVENT_ID1);
        }

        const uint32_t maskBase = UbOff(mask);
        const uint32_t offs[3] = {0U, 512U, 2048U};
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        for (uint32_t s = 0U; s < 3U; ++s) {
            auto* slot = cmpAddr + s * 8U;
            cmpAddrPtr[s] = slot;
            vector_dup(slot, maskBase + offs[s], 1, 1, 1, 8, 0);
        }
        Mask64();
        pipe_barrier(PIPE_V);
        BindCmpMask(0U);

        float sentinelF = 0.0f, gp1F = 0.0f;
        PublishFine32AndCoarse256(xGm, gmCoarse, gmFine, edges, groups, coarseM, fineM,
                                  firstCoarse, endCoarse, mask, workF, sent16, sentinelF, gp1F);

        // Runs IN PARALLEL with FFTS barrier #1!
        if (rows) {
            if (ptrAligned) {
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
            for (uint32_t i = ptrAligned; i <= rows; ++i) ptrs[i] = ptrGm[start + i];
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }

        const uint32_t stagedFloats = static_cast<uint32_t>(Align256(staged * rowBytes) / sizeof(float));
        const uint32_t preFloats = static_cast<uint32_t>(Align256((paddedM + 1U) * packetBytes) / sizeof(float));
        const uint32_t upperFloats = static_cast<uint32_t>(Align256(upperEntries * packetBytes) / sizeof(float));

        uint32_t off = 0U;
        auto* stagedVal = workF + off; off += stagedFloats;
        auto* stagedArg = workF + off; off += stagedFloats;
        auto* failedPtr = reinterpret_cast<__ubuf__ uint32_t*>(workF + off); off += 512U;
        auto* tailArea = workF + off;
        auto* pre = tailArea;
        auto* suf = pre + preFloats;
        auto* upper = suf + preFloats;
        auto* scratch = upper + upperFloats;

        LoadAndBuildGroupIndex(mask, ptrs, rows, pre, suf, upper, scratch, failedPtr, gmCoarse,
                               coarseM, groups, paddedM, sentinelSlot, sentinelF, gp1F);

        uint32_t failed = 0U;
        if (rows) {
            failed = VectorGroupEnvelopes256(ubAnchor, ub, mask, rows, sentinelF, pre, suf, upper,
                                             stagedVal, stagedArg, scratch, failedPtr);
            if (failed) {
                ResolveCoarseMissesWithFine32(mask, ptrs, failed, sentinelF, groups, paddedM, sentinelSlot,
                                              gmCoarse, gmFine, pre, suf, upper, stagedVal, stagedArg,
                                              scratch, failedPtr);
            }
        }
        // All reads of gmCoarse/gmFine are 100% done! Fire non-blocking FFTS barrier #2 (flag 8)!
        pipe_barrier(PIPE_MTE2);
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        if (failed) {
            SweepEdgesCompact32(mask, ptrs, failed, xGm, stagedVal, stagedArg, failedPtr, tailArea);
        }

        CommitResults(ubAnchor, ub, mask, start, rows, static_cast<uint32_t>(data.summaryRows),
                      xGm, yGm, argGm, stagedVal, stagedArg, tailArea);
    }
};

}  // namespace smcsr
