#pragma once

#include "smcsr_common.h"

namespace smcsr {

// 100% Bare-CCE, Zero-TPipe, Zero-copy_ubuf_to_ubuf, <16 KB ELF, 1-Pass 40-Group B=16 Kernel:
// - Direct ubAnchor (zero TPipe/TBuf/GlobalTensor/LocalTensor overhead!) + raw CCE intrinsics (vmin/vcmpv/vsel/vor/vadds/vconv)!
// - Bare-CCE split-phase FFTS barriers #1 (flag 14) & #2 (flag 8) (ffts_cross_core_sync / wait_flag_dev)!
// - Zero copy_ubuf_to_ubuf (~1,050 calls replaced with 1-cycle PIPE_V bit-exact vor)!
// - #pragma unroll(1) on constant-trip loops keeps 3072_mix_aiv strictly < 16 KB (breaks L1 I-Cache cliff)!
// - 1.6 KB L1-cached stack (crossP0/crossP1/begFStack), split V-Step 1 DRIP, true 1-sided repair + 32B-aligned verify!
class Wide64CompactKernel {
    static constexpr uint32_t ROW = 64;
    static constexpr uint32_t WORDS = ROW + ROW / 2;           // 96 floats = 384 B packed record
    static constexpr uint32_t S_SHIFT = 4, S = 1U << S_SHIFT;  // 16 raw rows per micro-block
    static constexpr uint32_t SLAB_SUBS = 8;                   // Phase 1: 8 micro-blocks = 128 rows = 32 KB/bank
    static constexpr uint32_t TILE_ROWS = 128;                 // 2 tiles for 250 rows (32 KB tileOutVal)
    static constexpr uint32_t BATCH_OUT = 8;                   // 8 queries/batch via 4+4 DRIP-AFTER-V
    static constexpr uint32_t DRIP = 4;                        // 4 queries = 8 GmToUb <= 8 FIFO limit
    static constexpr uint32_t UB_BUDGET = 188416U;

    static constexpr uint32_t OFF_SENT16 = 0;          // 256 B
    static constexpr uint32_t OFF_CMPADDR = 256;       // 256 B
    static constexpr uint32_t OFF_MASK0 = 512;         // 1280 B (256B aligned)
    static constexpr uint32_t OFF_ROWIDX128 = 1792;    // 16384 B (%512==256); P2/P3 keeps first 4 KB (rowIdx32)
    static constexpr uint32_t P23_BASE = 5888;         // 1792 + 4096 (%512==256)
    static constexpr uint32_t P1_BASE = 18176;         // 1792 + 16384 (%512==256)
    static constexpr uint32_t P1_LEAVES_BASE = 122880; // (%512==0)
    static constexpr uint32_t P3_WORK_BYTES = 38912;

    // Disjoint tail of P3Work [36864..38912) (2048 B) holds all repair task lists -> ZERO >4KB C++ stack!
    static constexpr uint32_t OFF_W_RAWTASKS = 36864;  // 2 * 128 * 4 B = 1024 B
    static constexpr uint32_t OFF_W_FASTIDX  = 37888;  // 128 * 2 B = 256 B
    static constexpr uint32_t OFF_W_LEAFIDX  = 38144;  // 128 * 2 B = 256 B
    static constexpr uint32_t OFF_W_REPBUF0  = 38400;  // 128 * 2 B = 256 B
    static constexpr uint32_t OFF_W_REPBUF1  = 38656;  // 128 * 2 B = 256 B

    __ubuf__ uint8_t* ub = nullptr;
    __ubuf__ uint32_t* cmpMaskPtr0 = nullptr;

    const __gm__ float* gmX = nullptr;
    __gm__ float* gmY = nullptr;
    const __gm__ int64_t* gmPtr = nullptr;
    __gm__ int64_t* gmArg = nullptr;
    __gm__ float* gmPre = nullptr;
    __gm__ float* gmSuf = nullptr;
    __gm__ float* gmLeaf = nullptr;
    __gm__ float* gmTot = nullptr;

    uint32_t numBlocks = 0;
    uint32_t groupBlocks = 0;
    uint32_t numGroups = 0;
    uint32_t invMgMul = 0;
    uint32_t upperEntries = 0;
    uint32_t upperSlotsAlign = 0;
    uint32_t mgAlign = 0;
    uint32_t mgSlot = 0;
    uint32_t protectedArgRows = 0;
    uint32_t vecRowsPtr = 0;

    uint32_t offUpperVal = 0;
    uint32_t offUpperIdx = 0;
    uint32_t offStagedArg = 0;
    uint32_t offBegF = 0;
    uint32_t offTileOut = 0;
    uint32_t offP3Work = 0;
    uint32_t offPtrBuf = 0;

    __aicore__ static inline uint32_t Align256(uint32_t bytes) {
        return (bytes + 255U) & ~255U;
    }

    __aicore__ static inline uint32_t UbOff(const __ubuf__ void* p) {
        return static_cast<uint32_t>(reinterpret_cast<uint64_t>(p));
    }

    __aicore__ static inline void Mask64() {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ static inline void Mask128() {
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ static inline void GmToUb(__ubuf__ void* dst, const __gm__ void* src, uint16_t blocks) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ void*>(src), 0, 1, blocks, 0, 0);
    }

    __aicore__ static inline void UbToGm(__gm__ void* dst, const __ubuf__ void* src, uint16_t blocks) {
        copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, blocks, 0, 0);
    }

    // 1-cycle PIPE_V bit-exact 256B float[64] copy (caller must have Mask128() active!)
    __aicore__ static inline void CopyRowV(__ubuf__ float* dst, const __ubuf__ float* src) {
        auto* d = reinterpret_cast<__ubuf__ int16_t*>(dst);
        auto* s = const_cast<__ubuf__ int16_t*>(reinterpret_cast<const __ubuf__ int16_t*>(src));
        vor(d, s, s, 1, 1, 1, 1, 8, 8, 8);
    }

    // 1-cycle PIPE_V 128B int16[64] copy (caller must have Mask64() active!)
    __aicore__ static inline void CopyRowI(__ubuf__ int16_t* dst, const __ubuf__ int16_t* src) {
        auto* s = const_cast<__ubuf__ int16_t*>(src);
        vor(dst, s, s, 1, 1, 1, 1, 8, 8, 8);
    }

    // 1-cycle PIPE_V bit-exact 384B packet copy (caller leaves Mask64())
    __aicore__ static inline void CopyPkt(__ubuf__ float* dst, const __ubuf__ float* src) {
        Mask128();
        CopyRowV(dst, src);
        Mask64();
        CopyRowI(reinterpret_cast<__ubuf__ int16_t*>(dst + ROW),
                 reinterpret_cast<const __ubuf__ int16_t*>(src + ROW));
    }

    __aicore__ inline uint32_t GroupOf(uint32_t blk) const {
        return groupBlocks == 1U ? blk : ((blk * invMgMul) >> 20);
    }

    __aicore__ inline __ubuf__ int16_t* Sent16() const { return reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_SENT16); }
    __aicore__ inline __ubuf__ uint32_t* CmpAddr() const { return reinterpret_cast<__ubuf__ uint32_t*>(ub + OFF_CMPADDR); }
    __aicore__ inline __ubuf__ uint8_t* Mask0() const { return ub + OFF_MASK0; }
    __aicore__ inline __ubuf__ int16_t* RowIdx128() const { return reinterpret_cast<__ubuf__ int16_t*>(ub + OFF_ROWIDX128); }
    __aicore__ inline __ubuf__ float* UpperVal() const { return reinterpret_cast<__ubuf__ float*>(ub + offUpperVal); }
    __aicore__ inline __ubuf__ int16_t* UpperIdx() const { return reinterpret_cast<__ubuf__ int16_t*>(ub + offUpperIdx); }
    __aicore__ inline __ubuf__ int16_t* StagedArg() const { return reinterpret_cast<__ubuf__ int16_t*>(ub + offStagedArg); }
    __aicore__ inline __ubuf__ float* BegF() const { return reinterpret_cast<__ubuf__ float*>(ub + offBegF); }
    __aicore__ inline __ubuf__ float* TileOutVal() const { return reinterpret_cast<__ubuf__ float*>(ub + offTileOut); }
    __aicore__ inline __ubuf__ int64_t* PtrBuf() const { return reinterpret_cast<__ubuf__ int64_t*>(ub + offPtrBuf); }

    __aicore__ inline void FlatMergeRows(__ubuf__ float* vDst, __ubuf__ int16_t* iDst,
                                         __ubuf__ float* vLeft, __ubuf__ int16_t* iLeft,
                                         __ubuf__ float* vRight, __ubuf__ int16_t* iRight,
                                         uint32_t rows, __ubuf__ uint8_t* take) {
        const auto fReps = static_cast<uint8_t>(rows);
        const auto hReps = static_cast<uint8_t>((rows + 1U) >> 1);
        Mask64();
        vcmpv_lt(take, vRight, vLeft, fReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(vDst, vRight, vLeft, fReps, 1, 1, 1, 8, 8, 8, uint8_t{2});
        Mask128();
        vsel(reinterpret_cast<__ubuf__ half*>(iDst),
             reinterpret_cast<__ubuf__ half*>(iRight),
             reinterpret_cast<__ubuf__ half*>(iLeft),
             hReps, 1, 1, 1, 8, 8, 8, uint8_t{2});
        Mask64();
        pipe_barrier(PIPE_V);
    }

    template <bool LeftPkt>
    __aicore__ inline void MergePktInto(__ubuf__ float* vDst, __ubuf__ int16_t* iDst,
                                        __ubuf__ float* pkt, __ubuf__ int16_t* iTmp,
                                        uint32_t rows, __ubuf__ uint8_t* take) {
        const auto fReps = static_cast<uint8_t>(rows);
        const auto hReps = static_cast<uint8_t>((rows + 1U) >> 1);
        auto* pktIdx = reinterpret_cast<__ubuf__ int16_t*>(pkt + ROW);
        Mask64();
        if constexpr (LeftPkt) {
            vcmpv_lt(take, vDst, pkt, fReps, 1, 1, 1, 8, 8, 12);
        } else {
            vcmpv_lt(take, pkt, vDst, fReps, 1, 1, 1, 8, 12, 8);
        }
        vor(iTmp, pktIdx, pktIdx, fReps, 1, 1, 1, 4, 12, 12);
        pipe_barrier(PIPE_V);
        if constexpr (LeftPkt) {
            vsel(vDst, vDst, pkt, fReps, 1, 1, 1, 8, 8, 12, uint8_t{2});
            Mask128();
            vsel(reinterpret_cast<__ubuf__ half*>(iDst),
                 reinterpret_cast<__ubuf__ half*>(iDst),
                 reinterpret_cast<__ubuf__ half*>(iTmp),
                 hReps, 1, 1, 1, 8, 8, 8, uint8_t{2});
        } else {
            vsel(vDst, pkt, vDst, fReps, 1, 1, 1, 8, 12, 8, uint8_t{2});
            Mask128();
            vsel(reinterpret_cast<__ubuf__ half*>(iDst),
                 reinterpret_cast<__ubuf__ half*>(iTmp),
                 reinterpret_cast<__ubuf__ half*>(iDst),
                 hReps, 1, 1, 1, 8, 8, 8, uint8_t{2});
        }
        Mask64();
    }

    __aicore__ inline void PackRecords(__ubuf__ float* pkt, __ubuf__ float* val,
                                       __ubuf__ int16_t* idx, uint32_t rows) {
        const auto reps = static_cast<uint8_t>(rows);
        auto* pkt16 = reinterpret_cast<__ubuf__ int16_t*>(pkt);
        auto* val16 = reinterpret_cast<__ubuf__ int16_t*>(val);
        Mask128();
        vor(pkt16, val16, val16, reps, 1, 1, 1, 12, 8, 8);
        Mask64();
        vor(pkt16 + 2U * ROW, idx, idx, reps, 1, 1, 1, 12, 4, 4);
    }

    __aicore__ inline void UnpackRecords(__ubuf__ float* val, __ubuf__ int16_t* idx,
                                         __ubuf__ float* pkt, uint32_t rows) {
        const auto reps = static_cast<uint8_t>(rows);
        auto* pkt16 = reinterpret_cast<__ubuf__ int16_t*>(pkt);
        auto* val16 = reinterpret_cast<__ubuf__ int16_t*>(val);
        Mask128();
        vor(val16, pkt16, pkt16, reps, 1, 1, 1, 8, 12, 12);
        Mask64();
        vor(idx, pkt16 + 2U * ROW, pkt16 + 2U * ROW, reps, 1, 1, 1, 4, 12, 12);
    }

    __aicore__ inline void InitMeta() {
        auto* cmpAddr0 = CmpAddr();
        cmpMaskPtr0 = cmpAddr0;
        const uint32_t selAddr0 = UbOff(Mask0());
        const uint32_t selAddr1 = UbOff(Mask0() + 256U);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(cmpAddr0, selAddr0, 1, 1, 1, 8, 0);
        vector_dup(cmpAddr0 + 8U, selAddr1, 1, 1, 1, 8, 0);
        Mask128();
        vector_dup(Sent16(), int16_t{32767}, 1, 1, 1, 8, 0);

        auto* r16 = RowIdx128();
        vector_dup(r16, int16_t{0}, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        Mask64();
        vadds(r16 + ROW, r16, int16_t{1}, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        Mask128();
        #pragma unroll(1)
        for (uint32_t span = 2U; span < 128U; span <<= 1) {
            vadds(r16 + span * ROW, r16, static_cast<int16_t>(span),
                  static_cast<uint8_t>(span >> 1), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        Mask64();
    }

    __aicore__ inline void ReduceSlab16(bool isPhase1, __ubuf__ float* src, __ubuf__ float* minTmp,
                                        __ubuf__ int16_t* sel16, __ubuf__ float* vLeaves,
                                        __ubuf__ int16_t* iLeaves, uint32_t validSubs,
                                        uint32_t baseRow, uint32_t validRawRows,
                                        event_t srcEvt, bool* needWaitV2Mte2) {
        auto* mask = Mask0();
        Mask64();
        if (isPhase1) {
            const uint32_t totalRaw = validSubs << S_SHIFT;
            if (validRawRows < totalRaw) {
                union { uint32_t bits; float value; } inf;
                inf.bits = 0x7f800000U;
                vector_dup(src + validRawRows * ROW, inf.value,
                           static_cast<uint8_t>(totalRaw - validRawRows), 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
            }
        }

        auto* tmpF2 = reinterpret_cast<__ubuf__ float*>(sel16);
        vmin(minTmp,  src,    src + ROW,    static_cast<uint8_t>(validSubs << 3), 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vmin(tmpF2,   minTmp, minTmp + ROW, static_cast<uint8_t>(validSubs << 2), 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vmin(minTmp,  tmpF2,  tmpF2 + ROW,  static_cast<uint8_t>(validSubs << 1), 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vmin(vLeaves, minTmp, minTmp + ROW, static_cast<uint8_t>(validSubs),      1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);

        #pragma unroll(1)
        for (uint32_t g = 0; g < validSubs; ++g) {
            vcmpv_eq(mask + g * 128U, src + g * 1024U, vLeaves + g * ROW, S, 1, 1, 1, 8, 8, 0);
        }
        if (isPhase1) {
            set_flag(PIPE_V, PIPE_MTE2, srcEvt);
            *needWaitV2Mte2 = true;
        }
        pipe_barrier(PIPE_V);

        Mask128();
        auto* selH = reinterpret_cast<__ubuf__ half*>(sel16);
        auto* rowH = reinterpret_cast<__ubuf__ half*>(RowIdx128());
        auto* sntH = reinterpret_cast<__ubuf__ half*>(Sent16());
        if (isPhase1) {
            vsel(selH, rowH, sntH, static_cast<uint8_t>(validSubs << 3), 1, 1, 1, 8, 8, 0, uint8_t{2});
        } else {
            const uint32_t first2 = validSubs < 2U ? validSubs : 2U;
            vsel(selH, rowH, sntH, static_cast<uint8_t>(first2 << 3), 1, 1, 1, 8, 8, 0, uint8_t{2});
            if (validSubs > 2U) {
                set_cmpmask(cmpMaskPtr0 + 8U);
                pipe_barrier(PIPE_V);
                vsel(selH + 32U * ROW, rowH, sntH, static_cast<uint8_t>((validSubs - 2U) << 3),
                     1, 1, 1, 8, 8, 0, uint8_t{2});
                set_cmpmask(cmpMaskPtr0);
            }
        }
        pipe_barrier(PIPE_V);

        auto* minTmp16 = reinterpret_cast<__ubuf__ int16_t*>(minTmp);
        vmin(minTmp16, sel16,    sel16 + 2U * ROW,    static_cast<uint8_t>(validSubs << 2), 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vmin(sel16,    minTmp16, minTmp16 + 2U * ROW, static_cast<uint8_t>(validSubs << 1), 1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        vmin(minTmp16, sel16,    sel16 + 2U * ROW,    static_cast<uint8_t>(validSubs),      1, 1, 1, 8, 16, 16);
        pipe_barrier(PIPE_V);
        Mask64();
        vmin(iLeaves, minTmp16, minTmp16 + ROW, static_cast<uint8_t>(validSubs), 1, 1, 1, 4, 8, 8);
        pipe_barrier(PIPE_V);

        if (isPhase1) {
            const int16_t bias = static_cast<int16_t>(static_cast<int32_t>(baseRow) - 32768);
            Mask128();
            vadds(iLeaves, iLeaves, bias, static_cast<uint8_t>((validSubs + 1U) >> 1), 1, 1, 8, 8);
            Mask64();
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void PublishPhase1(uint32_t edges) {
        const uint32_t core = GetBlockIdx();
        if (core < numGroups) {
            const uint32_t gStartBlk = core * groupBlocks;
            const uint32_t gBlks = (numBlocks - gStartBlk < groupBlocks) ? (numBlocks - gStartBlk) : groupBlocks;

            auto* srcBank0 = reinterpret_cast<__ubuf__ float*>(ub + P1_BASE);
            auto* srcBank1 = reinterpret_cast<__ubuf__ float*>(ub + P1_BASE + 32768U);
            auto* minTmp = reinterpret_cast<__ubuf__ float*>(ub + P1_BASE + 65792U);
            auto* sel16 = reinterpret_cast<__ubuf__ int16_t*>(ub + P1_BASE + 82176U);
            auto* pktLeaf0 = reinterpret_cast<__ubuf__ float*>(ub + P1_BASE + 98560U);
            auto* pktLeaf1 = reinterpret_cast<__ubuf__ float*>(ub + P1_BASE + 101632U);
            auto* leavesVal = reinterpret_cast<__ubuf__ float*>(ub + P1_LEAVES_BASE);
            auto* leavesIdx = reinterpret_cast<__ubuf__ int16_t*>(ub + P1_LEAVES_BASE + mgAlign * 256U);
            auto* take = Mask0();

            bool needWaitV2Mte2[2] = {false, false};
            bool pendingLeafMte3[2] = {false, false};
            uint32_t leafOutBank = 0;

            set_mask_norm(); Mask64(); set_cmpmask(cmpMaskPtr0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

            const uint32_t nSlabs = (gBlks + SLAB_SUBS - 1U) / SLAB_SUBS;
            #pragma unroll(1)
            for (uint32_t step = 0; step <= nSlabs; ++step) {
                if (step < nSlabs) {
                    const uint32_t ib = step & 1U;
                    const event_t iEvt = ib ? EVENT_ID2 : EVENT_ID1;
                    if (needWaitV2Mte2[ib]) { wait_flag(PIPE_V, PIPE_MTE2, iEvt); needWaitV2Mte2[ib] = false; }
                    const uint32_t s = step * SLAB_SUBS;
                    const uint32_t subs = (gBlks - s < SLAB_SUBS) ? (gBlks - s) : SLAB_SUBS;
                    const uint32_t sr = (gStartBlk + s) << S_SHIFT;
                    const uint32_t v = (edges - sr < (subs << S_SHIFT)) ? (edges - sr) : (subs << S_SHIFT);
                    GmToUb(ib ? srcBank1 : srcBank0, gmX + sr * ROW, static_cast<uint16_t>(v << 3));
                    set_flag(PIPE_MTE2, PIPE_V, iEvt);
                }
                if (step != 0U) {
                    const uint32_t ps = step - 1U;
                    const uint32_t fb = ps & 1U;
                    const event_t fEvt = fb ? EVENT_ID2 : EVENT_ID1;
                    const uint32_t s = ps * SLAB_SUBS;
                    const uint32_t subs = (gBlks - s < SLAB_SUBS) ? (gBlks - s) : SLAB_SUBS;
                    const uint32_t baseRow = (gStartBlk + s) << S_SHIFT;
                    const uint32_t validRaw = (edges - baseRow < (subs << S_SHIFT)) ? (edges - baseRow) : (subs << S_SHIFT);
                    wait_flag(PIPE_MTE2, PIPE_V, fEvt);
                    ReduceSlab16(true, fb ? srcBank1 : srcBank0, minTmp, sel16,
                                 leavesVal + s * ROW, leavesIdx + s * ROW, subs, baseRow, validRaw,
                                 fEvt, &needWaitV2Mte2[fb]);

                    const event_t lEvt = leafOutBank ? EVENT_ID4 : EVENT_ID3;
                    if (pendingLeafMte3[leafOutBank]) { wait_flag(PIPE_MTE3, PIPE_V, lEvt); pendingLeafMte3[leafOutBank] = false; }
                    auto* lPkt = leafOutBank ? pktLeaf1 : pktLeaf0;
                    PackRecords(lPkt, leavesVal + s * ROW, leavesIdx + s * ROW, subs);
                    set_flag(PIPE_V, PIPE_MTE3, lEvt);
                    wait_flag(PIPE_V, PIPE_MTE3, lEvt);
                    UbToGm(gmLeaf + (gStartBlk + s) * WORDS, lPkt, static_cast<uint16_t>(subs * 12U));
                    set_flag(PIPE_MTE3, PIPE_V, lEvt);
                    pendingLeafMte3[leafOutBank] = true;
                    leafOutBank ^= 1U;
                }
            }

            if (needWaitV2Mte2[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            if (needWaitV2Mte2[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            if (pendingLeafMte3[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            if (pendingLeafMte3[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

            const uint32_t offVA = P1_BASE;
            const uint32_t offVB = offVA + mgAlign * 256U + 256U;
            const uint32_t offIA = offVB + mgAlign * 256U;
            const uint32_t iStep = ((mgSlot * 128U) & 256U) ? (mgSlot * 128U) : (mgSlot * 128U + 256U);
            const uint32_t offIB = offIA + iStep;
            const uint32_t pktBase = offIB + mgSlot * 128U;
            auto* vA = reinterpret_cast<__ubuf__ float*>(ub + offVA);
            auto* vB = reinterpret_cast<__ubuf__ float*>(ub + offVB);
            auto* iA = reinterpret_cast<__ubuf__ int16_t*>(ub + offIA);
            auto* iB = reinterpret_cast<__ubuf__ int16_t*>(ub + offIB);
            auto* pktOut0 = reinterpret_cast<__ubuf__ float*>(ub + pktBase);
            auto* pktOut1 = reinterpret_cast<__ubuf__ float*>(ub + pktBase + 12288U);

            bool pendingOutMte3[2] = {false, false};
            uint32_t outBank = 0;

            #pragma unroll(1)
            for (uint32_t dir = 0; dir < 2U; ++dir) {
                __ubuf__ float* vRes = leavesVal;
                __ubuf__ int16_t* iRes = leavesIdx;
                if (gBlks > 1U) {
                    const uint32_t c0 = (dir == 0U) ? 0U : (gBlks - 1U);
                    const uint32_t m0 = (dir == 0U) ? 1U : 0U;
                    FlatMergeRows(vA + m0 * ROW, iA + m0 * ROW, leavesVal, leavesIdx,
                                  leavesVal + ROW, leavesIdx + ROW, gBlks - 1U, take);
                    Mask128();
                    CopyRowV(vA + c0 * ROW, leavesVal + c0 * ROW);
                    Mask64();
                    CopyRowI(iA + c0 * ROW, leavesIdx + c0 * ROW);
                    pipe_barrier(PIPE_V);

                    auto* vCur = vA; auto* vNxt = vB;
                    auto* iCur = iA; auto* iNxt = iB;
                    #pragma unroll(1)
                    for (uint32_t d = 2U; d < gBlks; d <<= 1) {
                        const uint32_t cp = (dir == 0U) ? 0U : (gBlks - d);
                        const uint32_t mgDst = (dir == 0U) ? d : 0U;
                        FlatMergeRows(vNxt + mgDst * ROW, iNxt + mgDst * ROW, vCur, iCur,
                                      vCur + d * ROW, iCur + d * ROW, gBlks - d, take);
                        Mask128();
                        auto* vc16 = reinterpret_cast<__ubuf__ int16_t*>(vCur + cp * ROW);
                        auto* vn16 = reinterpret_cast<__ubuf__ int16_t*>(vNxt + cp * ROW);
                        vor(vn16, vc16, vc16, static_cast<uint8_t>(d), 1, 1, 1, 8, 8, 8);
                        vor(iNxt + cp * ROW, iCur + cp * ROW, iCur + cp * ROW,
                            static_cast<uint8_t>(d >> 1), 1, 1, 1, 8, 8, 8);
                        Mask64();
                        pipe_barrier(PIPE_V);
                        auto* tv = vCur; vCur = vNxt; vNxt = tv;
                        auto* ti = iCur; iCur = iNxt; iNxt = ti;
                    }
                    vRes = vCur;
                    iRes = iCur;
                }

                auto* dstGm = (dir == 0U) ? gmPre : gmSuf;
                #pragma unroll(1)
                for (uint32_t off = 0; off < gBlks; off += 32U) {
                    const uint32_t cnt = (gBlks - off < 32U) ? (gBlks - off) : 32U;
                    const event_t mEvt = outBank ? EVENT_ID4 : EVENT_ID3;
                    if (pendingOutMte3[outBank]) { wait_flag(PIPE_MTE3, PIPE_V, mEvt); pendingOutMte3[outBank] = false; }
                    auto* pkt = outBank ? pktOut1 : pktOut0;
                    PackRecords(pkt, vRes + off * ROW, iRes + off * ROW, cnt);
                    set_flag(PIPE_V, PIPE_MTE3, mEvt);
                    wait_flag(PIPE_V, PIPE_MTE3, mEvt);
                    UbToGm(dstGm + (gStartBlk + off) * WORDS, pkt, static_cast<uint16_t>(cnt * 12U));
                    if (dir == 0U && off + cnt == gBlks) {
                        UbToGm(gmTot + core * WORDS, pkt + (cnt - 1U) * WORDS, 12);
                    }
                    if (dir == 0U || off + cnt < gBlks) {
                        set_flag(PIPE_MTE3, PIPE_V, mEvt);
                        pendingOutMte3[outBank] = true;
                    }
                    outBank ^= 1U;
                }
            }
            if (pendingOutMte3[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            if (pendingOutMte3[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }

        // Bare-CCE non-blocking split-phase FFTS barrier #1 (flag 14)!
        pipe_barrier(PIPE_MTE3);
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        if (core < numGroups) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }

    __aicore__ inline void PrecomputeInBarrier1Shadow(uint32_t rows, uint32_t edges, uint32_t ptrOff,
                                                      uint64_t* emptyMask) {
        #pragma unroll(1)
        for (uint32_t w = 0; w < 8U; ++w) emptyMask[w] = 0ULL;
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        if (rows == 0U) return;

        const auto* ptrAddr = PtrBuf() + ptrOff;
        auto* sPtr = reinterpret_cast<__ubuf__ int32_t*>(TileOutVal());
        int32_t prev = static_cast<int32_t>(ptrAddr[0]);
        sPtr[0] = prev - 32768;
        for (uint32_t r = 0; r < rows; ++r) {
            const int32_t cur = static_cast<int32_t>(ptrAddr[r + 1U]);
            sPtr[r + 1U] = cur - 32768;
            if (prev >= cur) {
                emptyMask[r >> 6] |= (uint64_t{1} << (r & 63U));
            }
            prev = cur;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_mask_norm(); Mask64();
        const auto vReps = static_cast<uint8_t>(vecRowsPtr >> 6);
        vconv_s322f32(BegF(), sPtr, vReps, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        const int16_t sent16 = static_cast<int16_t>(static_cast<int32_t>(edges) - 32768);
        const uint32_t sReps = (rows + 1U) >> 1;
        Mask128();
        auto* sArg = StagedArg();
        #pragma unroll(1)
        for (uint32_t off = 0; off < sReps; off += 255U) {
            const uint32_t c = (sReps - off < 255U) ? (sReps - off) : 255U;
            vector_dup(sArg + off * 128U, sent16, static_cast<uint8_t>(c), 1, 1, 8, 0);
        }
        Mask64();
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void BuildUpperStInUb() {
        auto* uVal = UpperVal();
        auto* uIdx = UpperIdx();
        auto* pktIn = TileOutVal();
        auto* take = Mask0();
        set_mask_norm(); Mask64(); set_cmpmask(cmpMaskPtr0);

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag_dev(14);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

        GmToUb(pktIn, gmTot, static_cast<uint16_t>(numGroups * 12U));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        UnpackRecords(uVal, uIdx, pktIn, numGroups);
        pipe_barrier(PIPE_V);

        uint32_t prevBase = 0, nextBase = numGroups;
        #pragma unroll(1)
        for (uint32_t w = 2U; w <= numGroups; w <<= 1) {
            const uint32_t valid = numGroups - w + 1U;
            const uint32_t half = w >> 1;
            FlatMergeRows(uVal + nextBase * ROW, uIdx + nextBase * ROW,
                          uVal + prevBase * ROW, uIdx + prevBase * ROW,
                          uVal + (prevBase + half) * ROW, uIdx + (prevBase + half) * ROW, valid, take);
            prevBase = nextBase;
            nextBase += valid;
        }

        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;
        Mask64();
        vector_dup(uVal + upperEntries * ROW, inf.value, 1, 1, 1, 8, 0);
        vector_dup(uIdx + upperEntries * ROW, int16_t{32767}, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void IssueDrip(uint32_t bank, const uint32_t* crossP0, uint32_t baseIdx,
                                     uint32_t qStart, uint32_t qEnd) {
        auto* sufPtr = reinterpret_cast<__ubuf__ float*>(ub + offP3Work + bank * 6144U);
        auto* prePtr = sufPtr + BATCH_OUT * WORDS;
        #pragma unroll(1)
        for (uint32_t q = qStart; q < qEnd; ++q) {
            const uint32_t p0 = crossP0[baseIdx + q];
            GmToUb(sufPtr + q * WORDS, gmSuf + (p0 & 0xFFFFU) * WORDS, 12);
            GmToUb(prePtr + q * WORDS, gmPre + (p0 >> 16) * WORDS, 12);
        }
    }

    __aicore__ inline void ResolveTileRepair(const __ubuf__ int64_t* ptrAddr, const float* begFStack,
                                             uint32_t repCnt, uint32_t tileStart,
                                             __ubuf__ float* tileOutPtr, __ubuf__ int16_t* stagedArgPtr) {
        if (repCnt == 0U) return;
        const uint32_t wb = offP3Work;
        auto* rawTasks0 = reinterpret_cast<__ubuf__ uint32_t*>(ub + wb + OFF_W_RAWTASKS);
        auto* rawTasks1 = rawTasks0 + TILE_ROWS;
        auto* fastIdxBuf = reinterpret_cast<__ubuf__ uint16_t*>(ub + wb + OFF_W_FASTIDX);
        auto* leafIdxBuf = reinterpret_cast<__ubuf__ uint16_t*>(ub + wb + OFF_W_LEAFIDX);
        auto* repBuf0 = reinterpret_cast<__ubuf__ uint16_t*>(ub + wb + OFF_W_REPBUF0);
        auto* repBuf1 = reinterpret_cast<__ubuf__ uint16_t*>(ub + wb + OFF_W_REPBUF1);

        const auto* uValPtr = UpperVal();
        const auto* uIdxPtr = UpperIdx();
        auto* take = Mask0();
        union { uint32_t bits; float value; } inf;
        inf.bits = 0x7f800000U;

        uint32_t curCnt = repCnt;
        #pragma unroll(1)
        for (uint32_t pass = 0; pass < 2U && curCnt != 0U; ++pass) {
            const auto* repList = (pass == 0U) ? repBuf0 : repBuf1;
            uint32_t nRaw[2] = {0, 0};
            uint32_t nFastIn = 0, nLeafIn = 0;

            auto* sentV = reinterpret_cast<__ubuf__ float*>(ub + wb);
            set_mask_norm(); Mask64(); set_cmpmask(cmpMaskPtr0);
            vector_dup(sentV, inf.value, 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            const auto* sIPtr = Sent16();

            #pragma unroll(1)
            for (uint32_t i = 0; i < curCnt; ++i) {
                const uint32_t packed = static_cast<uint32_t>(repList[i]);
                const uint32_t lr = packed & 0xFFU;
                const uint32_t flag = packed >> 8;
                const uint32_t r = tileStart + lr;
                Mask128();
                CopyRowV(tileOutPtr + lr * ROW, sentV);
                Mask64();
                CopyRowI(stagedArgPtr + r * ROW, sIPtr);

                const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                const uint32_t useL = (flag & 1U) ? ((b + S - 1U) >> S_SHIFT) : (b >> S_SHIFT);
                const bool validR = (flag & 2U) ? (e >= S) : true;
                const uint32_t useR = (flag & 2U) ? ((e >> S_SHIFT) - 1U) : ((e - 1U) >> S_SHIFT);
                const bool hasIn = validR && (useL <= useR);

                if (!hasIn) {
                    const uint32_t len = e - b;
                    const uint32_t c0 = len < S ? len : S;
                    rawTasks0[nRaw[0]++] = lr | (c0 << 8) | (b << 16);
                    if (len > S) rawTasks1[nRaw[1]++] = lr | ((len - S) << 8) | ((b + S) << 16);
                } else {
                    if (flag & 1U) {
                        const uint32_t rawL = (useL << S_SHIFT) - b;
                        if (rawL != 0U) rawTasks0[nRaw[0]++] = lr | (rawL << 8) | (b << 16);
                    }
                    if (flag & 2U) {
                        const uint32_t rStart = (useR + 1U) << S_SHIFT;
                        const uint32_t rawR = e - rStart;
                        if (rawR != 0U) rawTasks1[nRaw[1]++] = lr | (rawR << 8) | (rStart << 16);
                    }
                    const uint32_t gL = GroupOf(useL), gR = GroupOf(useR);
                    const uint32_t gStart = gL * groupBlocks;
                    const uint32_t gEnd = (numBlocks - gStart < groupBlocks) ? numBlocks : (gStart + groupBlocks);
                    if (gL < gR || useL == gStart || useR == gEnd - 1U) {
                        fastIdxBuf[nFastIn++] = static_cast<uint16_t>(packed);
                    } else {
                        leafIdxBuf[nLeafIn++] = static_cast<uint16_t>(packed);
                    }
                }
            }
            pipe_barrier(PIPE_V);

            // Strict left-to-right order: rawL (side=0) -> fastInner -> leafInner -> rawR (side=1)!
            #pragma unroll(1)
            for (uint32_t side = 0; side < 2U; ++side) {
                const uint32_t nT = nRaw[side];
                if (nT != 0U) {
                    const auto* tasks = (side == 0U) ? rawTasks0 : rawTasks1;
                    auto* src = reinterpret_cast<__ubuf__ float*>(ub + wb);
                    auto* minTmp = reinterpret_cast<__ubuf__ float*>(ub + wb + 16640U);
                    auto* sel16 = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 24832U);
                    auto* vOut = reinterpret_cast<__ubuf__ float*>(ub + wb + 33024U);
                    auto* iOut = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 34048U);
                    auto* vCur = reinterpret_cast<__ubuf__ float*>(ub + wb + 34816U);
                    auto* iCur = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 35840U);
                    set_mask_norm(); Mask64(); set_cmpmask(cmpMaskPtr0);

                    #pragma unroll(1)
                    for (uint32_t base = 0; base < nT; base += 4U) {
                        const uint32_t k = (nT - base < 4U) ? (nT - base) : 4U;
                        vector_dup(src, inf.value, static_cast<uint8_t>(k << S_SHIFT), 1, 1, 8, 0);
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                        #pragma unroll(1)
                        for (uint32_t g = 0; g < k; ++g) {
                            const uint32_t tk = tasks[base + g];
                            GmToUb(src + (g << S_SHIFT) * ROW, gmX + (tk >> 16) * ROW,
                                   static_cast<uint16_t>(((tk >> 8) & 0xFFU) << 3));
                        }
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        ReduceSlab16(false, src, minTmp, sel16, vOut, iOut, k, 0, 0, EVENT_ID0, nullptr);

                        Mask64();
                        #pragma unroll(1)
                        for (uint32_t g = 0; g < k; ++g) {
                            const uint32_t sb = tasks[base + g] >> 16;
                            const int32_t localOff = static_cast<int32_t>((g & 1U) << S_SHIFT);
                            const int16_t bias = static_cast<int16_t>(static_cast<int32_t>(sb) - localOff - 32768);
                            vadds(iOut + g * ROW, iOut + g * ROW, bias, 1, 1, 1, 8, 8);
                        }
                        pipe_barrier(PIPE_V);

                        if (side == 0U) {
                            Mask128();
                            #pragma unroll(1)
                            for (uint32_t g = 0; g < k; ++g) {
                                CopyRowV(tileOutPtr + (tasks[base + g] & 0xFFU) * ROW, vOut + g * ROW);
                            }
                            Mask64();
                            #pragma unroll(1)
                            for (uint32_t g = 0; g < k; ++g) {
                                CopyRowI(stagedArgPtr + (tileStart + (tasks[base + g] & 0xFFU)) * ROW, iOut + g * ROW);
                            }
                        } else {
                            Mask128();
                            #pragma unroll(1)
                            for (uint32_t g = 0; g < k; ++g) {
                                CopyRowV(vCur + g * ROW, tileOutPtr + (tasks[base + g] & 0xFFU) * ROW);
                            }
                            Mask64();
                            #pragma unroll(1)
                            for (uint32_t g = 0; g < k; ++g) {
                                CopyRowI(iCur + g * ROW, stagedArgPtr + (tileStart + (tasks[base + g] & 0xFFU)) * ROW);
                            }
                            pipe_barrier(PIPE_V);
                            FlatMergeRows(vCur, iCur, vCur, iCur, vOut, iOut, k, take);
                            Mask128();
                            #pragma unroll(1)
                            for (uint32_t g = 0; g < k; ++g) {
                                CopyRowV(tileOutPtr + (tasks[base + g] & 0xFFU) * ROW, vCur + g * ROW);
                            }
                            Mask64();
                            #pragma unroll(1)
                            for (uint32_t g = 0; g < k; ++g) {
                                CopyRowI(stagedArgPtr + (tileStart + (tasks[base + g] & 0xFFU)) * ROW, iCur + g * ROW);
                            }
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                if (side == 1U) break;

                // 1-callsite Ping-Pong 4-way fastInner with direct repStride=12 merge!
                if (nFastIn != 0U) {
                    auto* sentPkt = reinterpret_cast<__ubuf__ float*>(ub + wb + 6144U);
                    auto* u0V = reinterpret_cast<__ubuf__ float*>(ub + wb + 6656U);
                    auto* u1V = reinterpret_cast<__ubuf__ float*>(ub + wb + 7936U);
                    auto* vCur = reinterpret_cast<__ubuf__ float*>(ub + wb + 8960U);
                    auto* u0I = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 9984U);
                    auto* u1I = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 10752U);
                    auto* iTmp = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 11264U);
                    auto* iCur = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 11776U);

                    set_mask_norm(); Mask64(); set_cmpmask(cmpMaskPtr0);
                    vector_dup(sentPkt, inf.value, 1, 1, 1, 8, 0);
                    vector_dup(reinterpret_cast<__ubuf__ int16_t*>(sentPkt + ROW), int16_t{32767}, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);

                    uint16_t loB[2][4], hiB[2][4];
                    bool pendV2M[2] = {false, false};
                    const uint32_t nBat = (nFastIn + 3U) >> 2;
                    #pragma unroll(1)
                    for (uint32_t step = 0; step <= nBat; ++step) {
                        if (step < nBat) {
                            const uint32_t ib = step & 1U;
                            const event_t iEvt = ib ? EVENT_ID2 : EVENT_ID1;
                            if (pendV2M[ib]) { wait_flag(PIPE_V, PIPE_MTE2, iEvt); pendV2M[ib] = false; }
                            const uint32_t iBase = step << 2;
                            const uint32_t ik = (nFastIn - iBase < 4U) ? (nFastIn - iBase) : 4U;
                            auto* sp = reinterpret_cast<__ubuf__ float*>(ub + wb + ib * 3072U);
                            auto* pp = sp + 4U * WORDS;
                            #pragma unroll(1)
                            for (uint32_t q = 0; q < ik; ++q) {
                                CopyPkt(sp + q * WORDS, sentPkt);
                                CopyPkt(pp + q * WORDS, sentPkt);
                            }
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            #pragma unroll(1)
                            for (uint32_t q = 0; q < ik; ++q) {
                                const uint32_t packed = static_cast<uint32_t>(fastIdxBuf[iBase + q]);
                                const uint32_t r = tileStart + (packed & 0xFFU), flag = packed >> 8;
                                const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                                const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                                const uint32_t inL = (flag & 1U) ? ((b + S - 1U) >> S_SHIFT) : (b >> S_SHIFT);
                                const uint32_t inR = (flag & 2U) ? ((e >> S_SHIFT) - 1U) : ((e - 1U) >> S_SHIFT);
                                const uint32_t gL = GroupOf(inL), gR = GroupOf(inR);
                                uint32_t lo = upperEntries, hi = upperEntries;
                                if (gL == gR) {
                                    const uint32_t gStart = gL * groupBlocks;
                                    const uint32_t gEnd = (numBlocks - gStart < groupBlocks) ? numBlocks : (gStart + groupBlocks);
                                    if (inL == gStart && inR == gEnd - 1U) { lo = gL; hi = gL; }
                                    else if (inL == gStart) GmToUb(pp + q * WORDS, gmPre + inR * WORDS, 12);
                                    else GmToUb(sp + q * WORDS, gmSuf + inL * WORDS, 12);
                                } else {
                                    GmToUb(sp + q * WORDS, gmSuf + inL * WORDS, 12);
                                    GmToUb(pp + q * WORDS, gmPre + inR * WORDS, 12);
                                    const uint32_t gap = gR - gL - 1U;
                                    if (gap != 0U) {
                                        const uint32_t lv = FloorLog(gap), w = 1U << lv;
                                        const uint32_t tbl = lv * (numGroups + 1U) + 1U - w;
                                        lo = tbl + gL + 1U; hi = tbl + gR - w;
                                    }
                                }
                                loB[ib][q] = static_cast<uint16_t>(lo);
                                hiB[ib][q] = static_cast<uint16_t>(hi);
                            }
                            set_flag(PIPE_MTE2, PIPE_V, iEvt);
                        }
                        if (step != 0U) {
                            const uint32_t ps = step - 1U;
                            const uint32_t fb = ps & 1U;
                            const event_t fEvt = fb ? EVENT_ID2 : EVENT_ID1;
                            const uint32_t base = ps << 2;
                            const uint32_t k = (nFastIn - base < 4U) ? (nFastIn - base) : 4U;
                            Mask128();
                            #pragma unroll(1)
                            for (uint32_t q = 0; q < k; ++q) {
                                const uint32_t lr = static_cast<uint32_t>(fastIdxBuf[base + q]) & 0xFFU;
                                CopyRowV(u0V + q * ROW, uValPtr + loB[fb][q] * ROW);
                                CopyRowV(u1V + q * ROW, uValPtr + hiB[fb][q] * ROW);
                                CopyRowV(vCur + q * ROW, tileOutPtr + lr * ROW);
                            }
                            Mask64();
                            #pragma unroll(1)
                            for (uint32_t q = 0; q < k; ++q) {
                                const uint32_t lr = static_cast<uint32_t>(fastIdxBuf[base + q]) & 0xFFU;
                                CopyRowI(u0I + q * ROW, uIdxPtr + loB[fb][q] * ROW);
                                CopyRowI(u1I + q * ROW, uIdxPtr + hiB[fb][q] * ROW);
                                CopyRowI(iCur + q * ROW, stagedArgPtr + (tileStart + lr) * ROW);
                            }
                            pipe_barrier(PIPE_V);
                            FlatMergeRows(u0V, u0I, u0V, u0I, u1V, u1I, k, take);

                            auto* sufP = reinterpret_cast<__ubuf__ float*>(ub + wb + fb * 3072U);
                            auto* preP = sufP + 4U * WORDS;
                            wait_flag(PIPE_MTE2, PIPE_V, fEvt);
                            MergePktInto<true>(u0V, u0I, sufP, iTmp, k, take);
                            pipe_barrier(PIPE_V);
                            MergePktInto<false>(u0V, u0I, preP, iTmp, k, take);
                            set_flag(PIPE_V, PIPE_MTE2, fEvt);
                            pendV2M[fb] = true;
                            pipe_barrier(PIPE_V);

                            FlatMergeRows(vCur, iCur, vCur, iCur, u0V, u0I, k, take);
                            Mask128();
                            #pragma unroll(1)
                            for (uint32_t q = 0; q < k; ++q) {
                                const uint32_t lr = static_cast<uint32_t>(fastIdxBuf[base + q]) & 0xFFU;
                                CopyRowV(tileOutPtr + lr * ROW, vCur + q * ROW);
                            }
                            Mask64();
                            #pragma unroll(1)
                            for (uint32_t q = 0; q < k; ++q) {
                                const uint32_t lr = static_cast<uint32_t>(fastIdxBuf[base + q]) & 0xFFU;
                                CopyRowI(stagedArgPtr + (tileStart + lr) * ROW, iCur + q * ROW);
                            }
                            pipe_barrier(PIPE_V);
                        }
                    }
                    if (pendV2M[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    if (pendV2M[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                }

                // leafInner (sameG internal)
                if (nLeafIn != 0U) {
                    auto* leafPktBuf = reinterpret_cast<__ubuf__ float*>(ub + wb);
                    auto* vLeaf = reinterpret_cast<__ubuf__ float*>(ub + wb + 12544U);
                    auto* iLeaf = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 20992U);
                    auto* vTmp = reinterpret_cast<__ubuf__ float*>(ub + wb + 25600U);
                    auto* iTmp = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 30208U);
                    set_mask_norm(); Mask64(); set_cmpmask(cmpMaskPtr0);

                    #pragma unroll(1)
                    for (uint32_t i = 0; i < nLeafIn; ++i) {
                        const uint32_t packed = static_cast<uint32_t>(leafIdxBuf[i]);
                        const uint32_t lr = packed & 0xFFU, flag = packed >> 8;
                        const uint32_t r = tileStart + lr;
                        const uint32_t b = static_cast<uint32_t>(ptrAddr[r]);
                        const uint32_t e = static_cast<uint32_t>(ptrAddr[r + 1U]);
                        const uint32_t inL = (flag & 1U) ? ((b + S - 1U) >> S_SHIFT) : (b >> S_SHIFT);
                        const uint32_t inR = (flag & 2U) ? ((e >> S_SHIFT) - 1U) : ((e - 1U) >> S_SHIFT);

                        #pragma unroll(1)
                        for (uint32_t blk = inL; blk <= inR; ) {
                            const uint32_t rem = inR - blk + 1U;
                            const uint32_t cnt = rem < 32U ? rem : 32U;
                            Mask128();
                            CopyRowV(vLeaf, tileOutPtr + lr * ROW);
                            Mask64();
                            CopyRowI(iLeaf, stagedArgPtr + r * ROW);
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            GmToUb(leafPktBuf, gmLeaf + blk * WORDS, static_cast<uint16_t>(cnt * 12U));
                            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            UnpackRecords(vLeaf + ROW, iLeaf + ROW, leafPktBuf, cnt);
                            pipe_barrier(PIPE_V);

                            uint32_t n = cnt + 1U;
                            auto* vC = vLeaf; auto* vN = vTmp;
                            auto* iC = iLeaf; auto* iN = iTmp;
                            #pragma unroll(1)
                            while (n > 1U) {
                                const uint32_t h = n >> 1;
                                FlatMergeRows(vN, iN, vC, iC, vC + h * ROW, iC + h * ROW, h, take);
                                if (n & 1U) {
                                    Mask128();
                                    CopyRowV(vN + h * ROW, vC + (n - 1U) * ROW);
                                    Mask64();
                                    CopyRowI(iN + h * ROW, iC + (n - 1U) * ROW);
                                    pipe_barrier(PIPE_V);
                                }
                                n = h + (n & 1U);
                                auto* tv = vC; vC = vN; vN = tv;
                                auto* ti = iC; iC = iN; iN = ti;
                            }
                            Mask128();
                            CopyRowV(tileOutPtr + lr * ROW, vC);
                            Mask64();
                            CopyRowI(stagedArgPtr + r * ROW, iC);
                            pipe_barrier(PIPE_V);
                            blk += cnt;
                        }
                    }
                }
            }

            if (pass == 1U) break;

            // Pass 0 batched 32B-aligned verify for 1-sided repairs!
            uint32_t verCnt = 0;
            #pragma unroll(1)
            for (uint32_t i = 0; i < curCnt; ++i) {
                const uint32_t packed = static_cast<uint32_t>(repBuf0[i]);
                if ((packed >> 8) != 3U) fastIdxBuf[verCnt++] = static_cast<uint16_t>(packed & 0xFFU);
            }
            if (verCnt == 0U) break;

            auto* u1Val = reinterpret_cast<__ubuf__ float*>(ub + wb + 14848U);
            auto* u0Idx = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 16896U);
            auto* bVec = reinterpret_cast<__ubuf__ float*>(ub + wb + 20224U);
            auto* eVec = reinterpret_cast<__ubuf__ float*>(ub + wb + 22272U);
            auto* allMissL = ub + wb + 24320U;
            auto* allMissR = ub + wb + 25344U;
            set_mask_norm(); Mask64();

            #pragma unroll(1)
            for (uint32_t base = 0; base < verCnt; base += BATCH_OUT) {
                const uint32_t k = (verCnt - base < BATCH_OUT) ? (verCnt - base) : BATCH_OUT;
                const auto fReps = static_cast<uint8_t>(k);
                #pragma unroll(1)
                for (uint32_t q = 0; q < k; ++q) {
                    const uint32_t lr = static_cast<uint32_t>(fastIdxBuf[base + q]);
                    float bf = begFStack[lr];
                    float ef = begFStack[lr + 1U];
                    CopyRowI(u0Idx + q * ROW, stagedArgPtr + (tileStart + lr) * ROW);
                    vector_dup(bVec + q * ROW, bf, 1, 1, 1, 8, 0);
                    vector_dup(eVec + q * ROW, ef, 1, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);
                vconv_s162f32(u1Val, u0Idx, fReps, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vcmpv_lt(allMissL + base * 8U, u1Val, bVec, fReps, 1, 1, 1, 8, 8, 8);
                vcmpv_ge(allMissR + base * 8U, u1Val, eVec, fReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            const auto* mL64 = reinterpret_cast<const __ubuf__ uint64_t*>(allMissL);
            const auto* mR64 = reinterpret_cast<const __ubuf__ uint64_t*>(allMissR);
            uint32_t recheckCnt = 0;
            #pragma unroll(1)
            for (uint32_t i = 0; i < verCnt; ++i) {
                if (mL64[i] | mR64[i]) {
                    repBuf1[recheckCnt++] = static_cast<uint16_t>(fastIdxBuf[i] | (3U << 8));
                }
            }
            curCnt = recheckCnt;
        }
    }

    __aicore__ inline void FastZeroRepairAndEmptyZero(__ubuf__ float* tileOutPtr, __ubuf__ int16_t* stagedArgPtr,
                                                      uint32_t tileStart, uint32_t tileRows, uint32_t edges,
                                                      const uint64_t* emptyMask) {
        auto* tmpMask = Mask0();
        auto* tmp16 = reinterpret_cast<__ubuf__ int16_t*>(tmpMask);
        auto* zeroRow = reinterpret_cast<__ubuf__ float*>(ub + offP3Work);
        set_mask_norm(); Mask64();
        vector_dup(zeroRow, 0.0f, 1, 1, 1, 8, 0);
        if (tileRows < TILE_ROWS) {
            Mask128();
            vector_dup(tmp16, int16_t{0}, 4, 1, 1, 8, 0);
            Mask64();
        }
        pipe_barrier(PIPE_V);

        vcmpv_eq(tmpMask, tileOutPtr, zeroRow, static_cast<uint8_t>(tileRows), 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        Mask128();
        vor(tmp16, tmp16, tmp16 + 256U, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vor(tmp16, tmp16, tmp16 + 128U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        Mask64();
        vor(tmp16, tmp16, tmp16 + 64U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(tmp16, tmp16, tmp16 + 32U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vor(tmp16, tmp16, tmp16 + 16U, 1, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);

        Mask128();
        #pragma unroll(1)
        for (uint32_t w = 0; w < 2U; ++w) {
            uint64_t em = emptyMask[(tileStart >> 6) + w];
            while (em) {
                const uint32_t lr = (w << 6) + static_cast<uint32_t>(GetSFFValue<1>(em));
                CopyRowV(tileOutPtr + lr * ROW, zeroRow);
                em &= em - 1ULL;
            }
        }
        Mask64();

        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const auto* m64 = reinterpret_cast<const __ubuf__ uint64_t*>(tmpMask);
        const uint64_t anyZero = m64[0] | m64[1] | m64[2] | m64[3];
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

        if (anyZero != 0ULL) {
            pipe_barrier(PIPE_V);
            auto* decPtr = reinterpret_cast<__ubuf__ float*>(ub + offP3Work + 512U);
            const auto* origPtr = reinterpret_cast<const __gm__ uint32_t*>(gmX);
            auto* rawPtr = reinterpret_cast<__ubuf__ uint32_t*>(tileOutPtr);
            const uint32_t elems = tileRows * ROW;
            #pragma unroll(1)
            for (uint32_t pos = 0; pos < elems; pos += 4096U) {
                const uint32_t cnt = (elems - pos < 4096U) ? (elems - pos) : 4096U;
                const auto reps = static_cast<uint8_t>(cnt >> 6);
                vcmpv_eq(tmpMask, tileOutPtr + pos, zeroRow, reps, 1, 1, 1, 8, 8, 0);
                vconv_s162f32(decPtr, stagedArgPtr + tileStart * ROW + pos, reps, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vadds(decPtr, decPtr, 32768.0f, reps, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                for (uint32_t i = 0; i < cnt; i += ROW) {
                    uint64_t hits = m64[i >> 6];
                    while (hits) {
                        const uint32_t at = i + static_cast<uint32_t>(GetSFFValue<1>(hits));
                        const uint32_t w = static_cast<uint32_t>(static_cast<int32_t>(decPtr[at]));
                        if (w < edges) rawPtr[pos + at] = origPtr[w * ROW + (at & (ROW - 1U))];
                        hits &= hits - 1ULL;
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        }
    }

    __aicore__ inline void QueryPhase3(LocalTensor<uint8_t>& ubAnchor, uint32_t first, uint32_t last,
                                       uint32_t edges, uint32_t ptrOff, const uint64_t* emptyMask) {
        const uint32_t rows = last - first;
        const uint32_t elements = rows * ROW;
        auto* stagedArgPtr = StagedArg();
        auto* tileOutPtr = TileOutVal();
        const auto* ptrAddr = PtrBuf() + ptrOff;

        if (rows != 0U) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
            const auto* begFPtr = BegF();
            const auto* uValPtr = UpperVal();
            const auto* uIdxPtr = UpperIdx();
            auto* repBuf0 = reinterpret_cast<__ubuf__ uint16_t*>(ub + offP3Work + OFF_W_REPBUF0);
            auto* take = Mask0();

            bool tileMte3Pending = false;
            uint32_t crossP0[TILE_ROWS];
            uint32_t crossP1[TILE_ROWS];
            float begFStack[TILE_ROWS + 1];

            #pragma unroll(1)
            for (uint32_t tileStart = 0; tileStart < rows; tileStart += TILE_ROWS) {
                const uint32_t tileRows = (rows - tileStart < TILE_ROWS) ? (rows - tileStart) : TILE_ROWS;
                const bool isLastTile = (tileStart + TILE_ROWS >= rows);
                if (tileMte3Pending) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); tileMte3Pending = false; }
                set_mask_norm(); Mask64();
                vector_dup(tileOutPtr, 1.0f, static_cast<uint8_t>(tileRows), 1, 1, 8, 0);
                pipe_barrier(PIPE_V);

                uint32_t totalCross = 0, repCnt = 0;
                uint32_t eb = static_cast<uint32_t>(ptrAddr[tileStart]);
                begFStack[0] = begFPtr[tileStart];
                for (uint32_t lr = 0; lr < tileRows; ++lr) {
                    const uint32_t r = tileStart + lr;
                    const uint32_t ee = static_cast<uint32_t>(ptrAddr[r + 1U]);
                    begFStack[lr + 1U] = begFPtr[r + 1U];
                    if (eb < ee) {
                        const uint32_t bL = eb >> S_SHIFT;
                        const uint32_t bR = (ee - 1U) >> S_SHIFT;
                        const uint32_t gL = GroupOf(bL), gR = GroupOf(bR);
                        if (gL == gR) {
                            repBuf0[repCnt++] = static_cast<uint16_t>(lr | (3U << 8));
                        } else {
                            const uint32_t gap = gR - gL - 1U;
                            uint32_t st0 = upperEntries, st1 = upperEntries;
                            if (gap != 0U) {
                                const uint32_t lv = FloorLog(gap), w = 1U << lv;
                                const uint32_t tbl = lv * (numGroups + 1U) + 1U - w;
                                st0 = tbl + gL + 1U;
                                st1 = tbl + gR - w;
                            }
                            crossP0[totalCross] = bL | (bR << 16);
                            crossP1[totalCross] = lr | (st0 << 8) | (st1 << 20);
                            ++totalCross;
                        }
                    }
                    eb = ee;
                }

                if (totalCross != 0U) {
                    const uint32_t wb = offP3Work;
                    auto* u0Val = reinterpret_cast<__ubuf__ float*>(ub + wb + 12544U);
                    auto* u1Val = reinterpret_cast<__ubuf__ float*>(ub + wb + 14848U);
                    auto* u0Idx = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 16896U);
                    auto* u1Idx = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 18176U);
                    auto* iTmp = reinterpret_cast<__ubuf__ int16_t*>(ub + wb + 19200U);
                    auto* bVec = reinterpret_cast<__ubuf__ float*>(ub + wb + 20224U);
                    auto* eVec = reinterpret_cast<__ubuf__ float*>(ub + wb + 22272U);
                    auto* allMissL = ub + wb + 24320U;
                    auto* allMissR = ub + wb + 25344U;

                    bool needWaitV2Mte2[2] = {false, false};
                    set_mask_norm(); Mask64(); set_cmpmask(cmpMaskPtr0);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);

                    const uint32_t c0 = totalCross < BATCH_OUT ? totalCross : BATCH_OUT;
                    IssueDrip(0, crossP0, 0, 0, c0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

                    #pragma unroll(1)
                    for (uint32_t base = 0; base < totalCross; base += BATCH_OUT) {
                        const uint32_t finB = (base >> 3) & 1U;
                        const uint32_t nxtB = finB ^ 1U;
                        const event_t fEvt = finB ? EVENT_ID2 : EVENT_ID1;
                        const event_t nEvt = nxtB ? EVENT_ID2 : EVENT_ID1;
                        const uint32_t cnt = (totalCross - base < BATCH_OUT) ? (totalCross - base) : BATCH_OUT;
                        const auto fReps = static_cast<uint8_t>(cnt);
                        auto* sufB = reinterpret_cast<__ubuf__ float*>(ub + wb + finB * 6144U);
                        auto* preB = sufB + BATCH_OUT * WORDS;

                        const uint32_t nxtBase = base + BATCH_OUT;
                        const uint32_t nxtCnt = (nxtBase < totalCross)
                            ? ((totalCross - nxtBase < BATCH_OUT) ? (totalCross - nxtBase) : BATCH_OUT) : 0U;
                        const uint32_t d1End = nxtCnt < DRIP ? nxtCnt : DRIP;

                        // V-Step 1a: u0Val/u1Val under single Mask128() -> DRIP 1 -> u0Idx/u1Idx + bVec/eVec under Mask64()!
                        Mask128();
                        #pragma unroll(1)
                        for (uint32_t q = 0; q < cnt; ++q) {
                            const uint32_t p1 = crossP1[base + q];
                            CopyRowV(u0Val + q * ROW, uValPtr + ((p1 >> 8) & 0xFFFU) * ROW);
                            CopyRowV(u1Val + q * ROW, uValPtr + (p1 >> 20) * ROW);
                        }
                        if (d1End != 0U) {
                            if (needWaitV2Mte2[nxtB]) { wait_flag(PIPE_V, PIPE_MTE2, nEvt); needWaitV2Mte2[nxtB] = false; }
                            IssueDrip(nxtB, crossP0, nxtBase, 0, d1End);
                        }
                        Mask64();
                        #pragma unroll(1)
                        for (uint32_t q = 0; q < cnt; ++q) {
                            const uint32_t p1 = crossP1[base + q];
                            const uint32_t lr = p1 & 0xFFU;
                            CopyRowI(u0Idx + q * ROW, uIdxPtr + ((p1 >> 8) & 0xFFFU) * ROW);
                            CopyRowI(u1Idx + q * ROW, uIdxPtr + (p1 >> 20) * ROW);
                            vector_dup(bVec + q * ROW, begFStack[lr], 1, 1, 1, 8, 0);
                            vector_dup(eVec + q * ROW, begFStack[lr + 1U], 1, 1, 1, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                        FlatMergeRows(u0Val, u0Idx, u0Val, u0Idx, u1Val, u1Idx, cnt, take);

                        // V-Step 2: wait finB MTE2, direct repStride=12 merge sufB & preB, release finB!
                        wait_flag(PIPE_MTE2, PIPE_V, fEvt);
                        MergePktInto<true>(u0Val, u0Idx, sufB, iTmp, cnt, take);
                        pipe_barrier(PIPE_V);
                        MergePktInto<false>(u0Val, u0Idx, preB, iTmp, cnt, take);
                        set_flag(PIPE_V, PIPE_MTE2, fEvt);
                        needWaitV2Mte2[finB] = true;
                        pipe_barrier(PIPE_V);

                        // DRIP 2 AFTER V-Step 2 (<=4 queries = <=8 GmToUb!)
                        if (nxtCnt != 0U) {
                            if (nxtCnt > DRIP) IssueDrip(nxtB, crossP0, nxtBase, DRIP, nxtCnt);
                            set_flag(PIPE_MTE2, PIPE_V, nEvt);
                        }

                        // V-Step 3: vconv + vor scatter + back-to-back vcmpv!
                        vconv_s162f32(u1Val, u0Idx, fReps, 1, 1, 8, 4);
                        #pragma unroll(1)
                        for (uint32_t q = 0; q < cnt; ++q) {
                            CopyRowI(stagedArgPtr + (tileStart + (crossP1[base + q] & 0xFFU)) * ROW, u0Idx + q * ROW);
                        }
                        Mask128();
                        #pragma unroll(1)
                        for (uint32_t q = 0; q < cnt; ++q) {
                            CopyRowV(tileOutPtr + (crossP1[base + q] & 0xFFU) * ROW, u0Val + q * ROW);
                        }
                        Mask64();
                        pipe_barrier(PIPE_V);
                        vcmpv_lt(allMissL + base * 8U, u1Val, bVec, fReps, 1, 1, 1, 8, 8, 8);
                        vcmpv_ge(allMissR + base * 8U, u1Val, eVec, fReps, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }

                    if (needWaitV2Mte2[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    if (needWaitV2Mte2[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    const auto* mL64 = reinterpret_cast<const __ubuf__ uint64_t*>(allMissL);
                    const auto* mR64 = reinterpret_cast<const __ubuf__ uint64_t*>(allMissR);
                    #pragma unroll(1)
                    for (uint32_t i = 0; i < totalCross; ++i) {
                        const uint32_t f = (mL64[i] ? 1U : 0U) | (mR64[i] ? 2U : 0U);
                        if (f != 0U) {
                            repBuf0[repCnt++] = static_cast<uint16_t>((crossP1[i] & 0xFFU) | (f << 8));
                        }
                    }
                }

                if (repCnt != 0U) {
                    ResolveTileRepair(ptrAddr, begFStack, repCnt, tileStart, tileOutPtr, stagedArgPtr);
                }

                if (isLastTile) {
                    pipe_barrier(PIPE_MTE2);
                    ffts_cross_core_sync(PIPE_MTE2, 0x0801);
                }

                FastZeroRepairAndEmptyZero(tileOutPtr, stagedArgPtr, tileStart, tileRows, edges, emptyMask);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                UbToGm(gmY + (first + tileStart) * ROW, tileOutPtr, static_cast<uint16_t>(tileRows << 3));
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                tileMte3Pending = true;
            }
            if (tileMte3Pending) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        } else {
            pipe_barrier(PIPE_MTE2);
            ffts_cross_core_sync(PIPE_MTE2, 0x0801);
        }

        const uint32_t protArgLocal = first < protectedArgRows
            ? ((last < protectedArgRows ? last : protectedArgRows) - first) : 0U;
        const uint32_t protArgElems = protArgLocal * ROW;
        const uint32_t deadCap = ((offStagedArg - P23_BASE) >> 3) & ~63U;
        const uint32_t maxPre = deadCap < 8192U ? deadCap : 8192U;
        const uint32_t preArg = protArgElems < maxPre ? protArgElems : maxPre;

        // 1-callsite argOut expansion across 3 passes (#pragma unroll(1) -> 1 Cast<int64_t> in ELF!)
        constexpr uint32_t CHUNK = 2048;
        const uint32_t base = offTileOut;
        #pragma unroll(1)
        for (uint32_t pass = 0; pass < 3U; ++pass) {
            const uint32_t startElem = (pass == 0U) ? protArgElems : ((pass == 1U) ? 0U : preArg);
            const uint32_t totalElems = (pass == 0U) ? (elements - protArgElems)
                : ((pass == 1U) ? preArg : (protArgElems - preArg));
            bool pending[2] = {false, false};
            uint32_t b = 0;
            #pragma unroll(1)
            for (uint32_t off = 0; off < totalElems; off += CHUNK) {
                const uint32_t cnt = (totalElems - off < CHUNK) ? (totalElems - off) : CHUNK;
                const event_t evt = b ? EVENT_ID2 : EVENT_ID1;
                if (pass != 1U && pending[b]) { wait_flag(PIPE_MTE3, PIPE_V, evt); pending[b] = false; }
                const uint32_t decOff = (pass == 1U) ? base : (base + b * 8192U);
                const uint32_t expOff = (pass == 1U) ? (P23_BASE + off * 8U) : (base + 16384U + b * 16384U);
                auto* decPtr = reinterpret_cast<__ubuf__ float*>(ub + decOff);
                const auto reps = static_cast<uint8_t>(cnt >> 6);
                set_mask_norm(); Mask64();
                vconv_s162f32(decPtr, stagedArgPtr + startElem + off, reps, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vadds(decPtr, decPtr, 32768.0f, reps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                auto decT = ubAnchor[decOff].ReinterpretCast<float>();
                auto expT = ubAnchor[expOff].ReinterpretCast<int64_t>();
                Cast(expT, decT, RoundMode::CAST_TRUNC, cnt);
                if (pass != 1U) {
                    set_flag(PIPE_V, PIPE_MTE3, evt);
                    wait_flag(PIPE_V, PIPE_MTE3, evt);
                    UbToGm(gmArg + first * ROW + startElem + off,
                           reinterpret_cast<const __ubuf__ int64_t*>(ub + expOff),
                           static_cast<uint16_t>(cnt >> 2));
                    set_flag(PIPE_MTE3, PIPE_V, evt);
                    pending[b] = true;
                    b ^= 1U;
                } else {
                    pipe_barrier(PIPE_V);
                }
            }
            if (pending[0]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            if (pending[1]) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

            if (pass == 1U) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag_dev(8);
                set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                if (preArg != 0U) {
                    UbToGm(gmArg + first * ROW, reinterpret_cast<const __ubuf__ int64_t*>(ub + P23_BASE),
                           static_cast<uint16_t>(preArg >> 2));
                }
            }
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                               const SegmentMinCsrTilingData& data) {
        const uint32_t edges = static_cast<uint32_t>(data.edges);
        const uint32_t rows = static_cast<uint32_t>(data.rows);
        const uint32_t cores = GetBlockNum();

        numBlocks = (edges + S - 1U) >> S_SHIFT;
        groupBlocks = (numBlocks + cores - 1U) / cores;
        numGroups = (numBlocks + groupBlocks - 1U) / groupBlocks;
        invMgMul = (groupBlocks > 1U) ? ((1048576U + groupBlocks - 1U) / groupBlocks) : 0U;
        upperEntries = data.summaryRows;
        upperSlotsAlign = ((upperEntries + 1U) + 3U) & ~1U;
        mgAlign = (groupBlocks + 1U) & ~1U;
        mgSlot = mgAlign + 2U;

        gmX = reinterpret_cast<const __gm__ float*>(src);
        gmY = reinterpret_cast<__gm__ float*>(out);
        gmPtr = reinterpret_cast<const __gm__ int64_t*>(indptr);
        gmArg = reinterpret_cast<__gm__ int64_t*>(argOut);

        auto* argF = reinterpret_cast<__gm__ float*>(argOut);
        gmPre = argF;
        gmSuf = argF + static_cast<uint64_t>(numBlocks) * WORDS;
        gmLeaf = argF + 2ULL * static_cast<uint64_t>(numBlocks) * WORDS;
        gmTot = argF + 3ULL * static_cast<uint64_t>(numBlocks) * WORDS;
        const uint64_t usedBytes = (3ULL * numBlocks + numGroups) * WORDS * sizeof(float);
        protectedArgRows = static_cast<uint32_t>((usedBytes + ROW * sizeof(int64_t) - 1ULL) / (ROW * sizeof(int64_t)));

        const uint32_t first = rows * GetBlockIdx() / cores;
        const uint32_t last = rows * (GetBlockIdx() + 1U) / cores;
        const uint32_t local = last - first;
        const uint32_t ptrBase = first & ~3U;
        const uint32_t ptrOff = first - ptrBase;
        const uint32_t ptrReadElems = ((ptrOff + local + 1U) + 3U) & ~3U;
        vecRowsPtr = (((local + 1U) + ROW - 1U) / ROW) * ROW;

        offUpperVal = P23_BASE;
        offUpperIdx = offUpperVal + upperSlotsAlign * 256U;
        offStagedArg = offUpperIdx + upperSlotsAlign * 128U;
        offBegF = offStagedArg + Align256(local * ROW * sizeof(int16_t));
        offTileOut = offBegF + vecRowsPtr * sizeof(float);
        offP3Work = offTileOut + TILE_ROWS * ROW * sizeof(float);

        const uint32_t p1aBytes = P1_LEAVES_BASE + mgAlign * 256U + mgSlot * 128U;
        const uint32_t p3Bytes = offP3Work + P3_WORK_BYTES;
        offPtrBuf = Align256(p1aBytes > p3Bytes ? p1aBytes : p3Bytes);

        // ZERO TPipe! Direct bare UB anchor!
        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, UB_BUDGET);
        ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());

        GmToUb(PtrBuf(), gmPtr + ptrBase, static_cast<uint16_t>(ptrReadElems >> 2));

        InitMeta();
        PublishPhase1(edges);

        uint64_t emptyMask[8];
        PrecomputeInBarrier1Shadow(local, edges, ptrOff, emptyMask);
        BuildUpperStInUb();
        QueryPhase3(ubAnchor, first, last, edges, ptrOff, emptyMask);
    }
};

}  // namespace smcsr
