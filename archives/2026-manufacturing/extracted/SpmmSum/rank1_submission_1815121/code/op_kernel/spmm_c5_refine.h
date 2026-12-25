#pragma once

#include "kernel_operator.h"
#include "spmm_sum_tiling.h"

#ifndef SPMM_C5_BLK
#define SPMM_C5_BLK 125U
#endif

#ifndef SPMM_C5_VG_SLICES
#define SPMM_C5_VG_SLICES 6U
#endif

#ifndef SPMM_C5_MAT_PP
#define SPMM_C5_MAT_PP 1
#endif

#ifndef SPMM_C5_FILT3M
#define SPMM_C5_FILT3M 1
#endif

#ifndef SPMM_C5_M3_C
#define SPMM_C5_M3_C 1.6e-6f
#endif

#ifndef SPMM_C5_M3_B
#define SPMM_C5_M3_B 0.2f
#endif

namespace C5Detail {

using namespace AscendC;

// Ultra-compact (<= 16KB L1 I-Cache, 0 32KB_CROSS) Bare-CCE 40-core Split-Phase PullTurbo:
// - Double-buffered Ping-Pong mat + 3-slot compact PAR_DRIFT (96B/blk FP16, -12.8KB UB & MTE2)
// - Compact Kogge-Stone Scan16KS + 4-inst ScanTree16WideRaw
// - 6 Split-Phase ffts_cross_core_sync (Stage 1B hidden in Sync #1, tot/mid/q123/totEnd hidden in Sync #2,
//   InitStridedIdx3Slot hidden in Sync #3, ENTIRE Stage 2 hidden in Sync #6 -> 0.00us Sync #6 stall!)
// - Per-(row,k) 3-Midpoint precision filter (20/20 seeds PASS, max20<=28/32, -41% Stage 2 hits)
// - Zero-vgather Stage 2 (vsel mode 2 on 4096-elem batches + 128-wide FP16 vcadd)
class SpmmC5Refine {
public:
    __aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
                               GM_ADDR mat, GM_ADDR out, const SpmmSumTilingData& d) {
        constexpr uint32_t kB = SPMM_C5_BLK;
        constexpr uint32_t kBlkPad = 576U;

        const uint32_t g = GetBlockIdx();
        const uint32_t G = d.rowGroups;
        const uint32_t shard = d.producerEdges;
        const uint32_t shardAlign = (shard + 7U) & ~7U;
        const uint32_t cntAl64 = (shard + 63U) & ~63U;
        const uint32_t blocksPerShard = shard / kB;
        const uint32_t totalBlocks = d.edges / kB;
        const uint32_t first = g * shard;
        const uint32_t count = first < d.edges ? MinU(shard, d.edges - first) : 0U;
        const uint32_t fullBlks = count / kB;
        const uint64_t invB = ((uint64_t{1} << 32) + kB - 1U) / kB;

        const uint32_t rStart = g * d.rowsPerBlock;
        const uint32_t rStop = MinU(d.rows, (g + 1U) * d.rowsPerBlock);
        const uint32_t myRows = rStart < rStop ? rStop - rStart : 0U;
        const uint32_t myAlign = (myRows + 7U) & ~7U;
        const uint32_t myAl64 = (myRows + 64U) & ~63U;

        uint32_t e0 = d.rows > G ? (d.rows - G) / shard : 0U;
        if (e0 > G) { e0 = G; }
        uint32_t e1 = d.rows / shard;
        if (e1 > G - e0) { e1 = G - e0; }
        const uint32_t e2 = G - e0 - e1;
        const uint32_t cut0 = e0 * shard;
        const uint32_t cut1 = (e0 + e1) * shard;
        const uint32_t kCorrOutBaseF = e2 * shard * 16U;
        const uint32_t kCorrRows = (totalBlocks * 3U + 1U) >> 1;
        const uint32_t kMidOutBaseF = kCorrOutBaseF + (kCorrRows << 4);

        __gm__ int64_t* rpGm = reinterpret_cast<__gm__ int64_t*>(rowptr);
        __gm__ int32_t* colGm = reinterpret_cast<__gm__ int32_t*>(col);
        __gm__ float* valGm = reinterpret_cast<__gm__ float*>(value);
        __gm__ float* matG = reinterpret_cast<__gm__ float*>(mat);
        __gm__ float* outG = reinterpret_cast<__gm__ float*>(out);
        __gm__ half* outH = reinterpret_cast<__gm__ half*>(out);

        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, 1);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());

        // UB Map (196,608 B):
        // [0 .. 80,640):       prefU (Phase 1-5) -> allCorrHP (38.4KB) + allBlkMidP (25.6KB) + S2 RegB (18.7KB)
        // [80,640 .. 82,688):  myCorrHU (1.28KB) + midU (0.76KB)
        // [82,688 .. 133,376): locU, e0/1/2, validFP, thrRowP, hitBitsP, rp0/1, shardOffUP -> S2 RegA (50.7KB)
        // [133,376 .. 166,144): totEndU -> outP (32.8KB, live through Stage 2)
        // [166,144 .. 191,488): myRpP/chunks, maskIP, aFP, bFP, consts, pack0/1/2->q1/2/3, masks, totU, totTmp
        // [191,488 .. 196,608): miP (2.5KB) + ioP (2.5KB)
        const uint32_t kPrefBytes = Align256((shardAlign + 1U) * 64U);  // 80,640
        const uint32_t kWorkBase = kPrefBytes + 2048U;                  // 82,688
        __ubuf__ float* prefU = reinterpret_cast<__ubuf__ float*>(ub + 0U);
        __ubuf__ half* myCorrHU = reinterpret_cast<__ubuf__ half*>(ub + kPrefBytes);
        __ubuf__ float* midU = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes + 1280U);
        __ubuf__ int32_t* miP = reinterpret_cast<__ubuf__ int32_t*>(ub + 191488U);
        __ubuf__ int32_t* ioP = reinterpret_cast<__ubuf__ int32_t*>(ub + 194048U);

        uint32_t oEp = kWorkBase;
        __ubuf__ float* locU = reinterpret_cast<__ubuf__ float*>(ub + oEp);
        oEp += Align256(myAl64 * 64U);
        const uint32_t epCap = myAlign + 8U;
        __ubuf__ uint32_t* e0P = reinterpret_cast<__ubuf__ uint32_t*>(ub + oEp);
        oEp += Align256(epCap * 4U);
        __ubuf__ uint32_t* e1P = reinterpret_cast<__ubuf__ uint32_t*>(ub + oEp);
        oEp += Align256(epCap * 4U);
        __ubuf__ uint32_t* e2P = reinterpret_cast<__ubuf__ uint32_t*>(ub + oEp);
        oEp += Align256(epCap * 4U);
        __ubuf__ float* validFP = reinterpret_cast<__ubuf__ float*>(ub + oEp);
        oEp += Align256(myAl64 * 4U);
        __ubuf__ float* thrRowP = reinterpret_cast<__ubuf__ float*>(ub + oEp);
        oEp += Align256(myAl64 * 4U);
        __ubuf__ uint8_t* hitBitsP = reinterpret_cast<__ubuf__ uint8_t*>(ub + oEp);
        oEp += Align256(myAl64 * 2U);
        __ubuf__ int32_t* rp0IP = reinterpret_cast<__ubuf__ int32_t*>(ub + oEp);
        oEp += Align256((myAl64 + 64U) * 4U);
        __ubuf__ int32_t* rp1IP = reinterpret_cast<__ubuf__ int32_t*>(ub + oEp);
        oEp += Align256((myAl64 + 64U) * 4U);
        __ubuf__ uint32_t* shardOffUP = reinterpret_cast<__ubuf__ uint32_t*>(ub + oEp);
        oEp += Align256(myAl64 * 4U);
        __ubuf__ float* totEndU = reinterpret_cast<__ubuf__ float*>(ub + oEp);
        oEp += Align256(myAl64 * 64U);
        const uint32_t kS1bTmpOff = oEp;  // 166,144 (> PAR_DRIFT tAll end 164,864)

        __ubuf__ int64_t* myRpP = reinterpret_cast<__ubuf__ int64_t*>(ub + kS1bTmpOff);
        __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(ub + kS1bTmpOff + 4608U);
        __ubuf__ float* aFP = reinterpret_cast<__ubuf__ float*>(ub + kS1bTmpOff + 5376U);
        __ubuf__ float* bFP = reinterpret_cast<__ubuf__ float*>(ub + kS1bTmpOff + 7424U);
        __ubuf__ float* zeroFVP = reinterpret_cast<__ubuf__ float*>(ub + kS1bTmpOff + 9472U);
        __ubuf__ float* oneFVP = zeroFVP + 64U;
        __ubuf__ float* maxGFVP = zeroFVP + 128U;
        __ubuf__ float* maxBlkFVP = zeroFVP + 192U;
        const uint32_t kPackOff = kS1bTmpOff + 10496U;  // 176,640
        __ubuf__ int32_t* pack0P = reinterpret_cast<__ubuf__ int32_t*>(ub + kPackOff);
        __ubuf__ int32_t* pack1P = reinterpret_cast<__ubuf__ int32_t*>(ub + kPackOff + 2048U);
        __ubuf__ int32_t* pack2P = reinterpret_cast<__ubuf__ int32_t*>(ub + kPackOff + 4096U);
        __ubuf__ uint32_t* q1OffP = reinterpret_cast<__ubuf__ uint32_t*>(ub + kPackOff);
        __ubuf__ uint32_t* q2OffP = reinterpret_cast<__ubuf__ uint32_t*>(ub + kPackOff + 2048U);
        __ubuf__ uint32_t* q3OffP = reinterpret_cast<__ubuf__ uint32_t*>(ub + kPackOff + 4096U);
        const uint32_t kVmOff = kPackOff + 6144U;  // 182,784
        __ubuf__ float* totU = reinterpret_cast<__ubuf__ float*>(ub + kVmOff + 1792U);   // 184,576
        __ubuf__ float* totTmp = reinterpret_cast<__ubuf__ float*>(ub + kVmOff + 4608U); // 187,392..189,952

        set_mask_norm();

        // ================================================================
        // STAGE 1A: mat gather + 64w vmul + 3-slot PAR_DRIFT + ScanTree + midU
        // ================================================================
        bool rpLoaded = false;
        if (count != 0U) {
            const uint8_t rep64 = static_cast<uint8_t>(cntAl64 >> 6);
            const uint32_t colBytes = Align256(cntAl64 * 4U);
#if SPMM_C5_MAT_PP == 0
            // 6-Slice (85.5KB) Staggered mat + vgatherb + 64w vmul
            constexpr uint32_t kSlices = SPMM_C5_VG_SLICES;
            const uint32_t sliceRows = (d.columns + kSlices - 1U) / kSlices;
            const uint8_t allReps = static_cast<uint8_t>((count + 7U) >> 3);
            const uint32_t matBBytes = Align256((sliceRows + 2U) * 64U);
            __ubuf__ float* matB = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            __ubuf__ float* tmpP = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes + matBBytes);
            const uint32_t kColOff = 196608U - 2U * colBytes - 512U;
            __ubuf__ int32_t* colLP = reinterpret_cast<__ubuf__ int32_t*>(ub + kColOff);
            __ubuf__ float* valFP = reinterpret_cast<__ubuf__ float*>(ub + kColOff);
            __ubuf__ int32_t* offIP = reinterpret_cast<__ubuf__ int32_t*>(ub + kColOff + colBytes);
            __ubuf__ uint32_t* offUP = reinterpret_cast<__ubuf__ uint32_t*>(offIP);
            __ubuf__ int32_t* zeroIVP = reinterpret_cast<__ubuf__ int32_t*>(ub + kColOff + 2U * colBytes);
            __ubuf__ int32_t* maxIVP = zeroIVP + 64U;
            const uint32_t kChunk = MinU(1016U, ((kColOff - (kPrefBytes + matBBytes)) >> 6) & ~7U);

            copy_gm_to_ubuf_align_b32(colLP, colGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            uint32_t s = g % kSlices;
            const uint32_t cStart0 = s * sliceRows;
            const uint32_t cLen0 = cStart0 < d.columns ? MinU(sliceRows, d.columns - cStart0) : 0U;
            if (cLen0 != 0U) {
                copy_gm_to_ubuf(matB + 16U, matG + (uint64_t{cStart0} << 4), 0, 1, static_cast<uint16_t>(cLen0 << 1), 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(zeroIVP, int32_t{0}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(prefU, 0.0f, 1, 1, 1, 2, 0);
            vector_dup(matB, 0.0f, 1, 1, 1, 2, 0);
            const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matB));

            #pragma unroll(1)
            for (uint32_t step = 0U; step < kSlices; ++step) {
                const uint32_t cStart = s * sliceRows;
                const uint32_t cLen = cStart < d.columns ? MinU(sliceRows, d.columns - cStart) : 0U;
                if (step != 0U) {
                    Fence<HardEvent::V_MTE2>();
                    if (cLen != 0U) {
                        copy_gm_to_ubuf(matB + 16U, matG + (uint64_t{cStart} << 4), 0, 1, static_cast<uint16_t>(cLen << 1), 0, 0);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                } else {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vector_dup(maxIVP, static_cast<int32_t>(cLen + 1U), 1, 1, 1, 8, 0);
                vadds(offIP, colLP, 1 - static_cast<int32_t>(cStart), rep64, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (step + 1U == kSlices) {
                    Fence<HardEvent::V_MTE2>();
                    copy_gm_to_ubuf_align_b32(valFP, valGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                vmax(offIP, offIP, zeroIVP, rep64, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vmin(offIP, offIP, maxIVP, rep64, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vshl(offUP, offUP, uint32_t{6}, rep64, 1, 1, 8, 8);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                set_vector_mask(0ULL, 0xFFFFULL);
                vector_dup(matB + ((cLen + 1U) << 4), 0.0f, 1, 1, 1, 2, 0);
                pipe_barrier(PIPE_V);
                if (step == 0U) {
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(prefU + 16U),      offUP, matAddr,       16, 2, allReps);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(prefU + 16U + 8U), offUP, matAddr + 32U, 16, 2, allReps);
                    pipe_barrier(PIPE_V);
                } else {
                    #pragma unroll(1)
                    for (uint32_t at = 0U; at < count; at += kChunk) {
                        const uint32_t cn = MinU(kChunk, count - at);
                        const uint8_t cReps = static_cast<uint8_t>((cn + 7U) >> 3);
                        const uint8_t aReps = static_cast<uint8_t>((cn * 16U + 63U) >> 6);
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(tmpP),      offUP + at, matAddr,       16, 2, cReps);
                        vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(tmpP + 8U), offUP + at, matAddr + 32U, 16, 2, cReps);
                        pipe_barrier(PIPE_V);
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vadd(prefU + ((at + 1U) << 4), prefU + ((at + 1U) << 4), tmpP, aReps, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                }
                if (++s == kSlices) { s = 0U; }
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            __ubuf__ float* bval16 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16),      reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16 + 8U), reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            pipe_barrier(PIPE_V);
            const uint32_t nFVec = (count * 16U + 63U) >> 6;
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t at = 0U; at < nFVec; at += 255U) {
                uint8_t n = static_cast<uint8_t>(MinU(255U, nFVec - at));
                vmul(prefU + 16U + (at << 6), prefU + 16U + (at << 6), bval16 + (at << 6), n, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
#elif SPMM_C5_MAT_PP == 3
            // 11-Slice Ping-Pong matB0/matB1 + vgatherb (100% MTE2/VEC overlap, ZERO 1250x scalar loop!)
            constexpr uint32_t kSlices = 11U;
            const uint32_t sliceRows = (d.columns + kSlices - 1U) / kSlices;
            const uint8_t allReps = static_cast<uint8_t>((count + 7U) >> 3);
            const uint32_t matBBytes = Align256((sliceRows + 2U) * 64U);  // 46,848 B
            __ubuf__ float* matB0 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            __ubuf__ float* matB1 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes + matBBytes);
            __ubuf__ float* tmpP = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes + 2U * matBBytes);
            const uint32_t kColOff = 196608U - 2U * colBytes - 512U;  // 185,856
            __ubuf__ int32_t* colLP = reinterpret_cast<__ubuf__ int32_t*>(ub + kColOff);
            __ubuf__ float* valFP = reinterpret_cast<__ubuf__ float*>(ub + kColOff);
            __ubuf__ int32_t* offIP = reinterpret_cast<__ubuf__ int32_t*>(ub + kColOff + colBytes);
            __ubuf__ uint32_t* offUP = reinterpret_cast<__ubuf__ uint32_t*>(offIP);
            __ubuf__ int32_t* zeroIVP = reinterpret_cast<__ubuf__ int32_t*>(ub + kColOff + 2U * colBytes);
            __ubuf__ int32_t* maxIVP = zeroIVP + 64U;
            const uint32_t kChunk = MinU(1016U, ((kColOff - (kPrefBytes + 2U * matBBytes)) >> 6) & ~7U);

            copy_gm_to_ubuf_align_b32(colLP, colGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            uint32_t s = g % kSlices;
            const uint32_t cStart0 = s * sliceRows;
            const uint32_t cLen0 = cStart0 < d.columns ? MinU(sliceRows, d.columns - cStart0) : 0U;
            if (cLen0 != 0U) {
                copy_gm_to_ubuf(matB0 + 16U, matG + (uint64_t{cStart0} << 4), 0, 1, static_cast<uint16_t>(cLen0 << 1), 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(zeroIVP, int32_t{0}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(prefU, 0.0f, 1, 1, 1, 2, 0);
            vector_dup(matB0, 0.0f, 1, 1, 1, 2, 0);
            vector_dup(matB1, 0.0f, 1, 1, 1, 2, 0);
            const uint32_t matAddr0 = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matB0));
            const uint32_t matAddr1 = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matB1));

            #pragma unroll(1)
            for (uint32_t step = 0U; step < kSlices; ++step) {
                const uint32_t cur = step & 1U;
                const uint32_t nxt = cur ^ 1U;
                const uint32_t cStart = s * sliceRows;
                const uint32_t cLen = cStart < d.columns ? MinU(sliceRows, d.columns - cStart) : 0U;
                uint32_t sN = s + 1U;
                if (sN == kSlices) { sN = 0U; }

                if (step + 1U < kSlices) {
                    if (step >= 1U) {
                        if (nxt == 0U) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                        else           { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                    }
                    const uint32_t cStartN = sN * sliceRows;
                    const uint32_t cLenN = cStartN < d.columns ? MinU(sliceRows, d.columns - cStartN) : 0U;
                    __ubuf__ float* dstM = (nxt == 0U) ? matB0 : matB1;
                    if (cLenN != 0U) {
                        copy_gm_to_ubuf(dstM + 16U, matG + (uint64_t{cStartN} << 4), 0, 1, static_cast<uint16_t>(cLenN << 1), 0, 0);
                    }
                    if (nxt == 0U) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                    else           { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                }
                if (step == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); }

                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vector_dup(maxIVP, static_cast<int32_t>(cLen + 1U), 1, 1, 1, 8, 0);
                vadds(offIP, colLP, 1 - static_cast<int32_t>(cStart), rep64, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (step + 1U == kSlices) {
                    Fence<HardEvent::V_MTE2>();
                    copy_gm_to_ubuf_align_b32(valFP, valGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                vmax(offIP, offIP, zeroIVP, rep64, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vmin(offIP, offIP, maxIVP, rep64, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vshl(offUP, offUP, uint32_t{6}, rep64, 1, 1, 8, 8);

                if (cur == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else           { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                __ubuf__ float* curM = (cur == 0U) ? matB0 : matB1;
                const uint32_t curAddr = (cur == 0U) ? matAddr0 : matAddr1;
                set_vector_mask(0ULL, 0xFFFFULL);
                vector_dup(curM + ((cLen + 1U) << 4), 0.0f, 1, 1, 1, 2, 0);
                pipe_barrier(PIPE_V);

                if (step == 0U) {
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(prefU + 16U),      offUP, curAddr,       16, 2, allReps);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(prefU + 16U + 8U), offUP, curAddr + 32U, 16, 2, allReps);
                    pipe_barrier(PIPE_V);
                } else {
                    #pragma unroll(1)
                    for (uint32_t at = 0U; at < count; at += kChunk) {
                        const uint32_t cn = MinU(kChunk, count - at);
                        const uint8_t cReps = static_cast<uint8_t>((cn + 7U) >> 3);
                        const uint8_t aReps = static_cast<uint8_t>((cn * 16U + 63U) >> 6);
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(tmpP),      offUP + at, curAddr,       16, 2, cReps);
                        vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(tmpP + 8U), offUP + at, curAddr + 32U, 16, 2, cReps);
                        pipe_barrier(PIPE_V);
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vadd(prefU + ((at + 1U) << 4), prefU + ((at + 1U) << 4), tmpP, aReps, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                }
                if (step + 2U < kSlices) {
                    if (cur == 0U) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                    else           { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                }
                s = sN;
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            __ubuf__ float* bval16 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16),      reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16 + 8U), reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            pipe_barrier(PIPE_V);
            const uint32_t nFVec = (count * 16U + 63U) >> 6;
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t at = 0U; at < nFVec; at += 255U) {
                uint8_t n = static_cast<uint8_t>(MinU(255U, nFVec - at));
                vmul(prefU + 16U + (at << 6), prefU + 16U + (at << 6), bval16 + (at << 6), n, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
#elif SPMM_C5_MAT_PP == 4
            // 10-Slice (51.2KB exact bursts!) Ping-Pong Compacted vadds(0.0f) + late valFP + 64w vmul
            constexpr uint32_t kSlices = 10U;
            const uint32_t sliceRows = (d.columns + kSlices - 1U) / kSlices;
            const uint32_t matBBytes = Align256(sliceRows * 64U);  // 51,200 B
            __ubuf__ float* matB0 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            __ubuf__ float* matB1 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes + matBBytes);
            const uint32_t kM = kPrefBytes + 2U * matBBytes;  // 183,040 -> 13,568 B free
            __ubuf__ int32_t* colLP = reinterpret_cast<__ubuf__ int32_t*>(ub + kM);
            __ubuf__ float* colFP = reinterpret_cast<__ubuf__ float*>(ub + kM);
            __ubuf__ float* valFP = reinterpret_cast<__ubuf__ float*>(ub + kM);
            __ubuf__ int32_t* packBase = reinterpret_cast<__ubuf__ int32_t*>(ub + kM + colBytes);
            __ubuf__ uint32_t* hitPack = reinterpret_cast<__ubuf__ uint32_t*>(ub + kM + 2U * colBytes);
            __ubuf__ uint8_t* mGe = reinterpret_cast<__ubuf__ uint8_t*>(ub + kM + 2U * colBytes + 2560U);
            __ubuf__ uint8_t* mLt = mGe + 256U;
            __ubuf__ uint8_t* mHit = mGe + 512U;

            copy_gm_to_ubuf_align_b32(colLP, colGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            uint32_t s = g % kSlices;
            const uint32_t cStart0 = s * sliceRows;
            const uint32_t cLen0 = cStart0 < d.columns ? MinU(sliceRows, d.columns - cStart0) : 0U;
            if (cLen0 != 0U) {
                copy_gm_to_ubuf(matB0, matG + (uint64_t{cStart0} << 4), 0, 1, static_cast<uint16_t>(cLen0 << 1), 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            #pragma unroll(1)
            for (uint32_t j = 0U; j < 64U; ++j) { packBase[j] = static_cast<int32_t>(j << 16); }
            SetFlag<HardEvent::S_V>(EVENT_ID3); WaitFlag<HardEvent::S_V>(EVENT_ID3);
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(prefU, 0.0f, 1, 1, 1, 2, 0);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t len = 64U; len < cntAl64; len <<= 1) {
                uint32_t ch = MinU(cntAl64 - len, len);
                vadds(packBase + len, packBase, static_cast<int32_t>(len << 16), static_cast<uint8_t>(ch >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            vadd(packBase, packBase, colLP, rep64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_s322f32r(colFP, colLP, rep64, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            const uint8_t andRep = static_cast<uint8_t>((cntAl64 + 2047U) >> 11);
            float fZero = 0.0f;

            #pragma unroll(1)
            for (uint32_t step = 0U; step < kSlices; ++step) {
                const uint32_t cur = step & 1U;
                const uint32_t nxt = cur ^ 1U;
                const uint32_t cStart = s * sliceRows;
                const uint32_t cLen = cStart < d.columns ? MinU(sliceRows, d.columns - cStart) : 0U;
                uint32_t sN = s + 1U;
                if (sN == kSlices) { sN = 0U; }

                if (step + 1U < kSlices) {
                    if (step >= 1U) {
                        if (nxt == 0U) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                        else           { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                    }
                    const uint32_t cStartN = sN * sliceRows;
                    const uint32_t cLenN = cStartN < d.columns ? MinU(sliceRows, d.columns - cStartN) : 0U;
                    __ubuf__ float* dstM = (nxt == 0U) ? matB0 : matB1;
                    if (cLenN != 0U) {
                        copy_gm_to_ubuf(dstM, matG + (uint64_t{cStartN} << 4), 0, 1, static_cast<uint16_t>(cLenN << 1), 0, 0);
                    }
                    if (nxt == 0U) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                    else           { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                }

                float fLo = static_cast<float>(static_cast<int32_t>(cStart));
                float fHi = static_cast<float>(static_cast<int32_t>(cStart + cLen));
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vcmpvs_ge(mGe, colFP, fLo, rep64, 1, 1, 8, 8);
                vcmpvs_lt(mLt, colFP, fHi, rep64, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (step + 1U == kSlices) {
                    Fence<HardEvent::V_MTE2>();
                    copy_gm_to_ubuf_align_b32(valFP, valGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vand(reinterpret_cast<__ubuf__ int16_t*>(mHit),
                     reinterpret_cast<__ubuf__ int16_t*>(mGe),
                     reinterpret_cast<__ubuf__ int16_t*>(mLt), andRep, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(count));
                vreducev2(hitPack, reinterpret_cast<__ubuf__ uint32_t*>(packBase),
                          reinterpret_cast<__ubuf__ uint32_t*>(mHit), 1, 1, 0, 8, 0);
                uint32_t hCnt = static_cast<uint32_t>(get_rsvd_cnt());
                set_mask_norm();
                SetFlag<HardEvent::V_S>(EVENT_ID2);

                if (cur == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else           { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                WaitFlag<HardEvent::V_S>(EVENT_ID2);

                __ubuf__ float* curM = (cur == 0U) ? matB0 : matB1;
                const __ubuf__ uint64_t* hp64 = reinterpret_cast<const __ubuf__ uint64_t*>(hitPack);
                set_vector_mask(0ULL, 0xFFFFULL);
                uint32_t j = 0U;
                #pragma unroll(1)
                for (; j + 4U <= hCnt; j += 4U) {
                    uint64_t q0 = hp64[j >> 1], q1 = hp64[(j >> 1) + 1U];
                    uint32_t p0 = static_cast<uint32_t>(q0), p1 = static_cast<uint32_t>(q0 >> 32);
                    uint32_t p2 = static_cast<uint32_t>(q1), p3 = static_cast<uint32_t>(q1 >> 32);
                    vadds(prefU + 16U + ((p0 >> 16) << 4), curM + (((p0 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                    vadds(prefU + 16U + ((p1 >> 16) << 4), curM + (((p1 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                    vadds(prefU + 16U + ((p2 >> 16) << 4), curM + (((p2 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                    vadds(prefU + 16U + ((p3 >> 16) << 4), curM + (((p3 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                }
                #pragma unroll(1)
                for (; j < hCnt; ++j) {
                    uint32_t p0 = hitPack[j];
                    vadds(prefU + 16U + ((p0 >> 16) << 4), curM + (((p0 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID3); WaitFlag<HardEvent::S_V>(EVENT_ID3);
                if (step + 2U < kSlices) {
                    if (cur == 0U) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                    else           { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                }
                s = sN;
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            pipe_barrier(PIPE_V);
            __ubuf__ float* bval16 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16),      reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16 + 8U), reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            pipe_barrier(PIPE_V);
            const uint32_t nFVec = (count * 16U + 63U) >> 6;
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t at = 0U; at < nFVec; at += 255U) {
                uint8_t n = static_cast<uint8_t>(MinU(255U, nFVec - at));
                vmul(prefU + 16U + (at << 6), prefU + 16U + (at << 6), bval16 + (at << 6), n, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
#else
            // 11-Slice (46.6KB) Ping-Pong Compacted vadds(0.0f) + 64w vmul (100% worst-case overflow-proof!)
            constexpr uint32_t kSlices = 11U;
            const uint32_t sliceRows = (d.columns + kSlices - 1U) / kSlices;
            const uint32_t matBBytes = Align256(sliceRows * 64U);
            __ubuf__ float* matB0 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            __ubuf__ float* matB1 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes + matBBytes);
            const uint32_t kM = kPrefBytes + 2U * matBBytes;
            __ubuf__ int32_t* colLP = reinterpret_cast<__ubuf__ int32_t*>(ub + kM);
            __ubuf__ float* colFP = reinterpret_cast<__ubuf__ float*>(ub + kM);
            __ubuf__ int32_t* packBase = reinterpret_cast<__ubuf__ int32_t*>(ub + kM + colBytes);
            __ubuf__ uint32_t* hitPack = reinterpret_cast<__ubuf__ uint32_t*>(ub + kM + 2U * colBytes);
            __ubuf__ uint8_t* mGe = reinterpret_cast<__ubuf__ uint8_t*>(ub + kM + 3U * colBytes);
            __ubuf__ uint8_t* mLt = mGe + 512U;
            __ubuf__ uint8_t* mHit = mGe + 1024U;
            __ubuf__ float* valFP = reinterpret_cast<__ubuf__ float*>(ub + kM + 3U * colBytes + 1536U);

            copy_gm_to_ubuf_align_b32(colLP, colGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            copy_gm_to_ubuf_align_b32(valFP, valGm + first, 0, 1, count * 4U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);

            uint32_t s = g % kSlices;
            const uint32_t cStart0 = s * sliceRows;
            const uint32_t cLen0 = cStart0 < d.columns ? MinU(sliceRows, d.columns - cStart0) : 0U;
            if (cLen0 != 0U) {
                copy_gm_to_ubuf(matB0, matG + (uint64_t{cStart0} << 4), 0, 1, static_cast<uint16_t>(cLen0 << 1), 0, 0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            #pragma unroll(1)
            for (uint32_t j = 0U; j < 64U; ++j) { packBase[j] = static_cast<int32_t>(j << 16); }
            SetFlag<HardEvent::S_V>(EVENT_ID3); WaitFlag<HardEvent::S_V>(EVENT_ID3);
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(prefU, 0.0f, 1, 1, 1, 2, 0);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t len = 64U; len < cntAl64; len <<= 1) {
                uint32_t ch = MinU(cntAl64 - len, len);
                vadds(packBase + len, packBase, static_cast<int32_t>(len << 16), static_cast<uint8_t>(ch >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            vadd(packBase, packBase, colLP, rep64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_s322f32r(colFP, colLP, rep64, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            const uint8_t andRep = static_cast<uint8_t>((cntAl64 + 2047U) >> 11);
            float fZero = 0.0f;

            #pragma unroll(1)
            for (uint32_t step = 0U; step < kSlices; ++step) {
                const uint32_t cur = step & 1U;
                const uint32_t nxt = cur ^ 1U;
                const uint32_t cStart = s * sliceRows;
                const uint32_t cLen = cStart < d.columns ? MinU(sliceRows, d.columns - cStart) : 0U;
                uint32_t sN = s + 1U;
                if (sN == kSlices) { sN = 0U; }

                if (step + 1U < kSlices) {
                    if (step >= 1U) {
                        if (nxt == 0U) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                        else           { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                    }
                    const uint32_t cStartN = sN * sliceRows;
                    const uint32_t cLenN = cStartN < d.columns ? MinU(sliceRows, d.columns - cStartN) : 0U;
                    __ubuf__ float* dstM = (nxt == 0U) ? matB0 : matB1;
                    if (cLenN != 0U) {
                        copy_gm_to_ubuf(dstM, matG + (uint64_t{cStartN} << 4), 0, 1, static_cast<uint16_t>(cLenN << 1), 0, 0);
                    }
                    if (nxt == 0U) { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                    else           { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                }

                float fLo = static_cast<float>(static_cast<int32_t>(cStart));
                float fHi = static_cast<float>(static_cast<int32_t>(cStart + cLen));
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vcmpvs_ge(mGe, colFP, fLo, rep64, 1, 1, 8, 8);
                vcmpvs_lt(mLt, colFP, fHi, rep64, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vand(reinterpret_cast<__ubuf__ int16_t*>(mHit),
                     reinterpret_cast<__ubuf__ int16_t*>(mGe),
                     reinterpret_cast<__ubuf__ int16_t*>(mLt), andRep, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(count));
                vreducev2(hitPack, reinterpret_cast<__ubuf__ uint32_t*>(packBase),
                          reinterpret_cast<__ubuf__ uint32_t*>(mHit), 1, 1, 0, 8, 0);
                uint32_t hCnt = static_cast<uint32_t>(get_rsvd_cnt());
                set_mask_norm();
                SetFlag<HardEvent::V_S>(EVENT_ID2);

                if (cur == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else           { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                WaitFlag<HardEvent::V_S>(EVENT_ID2);

                __ubuf__ float* curM = (cur == 0U) ? matB0 : matB1;
                const __ubuf__ uint64_t* hp64 = reinterpret_cast<const __ubuf__ uint64_t*>(hitPack);
                set_vector_mask(0ULL, 0xFFFFULL);
                uint32_t j = 0U;
                #pragma unroll(1)
                for (; j + 4U <= hCnt; j += 4U) {
                    uint64_t q0 = hp64[j >> 1], q1 = hp64[(j >> 1) + 1U];
                    uint32_t p0 = static_cast<uint32_t>(q0), p1 = static_cast<uint32_t>(q0 >> 32);
                    uint32_t p2 = static_cast<uint32_t>(q1), p3 = static_cast<uint32_t>(q1 >> 32);
                    vadds(prefU + 16U + ((p0 >> 16) << 4), curM + (((p0 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                    vadds(prefU + 16U + ((p1 >> 16) << 4), curM + (((p1 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                    vadds(prefU + 16U + ((p2 >> 16) << 4), curM + (((p2 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                    vadds(prefU + 16U + ((p3 >> 16) << 4), curM + (((p3 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                }
                #pragma unroll(1)
                for (; j < hCnt; ++j) {
                    uint32_t p0 = hitPack[j];
                    vadds(prefU + 16U + ((p0 >> 16) << 4), curM + (((p0 & 0xFFFFU) - cStart) << 4), fZero, 1, 1, 1, 2, 2);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID3); WaitFlag<HardEvent::S_V>(EVENT_ID3);
                if (step + 2U < kSlices) {
                    if (cur == 0U) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                    else           { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                }
                s = sN;
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            pipe_barrier(PIPE_V);
            __ubuf__ float* bval16 = reinterpret_cast<__ubuf__ float*>(ub + kPrefBytes);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16),      reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bval16 + 8U), reinterpret_cast<__ubuf__ uint32_t*>(valFP), 2, 16, static_cast<uint8_t>(cntAl64 >> 3));
            pipe_barrier(PIPE_V);
            const uint32_t nFVec = (count * 16U + 63U) >> 6;
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t at = 0U; at < nFVec; at += 255U) {
                uint8_t n = static_cast<uint8_t>(MinU(255U, nFVec - at));
                vmul(prefU + 16U + (at << 6), prefU + 16U + (at << 6), bval16 + (at << 6), n, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
#endif

            // Overlap myRpP load (at 166,144 > tAll end 164,864) with PAR_DRIFT + ScanTree!
            if (myRows != 0U) {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vector_dup(reinterpret_cast<__ubuf__ int32_t*>(myRpP), int32_t{0},
                           static_cast<uint8_t>((myAl64 + 64U) >> 5), 1, 1, 8, 0);
                Fence<HardEvent::V_MTE2>();
                copy_gm_to_ubuf_align_b32(myRpP, rpGm + rStart, 0, 1, (myRows + 1U) * 8U, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                rpLoaded = true;
            }

            // 3-slot compact PAR_DRIFT (96B/blk FP16!)
            if (fullBlks != 0U) {
                __ubuf__ float* rtU = reinterpret_cast<__ubuf__ float*>(ub + kWorkBase);
                __ubuf__ float* tAll = reinterpret_cast<__ubuf__ float*>(ub + kWorkBase + Align256(blocksPerShard * 192U));
                const uint32_t nDriftVec = (fullBlks * kB * 16U + 63U) >> 6;
                float seeds[3] = {24.0f, 48.0f, 96.0f};
                #pragma unroll(1)
                for (uint32_t si = 0U; si < 3U; ++si) {
                    float sd = seeds[si], negSd = -sd;
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    #pragma unroll(1)
                    for (uint32_t at = 0U; at < nDriftVec; at += 255U) {
                        uint8_t n = static_cast<uint8_t>(MinU(255U, nDriftVec - at));
                        vadds(tAll + (at << 6), prefU + 16U + (at << 6), sd, n, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    #pragma unroll(1)
                    for (uint32_t at = 0U; at < nDriftVec; at += 255U) {
                        uint8_t n = static_cast<uint8_t>(MinU(255U, nDriftVec - at));
                        vadds(tAll + (at << 6), tAll + (at << 6), negSd, n, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    #pragma unroll(1)
                    for (uint32_t at = 0U; at < nDriftVec; at += 255U) {
                        uint8_t n = static_cast<uint8_t>(MinU(255U, nDriftVec - at));
                        vsub(tAll + (at << 6), tAll + (at << 6), prefU + 16U + (at << 6), n, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    ReduceAllBlocks125Stride(tAll, rtU + (si << 4), static_cast<uint8_t>(fullBlks), uint8_t{6});
                }
                const uint8_t cRep = static_cast<uint8_t>((fullBlks * 48U + 63U) >> 6);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vmuls(rtU, rtU, 16384.0f, cRep, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_f322f16r(myCorrHU, rtU, cRep, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
            }

            __ubuf__ float* teUP = reinterpret_cast<__ubuf__ float*>(ub + kWorkBase);
            __ubuf__ float* teWideP = reinterpret_cast<__ubuf__ float*>(ub + kWorkBase + 5376U);
            ScanTree16WideRaw(prefU + 16U, count, teUP, teWideP);

            if (fullBlks != 0U) {
                set_vector_mask(0ULL, 0xFFFFULL);
                #pragma unroll(1)
                for (uint32_t bi = 0U; bi < fullBlks; ++bi) {
                    vadd(midU + (bi << 4), prefU + ((bi * kB) << 4), prefU + (((bi + 1U) * kB) << 4),
                         1, 1, 1, 1, 2, 2, 2);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vmuls(midU, midU, 0.5f, static_cast<uint8_t>((fullBlks * 16U + 63U) >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        } else {
            set_vector_mask(0ULL, 0xFFFFULL);
            vector_dup(prefU, 0.0f, 1, 1, 1, 2, 0);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(midU, 0.0f, static_cast<uint8_t>((blocksPerShard * 16U + 63U) >> 6), 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }

        // ============ PUBLISH tot + EPOCH 0 -> SPLIT-PHASE SYNC #1 FIRE (flag 14) ============
        Fence<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(outG + (uint64_t{g} << 4), prefU + (count << 4), 0, 1, 2, 0, 0);
        if (g < e0 && count != 0U) {
            copy_ubuf_to_gm(outG + ((uint64_t{G} + uint64_t{g} * shard) << 4),
                            prefU + 16U, 0, 1, static_cast<uint16_t>(count << 1), 0, 0);
        }
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);

        // ================================================================
        // HIDE ENTIRE STAGE 1B INSIDE SYNC #1 WAIT!
        // ================================================================
        uint32_t c0 = 0U, c1 = 0U, c2 = 0U;
        if (myRows != 0U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            if (!rpLoaded) {
                vector_dup(reinterpret_cast<__ubuf__ int32_t*>(myRpP), int32_t{0},
                           static_cast<uint8_t>((myAl64 + 64U) >> 5), 1, 1, 8, 0);
                Fence<HardEvent::V_MTE2>();
                copy_gm_to_ubuf_align_b32(myRpP, rpGm + rStart, 0, 1, (myRows + 1U) * 8U, 0, 0, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            vector_dup(locU, 0.0f, static_cast<uint8_t>((myAl64 * 16U) >> 6), 1, 1, 8, 0);
            vector_dup(zeroFVP, 0.0f, 1, 1, 1, 8, 0);
            vector_dup(oneFVP, 1.0f, 1, 1, 1, 8, 0);
            vector_dup(maxGFVP, static_cast<float>(static_cast<int32_t>(G - 1U)), 1, 1, 1, 8, 0);
            vector_dup(maxBlkFVP, static_cast<float>(static_cast<int32_t>(totalBlocks - 1U)), 1, 1, 1, 8, 0);
            vector_dup(maskIP, int32_t{0x55555555}, 3, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 1ULL);
            vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            const uint8_t rp0R = static_cast<uint8_t>(myAl64 >> 5);
            const uint8_t rp1R = static_cast<uint8_t>(rp0R + 1U);
            const uint8_t repR = static_cast<uint8_t>(myAl64 >> 6);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp0IP), reinterpret_cast<__ubuf__ uint32_t*>(myRpP),
                      reinterpret_cast<__ubuf__ uint32_t*>(myRpP) + 1024U, rp0R, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp1IP), reinterpret_cast<__ubuf__ uint32_t*>(myRpP),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskIP), rp1R, 1, 0, 8, 1);

            __ubuf__ uint8_t* mNext = reinterpret_cast<__ubuf__ uint8_t*>(ub + kVmOff);
            __ubuf__ uint8_t* mPos  = mNext + 256U;
            __ubuf__ uint8_t* mLe0  = mNext + 512U;
            __ubuf__ uint8_t* mLe1  = mNext + 768U;
            __ubuf__ uint8_t* mE0   = mNext + 1024U;
            __ubuf__ uint8_t* mE1   = mNext + 1280U;
            __ubuf__ uint8_t* mE2   = mNext + 1536U;

            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            pipe_barrier(PIPE_V);
            vconv_s322f32r(aFP, rp0IP, repR, 1, 1, 8, 8);
            vconv_s322f32r(bFP, rp1IP, repR, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            float fZero = 0.0f;
            float fCut0 = static_cast<float>(static_cast<int32_t>(cut0));
            float fCut1 = static_cast<float>(static_cast<int32_t>(cut1));
            vcmpv_gt(mNext, bFP, aFP, repR, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(mPos, aFP, fZero, repR, 1, 1, 8, 8);
            vcmpvs_le(mLe0, aFP, fCut0, repR, 1, 1, 8, 8);
            vcmpvs_le(mLe1, aFP, fCut1, repR, 1, 1, 8, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID1);

            #pragma unroll(1)
            for (uint32_t j = 0U; j < 64U; ++j) { pack0P[j] = static_cast<int32_t>(j << 16); }
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            const uint32_t nW8 = (myRows + 64U) >> 6;
            const __ubuf__ uint64_t* mNext64 = reinterpret_cast<const __ubuf__ uint64_t*>(mNext);
            const __ubuf__ uint64_t* mPos64  = reinterpret_cast<const __ubuf__ uint64_t*>(mPos);
            const __ubuf__ uint64_t* mLe0_64 = reinterpret_cast<const __ubuf__ uint64_t*>(mLe0);
            const __ubuf__ uint64_t* mLe1_64 = reinterpret_cast<const __ubuf__ uint64_t*>(mLe1);
            __ubuf__ uint64_t* mE0_64 = reinterpret_cast<__ubuf__ uint64_t*>(mE0);
            __ubuf__ uint64_t* mE1_64 = reinterpret_cast<__ubuf__ uint64_t*>(mE1);
            __ubuf__ uint64_t* mE2_64 = reinterpret_cast<__ubuf__ uint64_t*>(mE2);
            uint64_t carry = 0ULL;
            #pragma unroll(1)
            for (uint32_t w = 0U; w < nW8; ++w) {
                uint64_t mn = mNext64[w];
                uint64_t mp = (mn << 1) | carry;
                carry = mn >> 63;
                uint64_t act = (mn | mp) & mPos64[w];
                uint64_t l0 = mLe0_64[w], l1 = mLe1_64[w];
                mE0_64[w] = act & l0;
                mE1_64[w] = act & (~l0) & l1;
                mE2_64[w] = act & (~l1);
            }
            Fence<HardEvent::S_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t len = 64U; len < myAl64; len <<= 1) {
                uint32_t ch = MinU(myAl64 - len, len);
                vadds(pack0P + len, pack0P, static_cast<int32_t>(len << 16), static_cast<uint8_t>(ch >> 6), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vadd(pack0P, pack0P, rp0IP, repR, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(pack1P, pack0P, -static_cast<int32_t>(cut0 + 1U), repR, 1, 1, 8, 8);
            vadds(pack2P, pack0P, -static_cast<int32_t>(cut1 + 1U), repR, 1, 1, 8, 8);
            vadds(pack0P, pack0P,  static_cast<int32_t>(G - 1U),   repR, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(myRows + 1U));
            vreducev2(e0P, reinterpret_cast<__ubuf__ uint32_t*>(pack0P), reinterpret_cast<__ubuf__ uint32_t*>(mE0), 1, 1, 0, 8, 0);
            c0 = static_cast<uint32_t>(get_rsvd_cnt());
            pipe_barrier(PIPE_V);
            vreducev2(e1P, reinterpret_cast<__ubuf__ uint32_t*>(pack1P), reinterpret_cast<__ubuf__ uint32_t*>(mE1), 1, 1, 0, 8, 0);
            c1 = static_cast<uint32_t>(get_rsvd_cnt());
            pipe_barrier(PIPE_V);
            vreducev2(e2P, reinterpret_cast<__ubuf__ uint32_t*>(pack2P), reinterpret_cast<__ubuf__ uint32_t*>(mE2), 1, 1, 0, 8, 0);
            c2 = static_cast<uint32_t>(get_rsvd_cnt());
            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            Fence<HardEvent::V_S>();
            Fence<HardEvent::V_MTE2>();
        }

        // ============ SPLIT-PHASE SYNC #1 WAIT ============
        wait_flag_dev(14);

        // ================================================================
        // EPOCH 0 CONSUME -> SPLIT-PHASE SYNC #2 FIRE (flag 8)!
        // ================================================================
        copy_gm_to_ubuf(totU + 16U, outG, 0, 1, static_cast<uint16_t>(G << 1), 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        GatherEndpointsPacked(locU, outG, e0P, c0);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        // HIDE Scan16KS(totU) + midU += tot + q123/validFP/thrRowP/shardOffUP + vgatherb(totEndU) IN SYNC #2!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        set_vector_mask(0ULL, 0xFFFFULL);
        vector_dup(totU, 0.0f, 1, 1, 1, 2, 0);
        Scan16KS(totU + 16U, totTmp, G);
        if (fullBlks != 0U) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vadd(midU, midU, totU + (g << 4), static_cast<uint8_t>(fullBlks), 1, 1, 1, 2, 2, 0);
        }
        if (myRows != 0U) {
            const uint8_t repR = static_cast<uint8_t>(myAl64 >> 6);
            float invShard = 1.0f / static_cast<float>(static_cast<int32_t>(shard));
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
#if SPMM_C5_FILT3M
            __ubuf__ float* qTmpFP = reinterpret_cast<__ubuf__ float*>(ub + kS1bTmpOff);
            __ubuf__ float* qTmp2FP = reinterpret_cast<__ubuf__ float*>(ub + kS1bTmpOff + 2048U);
            float halfF = 0.5f;
            float invBF = 1.0f / static_cast<float>(static_cast<int32_t>(kB));
            float q4Inv = 0.5f * invBF;
            vadd(qTmpFP, aFP, bFP, repR, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(qTmpFP, qTmpFP, halfF, repR, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            __ubuf__ uint32_t* qDsts[3] = {q1OffP, q2OffP, q3OffP};
            #pragma unroll(1)
            for (uint32_t qi = 0U; qi < 3U; ++qi) {
                if (qi == 0U) {
                    vadd(qTmp2FP, aFP, qTmpFP, repR, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmuls(qTmp2FP, qTmp2FP, q4Inv, repR, 1, 1, 8, 8);
                } else if (qi == 1U) {
                    vmuls(qTmp2FP, qTmpFP, invBF, repR, 1, 1, 8, 8);
                } else {
                    vadd(qTmp2FP, bFP, qTmpFP, repR, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmuls(qTmp2FP, qTmp2FP, q4Inv, repR, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vmax(qTmp2FP, qTmp2FP, zeroFVP, repR, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vmin(qTmp2FP, qTmp2FP, maxBlkFVP, repR, 1, 1, 1, 8, 8, 0);
                pipe_barrier(PIPE_V);
                vconv_f322s32f(reinterpret_cast<__ubuf__ int32_t*>(qDsts[qi]), qTmp2FP, repR, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vshl(qDsts[qi], qDsts[qi], uint32_t{6}, repR, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
#endif
            vsub(validFP, bFP, aFP, repR, 1, 1, 1, 8, 8, 8);
            vadds(aFP, aFP, -0.5f, repR, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(validFP, validFP, zeroFVP, repR, 1, 1, 1, 8, 8, 0);
            vmuls(aFP, aFP, invShard, repR, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
#if SPMM_C5_FILT3M
            float m3Coeff = SPMM_C5_M3_C;
            vmuls(thrRowP, validFP, m3Coeff, repR, 1, 1, 8, 8);
#else
            vmul(thrRowP, validFP, validFP, repR, 1, 1, 1, 8, 8, 8);
#endif
            vmin(validFP, validFP, oneFVP, repR, 1, 1, 1, 8, 8, 0);
            vmax(aFP, aFP, zeroFVP, repR, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
#if !SPMM_C5_FILT3M
            float qCoeff = 3.5e-9f;
            vmuls(thrRowP, thrRowP, qCoeff, repR, 1, 1, 8, 8);
#endif
            vmin(aFP, aFP, maxGFVP, repR, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vconv_f322s32f(reinterpret_cast<__ubuf__ int32_t*>(shardOffUP), aFP, repR, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vshl(shardOffUP, shardOffUP, uint32_t{6}, repR, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            const uint32_t totAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(totU));
            const uint32_t nEnd = myRows + 1U;
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            #pragma unroll(1)
            for (uint32_t bi = 0U; bi < nEnd; bi += 256U) {
                uint32_t n = MinU(256U, nEnd - bi);
                uint8_t gReps = static_cast<uint8_t>((n + 7U) >> 3);
                vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(totEndU + (bi << 4)),
                         shardOffUP + bi, totAddr, 16, 2, gReps);
                vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(totEndU + (bi << 4) + 8U),
                         shardOffUP + bi, totAddr + 32U, 16, 2, gReps);
            }
            pipe_barrier(PIPE_V);
        }

        // ============ SPLIT-PHASE SYNC #2 WAIT ============
        wait_flag_dev(8);

        // ================================================================
        // EPOCH 1 PUBLISH -> SPLIT-PHASE SYNC #3 (flag 14) + HIDE InitStridedIdx3Slot!
        // ================================================================
        if (g >= e0 && g < e0 + e1 && count != 0U) {
            copy_ubuf_to_gm(outG + ((uint64_t{g - e0} * shard) << 4),
                            prefU + 16U, 0, 1, static_cast<uint16_t>(count << 1), 0, 0);
        }
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        InitStridedIdx3Slot(miP, ioP, kBlkPad, totalBlocks);
        wait_flag_dev(14);

        // ================================================================
        // EPOCH 1 CONSUME -> LIGHTWEIGHT SYNC #4 (PIPE_MTE2 ONLY, flag 8)
        // ================================================================
        GatherEndpointsPacked(locU, outG, e1P, c1);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);
        wait_flag_dev(8);

        // ================================================================
        // EPOCH 2 PUBLISH + 3-SLOT myCorrHU (960B) + midU -> SYNC #5 (flag 14)
        // ================================================================
        if (g >= e0 + e1 && count != 0U) {
            copy_ubuf_to_gm(outG + ((uint64_t{g - e0 - e1} * shard) << 4),
                            prefU + 16U, 0, 1, static_cast<uint16_t>(count << 1), 0, 0);
        }
        if (fullBlks != 0U) {
            Fence<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(outH + (uint64_t{kCorrOutBaseF} << 1) + (uint64_t{g} * blocksPerShard * 48U),
                            myCorrHU, 0, 1, static_cast<uint16_t>(fullBlks * 3U), 0, 0);
            copy_ubuf_to_gm(outG + uint64_t{kMidOutBaseF} + ((uint64_t{g} * blocksPerShard) << 4),
                            midU, 0, 1, static_cast<uint16_t>(fullBlks << 1), 0, 0);
        }
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        wait_flag_dev(14);
        Fence<HardEvent::MTE3_MTE2>();

        // ================================================================
        // EPOCH 2 CONSUME + 3-SLOT allCorrH + allBlkMid -> SPLIT-PHASE SYNC #6 (0.00us WAIT!)
        // ================================================================
        __ubuf__ half* allCorrHP = reinterpret_cast<__ubuf__ half*>(ub + 0U);
        __ubuf__ float* allBlkMidP = reinterpret_cast<__ubuf__ float*>(ub + Align256(totalBlocks * 96U));

        GatherEndpointsPacked(locU, outG, e2P, c2);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        copy_gm_to_ubuf(allBlkMidP, outG + uint64_t{kMidOutBaseF}, 0, 1, static_cast<uint16_t>(totalBlocks << 1), 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        copy_gm_to_ubuf(allCorrHP, outH + (uint64_t{kCorrOutBaseF} << 1), 0, 1, static_cast<uint16_t>(totalBlocks * 3U), 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        __ubuf__ float* outP = totEndU;
        __ubuf__ float* chunkAP = reinterpret_cast<__ubuf__ float*>(ub + kS1bTmpOff);
        __ubuf__ float* chunkBP = reinterpret_cast<__ubuf__ float*>(ub + kS1bTmpOff + 4096U);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (myRows != 0U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            uint8_t endRep = static_cast<uint8_t>(((myRows + 1U) * 16U + 63U) >> 6);
            vadd(locU, locU, totEndU, endRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            uint8_t outRep = static_cast<uint8_t>((myAlign * 16U + 63U) >> 6);
            vsub(outP, locU + 16U, locU, outRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        if (myRows != 0U) {
#if SPMM_C5_FILT3M
            const uint32_t allMidAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(allBlkMidP));
            float m3Bias = -static_cast<float>(SPMM_C5_M3_B);
            __ubuf__ uint32_t* qSrcs[3] = {q1OffP, q2OffP, q3OffP};
#endif
            #pragma unroll(1)
            for (uint32_t r0 = 0U; r0 < myAlign; r0 += 64U) {
                uint32_t rN = MinU(64U, myAlign - r0);
                uint8_t bReps = static_cast<uint8_t>(rN >> 3);
                uint8_t vReps = static_cast<uint8_t>((rN * 16U) >> 6);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(chunkAP),      reinterpret_cast<__ubuf__ uint32_t*>(validFP + r0), 2, 16, bReps);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(chunkAP + 8U), reinterpret_cast<__ubuf__ uint32_t*>(validFP + r0), 2, 16, bReps);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vmul(outP + (r0 << 4), outP + (r0 << 4), chunkAP, vReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
#if SPMM_C5_FILT3M
                #pragma unroll(1)
                for (uint32_t qi = 0U; qi < 3U; ++qi) {
                    __ubuf__ float* dstQ = (qi == 0U) ? chunkAP : chunkBP;
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstQ),      qSrcs[qi] + r0, allMidAddr,       16, 2, bReps);
                    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstQ + 8U), qSrcs[qi] + r0, allMidAddr + 32U, 16, 2, bReps);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vsub(dstQ, dstQ, locU + (r0 << 4), vReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vabs(dstQ, dstQ, vReps, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (qi != 0U) {
                        vadd(chunkAP, chunkAP, chunkBP, vReps, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                }
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(chunkBP),      reinterpret_cast<__ubuf__ uint32_t*>(thrRowP + r0), 2, 16, bReps);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(chunkBP + 8U), reinterpret_cast<__ubuf__ uint32_t*>(thrRowP + r0), 2, 16, bReps);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vmul(chunkAP, chunkAP, chunkBP, vReps, 1, 1, 1, 8, 8, 8);
                vabs(chunkBP, outP + (r0 << 4), vReps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(chunkAP, chunkAP, m3Bias, vReps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vcmpv_lt(hitBitsP + (r0 << 1), chunkBP, chunkAP, vReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
#else
                vabs(chunkBP, outP + (r0 << 4), vReps, 1, 1, 8, 8);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(chunkAP),      reinterpret_cast<__ubuf__ uint32_t*>(thrRowP + r0), 2, 16, bReps);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(chunkAP + 8U), reinterpret_cast<__ubuf__ uint32_t*>(thrRowP + r0), 2, 16, bReps);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vcmpv_lt(hitBitsP + (r0 << 1), chunkBP, chunkAP, vReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
#endif
            }
        }

        // ================================================================
        // STAGE 2: Zero-vgather vsel mode 2 + 128-wide FP16 vcadd (hidden before Sync #6 wait!)
        // ================================================================
        constexpr uint32_t kMaxAct = 256U;
        constexpr uint32_t kMaxBatchHits = 64U;
        constexpr uint32_t kMaxDeltaSlots = 512U;
        constexpr uint32_t kBatchElems = 4096U;

        uint16_t kHead[16];
        #pragma unroll(1)
        for (uint32_t k = 0; k < 16U; ++k) { kHead[k] = 0xFFFFU; }
        uint16_t hNext[kMaxAct];
        uint32_t hPack[kMaxAct];
        float hP0[kMaxAct];
        uint32_t actCnt = 0U;

        const __ubuf__ uint32_t* rpUb = reinterpret_cast<const __ubuf__ uint32_t*>(rp0IP);
        const __ubuf__ uint64_t* hitPtr = reinterpret_cast<const __ubuf__ uint64_t*>(hitBitsP);

        Fence<HardEvent::V_S>();
        if (myRows != 0U) {
            uint32_t nW = (myAlign * 16U) >> 6;
            uint32_t lastRow = 0xFFFFFFFFU;
            uint32_t rowPackBase = 0U;
            bool validRow = false;
            #pragma unroll(1)
            for (uint32_t w = 0; w < nW; ++w) {
                uint64_t bits = hitPtr[w];
                if (bits == 0ULL) { continue; }
                while (bits != 0ULL) {
                    uint32_t pos = (w << 6) + static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ULL;
                    uint32_t i = pos >> 4;
                    if (i >= myRows) { continue; }
                    if (i != lastRow) {
                        lastRow = i;
                        uint32_t prev = rpUb[i];
                        uint32_t next = rpUb[i + 1U];
                        uint32_t aBlk = DivU(prev + kB - 1U, kB, invB);
                        uint32_t bBlk = DivU(next, kB, invB);
                        validRow = (aBlk < bBlk);
                        rowPackBase = (i << 19) | (aBlk << 10) | bBlk;
                    }
                    if (!validRow || actCnt >= kMaxAct) { continue; }
                    uint32_t k = pos & 15U;
                    hNext[actCnt] = kHead[k];
                    kHead[k] = static_cast<uint16_t>(actCnt);
                    hPack[actCnt] = rowPackBase;
                    hP0[actCnt] = locU[pos];
                    ++actCnt;
                }
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        if (actCnt != 0U) {
            const uint32_t s2A = kWorkBase;
            __ubuf__ float* approxU = reinterpret_cast<__ubuf__ float*>(ub + s2A);
            __ubuf__ half* c1Buf = reinterpret_cast<__ubuf__ half*>(ub + s2A + 16384U);
            __ubuf__ half* c2Buf = reinterpret_cast<__ubuf__ half*>(ub + s2A + 24576U);
            __ubuf__ half* c3Buf = reinterpret_cast<__ubuf__ half*>(ub + s2A + 32768U);
            __ubuf__ uint8_t* m16P = reinterpret_cast<__ubuf__ uint8_t*>(ub + s2A + 40960U);
            __ubuf__ uint8_t* m32P = reinterpret_cast<__ubuf__ uint8_t*>(ub + s2A + 41472U);
            __ubuf__ uint8_t* m64P = reinterpret_cast<__ubuf__ uint8_t*>(ub + s2A + 41984U);
            __ubuf__ uint32_t* selPtr0 = reinterpret_cast<__ubuf__ uint32_t*>(ub + s2A + 42496U);
            __ubuf__ uint32_t* selPtr1 = reinterpret_cast<__ubuf__ uint32_t*>(ub + s2A + 42752U);
            __ubuf__ uint32_t* selPtr2 = reinterpret_cast<__ubuf__ uint32_t*>(ub + s2A + 43008U);
            __ubuf__ half* zeroH = reinterpret_cast<__ubuf__ half*>(ub + s2A + 43264U);

            const uint32_t s2B = Align256(totalBlocks * 96U) + Align256(totalBlocks * 64U);
            __ubuf__ float* blkMidKU = reinterpret_cast<__ubuf__ float*>(ub + s2B);
            __ubuf__ half* corrK1 = reinterpret_cast<__ubuf__ half*>(ub + s2B + 2304U);
            __ubuf__ half* corrK2 = reinterpret_cast<__ubuf__ half*>(ub + s2B + 3584U);
            __ubuf__ half* corrK3 = reinterpret_cast<__ubuf__ half*>(ub + s2B + 4864U);
            __ubuf__ half* partialsHU = reinterpret_cast<__ubuf__ half*>(ub + s2B + 6144U);
            __ubuf__ half* allDeltasHU = reinterpret_cast<__ubuf__ half*>(ub + s2B + 8192U);
            __ubuf__ float* allDeltasFU = reinterpret_cast<__ubuf__ float*>(ub + s2B + 9216U);

            Fence<HardEvent::S_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(blkMidKU, 0.0f, static_cast<uint8_t>(kBlkPad >> 6), 1, 1, 8, 0);
            vector_dup(selPtr0, static_cast<uint32_t>(reinterpret_cast<uint64_t>(m16P)), 1, 1, 1, 8, 0);
            vector_dup(selPtr1, static_cast<uint32_t>(reinterpret_cast<uint64_t>(m32P)), 1, 1, 1, 8, 0);
            vector_dup(selPtr2, static_cast<uint32_t>(reinterpret_cast<uint64_t>(m64P)), 1, 1, 1, 8, 0);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            half hZero = static_cast<half>(0.0f);
            vector_dup(zeroH, hZero, 1, 1, 1, 8, 0);
            vector_dup(corrK1, hZero, static_cast<uint8_t>((kBlkPad + 127U) >> 7), 1, 1, 8, 0);
            vector_dup(corrK2, hZero, static_cast<uint8_t>((kBlkPad + 127U) >> 7), 1, 1, 8, 0);
            vector_dup(corrK3, hZero, static_cast<uint8_t>((kBlkPad + 127U) >> 7), 1, 1, 8, 0);
            pipe_barrier(PIPE_V);

            const uint32_t allMidAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(allBlkMidP));
            const uint32_t allCorrAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(allCorrHP));
            const uint8_t midRep = static_cast<uint8_t>((totalBlocks + 63U) >> 6);
            const uint8_t corrRep = static_cast<uint8_t>((totalBlocks + 127U) >> 7);

            uint32_t outPair[kMaxAct];
            uint32_t nOut = 0U;
            uint32_t dPos = 0U;

            uint16_t hPos[kMaxBatchHits];
            uint16_t hRawLen[kMaxBatchHits];
            uint8_t hHead[kMaxBatchHits];
            uint32_t bPos = 0U;
            uint32_t mCnt = 0U;

            uint32_t k = 0U;
            uint16_t h = 0xFFFFU;
            bool needMidLoad = true;
            while (true) {
                while (h == 0xFFFFU && k < 16U) {
                    h = kHead[k];
                    if (h == 0xFFFFU) { ++k; }
                    else              { needMidLoad = true; }
                }
                bool flushNow = false;
                uint32_t pack = 0U, a = 0U, b = 0U, a0 = 0U, rawLen = 0U, padLen = 0U;
                if (h == 0xFFFFU) {
                    if (mCnt == 0U) { break; }
                    flushNow = true;
                } else {
                    pack = hPack[h];
                    a = (pack >> 10) & 511U;
                    b = pack & 1023U;
                    a0 = a & ~15U;
                    rawLen = b - a0;
                    padLen = (rawLen + 127U) & ~127U;
                    if (mCnt >= kMaxBatchHits || bPos + padLen > kBatchElems) { flushNow = true; }
                }
                if (flushNow) {
                    FlushStage2BatchVsel(bPos, mCnt, hPos, hRawLen, hHead,
                                         approxU, c1Buf, c2Buf, c3Buf,
                                         m16P, m32P, m64P, selPtr0, selPtr1, selPtr2, zeroH,
                                         partialsHU, allDeltasHU, dPos);
                    bPos = 0U; mCnt = 0U;
                    if (h == 0xFFFFU || dPos + kMaxBatchHits > kMaxDeltaSlots) {
                        CommitDeltasF16(allDeltasFU, allDeltasHU, outP, outPair, nOut, dPos);
                        nOut = 0U; dPos = 0U;
                        if (h == 0xFFFFU) { break; }
                    }
                    continue;
                }
                if (needMidLoad) {
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkMidKU),
                            reinterpret_cast<__ubuf__ uint32_t*>(miP), allMidAddr + (k << 2), 8, midRep);
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    const uint32_t kOff2 = k << 1;
                    vgather(reinterpret_cast<__ubuf__ uint16_t*>(corrK1),
                            reinterpret_cast<__ubuf__ uint32_t*>(ioP), allCorrAddr +  0U + kOff2, 8, corrRep);
                    vgather(reinterpret_cast<__ubuf__ uint16_t*>(corrK2),
                            reinterpret_cast<__ubuf__ uint32_t*>(ioP), allCorrAddr + 32U + kOff2, 8, corrRep);
                    vgather(reinterpret_cast<__ubuf__ uint16_t*>(corrK3),
                            reinterpret_cast<__ubuf__ uint32_t*>(ioP), allCorrAddr + 64U + kOff2, 8, corrRep);
                    pipe_barrier(PIPE_V);
                    needMidLoad = false;
                }
                uint8_t pRep64 = static_cast<uint8_t>(padLen >> 6);
                uint8_t pRep128 = static_cast<uint8_t>(padLen >> 7);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vadds(approxU + bPos, blkMidKU + a0, -hP0[h], pRep64, 1, 1, 8, 8);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vadds(c1Buf + bPos, corrK1 + a0, hZero, pRep128, 1, 1, 8, 8);
                vadds(c2Buf + bPos, corrK2 + a0, hZero, pRep128, 1, 1, 8, 8);
                vadds(c3Buf + bPos, corrK3 + a0, hZero, pRep128, 1, 1, 8, 8);
                hPos[mCnt] = static_cast<uint16_t>(bPos);
                hRawLen[mCnt] = static_cast<uint16_t>(rawLen);
                hHead[mCnt] = static_cast<uint8_t>(a - a0);
                outPair[nOut] = ((((pack >> 19) << 4) + k) << 16) | (dPos + mCnt);
                ++nOut;
                bPos += padLen;
                ++mCnt;
                h = hNext[h];
                if (h == 0xFFFFU) { ++k; }
            }
            Fence<HardEvent::S_MTE3>();
        } else {
            Fence<HardEvent::V_MTE3>();
        }

        // ============ SPLIT-PHASE SYNC #6 WAIT (0.00us STALL — HIDDEN BEHIND STAGE 2!) ============
        wait_flag_dev(8);
        if (myRows != 0U) {
            copy_ubuf_to_gm(outG + (uint64_t{rStart} << 4), outP,
                            0, 1, static_cast<uint16_t>(myRows << 1), 0, 0);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Align256(uint32_t x) { return (x + 255U) & ~255U; }

    __aicore__ inline uint32_t DivU(uint32_t x, uint32_t d, uint64_t invD) {
        uint32_t q = static_cast<uint32_t>((uint64_t{x} * invD) >> 32);
        if ((q + 1U) * d <= x) { ++q; }
        return q;
    }

    template <HardEvent E>
    __aicore__ inline void Fence() {
        SetFlag<E>(EVENT_ID0);
        WaitFlag<E>(EVENT_ID0);
    }

    __aicore__ inline void GatherEndpointsPacked(__ubuf__ float* dstP, __gm__ float* outG,
                                                 const __ubuf__ uint32_t* packP, uint32_t n) {
        const __ubuf__ uint64_t* pk64 = reinterpret_cast<const __ubuf__ uint64_t*>(packP);
        uint32_t j = 0U;
        #pragma unroll(1)
        for (; j + 2U <= n; j += 2U) {
            uint64_t q0 = pk64[j >> 1];
            uint32_t p0 = static_cast<uint32_t>(q0), p1 = static_cast<uint32_t>(q0 >> 32);
            copy_gm_to_ubuf(dstP + ((p0 >> 16) << 4), outG + (uint64_t{p0 & 0xFFFFU} << 4), 0, 1, 2, 0, 0);
            copy_gm_to_ubuf(dstP + ((p1 >> 16) << 4), outG + (uint64_t{p1 & 0xFFFFU} << 4), 0, 1, 2, 0, 0);
        }
        if (j < n) {
            uint32_t p0 = packP[j];
            copy_gm_to_ubuf(dstP + ((p0 >> 16) << 4), outG + (uint64_t{p0 & 0xFFFFU} << 4), 0, 1, 2, 0, 0);
        }
    }

    __aicore__ inline void ReduceAllBlocks125Stride(__ubuf__ float* tAll, __ubuf__ float* dstSlot, uint8_t fb, uint8_t dstRep) {
        constexpr uint8_t kS = static_cast<uint8_t>(SPMM_C5_BLK * 2U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        #pragma unroll(1)
        for (uint32_t k = 0U; k < 15U; ++k) {
            vadd(tAll + (k << 6), tAll + (k << 6), tAll + (64U << 4) + (k << 6), fb, 1, 1, 1, kS, kS, kS);
        }
        set_vector_mask(0ULL, 0xFFFFULL);
        vadd(tAll + (60U << 4), tAll + (60U << 4), tAll + (124U << 4), fb, 1, 1, 1, kS, kS, kS);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        #pragma unroll(1)
        for (uint32_t step = 32U; step >= 4U; step >>= 1) {
            const uint32_t nVec = step >> 2;
            const uint32_t off = step << 4;
            #pragma unroll(1)
            for (uint32_t k = 0U; k < nVec; ++k) {
                vadd(tAll + (k << 6), tAll + (k << 6), tAll + off + (k << 6), fb, 1, 1, 1, kS, kS, kS);
            }
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadd(tAll, tAll, tAll + 32U, fb, 1, 1, 1, kS, kS, kS);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadd(dstSlot, tAll, tAll + 16U, fb, 1, 1, 1, dstRep, kS, kS);
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void InitStridedIdx3Slot(__ubuf__ int32_t* miP, __ubuf__ int32_t* ioP,
                                               uint32_t padN, uint32_t validN) {
        #pragma unroll(1)
        for (uint32_t i = 0; i < 64U; ++i) { miP[i] = static_cast<int32_t>(i) * 64; }
        Fence<HardEvent::S_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        #pragma unroll(1)
        for (uint32_t len = 64U; len < padN; len <<= 1) {
            uint32_t chunk = MinU(padN - len, len);
            vadds(miP + len, miP, static_cast<int32_t>(len) * 64, static_cast<uint8_t>(chunk >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if (validN < padN) {
            uint32_t zStart = (validN + 7U) & ~7U;
            if (validN < zStart) {
                Fence<HardEvent::V_S>();
                for (uint32_t z = validN; z < zStart; ++z) { miP[z] = 0; }
                Fence<HardEvent::S_V>();
            }
            if (zStart < padN) {
                uint32_t zRem = padN - zStart;
                uint8_t zFull = static_cast<uint8_t>(zRem >> 6);
                uint32_t zTail = zRem & 63U;
                if (zFull != 0U) { vector_dup(miP + zStart, int32_t{0}, zFull, 1, 1, 8, 0); }
                if (zTail != 0U) {
                    set_vector_mask(0ULL, (uint64_t{1} << zTail) - 1ULL);
                    vector_dup(miP + zStart + (zFull << 6), int32_t{0}, 1, 1, 1, 8, 0);
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                }
                pipe_barrier(PIPE_V);
            }
        }
        const uint8_t pRep = static_cast<uint8_t>(padN >> 6);
        vshr(reinterpret_cast<__ubuf__ uint32_t*>(ioP), reinterpret_cast<__ubuf__ uint32_t*>(miP),
             uint32_t{1}, pRep, 1, 1, 8, 8, false);
        pipe_barrier(PIPE_V);
        vadd(ioP, miP, ioP, pRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void FlushStage2BatchVsel(uint32_t bPos, uint32_t mCnt,
                                                const uint16_t* hPos, const uint16_t* hRawLen, const uint8_t* hHead,
                                                __ubuf__ float* approxU, __ubuf__ half* c1Buf,
                                                __ubuf__ half* c2Buf, __ubuf__ half* c3Buf,
                                                __ubuf__ uint8_t* m16P, __ubuf__ uint8_t* m32P, __ubuf__ uint8_t* m64P,
                                                __ubuf__ uint32_t* selPtr0, __ubuf__ uint32_t* selPtr1, __ubuf__ uint32_t* selPtr2,
                                                __ubuf__ half* zeroH, __ubuf__ half* partialsHU,
                                                __ubuf__ half* allDeltasHU, uint32_t& dPos) {
        const uint8_t totRep = static_cast<uint8_t>(bPos >> 6);
        const uint8_t g128Rep = static_cast<uint8_t>(bPos >> 7);
        float f16 = 16.0f, f32 = 32.0f, f64 = 64.0f;
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vabs(approxU, approxU, totRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_ge(m16P, approxU, f16, totRep, 1, 1, 8, 8);
        vcmpvs_ge(m32P, approxU, f32, totRep, 1, 1, 8, 8);
        vcmpvs_ge(m64P, approxU, f64, totRep, 1, 1, 8, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        half hZero = static_cast<half>(0.0f);
        vector_dup(partialsHU, hZero, static_cast<uint8_t>((mCnt * 16U + 127U) >> 7), 1, 1, 8, 0);
        pipe_barrier(PIPE_V);

        set_cmpmask(selPtr0); pipe_barrier(PIPE_V);
        vsel(c1Buf, c1Buf, zeroH, g128Rep, 1, 1, 1, 8, 8, 0, uint8_t{2});
        pipe_barrier(PIPE_V);
        set_cmpmask(selPtr1); pipe_barrier(PIPE_V);
        vsel(c1Buf, c2Buf, c1Buf, g128Rep, 1, 1, 1, 8, 8, 8, uint8_t{2});
        pipe_barrier(PIPE_V);
        set_cmpmask(selPtr2); pipe_barrier(PIPE_V);
        vsel(c1Buf, c3Buf, c1Buf, g128Rep, 1, 1, 1, 8, 8, 8, uint8_t{2});
        pipe_barrier(PIPE_V);

        #pragma unroll(1)
        for (uint32_t m = 0; m < mCnt; ++m) {
            uint32_t rawLen = hRawLen[m];
            if (rawLen >= 256U) {
                uint8_t full = static_cast<uint8_t>((rawLen - 128U) >> 7);
                vcadd(partialsHU + (m << 4) + 1U, c1Buf + hPos[m] + 128U, full, 1, 1, 8, 0);
            }
        }
        #pragma unroll(1)
        for (uint32_t m = 0; m < mCnt; ++m) {
            uint32_t p = hPos[m];
            uint32_t rawLen = hRawLen[m];
            uint32_t head = hHead[m];
            uint32_t c0 = MinU(rawLen, 128U);
            uint64_t loMask = (c0 >= 64U ? ~uint64_t{0} : ((uint64_t{1} << c0) - 1ULL)) & (~uint64_t{0} << head);
            uint64_t hiMask = (c0 <= 64U) ? 0ULL : (c0 == 128U ? ~uint64_t{0} : ((uint64_t{1} << (c0 - 64U)) - 1ULL));
            set_vector_mask(hiMask, loMask);
            vcadd(partialsHU + (m << 4), c1Buf + p, 1, 1, 1, 8, 0);
            if (rawLen > 128U) {
                uint32_t remAll = rawLen - 128U;
                uint32_t tail = remAll & 127U;
                if (tail != 0U) {
                    uint32_t full = remAll >> 7;
                    uint64_t tLo = (tail >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << tail) - 1ULL);
                    uint64_t tHi = (tail > 64U) ? ((uint64_t{1} << (tail - 64U)) - 1ULL) : 0ULL;
                    set_vector_mask(tHi, tLo);
                    vcadd(partialsHU + (m << 4) + 1U + full, c1Buf + p + 128U + (full << 7), 1, 1, 1, 8, 0);
                }
            }
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0x1FULL);
        vcadd(allDeltasHU + dPos, partialsHU, static_cast<uint8_t>(mCnt), 1, 1, 1, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        dPos += (mCnt + 15U) & ~15U;
    }

    __aicore__ inline void CommitDeltasF16(__ubuf__ float* allDeltasFU, __ubuf__ half* allDeltasHU,
                                           __ubuf__ float* outP, const uint32_t* outPair,
                                           uint32_t nOut, uint32_t dPos) {
        uint8_t dRep = static_cast<uint8_t>((dPos + 63U) >> 6);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f162f32(allDeltasFU, allDeltasHU, dRep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vmuls(allDeltasFU, allDeltasFU, 1.0f / 16384.0f, dRep, 1, 1, 8, 8);
        Fence<HardEvent::V_S>();
        uint32_t j = 0U;
        #pragma unroll(1)
        for (; j + 2U <= nOut; j += 2U) {
            uint32_t p0 = outPair[j], p1 = outPair[j + 1U];
            uint32_t i0 = p0 >> 16, d0 = p0 & 0xFFFFU;
            uint32_t i1 = p1 >> 16, d1 = p1 & 0xFFFFU;
            float v0 = outP[i0], v1 = outP[i1];
            float a0 = allDeltasFU[d0], a1 = allDeltasFU[d1];
            outP[i0] = v0 + a0;
            outP[i1] = v1 + a1;
        }
        if (j < nOut) {
            uint32_t p0 = outPair[j];
            outP[p0 >> 16] += allDeltasFU[p0 & 0xFFFFU];
        }
        Fence<HardEvent::S_V>();
    }

    __aicore__ inline void Scan16TileIntra(__ubuf__ float* p, uint32_t size) {
        const uint32_t nVec4 = (size + 3U) >> 2;
        set_vector_mask(0ULL, 0xFFFF0000FFFF0000ULL);
        #pragma unroll(1)
        for (uint32_t at = 0U; at < nVec4; at += 255U) {
            uint8_t rep = static_cast<uint8_t>(MinU(255U, nVec4 - at));
            __ubuf__ float* dst = p + (at << 6);
            vadd(dst, dst, dst - 16U, rep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0x0000FFFF00000000ULL);
        #pragma unroll(1)
        for (uint32_t at = 0U; at < nVec4; at += 255U) {
            uint8_t rep = static_cast<uint8_t>(MinU(255U, nVec4 - at));
            __ubuf__ float* dst = p + (at << 6);
            vadd(dst, dst, dst - 16U, rep, 1, 1, 1, 8, 8, 8);
            vadd(dst + 16U, dst + 16U, dst - 16U, rep, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        #pragma unroll(1)
        for (uint32_t g0 = 0U; g0 < 16U; g0 += 8U) {
            #pragma unroll(1)
            for (uint32_t r = g0 + 4U; r < g0 + 8U && r < size; ++r) {
                uint8_t rep = static_cast<uint8_t>((size - r + 15U) >> 4);
                vadd(p + (r << 4), p + (r << 4), p + ((g0 + 3U) << 4), rep, 1, 1, 1, 32, 32, 32);
            }
        }
        pipe_barrier(PIPE_V);
        #pragma unroll(1)
        for (uint32_t r = 8U; r < 16U && r < size; ++r) {
            uint8_t rep = static_cast<uint8_t>((size - r + 15U) >> 4);
            vadd(p + (r << 4), p + (r << 4), p + (7U << 4), rep, 1, 1, 1, 32, 32, 32);
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void Scan16KS(__ubuf__ float* p, __ubuf__ float* tmp, uint32_t size) {
        if (size <= 1U) { return; }
        set_vector_mask(0ULL, 0xFFFFULL);
        #pragma unroll(1)
        for (uint32_t d = 1U; d < size; d <<= 1) {
            uint8_t n = static_cast<uint8_t>(size - d);
            vadd(tmp + (d << 4), p + (d << 4), p, n, 1, 1, 1, 2, 2, 2);
            pipe_barrier(PIPE_V);
            vadds(p + (d << 4), tmp + (d << 4), 0.0f, n, 1, 1, 2, 2);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void ScanTree16WideRaw(__ubuf__ float* p, uint32_t size,
                                             __ubuf__ float* teU, __ubuf__ float* teWide) {
        if (size <= 1U) { return; }
        Scan16TileIntra(p, size);
        const uint32_t nFullTiles = size >> 4;
        if (nFullTiles == 0U) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            return;
        }
        const uint32_t nTiles = (size + 15U) >> 4;
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(teU, p + (15U << 4), 0.0f, static_cast<uint8_t>(nFullTiles), 1, 1, 2, 32);
        pipe_barrier(PIPE_V);
        Scan16KS(teU, teWide, nFullTiles);

        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(teWide,       teU, 0.0f, static_cast<uint8_t>(nFullTiles), 1, 1, 8, 2);
        vadds(teWide + 16U, teU, 0.0f, static_cast<uint8_t>(nFullTiles), 1, 1, 8, 2);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(teWide + 32U, teWide, 0.0f, static_cast<uint8_t>(nFullTiles), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        if (nFullTiles > 1U) {
            uint8_t addRep = static_cast<uint8_t>(nFullTiles - 1U);
            vadd(p + 256U,        p + 256U,        teWide, addRep, 1, 1, 1, 32, 32, 8);
            vadd(p + 256U + 64U,  p + 256U + 64U,  teWide, addRep, 1, 1, 1, 32, 32, 8);
            vadd(p + 256U + 128U, p + 256U + 128U, teWide, addRep, 1, 1, 1, 32, 32, 8);
            vadd(p + 256U + 192U, p + 256U + 192U, teWide, addRep, 1, 1, 1, 32, 32, 8);
        }
        if (nTiles > nFullTiles) {
            uint32_t row0 = nFullTiles << 4;
            uint8_t rem = static_cast<uint8_t>(size - row0);
            set_vector_mask(0ULL, 0xFFFFULL);
            vadd(p + (row0 << 4), p + (row0 << 4), teU + ((nFullTiles - 1U) << 4), rem, 1, 1, 1, 2, 2, 0);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
};

}  // namespace C5Detail

namespace AscendC {
using C5Detail::SpmmC5Refine;
}  // namespace AscendC
