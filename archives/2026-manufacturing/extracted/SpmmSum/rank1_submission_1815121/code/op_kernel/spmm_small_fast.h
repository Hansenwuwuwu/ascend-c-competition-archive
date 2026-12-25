#pragma once

#include "kernel_operator.h"
#include "spmm_sum_tiling.h"

namespace spmm_small_fast {

using namespace AscendC;

template <class T>
class SpmmSmallK1 {
public:
    __aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
                               GM_ADDR mat, GM_ADDR out,
                               const __gm__ uint32_t* tp) {
        // Single-core ultra-slim K1 (rows <= 64, E <= 128, N <= 1024, blocks == 1)
        // Host-precomputed tiling + earliest 4xMTE2 + Zero-off0I + Early F16 vconv in B1
        // + Coarse-First (compact d=8..64 on AU/BU -> vbrcb -> bank-conflict-free d=1..4 on AU8/BU8).
        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, 1);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());

        __ubuf__ int64_t* rpRawU = reinterpret_cast<__ubuf__ int64_t*>(ub + 0U);
        __ubuf__ uint32_t* idxU = reinterpret_cast<__ubuf__ uint32_t*>(ub + 768U);
        __ubuf__ T* wU = reinterpret_cast<__ubuf__ T*>(ub + 1280U);
        __ubuf__ T* dU = reinterpret_cast<__ubuf__ T*>(ub + 1792U);
        __ubuf__ float* gFU = reinterpret_cast<__ubuf__ float*>(ub + 5888U);
        __ubuf__ int32_t* maskI = reinterpret_cast<__ubuf__ int32_t*>(ub + 6400U);
        __ubuf__ float* bAU = reinterpret_cast<__ubuf__ float*>(ub + 6656U);          // %512==0, 256B
        __ubuf__ float* AU = bAU + 64U;                                               // 6912, %512==256
        __ubuf__ float* bBU = reinterpret_cast<__ubuf__ float*>(ub + 7424U);          // %512==256, 256B (+24 blk)
        __ubuf__ float* BU = bBU + 64U;                                               // 7680, %512==0
        __ubuf__ float* bAU8 = reinterpret_cast<__ubuf__ float*>(ub + 8192U);         // %512==0, 256B (+48 blk)
        __ubuf__ float* AU8 = bAU8 + 64U;                                             // 8448, %512==256, 4096B
        __ubuf__ float* bBU8 = reinterpret_cast<__ubuf__ float*>(ub + 12544U);        // %512==256, 256B
        __ubuf__ float* BU8 = bBU8 + 64U;                                             // 12800, %512==0, 4096B
        __ubuf__ int32_t* rp0I = reinterpret_cast<__ubuf__ int32_t*>(ub + 17408U);
        __ubuf__ int32_t* rp1I = rp0I + 64U;
        __ubuf__ float* pt0FU = reinterpret_cast<__ubuf__ float*>(ub + 18176U);       // %512==256
        __ubuf__ float* pt1FU = pt0FU + 64U;                                          // 18432, %512==0
        __ubuf__ half* outHU = reinterpret_cast<__ubuf__ half*>(ub + 18688U);
        __ubuf__ float* dFU = reinterpret_cast<__ubuf__ float*>(ub + 19200U);
        __ubuf__ float* wFU = reinterpret_cast<__ubuf__ float*>(ub + 23296U);

        const __gm__ uint64_t* tp64 = reinterpret_cast<const __gm__ uint64_t*>(tp);
        uint64_t p0 = tp64[0];
        uint32_t lo32 = static_cast<uint32_t>(p0);
        uint32_t hi32 = static_cast<uint32_t>(p0 >> 32U);
        uint16_t colBlk = static_cast<uint16_t>((lo32 >> 26U) & 0x1FU);
        uint16_t valBlk = static_cast<uint16_t>(hi32 & 0x1FU);
        uint16_t matBlk = static_cast<uint16_t>((hi32 >> 5U) & 0xFFU);
        uint16_t rpBlk = static_cast<uint16_t>((hi32 >> 13U) & 0x1FU);
        copy_gm_to_ubuf(idxU, reinterpret_cast<__gm__ uint32_t*>(col), 0, 1, colBlk, 0, 0);
        copy_gm_to_ubuf(wU, reinterpret_cast<__gm__ T*>(value), 0, 1, valBlk, 0, 0);
        copy_gm_to_ubuf(dU, reinterpret_cast<__gm__ T*>(mat), 0, 1, matBlk, 0, 0);
        copy_gm_to_ubuf(rpRawU, reinterpret_cast<__gm__ int64_t*>(rowptr), 0, 1, rpBlk, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Hide UB zero-guards and maskI synthesis inside MTE2 wait window
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(maskI, int32_t{0x55555555}, 1, 1, 1, 8, 0);
        vector_dup(bAU, 0.0f, 3, 1, 1, 24, 0);
        vector_dup(bBU8, 0.0f, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vadds(maskI, maskI, int32_t{-1}, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        uint32_t R = lo32 & 0x7FU;
        uint32_t E = (lo32 >> 7U) & 0xFFU;
        uint16_t outBlk = static_cast<uint16_t>((hi32 >> 18U) & 0xFU);
        uint8_t rp0R = static_cast<uint8_t>((hi32 >> 22U) & 0x3U);
        uint8_t rp1R = static_cast<uint8_t>((hi32 >> 24U) & 0x3U);
        uint8_t nBlk8 = static_cast<uint8_t>(colBlk);
        uint8_t matConvR = static_cast<uint8_t>((hi32 >> 26U) & 0x1FU);
        uint64_t rMask = (R >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << R) - 1ULL);
        uint64_t mLo = (E >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << E) - 1ULL);
        uint64_t mHi = (E > 64U) ? ((E >= 128U) ? ~uint64_t{0} : ((uint64_t{1} << (E - 64U)) - 1ULL)) : 0ULL;

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp0I), reinterpret_cast<__ubuf__ uint32_t*>(rpRawU),
                  reinterpret_cast<__ubuf__ uint32_t*>(rpRawU) + 1024U, rp0R, 1, 1, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp1I), reinterpret_cast<__ubuf__ uint32_t*>(rpRawU),
                  reinterpret_cast<__ubuf__ uint32_t*>(maskI), rp1R, 1, 0, 8, 1);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vshl(idxU, idxU, uint32_t{2}, 2, 1, 1, 8, 8);
        if constexpr (sizeof(T) == 2) {
            vconv_f162f32(dFU, dU, matConvR, 1, 1, 8, 4);
            vconv_f162f32(wFU, wU, 2, 1, 1, 8, 4);
        }
        pipe_barrier(PIPE_V);

        uint32_t dAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(
            sizeof(T) == 2 ? reinterpret_cast<__ubuf__ uint8_t*>(dFU) : reinterpret_cast<__ubuf__ uint8_t*>(dU)));
        set_vector_mask(0ULL, rMask);
        vmax(rp1I, rp1I, rp0I, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, mLo);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(gFU), idxU, dAddr, 8, 1);
        if (mHi) {
            set_vector_mask(0ULL, mHi);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(gFU) + 64U, idxU + 64U, dAddr, 8, 1);
        }
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        __ubuf__ float* wSrc = (sizeof(T) == 2) ? wFU : reinterpret_cast<__ubuf__ float*>(wU);
        vmul(AU, gFU, wSrc, 2, 1, 1, 1, 8, 8, 8);
        vshl(reinterpret_cast<__ubuf__ uint32_t*>(rp0I), reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
             uint32_t{5}, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Coarse-First Kogge-Stone: d=8,16,32,64 on compact 2-rep AU/BU -> vbrcb -> d=1,2,4 on AU8/BU8
        vadd(BU, AU, AU - 8U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(AU, BU, BU - 16U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(BU, AU, AU - 32U, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(BU + 64U, BU + 64U, BU, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(AU8), reinterpret_cast<__ubuf__ uint32_t*>(BU),
              1, 8, nBlk8);
        pipe_barrier(PIPE_V);
        vadd(BU8, AU8, AU8 - 8U, nBlk8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(AU8, BU8, BU8 - 16U, nBlk8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(BU8, AU8, AU8 - 32U, nBlk8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

        uint32_t pAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(BU8));
        set_vector_mask(0ULL, rMask);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pt0FU), reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
                pAddr - 32U, 8, 2);
        pipe_barrier(PIPE_V);
        vsub(pt0FU, pt1FU, pt0FU, 1, 1, 1, 1, 8, 8, 8);
        if constexpr (sizeof(T) == 2) {
            pipe_barrier(PIPE_V);
            vconv_f322f16r(outHU, pt0FU, 1, 1, 1, 4, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(out), outHU, 0, 1, outBlk, 0, 0);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(out), pt0FU, 0, 1, outBlk, 0, 0);
        }
    }
};

template <class T>
class SpmmSmallK16 {
public:
    __aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
                               GM_ADDR mat, GM_ADDR out,
                               const __gm__ uint32_t* tp) {
        // Single-core optimized K16 (rows <= 128, E <= 384, N <= 512, blocks == 1)
        // Host-precomputed tiling + earliest 4xMTE2 (EV0/EV1 overlap).
        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, 1);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());

        __ubuf__ int64_t* rpUb = reinterpret_cast<__ubuf__ int64_t*>(ub + 0U);
        __ubuf__ uint32_t* colUb = reinterpret_cast<__ubuf__ uint32_t*>(ub + 1280U);
        __ubuf__ T* valUb = reinterpret_cast<__ubuf__ T*>(ub + 3072U);
        __ubuf__ T* matUb = reinterpret_cast<__ubuf__ T*>(ub + 4608U);

        if constexpr (sizeof(T) == 2) {
            // FP16 path (C8): In-place tree B=8 + ZERO-E7 + exact FP32 Stage 2
            // + 8A early fp16(tBU) + staggered 4xGatherb + fused single vshl<<5 (0/3000 fail, wb=1).
            __ubuf__ half* spreadU = reinterpret_cast<__ubuf__ half*>(ub + 37376U);
            __ubuf__ int32_t* maskI = reinterpret_cast<__ubuf__ int32_t*>(ub + 61952U);
            __ubuf__ half* bAU = reinterpret_cast<__ubuf__ half*>(ub + 63488U);             // %512==0
            __ubuf__ half* AU = bAU + 128U;                                                 // %512==256
            __ubuf__ float* tbAU = reinterpret_cast<__ubuf__ float*>(ub + 76288U);          // %512==0
            __ubuf__ float* tbBU = reinterpret_cast<__ubuf__ float*>(ub + 80640U);          // %512==256
            __ubuf__ float* tAU = tbAU + 256U;
            __ubuf__ float* tBU = tbBU + 256U;
            __ubuf__ int32_t* rp0I = reinterpret_cast<__ubuf__ int32_t*>(ub + 84736U);
            __ubuf__ half* loc0HU = reinterpret_cast<__ubuf__ half*>(ub + 87552U);          // %512==0
            __ubuf__ half* loc1HU = reinterpret_cast<__ubuf__ half*>(ub + 91904U);          // %512==256
            __ubuf__ half* locDiffHU = reinterpret_cast<__ubuf__ half*>(ub + 96256U);       // %512==0
            __ubuf__ half* bDiffHU = reinterpret_cast<__ubuf__ half*>(ub + 100608U);        // %512==256
            __ubuf__ half* tbBHU = reinterpret_cast<__ubuf__ half*>(ub + 104960U);          // %512==0
            __ubuf__ half* tBHU = tbBHU + 128U;
            __ubuf__ half* b0HU = reinterpret_cast<__ubuf__ half*>(ub + 107008U);           // %512==0
            __ubuf__ half* b1HU = reinterpret_cast<__ubuf__ half*>(ub + 111360U);           // %512==256
            __ubuf__ half* outHU = reinterpret_cast<__ubuf__ half*>(ub + 115712U);          // %512==0

            const __gm__ uint64_t* tp64 = reinterpret_cast<const __gm__ uint64_t*>(tp);
            uint64_t w0 = tp64[0];
            uint16_t rpBlk = static_cast<uint16_t>(w0 & 0xFFU);
            uint16_t colBlk = static_cast<uint16_t>((w0 >> 8U) & 0xFFU);
            uint16_t valBlk = static_cast<uint16_t>((w0 >> 16U) & 0xFFU);
            uint32_t rpStride = static_cast<uint32_t>((w0 >> 24U) & 0xFFU);
            uint16_t matBlk = static_cast<uint16_t>((w0 >> 32U) & 0xFFFFU);
            uint16_t outBlk = static_cast<uint16_t>((w0 >> 48U) & 0xFFFFU);

            copy_gm_to_ubuf(rpUb, reinterpret_cast<__gm__ int64_t*>(rowptr), 0, 1, rpBlk, 0, 0);
            copy_gm_to_ubuf(colUb, reinterpret_cast<__gm__ uint32_t*>(col), 0, 1, colBlk, 0, 0);
            copy_gm_to_ubuf(valUb, reinterpret_cast<__gm__ T*>(value), 0, 1, valBlk, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(matUb, reinterpret_cast<__gm__ T*>(mat), 0, 1, matBlk, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(maskI, int32_t{0x55555555}, 1, 1, 1, 8, 0);
            vector_dup(tbAU, 0.0f, 4, 1, 1, 8, 0);
            vector_dup(tbBU + 128U, 0.0f, 2, 1, 1, 8, 0);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(bAU, static_cast<half>(0.0f), 1, 1, 1, 8, 0);
            vector_dup(tbBHU, static_cast<half>(0.0f), 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 1ULL);
            vadds(maskI, maskI, int32_t{-1}, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            uint64_t w1 = tp64[1];
            uint64_t w2 = tp64[2];
            uint32_t w3 = tp[6];
            uint8_t rp0R = static_cast<uint8_t>(w1 & 0xFFU);
            uint8_t rp1R = static_cast<uint8_t>((w1 >> 8U) & 0xFFU);
            uint8_t eBatches = static_cast<uint8_t>((w1 >> 16U) & 0xFFU);
            uint8_t idxRep = static_cast<uint8_t>((w1 >> 24U) & 0xFFU);
            uint8_t rpRep = static_cast<uint8_t>((w1 >> 32U) & 0xFFU);
            uint8_t bothRep = static_cast<uint8_t>((w1 >> 40U) & 0xFFU);
            uint8_t nBlk8U8 = static_cast<uint8_t>(w2 & 0xFFU);
            uint8_t tRep = static_cast<uint8_t>((w2 >> 16U) & 0xFFU);
            uint8_t tailR = static_cast<uint8_t>((w2 >> 24U) & 0xFFU);
            uint8_t locSubRep = static_cast<uint8_t>((w2 >> 32U) & 0xFFU);
            uint8_t rpBat = static_cast<uint8_t>((w2 >> 40U) & 0xFFU);
            uint32_t rRem = static_cast<uint32_t>((w2 >> 48U) & 0xFFU);
            uint32_t rBase = static_cast<uint32_t>((w2 >> 56U) & 0xFFU);
            uint32_t eBlk = w3 & 0xFFFFU;
            uint64_t mTail = static_cast<uint64_t>(w3 >> 16U);
            __ubuf__ int32_t* rp1I = rp0I + rpStride;
            __ubuf__ int32_t* blkBothI = rp0I + (rpStride << 1U);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (mTail) {
                set_vector_mask(0ULL, mTail);
                vector_dup(reinterpret_cast<__ubuf__ float*>(colUb + eBlk), 0.0f, 1, 1, 1, 8, 0);
            }
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp0I), reinterpret_cast<__ubuf__ uint32_t*>(rpUb),
                      reinterpret_cast<__ubuf__ uint32_t*>(rpUb) + 1024U, rp0R, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp1I), reinterpret_cast<__ubuf__ uint32_t*>(rpUb),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskI), rp1R, 1, 0, 8, 1);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(spreadU), reinterpret_cast<__ubuf__ uint16_t*>(valUb),
                  1, 8, eBatches);
            pipe_barrier(PIPE_V);

            if (rRem) {
                set_vector_mask(0ULL, (~uint64_t{0}) << rRem);
                vector_dup(rp0I + rBase, int32_t{0}, 1, 1, 1, 8, 0);
                vector_dup(rp1I + rBase, int32_t{0}, 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
            }
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vshl(colUb, colUb, uint32_t{5}, idxRep, 1, 1, 8, 8);
            vmax(rp1I, rp1I, rp0I, rpRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            vshr(reinterpret_cast<__ubuf__ uint32_t*>(blkBothI), reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
                 uint32_t{3}, bothRep, 1, 1, 8, 8, false);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(rp0I), reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
                 uint32_t{5}, static_cast<uint8_t>(bothRep << 1U), 1, 1, 8, 8);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(AU), colUb,
                     static_cast<uint32_t>(reinterpret_cast<uint64_t>(matUb)), 8, 1, eBatches);
            pipe_barrier(PIPE_V);
            vmul(AU, AU, spreadU, nBlk8U8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 1: Exact in-place tree B=8 scan in FP16
            set_vector_mask(0xFFFF0000FFFF0000ULL, 0xFFFF0000FFFF0000ULL);
            vadd(AU, AU, AU - 16U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0x0000FFFF00000000ULL, 0x0000FFFF00000000ULL);
            vadd(AU, AU, AU - 16U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0xFFFF000000000000ULL, 0xFFFF000000000000ULL);
            vadd(AU, AU, AU - 32U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0ULL);
            vadd(AU, AU, AU + 48U, nBlk8U8, 1, 1, 0, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 2: Extract block totals to FP32 + ZERO-E7 + exact FP32 Kogge-Stone scan
            set_vector_mask(0ULL, 0xFFFFULL);
            vconv_f162f32(tAU, AU + 112U, nBlk8U8, 1, 1, 2, 8);
            pipe_barrier(PIPE_V);
            vector_dup(AU + 112U, static_cast<half>(0.0f), nBlk8U8, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vadd(tBU, tAU, tAU - 16U, tRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadd(tAU, tBU, tBU - 32U, tRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadd(tBU, tAU, tAU - 64U, tRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadd(tAU, tBU, tBU - 128U, tRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadd(tBU, tAU, tAU - 256U, tRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

            // Stage 3 (8A): Overlap d=32 with loc0/loc1 gather -> early fp16(tBU) -> staggered 4xGatherb
            uint32_t locBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(bAU + 112U));
            uint32_t blkBaseH = static_cast<uint32_t>(reinterpret_cast<uint64_t>(tbBHU + 112U));
            if (tailR) {
                vadd(tBU + 512U, tBU + 512U, tBU, tailR, 1, 1, 1, 8, 8, 8);
            }
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(loc0HU), reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
                     locBaseAddr, 8, 1, rpBat);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(loc1HU), reinterpret_cast<__ubuf__ uint32_t*>(rp1I),
                     locBaseAddr, 8, 1, rpBat);
            pipe_barrier(PIPE_V);
            vsub(locDiffHU, loc1HU, loc0HU, locSubRep, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f322f16r(tBHU, tBU, tRep, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(b0HU), reinterpret_cast<__ubuf__ uint32_t*>(blkBothI),
                     blkBaseH, 8, 1, rpBat);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(b1HU), reinterpret_cast<__ubuf__ uint32_t*>(blkBothI + rpStride),
                     blkBaseH, 8, 1, rpBat);
            pipe_barrier(PIPE_V);
            vsub(bDiffHU, b1HU, b0HU, locSubRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(outHU, bDiffHU, locDiffHU, locSubRep, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(out), outHU, 0, 1, outBlk, 0, 0);
        } else {
            // FP32 path (C2): Planar 2-Level B=8/16 + fixed AU_Hi + 1-op strided dup + staggered 4xGatherb
            __ubuf__ float* spreadU = reinterpret_cast<__ubuf__ float*>(ub + 37376U);       // %512==0
            __ubuf__ int32_t* maskI = reinterpret_cast<__ubuf__ int32_t*>(ub + 49664U);
            __ubuf__ int32_t* rp0I = reinterpret_cast<__ubuf__ int32_t*>(ub + 49920U);
            __ubuf__ float* bAU_Lo = reinterpret_cast<__ubuf__ float*>(ub + 51200U);        // %512==0
            __ubuf__ float* AU_Lo = bAU_Lo + 64U;                                           // %512==256
            __ubuf__ float* bAU_Hi = reinterpret_cast<__ubuf__ float*>(ub + 64000U);        // %512==0
            __ubuf__ float* AU_Hi = bAU_Hi + 64U;                                           // %512==256
            __ubuf__ float* tbAU_Lo = reinterpret_cast<__ubuf__ float*>(ub + 76800U);       // %512==0
            __ubuf__ float* tAU_Lo = tbAU_Lo + 64U;                                         // %512==256
            __ubuf__ float* tbBU_Lo = reinterpret_cast<__ubuf__ float*>(ub + 78080U);       // %512==256 (+40 blk)
            __ubuf__ float* tBU_Lo = tbBU_Lo + 64U;                                         // %512==0
            __ubuf__ float* tbAU_Hi = reinterpret_cast<__ubuf__ float*>(ub + 79360U);       // %512==0 (+80 blk)
            __ubuf__ float* tAU_Hi = tbAU_Hi + 64U;                                         // %512==256
            __ubuf__ float* tbBU_Hi = reinterpret_cast<__ubuf__ float*>(ub + 80640U);       // %512==256 (+120 blk)
            __ubuf__ float* tBU_Hi = tbBU_Hi + 64U;                                         // %512==0
            __ubuf__ float* loc0FU = reinterpret_cast<__ubuf__ float*>(ub + 81920U);        // %512==0
            __ubuf__ float* loc1FU = reinterpret_cast<__ubuf__ float*>(ub + 90368U);        // %512==256
            __ubuf__ float* outFU = reinterpret_cast<__ubuf__ float*>(ub + 99072U);         // %512==256

            const __gm__ uint64_t* tp64 = reinterpret_cast<const __gm__ uint64_t*>(tp);
            uint64_t w0 = tp64[0];
            uint16_t rpBlk = static_cast<uint16_t>(w0 & 0xFFU);
            uint16_t colBlk = static_cast<uint16_t>((w0 >> 8U) & 0xFFU);
            uint16_t valBlk = static_cast<uint16_t>((w0 >> 16U) & 0xFFU);
            uint32_t rpStride = static_cast<uint32_t>((w0 >> 24U) & 0xFFU);
            uint16_t matBlk = static_cast<uint16_t>((w0 >> 32U) & 0xFFFFU);
            uint16_t outBlk = static_cast<uint16_t>((w0 >> 48U) & 0xFFFFU);

            copy_gm_to_ubuf(rpUb, reinterpret_cast<__gm__ int64_t*>(rowptr), 0, 1, rpBlk, 0, 0);
            copy_gm_to_ubuf(colUb, reinterpret_cast<__gm__ uint32_t*>(col), 0, 1, colBlk, 0, 0);
            copy_gm_to_ubuf(valUb, reinterpret_cast<__gm__ T*>(value), 0, 1, valBlk, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(matUb, reinterpret_cast<__gm__ T*>(mat), 0, 1, matBlk, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(maskI, int32_t{0x55555555}, 1, 1, 1, 8, 0);
            vector_dup(bAU_Lo, 0.0f, 1, 1, 1, 8, 0);
            vector_dup(bAU_Hi, 0.0f, 1, 1, 1, 8, 0);
            vector_dup(tbAU_Lo, 0.0f, 4, 1, 1, 40, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 1ULL);
            vadds(maskI, maskI, int32_t{-1}, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            uint64_t w1 = tp64[1];
            uint64_t w2 = tp64[2];
            uint32_t w3 = tp[6];
            uint8_t rp0R = static_cast<uint8_t>(w1 & 0xFFU);
            uint8_t rp1R = static_cast<uint8_t>((w1 >> 8U) & 0xFFU);
            uint8_t eBatches = static_cast<uint8_t>((w1 >> 16U) & 0xFFU);
            uint8_t idxRep = static_cast<uint8_t>((w1 >> 24U) & 0xFFU);
            uint8_t rpRep = static_cast<uint8_t>((w1 >> 32U) & 0xFFU);
            uint8_t bothRep = static_cast<uint8_t>((w1 >> 40U) & 0xFFU);
            uint8_t rowRep = static_cast<uint8_t>((w1 >> 48U) & 0xFFU);
            uint8_t nBlk8U8 = static_cast<uint8_t>(w2 & 0xFFU);
            uint8_t nBlk16U8 = static_cast<uint8_t>((w2 >> 8U) & 0xFFU);
            uint8_t tRep16 = static_cast<uint8_t>((w2 >> 16U) & 0xFFU);
            uint8_t tailR = static_cast<uint8_t>((w2 >> 24U) & 0xFFU);
            uint8_t rpBat = static_cast<uint8_t>((w2 >> 40U) & 0xFFU);
            uint32_t rRem = static_cast<uint32_t>((w2 >> 48U) & 0xFFU);
            uint32_t rBase = static_cast<uint32_t>((w2 >> 56U) & 0xFFU);
            uint32_t eBlk = w3 & 0xFFFFU;
            uint64_t mTail = static_cast<uint64_t>(w3 >> 16U);
            __ubuf__ int32_t* rp1I = rp0I + rpStride;

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (mTail) {
                set_vector_mask(0ULL, mTail);
                vector_dup(reinterpret_cast<__ubuf__ float*>(colUb + eBlk), 0.0f, 1, 1, 1, 8, 0);
            }
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp0I), reinterpret_cast<__ubuf__ uint32_t*>(rpUb),
                      reinterpret_cast<__ubuf__ uint32_t*>(rpUb) + 1024U, rp0R, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(rp1I), reinterpret_cast<__ubuf__ uint32_t*>(rpUb),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskI), rp1R, 1, 0, 8, 1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(spreadU), reinterpret_cast<__ubuf__ uint32_t*>(valUb),
                  1, 8, eBatches);
            pipe_barrier(PIPE_V);

            if (rRem) {
                set_vector_mask(0ULL, (~uint64_t{0}) << rRem);
                vector_dup(rp0I + rBase, int32_t{0}, 1, 1, 1, 8, 0);
                vector_dup(rp1I + rBase, int32_t{0}, 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
            }
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vshl(colUb, colUb, uint32_t{6}, idxRep, 1, 1, 8, 8);
            vmax(rp1I, rp1I, rp0I, rpRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vshl(reinterpret_cast<__ubuf__ uint32_t*>(rp0I), reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
                 uint32_t{5}, bothRep, 1, 1, 8, 8);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matUb));
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(AU_Lo), colUb, matAddr, 8, 1, eBatches);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(AU_Hi), colUb, matAddr + 32U, 8, 1, eBatches);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vmul(AU_Lo, AU_Lo, spreadU, nBlk8U8, 1, 1, 1, 8, 8, 8);
            vmul(AU_Hi, AU_Hi, spreadU, nBlk8U8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 1: In-place B=8 tree scan on Lo & Hi planes
            set_vector_mask(0ULL, 0xFF00FF00FF00FF00ULL);
            vadd(AU_Lo, AU_Lo, AU_Lo - 8U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            vadd(AU_Hi, AU_Hi, AU_Hi - 8U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0x00FF000000FF0000ULL);
            vadd(AU_Lo, AU_Lo, AU_Lo - 8U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            vadd(AU_Hi, AU_Hi, AU_Hi - 8U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, 0xFF000000FF000000ULL);
            vadd(AU_Lo, AU_Lo, AU_Lo - 16U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            vadd(AU_Hi, AU_Hi, AU_Hi - 16U, nBlk8U8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFF00000000ULL);
            vadd(AU_Lo, AU_Lo, AU_Lo + 24U, nBlk8U8, 1, 1, 0, 8, 8, 8);
            vadd(AU_Hi, AU_Hi, AU_Hi + 24U, nBlk8U8, 1, 1, 0, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // Stage 2: 2-Level B=8/16 (nBlk16=19, tRep16=3)
            set_vector_mask(0ULL, 0xFFULL);
            vadd(tAU_Lo, AU_Lo + 56U, AU_Lo + 120U, nBlk16U8, 1, 1, 1, 1, 16, 16);
            vadd(tAU_Hi, AU_Hi + 56U, AU_Hi + 120U, nBlk16U8, 1, 1, 1, 1, 16, 16);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vadd(tBU_Lo, tAU_Lo, tAU_Lo - 8U, tRep16, 1, 1, 1, 8, 8, 8);
            vadd(tBU_Hi, tAU_Hi, tAU_Hi - 8U, tRep16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadd(tAU_Lo, tBU_Lo, tBU_Lo - 16U, tRep16, 1, 1, 1, 8, 8, 8);
            vadd(tAU_Hi, tBU_Hi, tBU_Hi - 16U, tRep16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadd(tBU_Lo, tAU_Lo, tAU_Lo - 32U, tRep16, 1, 1, 1, 8, 8, 8);
            vadd(tBU_Hi, tAU_Hi, tAU_Hi - 32U, tRep16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vadd(tAU_Lo, tBU_Lo, tBU_Lo - 64U, tRep16, 1, 1, 1, 8, 8, 8);
            vadd(tAU_Hi, tBU_Hi, tBU_Hi - 64U, tRep16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            if (tailR) {
                vadd(tAU_Lo + 128U, tAU_Lo + 128U, tAU_Lo, tailR, 1, 1, 1, 8, 8, 8);
                vadd(tAU_Hi + 128U, tAU_Hi + 128U, tAU_Hi, tailR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            }

            // Down-Sweep: L_b += tAU[b-1], then H_b += L_b.e7
            vadd(AU_Lo, AU_Lo, tAU_Lo - 8U, nBlk16U8, 1, 1, 0, 16, 16, 1);
            vadd(AU_Hi, AU_Hi, tAU_Hi - 8U, nBlk16U8, 1, 1, 0, 16, 16, 1);
            pipe_barrier(PIPE_V);
            vadd(AU_Lo + 64U, AU_Lo + 64U, AU_Lo + 56U, nBlk16U8, 1, 1, 0, 16, 16, 16);
            vadd(AU_Hi + 64U, AU_Hi + 64U, AU_Hi + 56U, nBlk16U8, 1, 1, 0, 16, 16, 16);
            pipe_barrier(PIPE_V);

            // Stage 3: Staggered 4xGatherb interleaving Lo+Hi straight into [M, 16] + single vsub
            uint32_t locLoAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(AU_Lo - 8U));
            uint32_t locHiAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(AU_Hi - 8U));
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(loc0FU), reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
                     locLoAddr, 16, 2, rpBat);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(loc0FU) + 8U, reinterpret_cast<__ubuf__ uint32_t*>(rp0I),
                     locHiAddr, 16, 2, rpBat);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(loc1FU), reinterpret_cast<__ubuf__ uint32_t*>(rp1I),
                     locLoAddr, 16, 2, rpBat);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(loc1FU) + 8U, reinterpret_cast<__ubuf__ uint32_t*>(rp1I),
                     locHiAddr, 16, 2, rpBat);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vsub(outFU, loc1FU, loc0FU, rowRep, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(out), outFU, 0, 1, outBlk, 0, 0);
        }
    }
};

}  // namespace spmm_small_fast
