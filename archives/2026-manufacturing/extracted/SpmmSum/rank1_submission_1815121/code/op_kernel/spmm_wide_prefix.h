#pragma once

#include "kernel_operator.h"
#include "spmm_sum_tiling.h"

namespace WidePrefix {

using namespace AscendC;

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t MaxU32(uint32_t a, uint32_t b) { return a > b ? a : b; }

template <HardEvent E>
__aicore__ inline void StaticFence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template <class T>
__aicore__ inline void ReadGM(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t n) {
    DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
}

template <typename T>
__aicore__ inline void GmToUb(__ubuf__ T* dst, __gm__ const T* src, uint16_t nBurst, uint16_t lenBlk,
                              uint16_t srcGap = 0, uint16_t dstGap = 0) {
    copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, nBurst, lenBlk, srcGap, dstGap);
}

template <typename T>
__aicore__ inline void UbToGm(__gm__ T* dst, __ubuf__ const T* src, uint16_t nBurst, uint16_t lenBlk,
                              uint16_t srcGap = 0, uint16_t dstGap = 0) {
    copy_ubuf_to_gm(dst, const_cast<__ubuf__ T*>(src), 0, nBurst, lenBlk, srcGap, dstGap);
}

__aicore__ inline void RawMaskAll() {
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

template <uint32_t W>
__aicore__ inline void RawAdd(__ubuf__ float* dst, __ubuf__ const float* s0, __ubuf__ const float* s1) {
    vadd(dst, const_cast<__ubuf__ float*>(s0), const_cast<__ubuf__ float*>(s1),
         static_cast<uint8_t>(W / 64), 1, 1, 1, 8, 8, 8);
}

template <uint32_t W>
__aicore__ inline void RawSub(__ubuf__ float* dst, __ubuf__ const float* s0, __ubuf__ const float* s1) {
    vsub(dst, const_cast<__ubuf__ float*>(s0), const_cast<__ubuf__ float*>(s1),
         static_cast<uint8_t>(W / 64), 1, 1, 1, 8, 8, 8);
}

template <uint32_t W>
__aicore__ inline void RawCopy(__ubuf__ float* dst, __ubuf__ const float* src) {
    vadds(dst, const_cast<__ubuf__ float*>(src), 0.0f,
          static_cast<uint8_t>(W / 64), 1, 1, 8, 8);
}

template <uint32_t W>
__aicore__ inline void RawZero(__ubuf__ float* dst, uint32_t rows = 1U) {
    vector_dup(dst, 0.0f, static_cast<uint8_t>(rows * (W / 64U)), 1, 1, 8, 0);
}

template <uint32_t W>
__aicore__ inline void RawAxpy(__ubuf__ float* dst, __ubuf__ const float* src, float scalar) {
    vaxpy(dst, const_cast<__ubuf__ float*>(src), scalar,
          static_cast<uint8_t>(W / 64U), 1, 1, 8, 8);
}

template <HardEvent E>
__aicore__ inline void SetFlagSlot4(uint32_t s) {
    if (s == 0U) { SetFlag<E>(EVENT_ID0); }
    else if (s == 1U) { SetFlag<E>(EVENT_ID1); }
    else if (s == 2U) { SetFlag<E>(EVENT_ID2); }
    else { SetFlag<E>(EVENT_ID3); }
}

template <HardEvent E>
__aicore__ inline void WaitFlagSlot4(uint32_t s) {
    if (s == 0U) { WaitFlag<E>(EVENT_ID0); }
    else if (s == 1U) { WaitFlag<E>(EVENT_ID1); }
    else if (s == 2U) { WaitFlag<E>(EVENT_ID2); }
    else { WaitFlag<E>(EVENT_ID3); }
}

template <HardEvent E>
__aicore__ inline void SetFlagSlot3(uint32_t s) {
    if (s == 0U) { SetFlag<E>(EVENT_ID0); }
    else if (s == 1U) { SetFlag<E>(EVENT_ID1); }
    else { SetFlag<E>(EVENT_ID4); }
}

template <HardEvent E>
__aicore__ inline void WaitFlagSlot3(uint32_t s) {
    if (s == 0U) { WaitFlag<E>(EVENT_ID0); }
    else if (s == 1U) { WaitFlag<E>(EVENT_ID1); }
    else { WaitFlag<E>(EVENT_ID4); }
}

template <uint32_t W, uint32_t S = W>
__aicore__ inline void RawMulRows(__ubuf__ float* p, __ubuf__ const float* bw, uint8_t n) {
    constexpr uint8_t rowBlk = static_cast<uint8_t>(S / 8);
    for (uint32_t j = 0; j < W; j += 64) {
        vmul(p + j, p + j, const_cast<__ubuf__ float*>(bw), n, 1, 1, 0, rowBlk, rowBlk, 1);
    }
}

template <uint32_t W>
__aicore__ inline void VAdd(const LocalTensor<float>& dst, const LocalTensor<float>& s0, const LocalTensor<float>& s1) {
    Add(dst, s0, s1, uint64_t{64}, static_cast<uint8_t>(W / 64), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
}

template <uint32_t W>
__aicore__ inline void VZero(const LocalTensor<float>& dst) {
    Duplicate(dst, 0.0f, uint64_t{64}, static_cast<uint8_t>(W / 64), 1, 8);
}

__aicore__ inline uint32_t FastDiv(uint32_t x, uint64_t magic40) {
    return static_cast<uint32_t>((static_cast<uint64_t>(x) * magic40) >> 40);
}

__aicore__ inline uint32_t OwnerOf(uint32_t pos, uint64_t magic40) {
    return pos == 0 ? 0 : FastDiv(pos - 1, magic40);
}

__aicore__ inline uint32_t GetTileCnt(uint32_t tIdx, uint64_t c0, uint64_t c1, uint64_t c2) {
    uint64_t word = (tIdx < 16U) ? ((tIdx < 8U) ? c0 : c1) : c2;
    return static_cast<uint32_t>((word >> ((tIdx & 7U) << 3)) & 0xFFU);
}

__aicore__ inline void IncTileCnt(uint32_t tIdx, uint64_t& c0, uint64_t& c1, uint64_t& c2) {
    uint32_t sh = (tIdx & 7U) << 3;
    if (tIdx < 8U) { c0 += (1ULL << sh); }
    else if (tIdx < 16U) { c1 += (1ULL << sh); }
    else { c2 += (1ULL << sh); }
}

__aicore__ inline void PackRow16(uint32_t k, uint32_t r,
                                 uint64_t& p0, uint64_t& p1, uint64_t& p2, uint64_t& p3) {
    uint64_t v = static_cast<uint64_t>(r & 0xFFFFU) << ((k & 3U) << 4);
    if (k < 4U) { p0 |= v; }
    else if (k < 8U) { p1 |= v; }
    else if (k < 12U) { p2 |= v; }
    else { p3 |= v; }
}

__aicore__ inline uint32_t UnpackRow16(uint32_t k, uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3) {
    uint64_t w = (k < 8U) ? ((k < 4U) ? p0 : p1) : ((k < 12U) ? p2 : p3);
    return static_cast<uint32_t>((w >> ((k & 3U) << 4)) & 0xFFFFU);
}

template <uint32_t W>
__aicore__ inline void ScanRowsRaw(__ubuf__ float* p, uint32_t n) {
    if (n <= 1) {
        return;
    }
    RawMaskAll();
    constexpr uint8_t rowBlk = static_cast<uint8_t>(W / 8);
    constexpr uint32_t stripe = (W == 512) ? 3 : 7;
    constexpr uint8_t stripeBlk = static_cast<uint8_t>(stripe * (W / 8));
    for (uint32_t k = 1; k < MinU32(stripe, n); ++k) {
        uint8_t rep = static_cast<uint8_t>((n - k + stripe - 1) / stripe);
        for (uint32_t j = 0; j < W; j += 64) {
            vadd(p + k * W + j, p + k * W + j, p + (k - 1) * W + j,
                 rep, 1, 1, 1, stripeBlk, stripeBlk, stripeBlk);
        }
        pipe_barrier(PIPE_V);
    }
    uint32_t fullStripes = n / stripe;
    for (uint32_t step = 1; step < fullStripes; step <<= 1) {
        for (uint32_t base = 0; base + step < fullStripes; base += (step << 1)) {
            uint32_t srcIdx = (base + step) * stripe - 1;
            uint32_t hi = MinU32(base + (step << 1), fullStripes);
            for (uint32_t dstS = base + step; dstS < hi; ++dstS) {
                uint32_t dstIdx = (dstS + 1) * stripe - 1;
                RawAdd<W>(p + dstIdx * W, p + dstIdx * W, p + srcIdx * W);
            }
        }
        pipe_barrier(PIPE_V);
    }
    bool anyCarry = false;
    for (uint32_t s = 1; s * stripe < n; ++s) {
        uint32_t srcIdx = s * stripe - 1;
        uint32_t start = s * stripe;
        uint32_t cnt = (s * stripe + stripe > n) ? (n - start) : (stripe - 1);
        if (cnt > 0) {
            if constexpr (W == 512) {
                for (uint32_t r = 0; r < cnt; ++r) {
                    RawAdd<W>(p + (start + r) * W, p + (start + r) * W, p + srcIdx * W);
                }
            } else {
                for (uint32_t j = 0; j < W; j += 64) {
                    vadd(p + start * W + j, p + start * W + j, p + srcIdx * W + j,
                         static_cast<uint8_t>(cnt), 1, 1, 1, rowBlk, rowBlk, 0);
                }
            }
            anyCarry = true;
        }
    }
    if (anyCarry) {
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t W>
__aicore__ inline void ScanInclusiveTree(__ubuf__ float* p, uint32_t n) {
    if (n <= 1U) { return; }
    RawMaskAll();
    #pragma unroll(1)
    for (uint32_t step = 1U; step < n; step <<= 1U) {
        #pragma unroll(1)
        for (uint32_t base = 0U; base + step < n; base += (step << 1U)) {
            uint32_t srcIdx = base + step - 1U;
            uint32_t hi = MinU32(base + (step << 1U), n);
            #pragma unroll(1)
            for (uint32_t dst = base + step; dst < hi; ++dst) {
                RawAdd<W>(p + dst * W, p + dst * W, p + srcIdx * W);
            }
        }
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t W>
__aicore__ inline void DirectFallbackF16(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                         const SpmmSumTilingData& d, __ubuf__ uint8_t* ub) {
    __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
    __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
    __gm__ const half* valGm = reinterpret_cast<__gm__ const half*>(value);
    __gm__ const half* matGm = reinterpret_cast<__gm__ const half*>(mat);
    __gm__ half* outGm = reinterpret_cast<__gm__ half*>(out);
    constexpr uint16_t kRowBlk = static_cast<uint16_t>(W * 2U / 32U);
    __ubuf__ float* accP = reinterpret_cast<__ubuf__ float*>(ub);
    __ubuf__ float* prodP = reinterpret_cast<__ubuf__ float*>(ub + W * 4U);
    __ubuf__ half* tmpP = reinterpret_cast<__ubuf__ half*>(ub + 2U * W * 4U);
    __ubuf__ int64_t* rpP = reinterpret_cast<__ubuf__ int64_t*>(ub + 3U * W * 4U);
    __ubuf__ int32_t* cP = reinterpret_cast<__ubuf__ int32_t*>(ub + 3U * W * 4U + 64U);
    __ubuf__ half* wP = reinterpret_cast<__ubuf__ half*>(ub + 3U * W * 4U + 128U);
    #pragma unroll(1)
    for (uint32_t r = GetBlockIdx(); r < d.rows; r += GetBlockNum()) {
        GmToUb(rpP, rpGm + (r & ~3U), 1, 2);
        RawMaskAll();
        RawZero<W>(accP, 1U);
        StaticFence<HardEvent::MTE2_S>();
        int64_t a = rpP[r & 3U];
        int64_t b = rpP[(r & 3U) + 1U];
        #pragma unroll(1)
        for (int64_t e = a; e < b; ++e) {
            uint32_t eu = static_cast<uint32_t>(e);
            GmToUb(cP, colGm + (eu & ~7U), 1, 1);
            GmToUb(wP, valGm + (eu & ~15U), 1, 1);
            StaticFence<HardEvent::MTE2_S>();
            uint32_t cIdx = static_cast<uint32_t>(cP[eu & 7U]);
            float w = static_cast<float>(wP[eu & 15U]);
            GmToUb(tmpP, matGm + static_cast<uint64_t>(cIdx) * W, 1, kRowBlk);
            StaticFence<HardEvent::MTE2_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(prodP, tmpP, static_cast<uint8_t>(W / 64U), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            RawMaskAll();
            RawAxpy<W>(accP, prodP, w);
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322f16r(tmpP, accP, static_cast<uint8_t>(W / 64U), 1, 1, 4, 8);
        StaticFence<HardEvent::V_MTE3>();
        UbToGm(outGm + static_cast<uint64_t>(r) * W, tmpP, 1, kRowBlk);
        StaticFence<HardEvent::MTE3_V>();
    }
}

template <uint32_t W, typename OwnPtrT>
__aicore__ inline void ComputeIntervalBatchRaw(__ubuf__ float* outP,
                                               __ubuf__ float* inP,
                                               __ubuf__ const float* totP,
                                               OwnPtrT ownP,
                                               uint32_t rOff, uint32_t n, uint64_t magic40) {
    RawMaskAll();
    vsub(outP, inP + W, inP, static_cast<uint8_t>(n * (W / 64)), 1, 1, 1, 8, 8, 8);
    uint32_t zeroMask = 0;
    uint32_t crossMask = 0;
    uint64_t cp0 = 0ULL, cp1 = 0ULL, cp2 = 0ULL;
    uint32_t a = static_cast<uint32_t>(ownP[rOff]);
    uint32_t gA = OwnerOf(a, magic40);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t b = static_cast<uint32_t>(ownP[rOff + i + 1U]);
        uint32_t gB = OwnerOf(b, magic40);
        if (a >= b) {
            zeroMask |= (1U << i);
        } else if (gA != gB) {
            crossMask |= (1U << i);
            uint64_t pair = static_cast<uint64_t>(gA | (gB << 8));
            uint32_t sh = (i & 3U) << 4;
            if (i < 4U) { cp0 |= (pair << sh); }
            else if (i < 8U) { cp1 |= (pair << sh); }
            else { cp2 |= (pair << sh); }
        }
        a = b;
        gA = gB;
    }
    pipe_barrier(PIPE_V);
    if (zeroMask != 0 || crossMask != 0) {
        uint32_t zm = zeroMask;
        while (zm != 0) {
            uint32_t i = static_cast<uint32_t>(__builtin_ctz(zm));
            zm &= zm - 1;
            RawCopy<W>(outP + i * W, totP);
        }
        uint32_t cm = crossMask;
        while (cm != 0) {
            uint32_t i = static_cast<uint32_t>(__builtin_ctz(cm));
            cm &= cm - 1;
            uint64_t word = (i < 4U) ? cp0 : ((i < 8U) ? cp1 : cp2);
            uint32_t pair = static_cast<uint32_t>((word >> ((i & 3U) << 4)) & 0xFFFFU);
            uint32_t g0 = pair & 0xFFU;
            uint32_t g1 = pair >> 8;
            RawSub<W>(inP + i * W, totP + g1 * W, totP + g0 * W);
        }
        pipe_barrier(PIPE_V);
        cm = crossMask;
        while (cm != 0) {
            uint32_t i = static_cast<uint32_t>(__builtin_ctz(cm));
            cm &= cm - 1;
            RawAdd<W>(outP + i * W, outP + i * W, inP + i * W);
        }
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t W, bool SkipUnused = false, typename OwnPtrT>
__aicore__ inline void ComputeIntervalBatchGlobalPref(__ubuf__ float* outP,
                                                      __ubuf__ float* inP,
                                                      __ubuf__ float* inNextP,
                                                      __ubuf__ const float* totP,
                                                      OwnPtrT ownP,
                                                      uint32_t rOff, uint32_t n, uint64_t magic40,
                                                      bool hasNext) {
    // Assumes inP[0] is ALREADY global (local + tot[g0]).
    // Wave 1: upgrade inP[1..n] to global prefix (1 barrier total!).
    uint32_t neMask = 0U;
    uint32_t a = static_cast<uint32_t>(ownP[rOff]);
    RawMaskAll();
    if constexpr (SkipUnused) {
        uint32_t b = static_cast<uint32_t>(ownP[rOff + 1U]);
        for (uint32_t i = 0U; i < n; ++i) {
            bool neCur = (b > a);
            if (neCur) { neMask |= (1U << i); }
            uint32_t bNext = (i + 1U < n) ? static_cast<uint32_t>(ownP[rOff + i + 2U]) : 0U;
            bool needEnd = neCur || ((i + 1U < n) ? (bNext > b) : hasNext);
            if (needEnd) {
                uint32_t gB = OwnerOf(b, magic40);
                if (gB > 0U) {
                    RawAdd<W>(inP + (i + 1U) * W, inP + (i + 1U) * W, totP + gB * W);
                }
            }
            a = b;
            b = bNext;
        }
    } else {
        for (uint32_t i = 0U; i < n; ++i) {
            uint32_t b = static_cast<uint32_t>(ownP[rOff + i + 1U]);
            if (b > a) { neMask |= (1U << i); }
            uint32_t gB = OwnerOf(b, magic40);
            if (gB > 0U) {
                RawAdd<W>(inP + (i + 1U) * W, inP + (i + 1U) * W, totP + gB * W);
            }
            a = b;
        }
    }
    pipe_barrier(PIPE_V);
    // Wave 2: all n output rows + carry inNextP[0] independent, ZERO extra barrier!
    for (uint32_t i = 0U; i < n; ++i) {
        if ((neMask & (1U << i)) != 0U) {
            RawSub<W>(outP + i * W, inP + (i + 1U) * W, inP + i * W);
        } else {
            RawZero<W>(outP + i * W, 1U);
        }
    }
    if (hasNext) {
        RawCopy<W>(inNextP, inP + n * W);
    }
}

template <uint32_t W, typename OwnPtrT>
__aicore__ inline void ComputeIntervalBatchF16(__ubuf__ half* outHP,
                                               __ubuf__ half* inHP,
                                               __ubuf__ half* inNextHP,
                                               __ubuf__ const float* totP,
                                               __ubuf__ float* diffFP,
                                               __ubuf__ half* diffHP,
                                               OwnPtrT ownP,
                                               uint32_t rOff, uint32_t n, uint64_t magic40,
                                               bool hasNext) {
    RawMaskAll();
    vsub(outHP, inHP + W, inHP, static_cast<uint8_t>(n * (W / 128U)), 1, 1, 1, 8, 8, 8);
    half hZero = static_cast<half>(0.0f);
    if (hasNext) {
        vadds(inNextHP, inHP + n * W, hZero, static_cast<uint8_t>(W / 128U), 1, 1, 8, 8);
    }
    uint32_t zeroMask = 0U;
    uint32_t crossMask = 0U;
    uint32_t nCross = 0U;
    uint32_t a = static_cast<uint32_t>(ownP[rOff]);
    uint32_t gA = OwnerOf(a, magic40);
    for (uint32_t i = 0U; i < n; ++i) {
        uint32_t b = static_cast<uint32_t>(ownP[rOff + i + 1U]);
        uint32_t gB = OwnerOf(b, magic40);
        if (a >= b) {
            zeroMask |= (1U << i);
        } else if (gA != gB) {
            crossMask |= (1U << i);
            RawSub<W>(diffFP + nCross * W, totP + gB * W, totP + gA * W);
            ++nCross;
        }
        a = b;
        gA = gB;
    }
    pipe_barrier(PIPE_V);
    if (zeroMask != 0U || nCross != 0U) {
        if (nCross != 0U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f322f16r(diffHP, diffFP, static_cast<uint8_t>(nCross * (W / 64U)), 1, 1, 4, 8);
        }
        if (zeroMask != 0U) {
            RawMaskAll();
            uint32_t zm = zeroMask;
            while (zm != 0U) {
                uint32_t i = static_cast<uint32_t>(__builtin_ctz(zm));
                zm &= zm - 1U;
                vector_dup(outHP + i * W, hZero, static_cast<uint8_t>(W / 128U), 1, 1, 8, 0);
            }
        }
        if (nCross != 0U) {
            pipe_barrier(PIPE_V);
            RawMaskAll();
            uint32_t cm = crossMask;
            uint32_t k = 0U;
            while (cm != 0U) {
                uint32_t i = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= cm - 1U;
                vadd(outHP + i * W, outHP + i * W, diffHP + k * W, static_cast<uint8_t>(W / 128U), 1, 1, 1, 8, 8, 8);
                ++k;
            }
        }
    }
}

template <uint32_t W, uint32_t S = W>
__aicore__ inline void FenwickUpSweep(__ubuf__ float* p, uint32_t n) {
    constexpr uint8_t stride2Blk = static_cast<uint8_t>(2 * (S / 8));
    uint32_t pairs = n >> 1;
    if (pairs > 0) {
        for (uint32_t j = 0; j < W; j += 64) {
            vadd(p + S + j, p + S + j, p + j,
                 static_cast<uint8_t>(pairs), 1, 1, 1, stride2Blk, stride2Blk, stride2Blk);
        }
        pipe_barrier(PIPE_V);
    }
    if (n >= 4) {
        for (uint32_t pos = 3; pos < n; pos += 4) {
            RawAdd<W>(p + pos * S, p + pos * S, p + (pos - 2) * S);
        }
        pipe_barrier(PIPE_V);
    }
    if (n >= 8) {
        for (uint32_t pos = 7; pos < n; pos += 8) {
            RawAdd<W>(p + pos * S, p + pos * S, p + (pos - 4) * S);
        }
        pipe_barrier(PIPE_V);
    }
    if (n >= 16) {
        RawAdd<W>(p + 15 * S, p + 15 * S, p + 7 * S);
        if (n >= 32) {
            RawAdd<W>(p + 31 * S, p + 31 * S, p + 23 * S);
        }
        pipe_barrier(PIPE_V);
    }
    if (n >= 32) {
        RawAdd<W>(p + 31 * S, p + 31 * S, p + 15 * S);
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t W, uint32_t S = W, bool NeedTrailBarrier = true>
__aicore__ inline void FenwickBatch4(__ubuf__ float* dstP, __ubuf__ const float* p, __ubuf__ const float* prevP,
                                     bool hasPrev, uint32_t cnt,
                                     uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
    RawMaskAll();
    if (hasPrev) {
        if (cnt > 0) { RawAdd<W>(dstP + 0 * W, prevP, p + (i0 - 1) * S); i0 &= i0 - 1; }
        if (cnt > 1) { RawAdd<W>(dstP + 1 * W, prevP, p + (i1 - 1) * S); i1 &= i1 - 1; }
        if (cnt > 2) { RawAdd<W>(dstP + 2 * W, prevP, p + (i2 - 1) * S); i2 &= i2 - 1; }
        if (cnt > 3) { RawAdd<W>(dstP + 3 * W, prevP, p + (i3 - 1) * S); i3 &= i3 - 1; }
    } else {
        if (cnt > 0) { RawCopy<W>(dstP + 0 * W, p + (i0 - 1) * S); i0 &= i0 - 1; }
        if (cnt > 1) { RawCopy<W>(dstP + 1 * W, p + (i1 - 1) * S); i1 &= i1 - 1; }
        if (cnt > 2) { RawCopy<W>(dstP + 2 * W, p + (i2 - 1) * S); i2 &= i2 - 1; }
        if (cnt > 3) { RawCopy<W>(dstP + 3 * W, p + (i3 - 1) * S); i3 &= i3 - 1; }
    }
    uint32_t rem = i0 | i1 | i2 | i3;
    if (rem != 0U || NeedTrailBarrier) {
        pipe_barrier(PIPE_V);
    }
    while (rem != 0U) {
        if (i0 != 0) { RawAdd<W>(dstP + 0 * W, dstP + 0 * W, p + (i0 - 1) * S); i0 &= i0 - 1; }
        if (i1 != 0) { RawAdd<W>(dstP + 1 * W, dstP + 1 * W, p + (i1 - 1) * S); i1 &= i1 - 1; }
        if (i2 != 0) { RawAdd<W>(dstP + 2 * W, dstP + 2 * W, p + (i2 - 1) * S); i2 &= i2 - 1; }
        if (i3 != 0) { RawAdd<W>(dstP + 3 * W, dstP + 3 * W, p + (i3 - 1) * S); i3 &= i3 - 1; }
        rem = i0 | i1 | i2 | i3;
        if (rem != 0U || NeedTrailBarrier) {
            pipe_barrier(PIPE_V);
        }
    }
}

template <uint32_t W, uint32_t S = W, bool NeedTrailBarrier = true>
__aicore__ inline void FenwickBatch5(__ubuf__ float* dstP, __ubuf__ const float* p, __ubuf__ const float* prevP,
                                     bool hasPrev, uint32_t cnt,
                                     uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, uint32_t i4) {
    RawMaskAll();
    if (hasPrev) {
        if (cnt > 0) { RawAdd<W>(dstP + 0 * W, prevP, p + (i0 - 1) * S); i0 &= i0 - 1; }
        if (cnt > 1) { RawAdd<W>(dstP + 1 * W, prevP, p + (i1 - 1) * S); i1 &= i1 - 1; }
        if (cnt > 2) { RawAdd<W>(dstP + 2 * W, prevP, p + (i2 - 1) * S); i2 &= i2 - 1; }
        if (cnt > 3) { RawAdd<W>(dstP + 3 * W, prevP, p + (i3 - 1) * S); i3 &= i3 - 1; }
        if (cnt > 4) { RawAdd<W>(dstP + 4 * W, prevP, p + (i4 - 1) * S); i4 &= i4 - 1; }
    } else {
        if (cnt > 0) { RawCopy<W>(dstP + 0 * W, p + (i0 - 1) * S); i0 &= i0 - 1; }
        if (cnt > 1) { RawCopy<W>(dstP + 1 * W, p + (i1 - 1) * S); i1 &= i1 - 1; }
        if (cnt > 2) { RawCopy<W>(dstP + 2 * W, p + (i2 - 1) * S); i2 &= i2 - 1; }
        if (cnt > 3) { RawCopy<W>(dstP + 3 * W, p + (i3 - 1) * S); i3 &= i3 - 1; }
        if (cnt > 4) { RawCopy<W>(dstP + 4 * W, p + (i4 - 1) * S); i4 &= i4 - 1; }
    }
    uint32_t rem = i0 | i1 | i2 | i3 | i4;
    if (rem != 0U || NeedTrailBarrier) {
        pipe_barrier(PIPE_V);
    }
    while (rem != 0U) {
        if (i0 != 0) { RawAdd<W>(dstP + 0 * W, dstP + 0 * W, p + (i0 - 1) * S); i0 &= i0 - 1; }
        if (i1 != 0) { RawAdd<W>(dstP + 1 * W, dstP + 1 * W, p + (i1 - 1) * S); i1 &= i1 - 1; }
        if (i2 != 0) { RawAdd<W>(dstP + 2 * W, dstP + 2 * W, p + (i2 - 1) * S); i2 &= i2 - 1; }
        if (i3 != 0) { RawAdd<W>(dstP + 3 * W, dstP + 3 * W, p + (i3 - 1) * S); i3 &= i3 - 1; }
        if (i4 != 0) { RawAdd<W>(dstP + 4 * W, dstP + 4 * W, p + (i4 - 1) * S); i4 &= i4 - 1; }
        rem = i0 | i1 | i2 | i3 | i4;
        if (rem != 0U || NeedTrailBarrier) {
            pipe_barrier(PIPE_V);
        }
    }
}

template <typename T, uint32_t W, uint32_t S = W, uint32_t GmStride = W>
__aicore__ inline void GatherMatRows(__ubuf__ T* dstP, __gm__ const T* matGm,
                                     __ubuf__ const int32_t* idxUbP,
                                     uint32_t offset, uint32_t n) {
    constexpr uint16_t kRowBlk = static_cast<uint16_t>(W * sizeof(T) / 32);
    uint32_t i = 0;
    if (((offset & 1U) != 0U) && i < n) {
        uint32_t c = static_cast<uint32_t>(idxUbP[offset]);
        GmToUb(dstP, matGm + static_cast<uint64_t>(c) * GmStride, 1, kRowBlk);
        i = 1U;
    }
    if (i + 4U <= n) {
        __ubuf__ const uint64_t* idx64 = reinterpret_cast<__ubuf__ const uint64_t*>(idxUbP + offset + i);
        uint32_t pIdx = 0U;
        #pragma unroll(1)
        for (; i + 4U <= n; i += 4U, pIdx += 2U) {
            uint64_t p0 = idx64[pIdx];
            uint64_t p1 = idx64[pIdx + 1U];
            uint32_t c0 = static_cast<uint32_t>(p0);
            uint32_t c1 = static_cast<uint32_t>(p0 >> 32);
            uint32_t c2 = static_cast<uint32_t>(p1);
            uint32_t c3 = static_cast<uint32_t>(p1 >> 32);
            GmToUb(dstP + i * S, matGm + static_cast<uint64_t>(c0) * GmStride, 1, kRowBlk);
            GmToUb(dstP + (i + 1U) * S, matGm + static_cast<uint64_t>(c1) * GmStride, 1, kRowBlk);
            GmToUb(dstP + (i + 2U) * S, matGm + static_cast<uint64_t>(c2) * GmStride, 1, kRowBlk);
            GmToUb(dstP + (i + 3U) * S, matGm + static_cast<uint64_t>(c3) * GmStride, 1, kRowBlk);
        }
    }
    #pragma unroll(1)
    for (; i < n; ++i) {
        uint32_t c = static_cast<uint32_t>(idxUbP[offset + i]);
        GmToUb(dstP + i * S, matGm + static_cast<uint64_t>(c) * GmStride, 1, kRowBlk);
    }
}

template <typename T, uint32_t W, uint32_t S = W, uint32_t GmStride = W>
__aicore__ inline void GatherMatRowsGm(__ubuf__ T* dstP, __gm__ const T* matGm,
                                       __gm__ const int32_t* colGmBase,
                                       uint32_t offset, uint32_t n) {
    constexpr uint16_t kRowBlk = static_cast<uint16_t>(W * sizeof(T) / 32);
    __gm__ const int32_t* cPtr = colGmBase + offset;
    uint32_t i = 0;
    for (; i + 4U <= n; i += 4U) {
        uint32_t c0 = static_cast<uint32_t>(cPtr[i]);
        uint32_t c1 = static_cast<uint32_t>(cPtr[i + 1U]);
        uint32_t c2 = static_cast<uint32_t>(cPtr[i + 2U]);
        uint32_t c3 = static_cast<uint32_t>(cPtr[i + 3U]);
        GmToUb(dstP + i * S, matGm + static_cast<uint64_t>(c0) * GmStride, 1, kRowBlk);
        GmToUb(dstP + (i + 1U) * S, matGm + static_cast<uint64_t>(c1) * GmStride, 1, kRowBlk);
        GmToUb(dstP + (i + 2U) * S, matGm + static_cast<uint64_t>(c2) * GmStride, 1, kRowBlk);
        GmToUb(dstP + (i + 3U) * S, matGm + static_cast<uint64_t>(c3) * GmStride, 1, kRowBlk);
    }
    for (; i < n; ++i) {
        uint32_t c = static_cast<uint32_t>(cPtr[i]);
        GmToUb(dstP + i * S, matGm + static_cast<uint64_t>(c) * GmStride, 1, kRowBlk);
    }
}

template <typename T, uint32_t W>
__aicore__ inline void DirectFallback(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                      const SpmmSumTilingData& d, const LocalTensor<uint8_t>& arenaU8) {
    __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
    __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
    __gm__ const T* valGm = reinterpret_cast<__gm__ const T*>(value);
    __gm__ const T* matGm = reinterpret_cast<__gm__ const T*>(mat);
    __gm__ T* outGm = reinterpret_cast<__gm__ T*>(out);
    constexpr uint16_t kRowBlk = static_cast<uint16_t>(W * sizeof(T) / 32);
    constexpr uint32_t kWM = (sizeof(T) == 2) ? 15U : 7U;

    auto acc = arenaU8[0].ReinterpretCast<float>();
    auto prod = arenaU8[W * 4].ReinterpretCast<float>();
    auto tmpT = arenaU8[2 * W * 4].ReinterpretCast<T>();
    auto rpPair = arenaU8[3 * W * 4].ReinterpretCast<int64_t>();
    auto cBuf = arenaU8[3 * W * 4 + 64].ReinterpretCast<int32_t>();
    auto wBuf = arenaU8[3 * W * 4 + 128].ReinterpretCast<T>();
    __ubuf__ float* accP = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr());
    __ubuf__ float* prodP = reinterpret_cast<__ubuf__ float*>(prod.GetPhyAddr());
    __ubuf__ T* tmpP = reinterpret_cast<__ubuf__ T*>(tmpT.GetPhyAddr());
    __ubuf__ int64_t* rpP = reinterpret_cast<__ubuf__ int64_t*>(rpPair.GetPhyAddr());
    __ubuf__ int32_t* cP = reinterpret_cast<__ubuf__ int32_t*>(cBuf.GetPhyAddr());
    __ubuf__ T* wP = reinterpret_cast<__ubuf__ T*>(wBuf.GetPhyAddr());

    for (uint32_t r = GetBlockIdx(); r < d.rows; r += GetBlockNum()) {
        GmToUb(rpP, rpGm + (r & ~3U), 1, 2);
        RawMaskAll();
        RawZero<W>(accP, 1U);
        StaticFence<HardEvent::MTE2_S>();
        int64_t a = rpP[r & 3U];
        int64_t b = rpP[(r & 3U) + 1U];
        for (int64_t e = a; e < b; ++e) {
            uint32_t eu = static_cast<uint32_t>(e);
            GmToUb(cP, colGm + (eu & ~7U), 1, 1);
            GmToUb(wP, valGm + (eu & ~kWM), 1, 1);
            StaticFence<HardEvent::MTE2_S>();
            uint32_t cIdx = static_cast<uint32_t>(cP[eu & 7U]);
            float w = static_cast<float>(wP[eu & kWM]);
            GmToUb(tmpP, matGm + static_cast<uint64_t>(cIdx) * W, 1, kRowBlk);
            StaticFence<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(prodP, reinterpret_cast<__ubuf__ half*>(tmpP), static_cast<uint8_t>(W / 64U), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                RawMaskAll();
                RawAxpy<W>(accP, prodP, w);
            } else {
                RawMaskAll();
                RawAxpy<W>(accP, reinterpret_cast<__ubuf__ const float*>(tmpP), w);
            }
            pipe_barrier(PIPE_V);
        }
        if constexpr (sizeof(T) == 2) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f322f16r(reinterpret_cast<__ubuf__ half*>(tmpP), accP, static_cast<uint8_t>(W / 64U), 1, 1, 4, 8);
            StaticFence<HardEvent::V_MTE3>();
            UbToGm(outGm + static_cast<uint64_t>(r) * W, tmpP, 1, kRowBlk);
        } else {
            StaticFence<HardEvent::V_MTE3>();
            UbToGm(outGm + static_cast<uint64_t>(r) * W, reinterpret_cast<__ubuf__ const T*>(accP), 1, kRowBlk);
        }
        StaticFence<HardEvent::MTE3_V>();
    }
}

template <typename T, uint32_t W>
class WidePrefixSpmm {
public:
    static constexpr bool kIsHalf = (sizeof(T) == 2);
    static constexpr uint16_t kRowBlkT = static_cast<uint16_t>(W * sizeof(T) / 32);
    static constexpr uint16_t kRowBlkF32 = static_cast<uint16_t>(W * 4 / 32);

#ifndef WIDE_TILE
#define WIDE_TILE 32
#endif
#ifndef ROW_PAD
#define ROW_PAD 64
#endif
#ifndef SINGLE_RP
#define SINGLE_RP 0
#endif
#ifndef SPLIT_GATHER
#define SPLIT_GATHER 4
#endif
#ifndef USE_STACK_ATOMIC
#define USE_STACK_ATOMIC 1
#endif
#ifndef USE_STACK_STREAM
#define USE_STACK_STREAM 0
#endif
#ifndef STACK_CTRL
#define STACK_CTRL 0
#endif
#ifndef EARLY_T0
#define EARLY_T0 0
#endif
#ifndef ROT_EMIT
#define ROT_EMIT 1
#endif
#ifndef C4_PRE_GATHER
#define C4_PRE_GATHER 0
#endif
#ifndef C4_SPLIT
#define C4_SPLIT 0
#endif
#ifndef C4_SINGLE_RP
#define C4_SINGLE_RP 0
#endif
#ifndef C4_GM_COL
#define C4_GM_COL 0
#endif
#ifndef C4_SYNC_POS
#define C4_SYNC_POS 0
#endif
#ifndef C4_NO_STACK
#define C4_NO_STACK 1
#endif
#ifndef C4_INTERLEAVE
#define C4_INTERLEAVE 1
#endif
#ifndef C4_BARE_CCE
#define C4_BARE_CCE 1
#endif
#ifndef C4_DUAL_DIR
#define C4_DUAL_DIR 1
#endif
#ifndef C4_SPLIT_SYNC
#define C4_SPLIT_SYNC 1
#endif
#ifndef C4_PRE_RP
#define C4_PRE_RP 1
#endif
#ifndef C4_SYNC_TWICE
#define C4_SYNC_TWICE 0
#endif
#ifndef C6_FAST
#define C6_FAST 1
#endif
#ifndef C6_VRED
#define C6_VRED 0
#endif
#ifndef C6_STRIPE3
#define C6_STRIPE3 0
#endif
#ifndef C6_S3_PREVFUSE
#define C6_S3_PREVFUSE 1
#endif
#ifndef C6_P2_SKIP
#define C6_P2_SKIP 0
#endif
#ifndef C6_WARM_COL
#define C6_WARM_COL 0
#endif
#ifndef C6_SPLIT_SYNC
#define C6_SPLIT_SYNC 0
#endif
#ifndef C6_WARM_CHUNK
#define C6_WARM_CHUNK 36
#endif
#ifndef C6_P2_GPREF
#define C6_P2_GPREF 0
#endif
#ifndef C6_DISP40
#define C6_DISP40 0
#endif
#ifndef C6_WARM_MAT
#define C6_WARM_MAT 0
#endif
#ifndef FEN_BATCH5
#define FEN_BATCH5 1
#endif
#ifndef C6_SG4_LATE
#define C6_SG4_LATE 1
#endif
#ifndef C6_MODE
#define C6_MODE 0
#endif
#ifndef C6_PAD
#define C6_PAD 0
#endif
#ifndef C6_GM_COL
#define C6_GM_COL 0
#endif
#ifndef USE_GM_VAL
#define USE_GM_VAL 0
#endif
#ifndef USE_GM_RP2
#define USE_GM_RP2 0
#endif
#ifndef C6_P2_KB
#define C6_P2_KB 11
#endif
#ifndef U2_BARE_CCE
#define U2_BARE_CCE 1
#endif
#ifndef U2_F16_MUL
#define U2_F16_MUL 1
#endif
#ifndef U2_SPLIT_SYNC
#define U2_SPLIT_SYNC 1
#endif
#ifndef U2_SPLIT_K
#define U2_SPLIT_K 0
#endif
#ifndef U2_UB_COL
#define U2_UB_COL 1
#endif
#ifndef U2_UB_LIST
#define U2_UB_LIST 1
#endif
#ifndef U2_STREAM
#define U2_STREAM 0
#endif
#ifndef U2_DISP40
#define U2_DISP40 1
#endif
#ifndef U2_TARGET_G
#define U2_TARGET_G 16
#endif
#ifndef U2_PRE_RP
#define U2_PRE_RP 1
#endif
#ifndef U2_DED_ZERO
#define U2_DED_ZERO 1
#endif
#ifndef U4_FAST
#define U4_FAST 1
#endif
#ifndef U4_SPLIT_SYNC
#define U4_SPLIT_SYNC 1
#endif
#ifndef U4_WARM_MAT
#define U4_WARM_MAT 0
#endif
#ifndef U4_WARM_BG
#define U4_WARM_BG 0
#endif
#ifndef U4_PIPE
#define U4_PIPE 0
#endif
#ifndef U4_PAD
#define U4_PAD 64
#endif
#ifndef U4_STACK_CTRL
#define U4_STACK_CTRL 0
#endif
#ifndef U4_GM_COL
#define U4_GM_COL 0
#endif
#ifndef U4_DISP40
#define U4_DISP40 0
#endif
#ifndef C6_EP_ATOMIC
#define C6_EP_ATOMIC 0
#endif
#ifndef U4_EP_ATOMIC
#define U4_EP_ATOMIC 0
#endif
#ifndef C4_STREAM20
#define C4_STREAM20 0
#endif
#ifndef U2_STREAM20
#define U2_STREAM20 0
#endif
#ifndef C6_V2
#define C6_V2 0
#endif
#ifndef U4_V2
#define U4_V2 0
#endif

    template <typename U, uint32_t WW, uint32_t SS = WW>
    __aicore__ inline void GatherMat(__ubuf__ U* dstP, __gm__ const U* matGm,
                                     __ubuf__ const int32_t* idxP,
                                     __gm__ const int32_t* colGmBase,
                                     uint32_t offset, uint32_t n) {
        if constexpr (C6_GM_COL != 0 || C6_WARM_COL != 0) {
            GatherMatRowsGm<U, WW, SS>(dstP, matGm, colGmBase, offset, n);
        } else {
            GatherMatRows<U, WW, SS>(dstP, matGm, idxP, offset, n);
        }
    }

    template <uint32_t WW, uint32_t SS>
    __aicore__ inline void IssueGatherChunk(__ubuf__ float* pNextP, __gm__ const float* matGm,
                                            __ubuf__ const int32_t* idxP, __gm__ const int32_t* colGmBase,
                                            uint32_t nextAt, uint32_t nextN, bool even,
                                            uint32_t gOff, uint32_t gLen) {
        if (nextN > gOff) {
            uint32_t gc = MinU32(gLen, nextN - gOff);
            GatherMat<float, WW, SS>(pNextP + gOff * SS, matGm, idxP, colGmBase, nextAt + gOff, gc);
            if (gOff + gc >= nextN) {
                if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            }
        }
    }

    // =========================================================================
    // Regime A (PATH 33, FP32): Ultra-Lean Bare CCE 1-SyncAll RunAtomic (40-core full sync, optional Split-K / G40!)
    // =========================================================================
    template <uint32_t WSub>
    __aicore__ inline void RunAtomicBareF32Impl(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                                const SpmmSumTilingData& d, uint32_t shardId, uint32_t shard,
                                                uint32_t kOff, bool active) {
        SetAtomicNone();
        const uint32_t B = GetBlockNum();
        const uint32_t g = GetBlockIdx();
        const uint32_t first = active ? (shardId * shard) : d.edges;
        const uint32_t count = (active && first < d.edges) ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t lastEdge = first + count;

        uint32_t r0 = 0U, myRows = 0U;
        const uint32_t activeN = d.rowGroups;
        const uint32_t idleN = (activeN > 0U && B > activeN) ? (B - activeN) : 0U;
        if (idleN > 0U) {
            if (g >= activeN) {
                uint32_t ig = g - activeN;
                uint32_t baseR = d.rows / idleN;
                uint32_t remR = d.rows % idleN;
                r0 = ig * baseR + MinU32(ig, remR);
                myRows = baseR + (ig < remR ? 1U : 0U);
            }
        } else {
            uint32_t baseR = d.rows / B;
            uint32_t remR = d.rows % B;
            r0 = g * baseR + MinU32(g, remR);
            myRows = baseR + (g < remR ? 1U : 0U);
        }
        constexpr uint16_t kSubBlkF32 = static_cast<uint16_t>(WSub * 4U / 32U);

        pipe_.InitBuffer(arenaBuf_, 186 * 1024);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaBuf_.Get<uint8_t>().GetPhyAddr());
        constexpr uint32_t kZeroCap = 8U;
        constexpr uint32_t kSubBatch = 16U;
        __ubuf__ float* tmpFP = reinterpret_cast<__ubuf__ float*>(ub + 163840U);    // 16*1KB Bank0
        __ubuf__ float* zeroFP = reinterpret_cast<__ubuf__ float*>(ub + 180224U);   // 8*1KB disjoint from tmpFP!
        __gm__ float* outGm = reinterpret_cast<__gm__ float*>(out);

        if (count == 0U) {
            if (myRows > 0U) {
                RawMaskAll();
                uint32_t zChunk = MinU32(myRows, 16U);
                RawZero<W>(tmpFP, zChunk);
                StaticFence<HardEvent::V_MTE3>();
                for (uint32_t zr = 0U; zr < myRows; zr += zChunk) {
                    uint32_t zn = MinU32(zChunk, myRows - zr);
                    UbToGm(outGm + static_cast<uint64_t>(r0 + zr) * W, tmpFP, 1, static_cast<uint16_t>(zn * kRowBlkF32));
                }
                PipeBarrier<PIPE_MTE3>();
            }
            if constexpr (C4_SPLIT_SYNC != 0) {
                PipeBarrier<PIPE_MTE3>();
                ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
                wait_flag_dev(14);
            } else {
                SyncAll<true>();
                if constexpr (C4_SYNC_TWICE != 0) { SyncAll<true>(); }
            }
            return;
        }

        __ubuf__ uint8_t* maskNEP = ub + 0U;
        __ubuf__ uint8_t* maskALeP = ub + 64U;
        __ubuf__ uint8_t* maskBGeP = ub + 128U;
        __ubuf__ uint8_t* maskALtP = ub + 192U;
        __ubuf__ uint8_t* maskBGtP = ub + 256U;
        __ubuf__ uint8_t* maskFullP = ub + 320U;
        __ubuf__ uint8_t* maskPartP = ub + 384U;
        __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(ub + 512U);   // 512B (up to 16 blocks)
        constexpr uint32_t kBwOff = (WSub < 256U) ? 2304U : 1792U;
        constexpr uint32_t kPrefOff = (WSub < 256U) ? 10752U : 8192U;
        constexpr uint32_t kPtr0Off = (WSub < 256U) ? 142336U : 140288U;
        constexpr uint32_t kIds0Off = (WSub < 256U) ? 147456U : 145408U;
        __ubuf__ float* weightsP = reinterpret_cast<__ubuf__ float*>(ub + 1024U);    // up to 192 floats
        __ubuf__ float* bwP = reinterpret_cast<__ubuf__ float*>(ub + kBwOff);        // mod512=256 Bank1
        __ubuf__ float* prefP = reinterpret_cast<__ubuf__ float*>(ub + kPrefOff);    // Bank0
        __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(ub + kPtr0Off);// 4608B (up to 576 int64)
        __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(ub + kPtr0Off);   // reuses ptr0 (2304B)
        __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(ub + kPtr0Off + 2304U); // reuses ptr0+2304 (2304B)
        __ubuf__ int32_t* ids0P = reinterpret_cast<__ubuf__ int32_t*>(ub + kIds0Off);// 2560B (up to 640 int32)
        __ubuf__ int32_t* colUbP = reinterpret_cast<__ubuf__ int32_t*>(ub + 150528U);// 768B (up to 192 int32)

        __ubuf__ const uint64_t* full64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskFullP);
        __ubuf__ const uint64_t* part64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskPartP);

#if C4_NO_STACK
        __ubuf__ uint32_t* prefListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + kPtr0Off);         // reuses dead ptr0P (2048B)
        __ubuf__ uint32_t* subListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + kPtr0Off + 2048U);  // reuses dead ptr0P (2048B)
#else
        uint32_t prefListP[512];
        uint32_t subListP[512];
#endif
        uint64_t fullReg[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const int32_t* colGmBase = colGm + first;
        __gm__ const float* valGm = reinterpret_cast<__gm__ const float*>(value);
        __gm__ const float* matGm = reinterpret_cast<__gm__ const float*>(mat) + kOff;
        __gm__ float* outSubGm = outGm + kOff;

        const uint32_t mid = count >> 1;
        const uint32_t remCnt = count - mid;
        const uint32_t cAl = first & ~7U;
        const uint32_t cSk = first & 7U;
        const uint32_t cBlks = (count + cSk + 7U) >> 3;
        const uint32_t wAl = first & ~7U;
        const uint32_t wSk = first & 7U;
        const uint32_t wBlks = (count + wSk + 7U) >> 3;

        if constexpr (C4_GM_COL == 0) {
            GmToUb(colUbP, colGm + cAl, 1, static_cast<uint16_t>(cBlks));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        GmToUb(weightsP, valGm + wAl, 1, static_cast<uint16_t>(wBlks));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
        const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
        const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
        const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);

        if (myRows > 0U) {
            RawMaskAll();
            uint32_t zChunk = MinU32(myRows, kZeroCap);
            RawZero<W>(zeroFP, zChunk);
            StaticFence<HardEvent::V_MTE3>();
            for (uint32_t zr = 0U; zr < myRows; zr += zChunk) {
                uint32_t zn = MinU32(zChunk, myRows - zr);
                UbToGm(outGm + static_cast<uint64_t>(r0 + zr) * W, zeroFP, 1, static_cast<uint16_t>(zn * kRowBlkF32));
            }
        }
        if constexpr (C4_SPLIT_SYNC != 0) {
            PipeBarrier<PIPE_MTE3>();
            ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        }

        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);
        RawMaskAll();
        RawZero<WSub>(prefP, 1U);

        if constexpr (C4_GM_COL == 0) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        if (mid > 0U) {
            GatherMatRows<float, WSub, WSub, W>(prefP + WSub, matGm, colUbP, cSk, mid);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwP), reinterpret_cast<__ubuf__ uint32_t*>(weightsP),
              1, 8, static_cast<uint8_t>(wBlks));

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint32_t numWords64 = (d.rows + 63U) >> 6;
        uint32_t nPref = 0U, nSub = 0U;
        bool hasFull = false;
        {
            float fFirst = static_cast<float>(static_cast<int32_t>(first));
            float fLast = static_cast<float>(static_cast<int32_t>(lastEdge));
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0P), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s322f32r(vals0P, ids0P, vRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
            vcmpvs_le(maskALeP, vals0P, fFirst, cmpRep, 1, 1, 8, 8);
            vcmpvs_ge(maskBGeP, vals1P, fLast, cmpRep, 1, 1, 8, 8);
            vcmpvs_lt(maskALtP, vals0P, fLast, cmpRep, 1, 1, 8, 8);
            vcmpvs_gt(maskBGtP, vals1P, fFirst, cmpRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskFullP), reinterpret_cast<__ubuf__ int16_t*>(maskALeP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskBGeP), 1, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskPartP), reinterpret_cast<__ubuf__ int16_t*>(maskALtP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskBGtP), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskPartP), reinterpret_cast<__ubuf__ int16_t*>(maskPartP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskNEP), 1, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
        }

        if (remCnt > 0U) {
            GatherMatRows<float, WSub, WSub, W>(prefP + (mid + 1U) * WSub, matGm, colUbP, cSk + mid, remCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }

        if (mid > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            RawMaskAll();
            RawMulRows<WSub>(prefP + WSub, bwP + wSk * 8U, static_cast<uint8_t>(mid));
            pipe_barrier(PIPE_V);
            ScanRowsRaw<WSub>(prefP + WSub, mid);
        }

        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t w = 0U; w < numWords64; ++w) {
            uint32_t rem = d.rows - (w << 6);
            uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
            uint64_t fullW = full64P[w] & validMask;
            fullReg[w] = fullW;
            if (fullW != 0ULL) { hasFull = true; }
            uint64_t partW = (part64P[w] & validMask) & (~fullW);
            while (partW != 0ULL) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(partW));
                partW &= partW - 1ULL;
                uint32_t r = (w << 6) + b;
                uint32_t aVal = static_cast<uint32_t>(ids0P[r]);
                uint32_t bVal = static_cast<uint32_t>(ids0P[r + 1U]);
                if (aVal > first && bVal < lastEdge) {
                    subListP[nSub++] = (r << 16) | ((aVal - first) << 8) | (bVal - first);
                } else if (aVal > first) {
                    subListP[nSub++] = 0x80000000U | (r << 16) | (aVal - first);
                } else {
                    prefListP[nPref++] = (r << 16) | (bVal - first);
                }
            }
        }

        if (remCnt > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            RawMaskAll();
            RawMulRows<WSub>(prefP + (mid + 1U) * WSub, bwP + (mid + wSk) * 8U, static_cast<uint8_t>(remCnt));
            pipe_barrier(PIPE_V);
            if (mid > 0U) {
                RawAdd<WSub>(prefP + (mid + 1U) * WSub, prefP + (mid + 1U) * WSub, prefP + mid * WSub);
                pipe_barrier(PIPE_V);
            }
            ScanRowsRaw<WSub>(prefP + (mid + 1U) * WSub, remCnt);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);

        __ubuf__ const float* totP = prefP + count * WSub;
        const uint32_t nFirst = MinU32(kSubBatch, nSub);
        uint64_t rF0 = 0ULL, rF1 = 0ULL, rF2 = 0ULL, rF3 = 0ULL;
        if (nFirst > 0U) {
            RawMaskAll();
            for (uint32_t k = 0U; k < nFirst; ++k) {
                uint32_t item = subListP[k];
                PackRow16(k, (item >> 16) & 0x7FFFU, rF0, rF1, rF2, rF3);
                if ((item & 0x80000000U) != 0U) {
                    RawSub<WSub>(tmpFP + k * WSub, totP, prefP + (item & 0xFFFFU) * WSub);
                } else {
                    RawSub<WSub>(tmpFP + k * WSub, prefP + (item & 0xFFU) * WSub, prefP + ((item >> 8) & 0xFFU) * WSub);
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        }

        if constexpr (C4_SPLIT_SYNC != 0) {
            wait_flag_dev(14);
        } else {
            PipeBarrier<PIPE_MTE3>();
            SyncAll<true>();
            if constexpr (C4_SYNC_TWICE != 0) { SyncAll<true>(); }
        }

        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        SetAtomicAdd<float>();

        if (hasFull) {
            uint32_t wStart = (shardId * 3U) % numWords64;
            uint32_t rot = (shardId * 7U) & 63U;
            bool revDir = ((shardId & 1U) != 0U);
            for (uint32_t step = 0U; step < numWords64; ++step) {
                uint32_t w = (!revDir) ? (wStart + step) : (wStart + numWords64 - step);
                if (w >= numWords64) { w -= numWords64; }
                uint64_t fw = fullReg[w];
                if (fw == 0ULL) { continue; }
                if (rot != 0U) { fw = (fw >> rot) | (fw << (64U - rot)); }
                uint32_t baseR64 = w << 6;
                while (fw != 0ULL) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fw));
                    fw &= fw - 1ULL;
                    uint32_t r = baseR64 + ((b + rot) & 63U);
                    UbToGm(outSubGm + static_cast<uint64_t>(r) * W, totP, 1, kSubBlkF32);
                }
            }
        }

        if (nFirst > 0U) {
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            for (uint32_t k = 0U; k < nFirst; ++k) {
                uint32_t r = UnpackRow16(k, rF0, rF1, rF2, rF3);
                UbToGm(outSubGm + static_cast<uint64_t>(r) * W, tmpFP + k * WSub, 1, kSubBlkF32);
            }
        }

        bool tmpDirty = (nFirst > 0U);
        for (uint32_t base = nFirst; base < nSub; base += kSubBatch) {
            if (tmpDirty) { StaticFence<HardEvent::MTE3_V>(); tmpDirty = false; }
            uint32_t n = MinU32(kSubBatch, nSub - base);
            uint64_t rB0 = 0ULL, rB1 = 0ULL, rB2 = 0ULL, rB3 = 0ULL;
            RawMaskAll();
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t item = subListP[base + k];
                PackRow16(k, (item >> 16) & 0x7FFFU, rB0, rB1, rB2, rB3);
                if ((item & 0x80000000U) != 0U) {
                    RawSub<WSub>(tmpFP + k * WSub, totP, prefP + (item & 0xFFFFU) * WSub);
                } else {
                    RawSub<WSub>(tmpFP + k * WSub, prefP + (item & 0xFFU) * WSub, prefP + ((item >> 8) & 0xFFU) * WSub);
                }
            }
            StaticFence<HardEvent::V_MTE3>();
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t r = UnpackRow16(k, rB0, rB1, rB2, rB3);
                UbToGm(outSubGm + static_cast<uint64_t>(r) * W, tmpFP + k * WSub, 1, kSubBlkF32);
            }
            tmpDirty = true;
        }

        for (uint32_t i = 0U; i < nPref; ++i) {
            uint32_t item = prefListP[i];
            UbToGm(outSubGm + static_cast<uint64_t>(item >> 16) * W, prefP + (item & 0xFFFFU) * WSub, 1, kSubBlkF32);
        }

        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RunAtomicBareF32(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                            const SpmmSumTilingData& d) {
        const uint32_t g = GetBlockIdx();
        const uint32_t G = d.rowGroups;
        RunAtomicBareF32Impl<W>(rowptr, col, value, mat, out, d, g, d.producerEdges, 0U, g < G);
    }

    // =========================================================================
    // Regime A (PATH 33, FP32): 1-SyncAll SIMD-Mask RunAtomic (supports G>=16, shard<=128, non-overlapping UB)
    // =========================================================================
    __aicore__ inline void RunAtomicSimdF32(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                            const SpmmSumTilingData& d) {
        if constexpr (C4_BARE_CCE != 0) {
            RunAtomicBareF32(rowptr, col, value, mat, out, d);
            return;
        }
        SetAtomicNone();
        const uint32_t B = GetBlockNum();
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint32_t first = g * shard;
        const uint32_t count = first < d.edges ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t lastEdge = first + count;

        const uint32_t baseR = d.rows / B;
        const uint32_t remR = d.rows % B;
        const uint32_t r0 = g * baseR + MinU32(g, remR);
        const uint32_t myRows = baseR + (g < remR ? 1U : 0U);

        pipe_.InitBuffer(arenaBuf_, 184 * 1024);
        auto arenaU8 = arenaBuf_.Get<uint8_t>();

        // 0..511: SIMD masks (maskFull live across SyncAll)
        auto maskNE = arenaU8[0].ReinterpretCast<uint8_t>();
        auto maskALe = arenaU8[64].ReinterpretCast<uint8_t>();
        auto maskBGe = arenaU8[128].ReinterpretCast<uint8_t>();
        auto maskALt = arenaU8[192].ReinterpretCast<uint8_t>();
        auto maskBGt = arenaU8[256].ReinterpretCast<uint8_t>();
        auto maskFull = arenaU8[320].ReinterpretCast<uint8_t>();
        auto maskPart = arenaU8[384].ReinterpretCast<uint8_t>();
        auto idx = arenaU8[512].ReinterpretCast<int32_t>();           // 512..1023
        auto weightsF32 = arenaU8[1024].ReinterpretCast<float>();     // 1024..1535
        auto bw = arenaU8[1792].ReinterpretCast<float>();             // 1792..5887 (mod512=256 Bank1!)
        auto prefix = arenaU8[8192].ReinterpretCast<float>();         // 8192..140287 (129*1KB, Bank0!)
        // Non-overlapping rowptr scratch above prefix[0..128]!
        auto ptr0 = arenaU8[140288].ReinterpretCast<int64_t>();       // 140288..144383
        auto ptr1 = arenaU8[144384].ReinterpretCast<int64_t>();       // 144384..148479
        auto ids0 = arenaU8[148480].ReinterpretCast<int32_t>();       // 148480..150527
        auto ids1 = arenaU8[150528].ReinterpretCast<int32_t>();       // 150528..152575
        auto prefListUb = arenaU8[153600].ReinterpretCast<uint32_t>(); // 153600..155647
        auto subListUb = arenaU8[155648].ReinterpretCast<uint32_t>();  // 155648..157695
        auto vals0 = arenaU8[140288].ReinterpretCast<float>();        // reuses ptr0 (512+64 floats)
        auto vals1 = arenaU8[144384].ReinterpretCast<float>();        // reuses ptr1
        constexpr uint32_t kZeroCap = 16U;
        constexpr uint32_t kSubBatch = 16U;
        auto tmpF = arenaU8[163840].ReinterpretCast<float>();         // 163840..180223 (16*1KB, Bank0)

        __ubuf__ const int32_t* idxP = reinterpret_cast<__ubuf__ const int32_t*>(idx.GetPhyAddr());
        __ubuf__ const float* bwP = reinterpret_cast<__ubuf__ const float*>(bw.GetPhyAddr());
        __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0.GetPhyAddr());
        __ubuf__ const uint32_t* ids1P = reinterpret_cast<__ubuf__ const uint32_t*>(ids1.GetPhyAddr());
        __ubuf__ const uint32_t* full32P = reinterpret_cast<__ubuf__ const uint32_t*>(maskFull.GetPhyAddr());
        __ubuf__ const uint64_t* full64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskFull.GetPhyAddr());
        __ubuf__ const uint64_t* part64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskPart.GetPhyAddr());
        __ubuf__ float* prefP = reinterpret_cast<__ubuf__ float*>(prefix.GetPhyAddr());
        __ubuf__ float* tmpFP = reinterpret_cast<__ubuf__ float*>(tmpF.GetPhyAddr());

#if C4_NO_STACK
        __ubuf__ uint32_t* prefListP = reinterpret_cast<__ubuf__ uint32_t*>(prefListUb.GetPhyAddr());
        __ubuf__ uint32_t* subListP = reinterpret_cast<__ubuf__ uint32_t*>(subListUb.GetPhyAddr());
#else
        uint32_t prefListP[512];
        uint32_t subListP[512];
#endif

        GlobalTensor<int64_t> rp;
        GlobalTensor<int32_t> columns;
        GlobalTensor<float> values;
        rp.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr));
        columns.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col));
        values.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(value));
        __gm__ const int32_t* colGmBase = reinterpret_cast<__gm__ const int32_t*>(col) + first;
        __gm__ const float* valGm = reinterpret_cast<__gm__ const float*>(value);
        __gm__ const float* matGm = reinterpret_cast<__gm__ const float*>(mat);
        __gm__ float* outGm = reinterpret_cast<__gm__ float*>(out);

        const uint32_t mid = count >> 1;
        const uint32_t remCnt = count - mid;

        if constexpr (C4_SYNC_POS == 3) {
            if (myRows > 0U) {
                RawMaskAll();
                uint32_t zChunk = MinU32(myRows, kZeroCap);
                RawZero<W>(tmpFP, zChunk);
                StaticFence<HardEvent::V_MTE3>();
                for (uint32_t zr = 0U; zr < myRows; zr += zChunk) {
                    uint32_t zn = MinU32(zChunk, myRows - zr);
                    UbToGm(outGm + static_cast<uint64_t>(r0 + zr) * W, tmpFP, 1, static_cast<uint16_t>(zn * kRowBlkF32));
                }
                PipeBarrier<PIPE_MTE3>();
            }
            SyncAll<true>();
            if (count == 0U) { return; }
        }

        if (count > 0U) {
            if constexpr (C4_GM_COL == 0) {
                ReadGM(idx, columns[first], count);
            }
            ReadGM(weightsF32, values[first], count);
        }
        if constexpr (C4_GM_COL == 0) {
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if constexpr (C4_PRE_GATHER != 0 && C4_GM_COL != 0) {
            if (mid > 0U) {
                GatherMatRowsGm<float, W>(prefP + W, matGm, colGmBase, 0U, mid);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (myRows > 0U) {
                RawMaskAll();
                uint32_t zChunk = MinU32(myRows, kZeroCap);
                RawZero<W>(tmpFP, zChunk);
                StaticFence<HardEvent::V_MTE3>();
                for (uint32_t zr = 0U; zr < myRows; zr += zChunk) {
                    uint32_t zn = MinU32(zChunk, myRows - zr);
                    UbToGm(outGm + static_cast<uint64_t>(r0 + zr) * W, tmpFP, 1, static_cast<uint16_t>(zn * kRowBlkF32));
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            GmToUb(reinterpret_cast<__ubuf__ int64_t*>(ptr0.GetPhyAddr()),
                   reinterpret_cast<__gm__ const int64_t*>(rowptr), 1, static_cast<uint16_t>((d.rows + 3U) / 4U));
            ReadGM(ptr1, rp[1], d.rows);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if (remCnt > 0U) {
                GatherMatRowsGm<float, W>(prefP + (mid + 1U) * W, matGm, colGmBase, mid, remCnt);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
        } else {
            if (myRows > 0U) {
                RawMaskAll();
                uint32_t zChunk = MinU32(myRows, kZeroCap);
                RawZero<W>(tmpFP, zChunk);
                StaticFence<HardEvent::V_MTE3>();
                for (uint32_t zr = 0U; zr < myRows; zr += zChunk) {
                    uint32_t zn = MinU32(zChunk, myRows - zr);
                    UbToGm(outGm + static_cast<uint64_t>(r0 + zr) * W, tmpFP, 1, static_cast<uint16_t>(zn * kRowBlkF32));
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
            GmToUb(reinterpret_cast<__ubuf__ int64_t*>(ptr0.GetPhyAddr()),
                   reinterpret_cast<__gm__ const int64_t*>(rowptr), 1, static_cast<uint16_t>((d.rows + 3U) / 4U));
            ReadGM(ptr1, rp[1], d.rows);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            if constexpr (C4_GM_COL == 0) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                if (mid > 0U) {
                    GatherMatRows<float, W>(prefP + W, matGm, idxP, 0U, mid);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                if (remCnt > 0U) {
                    GatherMatRows<float, W>(prefP + (mid + 1U) * W, matGm, idxP, mid, remCnt);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
            } else {
                if (mid > 0U) {
                    GatherMatRowsGm<float, W>(prefP + W, matGm, colGmBase, 0U, mid);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                }
                if (remCnt > 0U) {
                    GatherMatRowsGm<float, W>(prefP + (mid + 1U) * W, matGm, colGmBase, mid, remCnt);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (count > 0U) {
            Brcb(bw, weightsF32, static_cast<uint8_t>((count + 7U) / 8U), BrcbRepeatParams{1, 8});
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint32_t vecLen = (d.rows + 63U) & ~63U;
        const uint32_t numWords32 = (d.rows + 31U) >> 5;
        const uint32_t numWords64 = (d.rows + 63U) >> 6;
        uint32_t nPref = 0U, nSub = 0U;
        bool hasFull = false;
        if (count > 0U) {
            const float fFirst = static_cast<float>(static_cast<int32_t>(first));
            const float fLast = static_cast<float>(static_cast<int32_t>(lastEdge));
            Cast(ids0, ptr0, RoundMode::CAST_NONE, vecLen);
            Cast(ids1, ptr1, RoundMode::CAST_NONE, vecLen);
            PipeBarrier<PIPE_V>();
            Cast(vals0, ids0, RoundMode::CAST_RINT, vecLen);
            Cast(vals1, ids1, RoundMode::CAST_RINT, vecLen);
            PipeBarrier<PIPE_V>();
            Compare(maskNE, vals1, vals0, CMPMODE::GT, vecLen);
            CompareScalar(maskALe, vals0, fFirst, CMPMODE::LE, vecLen);
            CompareScalar(maskBGe, vals1, fLast, CMPMODE::GE, vecLen);
            CompareScalar(maskALt, vals0, fLast, CMPMODE::LT, vecLen);
            CompareScalar(maskBGt, vals1, fFirst, CMPMODE::GT, vecLen);
            PipeBarrier<PIPE_V>();
            And(maskFull.ReinterpretCast<uint16_t>(), maskALe.ReinterpretCast<uint16_t>(),
                maskBGe.ReinterpretCast<uint16_t>(), 32U);
            And(maskPart.ReinterpretCast<uint16_t>(), maskALt.ReinterpretCast<uint16_t>(),
                maskBGt.ReinterpretCast<uint16_t>(), 32U);
            PipeBarrier<PIPE_V>();
            And(maskFull.ReinterpretCast<uint16_t>(), maskFull.ReinterpretCast<uint16_t>(),
                maskNE.ReinterpretCast<uint16_t>(), 32U);
            And(maskPart.ReinterpretCast<uint16_t>(), maskPart.ReinterpretCast<uint16_t>(),
                maskNE.ReinterpretCast<uint16_t>(), 32U);
            StaticFence<HardEvent::V_S>();

            if constexpr (C4_SYNC_POS != 1 && C4_GM_COL != 0 && C4_INTERLEAVE != 0) {
                if (remCnt > 0U) {
                    GatherMatRowsGm<float, W>(prefP + (mid + 1U) * W, matGm, colGmBase, mid, remCnt);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
                }
            }

            for (uint32_t w = 0U; w < numWords64; ++w) {
                uint32_t rem = d.rows - (w << 6);
                uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                uint64_t fullW = full64P[w] & validMask;
                if (fullW != 0ULL) { hasFull = true; }
                uint64_t partW = (part64P[w] & validMask) & (~fullW);
                while (partW != 0ULL) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(partW));
                    partW &= partW - 1ULL;
                    uint32_t r = (w << 6) + b;
                    uint32_t aVal = ids0P[r];
                    uint32_t bVal = ids1P[r];
                    if (aVal > first && bVal < lastEdge) {
                        subListP[nSub++] = (r << 16) | ((aVal - first) << 8) | (bVal - first);
                    } else if (aVal > first) {
                        subListP[nSub++] = 0x80000000U | (r << 16) | (aVal - first);
                    } else {
                        prefListP[nPref++] = (r << 16) | (bVal - first);
                    }
                }
            }
        }

        if constexpr (C4_SYNC_POS == 1 || C4_SYNC_POS == 2) {
            if (myRows > 0U) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                PipeBarrier<PIPE_MTE3>();
            }
            SyncAll<true>();
            if (count == 0U) { return; }
        }
        if constexpr (C4_SYNC_POS == 1) {
            if (mid > 0U) {
                GatherMatRowsGm<float, W>(prefP + W, matGm, colGmBase, 0U, mid);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (remCnt > 0U) {
                GatherMatRowsGm<float, W>(prefP + (mid + 1U) * W, matGm, colGmBase, mid, remCnt);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
        }

        RawMaskAll();
        RawZero<W>(prefP, 1U);

        for (uint32_t ph = 0U; ph < 2U; ++ph) {
            uint32_t hOff = (ph == 0U) ? 0U : mid;
            uint32_t hCnt = (ph == 0U) ? mid : remCnt;
            if (hCnt == 0U) { continue; }
            if (ph == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); }
            else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID3); }
            PipeBarrier<PIPE_V>();
            RawMaskAll();
            RawMulRows<W>(prefP + (hOff + 1U) * W, bwP + hOff * 8U, static_cast<uint8_t>(hCnt));
            pipe_barrier(PIPE_V);
            if (ph == 1U && mid > 0U) {
                RawAdd<W>(prefP + (mid + 1U) * W, prefP + (mid + 1U) * W, prefP + mid * W);
                pipe_barrier(PIPE_V);
            }
            ScanRowsRaw<W>(prefP + (hOff + 1U) * W, hCnt);
        }

        if constexpr (C4_SYNC_POS == 0) {
            if (myRows > 0U) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }

        __ubuf__ const float* totP = prefP + count * W;
        const uint32_t nFirst = (count > 0U) ? MinU32(kSubBatch, nSub) : 0U;
        uint64_t rF0 = 0ULL, rF1 = 0ULL, rF2 = 0ULL, rF3 = 0ULL;
        if (nFirst > 0U) {
            RawMaskAll();
            for (uint32_t k = 0U; k < nFirst; ++k) {
                uint32_t item = subListP[k];
                PackRow16(k, (item >> 16) & 0x7FFFU, rF0, rF1, rF2, rF3);
                if ((item & 0x80000000U) != 0U) {
                    RawSub<W>(tmpFP + k * W, totP, prefP + (item & 0xFFFFU) * W);
                } else {
                    RawSub<W>(tmpFP + k * W, prefP + (item & 0xFFU) * W, prefP + ((item >> 8) & 0xFFU) * W);
                }
            }
        }

        if constexpr (C4_SYNC_POS == 0) {
            PipeBarrier<PIPE_MTE3>();
            SyncAll<true>();
            if constexpr (C4_SYNC_TWICE != 0) { SyncAll<true>(); }
            if (count == 0U) {
                return;
            }
        }

        StaticFence<HardEvent::V_MTE3>();
        SetAtomicAdd<float>();

        if (hasFull) {
            uint32_t wStart = (g * 5U) % numWords32;
            uint32_t rot = (g * 3U) & 31U;
            for (uint32_t step = 0U; step < numWords32; ++step) {
                uint32_t w = wStart + step;
                if (w >= numWords32) { w -= numWords32; }
                uint32_t rem = d.rows - (w << 5);
                uint32_t validM = (rem >= 32U) ? ~0U : ((1U << rem) - 1U);
                uint32_t fw = full32P[w] & validM;
                if (rot != 0U) { fw = (fw >> rot) | (fw << (32U - rot)); }
                uint32_t baseR = w << 5;
                while (fw != 0U) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctz(fw));
                    fw &= fw - 1U;
                    uint32_t r = baseR + ((b + rot) & 31U);
                    UbToGm(outGm + static_cast<uint64_t>(r) * W, totP, 1, kRowBlkF32);
                }
            }
        }

        if (nFirst > 0U) {
            for (uint32_t k = 0U; k < nFirst; ++k) {
                uint32_t r = UnpackRow16(k, rF0, rF1, rF2, rF3);
                UbToGm(outGm + static_cast<uint64_t>(r) * W, tmpFP + k * W, 1, kRowBlkF32);
            }
        }

        bool tmpDirty = (nFirst > 0U);
        for (uint32_t base = nFirst; base < nSub; base += kSubBatch) {
            if (tmpDirty) { StaticFence<HardEvent::MTE3_V>(); tmpDirty = false; }
            uint32_t n = MinU32(kSubBatch, nSub - base);
            uint64_t rB0 = 0ULL, rB1 = 0ULL, rB2 = 0ULL, rB3 = 0ULL;
            RawMaskAll();
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t item = subListP[base + k];
                PackRow16(k, (item >> 16) & 0x7FFFU, rB0, rB1, rB2, rB3);
                if ((item & 0x80000000U) != 0U) {
                    RawSub<W>(tmpFP + k * W, totP, prefP + (item & 0xFFFFU) * W);
                } else {
                    RawSub<W>(tmpFP + k * W, prefP + (item & 0xFFU) * W, prefP + ((item >> 8) & 0xFFU) * W);
                }
            }
            StaticFence<HardEvent::V_MTE3>();
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t r = UnpackRow16(k, rB0, rB1, rB2, rB3);
                UbToGm(outGm + static_cast<uint64_t>(r) * W, tmpFP + k * W, 1, kRowBlkF32);
            }
            tmpDirty = true;
        }

        for (uint32_t i = 0U; i < nPref; ++i) {
            uint32_t item = prefListP[i];
            UbToGm(outGm + static_cast<uint64_t>(item >> 16) * W, prefP + (item & 0xFFFFU) * W, 1, kRowBlkF32);
        }

        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
    }

    // =========================================================================
    // Regime A (PATH 33, FP16): Ultra-Lean Bare CCE 1-SyncAll RunAtomicBareF16Impl (U2, 20x2 Split-K!)
    // =========================================================================
    template <uint32_t WSub>
    __aicore__ inline void RunAtomicBareF16Impl(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                                const SpmmSumTilingData& d, uint32_t shardId, uint32_t shard,
                                                uint32_t kOff, bool active, uint32_t activeCores = 0U) {
        SetAtomicNone();
        const uint32_t B = GetBlockNum();
        const uint32_t g = GetBlockIdx();
        const uint32_t first = active ? (shardId * shard) : d.edges;
        const uint32_t count = (active && first < d.edges) ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t lastEdge = first + count;

        uint32_t r0 = 0U, myRows = 0U;
        const uint32_t idleN = (activeCores > 0U && B > activeCores) ? (B - activeCores) : 0U;
        if constexpr (U2_DED_ZERO != 0) {
            if (idleN > 0U) {
                if (g >= activeCores) {
                    uint32_t ig = g - activeCores;
                    uint32_t baseR = d.rows / idleN;
                    uint32_t remR = d.rows % idleN;
                    r0 = ig * baseR + MinU32(ig, remR);
                    myRows = baseR + (ig < remR ? 1U : 0U);
                }
            } else {
                uint32_t baseR = d.rows / B;
                uint32_t remR = d.rows % B;
                r0 = g * baseR + MinU32(g, remR);
                myRows = baseR + (g < remR ? 1U : 0U);
            }
        } else {
            uint32_t baseR = d.rows / B;
            uint32_t remR = d.rows % B;
            r0 = g * baseR + MinU32(g, remR);
            myRows = baseR + (g < remR ? 1U : 0U);
        }
        constexpr uint16_t kSubBlkT = static_cast<uint16_t>(WSub * sizeof(half) / 32U);
        constexpr uint32_t kZeroCap = 8U;
        constexpr uint32_t kSubBatch = 16U;
        constexpr uint32_t kPrefBatch = 16U;

        constexpr uint32_t kArenaBytes = (WSub == 64U) ? (112U * 1024U) : (186U * 1024U);
        constexpr uint32_t kColOff = (WSub == 128U) ? 1664U : 1536U;
        constexpr uint32_t kBwOff = (WSub == 128U) ? 2816U : 2304U; // mod512=256 Bank1!
        constexpr uint32_t kWeightsFOff = (WSub == 64U) ? 9216U : ((WSub == 128U) ? 1024U : 7168U);
        constexpr uint32_t kPrefOff = (WSub == 64U) ? 12288U : ((WSub == 128U) ? 11776U : 8192U);
        // WSub==128 supports shard<=251 (2x8 Split-K!): prefP[0..251] at 11776..140799, halfIn0P overlays dead prefP[130..193] at 78336, halfIn1P at 140800..173055 (reused as tmpFP/tmpHP/tmpH1P!)
        constexpr uint32_t kHalf0Off = (WSub == 64U) ? 64000U : ((WSub == 128U) ? 78336U : 74752U);
        constexpr uint32_t kHalf1Off = (WSub == 64U) ? (64000U + 16384U) : ((WSub == 128U) ? 140800U : 140288U);
        constexpr uint32_t kPtr0Off = (WSub == 64U) ? 89600U : 173056U;
        constexpr uint32_t kIds0Off = (WSub == 64U) ? 94720U : 177664U;
        constexpr uint32_t kPrefListOff = (WSub == 64U) ? 89600U : 173056U;
        constexpr uint32_t kSubListOff = (WSub == 64U) ? 91648U : 175104U;
        constexpr uint32_t kZeroHOff = (WSub == 64U) ? 98304U : 180224U;
        constexpr uint32_t kTotHOff = (WSub == 64U) ? 97280U : 184320U;
        constexpr uint32_t kTmpFOff = (WSub == 64U) ? 106496U : ((WSub == 128U) ? 140800U : 140288U);
        constexpr uint32_t kTmpHOff = (WSub == 64U) ? 98304U : ((WSub == 128U) ? 148992U : 156672U);
        constexpr uint32_t kTmpH1Off = (WSub == 64U) ? 64000U : ((WSub == 128U) ? 153088U : 164864U);

        pipe_.InitBuffer(arenaBuf_, kArenaBytes);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaBuf_.Get<uint8_t>().GetPhyAddr());
        __ubuf__ half* zeroHP = reinterpret_cast<__ubuf__ half*>(ub + kZeroHOff);
        __ubuf__ half* tmpHP = reinterpret_cast<__ubuf__ half*>(ub + kTmpHOff);
        __ubuf__ half* tmpH1P = reinterpret_cast<__ubuf__ half*>(ub + kTmpH1Off);
        __gm__ half* outGm = reinterpret_cast<__gm__ half*>(out);

        if (count == 0U) {
            if (myRows > 0U) {
                RawMaskAll();
                half hZero = static_cast<half>(0.0f);
                __ubuf__ half* idleZeroP = reinterpret_cast<__ubuf__ half*>(ub);
                uint32_t zChunk = MinU32(myRows, 32U);
                vector_dup(idleZeroP, hZero, static_cast<uint8_t>(zChunk * (W / 128U)), 1, 1, 8, 0);
                StaticFence<HardEvent::V_MTE3>();
                for (uint32_t zr = 0U; zr < myRows; zr += zChunk) {
                    uint32_t zn = MinU32(zChunk, myRows - zr);
                    UbToGm(outGm + static_cast<uint64_t>(r0 + zr) * W, idleZeroP, 1, static_cast<uint16_t>(zn * kRowBlkT));
                }
                PipeBarrier<PIPE_MTE3>();
            }
            if constexpr (U2_SPLIT_SYNC != 0) {
                PipeBarrier<PIPE_MTE3>();
                ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
                wait_flag_dev(14);
            } else {
                SyncAll<true>();
            }
            SetAtomicNone();
            PipeBarrier<PIPE_ALL>();
            return;
        }

        __ubuf__ uint8_t* maskNEP = ub + 0U;
        __ubuf__ uint8_t* maskALeP = ub + 64U;
        __ubuf__ uint8_t* maskBGeP = ub + 128U;
        __ubuf__ uint8_t* maskALtP = ub + 192U;
        __ubuf__ uint8_t* maskBGtP = ub + 256U;
        __ubuf__ uint8_t* maskFullP = ub + 320U;
        __ubuf__ uint8_t* maskPartP = ub + 384U;
        __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(ub + 512U);
        __ubuf__ half* weightsHP = reinterpret_cast<__ubuf__ half*>(ub + 1024U);
        __ubuf__ int32_t* colUbP = reinterpret_cast<__ubuf__ int32_t*>(ub + kColOff);
        __ubuf__ half* bwHP = reinterpret_cast<__ubuf__ half*>(ub + kBwOff);          // mod512=256 Bank1
        __ubuf__ float* bwFP = reinterpret_cast<__ubuf__ float*>(ub + kBwOff);
        __ubuf__ float* weightsFP = reinterpret_cast<__ubuf__ float*>(ub + kWeightsFOff);
        __ubuf__ float* prefP = reinterpret_cast<__ubuf__ float*>(ub + kPrefOff);
        __ubuf__ half* halfIn0P = reinterpret_cast<__ubuf__ half*>(ub + kHalf0Off);
        __ubuf__ half* halfIn1P = reinterpret_cast<__ubuf__ half*>(ub + kHalf1Off);
        __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(ub + kPtr0Off);
        __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(ub + kPtr0Off);
        __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(ub + kPtr0Off + 2304U);
        __ubuf__ int32_t* ids0P = reinterpret_cast<__ubuf__ int32_t*>(ub + kIds0Off);
        __ubuf__ half* totHP = reinterpret_cast<__ubuf__ half*>(ub + kTotHOff);
        __ubuf__ float* tmpFP = reinterpret_cast<__ubuf__ float*>(ub + kTmpFOff);

        __ubuf__ const uint64_t* full64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskFullP);
        __ubuf__ const uint64_t* part64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskPartP);

#if U2_UB_LIST
        __ubuf__ uint32_t* prefListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + kPrefListOff);
        __ubuf__ uint32_t* subListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + kSubListOff);
#else
        uint32_t prefListP[512];
        uint32_t subListP[512];
#endif
        uint64_t fullReg[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const int32_t* colGmBase = colGm + first;
        __gm__ const half* valGm = reinterpret_cast<__gm__ const half*>(value);
        __gm__ const half* matSubGm = reinterpret_cast<__gm__ const half*>(mat) + kOff;
        __gm__ half* outSubGm = outGm + kOff;

        const uint32_t mid = count >> 1;
        const uint32_t remCnt = count - mid;
        const uint32_t cAl = first & ~7U;
        const uint32_t cSk = first & 7U;
        const uint32_t cBlks = (count + cSk + 7U) >> 3;
        const uint32_t wAl = first & ~15U;
        const uint32_t wSk = first & 15U;
        const uint32_t wTot = count + wSk;
        const uint32_t wBlks16 = (wTot + 15U) >> 4;
        const uint32_t wRep8 = (wTot + 7U) >> 3;

        if constexpr (U2_UB_COL != 0) {
            GmToUb(colUbP, colGm + cAl, 1, static_cast<uint16_t>(cBlks));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        GmToUb(weightsHP, valGm + wAl, 1, static_cast<uint16_t>(wBlks16));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
        const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
        const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
        const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);

        if (myRows > 0U) {
            RawMaskAll();
            half hZero = static_cast<half>(0.0f);
            uint32_t zChunk = MinU32(myRows, kZeroCap);
            vector_dup(zeroHP, hZero, static_cast<uint8_t>(zChunk * (W / 128U)), 1, 1, 8, 0);
            StaticFence<HardEvent::V_MTE3>();
            for (uint32_t zr = 0U; zr < myRows; zr += zChunk) {
                uint32_t zn = MinU32(zChunk, myRows - zr);
                UbToGm(outGm + static_cast<uint64_t>(r0 + zr) * W, zeroHP, 1, static_cast<uint16_t>(zn * kRowBlkT));
            }
        }
        if constexpr (U2_SPLIT_SYNC != 0) {
            PipeBarrier<PIPE_MTE3>();
            ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);
        RawMaskAll();
        RawZero<WSub>(prefP, 1U);

        if constexpr (U2_UB_COL != 0) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }
        if (mid > 0U) {
            GatherMatRows<half, WSub, WSub, W>(halfIn0P, matSubGm, colUbP, cSk, mid);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (U2_F16_MUL != 0) {
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(bwHP), reinterpret_cast<__ubuf__ uint16_t*>(weightsHP),
                  1, 8, static_cast<uint8_t>(wRep8));
        } else {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(weightsFP, weightsHP, static_cast<uint8_t>((wTot + 63U) >> 6), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            RawMaskAll();
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwFP), reinterpret_cast<__ubuf__ uint32_t*>(weightsFP),
                  1, 8, static_cast<uint8_t>(wRep8));
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint32_t numWords64 = (d.rows + 63U) >> 6;
        uint32_t nPref = 0U, nSub = 0U;
        bool hasFull = false;
        {
            float fFirst = static_cast<float>(static_cast<int32_t>(first));
            float fLast = static_cast<float>(static_cast<int32_t>(lastEdge));
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0P), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s322f32r(vals0P, ids0P, vRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
            vcmpvs_le(maskALeP, vals0P, fFirst, cmpRep, 1, 1, 8, 8);
            vcmpvs_ge(maskBGeP, vals1P, fLast, cmpRep, 1, 1, 8, 8);
            vcmpvs_lt(maskALtP, vals0P, fLast, cmpRep, 1, 1, 8, 8);
            vcmpvs_gt(maskBGtP, vals1P, fFirst, cmpRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskFullP), reinterpret_cast<__ubuf__ int16_t*>(maskALeP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskBGeP), 1, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskPartP), reinterpret_cast<__ubuf__ int16_t*>(maskALtP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskBGtP), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskPartP), reinterpret_cast<__ubuf__ int16_t*>(maskPartP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskNEP), 1, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
        }

        if (remCnt > 0U) {
            GatherMatRows<half, WSub, WSub, W>(halfIn1P, matSubGm, colUbP, cSk + mid, remCnt);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }

        constexpr uint8_t rowBlkH = static_cast<uint8_t>(WSub / 16U);
        if (mid > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            if constexpr (U2_F16_MUL != 0) {
                if constexpr (WSub == 64U) {
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vmul(halfIn0P, halfIn0P, bwHP + wSk * 16U, static_cast<uint8_t>(mid), 1, 1, 0, rowBlkH, rowBlkH, 1);
                } else {
                    RawMaskAll();
                    for (uint32_t j = 0U; j < WSub; j += 128U) {
                        vmul(halfIn0P + j, halfIn0P + j, bwHP + wSk * 16U, static_cast<uint8_t>(mid), 1, 1, 0, rowBlkH, rowBlkH, 1);
                    }
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(prefP + WSub, halfIn0P, static_cast<uint8_t>(mid * (WSub / 64U)), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                RawMaskAll();
            } else {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(prefP + WSub, halfIn0P, static_cast<uint8_t>(mid * (WSub / 64U)), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                RawMaskAll();
                RawMulRows<WSub>(prefP + WSub, bwFP + wSk * 8U, static_cast<uint8_t>(mid));
                pipe_barrier(PIPE_V);
            }
            ScanRowsRaw<WSub>(prefP + WSub, mid);
        }

        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t w = 0U; w < numWords64; ++w) {
            uint32_t rem = d.rows - (w << 6);
            uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
            uint64_t fullW = full64P[w] & validMask;
            fullReg[w] = fullW;
            if (fullW != 0ULL) { hasFull = true; }
            uint64_t partW = (part64P[w] & validMask) & (~fullW);
            while (partW != 0ULL) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(partW));
                partW &= partW - 1ULL;
                uint32_t r = (w << 6) + b;
                uint32_t aVal = static_cast<uint32_t>(ids0P[r]);
                uint32_t bVal = static_cast<uint32_t>(ids0P[r + 1U]);
                if (aVal > first && bVal < lastEdge) {
                    subListP[nSub++] = (r << 16) | ((aVal - first) << 8) | (bVal - first);
                } else if (aVal > first) {
                    subListP[nSub++] = 0x80000000U | (r << 16) | (aVal - first);
                } else {
                    prefListP[nPref++] = (r << 16) | (bVal - first);
                }
            }
        }

        if (remCnt > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            if constexpr (U2_F16_MUL != 0) {
                if constexpr (WSub == 64U) {
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vmul(halfIn1P, halfIn1P, bwHP + (mid + wSk) * 16U, static_cast<uint8_t>(remCnt), 1, 1, 0, rowBlkH, rowBlkH, 1);
                } else {
                    RawMaskAll();
                    for (uint32_t j = 0U; j < WSub; j += 128U) {
                        vmul(halfIn1P + j, halfIn1P + j, bwHP + (mid + wSk) * 16U, static_cast<uint8_t>(remCnt), 1, 1, 0, rowBlkH, rowBlkH, 1);
                    }
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(prefP + (mid + 1U) * WSub, halfIn1P, static_cast<uint8_t>(remCnt * (WSub / 64U)), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                RawMaskAll();
            } else {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(prefP + (mid + 1U) * WSub, halfIn1P, static_cast<uint8_t>(remCnt * (WSub / 64U)), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                RawMaskAll();
                RawMulRows<WSub>(prefP + (mid + 1U) * WSub, bwFP + (mid + wSk) * 8U, static_cast<uint8_t>(remCnt));
                pipe_barrier(PIPE_V);
            }
            if (mid > 0U) {
                RawAdd<WSub>(prefP + (mid + 1U) * WSub, prefP + (mid + 1U) * WSub, prefP + mid * WSub);
                pipe_barrier(PIPE_V);
            }
            ScanRowsRaw<WSub>(prefP + (mid + 1U) * WSub, remCnt);
        }

        __ubuf__ const float* totP = prefP + count * WSub;
        const uint32_t nFirst = MinU32(kSubBatch, nSub);
        const uint32_t nPrefFirst = MinU32(kPrefBatch, nPref);
        uint64_t rF0 = 0ULL, rF1 = 0ULL, rF2 = 0ULL, rF3 = 0ULL;
        uint64_t rPF0 = 0ULL, rPF1 = 0ULL, rPF2 = 0ULL, rPF3 = 0ULL;
        if (hasFull) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f322f16r(totHP, const_cast<__ubuf__ float*>(totP), static_cast<uint8_t>(WSub / 64U), 1, 1, 4, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        }
        if (nFirst > 0U) {
            RawMaskAll();
            for (uint32_t k = 0U; k < nFirst; ++k) {
                uint32_t item = subListP[k];
                PackRow16(k, (item >> 16) & 0x7FFFU, rF0, rF1, rF2, rF3);
                if ((item & 0x80000000U) != 0U) {
                    RawSub<WSub>(tmpFP + k * WSub, totP, prefP + (item & 0xFFFFU) * WSub);
                } else {
                    RawSub<WSub>(tmpFP + k * WSub, prefP + (item & 0xFFU) * WSub, prefP + ((item >> 8) & 0xFFU) * WSub);
                }
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f322f16r(tmpHP, tmpFP, static_cast<uint8_t>(nFirst * (WSub / 64U)), 1, 1, 4, 8);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        }
        if (nPrefFirst > 0U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            for (uint32_t k = 0U; k < nPrefFirst; ++k) {
                uint32_t item = prefListP[k];
                PackRow16(k, item >> 16, rPF0, rPF1, rPF2, rPF3);
                vconv_f322f16r(tmpH1P + k * WSub, prefP + (item & 0xFFFFU) * WSub, static_cast<uint8_t>(WSub / 64U), 1, 1, 4, 8);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
        }

        if constexpr (U2_SPLIT_SYNC != 0) {
            wait_flag_dev(14);
        } else {
            PipeBarrier<PIPE_MTE3>();
            SyncAll<true>();
        }

        SetAtomicAdd<half>();

        if (hasFull) {
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            uint32_t wStart = (shardId * 3U) % numWords64;
            uint32_t rot = (shardId * 7U) & 63U;
            bool revDir = ((shardId & 1U) != 0U);
            for (uint32_t step = 0U; step < numWords64; ++step) {
                uint32_t w = (!revDir) ? (wStart + step) : (wStart + numWords64 - step);
                if (w >= numWords64) { w -= numWords64; }
                uint64_t fw = fullReg[w];
                if (fw == 0ULL) { continue; }
                if (rot != 0U) { fw = (fw >> rot) | (fw << (64U - rot)); }
                uint32_t baseR64 = w << 6;
                while (fw != 0ULL) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fw));
                    fw &= fw - 1ULL;
                    uint32_t r = baseR64 + ((b + rot) & 63U);
                    UbToGm(outSubGm + static_cast<uint64_t>(r) * W, totHP, 1, kSubBlkT);
                }
            }
        }

        bool busy0 = false, busy1 = false;
        uint32_t tog = 0U;
        if (nFirst > 0U) {
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            for (uint32_t k = 0U; k < nFirst; ++k) {
                uint32_t r = UnpackRow16(k, rF0, rF1, rF2, rF3);
                UbToGm(outSubGm + static_cast<uint64_t>(r) * W, tmpHP + k * WSub, 1, kSubBlkT);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            busy0 = true;
            tog = 1U;
        }
        if (nPrefFirst > 0U) {
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            for (uint32_t k = 0U; k < nPrefFirst; ++k) {
                uint32_t r = UnpackRow16(k, rPF0, rPF1, rPF2, rPF3);
                UbToGm(outSubGm + static_cast<uint64_t>(r) * W, tmpH1P + k * WSub, 1, kSubBlkT);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            busy1 = true;
            tog = 0U;
        }

        #pragma unroll(1)
        for (uint32_t base = nFirst; base < nSub; base += kSubBatch) {
            bool ev = ((tog & 1U) == 0U);
            ++tog;
            __ubuf__ half* dstHP = ev ? tmpHP : tmpH1P;
            if (ev) { if (busy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); busy0 = false; } }
            else { if (busy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); busy1 = false; } }
            uint32_t n = MinU32(kSubBatch, nSub - base);
            uint64_t rB0 = 0ULL, rB1 = 0ULL, rB2 = 0ULL, rB3 = 0ULL;
            RawMaskAll();
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t item = subListP[base + k];
                PackRow16(k, (item >> 16) & 0x7FFFU, rB0, rB1, rB2, rB3);
                if ((item & 0x80000000U) != 0U) {
                    RawSub<WSub>(tmpFP + k * WSub, totP, prefP + (item & 0xFFFFU) * WSub);
                } else {
                    RawSub<WSub>(tmpFP + k * WSub, prefP + (item & 0xFFU) * WSub, prefP + ((item >> 8) & 0xFFU) * WSub);
                }
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f322f16r(dstHP, tmpFP, static_cast<uint8_t>(n * (WSub / 64U)), 1, 1, 4, 8);
            if (ev) { SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); }
            else { SetFlag<HardEvent::V_MTE3>(EVENT_ID3); WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); }
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t r = UnpackRow16(k, rB0, rB1, rB2, rB3);
                UbToGm(outSubGm + static_cast<uint64_t>(r) * W, dstHP + k * WSub, 1, kSubBlkT);
            }
            if (ev) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); busy0 = true; }
            else { SetFlag<HardEvent::MTE3_V>(EVENT_ID3); busy1 = true; }
        }

        #pragma unroll(1)
        for (uint32_t base = nPrefFirst; base < nPref; base += kPrefBatch) {
            bool ev = ((tog & 1U) == 0U);
            ++tog;
            __ubuf__ half* dstHP = ev ? tmpHP : tmpH1P;
            if (ev) { if (busy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); busy0 = false; } }
            else { if (busy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); busy1 = false; } }
            uint32_t n = MinU32(kPrefBatch, nPref - base);
            uint64_t rP0 = 0ULL, rP1 = 0ULL, rP2 = 0ULL, rP3 = 0ULL;
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t item = prefListP[base + k];
                PackRow16(k, item >> 16, rP0, rP1, rP2, rP3);
                vconv_f322f16r(dstHP + k * WSub, prefP + (item & 0xFFFFU) * WSub, static_cast<uint8_t>(WSub / 64U), 1, 1, 4, 8);
            }
            if (ev) { SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); }
            else { SetFlag<HardEvent::V_MTE3>(EVENT_ID3); WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); }
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t r = UnpackRow16(k, rP0, rP1, rP2, rP3);
                UbToGm(outSubGm + static_cast<uint64_t>(r) * W, dstHP + k * WSub, 1, kSubBlkT);
            }
            if (ev) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); busy0 = true; }
            else { SetFlag<HardEvent::MTE3_V>(EVENT_ID3); busy1 = true; }
        }
        if (busy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
        if (busy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }

        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
        PipeBarrier<PIPE_ALL>();
    }

    // =========================================================================
    // Regime A (PATH 33, FP16): 40-Core 1-Shot Full-Shard 2-Pass Streaming (U2, K=256, Zero Atomics, Zero Stack)
    // =========================================================================
    __aicore__ inline void RunStreamingU2F16(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                             const SpmmSumTilingData& d, uint32_t G, uint32_t shard) {
        SetAtomicNone();
        const uint32_t g = GetBlockIdx();
        const uint64_t magic40 = ((1ULL << 40) + shard - 1U) / shard;
        const uint32_t first = g * shard;
        const uint32_t count = (first < d.edges) ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t R = G;
        const uint32_t rSave = R + 1U;

        uint32_t d0, dispCnt, dispPerCore;
        if constexpr (U2_DISP40 != 0) {
            uint32_t baseD = rSave / G;
            uint32_t remD = rSave % G;
            d0 = g * baseD + MinU32(g, remD);
            dispCnt = baseD + (g < remD ? 1U : 0U);
            dispPerCore = baseD + (remD > 0U ? 1U : 0U);
        } else {
            const uint32_t dispCores = MinU32(8U, G);
            dispPerCore = (rSave + dispCores - 1U) / dispCores;
            d0 = MinU32(rSave, g * dispPerCore);
            uint32_t dEnd = MinU32(rSave, d0 + dispPerCore);
            dispCnt = dEnd - d0;
        }

        const uint32_t baseTot = d.rows / G;
        const uint32_t remTot = d.rows % G;
        const uint32_t myTot = baseTot + (g < remTot ? 1U : 0U);
        const uint32_t prefTot = g * baseTot + MinU32(g, remTot);
        uint32_t reg0, regRows;
        if (baseTot >= dispPerCore) {
            reg0 = rSave + (prefTot - d0);
            regRows = myTot - dispCnt;
        } else {
            const uint32_t regTotal = (d.rows > rSave) ? (d.rows - rSave) : 0U;
            const uint32_t regPerCore = (regTotal + G - 1U) / G;
            reg0 = rSave + g * regPerCore;
            uint32_t regEndFb = (reg0 < d.rows) ? MinU32(d.rows, reg0 + regPerCore) : reg0;
            regRows = (regEndFb > reg0) ? (regEndFb - reg0) : 0U;
        }

        pipe_.InitBuffer(arenaBuf_, 136U * 1024U);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaBuf_.Get<uint8_t>().GetPhyAddr());

        __ubuf__ uint8_t* maskNEP = ub + 0U;
        __ubuf__ uint8_t* maskLP = ub + 64U;
        __ubuf__ uint8_t* maskRP = ub + 128U;
        __ubuf__ uint8_t* maskInP = ub + 192U;
        __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(ub + 256U);
        __ubuf__ int32_t* colUbP = reinterpret_cast<__ubuf__ int32_t*>(ub + 1024U);
        __ubuf__ half* weightsHP = reinterpret_cast<__ubuf__ half*>(ub + 1536U);
        __ubuf__ half* bwHP = reinterpret_cast<__ubuf__ half*>(ub + 2304U);         // mod512=256 Bank 1!
        __ubuf__ uint32_t* freeP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 5120U);
        __ubuf__ uint32_t* ownDispP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 5632U);
        __ubuf__ uint32_t* ownRegP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 5696U);
        __ubuf__ uint32_t* emitListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 5888U); // 576 entries
        __ubuf__ float* prefFP = reinterpret_cast<__ubuf__ float*>(ub + 8192U);     // (64+1)*1024=66560 -> 74752
        __ubuf__ half* halfInP = reinterpret_cast<__ubuf__ half*>(ub + 75264U);     // 64*512=32768 -> 108032 (Bank 0!)
        __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(ub + 108544U);
        __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(ub + 108544U);
        __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(ub + 110848U);
        __ubuf__ int32_t* ids0I = reinterpret_cast<__ubuf__ int32_t*>(ub + 113152U);
        __ubuf__ half* emitH0P = reinterpret_cast<__ubuf__ half*>(ub + 115712U);    // 16*512=8192
        __ubuf__ half* emitH1P = reinterpret_cast<__ubuf__ half*>(ub + 123904U);    // 16*512=8192

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const int32_t* colGmBase = colGm + first;
        __gm__ const half* valGm = reinterpret_cast<__gm__ const half*>(value);
        __gm__ const half* matGm = reinterpret_cast<__gm__ const half*>(mat);
        __gm__ half* outGm = reinterpret_cast<__gm__ half*>(out);

        const uint32_t mid = count >> 1;
        const uint32_t remCnt = count - mid;
        const uint32_t cAl = first & ~7U;
        const uint32_t cSk = first & 7U;
        const uint32_t wAl = first & ~15U;
        const uint32_t wSk = first & 15U;
        const uint32_t wTot = count + wSk;

        if (count > 0U) {
            if constexpr (U2_UB_COL != 0) {
                GmToUb(colUbP, colGm + cAl, 1, static_cast<uint16_t>((count + cSk + 7U) >> 3));
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            GmToUb(weightsHP, valGm + wAl, 1, static_cast<uint16_t>((wTot + 15U) >> 4));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
        const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
        const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
        const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);

        if (mid > 0U) {
            if constexpr (U2_UB_COL != 0) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                GatherMatRows<half, W, W>(halfInP, matGm, colUbP, cSk, mid);
            } else {
                GatherMatRowsGm<half, W, W>(halfInP, matGm, colGmBase, 0U, mid);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        RawMaskAll();
        RawZero<W>(prefFP, 1U);
        if (count > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(bwHP), reinterpret_cast<__ubuf__ uint16_t*>(weightsHP),
                  1, 8, static_cast<uint8_t>((wTot + 7U) >> 3));
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        float fLow = (g == 0U) ? -1.0f : static_cast<float>(static_cast<int32_t>(first));
        float fHigh = static_cast<float>(static_cast<int32_t>(first + count));
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0I), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_s322f32r(vals0P, ids0I, vRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
        vcmpvs_gt(maskLP, vals1P, fLow, cmpRep, 1, 1, 8, 8);
        vcmpvs_le(maskRP, vals1P, fHigh, cmpRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ int16_t*>(maskInP), reinterpret_cast<__ubuf__ int16_t*>(maskLP),
             reinterpret_cast<__ubuf__ int16_t*>(maskRP), 1, 1, 1, 1, 8, 8, 8);
        StaticFence<HardEvent::V_S>();

        if (remCnt > 0U) {
            if constexpr (U2_UB_COL != 0) {
                GatherMatRows<half, W, W>(halfInP + mid * W, matGm, colUbP, cSk + mid, remCnt);
            } else {
                GatherMatRowsGm<half, W, W>(halfInP + mid * W, matGm, colGmBase, mid, remCnt);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }

        __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0I);
        __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskNEP);
        __ubuf__ const uint64_t* in64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskInP);

        uint32_t a0 = ids0P[0];
        for (uint32_t i = 0U; i <= dispCnt && dispCnt > 0U; ++i) { ownDispP[i] = ids0P[d0 + i]; }
        for (uint32_t i = 0U; i <= regRows && regRows > 0U; ++i) { ownRegP[i] = ids0P[reg0 + i]; }

        const uint32_t numWords64 = (d.rows + 63U) >> 6;
        uint32_t freeCount = 0U;
        for (uint32_t w = 0U; w < numWords64 && freeCount < rSave; ++w) {
            uint32_t rem = d.rows - (w << 6);
            uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
            uint64_t curNE = ne64P[w] & validMask;
            uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
            uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
            uint64_t fb = (~used) & validMask;
            while (fb != 0ULL && freeCount < rSave) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                fb &= fb - 1ULL;
                uint32_t slotId = (w << 6) + b;
                if (slotId >= rSave) { freeP[freeCount++] = slotId; }
            }
        }

        if (freeCount < rSave) {
            if (mid > 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); }
            if (remCnt > 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID3); }
            PipeBarrier<PIPE_ALL>();
            DirectFallbackF16<W>(rowptr, col, value, mat, out, d, ub);
            return;
        }

        uint32_t nEmit = 0U;
        emitListP[nEmit++] = (g << 8) | count;
        if (OwnerOf(a0, magic40) == g) {
            emitListP[nEmit++] = (R << 8) | (a0 - first);
        }
        for (uint32_t w = 0U; w < numWords64; ++w) {
            uint32_t rem = d.rows - (w << 6);
            uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
            uint64_t curIn = in64P[w] & validMask;
            if (curIn == 0ULL) { continue; }
            uint64_t curNE = ne64P[w] & validMask;
            uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
            uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
            uint64_t eb = curIn & used;
            while (eb != 0ULL) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(eb));
                eb &= eb - 1ULL;
                uint32_t row = (w << 6) + b;
                uint32_t off = ids0P[row + 1U] - first;
                uint32_t dstRow = (row < rSave) ? freeP[row] : row;
                emitListP[nEmit++] = (dstRow << 8) | off;
            }
        }

        // Pass 1: 2-half pipelined FP16 mul + f16->f32 + inclusive scan (all 50 edges in UB!)
        #pragma unroll(1)
        for (uint32_t ph = 0U; ph < 2U; ++ph) {
            uint32_t hOff = (ph == 0U) ? 0U : mid;
            uint32_t hCnt = (ph == 0U) ? mid : remCnt;
            if (hCnt == 0U) { continue; }
            if (ph == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); }
            else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID3); }
            pipe_barrier(PIPE_V);
            RawMaskAll();
            constexpr uint8_t rowBlkH = static_cast<uint8_t>(W / 16U);
            for (uint32_t j = 0U; j < W; j += 128U) {
                vmul(halfInP + hOff * W + j, halfInP + hOff * W + j, bwHP + (hOff + wSk) * 16U,
                     static_cast<uint8_t>(hCnt), 1, 1, 0, rowBlkH, rowBlkH, 1);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(prefFP + (hOff + 1U) * W, halfInP + hOff * W,
                          static_cast<uint8_t>(hCnt * (W / 64U)), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            if (ph == 1U && mid > 0U) {
                RawMaskAll();
                RawAdd<W>(prefFP + (mid + 1U) * W, prefFP + (mid + 1U) * W, prefFP + mid * W);
                pipe_barrier(PIPE_V);
            }
            ScanInclusiveTree<W>(prefFP + (hOff + 1U) * W, hCnt);
        }

        // Emit (~13 rows + totHP[g], ZERO atomics!)
        bool outBusy0 = false, outBusy1 = false;
        #pragma unroll(1)
        for (uint32_t base = 0U; base < nEmit; base += 16U) {
            bool oEv = (((base >> 4) & 1U) == 0U);
            uint32_t bn = MinU32(16U, nEmit - base);
            __ubuf__ half* curHP = oEv ? emitH0P : emitH1P;
            if (oEv) { if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); outBusy0 = false; } }
            else { if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); outBusy1 = false; } }
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            for (uint32_t k = 0U; k < bn; ++k) {
                uint32_t item = emitListP[base + k];
                vconv_f322f16r(curHP + k * W, prefFP + (item & 0xFFU) * W, static_cast<uint8_t>(W / 64U), 1, 1, 4, 8);
            }
            if (oEv) { SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); }
            else { SetFlag<HardEvent::V_MTE3>(EVENT_ID3); WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); }
            for (uint32_t k = 0U; k < bn; ++k) {
                uint32_t dstR = emitListP[base + k] >> 8;
                UbToGm(outGm + static_cast<uint64_t>(dstR) * W, curHP + k * W, 1, kRowBlkT);
            }
            if (oEv) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); outBusy0 = true; }
            else { SetFlag<HardEvent::MTE3_V>(EVENT_ID3); outBusy1 = true; }
        }
        if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
        if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }

        // ==================== SyncAll #1 ====================
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        wait_flag_dev(14);

        // Pass 2: 1-Shot Read ALL (totHP + disp + reg) BEFORE Sync #2!
        __ubuf__ half* totHP = reinterpret_cast<__ubuf__ half*>(ub + 8192U);
        __ubuf__ float* totFP = reinterpret_cast<__ubuf__ float*>(ub + 28672U);
        __ubuf__ half* dispInHP = reinterpret_cast<__ubuf__ half*>(ub + 71168U);
        __ubuf__ half* regInHP = reinterpret_cast<__ubuf__ half*>(ub + 79872U);
        __ubuf__ half* dispOutHP = reinterpret_cast<__ubuf__ half*>(ub + 88576U);
        __ubuf__ half* regOutHP = reinterpret_cast<__ubuf__ half*>(ub + 96768U);
        __ubuf__ float* diffFP = reinterpret_cast<__ubuf__ float*>(ub + 104960U);
        __ubuf__ half* diffHP = reinterpret_cast<__ubuf__ half*>(ub + 121344U);

        GmToUb(totHP, outGm, 1, static_cast<uint16_t>(G * kRowBlkT));
        if (dispCnt > 0U) {
            uint32_t prevSlot = (d0 == 0U) ? R : freeP[d0 - 1U];
            GmToUb(dispInHP, outGm + static_cast<uint64_t>(prevSlot) * W, 1, kRowBlkT);
            for (uint32_t i = 0U; i < dispCnt; ++i) {
                GmToUb(dispInHP + (i + 1U) * W, outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, 1, kRowBlkT);
            }
        }
        if (regRows > 0U) {
            uint32_t prevSlot = (reg0 == rSave) ? freeP[rSave - 1U] : (reg0 - 1U);
            GmToUb(regInHP, outGm + static_cast<uint64_t>(prevSlot) * W, 1, kRowBlkT);
            GmToUb(regInHP + W, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(regRows * kRowBlkT));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        // Overlapped with Sync #2: scan totFP + compute ALL disp & reg intervals!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        RawMaskAll();
        RawZero<W>(totFP, 1U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f162f32(totFP + W, totHP, static_cast<uint8_t>(G * (W / 64U)), 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        ScanInclusiveTree<W>(totFP + W, G);

        #pragma unroll(1)
        for (uint32_t seg = 0U; seg < 2U; ++seg) {
            uint32_t cnt = (seg == 0U) ? dispCnt : regRows;
            if (cnt == 0U) { continue; }
            __ubuf__ half* outP = (seg == 0U) ? dispOutHP : regOutHP;
            __ubuf__ half* inP = (seg == 0U) ? dispInHP : regInHP;
            __ubuf__ uint32_t* ownP = (seg == 0U) ? ownDispP : ownRegP;
            ComputeIntervalBatchF16<W>(outP, inP, inP, totFP, diffFP, diffHP, ownP, 0U, cnt, magic40, false);
        }

        // ==================== Wait SyncAll #2 & Write Final Outputs ====================
        wait_flag_dev(8);
        StaticFence<HardEvent::V_MTE3>();
        if (dispCnt > 0U) {
            UbToGm(outGm + static_cast<uint64_t>(d0) * W, dispOutHP, 1, static_cast<uint16_t>(dispCnt * kRowBlkT));
        }
        if (regRows > 0U) {
            UbToGm(outGm + static_cast<uint64_t>(reg0) * W, regOutHP, 1, static_cast<uint16_t>(regRows * kRowBlkT));
        }
        PipeBarrier<PIPE_ALL>();
    }

    // =========================================================================
    // Regime A (PATH 33): Ultra-Lean Direct-Mask Zero-Collision Atomic / Streaming Microkernel (C4 / U2, K=256)
    // =========================================================================
    __aicore__ inline void RunAtomic(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                     const SpmmSumTilingData& d) {
        if constexpr (!kIsHalf) {
            RunAtomicSimdF32(rowptr, col, value, mat, out, d);
            return;
        }
        if constexpr (U2_STREAM != 0) {
            const uint32_t G = GetBlockNum();
            const uint32_t shard = (d.edges + G - 1U) / G;
            const uint32_t rSave = G + 1U;
            if (G >= 8U && G <= 40U && shard <= 64U && d.rows > 2U * rSave &&
                d.rows <= 512U && ((d.rows + G - 1U) / G) <= 16U) {
                RunStreamingU2F16(rowptr, col, value, mat, out, d, G, shard);
                return;
            }
        } else if constexpr (U2_SPLIT_K == 4) {
            const uint32_t B = GetBlockNum();
            const uint32_t nShards = B >> 2;
            const uint32_t aShard = (nShards > 0U) ? ((d.edges + nShards - 1U) / nShards) : 0U;
            if (nShards >= 4U && aShard <= 200U && (B & 3U) == 0U) {
                const uint32_t g = GetBlockIdx();
                RunAtomicBareF16Impl<W / 4U>(rowptr, col, value, mat, out, d,
                                             g >> 2, aShard, (g & 3U) * (W / 4U), (g >> 2) < nShards, B);
                return;
            }
        } else if constexpr (U2_SPLIT_K == 2) {
            // 20-Core 2x8 Split-K (4 DED_ZERO + 8 shards x 2 K-halves WSub=128, shard<=251): -50% FP16 atomic collisions!
            const uint32_t B = GetBlockNum();
            const uint32_t activeC = (B >= 20U) ? 16U : (B & ~1U);
            const uint32_t nShards = activeC >> 1;
            const uint32_t aShard = (nShards > 0U) ? ((d.edges + nShards - 1U) / nShards) : 0U;
            if (nShards >= 4U && aShard <= 251U) {
                const uint32_t g = GetBlockIdx();
                RunAtomicBareF16Impl<W / 2U>(rowptr, col, value, mat, out, d,
                                             g >> 1, aShard, (g & 1U) * (W / 2U), g < activeC, activeC);
                return;
            }
        } else if constexpr (U2_SPLIT_K != 0) {
            if (GetBlockNum() >= 2U * d.rowGroups && d.producerEdges <= 128U) {
                const uint32_t g = GetBlockIdx();
                RunAtomicBareF16Impl<W / 2U>(rowptr, col, value, mat, out, d,
                                             g >> 1, d.producerEdges, (g & 1U) * (W / 2U), (g >> 1) < d.rowGroups);
                return;
            }
        } else {
            const uint32_t targetG = MinU32(GetBlockNum(), static_cast<uint32_t>(U2_TARGET_G));
            const uint32_t aShard = (d.edges + targetG - 1U) / targetG;
            if (aShard <= 128U) {
                const uint32_t g = GetBlockIdx();
                RunAtomicBareF16Impl<W>(rowptr, col, value, mat, out, d,
                                        g, aShard, 0U, g < targetG, targetG);
                return;
            }
        }
        pipe_.InitBuffer(arenaBuf_, 32U * 1024U);
        DirectFallbackF16<W>(rowptr, col, value, mat, out, d,
                             reinterpret_cast<__ubuf__ uint8_t*>(arenaBuf_.Get<uint8_t>().GetPhyAddr()));
    }

    __aicore__ inline void IssueGatherChunkH(__ubuf__ half* dstP, __gm__ const half* matGm,
                                             __ubuf__ const int32_t* idxP, __gm__ const int32_t* colGmBase,
                                             uint32_t cSk, uint32_t nxtAt, uint32_t nxtN,
                                             bool ev, uint32_t gOff, uint32_t gLen) {
        if (nxtN > gOff) {
            uint32_t gc = MinU32(gLen, nxtN - gOff);
            if constexpr (U4_GM_COL != 0) {
                GatherMatRowsGm<half, W, W>(dstP + gOff * W, matGm, colGmBase, nxtAt + gOff, gc);
            } else {
                GatherMatRows<half, W, W>(dstP + gOff * W, matGm, idxP, cSk + nxtAt + gOff, gc);
            }
            if (gOff + gc >= nxtN) {
                if (ev) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            }
        }
    }

    template <typename U, uint32_t WW, typename RowsPtrT>
    __aicore__ inline void FlushEmitBuf(__gm__ U* outGm, __ubuf__ const U* buf0P, __ubuf__ const U* buf1P,
                                        RowsPtrT emitRowsP,
                                        uint32_t& outToggle, uint32_t& emitFill,
                                        bool& outBusy0, bool& outBusy1) {
        constexpr uint16_t kBlk = static_cast<uint16_t>(WW * sizeof(U) / 32U);
        bool oEven = ((outToggle & 1U) == 0U);
        __ubuf__ const U* curP = oEven ? buf0P : buf1P;
        if (oEven) { SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2); }
        else { SetFlag<HardEvent::V_MTE3>(EVENT_ID3); WaitFlag<HardEvent::V_MTE3>(EVENT_ID3); }
        for (uint32_t m = 0U; m < emitFill; ++m) {
            UbToGm(outGm + static_cast<uint64_t>(emitRowsP[m]) * WW, curP + m * WW, 1, kBlk);
        }
        if (oEven) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); outBusy0 = true; }
        else { SetFlag<HardEvent::MTE3_V>(EVENT_ID3); outBusy1 = true; }
        ++outToggle;
        emitFill = 0U;
    }

    // =========================================================================
    // Regime B (PATH 25, FP16): 3-Buf kTile=24 Pure 2-cyc vconv+vmul+Stripe-3 + Split-Gather 12+12 + AccumEmit + DISP40 (U4, K=512)
    // =========================================================================
    __aicore__ inline void RunStreamingF16Fast(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                               const SpmmSumTilingData& d) {
        SetAtomicNone();
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint64_t magic40 = ((1ULL << 40) + shard - 1U) / shard;
        const uint32_t first = g * shard;
        const uint32_t count = (first < d.edges) ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t R = 2U * G;
        const uint32_t rSave = R + 1U;

        uint32_t d0, dispCnt, dispPerCore;
        if constexpr (U4_DISP40 != 0) {
            uint32_t baseD = rSave / G;
            uint32_t remD = rSave % G;
            d0 = g * baseD + MinU32(g, remD);
            dispCnt = baseD + (g < remD ? 1U : 0U);
            dispPerCore = baseD + (remD > 0U ? 1U : 0U);
        } else {
            const uint32_t dispCores = MinU32(8U, G);
            dispPerCore = (rSave + dispCores - 1U) / dispCores;
            d0 = MinU32(rSave, g * dispPerCore);
            uint32_t dEnd = MinU32(rSave, d0 + dispPerCore);
            dispCnt = dEnd - d0;
        }

        const uint32_t baseTot = d.rows / G;
        const uint32_t remTot = d.rows % G;
        const uint32_t myTot = baseTot + (g < remTot ? 1U : 0U);
        const uint32_t prefTot = g * baseTot + MinU32(g, remTot);
        uint32_t reg0, regRows;
        if (baseTot >= dispPerCore) {
            reg0 = rSave + (prefTot - d0);
            regRows = myTot - dispCnt;
        } else {
            const uint32_t regTotal = (d.rows > rSave) ? (d.rows - rSave) : 0U;
            const uint32_t regPerCore = (regTotal + G - 1U) / G;
            reg0 = rSave + g * regPerCore;
            uint32_t regEndFb = (reg0 < d.rows) ? MinU32(d.rows, reg0 + regPerCore) : reg0;
            regRows = (regEndFb > reg0) ? (regEndFb - reg0) : 0U;
        }

        constexpr uint32_t kTile = 32U;
        constexpr uint32_t kTileShift = 5U;
        constexpr uint32_t kTileMask = 31U;
        constexpr uint32_t kBucketCap = 32U;
        constexpr uint32_t kBucketShift = 5U;
        constexpr uint32_t kRowS = W + 64U; // 576 floats (alternating Bank0/Bank1)

        pipe_.InitBuffer(arenaBuf_, 186 * 1024);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaBuf_.Get<uint8_t>().GetPhyAddr());

        // Persistent across Phase 0 -> Pass 1 -> Pass 2 (0..2559)
        __ubuf__ uint32_t* ownDispP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 0U);         // 0..63
        __ubuf__ uint32_t* ownRegP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 64U);         // 64..1119
        __ubuf__ uint32_t* freeP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 1120U);         // 1120..1503
        __ubuf__ half* buf0P = reinterpret_cast<__ubuf__ half*>(ub + 1536U);                 // 1536..2559 (1024B)

        // Phase 0 + Pass 1 UB (dead in Pass 2)
        __ubuf__ uint32_t* zeroListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 2560U);     // 2560..2815
        __ubuf__ uint32_t* emitRowsP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 2816U);     // 2816..2879 (16 uint32)
        __ubuf__ int32_t* idxBaseP = reinterpret_cast<__ubuf__ int32_t*>(ub + 2880U);        // 2880..6079 (800 int32)
        __ubuf__ half* weightsHP = reinterpret_cast<__ubuf__ half*>(ub + 6144U);             // 6144..7807 (832 half)
        __ubuf__ float* weightsFP = reinterpret_cast<__ubuf__ float*>(ub + 7808U);           // 7808..11135 (832 float)
        __ubuf__ float* bwFP = reinterpret_cast<__ubuf__ float*>(ub + 11520U);               // 11520..12799 (mod512=256 Bank1!)
        __ubuf__ half* zeroHP = reinterpret_cast<__ubuf__ half*>(ub + 12800U);               // 12800..13823 (1024B)
        __ubuf__ float* prevFP = reinterpret_cast<__ubuf__ float*>(ub + 14080U);             // 14080..16127 (mod512=256 Bank1!)
        __ubuf__ uint32_t* tileBufP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 16128U);     // 16128..19199 (24*32 uint32)
        __ubuf__ half* h0P = reinterpret_cast<__ubuf__ half*>(ub + 19456U);                  // 19456..52223 (32KB, Bank0!)
        __ubuf__ half* h1P = reinterpret_cast<__ubuf__ half*>(ub + 52224U);                  // 52224..84991 (32KB, Bank0!)
        __ubuf__ float* pCurP = reinterpret_cast<__ubuf__ float*>(ub + 84992U);              // 84992..158719 (32*576*4=73728B, Bank0!)
        __ubuf__ float* emitFP = reinterpret_cast<__ubuf__ float*>(ub + 158976U);            // 158976..169215 (5*2KB, Bank1!)
        __ubuf__ half* outH0P = reinterpret_cast<__ubuf__ half*>(ub + 169472U);              // 169472..179711 (10*1KB, Bank0!)
        __ubuf__ half* outH1P = reinterpret_cast<__ubuf__ half*>(ub + 179712U);              // 179712..189951 (10*1KB, Bank0!)

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const int32_t* colGmBase = colGm + first;
        __gm__ const half* valGm = reinterpret_cast<__gm__ const half*>(value);
        __gm__ const half* matGm = reinterpret_cast<__gm__ const half*>(mat);
        __gm__ half* outGm = reinterpret_cast<__gm__ half*>(out);
        __gm__ float* outF32Gm = reinterpret_cast<__gm__ float*>(out);

        const uint32_t cAl = first & ~7U;
        const uint32_t cSk = first & 7U;
        const uint32_t wAl = first & ~15U;
        const uint32_t wSk = first & 15U;
        if (count > 0U) {
            if constexpr (U4_GM_COL == 0) {
                GmToUb(idxBaseP, colGm + cAl, 1, static_cast<uint16_t>((count + cSk + 7U) >> 3));
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            GmToUb(weightsHP, valGm + wAl, 1, static_cast<uint16_t>((count + wSk + 15U) >> 4));
        }
        RawMaskAll();
        half hZero = static_cast<half>(0.0f);
        vector_dup(zeroHP, hZero, static_cast<uint8_t>(W / 128U), 1, 1, 8, 0);
        RawZero<W>(prevFP, 1U);

        float fLow = (g == 0U) ? -1.0f : static_cast<float>(static_cast<int32_t>(first));
        float fHigh = static_cast<float>(static_cast<int32_t>(first + count));
        uint32_t a0 = 0U, freeCount = 0U, zeroCnt = 0U, ownRegSkew = 0U;
        uint64_t tc0 = 0ULL, tc1 = 0ULL, tc2 = 0ULL;
        bool bucketOverflow = false;

        // Phase 0: 1-shot vreducev2 rowptr scan + weights f16->f32 + Tile 0 lookahead into h0P!
        {
            __ubuf__ uint8_t* p0Ub = ub + 84992U; // overlaps pCurP only (dead in Phase 0), disjoint from h0P & h1P!
            __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(p0Ub + 0U);
            __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(p0Ub + 0U);
            __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(p0Ub + 20480U);
            __ubuf__ int32_t* ids0I = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 40960U);
            __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 61440U);
            __ubuf__ uint8_t* maskNEP = p0Ub + 64000U;
            __ubuf__ uint8_t* maskLP = p0Ub + 64768U;
            __ubuf__ uint8_t* maskRP = p0Ub + 65536U;
            __ubuf__ uint8_t* maskInP = p0Ub + 66304U;

            const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
            const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
            const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
            const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

            GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);

            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 1ULL);
            vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);

            if (count > 0U) {
                if constexpr (U4_GM_COL == 0) { WaitFlag<HardEvent::MTE2_S>(EVENT_ID0); }
                uint32_t n0Spec = MinU32(kTile, count);
                if constexpr (U4_GM_COL != 0) {
                    GatherMatRowsGm<half, W, W>(h0P, matGm, colGmBase, 0U, n0Spec);
                } else {
                    GatherMatRows<half, W, W>(h0P, matGm, idxBaseP, cSk, n0Spec);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            if (count > 0U) {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(weightsFP, weightsHP, static_cast<uint8_t>((count + wSk + 63U) >> 6), 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0I), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s322f32r(vals0P, ids0I, vRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(maskLP, vals1P, fLow, cmpRep, 1, 1, 8, 8);
            vcmpvs_le(maskRP, vals1P, fHigh, cmpRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskInP), reinterpret_cast<__ubuf__ int16_t*>(maskLP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskRP), 3, 1, 1, 1, 8, 8, 8);
            StaticFence<HardEvent::V_S>();

            __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0I);
            __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskNEP);
            __ubuf__ const uint64_t* in64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskInP);

            a0 = ids0P[0];
            if (dispCnt > 0U) {
                #pragma unroll(1)
                for (uint32_t i = 0U; i <= dispCnt; ++i) { ownDispP[i] = ids0P[d0 + i]; }
            }
            if (regRows > 0U) {
                uint32_t regAl = reg0 & ~1U;
                ownRegSkew = reg0 & 1U;
                uint32_t pairs = (regRows + ownRegSkew + 2U) >> 1;
                __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(ids0P + regAl);
                __ubuf__ uint64_t* ownReg64 = reinterpret_cast<__ubuf__ uint64_t*>(ownRegP);
                #pragma unroll(1)
                for (uint32_t k = 0U; k < pairs; ++k) { ownReg64[k] = ids64[k]; }
            }

            const uint32_t numWords64 = (d.rows + 63U) >> 6;
            #pragma unroll(1)
            for (uint32_t w = 0U; w < numWords64 && freeCount < rSave; ++w) {
                uint32_t rem = d.rows - (w << 6);
                uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                uint64_t curNE = ne64P[w] & validMask;
                uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                uint64_t fb = (~used) & validMask;
                while (fb != 0ULL && freeCount < rSave) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                    fb &= fb - 1ULL;
                    uint32_t slotId = (w << 6) + b;
                    if (slotId >= rSave) { freeP[freeCount++] = slotId; }
                }
            }
            if (freeCount >= rSave) {
                uint64_t cachedNE = (numWords64 > 0U) ? ne64P[0] : 0ULL;
                bool cachedValid = true;
                #pragma unroll(1)
                for (uint32_t w = 0U; w < numWords64; ++w) {
                    uint32_t rem = d.rows - (w << 6);
                    uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                    uint64_t curIn = in64P[w] & validMask;
                    if (curIn == 0ULL) { cachedValid = false; continue; }
                    uint64_t curNE = (cachedValid ? cachedNE : ne64P[w]) & validMask;
                    uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                    cachedNE = nxtNE;
                    cachedValid = true;
                    uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                    uint64_t eb = curIn & used;
                    while (eb != 0ULL) {
                        uint32_t b = static_cast<uint32_t>(__builtin_ctzll(eb));
                        eb &= eb - 1ULL;
                        uint32_t row = (w << 6) + b;
                        uint32_t off = ids0P[row + 1U] - first;
                        uint32_t dstRow = (row < rSave) ? freeP[row] : row;
                        if (off == 0U) {
                            if (zeroCnt < 64U) { zeroListP[zeroCnt++] = dstRow; }
                            else { bucketOverflow = true; }
                        } else {
                            uint32_t e0 = off - 1U;
                            uint32_t tIdx = e0 >> kTileShift;
                            uint32_t loc = e0 & kTileMask;
                            uint32_t cOld = GetTileCnt(tIdx, tc0, tc1, tc2);
                            if (cOld < kBucketCap) {
                                IncTileCnt(tIdx, tc0, tc1, tc2);
                                tileBufP[(tIdx << kBucketShift) + cOld] = (dstRow << 8) | loc;
                            } else {
                                bucketOverflow = true;
                            }
                        }
                    }
                }
            }
        }

        const bool owns0 = (OwnerOf(a0, magic40) == g);
        if (owns0 && a0 > 0U && freeCount >= rSave && !bucketOverflow) {
            uint32_t e0 = (a0 - first) - 1U;
            uint32_t sTile = e0 >> kTileShift;
            uint32_t sLoc = e0 & kTileMask;
            uint32_t cOld = GetTileCnt(sTile, tc0, tc1, tc2);
            if (cOld < kBucketCap) {
                IncTileCnt(sTile, tc0, tc1, tc2);
                tileBufP[(sTile << kBucketShift) + cOld] = (R << 8) | sLoc;
            } else {
                bucketOverflow = true;
            }
        }

        if (freeCount < rSave || bucketOverflow) {
            if (count > 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            PipeBarrier<PIPE_ALL>();
            DirectFallbackF16<W>(rowptr, col, value, mat, out, d, ub);
            return;
        }

        if ((owns0 && a0 == 0U) || zeroCnt > 0U) {
            StaticFence<HardEvent::V_MTE3>();
            if (owns0 && a0 == 0U) { UbToGm(outGm + static_cast<uint64_t>(R) * W, zeroHP, 1, kRowBlkT); }
            for (uint32_t i = 0U; i < zeroCnt; ++i) {
                UbToGm(outGm + static_cast<uint64_t>(zeroListP[i]) * W, zeroHP, 1, kRowBlkT);
            }
        }

        // Pass 1: 2-Buffer kTile=32 Pure 2-cyc vconv+vmul+Stripe-3 + DRIP-AFTER-V (8+8+8+8) + AccumEmit!
        if (count > 0U) {
            constexpr uint32_t kEmitBatch = 5U;
            constexpr uint32_t kEmitCap = 10U;
            constexpr uint32_t kFlushThresh = 7U;
            bool usedH0 = false, usedH1 = false;
            bool outBusy0 = false, outBusy1 = false;
            uint32_t outToggle = 0U, emitFill = 0U;

            uint32_t tileIdx = 0U;
            #pragma unroll(1)
            for (uint32_t at = 0U; at < count; at += kTile, ++tileIdx) {
                const uint32_t n = MinU32(kTile, count - at);
                const uint32_t wOff = at + wSk;
                const uint32_t wSrcAl = wOff & ~7U;
                const uint32_t wSrcSk = wOff & 7U;
                const bool even = ((tileIdx & 1U) == 0U);
                const uint32_t nextAt = at + kTile;
                const uint32_t nextN = (nextAt < count) ? MinU32(kTile, count - nextAt) : 0U;
                __ubuf__ half* hCurP = even ? h0P : h1P;
                __ubuf__ half* hNextP = even ? h1P : h0P;

                RawMaskAll();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwFP),
                      reinterpret_cast<__ubuf__ uint32_t*>(weightsFP + wSrcAl),
                      1, 8, static_cast<uint8_t>((n + wSrcSk + 7U) >> 3));

                // FEED PIPE_V FIRST before pushing any MTE2 gather (zero MTE2 FIFO backpressure on PIPE_S!)
                if (even) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                constexpr uint8_t dstRowBlk = static_cast<uint8_t>(kRowS / 8U);
                constexpr uint8_t srcRowBlk = static_cast<uint8_t>(W / 16U);
                for (uint32_t j = 0U; j < W; j += 64U) {
                    vconv_f162f32(pCurP + j, hCurP + j, static_cast<uint8_t>(n), 1, 1, dstRowBlk, srcRowBlk);
                }
                if (even) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedH0 = true; }
                else { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); usedH1 = true; }

                // Drip 1 (8 rows of next tile) while vconv executes!
                if (nextN > 0U) {
                    if (even) { if (usedH1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); usedH1 = false; } }
                    else { if (usedH0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); usedH0 = false; } }
                    IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 0U, 8U);
                }

                pipe_barrier(PIPE_V);
                RawMaskAll();
                RawMulRows<W, kRowS>(pCurP, bwFP + wSrcSk * 8U, static_cast<uint8_t>(n));
                // Drip 2 (8 rows) while vmul executes!
                IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 8U, 8U);
                pipe_barrier(PIPE_V);

                // 2-Stage Stripe-3 Prefix + PREVFUSE
                constexpr uint8_t s3Blk = static_cast<uint8_t>(3U * (kRowS / 8U));
                if (n > 1U) {
                    uint8_t rep1 = static_cast<uint8_t>((n + 1U) / 3U);
                    for (uint32_t j = 0U; j < W; j += 64U) {
                        vadd(pCurP + kRowS + j, pCurP + kRowS + j, pCurP + j, rep1, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                    }
                    if (at > 0U && n > 2U) {
                        RawAdd<W>(pCurP + 2U * kRowS, pCurP + 2U * kRowS, prevFP);
                    }
                    // Drip 3 (8 rows) while Stripe-3 wave 1 executes!
                    IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 16U, 8U);
                    pipe_barrier(PIPE_V);
                    if (n > 2U) {
                        uint8_t rep2 = static_cast<uint8_t>(n / 3U);
                        for (uint32_t j = 0U; j < W; j += 64U) {
                            vadd(pCurP + 2U * kRowS + j, pCurP + 2U * kRowS + j, pCurP + kRowS + j, rep2, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                        }
                        pipe_barrier(PIPE_V);
                    }
                }
                // Drip 4 (final 8 rows) while Stripe-3 tree executes!
                IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 24U, 8U);

                uint32_t fullS = n / 3U;
                if (fullS > 1U) {
                    #pragma unroll(1)
                    for (uint32_t step = 1U; step < fullS; step <<= 1U) {
                        #pragma unroll(1)
                        for (uint32_t base = 0U; base + step < fullS; base += (step << 1U)) {
                            uint32_t srcIdx = (base + step) * 3U - 1U;
                            uint32_t hi = MinU32(base + (step << 1U), fullS);
                            #pragma unroll(1)
                            for (uint32_t ds = base + step; ds < hi; ++ds) {
                                uint32_t dstIdx = ds * 3U + 2U;
                                RawAdd<W>(pCurP + dstIdx * kRowS, pCurP + dstIdx * kRowS, pCurP + srcIdx * kRowS);
                            }
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                // O(1) 1-Hop Stripe-3 Emit into Accumulating Ping-Pong Buffer!
                uint32_t tCnt = GetTileCnt(tileIdx, tc0, tc1, tc2);
                if (tCnt > 0U) {
                    __ubuf__ const uint32_t* bPtr = tileBufP + (tileIdx << kBucketShift);
                    uint32_t base = 0U;
                    #pragma unroll(1)
                    while (base < tCnt) {
                        uint32_t bCnt = MinU32(MinU32(kEmitBatch, kEmitCap - emitFill), tCnt - base);
                        RawMaskAll();
                        #pragma unroll(1)
                        for (uint32_t m = 0U; m < bCnt; ++m) {
                            uint32_t pk = bPtr[base + m];
                            emitRowsP[emitFill + m] = pk >> 8;
                            uint32_t loc = pk & 0xFFU;
                            uint32_t s = (loc * 11U) >> 5;
                            uint32_t r = loc - s * 3U;
                            if (r == 2U) {
                                RawCopy<W>(emitFP + m * W, pCurP + loc * kRowS);
                            } else if (s == 0U) {
                                if (at > 0U) { RawAdd<W>(emitFP + m * W, prevFP, pCurP + loc * kRowS); }
                                else { RawCopy<W>(emitFP + m * W, pCurP + loc * kRowS); }
                            } else {
                                RawAdd<W>(emitFP + m * W, pCurP + (s * 3U - 1U) * kRowS, pCurP + loc * kRowS);
                            }
                        }
                        pipe_barrier(PIPE_V);
                        bool oEven = ((outToggle & 1U) == 0U);
                        __ubuf__ half* curHP = oEven ? outH0P : outH1P;
                        if (emitFill == 0U) {
                            if (oEven) { if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); outBusy0 = false; } }
                            else { if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); outBusy1 = false; } }
                        }
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vconv_f322f16r(curHP + emitFill * W, emitFP, static_cast<uint8_t>(bCnt * (W / 64U)), 1, 1, 4, 8);
                        emitFill += bCnt;
                        base += bCnt;
                        if (emitFill >= kFlushThresh) {
                            FlushEmitBuf<half, W>(outGm, outH0P, outH1P, emitRowsP, outToggle, emitFill, outBusy0, outBusy1);
                        }
                        if (base < tCnt) { pipe_barrier(PIPE_V); }
                    }
                }

                RawMaskAll();
                uint32_t remTail = n - fullS * 3U;
                if (remTail == 0U) {
                    RawCopy<W>(prevFP, pCurP + (n - 1U) * kRowS);
                } else if (fullS == 0U) {
                    if (at > 0U) { RawAdd<W>(prevFP, prevFP, pCurP + (n - 1U) * kRowS); }
                    else { RawCopy<W>(prevFP, pCurP + (n - 1U) * kRowS); }
                } else {
                    RawAdd<W>(prevFP, pCurP + (fullS * 3U - 1U) * kRowS, pCurP + (n - 1U) * kRowS);
                }
            }
            if (emitFill > 0U) {
                FlushEmitBuf<half, W>(outGm, outH0P, outH1P, emitRowsP, outToggle, emitFill, outBusy0, outBusy1);
            }
            if (usedH0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            if (usedH1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
            if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
            if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }
        }

        StaticFence<HardEvent::V_MTE3>();
        UbToGm(outF32Gm + static_cast<uint64_t>(g) * W, prevFP, 1, kRowBlkF32);

        // ==================== SyncAll #1 ====================
        if constexpr (U4_SPLIT_SYNC != 0) {
            PipeBarrier<PIPE_MTE3>();
            ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
            wait_flag_dev(14);
        } else {
            SyncAll<true>();
        }

        // Pass 2: Bank1 totP + DISP40 + Zero-Stall inH1P reg0 Lookahead + 3-Barrier ComputeIntervalBatchF16!
        constexpr uint32_t kTotOff = 2816U;     // mod512=256 Bank1!
        constexpr uint32_t kP2Base = 87040U;    // mod512=0 Bank0!
        constexpr uint32_t kB = 14U;
        __ubuf__ float* totP = reinterpret_cast<__ubuf__ float*>(ub + kTotOff);
        __ubuf__ half* inH0P = reinterpret_cast<__ubuf__ half*>(ub + kP2Base);
        __ubuf__ half* inH1P = reinterpret_cast<__ubuf__ half*>(ub + kP2Base + (kB + 1U) * W * 2U);
        outH0P = reinterpret_cast<__ubuf__ half*>(ub + 118016U);   // Bank1
        outH1P = reinterpret_cast<__ubuf__ half*>(ub + 132352U);   // Bank1
        __ubuf__ float* diffFP = reinterpret_cast<__ubuf__ float*>(ub + 146944U); // Bank0
        __ubuf__ half* diffHP = reinterpret_cast<__ubuf__ half*>(ub + 175616U);   // Bank0

        GmToUb(totP + W, outF32Gm, 1, static_cast<uint16_t>(G * kRowBlkF32));
        if (dispCnt > 0U) {
            if (d0 == 0U) { GmToUb(inH0P, outGm + static_cast<uint64_t>(R) * W, 1, kRowBlkT); }
            else { GmToUb(inH0P, outGm + static_cast<uint64_t>(freeP[d0 - 1U]) * W, 1, kRowBlkT); }
            for (uint32_t i = 0U; i < dispCnt; ++i) {
                GmToUb(inH0P + (i + 1U) * W, outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, 1, kRowBlkT);
            }
        }
        if (regRows > 0U) {
            if (reg0 == rSave) { GmToUb(buf0P, outGm + static_cast<uint64_t>(freeP[rSave - 1U]) * W, 1, kRowBlkT); }
            else { GmToUb(buf0P, outGm + static_cast<uint64_t>(reg0 - 1U) * W, 1, kRowBlkT); }
        }

        // ==================== SyncAll #2 (Split-Phase FFTS flag 8) ====================
        bool sync2Done = false;
        if constexpr (U4_SPLIT_SYNC != 0) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            PipeBarrier<PIPE_MTE2>();
            ffts_cross_core_sync(PIPE_MTE2, 0x0801);
        } else {
            StaticFence<HardEvent::MTE2_V>();
            SyncAll<true>();
            sync2Done = true;
        }

        if (dispCnt == 0U && regRows == 0U) {
            if constexpr (U4_SPLIT_SYNC != 0) { wait_flag_dev(8); }
            PipeBarrier<PIPE_ALL>();
            return;
        }

        // Overlap reg0 batch 0 read with ScanRowsRaw(totP) & disp! Uses inH1P if dispCnt>0, inH0P if dispCnt==0!
        if (regRows > 0U) {
            uint32_t n0 = MinU32(kB, regRows);
            if (dispCnt > 0U) {
                GmToUb(inH1P + W, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkT));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                GmToUb(inH0P + W, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkT));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
        }
        if constexpr (U4_SPLIT_SYNC != 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        }
        RawMaskAll();
        RawZero<W>(totP, 1U);
        ScanRowsRaw<W>(totP + W, G);

        bool usedIn0 = false, usedIn1 = false, usedOut0 = false, usedOut1 = false;
        if (regRows > 0U) {
            __ubuf__ half* regInitP = (dispCnt > 0U) ? inH1P : inH0P;
            RawMaskAll();
            vadds(regInitP, buf0P, hZero, static_cast<uint8_t>(W / 128U), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        const uint32_t regParity = (dispCnt > 0U) ? 1U : 0U;
        int32_t bIdx = (dispCnt > 0U) ? -1 : 0;
        uint32_t b = 0U;
        #pragma unroll(1)
        while (bIdx < 0 || b < regRows) {
            const bool isDisp = (bIdx < 0);
            const bool even = isDisp ? true : (((static_cast<uint32_t>(bIdx) + regParity) & 1U) == 0U);
            const uint32_t n = isDisp ? dispCnt : MinU32(kB, regRows - b);
            __ubuf__ half* inCurP = even ? inH0P : inH1P;
            __ubuf__ half* inNextP = even ? inH1P : inH0P;
            __ubuf__ half* outCurP = even ? outH0P : outH1P;
            const uint32_t nextB = isDisp ? 0U : (b + kB);
            const bool hasNext = (!isDisp) && (nextB < regRows);

            if (hasNext) {
                if (even) { if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = false; } }
                else { if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = false; } }
                uint32_t nextN = MinU32(kB, regRows - nextB);
                GmToUb(inNextP + W, outGm + static_cast<uint64_t>(reg0 + nextB) * W, 1, static_cast<uint16_t>(nextN * kRowBlkT));
                if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            }

            if (!isDisp) {
                if (even) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = false; }
                } else {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = false; }
                }
            }

            ComputeIntervalBatchF16<W>(outCurP, inCurP, inNextP, totP, diffFP, diffHP,
                                       isDisp ? ownDispP : (ownRegP + ownRegSkew),
                                       isDisp ? 0U : b, n, magic40, hasNext);

            if constexpr (U4_SPLIT_SYNC != 0) {
                if (!sync2Done) {
                    wait_flag_dev(8);
                    sync2Done = true;
                }
            }

            if (isDisp) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = true;
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                UbToGm(outGm + static_cast<uint64_t>(d0) * W, outH0P, 1, static_cast<uint16_t>(dispCnt * kRowBlkT));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = true;
                bIdx = 0;
            } else {
                if (even) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = true;
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, outH0P, 1, static_cast<uint16_t>(n * kRowBlkT));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = true;
                } else {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = true;
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, outH1P, 1, static_cast<uint16_t>(n * kRowBlkT));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = true;
                }
                b += kB;
                ++bIdx;
            }
        }
        if constexpr (U4_SPLIT_SYNC != 0) { if (!sync2Done) { wait_flag_dev(8); } }
        if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
        if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
        if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); }
        if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        PipeBarrier<PIPE_ALL>();
    }

    // =========================================================================
    // Regime B (PATH 25, FP32): Lean Bare CCE Fused Stripe-3 vmadd + UB weights + Split-Sync + GlobalPref (C6, K=512)
    // =========================================================================
    template <uint32_t S>
    __aicore__ inline void IssueGatherChunkF32(__ubuf__ float* dstP, __gm__ const float* matGm,
                                               __ubuf__ const int32_t* idxBaseP, __gm__ const int32_t* colGmBase,
                                               uint32_t cSk, uint32_t nxtAt, uint32_t nxtN,
                                               bool ev, uint32_t gOff, uint32_t gLen) {
        if (nxtN > gOff) {
            uint32_t gc = MinU32(gLen, nxtN - gOff);
            if constexpr (C6_GM_COL != 0) {
                GatherMatRowsGm<float, W, S, W>(dstP + gOff * S, matGm, colGmBase, nxtAt + gOff, gc);
            } else {
                GatherMatRows<float, W, S, W>(dstP + gOff * S, matGm, idxBaseP, cSk + nxtAt + gOff, gc);
            }
            if (gOff + gc >= nxtN) {
                if (ev) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            }
        }
    }

    __aicore__ inline void RunStreamingF32Fast(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                               const SpmmSumTilingData& d) {
        SetAtomicNone();
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint64_t magic40 = ((1ULL << 40) + shard - 1U) / shard;
        const uint32_t first = g * shard;
        const uint32_t count = (first < d.edges) ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t R = G;
        const uint32_t rSave = R + 1U;

        uint32_t d0, dispCnt, dispPerCore;
        if constexpr (C6_DISP40 != 0) {
            uint32_t baseD = rSave / G;
            uint32_t remD = rSave % G;
            d0 = g * baseD + MinU32(g, remD);
            dispCnt = baseD + (g < remD ? 1U : 0U);
            dispPerCore = baseD + (remD > 0U ? 1U : 0U);
        } else {
            const uint32_t dispCores = MinU32(8U, G);
            dispPerCore = (rSave + dispCores - 1U) / dispCores;
            d0 = MinU32(rSave, g * dispPerCore);
            uint32_t dEnd = MinU32(rSave, d0 + dispPerCore);
            dispCnt = dEnd - d0;
        }

        const uint32_t baseTot = d.rows / G;
        const uint32_t remTot = d.rows % G;
        const uint32_t myTot = baseTot + (g < remTot ? 1U : 0U);
        const uint32_t prefTot = g * baseTot + MinU32(g, remTot);
        uint32_t reg0, regRows;
        if (baseTot >= dispPerCore) {
            reg0 = rSave + (prefTot - d0);
            regRows = myTot - dispCnt;
        } else {
            const uint32_t regTotal = (d.rows > rSave) ? (d.rows - rSave) : 0U;
            const uint32_t regPerCore = (regTotal + G - 1U) / G;
            reg0 = rSave + g * regPerCore;
            uint32_t regEndFb = (reg0 < d.rows) ? MinU32(d.rows, reg0 + regPerCore) : reg0;
            regRows = (regEndFb > reg0) ? (regEndFb - reg0) : 0U;
        }

        // 3-Buffer kTile=16 Pure 2-cyc vmul+Stripe-3 + DRIP-AFTER-V (4+4+4+4) + 1-site AccumEmit!
        constexpr uint32_t kTile = 16U;
        constexpr uint32_t kTileShift = 4U;
        constexpr uint32_t kTileMask = 15U;
        constexpr uint32_t kBucketCap = 16U;
        constexpr uint32_t kBucketShift = 4U;
        constexpr uint32_t kRowS = W + 64U; // 576 floats (mod512=256 alternating Bank0/Bank1)

        pipe_.InitBuffer(arenaBuf_, 186 * 1024);
        auto arenaU8 = arenaBuf_.Get<uint8_t>();
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaU8.GetPhyAddr());

        // Persistent across Phase 0 -> Pass 1 -> Pass 2 (0..3583)
        __ubuf__ uint32_t* ownDispP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 0U);         // 0..63
        __ubuf__ uint32_t* ownRegP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 64U);         // 64..1119
        __ubuf__ uint32_t* freeP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 1120U);         // 1120..1503
        __ubuf__ float* buf0P = reinterpret_cast<__ubuf__ float*>(ub + 1536U);               // 1536..3583 (2KB)

        // Phase 0 + Pass 1 UB (dead in Pass 2)
        __ubuf__ uint32_t* zeroListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 3584U);     // 3584..3839 (256B)
        __ubuf__ uint64_t* tcArr64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 3840U);       // 3840..3887 (48B)
        __ubuf__ uint8_t* tcArr = reinterpret_cast<__ubuf__ uint8_t*>(ub + 3840U);
        __ubuf__ uint32_t* emitRowsP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 3904U);     // 3904..3967 (16 uint32)
        __ubuf__ int32_t* idxBaseP = reinterpret_cast<__ubuf__ int32_t*>(ub + 4096U);        // 4096..7295 (800 int32)
        __ubuf__ float* weightsFP = reinterpret_cast<__ubuf__ float*>(ub + 7296U);           // 7296..10495 (800 float)
        __ubuf__ float* bwFP = reinterpret_cast<__ubuf__ float*>(ub + 10496U);               // 10496..11775 (mod512=256 Bank1!)
        __ubuf__ float* prevP = reinterpret_cast<__ubuf__ float*>(ub + 12032U);              // 12032..14079 (mod512=256 Bank1!)
        __ubuf__ float* zeroP = reinterpret_cast<__ubuf__ float*>(ub + 14080U);              // 14080..16127 (2KB)
        __ubuf__ uint32_t* tileBufP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 16128U);     // 16128..19199 (48*16 uint32)
        __ubuf__ float* tile0P = reinterpret_cast<__ubuf__ float*>(ub + 19456U);             // 19456..56319 (36864B, Bank0!)
        __ubuf__ float* tile1P = reinterpret_cast<__ubuf__ float*>(ub + 56320U);             // 56320..93183 (36864B, Bank0!)
        __ubuf__ float* tile2P = reinterpret_cast<__ubuf__ float*>(ub + 93184U);             // 93184..130047 (36864B, Bank0!)
        __ubuf__ float* emit0P = reinterpret_cast<__ubuf__ float*>(ub + 130304U);            // 130304..150783 (10*2KB, Bank1!)
        __ubuf__ float* emit1P = reinterpret_cast<__ubuf__ float*>(ub + 150784U);            // 150784..171263 (10*2KB, Bank1!)

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const int32_t* colGmBase = colGm + first;
        __gm__ const float* valGm = reinterpret_cast<__gm__ const float*>(value);
        __gm__ const float* matGm = reinterpret_cast<__gm__ const float*>(mat);
        __gm__ float* outGm = reinterpret_cast<__gm__ float*>(out);

        const uint32_t cAl = first & ~7U;
        const uint32_t cSk = first & 7U;
        const uint32_t wAl = first & ~7U;
        const uint32_t wSk = first & 7U;
        if (count > 0U) {
            if constexpr (C6_GM_COL == 0) {
                GmToUb(idxBaseP, colGm + cAl, 1, static_cast<uint16_t>((count + cSk + 7U) >> 3));
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
            GmToUb(weightsFP, valGm + wAl, 1, static_cast<uint16_t>((count + wSk + 7U) >> 3));
        }

        RawMaskAll();
        RawZero<W>(zeroP, 1U);
        RawZero<W>(prevP, 1U);
        #pragma unroll(1)
        for (uint32_t i = 0U; i < 6U; ++i) { tcArr64[i] = 0ULL; }

        float fLow = (g == 0U) ? -1.0f : static_cast<float>(static_cast<int32_t>(first));
        float fHigh = static_cast<float>(static_cast<int32_t>(first + count));
        uint32_t a0 = 0U, freeCount = 0U, zeroCnt = 0U, ownRegSkew = 0U;
        bool bucketOverflow = false;

        // Phase 0: 1-shot vreducev2 rowptr scan + Tile 0 & Tile 1 lookahead into tile0P & tile1P!
        {
            __ubuf__ uint8_t* p0Ub = ub + 93184U; // overlaps tile2P/emit only (dead in Phase 0), disjoint from tile0P & tile1P!
            __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(p0Ub + 0U);
            __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(p0Ub + 0U);
            __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(p0Ub + 20480U);
            __ubuf__ int32_t* ids0I = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 40960U);
            __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 61440U);
            __ubuf__ uint8_t* maskNEP = p0Ub + 64000U;
            __ubuf__ uint8_t* maskLP = p0Ub + 64768U;
            __ubuf__ uint8_t* maskRP = p0Ub + 65536U;
            __ubuf__ uint8_t* maskInP = p0Ub + 66304U;

            const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
            const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
            const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
            const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

            GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);

            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 1ULL);
            vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);

            if (count > 0U) {
                if constexpr (C6_GM_COL == 0) { WaitFlag<HardEvent::MTE2_S>(EVENT_ID0); }
                uint32_t n0Spec = MinU32(kTile, count);
                if constexpr (C6_GM_COL != 0) {
                    GatherMatRowsGm<float, W, kRowS, W>(tile0P, matGm, colGmBase, 0U, n0Spec);
                } else {
                    GatherMatRows<float, W, kRowS, W>(tile0P, matGm, idxBaseP, cSk, n0Spec);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0I), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s322f32r(vals0P, ids0I, vRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(maskLP, vals1P, fLow, cmpRep, 1, 1, 8, 8);
            vcmpvs_le(maskRP, vals1P, fHigh, cmpRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskInP), reinterpret_cast<__ubuf__ int16_t*>(maskLP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskRP), 3, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);

            if (count > kTile) {
                uint32_t n1Spec = MinU32(kTile, count - kTile);
                if constexpr (C6_GM_COL != 0) {
                    GatherMatRowsGm<float, W, kRowS, W>(tile1P, matGm, colGmBase, kTile, n1Spec);
                } else {
                    GatherMatRows<float, W, kRowS, W>(tile1P, matGm, idxBaseP, cSk + kTile, n1Spec);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0I);
            __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskNEP);
            __ubuf__ const uint64_t* in64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskInP);

            a0 = ids0P[0];
            if (dispCnt > 0U) {
                #pragma unroll(1)
                for (uint32_t i = 0U; i <= dispCnt; ++i) { ownDispP[i] = ids0P[d0 + i]; }
            }
            if (regRows > 0U) {
                uint32_t regAl = reg0 & ~1U;
                ownRegSkew = reg0 & 1U;
                uint32_t pairs = (regRows + ownRegSkew + 2U) >> 1;
                __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(ids0P + regAl);
                __ubuf__ uint64_t* ownReg64 = reinterpret_cast<__ubuf__ uint64_t*>(ownRegP);
                #pragma unroll(1)
                for (uint32_t k = 0U; k < pairs; ++k) { ownReg64[k] = ids64[k]; }
            }

            const uint32_t numWords64 = (d.rows + 63U) >> 6;
            #pragma unroll(1)
            for (uint32_t w = 0U; w < numWords64 && freeCount < rSave; ++w) {
                uint32_t rem = d.rows - (w << 6);
                uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                uint64_t curNE = ne64P[w] & validMask;
                uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                uint64_t fb = (~used) & validMask;
                while (fb != 0ULL && freeCount < rSave) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                    fb &= fb - 1ULL;
                    uint32_t slotId = (w << 6) + b;
                    if (slotId >= rSave) { freeP[freeCount++] = slotId; }
                }
            }
            if (freeCount >= rSave) {
                uint64_t cachedNE = (numWords64 > 0U) ? ne64P[0] : 0ULL;
                bool cachedValid = true;
                #pragma unroll(1)
                for (uint32_t w = 0U; w < numWords64; ++w) {
                    uint32_t rem = d.rows - (w << 6);
                    uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                    uint64_t curIn = in64P[w] & validMask;
                    if (curIn == 0ULL) { cachedValid = false; continue; }
                    uint64_t curNE = (cachedValid ? cachedNE : ne64P[w]) & validMask;
                    uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                    cachedNE = nxtNE;
                    cachedValid = true;
                    uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                    uint64_t eb = curIn & used;
                    while (eb != 0ULL) {
                        uint32_t b = static_cast<uint32_t>(__builtin_ctzll(eb));
                        eb &= eb - 1ULL;
                        uint32_t row = (w << 6) + b;
                        uint32_t off = ids0P[row + 1U] - first;
                        uint32_t dstRow = (row < rSave) ? freeP[row] : row;
                        if (off == 0U) {
                            if (zeroCnt < 64U) { zeroListP[zeroCnt++] = dstRow; }
                            else { bucketOverflow = true; }
                        } else {
                            uint32_t e0 = off - 1U;
                            uint32_t tIdx = e0 >> kTileShift;
                            uint32_t loc = e0 & kTileMask;
                            uint32_t cOld = tcArr[tIdx];
                            if (cOld < kBucketCap) {
                                tcArr[tIdx] = static_cast<uint8_t>(cOld + 1U);
                                tileBufP[(tIdx << kBucketShift) + cOld] = (dstRow << 8) | loc;
                            } else {
                                bucketOverflow = true;
                            }
                        }
                    }
                }
            }
        }

        const bool owns0 = (OwnerOf(a0, magic40) == g);
        if (owns0 && a0 > 0U && freeCount >= rSave && !bucketOverflow) {
            uint32_t e0 = (a0 - first) - 1U;
            uint32_t sTile = e0 >> kTileShift;
            uint32_t sLoc = e0 & kTileMask;
            uint32_t cOld = tcArr[sTile];
            if (cOld < kBucketCap) {
                tcArr[sTile] = static_cast<uint8_t>(cOld + 1U);
                tileBufP[(sTile << kBucketShift) + cOld] = (R << 8) | sLoc;
            } else {
                bucketOverflow = true;
            }
        }

        if (freeCount < rSave || bucketOverflow) {
            if (count > 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            if (count > kTile) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            PipeBarrier<PIPE_ALL>();
            DirectFallback<float, W>(rowptr, col, value, mat, out, d, arenaU8);
            return;
        }

        if ((owns0 && a0 == 0U) || zeroCnt > 0U) {
            StaticFence<HardEvent::V_MTE3>();
            if (owns0 && a0 == 0U) { UbToGm(outGm + static_cast<uint64_t>(R) * W, zeroP, 1, kRowBlkF32); }
            for (uint32_t i = 0U; i < zeroCnt; ++i) {
                UbToGm(outGm + static_cast<uint64_t>(zeroListP[i]) * W, zeroP, 1, kRowBlkF32);
            }
        }

        // Pass 1: 3-Buffer kTile=16 Pure 2-cyc vmul+Stripe-3 + DRIP-AFTER-V (4+4+4+4) + AccumEmit!
        if (count > 0U) {
            constexpr uint32_t kEmitCap = 10U;
            constexpr uint32_t kFlushThresh = 7U;
            bool used0 = false, used1 = false, used2 = false;
            bool emitBusy0 = false, emitBusy1 = false;
            uint32_t emitToggle = 0U, emitFill = 0U;
            uint32_t curS = 0U, nxt2S = 2U;

            uint32_t tileIdx = 0U;
            #pragma unroll(1)
            for (uint32_t at = 0U; at < count; at += kTile, ++tileIdx) {
                const uint32_t n = MinU32(kTile, count - at);
                const uint32_t wOff = at + wSk;
                const uint32_t wSrcAl = wOff & ~7U;
                const uint32_t wSrcSk = wOff & 7U;
                const uint32_t nxt2At = at + 2U * kTile;
                const uint32_t nxt2N = (nxt2At < count) ? MinU32(kTile, count - nxt2At) : 0U;
                __ubuf__ float* pN2P = (nxt2S == 0U) ? tile0P : ((nxt2S == 1U) ? tile1P : tile2P);

                RawMaskAll();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwFP),
                      reinterpret_cast<__ubuf__ uint32_t*>(weightsFP + wSrcAl),
                      1, 8, static_cast<uint8_t>((n + wSrcSk + 7U) >> 3));

                // FEED PIPE_V FIRST (vmul) before issuing ANY tile+2 MTE2 gather -> ZERO MTE2 queue stall on PIPE_S!
                WaitFlagSlot3<HardEvent::MTE2_V>(curS);
                __ubuf__ float* pCurP = (curS == 0U) ? tile0P : ((curS == 1U) ? tile1P : tile2P);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                constexpr uint8_t rowBlk = static_cast<uint8_t>(kRowS / 8U);
                for (uint32_t j = 0U; j < W; j += 64U) {
                    vmul(pCurP + j, pCurP + j, bwFP + wSrcSk * 8U, static_cast<uint8_t>(n), 1, 1, 0, rowBlk, rowBlk, 1);
                }

                // Drip 1 (rows 0..3 of tile+2) while vmul runs!
                if (nxt2N > 0U) {
                    bool& uFlag = (nxt2S == 0U) ? used0 : ((nxt2S == 1U) ? used1 : used2);
                    if (uFlag) { WaitFlagSlot3<HardEvent::V_MTE2>(nxt2S); uFlag = false; }
                    uint32_t gc = MinU32(4U, nxt2N);
                    GatherMatRows<float, W, kRowS, W>(pN2P, matGm, idxBaseP, cSk + nxt2At, gc);
                    if (nxt2N <= 4U) { SetFlagSlot3<HardEvent::MTE2_V>(nxt2S); }
                }
                pipe_barrier(PIPE_V);

                constexpr uint8_t s3Blk = static_cast<uint8_t>(3U * (kRowS / 8U));
                if (n > 1U) {
                    uint8_t rep1 = static_cast<uint8_t>((n + 1U) / 3U);
                    for (uint32_t j = 0U; j < W; j += 64U) {
                        vadd(pCurP + kRowS + j, pCurP + kRowS + j, pCurP + j, rep1, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                    }
                    if (at > 0U && n > 2U) {
                        RawAdd<W>(pCurP + 2U * kRowS, pCurP + 2U * kRowS, prevP);
                    }
                    // Drip 2 (rows 4..7 of tile+2) while Stripe-3 wave 1 runs!
                    if (nxt2N > 4U) {
                        uint32_t gc = MinU32(4U, nxt2N - 4U);
                        GatherMatRows<float, W, kRowS, W>(pN2P + 4U * kRowS, matGm, idxBaseP, cSk + nxt2At + 4U, gc);
                        if (nxt2N <= 8U) { SetFlagSlot3<HardEvent::MTE2_V>(nxt2S); }
                    }
                    pipe_barrier(PIPE_V);
                    if (n > 2U) {
                        uint8_t rep2 = static_cast<uint8_t>(n / 3U);
                        for (uint32_t j = 0U; j < W; j += 64U) {
                            vadd(pCurP + 2U * kRowS + j, pCurP + 2U * kRowS + j, pCurP + kRowS + j, rep2, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                        }
                        // Drip 3 (rows 8..11 of tile+2) while Stripe-3 wave 2 runs!
                        if (nxt2N > 8U) {
                            uint32_t gc = MinU32(4U, nxt2N - 8U);
                            GatherMatRows<float, W, kRowS, W>(pN2P + 8U * kRowS, matGm, idxBaseP, cSk + nxt2At + 8U, gc);
                            if (nxt2N <= 12U) { SetFlagSlot3<HardEvent::MTE2_V>(nxt2S); }
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                uint32_t fullS = n / 3U;
                if (fullS > 1U) {
                    RawAdd<W>(pCurP + 5U * kRowS, pCurP + 5U * kRowS, pCurP + 2U * kRowS);
                    if (fullS > 3U) { RawAdd<W>(pCurP + 11U * kRowS, pCurP + 11U * kRowS, pCurP + 8U * kRowS); }
                    // Drip 4 (rows 12..15 of tile+2) while 5-Add Tree runs!
                    if (nxt2N > 12U) {
                        GatherMatRows<float, W, kRowS, W>(pN2P + 12U * kRowS, matGm, idxBaseP, cSk + nxt2At + 12U, nxt2N - 12U);
                        SetFlagSlot3<HardEvent::MTE2_V>(nxt2S);
                    }
                    pipe_barrier(PIPE_V);
                    if (fullS > 2U) {
                        RawAdd<W>(pCurP + 8U * kRowS, pCurP + 8U * kRowS, pCurP + 5U * kRowS);
                        if (fullS > 3U) { RawAdd<W>(pCurP + 11U * kRowS, pCurP + 11U * kRowS, pCurP + 5U * kRowS); }
                        pipe_barrier(PIPE_V);
                    }
                    if (fullS > 4U) {
                        RawAdd<W>(pCurP + 14U * kRowS, pCurP + 14U * kRowS, pCurP + 11U * kRowS);
                        pipe_barrier(PIPE_V);
                    }
                }

                // O(1) 1-Hop Stripe-3 Emit into Accumulating Ping-Pong Buffer!
                uint32_t tCnt = tcArr[tileIdx];
                if (tCnt > 0U) {
                    __ubuf__ const uint32_t* bPtr = tileBufP + (tileIdx << kBucketShift);
                    uint32_t base = 0U;
                    #pragma unroll(1)
                    while (base < tCnt) {
                        uint32_t bCnt = MinU32(kEmitCap - emitFill, tCnt - base);
                        bool eEven = ((emitToggle & 1U) == 0U);
                        __ubuf__ float* curEP = eEven ? emit0P : emit1P;
                        if (emitFill == 0U) {
                            if (eEven) { if (emitBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); emitBusy0 = false; } }
                            else { if (emitBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); emitBusy1 = false; } }
                        }
                        RawMaskAll();
                        #pragma unroll(1)
                        for (uint32_t m = 0U; m < bCnt; ++m) {
                            uint32_t pk = bPtr[base + m];
                            emitRowsP[emitFill + m] = pk >> 8;
                            uint32_t loc = pk & 0xFFU;
                            uint32_t s = (loc * 11U) >> 5;
                            uint32_t r = loc - s * 3U;
                            __ubuf__ float* dst = curEP + (emitFill + m) * W;
                            if (r == 2U) {
                                RawCopy<W>(dst, pCurP + loc * kRowS);
                            } else if (s == 0U) {
                                if (at > 0U) { RawAdd<W>(dst, prevP, pCurP + loc * kRowS); }
                                else { RawCopy<W>(dst, pCurP + loc * kRowS); }
                            } else {
                                RawAdd<W>(dst, pCurP + (s * 3U - 1U) * kRowS, pCurP + loc * kRowS);
                            }
                        }
                        emitFill += bCnt;
                        base += bCnt;
                        if (emitFill >= kFlushThresh) {
                            FlushEmitBuf<float, W>(outGm, emit0P, emit1P, emitRowsP, emitToggle, emitFill, emitBusy0, emitBusy1);
                        }
                    }
                    pipe_barrier(PIPE_V);
                }

                RawMaskAll();
                uint32_t remTail = n - fullS * 3U;
                if (remTail == 0U) {
                    RawCopy<W>(prevP, pCurP + (n - 1U) * kRowS);
                } else if (fullS == 0U) {
                    if (at > 0U) { RawAdd<W>(prevP, prevP, pCurP + (n - 1U) * kRowS); }
                    else { RawCopy<W>(prevP, pCurP + (n - 1U) * kRowS); }
                } else {
                    RawAdd<W>(prevP, pCurP + (fullS * 3U - 1U) * kRowS, pCurP + (n - 1U) * kRowS);
                }
                SetFlagSlot3<HardEvent::V_MTE2>(curS);
                if (curS == 0U) { used0 = true; }
                else if (curS == 1U) { used1 = true; }
                else { used2 = true; }
                curS = (curS == 2U) ? 0U : (curS + 1U);
                nxt2S = (nxt2S == 2U) ? 0U : (nxt2S + 1U);
            }
            if (emitFill > 0U) {
                FlushEmitBuf<float, W>(outGm, emit0P, emit1P, emitRowsP, emitToggle, emitFill, emitBusy0, emitBusy1);
            }
            if (used0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            if (used1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
            if (used2) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID4); }
            if (emitBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
            if (emitBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }
        }

        StaticFence<HardEvent::V_MTE3>();
        UbToGm(outGm + static_cast<uint64_t>(g) * W, prevP, 1, kRowBlkF32);

        // ==================== SyncAll #1 ====================
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        wait_flag_dev(14);

        // Pass 2: Bank1 totP + DISP40 + Zero-Stall in1P reg0 Lookahead + GlobalPref<SkipUnused=true>!
        constexpr uint32_t kTotOff = 3840U;   // mod512=256 Bank1!
        constexpr uint32_t kP2Base = 88064U;  // mod512=0 Bank0!
        constexpr uint32_t kB = 11U;
        __ubuf__ float* totP = reinterpret_cast<__ubuf__ float*>(ub + kTotOff);
        __ubuf__ float* in0P = reinterpret_cast<__ubuf__ float*>(ub + kP2Base);
        __ubuf__ float* in1P = reinterpret_cast<__ubuf__ float*>(ub + kP2Base + (kB + 1U) * W * 4U);
        __ubuf__ float* out0P = reinterpret_cast<__ubuf__ float*>(ub + 137472U); // Bank1
        __ubuf__ float* out1P = reinterpret_cast<__ubuf__ float*>(ub + 160000U); // Bank1

        GmToUb(totP + W, outGm, 1, static_cast<uint16_t>(G * kRowBlkF32));
        if (dispCnt > 0U) {
            if (d0 == 0U) { GmToUb(in0P, outGm + static_cast<uint64_t>(R) * W, 1, kRowBlkF32); }
            else { GmToUb(in0P, outGm + static_cast<uint64_t>(freeP[d0 - 1U]) * W, 1, kRowBlkF32); }
            for (uint32_t i = 0U; i < dispCnt; ++i) {
                GmToUb(in0P + (i + 1U) * W, outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, 1, kRowBlkF32);
            }
        }
        if (regRows > 0U) {
            if (reg0 == rSave) { GmToUb(buf0P, outGm + static_cast<uint64_t>(freeP[rSave - 1U]) * W, 1, kRowBlkF32); }
            else { GmToUb(buf0P, outGm + static_cast<uint64_t>(reg0 - 1U) * W, 1, kRowBlkF32); }
        }

        // ==================== SyncAll #2 (Split-Phase FFTS flag 8) ====================
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        if (dispCnt == 0U && regRows == 0U) {
            wait_flag_dev(8);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if (regRows > 0U) {
            uint32_t n0 = MinU32(kB, regRows);
            if (dispCnt > 0U) {
                GmToUb(in1P + W, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkF32));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                GmToUb(in0P + W, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkF32));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        RawMaskAll();
        RawZero<W>(totP, 1U);
        ScanRowsRaw<W>(totP + W, G);

        bool sync2Done = false;
        bool usedIn0 = false, usedIn1 = false, usedOut0 = false, usedOut1 = false;

        bool needInitBar = false;
        if (dispCnt > 0U) {
            uint32_t g0 = OwnerOf(ownDispP[0], magic40);
            if (g0 > 0U) { RawAdd<W>(in0P, in0P, totP + g0 * W); needInitBar = true; }
        }
        if (regRows > 0U) {
            __ubuf__ float* regInitP = (dispCnt > 0U) ? in1P : in0P;
            uint32_t gInit = OwnerOf(ownRegP[ownRegSkew], magic40);
            if (gInit > 0U) { RawAdd<W>(regInitP, buf0P, totP + gInit * W); }
            else { RawCopy<W>(regInitP, buf0P); }
            needInitBar = true;
        }
        if (needInitBar) { pipe_barrier(PIPE_V); }

        const uint32_t regParity = (dispCnt > 0U) ? 1U : 0U;
        int32_t bIdx = (dispCnt > 0U) ? -1 : 0;
        uint32_t b = 0U;
        #pragma unroll(1)
        while (bIdx < 0 || b < regRows) {
            const bool isDisp = (bIdx < 0);
            const bool even = isDisp ? true : (((static_cast<uint32_t>(bIdx) + regParity) & 1U) == 0U);
            const uint32_t n = isDisp ? dispCnt : MinU32(kB, regRows - b);
            __ubuf__ float* inCurP = even ? in0P : in1P;
            __ubuf__ float* inNextP = even ? in1P : in0P;
            __ubuf__ float* outCurP = even ? out0P : out1P;
            const uint32_t nextB = isDisp ? 0U : (b + kB);
            const bool hasNext = (!isDisp) && (nextB < regRows);

            if (hasNext) {
                if (even) { if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = false; } }
                else { if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = false; } }
                uint32_t nextN = MinU32(kB, regRows - nextB);
                GmToUb(inNextP + W, outGm + static_cast<uint64_t>(reg0 + nextB) * W, 1, static_cast<uint16_t>(nextN * kRowBlkF32));
                if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            }

            if (!isDisp) {
                if (even) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = false; }
                } else {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = false; }
                }
            }

            ComputeIntervalBatchGlobalPref<W, false>(outCurP, inCurP, inNextP, totP,
                                                     isDisp ? ownDispP : (ownRegP + ownRegSkew),
                                                     isDisp ? 0U : b, n, magic40, hasNext);

            if (!sync2Done) {
                wait_flag_dev(8);
                sync2Done = true;
            }

            if (isDisp) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = true;
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                UbToGm(outGm + static_cast<uint64_t>(d0) * W, out0P, 1, static_cast<uint16_t>(dispCnt * kRowBlkF32));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = true;
                bIdx = 0;
            } else {
                if (even) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = true;
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, out0P, 1, static_cast<uint16_t>(n * kRowBlkF32));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = true;
                } else {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = true;
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, out1P, 1, static_cast<uint16_t>(n * kRowBlkF32));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = true;
                }
                b += kB;
                ++bIdx;
            }
        }
        if (!sync2Done) { wait_flag_dev(8); }
        if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
        if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
        if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); }
        if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        PipeBarrier<PIPE_ALL>();
    }

    // =========================================================================
    // Regime B (PATH 25, FP32): 40-AIV Clean Endpoint AtomicAdd (Contiguous 80KB tot, Lean Bitmask Phase 0, Zero 10.24MB Pass-2 Read!)
    // =========================================================================
    __aicore__ inline void RunEndpointAtomicF32Clean(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                                     const SpmmSumTilingData& d) {
        SetAtomicNone();
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint64_t magic40 = ((1ULL << 40) + shard - 1U) / shard;
        const uint32_t first = g * shard;
        const uint32_t count = (first < d.edges) ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t R = G; // 40 rows reserved for contiguous FP32 tot[0..39]

        const uint32_t dispCores = MinU32(8U, G);
        const uint32_t dispPerCore = (R + dispCores - 1U) / dispCores;
        const uint32_t d0 = MinU32(R, g * dispPerCore);
        const uint32_t dEnd = MinU32(R, d0 + dispPerCore);
        const uint32_t dispCnt = dEnd - d0;

        const uint32_t baseTot = d.rows / G;
        const uint32_t remTot = d.rows % G;
        const uint32_t myTot = baseTot + (g < remTot ? 1U : 0U);
        const uint32_t prefTot = g * baseTot + MinU32(g, remTot);
        uint32_t reg0, regRows;
        if (baseTot >= dispPerCore) {
            reg0 = R + (prefTot - d0);
            regRows = myTot - dispCnt;
        } else {
            const uint32_t regTotal = (d.rows > R) ? (d.rows - R) : 0U;
            const uint32_t regPerCore = (regTotal + G - 1U) / G;
            reg0 = R + g * regPerCore;
            uint32_t regEndFb = (reg0 < d.rows) ? MinU32(d.rows, reg0 + regPerCore) : reg0;
            regRows = (regEndFb > reg0) ? (regEndFb - reg0) : 0U;
        }

        const uint32_t z0 = prefTot;
        const uint32_t zRows = myTot;

        constexpr uint32_t kTile = 16U;
        constexpr uint32_t kTileShift = 4U;
        constexpr uint32_t kTileMask = 15U;
        constexpr uint32_t kBucketCap = 24U;
        constexpr uint32_t kRowS = W + 64U;

        pipe_.InitBuffer(arenaBuf_, 186U * 1024U);
        auto arenaU8 = arenaBuf_.Get<uint8_t>();
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaU8.GetPhyAddr());

        // Persistent across Phase 0 -> Pass 1 -> Pass 2 (0..3327)
        __ubuf__ uint32_t* freeP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 0U);            // 0..255 (64 uint32)
        __ubuf__ uint32_t* p2ListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 256U);        // 256..1023 (192 uint32)
        __ubuf__ float* zeroP = reinterpret_cast<__ubuf__ float*>(ub + 1280U);               // 1280..3327 (mod512=256 Bank1!)

        // Phase 0 + Pass 1 UB (dead in Pass 2)
        __ubuf__ uint64_t* tcArr64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 3328U);       // 3328..3375 (48B)
        __ubuf__ uint8_t* tcArr = reinterpret_cast<__ubuf__ uint8_t*>(ub + 3328U);
        __ubuf__ uint32_t* emitRowsP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 3392U);     // 3392..3455 (16 uint32)
        __ubuf__ int32_t* idxBaseP = reinterpret_cast<__ubuf__ int32_t*>(ub + 3584U);        // 3584..6783 (800 int32)
        __ubuf__ float* weightsFP = reinterpret_cast<__ubuf__ float*>(ub + 6784U);           // 6784..9983 (800 float)
        __ubuf__ float* bwFP = reinterpret_cast<__ubuf__ float*>(ub + 10496U);               // 10496..11775 (Bank1!)
        __ubuf__ float* prevP = reinterpret_cast<__ubuf__ float*>(ub + 12032U);              // 12032..14079 (Bank1!)
        __ubuf__ uint32_t* tileBufP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 14080U);     // 14080..18687 (48*24 uint32)
        __ubuf__ float* tile0P = reinterpret_cast<__ubuf__ float*>(ub + 18944U);             // 18944..55807 (36864B Bank0!)
        __ubuf__ float* tile1P = reinterpret_cast<__ubuf__ float*>(ub + 55808U);             // 55808..92671 (36864B Bank0!)
        __ubuf__ float* tile2P = reinterpret_cast<__ubuf__ float*>(ub + 92672U);             // 92672..129535 (36864B Bank0!)
        __ubuf__ float* emit0P = reinterpret_cast<__ubuf__ float*>(ub + 129792U);            // 129792..150271 (10*2KB Bank1!)
        __ubuf__ float* emit1P = reinterpret_cast<__ubuf__ float*>(ub + 150272U);            // 150272..170751 (10*2KB Bank1!)

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const float* valGm = reinterpret_cast<__gm__ const float*>(value);
        __gm__ const float* matGm = reinterpret_cast<__gm__ const float*>(mat);
        __gm__ float* outGm = reinterpret_cast<__gm__ float*>(out);

        // Step 0: Clean 16-row burst zeroing FIRST (zero half-duplex BIU clash!), then Split-Phase Sync #1!
        RawMaskAll();
        RawZero<W>(zeroP, 1U);
        RawZero<W>(prevP, 1U);
        #pragma unroll(1)
        for (uint32_t i = 0U; i < 6U; ++i) { tcArr64[i] = 0ULL; }
        bool zeroBorrowedT1 = false;
        if (zRows > 0U) {
            uint32_t zChunk = MinU32(zRows, 16U);
            RawZero<W>(tile1P, zChunk);
            StaticFence<HardEvent::V_MTE3>();
            #pragma unroll(1)
            for (uint32_t zr = 0U; zr < zRows; zr += zChunk) {
                uint32_t zn = MinU32(zChunk, zRows - zr);
                UbToGm(outGm + static_cast<uint64_t>(z0 + zr) * W, tile1P, 1, static_cast<uint16_t>(zn * kRowBlkF32));
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
            zeroBorrowedT1 = true;
        }
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);

        const uint32_t cAl = first & ~7U;
        const uint32_t cSk = first & 7U;
        const uint32_t wAl = first & ~7U;
        const uint32_t wSk = first & 7U;
        if (count > 0U) {
            GmToUb(idxBaseP, colGm + cAl, 1, static_cast<uint16_t>((count + cSk + 7U) >> 3));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            GmToUb(weightsFP, valGm + wAl, 1, static_cast<uint16_t>((count + wSk + 7U) >> 3));
        }

        // Phase 0: Lean v302 single-pass bitmask scan + Tile 0 & Tile 1 Lookahead!
        uint32_t freeCount = 0U, nP2 = 0U, dispNEMask = 0U;
        bool bucketOverflow = false;
        {
            __ubuf__ uint8_t* p0Ub = ub + 92672U; // 97.7KB free, disjoint from tile0P & tile1P!
            __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(p0Ub + 0U);
            __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(p0Ub + 0U);
            __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(p0Ub + 20480U);
            __ubuf__ int32_t* ids0I = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 40960U);
            __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 61440U);
            __ubuf__ uint8_t* maskNEP = p0Ub + 64000U;
            __ubuf__ uint8_t* maskBLP = p0Ub + 64768U;
            __ubuf__ uint8_t* maskBRP = p0Ub + 65536U;
            __ubuf__ uint8_t* maskALP = p0Ub + 66304U;
            __ubuf__ uint8_t* maskARP = p0Ub + 67072U;
            __ubuf__ uint8_t* maskBInP = p0Ub + 67840U;
            __ubuf__ uint8_t* maskAInP = p0Ub + 68608U;

            const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
            const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
            const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
            const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

            GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);

            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 1ULL);
            vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);

            if (count > 0U) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                GatherMatRows<float, W, kRowS, W>(tile0P, matGm, idxBaseP, cSk, MinU32(kTile, count));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0I), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s322f32r(vals0P, ids0I, vRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);

            float fFirst = static_cast<float>(static_cast<int32_t>(first));
            float fLast = static_cast<float>(static_cast<int32_t>(first + count));
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(maskBLP, vals1P, fFirst, cmpRep, 1, 1, 8, 8);
            vcmpvs_le(maskBRP, vals1P, fLast, cmpRep, 1, 1, 8, 8);
            vcmpvs_gt(maskALP, vals0P, fFirst, cmpRep, 1, 1, 8, 8);
            vcmpvs_le(maskARP, vals0P, fLast, cmpRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskBInP), reinterpret_cast<__ubuf__ int16_t*>(maskBLP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskBRP), 3, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskAInP), reinterpret_cast<__ubuf__ int16_t*>(maskALP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskARP), 3, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskBInP), reinterpret_cast<__ubuf__ int16_t*>(maskBInP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskNEP), 3, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskAInP), reinterpret_cast<__ubuf__ int16_t*>(maskAInP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskNEP), 3, 1, 1, 1, 8, 8, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);

            if (zeroBorrowedT1) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); zeroBorrowedT1 = false; }
            if (count > kTile) {
                GatherMatRows<float, W, kRowS, W>(tile1P, matGm, idxBaseP, cSk + kTile, MinU32(kTile, count - kTile));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0I);
            __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskNEP);
            __ubuf__ const uint64_t* bIn64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskBInP);
            __ubuf__ const uint64_t* aIn64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskAInP);

            const uint32_t numWords64 = (d.rows + 63U) >> 6;
            #pragma unroll(1)
            for (uint32_t w = 0U; w < numWords64 && freeCount < R; ++w) {
                uint32_t rem = d.rows - (w << 6);
                uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                uint64_t fb = (~ne64P[w]) & validMask;
                while (fb != 0ULL && freeCount < R) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                    fb &= fb - 1ULL;
                    uint32_t slotId = (w << 6) + b;
                    if (slotId >= R) { freeP[freeCount++] = slotId; }
                }
            }

            if (freeCount >= R) {
                #pragma unroll(1)
                for (uint32_t w = 0U; w < numWords64; ++w) {
                    uint32_t rem = d.rows - (w << 6);
                    uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                    uint64_t bb = bIn64P[w] & validMask;
                    while (bb != 0ULL) {
                        uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bb));
                        bb &= bb - 1ULL;
                        uint32_t row = (w << 6) + bit;
                        uint32_t e0 = (ids0P[row + 1U] - first) - 1U;
                        uint32_t dstRow = (row < R) ? freeP[row] : row;
                        uint32_t tIdx = e0 >> kTileShift;
                        uint32_t cOld = tcArr[tIdx];
                        if (cOld < kBucketCap) {
                            tcArr[tIdx] = static_cast<uint8_t>(cOld + 1U);
                            tileBufP[(tIdx << 4) + (tIdx << 3) + cOld] = (dstRow << 8) | (e0 & kTileMask);
                        } else { bucketOverflow = true; }
                    }
                    uint64_t ab = aIn64P[w] & validMask;
                    while (ab != 0ULL) {
                        uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(ab));
                        ab &= ab - 1ULL;
                        uint32_t row = (w << 6) + bit;
                        uint32_t e0 = (ids0P[row] - first) - 1U;
                        uint32_t dstRow = (row < R) ? freeP[row] : row;
                        uint32_t tIdx = e0 >> kTileShift;
                        uint32_t cOld = tcArr[tIdx];
                        if (cOld < kBucketCap) {
                            tcArr[tIdx] = static_cast<uint8_t>(cOld + 1U);
                            tileBufP[(tIdx << 4) + (tIdx << 3) + cOld] = 0x80000000U | (dstRow << 8) | (e0 & kTileMask);
                        } else { bucketOverflow = true; }
                    }
                }

                if (dispCnt > 0U) {
                    uint32_t a = ids0P[d0];
                    uint32_t gA = OwnerOf(a, magic40);
                    #pragma unroll(1)
                    for (uint32_t i = 0U; i < dispCnt; ++i) {
                        uint32_t b = ids0P[d0 + i + 1U];
                        uint32_t gB = OwnerOf(b, magic40);
                        if (a < b) {
                            dispNEMask |= (1U << i);
                            if (gA != gB) {
                                uint32_t dstRow = freeP[d0 + i];
                                p2ListP[nP2++] = (dstRow << 16) | (gB << 8) | gA;
                            }
                        }
                        a = b; gA = gB;
                    }
                }
                if (regRows > 0U) {
                    uint32_t a = ids0P[reg0];
                    uint32_t gA = OwnerOf(a, magic40);
                    #pragma unroll(1)
                    for (uint32_t i = 0U; i < regRows; ++i) {
                        uint32_t b = ids0P[reg0 + i + 1U];
                        uint32_t gB = OwnerOf(b, magic40);
                        if (a < b && gA != gB) {
                            p2ListP[nP2++] = ((reg0 + i) << 16) | (gB << 8) | gA;
                        }
                        a = b; gA = gB;
                    }
                }
            }
        }

        if (freeCount < R || bucketOverflow) {
            wait_flag_dev(14);
            if (count > 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            if (count > kTile) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            PipeBarrier<PIPE_ALL>();
            DirectFallback<float, W>(rowptr, col, value, mat, out, d, arenaU8);
            return;
        }

        // Pass 1: Exact v302 3-Buffer kTile=16 DRIP-AFTER-V (4+4+4+4) + Signed AtomicAdd<float> AccumEmit!
        bool sync1Done = false;
        if (count > 0U) {
            constexpr uint32_t kEmitCap = 10U;
            constexpr uint32_t kFlushThresh = 9U;
            bool used0 = false, used1 = false, used2 = false;
            bool emitBusy0 = false, emitBusy1 = false;
            uint32_t emitToggle = 0U, emitFill = 0U;
            uint32_t curS = 0U, nxt2S = 2U;

            uint32_t tileIdx = 0U;
            #pragma unroll(1)
            for (uint32_t at = 0U; at < count; at += kTile, ++tileIdx) {
                const uint32_t n = MinU32(kTile, count - at);
                const uint32_t wOff = at + wSk;
                const uint32_t wSrcAl = wOff & ~7U;
                const uint32_t wSrcSk = wOff & 7U;
                const uint32_t nxt2At = at + 2U * kTile;
                const uint32_t nxt2N = (nxt2At < count) ? MinU32(kTile, count - nxt2At) : 0U;
                __ubuf__ float* pN2P = (nxt2S == 0U) ? tile0P : ((nxt2S == 1U) ? tile1P : tile2P);

                RawMaskAll();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwFP),
                      reinterpret_cast<__ubuf__ uint32_t*>(weightsFP + wSrcAl),
                      1, 8, static_cast<uint8_t>((n + wSrcSk + 7U) >> 3));

                WaitFlagSlot3<HardEvent::MTE2_V>(curS);
                __ubuf__ float* pCurP = (curS == 0U) ? tile0P : ((curS == 1U) ? tile1P : tile2P);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                constexpr uint8_t rowBlk = static_cast<uint8_t>(kRowS / 8U);
                for (uint32_t j = 0U; j < W; j += 64U) {
                    vmul(pCurP + j, pCurP + j, bwFP + wSrcSk * 8U, static_cast<uint8_t>(n), 1, 1, 0, rowBlk, rowBlk, 1);
                }

                if (nxt2N > 0U) {
                    bool& uFlag = (nxt2S == 0U) ? used0 : ((nxt2S == 1U) ? used1 : used2);
                    if (uFlag) { WaitFlagSlot3<HardEvent::V_MTE2>(nxt2S); uFlag = false; }
                    uint32_t gc = MinU32(4U, nxt2N);
                    GatherMatRows<float, W, kRowS, W>(pN2P, matGm, idxBaseP, cSk + nxt2At, gc);
                    if (nxt2N <= 4U) { SetFlagSlot3<HardEvent::MTE2_V>(nxt2S); }
                }
                pipe_barrier(PIPE_V);

                constexpr uint8_t s3Blk = static_cast<uint8_t>(3U * (kRowS / 8U));
                if (n > 1U) {
                    uint8_t rep1 = static_cast<uint8_t>((n + 1U) / 3U);
                    for (uint32_t j = 0U; j < W; j += 64U) {
                        vadd(pCurP + kRowS + j, pCurP + kRowS + j, pCurP + j, rep1, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                    }
                    if (at > 0U && n > 2U) {
                        RawAdd<W>(pCurP + 2U * kRowS, pCurP + 2U * kRowS, prevP);
                    }
                    if (nxt2N > 4U) {
                        uint32_t gc = MinU32(4U, nxt2N - 4U);
                        GatherMatRows<float, W, kRowS, W>(pN2P + 4U * kRowS, matGm, idxBaseP, cSk + nxt2At + 4U, gc);
                        if (nxt2N <= 8U) { SetFlagSlot3<HardEvent::MTE2_V>(nxt2S); }
                    }
                    pipe_barrier(PIPE_V);
                    if (n > 2U) {
                        uint8_t rep2 = static_cast<uint8_t>(n / 3U);
                        for (uint32_t j = 0U; j < W; j += 64U) {
                            vadd(pCurP + 2U * kRowS + j, pCurP + 2U * kRowS + j, pCurP + kRowS + j, rep2, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                        }
                        if (nxt2N > 8U) {
                            uint32_t gc = MinU32(4U, nxt2N - 8U);
                            GatherMatRows<float, W, kRowS, W>(pN2P + 8U * kRowS, matGm, idxBaseP, cSk + nxt2At + 8U, gc);
                            if (nxt2N <= 12U) { SetFlagSlot3<HardEvent::MTE2_V>(nxt2S); }
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                uint32_t fullS = n / 3U;
                if (fullS > 1U) {
                    RawAdd<W>(pCurP + 5U * kRowS, pCurP + 5U * kRowS, pCurP + 2U * kRowS);
                    if (fullS > 3U) { RawAdd<W>(pCurP + 11U * kRowS, pCurP + 11U * kRowS, pCurP + 8U * kRowS); }
                    if (nxt2N > 12U) {
                        GatherMatRows<float, W, kRowS, W>(pN2P + 12U * kRowS, matGm, idxBaseP, cSk + nxt2At + 12U, nxt2N - 12U);
                        SetFlagSlot3<HardEvent::MTE2_V>(nxt2S);
                    }
                    pipe_barrier(PIPE_V);
                    if (fullS > 2U) {
                        RawAdd<W>(pCurP + 8U * kRowS, pCurP + 8U * kRowS, pCurP + 5U * kRowS);
                        if (fullS > 3U) { RawAdd<W>(pCurP + 11U * kRowS, pCurP + 11U * kRowS, pCurP + 5U * kRowS); }
                        pipe_barrier(PIPE_V);
                    }
                    if (fullS > 4U) {
                        RawAdd<W>(pCurP + 14U * kRowS, pCurP + 14U * kRowS, pCurP + 11U * kRowS);
                        pipe_barrier(PIPE_V);
                    }
                }

                uint32_t tCnt = tcArr[tileIdx];
                if (tCnt > 0U) {
                    __ubuf__ const uint32_t* bPtr = tileBufP + (tileIdx << 4) + (tileIdx << 3);
                    uint32_t base = 0U;
                    #pragma unroll(1)
                    while (base < tCnt) {
                        uint32_t bCnt = MinU32(kEmitCap - emitFill, tCnt - base);
                        bool eEven = ((emitToggle & 1U) == 0U);
                        __ubuf__ float* curEP = eEven ? emit0P : emit1P;
                        if (emitFill == 0U) {
                            if (eEven) { if (emitBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); emitBusy0 = false; } }
                            else { if (emitBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); emitBusy1 = false; } }
                        }
                        RawMaskAll();
                        uint32_t negFixMask = 0U;
                        #pragma unroll(1)
                        for (uint32_t m = 0U; m < bCnt; ++m) {
                            uint32_t pk = bPtr[base + m];
                            bool isNeg = ((pk & 0x80000000U) != 0U);
                            emitRowsP[emitFill + m] = (pk >> 8) & 0x7FFFFFU;
                            uint32_t loc = pk & 0xFFU;
                            uint32_t s = (loc * 11U) >> 5;
                            uint32_t r = loc - s * 3U;
                            __ubuf__ float* dst = curEP + (emitFill + m) * W;
                            if (!isNeg) {
                                if (r == 2U) { RawCopy<W>(dst, pCurP + loc * kRowS); }
                                else if (s == 0U) {
                                    if (at > 0U) { RawAdd<W>(dst, prevP, pCurP + loc * kRowS); }
                                    else { RawCopy<W>(dst, pCurP + loc * kRowS); }
                                } else { RawAdd<W>(dst, pCurP + (s * 3U - 1U) * kRowS, pCurP + loc * kRowS); }
                            } else {
                                if (r == 2U) { RawSub<W>(dst, zeroP, pCurP + loc * kRowS); }
                                else if (s == 0U && at == 0U) { RawSub<W>(dst, zeroP, pCurP + loc * kRowS); }
                                else {
                                    if (s == 0U) { RawAdd<W>(dst, prevP, pCurP + loc * kRowS); }
                                    else { RawAdd<W>(dst, pCurP + (s * 3U - 1U) * kRowS, pCurP + loc * kRowS); }
                                    negFixMask |= (1U << m);
                                }
                            }
                        }
                        if (negFixMask != 0U) {
                            pipe_barrier(PIPE_V);
                            uint32_t nm = negFixMask;
                            while (nm != 0U) {
                                uint32_t m = static_cast<uint32_t>(__builtin_ctz(nm));
                                nm &= nm - 1U;
                                __ubuf__ float* dst = curEP + (emitFill + m) * W;
                                RawSub<W>(dst, zeroP, dst);
                            }
                        }
                        emitFill += bCnt;
                        base += bCnt;
                        if (emitFill >= kFlushThresh) {
                            if (!sync1Done) {
                                wait_flag_dev(14);
                                SetAtomicAdd<float>();
                                sync1Done = true;
                            }
                            FlushEmitBuf<float, W>(outGm, emit0P, emit1P, emitRowsP, emitToggle, emitFill, emitBusy0, emitBusy1);
                        }
                    }
                    pipe_barrier(PIPE_V);
                }

                RawMaskAll();
                uint32_t remTail = n - fullS * 3U;
                if (remTail == 0U) {
                    RawCopy<W>(prevP, pCurP + (n - 1U) * kRowS);
                } else if (fullS == 0U) {
                    if (at > 0U) { RawAdd<W>(prevP, prevP, pCurP + (n - 1U) * kRowS); }
                    else { RawCopy<W>(prevP, pCurP + (n - 1U) * kRowS); }
                } else {
                    RawAdd<W>(prevP, pCurP + (fullS * 3U - 1U) * kRowS, pCurP + (n - 1U) * kRowS);
                }
                SetFlagSlot3<HardEvent::V_MTE2>(curS);
                if (curS == 0U) { used0 = true; }
                else if (curS == 1U) { used1 = true; }
                else { used2 = true; }
                curS = (curS == 2U) ? 0U : (curS + 1U);
                nxt2S = (nxt2S == 2U) ? 0U : (nxt2S + 1U);
            }
            if (emitFill > 0U) {
                if (!sync1Done) {
                    wait_flag_dev(14);
                    SetAtomicAdd<float>();
                    sync1Done = true;
                }
                FlushEmitBuf<float, W>(outGm, emit0P, emit1P, emitRowsP, emitToggle, emitFill, emitBusy0, emitBusy1);
            }
            if (used0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            if (used1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
            if (used2) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID4); }
            if (emitBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
            if (emitBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }
        }
        if (!sync1Done) {
            wait_flag_dev(14);
            sync1Done = true;
        }

        // Publish tot[g] CONTIGUOUSLY into outGm[g * W], then SyncAll #2!
        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
        StaticFence<HardEvent::V_MTE3>();
        UbToGm(outGm + static_cast<uint64_t>(g) * W, prevP, 1, kRowBlkF32);
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0801);
        wait_flag_dev(8);

        // ==================== Pass 2: 1 SINGLE 80KB CONTIGUOUS tot BURST! ZERO 10.24MB outGm Readback! ====================
        __ubuf__ float* totP = reinterpret_cast<__ubuf__ float*>(ub + 3840U);       // mod512=256 Bank1! 41*2KB
        __ubuf__ float* out0P = reinterpret_cast<__ubuf__ float*>(ub + 88064U);     // 12*2KB Bank0!
        __ubuf__ float* out1P = reinterpret_cast<__ubuf__ float*>(ub + 112640U);    // 12*2KB Bank0!
        __ubuf__ float* dispBufP = reinterpret_cast<__ubuf__ float*>(ub + 137216U); // 10*2KB Bank0!

        GmToUb(totP + W, outGm, 1, static_cast<uint16_t>(G * kRowBlkF32));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0e01); // Split-Phase Sync #3!

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        RawMaskAll();
        RawZero<W>(totP, 1U);
        ScanRowsRaw<W>(totP + W, G);

        if (nP2 > 0U) {
            SetAtomicAdd<float>();
            constexpr uint32_t kP2B = 12U;
            bool outBusy0 = false, outBusy1 = false;
            uint32_t bIdx = 0U;
            #pragma unroll(1)
            for (uint32_t base = 0U; base < nP2; base += kP2B, ++bIdx) {
                bool ev = ((bIdx & 1U) == 0U);
                uint32_t n = MinU32(kP2B, nP2 - base);
                __ubuf__ float* outCur = ev ? out0P : out1P;
                if (ev) { if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); outBusy0 = false; } }
                else { if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); outBusy1 = false; } }
                uint64_t r0p = 0ULL, r1p = 0ULL, r2p = 0ULL, r3p = 0ULL;
                RawMaskAll();
                #pragma unroll(1)
                for (uint32_t m = 0U; m < n; ++m) {
                    uint32_t pk = p2ListP[base + m];
                    PackRow16(m, pk >> 16, r0p, r1p, r2p, r3p);
                    uint32_t gA = pk & 0xFFU;
                    uint32_t gB = (pk >> 8) & 0xFFU;
                    RawSub<W>(outCur + m * W, totP + gB * W, totP + gA * W);
                }
                if (ev) { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
                else { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
                #pragma unroll(1)
                for (uint32_t m = 0U; m < n; ++m) {
                    uint32_t r = UnpackRow16(m, r0p, r1p, r2p, r3p);
                    UbToGm(outGm + static_cast<uint64_t>(r) * W, outCur + m * W, 1, kRowBlkF32);
                }
                if (ev) { SetFlag<HardEvent::MTE3_V>(EVENT_ID0); outBusy0 = true; }
                else { SetFlag<HardEvent::MTE3_V>(EVENT_ID1); outBusy1 = true; }
            }
            if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); }
            if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        }

        if (dispCnt > 0U) {
            PipeBarrier<PIPE_MTE3>();
            SetAtomicNone();
            RawMaskAll();
            RawZero<W>(dispBufP, dispCnt);
            StaticFence<HardEvent::V_MTE2>();
            uint32_t dm = dispNEMask;
            while (dm != 0U) {
                uint32_t i = static_cast<uint32_t>(__builtin_ctz(dm));
                dm &= dm - 1U;
                GmToUb(dispBufP + i * W, outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, 1, kRowBlkF32);
            }
            StaticFence<HardEvent::MTE2_MTE3>();
            wait_flag_dev(14);
            UbToGm(outGm + static_cast<uint64_t>(d0) * W, dispBufP, 1, static_cast<uint16_t>(dispCnt * kRowBlkF32));
            dm = dispNEMask;
            while (dm != 0U) {
                uint32_t i = static_cast<uint32_t>(__builtin_ctz(dm));
                dm &= dm - 1U;
                UbToGm(outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, zeroP, 1, kRowBlkF32);
            }
        } else {
            wait_flag_dev(14);
            PipeBarrier<PIPE_MTE3>();
            SetAtomicNone();
        }
        PipeBarrier<PIPE_ALL>();
    }

    // =========================================================================
    // Regime B (PATH 25, FP16): 40-AIV Clean Endpoint AtomicAdd (2-Buf kTile=32, Unrolled 10-Stripe Tree, Contiguous 80KB tot, dispCores=8!)
    // =========================================================================
    __aicore__ inline void RunEndpointAtomicF16Clean(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                                     const SpmmSumTilingData& d) {
        SetAtomicNone();
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint64_t magic40 = ((1ULL << 40) + shard - 1U) / shard;
        const uint32_t first = g * shard;
        const uint32_t count = (first < d.edges) ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t R = 2U * G; // 80 rows reserved for contiguous FP32 tot[0..39]

        const uint32_t dispCores = MinU32(8U, G);
        const uint32_t dispPerCore = (R + dispCores - 1U) / dispCores;
        const uint32_t d0 = MinU32(R, g * dispPerCore);
        const uint32_t dEnd = MinU32(R, d0 + dispPerCore);
        const uint32_t dispCnt = dEnd - d0;

        const uint32_t baseTot = d.rows / G;
        const uint32_t remTot = d.rows % G;
        const uint32_t myTot = baseTot + (g < remTot ? 1U : 0U);
        const uint32_t prefTot = g * baseTot + MinU32(g, remTot);
        uint32_t reg0, regRows;
        if (baseTot >= dispPerCore) {
            reg0 = R + (prefTot - d0);
            regRows = myTot - dispCnt;
        } else {
            const uint32_t regTotal = (d.rows > R) ? (d.rows - R) : 0U;
            const uint32_t regPerCore = (regTotal + G - 1U) / G;
            reg0 = R + g * regPerCore;
            uint32_t regEndFb = (reg0 < d.rows) ? MinU32(d.rows, reg0 + regPerCore) : reg0;
            regRows = (regEndFb > reg0) ? (regEndFb - reg0) : 0U;
        }

        const uint32_t z0 = prefTot;
        const uint32_t zRows = myTot;

        constexpr uint32_t kTile = 32U;
        constexpr uint32_t kTileShift = 5U;
        constexpr uint32_t kTileMask = 31U;
        constexpr uint32_t kBucketCap = 32U;
        constexpr uint32_t kBucketShift = 5U;
        constexpr uint32_t kRowS = W + 64U;

        pipe_.InitBuffer(arenaBuf_, 186U * 1024U);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaBuf_.Get<uint8_t>().GetPhyAddr());

        // Persistent across Phase 0 -> Pass 1 -> Pass 2 (0..2559)
        __ubuf__ uint32_t* freeP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 0U);            // 0..383 (96 uint32)
        __ubuf__ uint32_t* p2ListP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 384U);        // 384..1151 (192 uint32)
        __ubuf__ half* zeroHP = reinterpret_cast<__ubuf__ half*>(ub + 1280U);                // 1280..2303 (1024B)

        // Phase 0 + Pass 1 UB (dead in Pass 2)
        __ubuf__ float* zeroFP = reinterpret_cast<__ubuf__ float*>(ub + 2304U);              // 2304..4351 (mod512=256 Bank1!)
        __ubuf__ uint32_t* emitRowsP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 4352U);     // 4352..4415 (16 uint32)
        __ubuf__ int32_t* idxBaseP = reinterpret_cast<__ubuf__ int32_t*>(ub + 4608U);        // 4608..7807 (800 int32)
        __ubuf__ half* weightsHP = reinterpret_cast<__ubuf__ half*>(ub + 7808U);             // 7808..9471 (832 half)
        __ubuf__ float* weightsFP = reinterpret_cast<__ubuf__ float*>(ub + 9472U);           // 9472..12799 (832 float)
        __ubuf__ float* bwFP = reinterpret_cast<__ubuf__ float*>(ub + 13056U);               // 13056..14335 (Bank1!)
        __ubuf__ float* prevFP = reinterpret_cast<__ubuf__ float*>(ub + 14592U);             // 14592..16639 (Bank1!)
        __ubuf__ uint32_t* tileBufP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 16640U);     // 16640..19711 (24*32 uint32)
        __ubuf__ half* h0P = reinterpret_cast<__ubuf__ half*>(ub + 19968U);                  // 19968..52735 (32KB Bank0!)
        __ubuf__ half* h1P = reinterpret_cast<__ubuf__ half*>(ub + 52736U);                  // 52736..85503 (32KB Bank0!)
        __ubuf__ float* pCurP = reinterpret_cast<__ubuf__ float*>(ub + 85504U);              // 85504..159231 (73728B Bank0!)
        __ubuf__ float* emitFP = reinterpret_cast<__ubuf__ float*>(ub + 159488U);            // 159488..169727 (5*2KB Bank1!)
        __ubuf__ half* outH0P = reinterpret_cast<__ubuf__ half*>(ub + 169984U);              // 169984..180223 (10*1KB Bank0!)
        __ubuf__ half* outH1P = reinterpret_cast<__ubuf__ half*>(ub + 180224U);              // 180224..190463 (10*1KB Bank0!)

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const int32_t* colGmBase = colGm + first;
        __gm__ const half* valGm = reinterpret_cast<__gm__ const half*>(value);
        __gm__ const half* matGm = reinterpret_cast<__gm__ const half*>(mat);
        __gm__ half* outGm = reinterpret_cast<__gm__ half*>(out);
        __gm__ float* outF32Gm = reinterpret_cast<__gm__ float*>(out);

        RawMaskAll();
        half hZero = static_cast<half>(0.0f);
        vector_dup(zeroHP, hZero, static_cast<uint8_t>(W / 128U), 1, 1, 8, 0);
        RawZero<W>(zeroFP, 1U);
        RawZero<W>(prevFP, 1U);
        bool zeroBorrowedH1 = false;
        if (zRows > 0U) {
            uint32_t zChunk = MinU32(zRows, 32U);
            vector_dup(h1P, hZero, static_cast<uint8_t>(zChunk * (W / 128U)), 1, 1, 8, 0);
            StaticFence<HardEvent::V_MTE3>();
            #pragma unroll(1)
            for (uint32_t zr = 0U; zr < zRows; zr += zChunk) {
                uint32_t zn = MinU32(zChunk, zRows - zr);
                UbToGm(outGm + static_cast<uint64_t>(z0 + zr) * W, h1P, 1, static_cast<uint16_t>(zn * kRowBlkT));
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
            zeroBorrowedH1 = true;
        }
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);

        const uint32_t cAl = first & ~7U;
        const uint32_t cSk = first & 7U;
        const uint32_t wAl = first & ~15U;
        const uint32_t wSk = first & 15U;
        if (count > 0U) {
            GmToUb(idxBaseP, colGm + cAl, 1, static_cast<uint16_t>((count + cSk + 7U) >> 3));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            GmToUb(weightsHP, valGm + wAl, 1, static_cast<uint16_t>((count + wSk + 15U) >> 4));
        }

        uint32_t freeCount = 0U, nP2 = 0U, dispNEMask = 0U;
        uint64_t tc0 = 0ULL, tc1 = 0ULL, tc2 = 0ULL;
        bool bucketOverflow = false;
        {
            __ubuf__ uint8_t* p0Ub = ub + 85504U;
            __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(p0Ub + 0U);
            __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(p0Ub + 0U);
            __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(p0Ub + 20480U);
            __ubuf__ int32_t* ids0I = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 40960U);
            __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 61440U);
            __ubuf__ uint8_t* maskNEP = p0Ub + 64000U;
            __ubuf__ uint8_t* maskBLP = p0Ub + 64768U;
            __ubuf__ uint8_t* maskBRP = p0Ub + 65536U;
            __ubuf__ uint8_t* maskALP = p0Ub + 66304U;
            __ubuf__ uint8_t* maskARP = p0Ub + 67072U;
            __ubuf__ uint8_t* maskBInP = p0Ub + 67840U;
            __ubuf__ uint8_t* maskAInP = p0Ub + 68608U;

            const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
            const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
            const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
            const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

            GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);

            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 1ULL);
            vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);

            if (count > 0U) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                GatherMatRows<half, W, W>(h0P, matGm, idxBaseP, cSk, MinU32(kTile, count));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            if (count > 0U) {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(weightsFP, weightsHP, static_cast<uint8_t>((count + wSk + 63U) >> 6), 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0I), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s322f32r(vals0P, ids0I, vRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                      reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
            pipe_barrier(PIPE_V);

            float fFirst = static_cast<float>(static_cast<int32_t>(first));
            float fLast = static_cast<float>(static_cast<int32_t>(first + count));
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
            vcmpvs_gt(maskBLP, vals1P, fFirst, cmpRep, 1, 1, 8, 8);
            vcmpvs_le(maskBRP, vals1P, fLast, cmpRep, 1, 1, 8, 8);
            vcmpvs_gt(maskALP, vals0P, fFirst, cmpRep, 1, 1, 8, 8);
            vcmpvs_le(maskARP, vals0P, fLast, cmpRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskBInP), reinterpret_cast<__ubuf__ int16_t*>(maskBLP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskBRP), 3, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskAInP), reinterpret_cast<__ubuf__ int16_t*>(maskALP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskARP), 3, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskBInP), reinterpret_cast<__ubuf__ int16_t*>(maskBInP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskNEP), 3, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ int16_t*>(maskAInP), reinterpret_cast<__ubuf__ int16_t*>(maskAInP),
                 reinterpret_cast<__ubuf__ int16_t*>(maskNEP), 3, 1, 1, 1, 8, 8, 8);
            StaticFence<HardEvent::V_S>();

            __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0I);
            __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskNEP);
            __ubuf__ const uint64_t* bIn64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskBInP);
            __ubuf__ const uint64_t* aIn64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskAInP);

            const uint32_t numWords64 = (d.rows + 63U) >> 6;
            #pragma unroll(1)
            for (uint32_t w = 0U; w < numWords64 && freeCount < R; ++w) {
                uint32_t rem = d.rows - (w << 6);
                uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                uint64_t fb = (~ne64P[w]) & validMask;
                while (fb != 0ULL && freeCount < R) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                    fb &= fb - 1ULL;
                    uint32_t slotId = (w << 6) + b;
                    if (slotId >= R) { freeP[freeCount++] = slotId; }
                }
            }

            if (freeCount >= R) {
                #pragma unroll(1)
                for (uint32_t w = 0U; w < numWords64; ++w) {
                    uint32_t rem = d.rows - (w << 6);
                    uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                    uint64_t bb = bIn64P[w] & validMask;
                    while (bb != 0ULL) {
                        uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bb));
                        bb &= bb - 1ULL;
                        uint32_t row = (w << 6) + bit;
                        uint32_t e0 = (ids0P[row + 1U] - first) - 1U;
                        uint32_t dstRow = (row < R) ? freeP[row] : row;
                        uint32_t tIdx = e0 >> kTileShift;
                        uint32_t cOld = GetTileCnt(tIdx, tc0, tc1, tc2);
                        if (cOld < kBucketCap) {
                            IncTileCnt(tIdx, tc0, tc1, tc2);
                            tileBufP[(tIdx << kBucketShift) + cOld] = (dstRow << 8) | (e0 & kTileMask);
                        } else { bucketOverflow = true; }
                    }
                    uint64_t ab = aIn64P[w] & validMask;
                    while (ab != 0ULL) {
                        uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(ab));
                        ab &= ab - 1ULL;
                        uint32_t row = (w << 6) + bit;
                        uint32_t e0 = (ids0P[row] - first) - 1U;
                        uint32_t dstRow = (row < R) ? freeP[row] : row;
                        uint32_t tIdx = e0 >> kTileShift;
                        uint32_t cOld = GetTileCnt(tIdx, tc0, tc1, tc2);
                        if (cOld < kBucketCap) {
                            IncTileCnt(tIdx, tc0, tc1, tc2);
                            tileBufP[(tIdx << kBucketShift) + cOld] = 0x80000000U | (dstRow << 8) | (e0 & kTileMask);
                        } else { bucketOverflow = true; }
                    }
                }

                if (dispCnt > 0U) {
                    uint32_t a = ids0P[d0];
                    uint32_t gA = OwnerOf(a, magic40);
                    #pragma unroll(1)
                    for (uint32_t i = 0U; i < dispCnt; ++i) {
                        uint32_t b = ids0P[d0 + i + 1U];
                        uint32_t gB = OwnerOf(b, magic40);
                        if (a < b) {
                            dispNEMask |= (1U << i);
                            if (gA != gB) {
                                uint32_t dstRow = freeP[d0 + i];
                                p2ListP[nP2++] = (dstRow << 16) | (gB << 8) | gA;
                            }
                        }
                        a = b; gA = gB;
                    }
                }
                if (regRows > 0U) {
                    uint32_t a = ids0P[reg0];
                    uint32_t gA = OwnerOf(a, magic40);
                    #pragma unroll(1)
                    for (uint32_t i = 0U; i < regRows; ++i) {
                        uint32_t b = ids0P[reg0 + i + 1U];
                        uint32_t gB = OwnerOf(b, magic40);
                        if (a < b && gA != gB) {
                            p2ListP[nP2++] = ((reg0 + i) << 16) | (gB << 8) | gA;
                        }
                        a = b; gA = gB;
                    }
                }
            }
        }

        if (zeroBorrowedH1) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); zeroBorrowedH1 = false; }
        if (freeCount < R || bucketOverflow) {
            wait_flag_dev(14);
            if (count > 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
            PipeBarrier<PIPE_ALL>();
            DirectFallbackF16<W>(rowptr, col, value, mat, out, d, ub);
            return;
        }

        bool sync1Done = false;
        if (count > 0U) {
            constexpr uint32_t kEmitBatch = 5U;
            constexpr uint32_t kEmitCap = 10U;
            constexpr uint32_t kFlushThresh = 9U;
            bool usedH0 = false, usedH1 = false;
            bool outBusy0 = false, outBusy1 = false;
            uint32_t outToggle = 0U, emitFill = 0U;

            uint32_t tileIdx = 0U;
            #pragma unroll(1)
            for (uint32_t at = 0U; at < count; at += kTile, ++tileIdx) {
                const uint32_t n = MinU32(kTile, count - at);
                const uint32_t wOff = at + wSk;
                const uint32_t wSrcAl = wOff & ~7U;
                const uint32_t wSrcSk = wOff & 7U;
                const bool even = ((tileIdx & 1U) == 0U);
                const uint32_t nextAt = at + kTile;
                const uint32_t nextN = (nextAt < count) ? MinU32(kTile, count - nextAt) : 0U;
                __ubuf__ half* hCurP = even ? h0P : h1P;
                __ubuf__ half* hNextP = even ? h1P : h0P;

                RawMaskAll();
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwFP),
                      reinterpret_cast<__ubuf__ uint32_t*>(weightsFP + wSrcAl),
                      1, 8, static_cast<uint8_t>((n + wSrcSk + 7U) >> 3));

                if (even) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                constexpr uint8_t dstRowBlk = static_cast<uint8_t>(kRowS / 8U);
                constexpr uint8_t srcRowBlk = static_cast<uint8_t>(W / 16U);
                for (uint32_t j = 0U; j < W; j += 64U) {
                    vconv_f162f32(pCurP + j, hCurP + j, static_cast<uint8_t>(n), 1, 1, dstRowBlk, srcRowBlk);
                }
                if (even) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedH0 = true; }
                else { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); usedH1 = true; }

                if (nextN > 0U) {
                    if (even) { if (usedH1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); usedH1 = false; } }
                    else { if (usedH0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); usedH0 = false; } }
                    IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 0U, 8U);
                }

                pipe_barrier(PIPE_V);
                RawMaskAll();
                RawMulRows<W, kRowS>(pCurP, bwFP + wSrcSk * 8U, static_cast<uint8_t>(n));
                IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 8U, 8U);
                pipe_barrier(PIPE_V);

                constexpr uint8_t s3Blk = static_cast<uint8_t>(3U * (kRowS / 8U));
                if (n > 1U) {
                    uint8_t rep1 = static_cast<uint8_t>((n + 1U) / 3U);
                    for (uint32_t j = 0U; j < W; j += 64U) {
                        vadd(pCurP + kRowS + j, pCurP + kRowS + j, pCurP + j, rep1, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                    }
                    if (at > 0U && n > 2U) {
                        RawAdd<W>(pCurP + 2U * kRowS, pCurP + 2U * kRowS, prevFP);
                    }
                    IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 16U, 8U);
                    pipe_barrier(PIPE_V);
                    if (n > 2U) {
                        uint8_t rep2 = static_cast<uint8_t>(n / 3U);
                        for (uint32_t j = 0U; j < W; j += 64U) {
                            vadd(pCurP + 2U * kRowS + j, pCurP + 2U * kRowS + j, pCurP + kRowS + j, rep2, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                        }
                        pipe_barrier(PIPE_V);
                    }
                }

                uint32_t fullS = n / 3U;
                if (fullS > 1U) {
                    RawAdd<W>(pCurP + 5U * kRowS, pCurP + 5U * kRowS, pCurP + 2U * kRowS);
                    if (fullS > 3U) { RawAdd<W>(pCurP + 11U * kRowS, pCurP + 11U * kRowS, pCurP + 8U * kRowS); }
                    if (fullS > 5U) { RawAdd<W>(pCurP + 17U * kRowS, pCurP + 17U * kRowS, pCurP + 14U * kRowS); }
                    if (fullS > 7U) { RawAdd<W>(pCurP + 23U * kRowS, pCurP + 23U * kRowS, pCurP + 20U * kRowS); }
                    if (fullS > 9U) { RawAdd<W>(pCurP + 29U * kRowS, pCurP + 29U * kRowS, pCurP + 26U * kRowS); }
                    IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 24U, 8U);
                    pipe_barrier(PIPE_V);
                    if (fullS > 2U) {
                        RawAdd<W>(pCurP + 8U * kRowS, pCurP + 8U * kRowS, pCurP + 5U * kRowS);
                        if (fullS > 3U) { RawAdd<W>(pCurP + 11U * kRowS, pCurP + 11U * kRowS, pCurP + 5U * kRowS); }
                        if (fullS > 6U) { RawAdd<W>(pCurP + 20U * kRowS, pCurP + 20U * kRowS, pCurP + 17U * kRowS); }
                        if (fullS > 7U) { RawAdd<W>(pCurP + 23U * kRowS, pCurP + 23U * kRowS, pCurP + 17U * kRowS); }
                        pipe_barrier(PIPE_V);
                    }
                    if (fullS > 4U) {
                        RawAdd<W>(pCurP + 14U * kRowS, pCurP + 14U * kRowS, pCurP + 11U * kRowS);
                        if (fullS > 5U) { RawAdd<W>(pCurP + 17U * kRowS, pCurP + 17U * kRowS, pCurP + 11U * kRowS); }
                        if (fullS > 6U) { RawAdd<W>(pCurP + 20U * kRowS, pCurP + 20U * kRowS, pCurP + 11U * kRowS); }
                        if (fullS > 7U) { RawAdd<W>(pCurP + 23U * kRowS, pCurP + 23U * kRowS, pCurP + 11U * kRowS); }
                        pipe_barrier(PIPE_V);
                    }
                    if (fullS > 8U) {
                        RawAdd<W>(pCurP + 26U * kRowS, pCurP + 26U * kRowS, pCurP + 23U * kRowS);
                        if (fullS > 9U) { RawAdd<W>(pCurP + 29U * kRowS, pCurP + 29U * kRowS, pCurP + 23U * kRowS); }
                        pipe_barrier(PIPE_V);
                    }
                } else {
                    IssueGatherChunkH(hNextP, matGm, idxBaseP, colGmBase, cSk, nextAt, nextN, even, 24U, 8U);
                }

                uint32_t tCnt = GetTileCnt(tileIdx, tc0, tc1, tc2);
                if (tCnt > 0U) {
                    __ubuf__ const uint32_t* bPtr = tileBufP + (tileIdx << kBucketShift);
                    uint32_t base = 0U;
                    #pragma unroll(1)
                    while (base < tCnt) {
                        uint32_t bCnt = MinU32(MinU32(kEmitBatch, kEmitCap - emitFill), tCnt - base);
                        RawMaskAll();
                        uint32_t negFixMask = 0U;
                        #pragma unroll(1)
                        for (uint32_t m = 0U; m < bCnt; ++m) {
                            uint32_t pk = bPtr[base + m];
                            bool isNeg = ((pk & 0x80000000U) != 0U);
                            emitRowsP[emitFill + m] = (pk >> 8) & 0x7FFFFFU;
                            uint32_t loc = pk & 0xFFU;
                            uint32_t s = (loc * 11U) >> 5;
                            uint32_t r = loc - s * 3U;
                            __ubuf__ float* dst = emitFP + m * W;
                            if (!isNeg) {
                                if (r == 2U) { RawCopy<W>(dst, pCurP + loc * kRowS); }
                                else if (s == 0U) {
                                    if (at > 0U) { RawAdd<W>(dst, prevFP, pCurP + loc * kRowS); }
                                    else { RawCopy<W>(dst, pCurP + loc * kRowS); }
                                } else { RawAdd<W>(dst, pCurP + (s * 3U - 1U) * kRowS, pCurP + loc * kRowS); }
                            } else {
                                if (r == 2U) { RawSub<W>(dst, zeroFP, pCurP + loc * kRowS); }
                                else if (s == 0U && at == 0U) { RawSub<W>(dst, zeroFP, pCurP + loc * kRowS); }
                                else {
                                    if (s == 0U) { RawAdd<W>(dst, prevFP, pCurP + loc * kRowS); }
                                    else { RawAdd<W>(dst, pCurP + (s * 3U - 1U) * kRowS, pCurP + loc * kRowS); }
                                    negFixMask |= (1U << m);
                                }
                            }
                        }
                        pipe_barrier(PIPE_V);
                        if (negFixMask != 0U) {
                            uint32_t nm = negFixMask;
                            while (nm != 0U) {
                                uint32_t m = static_cast<uint32_t>(__builtin_ctz(nm));
                                nm &= nm - 1U;
                                RawSub<W>(emitFP + m * W, zeroFP, emitFP + m * W);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        bool oEven = ((outToggle & 1U) == 0U);
                        __ubuf__ half* curHP = oEven ? outH0P : outH1P;
                        if (emitFill == 0U) {
                            if (oEven) { if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); outBusy0 = false; } }
                            else { if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); outBusy1 = false; } }
                        }
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vconv_f322f16r(curHP + emitFill * W, emitFP, static_cast<uint8_t>(bCnt * (W / 64U)), 1, 1, 4, 8);
                        emitFill += bCnt;
                        base += bCnt;
                        if (emitFill >= kFlushThresh) {
                            if (!sync1Done) {
                                wait_flag_dev(14);
                                SetAtomicAdd<half>();
                                sync1Done = true;
                            }
                            FlushEmitBuf<half, W>(outGm, outH0P, outH1P, emitRowsP, outToggle, emitFill, outBusy0, outBusy1);
                        }
                        if (base < tCnt) { pipe_barrier(PIPE_V); }
                    }
                }

                RawMaskAll();
                uint32_t remTail = n - fullS * 3U;
                if (remTail == 0U) {
                    RawCopy<W>(prevFP, pCurP + (n - 1U) * kRowS);
                } else if (fullS == 0U) {
                    if (at > 0U) { RawAdd<W>(prevFP, prevFP, pCurP + (n - 1U) * kRowS); }
                    else { RawCopy<W>(prevFP, pCurP + (n - 1U) * kRowS); }
                } else {
                    RawAdd<W>(prevFP, pCurP + (fullS * 3U - 1U) * kRowS, pCurP + (n - 1U) * kRowS);
                }
            }
            if (emitFill > 0U) {
                if (!sync1Done) {
                    wait_flag_dev(14);
                    SetAtomicAdd<half>();
                    sync1Done = true;
                }
                FlushEmitBuf<half, W>(outGm, outH0P, outH1P, emitRowsP, outToggle, emitFill, outBusy0, outBusy1);
            }
            if (usedH0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            if (usedH1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
            if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
            if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }
        }
        if (!sync1Done) {
            wait_flag_dev(14);
            sync1Done = true;
        }

        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
        StaticFence<HardEvent::V_MTE3>();
        UbToGm(outF32Gm + static_cast<uint64_t>(g) * W, prevFP, 1, kRowBlkF32);
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0801);
        wait_flag_dev(8);

        __ubuf__ float* totP = reinterpret_cast<__ubuf__ float*>(ub + 2816U);      // mod512=256 Bank1! 41*2KB
        __ubuf__ float* diffFP = reinterpret_cast<__ubuf__ float*>(ub + 87040U);   // 12*2KB Bank0!
        __ubuf__ half* outH0P2 = reinterpret_cast<__ubuf__ half*>(ub + 111616U);   // 12*1KB Bank0!
        __ubuf__ half* outH1P2 = reinterpret_cast<__ubuf__ half*>(ub + 123904U);   // 12*1KB Bank0!
        __ubuf__ half* dispBufHP = reinterpret_cast<__ubuf__ half*>(ub + 136192U); // 12*1KB Bank0!

        GmToUb(totP + W, outF32Gm, 1, static_cast<uint16_t>(G * kRowBlkF32));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0e01);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        RawMaskAll();
        RawZero<W>(totP, 1U);
        ScanRowsRaw<W>(totP + W, G);

        if (nP2 > 0U) {
            SetAtomicAdd<half>();
            constexpr uint32_t kP2B = 12U;
            bool outBusy0 = false, outBusy1 = false;
            uint32_t bIdx = 0U;
            #pragma unroll(1)
            for (uint32_t base = 0U; base < nP2; base += kP2B, ++bIdx) {
                bool ev = ((bIdx & 1U) == 0U);
                uint32_t n = MinU32(kP2B, nP2 - base);
                __ubuf__ half* outHCur = ev ? outH0P2 : outH1P2;
                if (ev) { if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); outBusy0 = false; } }
                else { if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); outBusy1 = false; } }
                uint64_t r0p = 0ULL, r1p = 0ULL, r2p = 0ULL, r3p = 0ULL;
                RawMaskAll();
                #pragma unroll(1)
                for (uint32_t m = 0U; m < n; ++m) {
                    uint32_t pk = p2ListP[base + m];
                    PackRow16(m, pk >> 16, r0p, r1p, r2p, r3p);
                    uint32_t gA = pk & 0xFFU;
                    uint32_t gB = (pk >> 8) & 0xFFU;
                    RawSub<W>(diffFP + m * W, totP + gB * W, totP + gA * W);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f322f16r(outHCur, diffFP, static_cast<uint8_t>(n * (W / 64U)), 1, 1, 4, 8);
                if (ev) { SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0); }
                else { SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1); }
                #pragma unroll(1)
                for (uint32_t m = 0U; m < n; ++m) {
                    uint32_t r = UnpackRow16(m, r0p, r1p, r2p, r3p);
                    UbToGm(outGm + static_cast<uint64_t>(r) * W, outHCur + m * W, 1, kRowBlkT);
                }
                if (ev) { SetFlag<HardEvent::MTE3_V>(EVENT_ID0); outBusy0 = true; }
                else { SetFlag<HardEvent::MTE3_V>(EVENT_ID1); outBusy1 = true; }
            }
            if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); }
            if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        }

        if (dispCnt > 0U) {
            PipeBarrier<PIPE_MTE3>();
            SetAtomicNone();
            RawMaskAll();
            vector_dup(dispBufHP, hZero, static_cast<uint8_t>(dispCnt * (W / 128U)), 1, 1, 8, 0);
            StaticFence<HardEvent::V_MTE2>();
            uint32_t dm = dispNEMask;
            while (dm != 0U) {
                uint32_t i = static_cast<uint32_t>(__builtin_ctz(dm));
                dm &= dm - 1U;
                GmToUb(dispBufHP + i * W, outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, 1, kRowBlkT);
            }
            StaticFence<HardEvent::MTE2_MTE3>();
            wait_flag_dev(14);
            UbToGm(outGm + static_cast<uint64_t>(d0) * W, dispBufHP, 1, static_cast<uint16_t>(dispCnt * kRowBlkT));
            dm = dispNEMask;
            while (dm != 0U) {
                uint32_t i = static_cast<uint32_t>(__builtin_ctz(dm));
                dm &= dm - 1U;
                UbToGm(outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, zeroHP, 1, kRowBlkT);
            }
        } else {
            wait_flag_dev(14);
            PipeBarrier<PIPE_MTE3>();
            SetAtomicNone();
        }
        PipeBarrier<PIPE_ALL>();
    }

    // =========================================================================
    // Regime B (PATH 25): s13 Proven Fast 2-SyncAll + Bank-Padded Tile32 + Optional Single-RP / Split-Gather
    // =========================================================================
    __aicore__ inline void RunStreaming(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                        const SpmmSumTilingData& d) {
        if constexpr (kIsHalf && U4_FAST != 0) {
            RunEndpointAtomicF16Clean(rowptr, col, value, mat, out, d);
            return;
        }
        if constexpr (!kIsHalf && C6_FAST != 0) {
            RunStreamingF32Fast(rowptr, col, value, mat, out, d);
            return;
        }
        if constexpr (kIsHalf && U4_FAST != 0) {
            RunStreamingF16Fast(rowptr, col, value, mat, out, d);
            return;
        }
        if constexpr (!kIsHalf && C6_FAST != 0) {
            RunStreamingF32Fast(rowptr, col, value, mat, out, d);
            return;
        }
        SetAtomicNone();
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint64_t magic40 = ((1ULL << 40) + shard - 1) / shard;
        const uint32_t first = g * shard;
        const uint32_t count = first < d.edges ? MinU32(shard, d.edges - first) : 0;
        const uint32_t R = kIsHalf ? (2 * G) : G;
        const uint32_t rSave = R + 1;

        // s13 proven 8-core disp schedule or C6_DISP40 all-core balanced disp schedule
        uint32_t d0, dEnd, dispCnt, dispPerCore;
        if constexpr (C6_DISP40 != 0) {
            uint32_t baseD = rSave / G;
            uint32_t remD = rSave % G;
            d0 = g * baseD + MinU32(g, remD);
            dispCnt = baseD + (g < remD ? 1U : 0U);
            dEnd = d0 + dispCnt;
            dispPerCore = baseD + (remD > 0U ? 1U : 0U);
        } else {
            const uint32_t dispCores = MinU32(8U, G);
            dispPerCore = (rSave + dispCores - 1U) / dispCores;
            d0 = MinU32(rSave, g * dispPerCore);
            dEnd = MinU32(rSave, d0 + dispPerCore);
            dispCnt = dEnd - d0;
        }

        const uint32_t baseTot = d.rows / G;
        const uint32_t remTot = d.rows % G;
        const uint32_t myTot = baseTot + (g < remTot ? 1U : 0U);
        const uint32_t prefTot = g * baseTot + MinU32(g, remTot);
        uint32_t reg0, regRows;
        if (baseTot >= dispPerCore) {
            reg0 = rSave + (prefTot - d0);
            regRows = myTot - dispCnt;
        } else {
            const uint32_t regTotal = d.rows > rSave ? (d.rows - rSave) : 0U;
            const uint32_t regPerCore = (regTotal + G - 1U) / G;
            reg0 = rSave + g * regPerCore;
            uint32_t regEndFb = reg0 < d.rows ? MinU32(d.rows, reg0 + regPerCore) : reg0;
            regRows = regEndFb > reg0 ? regEndFb - reg0 : 0U;
        }
        const uint32_t regEnd = reg0 + regRows;

        constexpr uint32_t kTile = static_cast<uint32_t>(WIDE_TILE);
        constexpr uint32_t kTileShift = (kTile == 16U) ? 4U : 5U;
        constexpr uint32_t kTileMask = kTile - 1U;
        constexpr uint32_t kBatch = 4U;
        constexpr uint32_t kRowS = W + static_cast<uint32_t>(ROW_PAD);
        constexpr uint32_t kTileBytes = kTile * kRowS * 4U;
        constexpr uint32_t kBucketCap = 32U;
        constexpr uint32_t kBucketShift = 5U;
        constexpr uint32_t kOverlay = 3584U;
        constexpr uint32_t kTileBase = (ROW_PAD == 0) ? 19456U : 18944U;
        constexpr bool kCompactCtrl = (USE_GM_RP2 != 0 || STACK_CTRL != 0 || USE_STACK_STREAM != 0);

        pipe_.InitBuffer(arenaBuf_, 186 * 1024);
        auto arenaU8 = arenaBuf_.Get<uint8_t>();

        auto ownDisp = arenaU8[0].ReinterpretCast<uint32_t>();
        auto ownReg = arenaU8[64].ReinterpretCast<uint32_t>();
        auto freeSlot = arenaU8[kCompactCtrl ? 0U : 1024U].ReinterpretCast<uint32_t>();
        auto buf0 = arenaU8[kCompactCtrl ? 512U : 1536U].ReinterpretCast<T>();

        __ubuf__ T* buf0P = reinterpret_cast<__ubuf__ T*>(buf0.GetPhyAddr());

        auto idx = arenaU8[kOverlay + 0].ReinterpretCast<int32_t>();           // 3584..6655
        auto weightsF32 = arenaU8[kOverlay + 3072].ReinterpretCast<float>();   // 6656..9727
        auto bw = arenaU8[kOverlay + 6400].ReinterpretCast<float>();           // 9984..11007 (mod512=256, Bank 1!)
        auto prev = arenaU8[kOverlay + 7424].ReinterpretCast<float>();         // 11008..13055
        auto zero = arenaU8[kOverlay + 9472].ReinterpretCast<float>();         // 13056..15103
        auto tileBuf = arenaU8[kOverlay + 11520].ReinterpretCast<uint32_t>();  // 15104..18175
        auto zeroList = arenaU8[kOverlay + 14592].ReinterpretCast<uint32_t>(); // 18176..18431

        __ubuf__ const int32_t* idxP = reinterpret_cast<__ubuf__ const int32_t*>(idx.GetPhyAddr());
        __ubuf__ const float* bwP = reinterpret_cast<__ubuf__ const float*>(bw.GetPhyAddr());
        __ubuf__ float* prevP = reinterpret_cast<__ubuf__ float*>(prev.GetPhyAddr());
        __ubuf__ const float* zeroP = reinterpret_cast<__ubuf__ const float*>(zero.GetPhyAddr());
#if USE_STACK_STREAM
        uint32_t ownDispP[16];
        uint32_t ownRegP[264];
        uint32_t freeP[96];
        uint32_t tileBufP[24 * 32];
        uint32_t zeroListP[64];
#elif STACK_CTRL
        // Only ~0.8 KB touched stack for ultra-hot Pass 2 scalar control (keeps 3 KB tileBuf in UB!)
        uint32_t ownDispP[16];
        uint32_t ownRegP[264];
        uint32_t freeP[96];
        __ubuf__ uint32_t* tileBufP = reinterpret_cast<__ubuf__ uint32_t*>(tileBuf.GetPhyAddr());
        uint32_t zeroListP[64];
#else
        __ubuf__ uint32_t* ownDispP = reinterpret_cast<__ubuf__ uint32_t*>(ownDisp.GetPhyAddr());
        __ubuf__ uint32_t* ownRegP = reinterpret_cast<__ubuf__ uint32_t*>(ownReg.GetPhyAddr());
        __ubuf__ uint32_t* freeP = reinterpret_cast<__ubuf__ uint32_t*>(freeSlot.GetPhyAddr());
        __ubuf__ uint32_t* tileBufP = reinterpret_cast<__ubuf__ uint32_t*>(tileBuf.GetPhyAddr());
        __ubuf__ uint32_t* zeroListP = reinterpret_cast<__ubuf__ uint32_t*>(zeroList.GetPhyAddr());
#endif

        GlobalTensor<int64_t> rp;
        GlobalTensor<int32_t> columns;
        GlobalTensor<T> values;
        rp.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr));
        columns.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col));
        values.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(value));
        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGmBase = reinterpret_cast<__gm__ const int32_t*>(col) + first;
        __gm__ const T* matGm = reinterpret_cast<__gm__ const T*>(mat);
        __gm__ T* outGm = reinterpret_cast<__gm__ T*>(out);
        __gm__ float* outF32Gm = reinterpret_cast<__gm__ float*>(out);

        constexpr uint32_t kWeightsHOff = (C6_VRED != 0) ? (73728U + 67584U) : ((SINGLE_RP != 0 && EARLY_T0 != 0) ? 160896U : 124800U);
        if (count > 0) {
            if constexpr (C6_GM_COL == 0 || C6_WARM_COL != 0) {
                ReadGM(idx, columns[first], count);
                if constexpr (C6_VRED != 0 || (SINGLE_RP != 0 && EARLY_T0 != 0)) {
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                }
            }
            if constexpr (kIsHalf) {
                auto weightsH = arenaU8[kTileBase + kWeightsHOff].ReinterpretCast<half>();
                ReadGM(weightsH, values[first], count);
            } else {
                ReadGM(weightsF32, values[first], count);
            }
        }
        VZero<W>(zero);
        VZero<W>(prev);

        float fLow = (g == 0) ? -1.0f : static_cast<float>(static_cast<int32_t>(first));
        float fHigh = static_cast<float>(static_cast<int32_t>(first + count));
        uint32_t a0 = 0;
        uint32_t freeCount = 0;
        uint32_t zeroCnt = 0;
        uint32_t ownRegSkew = 0;
        uint64_t tc0 = 0ULL, tc1 = 0ULL, tc2 = 0ULL;
        bool bucketOverflow = false;

        // 1-SHOT rowptr scan + Tile-0 async overlap
        {
            if constexpr (C6_VRED != 0) {
                constexpr uint32_t kWarmChunkF32 = static_cast<uint32_t>(C6_WARM_CHUNK);
                constexpr uint32_t kP0Off = (!kIsHalf && kWarmChunkF32 > 36U) ? (kWarmChunkF32 * W * 4U) : 73728U;
                constexpr uint32_t kP0 = kTileBase + kP0Off;
                __ubuf__ uint8_t* p0Ub = reinterpret_cast<__ubuf__ uint8_t*>(arenaU8[kP0].GetPhyAddr());
                __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(p0Ub + 0U);
                __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(p0Ub + 0U);
                __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(p0Ub + 20480U);
                auto ids0 = arenaU8[kP0 + 40960U].ReinterpretCast<int32_t>();
                __ubuf__ int32_t* ids0I = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 40960U);
                __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(p0Ub + 61440U);
                __ubuf__ uint8_t* maskNEP = p0Ub + 64000U;
                __ubuf__ uint8_t* maskLP = p0Ub + 64768U;
                __ubuf__ uint8_t* maskRP = p0Ub + 65536U;
                __ubuf__ uint8_t* maskInP = p0Ub + 66304U;

                const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
                const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
                const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
                const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);

                GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                if constexpr (C6_WARM_MAT != 0) {
                    constexpr uint32_t kWarmChunk = kIsHalf ? 64U : kWarmChunkF32;
                    uint32_t wBase = (d.columns / G) * g;
                    uint32_t wCnt = (g + 1U == G) ? (d.columns - wBase) : (d.columns / G);
                    __ubuf__ T* warmDstP = reinterpret_cast<__ubuf__ T*>(arenaU8[kTileBase].GetPhyAddr());
                    for (uint32_t wr = 0U; wr < wCnt; wr += kWarmChunk) {
                        uint32_t wn = MinU32(kWarmChunk, wCnt - wr);
                        GmToUb(warmDstP, matGm + static_cast<uint64_t>(wBase + wr) * W, 1, static_cast<uint16_t>(wn * kRowBlkT));
                    }
                    PipeBarrier<PIPE_MTE2>();
                }

                set_mask_norm();
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 1ULL);
                vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);

                if (count > 0) {
                    if constexpr (C6_GM_COL == 0 || C6_WARM_COL != 0) {
                        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    }
                    uint32_t n0Spec = MinU32(kTile, count);
                    if constexpr (!kIsHalf) {
                        auto tile0Spec = arenaU8[kTileBase].ReinterpretCast<float>();
                        GatherMat<float, W, kRowS>(reinterpret_cast<__ubuf__ float*>(tile0Spec.GetPhyAddr()),
                                                   matGm, idxP, colGmBase, 0U, n0Spec);
                    } else {
                        auto half0Spec = arenaU8[kTileBase].ReinterpretCast<half>();
                        GatherMat<half, W, W>(reinterpret_cast<__ubuf__ half*>(half0Spec.GetPhyAddr()),
                                              matGm, idxP, colGmBase, 0U, n0Spec);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if constexpr (kIsHalf) {
                    if (count > 0) {
                        auto weightsH = arenaU8[kTileBase + kWeightsHOff].ReinterpretCast<half>();
                        Cast(weightsF32, weightsH, RoundMode::CAST_NONE, (count + 63U) & ~63U);
                    }
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0I), reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                          reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);

#if !(USE_STACK_STREAM || STACK_CTRL)
                if constexpr (USE_GM_RP2 == 0) {
                    if (regRows > 0) {
                        uint32_t regAl = reg0 & ~7U;
                        ownRegSkew = reg0 & 7U;
                        uint32_t cpCnt = (regRows + ownRegSkew + 1U + 7U) & ~7U;
                        DataCopy(ownReg, ids0[regAl].template ReinterpretCast<uint32_t>(), cpCnt);
                    }
                }
#endif
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_s322f32r(vals0P, ids0I, vRep, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P), reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                          reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vcmpv_gt(maskNEP, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
                vcmpvs_gt(maskLP, vals1P, fLow, cmpRep, 1, 1, 8, 8);
                vcmpvs_le(maskRP, vals1P, fHigh, cmpRep, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vand(reinterpret_cast<__ubuf__ int16_t*>(maskInP), reinterpret_cast<__ubuf__ int16_t*>(maskLP),
                     reinterpret_cast<__ubuf__ int16_t*>(maskRP), 3, 1, 1, 1, 8, 8, 8);
                StaticFence<HardEvent::V_S>();

                __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0I);
                __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskNEP);
                __ubuf__ const uint64_t* in64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskInP);

                a0 = ids0P[0];
                if constexpr (USE_GM_RP2 == 0) {
                    if (dispCnt > 0) {
                        for (uint32_t i = 0; i <= dispCnt; ++i) { ownDispP[i] = ids0P[d0 + i]; }
                    }
                    if (regRows > 0) {
#if (USE_STACK_STREAM || STACK_CTRL)
                        uint32_t regAl = reg0 & ~1U;
                        ownRegSkew = reg0 & 1U;
                        uint32_t pairs = (regRows + ownRegSkew + 2U) >> 1;
                        __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(ids0P + regAl);
                        for (uint32_t k = 0; k < pairs; ++k) {
                            uint64_t q = ids64[k];
                            ownRegP[k << 1] = static_cast<uint32_t>(q);
                            ownRegP[(k << 1) + 1U] = static_cast<uint32_t>(q >> 32);
                        }
#else
                        ownRegP[ownRegSkew + regRows] = ids0P[regEnd];
#endif
                    }
                }

                const uint32_t numWords64 = (d.rows + 63U) >> 6;
                for (uint32_t w = 0; w < numWords64 && freeCount < rSave; ++w) {
                    uint32_t rem = d.rows - (w << 6);
                    uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                    uint64_t curNE = ne64P[w] & validMask;
                    uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                    uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                    uint64_t fb = (~used) & validMask;
                    while (fb != 0ULL && freeCount < rSave) {
                        uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                        fb &= fb - 1ULL;
                        uint32_t slotId = (w << 6) + b;
                        if (slotId >= rSave) {
                            freeP[freeCount++] = slotId;
                        }
                    }
                }
                if (freeCount >= rSave) {
                    uint64_t cachedNE = (numWords64 > 0) ? ne64P[0] : 0ULL;
                    bool cachedValid = true;
                    for (uint32_t w = 0; w < numWords64; ++w) {
                        uint32_t rem = d.rows - (w << 6);
                        uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                        uint64_t curIn = in64P[w] & validMask;
                        if (curIn == 0ULL) {
                            cachedValid = false;
                            continue;
                        }
                        uint64_t curNE = (cachedValid ? cachedNE : ne64P[w]) & validMask;
                        uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                        cachedNE = nxtNE;
                        cachedValid = true;
                        uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                        uint64_t eb = curIn & used;
                        while (eb != 0ULL) {
                            uint32_t b = static_cast<uint32_t>(__builtin_ctzll(eb));
                            eb &= eb - 1ULL;
                            uint32_t row = (w << 6) + b;
                            uint32_t off = ids0P[row + 1U] - first;
                            uint32_t dstRow = (row < rSave) ? freeP[row] : row;
                            if (off == 0U) {
                                if (zeroCnt < 64U) { zeroListP[zeroCnt++] = dstRow; }
                                else { bucketOverflow = true; }
                            } else {
                                uint32_t e0 = off - 1U;
                                uint32_t tIdx = e0 >> kTileShift;
                                uint32_t loc = e0 & kTileMask;
                                uint32_t cOld = GetTileCnt(tIdx, tc0, tc1, tc2);
                                if (cOld < kBucketCap) {
                                    IncTileCnt(tIdx, tc0, tc1, tc2);
                                    tileBufP[(tIdx << kBucketShift) + cOld] = (dstRow << 8) | loc;
                                } else {
                                    bucketOverflow = true;
                                }
                            }
                        }
                    }
                }
            } else if constexpr (SINGLE_RP != 0) {
                constexpr uint32_t kP0Base = kTileBase + 73728U;
                auto ptr0 = arenaU8[kP0Base + 0].ReinterpretCast<int64_t>();
                auto vals0 = arenaU8[kP0Base + 0].ReinterpretCast<float>();
                auto vals1 = arenaU8[kP0Base + 20224].ReinterpretCast<float>();
                auto ids0 = arenaU8[kP0Base + 40448].ReinterpretCast<int32_t>();
                auto vals2 = arenaU8[kP0Base + 60672].ReinterpretCast<float>();
                auto maskNE0 = arenaU8[kP0Base + 80896].ReinterpretCast<uint8_t>();
                auto maskNE1 = arenaU8[kP0Base + 81600].ReinterpretCast<uint8_t>();
                auto maskL = arenaU8[kP0Base + 82304].ReinterpretCast<uint8_t>();
                auto maskR = arenaU8[kP0Base + 83008].ReinterpretCast<uint8_t>();
                auto maskUsed = arenaU8[kP0Base + 83712].ReinterpretCast<uint8_t>();
                auto maskEmit = arenaU8[kP0Base + 84416].ReinterpretCast<uint8_t>();
                auto offI32 = arenaU8[kP0Base + 85120].ReinterpretCast<int32_t>();

                GmToUb(reinterpret_cast<__ubuf__ int64_t*>(ptr0.GetPhyAddr()), rpGm, 1,
                       static_cast<uint16_t>((d.rows + 4U) / 4U));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                CreateVecIndex(offI32, int32_t{1}, 512U);
                PipeBarrier<PIPE_V>();
                ShiftLeft(offI32, offI32, int32_t{2}, 512U);

                if constexpr (EARLY_T0 != 0) {
                    if (count > 0) {
                        if constexpr (C6_GM_COL == 0) {
                            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                        }
                        uint32_t n0Spec = MinU32(kTile, count);
                        if constexpr (!kIsHalf) {
                            auto tile0Spec = arenaU8[kTileBase].ReinterpretCast<float>();
                            GatherMat<float, W, kRowS>(reinterpret_cast<__ubuf__ float*>(tile0Spec.GetPhyAddr()),
                                                       matGm, idxP, colGmBase, 0U, n0Spec);
                        } else {
                            auto half0Spec = arenaU8[kTileBase].ReinterpretCast<half>();
                            GatherMat<half, W, W>(reinterpret_cast<__ubuf__ half*>(half0Spec.GetPhyAddr()),
                                                  matGm, idxP, colGmBase, 0U, n0Spec);
                        }
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    }
                }

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                if constexpr (kIsHalf) {
                    if (count > 0) {
                        auto weightsH = arenaU8[kTileBase + kWeightsHOff].ReinterpretCast<half>();
                        Cast(weightsF32, weightsH, RoundMode::CAST_NONE, (count + 63U) & ~63U);
                    }
                }
                const uint32_t vecLen = (d.rows + 63U) & ~63U;
                const uint32_t castLen = (d.rows + 1U + 63U) & ~63U;
                Cast(ids0, ptr0, RoundMode::CAST_NONE, castLen);
                PipeBarrier<PIPE_V>();

#if !(USE_STACK_STREAM || STACK_CTRL)
                if (regRows > 0) {
                    uint32_t regAl = reg0 & ~7U;
                    ownRegSkew = reg0 & 7U;
                    uint32_t cpCnt = (regRows + ownRegSkew + 1U + 7U) & ~7U;
                    DataCopy(ownReg, ids0[regAl].template ReinterpretCast<uint32_t>(), cpCnt);
                }
#endif

                Cast(vals0, ids0, RoundMode::CAST_RINT, castLen);
                PipeBarrier<PIPE_V>();
                auto offU32 = offI32.ReinterpretCast<uint32_t>();
                for (uint32_t j = 0; j < vecLen; j += 512U) {
                    uint32_t ch = MinU32(512U, vecLen - j);
                    Gather(vals1[j], vals0[j], offU32, 0U, ch);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t j = 0; j < vecLen; j += 512U) {
                    uint32_t ch = MinU32(512U, vecLen - j);
                    Gather(vals2[j], vals1[j], offU32, 0U, ch);
                }
                PipeBarrier<PIPE_V>();
                Compare(maskNE0, vals1, vals0, CMPMODE::GT, vecLen);
                Compare(maskNE1, vals2, vals1, CMPMODE::GT, vecLen);
                CompareScalar(maskL, vals1, fLow, CMPMODE::GT, vecLen);
                CompareScalar(maskR, vals1, fHigh, CMPMODE::LE, vecLen);
                PipeBarrier<PIPE_V>();
                const uint32_t maskW16 = (vecLen >> 4) + 16U;
                Or(maskUsed.ReinterpretCast<uint16_t>(), maskNE0.ReinterpretCast<uint16_t>(),
                   maskNE1.ReinterpretCast<uint16_t>(), maskW16);
                And(maskEmit.ReinterpretCast<uint16_t>(), maskL.ReinterpretCast<uint16_t>(),
                    maskR.ReinterpretCast<uint16_t>(), maskW16);
                PipeBarrier<PIPE_V>();
                And(maskEmit.ReinterpretCast<uint16_t>(), maskEmit.ReinterpretCast<uint16_t>(),
                    maskUsed.ReinterpretCast<uint16_t>(), maskW16);
                StaticFence<HardEvent::V_S>();

                if constexpr (EARLY_T0 == 0) {
                    if (count > 0) {
                        uint32_t n0Spec = MinU32(kTile, count);
                        if constexpr (!kIsHalf) {
                            auto tile0Spec = arenaU8[kTileBase].ReinterpretCast<float>();
                            GatherMat<float, W, kRowS>(reinterpret_cast<__ubuf__ float*>(tile0Spec.GetPhyAddr()),
                                                       matGm, idxP, colGmBase, 0U, n0Spec);
                        } else {
                            auto half0Spec = arenaU8[kTileBase].ReinterpretCast<half>();
                            GatherMat<half, W, W>(reinterpret_cast<__ubuf__ half*>(half0Spec.GetPhyAddr()),
                                                  matGm, idxP, colGmBase, 0U, n0Spec);
                        }
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    }
                }

                __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0.GetPhyAddr());
                __ubuf__ const uint64_t* used64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskUsed.GetPhyAddr());
                __ubuf__ const uint64_t* emit64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskEmit.GetPhyAddr());

                a0 = ids0P[0];
                if (dispCnt > 0) {
                    for (uint32_t i = 0; i <= dispCnt; ++i) { ownDispP[i] = ids0P[d0 + i]; }
                }
#if (USE_STACK_STREAM || STACK_CTRL)
                if (regRows > 0) {
                    uint32_t regAl = reg0 & ~1U;
                    ownRegSkew = reg0 & 1U;
                    uint32_t pairs = (regRows + ownRegSkew + 2U) >> 1;
                    __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(ids0P + regAl);
                    for (uint32_t k = 0; k < pairs; ++k) {
                        uint64_t q = ids64[k];
                        ownRegP[k << 1] = static_cast<uint32_t>(q);
                        ownRegP[(k << 1) + 1U] = static_cast<uint32_t>(q >> 32);
                    }
                }
#endif

                const uint32_t numWords64 = (d.rows + 63U) >> 6;
                for (uint32_t w = 0; w < numWords64 && freeCount < rSave; ++w) {
                    uint32_t rem = d.rows - (w << 6);
                    uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                    uint64_t fb = (~used64P[w]) & validMask;
                    while (fb != 0ULL && freeCount < rSave) {
                        uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                        fb &= fb - 1ULL;
                        uint32_t slotId = (w << 6) + b;
                        if (slotId >= rSave && slotId + 1U < d.rows) {
                            freeP[freeCount++] = slotId;
                        }
                    }
                }
                if (freeCount >= rSave) {
                    for (uint32_t w = 0; w < numWords64; ++w) {
                        uint32_t rem = d.rows - (w << 6);
                        uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                        uint64_t eb = emit64P[w] & validMask;
                        while (eb != 0ULL) {
                            uint32_t b = static_cast<uint32_t>(__builtin_ctzll(eb));
                            eb &= eb - 1ULL;
                            uint32_t row = (w << 6) + b;
                            uint32_t off = ids0P[row + 1U] - first;
                            uint32_t dstRow = (row < rSave) ? freeP[row] : row;
                            if (off == 0U) {
                                if (zeroCnt < 64U) { zeroListP[zeroCnt++] = dstRow; }
                                else { bucketOverflow = true; }
                            } else {
                                uint32_t e0 = off - 1U;
                                uint32_t tIdx = e0 >> kTileShift;
                                uint32_t loc = e0 & kTileMask;
                                uint32_t cOld = GetTileCnt(tIdx, tc0, tc1, tc2);
                                if (cOld < kBucketCap) {
                                    IncTileCnt(tIdx, tc0, tc1, tc2);
                                    tileBufP[(tIdx << kBucketShift) + cOld] = (dstRow << 8) | loc;
                                } else {
                                    bucketOverflow = true;
                                }
                            }
                        }
                    }
                }
            } else {
                auto ptr0 = arenaU8[kTileBase + 0].ReinterpretCast<int64_t>();
                auto ptr1 = arenaU8[kTileBase + 40448].ReinterpretCast<int64_t>();
                auto ids0 = arenaU8[kTileBase + 80896].ReinterpretCast<int32_t>();
                auto ids1 = arenaU8[kTileBase + 101120].ReinterpretCast<int32_t>();
                auto maskNE = arenaU8[kTileBase + 121344].ReinterpretCast<uint8_t>();
                auto maskL = arenaU8[kTileBase + 122048].ReinterpretCast<uint8_t>();
                auto maskR = arenaU8[kTileBase + 122752].ReinterpretCast<uint8_t>();
                auto maskIn = arenaU8[kTileBase + 123456].ReinterpretCast<uint8_t>();

                GmToUb(reinterpret_cast<__ubuf__ int64_t*>(ptr0.GetPhyAddr()), rpGm, 1,
                       static_cast<uint16_t>((d.rows + 3U) / 4U));
                ReadGM(ptr1, rp[1], d.rows);
                StaticFence<HardEvent::MTE2_V>();

                if constexpr (kIsHalf) {
                    if (count > 0) {
                        auto weightsH = arenaU8[kTileBase + 124800].ReinterpretCast<half>();
                        Cast(weightsF32, weightsH, RoundMode::CAST_NONE, (count + 63U) & ~63U);
                    }
                }
                const uint32_t vecLen = (d.rows + 63U) & ~63U;
                Cast(ids0, ptr0, RoundMode::CAST_NONE, vecLen);
                Cast(ids1, ptr1, RoundMode::CAST_NONE, vecLen);
                PipeBarrier<PIPE_V>();

#if !(USE_STACK_STREAM || STACK_CTRL)
                if (regRows > 0) {
                    uint32_t regAl = reg0 & ~7U;
                    ownRegSkew = reg0 & 7U;
                    uint32_t cpCnt = (regRows + ownRegSkew + 1U + 7U) & ~7U;
                    DataCopy(ownReg, ids0[regAl].template ReinterpretCast<uint32_t>(), cpCnt);
                }
#endif

                auto vals0 = arenaU8[kTileBase + 0].ReinterpretCast<float>();
                auto vals1 = arenaU8[kTileBase + 20224].ReinterpretCast<float>();
                Cast(vals0, ids0, RoundMode::CAST_RINT, vecLen);
                Cast(vals1, ids1, RoundMode::CAST_RINT, vecLen);
                PipeBarrier<PIPE_V>();
                Compare(maskNE, vals1, vals0, CMPMODE::GT, vecLen);
                CompareScalar(maskL, vals1, fLow, CMPMODE::GT, vecLen);
                CompareScalar(maskR, vals1, fHigh, CMPMODE::LE, vecLen);
                PipeBarrier<PIPE_V>();
                And(maskIn.ReinterpretCast<uint16_t>(), maskL.ReinterpretCast<uint16_t>(),
                    maskR.ReinterpretCast<uint16_t>(), (vecLen >> 4) + 16U);
                StaticFence<HardEvent::V_S>();

                if (count > 0) {
                    uint32_t n0Spec = MinU32(kTile, count);
                    if constexpr (!kIsHalf) {
                        auto tile0Spec = arenaU8[kTileBase].ReinterpretCast<float>();
                        GatherMat<float, W, kRowS>(reinterpret_cast<__ubuf__ float*>(tile0Spec.GetPhyAddr()),
                                                   matGm, idxP, colGmBase, 0U, n0Spec);
                    } else {
                        auto half0Spec = arenaU8[kTileBase].ReinterpretCast<half>();
                        GatherMat<half, W, W>(reinterpret_cast<__ubuf__ half*>(half0Spec.GetPhyAddr()),
                                              matGm, idxP, colGmBase, 0U, n0Spec);
                    }
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }

                __ubuf__ const uint32_t* ids0P = reinterpret_cast<__ubuf__ const uint32_t*>(ids0.GetPhyAddr());
                __ubuf__ const uint32_t* ids1P = reinterpret_cast<__ubuf__ const uint32_t*>(ids1.GetPhyAddr());
                __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskNE.GetPhyAddr());
                __ubuf__ const uint64_t* in64P = reinterpret_cast<__ubuf__ const uint64_t*>(maskIn.GetPhyAddr());

                a0 = ids0P[0];
                if (dispCnt > 0) {
                    for (uint32_t i = 0; i < dispCnt; ++i) { ownDispP[i] = ids0P[d0 + i]; }
                    ownDispP[dispCnt] = ids1P[dEnd - 1U];
                }
                if (regRows > 0) {
#if (USE_STACK_STREAM || STACK_CTRL)
                    uint32_t regAl = reg0 & ~1U;
                    ownRegSkew = reg0 & 1U;
                    uint32_t pairs = (regRows + ownRegSkew + 1U) >> 1;
                    __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(ids0P + regAl);
                    for (uint32_t k = 0; k < pairs; ++k) {
                        uint64_t q = ids64[k];
                        ownRegP[k << 1] = static_cast<uint32_t>(q);
                        ownRegP[(k << 1) + 1U] = static_cast<uint32_t>(q >> 32);
                    }
#endif
                    ownRegP[ownRegSkew + regRows] = ids1P[regEnd - 1U];
                }

                const uint32_t numWords64 = (d.rows + 63U) >> 6;
                // Phase 0a: find rSave free slots first so Phase 0b pre-resolves dstRow directly!
                for (uint32_t w = 0; w < numWords64 && freeCount < rSave; ++w) {
                    uint32_t rem = d.rows - (w << 6);
                    uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                    uint64_t curNE = ne64P[w] & validMask;
                    uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                    uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                    uint64_t fb = (~used) & validMask;
                    while (fb != 0ULL && freeCount < rSave) {
                        uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                        fb &= fb - 1ULL;
                        uint32_t slotId = (w << 6) + b;
                        if (slotId >= rSave) {
                            freeP[freeCount++] = slotId;
                        }
                    }
                }
                if (freeCount >= rSave) {
                    uint64_t cachedNE = (numWords64 > 0) ? ne64P[0] : 0ULL;
                    bool cachedValid = true;
                    for (uint32_t w = 0; w < numWords64; ++w) {
                        uint32_t rem = d.rows - (w << 6);
                        uint64_t validMask = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                        uint64_t curIn = in64P[w] & validMask;
                        if (curIn == 0ULL) {
                            cachedValid = false;
                            continue;
                        }
                        uint64_t curNE = (cachedValid ? cachedNE : ne64P[w]) & validMask;
                        uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
                        cachedNE = nxtNE;
                        cachedValid = true;
                        uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
                        uint64_t eb = curIn & used;
                        while (eb != 0ULL) {
                            uint32_t b = static_cast<uint32_t>(__builtin_ctzll(eb));
                            eb &= eb - 1ULL;
                            uint32_t row = (w << 6) + b;
                            uint32_t off = ids1P[row] - first;
                            uint32_t dstRow = (row < rSave) ? freeP[row] : row;
                            if (off == 0U) {
                                if (zeroCnt < 64U) { zeroListP[zeroCnt++] = dstRow; }
                                else { bucketOverflow = true; }
                            } else {
                                uint32_t e0 = off - 1U;
                                uint32_t tIdx = e0 >> kTileShift;
                                uint32_t loc = e0 & kTileMask;
                                uint32_t cOld = GetTileCnt(tIdx, tc0, tc1, tc2);
                                if (cOld < kBucketCap) {
                                    IncTileCnt(tIdx, tc0, tc1, tc2);
                                    tileBufP[(tIdx << kBucketShift) + cOld] = (dstRow << 8) | loc;
                                } else {
                                    bucketOverflow = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        const bool owns0 = (OwnerOf(a0, magic40) == g);
        if (owns0 && a0 > 0U && freeCount >= rSave && !bucketOverflow) {
            uint32_t e0 = (a0 - first) - 1U;
            uint32_t sTile = e0 >> kTileShift;
            uint32_t sLoc = e0 & kTileMask;
            uint32_t cOld = GetTileCnt(sTile, tc0, tc1, tc2);
            if (cOld < kBucketCap) {
                IncTileCnt(sTile, tc0, tc1, tc2);
                tileBufP[(sTile << kBucketShift) + cOld] = (R << 8) | sLoc;
            } else {
                bucketOverflow = true;
            }
        }

        if (freeCount < rSave || bucketOverflow) {
            if (count > 0) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            PipeBarrier<PIPE_ALL>();
            DirectFallback<T, W>(rowptr, col, value, mat, out, d, arenaU8);
            return;
        }

        if ((owns0 && a0 == 0U) || zeroCnt > 0U) {
            if constexpr (kIsHalf) {
                auto zH = arenaU8[kTileBase + 74240].ReinterpretCast<half>();
                Duplicate(zH, static_cast<half>(0.0f), W);
                StaticFence<HardEvent::V_MTE3>();
                __ubuf__ const half* zHP = reinterpret_cast<__ubuf__ const half*>(zH.GetPhyAddr());
                if (owns0 && a0 == 0U) {
                    UbToGm(outGm + static_cast<uint64_t>(R) * W, zHP, 1, kRowBlkT);
                }
                for (uint32_t i = 0; i < zeroCnt; ++i) {
                    UbToGm(outGm + static_cast<uint64_t>(zeroListP[i]) * W, zHP, 1, kRowBlkT);
                }
                StaticFence<HardEvent::MTE3_V>();
            } else {
                StaticFence<HardEvent::V_MTE3>();
                if (owns0 && a0 == 0U) {
                    UbToGm(outGm + static_cast<uint64_t>(R) * W, zeroP, 1, kRowBlkT);
                }
                for (uint32_t i = 0; i < zeroCnt; ++i) {
                    UbToGm(outGm + static_cast<uint64_t>(zeroListP[i]) * W, zeroP, 1, kRowBlkT);
                }
            }
        }

        // 2. Pass 1: Double-Buffered Ping-Pong Fenwick Streaming (SG=4 or SG=8 interleaved)!
        if (count > 0) {
            if constexpr (!kIsHalf) {
                auto tile0 = arenaU8[kTileBase].ReinterpretCast<float>();
                auto tile1 = arenaU8[kTileBase + kTileBytes].ReinterpretCast<float>();
                __ubuf__ float* tile0P = reinterpret_cast<__ubuf__ float*>(tile0.GetPhyAddr());
                __ubuf__ float* tile1P = reinterpret_cast<__ubuf__ float*>(tile1.GetPhyAddr());
                constexpr uint32_t kBatchF32 = (FEN_BATCH5 != 0) ? 5U : 4U;
                constexpr uint32_t kEmitOff = kTileBase + 2U * kTileBytes;
                auto emit0 = arenaU8[kEmitOff].ReinterpretCast<float>();
                auto emit1 = arenaU8[kEmitOff + kBatchF32 * W * 4U].ReinterpretCast<float>();
                __ubuf__ float* emit0P = reinterpret_cast<__ubuf__ float*>(emit0.GetPhyAddr());
                __ubuf__ float* emit1P = reinterpret_cast<__ubuf__ float*>(emit1.GetPhyAddr());
                bool used0 = false, used1 = false;
                bool emitBusy0 = false, emitBusy1 = false;
                uint32_t emitToggle = 0;

                uint32_t tileIdx = 0;
                for (uint32_t at = 0; at < count; at += kTile, ++tileIdx) {
                    bool even = ((tileIdx & 1U) == 0U);
                    uint32_t n = MinU32(kTile, count - at);
                    __ubuf__ float* pCurP = even ? tile0P : tile1P;
                    __ubuf__ float* pNextP = even ? tile1P : tile0P;
                    uint32_t nextAt = at + kTile;
                    uint32_t nextN = (nextAt < count) ? MinU32(kTile, count - nextAt) : 0U;

                    if constexpr (C6_VRED != 0) {
                        RawMaskAll();
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(bwP)),
                              reinterpret_cast<__ubuf__ uint32_t*>(weightsF32[at].GetPhyAddr()),
                              1, 8, static_cast<uint8_t>((n + 7U) >> 3));
                    } else {
                        Brcb(bw, weightsF32[at], static_cast<uint8_t>((n + 7U) / 8U), BrcbRepeatParams{1, 8});
                    }

                    if (nextN > 0U) {
                        if (even) { if (used1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); used1 = false; } }
                        else { if (used0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); used0 = false; } }
                        if constexpr (SPLIT_GATHER == 8) {
                            IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 0U, 4U);
                        } else if constexpr (SPLIT_GATHER == 4) {
                            IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 0U, 8U);
                        } else if constexpr (SPLIT_GATHER != 0) {
                            IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 0U, 16U);
                        } else {
                            IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 0U, nextN);
                        }
                    }

                    if (even) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                    else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }

                    if constexpr (SPLIT_GATHER == 8) {
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 4U, 4U);
                    } else if constexpr (SPLIT_GATHER == 4) {
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 8U, 8U);
                    }

                    PipeBarrier<PIPE_V>();
                    RawMaskAll();
                    if constexpr (SPLIT_GATHER == 8) {
                        uint32_t h1 = MinU32(16U, n);
                        RawMulRows<W, kRowS>(pCurP, bwP, static_cast<uint8_t>(h1));
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 8U, 4U);
                        if (n > 16U) {
                            RawMulRows<W, kRowS>(pCurP + 16U * kRowS, bwP + 16U * 8U, static_cast<uint8_t>(n - 16U));
                        }
                        pipe_barrier(PIPE_V);
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 12U, 4U);

                        constexpr uint8_t stride2Blk = static_cast<uint8_t>(2 * (kRowS / 8));
                        uint32_t pairs = n >> 1;
                        if (pairs > 0) {
                            for (uint32_t j = 0; j < W; j += 64) {
                                vadd(pCurP + kRowS + j, pCurP + kRowS + j, pCurP + j,
                                     static_cast<uint8_t>(pairs), 1, 1, 1, stride2Blk, stride2Blk, stride2Blk);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 16U, 4U);
                        if (n >= 4) {
                            for (uint32_t pos = 3; pos < n; pos += 4) {
                                RawAdd<W>(pCurP + pos * kRowS, pCurP + pos * kRowS, pCurP + (pos - 2) * kRowS);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 20U, 4U);
                        if (n >= 8) {
                            for (uint32_t pos = 7; pos < n; pos += 8) {
                                RawAdd<W>(pCurP + pos * kRowS, pCurP + pos * kRowS, pCurP + (pos - 4) * kRowS);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 24U, 4U);
                        if (n >= 16) {
                            RawAdd<W>(pCurP + 15 * kRowS, pCurP + 15 * kRowS, pCurP + 7 * kRowS);
                            if (n >= 32) { RawAdd<W>(pCurP + 31 * kRowS, pCurP + 31 * kRowS, pCurP + 23 * kRowS); }
                            pipe_barrier(PIPE_V);
                        }
                        if (n >= 32) {
                            RawAdd<W>(pCurP + 31 * kRowS, pCurP + 31 * kRowS, pCurP + 15 * kRowS);
                            pipe_barrier(PIPE_V);
                        }
                    } else if constexpr (C6_STRIPE3 != 0) {
                        // 2-Stage 10x3 Stripe-Prefix + O(1) 1-Hop Emit (zero FenwickBatch while-barriers!)
                        RawMulRows<W, kRowS>(pCurP, bwP, static_cast<uint8_t>(n));
                        pipe_barrier(PIPE_V);
                        if constexpr (SPLIT_GATHER == 4) { IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 16U, 8U); }
                        constexpr uint8_t s3Blk = static_cast<uint8_t>(3U * (kRowS / 8U));
                        if (n > 1U) {
                            uint8_t rep1 = static_cast<uint8_t>((n + 1U) / 3U);
                            for (uint32_t j = 0U; j < W; j += 64U) {
                                vadd(pCurP + kRowS + j, pCurP + kRowS + j, pCurP + j, rep1, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                            }
                            if constexpr (C6_S3_PREVFUSE != 0) {
                                if (at > 0U && n > 2U) {
                                    RawAdd<W>(pCurP + 2U * kRowS, pCurP + 2U * kRowS, prevP);
                                }
                            }
                            pipe_barrier(PIPE_V);
                            if (n > 2U) {
                                uint8_t rep2 = static_cast<uint8_t>(n / 3U);
                                for (uint32_t j = 0U; j < W; j += 64U) {
                                    vadd(pCurP + 2U * kRowS + j, pCurP + 2U * kRowS + j, pCurP + kRowS + j, rep2, 1, 1, 1, s3Blk, s3Blk, s3Blk);
                                }
                                pipe_barrier(PIPE_V);
                            }
                        }
                        uint32_t fullS = n / 3U;
                        if (fullS > 1U) {
                            for (uint32_t step = 1U; step < fullS; step <<= 1U) {
                                for (uint32_t base = 0U; base + step < fullS; base += (step << 1U)) {
                                    uint32_t srcIdx = (base + step) * 3U - 1U;
                                    uint32_t hi = MinU32(base + (step << 1U), fullS);
                                    for (uint32_t ds = base + step; ds < hi; ++ds) {
                                        uint32_t dstIdx = ds * 3U + 2U;
                                        RawAdd<W>(pCurP + dstIdx * kRowS, pCurP + dstIdx * kRowS, pCurP + srcIdx * kRowS);
                                    }
                                }
                                pipe_barrier(PIPE_V);
                            }
                        }
                        if constexpr (C6_S3_PREVFUSE == 0) {
                            if (fullS > 0U && at > 0U) {
                                for (uint32_t j = 0U; j < W; j += 64U) {
                                    vadd(pCurP + 2U * kRowS + j, pCurP + 2U * kRowS + j, prevP + j,
                                         static_cast<uint8_t>(fullS), 1, 1, 1, s3Blk, s3Blk, 0);
                                }
                                pipe_barrier(PIPE_V);
                            }
                        }
                        if constexpr (SPLIT_GATHER == 4 && C6_SG4_LATE == 0) { IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 24U, 8U); }
                    } else {
                        RawMulRows<W, kRowS>(pCurP, bwP, static_cast<uint8_t>(n));
                        pipe_barrier(PIPE_V);
                        if constexpr (SPLIT_GATHER == 4) { IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 16U, 8U); }
                        FenwickUpSweep<W, kRowS>(pCurP, n);
                        if constexpr (SPLIT_GATHER == 4 && C6_SG4_LATE == 0) { IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 24U, 8U); }
                        else if constexpr (SPLIT_GATHER != 0 && SPLIT_GATHER != 4) { IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 16U, 16U); }
                    }

                    uint32_t tCnt = GetTileCnt(tileIdx, tc0, tc1, tc2);
                    if (tCnt > 0U) {
#if USE_STACK_STREAM
                        const uint32_t* bPtr = tileBufP + (tileIdx << kBucketShift);
#else
                        __ubuf__ const uint32_t* bPtr = tileBufP + (tileIdx << kBucketShift);
#endif
                        for (uint32_t base = 0; base < tCnt; base += kBatchF32) {
                            uint32_t bCnt = MinU32(kBatchF32, tCnt - base);
                            uint32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0;
                            uint32_t d0r = 0, d1r = 0, d2r = 0, d3r = 0, d4r = 0;
#if USE_STACK_STREAM
                            { uint32_t pk = bPtr[base]; d0r = pk >> 8; i0 = (pk & 0xFFU) + 1U; }
                            if (bCnt > 1U) { uint32_t pk = bPtr[base + 1U]; d1r = pk >> 8; i1 = (pk & 0xFFU) + 1U; }
                            if (bCnt > 2U) { uint32_t pk = bPtr[base + 2U]; d2r = pk >> 8; i2 = (pk & 0xFFU) + 1U; }
                            if (bCnt > 3U) { uint32_t pk = bPtr[base + 3U]; d3r = pk >> 8; i3 = (pk & 0xFFU) + 1U; }
                            if constexpr (FEN_BATCH5 != 0) {
                                if (bCnt > 4U) { uint32_t pk = bPtr[base + 4U]; d4r = pk >> 8; i4 = (pk & 0xFFU) + 1U; }
                            }
#else
                            if constexpr (FEN_BATCH5 == 0) {
                                __ubuf__ const uint64_t* b64 = reinterpret_cast<__ubuf__ const uint64_t*>(bPtr + base);
                                if (bCnt >= 2U) {
                                    uint64_t q0 = b64[0];
                                    uint32_t pk0 = static_cast<uint32_t>(q0);
                                    uint32_t pk1 = static_cast<uint32_t>(q0 >> 32);
                                    d0r = pk0 >> 8; i0 = (pk0 & 0xFFU) + 1U;
                                    d1r = pk1 >> 8; i1 = (pk1 & 0xFFU) + 1U;
                                } else {
                                    uint32_t pk0 = bPtr[base];
                                    d0r = pk0 >> 8; i0 = (pk0 & 0xFFU) + 1U;
                                }
                                if (bCnt >= 4U) {
                                    uint64_t q1 = b64[1];
                                    uint32_t pk2 = static_cast<uint32_t>(q1);
                                    uint32_t pk3 = static_cast<uint32_t>(q1 >> 32);
                                    d2r = pk2 >> 8; i2 = (pk2 & 0xFFU) + 1U;
                                    d3r = pk3 >> 8; i3 = (pk3 & 0xFFU) + 1U;
                                } else if (bCnt == 3U) {
                                    uint32_t pk2 = bPtr[base + 2U];
                                    d2r = pk2 >> 8; i2 = (pk2 & 0xFFU) + 1U;
                                }
                            } else {
                                if ((base & 1U) == 0U && bCnt >= 2U) {
                                    __ubuf__ const uint64_t* b64 = reinterpret_cast<__ubuf__ const uint64_t*>(bPtr + base);
                                    uint64_t q0 = b64[0];
                                    uint32_t pk0 = static_cast<uint32_t>(q0);
                                    uint32_t pk1 = static_cast<uint32_t>(q0 >> 32);
                                    d0r = pk0 >> 8; i0 = (pk0 & 0xFFU) + 1U;
                                    d1r = pk1 >> 8; i1 = (pk1 & 0xFFU) + 1U;
                                    if (bCnt >= 4U) {
                                        uint64_t q1 = b64[1];
                                        uint32_t pk2 = static_cast<uint32_t>(q1);
                                        uint32_t pk3 = static_cast<uint32_t>(q1 >> 32);
                                        d2r = pk2 >> 8; i2 = (pk2 & 0xFFU) + 1U;
                                        d3r = pk3 >> 8; i3 = (pk3 & 0xFFU) + 1U;
                                        if (bCnt >= 5U) { uint32_t pk4 = bPtr[base + 4U]; d4r = pk4 >> 8; i4 = (pk4 & 0xFFU) + 1U; }
                                    } else if (bCnt == 3U) {
                                        uint32_t pk2 = bPtr[base + 2U]; d2r = pk2 >> 8; i2 = (pk2 & 0xFFU) + 1U;
                                    }
                                } else {
                                    uint32_t pk0 = bPtr[base]; d0r = pk0 >> 8; i0 = (pk0 & 0xFFU) + 1U;
                                    if (bCnt > 1U) { uint32_t pk = bPtr[base + 1U]; d1r = pk >> 8; i1 = (pk & 0xFFU) + 1U; }
                                    if (bCnt > 2U) { uint32_t pk = bPtr[base + 2U]; d2r = pk >> 8; i2 = (pk & 0xFFU) + 1U; }
                                    if (bCnt > 3U) { uint32_t pk = bPtr[base + 3U]; d3r = pk >> 8; i3 = (pk & 0xFFU) + 1U; }
                                    if (bCnt > 4U) { uint32_t pk = bPtr[base + 4U]; d4r = pk >> 8; i4 = (pk & 0xFFU) + 1U; }
                                }
                            }
#endif
                            bool eEven = ((emitToggle & 1U) == 0U);
                            ++emitToggle;
                            __ubuf__ float* curEmitP = eEven ? emit0P : emit1P;
                            if (eEven) {
                                if (emitBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); emitBusy0 = false; }
                            } else {
                                if (emitBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); emitBusy1 = false; }
                            }
                            if constexpr (C6_STRIPE3 != 0) {
                                // O(1) 1-hop emit: ALL bCnt rows completely independent, ZERO internal pipe_barrier!
                                RawMaskAll();
                                for (uint32_t k = 0U; k < bCnt; ++k) {
                                    uint32_t loc = ((k < 2U) ? ((k == 0U) ? i0 : i1) : ((k < 4U) ? ((k == 2U) ? i2 : i3) : i4)) - 1U;
                                    uint32_t s = (loc * 11U) >> 5;
                                    uint32_t r = loc - s * 3U;
                                    if (r == 2U) {
                                        RawCopy<W>(curEmitP + k * W, pCurP + loc * kRowS);
                                    } else if (s == 0U) {
                                        if (at > 0U) { RawAdd<W>(curEmitP + k * W, prevP, pCurP + loc * kRowS); }
                                        else { RawCopy<W>(curEmitP + k * W, pCurP + loc * kRowS); }
                                    } else {
                                        RawAdd<W>(curEmitP + k * W, pCurP + (s * 3U - 1U) * kRowS, pCurP + loc * kRowS);
                                    }
                                }
                            } else if constexpr (FEN_BATCH5 != 0) {
                                FenwickBatch5<W, kRowS, false>(curEmitP, pCurP, prevP, at > 0, bCnt, i0, i1, i2, i3, i4);
                            } else {
                                FenwickBatch4<W, kRowS, false>(curEmitP, pCurP, prevP, at > 0, bCnt, i0, i1, i2, i3);
                            }
                            if (eEven) {
                                SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                            } else {
                                SetFlag<HardEvent::V_MTE3>(EVENT_ID3); WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                            }
                            if (bCnt > 0U) { UbToGm(outGm + static_cast<uint64_t>(d0r) * W, curEmitP + 0 * W, 1, kRowBlkT); }
                            if (bCnt > 1U) { UbToGm(outGm + static_cast<uint64_t>(d1r) * W, curEmitP + 1 * W, 1, kRowBlkT); }
                            if (bCnt > 2U) { UbToGm(outGm + static_cast<uint64_t>(d2r) * W, curEmitP + 2 * W, 1, kRowBlkT); }
                            if (bCnt > 3U) { UbToGm(outGm + static_cast<uint64_t>(d3r) * W, curEmitP + 3 * W, 1, kRowBlkT); }
                            if constexpr (FEN_BATCH5 != 0) {
                                if (bCnt > 4U) { UbToGm(outGm + static_cast<uint64_t>(d4r) * W, curEmitP + 4 * W, 1, kRowBlkT); }
                            }
                            if (eEven) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); emitBusy0 = true; }
                            else { SetFlag<HardEvent::MTE3_V>(EVENT_ID3); emitBusy1 = true; }
                        }
                    }
                    if constexpr (SPLIT_GATHER == 8) {
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 28U, 4U);
                    } else if constexpr (SPLIT_GATHER == 4 && C6_SG4_LATE != 0) {
                        IssueGatherChunk<W, kRowS>(pNextP, matGm, idxP, colGmBase, nextAt, nextN, even, 24U, 8U);
                    }

                    RawMaskAll();
                    if constexpr (C6_STRIPE3 != 0) {
                        if (tCnt > 0U) { pipe_barrier(PIPE_V); }
                        uint32_t fullS = n / 3U;
                        uint32_t remTail = n - fullS * 3U;
                        if (remTail == 0U) {
                            RawCopy<W>(prevP, pCurP + (n - 1U) * kRowS);
                        } else if (fullS == 0U) {
                            if (at > 0U) { RawAdd<W>(prevP, prevP, pCurP + (n - 1U) * kRowS); }
                            else { RawCopy<W>(prevP, pCurP + (n - 1U) * kRowS); }
                        } else {
                            RawAdd<W>(prevP, pCurP + (fullS * 3U - 1U) * kRowS, pCurP + (n - 1U) * kRowS);
                        }
                    } else {
                        uint32_t tRem = n;
                        while (tRem != 0U) {
                            RawAdd<W>(prevP, prevP, pCurP + (tRem - 1U) * kRowS);
                            tRem &= tRem - 1U;
                            if (tRem != 0U) { pipe_barrier(PIPE_V); }
                        }
                    }
                    if (even) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); used0 = true; }
                    else { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); used1 = true; }
                }
                if (used0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                if (used1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                if (emitBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
                if (emitBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }
            } else {
                auto half0 = arenaU8[kTileBase].ReinterpretCast<half>();
                auto half1 = arenaU8[kTileBase + kTile * W * 2U].ReinterpretCast<half>();
                auto p = arenaU8[kTileBase + 2U * kTile * W * 2U].ReinterpretCast<float>();
                constexpr uint32_t kF16EmitOff = kTileBase + 2U * kTile * W * 2U + kTileBytes + 256U;
                auto emitF = arenaU8[kF16EmitOff].ReinterpretCast<float>();
                auto outBatchH0 = arenaU8[kF16EmitOff + kBatch * W * 4U].ReinterpretCast<half>();
                auto outBatchH1 = arenaU8[kF16EmitOff + kBatch * W * 4U + kBatch * W * 2U].ReinterpretCast<half>();
                __ubuf__ half* h0P = reinterpret_cast<__ubuf__ half*>(half0.GetPhyAddr());
                __ubuf__ half* h1P = reinterpret_cast<__ubuf__ half*>(half1.GetPhyAddr());
                __ubuf__ float* pP = reinterpret_cast<__ubuf__ float*>(p.GetPhyAddr());
                __ubuf__ float* emitFP = reinterpret_cast<__ubuf__ float*>(emitF.GetPhyAddr());
                __ubuf__ const half* outBH0P = reinterpret_cast<__ubuf__ const half*>(outBatchH0.GetPhyAddr());
                __ubuf__ const half* outBH1P = reinterpret_cast<__ubuf__ const half*>(outBatchH1.GetPhyAddr());
                bool usedH0 = false, usedH1 = false, outBusy0 = false, outBusy1 = false;
                uint32_t outToggle = 0;

                uint32_t tileIdx = 0;
                for (uint32_t at = 0; at < count; at += kTile, ++tileIdx) {
                    bool even = ((tileIdx & 1U) == 0U);
                    uint32_t n = MinU32(kTile, count - at);
                    auto hCur = even ? half0 : half1;
                    __ubuf__ half* hNextP = even ? h1P : h0P;
                    uint32_t nextAt = at + kTile;
                    uint32_t nextN = (nextAt < count) ? MinU32(kTile, count - nextAt) : 0U;

                    if constexpr (C6_VRED != 0) {
                        RawMaskAll();
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(bwP)),
                              reinterpret_cast<__ubuf__ uint32_t*>(weightsF32[at].GetPhyAddr()),
                              1, 8, static_cast<uint8_t>((n + 7U) >> 3));
                    } else {
                        Brcb(bw, weightsF32[at], static_cast<uint8_t>((n + 7U) / 8U), BrcbRepeatParams{1, 8});
                    }

                    if (nextN > 0U) {
                        if (even) { if (usedH1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); usedH1 = false; } }
                        else { if (usedH0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); usedH0 = false; } }
                        if constexpr (SPLIT_GATHER != 0) {
                            uint32_t nH1 = MinU32(16U, nextN);
                            GatherMat<half, W, W>(hNextP, matGm, idxP, colGmBase, nextAt, nH1);
                            if (nextN <= 16U) {
                                if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                                else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                            }
                        } else {
                            GatherMat<half, W, W>(hNextP, matGm, idxP, colGmBase, nextAt, nextN);
                            if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                            else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                        }
                    }

                    if (even) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                    else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }

                    if constexpr (kRowS == W) {
                        Cast(p, hCur, RoundMode::CAST_NONE, n * W);
                    } else {
                        UnaryRepeatParams rpCast{1, 1, static_cast<uint8_t>(kRowS / 8), static_cast<uint8_t>(W / 16)};
                        for (uint32_t j = 0; j < W; j += 64) {
                            Cast<float, half, true>(p[j], hCur[j], RoundMode::CAST_NONE, uint64_t{64},
                                                    static_cast<uint8_t>(n), rpCast);
                        }
                    }
                    if (even) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedH0 = true; }
                    else { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); usedH1 = true; }
                    PipeBarrier<PIPE_V>();
                    RawMaskAll();
                    RawMulRows<W, kRowS>(pP, bwP, static_cast<uint8_t>(n));
                    pipe_barrier(PIPE_V);
                    FenwickUpSweep<W, kRowS>(pP, n);

                    if constexpr (SPLIT_GATHER != 0) {
                        if (nextN > 16U) {
                            GatherMat<half, W, W>(hNextP + 16U * W, matGm, idxP, colGmBase, nextAt + 16U, nextN - 16U);
                            if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                            else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                        }
                    }

                    uint32_t tCnt = GetTileCnt(tileIdx, tc0, tc1, tc2);
                    if (tCnt > 0U) {
#if USE_STACK_STREAM
                        const uint32_t* bPtr = tileBufP + (tileIdx << kBucketShift);
#else
                        __ubuf__ const uint32_t* bPtr = tileBufP + (tileIdx << kBucketShift);
#endif
                        for (uint32_t base = 0; base < tCnt; base += kBatch) {
                            uint32_t bCnt = MinU32(kBatch, tCnt - base);
                            uint32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                            uint32_t d0r = 0, d1r = 0, d2r = 0, d3r = 0;
#if USE_STACK_STREAM
                            { uint32_t pk = bPtr[base]; d0r = pk >> 8; i0 = (pk & 0xFFU) + 1U; }
                            if (bCnt > 1U) { uint32_t pk = bPtr[base + 1U]; d1r = pk >> 8; i1 = (pk & 0xFFU) + 1U; }
                            if (bCnt > 2U) { uint32_t pk = bPtr[base + 2U]; d2r = pk >> 8; i2 = (pk & 0xFFU) + 1U; }
                            if (bCnt > 3U) { uint32_t pk = bPtr[base + 3U]; d3r = pk >> 8; i3 = (pk & 0xFFU) + 1U; }
#else
                            __ubuf__ const uint64_t* b64 = reinterpret_cast<__ubuf__ const uint64_t*>(bPtr + base);
                            if (bCnt >= 2U) {
                                uint64_t q0 = b64[0];
                                uint32_t pk0 = static_cast<uint32_t>(q0);
                                uint32_t pk1 = static_cast<uint32_t>(q0 >> 32);
                                d0r = pk0 >> 8; i0 = (pk0 & 0xFFU) + 1U;
                                d1r = pk1 >> 8; i1 = (pk1 & 0xFFU) + 1U;
                            } else {
                                uint32_t pk0 = bPtr[base];
                                d0r = pk0 >> 8; i0 = (pk0 & 0xFFU) + 1U;
                            }
                            if (bCnt >= 4U) {
                                uint64_t q1 = b64[1];
                                uint32_t pk2 = static_cast<uint32_t>(q1);
                                uint32_t pk3 = static_cast<uint32_t>(q1 >> 32);
                                d2r = pk2 >> 8; i2 = (pk2 & 0xFFU) + 1U;
                                d3r = pk3 >> 8; i3 = (pk3 & 0xFFU) + 1U;
                            } else if (bCnt == 3U) {
                                uint32_t pk2 = bPtr[base + 2U];
                                d2r = pk2 >> 8; i2 = (pk2 & 0xFFU) + 1U;
                            }
#endif
                            FenwickBatch4<W, kRowS>(emitFP, pP, prevP, at > 0, bCnt, i0, i1, i2, i3);
                            bool oEven = ((outToggle & 1U) == 0U);
                            ++outToggle;
                            __ubuf__ const half* curHP = oEven ? outBH0P : outBH1P;
                            if (oEven) {
                                if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); outBusy0 = false; }
                                Cast(outBatchH0, emitF, RoundMode::CAST_RINT, bCnt * W);
                                SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                            } else {
                                if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); outBusy1 = false; }
                                Cast(outBatchH1, emitF, RoundMode::CAST_RINT, bCnt * W);
                                SetFlag<HardEvent::V_MTE3>(EVENT_ID3); WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                            }
                            if (bCnt > 0U) { UbToGm(outGm + static_cast<uint64_t>(d0r) * W, curHP + 0 * W, 1, kRowBlkT); }
                            if (bCnt > 1U) { UbToGm(outGm + static_cast<uint64_t>(d1r) * W, curHP + 1 * W, 1, kRowBlkT); }
                            if (bCnt > 2U) { UbToGm(outGm + static_cast<uint64_t>(d2r) * W, curHP + 2 * W, 1, kRowBlkT); }
                            if (bCnt > 3U) { UbToGm(outGm + static_cast<uint64_t>(d3r) * W, curHP + 3 * W, 1, kRowBlkT); }
                            if (oEven) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); outBusy0 = true; }
                            else { SetFlag<HardEvent::MTE3_V>(EVENT_ID3); outBusy1 = true; }
                        }
                    }

                    RawMaskAll();
                    uint32_t tRem = n;
                    while (tRem != 0U) {
                        RawAdd<W>(prevP, prevP, pP + (tRem - 1U) * kRowS);
                        pipe_barrier(PIPE_V);
                        tRem &= tRem - 1U;
                    }
                }
                if (usedH0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
                if (usedH1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
                if (outBusy0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
                if (outBusy1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); }
            }
        }

        // Write shard_total[g] (FP32) CONTIGUOUSLY to outF32Gm[g * W]!
        StaticFence<HardEvent::V_MTE3>();
        UbToGm(outF32Gm + static_cast<uint64_t>(g) * W, prevP, 1, kRowBlkF32);

        // ==================== SyncAll #1 ====================
        if constexpr (C6_SPLIT_SYNC != 0) {
            PipeBarrier<PIPE_MTE3>();
            ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
            wait_flag_dev(14);
        } else {
            SyncAll<true>();
        }

        // s13 proven SyncAll #2 schedule: MTE2 only before SyncAll #2, ScanRowsRaw + dispOut/Batch0 overlapped via Split-Sync!
        constexpr uint32_t kTotOff = kCompactCtrl ? 2560U : 3584U;
        auto totals = arenaU8[kTotOff].ReinterpretCast<float>();
        __ubuf__ float* totP = reinterpret_cast<__ubuf__ float*>(totals.GetPhyAddr());
        GmToUb(totP + W, outF32Gm, 1, static_cast<uint16_t>(G * kRowBlkF32));

        constexpr uint32_t kP2Base = kCompactCtrl ? 86528U : 87552U;
        if (dispCnt > 0U) {
            auto dispIn = arenaU8[kP2Base].ReinterpretCast<T>();
            __ubuf__ T* dispInP = reinterpret_cast<__ubuf__ T*>(dispIn.GetPhyAddr());
            if (d0 == 0U) {
                GmToUb(dispInP, outGm + static_cast<uint64_t>(R) * W, 1, kRowBlkT);
            } else {
                GmToUb(dispInP, outGm + static_cast<uint64_t>(freeP[d0 - 1U]) * W, 1, kRowBlkT);
            }
            for (uint32_t i = 0; i < dispCnt; ++i) {
                GmToUb(dispInP + (i + 1U) * W, outGm + static_cast<uint64_t>(freeP[d0 + i]) * W, 1, kRowBlkT);
            }
        }
        if (regRows > 0U) {
            if (reg0 == rSave) {
                GmToUb(buf0P, outGm + static_cast<uint64_t>(freeP[rSave - 1U]) * W, 1, kRowBlkT);
            } else {
                GmToUb(buf0P, outGm + static_cast<uint64_t>(reg0 - 1U) * W, 1, kRowBlkT);
            }
        }

        // ==================== SyncAll #2 (Split-Phase FFTS flag 8 or Legacy SyncAll!) ====================
        bool sync2Done = false;
        if constexpr (C6_SPLIT_SYNC != 0) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            PipeBarrier<PIPE_MTE2>();
            ffts_cross_core_sync(PIPE_MTE2, 0x0801);
        } else {
            StaticFence<HardEvent::MTE2_V>();
            SyncAll<true>();
            sync2Done = true;
        }

        if (dispCnt == 0U && regRows == 0U) {
            if constexpr (C6_SPLIT_SYNC != 0) { wait_flag_dev(8); }
            return;
        }
        constexpr uint32_t kB = (!kIsHalf) ? static_cast<uint32_t>(C6_P2_KB) : 8U;
        if (dispCnt == 0U && regRows > 0U) {
            uint32_t n0 = MinU32(kB, regRows);
            if constexpr (!kIsHalf) {
                auto in0Pre = arenaU8[kP2Base].ReinterpretCast<float>();
                GmToUb(reinterpret_cast<__ubuf__ float*>(in0Pre.GetPhyAddr()) + W,
                       outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkT));
            } else {
                auto inH0Pre = arenaU8[kP2Base].ReinterpretCast<half>();
                GmToUb(reinterpret_cast<__ubuf__ half*>(inH0Pre.GetPhyAddr()),
                       outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkT));
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        if constexpr (C6_SPLIT_SYNC != 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        }
        VZero<W>(totals);
        ScanRowsRaw<W>(totP + W, G);

        if (dispCnt > 0U) {
            if constexpr (!kIsHalf) {
                auto dispIn = arenaU8[kP2Base].ReinterpretCast<float>();
                auto dispOut = arenaU8[kP2Base + (dispCnt + 1U) * W * 4U + 256U].ReinterpretCast<float>();
                __ubuf__ float* dispInP = reinterpret_cast<__ubuf__ float*>(dispIn.GetPhyAddr());
                __ubuf__ float* dispOutP = reinterpret_cast<__ubuf__ float*>(dispOut.GetPhyAddr());
                if constexpr (USE_GM_RP2 != 0) {
                    ComputeIntervalBatchRaw<W>(dispOutP, dispInP, totP, rpGm + d0, 0U, dispCnt, magic40);
                } else {
                    ComputeIntervalBatchRaw<W>(dispOutP, dispInP, totP, ownDispP, 0U, dispCnt, magic40);
                }
                if constexpr (C6_SPLIT_SYNC != 0) {
                    wait_flag_dev(8);
                    sync2Done = true;
                }
                StaticFence<HardEvent::V_MTE3>();
                UbToGm(outGm + static_cast<uint64_t>(d0) * W, dispOutP, 1, static_cast<uint16_t>(dispCnt * kRowBlkT));
            } else {
                auto dispInH = arenaU8[kP2Base].ReinterpretCast<half>();
                auto dispInF = arenaU8[kP2Base + 12 * W * 2].ReinterpretCast<float>();
                auto dispOutF = arenaU8[kP2Base + 12 * W * 2 + 12 * W * 4 + 256].ReinterpretCast<float>();
                auto dispOutH = arenaU8[kP2Base + 12 * W * 2 + 23 * W * 4 + 256].ReinterpretCast<half>();
                __ubuf__ float* dispInFP = reinterpret_cast<__ubuf__ float*>(dispInF.GetPhyAddr());
                __ubuf__ float* dispOutFP = reinterpret_cast<__ubuf__ float*>(dispOutF.GetPhyAddr());
                __ubuf__ const half* dispOutHP = reinterpret_cast<__ubuf__ const half*>(dispOutH.GetPhyAddr());
                Cast(dispInF, dispInH, RoundMode::CAST_NONE, (dispCnt + 1U) * W);
                PipeBarrier<PIPE_V>();
                ComputeIntervalBatchRaw<W>(dispOutFP, dispInFP, totP, ownDispP, 0U, dispCnt, magic40);
                Cast(dispOutH, dispOutF, RoundMode::CAST_RINT, dispCnt * W);
                if constexpr (C6_SPLIT_SYNC != 0) {
                    wait_flag_dev(8);
                    sync2Done = true;
                }
                StaticFence<HardEvent::V_MTE3>();
                UbToGm(outGm + static_cast<uint64_t>(d0) * W, dispOutHP, 1, static_cast<uint16_t>(dispCnt * kRowBlkT));
            }
            if (regRows > 0U) {
                StaticFence<HardEvent::MTE3_MTE2>();
                StaticFence<HardEvent::MTE3_V>();
            }
        }

        if (regRows == 0U) {
            if constexpr (C6_SPLIT_SYNC != 0) { if (!sync2Done) { wait_flag_dev(8); } }
            return;
        }

        if constexpr (!kIsHalf) {
            auto in0 = arenaU8[kP2Base].ReinterpretCast<float>();
            auto in1 = arenaU8[kP2Base + (kB + 1U) * W * 4U].ReinterpretCast<float>();
            auto out0 = arenaU8[kP2Base + 2U * (kB + 1U) * W * 4U + 256U].ReinterpretCast<float>();
            auto out1 = arenaU8[kP2Base + 2U * (kB + 1U) * W * 4U + 256U + kB * W * 4U].ReinterpretCast<float>();
            __ubuf__ float* in0P = reinterpret_cast<__ubuf__ float*>(in0.GetPhyAddr());
            __ubuf__ float* in1P = reinterpret_cast<__ubuf__ float*>(in1.GetPhyAddr());
            __ubuf__ float* out0P = reinterpret_cast<__ubuf__ float*>(out0.GetPhyAddr());
            __ubuf__ float* out1P = reinterpret_cast<__ubuf__ float*>(out1.GetPhyAddr());
            bool usedIn0 = false, usedIn1 = false, usedOut0 = false, usedOut1 = false;

            if (dispCnt > 0U) {
                uint32_t n0 = MinU32(kB, regRows);
                GmToUb(in0P + W, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkT));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            RawMaskAll();
            if constexpr (C6_P2_GPREF != 0) {
                uint32_t aInit = (USE_GM_RP2 != 0) ? static_cast<uint32_t>(rpGm[reg0])
                                                   : static_cast<uint32_t>(ownRegP[ownRegSkew]);
                uint32_t gInit = OwnerOf(aInit, magic40);
                if (gInit > 0U) {
                    RawAdd<W>(in0P, reinterpret_cast<__ubuf__ const float*>(buf0P), totP + gInit * W);
                } else {
                    RawCopy<W>(in0P, reinterpret_cast<__ubuf__ const float*>(buf0P));
                }
            } else {
                RawCopy<W>(in0P, reinterpret_cast<__ubuf__ const float*>(buf0P));
                pipe_barrier(PIPE_V);
            }

            uint32_t bIdx = 0;
            for (uint32_t b = 0; b < regRows; b += kB, ++bIdx) {
                bool even = ((bIdx & 1U) == 0U);
                uint32_t n = MinU32(kB, regRows - b);
                __ubuf__ float* inCurP = even ? in0P : in1P;
                __ubuf__ float* inNextP = even ? in1P : in0P;
                __ubuf__ float* outCurP = even ? out0P : out1P;

                uint32_t nextB = b + kB;
                if (nextB < regRows) {
                    if (even) { if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = false; } }
                    else { if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = false; } }
                    uint32_t nextN = MinU32(kB, regRows - nextB);
                    GmToUb(inNextP + W, outGm + static_cast<uint64_t>(reg0 + nextB) * W, 1, static_cast<uint16_t>(nextN * kRowBlkT));
                    if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                    else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                }

                if (even) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = false; }
                } else {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = false; }
                }
                if constexpr (C6_P2_GPREF != 0) {
                    if constexpr (USE_GM_RP2 != 0) {
                        ComputeIntervalBatchGlobalPref<W, C6_P2_SKIP != 0>(outCurP, inCurP, inNextP, totP, rpGm + reg0, b, n, magic40, nextB < regRows);
                    } else {
                        ComputeIntervalBatchGlobalPref<W, C6_P2_SKIP != 0>(outCurP, inCurP, inNextP, totP, ownRegP + ownRegSkew, b, n, magic40, nextB < regRows);
                    }
                } else {
                    if constexpr (USE_GM_RP2 != 0) {
                        ComputeIntervalBatchRaw<W>(outCurP, inCurP, totP, rpGm + reg0, b, n, magic40);
                    } else {
                        ComputeIntervalBatchRaw<W>(outCurP, inCurP, totP, ownRegP + ownRegSkew, b, n, magic40);
                    }
                    if (nextB < regRows) {
                        RawCopy<W>(inNextP, inCurP + n * W);
                        pipe_barrier(PIPE_V);
                    }
                }
                if constexpr (C6_SPLIT_SYNC != 0) {
                    if (!sync2Done) {
                        wait_flag_dev(8);
                        sync2Done = true;
                    }
                }
                if (even) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = true;
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, out0P, 1, static_cast<uint16_t>(n * kRowBlkT));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = true;
                } else {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = true;
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, out1P, 1, static_cast<uint16_t>(n * kRowBlkT));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = true;
                }
            }
            if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
            if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); }
            if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        } else {
            auto inH0 = arenaU8[kP2Base].ReinterpretCast<half>();
            auto inH1 = arenaU8[kP2Base + kB * W * 2U].ReinterpretCast<half>();
            auto outH0 = arenaU8[kP2Base + 2U * kB * W * 2U].ReinterpretCast<half>();
            auto outH1 = arenaU8[kP2Base + 3U * kB * W * 2U].ReinterpretCast<half>();
            auto inF32 = arenaU8[kP2Base + 4U * kB * W * 2U].ReinterpretCast<float>();
            auto outF32 = arenaU8[kP2Base + 4U * kB * W * 2U + (kB + 1U) * W * 4U + 256U].ReinterpretCast<float>();
            __ubuf__ half* inH0P = reinterpret_cast<__ubuf__ half*>(inH0.GetPhyAddr());
            __ubuf__ half* inH1P = reinterpret_cast<__ubuf__ half*>(inH1.GetPhyAddr());
            __ubuf__ const half* outH0P = reinterpret_cast<__ubuf__ const half*>(outH0.GetPhyAddr());
            __ubuf__ const half* outH1P = reinterpret_cast<__ubuf__ const half*>(outH1.GetPhyAddr());
            __ubuf__ float* inF32P = reinterpret_cast<__ubuf__ float*>(inF32.GetPhyAddr());
            __ubuf__ float* outF32P = reinterpret_cast<__ubuf__ float*>(outF32.GetPhyAddr());
            bool usedIn0 = false, usedIn1 = false, usedOut0 = false, usedOut1 = false;

            if (dispCnt > 0U) {
                uint32_t n0 = MinU32(kB, regRows);
                GmToUb(inH0P, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(n0 * kRowBlkT));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            Cast(inF32, buf0.template ReinterpretCast<half>(), RoundMode::CAST_NONE, W);
            PipeBarrier<PIPE_V>();

            uint32_t bIdx = 0;
            for (uint32_t b = 0; b < regRows; b += kB, ++bIdx) {
                bool even = ((bIdx & 1U) == 0U);
                uint32_t n = MinU32(kB, regRows - b);
                auto inHCur = even ? inH0 : inH1;
                auto outHCur = even ? outH0 : outH1;

                uint32_t nextB = b + kB;
                if (nextB < regRows) {
                    if (even) { if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = false; } }
                    else { if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = false; } }
                    __ubuf__ half* inHNextP = even ? inH1P : inH0P;
                    uint32_t nextN = MinU32(kB, regRows - nextB);
                    GmToUb(inHNextP, outGm + static_cast<uint64_t>(reg0 + nextB) * W, 1, static_cast<uint16_t>(nextN * kRowBlkT));
                    if (even) { SetFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                    else { SetFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                }

                if (even) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID0); }
                else { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
                Cast(inF32[W], inHCur, RoundMode::CAST_NONE, n * W);
                if (even) { SetFlag<HardEvent::V_MTE2>(EVENT_ID0); usedIn0 = true; }
                else { SetFlag<HardEvent::V_MTE2>(EVENT_ID1); usedIn1 = true; }
                PipeBarrier<PIPE_V>();

                ComputeIntervalBatchRaw<W>(outF32P, inF32P, totP, ownRegP + ownRegSkew, b, n, magic40);
                if constexpr (C6_SPLIT_SYNC != 0) {
                    if (!sync2Done) {
                        wait_flag_dev(8);
                        sync2Done = true;
                    }
                }
                if (even) {
                    if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = false; }
                    Cast(outHCur, outF32, RoundMode::CAST_RINT, n * W);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, outH0P, 1, static_cast<uint16_t>(n * kRowBlkT));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0); usedOut0 = true;
                } else {
                    if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = false; }
                    Cast(outHCur, outF32, RoundMode::CAST_RINT, n * W);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    UbToGm(outGm + static_cast<uint64_t>(reg0 + b) * W, outH1P, 1, static_cast<uint16_t>(n * kRowBlkT));
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1); usedOut1 = true;
                }
                if (nextB < regRows) {
                    RawMaskAll();
                    RawCopy<W>(inF32P, inF32P + n * W);
                    pipe_barrier(PIPE_V);
                }
            }
            if (usedIn0) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); }
            if (usedIn1) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); }
            if (usedOut0) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); }
            if (usedOut1) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); }
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> arenaBuf_;
};

} // namespace WidePrefix
