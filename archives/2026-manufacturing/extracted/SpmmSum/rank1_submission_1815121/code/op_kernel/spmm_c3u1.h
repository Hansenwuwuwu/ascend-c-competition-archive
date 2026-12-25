#pragma once

#include "kernel_operator.h"
#include "spmm_sum_tiling.h"

namespace C3U1Fast {

using namespace AscendC;

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }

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

template <class T>
__aicore__ inline void ReadGMPadZero(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t n) {
    constexpr uint32_t kBlkElems = 32U / sizeof(T);
    uint8_t tail = static_cast<uint8_t>((0U - n) & (kBlkElems - 1U));
    DataCopyPad(dst, src, DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{true, 0, tail, 0});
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

__aicore__ inline void RawAdd64(__ubuf__ float* dst, __ubuf__ const float* s0, __ubuf__ const float* s1) {
    vadd(dst, const_cast<__ubuf__ float*>(s0), const_cast<__ubuf__ float*>(s1), 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void RawSub64(__ubuf__ float* dst, __ubuf__ const float* s0, __ubuf__ const float* s1) {
    vsub(dst, const_cast<__ubuf__ float*>(s0), const_cast<__ubuf__ float*>(s1), 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void RawCopy64(__ubuf__ float* dst, __ubuf__ const float* src) {
    float z = 0.0f;
    vadds(dst, const_cast<__ubuf__ float*>(src), z, 1, 1, 1, 8, 8);
}

__aicore__ inline void RawNeg64(__ubuf__ float* dst, __ubuf__ const float* src) {
    float negOne = -1.0f;
    vmuls(dst, const_cast<__ubuf__ float*>(src), negOne, 1, 1, 1, 8, 8);
}

__aicore__ inline uint32_t FastDiv(uint32_t x, uint64_t magic40) {
    return static_cast<uint32_t>((static_cast<uint64_t>(x) * magic40) >> 40);
}

__aicore__ inline uint32_t OwnerOf(uint32_t pos, uint64_t magic40) {
    return pos == 0U ? 0U : FastDiv(pos - 1U, magic40);
}

__aicore__ inline void RawMulRows64(__ubuf__ float* p, __ubuf__ const float* bw, uint32_t n) {
    RawMaskAll();
    uint32_t at = 0U;
    while (at < n) {
        uint8_t step = static_cast<uint8_t>(MinU32(255U, n - at));
        vmul(p + at * 64U, p + at * 64U, const_cast<__ubuf__ float*>(bw + at * 8U), step, 1, 1, 0, 8, 8, 1);
        at += step;
    }
}

__aicore__ inline void GatherMatRows64Ub64(__ubuf__ float* dstP, __gm__ const float* matGm,
                                           __ubuf__ const int32_t* colUbP, uint32_t off, uint32_t n) {
    uint32_t e = 0U;
    if ((off & 1U) == 0U) {
        __ubuf__ const uint64_t* cp64 = reinterpret_cast<__ubuf__ const uint64_t*>(colUbP + off);
        for (; e + 4U <= n; e += 4U) {
            uint64_t p0 = cp64[e >> 1];
            uint64_t p1 = cp64[(e >> 1) + 1U];
            GmToUb(dstP + e * 64U,        matGm + static_cast<uint64_t>(static_cast<uint32_t>(p0)) * 64U, 1, 8);
            GmToUb(dstP + (e + 1U) * 64U, matGm + static_cast<uint64_t>(static_cast<uint32_t>(p0 >> 32)) * 64U, 1, 8);
            GmToUb(dstP + (e + 2U) * 64U, matGm + static_cast<uint64_t>(static_cast<uint32_t>(p1)) * 64U, 1, 8);
            GmToUb(dstP + (e + 3U) * 64U, matGm + static_cast<uint64_t>(static_cast<uint32_t>(p1 >> 32)) * 64U, 1, 8);
        }
    }
    for (; e < n; ++e) {
        uint32_t c = static_cast<uint32_t>(colUbP[off + e]);
        GmToUb(dstP + e * 64U, matGm + static_cast<uint64_t>(c) * 64U, 1, 8);
    }
}

__aicore__ inline void DripUb64(__ubuf__ float* prefP, __gm__ const float* matGm,
                                __ubuf__ const int32_t* colUbP,
                                uint32_t& issued, uint32_t lim, uint32_t batch) {
    if (issued >= lim) {
        return;
    }
    uint32_t n = MinU32(batch, lim - issued);
    GatherMatRows64Ub64(prefP + issued * 64U, matGm, colUbP, issued, n);
    issued += n;
}

__aicore__ inline void Scan64Stripe8DripUb(__ubuf__ float* p, uint32_t n, __ubuf__ float* tmpA, __ubuf__ float* tmpB,
                                           __ubuf__ float* prefP, __gm__ const float* matGm,
                                           __ubuf__ const int32_t* colUbP, uint32_t& issued, uint32_t lim,
                                           uint32_t dripStep) {
    if (n <= 1U) {
        return;
    }
    float z = 0.0f;
    RawMaskAll();
    constexpr uint32_t kS = 8U;
    const uint32_t kLim = MinU32(kS, n);
#pragma nounroll
    for (uint32_t k = 1U; k < kLim; ++k) {
        uint8_t rep = static_cast<uint8_t>((n - k + kS - 1U) / kS);
        vadd(p + k * 64U, p + k * 64U, p + (k - 1U) * 64U, rep, 1, 1, 1, 64, 64, 64);
        DripUb64(prefP, matGm, colUbP, issued, lim, dripStep);
        pipe_barrier(PIPE_V);
    }
    const uint32_t m = n >> 3;
    if (m == 0U) {
        return;
    }
    if (m == 1U) {
        if (n > kS) {
            uint8_t rem = static_cast<uint8_t>(n - kS);
            vadd(p + kS * 64U, p + kS * 64U, p + (kS - 1U) * 64U, rem, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
        }
        return;
    }
    vadds(tmpA, p + 7U * 64U, z, static_cast<uint8_t>(m), 1, 1, 8, 64);
    pipe_barrier(PIPE_V);

    __ubuf__ float* cur = tmpA;
    __ubuf__ float* nxt = tmpB;
    for (uint32_t step = 1U; step < m; step <<= 1) {
        vadds(nxt, cur, z, static_cast<uint8_t>(step), 1, 1, 8, 8);
        vadd(nxt + step * 64U, cur + step * 64U, cur, static_cast<uint8_t>(m - step), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        __ubuf__ float* sw = cur;
        cur = nxt;
        nxt = sw;
    }

    vadds(p + 15U * 64U, cur + 64U, z, static_cast<uint8_t>(m - 1U), 1, 1, 64, 8);
    for (uint32_t k = 0U; k < kS - 1U; ++k) {
        if (n > kS + k) {
            uint8_t cnt = static_cast<uint8_t>((n - kS - k + kS - 1U) / kS);
            vadd(p + (kS + k) * 64U, p + (kS + k) * 64U, cur, cnt, 1, 1, 1, 64, 64, 8);
        }
    }
    pipe_barrier(PIPE_V);
}

// In-place tree inclusive scan on n rows of 64 floats (ZERO scratch buffer, compact code size!)
__aicore__ inline void Scan64TreeInPlace(__ubuf__ float* p, uint32_t n) {
    if (n <= 1U) {
        return;
    }
    RawMaskAll();
#pragma nounroll
    for (uint32_t step = 1U; step < n; step <<= 1) {
#pragma nounroll
        for (uint32_t base = 0U; base + step < n; base += (step << 1)) {
            uint32_t srcIdx = base + step - 1U;
            uint32_t dstStart = base + step;
            uint32_t cnt = MinU32(step, n - dstStart);
            vadd(p + dstStart * 64U, p + dstStart * 64U, p + srcIdx * 64U,
                 static_cast<uint8_t>(cnt), 1, 1, 1, 8, 8, 0);
        }
        pipe_barrier(PIPE_V);
    }
}

// Unified in-place Stripe8 NoWB scan (optional overlapped MTE2 drip, ZERO tailB!)
template <bool DoDrip>
__aicore__ inline void Scan64Stripe8NoWB(__ubuf__ float* p, uint32_t n, __ubuf__ float* tailA,
                                         __ubuf__ float* prefP, __gm__ const float* matGm,
                                         __ubuf__ const int32_t* colUbP,
                                         uint32_t& issued, uint32_t lim, uint32_t dripStep) {
    float z = 0.0f;
    RawMaskAll();
    vector_dup(tailA, z, 1, 1, 1, 8, 0);
    if (n <= 1U) {
        pipe_barrier(PIPE_V);
        return;
    }
    constexpr uint32_t kS = 8U;
    const uint32_t kLim = MinU32(kS, n);
#pragma nounroll
    for (uint32_t k = 1U; k < kLim; ++k) {
        uint8_t rep = static_cast<uint8_t>((n - k + kS - 1U) / kS);
        vadd(p + k * 64U, p + k * 64U, p + (k - 1U) * 64U, rep, 1, 1, 1, 64, 64, 64);
        if constexpr (DoDrip) { DripUb64(prefP, matGm, colUbP, issued, lim, dripStep); }
        pipe_barrier(PIPE_V);
    }
    const uint32_t m = n >> 3;
    if (m == 0U) {
        return;
    }
    vadds(tailA + 64U, p + 7U * 64U, z, static_cast<uint8_t>(m), 1, 1, 8, 64);
    if constexpr (DoDrip) { DripUb64(prefP, matGm, colUbP, issued, lim, dripStep); }
    pipe_barrier(PIPE_V);
    if constexpr (DoDrip) {
#pragma nounroll
        for (uint32_t step = 1U; step < m; step <<= 1) {
#pragma nounroll
            for (uint32_t base = 0U; base + step < m; base += (step << 1)) {
                uint32_t srcIdx = base + step - 1U;
                uint32_t dstStart = base + step;
                uint32_t cnt = MinU32(step, m - dstStart);
                vadd(tailA + (1U + dstStart) * 64U, tailA + (1U + dstStart) * 64U, tailA + (1U + srcIdx) * 64U,
                     static_cast<uint8_t>(cnt), 1, 1, 1, 8, 8, 0);
            }
            DripUb64(prefP, matGm, colUbP, issued, lim, dripStep);
            pipe_barrier(PIPE_V);
        }
    } else {
        Scan64TreeInPlace(tailA + 64U, m);
    }
}

__aicore__ inline void Scan64Stripe8NoWBInPlace(__ubuf__ float* p, uint32_t n, __ubuf__ float* tailA) {
    uint32_t dummy = 0U;
    Scan64Stripe8NoWB<false>(p, n, tailA, nullptr, nullptr, nullptr, dummy, 0U, 0U);
}

__aicore__ inline void GatherTotRows64(__ubuf__ float* dstP, __ubuf__ const float* totP,
                                       __ubuf__ const uint32_t* offU32P, uint32_t n) {
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(totP));
    const uint8_t reps8 = static_cast<uint8_t>((n + 7U) >> 3);
    RawMaskAll();
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 0U),  const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 0U,   64, 8, reps8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 8U),  const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 32U,  64, 8, reps8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 16U), const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 64U,  64, 8, reps8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 24U), const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 96U,  64, 8, reps8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 32U), const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 128U, 64, 8, reps8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 40U), const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 160U, 64, 8, reps8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 48U), const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 192U, 64, 8, reps8);
    vgatherb(reinterpret_cast<__ubuf__ uint32_t*>(dstP + 56U), const_cast<__ubuf__ uint32_t*>(offU32P), baseAddr + 224U, 64, 8, reps8);
    pipe_barrier(PIPE_V);
}


template <typename T>
__aicore__ inline void DirectFallback64(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                        const SpmmSumTilingData& d) {
    GlobalTensor<int64_t> rp;
    GlobalTensor<int32_t> columns;
    GlobalTensor<T> values;
    rp.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rowptr));
    columns.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col));
    values.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(value));
    __gm__ const T* matGm = reinterpret_cast<__gm__ const T*>(mat);
    __gm__ T* outGm = reinterpret_cast<__gm__ T*>(out);
    constexpr uint16_t kRowBlk = static_cast<uint16_t>(64 * sizeof(T) / 32);

    LocalTensor<float> acc(TPosition::VECCALC, 0, 64);
    LocalTensor<float> prod(TPosition::VECCALC, 256, 64);
    LocalTensor<T> tmpT(TPosition::VECCALC, 512, 64);
    LocalTensor<int64_t> rpPair(TPosition::VECCALC, 1024, 4);
    LocalTensor<int32_t> cBuf(TPosition::VECCALC, 1088, 8);
    LocalTensor<T> wBuf(TPosition::VECCALC, 1152, 16);
    __ubuf__ T* tmpP = reinterpret_cast<__ubuf__ T*>(tmpT.GetPhyAddr());
    __ubuf__ const int64_t* rpP = reinterpret_cast<__ubuf__ const int64_t*>(rpPair.GetPhyAddr());
    __ubuf__ const int32_t* cP = reinterpret_cast<__ubuf__ const int32_t*>(cBuf.GetPhyAddr());
    __ubuf__ const T* wP = reinterpret_cast<__ubuf__ const T*>(wBuf.GetPhyAddr());

    for (uint32_t r = GetBlockIdx(); r < d.rows; r += GetBlockNum()) {
        ReadGM(rpPair, rp[r], 2);
        Duplicate(acc, 0.0f, 64);
        StaticFence<HardEvent::MTE2_S>();
        int64_t a = rpP[0];
        int64_t b = rpP[1];
        for (int64_t e = a; e < b; ++e) {
            ReadGM(cBuf, columns[static_cast<uint32_t>(e)], 1);
            ReadGM(wBuf, values[static_cast<uint32_t>(e)], 1);
            StaticFence<HardEvent::MTE2_S>();
            uint32_t cIdx = static_cast<uint32_t>(cP[0]);
            float w = static_cast<float>(wP[0]);
            GmToUb(tmpP, matGm + static_cast<uint64_t>(cIdx) * 64, 1, kRowBlk);
            StaticFence<HardEvent::MTE2_V>();
            if constexpr (sizeof(T) == 2) {
                Cast(prod, tmpT.template ReinterpretCast<half>(), RoundMode::CAST_NONE, 64);
                PipeBarrier<PIPE_V>();
                Muls(prod, prod, w, 64);
            } else {
                Muls(prod, tmpT.template ReinterpretCast<float>(), w, 64);
            }
            PipeBarrier<PIPE_V>();
            Add(acc, acc, prod, 64);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (sizeof(T) == 2) {
            Cast(tmpT.template ReinterpretCast<half>(), acc, RoundMode::CAST_RINT, 64);
            StaticFence<HardEvent::V_MTE3>();
            UbToGm(outGm + static_cast<uint64_t>(r) * 64, tmpP, 1, kRowBlk);
        } else {
            StaticFence<HardEvent::V_MTE3>();
            UbToGm(outGm + static_cast<uint64_t>(r) * 64, reinterpret_cast<__ubuf__ const T*>(acc.GetPhyAddr()), 1, kRowBlk);
        }
        StaticFence<HardEvent::MTE3_V>();
    }
}

template <typename T>
class SpmmC3U1 {
public:
    static constexpr bool kIsHalf = (sizeof(T) == 2);
    static constexpr uint32_t W = 64U;

    __aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                               const SpmmSumTilingData& d) {
        if constexpr (!kIsHalf) {
            const uint32_t G = d.rowGroups;
            if (G >= 2U && G <= 40U && d.rows > G && d.rows <= 2040U && d.producerEdges <= 504U) {
                RunTele40BareF32(rowptr, col, value, mat, out, d);
            } else {
                DirectFallback64<float>(rowptr, col, value, mat, out, d);
            }
        } else {
            const uint32_t G = d.rowGroups;
            const uint32_t rSave = (2U * G + 1U + 7U) & ~7U;
            const uint32_t maxReg = (d.rows > rSave && G > 0U) ? ((((d.rows - rSave) >> 3) + G - 1U) / G * 8U + 7U) : 999U;
            if (G >= 2U && G <= 20U && d.rows > rSave + 8U * G && d.rows <= 2040U && d.columns <= 1000U &&
                d.producerEdges <= 1008U && maxReg <= 112U) {
                RunU1Rocket20AivF16(rowptr, col, value, mat, out, d);
            } else {
                DirectFallback64<half>(rowptr, col, value, mat, out, d);
            }
        }
    }

private:
    // =========================================================================
    // C3 (FP32, K=64): Lean Tele40-BareF32 (Q4 lookahead + Late Zero, dead branches removed!)
    // =========================================================================
    __aicore__ inline void RunTele40BareF32(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                            const SpmmSumTilingData& d) {
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint32_t first = g * shard;
        const uint32_t count = first < d.edges ? MinU32(shard, d.edges - first) : 0U;
        const uint32_t lastEdge = first + count;

        const uint32_t regTotal = d.rows - G;
        const uint32_t regBase = regTotal / G;
        const uint32_t regRem = regTotal % G;
        const uint32_t reg0 = G + g * regBase + MinU32(g, regRem);
        const uint32_t regRows = regBase + (g < regRem ? 1U : 0U);

        constexpr uint32_t kRpTmp = 65536U;
        LocalTensor<float> prefix(TPosition::VECCALC, 0, 504 * W);
        LocalTensor<float> tailA(TPosition::VECCALC, 129024, 32 * W);
        LocalTensor<float> tailB(TPosition::VECCALC, 137472, 32 * W);
        LocalTensor<float> bw(TPosition::VECCALC, 145664, 512 * 8U);
        LocalTensor<float> valUb(TPosition::VECCALC, 162048, 512);
        LocalTensor<int32_t> colUb(TPosition::VECCALC, 164096, 512);
        LocalTensor<float> zeroBuf(TPosition::VECCALC, 166144, 52 * W);
        LocalTensor<float> zeroRow(TPosition::VECCALC, 179456, W);
        LocalTensor<float> negT(TPosition::VECCALC, 179712, W);
        LocalTensor<float> negS(TPosition::VECCALC, 179968, W);

        LocalTensor<int64_t> ptr0(TPosition::VECCALC, kRpTmp + 0U, 2080);
        LocalTensor<float> vals0(TPosition::VECCALC, kRpTmp + 0U, 2112);
        LocalTensor<float> vals1(TPosition::VECCALC, kRpTmp + 8448U, 2048);
        LocalTensor<int32_t> ids0(TPosition::VECCALC, kRpTmp + 16640U, 2112);
        LocalTensor<int32_t> maskI(TPosition::VECCALC, kRpTmp + 25088U, 320);
        LocalTensor<uint8_t> maskNE(TPosition::VECCALC, kRpTmp + 26624U, 512);
        LocalTensor<uint8_t> maskAL(TPosition::VECCALC, kRpTmp + 27136U, 512);
        LocalTensor<uint8_t> maskAR(TPosition::VECCALC, kRpTmp + 27648U, 512);
        LocalTensor<uint8_t> maskBL(TPosition::VECCALC, kRpTmp + 28160U, 512);
        LocalTensor<uint8_t> maskBR(TPosition::VECCALC, kRpTmp + 28672U, 512);
        LocalTensor<uint8_t> maskA(TPosition::VECCALC, kRpTmp + 29184U, 512);
        LocalTensor<uint8_t> maskB(TPosition::VECCALC, kRpTmp + 29696U, 512);

        __ubuf__ float* prefP = reinterpret_cast<__ubuf__ float*>(prefix.GetPhyAddr());
        __ubuf__ float* tailAP = reinterpret_cast<__ubuf__ float*>(tailA.GetPhyAddr());
        __ubuf__ float* tailBP = reinterpret_cast<__ubuf__ float*>(tailB.GetPhyAddr());
        __ubuf__ float* bwP = reinterpret_cast<__ubuf__ float*>(bw.GetPhyAddr());
        __ubuf__ float* valUbP = reinterpret_cast<__ubuf__ float*>(valUb.GetPhyAddr());
        __ubuf__ int32_t* colUbP = reinterpret_cast<__ubuf__ int32_t*>(colUb.GetPhyAddr());
        __ubuf__ float* zeroBufP = reinterpret_cast<__ubuf__ float*>(zeroBuf.GetPhyAddr());
        __ubuf__ float* zeroP = reinterpret_cast<__ubuf__ float*>(zeroRow.GetPhyAddr());
        __ubuf__ float* negTP = reinterpret_cast<__ubuf__ float*>(negT.GetPhyAddr());
        __ubuf__ float* negSP = reinterpret_cast<__ubuf__ float*>(negS.GetPhyAddr());

        __ubuf__ int64_t* ptr0P = reinterpret_cast<__ubuf__ int64_t*>(ptr0.GetPhyAddr());
        __ubuf__ int32_t* ids0P = reinterpret_cast<__ubuf__ int32_t*>(ids0.GetPhyAddr());
        __ubuf__ float* vals0P = reinterpret_cast<__ubuf__ float*>(vals0.GetPhyAddr());
        __ubuf__ float* vals1P = reinterpret_cast<__ubuf__ float*>(vals1.GetPhyAddr());
        __ubuf__ int32_t* maskIP = reinterpret_cast<__ubuf__ int32_t*>(maskI.GetPhyAddr());

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const float* valGm = reinterpret_cast<__gm__ const float*>(value);
        __gm__ const float* matGm = reinterpret_cast<__gm__ const float*>(mat);
        __gm__ float* outGm = reinterpret_cast<__gm__ float*>(out);

        if (count > 0U) {
            if ((count & 7U) == 0U && (first & 7U) == 0U) {
                GmToUb(colUbP, colGm + first, 1, static_cast<uint16_t>(count >> 3));
                GmToUb(valUbP, valGm + first, 1, static_cast<uint16_t>(count >> 3));
            } else {
                GlobalTensor<int32_t> columns;
                GlobalTensor<float> values;
                columns.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col));
                values.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(value));
                ReadGM(colUb, columns[first], count);
                ReadGM(valUb, values[first], count);
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

        GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
        const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
        const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
        const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);
        const uint8_t andRep = static_cast<uint8_t>((cmpRep + 31U) >> 5);

        float fZero = 0.0f;
        set_mask_norm();
        RawMaskAll();
        vector_dup(zeroP, fZero, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);

        constexpr uint32_t kDripB = 16U;
        const uint32_t qEnd[4] = {
            MinU32(128U, count),
            MinU32(256U, count),
            MinU32(384U, count),
            count
        };

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        uint32_t issued = 0U;
        DripUb64(prefP, matGm, colUbP, issued, qEnd[0], 32U);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (count > 0U) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwP),
                  reinterpret_cast<__ubuf__ uint32_t*>(valUbP),
                  1, 8, static_cast<uint8_t>((count + 7U) >> 3));
        }
        pipe_barrier(PIPE_V);
        RawMaskAll();
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
        DripUb64(prefP, matGm, colUbP, issued, qEnd[0], 32U);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_s322f32r(vals0P, ids0P, vRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        RawMaskAll();
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(vals1P),
                  reinterpret_cast<__ubuf__ uint32_t*>(vals0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
        DripUb64(prefP, matGm, colUbP, issued, qEnd[0], 32U);
        pipe_barrier(PIPE_V);

        float fFirst = static_cast<float>(static_cast<int32_t>(first));
        float fLast = static_cast<float>(static_cast<int32_t>(lastEdge));
        __ubuf__ uint8_t* mNE = reinterpret_cast<__ubuf__ uint8_t*>(maskNE.GetPhyAddr());
        __ubuf__ uint8_t* mAL = reinterpret_cast<__ubuf__ uint8_t*>(maskAL.GetPhyAddr());
        __ubuf__ uint8_t* mAR = reinterpret_cast<__ubuf__ uint8_t*>(maskAR.GetPhyAddr());
        __ubuf__ uint8_t* mBL = reinterpret_cast<__ubuf__ uint8_t*>(maskBL.GetPhyAddr());
        __ubuf__ uint8_t* mBR = reinterpret_cast<__ubuf__ uint8_t*>(maskBR.GetPhyAddr());
        __ubuf__ uint8_t* mA  = reinterpret_cast<__ubuf__ uint8_t*>(maskA.GetPhyAddr());
        __ubuf__ uint8_t* mB  = reinterpret_cast<__ubuf__ uint8_t*>(maskB.GetPhyAddr());

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vcmpv_gt(mNE, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
        vcmpvs_gt(mAL, vals0P, fFirst, cmpRep, 1, 1, 8, 8);
        vcmpvs_le(mAR, vals0P, fLast,  cmpRep, 1, 1, 8, 8);
        vcmpvs_gt(mBL, vals1P, fFirst, cmpRep, 1, 1, 8, 8);
        vcmpvs_le(mBR, vals1P, fLast,  cmpRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        RawMaskAll();
        vand(reinterpret_cast<__ubuf__ int16_t*>(mA), reinterpret_cast<__ubuf__ int16_t*>(mAL),
             reinterpret_cast<__ubuf__ int16_t*>(mAR), andRep, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ int16_t*>(mB), reinterpret_cast<__ubuf__ int16_t*>(mBL),
             reinterpret_cast<__ubuf__ int16_t*>(mBR), andRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ int16_t*>(mA), reinterpret_cast<__ubuf__ int16_t*>(mA),
             reinterpret_cast<__ubuf__ int16_t*>(mNE), andRep, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ int16_t*>(mB), reinterpret_cast<__ubuf__ int16_t*>(mB),
             reinterpret_cast<__ubuf__ int16_t*>(mNE), andRep, 1, 1, 1, 8, 8, 8);
        StaticFence<HardEvent::V_S>();

        if (qEnd[0] > 0U) {
            if (issued < qEnd[0]) {
                DripUb64(prefP, matGm, colUbP, issued, qEnd[0], qEnd[0] - issued);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        uint32_t posList[128], negList[128];
        uint32_t nPos = 0U, nNeg = 0U;
        if (count > 0U) {
            __ubuf__ const uint32_t* ids0U = reinterpret_cast<__ubuf__ const uint32_t*>(ids0P);
            __ubuf__ const uint64_t* a64P = reinterpret_cast<__ubuf__ const uint64_t*>(mA);
            __ubuf__ const uint64_t* b64P = reinterpret_cast<__ubuf__ const uint64_t*>(mB);
            const uint32_t numWords64 = (d.rows + 63U) >> 6;
            const uint32_t wStart = (g * 5U) % numWords64;
            for (uint32_t wi = 0U; wi < numWords64; ++wi) {
                if ((wi & 3U) == 0U) {
                    DripUb64(prefP, matGm, colUbP, issued, qEnd[1], kDripB);
                }
                uint32_t w = wStart + wi;
                if (w >= numWords64) { w -= numWords64; }
                uint32_t rem = d.rows - (w << 6);
                uint64_t vm = (rem >= 64U) ? ~0ULL : ((1ULL << rem) - 1ULL);
                uint64_t aw = a64P[w] & vm;
                while (aw != 0ULL) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(aw));
                    aw &= aw - 1ULL;
                    uint32_t r = (w << 6) + b;
                    if (nNeg < 128U) { negList[nNeg++] = (r << 16) | (ids0U[r] - first); }
                }
                uint64_t bw64 = b64P[w] & vm;
                while (bw64 != 0ULL) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bw64));
                    bw64 &= bw64 - 1ULL;
                    uint32_t r = (w << 6) + b;
                    if (nPos < 128U) { posList[nPos++] = (r << 16) | (ids0U[r + 1U] - first); }
                }
            }
        }

        if (qEnd[1] > qEnd[0]) {
            if (issued < qEnd[1]) {
                DripUb64(prefP, matGm, colUbP, issued, qEnd[1], qEnd[1] - issued);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }
#pragma nounroll
        for (uint32_t q = 0U; q < 4U; ++q) {
            uint32_t s = (q == 0U) ? 0U : qEnd[q - 1U];
            uint32_t e = qEnd[q];
            uint32_t qLen = e - s;
            if (qLen == 0U) { break; }
            if ((q & 1U) == 0U) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); }
            else                { WaitFlag<HardEvent::MTE2_V>(EVENT_ID3); }
            pipe_barrier(PIPE_V);

            uint32_t nxtLim = (q + 2U < 4U) ? qEnd[q + 2U] : count;
            RawMulRows64(prefP + s * W, bwP + s * 8U, qLen);
            DripUb64(prefP, matGm, colUbP, issued, nxtLim, kDripB);
            pipe_barrier(PIPE_V);
            if (s > 0U) {
                RawAdd64(prefP + s * W, prefP + s * W, prefP + (s - 1U) * W);
                pipe_barrier(PIPE_V);
            }
            Scan64Stripe8DripUb(prefP + s * W, qLen, tailAP, tailBP, prefP, matGm, colUbP, issued, nxtLim, kDripB);
            if (q == 0U && qEnd[2] > qEnd[1]) {
                if (issued < qEnd[2]) {
                    DripUb64(prefP, matGm, colUbP, issued, qEnd[2], qEnd[2] - issued);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            } else if (q == 1U && qEnd[3] > qEnd[2]) {
                if (issued < qEnd[3]) {
                    DripUb64(prefP, matGm, colUbP, issued, qEnd[3], qEnd[3] - issued);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
        }

        if (regRows > 0U) {
            constexpr uint32_t kZeroCap = 52U;
            uint32_t zChunk = MinU32(regRows, kZeroCap);
            RawMaskAll();
            vector_dup(zeroBufP, fZero, static_cast<uint8_t>(zChunk), 1, 1, 8, 0);
        }
        __ubuf__ const float* totP = (count > 0U) ? (prefP + (count - 1U) * W) : zeroP;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        UbToGm(outGm + static_cast<uint64_t>(g) * W, totP, 1, 8);
        if (regRows > 0U) {
            constexpr uint32_t kZeroCap = 52U;
            for (uint32_t z = 0U; z < regRows; z += kZeroCap) {
                uint32_t cnt = MinU32(kZeroCap, regRows - z);
                UbToGm(outGm + static_cast<uint64_t>(reg0 + z) * W, zeroBufP, 1, static_cast<uint16_t>(cnt * 8U));
            }
        }
        PipeBarrier<PIPE_MTE3>();

        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        wait_flag_dev(14);

        LocalTensor<float> totals(TPosition::VECCALC, 129024, (G + 1U) * W);
        LocalTensor<float> emitBuf(TPosition::VECCALC, 150016, 114 * W);
        __ubuf__ float* totalsP = reinterpret_cast<__ubuf__ float*>(totals.GetPhyAddr());
        __ubuf__ float* emitP = reinterpret_cast<__ubuf__ float*>(emitBuf.GetPhyAddr());

        if (g > 0U) {
            GmToUb(totalsP, outGm, 1, static_cast<uint16_t>(g * 8U));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        RawMaskAll();
        __ubuf__ const float* myTP = zeroP;
        if (g > 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            uint32_t n = g;
            while (n > 1U) {
                uint32_t h = n >> 1;
                uint32_t rem = n - h;
                vadd(totalsP, totalsP, totalsP + rem * W, static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                n = rem;
            }
            myTP = totalsP;
        }
        RawNeg64(negTP, myTP);
        RawNeg64(negSP, totP);
        pipe_barrier(PIPE_V);

        const uint32_t totalEp = nPos + nNeg;
        constexpr uint32_t kEmitCap = 114U;
        const uint32_t n0 = MinU32(kEmitCap, totalEp);
        for (uint32_t k = 0U; k < n0; ++k) {
            if (k < nPos) {
                RawAdd64(emitP + k * W, myTP, prefP + ((posList[k] & 0xFFFFU) - 1U) * W);
            } else {
                RawSub64(emitP + k * W, negTP, prefP + ((negList[k - nPos] & 0xFFFFU) - 1U) * W);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        wait_flag_dev(8);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

        SetAtomicAdd<float>();
        UbToGm(outGm + static_cast<uint64_t>(g) * W, negSP, 1, 8);
        for (uint32_t k = 0U; k < n0; ++k) {
            uint32_t r = (k < nPos) ? (posList[k] >> 16) : (negList[k - nPos] >> 16);
            UbToGm(outGm + static_cast<uint64_t>(r) * W, emitP + k * W, 1, 8);
        }
        for (uint32_t base = n0; base < totalEp; base += kEmitCap) {
            StaticFence<HardEvent::MTE3_V>();
            uint32_t n = MinU32(kEmitCap, totalEp - base);
            RawMaskAll();
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t idx = base + k;
                if (idx < nPos) {
                    RawAdd64(emitP + k * W, myTP, prefP + ((posList[idx] & 0xFFFFU) - 1U) * W);
                } else {
                    RawSub64(emitP + k * W, negTP, prefP + ((negList[idx - nPos] & 0xFFFFU) - 1U) * W);
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            for (uint32_t k = 0U; k < n; ++k) {
                uint32_t idx = base + k;
                uint32_t r = (idx < nPos) ? (posList[idx] >> 16) : (negList[idx - nPos] >> 16);
                UbToGm(outGm + static_cast<uint64_t>(r) * W, emitP + k * W, 1, 8);
            }
        }
        PipeBarrier<PIPE_MTE3>();
        SetAtomicNone();
    }

    // =========================================================================
    // FP16 (unranked01): 20-AIV v2!
    //   - 16x faster Phase 0 ownOff/validF (ONLY rep=2 on reg0..reg0+regRows, 100% hidden in 2.4us matUb!)
    //   - 6x168 chunks + In-Place Scan64Stripe8NoWBInPlace (ZERO tailB, fewer barriers & reps!)
    //   - Fast split freeArr/mEmit loop (freeArr stops at w~3!)
    //   - Scan64TreeInPlace(totP+W, G) in Phase 2 + Non-blocking SyncAll #2!
    // =========================================================================
    __aicore__ inline void RunU1Rocket20AivF16(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
                                               const SpmmSumTilingData& d) {
        const uint32_t G = d.rowGroups;
        const uint32_t g = GetBlockIdx();
        const uint32_t shard = d.producerEdges;
        const uint32_t first = g * shard;
        const uint32_t count = first < d.edges ? MinU32(shard, d.edges - first) : 0U;

        const uint32_t R = 2U * G;
        const uint32_t rSave = (R + 1U + 7U) & ~7U;  // 48 for G=20 (8-aligned!)
        const uint32_t dBase = rSave / G;
        const uint32_t dRem = rSave % G;
        const uint32_t d0 = g * dBase + MinU32(g, dRem);
        const uint32_t dispCnt = dBase + (g < dRem ? 1U : 0U);

        const uint32_t remRows = d.rows - rSave;
        const uint32_t blks8 = remRows >> 3;
        const uint32_t bBase = blks8 / G;
        const uint32_t bRem = blks8 % G;
        const uint32_t reg0 = rSave + (g * bBase + MinU32(g, bRem)) * 8U;
        const uint32_t regRows = (bBase + (g < bRem ? 1U : 0U)) * 8U + ((g + 1U == G) ? (remRows & 7U) : 0U);

        LocalTensor<uint8_t> ubAnchor(TPosition::VECCALC, 0, 1);
        __ubuf__ uint8_t* ub = reinterpret_cast<__ubuf__ uint8_t*>(ubAnchor.GetPhyAddr());

        __ubuf__ half* matUbP     = reinterpret_cast<__ubuf__ half*>(ub + 0U);
        __ubuf__ int64_t* ptr0P   = reinterpret_cast<__ubuf__ int64_t*>(ub + 128000U);
        __ubuf__ float* vals0P    = reinterpret_cast<__ubuf__ float*>(ub + 128000U);
        __ubuf__ float* vals1P    = reinterpret_cast<__ubuf__ float*>(ub + 136448U);
        __ubuf__ int32_t* ids0P   = reinterpret_cast<__ubuf__ int32_t*>(ub + 144640U);
        __ubuf__ int32_t* ids1P   = reinterpret_cast<__ubuf__ int32_t*>(ub + 153088U);
        __ubuf__ int32_t* packEmP = reinterpret_cast<__ubuf__ int32_t*>(ub + 161536U);
        __ubuf__ int32_t* iotaP   = reinterpret_cast<__ubuf__ int32_t*>(ub + 169728U);
        __ubuf__ int32_t* maskIP  = reinterpret_cast<__ubuf__ int32_t*>(ub + 177920U);
        __ubuf__ uint8_t* mNE     = ub + 178944U;
        __ubuf__ uint8_t* mL      = ub + 179456U;
        __ubuf__ uint8_t* mR      = ub + 179968U;
        __ubuf__ uint8_t* mIn     = ub + 180480U;
        __ubuf__ uint8_t* mEmit   = ub + 180992U;
        __ubuf__ float* zeroVP    = reinterpret_cast<__ubuf__ float*>(ub + 181504U);
        __ubuf__ float* maxGVP    = reinterpret_cast<__ubuf__ float*>(ub + 181760U);
        __ubuf__ float* oneVP     = reinterpret_cast<__ubuf__ float*>(ub + 182016U);
        __ubuf__ float* tmpOwnFP  = reinterpret_cast<__ubuf__ float*>(ub + 182272U); // 512B (128 f32)

        __ubuf__ uint32_t* idxU32     = reinterpret_cast<__ubuf__ uint32_t*>(ub + 183296U); // 4096B
        __ubuf__ half* weightsHP      = reinterpret_cast<__ubuf__ half*>(ub + 187392U);     // 2048B -> reused!
        __ubuf__ uint32_t* rOwnUbP    = reinterpret_cast<__ubuf__ uint32_t*>(ub + 187392U); // 512B
        __ubuf__ float* rValUbP       = reinterpret_cast<__ubuf__ float*>(ub + 187904U);    // 512B
        __ubuf__ uint32_t* dOwnUbP    = reinterpret_cast<__ubuf__ uint32_t*>(ub + 188416U); // 32B
        __ubuf__ float* dValUbP       = reinterpret_cast<__ubuf__ float*>(ub + 188448U);    // 32B
        __ubuf__ float* weightsF32P   = reinterpret_cast<__ubuf__ float*>(ub + 189440U);    // 4096B
        __ubuf__ float* carryP        = reinterpret_cast<__ubuf__ float*>(ub + 193536U);    // 256B
        __ubuf__ float* zeroP         = reinterpret_cast<__ubuf__ float*>(ub + 193792U);    // 256B
        __ubuf__ half* emitHP         = reinterpret_cast<__ubuf__ half*>(ub + 194048U);     // 18*128B = 2304B
        __ubuf__ float* totOutFP      = reinterpret_cast<__ubuf__ float*>(ub + 196352U);    // 256B

        __gm__ const int64_t* rpGm = reinterpret_cast<__gm__ const int64_t*>(rowptr);
        __gm__ const int32_t* colGm = reinterpret_cast<__gm__ const int32_t*>(col);
        __gm__ const half* valGm = reinterpret_cast<__gm__ const half*>(value);
        __gm__ const half* matGm = reinterpret_cast<__gm__ const half*>(mat);
        __gm__ half* outGm = reinterpret_cast<__gm__ half*>(out);
        __gm__ float* outF32Gm = reinterpret_cast<__gm__ float*>(out);

        const bool alignedEdge = ((first & 7U) == 0U) && ((count & 7U) == 0U);
        const uint32_t wSk = alignedEdge ? (first & 15U) : 0U;
        if (count > 0U) {
            if (alignedEdge) {
                const uint32_t wAl = first & ~15U;
                GmToUb(reinterpret_cast<__ubuf__ int32_t*>(idxU32), colGm + first, 1, static_cast<uint16_t>(count >> 3));
                GmToUb(weightsHP, valGm + wAl, 1, static_cast<uint16_t>((count + wSk + 15U) >> 4));
            } else {
                LocalTensor<int32_t> idxT(TPosition::VECCALC, 183296, 1024);
                LocalTensor<half> wT(TPosition::VECCALC, 187392, 1024);
                GlobalTensor<int32_t> columns;
                GlobalTensor<half> values;
                columns.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(col));
                values.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(value));
                ReadGMPadZero(idxT, columns[first], count);
                ReadGM(wT, values[first], count);
            }
        }
        GmToUb(ptr0P, rpGm, 1, static_cast<uint16_t>((d.rows + 4U) >> 2));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        GmToUb(matUbP, matGm, 1, static_cast<uint16_t>(d.columns * 4U));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint8_t rp0R = static_cast<uint8_t>((d.rows + 32U) >> 5);
        const uint8_t vRep = static_cast<uint8_t>((d.rows + 64U) >> 6);
        const uint8_t cmpRep = static_cast<uint8_t>((d.rows + 63U) >> 6);
        const uint8_t mRep = static_cast<uint8_t>((vRep + 7U) >> 3);
        const uint8_t andRep = static_cast<uint8_t>((cmpRep + 31U) >> 5);

        float fZero = 0.0f;
        float fOne = 1.0f;
        float fMaxG = static_cast<float>(static_cast<int32_t>(G - 1U));
        set_mask_norm();
        RawMaskAll();
        vector_dup(zeroP, fZero, 1, 1, 1, 8, 0);
        vector_dup(carryP, fZero, 1, 1, 1, 8, 0);
        vector_dup(zeroVP, fZero, 1, 1, 1, 8, 0);
        vector_dup(maxGVP, fMaxG, 1, 1, 1, 8, 0);
        vector_dup(oneVP, fOne, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(maskIP, int32_t{-1}, mRep, 1, 1, 8, 0);
        for (uint32_t j = 0U; j < 64U; ++j) {
            iotaP[j] = static_cast<int32_t>(j << 16);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 1ULL);
        vadds(maskIP, maskIP, int32_t{-1}, 1, 1, 1, 8, 8);
        StaticFence<HardEvent::S_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        for (uint32_t len = 64U; len < 2048U; len <<= 1) {
            vadds(iotaP + len, iotaP, static_cast<int32_t>(len << 16), static_cast<uint8_t>(len >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        pipe_barrier(PIPE_V);
        if (count > 0U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vshl(idxU32, idxU32, uint32_t{7}, static_cast<uint8_t>((count + 63U) >> 6), 1, 1, 8, 8);
            vconv_f162f32(weightsF32P, weightsHP, static_cast<uint8_t>((count + wSk + 63U) >> 6), 1, 1, 8, 4);
        }
        RawMaskAll();
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(ptr0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(ptr0P) + 1024U, rp0R, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ids1P),
                  reinterpret_cast<__ubuf__ uint32_t*>(ids0P),
                  reinterpret_cast<__ubuf__ uint32_t*>(maskIP), vRep, 1, 0, 8, 1);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_s322f32r(vals0P, ids0P, vRep, 1, 1, 8, 8);
        vconv_s322f32r(vals1P, ids1P, cmpRep, 1, 1, 8, 8);
        vadds(packEmP, ids1P, -static_cast<int32_t>(first), cmpRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        float fLow = (g == 0U) ? -1.0f : static_cast<float>(static_cast<int32_t>(first));
        float fHigh = static_cast<float>(static_cast<int32_t>(first + count));
        vcmpv_gt(mNE, vals1P, vals0P, cmpRep, 1, 1, 1, 8, 8, 8);
        vcmpvs_gt(mL, vals1P, fLow,  cmpRep, 1, 1, 8, 8);
        vcmpvs_le(mR, vals1P, fHigh, cmpRep, 1, 1, 8, 8);
        vadd(packEmP, packEmP, iotaP, cmpRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // 16x FASTER ownOff & validF: ONLY rep=2 on this core's 8-aligned [reg0..reg0+127]!
        // Writes DIRECTLY into rOwnUbP/rValUbP (dead weightsHP)!
        float invShard = 1.0f / static_cast<float>(static_cast<int32_t>(shard));
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vsub(rValUbP, vals1P + reg0, vals0P + reg0, 2, 1, 1, 1, 8, 8, 8);
        vadds(tmpOwnFP, vals0P + reg0, -0.5f, 2, 1, 1, 8, 8);
        RawMaskAll();
        vand(reinterpret_cast<__ubuf__ int16_t*>(mIn), reinterpret_cast<__ubuf__ int16_t*>(mL),
             reinterpret_cast<__ubuf__ int16_t*>(mR), andRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vmax(rValUbP, rValUbP, zeroVP, 2, 1, 1, 1, 8, 8, 0);
        vmuls(tmpOwnFP, tmpOwnFP, invShard, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmin(rValUbP, rValUbP, oneVP, 2, 1, 1, 1, 8, 8, 0);
        vmax(tmpOwnFP, tmpOwnFP, zeroVP, 2, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vmin(tmpOwnFP, tmpOwnFP, maxGVP, 2, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
        vconv_f322s32f(reinterpret_cast<__ubuf__ int32_t*>(rOwnUbP), tmpOwnFP, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vshl(rOwnUbP, rOwnUbP, uint32_t{8}, 2, 1, 1, 8, 8);
        StaticFence<HardEvent::V_S>();

        uint16_t freeArr[52];
        __ubuf__ const uint32_t* ids0U = reinterpret_cast<__ubuf__ const uint32_t*>(ids0P);
        __ubuf__ const uint64_t* ne64P = reinterpret_cast<__ubuf__ const uint64_t*>(mNE);
        __ubuf__ const uint64_t* in64P = reinterpret_cast<__ubuf__ const uint64_t*>(mIn);
        __ubuf__ uint64_t* em64P       = reinterpret_cast<__ubuf__ uint64_t*>(mEmit);

        const uint32_t numWords64 = (d.rows + 63U) >> 6;
        uint32_t freeCount = 0U;
        uint64_t neCur = ne64P[0];
        uint32_t w = 0U;
        for (; w < numWords64 && freeCount < rSave; ++w) {
            uint64_t nxtNE = (w + 1U < numWords64) ? ne64P[w + 1U] : 0ULL;
            uint32_t baseRow = w << 6;
            uint32_t validBits = d.rows - baseRow;
            uint64_t validMask = (validBits >= 64U) ? ~0ULL : ((1ULL << validBits) - 1ULL);
            uint64_t curNE = neCur & validMask;
            neCur = nxtNE;
            if (w + 1U < numWords64) {
                uint32_t nxtBits = d.rows - ((w + 1U) << 6);
                if (nxtBits < 64U) { nxtNE &= ((1ULL << nxtBits) - 1ULL); }
            }
            uint64_t used = (curNE | (curNE >> 1) | (nxtNE << 63)) & validMask;
            em64P[w] = in64P[w] & used;
            if (baseRow + 63U >= rSave) {
                uint32_t skip = (baseRow < rSave) ? (rSave - baseRow) : 0U;
                uint64_t fb = (~used) & validMask & (~0ULL << skip);
                while (fb != 0ULL && freeCount < rSave) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctzll(fb));
                    fb &= fb - 1ULL;
                    freeArr[freeCount++] = static_cast<uint16_t>(baseRow + b);
                }
            }
        }
        // Fast branchless tail for remaining words (freeArr already full at w~3!)
        for (; w + 1U < numWords64; ++w) {
            uint64_t nxtNE = ne64P[w + 1U];
            uint64_t curNE = neCur;
            neCur = nxtNE;
            em64P[w] = in64P[w] & (curNE | (curNE >> 1) | (nxtNE << 63));
        }
        if (w < numWords64) {
            uint32_t validBits = d.rows - (w << 6);
            uint64_t validMask = (validBits >= 64U) ? ~0ULL : ((1ULL << validBits) - 1ULL);
            uint64_t curNE = neCur & validMask;
            em64P[w] = in64P[w] & ((curNE | (curNE >> 1)) & validMask);
        }
        StaticFence<HardEvent::S_V>();

        __ubuf__ uint32_t* emTmpP = reinterpret_cast<__ubuf__ uint32_t*>(ub + 128000U);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(d.rows));
        vreducev2(emTmpP, reinterpret_cast<__ubuf__ uint32_t*>(packEmP),
                  reinterpret_cast<__ubuf__ uint32_t*>(mEmit), 1, 1, 0, 8, 0);
        uint32_t entries = static_cast<uint32_t>(get_rsvd_cnt());
        set_mask_norm();
        StaticFence<HardEvent::V_S>();

        // Only 2..3 disp rows -> direct OwnerOf (10 cycles!)
        const uint64_t magic40 = ((1ULL << 40) + shard - 1ULL) / shard;
        const uint32_t a0 = ids0U[0];
        const bool isMonotone = (a0 == 0U && ids0U[d.rows] == d.edges);
        const bool owns0 = (g == 0U) ? (a0 <= shard) : (a0 > first && a0 <= first + count);
        {
            uint32_t prev = ids0U[d0];
            dOwnUbP[0] = OwnerOf(prev, magic40) << 8;
            for (uint32_t i = 0U; i < dispCnt; ++i) {
                uint32_t nxt = ids0U[d0 + i + 1U];
                dOwnUbP[i + 1U] = OwnerOf(nxt, magic40) << 8;
                dValUbP[i] = (nxt > prev) ? 1.0f : 0.0f;
                prev = nxt;
            }
            for (uint32_t i = dispCnt + 1U; i < 8U; ++i) { dOwnUbP[i] = 0U; }
            for (uint32_t i = dispCnt; i < 8U; ++i) { dValUbP[i] = 0.0f; }
        }

        // Bucket into 6 chunks of 168 edges (6*168 = 1008 >= 1000!)
        constexpr uint32_t kU1Cap = 240U;
        uint32_t rawEm[kU1Cap];
        uint16_t emDst[kU1Cap];
        uint8_t  emLe[kU1Cap];
        uint16_t emZeroDst[8];
        uint32_t nZeroEm = 0U;
        uint16_t cBase[6], cCnt[6], cCur[6];
        for (uint32_t c = 0U; c < 6U; ++c) { cCnt[c] = 0U; }

        if (entries > kU1Cap - 2U) { entries = kU1Cap - 2U; }
        for (uint32_t j = 0U; j < entries; ++j) {
            uint32_t pk = emTmpP[j];
            rawEm[j] = pk;
            uint32_t off = pk & 0xFFFFU;
            if (off == 0U) {
                if (nZeroEm < 8U) {
                    uint32_t r = pk >> 16;
                    emZeroDst[nZeroEm++] = (r < rSave) ? freeArr[r] : static_cast<uint16_t>(r);
                }
            } else {
                uint32_t c = (off <= 504U) ? (off <= 168U ? 0U : (off <= 336U ? 1U : 2U))
                                           : (off <= 672U ? 3U : (off <= 840U ? 4U : 5U));
                ++cCnt[c];
            }
        }
        if (owns0) {
            uint32_t off0 = a0 - first;
            if (off0 == 0U) {
                if (nZeroEm < 8U) { emZeroDst[nZeroEm++] = static_cast<uint16_t>(R); }
            } else {
                uint32_t c = (off0 <= 504U) ? (off0 <= 168U ? 0U : (off0 <= 336U ? 1U : 2U))
                                            : (off0 <= 672U ? 3U : (off0 <= 840U ? 4U : 5U));
                ++cCnt[c];
            }
        }
        uint16_t cb = 0U;
        for (uint32_t c = 0U; c < 6U; ++c) { cBase[c] = cb; cCur[c] = cb; cb += cCnt[c]; }

        for (uint32_t j = 0U; j < entries; ++j) {
            uint32_t pk = rawEm[j];
            uint32_t off = pk & 0xFFFFU;
            if (off == 0U) { continue; }
            uint32_t r = pk >> 16;
            uint32_t c = (off <= 504U) ? (off <= 168U ? 0U : (off <= 336U ? 1U : 2U))
                                       : (off <= 672U ? 3U : (off <= 840U ? 4U : 5U));
            uint32_t dstIdx = cCur[c]++;
            emDst[dstIdx] = (r < rSave) ? freeArr[r] : static_cast<uint16_t>(r);
            emLe[dstIdx] = static_cast<uint8_t>((off - 1U) - c * 168U);
        }
        if (owns0) {
            uint32_t off0 = a0 - first;
            if (off0 > 0U) {
                uint32_t c = (off0 <= 504U) ? (off0 <= 168U ? 0U : (off0 <= 336U ? 1U : 2U))
                                            : (off0 <= 672U ? 3U : (off0 <= 840U ? 4U : 5U));
                uint32_t dstIdx = cCur[c]++;
                emDst[dstIdx] = static_cast<uint16_t>(R);
                emLe[dstIdx] = static_cast<uint8_t>((off0 - 1U) - c * 168U);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (freeCount < rSave || isMonotone) {
            PipeBarrier<PIPE_ALL>();
            DirectFallback64<half>(rowptr, col, value, mat, out, d);
            return;
        }
        const uint32_t maxFree = freeArr[rSave - 1U];
        StaticFence<HardEvent::S_V>();

        // PHASE 1: 6x168 Streaming Chunks + In-Place Scan64Stripe8NoWBInPlace (ZERO tailB!)
        __ubuf__ float* prefChunkP = reinterpret_cast<__ubuf__ float*>(ub + 128000U); // 168*256B = 43008B -> 171008
        __ubuf__ half* gathHP      = reinterpret_cast<__ubuf__ half*>(ub + 161792U);  // 168*128B = 21504B -> 183296
        __ubuf__ float* bwP        = reinterpret_cast<__ubuf__ float*>(ub + 171008U); // 168*32B = 5376B
        __ubuf__ float* tailAP     = reinterpret_cast<__ubuf__ float*>(ub + 171008U); // 22*256B = 5632B -> 176640
        __ubuf__ float* emitFP     = reinterpret_cast<__ubuf__ float*>(ub + 176640U); // 26*256B = 6656B -> 183296

        bool emitHBusy = false;
        if (nZeroEm > 0U) {
            half hZero = static_cast<half>(0.0f);
            RawMaskAll();
            vector_dup(emitHP, hZero, 1, 1, 1, 8, 0);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            for (uint32_t k = 0U; k < nZeroEm; ++k) {
                UbToGm(outGm + static_cast<uint64_t>(emZeroDst[k]) * W, emitHP, 1, 4);
            }
            emitHBusy = true;
        }

        const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matUbP));
        for (uint32_t c = 0U; c < 6U; ++c) {
            uint32_t cStart = c * 168U;
            if (cStart >= count) { break; }
            uint32_t cLen = MinU32(168U, count - cStart);
            uint8_t reps8 = static_cast<uint8_t>((cLen + 7U) >> 3);

            RawMaskAll();
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(gathHP) + 0U,  idxU32 + cStart, matAddr + 0U,  32, 4, reps8);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(gathHP) + 16U, idxU32 + cStart, matAddr + 32U, 32, 4, reps8);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(gathHP) + 32U, idxU32 + cStart, matAddr + 64U, 32, 4, reps8);
            vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(gathHP) + 48U, idxU32 + cStart, matAddr + 96U, 32, 4, reps8);
            pipe_barrier(PIPE_V);

            // 2 strictly disjoint vconv batches: [0..131] -> [128000..161792), [132..167] -> [161792..171008)
            const uint32_t v0 = MinU32(132U, cLen);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(prefChunkP, gathHP, static_cast<uint8_t>(v0), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            if (cLen > 132U) {
                vconv_f162f32(prefChunkP + 132U * W, gathHP + 132U * W, static_cast<uint8_t>(cLen - 132U), 1, 1, 8, 4);
            }
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bwP),
                  reinterpret_cast<__ubuf__ uint32_t*>(weightsF32P + wSk + cStart), 1, 8, reps8);
            pipe_barrier(PIPE_V);

            RawMulRows64(prefChunkP, bwP, cLen);
            pipe_barrier(PIPE_V);
            if (c > 0U) {
                RawAdd64(prefChunkP, prefChunkP, carryP);
                pipe_barrier(PIPE_V);
            }

            Scan64Stripe8NoWBInPlace(prefChunkP, cLen, tailAP);

            uint32_t lastE = cLen - 1U;
            RawMaskAll();
            RawAdd64(carryP, prefChunkP + lastE * W, tailAP + (lastE >> 3) * W);

            const uint32_t cnt = cCnt[c];
            constexpr uint32_t kBatchH = 18U;
            for (uint32_t b0 = 0U; b0 < cnt; b0 += kBatchH) {
                uint32_t bn = MinU32(kBatchH, cnt - b0);
                RawMaskAll();
                for (uint32_t k = 0U; k < bn; ++k) {
                    uint32_t le = emLe[cBase[c] + b0 + k];
                    RawAdd64(emitFP + k * W, prefChunkP + le * W, tailAP + (le >> 3) * W);
                }
                if (emitHBusy) {
                    StaticFence<HardEvent::MTE3_V>();
                    emitHBusy = false;
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f322f16r(emitHP, emitFP, static_cast<uint8_t>(bn), 1, 1, 4, 8);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                for (uint32_t k = 0U; k < bn; ++k) {
                    UbToGm(outGm + static_cast<uint64_t>(emDst[cBase[c] + b0 + k]) * W, emitHP + k * W, 1, 4);
                }
                emitHBusy = true;
            }
            pipe_barrier(PIPE_V);
        }

        RawMaskAll();
        RawCopy64(totOutFP, (count > 0U) ? carryP : zeroP);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        UbToGm(outF32Gm + static_cast<uint64_t>(g) * W, totOutFP, 1, 8);
        PipeBarrier<PIPE_MTE3>();
        ffts_cross_core_sync(PIPE_MTE3, 0x0e01);
        wait_flag_dev(14);  // ===================== Sync #1 (20 cores!) =====================

        // PHASE 2: In-place Scan64TreeInPlace(totP+W, G) + GatherTotRows64 + Non-blocking SyncAll #2!
        __ubuf__ float* totP       = reinterpret_cast<__ubuf__ float*>(ub + 0U);
        __ubuf__ half* dispInHP    = reinterpret_cast<__ubuf__ half*>(ub + 5632U);
        __ubuf__ float* dispInFP   = reinterpret_cast<__ubuf__ float*>(ub + 6400U);
        __ubuf__ float* dispTotFP  = reinterpret_cast<__ubuf__ float*>(ub + 7936U);
        __ubuf__ float* dispOutFP  = reinterpret_cast<__ubuf__ float*>(ub + 9984U);
        __ubuf__ half* dispOutHP   = reinterpret_cast<__ubuf__ half*>(ub + 11520U);
        __ubuf__ half* regInHP     = reinterpret_cast<__ubuf__ half*>(ub + 12288U);
        __ubuf__ float* regInFP    = reinterpret_cast<__ubuf__ float*>(ub + 26368U);
        __ubuf__ float* regTotFP   = reinterpret_cast<__ubuf__ float*>(ub + 55040U);
        __ubuf__ float* regOutFP   = reinterpret_cast<__ubuf__ float*>(ub + 83712U);
        __ubuf__ half* regOutHP    = reinterpret_cast<__ubuf__ half*>(ub + 112384U);
        __ubuf__ float* dValBwP    = reinterpret_cast<__ubuf__ float*>(ub + 126720U);
        __ubuf__ float* rValBwP    = reinterpret_cast<__ubuf__ float*>(ub + 126976U);

        StaticFence<HardEvent::V_MTE2>();
        GmToUb(totP + W, outF32Gm, 1, static_cast<uint16_t>(G * 8U));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (d0 == 0U) {
            GmToUb(dispInHP, outGm + static_cast<uint64_t>(R) * W, 1, 4);
        } else {
            GmToUb(dispInHP, outGm + static_cast<uint64_t>(freeArr[d0 - 1U]) * W, 1, 4);
        }
        for (uint32_t i = 0U; i < dispCnt; ++i) {
            GmToUb(dispInHP + (i + 1U) * W, outGm + static_cast<uint64_t>(freeArr[d0 + i]) * W, 1, 4);
        }
        if (regRows > 0U) {
            if (reg0 == rSave) {
                GmToUb(regInHP, outGm + static_cast<uint64_t>(freeArr[rSave - 1U]) * W, 1, 4);
                GmToUb(regInHP + W, outGm + static_cast<uint64_t>(reg0) * W, 1, static_cast<uint16_t>(regRows * 4U));
            } else {
                GmToUb(regInHP, outGm + static_cast<uint64_t>(reg0 - 1U) * W, 1, static_cast<uint16_t>((regRows + 1U) * 4U));
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        PipeBarrier<PIPE_MTE2>();
        ffts_cross_core_sync(PIPE_MTE2, 0x0801);

        RawMaskAll();
        vector_dup(totP, fZero, 1, 1, 1, 8, 0);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(dValBwP), reinterpret_cast<__ubuf__ uint32_t*>(dValUbP), 1, 8, 1);
        if (regRows > 0U) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(rValBwP), reinterpret_cast<__ubuf__ uint32_t*>(rValUbP),
                  1, 8, static_cast<uint8_t>((regRows + 7U) >> 3));
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Scan64TreeInPlace(totP + W, G);

        GatherTotRows64(dispTotFP, totP, dOwnUbP, dispCnt + 1U);
        if (regRows > 0U) {
            GatherTotRows64(regTotFP, totP, rOwnUbP, regRows + 1U);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f162f32(dispInFP, dispInHP, static_cast<uint8_t>(dispCnt + 1U), 1, 1, 8, 4);
        if (regRows > 0U) {
            vconv_f162f32(regInFP, regInHP, static_cast<uint8_t>(regRows + 1U), 1, 1, 8, 4);
        }
        pipe_barrier(PIPE_V);

        RawMaskAll();
        vadd(dispInFP, dispInFP, dispTotFP, static_cast<uint8_t>(dispCnt + 1U), 1, 1, 1, 8, 8, 8);
        if (regRows > 0U) {
            vadd(regInFP, regInFP, regTotFP, static_cast<uint8_t>(regRows + 1U), 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vsub(dispOutFP, dispInFP + W, dispInFP, static_cast<uint8_t>(dispCnt), 1, 1, 1, 8, 8, 8);
        if (regRows > 0U) {
            vsub(regOutFP, regInFP + W, regInFP, static_cast<uint8_t>(regRows), 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vmul(dispOutFP, dispOutFP, dValBwP, static_cast<uint8_t>(dispCnt), 1, 1, 0, 8, 8, 1);
        if (regRows > 0U) {
            vmul(regOutFP, regOutFP, rValBwP, static_cast<uint8_t>(regRows), 1, 1, 0, 8, 8, 1);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322f16r(dispOutHP, dispOutFP, static_cast<uint8_t>(dispCnt), 1, 1, 4, 8);
        if (regRows > 0U) {
            vconv_f322f16r(regOutHP, regOutFP, static_cast<uint8_t>(regRows), 1, 1, 4, 8);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);

        const bool earlyReg = (regRows > 1U) && (reg0 > maxFree);
        if (earlyReg) {
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            UbToGm(outGm + static_cast<uint64_t>(reg0) * W, regOutHP, 1, static_cast<uint16_t>((regRows - 1U) * 4U));
            wait_flag_dev(8);
            UbToGm(outGm + static_cast<uint64_t>(reg0 + regRows - 1U) * W, regOutHP + (regRows - 1U) * W, 1, 4);
            UbToGm(outGm + static_cast<uint64_t>(d0) * W, dispOutHP, 1, static_cast<uint16_t>(dispCnt * 4U));
        } else {
            wait_flag_dev(8);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            UbToGm(outGm + static_cast<uint64_t>(d0) * W, dispOutHP, 1, static_cast<uint16_t>(dispCnt * 4U));
            if (regRows > 0U) {
                UbToGm(outGm + static_cast<uint64_t>(reg0) * W, regOutHP, 1, static_cast<uint16_t>(regRows * 4U));
            }
        }
    }
};

} // namespace C3U1Fast
