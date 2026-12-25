#pragma once
#include "kernel_operator.h"
#include "segment_min_csr_tiling.h"

namespace segment_top_block {
using namespace AscendC;

__aicore__ constexpr inline uint32_t MinU32(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ constexpr inline uint32_t MaxU32(uint32_t a, uint32_t b) { return a > b ? a : b; }
__aicore__ constexpr inline uint32_t AlignUp(uint32_t n, uint32_t a) { return (n + a - 1U) & ~(a - 1U); }
__aicore__ inline uint32_t Log2U32(uint32_t v) { return 31U - static_cast<uint32_t>(__builtin_clz(v)); }

template <typename T>
__aicore__ inline LocalTensor<T> UbAt(uint32_t byteOff) {
    return LocalTensor<T>(TPosition::VECCALC, byteOff, (196608U - byteOff) / sizeof(T));
}

template <typename T>
__aicore__ inline GlobalTensor<T> GmOf(GM_ADDR addr) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(addr));
    return g;
}

template <HardEvent ev>
__aicore__ inline void SyncEv(event_t id = EVENT_ID0) {
    SetFlag<ev>(id);
    WaitFlag<ev>(id);
}

static __aicore__ __attribute__((noinline)) void FillSeq(uint32_t dstOff, uint32_t count) {
    auto dst = UbAt<int32_t>(dstOff);
    for (uint32_t i = 0; i < 8U; ++i) {
        dst.SetValue(i, static_cast<int32_t>(i));
    }
    SyncEv<HardEvent::S_V>();
    auto *__restrict__ p = reinterpret_cast<__ubuf__ int32_t *>(dst.GetPhyAddr());
    for (uint32_t span = 8U; span < count; span <<= 1U) {
        const uint32_t n = MinU32(span, count - span);
        if (n < 64U) {
            set_vector_mask(0ULL, (1ULL << n) - 1ULL);
            vadds(p + span, p, static_cast<int32_t>(span), 1, 1, 1, 8, 8);
        } else {
            set_vector_mask(~0ULL, ~0ULL);
            vadds(p + span, p, static_cast<int32_t>(span), static_cast<uint8_t>(n >> 6), 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void InitMaskAddr(uint32_t maskAddrOff, uint32_t maskOff) {
    auto maskAddrBuf = UbAt<uint32_t>(maskAddrOff);
    uint32_t selAddr = static_cast<uint32_t>(UbAt<uint8_t>(maskOff).GetPhyAddr());
    for (uint32_t i = 0; i < 8U; ++i) {
        maskAddrBuf.SetValue(i, selAddr);
    }
    SyncEv<HardEvent::S_V>();
}

__aicore__ inline void FastMinF32(LocalTensor<float> dst, LocalTensor<float> s0, LocalTensor<float> s1, uint32_t cnt64) {
    vmin(reinterpret_cast<__ubuf__ float *>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float *>(s0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float *>(s1.GetPhyAddr()),
         static_cast<uint8_t>(cnt64 >> 6), 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void FastCmpLtF32(LocalTensor<uint8_t> dst, LocalTensor<float> s0, LocalTensor<float> s1, uint32_t cnt64) {
    vcmpv_lt(reinterpret_cast<__ubuf__ uint8_t *>(dst.GetPhyAddr()),
             reinterpret_cast<__ubuf__ float *>(s0.GetPhyAddr()),
             reinterpret_cast<__ubuf__ float *>(s1.GetPhyAddr()),
             static_cast<uint8_t>(cnt64 >> 6), 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void FastCmpGeF32(LocalTensor<uint8_t> dst, LocalTensor<float> s0, LocalTensor<float> s1, uint32_t cnt64) {
    vcmpv_ge(reinterpret_cast<__ubuf__ uint8_t *>(dst.GetPhyAddr()),
             reinterpret_cast<__ubuf__ float *>(s0.GetPhyAddr()),
             reinterpret_cast<__ubuf__ float *>(s1.GetPhyAddr()),
             static_cast<uint8_t>(cnt64 >> 6), 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void FastSelectF32(LocalTensor<float> dst, uint32_t maskAddrOff,
                                     LocalTensor<float> src0, LocalTensor<float> src1, uint32_t cnt64) {
    set_cmpmask(reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(maskAddrOff).GetPhyAddr()));
    PipeBarrier<PIPE_V>();
    vsel(reinterpret_cast<__ubuf__ float *>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float *>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ float *>(src1.GetPhyAddr()),
         static_cast<uint8_t>(cnt64 >> 6), 1, 1, 1, 8, 8, 8, 2);
}

__aicore__ inline void FastSelectS16(LocalTensor<int16_t> dst, uint32_t maskAddrOff,
                                     LocalTensor<int16_t> src0, LocalTensor<int16_t> src1, uint32_t cnt128) {
    set_cmpmask(reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(maskAddrOff).GetPhyAddr()));
    PipeBarrier<PIPE_V>();
    vsel(reinterpret_cast<__ubuf__ half *>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ half *>(src0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ half *>(src1.GetPhyAddr()),
         static_cast<uint8_t>((cnt128 + 127U) >> 7), 1, 1, 1, 8, 8, 8, 2);
}

__aicore__ inline void FastGatherF32(LocalTensor<float> dst, LocalTensor<float> src,
                                     LocalTensor<uint32_t> off, uint32_t cnt64) {
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(dst.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(off.GetPhyAddr()),
            static_cast<uint32_t>(src.GetPhyAddr()), 8, static_cast<uint8_t>(cnt64 >> 6));
}

__aicore__ inline void FastGatherS16(LocalTensor<int16_t> dst, LocalTensor<int16_t> src,
                                     LocalTensor<uint32_t> off, uint32_t cnt128) {
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(dst.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(off.GetPhyAddr()),
            static_cast<uint32_t>(src.GetPhyAddr()), 8, static_cast<uint8_t>(cnt128 >> 7));
}

__aicore__ inline void FastReducePatF32(LocalTensor<float> dst, LocalTensor<float> src,
                                        uint8_t patMode, uint32_t count) {
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t *>(src.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t *>(src.GetPhyAddr()),
              static_cast<uint8_t>((count + 63U) >> 6), 1, patMode, 8, 0);
}

__aicore__ inline void FastReducePatS16(LocalTensor<int16_t> dst, LocalTensor<int16_t> src,
                                        uint8_t patMode, uint32_t count) {
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dst.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint16_t *>(src.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint16_t *>(src.GetPhyAddr()),
              static_cast<uint8_t>((count + 127U) >> 7), 1, patMode, 8, 0);
}

__aicore__ inline void FastShiftF32Raw(LocalTensor<float> dst, LocalTensor<float> src,
                                       LocalTensor<uint32_t> maskPat, uint32_t count) {
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t *>(src.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint32_t *>(maskPat.GetPhyAddr()),
              static_cast<uint8_t>((count + 63U) >> 6), 1, 0, 8, 1);
}

__aicore__ inline void FastShiftS16Raw(LocalTensor<int16_t> dst, LocalTensor<int16_t> src,
                                       LocalTensor<uint16_t> maskPat, uint32_t count) {
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dst.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint16_t *>(src.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint16_t *>(maskPat.GetPhyAddr()),
              static_cast<uint8_t>((count + 127U) >> 7), 1, 0, 8, 1);
}

template <typename T>
__aicore__ inline void CopyG2U(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t elems) {
    copy_gm_to_ubuf((__ubuf__ void *)dst.GetPhyAddr(), (__gm__ void *)src.GetPhyAddr(),
                    0, 1, static_cast<uint16_t>((elems * sizeof(T)) >> 5), 0, 0);
}
template <typename T>
__aicore__ inline void CopyU2G(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t elems) {
    copy_ubuf_to_gm((__gm__ void *)dst.GetPhyAddr(), (__ubuf__ void *)src.GetPhyAddr(),
                    0, 1, static_cast<uint16_t>((elems * sizeof(T)) >> 5), 0, 0);
}
template <typename T>
__aicore__ inline void CopyU2G2D(GlobalTensor<T> dst, LocalTensor<T> src, const DataCopyParams &p) {
    copy_ubuf_to_gm((__gm__ void *)dst.GetPhyAddr(), (__ubuf__ void *)src.GetPhyAddr(),
                    0, p.blockCount, p.blockLen, p.srcStride, p.dstStride);
}

static __aicore__ __attribute__((noinline)) void TransposeF32DynAll(
    LocalTensor<float> dst, LocalTensor<float> src,
    uint32_t height, uint32_t width, uint32_t inputPitch) {
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
    const uint32_t rep = height >> 4;
    const TransDataTo5HDParams params(false, false, static_cast<uint8_t>(rep),
                                      rep == 1U ? 0U : 2U,
                                      rep == 1U ? 0U : static_cast<uint16_t>(2U * inputPitch));
    #pragma unroll 1
    for (uint32_t col = 0U; col < width; col += 8U) {
        uint64_t inAddr[16], outAddr[16];
        #pragma unroll
        for (uint32_t line = 0U; line < 16U; ++line) {
            inAddr[line] = srcBase + 4U * (line * inputPitch + col);
            outAddr[line] = dstBase + 4U * ((col + line / 2U) * height + (line & 1U) * 8U);
        }
        TransDataTo5HD<float>(outAddr, inAddr, params);
    }
}

static __aicore__ __attribute__((noinline)) void RunPrepareQueries(
    GM_ADDR indptr, GM_ADDR metaAddr, uint32_t rows, uint32_t segments,
    uint32_t shiftSt, uint32_t stStride, uint32_t emptySlot,
    uint32_t blkIdx, uint32_t blkNum, uint32_t srcTiles, bool useIdx16) {
    constexpr uint32_t kQBatch = 512U;
    constexpr uint32_t kQBytes = kQBatch * 4U;

    auto ptrGm = GmOf<int64_t>(indptr);
    auto metaFGm = GmOf<float>(metaAddr);

    auto words    = UbAt<int64_t>(0U);
    uint32_t p    = 8192U;
    const uint32_t off8Byte = p;
    auto off8     = UbAt<int32_t>(p); p += kQBytes;
    auto bI32     = UbAt<int32_t>(p); p += kQBytes;
    auto eI32     = UbAt<int32_t>(p); p += kQBytes;
    auto bF       = UbAt<float>(p);   p += kQBytes;
    auto eF       = UbAt<float>(p);   p += kQBytes;
    auto left     = UbAt<int32_t>(p); p += kQBytes;
    auto right    = UbAt<int32_t>(p); p += kQBytes;
    auto span     = UbAt<int32_t>(p); p += kQBytes;
    auto logs     = UbAt<int32_t>(p); p += kQBytes;
    auto power    = UbAt<int32_t>(p); p += kQBytes;
    auto zeros    = UbAt<float>(p);   p += kQBytes;
    auto sentHi   = UbAt<float>(p);   p += kQBytes;
    auto emptyVal = UbAt<float>(p);   p += kQBytes;
    auto clampLo  = UbAt<float>(p);   p += kQBytes;
    auto clampHi  = UbAt<float>(p);   p += kQBytes;
    auto outChunk = UbAt<float>(p);
    auto outB     = UbAt<float>(p);
    auto outE     = UbAt<float>(p + kQBytes);
    auto outL     = UbAt<float>(p + 2U * kQBytes);
    auto outR     = UbAt<float>(p + 3U * kQBytes);
    p += 4U * kQBytes;
    const uint32_t maskOff = p;
    const uint32_t maskAddrOff = p + 256U;
    auto mask = UbAt<uint8_t>(maskOff);

    const uint32_t qPad = AlignUp(segments, kQBatch);
    const uint32_t numChunks = qPad >> 9;
    uint32_t qStart, qStep;
    if (srcTiles < blkNum && numChunks <= 2U * (blkNum - srcTiles)) {
        if (blkIdx < srcTiles) return;
        qStart = blkIdx - srcTiles;
        qStep = blkNum - srcTiles;
    } else {
        qStart = blkNum - 1U - blkIdx;
        qStep = blkNum;
    }
    if (qStart >= numChunks) return;

    FillSeq(off8Byte, kQBatch);
    set_vector_mask(~0ULL, ~0ULL);
    auto *__restrict__ off8P    = reinterpret_cast<__ubuf__ int32_t *>(off8.GetPhyAddr());
    auto *__restrict__ off8UP   = reinterpret_cast<__ubuf__ uint32_t *>(off8.GetPhyAddr());
    auto *__restrict__ bI32P    = reinterpret_cast<__ubuf__ int32_t *>(bI32.GetPhyAddr());
    auto *__restrict__ eI32P    = reinterpret_cast<__ubuf__ int32_t *>(eI32.GetPhyAddr());
    auto *__restrict__ bFP      = reinterpret_cast<__ubuf__ float *>(bF.GetPhyAddr());
    auto *__restrict__ eFP      = reinterpret_cast<__ubuf__ float *>(eF.GetPhyAddr());
    auto *__restrict__ leftP    = reinterpret_cast<__ubuf__ int32_t *>(left.GetPhyAddr());
    auto *__restrict__ rightP   = reinterpret_cast<__ubuf__ int32_t *>(right.GetPhyAddr());
    auto *__restrict__ spanP    = reinterpret_cast<__ubuf__ int32_t *>(span.GetPhyAddr());
    auto *__restrict__ logsP    = reinterpret_cast<__ubuf__ int32_t *>(logs.GetPhyAddr());
    auto *__restrict__ powerP   = reinterpret_cast<__ubuf__ int32_t *>(power.GetPhyAddr());
    auto *__restrict__ clampLoP = reinterpret_cast<__ubuf__ float *>(clampLo.GetPhyAddr());
    auto *__restrict__ clampHiP = reinterpret_cast<__ubuf__ float *>(clampHi.GetPhyAddr());
    auto *__restrict__ maskP    = reinterpret_cast<__ubuf__ uint8_t *>(mask.GetPhyAddr());
    float bias = useIdx16 ? -32768.0f : 0.0f;
    float stStrideF = static_cast<float>(static_cast<int32_t>(stStride));
    float sentHiF = static_cast<float>(static_cast<int32_t>(rows + 1U)) + bias;
    float clampHiF = static_cast<float>(static_cast<int32_t>(rows));
    vshl(off8P, off8P, static_cast<int32_t>(3), 8, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float *>(zeros.GetPhyAddr()), bias, 8, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float *>(sentHi.GetPhyAddr()), sentHiF, 8, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ int32_t *>(emptyVal.GetPhyAddr()),
               static_cast<int32_t>(emptySlot * 4U), 8, 1, 1, 8, 8);
    vector_dup(clampLoP, 0.0f, 8, 1, 1, 8, 8);
    vector_dup(clampHiP, clampHiF, 8, 1, 1, 8, 8);
    InitMaskAddr(maskAddrOff, maskOff);
    const uint32_t wordsBase = static_cast<uint32_t>(words.GetPhyAddr());

    #pragma unroll 1
    for (uint32_t ch = qStart; ch < numChunks; ch += qStep) {
        const uint32_t first = ch * kQBatch;
        const uint32_t valid = (first < segments) ? MinU32(kQBatch, segments - first) : 0U;
        if (valid > 0U) {
            copy_gm_to_ubuf_align_b32((__ubuf__ void *)words.GetPhyAddr(),
                                      (__gm__ void *)ptrGm[first].GetPhyAddr(),
                                      0, 1, (valid + 1U) * 8U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (valid < kQBatch) {
            auto *__restrict__ wP = reinterpret_cast<__ubuf__ int64_t *>(words.GetPhyAddr());
            #pragma unroll 1
            for (uint32_t i = valid + 1U; i <= kQBatch; ++i) wP[i] = 0LL;
            if (valid == 0U) wP[0] = 0LL;
            SyncEv<HardEvent::S_V>();
        }

        set_vector_mask(~0ULL, ~0ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(bI32P), off8UP, wordsBase, 8, 8);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(eI32P), off8UP, wordsBase + 8U, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_s322f32(bFP, bI32P, 8, 1, 1, 8, 8);
        vconv_s322f32(eFP, eI32P, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmax(bFP, bFP, clampLoP, 8, 1, 1, 1, 8, 8, 8);
        vmax(eFP, eFP, clampLoP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vmin(bFP, bFP, clampHiP, 8, 1, 1, 1, 8, 8, 8);
        vmin(eFP, eFP, clampHiP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(bI32P, bFP, 8, 1, 1, 8, 8);
        vconv_f322s32r(eI32P, eFP, 8, 1, 1, 8, 8);
        vcmpv_lt(maskP, bFP, eFP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vshr(leftP, bI32P, static_cast<int32_t>(shiftSt), 8, 1, 1, 8, 8, false);
        vadds(rightP, eI32P, static_cast<int32_t>(-1), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(rightP, rightP, static_cast<int32_t>(shiftSt), 8, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();
        vmax(rightP, rightP, leftP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(spanP, rightP, leftP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(spanP, spanP, static_cast<int32_t>(1), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_s322f32(reinterpret_cast<__ubuf__ float *>(spanP), spanP, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(logsP, spanP, static_cast<int32_t>(23), 8, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();
        vshl(powerP, logsP, static_cast<int32_t>(23), 8, 1, 1, 8, 8);
        vadds(logsP, logsP, static_cast<int32_t>(-127), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(powerP, reinterpret_cast<__ubuf__ float *>(powerP), 8, 1, 1, 8, 8);
        vconv_s322f32(reinterpret_cast<__ubuf__ float *>(logsP), logsP, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmuls(reinterpret_cast<__ubuf__ float *>(logsP), reinterpret_cast<__ubuf__ float *>(logsP), stStrideF, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(logsP, reinterpret_cast<__ubuf__ float *>(logsP), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(leftP, logsP, leftP, 8, 1, 1, 1, 8, 8, 8);
        vadd(rightP, logsP, rightP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(rightP, rightP, powerP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(rightP, rightP, static_cast<int32_t>(1), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vshl(leftP, leftP, static_cast<int32_t>(2), 8, 1, 1, 8, 8);
        vshl(rightP, rightP, static_cast<int32_t>(2), 8, 1, 1, 8, 8);
        if (useIdx16) {
            vadds(bFP, bFP, -32768.0f, 8, 1, 1, 8, 8);
            vadds(eFP, eFP, -32768.0f, 8, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        FastSelectF32(outB, maskAddrOff, bF, zeros, kQBatch);
        PipeBarrier<PIPE_V>();
        FastSelectF32(outE, maskAddrOff, eF, sentHi, kQBatch);
        PipeBarrier<PIPE_V>();
        FastSelectF32(outL, maskAddrOff, left.ReinterpretCast<float>(), emptyVal, kQBatch);
        PipeBarrier<PIPE_V>();
        FastSelectF32(outR, maskAddrOff, right.ReinterpretCast<float>(), emptyVal, kQBatch);
        SyncEv<HardEvent::V_MTE3>();
        CopyU2G(metaFGm[ch * (4U * kQBatch)], outChunk, 4U * kQBatch);
        SyncEv<HardEvent::MTE3_V>();
        SyncEv<HardEvent::V_MTE2>();
    }
}

__aicore__ constexpr inline uint64_t PackRmqCfg(
    uint32_t cols, uint32_t shiftAtom, uint32_t shiftSt, uint32_t tileRows,
    uint32_t ansBlkSegs, uint32_t maxEdgeSlots, uint32_t edgeStride,
    uint32_t useIdx16, uint32_t metaMode) {
    return static_cast<uint64_t>(cols) |
           (static_cast<uint64_t>(shiftAtom) << 8) |
           (static_cast<uint64_t>(shiftSt) << 12) |
           (static_cast<uint64_t>(maxEdgeSlots) << 16) |
           (static_cast<uint64_t>(edgeStride) << 24) |
           (static_cast<uint64_t>(ansBlkSegs) << 32) |
           (static_cast<uint64_t>(useIdx16) << 48) |
           (static_cast<uint64_t>(metaMode) << 49) |
           (static_cast<uint64_t>(tileRows) << 52);
}
__aicore__ inline uint32_t CfgCols(uint64_t c)       { return static_cast<uint32_t>(c & 0xFFULL); }
__aicore__ inline uint32_t CfgShiftAtom(uint64_t c)  { return static_cast<uint32_t>((c >> 8) & 0xFULL); }
__aicore__ inline uint32_t CfgShiftSt(uint64_t c)    { return static_cast<uint32_t>((c >> 12) & 0xFULL); }
__aicore__ inline uint32_t CfgMaxSlots(uint64_t c)   { return static_cast<uint32_t>((c >> 16) & 0xFFULL); }
__aicore__ inline uint32_t CfgEdgeStride(uint64_t c) { return static_cast<uint32_t>((c >> 24) & 0xFFULL); }
__aicore__ inline uint32_t CfgAnsBlk(uint64_t c)     { return static_cast<uint32_t>((c >> 32) & 0xFFFFULL); }
__aicore__ inline uint32_t CfgUseIdx16(uint64_t c)   { return static_cast<uint32_t>((c >> 48) & 1ULL); }
__aicore__ inline uint32_t CfgMetaMode(uint64_t c)   { return static_cast<uint32_t>((c >> 49) & 3ULL); }
__aicore__ inline uint32_t CfgTileRows(uint64_t c)   { return static_cast<uint32_t>((c >> 52) & 0xFFFULL); }

// Fixed constexpr slot0 layout for FP32 (total 48128 B = 47 KiB; all 4 shapes <= 186 KiB <= 192 KiB!)
static constexpr uint32_t kF32BufStride    = 12288U;
static constexpr uint32_t kF32OffLeftV     = 24576U;
static constexpr uint32_t kF32OffRightV    = 26624U;
static constexpr uint32_t kF32OffWinOff    = 28672U;
static constexpr uint32_t kF32OffOutR16    = 30720U;
static constexpr uint32_t kF32OffEdgeRaw   = 31744U; // 8192 B max
static constexpr uint32_t kF32OffEdgeLeaf  = 39936U; // 1024 B max (256 floats)
static constexpr uint32_t kF32OffEdgeStep  = 40960U; // 1024 B max
static constexpr uint32_t kF32OffEdgePairs = 41984U; // 512 B
static constexpr uint32_t kF32OffEdgeReq   = 42496U; // 512 B
static constexpr uint32_t kF32OffShiftM0   = 43008U; // 4096 B (4 * 1024 B)
static constexpr uint32_t kF32OffMask0     = 47104U; // 512 B
static constexpr uint32_t kF32OffHiMask    = 47616U; // 256 B
static constexpr uint32_t kF32OffMaskAddr0 = 47872U; // 512 B

struct F32RmqCfg {
    uint32_t cols;
    uint32_t shiftAtom;
    uint32_t shiftSt;
    uint32_t tileRows;
    uint32_t ansBlkSegs;
    uint32_t maxEdgeSlots;
    uint32_t edgeStride;
    uint32_t useIdx16;
};

static __aicore__ __attribute__((noinline)) void DoublingAddF32(
    __ubuf__ float *p, uint32_t initSpan, uint32_t limitSpan, uint32_t unitElem, float deltaScale) {
    #pragma unroll 1
    for (uint32_t s = initSpan; s < limitSpan; s <<= 1U) {
        const uint32_t n = s * unitElem;
        float d = static_cast<float>(static_cast<int32_t>(s)) * deltaScale;
        if (n < 64U) {
            set_vector_mask(0ULL, (1ULL << n) - 1ULL);
            vadds(p + n, p, d, 1, 1, 1, 8, 8);
        } else {
            set_vector_mask(~0ULL, ~0ULL);
            vadds(p + n, p, d, static_cast<uint8_t>(n >> 6), 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ __attribute__((noinline)) void IssueSubLoadF32(
    GlobalTensor<float> srcGm, LocalTensor<float> dst,
    uint32_t row0, uint32_t subRows, uint32_t rows, uint32_t cols,
    uint32_t bufId, event_t evId) {
    WaitFlag<HardEvent::V_MTE2>(bufId ? EVENT_ID3 : EVENT_ID2);
    const uint32_t valid = (row0 < rows) ? MinU32(subRows, rows - row0) : 0U;
    if (valid < subRows) {
        const uint32_t padElems = (subRows - valid) * cols;
        auto *__restrict__ p = reinterpret_cast<__ubuf__ float *>(dst[valid * cols].GetPhyAddr());
        float infF = __builtin_inff();
        set_vector_mask(~0ULL, ~0ULL);
        const uint32_t fullRep = padElems >> 6;
        #pragma unroll 1
        for (uint32_t off = 0U; off < fullRep; off += 255U) {
            const uint8_t r = static_cast<uint8_t>(MinU32(255U, fullRep - off));
            vector_dup(p + (off << 6), infF, r, 1, 1, 8, 8);
        }
        const uint32_t rem = padElems & 63U;
        if (rem) {
            set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
            vector_dup(p + (fullRep << 6), infF, 1, 1, 1, 8, 8);
            set_vector_mask(~0ULL, ~0ULL);
        }
        SyncEv<HardEvent::V_MTE2>(EVENT_ID4);
    }
    if (valid > 0U) {
        CopyG2U(dst, srcGm[static_cast<uint64_t>(row0) * cols], valid * cols);
    }
    SetFlag<HardEvent::MTE2_V>(evId);
}

// Adjacent-pair RowTree reduction for FP32 wide columns (cols in {32, 64}).
static __aicore__ __attribute__((noinline)) void PrepareSrcF32RowTree(
    GM_ADDR src, GM_ADDR out, uint32_t rows, uint32_t atomPitch, uint32_t blkIdx, uint32_t blkNum,
    uint32_t cols, uint32_t shiftAtom) {
    auto srcGm = GmOf<float>(src);
    auto sumValGm = GmOf<float>(out);
    auto sumIdx16Gm = GmOf<int16_t>(out)[static_cast<uint64_t>(cols * atomPitch) * 2U];

    constexpr uint32_t kTileRows = 256U;
    const uint32_t numSubs   = (cols == 64U) ? 2U : 1U;
    const uint32_t subRows   = (cols == 64U) ? 128U : 256U;
    const uint32_t subElems  = subRows * cols;            // always 8192 floats = 32 KB!
    const uint32_t subBytes  = subElems * 4U;             // 32768 B
    const uint32_t atomsPerTile = kTileRows >> shiftAtom; // 16 (K=64) or 64 (K=32)
    const uint32_t atomsPerSub  = subRows >> shiftAtom;   // 8 (K=64) or 64 (K=32)
    const uint32_t subAtomElems = atomsPerSub * cols;     // 512 (K=64) or 2048 (K=32)
    const uint32_t atomElems = atomsPerTile * cols;       // 1024 (K=64) or 2048 (K=32)
    const uint32_t atomBytes = atomElems * 4U;            // 4096 B or 8192 B
    const uint32_t atomI16B  = atomElems * 2U;            // 2048 B or 4096 B

    LocalTensor<float> inBuf[2] = {UbAt<float>(0U), UbAt<float>(subBytes)};
    uint32_t p = 2U * subBytes; // 65536 B
    const uint32_t halfBytes = subBytes >> 1; // 16384 B
    auto vCur     = UbAt<float>(p); p += halfBytes;
    auto iCur     = UbAt<float>(p); p += halfBytes;
    const uint32_t nxtBytes = (cols == 64U) ? (halfBytes >> 1) : 0U;
    auto vNxt     = UbAt<float>(p); p += nxtBytes;
    auto iNxt     = UbAt<float>(p); p += nxtBytes;
    auto idxEv    = UbAt<float>(p); p += halfBytes;
    auto idxOd    = UbAt<float>(p); p += halfBytes;
    auto v1       = UbAt<float>(p); p += atomBytes;
    auto i1       = UbAt<float>(p); p += atomBytes;
    auto atomBase = UbAt<float>(p); p += atomBytes;
    LocalTensor<float> trVal[2]     = {UbAt<float>(p), UbAt<float>(p + atomBytes)}; p += 2U * atomBytes;
    auto trIdxF                     = UbAt<float>(p); p += atomBytes;
    LocalTensor<int16_t> trIdx16[2] = {UbAt<int16_t>(p), UbAt<int16_t>(p + atomI16B)}; p += 2U * atomI16B;
    const uint32_t maskOff = p; p += 2048U;
    const uint32_t maskAddrOff = p;
    auto mask = UbAt<uint8_t>(maskOff);

    InitMaskAddr(maskAddrOff, maskOff);
    const uint32_t atomRows = 1U << shiftAtom;
    const uint64_t rowMaskLo = (cols == 64U) ? ~0ULL : 0xFFFFFFFFULL;
    auto *__restrict__ idxEvP = reinterpret_cast<__ubuf__ float *>(idxEv.GetPhyAddr());
    auto *__restrict__ idxOdP = reinterpret_cast<__ubuf__ float *>(idxOd.GetPhyAddr());
    auto *__restrict__ aBaseP = reinterpret_cast<__ubuf__ float *>(atomBase.GetPhyAddr());
    set_vector_mask(0ULL, rowMaskLo);
    vector_dup(idxEvP, 0.0f, 1, 1, 1, 8, 8);
    float biasF = -32768.0f;
    vector_dup(aBaseP, biasF, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    DoublingAddF32(idxEvP, 1U, atomRows >> 1, cols, 2.0f);
    DoublingAddF32(idxEvP, (atomRows >> 1) * cols, subElems >> 1, 1U, 0.0f);
    vadds(idxOdP, idxEvP, 1.0f, static_cast<uint8_t>((subElems >> 1) >> 6), 1, 1, 8, 8);
    DoublingAddF32(aBaseP, 1U, atomsPerTile, cols, static_cast<float>(static_cast<int32_t>(1U << shiftAtom)));
    PipeBarrier<PIPE_V>();

    const uint32_t numTiles = (rows + kTileRows - 1U) >> 8;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);

    const DataCopyParams valStore{static_cast<uint16_t>(cols), static_cast<uint16_t>(atomsPerTile >> 3),
                                  0U, static_cast<uint16_t>((atomPitch - atomsPerTile) >> 3)};
    const DataCopyParams idxStore{static_cast<uint16_t>(cols), static_cast<uint16_t>(atomsPerTile >> 4),
                                  0U, static_cast<uint16_t>((atomPitch - atomsPerTile) >> 4)};
    auto mAddrPtr = reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(maskAddrOff).GetPhyAddr());
    auto vCurP    = reinterpret_cast<__ubuf__ float *>(vCur.GetPhyAddr());
    auto iCurP    = reinterpret_cast<__ubuf__ float *>(iCur.GetPhyAddr());
    auto vNxtP    = reinterpret_cast<__ubuf__ float *>(vNxt.GetPhyAddr());
    auto iNxtP    = reinterpret_cast<__ubuf__ float *>(iNxt.GetPhyAddr());
    auto v1P      = reinterpret_cast<__ubuf__ float *>(v1.GetPhyAddr());
    auto i1P      = reinterpret_cast<__ubuf__ float *>(i1.GetPhyAddr());
    auto mPtr     = reinterpret_cast<__ubuf__ uint8_t *>(mask.GetPhyAddr());

    const uint8_t rowBlks  = static_cast<uint8_t>(cols >> 3); // 8 (K=64) or 4 (K=32)
    const uint8_t pairBlks = static_cast<uint8_t>(cols >> 2); // 16 (K=64) or 8 (K=32)

    uint32_t curIn = 0U, curOut = 0U;
    if (blkIdx < numTiles) {
        IssueSubLoadF32(srcGm, inBuf[0U], blkIdx << 8, subRows, rows, cols, 0U, EVENT_ID0);
    }

    #pragma unroll 1
    for (uint32_t tileIdx = blkIdx; tileIdx < numTiles; tileIdx += blkNum) {
        const uint32_t row0 = tileIdx << 8;
        const uint32_t nextTile = tileIdx + blkNum;

        #pragma unroll 1
        for (uint32_t sub = 0U; sub < numSubs; ++sub) {
            const uint32_t nextIn = curIn ^ 1U;
            if (sub + 1U < numSubs) {
                IssueSubLoadF32(srcGm, inBuf[nextIn], row0 + subRows, subRows, rows, cols,
                                nextIn, nextIn ? EVENT_ID1 : EVENT_ID0);
            } else if (nextTile < numTiles) {
                IssueSubLoadF32(srcGm, inBuf[nextIn], nextTile << 8, subRows, rows, cols,
                                nextIn, nextIn ? EVENT_ID1 : EVENT_ID0);
            }

            WaitFlag<HardEvent::MTE2_V>(curIn ? EVENT_ID1 : EVENT_ID0);
            auto inP = reinterpret_cast<__ubuf__ float *>(inBuf[curIn].GetPhyAddr());
            set_vector_mask(~0ULL, ~0ULL);
            vadds(inP, inP, 0.0f, static_cast<uint8_t>(subElems >> 6), 1, 1, 8, 8);
            set_vector_mask(0ULL, rowMaskLo);
            set_cmpmask(mAddrPtr);
            PipeBarrier<PIPE_V>();

            uint8_t rep = static_cast<uint8_t>(subRows >> 1);
            vmin(vCurP, inP, inP + cols, rep, 1, 1, 1, rowBlks, pairBlks, pairBlks);
            vcmpv_lt(mPtr, inP + cols, inP, rep, 1, 1, 1, 8, pairBlks, pairBlks);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(curIn ? EVENT_ID3 : EVENT_ID2);
            vsel(iCurP, idxOdP, idxEvP, rep, 1, 1, 1, rowBlks, rowBlks, rowBlks, 2);
            PipeBarrier<PIPE_V>();

            auto srcVP = vCurP, srcIP = iCurP;
            auto altVP = vNxtP, altIP = iNxtP;
            #pragma unroll 1
            for (uint32_t st = 1U; st < shiftAtom; ++st) {
                rep >>= 1;
                const bool isLast = (st + 1U == shiftAtom);
                auto dstVP = isLast ? (v1P + sub * subAtomElems) : altVP;
                auto dstIP = isLast ? (i1P + sub * subAtomElems) : altIP;
                vmin(dstVP, srcVP, srcVP + cols, rep, 1, 1, 1, rowBlks, pairBlks, pairBlks);
                vcmpv_lt(mPtr, srcVP + cols, srcVP, rep, 1, 1, 1, 8, pairBlks, pairBlks);
                PipeBarrier<PIPE_V>();
                vsel(dstIP, srcIP + cols, srcIP, rep, 1, 1, 1, rowBlks, pairBlks, pairBlks, 2);
                PipeBarrier<PIPE_V>();
                auto tv = srcVP; srcVP = altVP; altVP = tv;
                auto ti = srcIP; srcIP = altIP; altIP = ti;
            }
            curIn = nextIn;
        }

        set_vector_mask(~0ULL, ~0ULL);
        const uint8_t aRep = static_cast<uint8_t>(atomElems >> 6);
        vadd(i1P, i1P, aBaseP, aRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        float row0F = static_cast<float>(static_cast<int32_t>(row0));
        vadds(i1P, i1P, row0F, aRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(curOut ? EVENT_ID7 : EVENT_ID6);
        TransposeF32DynAll(trVal[curOut], v1, atomsPerTile, cols, cols);
        TransposeF32DynAll(trIdxF, i1, atomsPerTile, cols, cols);
        PipeBarrier<PIPE_V>();
        vconv_f322s16r(reinterpret_cast<__ubuf__ int16_t *>(trIdx16[curOut].GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float *>(trIdxF.GetPhyAddr()), aRep, 1, 1, 4, 8);
        SyncEv<HardEvent::V_MTE3>(EVENT_ID5);

        const uint32_t atom0 = row0 >> shiftAtom;
        CopyU2G2D(sumValGm[atom0], trVal[curOut], valStore);
        CopyU2G2D(sumIdx16Gm[atom0], trIdx16[curOut], idxStore);
        SetFlag<HardEvent::MTE3_V>(curOut ? EVENT_ID7 : EVENT_ID6);
        curOut ^= 1U;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
}

static __aicore__ __attribute__((noinline)) void PrepareSrcF32Transpose(
    GM_ADDR src, GM_ADDR out, uint32_t rows, uint32_t atomPitch, uint32_t blkIdx, uint32_t blkNum,
    const F32RmqCfg &cfg) {
    auto srcGm = GmOf<float>(src);
    auto sumValGm = GmOf<float>(out);
    const uint32_t sumValFloats = cfg.cols * atomPitch;
    auto sumIdx16Gm = GmOf<int16_t>(out)[static_cast<uint64_t>(sumValFloats) * 2U];
    auto sumIdxFGm = sumValGm[sumValFloats];

    const uint32_t atom = 1U << cfg.shiftAtom;
    const uint32_t tileElems = cfg.tileRows * cfg.cols; // always 8192 floats = 32 KB!
    const uint32_t tileBytes = tileElems * 4U;
    const uint32_t atomsPerTile = cfg.tileRows >> cfg.shiftAtom; // always 16!
    const uint32_t totalAtoms = cfg.cols * atomsPerTile;         // 256 (K=16) or 128 (K=8)
    const uint32_t atomBytes = AlignUp(totalAtoms * 4U, 512U);

    LocalTensor<float> inBuf[2] = {UbAt<float>(0U), UbAt<float>(tileBytes)};
    auto trans = UbAt<float>(2U * tileBytes);
    uint32_t p = 3U * tileBytes;
    auto pairs = UbAt<float>(p); p += AlignUp(totalAtoms * 8U, 512U);
    LocalTensor<float> outVal[2]    = {UbAt<float>(p), UbAt<float>(p + atomBytes)}; p += 2U * atomBytes;
    LocalTensor<float> outIdxF[2]   = {UbAt<float>(p), UbAt<float>(p + atomBytes)}; p += 2U * atomBytes;
    LocalTensor<int16_t> outIdx16[2] = {UbAt<int16_t>(p), UbAt<int16_t>(p + atomBytes)}; p += 2U * atomBytes;
    auto localBase = UbAt<int32_t>(p);

    auto *__restrict__ lbP = reinterpret_cast<__ubuf__ int32_t *>(localBase.GetPhyAddr());
    const int32_t biasI = cfg.useIdx16 ? -32768 : 0;
    #pragma unroll 1
    for (uint32_t a = 0U; a < atomsPerTile; ++a) {
        lbP[a] = static_cast<int32_t>(a << cfg.shiftAtom) + biasI;
    }
    SyncEv<HardEvent::S_V>();
    #pragma unroll 1
    for (uint32_t c = 1U; c < cfg.cols; c <<= 1U) {
        const uint32_t n = c * atomsPerTile;
        if (n < 64U) {
            set_vector_mask(0ULL, (1ULL << n) - 1ULL);
            vadds(lbP + n, lbP, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
        } else {
            set_vector_mask(~0ULL, ~0ULL);
            vadds(lbP + n, lbP, static_cast<int32_t>(0), static_cast<uint8_t>(n >> 6), 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }
    set_vector_mask(~0ULL, ~0ULL);

    const uint32_t numTiles = (rows + cfg.tileRows - 1U) / cfg.tileRows;
    uint32_t curBuf = 0U;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);

    if (blkIdx < numTiles) {
        IssueSubLoadF32(srcGm, inBuf[0U], blkIdx * cfg.tileRows, cfg.tileRows, rows, cfg.cols, 0U, EVENT_ID0);
    }

    const DataCopyParams valStore{static_cast<uint16_t>(cfg.cols), static_cast<uint16_t>(atomsPerTile >> 3),
                                  0U, static_cast<uint16_t>((atomPitch - atomsPerTile) >> 3)};
    const DataCopyParams idx16Store{static_cast<uint16_t>(cfg.cols), static_cast<uint16_t>(atomsPerTile >> 4),
                                    0U, static_cast<uint16_t>((atomPitch - atomsPerTile) >> 4)};
    auto *__restrict__ transP = reinterpret_cast<__ubuf__ float *>(trans.GetPhyAddr());
    auto *__restrict__ pairsP = reinterpret_cast<__ubuf__ float *>(pairs.GetPhyAddr());
    const uint64_t atomMaskLo = (atom == 64U) ? ~0ULL : ((1ULL << atom) - 1ULL);
    const uint8_t atomRepStr  = static_cast<uint8_t>(atom >> 3);

    #pragma unroll 1
    for (uint32_t tileIdx = blkIdx; tileIdx < numTiles; tileIdx += blkNum) {
        const uint32_t nextTile = tileIdx + blkNum;
        const uint32_t nextBuf = curBuf ^ 1U;
        if (nextTile < numTiles) {
            IssueSubLoadF32(srcGm, inBuf[nextBuf], nextTile * cfg.tileRows, cfg.tileRows, rows, cfg.cols,
                            nextBuf, nextBuf ? EVENT_ID1 : EVENT_ID0);
        }

        WaitFlag<HardEvent::MTE2_V>(curBuf ? EVENT_ID1 : EVENT_ID0);
        TransposeF32DynAll(trans, inBuf[curBuf], cfg.tileRows, cfg.cols, cfg.cols);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(curBuf ? EVENT_ID3 : EVENT_ID2);

        set_vector_mask(~0ULL, ~0ULL);
        vadds(transP, transP, 0.0f, static_cast<uint8_t>(tileElems >> 6), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        set_vector_mask(0ULL, atomMaskLo);
        #pragma unroll 1
        for (uint32_t g = 0U; g < totalAtoms; g += 128U) {
            vcmin(pairsP + g * 2U, transP + g * atom,
                  static_cast<uint8_t>(MinU32(128U, totalAtoms - g)), 1, 1, atomRepStr, Order_t::VALUE_INDEX);
        }
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
        set_vector_mask(~0ULL, ~0ULL);
        FastReducePatF32(outVal[curBuf], pairs, 1U, totalAtoms * 2U);
        FastReducePatF32(outIdxF[curBuf], pairs, 2U, totalAtoms * 2U);
        PipeBarrier<PIPE_V>();

        const uint32_t row0 = tileIdx * cfg.tileRows;
        const uint8_t rep64 = static_cast<uint8_t>(totalAtoms >> 6);
        auto *__restrict__ idxIP = reinterpret_cast<__ubuf__ int32_t *>(outIdxF[curBuf].GetPhyAddr());
        auto *__restrict__ idxFP = reinterpret_cast<__ubuf__ float *>(outIdxF[curBuf].GetPhyAddr());
        vadd(idxIP, idxIP, lbP, rep64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(idxIP, idxIP, static_cast<int32_t>(row0), rep64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_s322f32(idxFP, idxIP, rep64, 1, 1, 8, 8);
        if (cfg.useIdx16) {
            PipeBarrier<PIPE_V>();
            vconv_f322s16r(reinterpret_cast<__ubuf__ int16_t *>(outIdx16[curBuf].GetPhyAddr()),
                           idxFP, rep64, 1, 1, 4, 8);
        }
        SyncEv<HardEvent::V_MTE3>(EVENT_ID5);

        const uint32_t atom0 = row0 >> cfg.shiftAtom;
        CopyU2G2D(sumValGm[atom0], outVal[curBuf], valStore);
        if (cfg.useIdx16) CopyU2G2D(sumIdx16Gm[atom0], outIdx16[curBuf], idx16Store);
        else              CopyU2G2D(sumIdxFGm[atom0],  outIdxF[curBuf],  valStore);
        SetFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
        curBuf = nextBuf;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
}

static __aicore__ __attribute__((noinline)) void BuildSparseTableF32(
    GM_ADDR out, uint32_t col, uint32_t rows, uint32_t atomGroups, uint32_t atomPitch,
    uint32_t stGroups, uint32_t stStride, uint32_t emptySlot,
    uint32_t ubStIdxOff, uint32_t ubFineValOff, uint32_t ubFineIdxOff, uint32_t ubSlot0,
    uint64_t cfgBits) {
    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t shiftAtom = CfgShiftAtom(cfgBits);
    const uint32_t shiftSt = CfgShiftSt(cfgBits);
    const uint32_t useIdx16 = CfgUseIdx16(cfgBits);

    auto sumValGm = GmOf<float>(out);
    const uint32_t sumValFloats = cols * atomPitch;
    auto sumIdx16Gm = GmOf<int16_t>(out)[static_cast<uint64_t>(sumValFloats) * 2U];
    auto sumIdxFGm  = sumValGm[sumValFloats];

    auto stVal   = UbAt<float>(0U);
    auto stIdx16 = UbAt<int16_t>(ubStIdxOff);
    auto stIdxF  = UbAt<float>(ubStIdxOff);
    auto fineVal = UbAt<float>(ubFineValOff);
    auto fineI16 = UbAt<int16_t>(ubFineIdxOff);
    auto fineIF  = UbAt<float>(ubFineIdxOff);

    const uint32_t ubShiftMask0 = ubSlot0 + kF32OffShiftM0;
    const uint32_t ubMask0      = ubSlot0 + kF32OffMask0;
    const uint32_t ubMaskAddr0  = ubSlot0 + kF32OffMaskAddr0;
    auto mask0 = UbAt<uint8_t>(ubMask0);

    const uint32_t rhsVBytes = AlignUp(stStride * 4U, 256U);
    auto rhsV   = UbAt<float>(ubSlot0);
    auto rhsI16 = UbAt<int16_t>(ubSlot0 + rhsVBytes);
    auto rhsIF  = UbAt<float>(ubSlot0 + rhsVBytes);

    const uint32_t subRatio = 1U << (shiftSt - shiftAtom);
    SyncEv<HardEvent::V_MTE2>(EVENT_ID4);
    SyncEv<HardEvent::S_MTE2>(EVENT_ID4);
    if (subRatio == 1U) {
        CopyG2U(stVal, sumValGm[col * atomPitch], atomPitch);
        if (useIdx16) CopyG2U(stIdx16, sumIdx16Gm[col * atomPitch], atomPitch);
        else          CopyG2U(stIdxF,  sumIdxFGm[col * atomPitch],  atomPitch);
        SyncEv<HardEvent::MTE2_V>(EVENT_ID4);
    } else {
        CopyG2U(fineVal, sumValGm[col * atomPitch], atomPitch);
        if (useIdx16) CopyG2U(fineI16, sumIdx16Gm[col * atomPitch], atomPitch);
        else          CopyG2U(fineIF,  sumIdxFGm[col * atomPitch],  atomPitch);
        SyncEv<HardEvent::MTE2_V>(EVENT_ID4);

        const uint32_t fullFine = stGroups * subRatio;
        if (atomGroups < fullFine) {
            SyncEv<HardEvent::MTE2_S>(EVENT_ID4);
            auto *__restrict__ fP = reinterpret_cast<__ubuf__ float *>(fineVal.GetPhyAddr());
            for (uint32_t a = atomGroups; a < fullFine; ++a) fP[a] = __builtin_inff();
            SyncEv<HardEvent::S_V>(EVENT_ID4);
        }
        set_vector_mask(~0ULL, ~0ULL);
        uint32_t curN = fullFine;
        auto curV = fineVal;
        auto curI16 = fineI16;
        auto curIF = fineIF;
        #pragma unroll 1
        for (uint32_t r = subRatio; r > 1U; r >>= 1U) {
            const uint32_t nextN = (r == 2U) ? stStride : AlignUp(curN >> 1, 128U);
            auto evV = stVal[stStride];
            auto odV = stVal[stStride + nextN];
            auto dstV = (r == 2U) ? stVal : stVal[stStride + 2U * nextN];
            FastReducePatF32(evV, curV, 1U, curN);
            FastReducePatF32(odV, curV, 2U, curN);
            if (useIdx16) {
                auto evI = stIdx16[stStride];
                auto odI = stIdx16[stStride + nextN];
                auto dstI = (r == 2U) ? stIdx16 : stIdx16[stStride + 2U * nextN];
                FastReducePatS16(evI, curI16, 1U, curN);
                FastReducePatS16(odI, curI16, 2U, curN);
                PipeBarrier<PIPE_V>();
                FastMinF32(dstV, evV, odV, nextN);
                FastCmpLtF32(mask0, odV, evV, nextN);
                FastSelectS16(dstI, ubMaskAddr0, odI, evI, nextN);
                PipeBarrier<PIPE_V>();
                curI16 = dstI;
            } else {
                auto evI = stIdxF[stStride];
                auto odI = stIdxF[stStride + nextN];
                auto dstI = (r == 2U) ? stIdxF : stIdxF[stStride + 2U * nextN];
                FastReducePatF32(evI, curIF, 1U, curN);
                FastReducePatF32(odI, curIF, 2U, curN);
                PipeBarrier<PIPE_V>();
                FastMinF32(dstV, evV, odV, nextN);
                FastCmpLtF32(mask0, odV, evV, nextN);
                FastSelectF32(dstI, ubMaskAddr0, odI, evI, nextN);
                PipeBarrier<PIPE_V>();
                curIF = dstI;
            }
            curV = dstV;
            curN >>= 1;
        }
    }

    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll 1
    for (uint32_t lvl = 0U, step = 1U; step * 2U <= stGroups; ++lvl, step <<= 1U) {
        const uint32_t cnt = useIdx16 ? AlignUp(stGroups - 2U * step + 1U, 128U)
                                      : AlignUp(stGroups - 2U * step + 1U, 64U);
        auto lhsV = stVal[lvl * stStride];
        auto rV = lhsV[step];
        if (step < 8U) {
            FastShiftF32Raw(rhsV, lhsV, UbAt<uint32_t>(ubShiftMask0 + lvl * 1024U), stGroups);
            rV = rhsV;
        }
        if (useIdx16) {
            auto lhsI = stIdx16[lvl * stStride];
            auto rI = lhsI[step];
            if (step < 16U) {
                FastShiftS16Raw(rhsI16, lhsI, UbAt<uint16_t>(ubShiftMask0 + lvl * 1024U), stGroups);
                rI = rhsI16;
                PipeBarrier<PIPE_V>();
            }
            FastMinF32(stVal[(lvl + 1U) * stStride], lhsV, rV, cnt);
            FastCmpLtF32(mask0, rV, lhsV, cnt);
            FastSelectS16(stIdx16[(lvl + 1U) * stStride], ubMaskAddr0, rI, lhsI, cnt);
        } else {
            auto lhsI = stIdxF[lvl * stStride];
            auto rI = lhsI[step];
            if (step < 8U) {
                FastShiftF32Raw(rhsIF, lhsI, UbAt<uint32_t>(ubShiftMask0 + lvl * 1024U), stGroups);
                rI = rhsIF;
                PipeBarrier<PIPE_V>();
            }
            FastMinF32(stVal[(lvl + 1U) * stStride], lhsV, rV, cnt);
            FastCmpLtF32(mask0, rV, lhsV, cnt);
            FastSelectF32(stIdxF[(lvl + 1U) * stStride], ubMaskAddr0, rI, lhsI, cnt);
        }
        PipeBarrier<PIPE_V>();
    }
    SyncEv<HardEvent::V_S>(EVENT_ID4);
    stVal.SetValue(emptySlot, 0.0f);
    if (useIdx16) stIdx16.SetValue(emptySlot, static_cast<int16_t>(static_cast<int32_t>(rows) - 32768));
    else          stIdxF.SetValue(emptySlot, static_cast<float>(static_cast<int32_t>(rows)));
    SyncEv<HardEvent::S_V>(EVENT_ID4);
}

template <bool kUseIdx16>
static __aicore__ __attribute__((noinline, aligned(64))) void IssueRmqF32Spec(
    uint32_t ch, uint32_t buf, GM_ADDR metaBase, uint32_t ubStIdxOff, uint32_t ubSlot0) {
    constexpr uint32_t kQBatch = 512U;
    constexpr uint32_t kQBytes = 2048U;
    constexpr uint32_t kMetaChunkBytes = 8192U;

    const event_t evMte2V = buf ? EVENT_ID1 : EVENT_ID0;
    const event_t evSMte2 = buf ? EVENT_ID3 : EVENT_ID2;
    const event_t evMte3V = buf ? EVENT_ID7 : EVENT_ID6;
    const event_t evVS    = buf ? EVENT_ID1 : EVENT_ID0;
    const event_t evVMte3 = buf ? EVENT_ID1 : EVENT_ID0;

    auto metaFGm = GmOf<float>(metaBase);
    const uint32_t mOff = ubSlot0 + buf * kF32BufStride;
    auto bF     = UbAt<float>(mOff);
    auto eF     = UbAt<float>(mOff + kQBytes);
    auto lOff   = UbAt<uint32_t>(mOff + 2U * kQBytes);
    auto rOff   = UbAt<uint32_t>(mOff + 3U * kQBytes);
    auto outV   = UbAt<float>(mOff + kMetaChunkBytes);
    auto outR   = UbAt<float>(mOff + kMetaChunkBytes + kQBytes);
    auto mask   = UbAt<uint8_t>(ubSlot0 + kF32OffMask0 + buf * 256U);
    auto hiMask = UbAt<uint8_t>(ubSlot0 + kF32OffHiMask);
    auto stVal  = UbAt<float>(0U);
    auto leftV  = UbAt<float>(ubSlot0 + kF32OffLeftV);
    auto rightV = UbAt<float>(ubSlot0 + kF32OffRightV);
    auto winOff = UbAt<float>(ubSlot0 + kF32OffWinOff);
    const uint32_t mAddrOff = ubSlot0 + kF32OffMaskAddr0 + buf * 256U;

    WaitFlag<HardEvent::S_MTE2>(evSMte2);
    CopyG2U(bF, metaFGm[ch * (4U * kQBatch)], 4U * kQBatch);
    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE3_V>(evMte3V);

    set_vector_mask(~0ULL, ~0ULL);
    FastGatherF32(leftV, stVal, lOff, kQBatch);
    FastGatherF32(rightV, stVal, rOff, kQBatch);
    PipeBarrier<PIPE_V>();

    FastMinF32(outV, leftV, rightV, kQBatch);
    FastCmpLtF32(mask, rightV, leftV, kQBatch);
    FastSelectF32(winOff, mAddrOff, rOff.ReinterpretCast<float>(), lOff.ReinterpretCast<float>(), kQBatch);
    PipeBarrier<PIPE_V>();

    auto outRPtr = reinterpret_cast<__ubuf__ float *>(outR.GetPhyAddr());
    if constexpr (kUseIdx16) {
        auto outR16  = UbAt<int16_t>(ubSlot0 + kF32OffOutR16);
        auto stIdx16 = UbAt<int16_t>(ubStIdxOff);
        auto winI32  = reinterpret_cast<__ubuf__ int32_t *>(winOff.GetPhyAddr());
        vshr(winI32, winI32, static_cast<int32_t>(1), 8, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();
        FastGatherS16(outR16, stIdx16, winOff.ReinterpretCast<uint32_t>(), kQBatch);
        PipeBarrier<PIPE_V>();
        vconv_s162f32(outRPtr, reinterpret_cast<__ubuf__ int16_t *>(outR16.GetPhyAddr()), 8, 1, 1, 8, 4);
    } else {
        auto stIdxF = UbAt<float>(ubStIdxOff);
        FastGatherF32(outR, stIdxF, winOff.ReinterpretCast<uint32_t>(), kQBatch);
    }
    PipeBarrier<PIPE_V>();
    FastCmpLtF32(mask, outR, bF, kQBatch);
    FastCmpGeF32(hiMask, outR, eF, kQBatch);
    PipeBarrier<PIPE_V>();
    if constexpr (kUseIdx16) {
        vadds(outRPtr, outRPtr, 32768.0f, 8, 1, 1, 8, 8);
    }
    vor(reinterpret_cast<__ubuf__ int16_t *>(mask.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int16_t *>(mask.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int16_t *>(hiMask.GetPhyAddr()), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_MTE3>(evVMte3);
    SetFlag<HardEvent::V_S>(evVS);
}

static __aicore__ __attribute__((noinline, aligned(64))) uint32_t FlushEdgesF32(
    uint32_t slots, uint32_t buf, uint32_t ubSlot0, uint32_t edgeStride) {
    if (!slots) return 0U;
    const uint32_t mOff = ubSlot0 + buf * kF32BufStride;
    auto outV       = UbAt<float>(mOff + 8192U);
    auto outR       = UbAt<float>(mOff + 10240U);
    auto edgeRaw    = UbAt<float>(ubSlot0 + kF32OffEdgeRaw);
    auto edgeLeaves = UbAt<float>(ubSlot0 + kF32OffEdgeLeaf);
    auto edgeStep   = UbAt<uint32_t>(ubSlot0 + kF32OffEdgeStep);
    auto edgePairs  = UbAt<float>(ubSlot0 + kF32OffEdgePairs);
    auto edgeReq    = UbAt<uint32_t>(ubSlot0 + kF32OffEdgeReq);

    const uint32_t totalElems = AlignUp(slots * edgeStride, 64U);
    const uint8_t rep64 = static_cast<uint8_t>(totalElems >> 6);
    SyncEv<HardEvent::MTE2_V>(EVENT_ID5);
    set_vector_mask(~0ULL, ~0ULL);
    FastGatherF32(edgeLeaves, edgeRaw, edgeStep, totalElems);
    PipeBarrier<PIPE_V>();
    auto leavesP = reinterpret_cast<__ubuf__ float *>(edgeLeaves.GetPhyAddr());
    vadds(leavesP, leavesP, 0.0f, rep64, 1, 1, 8, 8);
    float infF = __builtin_inff();
    const uint32_t rawRep = (slots * edgeStride * 8U) >> 6;
    auto *__restrict__ rawP = reinterpret_cast<__ubuf__ float *>(edgeRaw.GetPhyAddr());
    #pragma unroll 1
    for (uint32_t off = 0U; off < rawRep; off += 255U) {
        const uint8_t r = static_cast<uint8_t>(MinU32(255U, rawRep - off));
        vector_dup(rawP + (off << 6), infF, r, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);

    const uint64_t mLo = (edgeStride == 64U) ? ~0ULL : ((1ULL << edgeStride) - 1ULL);
    set_vector_mask(0ULL, mLo);
    vcmin(reinterpret_cast<__ubuf__ float *>(edgePairs.GetPhyAddr()), leavesP,
          static_cast<uint8_t>(slots), 1, 1, static_cast<uint8_t>(edgeStride >> 3), Order_t::VALUE_INDEX);
    set_vector_mask(~0ULL, ~0ULL);
    SyncEv<HardEvent::V_S>(EVENT_ID5);

    auto *__restrict__ outVPtr = reinterpret_cast<__ubuf__ float *>(outV.GetPhyAddr());
    auto *__restrict__ outRPtr = reinterpret_cast<__ubuf__ float *>(outR.GetPhyAddr());
    auto *__restrict__ pairsF  = reinterpret_cast<__ubuf__ float *>(edgePairs.GetPhyAddr());
    auto *__restrict__ pairsU  = reinterpret_cast<__ubuf__ uint32_t *>(edgePairs.GetPhyAddr());
    auto *__restrict__ reqU    = reinterpret_cast<__ubuf__ uint32_t *>(edgeReq.GetPhyAddr());
    for (uint32_t t = 0U; t < slots; ++t) {
        const uint32_t pos = reqU[t * 2U];
        const uint32_t row = reqU[t * 2U + 1U] + pairsU[t * 2U + 1U];
        const float v = pairsF[t * 2U];
        const float curV = outVPtr[pos];
        const uint32_t curR = static_cast<uint32_t>(static_cast<int32_t>(outRPtr[pos]));
        if (v < curV || (v == curV && row < curR)) {
            outVPtr[pos] = v;
            outRPtr[pos] = static_cast<float>(static_cast<int32_t>(row));
        }
    }
    SyncEv<HardEvent::S_V>(EVENT_ID5);
    return 0U;
}

static __aicore__ __attribute__((noinline)) void InitSolveF32(
    uint32_t ubSlot0, uint32_t edgeCount, uint32_t edgeRawBytes) {
    const uint32_t ubShiftMask0 = ubSlot0 + kF32OffShiftM0;
    const uint32_t ubEdgeStep   = ubSlot0 + kF32OffEdgeStep;
    FillSeq(ubEdgeStep, edgeCount);
    set_vector_mask(~0ULL, ~0ULL);
    vshl(reinterpret_cast<__ubuf__ int32_t *>(UbAt<int32_t>(ubEdgeStep).GetPhyAddr()),
         reinterpret_cast<__ubuf__ int32_t *>(UbAt<int32_t>(ubEdgeStep).GetPhyAddr()),
         5, static_cast<uint8_t>(edgeCount >> 6), 1, 1, 8, 8);
    float infF = __builtin_inff();
    const uint32_t rawRep = edgeRawBytes >> 8;
    auto *__restrict__ rawP = reinterpret_cast<__ubuf__ float *>(UbAt<float>(ubSlot0 + kF32OffEdgeRaw).GetPhyAddr());
    #pragma unroll 1
    for (uint32_t off = 0U; off < rawRep; off += 255U) {
        const uint8_t r = static_cast<uint8_t>(MinU32(255U, rawRep - off));
        vector_dup(rawP + (off << 6), infF, r, 1, 1, 8, 8);
    }
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(ubShiftMask0).GetPhyAddr()),
               0xFFFFFFFFU, 16, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    SyncEv<HardEvent::V_S>();
    auto *__restrict__ smP = reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(ubShiftMask0).GetPhyAddr());
    smP[0] = 0xFFFFFFFEU;
    smP[256] = 0xFFFFFFFCU;
    smP[512] = 0xFFFFFFF0U;
    smP[768] = 0xFFFFFF00U;
    SyncEv<HardEvent::S_V>();
    InitMaskAddr(ubSlot0 + kF32OffMaskAddr0, ubSlot0 + kF32OffMask0);
    InitMaskAddr(ubSlot0 + kF32OffMaskAddr0 + 256U, ubSlot0 + kF32OffMask0 + 256U);
}

// Stage 2 solver for FP32 wide columns (cols in {32, 64}) with 16-bit indices and sub-block refinement.
static __aicore__ __attribute__((noinline, aligned(64))) void SolveF32Wide(
    GM_ADDR src, GM_ADDR out, GM_ADDR argOut, uint32_t rows, uint32_t segments,
    uint32_t atomGroups, uint32_t atomPitch, uint32_t stGroups, uint32_t stStride,
    uint32_t emptySlot, uint32_t blkIdx, uint32_t blkNum, uint64_t cfgBits) {
    constexpr uint32_t kQBatch = 512U;
    constexpr uint32_t kQBytes = 2048U;
    constexpr uint32_t kMetaChunkBytes = 8192U;
    constexpr uint32_t kMaxEdgeSlots = 16U;

    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t shiftAtom = CfgShiftAtom(cfgBits);
    const uint32_t shiftSt = CfgShiftSt(cfgBits);
    const uint32_t edgeStride = CfgEdgeStride(cfgBits);
    const uint32_t edgeSlotStep = edgeStride * 8U;
    const uint32_t cols4 = (cols - 1U) * 4U;

    const uint32_t stTableElems = emptySlot + 16U;
    const uint32_t qPad = AlignUp(segments, kQBatch);
    const uint32_t qChunks = qPad >> 9;

    const uint32_t ubStValBytes = AlignUp(stTableElems * 4U, 512U);
    const uint32_t ubStIdxOff   = ubStValBytes;
    const uint32_t ubStIdxBytes = AlignUp(stTableElems * 2U, 512U);
    const uint32_t ubFineValOff = ubStIdxOff + ubStIdxBytes;
    const uint32_t fineValB     = AlignUp(AlignUp(stGroups * 2U, 64U) * 4U, 512U);
    const uint32_t fineIdxB     = AlignUp(AlignUp(stGroups * 2U, 64U) * 2U, 512U);
    const uint32_t ubFineIdxOff = ubFineValOff + fineValB;
    const uint32_t ubSlot0      = ubFineIdxOff + fineIdxB;

    const uint32_t sumValFloats = cols * atomPitch;
    const uint32_t metaByteOff  = (sumValFloats + (sumValFloats >> 1)) * 4U;
    GM_ADDR metaBase = out + metaByteOff;
    auto ansGm = GmOf<float>(argOut);

    InitSolveF32(ubSlot0, AlignUp(kMaxEdgeSlots * edgeStride, 64U), kMaxEdgeSlots * edgeStride * 32U);

    const uint32_t totalChunks = cols * qChunks;
    uint32_t flatBegin = blkIdx * totalChunks / blkNum;
    uint32_t flatEnd   = (blkIdx + 1U) * totalChunks / blkNum;
    // Balance column-straddling sparse-table rebuilds when cores:cols follows an 8:5 group ratio.
    if ((cols & 7U) == 0U && blkNum * 8U == cols * 5U && qChunks >= 5U && (qChunks % 5U) == 0U) {
        const uint32_t perCore = (qChunks / 5U) << 3U;
        const uint32_t grpSize = qChunks << 3U;
        const uint32_t grp = blkIdx / 5U;
        const uint32_t sub = blkIdx % 5U;
        const uint32_t nxt = sub + 1U;
        flatBegin = grp * grpSize + sub * perCore + (sub == 1U ? 1U : 0U) - (sub == 4U ? 1U : 0U);
        flatEnd   = grp * grpSize + nxt * perCore + (nxt == 1U ? 1U : 0U) - (nxt == 4U ? 1U : 0U);
    }
    const uint32_t firstCol = flatBegin / qChunks;
    const uint32_t stopCol  = (flatEnd + qChunks - 1U) / qChunks;

    SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID7);

    auto *__restrict__ stValPtr   = reinterpret_cast<__ubuf__ float *>(UbAt<float>(0U).GetPhyAddr());
    auto *__restrict__ stIdxPtr   = reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(ubStIdxOff).GetPhyAddr());
    auto *__restrict__ fineValPtr = reinterpret_cast<__ubuf__ float *>(UbAt<float>(ubFineValOff).GetPhyAddr());
    auto *__restrict__ fineIdxPtr = reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(ubFineIdxOff).GetPhyAddr());
    const uint64_t slot0Phy       = reinterpret_cast<uint64_t>(UbAt<uint8_t>(ubSlot0).GetPhyAddr());
    auto *__restrict__ edgeRawPtr = reinterpret_cast<__ubuf__ float *>(slot0Phy + kF32OffEdgeRaw);
    auto *__restrict__ reqU       = reinterpret_cast<__ubuf__ uint32_t *>(slot0Phy + kF32OffEdgeReq);

    uint32_t curBuf = 0U;
    #pragma unroll 1
    for (uint32_t col = firstCol; col < stopCol; ++col) {
        const uint32_t chStart = (col == firstCol) ? (flatBegin - col * qChunks) : 0U;
        const uint32_t chStop  = MinU32(qChunks, flatEnd - col * qChunks);
        if (chStart >= chStop) continue;

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID7);

        BuildSparseTableF32(out, col, rows, atomGroups, atomPitch, stGroups, stStride, emptySlot,
                            ubStIdxOff, ubFineValOff, ubFineIdxOff, ubSlot0, cfgBits);

        IssueRmqF32Spec<true>(chStart, curBuf, metaBase, ubStIdxOff, ubSlot0);
        auto *srcColPtr = reinterpret_cast<__gm__ float *>(src) + col;

        #pragma unroll 1
        for (uint32_t ch = chStart; ch < chStop; ++ch) {
            const uint32_t nextBuf = curBuf ^ 1U;
            if (ch + 1U < chStop) {
                IssueRmqF32Spec<true>(ch + 1U, nextBuf, metaBase, ubStIdxOff, ubSlot0);
            }

            const uint32_t first = ch * kQBatch;
            const uint32_t count = MinU32(kQBatch, segments - first);
            WaitFlag<HardEvent::V_S>(curBuf ? EVENT_ID1 : EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(curBuf ? EVENT_ID7 : EVENT_ID6);

            uint32_t edgeSlots = 0U;
            const uint32_t mOff = ubSlot0 + curBuf * kF32BufStride;
            const uint64_t mPhy = slot0Phy + curBuf * kF32BufStride;
            auto *__restrict__ maskPtr = reinterpret_cast<__ubuf__ uint64_t *>(slot0Phy + kF32OffMask0 + curBuf * 256U);
            auto *__restrict__ bPtr    = reinterpret_cast<__ubuf__ float *>(mPhy);
            auto *__restrict__ ePtr    = reinterpret_cast<__ubuf__ float *>(mPhy + 2048U);
            auto *__restrict__ outVPtr = reinterpret_cast<__ubuf__ float *>(mPhy + 8192U);
            auto *__restrict__ outRPtr = reinterpret_cast<__ubuf__ float *>(mPhy + 10240U);
            const uint32_t nWords = (count + 63U) >> 6;
            #pragma unroll 1
            for (uint32_t w = 0U; w < nWords; ++w) {
                uint64_t bits = maskPtr[w];
                if (w == nWords - 1U && (count & 63U)) {
                    bits &= (1ULL << (count & 63U)) - 1ULL;
                }
                while (bits) {
                    const uint32_t pos = (w << 6) + static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ULL;
                    const uint32_t b = static_cast<uint32_t>(static_cast<int32_t>(bPtr[pos]) + 32768);
                    const uint32_t e = static_cast<uint32_t>(static_cast<int32_t>(ePtr[pos]) + 32768);
                    const uint32_t left = b >> shiftSt;
                    const uint32_t right = (e - 1U) >> shiftSt;
                    float best = __builtin_inff();
                    uint32_t winner = rows;
                    if (left + 1U < right) {
                        const uint32_t lvl = Log2U32(right - left - 1U);
                        const uint32_t x = lvl * stStride + left + 1U;
                        const uint32_t y = lvl * stStride + right - (1U << lvl);
                        const float vx = stValPtr[x];
                        const float vy = stValPtr[y];
                        const uint32_t p = (vy < vx) ? y : x;
                        best = (vy < vx) ? vy : vx;
                        winner = static_cast<uint32_t>(static_cast<int32_t>(stIdxPtr[p]) + 32768);
                    }
                    uint32_t pending = 0U;
                    #pragma unroll 1
                    for (uint32_t side = 0U; side < (left == right ? 1U : 2U); ++side) {
                        const uint32_t grp = side ? right : left;
                        const float gv = stValPtr[grp];
                        if (gv > best || (gv == best && (grp << shiftSt) >= winner)) continue;
                        const uint32_t gr = static_cast<uint32_t>(static_cast<int32_t>(stIdxPtr[grp]) + 32768);
                        if (gr >= b && gr < e) {
                            if (gv < best || gr < winner) { best = gv; winner = gr; }
                            continue;
                        }
                        const uint32_t sStart = side ? (grp << shiftSt) : b;
                        const uint32_t sStop  = (side || left == right) ? e : ((grp + 1U) << shiftSt);
                        const uint32_t aFirst = sStart >> shiftAtom;
                        const uint32_t aLast  = (sStop - 1U) >> shiftAtom;
                        #pragma unroll 1
                        for (uint32_t a = aFirst; a <= aLast; ++a) {
                            const float av = fineValPtr[a];
                            if (av > best || (av == best && (a << shiftAtom) >= winner)) continue;
                            const uint32_t ar = static_cast<uint32_t>(static_cast<int32_t>(fineIdxPtr[a]) + 32768);
                            if (ar < b || ar >= e) {
                                pending |= (a == (b >> shiftAtom)) ? 1U : 2U;
                            } else if (av < best || ar < winner) {
                                best = av; winner = ar;
                            }
                        }
                    }
                    outVPtr[pos] = best;
                    outRPtr[pos] = static_cast<float>(static_cast<int32_t>(winner));
                    if (pending) {
                        #pragma unroll 1
                        for (uint32_t s = 0U; s < 2U; ++s) {
                            if (!(pending & (1U << s))) continue;
                            const uint32_t eb = s ? (((e - 1U) >> shiftAtom) << shiftAtom) : b;
                            const uint32_t ee = s ? e : MinU32(e, ((b >> shiftAtom) + 1U) << shiftAtom);
                            if (edgeSlots == kMaxEdgeSlots) {
                                edgeSlots = FlushEdgesF32(edgeSlots, curBuf, ubSlot0, edgeStride);
                            }
                            if (!edgeSlots) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                            copy_gm_to_ubuf_align_b32((__ubuf__ void *)(edgeRawPtr + edgeSlots * edgeSlotStep),
                                                      (__gm__ void *)(srcColPtr + static_cast<uint64_t>(eb) * cols),
                                                      0, static_cast<uint16_t>(ee - eb), 4U, 0, 0, cols4, 0);
                            reqU[edgeSlots * 2U]      = pos;
                            reqU[edgeSlots * 2U + 1U] = eb;
                            ++edgeSlots;
                        }
                    }
                }
            }
            if (edgeSlots) edgeSlots = FlushEdgesF32(edgeSlots, curBuf, ubSlot0, edgeStride);

            SetFlag<HardEvent::S_MTE2>(curBuf ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(curBuf ? EVENT_ID1 : EVENT_ID0);
            SyncEv<HardEvent::S_MTE3>(curBuf ? EVENT_ID3 : EVENT_ID2);

            auto outV = UbAt<float>(mOff + kMetaChunkBytes);
            auto outR = UbAt<float>(mOff + kMetaChunkBytes + kQBytes);

            if (cols == 64U && count == kQBatch) {
                const uint64_t posG = static_cast<uint64_t>(2U * first) * 64U + col * 256U;
                const DataCopyParams send{2U, 32U, 0U, 4064U};
                CopyU2G2D(ansGm[posG], outV, send);
                CopyU2G2D(ansGm[posG + 64U * 256U], outR, send);
            } else {
                #pragma unroll 1
                for (uint32_t sub = 0U; sub < count; sub += 256U) {
                    const uint32_t row0  = first + sub;
                    const uint32_t valid = MinU32(256U, count - sub);
                    const uint64_t posG  = static_cast<uint64_t>(2U * row0) * cols + static_cast<uint64_t>(col) * valid;
                    CopyU2G(ansGm[posG], outV[sub], valid);
                    CopyU2G(ansGm[posG + static_cast<uint64_t>(cols) * valid], outR[sub], valid);
                }
            }

            SetFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
            SetFlag<HardEvent::MTE3_S>(curBuf ? EVENT_ID7 : EVENT_ID6);
            curBuf = nextBuf;
        }
    }
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
}

template <uint32_t kCols, uint32_t kShiftAtom, uint32_t kShiftSt, uint32_t kAnsBlkSegs,
          uint32_t kMaxEdgeSlots, uint32_t kEdgeStride, bool kUseIdx16>
static __aicore__ __attribute__((noinline, aligned(64))) void SolveF32Spec(
    GM_ADDR src, GM_ADDR out, GM_ADDR argOut, uint32_t rows, uint32_t segments,
    uint32_t atomGroups, uint32_t atomPitch, uint32_t stGroups, uint32_t stStride,
    uint32_t emptySlot, uint32_t blkIdx, uint32_t blkNum, uint64_t cfgBits) {
    constexpr uint32_t kQBatch = 512U;
    constexpr uint32_t kQBytes = 2048U;
    constexpr uint32_t kMetaChunkBytes = 8192U;
    constexpr uint32_t kSubRatio = 1U << (kShiftSt - kShiftAtom);
    constexpr bool kHasSub = (kSubRatio > 1U);
    constexpr int32_t kIdxBias = kUseIdx16 ? 32768 : 0;
    constexpr uint32_t kEdgeShift = kHasSub ? kShiftAtom : kShiftSt;
    constexpr uint32_t kEdgeSlotStep = kEdgeStride * 8U;
    constexpr uint32_t kCols4 = (kCols - 1U) * 4U;
    constexpr uint32_t kEdgeCount = AlignUp(kMaxEdgeSlots * kEdgeStride, 64U);
    constexpr uint32_t kEdgeRawBytes = kMaxEdgeSlots * kEdgeStride * 32U;

    const uint32_t stTableElems = emptySlot + 16U;
    const uint32_t qPad = AlignUp(segments, kQBatch);
    const uint32_t qChunks = qPad >> 9;

    const uint32_t ubStValBytes = AlignUp(stTableElems * 4U, 512U);
    const uint32_t ubStIdxOff   = ubStValBytes;
    const uint32_t ubStIdxBytes = AlignUp(stTableElems * (kUseIdx16 ? 2U : 4U), 512U);
    const uint32_t ubFineValOff = ubStIdxOff + ubStIdxBytes;
    const uint32_t fineValB     = kHasSub ? AlignUp(AlignUp(stGroups * kSubRatio, 64U) * 4U, 512U) : 0U;
    const uint32_t fineIdxB     = kHasSub ? AlignUp(AlignUp(stGroups * kSubRatio, 64U) * (kUseIdx16 ? 2U : 4U), 512U) : 0U;
    const uint32_t ubFineIdxOff = ubFineValOff + fineValB;
    const uint32_t ubSlot0      = ubFineIdxOff + fineIdxB;

    const uint32_t sumValFloats = kCols * atomPitch;
    const uint32_t metaByteOff  = (kUseIdx16 ? (sumValFloats + ((kCols * atomPitch) >> 1)) : (2U * sumValFloats)) * 4U;
    GM_ADDR metaBase = out + metaByteOff;
    auto ansGm = GmOf<float>(argOut);

    InitSolveF32(ubSlot0, kEdgeCount, kEdgeRawBytes);

    uint32_t flatBegin = blkIdx * kCols * qChunks / blkNum;
    uint32_t flatEnd   = (blkIdx + 1U) * kCols * qChunks / blkNum;
    const uint32_t firstCol = flatBegin / qChunks;
    const uint32_t stopCol  = (flatEnd + qChunks - 1U) / qChunks;

    SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID7);

    using IdxT = typename Std::conditional<kUseIdx16, int16_t, float>::type;
    auto *__restrict__ stValPtr   = reinterpret_cast<__ubuf__ float *>(UbAt<float>(0U).GetPhyAddr());
    auto *__restrict__ stIdxPtr   = reinterpret_cast<__ubuf__ IdxT *>(UbAt<IdxT>(ubStIdxOff).GetPhyAddr());
    auto *__restrict__ fineValPtr = reinterpret_cast<__ubuf__ float *>(UbAt<float>(ubFineValOff).GetPhyAddr());
    auto *__restrict__ fineIdxPtr = reinterpret_cast<__ubuf__ IdxT *>(UbAt<IdxT>(ubFineIdxOff).GetPhyAddr());
    const uint64_t slot0Phy       = reinterpret_cast<uint64_t>(UbAt<uint8_t>(ubSlot0).GetPhyAddr());
    auto *__restrict__ edgeRawPtr = reinterpret_cast<__ubuf__ float *>(slot0Phy + kF32OffEdgeRaw);
    auto *__restrict__ reqU       = reinterpret_cast<__ubuf__ uint32_t *>(slot0Phy + kF32OffEdgeReq);

    uint32_t curBuf = 0U;
    #pragma unroll 1
    for (uint32_t col = firstCol; col < stopCol; ++col) {
        const uint32_t chStart = (col == firstCol) ? (flatBegin - col * qChunks) : 0U;
        const uint32_t chStop  = MinU32(qChunks, flatEnd - col * qChunks);
        if (chStart >= chStop) continue;

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID7);

        BuildSparseTableF32(out, col, rows, atomGroups, atomPitch, stGroups, stStride, emptySlot,
                            ubStIdxOff, ubFineValOff, ubFineIdxOff, ubSlot0, cfgBits);

        IssueRmqF32Spec<kUseIdx16>(chStart, curBuf, metaBase, ubStIdxOff, ubSlot0);
        auto *srcColPtr = reinterpret_cast<__gm__ float *>(src) + col;

        #pragma unroll 1
        for (uint32_t ch = chStart; ch < chStop; ++ch) {
            const uint32_t nextBuf = curBuf ^ 1U;
            if (ch + 1U < chStop) {
                IssueRmqF32Spec<kUseIdx16>(ch + 1U, nextBuf, metaBase, ubStIdxOff, ubSlot0);
            }

            const uint32_t first = ch * kQBatch;
            const uint32_t count = MinU32(kQBatch, segments - first);
            WaitFlag<HardEvent::V_S>(curBuf ? EVENT_ID1 : EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(curBuf ? EVENT_ID7 : EVENT_ID6);

            uint32_t edgeSlots = 0U;
            const uint32_t mOff = ubSlot0 + curBuf * kF32BufStride;
            const uint64_t mPhy = slot0Phy + curBuf * kF32BufStride;
            auto *__restrict__ maskPtr = reinterpret_cast<__ubuf__ uint64_t *>(slot0Phy + kF32OffMask0 + curBuf * 256U);
            auto *__restrict__ bPtr    = reinterpret_cast<__ubuf__ float *>(mPhy);
            auto *__restrict__ ePtr    = reinterpret_cast<__ubuf__ float *>(mPhy + 2048U);
            auto *__restrict__ outVPtr = reinterpret_cast<__ubuf__ float *>(mPhy + 8192U);
            auto *__restrict__ outRPtr = reinterpret_cast<__ubuf__ float *>(mPhy + 10240U);
            const uint32_t nWords = (count + 63U) >> 6;
            #pragma unroll 1
            for (uint32_t w = 0U; w < nWords; ++w) {
                uint64_t bits = maskPtr[w];
                if (w == nWords - 1U && (count & 63U)) {
                    bits &= (1ULL << (count & 63U)) - 1ULL;
                }
                while (bits) {
                    const uint32_t pos = (w << 6) + static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ULL;
                    const uint32_t b = static_cast<uint32_t>(static_cast<int32_t>(bPtr[pos]) + kIdxBias);
                    const uint32_t e = static_cast<uint32_t>(static_cast<int32_t>(ePtr[pos]) + kIdxBias);
                    const uint32_t left = b >> kShiftSt;
                    const uint32_t right = (e - 1U) >> kShiftSt;
                    float best = __builtin_inff();
                    uint32_t winner = rows;
                    if (left + 1U < right) {
                        const uint32_t lvl = Log2U32(right - left - 1U);
                        const uint32_t x = lvl * stStride + left + 1U;
                        const uint32_t y = lvl * stStride + right - (1U << lvl);
                        const float vx = stValPtr[x];
                        const float vy = stValPtr[y];
                        const uint32_t p = (vy < vx) ? y : x;
                        best = (vy < vx) ? vy : vx;
                        winner = static_cast<uint32_t>(static_cast<int32_t>(stIdxPtr[p]) + kIdxBias);
                    }
                    uint32_t pending = 0U;
                    #pragma unroll 1
                    for (uint32_t side = 0U; side < (left == right ? 1U : 2U); ++side) {
                        const uint32_t grp = side ? right : left;
                        const float gv = stValPtr[grp];
                        if (gv > best || (gv == best && (grp << kShiftSt) >= winner)) continue;
                        const uint32_t gr = static_cast<uint32_t>(static_cast<int32_t>(stIdxPtr[grp]) + kIdxBias);
                        if (gr >= b && gr < e) {
                            if (gv < best || gr < winner) { best = gv; winner = gr; }
                            continue;
                        }
                        if constexpr (kHasSub) {
                            const uint32_t sStart = side ? (grp << kShiftSt) : b;
                            const uint32_t sStop  = (side || left == right) ? e : ((grp + 1U) << kShiftSt);
                            const uint32_t aFirst = sStart >> kShiftAtom;
                            const uint32_t aLast  = (sStop - 1U) >> kShiftAtom;
                            #pragma unroll 1
                            for (uint32_t a = aFirst; a <= aLast; ++a) {
                                const float av = fineValPtr[a];
                                if (av > best || (av == best && (a << kShiftAtom) >= winner)) continue;
                                const uint32_t ar = static_cast<uint32_t>(static_cast<int32_t>(fineIdxPtr[a]) + kIdxBias);
                                if (ar < b || ar >= e) {
                                    pending |= (a == (b >> kShiftAtom)) ? 1U : 2U;
                                } else if (av < best || ar < winner) {
                                    best = av; winner = ar;
                                }
                            }
                        } else {
                            pending |= (1U << side);
                        }
                    }
                    outVPtr[pos] = best;
                    outRPtr[pos] = static_cast<float>(static_cast<int32_t>(winner));
                    if (pending) {
                        #pragma unroll 1
                        for (uint32_t s = 0U; s < 2U; ++s) {
                            if (!(pending & (1U << s))) continue;
                            const uint32_t eb = s ? (((e - 1U) >> kEdgeShift) << kEdgeShift) : b;
                            const uint32_t ee = s ? e : MinU32(e, ((b >> kEdgeShift) + 1U) << kEdgeShift);
                            if (edgeSlots == kMaxEdgeSlots) {
                                edgeSlots = FlushEdgesF32(edgeSlots, curBuf, ubSlot0, kEdgeStride);
                            }
                            if (!edgeSlots) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                            auto *dstP = edgeRawPtr + edgeSlots * kEdgeSlotStep;
                            auto *srcP = srcColPtr + static_cast<uint64_t>(eb) * kCols;
                            if constexpr (kCols == 8U) {
                                copy_gm_to_ubuf_align_b32((__ubuf__ void *)dstP, (__gm__ void *)srcP,
                                                          0, 1, (8U * (ee - eb - 1U) + 1U) * 4U, 0, 0, 0, 0);
                            } else {
                                copy_gm_to_ubuf_align_b32((__ubuf__ void *)dstP, (__gm__ void *)srcP,
                                                          0, static_cast<uint16_t>(ee - eb), 4U, 0, 0, kCols4, 0);
                            }
                            reqU[edgeSlots * 2U]      = pos;
                            reqU[edgeSlots * 2U + 1U] = eb;
                            ++edgeSlots;
                        }
                    }
                }
            }
            if (edgeSlots) edgeSlots = FlushEdgesF32(edgeSlots, curBuf, ubSlot0, kEdgeStride);

            SetFlag<HardEvent::S_MTE2>(curBuf ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(curBuf ? EVENT_ID1 : EVENT_ID0);
            SyncEv<HardEvent::S_MTE3>(curBuf ? EVENT_ID3 : EVENT_ID2);

            auto outV = UbAt<float>(mOff + kMetaChunkBytes);
            auto outR = UbAt<float>(mOff + kMetaChunkBytes + kQBytes);

            if constexpr (kCols == 64U) {
                if (count == 512U) {
                    const uint64_t posG = static_cast<uint64_t>(2U * first) * 64U + col * 256U;
                    const DataCopyParams send{2U, 32U, 0U, 4064U};
                    CopyU2G2D(ansGm[posG], outV, send);
                    CopyU2G2D(ansGm[posG + 64U * 256U], outR, send);
                } else {
                    #pragma unroll 1
                    for (uint32_t sub = 0U; sub < count; sub += kAnsBlkSegs) {
                        const uint32_t row0  = first + sub;
                        const uint32_t valid = MinU32(kAnsBlkSegs, count - sub);
                        const uint64_t posG  = static_cast<uint64_t>(2U * row0) * 64U + static_cast<uint64_t>(col) * valid;
                        CopyU2G(ansGm[posG], outV[sub], valid);
                        CopyU2G(ansGm[posG + static_cast<uint64_t>(64U) * valid], outR[sub], valid);
                    }
                }
            } else {
                #pragma unroll 1
                for (uint32_t sub = 0U; sub < count; sub += kAnsBlkSegs) {
                    const uint32_t row0  = first + sub;
                    const uint32_t valid = MinU32(kAnsBlkSegs, count - sub);
                    const uint64_t posG  = static_cast<uint64_t>(2U * row0) * kCols + static_cast<uint64_t>(col) * valid;
                    CopyU2G(ansGm[posG], outV[sub], valid);
                    CopyU2G(ansGm[posG + static_cast<uint64_t>(kCols) * valid], outR[sub], valid);
                }
            }

            SetFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
            SetFlag<HardEvent::MTE3_S>(curBuf ? EVENT_ID7 : EVENT_ID6);
            curBuf = nextBuf;
        }
    }
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
}

static __aicore__ __attribute__((noinline)) void StoreF32(
    GM_ADDR out, GM_ADDR argOut, uint32_t segments, uint32_t blkIdx, uint32_t blkNum,
    uint64_t cfgBits) {
    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t ansBlkSegs = CfgAnsBlk(cfgBits);
    auto outGm = GmOf<float>(out);
    auto argGm = GmOf<int64_t>(argOut);
    auto ansGm = GmOf<float>(argOut);

    const uint32_t nBlks = (segments + ansBlkSegs - 1U) / ansBlkSegs;
    const uint32_t inHalfB = AlignUp(cols * ansBlkSegs * 4U, 512U);
    auto inV = UbAt<float>(0U);
    auto inR = UbAt<float>(inHalfB);
    uint32_t off = 2U * inHalfB;

    const uint32_t subTile  = (cols >= 32U) ? 32U : 64U;
    const uint32_t outElems = subTile * cols;
    const uint32_t outF32B  = AlignUp(outElems * 4U, 512U);
    const uint32_t outI64B  = AlignUp(outElems * 8U, 512U);
    LocalTensor<float> trV[2]    = {UbAt<float>(off), UbAt<float>(off + outF32B)}; off += 2U * outF32B;
    auto trR                     = UbAt<float>(off); off += outF32B;
    LocalTensor<int64_t> wide[2] = {UbAt<int64_t>(off), UbAt<int64_t>(off + outI64B)}; off += 2U * outI64B;
    auto tOff                    = UbAt<int32_t>(off);

    uint32_t cachedStride = 0U;
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    uint32_t curBuf = 0U;
    if (cols >= 16U) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
    }

    #pragma unroll 1
    for (uint32_t bIdx = blkIdx; bIdx < nBlks; bIdx += blkNum) {
        const uint32_t row0  = bIdx * ansBlkSegs;
        const uint32_t valid = MinU32(ansBlkSegs, segments - row0);

        CopyG2U(inV, ansGm[static_cast<uint64_t>(2U * row0) * cols], valid * cols);
        CopyG2U(inR, ansGm[static_cast<uint64_t>(2U * row0 + valid) * cols], valid * cols);
        SyncEv<HardEvent::MTE2_V>(EVENT_ID0);

        if (cols == 8U && cachedStride != valid) {
            if (cachedStride != 0U) SyncEv<HardEvent::V_S>(EVENT_ID2);
            auto *__restrict__ tP = reinterpret_cast<__ubuf__ int32_t *>(tOff.GetPhyAddr());
            for (uint32_t c = 0U; c < 8U; ++c) tP[c] = static_cast<int32_t>(c * valid * 4U);
            SyncEv<HardEvent::S_V>(EVENT_ID2);
            const uint32_t maxR = MinU32(subTile, valid);
            #pragma unroll 1
            for (uint32_t step = 1U; step < maxR; step <<= 1U) {
                const uint32_t n = MinU32(step, maxR - step) * 8U;
                if (n < 64U) {
                    set_vector_mask(0ULL, (1ULL << n) - 1ULL);
                    vadds(tP + step * 8U, tP, static_cast<int32_t>(step * 4U), 1, 1, 1, 8, 8);
                } else {
                    set_vector_mask(~0ULL, ~0ULL);
                    vadds(tP + step * 8U, tP, static_cast<int32_t>(step * 4U), static_cast<uint8_t>(n >> 6), 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
            }
            cachedStride = valid;
        }

        #pragma unroll 1
        for (uint32_t sub = 0U; sub < valid; sub += subTile) {
            const uint32_t curRows  = MinU32(subTile, valid - sub);
            const uint32_t curElems = curRows * cols;

            WaitFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
            if (cols >= 16U) {
                TransposeF32DynAll(trV[curBuf], inV[sub], cols, curRows, valid);
                TransposeF32DynAll(trR, inR[sub], cols, curRows, valid);
                PipeBarrier<PIPE_V>();
                vconv_f322s64r(reinterpret_cast<__ubuf__ int64_t *>(wide[curBuf].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float *>(trR.GetPhyAddr()),
                               static_cast<uint8_t>(curElems >> 5), 1, 1, 8, 4);
            } else {
                set_vector_mask(~0ULL, ~0ULL);
                FastGatherF32(trV[curBuf], inV[sub], tOff.ReinterpretCast<uint32_t>(), curElems);
                FastGatherF32(trR, inR[sub], tOff.ReinterpretCast<uint32_t>(), curElems);
                PipeBarrier<PIPE_V>();
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vconv_f322s64r(reinterpret_cast<__ubuf__ int64_t *>(wide[curBuf].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ float *>(trR.GetPhyAddr()),
                               static_cast<uint8_t>(curElems >> 5), 1, 1, 8, 4);
            }

            SyncEv<HardEvent::V_MTE3>(curBuf ? EVENT_ID5 : EVENT_ID4);
            CopyU2G(outGm[static_cast<uint64_t>(row0 + sub) * cols], trV[curBuf], curElems);
            CopyU2G(argGm[static_cast<uint64_t>(row0 + sub) * cols], wide[curBuf], curElems);
            SetFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
            curBuf ^= 1U;
        }
        SyncEv<HardEvent::V_MTE2>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
}

__aicore__ inline void DispatchTopBlock(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                                        const SegmentMinCsrTilingData &t) {
    F32RmqCfg cfg;
    uint64_t cfgBits;
    if (t.cols == 64U) {
        cfg = {64U, 4U, 5U, 256U, 256U, 16U, 16U, 1U};
        cfgBits = PackRmqCfg(64U, 4U, 5U, 256U, 256U, 16U, 16U, 1U, 0U);
    } else if (t.cols == 32U) {
        cfg = {32U, 2U, 2U, 256U, 256U, 16U, 8U, 1U};
        cfgBits = PackRmqCfg(32U, 2U, 2U, 256U, 256U, 16U, 8U, 1U, 0U);
    } else if (t.cols == 16U) {
        cfg = {16U, 5U, 5U, 512U, 128U, 8U, 32U, 1U};
        cfgBits = PackRmqCfg(16U, 5U, 5U, 512U, 128U, 8U, 32U, 1U, 0U);
    } else {
        cfg = {8U, 6U, 8U, 1024U, 512U, 4U, 64U, 0U};
        cfgBits = PackRmqCfg(8U, 6U, 8U, 1024U, 512U, 4U, 64U, 0U, 0U);
    }
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blkNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t atom = 1U << cfg.shiftAtom;
    const uint32_t stBlk = 1U << cfg.shiftSt;
    const uint32_t atomsPerTile = cfg.tileRows >> cfg.shiftAtom;
    const uint32_t atomGroups = (t.srcRows + atom - 1U) >> cfg.shiftAtom;
    const uint32_t atomPitch  = AlignUp(atomGroups, MaxU32(16U, atomsPerTile));
    const uint32_t stGroups   = (t.srcRows + stBlk - 1U) >> cfg.shiftSt;
    const uint32_t stStride   = cfg.useIdx16 ? AlignUp(stGroups, 128U) : AlignUp(stGroups, 64U);
    const uint32_t stLevels   = Log2U32(stGroups) + 1U;
    const uint32_t emptySlot  = stLevels * stStride;
    const uint32_t sumValFloats = cfg.cols * atomPitch;
    const uint32_t metaByteOff  = (cfg.useIdx16 ? (sumValFloats + ((cfg.cols * atomPitch) >> 1)) : (2U * sumValFloats)) * 4U;
    const uint32_t srcTiles = (t.srcRows + cfg.tileRows - 1U) / cfg.tileRows;

    if (cfg.cols >= 32U) {
        PrepareSrcF32RowTree(src, out, t.srcRows, atomPitch, blkIdx, blkNum, cfg.cols, cfg.shiftAtom);
    } else {
        PrepareSrcF32Transpose(src, out, t.srcRows, atomPitch, blkIdx, blkNum, cfg);
    }
    PipeBarrier<PIPE_ALL>();
    RunPrepareQueries(indptr, out + metaByteOff, t.srcRows, t.segments, cfg.shiftSt, stStride, emptySlot,
                      blkIdx, blkNum, srcTiles, cfg.useIdx16 != 0U);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    if (cfg.cols == 64U) {
        SolveF32Wide(src, out, argOut, t.srcRows, t.segments,
            atomGroups, atomPitch, stGroups, stStride, emptySlot, blkIdx, blkNum, cfgBits);
    } else if (cfg.cols == 32U) {
        SolveF32Spec<32U, 2U, 2U, 256U, 16U, 8U, true>(src, out, argOut, t.srcRows, t.segments,
            atomGroups, atomPitch, stGroups, stStride, emptySlot, blkIdx, blkNum, cfgBits);
    } else if (cfg.cols == 16U) {
        SolveF32Spec<16U, 5U, 5U, 128U, 8U, 32U, true>(src, out, argOut, t.srcRows, t.segments,
            atomGroups, atomPitch, stGroups, stStride, emptySlot, blkIdx, blkNum, cfgBits);
    } else {
        SolveF32Spec<8U, 6U, 8U, 512U, 4U, 64U, false>(src, out, argOut, t.srcRows, t.segments,
            atomGroups, atomPitch, stGroups, stStride, emptySlot, blkIdx, blkNum, cfgBits);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    StoreF32(out, argOut, t.segments, blkIdx, blkNum, cfgBits);
    set_vector_mask(~0ULL, ~0ULL);
}

// ============================================================================
// Native FP16 sparse-table RMQ plan (ws = 0, shared across cols in {8, 16, 32, 64})
//   - sumVal stored as half (2B), sumIdx as int16 (cols >= 16) or float (cols == 8)
//   - Compact query metadata: 8B/12B/16B per query packed in-place inside `out`
//   - Stage 2 -> Stage 3 stores half outV + float outR in disjoint arg_out blocks
// ============================================================================
__aicore__ inline int32_t HalfKey(uint16_t bits) {
    const int32_t s = static_cast<int32_t>(static_cast<int16_t>(bits));
    const int32_t m = s >> 31;
    return s ^ (m & 0x7FFF);
}

__aicore__ inline void FastMinF16(LocalTensor<half> dst, LocalTensor<half> s0, LocalTensor<half> s1, uint32_t cnt128) {
    vmin(reinterpret_cast<__ubuf__ half *>(dst.GetPhyAddr()),
         reinterpret_cast<__ubuf__ half *>(s0.GetPhyAddr()),
         reinterpret_cast<__ubuf__ half *>(s1.GetPhyAddr()),
         static_cast<uint8_t>(cnt128 >> 7), 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void FastCmpLtF16(LocalTensor<uint8_t> dst, LocalTensor<half> s0, LocalTensor<half> s1, uint32_t cnt128) {
    vcmpv_lt(reinterpret_cast<__ubuf__ uint8_t *>(dst.GetPhyAddr()),
             reinterpret_cast<__ubuf__ half *>(s0.GetPhyAddr()),
             reinterpret_cast<__ubuf__ half *>(s1.GetPhyAddr()),
             static_cast<uint8_t>(cnt128 >> 7), 1, 1, 1, 8, 8, 8);
}

static __aicore__ __attribute__((noinline)) void TransposeH16Dyn(
    LocalTensor<half> dst, LocalTensor<half> src,
    uint32_t height, uint32_t width, uint32_t inputPitch) {
    const uint64_t srcBase = reinterpret_cast<uint64_t>(src.GetPhyAddr());
    const uint64_t dstBase = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
    const uint32_t rep = height >> 4;
    const TransDataTo5HDParams params(false, false, static_cast<uint8_t>(rep),
                                      rep == 1U ? 0U : 1U,
                                      rep == 1U ? 0U : static_cast<uint16_t>(inputPitch));
    #pragma unroll 1
    for (uint32_t col = 0U; col < width; col += 16U) {
        uint64_t inAddr[16], outAddr[16];
        #pragma unroll
        for (uint32_t line = 0U; line < 16U; ++line) {
            inAddr[line]  = srcBase + 2U * (line * inputPitch + col);
            outAddr[line] = dstBase + 2U * ((col + line) * height);
        }
        TransDataTo5HD<half>(outAddr, inAddr, params);
    }
}

static __aicore__ __attribute__((noinline)) void IssueSubLoadH16(
    GlobalTensor<half> srcGm, LocalTensor<half> dst,
    uint32_t row0, uint32_t subRows, uint32_t rows, uint32_t cols,
    uint32_t bufId, event_t evId) {
    WaitFlag<HardEvent::V_MTE2>(bufId ? EVENT_ID3 : EVENT_ID2);
    const uint32_t valid = (row0 < rows) ? MinU32(subRows, rows - row0) : 0U;
    const uint32_t validElems = valid * cols;
    if (valid < subRows) {
        const uint32_t padStart = AlignUp(validElems, 16U);
        const uint32_t padElems = subRows * cols - padStart;
        if (padElems > 0U) {
            auto *__restrict__ p = reinterpret_cast<__ubuf__ uint16_t *>(dst[padStart].GetPhyAddr());
            set_vector_mask(~0ULL, ~0ULL);
            const uint32_t fullRep = padElems >> 7;
            if (fullRep) {
                vector_dup(p, static_cast<uint16_t>(0x7C00U), static_cast<uint8_t>(fullRep), 1, 1, 8, 8);
            }
            const uint32_t rem = padElems & 127U;
            if (rem) {
                set_vector_mask(rem > 64U ? ((1ULL << (rem - 64U)) - 1ULL) : 0ULL,
                                rem >= 64U ? ~0ULL : ((1ULL << rem) - 1ULL));
                vector_dup(p + (fullRep << 7), static_cast<uint16_t>(0x7C00U), 1, 1, 1, 8, 8);
                set_vector_mask(~0ULL, ~0ULL);
            }
            SyncEv<HardEvent::V_MTE2>(EVENT_ID4);
        }
    }
    if (valid > 0U) {
        if ((validElems & 15U) == 0U) {
            CopyG2U(dst, srcGm[static_cast<uint64_t>(row0) * cols], validElems);
        } else {
            copy_gm_to_ubuf_align_b16((__ubuf__ void *)dst.GetPhyAddr(),
                                      (__gm__ void *)srcGm[static_cast<uint64_t>(row0) * cols].GetPhyAddr(),
                                      0, 1, validElems * 2U, 0, 0, 0, 0);
            SyncEv<HardEvent::MTE2_S>(EVENT_ID4);
            auto *__restrict__ dU16 = reinterpret_cast<__ubuf__ uint16_t *>(dst.GetPhyAddr());
            const uint32_t padEnd = AlignUp(validElems, 16U);
            for (uint32_t j = validElems; j < padEnd; ++j) dU16[j] = 0x7C00U;
            SyncEv<HardEvent::S_V>(EVENT_ID4);
        }
    }
    SetFlag<HardEvent::MTE2_V>(evId);
}

// Stage 1A-1: Adjacent-pair FP16 RowTree reduction for cols in {32, 64}.
static __aicore__ __attribute__((noinline)) void DoublingAddS16(
    __ubuf__ int16_t *p, uint32_t initSpan, uint32_t limitSpan, uint32_t unitElem, uint32_t deltaScale) {
    #pragma unroll 1
    for (uint32_t s = initSpan; s < limitSpan; s <<= 1U) {
        const uint32_t n = s * unitElem;
        const int16_t d = static_cast<int16_t>(s * deltaScale);
        if (n < 128U) {
            set_vector_mask(n > 64U ? ((1ULL << (n - 64U)) - 1ULL) : 0ULL,
                            n >= 64U ? ~0ULL : ((1ULL << n) - 1ULL));
            vadds(p + n, p, d, 1, 1, 1, 8, 8);
        } else {
            set_vector_mask(~0ULL, ~0ULL);
            vadds(p + n, p, d, static_cast<uint8_t>(n >> 7), 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }
    set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ __attribute__((noinline, aligned(256))) void PrepareSrcHalfRowTree(
    GM_ADDR src, GM_ADDR out, uint32_t rows, uint32_t atomPitch, uint32_t blkIdx, uint32_t blkNum,
    uint32_t cols, uint32_t shiftAtom) {
    auto srcGm = GmOf<half>(src);
    auto sumValGm = GmOf<half>(out);
    auto sumIdx16Gm = GmOf<int16_t>(out)[static_cast<uint64_t>(cols) * atomPitch];

    constexpr uint32_t kTileRows = 256U;
    const uint32_t numSubs   = (cols == 64U) ? 2U : 1U;
    const uint32_t subRows   = (cols == 64U) ? 128U : 256U;
    const uint32_t subElems  = subRows * cols;            // always 8192 halfs!
    const uint32_t subBytes  = subElems * 2U;             // always 16384 B!
    const uint32_t atomsPerTile = kTileRows >> shiftAtom; // 16 (K=64) or 64 (K=32)
    const uint32_t atomsPerSub  = subRows >> shiftAtom;   // 8 (K=64) or 64 (K=32)
    const uint32_t subAtomElems = atomsPerSub * cols;     // 512 (K=64) or 2048 (K=32)
    const uint32_t atomElems = atomsPerTile * cols;       // 1024 (K=64) or 2048 (K=32)
    const uint32_t atomBytes = atomElems * 2U;            // 2048 B or 4096 B

    LocalTensor<half> inBuf[2] = {UbAt<half>(0U), UbAt<half>(subBytes)};
    uint32_t p = 2U * subBytes; // 32768 B
    const uint32_t halfBytes = subBytes >> 1; // 8192 B
    auto vCur     = UbAt<half>(p);    p += halfBytes;
    auto iCur     = UbAt<int16_t>(p); p += halfBytes;
    auto vNxt     = UbAt<half>(p);    p += (halfBytes >> 1);
    auto iNxt     = UbAt<int16_t>(p); p += (halfBytes >> 1);
    auto idxEv    = UbAt<int16_t>(p); p += halfBytes;
    auto idxOd    = UbAt<int16_t>(p); p += halfBytes;
    auto v1       = UbAt<half>(p);    p += atomBytes;
    auto i1       = UbAt<int16_t>(p); p += atomBytes;
    auto atomBase = UbAt<int16_t>(p); p += atomBytes;
    LocalTensor<half> trVal[2] = {UbAt<half>(p), UbAt<half>(p + atomBytes)}; p += 2U * atomBytes;
    LocalTensor<int16_t> trIdx[2] = {UbAt<int16_t>(p), UbAt<int16_t>(p + atomBytes)}; p += 2U * atomBytes;
    const uint32_t maskOff = p; p += 2048U;
    const uint32_t maskAddrOff = p;
    auto mask = UbAt<uint8_t>(maskOff);

    InitMaskAddr(maskAddrOff, maskOff);
    const uint32_t atomRows = 1U << shiftAtom;
    const uint64_t rowMaskLo = (cols == 64U) ? ~0ULL : 0xFFFFFFFFULL;
    auto *__restrict__ idxEvI16 = reinterpret_cast<__ubuf__ int16_t *>(idxEv.GetPhyAddr());
    auto *__restrict__ idxOdI16 = reinterpret_cast<__ubuf__ int16_t *>(idxOd.GetPhyAddr());
    auto *__restrict__ aBaseP   = reinterpret_cast<__ubuf__ int16_t *>(atomBase.GetPhyAddr());
    set_vector_mask(0ULL, rowMaskLo);
    vector_dup(idxEvI16, static_cast<int16_t>(0), 1, 1, 1, 8, 8);
    vector_dup(aBaseP, static_cast<int16_t>(0), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    DoublingAddS16(idxEvI16, 1U, atomRows >> 1, cols, 2U);
    DoublingAddS16(idxEvI16, (atomRows >> 1) * cols, subElems >> 1, 1U, 0U);
    vadds(idxOdI16, idxEvI16, static_cast<int16_t>(1), static_cast<uint8_t>((subElems >> 1) >> 7), 1, 1, 8, 8);
    DoublingAddS16(aBaseP, 1U, atomsPerTile, cols, 1U << shiftAtom);
    PipeBarrier<PIPE_V>();

    const uint32_t numTiles = (rows + kTileRows - 1U) >> 8;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);

    const DataCopyParams storeP{static_cast<uint16_t>(cols), static_cast<uint16_t>(atomsPerTile >> 4),
                                0U, static_cast<uint16_t>((atomPitch - atomsPerTile) >> 4)};
    auto mAddrPtr = reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(maskAddrOff).GetPhyAddr());
    auto vCurP    = reinterpret_cast<__ubuf__ half *>(vCur.GetPhyAddr());
    auto iCurP    = reinterpret_cast<__ubuf__ half *>(iCur.GetPhyAddr());
    auto vNxtP    = reinterpret_cast<__ubuf__ half *>(vNxt.GetPhyAddr());
    auto iNxtP    = reinterpret_cast<__ubuf__ half *>(iNxt.GetPhyAddr());
    auto v1P      = reinterpret_cast<__ubuf__ half *>(v1.GetPhyAddr());
    auto i1P      = reinterpret_cast<__ubuf__ int16_t *>(i1.GetPhyAddr());
    auto idxEvP   = reinterpret_cast<__ubuf__ half *>(idxEv.GetPhyAddr());
    auto idxOdP   = reinterpret_cast<__ubuf__ half *>(idxOd.GetPhyAddr());
    auto mPtr     = reinterpret_cast<__ubuf__ uint8_t *>(mask.GetPhyAddr());

    const uint8_t rowBlks    = static_cast<uint8_t>(cols >> 4); // 4 (K=64) or 2 (K=32)
    const uint8_t pairBlks   = static_cast<uint8_t>(cols >> 3); // 8 (K=64) or 4 (K=32)

    uint32_t curIn = 0U, curOut = 0U;
    if (blkIdx < numTiles) {
        IssueSubLoadH16(srcGm, inBuf[0U], blkIdx << 8, subRows, rows, cols, 0U, EVENT_ID0);
    }

    #pragma unroll 1
    for (uint32_t tileIdx = blkIdx; tileIdx < numTiles; tileIdx += blkNum) {
        const uint32_t row0 = tileIdx << 8;
        const uint32_t nextTile = tileIdx + blkNum;

        #pragma unroll 1
        for (uint32_t sub = 0U; sub < numSubs; ++sub) {
            const uint32_t nextIn = curIn ^ 1U;
            if (sub + 1U < numSubs) {
                IssueSubLoadH16(srcGm, inBuf[nextIn], row0 + subRows, subRows, rows, cols,
                                nextIn, nextIn ? EVENT_ID1 : EVENT_ID0);
            } else if (nextTile < numTiles) {
                IssueSubLoadH16(srcGm, inBuf[nextIn], nextTile << 8, subRows, rows, cols,
                                nextIn, nextIn ? EVENT_ID1 : EVENT_ID0);
            }

            WaitFlag<HardEvent::MTE2_V>(curIn ? EVENT_ID1 : EVENT_ID0);
            auto inP = reinterpret_cast<__ubuf__ half *>(inBuf[curIn].GetPhyAddr());
            set_vector_mask(~0ULL, ~0ULL);
            vadds(inP, inP, half(0), static_cast<uint8_t>(subElems >> 7), 1, 1, 8, 8);
            set_vector_mask(0ULL, rowMaskLo);
            set_cmpmask(mAddrPtr);
            PipeBarrier<PIPE_V>();

            // Stage 0: adjacent pairs (2k, 2k+1) with ZERO vreducev2!
            uint8_t rep = static_cast<uint8_t>(subRows >> 1); // 64 (K=64) or 128 (K=32)
            vmin(vCurP, inP, inP + cols, rep, 1, 1, 1, rowBlks, pairBlks, pairBlks);
            vcmpv_lt(mPtr, inP + cols, inP, rep, 1, 1, 1, 8, pairBlks, pairBlks);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(curIn ? EVENT_ID3 : EVENT_ID2);
            vsel(iCurP, idxOdP, idxEvP, rep, 1, 1, 1, rowBlks, rowBlks, rowBlks, 2);
            PipeBarrier<PIPE_V>();

            // Remaining stages: exact adjacent-pair tree reduction (preserves max_idx(L) < min_idx(R))
            auto srcVP = vCurP;
            auto srcIP = iCurP;
            auto altVP = vNxtP;
            auto altIP = iNxtP;
            #pragma unroll 1
            for (uint32_t st = 1U; st < shiftAtom; ++st) {
                rep >>= 1;
                const bool isLast = (st + 1U == shiftAtom);
                auto dstVP = isLast ? (v1P + sub * subAtomElems) : altVP;
                auto dstIP = isLast ? reinterpret_cast<__ubuf__ half *>(i1P + sub * subAtomElems) : altIP;
                vmin(dstVP, srcVP, srcVP + cols, rep, 1, 1, 1, rowBlks, pairBlks, pairBlks);
                vcmpv_lt(mPtr, srcVP + cols, srcVP, rep, 1, 1, 1, 8, pairBlks, pairBlks);
                PipeBarrier<PIPE_V>();
                vsel(dstIP, srcIP + cols, srcIP, rep, 1, 1, 1, rowBlks, pairBlks, pairBlks, 2);
                PipeBarrier<PIPE_V>();
                auto tmpV = srcVP; srcVP = altVP; altVP = tmpV;
                auto tmpI = srcIP; srcIP = altIP; altIP = tmpI;
            }
            curIn = nextIn;
        }

        set_vector_mask(~0ULL, ~0ULL);
        const uint8_t aRep = static_cast<uint8_t>(atomElems >> 7);
        vadd(i1P, i1P, reinterpret_cast<__ubuf__ int16_t *>(atomBase.GetPhyAddr()), aRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(i1P, i1P, static_cast<int16_t>(static_cast<int32_t>(row0) - 32768), aRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_V>(curOut ? EVENT_ID7 : EVENT_ID6);
        TransposeH16Dyn(trVal[curOut], v1, atomsPerTile, cols, cols);
        TransposeH16Dyn(trIdx[curOut].ReinterpretCast<half>(), i1.ReinterpretCast<half>(), atomsPerTile, cols, cols);
        SyncEv<HardEvent::V_MTE3>(EVENT_ID5);

        const uint32_t atom0 = row0 >> shiftAtom;
        CopyU2G2D(sumValGm[atom0], trVal[curOut], storeP);
        CopyU2G2D(sumIdx16Gm[atom0], trIdx[curOut], storeP);
        SetFlag<HardEvent::MTE3_V>(curOut ? EVENT_ID7 : EVENT_ID6);
        curOut ^= 1U;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
}

// Stage 1A-2: Native FP16 Transpose + vcmin for narrow widths (cols in {8, 16}).
static __aicore__ __attribute__((noinline)) void PrepareSrcHalfTranspose(
    GM_ADDR src, GM_ADDR out, uint32_t rows, uint32_t atomPitch, uint32_t blkIdx, uint32_t blkNum,
    uint32_t cols, uint32_t shiftAtom, uint32_t tileRows, bool useIdx16) {
    auto srcGm = GmOf<half>(src);
    auto sumValGm = GmOf<half>(out);
    const uint32_t sumValHalfs = cols * atomPitch;
    auto sumIdx16Gm = GmOf<int16_t>(out)[sumValHalfs];
    auto sumIdxFGm  = GmOf<float>(out)[sumValHalfs >> 1];

    const uint32_t tileElems = tileRows * cols;          // 8192 (K=16) or 16384 (K=8)
    const uint32_t tileBytes = tileElems * 2U;           // 16384 B or 32768 B
    const uint32_t atomsPerTile = tileRows >> shiftAtom; // 16 atoms per tile
    const uint32_t totalAtoms = cols * atomsPerTile;     // 256 (K=16) or 128 (K=8)

    LocalTensor<half> inBuf[2] = {UbAt<half>(0U), UbAt<half>(tileBytes)};
    auto trans = UbAt<half>(2U * tileBytes);
    uint32_t p = 3U * tileBytes;
    auto pairs = UbAt<half>(p); p += 2048U;
    LocalTensor<half> outVal[2] = {UbAt<half>(p), UbAt<half>(p + 1024U)}; p += 2048U;
    LocalTensor<int16_t> outI16[2] = {UbAt<int16_t>(p), UbAt<int16_t>(p + 1024U)}; p += 2048U;
    LocalTensor<float> outIF[2] = {UbAt<float>(p), UbAt<float>(p + 1024U)}; p += 2048U;
    auto evV = UbAt<half>(p);    auto odV = UbAt<half>(p + 256U);    p += 512U;
    auto evI = UbAt<int16_t>(p); auto odI = UbAt<int16_t>(p + 256U); p += 512U;
    auto evIF = UbAt<float>(p); p += 1024U;
    auto odIF = UbAt<float>(p); p += 1024U;
    auto localBase16 = UbAt<int16_t>(p); p += 1024U;
    auto localBaseF  = UbAt<float>(p);   p += 1024U;
    const uint32_t maskOff = p; p += 256U;
    auto mEq  = UbAt<uint8_t>(p); p += 256U;
    auto mIdx = UbAt<uint8_t>(p); p += 256U;
    const uint32_t maskAddrOff = p;
    auto mLt  = UbAt<uint8_t>(maskOff);

    InitMaskAddr(maskAddrOff, maskOff);
    auto *__restrict__ lb16P = reinterpret_cast<__ubuf__ int16_t *>(localBase16.GetPhyAddr());
    auto *__restrict__ lbFP  = reinterpret_cast<__ubuf__ float *>(localBaseF.GetPhyAddr());
    for (uint32_t a = 0U; a < atomsPerTile; ++a) {
        if (useIdx16) lb16P[a] = static_cast<int16_t>(a << shiftAtom);
        else          lbFP[a]  = static_cast<float>(static_cast<int32_t>(a << shiftAtom));
    }
    SyncEv<HardEvent::S_V>();
    if (useIdx16) {
        DoublingAddS16(lb16P, 1U, cols, atomsPerTile, 0U);
    } else {
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(lbFP + 16U, lbFP, 0.0f, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(lbFP + 32U, lbFP, 0.0f, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        vadds(lbFP + 64U, lbFP, 0.0f, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    const uint32_t numTiles = (rows + tileRows - 1U) / tileRows;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);

    const DataCopyParams valStore{static_cast<uint16_t>(cols), static_cast<uint16_t>(atomsPerTile >> 4),
                                  0U, static_cast<uint16_t>((atomPitch - atomsPerTile) >> 4)};
    const DataCopyParams idxFStore{static_cast<uint16_t>(cols), static_cast<uint16_t>(atomsPerTile >> 3),
                                   0U, static_cast<uint16_t>((atomPitch - atomsPerTile) >> 3)};
    auto mAddrPtr = reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(maskAddrOff).GetPhyAddr());
    auto pairsP   = reinterpret_cast<__ubuf__ half *>(pairs.GetPhyAddr());
    auto transP   = reinterpret_cast<__ubuf__ half *>(trans.GetPhyAddr());

    uint32_t curBuf = 0U;
    if (blkIdx < numTiles) {
        IssueSubLoadH16(srcGm, inBuf[0U], blkIdx * tileRows, tileRows, rows, cols, 0U, EVENT_ID0);
    }

    #pragma unroll 1
    for (uint32_t tileIdx = blkIdx; tileIdx < numTiles; tileIdx += blkNum) {
        const uint32_t nextTile = tileIdx + blkNum;
        const uint32_t nextBuf = curBuf ^ 1U;
        if (nextTile < numTiles) {
            IssueSubLoadH16(srcGm, inBuf[nextBuf], nextTile * tileRows, tileRows, rows, cols,
                            nextBuf, nextBuf ? EVENT_ID1 : EVENT_ID0);
        }

        WaitFlag<HardEvent::MTE2_V>(curBuf ? EVENT_ID1 : EVENT_ID0);
        if (cols == 16U) {
            TransposeH16Dyn(trans, inBuf[curBuf], tileRows, 16U, 16U);
        } else {
            // cols == 8: treat (tileRows x 8) as (tileRows/2 x 16) -> lines 0..7 even rows, lines 8..15 odd rows!
            TransposeH16Dyn(trans, inBuf[curBuf], tileRows >> 1, 16U, 16U);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(curBuf ? EVENT_ID3 : EVENT_ID2);

        set_vector_mask(~0ULL, ~0ULL);
        vadds(transP, transP, half(0), static_cast<uint8_t>(tileElems >> 7), 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        const uint32_t row0 = tileIdx * tileRows;
        WaitFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
        if (cols == 16U) {
            // B_atom = 32 -> 256 atoms = 2 x 128 repeats of vcmin(mask=32, srcRepStride=2)
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vcmin(pairsP,        transP,        128, 1, 1, 2, Order_t::VALUE_INDEX);
            vcmin(pairsP + 256U, transP + 4096U, 128, 1, 1, 2, Order_t::VALUE_INDEX);
            PipeBarrier<PIPE_V>();
            set_vector_mask(~0ULL, ~0ULL);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(outVal[curBuf].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP), 4, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(outI16[curBuf].GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP), 4, 1, 2, 8, 0);
            PipeBarrier<PIPE_V>();
            auto iP = reinterpret_cast<__ubuf__ int16_t *>(outI16[curBuf].GetPhyAddr());
            vadd(iP, iP, reinterpret_cast<__ubuf__ int16_t *>(localBase16.GetPhyAddr()), 2, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadds(iP, iP, static_cast<int16_t>(static_cast<int32_t>(row0) - 32768), 2, 1, 1, 8, 8);
        } else {
            // cols == 8, tileRows = 2048, B_atom = 128 -> 64 even + 64 odd halfs per atom, 128 even + 128 odd atoms!
            set_vector_mask(0ULL, ~0ULL);
            vcmin(pairsP,        transP,        128, 1, 1, 4, Order_t::VALUE_INDEX);
            vcmin(pairsP + 256U, transP + 8192U, 128, 1, 1, 4, Order_t::VALUE_INDEX);
            PipeBarrier<PIPE_V>();
            set_vector_mask(~0ULL, ~0ULL);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(evV.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP), 4, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(evI.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP),
                      reinterpret_cast<__ubuf__ uint16_t *>(pairsP), 4, 1, 2, 8, 0);
            PipeBarrier<PIPE_V>();

            auto evVP = reinterpret_cast<__ubuf__ half *>(evV.GetPhyAddr());
            auto odVP = reinterpret_cast<__ubuf__ half *>(odV.GetPhyAddr());
            auto evIFP = reinterpret_cast<__ubuf__ float *>(evIF.GetPhyAddr());
            auto odIFP = reinterpret_cast<__ubuf__ float *>(odIF.GetPhyAddr());
            auto mLtP = reinterpret_cast<__ubuf__ uint8_t *>(mLt.GetPhyAddr());
            auto mEqP = reinterpret_cast<__ubuf__ uint8_t *>(mEq.GetPhyAddr());
            auto mIdxP = reinterpret_cast<__ubuf__ uint8_t *>(mIdx.GetPhyAddr());

            vconv_s162f32(evIFP, reinterpret_cast<__ubuf__ int16_t *>(evI.GetPhyAddr()), 2, 1, 1, 8, 4);
            vconv_s162f32(odIFP, reinterpret_cast<__ubuf__ int16_t *>(odI.GetPhyAddr()), 2, 1, 1, 8, 4);
            vmin(reinterpret_cast<__ubuf__ half *>(outVal[curBuf].GetPhyAddr()), evVP, odVP, 1, 1, 1, 1, 8, 8, 8);
            vcmpv_lt(mLtP, odVP, evVP, 1, 1, 1, 1, 8, 8, 8);
            vcmpv_eq(mEqP, odVP, evVP, 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vcmpv_lt(mIdxP, odIFP, evIFP, 2, 1, 1, 1, 8, 8, 8);
            vadd(evIFP, evIFP, evIFP, 2, 1, 1, 1, 8, 8, 8);
            vadd(odIFP, odIFP, odIFP, 2, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vand(reinterpret_cast<__ubuf__ int16_t *>(mEqP),
                 reinterpret_cast<__ubuf__ int16_t *>(mEqP),
                 reinterpret_cast<__ubuf__ int16_t *>(mIdxP), 1, 1, 1, 1, 8, 8, 8);
            vadds(odIFP, odIFP, 1.0f, 2, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vor(reinterpret_cast<__ubuf__ int16_t *>(mLtP),
                reinterpret_cast<__ubuf__ int16_t *>(mLtP),
                reinterpret_cast<__ubuf__ int16_t *>(mEqP), 1, 1, 1, 1, 8, 8, 8);
            set_cmpmask(mAddrPtr);
            PipeBarrier<PIPE_V>();
            auto outIFP = reinterpret_cast<__ubuf__ float *>(outIF[curBuf].GetPhyAddr());
            vsel(outIFP, odIFP, evIFP, 2, 1, 1, 1, 8, 8, 8, 2);
            PipeBarrier<PIPE_V>();
            vadd(outIFP, outIFP, reinterpret_cast<__ubuf__ float *>(localBaseF.GetPhyAddr()), 2, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadds(outIFP, outIFP, static_cast<float>(static_cast<int32_t>(row0)), 2, 1, 1, 8, 8);
        }
        SyncEv<HardEvent::V_MTE3>(EVENT_ID5);

        const uint32_t atom0 = row0 >> shiftAtom;
        CopyU2G2D(sumValGm[atom0], outVal[curBuf], valStore);
        if (useIdx16) CopyU2G2D(sumIdx16Gm[atom0], outI16[curBuf], valStore);
        else          CopyU2G2D(sumIdxFGm[atom0],  outIF[curBuf],  idxFStore);
        SetFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
        curBuf = nextBuf;
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
}

// Stage 1B: PrepareQueries for FP16 (metaMode: 0=16B/q, 1=8B/q, 2=12B/q).
static __aicore__ __attribute__((noinline)) void RunPrepareQueriesHalf(
    GM_ADDR indptr, GM_ADDR metaAddr, uint32_t rows, uint32_t segments,
    uint32_t shiftSt, uint32_t stStride, uint32_t emptySlot,
    uint32_t blkIdx, uint32_t blkNum, uint32_t srcTiles, bool useIdx16, uint32_t metaMode) {
    constexpr uint32_t kQBatch = 512U;
    constexpr uint32_t kQBytes = kQBatch * 4U;

    auto ptrGm = GmOf<int64_t>(indptr);
    auto words = UbAt<int64_t>(0U);
    uint32_t p = 8192U;
    const uint32_t off8Byte = p;
    auto off8     = UbAt<int32_t>(p); p += kQBytes;
    auto bI32     = UbAt<int32_t>(p); p += kQBytes;
    auto eI32     = UbAt<int32_t>(p); p += kQBytes;
    auto bF       = UbAt<float>(p);   p += kQBytes;
    auto eF       = UbAt<float>(p);   p += kQBytes;
    auto left     = UbAt<int32_t>(p); p += kQBytes;
    auto right    = UbAt<int32_t>(p); p += kQBytes;
    auto span     = UbAt<int32_t>(p); p += kQBytes;
    auto logs     = UbAt<int32_t>(p); p += kQBytes;
    auto power    = UbAt<int32_t>(p); p += kQBytes;
    auto scale    = UbAt<int32_t>(p); p += kQBytes;
    auto zeros    = UbAt<float>(p);   p += kQBytes;
    auto sentHi   = UbAt<float>(p);   p += kQBytes;
    auto emptyVal = UbAt<float>(p);   p += kQBytes;
    auto clampLo  = UbAt<float>(p);   p += kQBytes;
    auto clampHi  = UbAt<float>(p);   p += kQBytes;
    const uint32_t outSelOff = p;
    auto selB     = UbAt<float>(p);   p += kQBytes;
    auto selE     = UbAt<float>(p);   p += kQBytes;
    auto selL     = UbAt<float>(p);   p += kQBytes;
    auto selR     = UbAt<float>(p);   p += kQBytes;
    const uint32_t outPackOff = p;    p += 6144U;
    const uint32_t maskOff = p;
    const uint32_t maskAddrOff = p + 256U;
    auto mask = UbAt<uint8_t>(maskOff);

    const uint32_t qPad = AlignUp(segments, kQBatch);
    const uint32_t numChunks = qPad >> 9;
    uint32_t qStart, qStep;
    if (srcTiles < blkNum && numChunks <= 2U * (blkNum - srcTiles)) {
        if (blkIdx < srcTiles) return;
        qStart = blkIdx - srcTiles;
        qStep = blkNum - srcTiles;
    } else {
        qStart = blkNum - 1U - blkIdx;
        qStep = blkNum;
    }
    if (qStart >= numChunks) return;

    FillSeq(off8Byte, kQBatch);
    set_vector_mask(~0ULL, ~0ULL);
    auto *__restrict__ off8P  = reinterpret_cast<__ubuf__ int32_t *>(off8.GetPhyAddr());
    auto *__restrict__ off8UP = reinterpret_cast<__ubuf__ uint32_t *>(off8.GetPhyAddr());
    auto *__restrict__ bI32P  = reinterpret_cast<__ubuf__ int32_t *>(bI32.GetPhyAddr());
    auto *__restrict__ eI32P  = reinterpret_cast<__ubuf__ int32_t *>(eI32.GetPhyAddr());
    auto *__restrict__ bFP    = reinterpret_cast<__ubuf__ float *>(bF.GetPhyAddr());
    auto *__restrict__ eFP    = reinterpret_cast<__ubuf__ float *>(eF.GetPhyAddr());
    auto *__restrict__ leftP  = reinterpret_cast<__ubuf__ int32_t *>(left.GetPhyAddr());
    auto *__restrict__ rightP = reinterpret_cast<__ubuf__ int32_t *>(right.GetPhyAddr());
    auto *__restrict__ spanP  = reinterpret_cast<__ubuf__ int32_t *>(span.GetPhyAddr());
    auto *__restrict__ logsP  = reinterpret_cast<__ubuf__ int32_t *>(logs.GetPhyAddr());
    auto *__restrict__ powerP = reinterpret_cast<__ubuf__ int32_t *>(power.GetPhyAddr());
    auto *__restrict__ clampLoP = reinterpret_cast<__ubuf__ float *>(clampLo.GetPhyAddr());
    auto *__restrict__ clampHiP = reinterpret_cast<__ubuf__ float *>(clampHi.GetPhyAddr());
    auto *__restrict__ maskP    = reinterpret_cast<__ubuf__ uint8_t *>(mask.GetPhyAddr());
    float bias = useIdx16 ? -32768.0f : 0.0f;
    float stStrideF = static_cast<float>(static_cast<int32_t>(stStride));
    vshl(off8P, off8P, static_cast<int32_t>(3), 8, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float *>(zeros.GetPhyAddr()), bias, 8, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float *>(sentHi.GetPhyAddr()),
               static_cast<float>(static_cast<int32_t>(rows + 1U)) + bias, 8, 1, 1, 8, 8);
    if (metaMode == 0U) {
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(emptyVal.GetPhyAddr()),
                   static_cast<int32_t>(emptySlot * 2U), 8, 1, 1, 8, 8);
    } else {
        vector_dup(reinterpret_cast<__ubuf__ float *>(emptyVal.GetPhyAddr()),
                   static_cast<float>(static_cast<int32_t>(emptySlot)), 8, 1, 1, 8, 8);
    }
    vector_dup(clampLoP, 0.0f, 1, 1, 1, 8, 8);
    vector_dup(clampHiP, static_cast<float>(static_cast<int32_t>(rows)), 1, 1, 1, 8, 8);
    InitMaskAddr(maskAddrOff, maskOff);
    const uint32_t wordsBase = static_cast<uint32_t>(words.GetPhyAddr());
    auto *__restrict__ wordsP = reinterpret_cast<__ubuf__ int64_t *>(words.GetPhyAddr());
    auto *__restrict__ mAddrP = reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(maskAddrOff).GetPhyAddr());

    #pragma unroll 1
    for (uint32_t ch = qStart; ch < numChunks; ch += qStep) {
        const uint32_t first = ch * kQBatch;
        const uint32_t valid = (first < segments) ? MinU32(kQBatch, segments - first) : 0U;
        if (valid > 0U) {
            copy_gm_to_ubuf_align_b32((__ubuf__ void *)wordsP,
                                      (__gm__ void *)ptrGm[first].GetPhyAddr(),
                                      0, 1, (valid + 1U) * 8U, 0, 0, 0, 0);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (valid < kQBatch) {
            for (uint32_t i = valid + 1U; i <= kQBatch; ++i) wordsP[i] = 0LL;
            if (valid == 0U) wordsP[0] = 0LL;
            SyncEv<HardEvent::S_V>();
        }

        set_vector_mask(~0ULL, ~0ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(bI32P), off8UP, wordsBase, 8, 8);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(eI32P), off8UP, wordsBase + 8U, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_s322f32(bFP, bI32P, 16, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmax(bFP, bFP, clampLoP, 16, 1, 1, 1, 8, 8, 0);
        PipeBarrier<PIPE_V>();
        vmin(bFP, bFP, clampHiP, 16, 1, 1, 1, 8, 8, 0);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(bI32P, bFP, 16, 1, 1, 8, 8);
        vcmpv_lt(maskP, bFP, eFP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vshr(leftP, bI32P, static_cast<int32_t>(shiftSt), 8, 1, 1, 8, 8, false);
        vadds(rightP, eI32P, static_cast<int32_t>(-1), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(rightP, rightP, static_cast<int32_t>(shiftSt), 8, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();
        vmax(rightP, rightP, leftP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(spanP, rightP, leftP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(spanP, spanP, static_cast<int32_t>(1), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_s322f32(reinterpret_cast<__ubuf__ float *>(spanP), spanP, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(logsP, spanP, static_cast<int32_t>(23), 8, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();
        vshl(powerP, logsP, static_cast<int32_t>(23), 8, 1, 1, 8, 8);
        vadds(logsP, logsP, static_cast<int32_t>(-127), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(powerP, reinterpret_cast<__ubuf__ float *>(powerP), 8, 1, 1, 8, 8);
        vconv_s322f32(reinterpret_cast<__ubuf__ float *>(logsP), logsP, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vmuls(reinterpret_cast<__ubuf__ float *>(logsP), reinterpret_cast<__ubuf__ float *>(logsP), stStrideF, 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(logsP, reinterpret_cast<__ubuf__ float *>(logsP), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(leftP, logsP, leftP, 8, 1, 1, 1, 8, 8, 8);
        vadd(rightP, logsP, rightP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(rightP, rightP, powerP, 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(rightP, rightP, static_cast<int32_t>(1), 8, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        if (metaMode == 0U) {
            vshl(leftP, leftP, static_cast<int32_t>(1), 8, 1, 1, 8, 8);
            vshl(rightP, rightP, static_cast<int32_t>(1), 8, 1, 1, 8, 8);
        } else {
            vconv_s322f32(reinterpret_cast<__ubuf__ float *>(leftP), leftP, 8, 1, 1, 8, 8);
            vconv_s322f32(reinterpret_cast<__ubuf__ float *>(rightP), rightP, 8, 1, 1, 8, 8);
        }
        if (useIdx16) {
            vadds(bFP, bFP, -32768.0f, 16, 1, 1, 8, 8);
        }
        set_cmpmask(mAddrP);
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ float *>(selB.GetPhyAddr()), bFP, reinterpret_cast<__ubuf__ float *>(zeros.GetPhyAddr()), 8, 1, 1, 1, 8, 8, 8, 2);
        vsel(reinterpret_cast<__ubuf__ float *>(selE.GetPhyAddr()), eFP, reinterpret_cast<__ubuf__ float *>(sentHi.GetPhyAddr()), 8, 1, 1, 1, 8, 8, 8, 2);
        vsel(reinterpret_cast<__ubuf__ float *>(selL.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(leftP), reinterpret_cast<__ubuf__ float *>(emptyVal.GetPhyAddr()), 8, 1, 1, 1, 8, 8, 8, 2);
        vsel(reinterpret_cast<__ubuf__ float *>(selR.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(rightP), reinterpret_cast<__ubuf__ float *>(emptyVal.GetPhyAddr()), 8, 1, 1, 1, 8, 8, 8, 2);

        if (metaMode == 0U) {
            SyncEv<HardEvent::V_MTE3>();
            CopyU2G(GmOf<float>(metaAddr)[ch * 2048U], UbAt<float>(outSelOff), 2048U);
        } else if (metaMode == 1U) {
            PipeBarrier<PIPE_V>();
            auto *__restrict__ pkP = reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(outPackOff).GetPhyAddr());
            auto *__restrict__ sBP = reinterpret_cast<__ubuf__ float *>(selB.GetPhyAddr());
            vconv_f322s16r(pkP, sBP, 32, 1, 1, 4, 8);
            SyncEv<HardEvent::V_MTE3>();
            CopyU2G(GmOf<int16_t>(metaAddr)[ch * 2048U], UbAt<int16_t>(outPackOff), 2048U);
        } else {
            PipeBarrier<PIPE_V>();
            const uint32_t cPad = AlignUp(valid, 128U);
            const uint8_t r64 = static_cast<uint8_t>(cPad >> 6);
            auto *__restrict__ pkFP = reinterpret_cast<__ubuf__ float *>(UbAt<float>(outPackOff).GetPhyAddr());
            auto *__restrict__ pkSP = reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(outPackOff + 2U * cPad * 4U).GetPhyAddr());
            vadds(pkFP,        reinterpret_cast<__ubuf__ float *>(selB.GetPhyAddr()), 0.0f, r64, 1, 1, 8, 8);
            vadds(pkFP + cPad, reinterpret_cast<__ubuf__ float *>(selE.GetPhyAddr()), 0.0f, r64, 1, 1, 8, 8);
            vconv_f322s16r(pkSP,        reinterpret_cast<__ubuf__ float *>(selL.GetPhyAddr()), r64, 1, 1, 4, 8);
            vconv_f322s16r(pkSP + cPad, reinterpret_cast<__ubuf__ float *>(selR.GetPhyAddr()), r64, 1, 1, 4, 8);
            SyncEv<HardEvent::V_MTE3>();
            CopyU2G(GmOf<uint16_t>(metaAddr)[ch * 3072U], UbAt<uint16_t>(outPackOff), cPad * 6U);
        }
        SyncEv<HardEvent::MTE3_V>();
        SyncEv<HardEvent::V_MTE2>();
    }
}

// Fixed constexpr slot0 layout for FP16 (total 54528 B = 53.25 KiB; all 4 shapes <= 174.5 KiB <= 192 KiB!)
static constexpr uint32_t kH16BufStride    = 11264U;
static constexpr uint32_t kH16OffScratch   = 22528U;
static constexpr uint32_t kH16OffEdgeRaw   = 33792U; // 8192 B max
static constexpr uint32_t kH16OffEdgeLeaf  = 41984U; // 1024 B max (512 halfs)
static constexpr uint32_t kH16OffEdgeStep  = 43008U; // 2048 B max (512 u32)
static constexpr uint32_t kH16OffEdgeStepB = 45056U; // 2048 B max
static constexpr uint32_t kH16OffEdgePairs = 47104U; // 512 B
static constexpr uint32_t kH16OffEdgeReq   = 47616U; // 512 B
static constexpr uint32_t kH16OffShiftM0   = 48128U; // 5120 B (2048 + 3072)
static constexpr uint32_t kH16OffMask0     = 53248U; // 512 B
static constexpr uint32_t kH16OffHiMask    = 53760U; // 256 B
static constexpr uint32_t kH16OffMaskAddr0 = 54016U; // 512 B

// Stage 2 helpers for FP16 (0-stack-spill <= 8 register args!)
static __aicore__ __attribute__((noinline)) void BuildSparseTableHalf(
    GM_ADDR out, uint32_t col, uint32_t rows, uint32_t atomGroups, uint32_t atomPitch,
    uint32_t stGroups, uint32_t stStride, uint32_t emptySlot,
    uint32_t ubStIdxOff, uint32_t ubFineValOff, uint32_t ubFineIdxOff, uint32_t ubSlot0,
    uint64_t cfgBits) {
    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t shiftAtom = CfgShiftAtom(cfgBits);
    const uint32_t shiftSt = CfgShiftSt(cfgBits);
    const uint32_t useIdx16 = CfgUseIdx16(cfgBits);

    auto sumValGm = GmOf<half>(out);
    const uint32_t sumValHalfs = cols * atomPitch;
    auto sumIdx16Gm = GmOf<int16_t>(out)[sumValHalfs];
    auto sumIdxFGm  = GmOf<float>(out)[sumValHalfs >> 1];

    auto stVal   = UbAt<half>(0U);
    auto stIdx16 = UbAt<int16_t>(ubStIdxOff);
    auto stIdxF  = UbAt<float>(ubStIdxOff);
    auto fineVal = UbAt<half>(ubFineValOff);
    auto fineI16 = UbAt<int16_t>(ubFineIdxOff);
    auto fineIF  = UbAt<float>(ubFineIdxOff);

    const uint32_t ubShiftMask0 = ubSlot0 + kH16OffShiftM0;
    const uint32_t ubMask0      = ubSlot0 + kH16OffMask0;
    const uint32_t ubMaskAddr0  = ubSlot0 + kH16OffMaskAddr0;
    auto mask0 = UbAt<uint8_t>(ubMask0);

    const uint32_t rhsVBytes = AlignUp(stStride * 2U, 256U);
    auto rhsV   = UbAt<half>(ubSlot0);
    auto rhsI16 = UbAt<int16_t>(ubSlot0 + rhsVBytes);
    auto rhsIF  = UbAt<float>(ubSlot0 + rhsVBytes);

    const uint32_t subRatio = 1U << (shiftSt - shiftAtom);
    SyncEv<HardEvent::V_MTE2>(EVENT_ID4);
    SyncEv<HardEvent::S_MTE2>(EVENT_ID4);
    if (subRatio == 1U) {
        CopyG2U(stVal, sumValGm[col * atomPitch], atomPitch);
        if (useIdx16) CopyG2U(stIdx16, sumIdx16Gm[col * atomPitch], atomPitch);
        else          CopyG2U(stIdxF,  sumIdxFGm[col * atomPitch],  atomPitch);
        SyncEv<HardEvent::MTE2_V>(EVENT_ID4);
    } else {
        CopyG2U(fineVal, sumValGm[col * atomPitch], atomPitch);
        if (useIdx16) CopyG2U(fineI16, sumIdx16Gm[col * atomPitch], atomPitch);
        else          CopyG2U(fineIF,  sumIdxFGm[col * atomPitch],  atomPitch);
        SyncEv<HardEvent::MTE2_V>(EVENT_ID4);

        const uint32_t fullFine = stGroups * 2U;
        if (atomGroups < fullFine) {
            SyncEv<HardEvent::MTE2_S>(EVENT_ID4);
            auto *__restrict__ fU16 = reinterpret_cast<__ubuf__ uint16_t *>(fineVal.GetPhyAddr());
            for (uint32_t a = atomGroups; a < fullFine; ++a) fU16[a] = 0x7C00U;
            SyncEv<HardEvent::S_V>(EVENT_ID4);
        }
        set_vector_mask(~0ULL, ~0ULL);
        auto evV = stVal[stStride];
        auto odV = stVal[2U * stStride];
        FastReducePatS16(evV.ReinterpretCast<int16_t>(), fineVal.ReinterpretCast<int16_t>(), 1U, fullFine);
        FastReducePatS16(odV.ReinterpretCast<int16_t>(), fineVal.ReinterpretCast<int16_t>(), 2U, fullFine);
        if (useIdx16) {
            FastReducePatS16(stIdx16[stStride],      fineI16, 1U, fullFine);
            FastReducePatS16(stIdx16[2U * stStride], fineI16, 2U, fullFine);
        } else {
            FastReducePatF32(stIdxF[stStride],      fineIF, 1U, fullFine);
            FastReducePatF32(stIdxF[2U * stStride], fineIF, 2U, fullFine);
        }
        PipeBarrier<PIPE_V>();
        FastMinF16(stVal, evV, odV, stStride);
        FastCmpLtF16(mask0, odV, evV, stStride);
        if (useIdx16) FastSelectS16(stIdx16, ubMaskAddr0, stIdx16[2U * stStride], stIdx16[stStride], stStride);
        else          FastSelectF32(stIdxF,  ubMaskAddr0, stIdxF[2U * stStride],  stIdxF[stStride],  stStride);
        PipeBarrier<PIPE_V>();
    }

    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll 1
    for (uint32_t lvl = 0U, step = 1U; step * 2U <= stGroups; ++lvl, step <<= 1U) {
        const uint32_t cnt = AlignUp(stGroups - 2U * step + 1U, 128U);
        auto lhsV = stVal[lvl * stStride];
        auto rV = lhsV[step];
        if (step < 16U) {
            FastShiftS16Raw(rhsV.ReinterpretCast<int16_t>(), lhsV.ReinterpretCast<int16_t>(),
                            UbAt<uint16_t>(ubShiftMask0 + lvl * 512U), stGroups);
            rV = rhsV;
        }
        auto lhsI16 = stIdx16[lvl * stStride];
        auto rI16   = lhsI16[step];
        auto lhsIF  = stIdxF[lvl * stStride];
        auto rIF    = lhsIF[step];
        if (useIdx16) {
            if (step < 16U) {
                FastShiftS16Raw(rhsI16, lhsI16, UbAt<uint16_t>(ubShiftMask0 + lvl * 512U), stGroups);
                rI16 = rhsI16;
                PipeBarrier<PIPE_V>();
            }
        } else {
            if (step < 8U) {
                FastShiftF32Raw(rhsIF, lhsIF, UbAt<uint32_t>(ubShiftMask0 + 2048U + lvl * 1024U), stGroups);
                rIF = rhsIF;
                PipeBarrier<PIPE_V>();
            } else if (step < 16U) {
                PipeBarrier<PIPE_V>();
            }
        }
        FastMinF16(stVal[(lvl + 1U) * stStride], lhsV, rV, cnt);
        FastCmpLtF16(mask0, rV, lhsV, cnt);
        if (useIdx16) FastSelectS16(stIdx16[(lvl + 1U) * stStride], ubMaskAddr0, rI16, lhsI16, cnt);
        else          FastSelectF32(stIdxF[(lvl + 1U) * stStride],  ubMaskAddr0, rIF,  lhsIF,  cnt);
        PipeBarrier<PIPE_V>();
    }
    SyncEv<HardEvent::V_S>(EVENT_ID4);
    reinterpret_cast<__ubuf__ uint16_t *>(stVal.GetPhyAddr())[emptySlot] = 0U;
    if (useIdx16) reinterpret_cast<__ubuf__ int16_t *>(stIdx16.GetPhyAddr())[emptySlot] = static_cast<int16_t>(static_cast<int32_t>(rows) - 32768);
    else          reinterpret_cast<__ubuf__ float *>(stIdxF.GetPhyAddr())[emptySlot]   = static_cast<float>(static_cast<int32_t>(rows));
    SyncEv<HardEvent::S_V>(EVENT_ID4);
}

static __aicore__ __attribute__((noinline)) void IssueRmqHalf(
    uint32_t ch, uint32_t count, uint32_t buf, GM_ADDR metaBase,
    uint32_t ubStIdxOff, uint32_t ubSlot0, uint32_t metaMode) {
    const event_t evMte2V = buf ? EVENT_ID1 : EVENT_ID0;
    const event_t evSMte2 = buf ? EVENT_ID3 : EVENT_ID2;
    const event_t evMte3V = buf ? EVENT_ID7 : EVENT_ID6;
    const event_t evVS    = buf ? EVENT_ID1 : EVENT_ID0;
    const event_t evVMte3 = buf ? EVENT_ID1 : EVENT_ID0;

    const uint32_t mOff = ubSlot0 + buf * kH16BufStride;
    const uint32_t cPad = (metaMode == 2U) ? AlignUp(count, 128U) : 512U;
    const uint8_t rep64  = static_cast<uint8_t>(cPad >> 6);
    const uint8_t rep128 = static_cast<uint8_t>(cPad >> 7);

    auto outV   = UbAt<half>(mOff + 8192U);
    auto outR   = UbAt<float>(mOff + 9216U);
    auto mask   = UbAt<uint8_t>(ubSlot0 + kH16OffMask0 + buf * 256U);
    auto hiMask = UbAt<uint8_t>(ubSlot0 + kH16OffHiMask);
    auto stVal  = UbAt<half>(0U);

    auto lOff   = UbAt<uint32_t>(ubSlot0 + kH16OffScratch);
    auto rOff   = UbAt<uint32_t>(ubSlot0 + kH16OffScratch + 2048U);
    auto bFTmp  = UbAt<float>(ubSlot0 + kH16OffScratch + 4096U);
    auto eFTmp  = UbAt<float>(ubSlot0 + kH16OffScratch + 6144U);
    auto leftV  = UbAt<half>(ubSlot0 + kH16OffScratch + 8192U);
    auto rightV = UbAt<half>(ubSlot0 + kH16OffScratch + 9216U);
    auto outR16 = UbAt<int16_t>(ubSlot0 + kH16OffScratch + 10240U);
    const uint32_t mAddrOff = ubSlot0 + kH16OffMaskAddr0 + buf * 256U;

    WaitFlag<HardEvent::S_MTE2>(evSMte2);
    if (metaMode == 0U) {
        CopyG2U(UbAt<float>(mOff), GmOf<float>(metaBase)[ch * 2048U], 2048U);
    } else if (metaMode == 1U) {
        CopyG2U(UbAt<int16_t>(mOff), GmOf<int16_t>(metaBase)[ch * 2048U], 2048U);
    } else {
        CopyG2U(UbAt<uint16_t>(mOff), GmOf<uint16_t>(metaBase)[ch * 3072U], cPad * 6U);
    }
    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE3_V>(evMte3V);

    set_vector_mask(~0ULL, ~0ULL);
    auto outRPtr = reinterpret_cast<__ubuf__ float *>(outR.GetPhyAddr());
    LocalTensor<float> cmpB = UbAt<float>(mOff);
    LocalTensor<float> cmpE = UbAt<float>(mOff + cPad * 4U);
    auto lOffSrc = UbAt<uint32_t>(mOff + 4096U);
    auto rOffSrc = UbAt<uint32_t>(mOff + 6144U);
    if (metaMode != 0U) {
        auto lSlotP = (metaMode == 1U) ? reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(mOff + 2048U).GetPhyAddr())
                                       : reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(mOff + 2U * cPad * 4U).GetPhyAddr());
        auto rSlotP = lSlotP + cPad;
        auto lOffFP = reinterpret_cast<__ubuf__ float *>(lOff.GetPhyAddr());
        auto rOffFP = reinterpret_cast<__ubuf__ float *>(rOff.GetPhyAddr());
        auto lOffIP = reinterpret_cast<__ubuf__ int32_t *>(lOff.GetPhyAddr());
        auto rOffIP = reinterpret_cast<__ubuf__ int32_t *>(rOff.GetPhyAddr());
        vconv_s162f32(lOffFP, lSlotP, rep64, 1, 1, 8, 4);
        vconv_s162f32(rOffFP, rSlotP, rep64, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vconv_f322s32r(lOffIP, lOffFP, rep64, 1, 1, 8, 8);
        vconv_f322s32r(rOffIP, rOffFP, rep64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshl(lOffIP, lOffIP, static_cast<int32_t>(1), rep64, 1, 1, 8, 8);
        vshl(rOffIP, rOffIP, static_cast<int32_t>(1), rep64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        lOffSrc = lOff;
        rOffSrc = rOff;
    }
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(leftV.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(lOffSrc.GetPhyAddr()),
            static_cast<uint32_t>(stVal.GetPhyAddr()), 8, rep128);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(rightV.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(rOffSrc.GetPhyAddr()),
            static_cast<uint32_t>(stVal.GetPhyAddr()), 8, rep128);
    PipeBarrier<PIPE_V>();
    FastMinF16(outV, leftV, rightV, cPad);
    FastCmpLtF16(mask, rightV, leftV, cPad);
    FastSelectF32(bFTmp, mAddrOff, rOffSrc.ReinterpretCast<float>(), lOffSrc.ReinterpretCast<float>(), cPad);
    PipeBarrier<PIPE_V>();

    if (metaMode != 2U) {
        auto stIdx16 = UbAt<int16_t>(ubStIdxOff);
        vgather(reinterpret_cast<__ubuf__ uint16_t *>(outR16.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t *>(bFTmp.GetPhyAddr()),
                static_cast<uint32_t>(stIdx16.GetPhyAddr()), 8, rep128);
        PipeBarrier<PIPE_V>();
        vconv_s162f32(outRPtr, reinterpret_cast<__ubuf__ int16_t *>(outR16.GetPhyAddr()), rep64, 1, 1, 8, 4);
        if (metaMode == 1U) {
            vconv_s162f32(reinterpret_cast<__ubuf__ float *>(bFTmp.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(mOff).GetPhyAddr()), rep64, 1, 1, 8, 4);
            vconv_s162f32(reinterpret_cast<__ubuf__ float *>(eFTmp.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(mOff + 1024U).GetPhyAddr()), rep64, 1, 1, 8, 4);
            cmpB = bFTmp;
            cmpE = eFTmp;
        }
    } else {
        auto stIdxF = UbAt<float>(ubStIdxOff);
        auto winI32 = reinterpret_cast<__ubuf__ int32_t *>(bFTmp.GetPhyAddr());
        vshl(winI32, winI32, static_cast<int32_t>(1), rep64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        FastGatherF32(outR, stIdxF, bFTmp.ReinterpretCast<uint32_t>(), cPad);
    }
    PipeBarrier<PIPE_V>();
    FastCmpLtF32(mask, outR, cmpB, cPad);
    FastCmpGeF32(hiMask, outR, cmpE, cPad);
    PipeBarrier<PIPE_V>();
    if (metaMode != 2U) {
        vadds(outRPtr, outRPtr, 32768.0f, rep64, 1, 1, 8, 8);
    }
    vor(reinterpret_cast<__ubuf__ int16_t *>(mask.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int16_t *>(mask.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int16_t *>(hiMask.GetPhyAddr()), 1, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_MTE3>(evVMte3);
    SetFlag<HardEvent::V_S>(evVS);
}

static __aicore__ __attribute__((noinline)) uint32_t FlushEdgesHalf(
    uint32_t slots, uint32_t buf, uint32_t ubSlot0, uint64_t cfgBits) {
    if (!slots) return 0U;
    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t shiftAtom = CfgShiftAtom(cfgBits);
    const uint32_t edgeStride = CfgEdgeStride(cfgBits);

    const uint32_t mOff = ubSlot0 + buf * kH16BufStride;
    auto outV       = UbAt<half>(mOff + 8192U);
    auto outR       = UbAt<float>(mOff + 9216U);
    auto edgeRaw    = UbAt<uint16_t>(ubSlot0 + kH16OffEdgeRaw);
    auto edgeLeaves = UbAt<half>(ubSlot0 + kH16OffEdgeLeaf);
    auto edgeStep   = UbAt<uint32_t>(ubSlot0 + kH16OffEdgeStep);
    auto edgePairs  = UbAt<half>(ubSlot0 + kH16OffEdgePairs);
    auto edgeReq    = UbAt<uint32_t>(ubSlot0 + kH16OffEdgeReq);

    const uint32_t totalElems = AlignUp(slots * edgeStride, 128U);
    const uint32_t slotHalfs  = (cols == 64U) ? 256U : ((1U << shiftAtom) * cols);
    const uint32_t rawHalfs   = slots * slotHalfs;
    SyncEv<HardEvent::MTE2_V>(EVENT_ID5);
    set_vector_mask(~0ULL, ~0ULL);
    vgather(reinterpret_cast<__ubuf__ uint16_t *>(edgeLeaves.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t *>(edgeStep.GetPhyAddr()),
            static_cast<uint32_t>(edgeRaw.GetPhyAddr()), 8, static_cast<uint8_t>(totalElems >> 7));
    PipeBarrier<PIPE_V>();
    auto leavesP = reinterpret_cast<__ubuf__ half *>(edgeLeaves.GetPhyAddr());
    vadds(leavesP, leavesP, half(0), static_cast<uint8_t>(totalElems >> 7), 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(edgeRaw.GetPhyAddr()),
               static_cast<uint16_t>(0x7C00U), static_cast<uint8_t>(rawHalfs >> 7), 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);

    auto *__restrict__ reqU   = reinterpret_cast<__ubuf__ uint32_t *>(edgeReq.GetPhyAddr());
    auto *__restrict__ pairsP = reinterpret_cast<__ubuf__ half *>(edgePairs.GetPhyAddr());
    const uint64_t mLo = (edgeStride == 16U) ? 0xFFFFULL : ((edgeStride == 32U) ? 0xFFFFFFFFULL : ~0ULL);
    const uint64_t mHi = (edgeStride == 128U) ? ~0ULL : 0ULL;
    set_vector_mask(mHi, mLo);
    vcmin(pairsP, leavesP, static_cast<uint8_t>(slots), 1, 1,
          static_cast<uint8_t>(edgeStride >> 4), Order_t::VALUE_INDEX);
    set_vector_mask(~0ULL, ~0ULL);
    SyncEv<HardEvent::V_S>(EVENT_ID5);

    auto *__restrict__ outVU16  = reinterpret_cast<__ubuf__ uint16_t *>(outV.GetPhyAddr());
    auto *__restrict__ outRPtr  = reinterpret_cast<__ubuf__ float *>(outR.GetPhyAddr());
    auto *__restrict__ pairsU16 = reinterpret_cast<__ubuf__ uint16_t *>(edgePairs.GetPhyAddr());
    for (uint32_t t = 0U; t < slots; ++t) {
        const uint32_t pos = reqU[t * 2U];
        const uint32_t row = reqU[t * 2U + 1U] + static_cast<uint32_t>(pairsU16[t * 2U + 1U]);
        const uint16_t vBits = pairsU16[t * 2U];
        const int32_t vKey = HalfKey(vBits);
        const int32_t curKey = HalfKey(outVU16[pos]);
        const uint32_t curR = static_cast<uint32_t>(static_cast<int32_t>(outRPtr[pos]));
        if (vKey < curKey || (vKey == curKey && row < curR)) {
            outVU16[pos] = vBits;
            outRPtr[pos] = static_cast<float>(static_cast<int32_t>(row));
        }
    }
    SyncEv<HardEvent::S_V>(EVENT_ID5);
    return 0U;
}

static __aicore__ __attribute__((noinline)) void SolveHalf(
    GM_ADDR src, GM_ADDR out, GM_ADDR argOut, uint32_t rows, uint32_t segments,
    uint32_t atomGroups, uint32_t atomPitch, uint32_t stGroups, uint32_t stStride,
    uint32_t emptySlot, uint32_t blkIdx, uint32_t blkNum, uint64_t cfgBits) {
    constexpr uint32_t kQBatch = 512U;
    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t shiftAtom = CfgShiftAtom(cfgBits);
    const uint32_t shiftSt = CfgShiftSt(cfgBits);
    const uint32_t ansBlkSegs = CfgAnsBlk(cfgBits);
    const uint32_t maxEdgeSlots = CfgMaxSlots(cfgBits);
    const uint32_t edgeStride = CfgEdgeStride(cfgBits);
    const uint32_t useIdx16 = CfgUseIdx16(cfgBits);
    const uint32_t metaMode = CfgMetaMode(cfgBits);

    const uint32_t stTableElems = emptySlot + 16U;
    const uint32_t qPad = AlignUp(segments, kQBatch);
    const uint32_t qChunks = qPad >> 9;
    const uint32_t subRatio = 1U << (shiftSt - shiftAtom);

    const uint32_t ubStValBytes = AlignUp(stTableElems * 2U, 512U);
    const uint32_t ubStIdxOff   = ubStValBytes;
    const uint32_t ubStIdxBytes = AlignUp(stTableElems * (useIdx16 ? 2U : 4U), 512U);
    const uint32_t ubFineValOff = ubStIdxOff + ubStIdxBytes;
    const uint32_t fineValB     = (subRatio > 1U) ? AlignUp(AlignUp(stGroups * subRatio, 64U) * 2U, 512U) : 0U;
    const uint32_t fineIdxB     = (subRatio > 1U) ? AlignUp(AlignUp(stGroups * subRatio, 64U) * (useIdx16 ? 2U : 4U), 512U) : 0U;
    const uint32_t ubFineIdxOff = ubFineValOff + fineValB;
    const uint32_t ubSlot0      = ubFineIdxOff + fineIdxB;

    const uint32_t slotHalfs0   = (cols == 64U) ? 256U : ((1U << shiftAtom) * cols);
    const uint32_t rawCoreBytes = maxEdgeSlots * slotHalfs0 * 2U;
    const uint32_t edgeRawBytes = AlignUp(rawCoreBytes + (cols == 32U ? 256U : 0U), 256U);
    const uint32_t edgeCount    = AlignUp(maxEdgeSlots * edgeStride, 128U);
    const uint32_t shiftMaskB   = useIdx16 ? 2048U : 5120U;

    const uint32_t sumValHalfs = cols * atomPitch;
    const uint32_t metaByteOff = useIdx16 ? (sumValHalfs * 4U) : (sumValHalfs * 6U);
    GM_ADDR metaBase = out + metaByteOff;
    auto ansHGm = GmOf<half>(argOut);
    auto ansFGm = GmOf<float>(argOut);

    const uint32_t ubShiftMask0 = ubSlot0 + kH16OffShiftM0;
    const uint32_t ubEdgeStep   = ubSlot0 + kH16OffEdgeStep;
    const uint32_t ubEdgeStepB  = ubSlot0 + kH16OffEdgeStepB;
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(UbAt<uint16_t>(ubSlot0 + kH16OffEdgeRaw).GetPhyAddr()),
               static_cast<uint16_t>(0x7C00U), static_cast<uint8_t>(edgeRawBytes >> 8), 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(ubShiftMask0).GetPhyAddr()),
               0xFFFFFFFFU, static_cast<uint8_t>(shiftMaskB >> 8), 1, 1, 8, 8);
    if (cols == 32U) {
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(UbAt<int32_t>(ubEdgeStepB).GetPhyAddr()),
                   static_cast<int32_t>(rawCoreBytes), static_cast<uint8_t>(edgeCount >> 6), 1, 1, 8, 8);
    } else {
        const uint32_t dstStepOff = (cols == 16U) ? ubEdgeStepB : ubEdgeStep;
        FillSeq(dstStepOff, edgeCount);
        const int32_t sh = (cols == 8U) ? 4 : 5;
        vshl(reinterpret_cast<__ubuf__ int32_t *>(UbAt<int32_t>(dstStepOff).GetPhyAddr()),
             reinterpret_cast<__ubuf__ int32_t *>(UbAt<int32_t>(dstStepOff).GetPhyAddr()),
             sh, static_cast<uint8_t>(edgeCount >> 6), 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
    SyncEv<HardEvent::V_S>();
    if (cols == 32U) {
        auto *__restrict__ sbP = reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(ubEdgeStepB).GetPhyAddr());
        #pragma unroll 1
        for (uint32_t s = 0U; s < maxEdgeSlots; ++s) {
            #pragma unroll 1
            for (uint32_t j = 0U; j < 4U; ++j) sbP[s * 16U + j] = (s * 4U + j) * 64U;
        }
    }
    auto *__restrict__ smP = reinterpret_cast<__ubuf__ uint32_t *>(UbAt<uint32_t>(ubShiftMask0).GetPhyAddr());
    smP[0] = 0xFFFFFFFEU;
    smP[128] = 0xFFFFFFFCU;
    smP[256] = 0xFFFFFFF0U;
    smP[384] = 0xFFFFFF00U;
    if (!useIdx16) {
        smP[512] = 0xFFFFFFFEU;
        smP[768] = 0xFFFFFFFCU;
        smP[1024] = 0xFFFFFFF0U;
    }
    SyncEv<HardEvent::S_V>();
    InitMaskAddr(ubSlot0 + kH16OffMaskAddr0, ubSlot0 + kH16OffMask0);
    InitMaskAddr(ubSlot0 + kH16OffMaskAddr0 + 256U, ubSlot0 + kH16OffMask0 + 256U);

    const uint32_t totalChunks = cols * qChunks;
    uint32_t flatBegin = blkIdx * totalChunks / blkNum;
    uint32_t flatEnd   = (blkIdx + 1U) * totalChunks / blkNum;
    // Balance column-straddling sparse-table rebuilds when cores:cols follows an 8:5 group ratio.
    if ((cols & 7U) == 0U && blkNum * 8U == cols * 5U && qChunks >= 5U && (qChunks % 5U) == 0U) {
        const uint32_t perCore = (qChunks / 5U) << 3U;
        const uint32_t grpSize = qChunks << 3U;
        const uint32_t grp = blkIdx / 5U;
        const uint32_t sub = blkIdx % 5U;
        const uint32_t nxt = sub + 1U;
        flatBegin = grp * grpSize + sub * perCore + (sub == 1U ? 1U : 0U) - (sub == 4U ? 1U : 0U);
        flatEnd   = grp * grpSize + nxt * perCore + (nxt == 1U ? 1U : 0U) - (nxt == 4U ? 1U : 0U);
    }
    const uint32_t firstCol = flatBegin / qChunks;
    const uint32_t stopCol  = (flatEnd + qChunks - 1U) / qChunks;

    SetFlag<HardEvent::S_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID7);

    auto *__restrict__ stValU16   = reinterpret_cast<__ubuf__ uint16_t *>(UbAt<uint16_t>(0U).GetPhyAddr());
    auto *__restrict__ stIdx16Ptr = reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(ubStIdxOff).GetPhyAddr());
    auto *__restrict__ stIdxFPtr  = reinterpret_cast<__ubuf__ float *>(UbAt<float>(ubStIdxOff).GetPhyAddr());
    auto *__restrict__ fineValU16 = reinterpret_cast<__ubuf__ uint16_t *>(UbAt<uint16_t>(ubFineValOff).GetPhyAddr());
    auto *__restrict__ fineI16Ptr = reinterpret_cast<__ubuf__ int16_t *>(UbAt<int16_t>(ubFineIdxOff).GetPhyAddr());
    auto *__restrict__ fineIFPtr  = reinterpret_cast<__ubuf__ float *>(UbAt<float>(ubFineIdxOff).GetPhyAddr());
    const uint64_t slot0Phy       = reinterpret_cast<uint64_t>(UbAt<uint8_t>(ubSlot0).GetPhyAddr());
    auto *__restrict__ edgeRawPtr = reinterpret_cast<__ubuf__ half *>(slot0Phy + kH16OffEdgeRaw);
    auto *__restrict__ reqU       = reinterpret_cast<__ubuf__ uint32_t *>(slot0Phy + kH16OffEdgeReq);
    auto *srcBasePtr              = reinterpret_cast<__gm__ half *>(src);
    const int32_t idxBias = useIdx16 ? 32768 : 0;
    const uint32_t edgeShift = (subRatio > 1U) ? shiftAtom : shiftSt;

    uint32_t curBuf = 0U;
    #pragma unroll 1
    for (uint32_t col = firstCol; col < stopCol; ++col) {
        const uint32_t chStart = (col == firstCol) ? (flatBegin - col * qChunks) : 0U;
        const uint32_t chStop  = MinU32(qChunks, flatEnd - col * qChunks);
        if (chStart >= chStop) continue;

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID7);

        if (cols == 16U || cols == 32U) {
            set_vector_mask(~0ULL, ~0ULL);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(UbAt<int32_t>(ubEdgeStep).GetPhyAddr()),
                  reinterpret_cast<__ubuf__ int32_t *>(UbAt<int32_t>(ubEdgeStepB).GetPhyAddr()),
                  static_cast<int32_t>(col * 2U), static_cast<uint8_t>(edgeCount >> 6), 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        BuildSparseTableHalf(out, col, rows, atomGroups, atomPitch, stGroups, stStride, emptySlot,
                             ubStIdxOff, ubFineValOff, ubFineIdxOff, ubSlot0, cfgBits);

        IssueRmqHalf(chStart, MinU32(kQBatch, segments - chStart * kQBatch), curBuf, metaBase,
                     ubStIdxOff, ubSlot0, metaMode);
        auto *srcColPtr = srcBasePtr + col;

        #pragma unroll 1
        for (uint32_t ch = chStart; ch < chStop; ++ch) {
            const uint32_t nextBuf = curBuf ^ 1U;
            if (ch + 1U < chStop) {
                IssueRmqHalf(ch + 1U, MinU32(kQBatch, segments - (ch + 1U) * kQBatch), nextBuf, metaBase,
                             ubStIdxOff, ubSlot0, metaMode);
            }

            const uint32_t first = ch * kQBatch;
            const uint32_t count = MinU32(kQBatch, segments - first);
            const uint32_t cPad  = (metaMode == 2U) ? AlignUp(count, 128U) : 512U;
            WaitFlag<HardEvent::V_S>(curBuf ? EVENT_ID1 : EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(curBuf ? EVENT_ID7 : EVENT_ID6);

            uint32_t edgeSlots = 0U;
            const uint32_t mOff = ubSlot0 + curBuf * kH16BufStride;
            const uint64_t mPhy = slot0Phy + curBuf * kH16BufStride;
            auto *__restrict__ maskPtr = reinterpret_cast<__ubuf__ uint64_t *>(slot0Phy + kH16OffMask0 + curBuf * 256U);
            auto *__restrict__ bS16P   = reinterpret_cast<__ubuf__ int16_t *>(mPhy);
            auto *__restrict__ eS16P   = reinterpret_cast<__ubuf__ int16_t *>(mPhy + 1024U);
            auto *__restrict__ bFP     = reinterpret_cast<__ubuf__ float *>(mPhy);
            auto *__restrict__ eFP     = reinterpret_cast<__ubuf__ float *>(mPhy + cPad * 4U);
            auto *__restrict__ outVU16 = reinterpret_cast<__ubuf__ uint16_t *>(mPhy + 8192U);
            auto *__restrict__ outRPtr = reinterpret_cast<__ubuf__ float *>(mPhy + 9216U);
            const uint32_t nWords = (count + 63U) >> 6;

            #pragma unroll 1
            for (uint32_t w = 0U; w < nWords; ++w) {
                uint64_t bits = maskPtr[w];
                if (w == nWords - 1U && (count & 63U)) {
                    bits &= (1ULL << (count & 63U)) - 1ULL;
                }
                while (bits) {
                    const uint32_t pos = (w << 6) + static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= bits - 1ULL;
                    const uint32_t b = (metaMode == 1U) ? static_cast<uint32_t>(static_cast<int32_t>(bS16P[pos]) + 32768)
                                                        : static_cast<uint32_t>(static_cast<int32_t>(bFP[pos]) + idxBias);
                    const uint32_t e = (metaMode == 1U) ? static_cast<uint32_t>(static_cast<int32_t>(eS16P[pos]) + 32768)
                                                        : static_cast<uint32_t>(static_cast<int32_t>(eFP[pos]) + idxBias);
                    const uint32_t left  = b >> shiftSt;
                    const uint32_t right = (e - 1U) >> shiftSt;
                    int32_t bestKey = 0x7FFFFFFF;
                    uint16_t bestBits = 0x7C00U;
                    uint32_t winner = rows;
                    if (left + 1U < right) {
                        const uint32_t lvl = Log2U32(right - left - 1U);
                        const uint32_t x = lvl * stStride + left + 1U;
                        const uint32_t y = lvl * stStride + right - (1U << lvl);
                        const uint16_t bx = stValU16[x], by = stValU16[y];
                        const int32_t kx = HalfKey(bx), ky = HalfKey(by);
                        const uint32_t pick = (ky < kx) ? y : x;
                        bestKey  = (ky < kx) ? ky : kx;
                        bestBits = (ky < kx) ? by : bx;
                        winner = useIdx16 ? static_cast<uint32_t>(static_cast<int32_t>(stIdx16Ptr[pick]) + 32768)
                                          : static_cast<uint32_t>(static_cast<int32_t>(stIdxFPtr[pick]));
                    }
                    uint32_t pending = 0U;
                    #pragma unroll 1
                    for (uint32_t side = 0U; side < (left == right ? 1U : 2U); ++side) {
                        const uint32_t grp = side ? right : left;
                        const uint16_t gb = stValU16[grp];
                        const int32_t gk = HalfKey(gb);
                        if (gk > bestKey || (gk == bestKey && (grp << shiftSt) >= winner)) continue;
                        const uint32_t gr = useIdx16 ? static_cast<uint32_t>(static_cast<int32_t>(stIdx16Ptr[grp]) + 32768)
                                                     : static_cast<uint32_t>(static_cast<int32_t>(stIdxFPtr[grp]));
                        if (gr >= b && gr < e) {
                            if (gk < bestKey || gr < winner) { bestKey = gk; bestBits = gb; winner = gr; }
                            continue;
                        }
                        if (subRatio > 1U) {
                            const uint32_t sStart = side ? (grp << shiftSt) : b;
                            const uint32_t sStop  = (side || left == right) ? e : ((grp + 1U) << shiftSt);
                            const uint32_t aFirst = sStart >> shiftAtom;
                            const uint32_t aLast  = (sStop - 1U) >> shiftAtom;
                            #pragma unroll 1
                            for (uint32_t a = aFirst; a <= aLast; ++a) {
                                const uint16_t ab = fineValU16[a];
                                const int32_t ak = HalfKey(ab);
                                if (ak > bestKey || (ak == bestKey && (a << shiftAtom) >= winner)) continue;
                                const uint32_t ar = useIdx16 ? static_cast<uint32_t>(static_cast<int32_t>(fineI16Ptr[a]) + 32768)
                                                             : static_cast<uint32_t>(static_cast<int32_t>(fineIFPtr[a]));
                                if (ar < b || ar >= e) {
                                    pending |= (a == (b >> shiftAtom)) ? 1U : 2U;
                                } else if (ak < bestKey || ar < winner) {
                                    bestKey = ak; bestBits = ab; winner = ar;
                                }
                            }
                        } else {
                            pending |= (1U << side);
                        }
                    }
                    outVU16[pos] = bestBits;
                    outRPtr[pos] = static_cast<float>(static_cast<int32_t>(winner));
                    if (pending) {
                        #pragma unroll 1
                        for (uint32_t s = 0U; s < 2U; ++s) {
                            if (!(pending & (1U << s))) continue;
                            const uint32_t eb = s ? (((e - 1U) >> edgeShift) << edgeShift) : b;
                            const uint32_t ee = s ? e : MinU32(e, ((b >> edgeShift) + 1U) << edgeShift);
                            if (edgeSlots == maxEdgeSlots) {
                                edgeSlots = FlushEdgesHalf(edgeSlots, curBuf, ubSlot0, cfgBits);
                            }
                            if (!edgeSlots) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                            auto *dstP = edgeRawPtr + edgeSlots * slotHalfs0;
                            if (cols == 8U) {
                                copy_gm_to_ubuf_align_b16((__ubuf__ void *)dstP,
                                                          (__gm__ void *)(srcColPtr + static_cast<uint64_t>(eb) * 8U),
                                                          0, 1, (8U * (ee - eb - 1U) + 1U) * 2U, 0, 0, 0, 0);
                            } else if (cols == 64U) {
                                copy_gm_to_ubuf_align_b16((__ubuf__ void *)dstP,
                                                          (__gm__ void *)(srcColPtr + static_cast<uint64_t>(eb) * 64U),
                                                          0, static_cast<uint16_t>(ee - eb), 2U, 0, 0, 126U, 0);
                            } else {
                                copy_gm_to_ubuf((__ubuf__ void *)dstP,
                                                (__gm__ void *)(srcBasePtr + static_cast<uint64_t>(eb) * cols),
                                                0, 1, static_cast<uint16_t>(((ee - eb) * cols) >> 4), 0, 0);
                            }
                            reqU[edgeSlots * 2U]      = pos;
                            reqU[edgeSlots * 2U + 1U] = eb;
                            ++edgeSlots;
                        }
                    }
                }
            }
            if (edgeSlots) {
                edgeSlots = FlushEdgesHalf(edgeSlots, curBuf, ubSlot0, cfgBits);
            }

            SetFlag<HardEvent::S_MTE2>(curBuf ? EVENT_ID3 : EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(curBuf ? EVENT_ID1 : EVENT_ID0);
            SyncEv<HardEvent::S_MTE3>(curBuf ? EVENT_ID3 : EVENT_ID2);

            auto outV = UbAt<half>(mOff + 8192U);
            auto outR = UbAt<float>(mOff + 9216U);

            #pragma unroll 1
            for (uint32_t sub = 0U; sub < count; sub += ansBlkSegs) {
                const uint32_t row0  = first + sub;
                const uint32_t valid = MinU32(ansBlkSegs, count - sub);
                const uint64_t blkByte = static_cast<uint64_t>(row0) * cols * 8U;
                const uint64_t rOffByte = AlignUp(valid * cols * 2U, 512U);
                CopyU2G(ansHGm[(blkByte >> 1) + static_cast<uint64_t>(col) * valid], outV[sub], valid);
                CopyU2G(ansFGm[((blkByte + rOffByte) >> 2) + static_cast<uint64_t>(col) * valid], outR[sub], valid);
            }

            SetFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
            SetFlag<HardEvent::MTE3_S>(curBuf ? EVENT_ID7 : EVENT_ID6);
            curBuf = nextBuf;
        }
    }
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
}

static __aicore__ __attribute__((noinline)) void StoreHalf(
    GM_ADDR out, GM_ADDR argOut, uint32_t segments, uint32_t blkIdx, uint32_t blkNum,
    uint64_t cfgBits) {
    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t ansBlkSegs = CfgAnsBlk(cfgBits);
    auto outGm  = GmOf<half>(out);
    auto argGm  = GmOf<int64_t>(argOut);
    auto ansHGm = GmOf<half>(argOut);
    auto ansFGm = GmOf<float>(argOut);

    const uint32_t nBlks = (segments + ansBlkSegs - 1U) / ansBlkSegs;
    const uint32_t inVB  = AlignUp(cols * ansBlkSegs * 2U, 512U);
    const uint32_t inRB  = AlignUp(cols * ansBlkSegs * 4U, 512U);
    auto inV = UbAt<half>(0U);
    auto inR = UbAt<float>(inVB);
    uint32_t off = inVB + inRB;

    const uint32_t subTile  = (cols >= 32U) ? 32U : 64U;
    const uint32_t outElems = subTile * cols;
    const uint32_t outH16B  = AlignUp(outElems * 2U, 512U);
    const uint32_t outF32B  = AlignUp(outElems * 4U, 512U);
    const uint32_t outI64B  = AlignUp(outElems * 8U, 512U);
    LocalTensor<half> trV[2]     = {UbAt<half>(off), UbAt<half>(off + outH16B)}; off += 2U * outH16B;
    auto trR                     = UbAt<float>(off); off += outF32B;
    LocalTensor<int64_t> wide[2] = {UbAt<int64_t>(off), UbAt<int64_t>(off + outI64B)}; off += 2U * outI64B;
    auto tOffF                   = UbAt<int32_t>(off); off += AlignUp(outElems * 4U, 256U);
    auto tOffH                   = UbAt<int32_t>(off);

    uint32_t cachedStride = 0U;
    SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
    uint32_t curBuf = 0U;
    if (cols >= 16U) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
    }

    #pragma unroll 1
    for (uint32_t bIdx = blkIdx; bIdx < nBlks; bIdx += blkNum) {
        const uint32_t row0  = bIdx * ansBlkSegs;
        const uint32_t valid = MinU32(ansBlkSegs, segments - row0);
        const uint64_t blkByte  = static_cast<uint64_t>(row0) * cols * 8U;
        const uint64_t rOffByte = AlignUp(valid * cols * 2U, 512U);

        CopyG2U(inV, ansHGm[blkByte >> 1], valid * cols);
        CopyG2U(inR, ansFGm[(blkByte + rOffByte) >> 2], valid * cols);
        SyncEv<HardEvent::MTE2_V>(EVENT_ID0);

        if (cols == 8U && cachedStride != valid) {
            if (cachedStride != 0U) SyncEv<HardEvent::V_S>(EVENT_ID2);
            auto *__restrict__ tFP = reinterpret_cast<__ubuf__ int32_t *>(tOffF.GetPhyAddr());
            auto *__restrict__ tHP = reinterpret_cast<__ubuf__ int32_t *>(tOffH.GetPhyAddr());
            for (uint32_t c = 0U; c < 8U; ++c) tFP[c] = static_cast<int32_t>(c * valid * 4U);
            SyncEv<HardEvent::S_V>(EVENT_ID2);
            #pragma unroll 1
            for (uint32_t step = 1U; step < 64U; step <<= 1U) {
                const uint32_t n = step * 8U;
                if (n < 64U) {
                    set_vector_mask(0ULL, (1ULL << n) - 1ULL);
                    vadds(tFP + n, tFP, static_cast<int32_t>(step * 4U), 1, 1, 1, 8, 8);
                } else {
                    set_vector_mask(~0ULL, ~0ULL);
                    vadds(tFP + n, tFP, static_cast<int32_t>(step * 4U), static_cast<uint8_t>(n >> 6), 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
            }
            set_vector_mask(~0ULL, ~0ULL);
            vshr(tHP, tFP, static_cast<int32_t>(1), 8, 1, 1, 8, 8, false);
            PipeBarrier<PIPE_V>();
            cachedStride = valid;
        }

        #pragma unroll 1
        for (uint32_t sub = 0U; sub < valid; sub += subTile) {
            const uint32_t curRows  = MinU32(subTile, valid - sub);
            const uint32_t curElems = curRows * cols;

            WaitFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
            if (cols >= 16U) {
                TransposeH16Dyn(trV[curBuf], inV[sub], cols, curRows, valid);
                TransposeF32DynAll(trR, inR[sub], cols, curRows, valid);
            } else {
                set_vector_mask(~0ULL, ~0ULL);
                vgather(reinterpret_cast<__ubuf__ uint16_t *>(trV[curBuf].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t *>(tOffH.GetPhyAddr()),
                        static_cast<uint32_t>(inV[sub].GetPhyAddr()), 8, static_cast<uint8_t>(curElems >> 7));
                vgather(reinterpret_cast<__ubuf__ uint32_t *>(trR.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t *>(tOffF.GetPhyAddr()),
                        static_cast<uint32_t>(inR[sub].GetPhyAddr()), 8, static_cast<uint8_t>(curElems >> 6));
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
            }
            PipeBarrier<PIPE_V>();
            vconv_f322s64r(reinterpret_cast<__ubuf__ int64_t *>(wide[curBuf].GetPhyAddr()),
                           reinterpret_cast<__ubuf__ float *>(trR.GetPhyAddr()),
                           static_cast<uint8_t>(curElems >> 5), 1, 1, 8, 4);

            SyncEv<HardEvent::V_MTE3>(curBuf ? EVENT_ID5 : EVENT_ID4);
            CopyU2G(outGm[static_cast<uint64_t>(row0 + sub) * cols], trV[curBuf], curElems);
            CopyU2G(argGm[static_cast<uint64_t>(row0 + sub) * cols], wide[curBuf], curElems);
            SetFlag<HardEvent::MTE3_V>(curBuf ? EVENT_ID7 : EVENT_ID6);
            curBuf ^= 1U;
        }
        SyncEv<HardEvent::V_MTE2>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
}

__aicore__ inline void DispatchTopBlockHalf(GM_ADDR src, GM_ADDR indptr, GM_ADDR out, GM_ADDR argOut,
                                            const SegmentMinCsrTilingData &t) {
    uint64_t cfgBits;
    if (t.cols == 64U) {
        cfgBits = PackRmqCfg(64U, 4U, 5U, 256U, 256U, 16U, 16U, 1U, 0U);
    } else if (t.cols == 32U) {
        cfgBits = PackRmqCfg(32U, 2U, 2U, 256U, 256U, 16U, 16U, 1U, 1U);
    } else if (t.cols == 16U) {
        cfgBits = PackRmqCfg(16U, 5U, 5U, 512U, 128U, 8U, 32U, 1U, 1U);
    } else {
        cfgBits = PackRmqCfg(8U, 7U, 7U, 2048U, 512U, 4U, 128U, 0U, 2U);
    }
    const uint32_t cols = CfgCols(cfgBits);
    const uint32_t shiftAtom = CfgShiftAtom(cfgBits);
    const uint32_t shiftSt = CfgShiftSt(cfgBits);
    const uint32_t tileRows = CfgTileRows(cfgBits);
    const uint32_t useIdx16 = CfgUseIdx16(cfgBits);
    const uint32_t metaMode = CfgMetaMode(cfgBits);

    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blkNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t atom = 1U << shiftAtom;
    const uint32_t stBlk = 1U << shiftSt;
    const uint32_t atomsPerTile = tileRows >> shiftAtom;
    const uint32_t atomGroups = (t.srcRows + atom - 1U) >> shiftAtom;
    const uint32_t atomPitch  = AlignUp(atomGroups, MaxU32(16U, atomsPerTile));
    const uint32_t stGroups   = (t.srcRows + stBlk - 1U) >> shiftSt;
    const uint32_t stStride   = AlignUp(stGroups, 128U);
    const uint32_t stLevels   = Log2U32(stGroups) + 1U;
    const uint32_t emptySlot  = stLevels * stStride;
    const uint32_t sumValHalfs = cols * atomPitch;
    const uint32_t metaByteOff = useIdx16 ? (sumValHalfs * 4U) : (sumValHalfs * 6U);
    const uint32_t srcTiles = (t.srcRows + tileRows - 1U) / tileRows;

    if (cols >= 32U) {
        PrepareSrcHalfRowTree(src, out, t.srcRows, atomPitch, blkIdx, blkNum, cols, shiftAtom);
    } else {
        PrepareSrcHalfTranspose(src, out, t.srcRows, atomPitch, blkIdx, blkNum,
                                cols, shiftAtom, tileRows, useIdx16 != 0U);
    }
    PipeBarrier<PIPE_ALL>();
    RunPrepareQueriesHalf(indptr, out + metaByteOff, t.srcRows, t.segments, shiftSt, stStride, emptySlot,
                          blkIdx, blkNum, srcTiles, useIdx16 != 0U, metaMode);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    SolveHalf(src, out, argOut, t.srcRows, t.segments, atomGroups, atomPitch, stGroups, stStride, emptySlot,
              blkIdx, blkNum, cfgBits);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    StoreHalf(out, argOut, t.segments, blkIdx, blkNum, cfgBits);
    set_vector_mask(~0ULL, ~0ULL);
}

}  // namespace segment_top_block
