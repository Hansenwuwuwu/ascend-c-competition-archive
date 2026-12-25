#pragma once
#include "kernel_operator.h"
#include "segment_min_csr_tiling.h"

namespace segment_ranges {
using namespace AscendC;

__aicore__ inline uint32_t Smaller(uint32_t left, uint32_t right) { return left < right ? left : right; }
__aicore__ inline uint32_t Round(uint32_t size, uint32_t align) { return (size + align - 1) & ~(align - 1); }
__aicore__ inline uint32_t Log(uint32_t value) { return 31U - __builtin_clz(value); }
template <typename T> __aicore__ inline LocalTensor<T> Local(uint32_t offset) {
    return LocalTensor<T>(TPosition::VECCALC, offset, (196608 - offset) / sizeof(T));
}
template <typename T> __aicore__ inline GlobalTensor<T> Global(GM_ADDR ptr) {
    GlobalTensor<T> view; view.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr)); return view;
}
template <HardEvent event> __aicore__ inline void Fence() { SetFlag<event>(EVENT_ID0); WaitFlag<event>(EVENT_ID0); }
template <typename T> __aicore__ inline void Read(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    if constexpr (sizeof(T) == 2U) {
        copy_gm_to_ubuf_align_b16((__ubuf__ void *)dst.GetPhyAddr(), (__gm__ void *)src.GetPhyAddr(),
                                  0, 1, count * 2U, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32((__ubuf__ void *)dst.GetPhyAddr(), (__gm__ void *)src.GetPhyAddr(),
                                  0, 1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0);
    }
}
template <typename T> __aicore__ inline void Write(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
    if constexpr (sizeof(T) == 2U) {
        copy_ubuf_to_gm_align_b16((__gm__ void *)dst.GetPhyAddr(), (__ubuf__ void *)src.GetPhyAddr(),
                                  0, 1, count * 2U, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32((__gm__ void *)dst.GetPhyAddr(), (__ubuf__ void *)src.GetPhyAddr(),
                                  0, 1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0);
    }
}
__aicore__ inline uint32_t Bounded(int64_t row, uint32_t limit) { return row <= 0 ? 0 : row < limit ? uint32_t(row) : limit; }

template <typename T>
__aicore__ inline void SingleRowTile(GM_ADDR src, GM_ADDR ptr, GM_ADDR out, GM_ADDR arg) {
    using Bits = typename Std::conditional<sizeof(T) == 4, uint32_t, uint16_t>::type;
    auto pointers = Local<int64_t>(0);
    auto input = Local<Bits>(256);
    auto outBuf = Local<uint32_t>(1024);
    auto argBuf = Local<uint32_t>(2048);
    auto outView = Global<Bits>(out);
    auto argView = Global<int64_t>(arg);
    Read(pointers, Global<int64_t>(ptr), 9);
    if constexpr (sizeof(T) == 4) {
        DataCopy(input, Global<Bits>(src), 8);
    } else {
        Read(input, Global<Bits>(src), 8);
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    SetMaskNorm();
    Duplicate(outBuf, 0U, 64);
    set_vector_mask(0, 0x5555555555555555ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(argBuf.GetPhyAddr()), 1U, 2, 1, 0, 8, 0);
    set_vector_mask(0, 0xaaaaaaaaaaaaaaaaULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(argBuf.GetPhyAddr()), 0U, 2, 1, 0, 8, 0);
    set_vector_mask(~0ULL, ~0ULL);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    uint32_t active = 0;
    int64_t begin = pointers.GetValue(0);
    #pragma unroll
    for (uint32_t seg = 0; seg < 8; ++seg) {
        int64_t end = pointers.GetValue(seg + 1);
        active |= uint32_t(begin <= 0 && end >= 1) << seg;
        begin = end;
    }
    if (active) {
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 4) {
            auto outBits = outBuf.template ReinterpretCast<Bits>();
            while (active) {
                uint32_t seg = __builtin_ctz(active);
                active &= active - 1;
                DataCopy(outBits[seg * 8], input, 8);
                Duplicate(argBuf[seg * 16], 0U, 16);
            }
            Fence<HardEvent::V_MTE3>();
        } else {
            Fence<HardEvent::V_S>();
            auto outBits = outBuf.template ReinterpretCast<Bits>();
            auto arg64 = argBuf.template ReinterpretCast<int64_t>();
            while (active) {
                uint32_t seg = __builtin_ctz(active);
                active &= active - 1;
                for (uint32_t c = 0; c < 8; ++c) {
                    outBits.SetValue(seg * 8 + c, input.GetValue(c));
                    arg64.SetValue(seg * 8 + c, 0LL);
                }
            }
            Fence<HardEvent::S_MTE3>();
        }
    } else {
        Fence<HardEvent::V_MTE3>();
    }
    DataCopy(outView, outBuf.template ReinterpretCast<Bits>(), 64);
    DataCopy(argView, argBuf.template ReinterpretCast<int64_t>(), 64);
}

__aicore__ inline void TinyRow1Half(GM_ADDR src, GM_ADDR ptr, GM_ADDR out, GM_ADDR arg,
                                    const SegmentMinCsrTilingData &tile) {
    const uint32_t segs = tile.segments;
    const uint32_t cols = tile.cols;
    const uint32_t total = segs * cols;
    auto pointers = Local<int64_t>(0);
    auto input = Local<uint16_t>(256);
    auto outBuf = Local<uint32_t>(1024);
    auto argBuf = Local<uint32_t>(2048);
    Read(pointers, Global<int64_t>(ptr), segs + 1U);
    copy_gm_to_ubuf((__ubuf__ void *)input.GetPhyAddr(), (__gm__ void *)src,
                    0, 1, static_cast<uint16_t>((cols * 2U) >> 5), 0, 0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(outBuf.GetPhyAddr()), 0U,
               static_cast<uint8_t>(((total >> 1) + 63U) >> 6), 1, 1, 8, 8);
    const uint8_t rep = static_cast<uint8_t>((2U * total + 63U) >> 6);
    set_vector_mask(0, 0x5555555555555555ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(argBuf.GetPhyAddr()), 1U, rep, 1, 0, 8, 0);
    set_vector_mask(0, 0xaaaaaaaaaaaaaaaaULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(argBuf.GetPhyAddr()), 0U, rep, 1, 0, 8, 0);
    set_vector_mask(~0ULL, ~0ULL);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    auto *__restrict__ ptrP = reinterpret_cast<__ubuf__ int64_t *>(pointers.GetPhyAddr());
    uint32_t active = 0U;
    int64_t begin = ptrP[0];
    #pragma unroll 1
    for (uint32_t seg = 0U; seg < segs; ++seg) {
        int64_t end = ptrP[seg + 1U];
        active |= uint32_t(begin <= 0 && end >= 1) << seg;
        begin = end;
    }
    if (active) {
        PipeBarrier<PIPE_V>();
        auto *__restrict__ inH  = reinterpret_cast<__ubuf__ half *>(input.GetPhyAddr());
        auto *__restrict__ outH = reinterpret_cast<__ubuf__ half *>(outBuf.GetPhyAddr());
        auto *__restrict__ argU = reinterpret_cast<__ubuf__ uint32_t *>(argBuf.GetPhyAddr());
        while (active) {
            uint32_t seg = __builtin_ctz(active);
            active &= active - 1U;
            set_vector_mask(0ULL, (cols >= 64U) ? ~0ULL : ((1ULL << cols) - 1ULL));
            vadds(outH + seg * cols, inH, half(0), 1, 1, 1, 8, 8);
            set_vector_mask(~0ULL, ~0ULL);
            vector_dup(argU + seg * cols * 2U, 0U, static_cast<uint8_t>((cols * 2U) >> 6), 1, 1, 8, 8);
        }
    }
    Fence<HardEvent::V_MTE3>();
    copy_ubuf_to_gm((__gm__ void *)out, (__ubuf__ void *)outBuf.GetPhyAddr(),
                    0, 1, static_cast<uint16_t>((total * 2U) >> 5), 0, 0);
    copy_ubuf_to_gm((__gm__ void *)arg, (__ubuf__ void *)argBuf.GetPhyAddr(),
                    0, 1, static_cast<uint16_t>((total * 8U) >> 5), 0, 0);
}

__aicore__ inline void MakeMask128(uint32_t lo, uint32_t hi, uint64_t &mHi, uint64_t &mLo) {
    const uint64_t loA = (lo >= 64U) ? 0ULL : (~0ULL << lo);
    const uint64_t loB = (hi >= 64U) ? ~0ULL : ((1ULL << hi) - 1ULL);
    mLo = loA & loB;
    const uint64_t hiA = (lo <= 64U) ? ~0ULL : (~0ULL << (lo - 64U));
    const uint64_t hiB = (hi <= 64U) ? 0ULL : ((hi == 128U) ? ~0ULL : ((1ULL << (hi - 64U)) - 1ULL));
    mHi = hiA & hiB;
}

static __aicore__ __attribute__((noinline)) void NarrowK1Half(GM_ADDR src, GM_ADDR ptr, GM_ADDR out, GM_ADDR arg,
                                                              const SegmentMinCsrTilingData &tile) {
    const uint32_t rows = tile.srcRows;
    const uint32_t segs = tile.segments;
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blkNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t segBegin = (blkIdx * segs) / blkNum;
    const uint32_t segEnd = ((blkIdx + 1U) * segs) / blkNum;
    if (segBegin >= segEnd) return;
    const uint32_t mySegs = segEnd - segBegin;

    const uint32_t gCount = (rows + 127U) >> 7; // <= 64 for rows <= 8192
    const uint32_t padRows = gCount << 7;

    auto srcH      = Local<half>(0U);         // 16640 B (<= 8192 halfs + pad)
    auto ptrRaw    = Local<int64_t>(16640U);  // 16640 B (<= 2049 int64s)
    auto blkPairs  = Local<half>(33280U);     // 512 B
    auto blkVal    = Local<half>(33792U);     // 256 B
    auto blkIdxBuf = Local<uint16_t>(34048U); // 256 B
    auto tmp0      = Local<half>(34304U);     // 2048 B (64 * 16 halfs)
    auto tmp1      = Local<half>(36352U);     // 2048 B
    auto tmp2      = Local<half>(38400U);     // 2048 B
    auto p0        = Local<uint32_t>(40448U); // 256 B (64 u32 pairs)
    auto p1        = Local<uint32_t>(40704U); // 256 B
    auto p2        = Local<uint32_t>(40960U); // 256 B
    auto val0      = Local<half>(41216U);     // 384 B (3 * 64 halfs contiguous!)
    auto idx0      = Local<int16_t>(41728U);  // 384 B (3 * 64 int16s contiguous!)
    auto baseL     = Local<int16_t>(42240U);  // 256 B
    auto baseR     = Local<int16_t>(42496U);  // 256 B
    auto off32     = Local<uint32_t>(42752U); // 256 B
    auto mgOff     = Local<uint32_t>(43008U); // 512 B
    auto midSub    = Local<int16_t>(43520U);  // 256 B
    auto mLt       = Local<uint8_t>(43776U);  // 256 B
    auto emptyMask = Local<uint8_t>(44032U);  // 256 B
    auto mAddr     = Local<uint32_t>(44288U); // 256 B
    auto zeroH     = Local<half>(44544U);     // 256 B
    auto rowsS16   = Local<int16_t>(44800U);  // 256 B
    auto idxF      = Local<float>(45056U);    // 256 B
    auto outArg    = Local<int64_t>(45312U);  // 512 B

    Read(srcH, Global<half>(src), rows);
    Read(ptrRaw, Global<int64_t>(ptr)[segBegin], mySegs + 1U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    auto *__restrict__ off32P  = reinterpret_cast<__ubuf__ int32_t *>(off32.GetPhyAddr());
    auto *__restrict__ mAddr64 = reinterpret_cast<__ubuf__ uint64_t *>(mAddr.GetPhyAddr());
    auto *__restrict__ mAddrP  = reinterpret_cast<__ubuf__ uint32_t *>(mAddr.GetPhyAddr());
    mAddr64[0] = static_cast<uint64_t>(mLt.GetPhyAddr());       mAddr64[1] = 0ULL;
    mAddr64[4] = static_cast<uint64_t>(emptyMask.GetPhyAddr()); mAddr64[5] = 0ULL;
    for (uint32_t i = 0U; i < 8U; ++i) off32P[i] = static_cast<int32_t>(i << 5);

    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    auto *__restrict__ srcU16 = reinterpret_cast<__ubuf__ uint16_t *>(srcH.GetPhyAddr());
    for (uint32_t i = rows; i < padRows; ++i) srcU16[i] = 0x7C00U;
    Fence<HardEvent::S_V>();

    set_vector_mask(0ULL, 0xFFULL);
    vadds(off32P + 8U,  off32P, 256, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(off32P + 16U, off32P, 512, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadds(off32P + 32U, off32P, 1024, 1, 1, 1, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(mgOff.GetPhyAddr()) + 64U, 0U, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ half *>(zeroH.GetPhyAddr()), half(0), 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ int16_t *>(rowsS16.GetPhyAddr()), static_cast<int16_t>(rows), 1, 1, 1, 8, 8);

    auto *__restrict__ srcP    = reinterpret_cast<__ubuf__ half *>(srcH.GetPhyAddr());
    auto *__restrict__ bPairP  = reinterpret_cast<__ubuf__ half *>(blkPairs.GetPhyAddr());
    auto *__restrict__ bValP   = reinterpret_cast<__ubuf__ half *>(blkVal.GetPhyAddr());
    auto *__restrict__ tmp0P   = reinterpret_cast<__ubuf__ half *>(tmp0.GetPhyAddr());
    auto *__restrict__ tmp1P   = reinterpret_cast<__ubuf__ half *>(tmp1.GetPhyAddr());
    auto *__restrict__ tmp2P   = reinterpret_cast<__ubuf__ half *>(tmp2.GetPhyAddr());
    auto *__restrict__ baseLP  = reinterpret_cast<__ubuf__ int16_t *>(baseL.GetPhyAddr());
    auto *__restrict__ baseRP  = reinterpret_cast<__ubuf__ int16_t *>(baseR.GetPhyAddr());
    auto *__restrict__ ptrU64  = reinterpret_cast<__ubuf__ int64_t *>(ptrRaw.GetPhyAddr());
    auto *__restrict__ em64    = reinterpret_cast<__ubuf__ uint64_t *>(emptyMask.GetPhyAddr());

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    vadds(srcP, srcP, half(0), static_cast<uint8_t>(gCount), 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vcmin(bPairP, srcP, static_cast<uint8_t>(gCount), 1, 1, 8, Order_t::VALUE_INDEX);
    PipeBarrier<PIPE_V>();
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(bValP), reinterpret_cast<__ubuf__ uint16_t *>(bPairP),
              reinterpret_cast<__ubuf__ uint16_t *>(bPairP), 1, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(blkIdxBuf.GetPhyAddr()), reinterpret_cast<__ubuf__ uint16_t *>(bPairP),
              reinterpret_cast<__ubuf__ uint16_t *>(bPairP), 1, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();

    const uint32_t tmp0Base = static_cast<uint32_t>(tmp0.GetPhyAddr());
    const uint32_t tmp1Base = static_cast<uint32_t>(tmp1.GetPhyAddr());
    const uint32_t tmp2Base = static_cast<uint32_t>(tmp2.GetPhyAddr());
    const uint32_t bIdxBase = static_cast<uint32_t>(blkIdxBuf.GetPhyAddr());
    auto *__restrict__ off32U  = reinterpret_cast<__ubuf__ uint32_t *>(off32.GetPhyAddr());
    auto *__restrict__ p0U32   = reinterpret_cast<__ubuf__ uint32_t *>(p0.GetPhyAddr());
    auto *__restrict__ p1U32   = reinterpret_cast<__ubuf__ uint32_t *>(p1.GetPhyAddr());
    auto *__restrict__ p2U32   = reinterpret_cast<__ubuf__ uint32_t *>(p2.GetPhyAddr());
    auto *__restrict__ v0P     = reinterpret_cast<__ubuf__ half *>(val0.GetPhyAddr());
    auto *__restrict__ v1P     = v0P + 64U;
    auto *__restrict__ v2P     = v0P + 128U;
    auto *__restrict__ i0P     = reinterpret_cast<__ubuf__ int16_t *>(idx0.GetPhyAddr());
    auto *__restrict__ i1P     = i0P + 64U;
    auto *__restrict__ i2P     = i0P + 128U;
    auto *__restrict__ mgOffP  = reinterpret_cast<__ubuf__ int32_t *>(mgOff.GetPhyAddr());
    auto *__restrict__ midSubP = reinterpret_cast<__ubuf__ int16_t *>(midSub.GetPhyAddr());

    constexpr uint32_t kBatch = 64U;
    #pragma unroll 1
    for (uint32_t first = 0U; first < mySegs; first += kBatch) {
        const uint32_t count = Smaller(kBatch, mySegs - first);
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(tmp0P), 0x00007C00U, 24, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        uint64_t emMask = 0ULL;
        uint32_t cur = Bounded(ptrU64[first], rows);
        #pragma unroll 1
        for (uint32_t s = 0U; s < count; ++s) {
            const uint32_t b = cur;
            const uint32_t e = Bounded(ptrU64[first + s + 1U], rows);
            cur = e;
            if (b >= e) {
                emMask |= (1ULL << s);
                continue;
            }
            const uint32_t l = b >> 7;
            const uint32_t r = (e - 1U) >> 7;
            baseLP[s] = static_cast<int16_t>(l << 7);
            baseRP[s] = static_cast<int16_t>(r << 7);

            const uint32_t lo = b & 127U;
            const uint32_t hi = (l == r) ? (((e - 1U) & 127U) + 1U) : 128U;
            uint64_t mHi, mLo;
            MakeMask128(lo, hi, mHi, mLo);
            set_vector_mask(mHi, mLo);
            vcmin(tmp0P + (s << 4), srcP + (l << 7), 1, 1, 1, 8, Order_t::VALUE_INDEX);

            if (l + 1U < r) {
                set_vector_mask(0ULL, ((1ULL << r) - 1ULL) & (~0ULL << (l + 1U)));
                vcmin(tmp1P + (s << 4), bValP, 1, 1, 1, 8, Order_t::VALUE_INDEX);
            }
            if (r > l) {
                const uint32_t rHiN = ((e - 1U) & 127U) + 1U;
                const uint64_t rLo = (rHiN >= 64U) ? ~0ULL : ((1ULL << rHiN) - 1ULL);
                const uint64_t rHi = (rHiN > 64U) ? ((rHiN == 128U) ? ~0ULL : ((1ULL << (rHiN - 64U)) - 1ULL)) : 0ULL;
                set_vector_mask(rHi, rLo);
                vcmin(tmp2P + (s << 4), srcP + (r << 7), 1, 1, 1, 8, Order_t::VALUE_INDEX);
            }
        }
        em64[0] = emMask;
        Fence<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();

        set_vector_mask(~0ULL, ~0ULL);
        vgather(p0U32, off32U, tmp0Base, 8, 1);
        vgather(p1U32, off32U, tmp1Base, 8, 1);
        vgather(p2U32, off32U, tmp2Base, 8, 1);
        PipeBarrier<PIPE_V>();

        auto *__restrict__ p0H = reinterpret_cast<__ubuf__ uint16_t *>(p0U32);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(v0P), p0H, p0H, 3, 1, 1, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(i0P), p0H, p0H, 3, 1, 2, 8, 0);
        vshr(mgOffP, reinterpret_cast<__ubuf__ int32_t *>(p1U32), 16, 1, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();

        vshl(mgOffP, mgOffP, 1, 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vgather(reinterpret_cast<__ubuf__ uint16_t *>(midSubP),
                reinterpret_cast<__ubuf__ uint32_t *>(mgOffP), bIdxBase, 8, 1);
        set_vector_mask(0ULL, ~0ULL);
        vshl(i1P, i1P, 7, 1, 1, 1, 8, 8);
        vadd(i0P, i0P, baseLP, 1, 1, 1, 1, 8, 8, 8);
        vadd(i2P, i2P, baseRP, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(i1P, i1P, midSubP, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // Merge 0 vs 1, then (0,1) vs 2 (ties strictly favor left!)
        vcmpv_lt(reinterpret_cast<__ubuf__ uint8_t *>(mLt.GetPhyAddr()), v1P, v0P, 1, 1, 1, 1, 8, 8, 8);
        vmin(v0P, v0P, v1P, 1, 1, 1, 1, 8, 8, 8);
        set_cmpmask(mAddrP);
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ half *>(i0P), reinterpret_cast<__ubuf__ half *>(i1P),
             reinterpret_cast<__ubuf__ half *>(i0P), 1, 1, 1, 1, 8, 8, 8, 2);
        PipeBarrier<PIPE_V>();

        vcmpv_lt(reinterpret_cast<__ubuf__ uint8_t *>(mLt.GetPhyAddr()), v2P, v0P, 1, 1, 1, 1, 8, 8, 8);
        vmin(v0P, v0P, v2P, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ half *>(i0P), reinterpret_cast<__ubuf__ half *>(i2P),
             reinterpret_cast<__ubuf__ half *>(i0P), 1, 1, 1, 1, 8, 8, 8, 2);
        PipeBarrier<PIPE_V>();

        if (emMask != 0ULL) {
            set_cmpmask(mAddrP + 8U);
            PipeBarrier<PIPE_V>();
            vsel(v0P, reinterpret_cast<__ubuf__ half *>(zeroH.GetPhyAddr()), v0P, 1, 1, 1, 1, 8, 8, 8, 2);
            vsel(reinterpret_cast<__ubuf__ half *>(i0P), reinterpret_cast<__ubuf__ half *>(rowsS16.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ half *>(i0P), 1, 1, 1, 1, 8, 8, 8, 2);
            PipeBarrier<PIPE_V>();
        }

        vconv_s162f32(reinterpret_cast<__ubuf__ float *>(idxF.GetPhyAddr()), i0P, 1, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f322s64r(reinterpret_cast<__ubuf__ int64_t *>(outArg.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float *>(idxF.GetPhyAddr()),
                       static_cast<uint8_t>((count + 31U) >> 5), 1, 1, 8, 4);
        Fence<HardEvent::V_MTE3>();
        Write(Global<half>(out)[segBegin + first], val0, count);
        Write(Global<int64_t>(arg)[segBegin + first], outArg, count);
        if (first + kBatch < mySegs) {
            Fence<HardEvent::MTE3_V>();
            Fence<HardEvent::S_V>();
        }
    }
    set_vector_mask(~0ULL, ~0ULL);
}

template <typename T>
__aicore__ inline void CopyG2URaw(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t elems) {
    copy_gm_to_ubuf((__ubuf__ void *)dst.GetPhyAddr(), (__gm__ void *)src.GetPhyAddr(),
                    0, 1, static_cast<uint16_t>((elems * sizeof(T)) >> 5), 0, 0);
}
template <typename T>
__aicore__ inline void CopyU2GRaw(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t elems) {
    copy_ubuf_to_gm((__gm__ void *)dst.GetPhyAddr(), (__ubuf__ void *)src.GetPhyAddr(),
                    0, 1, static_cast<uint16_t>((elems * sizeof(T)) >> 5), 0, 0);
}

static __aicore__ __attribute__((noinline)) void FewN64IssueLoad(
    GlobalTensor<half> srcGm, LocalTensor<half> dst,
    uint32_t r0, uint32_t myE, uint32_t bufId) {
    constexpr uint32_t kAccRows = 16U;
    WaitFlag<HardEvent::V_MTE2>(bufId ? EVENT_ID3 : EVENT_ID2);
    const uint32_t vRows = Smaller(kAccRows, myE - r0);
    if (vRows < kAccRows) {
        auto *__restrict__ p = reinterpret_cast<__ubuf__ uint16_t *>(dst[vRows * 64U].GetPhyAddr());
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(p, static_cast<uint16_t>(0x7C00U), static_cast<uint8_t>(kAccRows - vRows), 1, 1, 4, 8);
        set_vector_mask(~0ULL, ~0ULL);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    }
    CopyG2URaw(dst, srcGm[static_cast<uint64_t>(r0) * 64U], vRows * 64U);
    SetFlag<HardEvent::MTE2_V>(bufId ? EVENT_ID1 : EVENT_ID0);
}

static __aicore__ __attribute__((noinline)) void FewN64FoldRows(
    __ubuf__ float *fVP, __ubuf__ float *fIP, uint32_t foldRows,
    __ubuf__ uint8_t *mLtP, __ubuf__ uint16_t *mEq16P, __ubuf__ uint16_t *mIx16P,
    __ubuf__ uint32_t *mAddrP) {
    auto *__restrict__ mLt16P = reinterpret_cast<__ubuf__ uint16_t *>(mLtP);
    set_vector_mask(~0ULL, ~0ULL);
    #pragma unroll 1
    for (uint32_t h = foldRows >> 1; h > 0U; h >>= 1U) {
        const uint32_t fLen = h * 64U;
        const uint8_t rep64 = static_cast<uint8_t>(h);
        auto *__restrict__ vHi = fVP + fLen;
        auto *__restrict__ iHi = fIP + fLen;
        vcmpv_lt(mLtP, vHi, fVP, rep64, 1, 1, 1, 8, 8, 8);
        vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t *>(mEq16P), vHi, fVP, rep64, 1, 1, 1, 8, 8, 8);
        vcmpv_lt(reinterpret_cast<__ubuf__ uint8_t *>(mIx16P), iHi, fIP, rep64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vand(mEq16P, mEq16P, mIx16P, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vor(mLt16P, mLt16P, mEq16P, 1, 1, 1, 1, 8, 8, 8);
        set_cmpmask(mAddrP);
        PipeBarrier<PIPE_V>();
        vsel(fVP, vHi, fVP, rep64, 1, 1, 1, 8, 8, 8, 2);
        vsel(fIP, iHi, fIP, rep64, 1, 1, 1, 8, 8, 8, 2);
        PipeBarrier<PIPE_V>();
    }
    vadds(fVP, fVP, 0.0f, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
}

static __aicore__ __attribute__((noinline)) void FewN64Half(GM_ADDR src, GM_ADDR ptr, GM_ADDR out, GM_ADDR arg,
                                                            const SegmentMinCsrTilingData &tile) {
    const uint32_t rows = tile.srcRows;
    const uint32_t segs = tile.segments;
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blkNum = static_cast<uint32_t>(GetBlockNum());

    auto ptrBuf = Local<int64_t>(94976U);
    auto metaUB = Local<uint32_t>(95488U);
    Read(ptrBuf, Global<int64_t>(ptr), segs + 1U);
    Fence<HardEvent::MTE2_S>();

    auto *__restrict__ ptrU64 = reinterpret_cast<__ubuf__ int64_t *>(ptrBuf.GetPhyAddr());
    auto *__restrict__ segB   = reinterpret_cast<__ubuf__ uint32_t *>(metaUB.GetPhyAddr());
    auto *__restrict__ segE   = segB + 16U;
    auto *__restrict__ segLen = segB + 32U;
    auto *__restrict__ segC   = segB + 48U;
    uint32_t totalRows = 0U, activeCnt = 0U, onlySeg = 0U, onlyB = 0U, onlyLen = 0U;
    uint32_t curP = Bounded(ptrU64[0], rows);
    #pragma unroll 1
    for (uint32_t s = 0U; s < segs; ++s) {
        const uint32_t b = curP;
        const uint32_t e = Bounded(ptrU64[s + 1U], rows);
        curP = e;
        const uint32_t len = (b < e) ? (e - b) : 0U;
        segB[s] = b;
        segE[s] = e;
        segLen[s] = len;
        segC[s] = (len > 0U) ? 1U : 0U;
        if (len > 0U) {
            onlySeg = s; onlyB = b; onlyLen = len;
            totalRows += len;
            ++activeCnt;
        }
    }

    uint32_t mySeg = segs, myB = 0U, myE = 0U;
    if (activeCnt == 1U) {
        segC[onlySeg] = blkNum;
        mySeg = onlySeg;
        myB = onlyB + (onlyLen * blkIdx) / blkNum;
        myE = onlyB + (onlyLen * (blkIdx + 1U)) / blkNum;
    } else if (activeCnt > 1U) {
        uint32_t remCores = (blkNum > activeCnt) ? (blkNum - activeCnt) : 0U;
        #pragma unroll 1
        while (remCores > 0U) {
            uint32_t bestS = 0U, bestScore = 0U;
            #pragma unroll 1
            for (uint32_t s = 0U; s < segs; ++s) {
                const uint32_t sc = segC[s];
                if (sc > 0U) {
                    const uint32_t score = (segLen[s] + sc - 1U) / sc;
                    if (score > bestScore) { bestScore = score; bestS = s; }
                }
            }
            ++segC[bestS];
            --remCores;
        }
        uint32_t curCore = 0U;
        #pragma unroll 1
        for (uint32_t s = 0U; s < segs; ++s) {
            const uint32_t sc = segC[s];
            if (sc == 0U) continue;
            if (blkIdx >= curCore && blkIdx < curCore + sc) {
                mySeg = s;
                const uint32_t sub = blkIdx - curCore;
                myB = segB[s] + (segLen[s] * sub) / sc;
                myE = segB[s] + (segLen[s] * (sub + 1U)) / sc;
                break;
            }
            curCore += sc;
        }
    }

    constexpr uint32_t kAccRows = 16U;
    LocalTensor<half> inBuf[2] = {Local<half>(0U), Local<half>(2048U)};
    auto bestV   = Local<half>(4096U);     // 2048 B
    auto bestI   = Local<int16_t>(6144U);  // 2048 B
    auto curI    = Local<int16_t>(8192U);  // 2048 B
    auto foldV   = Local<float>(10240U);   // 8192 B
    auto foldI   = Local<float>(18432U);   // 8192 B
    auto mLt     = Local<uint8_t>(26624U); // 256 B
    auto mEq     = Local<uint8_t>(26880U); // 256 B
    auto mIdx    = Local<uint8_t>(27136U); // 256 B
    auto mAddr   = Local<uint32_t>(27392U);// 256 B
    auto slotOut = Local<uint16_t>(27648U);// 256 B

    auto *__restrict__ mAddrP = reinterpret_cast<__ubuf__ uint32_t *>(mAddr.GetPhyAddr());
    const uint32_t mLtPhy = static_cast<uint32_t>(mLt.GetPhyAddr());
    for (uint32_t i = 0U; i < 8U; ++i) mAddrP[i] = mLtPhy;
    Fence<HardEvent::S_V>();
    set_vector_mask(~0ULL, ~0ULL);

    auto *__restrict__ mLtP   = reinterpret_cast<__ubuf__ uint8_t *>(mLt.GetPhyAddr());
    auto *__restrict__ mEq16P = reinterpret_cast<__ubuf__ uint16_t *>(mEq.GetPhyAddr());
    auto *__restrict__ mIx16P = reinterpret_cast<__ubuf__ uint16_t *>(mIdx.GetPhyAddr());
    auto *__restrict__ fVP    = reinterpret_cast<__ubuf__ float *>(foldV.GetPhyAddr());
    auto *__restrict__ fIP    = reinterpret_cast<__ubuf__ float *>(foldI.GetPhyAddr());

    const uint32_t capArg = 2U * segs;

    if (mySeg < segs && myB < myE) {
        auto srcGm = Global<half>(src);
        const uint32_t totalMy = myE - myB;
        const uint32_t nTiles = (totalMy + kAccRows - 1U) >> 4;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        FewN64IssueLoad(srcGm, inBuf[0U], myB, myE, 0U);

        auto *__restrict__ bestVP = reinterpret_cast<__ubuf__ half *>(bestV.GetPhyAddr());
        auto *__restrict__ bestIP = reinterpret_cast<__ubuf__ int16_t *>(bestI.GetPhyAddr());
        auto *__restrict__ curIP  = reinterpret_cast<__ubuf__ int16_t *>(curI.GetPhyAddr());

        set_vector_mask(0ULL, ~0ULL);
        vector_dup(curIP, static_cast<int16_t>(myB), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(curIP + 64U, curIP, static_cast<int16_t>(1), 1, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(~0ULL, ~0ULL);
        #pragma unroll 1
        for (uint32_t r = 2U; r < 16U; r <<= 1U) {
            vadds(curIP + (r << 6), curIP, static_cast<int16_t>(r), static_cast<uint8_t>(r >> 1), 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }

        uint32_t curBuf = 0U;
        #pragma unroll 1
        for (uint32_t t = 0U; t < nTiles; ++t) {
            const uint32_t nextBuf = curBuf ^ 1U;
            if (t + 1U < nTiles) {
                FewN64IssueLoad(srcGm, inBuf[nextBuf], myB + ((t + 1U) << 4), myE, nextBuf);
            }
            WaitFlag<HardEvent::MTE2_V>(curBuf ? EVENT_ID1 : EVENT_ID0);
            auto *__restrict__ inP = reinterpret_cast<__ubuf__ half *>(inBuf[curBuf].GetPhyAddr());
            if (t == 0U) {
                vadds(bestVP, inP, half(0), 8, 1, 1, 8, 8);
                vadds(bestIP, curIP, static_cast<int16_t>(0), 8, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
            } else {
                vadds(curIP, curIP, static_cast<int16_t>(kAccRows), 8, 1, 1, 8, 8);
                vcmpv_lt(mLtP, inP, bestVP, 8, 1, 1, 1, 8, 8, 8);
                vmin(bestVP, bestVP, inP, 8, 1, 1, 1, 8, 8, 8);
                set_cmpmask(mAddrP);
                PipeBarrier<PIPE_V>();
                vsel(reinterpret_cast<__ubuf__ half *>(bestIP),
                     reinterpret_cast<__ubuf__ half *>(curIP),
                     reinterpret_cast<__ubuf__ half *>(bestIP), 8, 1, 1, 1, 8, 8, 8, 2);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE2>(curBuf ? EVENT_ID3 : EVENT_ID2);
            curBuf = nextBuf;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);

        const uint32_t activeAccRows = Smaller(kAccRows, totalMy);
        uint32_t foldRows = 1U;
        while (foldRows < activeAccRows) foldRows <<= 1U;
        vconv_f162f32(fVP, bestVP, static_cast<uint8_t>(foldRows), 1, 1, 8, 4);
        vconv_s162f32(fIP, bestIP, static_cast<uint8_t>(foldRows), 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        FewN64FoldRows(fVP, fIP, foldRows, mLtP, mEq16P, mIx16P, mAddrP);
        vconv_f322f16(reinterpret_cast<__ubuf__ half *>(slotOut.GetPhyAddr()), fVP, 1, 1, 1, 4, 8);
        vconv_f322s16r(reinterpret_cast<__ubuf__ int16_t *>(slotOut[64U].GetPhyAddr()), fIP, 1, 1, 1, 4, 8);
        Fence<HardEvent::V_MTE3>();
        if (blkIdx < capArg) {
            CopyU2GRaw(Global<uint16_t>(arg)[blkIdx * 128U], slotOut, 128U);
        } else {
            CopyU2GRaw(Global<uint16_t>(out)[(blkIdx - capArg) * 128U], slotOut, 128U);
        }
        Fence<HardEvent::MTE3_V>();
    }

    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();

    if (blkIdx == 0U) {
        auto parts  = Local<uint16_t>(0U);
        auto outV   = Local<half>(32768U);
        auto outF   = Local<float>(36864U);
        auto outArg = Local<int64_t>(45056U);

        const uint32_t inArg = Smaller(blkNum, capArg);
        CopyG2URaw(parts, Global<uint16_t>(arg), inArg * 128U);
        if (blkNum > capArg) {
            CopyG2URaw(parts[inArg * 128U], Global<uint16_t>(out), (blkNum - capArg) * 128U);
        }
        Fence<HardEvent::MTE2_V>();

        uint32_t curCore = 0U;
        float rowsF = static_cast<float>(static_cast<int32_t>(rows));
        float infF = __builtin_inff();
        #pragma unroll 1
        for (uint32_t s = 0U; s < segs; ++s) {
            const uint32_t sc = segC[s];
            if (sc == 0U) {
                set_vector_mask(0ULL, ~0ULL);
                vector_dup(reinterpret_cast<__ubuf__ half *>(outV[s * 64U].GetPhyAddr()), half(0), 1, 1, 1, 8, 8);
                set_vector_mask(~0ULL, ~0ULL);
                vector_dup(reinterpret_cast<__ubuf__ float *>(outF[s * 64U].GetPhyAddr()), rowsF, 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                continue;
            }
            uint32_t foldRows = 1U;
            while (foldRows < sc) foldRows <<= 1U;
            set_vector_mask(~0ULL, ~0ULL);
            #pragma unroll 1
            for (uint32_t sub = 0U; sub < sc; ++sub) {
                const uint32_t pIdx = (curCore + sub) * 128U;
                vconv_f162f32(fVP + sub * 64U, reinterpret_cast<__ubuf__ half *>(parts[pIdx].GetPhyAddr()),
                              1, 1, 1, 8, 4);
                vconv_s162f32(fIP + sub * 64U, reinterpret_cast<__ubuf__ int16_t *>(parts[pIdx + 64U].GetPhyAddr()),
                              1, 1, 1, 8, 4);
            }
            if (sc < foldRows) {
                vector_dup(fVP + sc * 64U, infF, static_cast<uint8_t>(foldRows - sc), 1, 1, 8, 8);
                vector_dup(fIP + sc * 64U, rowsF, static_cast<uint8_t>(foldRows - sc), 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            FewN64FoldRows(fVP, fIP, foldRows, mLtP, mEq16P, mIx16P, mAddrP);
            vconv_f322f16(reinterpret_cast<__ubuf__ half *>(outV[s * 64U].GetPhyAddr()), fVP, 1, 1, 1, 4, 8);
            vadds(reinterpret_cast<__ubuf__ float *>(outF[s * 64U].GetPhyAddr()), fIP, 0.0f, 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            curCore += sc;
        }
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f322s64r(reinterpret_cast<__ubuf__ int64_t *>(outArg.GetPhyAddr()),
                       reinterpret_cast<__ubuf__ float *>(outF.GetPhyAddr()),
                       static_cast<uint8_t>(segs << 1), 1, 1, 8, 4);
        Fence<HardEvent::V_MTE3>();
        CopyU2GRaw(Global<half>(out), outV, segs * 64U);
        CopyU2GRaw(Global<int64_t>(arg), outArg, segs * 64U);
    }
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void SingleSegmentVec(GM_ADDR src, GM_ADDR ptr, GM_ADDR out, GM_ADDR arg) {
    auto bounds = Local<int64_t>(0);
    auto samples = Local<float>(32);
    DataCopy(samples, Global<float>(src), 64);
    Read(bounds, Global<int64_t>(ptr), 2);
    Fence<HardEvent::MTE2_S>();
    const uint32_t begin = Bounded(bounds.GetValue(0), 64);
    const uint32_t end = Bounded(bounds.GetValue(1), 64);
    float best = 0.0f;
    uint64_t winner = 64ULL;
    if (begin < end) {
        best = samples.GetValue(begin);
        winner = static_cast<uint64_t>(begin);
        for (uint32_t r = begin + 1U; r < end; ++r) {
            float v = samples.GetValue(r);
            if (v < best) {
                best = v;
                winner = static_cast<uint64_t>(r);
            }
        }
        if (best == 0.0f) {
            best = 0.0f;
        }
    }
    uint32_t outBits = *reinterpret_cast<uint32_t *>(&best);
    WriteGmByPassDCache(reinterpret_cast<__gm__ uint32_t *>(out), outBits);
    WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t *>(arg), winner);
    DataSyncBarrier<MemDsbT::DDR>();
}

static __aicore__ __attribute__((noinline)) void SetRangeMask128(uint32_t a, uint32_t b) {
    const uint64_t mLo = (a < 64U) ? (((b >= 64U) ? ~0ULL : ((1ULL << b) - 1ULL)) & (~0ULL << a)) : 0ULL;
    const uint64_t mHi = (b > 64U) ? (((b >= 128U) ? ~0ULL : ((1ULL << (b - 64U)) - 1ULL)) &
                                      ((a > 64U) ? (~0ULL << (a - 64U)) : ~0ULL)) : 0ULL;
    set_vector_mask(mHi, mLo);
}

static __aicore__ __attribute__((noinline)) void SmallFastHalfTrans(
    LocalTensor<half> packed, LocalTensor<half> input, uint32_t rep) {
    uint64_t from[16], to[16];
    #pragma unroll
    for (uint32_t lane = 0U; lane < 16U; ++lane) {
        from[lane] = reinterpret_cast<uint64_t>(input.GetPhyAddr()) + lane * 32U;
        to[lane] = reinterpret_cast<uint64_t>(packed.GetPhyAddr()) + lane * 512U;
    }
    TransDataTo5HD<half>(to, from, TransDataTo5HDParams(false, false, rep, rep == 1U ? 0U : 1U, rep == 1U ? 0U : 16U));
}

static __aicore__ __attribute__((noinline)) void SmallFastHalfPrep(
    GM_ADDR src, GM_ADDR ptr, uint32_t first, uint32_t count, uint32_t srcRows, uint32_t cols) {
    auto input     = Local<half>(0);
    auto packed    = Local<half>(8192);
    auto pointers  = Local<int64_t>(16896);
    auto pairs     = Local<half>(17408);
    auto mLt       = Local<uint8_t>(22016);
    auto mEq       = Local<uint8_t>(22272);
    auto emptyMask = Local<uint8_t>(22784);
    auto zeroVal   = Local<half>(23040);
    auto rowsVal   = Local<int16_t>(23296);
    auto baseVec   = Local<int16_t>(23552);
    auto mAddr     = Local<uint32_t>(23808);

    const uint32_t totalElems = srcRows * cols;
    Read(pointers, Global<int64_t>(ptr)[first], count + 1U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    CopyG2URaw(input, Global<half>(src), totalElems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(pairs.GetPhyAddr()), 0x01ff7c00U,
               static_cast<uint8_t>(cols == 8U ? 8U : 4U), 1, 0, 8, 0);
    vector_dup(reinterpret_cast<__ubuf__ half *>(zeroVal.GetPhyAddr()), half(0), 1, 1, 0, 8, 0);
    vector_dup(reinterpret_cast<__ubuf__ int16_t *>(rowsVal.GetPhyAddr()), static_cast<int16_t>(srcRows), 1, 1, 0, 8, 0);
    vector_dup(reinterpret_cast<__ubuf__ int16_t *>(baseVec.GetPhyAddr()), static_cast<int16_t>(0), 1, 1, 0, 8, 0);
    auto *__restrict__ mAddr64 = reinterpret_cast<__ubuf__ uint64_t *>(mAddr.GetPhyAddr());
    mAddr64[0] = static_cast<uint64_t>(mLt.GetPhyAddr());       mAddr64[1] = 0ULL;
    mAddr64[4] = static_cast<uint64_t>(mEq.GetPhyAddr());       mAddr64[5] = 0ULL;
    mAddr64[8] = static_cast<uint64_t>(emptyMask.GetPhyAddr()); mAddr64[9] = 0ULL;
    Fence<HardEvent::S_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID2);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vadds(reinterpret_cast<__ubuf__ half *>(input.GetPhyAddr()),
          reinterpret_cast<__ubuf__ half *>(input.GetPhyAddr()), half(0),
          static_cast<uint8_t>((totalElems + 127U) >> 7), 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    const uint32_t transRows = (cols == 8U) ? (srcRows >> 1) : srcRows;
    SmallFastHalfTrans(packed, input, (transRows + 15U) >> 4);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
}

static __aicore__ __attribute__((noinline)) void SmallFastHalfStore(
    GM_ADDR out, GM_ADDR arg, uint32_t outBase, uint32_t outElems,
    uint32_t anyBase, bool hasEmpty) {
    auto values  = Local<half>(19456);
    auto ids     = Local<int16_t>(20480);
    auto zeroVal = Local<half>(23040);
    auto rowsVal = Local<int16_t>(23296);
    auto baseVec = Local<int16_t>(23552);
    auto mAddr   = Local<uint32_t>(23808);
    auto floats  = Local<float>(24064);
    auto wide    = Local<int64_t>(24576);
    auto *__restrict__ v0P = reinterpret_cast<__ubuf__ half *>(values.GetPhyAddr());
    auto *__restrict__ i0P = reinterpret_cast<__ubuf__ int16_t *>(ids.GetPhyAddr());
    auto *__restrict__ mAddrPtr = reinterpret_cast<__ubuf__ uint32_t *>(mAddr.GetPhyAddr());

    set_vector_mask(~0ULL, ~0ULL);
    if (anyBase) {
        vadd(i0P, i0P, reinterpret_cast<__ubuf__ int16_t *>(baseVec.GetPhyAddr()), 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    if (hasEmpty) {
        set_cmpmask(mAddrPtr + 16U);
        PipeBarrier<PIPE_V>();
        vsel(v0P, reinterpret_cast<__ubuf__ half *>(zeroVal.GetPhyAddr()), v0P, 1, 1, 1, 1, 8, 8, 8, 2);
        vsel(reinterpret_cast<__ubuf__ half *>(i0P), reinterpret_cast<__ubuf__ half *>(rowsVal.GetPhyAddr()),
             reinterpret_cast<__ubuf__ half *>(i0P), 1, 1, 1, 1, 8, 8, 8, 2);
        PipeBarrier<PIPE_V>();
    }
    vconv_s162f32(reinterpret_cast<__ubuf__ float *>(floats.GetPhyAddr()), i0P,
                  static_cast<uint8_t>((outElems + 63U) >> 6), 1, 1, 8, 4);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_f322s64r(reinterpret_cast<__ubuf__ int64_t *>(wide.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ float *>(floats.GetPhyAddr()),
                   static_cast<uint8_t>((outElems + 31U) >> 5), 1, 1, 8, 4);
    Fence<HardEvent::V_MTE3>();
    CopyU2GRaw(Global<half>(out)[outBase], values, outElems);
    CopyU2GRaw(Global<int64_t>(arg)[outBase], wide, outElems);
}

__aicore__ inline void SmallFastHalf8(GM_ADDR src, GM_ADDR ptr, GM_ADDR out, GM_ADDR arg,
                                      const SegmentMinCsrTilingData &tile) {
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blkNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t units = tile.segments >> 1;
    const uint32_t base = units / blkNum;
    const uint32_t rem = units % blkNum;
    const uint32_t first = (blkIdx * base + (blkIdx < rem ? blkIdx : rem)) << 1;
    const uint32_t count = (base + (blkIdx < rem ? 1U : 0U)) << 1;
    if (count == 0U) {
        return;
    }

    SmallFastHalfPrep(src, ptr, first, count, tile.srcRows, 8U);

    auto packed = Local<half>(8192);
    auto pointers = Local<int64_t>(16896);
    auto pairs = Local<half>(17408);
    auto values = Local<half>(19456);
    auto ids = Local<int16_t>(20480);
    auto h0 = Local<half>(21504);
    auto h2 = Local<half>(21760);
    auto mLt = Local<uint8_t>(22016);
    auto mEq = Local<uint8_t>(22272);
    auto mIdx = Local<uint8_t>(22528);
    auto emptyMask = Local<uint8_t>(22784);
    auto baseVec = Local<int16_t>(23552);
    auto mAddr = Local<uint32_t>(23808);
    auto *__restrict__ mAddrPtr = reinterpret_cast<__ubuf__ uint32_t *>(mAddr.GetPhyAddr());

    auto *__restrict__ ptrU    = reinterpret_cast<__ubuf__ int64_t *>(pointers.GetPhyAddr());
    auto *__restrict__ pairsP  = reinterpret_cast<__ubuf__ half *>(pairs.GetPhyAddr());
    auto *__restrict__ packedP = reinterpret_cast<__ubuf__ half *>(packed.GetPhyAddr());
    auto *__restrict__ base64  = reinterpret_cast<__ubuf__ uint64_t *>(baseVec.GetPhyAddr());
    uint64_t emLo = 0ULL, emHi = 0ULL;
    uint32_t anySplit = 0U;
    uint32_t anyBase = 0U;
    uint32_t cur = Bounded(ptrU[0], tile.srcRows);
    #pragma unroll 1
    for (uint32_t seg = 0; seg < count; ++seg) {
        const uint32_t begin = cur;
        const uint32_t end = Bounded(ptrU[seg + 1U], tile.srcRows);
        cur = end;
        if (begin >= end) {
            if (seg < 8U) emLo |= 0xFFULL << (seg * 8U);
            else          emHi |= 0xFFULL << ((seg - 8U) * 8U);
            continue;
        }
        const uint32_t eBegin = (begin + 1U) >> 1;
        const uint32_t eEnd = (end + 1U) >> 1;
        const uint32_t oBegin = begin >> 1;
        const uint32_t oEnd = end >> 1;
        const uint32_t baseH = (eEnd <= 128U && oEnd <= 128U) ? 0U : (oBegin & ~15U);
        if (baseH) {
            anyBase = 1U;
            const uint64_t bWord = static_cast<uint64_t>(baseH << 1) * 0x0001000100010001ULL;
            base64[seg * 2U] = bWord;
            base64[seg * 2U + 1U] = bWord;
        }
        if (eBegin < eEnd) {
            const uint32_t ea = eBegin - baseH;
            const uint32_t eb = eEnd - baseH;
            SetRangeMask128(ea, Smaller(eb, 128U));
            vcmin(pairsP + seg * 16U, packedP + baseH, 8, 1, 1, 16, Order_t::VALUE_INDEX);
            if (eb > 128U) {
                anySplit = 1U;
                SetRangeMask128(0U, eb - 128U);
                vcmin(pairsP + 256U + seg * 16U, packedP + baseH + 128U, 8, 1, 1, 16, Order_t::VALUE_INDEX);
            }
        }
        if (oBegin < oEnd) {
            const uint32_t oa = oBegin - baseH;
            const uint32_t ob = oEnd - baseH;
            SetRangeMask128(oa, Smaller(ob, 128U));
            vcmin(pairsP + 512U + seg * 16U, packedP + 2048U + baseH, 8, 1, 1, 16, Order_t::VALUE_INDEX);
            if (ob > 128U) {
                anySplit = 1U;
                SetRangeMask128(0U, ob - 128U);
                vcmin(pairsP + 768U + seg * 16U, packedP + 2176U + baseH, 8, 1, 1, 16, Order_t::VALUE_INDEX);
            }
        }
    }
    const bool hasEmpty = (emLo | emHi) != 0ULL;
    if (hasEmpty) {
        auto *__restrict__ em64 = reinterpret_cast<__ubuf__ uint64_t *>(emptyMask.GetPhyAddr());
        em64[0] = emLo;
        em64[1] = emHi;
    }
    if (anyBase || hasEmpty) {
        Fence<HardEvent::S_V>();
    }

    PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    auto *__restrict__ pairs16 = reinterpret_cast<__ubuf__ uint16_t *>(pairs.GetPhyAddr());
    auto *__restrict__ val16   = reinterpret_cast<__ubuf__ uint16_t *>(values.GetPhyAddr());
    auto *__restrict__ id16    = reinterpret_cast<__ubuf__ uint16_t *>(ids.GetPhyAddr());
    auto *__restrict__ v0P = reinterpret_cast<__ubuf__ half *>(values.GetPhyAddr());
    auto *__restrict__ v1P = v0P + 128U;
    auto *__restrict__ v2P = v0P + 256U;
    auto *__restrict__ v3P = v0P + 384U;
    auto *__restrict__ i0P = reinterpret_cast<__ubuf__ int16_t *>(ids.GetPhyAddr());
    auto *__restrict__ i1P = i0P + 128U;
    auto *__restrict__ i2P = i0P + 256U;
    auto *__restrict__ i3P = i0P + 384U;
    auto *__restrict__ mLtP = reinterpret_cast<__ubuf__ uint8_t *>(mLt.GetPhyAddr());
    auto *__restrict__ mEqP = reinterpret_cast<__ubuf__ uint8_t *>(mEq.GetPhyAddr());
    auto *__restrict__ mIdxP = reinterpret_cast<__ubuf__ uint8_t *>(mIdx.GetPhyAddr());

    vreducev2(val16, pairs16, pairs16, 8, 1, 1, 8, 0);
    vreducev2(id16,  pairs16, pairs16, 8, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();
    if (anySplit) {
        vadds(i1P, i1P, static_cast<int16_t>(128), 1, 1, 1, 8, 8);
        vadds(i3P, i3P, static_cast<int16_t>(128), 1, 1, 1, 8, 8);
        vcmpv_lt(mLtP, v1P, v0P, 1, 1, 1, 1, 8, 8, 8);
        vcmpv_lt(mEqP, v3P, v2P, 1, 1, 1, 1, 8, 8, 8);
        vmin(v0P, v0P, v1P, 1, 1, 1, 1, 8, 8, 8);
        vmin(v2P, v2P, v3P, 1, 1, 1, 1, 8, 8, 8);
        set_cmpmask(mAddrPtr);
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ half *>(i0P), reinterpret_cast<__ubuf__ half *>(i1P),
             reinterpret_cast<__ubuf__ half *>(i0P), 1, 1, 1, 1, 8, 8, 8, 2);
        set_cmpmask(mAddrPtr + 8U);
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ half *>(i2P), reinterpret_cast<__ubuf__ half *>(i3P),
             reinterpret_cast<__ubuf__ half *>(i2P), 1, 1, 1, 1, 8, 8, 8, 2);
        PipeBarrier<PIPE_V>();
    }

    // Fused 4-wave Even vs Odd merge: (2*rO + 1 < 2*rE) <=> (rO < rE)!
    auto *__restrict__ h0P = reinterpret_cast<__ubuf__ half *>(h0.GetPhyAddr());
    auto *__restrict__ h2P = reinterpret_cast<__ubuf__ half *>(h2.GetPhyAddr());
    vcmpv_lt(mLtP, v2P, v0P, 1, 1, 1, 1, 8, 8, 8);
    vcmpv_eq(mEqP, v2P, v0P, 1, 1, 1, 1, 8, 8, 8);
    vconv_s162f16(h0P, i0P, 1, 1, 1, 8, 8);
    vconv_s162f16(h2P, i2P, 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vcmpv_lt(mIdxP, h2P, h0P, 1, 1, 1, 1, 8, 8, 8);
    vadd(i0P, i0P, i0P, 1, 1, 1, 1, 8, 8, 8);
    vadd(i2P, i2P, i2P, 1, 1, 1, 1, 8, 8, 8);
    vmin(v0P, v0P, v2P, 1, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vand(reinterpret_cast<__ubuf__ int16_t *>(mEqP), reinterpret_cast<__ubuf__ int16_t *>(mEqP),
         reinterpret_cast<__ubuf__ int16_t *>(mIdxP), 1, 1, 1, 1, 8, 8, 8);
    vadds(i2P, i2P, static_cast<int16_t>(1), 1, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vor(reinterpret_cast<__ubuf__ int16_t *>(mLtP), reinterpret_cast<__ubuf__ int16_t *>(mLtP),
        reinterpret_cast<__ubuf__ int16_t *>(mEqP), 1, 1, 1, 1, 8, 8, 8);
    set_cmpmask(mAddrPtr);
    PipeBarrier<PIPE_V>();
    vsel(reinterpret_cast<__ubuf__ half *>(i0P), reinterpret_cast<__ubuf__ half *>(i2P),
         reinterpret_cast<__ubuf__ half *>(i0P), 1, 1, 1, 1, 8, 8, 8, 2);
    PipeBarrier<PIPE_V>();

    SmallFastHalfStore(out, arg, first * 8U, count * 8U, anyBase, hasEmpty);
}

__aicore__ inline void SmallFastHalf16(GM_ADDR src, GM_ADDR ptr, GM_ADDR out, GM_ADDR arg,
                                       const SegmentMinCsrTilingData &tile) {
    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t blkNum = static_cast<uint32_t>(GetBlockNum());
    const uint32_t base = tile.segments / blkNum;
    const uint32_t rem = tile.segments % blkNum;
    const uint32_t first = blkIdx * base + (blkIdx < rem ? blkIdx : rem);
    const uint32_t count = base + (blkIdx < rem ? 1U : 0U);
    if (count == 0U) {
        return;
    }

    SmallFastHalfPrep(src, ptr, first, count, tile.srcRows, 16U);

    auto packed = Local<half>(8192);
    auto pointers = Local<int64_t>(16896);
    auto pairs = Local<half>(17408);
    auto values = Local<half>(19456);
    auto ids = Local<int16_t>(20480);
    auto mLt = Local<uint8_t>(22016);
    auto emptyMask = Local<uint8_t>(22784);
    auto baseVec = Local<int16_t>(23552);
    auto mAddr = Local<uint32_t>(23808);
    auto *__restrict__ mAddrPtr = reinterpret_cast<__ubuf__ uint32_t *>(mAddr.GetPhyAddr());

    auto *__restrict__ ptrU    = reinterpret_cast<__ubuf__ int64_t *>(pointers.GetPhyAddr());
    auto *__restrict__ pairsP  = reinterpret_cast<__ubuf__ half *>(pairs.GetPhyAddr());
    auto *__restrict__ packedP = reinterpret_cast<__ubuf__ half *>(packed.GetPhyAddr());
    auto *__restrict__ base64  = reinterpret_cast<__ubuf__ uint64_t *>(baseVec.GetPhyAddr());
    uint64_t emLo = 0ULL, emHi = 0ULL;
    uint32_t anySplit = 0U;
    uint32_t anyBase = 0U;
    uint32_t cur = Bounded(ptrU[0], tile.srcRows);
    #pragma unroll 1
    for (uint32_t seg = 0; seg < count; ++seg) {
        const uint32_t begin = cur;
        const uint32_t end = Bounded(ptrU[seg + 1U], tile.srcRows);
        cur = end;
        if (begin >= end) {
            #pragma unroll 1
            for (uint32_t k = 0U; k < 4U; ++k) base64[seg * 4U + k] = 0ULL;
            if (seg < 4U) emLo |= 0xFFFFULL << (seg * 16U);
            else          emHi |= 0xFFFFULL << ((seg - 4U) * 16U);
            continue;
        }
        const uint32_t bAlign = (end <= 128U) ? 0U : (begin & ~15U);
        anyBase |= bAlign;
        const uint64_t bWord = static_cast<uint64_t>(bAlign) * 0x0001000100010001ULL;
        #pragma unroll 1
        for (uint32_t k = 0U; k < 4U; ++k) base64[seg * 4U + k] = bWord;
        const uint32_t a = begin - bAlign;
        const uint32_t b = end - bAlign;
        SetRangeMask128(a, Smaller(b, 128U));
        vcmin(pairsP + seg * 32U, packedP + bAlign, 16, 1, 1, 16, Order_t::VALUE_INDEX);
        if (b > 128U) {
            anySplit = 1U;
            SetRangeMask128(0U, b - 128U);
            vcmin(pairsP + 256U + seg * 32U, packedP + bAlign + 128U, 16, 1, 1, 16, Order_t::VALUE_INDEX);
        }
    }
    const bool hasEmpty = (emLo | emHi) != 0ULL;
    if (hasEmpty) {
        auto *__restrict__ em64 = reinterpret_cast<__ubuf__ uint64_t *>(emptyMask.GetPhyAddr());
        em64[0] = emLo;
        em64[1] = emHi;
    }
    if (anyBase || hasEmpty) {
        Fence<HardEvent::S_V>();
    }

    PipeBarrier<PIPE_V>();
    set_vector_mask(~0ULL, ~0ULL);
    auto *__restrict__ pairs16 = reinterpret_cast<__ubuf__ uint16_t *>(pairs.GetPhyAddr());
    auto *__restrict__ val16   = reinterpret_cast<__ubuf__ uint16_t *>(values.GetPhyAddr());
    auto *__restrict__ id16    = reinterpret_cast<__ubuf__ uint16_t *>(ids.GetPhyAddr());
    auto *__restrict__ v0P = reinterpret_cast<__ubuf__ half *>(values.GetPhyAddr());
    auto *__restrict__ v1P = v0P + 128U;
    auto *__restrict__ i0P = reinterpret_cast<__ubuf__ int16_t *>(ids.GetPhyAddr());
    auto *__restrict__ i1P = i0P + 128U;

    vreducev2(val16, pairs16, pairs16, anySplit ? 4 : 2, 1, 1, 8, 0);
    vreducev2(id16,  pairs16, pairs16, anySplit ? 4 : 2, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();
    if (anySplit) {
        vadds(i1P, i1P, static_cast<int16_t>(128), 1, 1, 1, 8, 8);
        vcmpv_lt(reinterpret_cast<__ubuf__ uint8_t *>(mLt.GetPhyAddr()), v1P, v0P, 1, 1, 1, 1, 8, 8, 8);
        vmin(v0P, v0P, v1P, 1, 1, 1, 1, 8, 8, 8);
        set_cmpmask(mAddrPtr);
        PipeBarrier<PIPE_V>();
        vsel(reinterpret_cast<__ubuf__ half *>(i0P), reinterpret_cast<__ubuf__ half *>(i1P),
             reinterpret_cast<__ubuf__ half *>(i0P), 1, 1, 1, 1, 8, 8, 8, 2);
        PipeBarrier<PIPE_V>();
    }

    SmallFastHalfStore(out, arg, first * 16U, count * 16U, anyBase, hasEmpty);
}

template <typename Input> __aicore__ inline void Small(GM_ADDR src,GM_ADDR ptr,GM_ADDR out,GM_ADDR arg,const SegmentMinCsrTilingData &tile) {
    if constexpr (sizeof(Input) == 2) {
        if (tile.cols == 8U) SmallFastHalf8(src, ptr, out, arg, tile);
        else SmallFastHalf16(src, ptr, out, arg, tile);
    }
}

}
