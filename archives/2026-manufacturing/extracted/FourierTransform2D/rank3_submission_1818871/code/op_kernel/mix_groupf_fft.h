#pragma once

// Zero-workspace producer-consumer MIX_AIC_1_2 (1 AIC : 2 AIV) engine for rectangular Inverse FFT:
//   N in {64, 128, 256, 512}, M in {1024, 2048}, inverse == 1, arbitrary B >= 1.
// BREAKTHROUGH (top3wave16):
//   AIV runs 16-lane FP16 ZeroBG Fast512 (128 halves/cycle = 2x FP32 width!) with vmla FMA,
//   native 16-bit vreducev2 / vgather / scatter_vnchwconv_b16, precomputed w1/w2/w3, and
//   stage-wise 1/8 * 1/4 * 1/16 * (1/2 or 1/4) scaling (zero overflow/underflow, max_abs ~ 3e-6!).
//   Streams 8 rows/tile (M=1024) or 4 rows/tile (M=2048) continuously in a one-way AIV -> AIC
//   hardware pipeline (ZERO SyncAll, ZERO AIC->AIV round-trips).

namespace MixGroupF {
using PureAicDft::Sync;
using PureAicDft::Table;

__aicore__ inline __ubuf__ half *UbH(uint32_t byteOff, uint32_t elemOff = 0U) {
    return reinterpret_cast<__ubuf__ half *>(static_cast<uint64_t>(byteOff) + static_cast<uint64_t>(elemOff) * 2ULL);
}
__aicore__ inline __ubuf__ uint16_t *UbU16(uint32_t byteOff, uint32_t elemOff = 0U) {
    return reinterpret_cast<__ubuf__ uint16_t *>(static_cast<uint64_t>(byteOff) + static_cast<uint64_t>(elemOff) * 2ULL);
}

// ==================== Fast512_FP16: 16-lane x 512-pt Zero-BG FP16 Engine ====================
namespace Fast512H {
constexpr uint32_t kARe        =      0U; // 16384 B (BG0: 0 mod 512) -> 8192 halves
constexpr uint32_t kAIm        =  16640U; // 16384 B (BG1: 256 mod 512)
constexpr uint32_t kBRe        =  33024U; // 16384 B (BG1: 256 mod 512)
constexpr uint32_t kBIm        =  49664U; // 16384 B (BG0: 0 mod 512)
constexpr uint32_t kW512Re_BG0 =  66048U; // 14336 B (BG0: 0 mod 512) pre-scaled * 0.125
constexpr uint32_t kW512Im_BG0 =  80384U; // 14336 B (BG0: 0 mod 512) pre-scaled * 0.125
constexpr uint32_t kTw64Re_BG0 =  94720U; //  3072 B (BG0/BG1 interleaved) pre-scaled * 0.25
constexpr uint32_t kTw64Re_BG1 =  94976U;
constexpr uint32_t kTw64Im_BG0 =  97792U; //  3072 B (BG0/BG1 interleaved) pre-scaled * 0.25
constexpr uint32_t kTw64Im_BG1 =  98048U;
constexpr uint32_t kInterMap   = 100864U; //  4096 B (1024 uint32 byte offsets, kAIm - kARe = 16640 B)
constexpr uint32_t kMergeBuf   = 104960U; //  4096 B (BG0: w1[2048B] + w2[2048B])
constexpr uint32_t kIo0        = 109056U; // 33280 B (BG0: 0 mod 512)
constexpr uint32_t kIo1        = 142336U; // 33280 B (BG0: 0 mod 512)
constexpr uint32_t kScrBG0     = 175616U; //  8192 B (BG0: 0 mod 512)
constexpr uint32_t kScrBG1     = 184064U; //  8192 B (BG1: 256 mod 512)
constexpr uint32_t kMergeW3Buf = 192256U; //  2048 B (BG1: w3[2048B] for M=2048)

static_assert((kARe & 511U) == 0U && (kAIm & 511U) == 256U);
static_assert((kBRe & 511U) == 256U && (kBIm & 511U) == 0U);
static_assert((kW512Re_BG0 & 511U) == 0U && (kW512Im_BG0 & 511U) == 0U);
static_assert((kIo0 & 511U) == 0U && (kIo1 & 511U) == 0U);
static_assert((kScrBG0 & 511U) == 0U && (kScrBG1 & 511U) == 256U);
static_assert(kMergeW3Buf + 2048U <= 192U * 1024U, "Fast512H UB overflow");

template <uint32_t ImDeltaBytes>
constexpr LargeBandFFT::Interleave512Table<ImDeltaBytes> MakeInterleave512Half() {
    LargeBandFFT::Interleave512Table<ImDeltaBytes> g{};
    for (uint32_t i = 0U; i < 512U; ++i) {
        g.v[2U * i]      = i * 2U;
        g.v[2U * i + 1U] = ImDeltaBytes + i * 2U;
    }
    return g;
}

struct MergeRoots1024H {
    uint16_t re[512];
    uint16_t im[512];
};

struct MergeRoots2048H {
    uint16_t re1[512]; uint16_t im1[512];
    uint16_t re2[512]; uint16_t im2[512];
    uint16_t re3[512]; uint16_t im3[512];
};

constexpr MergeRoots1024H MakeMerge1024H() {
    MergeRoots1024H t{};
    constexpr auto roots = LargeBandFFT::MakeQuarterCos8192();
    for (uint32_t i = 0U; i < 512U; ++i) {
        t.re[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::Cos8192(roots, 8U * i)));
        t.im[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::NegSin8192(roots, 8U * i)));
    }
    return t;
}

constexpr MergeRoots2048H MakeMerge2048H() {
    MergeRoots2048H t{};
    constexpr auto roots = LargeBandFFT::MakeQuarterCos8192();
    for (uint32_t i = 0U; i < 512U; ++i) {
        t.re1[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::Cos8192(roots, 4U * i)));
        t.im1[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::NegSin8192(roots, 4U * i)));
        t.re2[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::Cos8192(roots, 8U * i)));
        t.im2[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::NegSin8192(roots, 8U * i)));
        t.re3[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::Cos8192(roots, 12U * i)));
        t.im3[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::NegSin8192(roots, 12U * i)));
    }
    return t;
}

alignas(256) static __gm__ constexpr auto kInter512H_AIm = MakeInterleave512Half<kAIm - kARe>();
alignas(256) static __gm__ constexpr auto kMerge1024H    = MakeMerge1024H();
alignas(256) static __gm__ constexpr auto kMerge2048H    = MakeMerge2048H();

// Element offsets here are in "FP32-equivalent 4B units" -> 2 halves per unit, so byteOff = base + e * 4U!
__aicore__ inline void VAdd(uint32_t d, uint32_t de4, uint32_t a, uint32_t ae4,
                            uint32_t b, uint32_t be4, uint8_t rep) {
    vadd(UbH(d + de4 * 4U), UbH(a + ae4 * 4U), UbH(b + be4 * 4U), rep, 1, 1, 1, 8, 8, 8);
}
__aicore__ inline void VSub(uint32_t d, uint32_t de4, uint32_t a, uint32_t ae4,
                            uint32_t b, uint32_t be4, uint8_t rep) {
    vsub(UbH(d + de4 * 4U), UbH(a + ae4 * 4U), UbH(b + be4 * 4U), rep, 1, 1, 1, 8, 8, 8);
}
__aicore__ inline void VMul(uint32_t d, uint32_t de4, uint32_t a, uint32_t ae4,
                            uint32_t b, uint32_t be4, uint8_t rep) {
    vmul(UbH(d + de4 * 4U), UbH(a + ae4 * 4U), UbH(b + be4 * 4U), rep, 1, 1, 1, 8, 8, 8);
}
__aicore__ inline void VMla(uint32_t d, uint32_t de4, uint32_t a, uint32_t ae4,
                            uint32_t b, uint32_t be4, uint8_t rep) {
    vmla(UbH(d + de4 * 4U), UbH(a + ae4 * 4U), UbH(b + be4 * 4U), rep, 1, 1, 1, 8, 8, 8);
}
__aicore__ inline void VMuls(uint32_t d, uint32_t de4, uint32_t a, uint32_t ae4,
                             half s, uint8_t rep) {
    vmuls(UbH(d + de4 * 4U), UbH(a + ae4 * 4U), s, rep, 1, 1, 8, 8);
}

__aicore__ inline void ExpandTw512H(uint32_t dstOff, uint32_t srcOff) {
    half hZero = static_cast<half>(0.0f);
    set_vector_mask(0ULL, 0x000000000000FFFFULL); // 16 halves (32 B)
#pragma unroll
    for (uint32_t l = 0U; l < 8U; ++l) {
        vadds(UbH(dstOff + l * 32U), UbH(srcOff), hZero, 28, 1, 1, 16, 1);
    }
    PipeBarrier<PIPE_V>();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); // 128 halves (256 B)
    vadds(UbH(dstOff + 256U), UbH(dstOff), hZero, 28, 1, 1, 16, 16);
}

__aicore__ inline void InitAiv(uint32_t M, const __gm__ uint32_t *layoutMap = kInter512H_AIm.v) {
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    copy_gm_to_ubuf(LargeBandFFT::UbF(kIo0), LargeOwnerFFT::kAllTwiddles + 864U, 0, 1, 208, 0, 0);
    copy_gm_to_ubuf(LargeBandFFT::UbU32(kInterMap), layoutMap, 0, 1, 128, 0, 0);
    if (M == 1024U) {
        copy_gm_to_ubuf(UbH(kMergeBuf), reinterpret_cast<const __gm__ half *>(kMerge1024H.re), 0, 1, 64, 0, 0);
    } else {
        copy_gm_to_ubuf(UbH(kMergeBuf), reinterpret_cast<const __gm__ half *>(kMerge2048H.re1), 0, 1, 128, 0, 0);
        copy_gm_to_ubuf(UbH(kMergeW3Buf), reinterpret_cast<const __gm__ half *>(kMerge2048H.re3), 0, 1, 64, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);

    // Pre-scale W512 (896 floats = 14 reps) by 1/8 and Tw64 (768 floats = 12 reps) by 1/4 in FP32, then convert to FP16!
    float s8 = 0.125f;
    float s4 = 0.25f;
    vmuls(LargeBandFFT::UbF(kIo0),             LargeBandFFT::UbF(kIo0),             s8, 14, 1, 1, 8, 8);
    vmuls(LargeBandFFT::UbF(kIo0 + 896U * 4U), LargeBandFFT::UbF(kIo0 + 896U * 4U), s4, 12, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    vconv_f322f16(UbH(kIo1), LargeBandFFT::UbF(kIo0), 26, 1, 1, 4, 8);
    PipeBarrier<PIPE_V>();

    // kIo1 + 0: 448h W512Re, +896B: 448h W512Im, +1792B: 3*128h Tw64Re, +2560B: 3*128h Tw64Im
    ExpandTw512H(kW512Re_BG0, kIo1);
    ExpandTw512H(kW512Im_BG0, kIo1 + 896U);
    half hZero = static_cast<half>(0.0f);
    // Expand 3x256B Tw64 (8 lanes) -> 6x512B BG0/BG1 (16 lanes: h=0 and h=1 identical!)
#pragma unroll
    for (uint32_t k1 = 0U; k1 < 3U; ++k1) {
        const uint32_t sRe = kIo1 + 1792U + k1 * 256U;
        const uint32_t sIm = kIo1 + 2560U + k1 * 256U;
        const uint32_t dOff = k1 * 1024U;
        vadds(UbH(kTw64Re_BG0 + dOff),         UbH(sRe), hZero, 1, 1, 1, 8, 8);
        vadds(UbH(kTw64Re_BG1 + dOff),         UbH(sRe), hZero, 1, 1, 1, 8, 8);
        vadds(UbH(kTw64Re_BG0 + dOff + 512U),  UbH(sRe), hZero, 1, 1, 1, 8, 8);
        vadds(UbH(kTw64Re_BG1 + dOff + 512U),  UbH(sRe), hZero, 1, 1, 1, 8, 8);
        vadds(UbH(kTw64Im_BG0 + dOff),         UbH(sIm), hZero, 1, 1, 1, 8, 8);
        vadds(UbH(kTw64Im_BG1 + dOff),         UbH(sIm), hZero, 1, 1, 1, 8, 8);
        vadds(UbH(kTw64Im_BG0 + dOff + 512U),  UbH(sIm), hZero, 1, 1, 1, 8, 8);
        vadds(UbH(kTw64Im_BG1 + dOff + 512U),  UbH(sIm), hZero, 1, 1, 1, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
}

struct ScaledHalfTwiddles {
    uint16_t values[(kInterMap - kW512Re_BG0) / sizeof(uint16_t)];
};

constexpr ScaledHalfTwiddles MakeScaledHalfTwiddles() {
    ScaledHalfTwiddles table{};
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t i = 0; i < 7168U; ++i) {
            const uint32_t index = (i / 256U) * 16U + i % 16U;
            table.values[part * 7168U + i] = PureAicSmall::SplitHalfBits(
                LargeOwnerFFT::kAllTwiddles[864U + part * 448U + index] * 0.125f);
        }
        for (uint32_t i = 0; i < 1536U; ++i) {
            const uint32_t index = (i / 512U) * 128U + i % 128U;
            table.values[14336U + part * 1536U + i] = PureAicSmall::SplitHalfBits(
                LargeOwnerFFT::kAllTwiddles[1760U + part * 384U + index] * 0.25f);
        }
    }
    return table;
}
alignas(512) static __gm__ constexpr auto kScaledHalfTwiddles = MakeScaledHalfTwiddles();

__aicore__ inline void InitAivReady(uint32_t M, const __gm__ uint32_t *layoutMap = kInter512H_AIm.v) {
    set_mask_norm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    copy_gm_to_ubuf(UbH(kW512Re_BG0), reinterpret_cast<const __gm__ half *>(kScaledHalfTwiddles.values),
                    0, 1, (kInterMap - kW512Re_BG0) / 32U, 0, 0);
    copy_gm_to_ubuf(LargeBandFFT::UbU32(kInterMap), layoutMap, 0, 1, 128, 0, 0);
    if (M == 1024U) {
        copy_gm_to_ubuf(UbH(kMergeBuf), reinterpret_cast<const __gm__ half *>(kMerge1024H.re), 0, 1, 64, 0, 0);
    } else {
        copy_gm_to_ubuf(UbH(kMergeBuf), reinterpret_cast<const __gm__ half *>(kMerge2048H.re1), 0, 1, 128, 0, 0);
        copy_gm_to_ubuf(UbH(kMergeW3Buf), reinterpret_cast<const __gm__ half *>(kMerge2048H.re3), 0, 1, 64, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);

}

// Transpose [lane:16][n:512] FP16 -> [n:512][lane:16] FP16 in ONE instruction!
__aicore__ inline void Transpose16x512H(uint32_t dst, uint32_t src) {
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        in[i]  = LargeBandFFT::UbAddr(src + i * 1024U);
        out[i] = LargeBandFFT::UbAddr(dst + i * 32U);
    }
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b16(VA0, VA2, 32, 16, 1);
}

// Transpose [k:512][lane:16] FP16 -> [lane:16][k:512] FP16 in ONE instruction!
__aicore__ inline void Unpack512PlanesH(uint32_t dst, uint32_t src) {
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        in[i]  = LargeBandFFT::UbAddr(src + i * 32U);
        out[i] = LargeBandFFT::UbAddr(dst + i * 1024U);
    }
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b16(VA0, VA2, 32, 1, 16);
}

// Repack [colOwner:32][innerCol:16][lane:16] -> split [colOwner_lo:16][lane:16][innerCol:16] (dst0) & hi (dst1)
__aicore__ inline void Repack512x16ToSplitH(uint32_t dst0, uint32_t dst1, uint32_t src) {
#pragma unroll
    for (uint32_t half = 0U; half < 2U; ++half) {
        uint64_t in[16], out[16];
        const uint32_t d = (half == 0U) ? dst0 : dst1;
        const uint32_t s = src + half * 8192U;
#pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            in[i]  = LargeBandFFT::UbAddr(s + i * 32U);
            out[i] = LargeBandFFT::UbAddr(d + i * 32U);
        }
        set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
        set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
        scatter_vnchwconv_b16(VA0, VA2, 16, 16, 16);
    }
}

// Transpose [512][innerCol:16] -> split [innerCol 0..7][512] (d0) & [innerCol 8..15][512] (d1) in ONE instruction!
__aicore__ inline void Transpose512x16ToSplitH(uint32_t d0, uint32_t d1, uint32_t src) {
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        in[i] = LargeBandFFT::UbAddr(src + i * 32U);
    }
#pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j) {
        out[j]      = LargeBandFFT::UbAddr(d0 + j * 1024U);
        out[8U + j] = LargeBandFFT::UbAddr(d1 + j * 1024U);
    }
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b16(VA0, VA2, 32, 1, 16);
}

// 16-lane x 512-pt Forward FFT in FP16, scaled by 1/512 (1/8 * 1/4 * 1/16)!
// Input: (kBRe, kBIm) [n:512][lane:16]. Output: (kARe, kAIm) [k:512][lane:16].
__aicore__ inline void Compute512ZeroBGH(uint32_t scr) {
    half hInvSq2  = static_cast<half>(0.70710678118654752440f);
    half hNInvSq2 = static_cast<half>(-0.70710678118654752440f);
    half hC16     = static_cast<half>(0.92387953251128673848f);
    half hNC16    = static_cast<half>(-0.92387953251128673848f);
    half hS16     = static_cast<half>(0.38268343236508977173f);
    half hOne     = static_cast<half>(1.0f);
    half hNOne    = static_cast<half>(-1.0f);
    half hZero    = static_cast<half>(0.0f);
    half hInv8    = static_cast<half>(0.125f);
    half hInv4    = static_cast<half>(0.25f);
    half hInv16   = static_cast<half>(0.0625f);

    Repack512x16ToSplitH(kARe, kScrBG1, kBRe);
    Repack512x16ToSplitH(kAIm, kScrBG0, kBIm);
    PipeBarrier<PIPE_V>();

    // 1. Exact Zero-BG OuterRadix8 -> Re in kBRe(BG1), Im in tmpIm(scr+16640, BG1)
    constexpr uint32_t q = 512U;
    const uint32_t t0_bg0 = scr + 0U;      // BG0 (8192 B)
    const uint32_t t1_bg1 = scr + 8448U;   // BG1 (8192 B)
    const uint32_t tmpIm  = scr + 16640U;  // BG1 (16384 B)

    VAdd(kBRe, 0U,    kARe, 0U,    kScrBG1, 0U,    16);
    VSub(kBRe, 1024U, kARe, 0U,    kScrBG1, 0U,    16);
    VAdd(kBIm, 0U,    kARe, 1024U, kScrBG1, 1024U, 16);
    VSub(kBIm, 1024U, kARe, 1024U, kScrBG1, 1024U, 16);
    VAdd(kBIm, 2048U, kAIm, 0U,    kScrBG0, 0U,    16);
    VSub(kBRe, 3072U, kAIm, 0U,    kScrBG0, 0U,    16);
    VAdd(kBRe, 2048U, kAIm, 1024U, kScrBG0, 1024U, 16);
    VSub(kBIm, 3072U, kAIm, 1024U, kScrBG0, 1024U, 16);
    PipeBarrier<PIPE_V>();

    VAdd(kARe, 0U,         kBRe, 0U,        kBIm, 0U,        8);
    VAdd(kAIm, 2048U,      kBRe, q,         kBIm, q,         8);
    VAdd(kAIm, 0U,         kBIm, 2048U,     kBRe, 2048U,     8);
    VAdd(kARe, 2048U,      kBIm, 2048U + q, kBRe, 2048U + q, 8);
    VSub(kARe, q,          kBRe, 0U,        kBIm, 0U,        8);
    VSub(kARe, 2048U + q,  kBRe, q,         kBIm, q,         8);
    VSub(kAIm, q,          kBIm, 2048U,     kBRe, 2048U,     8);
    VSub(kAIm, 2048U + q,  kBIm, 2048U + q, kBRe, 2048U + q, 8);
    VAdd(kARe, 2U * q,     kBRe, 1024U,     kBIm, 3072U,     8);
    VAdd(kAIm, 2048U+2U*q, kBRe, 1024U + q, kBIm, 3072U + q, 8);
    VSub(kAIm, 2U * q,     kBRe, 3072U,     kBIm, 1024U,     8);
    VSub(kARe, 2048U+2U*q, kBRe, 3072U + q, kBIm, 1024U + q, 8);
    VSub(kARe, 3U * q,     kBRe, 1024U,     kBIm, 3072U,     8);
    VSub(kAIm, 2048U+3U*q, kBRe, 1024U + q, kBIm, 3072U + q, 8);
    VAdd(kAIm, 3U * q,     kBRe, 3072U,     kBIm, 1024U,     8);
    VAdd(kARe, 2048U+3U*q, kBRe, 3072U + q, kBIm, 1024U + q, 8);
    PipeBarrier<PIPE_V>();

    VAdd(t0_bg0, 0U, kAIm, 2048U + 2U * q, kARe, 2048U + 2U * q, 8);
    VSub(t1_bg1, 0U, kARe, 2048U + 2U * q, kAIm, 2048U + 2U * q, 8);
    VSub(t0_bg0, q,  kARe, 2048U + 3U * q, kAIm, 2048U + 3U * q, 8);
    VAdd(t1_bg1, q,  kAIm, 2048U + 3U * q, kARe, 2048U + 3U * q, 8);

    VAdd(kBRe,  0U,    kARe, 0U, kAIm, 2048U,     8);
    VSub(kBRe,  4U*q,  kARe, 0U, kAIm, 2048U,     8);
    VAdd(tmpIm, 0U,    kAIm, 0U, kARe, 2048U,     8);
    VSub(tmpIm, 4U*q,  kAIm, 0U, kARe, 2048U,     8);
    VAdd(kBRe,  2U*q,  kARe, q,  kAIm, 2048U + q, 8);
    VSub(kBRe,  6U*q,  kARe, q,  kAIm, 2048U + q, 8);
    VSub(tmpIm, 2U*q,  kAIm, q,  kARe, 2048U + q, 8);
    VAdd(tmpIm, 6U*q,  kAIm, q,  kARe, 2048U + q, 8);
    PipeBarrier<PIPE_V>();

    VMuls(t1_bg1, 1024U, t0_bg0, 0U, hInvSq2, 16);
    VMuls(t0_bg0, 1024U, t1_bg1, 0U, hInvSq2, 16);
    PipeBarrier<PIPE_V>();

    VAdd(kBRe,  q,     kARe, 2U * q, t1_bg1, 1024U,     8);
    VSub(kBRe,  5U*q,  kARe, 2U * q, t1_bg1, 1024U,     8);
    VAdd(tmpIm, q,     kAIm, 2U * q, t0_bg0, 1024U,     8);
    VSub(tmpIm, 5U*q,  kAIm, 2U * q, t0_bg0, 1024U,     8);
    VAdd(kBRe,  3U*q,  kARe, 3U * q, t1_bg1, 1024U + q, 8);
    VSub(kBRe,  7U*q,  kARe, 3U * q, t1_bg1, 1024U + q, 8);
    VSub(tmpIm, 3U*q,  kAIm, 3U * q, t0_bg0, 1024U + q, 8);
    VAdd(tmpIm, 7U*q,  kAIm, 3U * q, t0_bg0, 1024U + q, 8);
    PipeBarrier<PIPE_V>();

    // 2. Twiddle 1: Zero-BG W_512 (pre-scaled * 1/8!) + branch 0 scaled * 1/8; vmla for Im!
    VMuls(kBRe, 0U, kBRe,  0U, hInv8, 8);
    VMuls(kBIm, 0U, tmpIm, 0U, hInv8, 8);
#pragma unroll
    for (uint32_t h = 0U; h < 2U; ++h) {
        const uint32_t off = 512U + h * 1792U;
        const uint32_t tw  = h * 1792U;
        VMul(kARe, 0U,  kBRe,  off, kW512Re_BG0, tw, 28);
        VMul(kAIm, 0U,  tmpIm, off, kW512Im_BG0, tw, 28);
        VMul(kBIm, off, kBRe,  off, kW512Im_BG0, tw, 28);
        PipeBarrier<PIPE_V>();
        VSub(kBRe, off, kARe, 0U, kAIm, 0U, 28);
        VMla(kBIm, off, tmpIm, off, kW512Re_BG0, tw, 28);
        PipeBarrier<PIPE_V>();
    }

    // 3. Stage 2: Contiguous 8-rep Radix-4 on o1=0..3
    const uint32_t t2_0 = scr + 0U;      // BG0
    const uint32_t t2_1 = scr + 8448U;   // BG1
    const uint32_t t3_0 = scr + 16640U;  // BG1
    const uint32_t t3_1 = scr + 25088U;  // BG0
#pragma unroll
    for (uint32_t h = 0U; h < 2U; ++h) {
        const uint32_t s = h * 64U;
        vadd(UbH(t2_0 + s * 4U),           UbH(kBRe + s * 4U),          UbH(kBRe + (s + 256U) * 4U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbH(t2_0 + (s + 1024U) * 4U), UbH(kBRe + s * 4U),          UbH(kBRe + (s + 256U) * 4U), 8, 1, 1, 1, 16, 64, 64);
        vadd(UbH(t2_1 + s * 4U),           UbH(kBRe + (s + 128U) * 4U), UbH(kBRe + (s + 384U) * 4U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbH(t2_1 + (s + 1024U) * 4U), UbH(kBRe + (s + 128U) * 4U), UbH(kBRe + (s + 384U) * 4U), 8, 1, 1, 1, 16, 64, 64);
        vadd(UbH(t3_0 + s * 4U),           UbH(kBIm + s * 4U),          UbH(kBIm + (s + 256U) * 4U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbH(t3_1 + (s + 1024U) * 4U), UbH(kBIm + s * 4U),          UbH(kBIm + (s + 256U) * 4U), 8, 1, 1, 1, 16, 64, 64);
        vadd(UbH(t3_1 + s * 4U),           UbH(kBIm + (s + 128U) * 4U), UbH(kBIm + (s + 384U) * 4U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbH(t3_0 + (s + 1024U) * 4U), UbH(kBIm + (s + 128U) * 4U), UbH(kBIm + (s + 384U) * 4U), 8, 1, 1, 1, 16, 64, 64);
    }
    PipeBarrier<PIPE_V>();
    VAdd(kBRe, 0U,    t2_0, 0U,    t2_1, 0U,    16);
    VSub(kBRe, 2048U, t2_0, 0U,    t2_1, 0U,    16);
    VAdd(kBIm, 0U,    t3_0, 0U,    t3_1, 0U,    16);
    VSub(kBIm, 2048U, t3_0, 0U,    t3_1, 0U,    16);
    VAdd(kBRe, 1024U, t2_0, 1024U, t3_0, 1024U, 16);
    VSub(kBRe, 3072U, t2_0, 1024U, t3_0, 1024U, 16);
    VSub(kBIm, 1024U, t3_1, 1024U, t2_1, 1024U, 16);
    VAdd(kBIm, 3072U, t3_1, 1024U, t2_1, 1024U, 16);
    PipeBarrier<PIPE_V>();

    // 4. Twiddle 2: Contiguous Zero-BG W_64 (pre-scaled * 1/4!) + branch 0 scaled * 1/4
    VMuls(kBRe, 0U, kBRe, 0U, hInv4, 16);
    VMuls(kBIm, 0U, kBIm, 0U, hInv4, 16);
    const uint32_t mT0 = scr + 0U;      // BG0 (12288 B)
    const uint32_t mT1 = scr + 12544U;  // BG1 (12288 B)
#pragma unroll
    for (uint32_t k1 = 1U; k1 < 4U; ++k1) {
        const uint32_t off  = k1 * 1024U;
        const uint32_t tOff = (k1 - 1U) * 1024U;
#pragma unroll
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t s  = h * 64U;
            const uint32_t tw = ((k1 - 1U) * 2U + h) * 128U;
            const uint32_t twReForBRe = (h == 0U) ? kTw64Re_BG0 : kTw64Re_BG1;
            const uint32_t twImForBIm = (h == 0U) ? kTw64Im_BG1 : kTw64Im_BG0;
            const uint32_t twImForBRe = (h == 0U) ? kTw64Im_BG0 : kTw64Im_BG1;
            const uint32_t twReForBIm = (h == 0U) ? kTw64Re_BG1 : kTw64Re_BG0;
            vmul(UbH(mT0  + (tOff + s) * 4U), UbH(kBRe + (off + s) * 4U), UbH(twReForBRe + tw * 4U), 8, 1, 1, 1, 16, 16, 0);
            vmul(UbH(mT1  + (tOff + s) * 4U), UbH(kBIm + (off + s) * 4U), UbH(twImForBIm + tw * 4U), 8, 1, 1, 1, 16, 16, 0);
            vmul(UbH(kARe + (tOff + s) * 4U), UbH(kBRe + (off + s) * 4U), UbH(twImForBRe + tw * 4U), 8, 1, 1, 1, 16, 16, 0);
            vmul(UbH(kAIm + (tOff + s) * 4U), UbH(kBIm + (off + s) * 4U), UbH(twReForBIm + tw * 4U), 8, 1, 1, 1, 16, 16, 0);
        }
    }
    PipeBarrier<PIPE_V>();
    VSub(kBRe, 1024U, mT0,  0U, mT1,  0U, 48);
    VAdd(kBIm, 1024U, kARe, 0U, kAIm, 0U, 48);
    PipeBarrier<PIPE_V>();

    // 5. Transpose [512, 16] -> split [0..7][512] & [8..15][512] in ONE instruction per component!
    Transpose512x16ToSplitH(kARe, kScrBG1, kBRe);
    Transpose512x16ToSplitH(kAIm, kScrBG0, kBIm);
    PipeBarrier<PIPE_V>();
    vadds(UbH(kBRe), UbH(kScrBG1), hZero, 32, 1, 1, 8, 8);
    vadds(UbH(kBIm), UbH(kScrBG0), hZero, 32, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // 6. Stage 3: Exact Zero-BG OuterRadix16 -> CONTIGUOUS kARe(BG0), kAIm(BG1) [k:512][lane:16]
    VAdd(t2_0, 0U,    kARe, 0U,    kBRe, 0U,    16);
    VSub(t2_0, 1024U, kARe, 0U,    kBRe, 0U,    16);
    VAdd(t2_1, 0U,    kARe, 1024U, kBRe, 1024U, 16);
    VSub(t2_1, 1024U, kARe, 1024U, kBRe, 1024U, 16);
    VAdd(t3_0, 0U,    kAIm, 0U,    kBIm, 0U,    16);
    VSub(t3_1, 1024U, kAIm, 0U,    kBIm, 0U,    16);
    VAdd(t3_1, 0U,    kAIm, 1024U, kBIm, 1024U, 16);
    VSub(t3_0, 1024U, kAIm, 1024U, kBIm, 1024U, 16);
    PipeBarrier<PIPE_V>();

#pragma unroll
    for (uint32_t m = 0U; m < 4U; ++m) {
        const uint32_t src = m * 256U;
        const uint32_t dRe = (m < 2U) ? kARe : kBRe;
        const uint32_t dIm = (m < 2U) ? kAIm : kBIm;
        const uint32_t dstBase = (m & 1U) * 1024U;
        VAdd(dRe, dstBase + 0U,   t2_0, src,         t2_1, src,         4);
        VAdd(dIm, dstBase + 0U,   t3_0, src,         t3_1, src,         4);
        VAdd(dRe, dstBase + 256U, t2_0, src + 1024U, t3_0, src + 1024U, 4);
        VSub(dIm, dstBase + 256U, t3_1, src + 1024U, t2_1, src + 1024U, 4);
        VSub(dRe, dstBase + 512U, t2_0, src,         t2_1, src,         4);
        VSub(dIm, dstBase + 512U, t3_0, src,         t3_1, src,         4);
        VSub(dRe, dstBase + 768U, t2_0, src + 1024U, t3_0, src + 1024U, 4);
        VAdd(dIm, dstBase + 768U, t3_1, src + 1024U, t2_1, src + 1024U, 4);
    }
    PipeBarrier<PIPE_V>();

    VAdd(t2_0, 0U,   kARe, 1536U, kAIm, 1536U, 4);
    VSub(t3_0, 0U,   kAIm, 1536U, kARe, 1536U, 4);
    VAdd(t2_0, 256U, kBRe, 256U,  kBIm, 256U,  4);
    VSub(t3_0, 256U, kBIm, 256U,  kBRe, 256U,  4);
    VSub(t2_0, 512U, kBIm, 768U,  kBRe, 768U,  4);
    VAdd(t3_0, 512U, kBRe, 768U,  kBIm, 768U,  4);
    VSub(t2_0, 768U, kBIm, 1536U, kBRe, 1536U, 4);
    VAdd(t3_0, 768U, kBRe, 1536U, kBIm, 1536U, 4);

    VMuls(t2_0, 1024U, kARe, 1280U, hC16,  4);
    VMuls(t3_0, 1024U, kAIm, 1280U, hS16,  4);
    VMuls(t2_0, 1280U, kAIm, 1280U, hC16,  4);
    VMuls(t3_0, 1280U, kARe, 1280U, hS16,  4);

    VMuls(t2_0, 1536U, kARe, 1792U, hS16,  4);
    VMuls(t3_0, 1536U, kAIm, 1792U, hC16,  4);
    VMuls(t2_0, 1792U, kAIm, 1792U, hS16,  4);
    VMuls(t3_0, 1792U, kARe, 1792U, hC16,  4);

    VMuls(t2_1, 0U,   kBRe, 1280U, hS16,  4);
    VMuls(t3_1, 0U,   kBIm, 1280U, hC16,  4);
    VMuls(t2_1, 256U, kBIm, 1280U, hS16,  4);
    VMuls(t3_1, 256U, kBRe, 1280U, hC16,  4);

    VMuls(t2_1, 512U, kBRe, 1792U, hNC16, 4);
    VMuls(t3_1, 512U, kBIm, 1792U, hS16,  4);
    VMuls(t2_1, 768U, kBRe, 1792U, hS16,  4);
    VMuls(t3_1, 768U, kBIm, 1792U, hC16,  4);

    VMuls(t2_1, 1024U, kBRe, 512U, hNOne, 4);
    VMuls(t3_1, 1024U, kBIm, 512U, hOne,  4);
    PipeBarrier<PIPE_V>();

    VMuls(kARe, 1536U, t2_0, 0U,    hInvSq2,  4);
    VMuls(kAIm, 1536U, t3_0, 0U,    hInvSq2,  4);
    VMuls(kBRe, 256U,  t2_0, 256U,  hInvSq2,  4);
    VMuls(kBIm, 256U,  t3_0, 256U,  hInvSq2,  4);
    VMuls(kBRe, 768U,  t2_0, 512U,  hInvSq2,  4);
    VMuls(kBIm, 768U,  t3_0, 512U,  hNInvSq2, 4);
    VMuls(kBRe, 1536U, t2_0, 768U,  hInvSq2,  4);
    VMuls(kBIm, 1536U, t3_0, 768U,  hNInvSq2, 4);

    VAdd(kARe, 1280U, t2_0, 1024U, t3_0, 1024U, 4);
    VSub(kAIm, 1280U, t2_0, 1280U, t3_0, 1280U, 4);
    VAdd(kARe, 1792U, t2_0, 1536U, t3_0, 1536U, 4);
    VSub(kAIm, 1792U, t2_0, 1792U, t3_0, 1792U, 4);
    VAdd(kBRe, 1280U, t2_1, 0U,    t3_1, 0U,    4);
    VSub(kBIm, 1280U, t2_1, 256U,  t3_1, 256U,  4);
    VSub(kBRe, 1792U, t2_1, 512U,  t3_1, 512U,  4);
    VSub(kBIm, 1792U, t2_1, 768U,  t3_1, 768U,  4);

    VMuls(kBRe, 512U, t3_1, 1024U, hOne, 4);
    VMuls(kBIm, 512U, t2_1, 1024U, hOne, 4);
    PipeBarrier<PIPE_V>();

    VAdd(t2_0, 0U,    kARe, 0U,    kBRe, 0U,    16);
    VSub(t2_0, 1024U, kARe, 0U,    kBRe, 0U,    16);
    VAdd(t2_1, 0U,    kARe, 1024U, kBRe, 1024U, 16);
    VSub(t2_1, 1024U, kARe, 1024U, kBRe, 1024U, 16);
    VAdd(t3_0, 0U,    kAIm, 0U,    kBIm, 0U,    16);
    VSub(t3_1, 1024U, kAIm, 0U,    kBIm, 0U,    16);
    VAdd(t3_1, 0U,    kAIm, 1024U, kBIm, 1024U, 16);
    VSub(t3_0, 1024U, kAIm, 1024U, kBIm, 1024U, 16);
    PipeBarrier<PIPE_V>();

    VAdd(kARe, 0U,    t2_0, 0U,    t2_1, 0U,    16);
    VSub(kARe, 2048U, t2_0, 0U,    t2_1, 0U,    16);
    VAdd(kAIm, 0U,    t3_0, 0U,    t3_1, 0U,    16);
    VSub(kAIm, 2048U, t3_0, 0U,    t3_1, 0U,    16);
    VAdd(kARe, 1024U, t2_0, 1024U, t3_0, 1024U, 16);
    VSub(kARe, 3072U, t2_0, 1024U, t3_0, 1024U, 16);
    VSub(kAIm, 1024U, t3_1, 1024U, t2_1, 1024U, 16);
    VAdd(kAIm, 3072U, t3_1, 1024U, t2_1, 1024U, 16);
    PipeBarrier<PIPE_V>();
    // Scale by 1/16 -> total 512-pt scale = 1/8 * 1/4 * 1/16 = 1/512!
    VMuls(kARe, 0U, kARe, 0U, hInv16, 64);
    VMuls(kAIm, 0U, kAIm, 0U, hInv16, 64);
    PipeBarrier<PIPE_V>();
}
} // namespace Fast512H

__aicore__ inline void SignalBatchAiv(uint32_t &nextSignalBatch, uint32_t B) {
    CrossCoreSetFlag<2, PIPE_MTE3>(static_cast<uint16_t>(nextSignalBatch & 3U));
    ++nextSignalBatch;
    if (B > 32U && nextSignalBatch >= 4U && (nextSignalBatch & 3U) == 0U && nextSignalBatch < B) {
        CrossCoreWaitFlag(8U);
    }
}

// 8 rows/tile x 1024-pt FP16 Row IFFT -> 32 KiB FP16 strips!
__aicore__ inline void RunAivContinuous1024(__gm__ float *xGm, __gm__ half *yHalf,
                                            uint32_t B, uint32_t N, uint32_t core, uint32_t cores) {
    namespace F = Fast512H;
    constexpr uint32_t kRows = 8U;
    constexpr uint64_t kTileFloats = static_cast<uint64_t>(kRows) * 1024ULL * 2ULL; // 16384 floats = 64 KiB
    constexpr uint64_t kHalfFloats = kTileFloats / 2ULL;                            //  8192 floats = 32 KiB
    constexpr uint64_t kTileHalfs  = static_cast<uint64_t>(kRows) * 1024ULL * 4ULL; // 32768 halves (64 KiB slot)
    const uint32_t tilesPerBatch = N / kRows;
    const uint32_t totalTiles = B * tilesPerBatch;

    uint32_t nextSignalBatch = 0U;
    uint32_t nextBoundary = tilesPerBatch;
    while (nextSignalBatch < B && core >= nextBoundary) {
        SignalBatchAiv(nextSignalBatch, B);
        nextBoundary += tilesPerBatch;
    }
    if (core >= totalTiles) {
        while (nextSignalBatch < B) SignalBatchAiv(nextSignalBatch, B);
        return;
    }

    // Prefetch first tile Part 0 (32 KiB = rows 0..3) into kIo0
    copy_gm_to_ubuf(LargeBandFFT::UbF(F::kIo0), xGm + static_cast<uint64_t>(core) * kTileFloats, 0, 1, 1024, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto ign = UbU16(F::kScrBG0);
    half hZero = static_cast<half>(0.0f);
    half hNOne = static_cast<half>(-1.0f);
    half hHalf = static_cast<half>(0.5f);
    half hNHalf = static_cast<half>(-0.5f);

    for (uint32_t tile = core, index = 0U; tile < totalTiles; tile += cores, ++index) {
        const bool odd = (index & 1U) != 0U;
        const uint32_t p0Buf  = odd ? F::kIo1 : F::kIo0; // holds this tile's Part 0 (and becomes scr + outBuf!)
        const uint32_t p1Buf  = odd ? F::kIo0 : F::kIo1; // loads this tile's Part 1, then prefetches next tile Part 0!
        const auto evP0  = odd ? EVENT_ID1 : EVENT_ID0;
        const auto evP1  = odd ? EVENT_ID0 : EVENT_ID1;

        // Issue Part 1 DMA (rows 4..7) into p1Buf
        if (index != 0U) WaitFlag<HardEvent::MTE3_MTE2>(evP1);
        copy_gm_to_ubuf(LargeBandFFT::UbF(p1Buf),
                        xGm + static_cast<uint64_t>(tile) * kTileFloats + kHalfFloats, 0, 1, 1024, 0, 0);
        SetFlag<HardEvent::MTE2_V>(evP1);

        // Convert Part 0 (p0Buf 32KiB FP32) -> kARe (16KiB FP16)
        WaitFlag<HardEvent::MTE2_V>(evP0);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322f16(UbH(F::kARe), LargeBandFFT::UbF(p0Buf), 128, 1, 1, 4, 8);
        // Convert Part 1 (p1Buf 32KiB FP32) -> kAIm (16KiB FP16)
        WaitFlag<HardEvent::MTE2_V>(evP1);
        vconv_f322f16(UbH(F::kAIm), LargeBandFFT::UbF(p1Buf), 128, 1, 1, 4, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        // p1Buf is now free -> immediately prefetch NEXT tile's Part 0 into p1Buf!
        if (tile + cores < totalTiles) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
            copy_gm_to_ubuf(LargeBandFFT::UbF(p1Buf),
                            xGm + static_cast<uint64_t>(tile + cores) * kTileFloats, 0, 1, 1024, 0, 0);
            SetFlag<HardEvent::MTE2_V>(evP1);
        }
        PipeBarrier<PIPE_V>();

        // Deinterleave AoS FP16 (kARe: rows 0..3, kAIm: rows 4..7) -> planar (kBRe, kBIm) [row:8][n:1024]
        vreducev2(UbU16(F::kBRe),          UbU16(F::kARe), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kBIm),          UbU16(F::kARe), ign, 64, 1, 2, 8, 0);
        vreducev2(UbU16(F::kBRe + 8192U),  UbU16(F::kAIm), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kBIm + 8192U),  UbU16(F::kAIm), ign, 64, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        // Split even/odd -> kARe [even:8x512, odd:8x512], kAIm [even:8x512, odd:8x512]
        vreducev2(UbU16(F::kARe),         UbU16(F::kBRe), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kARe + 8192U), UbU16(F::kBRe), ign, 64, 1, 2, 8, 0);
        vreducev2(UbU16(F::kAIm),         UbU16(F::kBIm), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kAIm + 8192U), UbU16(F::kBIm), ign, 64, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        // Transpose [16 lanes][512] -> [512][16 lanes] in (kBRe, kBIm) & conjugate Im!
        F::Transpose16x512H(F::kBRe, F::kARe);
        F::Transpose16x512H(F::kBIm, F::kAIm);
        PipeBarrier<PIPE_V>();
        vmuls(UbH(F::kBIm), UbH(F::kBIm), hNOne, 64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        // 16-lane x 512-pt FP16 FFT (1/512 scaled!) using p0Buf as scratch
        F::Compute512ZeroBGH(p0Buf);

        // Unpack [512][16 lanes] -> [16 lanes][512] in (kBRe, kBIm)
        F::Unpack512PlanesH(F::kBRe, F::kARe);
        F::Unpack512PlanesH(F::kBIm, F::kAIm);
        PipeBarrier<PIPE_V>();

        // Zero-BG Radix-2 merge for 8 rows (even: lanes 0..7 = 8KiB, odd: lanes 8..15 = 8KiB)
        // Copy odd Im (kBIm+8192, BG0) -> kScrBG1 (BG1)
        vadds(UbH(F::kScrBG1), UbH(F::kBIm + 8192U), hZero, 32, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        const uint32_t wRe = F::kMergeBuf;
        const uint32_t wIm = F::kMergeBuf + 1024U;
        const uint32_t p0 = p0Buf + 0U;      // BG0 (8KiB)
        const uint32_t p1 = p0Buf + 8448U;   // BG1 (8KiB)
        const uint32_t p2 = p0Buf + 25088U;  // BG0 (8KiB)
#pragma unroll
        for (uint32_t row = 0U; row < 8U; ++row) {
            const uint32_t rOff = row * 1024U;
            vmul(UbH(p0 + rOff), UbH(F::kBRe + 8192U + rOff), UbH(wRe), 4, 1, 1, 1, 8, 8, 8);
            vmul(UbH(p1 + rOff), UbH(F::kScrBG1 + rOff),      UbH(wIm), 4, 1, 1, 1, 8, 8, 8);
            vmul(UbH(p2 + rOff), UbH(F::kBRe + 8192U + rOff), UbH(wIm), 4, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vsub(UbH(F::kScrBG0), UbH(p0), UbH(p1), 32, 1, 1, 1, 8, 8, 8);
#pragma unroll
        for (uint32_t row = 0U; row < 8U; ++row) {
            const uint32_t rOff = row * 1024U;
            vmla(UbH(p2 + rOff), UbH(F::kScrBG1 + rOff), UbH(wRe), 4, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vadds(UbH(F::kScrBG1), UbH(p2), hZero, 32, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

#pragma unroll
        for (uint32_t row = 0U; row < 8U; ++row) {
            const uint32_t rOff = row * 1024U;
            const uint32_t out  = 2U * row * 1024U;
            vadd(UbH(F::kARe + out),         UbH(F::kBRe + rOff), UbH(F::kScrBG0 + rOff), 4, 1, 1, 1, 8, 8, 8);
            vsub(UbH(F::kARe + out + 1024U), UbH(F::kBRe + rOff), UbH(F::kScrBG0 + rOff), 4, 1, 1, 1, 8, 8, 8);
            vadd(UbH(F::kAIm + out),         UbH(F::kBIm + rOff), UbH(F::kScrBG1 + rOff), 4, 1, 1, 1, 8, 8, 8);
            vsub(UbH(F::kAIm + out + 1024U), UbH(F::kBIm + rOff), UbH(F::kScrBG1 + rOff), 4, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        // Final 1/2 scale + conjugate back -> exact 1/1024 IFFT!
        vmuls(UbH(F::kARe), UbH(F::kARe), hHalf,  64, 1, 1, 8, 8);
        vmuls(UbH(F::kAIm), UbH(F::kAIm), hNHalf, 64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        // Native 16-bit interleave (kARe, kAIm) -> 32 KiB AoS FP16 in p0Buf!
#pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            const uint32_t pos = i * 1024U;
            vgather(UbU16(p0Buf + 2U * pos), LargeBandFFT::UbU32(F::kInterMap),
                    LargeBandFFT::UbAddr(F::kARe + pos), 8, 8);
        }
        SetFlag<HardEvent::V_MTE3>(evP0);
        WaitFlag<HardEvent::V_MTE3>(evP0);
        copy_ubuf_to_gm(yHalf + static_cast<uint64_t>(tile) * kTileHalfs, UbH(p0Buf), 0, 256, 4, 0, 4);

        const uint32_t nextTile = tile + cores;
        while (nextSignalBatch < B && (nextTile >= totalTiles || nextTile >= nextBoundary)) {
            SignalBatchAiv(nextSignalBatch, B);
            nextBoundary += tilesPerBatch;
        }
        if (nextTile < totalTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(evP0);
        }
    }
    while (nextSignalBatch < B) SignalBatchAiv(nextSignalBatch, B);
}

// Helper: multiply 4 rows (4 * 1024B = 4096B = 16 reps) in-place by 1024B twiddle (wRe, wIm) using vmla!
__aicore__ inline void MulTw512_4RowsH(uint32_t re, uint32_t im, uint32_t wRe, uint32_t wIm, uint32_t scr) {
    const uint32_t t0 = scr + 0U;     // 4096 B
    const uint32_t t1 = scr + 4352U;  // 4096 B
    const uint32_t t2 = scr + 8704U;  // 4096 B
#pragma unroll
    for (uint32_t r = 0U; r < 4U; ++r) {
        const uint32_t o = r * 1024U;
        vmul(UbH(t0 + o), UbH(re + o), UbH(wRe), 4, 1, 1, 1, 8, 8, 8);
        vmul(UbH(t1 + o), UbH(im + o), UbH(wIm), 4, 1, 1, 1, 8, 8, 8);
        vmul(UbH(t2 + o), UbH(re + o), UbH(wIm), 4, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    vsub(UbH(re), UbH(t0), UbH(t1), 16, 1, 1, 1, 8, 8, 8);
#pragma unroll
    for (uint32_t r = 0U; r < 4U; ++r) {
        const uint32_t o = r * 1024U;
        vmla(UbH(t2 + o), UbH(im + o), UbH(wRe), 4, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();
    half hZero = static_cast<half>(0.0f);
    vadds(UbH(im), UbH(t2), hZero, 16, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
}

// Input: conjugated planar [n:512][mod4:4][row:4] in kBRe/kBIm.
// Output: four natural-order interleaved FP16 rows in p0Buf.
__aicore__ inline void FinishRows2048H(uint32_t p0Buf) {
    namespace F = Fast512H;
    half hQtr = static_cast<half>(0.25f);
    half hNQtr = static_cast<half>(-0.25f);
    // 16-lane x 512-pt FP16 FFT (1/512 scaled).
    F::Compute512ZeroBGH(p0Buf);

    // Unpack [512][16 lanes] -> [mod4:4][row:4][512] in (kBRe, kBIm).
    F::Unpack512PlanesH(F::kBRe, F::kARe);
    F::Unpack512PlanesH(F::kBIm, F::kAIm);
    PipeBarrier<PIPE_V>();

    MulTw512_4RowsH(F::kBRe +  4096U, F::kBIm +  4096U, F::kMergeBuf,   F::kMergeBuf + 1024U, p0Buf);
    MulTw512_4RowsH(F::kBRe +  8192U, F::kBIm +  8192U, F::kMergeBuf + 2048U, F::kMergeBuf + 3072U, p0Buf);
    MulTw512_4RowsH(F::kBRe + 12288U, F::kBIm + 12288U, F::kMergeW3Buf, F::kMergeW3Buf + 1024U, p0Buf);

    // Batched radix-4 across all four rows (16 repeats per 4096-byte branch).
    const uint32_t e0R = p0Buf + 0U * 4096U;
    const uint32_t e1R = p0Buf + 1U * 4096U;
    const uint32_t o0R = p0Buf + 2U * 4096U;
    const uint32_t o1R = p0Buf + 3U * 4096U;
    const uint32_t e0I = p0Buf + 4U * 4096U;
    const uint32_t e1I = p0Buf + 5U * 4096U;
    const uint32_t o0I = p0Buf + 6U * 4096U;
    const uint32_t o1I = p0Buf + 7U * 4096U;
    vadd(UbH(e0R), UbH(F::kBRe +    0U), UbH(F::kBRe +  8192U), 16, 1, 1, 1, 8, 8, 8);
    vsub(UbH(e1R), UbH(F::kBRe +    0U), UbH(F::kBRe +  8192U), 16, 1, 1, 1, 8, 8, 8);
    vadd(UbH(o0R), UbH(F::kBRe + 4096U), UbH(F::kBRe + 12288U), 16, 1, 1, 1, 8, 8, 8);
    vsub(UbH(o1R), UbH(F::kBRe + 4096U), UbH(F::kBRe + 12288U), 16, 1, 1, 1, 8, 8, 8);
    vadd(UbH(e0I), UbH(F::kBIm +    0U), UbH(F::kBIm +  8192U), 16, 1, 1, 1, 8, 8, 8);
    vsub(UbH(e1I), UbH(F::kBIm +    0U), UbH(F::kBIm +  8192U), 16, 1, 1, 1, 8, 8, 8);
    vadd(UbH(o0I), UbH(F::kBIm + 4096U), UbH(F::kBIm + 12288U), 16, 1, 1, 1, 8, 8, 8);
    vsub(UbH(o1I), UbH(F::kBIm + 4096U), UbH(F::kBIm + 12288U), 16, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // Write natural order [row:4][q:4][512] into (kARe, kAIm).
#pragma unroll
    for (uint32_t row = 0U; row < 4U; ++row) {
        const uint32_t s = row * 1024U;
        const uint32_t d = row * 4096U;
        vadd(UbH(F::kARe + d +    0U), UbH(e0R + s), UbH(o0R + s), 4, 1, 1, 1, 8, 8, 8);
        vsub(UbH(F::kARe + d + 2048U), UbH(e0R + s), UbH(o0R + s), 4, 1, 1, 1, 8, 8, 8);
        vadd(UbH(F::kAIm + d +    0U), UbH(e0I + s), UbH(o0I + s), 4, 1, 1, 1, 8, 8, 8);
        vsub(UbH(F::kAIm + d + 2048U), UbH(e0I + s), UbH(o0I + s), 4, 1, 1, 1, 8, 8, 8);
        vadd(UbH(F::kARe + d + 1024U), UbH(e1R + s), UbH(o1I + s), 4, 1, 1, 1, 8, 8, 8);
        vsub(UbH(F::kARe + d + 3072U), UbH(e1R + s), UbH(o1I + s), 4, 1, 1, 1, 8, 8, 8);
        vsub(UbH(F::kAIm + d + 1024U), UbH(e1I + s), UbH(o1R + s), 4, 1, 1, 1, 8, 8, 8);
        vadd(UbH(F::kAIm + d + 3072U), UbH(e1I + s), UbH(o1R + s), 4, 1, 1, 1, 8, 8, 8);
    }
    PipeBarrier<PIPE_V>();

    // Final 1/4 scale and conjugate back for the normalized 1/2048 IFFT.
    vmuls(UbH(F::kARe), UbH(F::kARe), hQtr,  64, 1, 1, 8, 8);
    vmuls(UbH(F::kAIm), UbH(F::kAIm), hNQtr, 64, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // Per repeat, visit two 16-half blocks from each row and component.
    // b16: [row][block][component][j] -> [j][row][block][component].
    // Each adjacent Re/Im pair in scratch is now one word for b32.
    uint64_t planar[16], scratch[16], aos[16];
#pragma unroll
    for (uint32_t i = 0U; i < 16U; ++i) {
        const uint32_t plane = (i & 1U) == 0U ? F::kARe : F::kAIm;
        planar[i] = LargeBandFFT::UbAddr(plane + (i >> 2U) * 4096U + ((i >> 1U) & 1U) * 32U);
        scratch[i] = LargeBandFFT::UbAddr((i < 8U ? F::kBRe : F::kBIm) + (i & 7U) * 32U);
        aos[i] = LargeBandFFT::UbAddr(p0Buf + (i >> 2U) * 8192U + (i & 3U) * 32U);
    }
    set_va_reg_sb(VA0, scratch); set_va_reg_sb(VA1, scratch + 8);
    set_va_reg_sb(VA2, planar);  set_va_reg_sb(VA3, planar + 8);
    scatter_vnchwconv_b16(VA0, VA2, 64, 8, 2);
    PipeBarrier<PIPE_V>();

    // b32: in[j][2*row+block] -> out[4*row+2*block+j/8][j%8].
    set_va_reg_sb(VA0, aos);     set_va_reg_sb(VA1, aos + 8);
    set_va_reg_sb(VA2, scratch); set_va_reg_sb(VA3, scratch + 8);
    scatter_vnchwconv_b32(VA0, VA2, 64, 4, 8);
}

// 4 rows/tile x 2048-pt FP16 Row IFFT -> 32 KiB FP16 strips!
__aicore__ inline void RunAivContinuous2048(__gm__ float *xGm, __gm__ half *yHalf,
                                            uint32_t B, uint32_t N, uint32_t core, uint32_t cores) {
    namespace F = Fast512H;
    constexpr uint32_t kRows = 4U;
    constexpr uint64_t kTileFloats = static_cast<uint64_t>(kRows) * 2048ULL * 2ULL; // 16384 floats = 64 KiB
    constexpr uint64_t kHalfFloats = kTileFloats / 2ULL;
    constexpr uint64_t kTileHalfs  = static_cast<uint64_t>(kRows) * 2048ULL * 4ULL; // 32768 halves
    const uint32_t tilesPerBatch = N / kRows;
    const uint32_t totalTiles = B * tilesPerBatch;

    uint32_t nextSignalBatch = 0U;
    uint32_t nextBoundary = tilesPerBatch;
    while (nextSignalBatch < B && core >= nextBoundary) {
        SignalBatchAiv(nextSignalBatch, B);
        nextBoundary += tilesPerBatch;
    }
    if (core >= totalTiles) {
        while (nextSignalBatch < B) SignalBatchAiv(nextSignalBatch, B);
        return;
    }

    copy_gm_to_ubuf(LargeBandFFT::UbF(F::kIo0), xGm + static_cast<uint64_t>(core) * kTileFloats, 0, 1, 1024, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto ign = UbU16(F::kScrBG0);
    half hNOne   = static_cast<half>(-1.0f);

    for (uint32_t tile = core, index = 0U; tile < totalTiles; tile += cores, ++index) {
        const bool odd = (index & 1U) != 0U;
        const uint32_t p0Buf = odd ? F::kIo1 : F::kIo0;
        const uint32_t p1Buf = odd ? F::kIo0 : F::kIo1;
        const auto evP0 = odd ? EVENT_ID1 : EVENT_ID0;
        const auto evP1 = odd ? EVENT_ID0 : EVENT_ID1;

        if (index != 0U) WaitFlag<HardEvent::MTE3_MTE2>(evP1);
        copy_gm_to_ubuf(LargeBandFFT::UbF(p1Buf),
                        xGm + static_cast<uint64_t>(tile) * kTileFloats + kHalfFloats, 0, 1, 1024, 0, 0);
        SetFlag<HardEvent::MTE2_V>(evP1);

        WaitFlag<HardEvent::MTE2_V>(evP0);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322f16(UbH(F::kARe), LargeBandFFT::UbF(p0Buf), 128, 1, 1, 4, 8);
        WaitFlag<HardEvent::MTE2_V>(evP1);
        vconv_f322f16(UbH(F::kAIm), LargeBandFFT::UbF(p1Buf), 128, 1, 1, 4, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        if (tile + cores < totalTiles) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
            copy_gm_to_ubuf(LargeBandFFT::UbF(p1Buf),
                            xGm + static_cast<uint64_t>(tile + cores) * kTileFloats, 0, 1, 1024, 0, 0);
            SetFlag<HardEvent::MTE2_V>(evP1);
        }
        PipeBarrier<PIPE_V>();

        // Deinterleave AoS FP16 -> planar (kBRe, kBIm) [row:4][n:2048]
        vreducev2(UbU16(F::kBRe),         UbU16(F::kARe), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kBIm),         UbU16(F::kARe), ign, 64, 1, 2, 8, 0);
        vreducev2(UbU16(F::kBRe + 8192U), UbU16(F::kAIm), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kBIm + 8192U), UbU16(F::kAIm), ign, 64, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        // Split mod 2 -> (kARe, kAIm)
        vreducev2(UbU16(F::kARe),         UbU16(F::kBRe), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kARe + 8192U), UbU16(F::kBRe), ign, 64, 1, 2, 8, 0);
        vreducev2(UbU16(F::kAIm),         UbU16(F::kBIm), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kAIm + 8192U), UbU16(F::kBIm), ign, 64, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        // Split mod 4 -> p0Buf (0..16383: Re, 16640..33023: Im): [mod4:0,1,2,3][row:4][512]
        vreducev2(UbU16(p0Buf),                  UbU16(F::kARe), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(p0Buf + 8192U),          UbU16(F::kARe), ign, 64, 1, 2, 8, 0);
        vreducev2(UbU16(p0Buf + 16640U),         UbU16(F::kAIm), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(p0Buf + 16640U + 8192U), UbU16(F::kAIm), ign, 64, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        // Transpose [16 lanes][512] -> [512][16 lanes] in (kBRe, kBIm) & conjugate Im!
        F::Transpose16x512H(F::kBRe, p0Buf);
        F::Transpose16x512H(F::kBIm, p0Buf + 16640U);
        PipeBarrier<PIPE_V>();
        vmuls(UbH(F::kBIm), UbH(F::kBIm), hNOne, 64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        FinishRows2048H(p0Buf);
        SetFlag<HardEvent::V_MTE3>(evP0);
        WaitFlag<HardEvent::V_MTE3>(evP0);
        copy_ubuf_to_gm(yHalf + static_cast<uint64_t>(tile) * kTileHalfs, UbH(p0Buf), 0, 256, 4, 0, 4);

        const uint32_t nextTile = tile + cores;
        while (nextSignalBatch < B && (nextTile >= totalTiles || nextTile >= nextBoundary)) {
            SignalBatchAiv(nextSignalBatch, B);
            nextBoundary += tilesPerBatch;
        }
        if (nextTile < totalTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(evP0);
        }
    }
    while (nextSignalBatch < B) SignalBatchAiv(nextSignalBatch, B);
}

// ==================== AIC Pass 2: Pipelined FP16 Cube Column IFFT (N in {64, 128, 256, 512}) ====================

template <uint32_t N, uint32_t RtStart, uint32_t RtCount>
constexpr Table<uint16_t, RtCount * 2U * 64U * N> MakeLeftHalfInvTiles() {
    constexpr uint32_t kRTile = 64U;
    constexpr uint32_t kKTile = 64U;
    constexpr uint32_t kParts = N / kKTile;
    constexpr uint32_t kTileElems = kRTile * kKTile;
    constexpr auto roots = LargeBandFFT::MakeQuarterCos8192();
    constexpr double invN = 1.0 / static_cast<double>(N);
    uint16_t cHalf[N]{};
    uint16_t sHalf[N]{};
    for (uint32_t i = 0U; i < N; ++i) {
        const uint32_t ph = (i * (8192U / N)) & 8191U;
        cHalf[i] = PureAicSmall::SplitHalfBits(static_cast<double>(LargeBandFFT::Cos8192(roots, ph)) * invN);
        sHalf[i] = PureAicSmall::SplitHalfBits(-static_cast<double>(LargeBandFFT::NegSin8192(roots, ph)) * invN);
    }
    Table<uint16_t, RtCount * 2U * kRTile * N> res{};
    for (uint32_t rt = 0U; rt < RtCount; ++rt) {
        for (uint32_t r = 0U; r < kRTile; ++r) {
            const uint32_t row = (RtStart + rt) * kRTile + r;
            const uint32_t rBlk = (r / 16U) * (kKTile / 16U);
            const uint32_t rMod = r % 16U;
            for (uint32_t col = 0U; col < N; ++col) {
                const uint32_t p = (row * col) & (N - 1U);
                const uint32_t k = col % kKTile;
                const uint32_t off = ((rBlk + k / 16U) * 16U + rMod) * 16U + (k % 16U);
                const uint32_t base = (rt * kParts * 2U + (col / kKTile) * 2U) * kTileElems + off;
                res.values[base] = cHalf[p];
                res.values[base + kTileElems] = sHalf[p];
            }
        }
    }
    return res;
}

alignas(4096) static __gm__ constexpr auto kLeft64H   = MakeLeftHalfInvTiles<64U, 0U, 1U>();
alignas(4096) static __gm__ constexpr auto kLeft128H  = MakeLeftHalfInvTiles<128U, 0U, 2U>();
alignas(4096) static __gm__ constexpr auto kLeft256H0 = MakeLeftHalfInvTiles<256U, 0U, 2U>();
alignas(4096) static __gm__ constexpr auto kLeft256H1 = MakeLeftHalfInvTiles<256U, 2U, 2U>();
alignas(4096) static __gm__ constexpr auto kLeft512H0 = MakeLeftHalfInvTiles<512U, 0U, 2U>();
alignas(4096) static __gm__ constexpr auto kLeft512H1 = MakeLeftHalfInvTiles<512U, 2U, 2U>();
alignas(4096) static __gm__ constexpr auto kLeft512H2 = MakeLeftHalfInvTiles<512U, 4U, 2U>();
alignas(4096) static __gm__ constexpr auto kLeft512H3 = MakeLeftHalfInvTiles<512U, 6U, 2U>();

template <uint32_t kParts>
__aicore__ inline void LoadStripHalf(
    const LocalTensor<half> &dstX, const GlobalTensor<half> &yHalfGm,
    uint32_t band, uint16_t rowStrideHalfs, const Nd2NzParams &packX) {
    constexpr uint32_t kWCol = 32U;
    constexpr uint32_t kKTile = 64U;
    constexpr uint32_t kPartElems = 64U * 64U;
    const uint64_t colBase = static_cast<uint64_t>(band * kWCol) * 4ULL;
#pragma unroll
    for (uint32_t kp = 0U; kp < kParts; ++kp) {
        DataCopy(dstX[kp * kPartElems],
                 yHalfGm[colBase + static_cast<uint64_t>(kp * kKTile) * rowStrideHalfs], packX);
    }
}

__aicore__ inline void LoadLeft512Slice(const LocalTensor<half> &dst, uint32_t rt) {
    constexpr uint32_t kLeftPerRt = 2U * 8U * 4096U;
    GlobalTensor<half> lg;
    const uint32_t pair = rt >> 1U;
    const uint32_t sub = (rt & 1U) * kLeftPerRt;
    if (pair == 0U) lg.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft512H0.values)));
    else if (pair == 1U) lg.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft512H1.values)));
    else if (pair == 2U) lg.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft512H2.values)));
    else lg.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft512H3.values)));
    DataCopy(dst, lg[sub], kLeftPerRt);
}

template <uint32_t N>
__aicore__ inline void InitAicLeftAndRot(
    const LocalTensor<half> &left1, const LocalTensor<half> &rot1, const LocalTensor<half> &bhRot) {
    GlobalTensor<half> rotGm;
    rotGm.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(PureAicDft::rotate16.values)));
    DataCopy(rot1, rotGm, 256U);
    if constexpr (N == 64U) {
        GlobalTensor<half> lg;
        lg.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft64H.values)));
        DataCopy(left1, lg, 2U * 64U * 64U);
    } else if constexpr (N == 128U) {
        GlobalTensor<half> lg;
        lg.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft128H.values)));
        DataCopy(left1, lg, 2U * 128U * 128U);
    } else if constexpr (N == 256U) {
        GlobalTensor<half> lg0, lg1;
        lg0.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft256H0.values)));
        lg1.SetGlobalBuffer(const_cast<__gm__ half *>(reinterpret_cast<const __gm__ half *>(kLeft256H1.values)));
        DataCopy(left1[0], lg0, 65536U);
        DataCopy(left1[65536U], lg1, 65536U);
    }
    Sync<HardEvent::MTE2_MTE1>();
    LoadData(bhRot, rot1, LoadData2DParams{0U, 1U, 1U, 0U, 0U, false, 0U});
    Sync<HardEvent::MTE1_M>();
}

template <uint32_t N>
__aicore__ inline void RunAicBatchSmallN(
    __gm__ half *yBatchHalf, __gm__ float *yBatchFloat, uint32_t M,
    uint32_t batchIdx, uint32_t aicIdx, uint32_t numAic,
    const LocalTensor<half> &left1, const LocalTensor<half> &x1_0, const LocalTensor<half> &x1_1,
    const LocalTensor<half> &sh1_0, const LocalTensor<half> &sh1_1,
    const LocalTensor<half> &af0, const LocalTensor<half> &af1,
    const LocalTensor<half> &bf0, const LocalTensor<half> &bf1,
    const LocalTensor<half> &ah, const LocalTensor<half> &bhRot,
    const LocalTensor<float> &acc0, const LocalTensor<float> &acc1) {
    constexpr uint16_t kWCol = 32U;
    constexpr uint16_t kW = 2U * kWCol;
    constexpr uint16_t kRTile = 64U;
    constexpr uint16_t kKTile = 64U;
    constexpr uint32_t kParts = N / kKTile;
    constexpr uint32_t kRowTiles = N / kRTile;
    constexpr uint32_t kPartElems = 64U * 64U;
    constexpr uint32_t kLeftPerRt = 2U * kParts * kPartElems;

    const uint32_t bands = M / kWCol;
    const uint32_t shift = (batchIdx * (bands % numAic)) % numAic;
    const uint32_t startBand = (aicIdx + numAic - shift) % numAic;
    if (startBand >= bands) return;

    GlobalTensor<half> yHalfGm;
    GlobalTensor<float> yFloatGm;
    yHalfGm.SetGlobalBuffer(yBatchHalf);
    yFloatGm.SetGlobalBuffer(yBatchFloat);

    const uint16_t rowStrideHalfs = static_cast<uint16_t>(4U * M);
    const uint32_t rowStrideFloats = 2U * M;
    const Nd2NzParams packX{1U, kKTile, kW, 0U, rowStrideHalfs, kKTile, 1U, 0U};
    const LoadData2DParams loadLeft{0U, static_cast<uint8_t>((2U * kPartElems) / 256U), 1U, 0U, 0U, false, 0U};
    const LoadData2DParams loadBZn{0U, 4U, 4U, 0U, 0U, true, 0U};
    const FixpipeParamsV220 toL1{kW, kRTile, kRTile, kRTile, false, QuantMode_t::F322F16, 0U, 1U, 0U, 0U, 0U};
    const LoadData2DParams loadAh{0U, 16U, 1U, 0U, 0U, false, 0U};
    const FixpipeParamsV220 toGm{kW, kRTile, kRTile, rowStrideFloats, false, QuantMode_t::NoQuant, 0U, 1U, 0U, 0U, 0U};

    LoadStripHalf<kParts>(x1_0, yHalfGm, startBand, rowStrideHalfs, packX);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    uint32_t step = 0U;
    for (uint32_t band = startBand, idx = 0U; band < bands; band += numAic, ++idx) {
        const bool odd = (idx & 1U) != 0U;
        const auto curEv = odd ? EVENT_ID1 : EVENT_ID0;
        const auto nxtEv = odd ? EVENT_ID0 : EVENT_ID1;
        const LocalTensor<half> &curX = odd ? x1_1 : x1_0;
        const LocalTensor<half> &nxtX = odd ? x1_0 : x1_1;

        if (band + numAic < bands) {
            if (idx != 0U) WaitFlag<HardEvent::MTE1_MTE2>(nxtEv);
            LoadStripHalf<kParts>(nxtX, yHalfGm, band + numAic, rowStrideHalfs, packX);
            SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(curEv);

        const uint64_t outColBase = static_cast<uint64_t>(band * kWCol) * 2ULL;

        for (uint32_t rt = 0U; rt < kRowTiles; ++rt, ++step) {
            const bool sOdd = (step & 1U) != 0U;
            const auto fixEv = sOdd ? EVENT_ID5 : EVENT_ID4;
            const LocalTensor<float> &acc = sOdd ? acc1 : acc0;
            const LocalTensor<half> &sh1 = sOdd ? sh1_1 : sh1_0;
            const uint32_t rtLeftBase = rt * kLeftPerRt;

            if (step >= 2U) WaitFlag<HardEvent::FIX_M>(fixEv);

            for (uint32_t kp = 0U; kp < kParts; ++kp) {
                const bool kOdd = (kp & 1U) != 0U;
                const auto kEv = kOdd ? EVENT_ID3 : EVENT_ID2;
                const LocalTensor<half> &af = kOdd ? af1 : af0;
                const LocalTensor<half> &bf = kOdd ? bf1 : bf0;
                if (kp >= 2U) WaitFlag<HardEvent::M_MTE1>(kEv);
                LoadData(af, left1[rtLeftBase + kp * 2U * kPartElems], loadLeft);
#pragma unroll
                for (uint32_t kb = 0U; kb < 4U; ++kb) {
                    LoadData(bf[kb * 1024U], curX[kp * kPartElems + kb * 256U], loadBZn);
                }
                SetFlag<HardEvent::MTE1_M>(kEv);
                WaitFlag<HardEvent::MTE1_M>(kEv);
                MmadParams mm{};
                mm.m = kRTile; mm.k = kKTile; mm.n = kW; mm.cmatrixInitVal = (kp == 0U);
                Mmad(acc[0], af, bf, mm);
                Mmad(acc[kPartElems], af[kPartElems], bf, mm);
                SetFlag<HardEvent::M_MTE1>(kEv);
            }
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            if constexpr (kParts > 1U) WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);

            SetFlag<HardEvent::M_FIX>(fixEv);
            WaitFlag<HardEvent::M_FIX>(fixEv);
            Fixpipe<half, float, CFG_NZ>(sh1, acc[kPartElems], toL1);
            SetFlag<HardEvent::FIX_MTE1>(fixEv);
            WaitFlag<HardEvent::FIX_MTE1>(fixEv);
            LoadData(ah, sh1, loadAh);
            SetFlag<HardEvent::MTE1_M>(fixEv);
            WaitFlag<HardEvent::MTE1_M>(fixEv);
            MmadParams mmRot{};
            mmRot.m = 256U; mmRot.k = 16U; mmRot.n = 16U; mmRot.cmatrixInitVal = false;
            Mmad(acc[0], ah, bhRot, mmRot);
            SetFlag<HardEvent::M_FIX>(fixEv);
            WaitFlag<HardEvent::M_FIX>(fixEv);
            Fixpipe<float, float, CFG_ROW_MAJOR>(
                yFloatGm[outColBase + static_cast<uint64_t>(rt * kRTile) * rowStrideFloats], acc[0], toGm);
            SetFlag<HardEvent::FIX_M>(fixEv);
        }
        if (band + 2U * numAic < bands) SetFlag<HardEvent::MTE1_MTE2>(curEv);
    }
    if (step >= 1U) WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
    if (step >= 2U) WaitFlag<HardEvent::FIX_M>(EVENT_ID5);
    Sync<HardEvent::MTE1_MTE2>();
}

__aicore__ inline void RunAicBatch512(
    __gm__ half *yBatchHalf, __gm__ float *yBatchFloat, uint32_t M,
    uint32_t G, uint32_t batchIdx, uint32_t aicIdx, uint32_t numAic,
    const LocalTensor<half> &left1_0, const LocalTensor<half> &left1_1,
    const LocalTensor<half> &x1Base, const LocalTensor<half> &sh1Base,
    const LocalTensor<half> &af0, const LocalTensor<half> &af1,
    const LocalTensor<half> &bf0, const LocalTensor<half> &bf1,
    const LocalTensor<half> &ah, const LocalTensor<half> &bhRot,
    const LocalTensor<float> &accAll) {
    constexpr uint16_t kWCol = 32U;
    constexpr uint16_t kW = 2U * kWCol;
    constexpr uint16_t kRTile = 64U;
    constexpr uint16_t kKTile = 64U;
    constexpr uint32_t kParts = 8U;
    constexpr uint32_t kRowTiles = 8U;
    constexpr uint32_t kPartElems = 64U * 64U;
    constexpr uint32_t kXBandElems = 512U * 64U;
    constexpr uint32_t kMaxChunk = 3U;

    const uint32_t bands = M / kWCol;
    const uint32_t totalBands = G * bands;
    const uint32_t shift = (batchIdx * (bands % numAic)) % numAic;
    const uint32_t startGb = (aicIdx + numAic - shift) % numAic;
    if (startGb >= totalBands) return;

    const uint64_t batchHalfs = 512ULL * M * 4ULL;
    const uint64_t batchFloats = 512ULL * M * 2ULL;
    GlobalTensor<half> yHalfGm;
    GlobalTensor<float> yFloatGm;
    yHalfGm.SetGlobalBuffer(yBatchHalf);
    yFloatGm.SetGlobalBuffer(yBatchFloat);

    const uint16_t rowStrideHalfs = static_cast<uint16_t>(4U * M);
    const uint32_t rowStrideFloats = 2U * M;
    const Nd2NzParams packX{1U, kKTile, kW, 0U, rowStrideHalfs, kKTile, 1U, 0U};
    const LoadData2DParams loadLeft{0U, static_cast<uint8_t>((2U * kPartElems) / 256U), 1U, 0U, 0U, false, 0U};
    const LoadData2DParams loadBZn{0U, 4U, 4U, 0U, 0U, true, 0U};
    const FixpipeParamsV220 toL1{kW, kRTile, kRTile, kRTile, false, QuantMode_t::F322F16, 0U, 1U, 0U, 0U, 0U};
    const LoadData2DParams loadAh{0U, 16U, 1U, 0U, 0U, false, 0U};
    const FixpipeParamsV220 toGm{kW, kRTile, kRTile, rowStrideFloats, false, QuantMode_t::NoQuant, 0U, 1U, 0U, 0U, 0U};

    for (uint32_t firstGb = startGb; firstGb < totalBands; firstGb += kMaxChunk * numAic) {
        uint32_t myBRel[kMaxChunk];
        uint32_t myBand[kMaxChunk];
        uint32_t nB = 0U;
        for (uint32_t c = 0U; c < kMaxChunk; ++c) {
            const uint32_t gb = firstGb + c * numAic;
            if (gb < totalBands) {
                const uint32_t bRel = gb / bands;
                const uint32_t band = gb - bRel * bands;
                myBRel[nB] = bRel;
                myBand[nB] = band;
                ++nB;
                LoadStripHalf<kParts>(x1Base[c * kXBandElems], yHalfGm[bRel * batchHalfs], band, rowStrideHalfs, packX);
            }
        }
        LoadLeft512Slice(left1_0, 0U);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        const bool dblAcc = (nB <= 2U);
        for (uint32_t rt = 0U; rt < kRowTiles; ++rt) {
            const bool rtOdd = (rt & 1U) != 0U;
            const auto lCurEv = rtOdd ? EVENT_ID1 : EVENT_ID0;
            const auto lNxtEv = rtOdd ? EVENT_ID0 : EVENT_ID1;
            const LocalTensor<half> &curL = rtOdd ? left1_1 : left1_0;
            const LocalTensor<half> &nxtL = rtOdd ? left1_0 : left1_1;
            const uint32_t accRtBase = (dblAcc && rtOdd) ? (2U * 8192U) : 0U;
            const auto rtFixEv = (dblAcc && rtOdd) ? EVENT_ID7 : EVENT_ID6;

            if (rt + 1U < kRowTiles) {
                if (rt >= 1U) WaitFlag<HardEvent::MTE1_MTE2>(lNxtEv);
                LoadLeft512Slice(nxtL, rt + 1U);
                SetFlag<HardEvent::MTE2_MTE1>(lNxtEv);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(lCurEv);

            if (dblAcc) {
                if (rt >= 2U) WaitFlag<HardEvent::FIX_M>(rtFixEv);
            } else {
                if (rt >= 1U) WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
            }

            uint32_t bStep = 0U;
            for (uint32_t kp = 0U; kp < kParts; ++kp) {
                const bool kOdd = (kp & 1U) != 0U;
                const auto aEv = kOdd ? EVENT_ID3 : EVENT_ID2;
                const LocalTensor<half> &af = kOdd ? af1 : af0;
                if (kp >= 2U) WaitFlag<HardEvent::M_MTE1>(aEv);
                LoadData(af, curL[kp * 2U * kPartElems], loadLeft);

                for (uint32_t bi = 0U; bi < nB; ++bi, ++bStep) {
                    const bool bOdd = (bStep & 1U) != 0U;
                    const auto bEv = bOdd ? EVENT_ID5 : EVENT_ID4;
                    const LocalTensor<half> &bf = bOdd ? bf1 : bf0;
                    if (bStep >= 2U) WaitFlag<HardEvent::M_MTE1>(bEv);
                    const uint32_t xOff = bi * kXBandElems + kp * kPartElems;
#pragma unroll
                    for (uint32_t kb = 0U; kb < 4U; ++kb) {
                        LoadData(bf[kb * 1024U], x1Base[xOff + kb * 256U], loadBZn);
                    }
                    SetFlag<HardEvent::MTE1_M>(bEv);
                    WaitFlag<HardEvent::MTE1_M>(bEv);
                    const uint32_t aOff = accRtBase + bi * 8192U;
                    MmadParams mm{};
                    mm.m = kRTile; mm.k = kKTile; mm.n = kW; mm.cmatrixInitVal = (kp == 0U);
                    Mmad(accAll[aOff], af, bf, mm);
                    Mmad(accAll[aOff + kPartElems], af[kPartElems], bf, mm);
                    SetFlag<HardEvent::M_MTE1>(bEv);
                }
                SetFlag<HardEvent::M_MTE1>(aEv);
            }
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);

            SetFlag<HardEvent::M_FIX>(EVENT_ID2);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID2);
            for (uint32_t bi = 0U; bi < nB; ++bi) {
                Fixpipe<half, float, CFG_NZ>(sh1Base[bi * kPartElems], accAll[accRtBase + bi * 8192U + kPartElems], toL1);
            }
            SetFlag<HardEvent::FIX_MTE1>(EVENT_ID2);
            WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID2);

            for (uint32_t bi = 0U; bi < nB; ++bi) {
                LoadData(ah, sh1Base[bi * kPartElems], loadAh);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
                MmadParams mmRot{};
                mmRot.m = 256U; mmRot.k = 16U; mmRot.n = 16U; mmRot.cmatrixInitVal = false;
                Mmad(accAll[accRtBase + bi * 8192U], ah, bhRot, mmRot);
                SetFlag<HardEvent::M_FIX>(EVENT_ID2);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID2);
                const uint64_t outColBase = myBRel[bi] * batchFloats + static_cast<uint64_t>(myBand[bi] * kWCol) * 2ULL;
                Fixpipe<float, float, CFG_ROW_MAJOR>(
                    yFloatGm[outColBase + static_cast<uint64_t>(rt * kRTile) * rowStrideFloats],
                    accAll[accRtBase + bi * 8192U], toGm);
                if (bi + 1U < nB) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                }
            }
            SetFlag<HardEvent::FIX_M>(rtFixEv);
            if (rt + 2U < kRowTiles) SetFlag<HardEvent::MTE1_MTE2>(lCurEv);
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
        if (dblAcc) WaitFlag<HardEvent::FIX_M>(EVENT_ID7);
        Sync<HardEvent::MTE1_MTE2>();
    }
}

template <uint32_t N>
__aicore__ inline void RunTemplated(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    const uint32_t B = t.B;
    const uint32_t M = t.M;
    const uint64_t batchFloats = static_cast<uint64_t>(N) * M * 2ULL;
    const uint64_t batchHalfs = static_cast<uint64_t>(N) * M * 4ULL;

    if ASCEND_IS_AIV {
        if constexpr (N == 64U || N == 512U) {
            Fast512H::InitAivReady(M);
        } else {
            Fast512H::InitAiv(M);
        }
        const uint32_t aivIdx = GetBlockIdx();
        const uint32_t numAiv = t.numCores * 2U;
        __gm__ float *xGm = reinterpret_cast<__gm__ float *>(x);
        __gm__ half *yHalf = reinterpret_cast<__gm__ half *>(y);
        if (M == 1024U) {
            RunAivContinuous1024(xGm, yHalf, B, N, aivIdx, numAiv);
        } else {
            RunAivContinuous2048(xGm, yHalf, B, N, aivIdx, numAiv);
        }
        PipeBarrier<PIPE_ALL>();
    } else {
        const LocalTensor<half> af0(TPosition::A2, 0U, 8192U);
        const LocalTensor<half> af1(TPosition::A2, 16384U, 8192U);
        const LocalTensor<half> ah(TPosition::A2, 32768U, 4096U);
        const LocalTensor<half> bf0(TPosition::B2, 0U, 4096U);
        const LocalTensor<half> bf1(TPosition::B2, 8192U, 4096U);
        const LocalTensor<half> bhRot(TPosition::B2, 16384U, 256U);
        const LocalTensor<float> acc0(TPosition::CO1, 0U, 8192U);
        const LocalTensor<float> acc1(TPosition::CO1, 32768U, 8192U);

        const uint32_t aicIdx = GetBlockIdx();
        const uint32_t numAic = t.numCores;
        __gm__ half *yHalf = reinterpret_cast<__gm__ half *>(y);
        __gm__ float *yFloat = reinterpret_cast<__gm__ float *>(y);

        if constexpr (N <= 256U) {
            constexpr uint32_t kLeftElems = 2U * N * N;
            constexpr uint32_t kXElems = N * 64U;
            constexpr uint32_t kLeftAddr = 0U;
            constexpr uint32_t kRotAddr  = kLeftAddr + kLeftElems * sizeof(half);
            constexpr uint32_t kX0Addr   = kRotAddr + 256U * sizeof(half);
            constexpr uint32_t kX1Addr   = kX0Addr + kXElems * sizeof(half);
            constexpr uint32_t kSh0Addr  = kX1Addr + kXElems * sizeof(half);
            constexpr uint32_t kSh1Addr  = kSh0Addr + 4096U * sizeof(half);
            static_assert(kSh1Addr + 4096U * sizeof(half) <= 512U * 1024U, "MixGroupF SmallN L1 overflow");

            const LocalTensor<half> left1(TPosition::A1, kLeftAddr, kLeftElems);
            const LocalTensor<half> rot1(TPosition::B1, kRotAddr, 256U);
            const LocalTensor<half> x1_0(TPosition::B1, kX0Addr, kXElems);
            const LocalTensor<half> x1_1(TPosition::B1, kX1Addr, kXElems);
            const LocalTensor<half> sh1_0(TPosition::A1, kSh0Addr, 4096U);
            const LocalTensor<half> sh1_1(TPosition::A1, kSh1Addr, 4096U);

            InitAicLeftAndRot<N>(left1, rot1, bhRot);

            const uint32_t tilesPerBatch = (M == 1024U) ? (N / 8U) : (N / 4U);
            if (B > 1U && B <= 32U && B * tilesPerBatch <= numAic * 2U) {
                // All B batches finish simultaneously in 1 AIV wave -> fuse into 1 single AIC barrier!
                for (uint32_t b = 0U; b < B; ++b) {
                    CrossCoreWaitFlag(static_cast<uint16_t>(b & 3U));
                }
                CrossCoreSetFlag<0, PIPE_FIX>(4U);
                CrossCoreWaitFlag(4U);
                for (uint32_t b = 0U; b < B; ++b) {
                    RunAicBatchSmallN<N>(yHalf + b * batchHalfs, yFloat + b * batchFloats, M, b, aicIdx, numAic,
                                         left1, x1_0, x1_1, sh1_0, sh1_1, af0, af1, bf0, bf1, ah, bhRot, acc0, acc1);
                }
            } else {
                for (uint32_t b = 0U; b < B; ++b) {
                    const uint16_t f = static_cast<uint16_t>(b & 3U);
                    CrossCoreWaitFlag(f);
                    CrossCoreSetFlag<0, PIPE_FIX>(static_cast<uint16_t>(4U + f));
                    CrossCoreWaitFlag(static_cast<uint16_t>(4U + f));
                    RunAicBatchSmallN<N>(yHalf + b * batchHalfs, yFloat + b * batchFloats, M, b, aicIdx, numAic,
                                         left1, x1_0, x1_1, sh1_0, sh1_1, af0, af1, bf0, bf1, ah, bhRot, acc0, acc1);
                    if (B > 32U && (b & 3U) == 3U && b + 4U < B) {
                        PipeBarrier<PIPE_ALL>();
                        CrossCoreSetFlag<2, PIPE_MTE3>(8U);
                    }
                }
            }
        } else {
            constexpr uint32_t kLeftElems = 65536U;
            constexpr uint32_t kL0Addr  = 0U;
            constexpr uint32_t kL1Addr  = kL0Addr + kLeftElems * sizeof(half);
            constexpr uint32_t kRotAddr = kL1Addr + kLeftElems * sizeof(half);
            constexpr uint32_t kShAddr  = kRotAddr + 256U * sizeof(half);
            constexpr uint32_t kXAddr   = kShAddr + 3U * 4096U * sizeof(half);
            static_assert(kXAddr + 3U * 512U * 64U * sizeof(half) <= 512U * 1024U, "MixGroupF N512 L1 overflow");

            const LocalTensor<half> left1_0(TPosition::A1, kL0Addr, kLeftElems);
            const LocalTensor<half> left1_1(TPosition::A1, kL1Addr, kLeftElems);
            const LocalTensor<half> rot1(TPosition::B1, kRotAddr, 256U);
            const LocalTensor<half> sh1Base(TPosition::A1, kShAddr, 3U * 4096U);
            const LocalTensor<half> x1Base(TPosition::B1, kXAddr, 3U * 512U * 64U);
            const LocalTensor<float> accAll(TPosition::CO1, 0U, 32768U);

            InitAicLeftAndRot<512U>(left1_0, rot1, bhRot);

            for (uint32_t b = 0U; b < B; ) {
                // Start batch 0 immediately (G=1) to overlap AIV; fuse pairs (G=2) on subsequent batches for 2x kLeft512H reuse!
                const uint32_t G = (b == 0U || b + 2U > B || (B > 32U && ((b & 3U) == 3U))) ? 1U : 2U;
                for (uint32_t j = 0U; j < G; ++j) {
                    CrossCoreWaitFlag(static_cast<uint16_t>((b + j) & 3U));
                }
                const uint16_t f = static_cast<uint16_t>(b & 3U);
                CrossCoreSetFlag<0, PIPE_FIX>(static_cast<uint16_t>(4U + f));
                CrossCoreWaitFlag(static_cast<uint16_t>(4U + f));
                RunAicBatch512(yHalf + b * batchHalfs, yFloat + b * batchFloats, M, G, b, aicIdx, numAic,
                               left1_0, left1_1, x1Base, sh1Base, af0, af1, bf0, bf1, ah, bhRot, accAll);
                b += G;
                if (B > 32U && (b & 3U) == 0U && b < B) {
                    PipeBarrier<PIPE_ALL>();
                    CrossCoreSetFlag<2, PIPE_MTE3>(8U);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// 1024x2048 inverse: every four-row output slot is 64 KiB. Its first 32 KiB
// temporarily holds [Re/Im][n:512][mod4:4][row:4] FP16 for that owner only.
namespace HalfOwner {
constexpr uint32_t kHeight = 1024U;
constexpr uint32_t kWidth = 2048U;
constexpr uint32_t kRows = 4U;
constexpr uint32_t kLanes = 16U;
constexpr uint32_t kBands = kWidth / kLanes;
constexpr uint32_t kOwners = kHeight / kRows;
constexpr uint32_t kPlaneHalfs = kRows * kWidth;
constexpr uint64_t kSlotFloats = 2ULL * kPlaneHalfs;
constexpr uint64_t kSlotHalfs = 2ULL * kSlotFloats;
constexpr uint16_t kPlaneBlocks = kPlaneHalfs * sizeof(half) / 32U;
constexpr uint16_t kSlotBlocks = kSlotHalfs * sizeof(half) / 32U;
constexpr uint32_t kBandHalfs = kLanes * kRows;
constexpr uint16_t kBandBlocks = kBandHalfs * sizeof(half) / 32U;
constexpr uint32_t kPackElems = 1024U;
constexpr uint32_t kColHalfBytes = (kHeight / 2U) * kLanes * sizeof(half);
constexpr uint32_t kCastBytes = (kSlotFloats / 2ULL) * sizeof(float);
static_assert(kBands * kBandHalfs == kPlaneHalfs);
static_assert(Fast512H::kIo1 + kCastBytes <= Fast512H::kScrBG0);
static_assert(Fast512H::kARe + kCastBytes <= Fast512H::kBRe);

constexpr Table<uint32_t, kPackElems> MakeOwnerPackMap() {
    Table<uint32_t, kPackElems> map{};
    for (uint32_t i = 0U; i < kPackElems; ++i) {
        const uint32_t owner = i / kBandHalfs;
        const uint32_t sample = (i / 16U) % 4U;
        const uint32_t mod4 = (i / kRows) % 4U;
        const uint32_t row = i % kRows;
        map.values[i] = ((owner * kRows + row) * kLanes + 4U * sample + mod4) * sizeof(half);
    }
    return map;
}
alignas(256) static __gm__ constexpr auto kOwnerPackMap = MakeOwnerPackMap();

// A parity has 512 rows, but one FP32 load buffer fits 256 rows of 16 complex values.
__aicore__ inline void LoadColumnChunk(const __gm__ float *src) {
    constexpr uint16_t kBurst = kLanes * 2U * sizeof(float) / 32U;
    constexpr uint16_t kGap = 2U * kWidth * 2U * sizeof(float) / 32U - kBurst;
    copy_gm_to_ubuf(LargeBandFFT::UbF(Fast512H::kIo1), src, 0, 256, kBurst, kGap, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <bool PrefetchOdd>
__aicore__ inline void UnpackColumnParity(const __gm__ float *src) {
    namespace F = Fast512H;
    const auto ign = UbU16(F::kScrBG0);
    half hNOne = static_cast<half>(-1.0f);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vconv_f322f16(UbH(F::kARe), LargeBandFFT::UbF(F::kIo1), 128, 1, 1, 4, 8);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    LoadColumnChunk(src + 256ULL * 2ULL * kWidth * 2ULL);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();
    vreducev2(UbU16(F::kBRe), UbU16(F::kARe), ign, 64, 1, 1, 8, 0);
    vreducev2(UbU16(F::kBIm), UbU16(F::kARe), ign, 64, 1, 2, 8, 0);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vconv_f322f16(UbH(F::kAIm), LargeBandFFT::UbF(F::kIo1), 128, 1, 1, 4, 8);
    if constexpr (PrefetchOdd) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        LoadColumnChunk(src + kWidth * 2ULL);
    }
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();
    vreducev2(UbU16(F::kBRe + 8192U), UbU16(F::kAIm), ign, 64, 1, 1, 8, 0);
    vreducev2(UbU16(F::kBIm + 8192U), UbU16(F::kAIm), ign, 64, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();
    vmuls(UbH(F::kBIm), UbH(F::kBIm), hNOne, 64, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void StoreOwnerBands(__gm__ half *dst, uint32_t srcRe, uint32_t srcIm,
                                       uint32_t packRe, uint32_t packIm) {
#pragma unroll
    for (uint32_t pos = 0U; pos < kColHalfBytes; pos += kPackElems * sizeof(half)) {
        vgather(UbU16(packRe + pos), LargeBandFFT::UbU32(Fast512H::kInterMap),
                LargeBandFFT::UbAddr(srcRe + pos), 8, 8);
        vgather(UbU16(packIm + pos), LargeBandFFT::UbU32(Fast512H::kInterMap),
                LargeBandFFT::UbAddr(srcIm + pos), 8, 8);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(dst, UbH(packRe), 0, kOwners / 2U, kBandBlocks, 0, kSlotBlocks - kBandBlocks);
    copy_ubuf_to_gm(dst + kPlaneHalfs, UbH(packIm),
                    0, kOwners / 2U, kBandBlocks, 0, kSlotBlocks - kBandBlocks);
}

__aicore__ inline void RunCols(const __gm__ float *xGm, __gm__ half *yHalf,
                               uint32_t B, uint32_t core, uint32_t cores) {
    namespace F = Fast512H;
    constexpr uint32_t kEvenRe = F::kIo0;          // 16384 B (BG0)
    constexpr uint32_t kEvenIm = F::kIo0 + 16640U; // 16384 B (BG1)
    const uint64_t totalTiles = static_cast<uint64_t>(B) * kBands;
    half hZero = static_cast<half>(0.0f);
    half hHalf = static_cast<half>(0.5f);

    for (uint64_t tile = core; tile < totalTiles; tile += cores) {
        const uint64_t b = tile / kBands;
        const uint32_t band = static_cast<uint32_t>(tile % kBands);
        const __gm__ float *src = xGm + (b * kHeight * kWidth + band * kLanes) * 2ULL;

        LoadColumnChunk(src);
        UnpackColumnParity<true>(src);
        F::Compute512ZeroBGH(F::kIo0);
        vadds(UbH(kEvenRe), UbH(F::kARe), hZero, 64, 1, 1, 8, 8);
        vadds(UbH(kEvenIm), UbH(F::kAIm), hZero, 64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        UnpackColumnParity<false>(src + kWidth * 2ULL);
        F::Compute512ZeroBGH(F::kIo1);

        // 3. Zero-BG W_1024^{-k} multiply on odd [512][16 lanes] using vbrcb + vmla!
        vbrcb(UbU16(F::kBRe), UbU16(F::kMergeBuf),         1, 8, 64);
        vbrcb(UbU16(F::kBIm), UbU16(F::kMergeBuf + 1024U), 1, 8, 64);
        PipeBarrier<PIPE_V>();
        const uint32_t p0 = F::kIo1 + 0U;      // BG0 (8KiB)
        const uint32_t p1 = F::kIo1 + 8448U;   // BG1 (8KiB)
        const uint32_t p2 = F::kIo1 + 25088U;  // BG0 (8KiB)
#pragma unroll
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t off = h * 8192U;
            vadds(UbH(F::kScrBG1), UbH(F::kBIm + off), hZero, 32, 1, 1, 8, 8);
            vadds(UbH(F::kScrBG0), UbH(F::kBRe + off), hZero, 32, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmul(UbH(p0), UbH(F::kARe + off), UbH(F::kBRe + off), 32, 1, 1, 1, 8, 8, 8);
            vmul(UbH(p1), UbH(F::kAIm + off), UbH(F::kBIm + off), 32, 1, 1, 1, 8, 8, 8);
            vmul(UbH(p2), UbH(F::kARe + off), UbH(F::kScrBG1),    32, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vsub(UbH(F::kBRe + off), UbH(p0), UbH(p1), 32, 1, 1, 1, 8, 8, 8);
            vmla(UbH(p2), UbH(F::kAIm + off), UbH(F::kScrBG0), 32, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadds(UbH(F::kBIm + off), UbH(p2), hZero, 32, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }

        // 1/1024 IFFT, leaving Im conjugated for the next (row) inverse pass.
        vadd(UbH(F::kARe), UbH(kEvenRe), UbH(F::kBRe), 64, 1, 1, 1, 8, 8, 8);
        vsub(UbH(kEvenRe), UbH(kEvenRe), UbH(F::kBRe), 64, 1, 1, 1, 8, 8, 8);
        vadd(UbH(F::kAIm), UbH(kEvenIm), UbH(F::kBIm), 64, 1, 1, 1, 8, 8, 8);
        vsub(UbH(kEvenIm), UbH(kEvenIm), UbH(F::kBIm), 64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vmuls(UbH(F::kARe), UbH(F::kARe), hHalf,  64, 1, 1, 8, 8);
        vmuls(UbH(F::kAIm), UbH(F::kAIm), hHalf, 64, 1, 1, 8, 8);
        vmuls(UbH(kEvenRe), UbH(kEvenRe), hHalf,  64, 1, 1, 8, 8);
        vmuls(UbH(kEvenIm), UbH(kEvenIm), hHalf, 64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        __gm__ half *dst = yHalf + b * kOwners * kSlotHalfs + band * kBandHalfs;
        StoreOwnerBands(dst, F::kARe, F::kAIm, F::kBRe, F::kBIm);
        StoreOwnerBands(dst + (kOwners / 2U) * kSlotHalfs, kEvenRe, kEvenIm, F::kARe, F::kAIm);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        // The next MTE2 load reuses kIo1, the current tile's vector scratch.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void LoadOwner(const __gm__ half *src) {
    copy_gm_to_ubuf(UbH(Fast512H::kBRe), src, 0, 1, kPlaneBlocks, 0, 0);
    copy_gm_to_ubuf(UbH(Fast512H::kBIm), src + kPlaneHalfs, 0, 1, kPlaneBlocks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <uint32_t Height = kHeight>
__aicore__ inline void RunRows(const __gm__ half *yHalf, __gm__ float *yFloat,
                               uint32_t B, uint32_t core, uint32_t cores) {
    namespace F = Fast512H;
    const uint64_t totalOwners = static_cast<uint64_t>(B) * (Height / kRows);
    if (core >= totalOwners) return;

    // Replace the column pack map and radix-2 roots; keep the shared 512-point tables.
    copy_gm_to_ubuf(LargeBandFFT::UbU32(F::kInterMap), F::kInter512H_AIm.v, 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(UbH(F::kMergeBuf), reinterpret_cast<const __gm__ half *>(F::kMerge2048H.re1), 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(UbH(F::kMergeW3Buf), reinterpret_cast<const __gm__ half *>(F::kMerge2048H.re3), 0, 1, 64, 0, 0);
    LoadOwner(yHalf + core * kSlotHalfs);
    for (uint64_t owner = core; owner < totalOwners; owner += cores) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        FinishRows2048H(F::kIo0);
        PipeBarrier<PIPE_V>();

        // The next owner is disjoint; prefetch its planes while converting/storing this one.
        const uint64_t next = owner + cores;
        if (next < totalOwners) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            LoadOwner(yHalf + next * kSlotHalfs);
        }

        // Each cast writes 32 KiB; kARe uses the now-dead combined ARe/AIm range.
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f162f32(LargeBandFFT::UbF(F::kIo1), UbH(F::kIo0), 128, 1, 1, 8, 4);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        vconv_f162f32(LargeBandFFT::UbF(F::kARe), UbH(F::kIo0 + 16384U), 128, 1, 1, 8, 4);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);

        __gm__ float *dst = yFloat + owner * kSlotFloats;
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(dst, LargeBandFFT::UbF(F::kIo1), 0, 1, 1024, 0, 0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        copy_ubuf_to_gm(dst + kSlotFloats / 2ULL, LargeBandFFT::UbF(F::kARe), 0, 1, 1024, 0, 0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace HalfOwner

__aicore__ inline void Run1024x2048InvH(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    if ASCEND_IS_AIC {
        return;
    }
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t numAiv = t.numCores * 2U;
    __gm__ float *xGm = reinterpret_cast<__gm__ float *>(x);
    __gm__ half *yHalf = reinterpret_cast<__gm__ half *>(y);
    __gm__ float *yFloat = reinterpret_cast<__gm__ float *>(y);

    Fast512H::InitAiv(1024U, HalfOwner::kOwnerPackMap.values);
    HalfOwner::RunCols(xGm, yHalf, t.B, aivIdx, numAiv);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0, PIPE_MTE3>(9U);
    CrossCoreWaitFlag(9U);
    PipeBarrier<PIPE_ALL>();
    HalfOwner::RunRows(yHalf, yFloat, t.B, aivIdx, numAiv);
}

// 512x2048 inverse shares the four-row owner layout and row pass above.
namespace HalfOwner512 {
constexpr uint32_t kHeight = 512U;
static_assert(kHeight / HalfOwner::kRows == HalfOwner::kOwners / 2U);

__aicore__ inline void RunCols(const __gm__ float *xGm, __gm__ half *yHalf,
                               uint32_t B, uint32_t core, uint32_t cores) {
    namespace F = Fast512H;
    constexpr uint16_t kBurst = HalfOwner::kLanes * 2U * sizeof(float) / 32U;
    constexpr uint16_t kGap = HalfOwner::kWidth * 2U * sizeof(float) / 32U - kBurst;
    constexpr uint64_t kChunkFloats = 256ULL * HalfOwner::kWidth * 2ULL;
    constexpr uint32_t kOwners = kHeight / HalfOwner::kRows;
    const uint64_t totalTiles = static_cast<uint64_t>(B) * HalfOwner::kBands;
    const auto ign = UbU16(F::kScrBG0);
    half hNOne = static_cast<half>(-1.0f);

    for (uint64_t tile = core; tile < totalTiles; tile += cores) {
        const uint64_t b = tile / HalfOwner::kBands;
        const uint32_t band = static_cast<uint32_t>(tile % HalfOwner::kBands);
        const __gm__ float *src = xGm + (b * kHeight * HalfOwner::kWidth +
                                        band * HalfOwner::kLanes) * 2ULL;
        copy_gm_to_ubuf(LargeBandFFT::UbF(F::kIo0), src, 0, 256, kBurst, kGap, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        copy_gm_to_ubuf(LargeBandFFT::UbF(F::kIo1), src + kChunkFloats,
                        0, 256, kBurst, kGap, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322f16(UbH(F::kARe), LargeBandFFT::UbF(F::kIo0), 128, 1, 1, 4, 8);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        vconv_f322f16(UbH(F::kAIm), LargeBandFFT::UbF(F::kIo1), 128, 1, 1, 4, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();
        // The previous DMA store reads only the B planes; MTE2 and casts above can overlap it.
        if (tile != core) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        vreducev2(UbU16(F::kBRe), UbU16(F::kARe), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kBIm), UbU16(F::kARe), ign, 64, 1, 2, 8, 0);
        vreducev2(UbU16(F::kBRe + 8192U), UbU16(F::kAIm), ign, 64, 1, 1, 8, 0);
        vreducev2(UbU16(F::kBIm + 8192U), UbU16(F::kAIm), ign, 64, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();
        vmuls(UbH(F::kBIm), UbH(F::kBIm), hNOne, 64, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        // The normalized FFT leaves Im conjugated for the inverse row pass.
        F::Compute512ZeroBGH(F::kIo0);
        __gm__ half *dst = yHalf + b * kOwners * HalfOwner::kSlotHalfs +
                           band * HalfOwner::kBandHalfs;
        HalfOwner::StoreOwnerBands(dst, F::kARe, F::kAIm, F::kBRe, F::kBIm);
        if (tile + cores < totalTiles) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            // io0 was the FFT scratch; fence vector use before refilling it.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace HalfOwner512

__aicore__ inline void Run512x2048InvH(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    if ASCEND_IS_AIC {
        return;
    }
    const uint32_t aivIdx = GetBlockIdx();
    const uint32_t numAiv = t.numCores * 2U;
    __gm__ float *xGm = reinterpret_cast<__gm__ float *>(x);
    __gm__ half *yHalf = reinterpret_cast<__gm__ half *>(y);
    __gm__ float *yFloat = reinterpret_cast<__gm__ float *>(y);

    Fast512H::InitAivReady(2048U, HalfOwner::kOwnerPackMap.values);
    HalfOwner512::RunCols(xGm, yHalf, t.B, aivIdx, numAiv);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0, PIPE_MTE3>(9U);
    CrossCoreWaitFlag(9U);
    PipeBarrier<PIPE_ALL>();
    HalfOwner::RunRows<HalfOwner512::kHeight>(yHalf, yFloat, t.B, aivIdx, numAiv);
}

__aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    if (t.N == 64U) {
        RunTemplated<64U>(x, y, t);
    } else if (t.N == 128U) {
        RunTemplated<128U>(x, y, t);
    } else if (t.N == 256U) {
        RunTemplated<256U>(x, y, t);
    } else {
        RunTemplated<512U>(x, y, t);
    }
}
} // namespace MixGroupF
