#pragma once

// Included inside LargeBandFFT, after the raw UB and radix helpers.
namespace Packed512 {
constexpr uint32_t kRadix = 8U;
constexpr uint32_t kShort = kRadix * kRadix * kRadix;
constexpr uint32_t kLong = 2U * kShort;
constexpr uint32_t kWide = 2U * kLong;
constexpr uint32_t kTile = kShort * kRadix;
constexpr uint32_t kBranch = kTile / kRadix;
constexpr uint32_t kBlockFloats = 8U;
constexpr uint32_t kVectorFloats = 8U * kBlockFloats;
constexpr uint32_t kBytes = sizeof(float);
constexpr uint32_t kDmaBytes = kBlockFloats * kBytes;
constexpr uint32_t kIm = kTile * kBytes;
constexpr uint32_t kIoBytes = 2U * kIm;
constexpr uint8_t kBranchRep = kBranch / kVectorFloats;
constexpr uint8_t kPlaneRep = kTile / kVectorFloats;
constexpr uint8_t kIoRep = 2U * kPlaneRep;

constexpr uint32_t kOwner1024Rows = kTile / kLong;
constexpr uint32_t kOwner1024Band = kOwner1024Rows * kRadix;
constexpr uint32_t kOwner1024Bands = kLong / kRadix;

// Legacy UB constants kept for RectInverse::Columns until upgraded.
constexpr uint32_t kPitch = kBranch + kBlockFloats;
constexpr uint32_t kPaddedIm = kRadix * kPitch * kBytes;
constexpr uint8_t kPitchBlocks = kPitch / kBlockFloats;
constexpr uint32_t kA = 0U;
constexpr uint32_t kB = kA + 2U * kPaddedIm;
constexpr uint32_t kTmp = kB + 2U * kPaddedIm;
constexpr uint32_t kTw = kTmp + 8U * kBranch * kBytes;
static_assert(kBranch == 512U && kBranch / kRadix == kVectorFloats);

struct Twiddles {
    float v[2U * (kRadix - 1U) * (kBranch + kVectorFloats)];
};

constexpr Twiddles MakeTwiddles() {
    constexpr auto roots = MakeQuarterCos8192();
    Twiddles t{};
    uint32_t out = 0U;
    for (uint32_t length = kShort; length >= 64U; length /= kRadix) {
        for (uint32_t branch = 1U; branch < kRadix; ++branch) {
            for (uint32_t im = 0U; im < 2U; ++im) {
                for (uint32_t i = 0U; i < length; ++i) {
                    const uint32_t phase = branch * (i / kRadix) * (8192U / length);
                    t.v[out++] = im ? NegSin8192(roots, phase) : Cos8192(roots, phase);
                }
            }
        }
    }
    return t;
}

struct MergeRoots { float re[kShort]; float im[kShort]; };
constexpr MergeRoots MakeMergeRoots() {
    MergeRoots t{};
    constexpr auto roots = MakeQuarterCos8192();
    for (uint32_t i = 0; i < kShort; ++i) {
        t.re[i] = Cos8192(roots, 8U * i);
        t.im[i] = NegSin8192(roots, 8U * i);
    }
    return t;
}

alignas(256) static __gm__ constexpr auto kTw512 = MakeTwiddles();
alignas(256) static __gm__ constexpr auto kMergeRoots = MakeMergeRoots();
constexpr uint32_t kColumnMap = kTw + sizeof(kTw512);
constexpr uint32_t kMerge = kColumnMap + sizeof(Interleave512Table<kIm>);
constexpr uint32_t kDmaSlots = kMerge + sizeof(MergeRoots);
static_assert(kDmaSlots % 32U == 0U && kDmaSlots + 2U * kIoBytes <= 192U * 1024U,
              "packed FFT DMA slots overflow UB");

template <uint8_t BlockStride, uint8_t RepStride, uint32_t Span>
__aicore__ inline void MulBranchGroup(uint32_t reBase, uint32_t imBase, uint32_t coeffBase,
                                      uint32_t branchPitch, uint32_t work) {
    constexpr uint8_t twStride = Span == kBranch ? 8U : 0U;
    constexpr uint32_t product = kBranch * kBytes;
    constexpr uint32_t plane = 4U * product + 32U;
    static_assert(3U * plane + 4U * product <= 2U * kPaddedIm);
#pragma unroll
    for (uint32_t start = 1U; start < kRadix; start += 4U) {
        const uint32_t count = start == 1U ? 4U : 3U;
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t b = start + i;
            const uint32_t re = reBase + b * branchPitch;
            const uint32_t im = imBase + b * branchPitch;
            const uint32_t wr = coeffBase + (b - 1U) * 2U * Span * kBytes;
            const uint32_t wi = wr + Span * kBytes;
            const uint32_t t = work + i * product;
            vmul(UbF(t), UbF(re), UbF(wr), kBranchRep, 1, BlockStride, 1, 8, RepStride, twStride);
            vmul(UbF(t + plane), UbF(im), UbF(wi), kBranchRep, 1, BlockStride, 1, 8, RepStride, twStride);
            vmul(UbF(t + 2U * plane), UbF(re), UbF(wi), kBranchRep, 1, BlockStride, 1, 8, RepStride, twStride);
            vmul(UbF(t + 3U * plane), UbF(im), UbF(wr), kBranchRep, 1, BlockStride, 1, 8, RepStride, twStride);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t b = start + i;
            const uint32_t t = work + i * product;
            vsub(UbF(reBase + b * branchPitch), UbF(t), UbF(t + plane),
                 kBranchRep, BlockStride, 1, 1, RepStride, 8, 8);
            vadd(UbF(imBase + b * branchPitch), UbF(t + 2U * plane), UbF(t + 3U * plane),
                 kBranchRep, BlockStride, 1, 1, RepStride, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void Dif() {
    Radix8Chunk<1, kPitchBlocks>(kA, kA + kPaddedIm, kVectorFloats,
                                 kB, kB + kIm, kBranch, kTmp, kBranchRep);
    MulBranchGroup<1, kPitchBlocks, kBranch>(kA, kA + kPaddedIm, kTw, kVectorFloats * kBytes, kB);
    Radix8Chunk<kPitchBlocks, 1>(kB, kB + kPaddedIm, kVectorFloats,
                                 kA, kA + kPaddedIm, kPitch, kTmp, kBranchRep);
    constexpr uint32_t kTw1 = kTw + 2U * (kRadix - 1U) * kBranch * kBytes;
    MulBranchGroup<kPitchBlocks, 1, kVectorFloats>(kB, kB + kPaddedIm, kTw1, kVectorFloats * kBytes, kA);
    Radix8Chunk<1, 8>(kA, kA + kIm, kBranch, kB, kB + kPaddedIm, kPitch, kTmp, kBranchRep);
}

// ==================== Zero-BG-Conflict 8-lane x 512-pt Engine ====================
namespace Fast512 {
constexpr float kInvSq2 = 0.70710678118654752440f;
constexpr float kC16_1  = 0.92387953251128673848f;
constexpr float kS16_1  = 0.38268343236508977173f;

constexpr uint32_t kARe        =      0U; // 16384 B (BG0: 0 mod 512)
constexpr uint32_t kAIm        =  16640U; // 16384 B (BG1: 256 mod 512)
constexpr uint32_t kBRe        =  33024U; // 16384 B (BG1: 256 mod 512)
constexpr uint32_t kBIm        =  49664U; // 16384 B (BG0: 0 mod 512)
constexpr uint32_t kW512Re_BG0 =  66048U; // 14336 B (BG0: 0 mod 512)
constexpr uint32_t kW512Im_BG0 =  80384U; // 14336 B (BG0: 0 mod 512)
constexpr uint32_t kTw64Re_BG0 =  94720U; //  3072 B (BG0/BG1 interleaved)
constexpr uint32_t kTw64Re_BG1 =  94976U;
constexpr uint32_t kTw64Im_BG0 =  97792U; //  3072 B (BG0/BG1 interleaved)
constexpr uint32_t kTw64Im_BG1 =  98048U;
constexpr uint32_t kInterMap   = 100864U; //  4096 B (kAIm - kARe = 16640 B)
constexpr uint32_t kMergeBuf   = 104960U; //  4096 B (BG0: 0 mod 512)
constexpr uint32_t kIo0        = 109056U; // 33280 B (BG0: 0 mod 512)
constexpr uint32_t kIo1        = 142336U; // 33280 B (BG0: 0 mod 512)
constexpr uint32_t kScrBG0     = 175616U; //  8192 B (BG0: 0 mod 512)
constexpr uint32_t kScrBG1     = 184064U; //  8192 B (BG1: 256 mod 512)

static_assert((kARe & 511U) == 0U && (kAIm & 511U) == 256U);
static_assert((kBRe & 511U) == 256U && (kBIm & 511U) == 0U);
static_assert((kW512Re_BG0 & 511U) == 0U && (kW512Im_BG0 & 511U) == 0U);
static_assert((kIo0 & 511U) == 0U && (kIo1 & 511U) == 0U);
static_assert((kScrBG0 & 511U) == 0U && (kScrBG1 & 511U) == 256U);
static_assert(kScrBG1 + 8192U <= 192U * 1024U, "Fast512 UB overflow");

alignas(256) static __gm__ constexpr auto kInter512_AIm = MakeInterleave512<kAIm - kARe>();

__aicore__ inline void VAdd(uint32_t d, uint32_t de, uint32_t a, uint32_t ae,
                            uint32_t b, uint32_t be, uint8_t rep) {
    vadd(UbF(d, de), UbF(a, ae), UbF(b, be), rep, 1, 1, 1, 8, 8, 8);
}
__aicore__ inline void VSub(uint32_t d, uint32_t de, uint32_t a, uint32_t ae,
                            uint32_t b, uint32_t be, uint8_t rep) {
    vsub(UbF(d, de), UbF(a, ae), UbF(b, be), rep, 1, 1, 1, 8, 8, 8);
}
__aicore__ inline void VMul(uint32_t d, uint32_t de, uint32_t a, uint32_t ae,
                            uint32_t b, uint32_t be, uint8_t rep) {
    vmul(UbF(d, de), UbF(a, ae), UbF(b, be), rep, 1, 1, 1, 8, 8, 8);
}
__aicore__ inline void VMuls(uint32_t d, uint32_t de, uint32_t a, uint32_t ae,
                             float s, uint8_t rep) {
    vmuls(UbF(d, de), UbF(a, ae), s, rep, 1, 1, 8, 8);
}

__aicore__ inline void ExpandTw512(uint32_t dstOff, uint32_t srcOff) {
    set_vector_mask(0, 0x000000000000FFFFULL);
    vadds(UbF(dstOff, 0U),  UbF(srcOff, 0U), 0.0f, 28, 1, 1, 16, 2);
    vadds(UbF(dstOff, 16U), UbF(srcOff, 0U), 0.0f, 28, 1, 1, 16, 2);
    vadds(UbF(dstOff, 32U), UbF(srcOff, 0U), 0.0f, 28, 1, 1, 16, 2);
    vadds(UbF(dstOff, 48U), UbF(srcOff, 0U), 0.0f, 28, 1, 1, 16, 2);
    PipeBarrier<PIPE_V>();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
    vadds(UbF(dstOff, 64U), UbF(dstOff, 0U), 0.0f, 28, 1, 1, 16, 16);
}

__aicore__ inline void InitTwiddles(bool loadInter, bool loadMerge) {
    // Stage 1664 floats (6656 B) in kIo0 temporarily before any tile DMA starts.
    copy_gm_to_ubuf(UbF(kIo0), LargeOwnerFFT::kAllTwiddles + 864U, 0, 1, 208, 0, 0);
    if (loadInter) {
        copy_gm_to_ubuf(UbU32(kInterMap), kInter512_AIm.v, 0, 1, 128, 0, 0);
    }
    if (loadMerge) {
        copy_gm_to_ubuf(UbF(kMergeBuf), kMergeRoots.re, 0, 1, sizeof(MergeRoots) / kDmaBytes, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);

    // kIo0 + 0: kTw512SRe(448), +448: kTw512SIm(448), +896: kTw64ReRaw(384), +1280: kTw64ImRaw(384)
    ExpandTw512(kW512Re_BG0, kIo0);
    ExpandTw512(kW512Im_BG0, kIo0 + 448U * 4U);
    vadds(UbF(kTw64Re_BG0, 0U), UbF(kIo0, 896U),  0.0f, 6, 1, 1, 16, 8);
    vadds(UbF(kTw64Re_BG1, 0U), UbF(kIo0, 896U),  0.0f, 6, 1, 1, 16, 8);
    vadds(UbF(kTw64Im_BG0, 0U), UbF(kIo0, 1280U), 0.0f, 6, 1, 1, 16, 8);
    vadds(UbF(kTw64Im_BG1, 0U), UbF(kIo0, 1280U), 0.0f, 6, 1, 1, 16, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID7);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID7);
}

// Convert [colOwner:32][innerCol:16][lane:8] (src) -> split [colOwner_lo:16][lane:8][innerCol:16] (dst0)
// and [colOwner_hi:16][lane:8][innerCol:16] (dst1).
__aicore__ inline void Repack512x8ToSplit(uint32_t dst0, uint32_t dst1, uint32_t src) {
#pragma unroll
    for (uint32_t half = 0U; half < 2U; ++half) {
        uint64_t in[16], out[16];
        const uint32_t d = half == 0U ? dst0 : dst1;
        const uint32_t s = src + half * 8192U;
#pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            in[i] = UbAddr(s + i * 32U);
        }
#pragma unroll
        for (uint32_t j = 0U; j < 8U; ++j) {
            out[2U * j]      = UbAddr(d + j * 64U);
            out[2U * j + 1U] = UbAddr(d + j * 64U + 32U);
        }
        set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
        set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
        scatter_vnchwconv_b32(VA0, VA2, 16, 16, 16);
    }
}

// Transpose [row:8][n:512] AoS (io) -> [n:512][row:8] SoA in (kBRe, kBIm)
__aicore__ inline void Rows512To512x8(uint32_t io) {
    constexpr uint32_t kRowBytes = 2U * kShort * kBytes; // 4096 B
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        in[i]          = UbAddr(io + i * kRowBytes);
        in[8U + i]     = in[i] + 32U;
        out[2U * i]    = UbAddr(((i & 1U) == 0U ? kBRe : kBIm) + (i >> 1U) * 32U);
        out[2U * i + 1U] = out[2U * i] + 128U;
    }
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b32(VA0, VA2, 64, 8, 2);
}

// Transpose + interleave [k:512][row:8] SoA (kARe, kAIm) -> [row:8][k:512] AoS in io
__aicore__ inline void FinalTransposeInterleave(uint32_t io) {
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        in[2U * i]       = UbAddr(kARe + i * 32U);
        in[2U * i + 1U]  = UbAddr(kAIm + i * 32U);
        out[2U * i]      = UbAddr(io + i * 4096U);
        out[2U * i + 1U] = UbAddr(io + i * 4096U + 32U);
    }
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b32(VA0, VA2, 64, 2, 8);
}

// Owner input [component][8x8 band] -> [column][row lane] for the row FFT.
__aicore__ inline void OwnerTileToLanes(uint32_t io) {
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        in[i] = UbAddr(io + i * 32U);
        in[i + 8U] = UbAddr(io + kIm + i * 32U);
        out[2U * i] = UbAddr(kBRe + i * 32U);
        out[2U * i + 1U] = UbAddr(kBIm + i * 32U);
    }
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in); set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b32(VA0, VA2, 64, 8, 8);
}

// Input:  kBRe, kBIm in [n:512][lane:8] order.
// Output: kARe(BG0), kAIm(BG1) in natural frequency order [k:512][lane:8].
// Scratch: `scr` (33280 B, BG0-aligned) + kScrBG0(BG0) + kScrBG1(BG1).
__aicore__ inline void Compute512ZeroBG(uint32_t scr) {
    // 0. Repack [32][16][8] -> split [16][8][16] in (kARe, kScrBG1) & (kAIm, kScrBG0)
    Repack512x8ToSplit(kARe, kScrBG1, kBRe);
    Repack512x8ToSplit(kAIm, kScrBG0, kBIm);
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

    VMuls(t1_bg1, 1024U, t0_bg0, 0U, kInvSq2, 16);
    VMuls(t0_bg0, 1024U, t1_bg1, 0U, kInvSq2, 16);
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

    // 2. Twiddle 1: Zero-BG W_512 (kBRe=BG1, tmpIm=BG1, kW512=BG0 -> 2x28 reps, 0% conflict!)
    vadds(UbF(kBIm, 0U), UbF(tmpIm, 0U), 0.0f, 8, 1, 1, 8, 8);
#pragma unroll
    for (uint32_t h = 0U; h < 2U; ++h) {
        const uint32_t off = 512U + h * 1792U;
        const uint32_t tw  = h * 1792U;
        VMul(kARe,    0U, kBRe,  off, kW512Re_BG0, tw, 28);
        VMul(kAIm,    0U, tmpIm, off, kW512Im_BG0, tw, 28);
        VMul(kScrBG0, 0U, kBRe,  off, kW512Im_BG0, tw, 28);
        VMul(kScrBG1, 0U, tmpIm, off, kW512Re_BG0, tw, 28);
        PipeBarrier<PIPE_V>();
        VSub(kBRe, off, kARe,    0U, kAIm,    0U, 28);
        VAdd(kBIm, off, kScrBG0, 0U, kScrBG1, 0U, 28);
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
        vadd(UbF(t2_0, s),         UbF(kBRe, s),        UbF(kBRe, s + 256U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbF(t2_0, s + 1024U), UbF(kBRe, s),        UbF(kBRe, s + 256U), 8, 1, 1, 1, 16, 64, 64);
        vadd(UbF(t2_1, s),         UbF(kBRe, s + 128U), UbF(kBRe, s + 384U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbF(t2_1, s + 1024U), UbF(kBRe, s + 128U), UbF(kBRe, s + 384U), 8, 1, 1, 1, 16, 64, 64);
        vadd(UbF(t3_0, s),         UbF(kBIm, s),        UbF(kBIm, s + 256U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbF(t3_1, s + 1024U), UbF(kBIm, s),        UbF(kBIm, s + 256U), 8, 1, 1, 1, 16, 64, 64);
        vadd(UbF(t3_1, s),         UbF(kBIm, s + 128U), UbF(kBIm, s + 384U), 8, 1, 1, 1, 16, 64, 64);
        vsub(UbF(t3_0, s + 1024U), UbF(kBIm, s + 128U), UbF(kBIm, s + 384U), 8, 1, 1, 1, 16, 64, 64);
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

    // 4. Twiddle 2: Contiguous Zero-BG W_64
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
            vmul(UbF(mT0,  tOff + s), UbF(kBRe, off + s), UbF(twReForBRe, tw), 8, 1, 1, 1, 16, 16, 0);
            vmul(UbF(mT1,  tOff + s), UbF(kBIm, off + s), UbF(twImForBIm, tw), 8, 1, 1, 1, 16, 16, 0);
            vmul(UbF(kARe, tOff + s), UbF(kBRe, off + s), UbF(twImForBRe, tw), 8, 1, 1, 1, 16, 16, 0);
            vmul(UbF(kAIm, tOff + s), UbF(kBIm, off + s), UbF(twReForBIm, tw), 8, 1, 1, 1, 16, 16, 0);
        }
    }
    PipeBarrier<PIPE_V>();
    VSub(kBRe, 1024U, mT0,  0U, mT1,  0U, 48);
    VAdd(kBIm, 1024U, kARe, 0U, kAIm, 0U, 48);
    PipeBarrier<PIPE_V>();

    // 5. Transpose [256, 16] -> split (kARe, kScrBG1) and (kAIm, kScrBG0) -> copy to kBRe/kBIm
#pragma unroll
    for (uint32_t comp = 0U; comp < 2U; ++comp) {
        const uint32_t src = comp == 0U ? kBRe : kBIm;
        const uint32_t d0  = comp == 0U ? kARe : kAIm;
        const uint32_t d1  = comp == 0U ? kScrBG1 : kScrBG0;
#pragma unroll
        for (uint32_t half = 0U; half < 16U; half += 8U) {
            const uint32_t d = (half == 0U) ? d0 : d1;
            uint64_t in[16], out[16];
#pragma unroll
            for (uint32_t i = 0U; i < 8U; ++i) {
                in[i]           = UbAddr(src + (i * 16U + half) * 4U);
                in[8U + i]      = UbAddr(src + ((8U + i) * 16U + half) * 4U);
                out[2U * i]     = UbAddr(d + i * 256U * 4U);
                out[2U * i + 1] = UbAddr(d + (i * 256U + 8U) * 4U);
            }
            set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
            set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
            scatter_vnchwconv_b32(VA0, VA2, 16, 2, 32);
        }
    }
    PipeBarrier<PIPE_V>();
    vadds(UbF(kBRe, 0U), UbF(kScrBG1, 0U), 0.0f, 32, 1, 1, 8, 8);
    vadds(UbF(kBIm, 0U), UbF(kScrBG0, 0U), 0.0f, 32, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // 6. Stage 3: Exact Zero-BG OuterRadix16 -> CONTIGUOUS kARe(BG0), kAIm(BG1) [k=0..511][lane=0..7]!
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

    VMuls(t2_0, 1024U, kARe, 1280U, kC16_1, 4);
    VMuls(t3_0, 1024U, kAIm, 1280U, kS16_1, 4);
    VMuls(t2_0, 1280U, kAIm, 1280U, kC16_1, 4);
    VMuls(t3_0, 1280U, kARe, 1280U, kS16_1, 4);

    VMuls(t2_0, 1536U, kARe, 1792U, kS16_1, 4);
    VMuls(t3_0, 1536U, kAIm, 1792U, kC16_1, 4);
    VMuls(t2_0, 1792U, kAIm, 1792U, kS16_1, 4);
    VMuls(t3_0, 1792U, kARe, 1792U, kC16_1, 4);

    VMuls(t2_1, 0U,   kBRe, 1280U, kS16_1, 4);
    VMuls(t3_1, 0U,   kBIm, 1280U, kC16_1, 4);
    VMuls(t2_1, 256U, kBIm, 1280U, kS16_1, 4);
    VMuls(t3_1, 256U, kBRe, 1280U, kC16_1, 4);

    VMuls(t2_1, 512U, kBRe, 1792U, -kC16_1, 4);
    VMuls(t3_1, 512U, kBIm, 1792U,  kS16_1, 4);
    VMuls(t2_1, 768U, kBRe, 1792U,  kS16_1, 4);
    VMuls(t3_1, 768U, kBIm, 1792U,  kC16_1, 4);

    VMuls(t2_1, 1024U, kBRe, 512U, -1.0f, 4);
    VMuls(t3_1, 1024U, kBIm, 512U,  1.0f, 4);
    PipeBarrier<PIPE_V>();

    VMuls(kARe, 1536U, t2_0, 0U,    kInvSq2, 4);
    VMuls(kAIm, 1536U, t3_0, 0U,    kInvSq2, 4);
    VMuls(kBRe, 256U,  t2_0, 256U,  kInvSq2, 4);
    VMuls(kBIm, 256U,  t3_0, 256U,  kInvSq2, 4);
    VMuls(kBRe, 768U,  t2_0, 512U,  kInvSq2, 4);
    VMuls(kBIm, 768U,  t3_0, 512U, -kInvSq2, 4);
    VMuls(kBRe, 1536U, t2_0, 768U,  kInvSq2, 4);
    VMuls(kBIm, 1536U, t3_0, 768U, -kInvSq2, 4);

    VAdd(kARe, 1280U, t2_0, 1024U, t3_0, 1024U, 4);
    VSub(kAIm, 1280U, t2_0, 1280U, t3_0, 1280U, 4);
    VAdd(kARe, 1792U, t2_0, 1536U, t3_0, 1536U, 4);
    VSub(kAIm, 1792U, t2_0, 1792U, t3_0, 1792U, 4);
    VAdd(kBRe, 1280U, t2_1, 0U,    t3_1, 0U,    4);
    VSub(kBIm, 1280U, t2_1, 256U,  t3_1, 256U,  4);
    VSub(kBRe, 1792U, t2_1, 512U,  t3_1, 512U,  4);
    VSub(kBIm, 1792U, t2_1, 768U,  t3_1, 768U,  4);

    VMuls(kBRe, 512U, t3_1, 1024U, 1.0f, 4);
    VMuls(kBIm, 512U, t2_1, 1024U, 1.0f, 4);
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
}

__aicore__ inline void PackRows1024(uint32_t io) {
    constexpr uint32_t kHalfPlane = kIm / 2U;
    auto ign = UbU32(kScrBG0);
    vreducev2(UbU32(kBRe), UbU32(io), ign, kIoRep, 1, 1, 8, 0);
    vreducev2(UbU32(kBIm), UbU32(io), ign, kIoRep, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();
    vreducev2(UbU32(kARe),              UbU32(kBRe), ign, kPlaneRep, 1, 1, 8, 0);
    vreducev2(UbU32(kARe + kHalfPlane), UbU32(kBRe), ign, kPlaneRep, 1, 2, 8, 0);
    vreducev2(UbU32(kAIm),              UbU32(kBIm), ign, kPlaneRep, 1, 1, 8, 0);
    vreducev2(UbU32(kAIm + kHalfPlane), UbU32(kBIm), ign, kPlaneRep, 1, 2, 8, 0);
    PipeBarrier<PIPE_V>();
    Transpose8xQ(kBRe, kARe, kShort);
    Transpose8xQ(kBIm, kAIm, kShort);
}

// b32 transposes 16 blocks of 8 words: in[8*h+i][j] -> out[2*j+h][i].
__aicore__ inline void Owner1024Transpose(uint64_t *out, uint64_t *in, uint16_t ds, uint16_t ss) {
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b32(VA0, VA2, 64, ds, ss);
}

// [component][band][row:4][col:8] -> [component][band][col/2][parity][row:4].
__aicore__ inline void PackOwnerRows1024(uint32_t io) {
    uint64_t in[16], out[16];
    // One repeat per band pair. First put [band%2][row] inside each column block.
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        in[i] = UbAddr(io + i * kDmaBytes);
        in[8U + i] = in[i] + kIm;
        out[2U * i] = UbAddr(kBRe + i * kDmaBytes);
        out[2U * i + 1U] = UbAddr(kBIm + i * kDmaBytes);
    }
    Owner1024Transpose(out, in, 8, 8);
    PipeBarrier<PIPE_V>();

    // Move [component][col/2] inside each [band%2][row][parity] block.
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        const uint32_t plane = i < 4U ? kBRe : kBIm;
        in[i] = UbAddr(plane + (2U * (i & 3U)) * kDmaBytes);
        in[8U + i] = in[i] + kDmaBytes;
        out[2U * i] = UbAddr(io + (2U * i) * kDmaBytes);
        out[2U * i + 1U] = out[2U * i] + kDmaBytes;
    }
    Owner1024Transpose(out, in, 16, 8);
    PipeBarrier<PIPE_V>();

    // [parity][row] now forms the destination block's eight lanes.
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        const uint32_t plane = i < 4U ? kBRe : kBIm;
        in[i] = UbAddr(io + (2U * (i & 3U) + (i >> 2U)) * kDmaBytes);
        in[8U + i] = in[i] + 8U * kDmaBytes;
        out[2U * i] = UbAddr(plane + (i & 3U) * kDmaBytes);
        out[2U * i + 1U] = out[2U * i] + 4U * kDmaBytes;
    }
    Owner1024Transpose(out, in, 8, 16);
}

// [component][row:4][k:1024] -> [row:4][k:1024][component], without a gather map.
__aicore__ inline void FinalInterleaveOwner1024(uint32_t io) {
    uint64_t in[16], out[16];
    // Each repeat handles 16 frequencies per row. The first transpose groups
    // [row][k%16/8] into each block, leaving k%8 and component in the addresses.
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        const uint32_t off = (i >> 1U) * kLong * kBytes + (i & 1U) * kDmaBytes;
        in[i] = UbAddr(kARe + off);
        in[8U + i] = UbAddr(kAIm + off);
        out[2U * i] = UbAddr(kBRe + i * kDmaBytes);
        out[2U * i + 1U] = UbAddr(kBIm + i * kDmaBytes);
    }
    Owner1024Transpose(out, in, 8, 2);
    PipeBarrier<PIPE_V>();

    // Make [k%4][component] the lane order and scatter four blocks per row.
#pragma unroll
    for (uint32_t i = 0U; i < 8U; ++i) {
        in[i] = UbAddr(((i & 1U) == 0U ? kBRe : kBIm) + (i >> 1U) * kDmaBytes);
        in[8U + i] = in[i] + 4U * kDmaBytes;
        out[2U * i] = UbAddr(io + (i >> 1U) * 2U * kLong * kBytes
                            + (i & 1U) * 2U * kDmaBytes);
        out[2U * i + 1U] = out[2U * i] + kDmaBytes;
    }
    Owner1024Transpose(out, in, 4, 8);
}

__aicore__ inline void Unpack512Planes(uint32_t dst, uint32_t src) {
    uint64_t in[16], out[16];
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        in[i]            = UbAddr(src + i * 32U);
        in[i + 8U]       = UbAddr(src + (i + 8U) * 32U);
        out[2U * i]      = UbAddr(dst + i * kShort * kBytes);
        out[2U * i + 1U] = out[2U * i] + 32U;
    }
    set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b32(VA0, VA2, kShort / 16U, 2U, 16U);
}

// Zero-BG-conflict Radix-2 merge for 4 rows of 1024 (even in kBRe/kBIm[0..3], odd in [4..7])
__aicore__ inline void FinishRows1024(uint32_t scr) {
    // Unpack kARe(BG0) -> kBRe(BG1), kAIm(BG1) -> kBIm(BG0)
    Unpack512Planes(kBRe, kARe);
    Unpack512Planes(kBIm, kAIm);
    PipeBarrier<PIPE_V>();
    // Put odd Re/Im into scr(BG0/BG1) so even(BG1/BG0) +/- odd_rot(BG0/BG1) has 0% BG conflict!
    constexpr uint32_t kHalf = kShort * kBytes; // 2048 B
    constexpr uint8_t kRep = kShort / kVectorFloats; // 8 reps
    const uint32_t wRe = kMergeBuf;             // BG0
    const uint32_t wIm = kMergeBuf + kHalf;     // BG0
    // Copy odd Im (currently kBIm+8192 = BG0) to kScrBG1(BG1) in 1 batch (32 reps)!
    vadds(UbF(kScrBG1, 0U), UbF(kBIm, 2048U), 0.0f, 32, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    // Now oddRe = kBRe+8192 (BG1), oddIm = kScrBG1 (BG1), wRe/wIm = BG0 -> ALL 4x4 VMuls 0% conflict!
    // Use scr+0 (BG0, 8KiB), scr+8448 (BG1, 8KiB), scr+16640 (BG1, 8KiB), scr+25088 (BG0, 8KiB)
    const uint32_t p0 = scr + 0U;      // BG0
    const uint32_t p1 = scr + 8448U;   // BG1
    const uint32_t p2 = scr + 25088U;  // BG0
    const uint32_t p3 = scr + 16640U;  // BG1
#pragma unroll
    for (uint32_t row = 0U; row < 4U; ++row) {
        const uint32_t rOff = row * kHalf;
        VMul(p0 + rOff, 0U, kBRe + 8192U + rOff, 0U, wRe, 0U, kRep);
        VMul(p1 + rOff, 0U, kScrBG1 + rOff,      0U, wIm, 0U, kRep);
        VMul(p2 + rOff, 0U, kBRe + 8192U + rOff, 0U, wIm, 0U, kRep);
        VMul(p3 + rOff, 0U, kScrBG1 + rOff,      0U, wRe, 0U, kRep);
    }
    PipeBarrier<PIPE_V>();
    // rotOddRe -> kScrBG0 (BG0, 8KiB), rotOddIm -> kScrBG1 (BG1, 8KiB)
    VSub(kScrBG0, 0U, p0, 0U, p1, 0U, 32);
    VAdd(kScrBG1, 0U, p2, 0U, p3, 0U, 32);
    PipeBarrier<PIPE_V>();
    // Final butterfly: evenRe(kBRe, BG1) +/- rotOddRe(kScrBG0, BG0), evenIm(kBIm, BG0) +/- rotOddIm(kScrBG1, BG1)
#pragma unroll
    for (uint32_t row = 0U; row < 4U; ++row) {
        const uint32_t rOff = row * kHalf;
        const uint32_t out  = 2U * row * kHalf;
        VAdd(kARe + out,         0U, kBRe + rOff, 0U, kScrBG0 + rOff, 0U, kRep);
        VSub(kARe + out + kHalf, 0U, kBRe + rOff, 0U, kScrBG0 + rOff, 0U, kRep);
        VAdd(kAIm + out,         0U, kBIm + rOff, 0U, kScrBG1 + rOff, 0U, kRep);
        VSub(kAIm + out + kHalf, 0U, kBIm + rOff, 0U, kScrBG1 + rOff, 0U, kRep);
    }
    PipeBarrier<PIPE_V>();
}
} // namespace Fast512

template <bool Rows, uint32_t Width, uint32_t Lanes>
__aicore__ inline void LoadTile(__gm__ float *src, uint64_t offset, uint32_t slot) {
    if constexpr (Rows) {
        copy_gm_to_ubuf(UbF(slot), src + offset, 0, 1, kIoBytes / kDmaBytes, 0, 0);
    } else {
        copy_gm_to_ubuf(UbF(slot), src + offset, 0, kShort, Lanes / 4U, (Width - Lanes) / 4U, 0);
    }
}

template <bool Rows, uint32_t Width, uint32_t Lanes>
__aicore__ inline uint64_t TileOffset(uint32_t tile) {
    if constexpr (Rows) {
        return static_cast<uint64_t>(tile) * Lanes * Width * 2ULL;
    } else {
        constexpr uint32_t bands = Width / Lanes;
        return (static_cast<uint64_t>(tile / bands) * kShort * Width + (tile % bands) * Lanes) * 2ULL;
    }
}

template <uint32_t Width, bool Inverse, bool Rows, bool ScaleRowInv = false, bool SquareOwner = false>
__aicore__ inline void RunPass(__gm__ float *x, __gm__ float *y, uint32_t batches,
                               uint32_t core, uint32_t cores, uint32_t height = kShort) {
    constexpr uint32_t kLength = Rows ? Width : kShort;
    constexpr uint32_t kLanes = kTile / kLength;
    static_assert(!SquareOwner || (!Inverse && (Width == kShort || (Width == kLong && Rows))));
    constexpr bool ownerColumns = SquareOwner && !Rows;
    constexpr bool ownerRows = SquareOwner && Rows;
    constexpr bool wideOwnerRows = ownerRows && Width == kLong;
    const uint32_t totalTiles = batches * (Rows ? height : Width) / kLanes;
    constexpr uint16_t kBurst = kLanes * 2U / kBlockFloats;
    constexpr uint16_t kGap = (Width - kLanes) * 2U / kBlockFloats;
    if (core >= totalTiles) return;

    // The column pass preloads the row FFT tables on the cores it uses.
    const bool needInit = SquareOwner ? (!Rows || (wideOwnerRows && core >= batches * kOwner1024Bands))
                                     : (Rows || Width == kWide);
    const bool needInter = !SquareOwner && (!Rows || kLength == kLong);
    const bool needMerge = (kLength == kLong);
    if (needInit) {
        Fast512::InitTwiddles(needInter, needMerge);
    } else if (needInter) {
        copy_gm_to_ubuf(UbU32(Fast512::kInterMap), Fast512::kInter512_AIm.v, 0, 1, 128, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
    }

    __gm__ float *src = (ownerColumns || (Rows && !ownerRows)) ? x : y;
    LoadTile<Rows, Width, kLanes>(src, TileOffset<Rows, Width, kLanes>(core), Fast512::kIo0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto ign = UbU32(Fast512::kScrBG0);
    for (uint32_t tile = core, index = 0; tile < totalTiles; tile += cores, ++index) {
        const bool odd = (index & 1U) != 0U;
        const auto cur = odd ? EVENT_ID1 : EVENT_ID0;
        const auto next = odd ? EVENT_ID0 : EVENT_ID1;
        const uint32_t io = odd ? Fast512::kIo1 : Fast512::kIo0;
        const uint64_t offset = TileOffset<Rows, Width, kLanes>(tile);
        if (tile + cores < totalTiles) {
            if (index != 0U) WaitFlag<HardEvent::MTE3_MTE2>(next);
            LoadTile<Rows, Width, kLanes>(src, TileOffset<Rows, Width, kLanes>(tile + cores),
                                          odd ? Fast512::kIo0 : Fast512::kIo1);
            SetFlag<HardEvent::MTE2_V>(next);
        }
        WaitFlag<HardEvent::MTE2_V>(cur);
        if constexpr (ownerColumns) {
            // The prior store is still reading both FFT output planes.
            if (index != 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
        }
        if constexpr (wideOwnerRows) {
            Fast512::PackOwnerRows1024(io);
        } else if constexpr (ownerRows) {
            Fast512::OwnerTileToLanes(io);
        } else if constexpr (Rows && kLength == kShort) {
            Fast512::Rows512To512x8(io);
        } else if constexpr (Rows) {
            Fast512::PackRows1024(io);
        } else {
            vreducev2(UbU32(Fast512::kBRe), UbU32(io), ign, kIoRep, 1, 1, 8, 0);
            vreducev2(UbU32(Fast512::kBIm), UbU32(io), ign, kIoRep, 1, 2, 8, 0);
        }
        PipeBarrier<PIPE_V>();
        if constexpr (Rows && Inverse) {
            vmuls(UbF(Fast512::kBIm), UbF(Fast512::kBIm), -1.0f, kPlaneRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        Fast512::Compute512ZeroBG(io);
        if constexpr (Rows && kLength == kShort) {
            Fast512::FinalTransposeInterleave(io);
        } else if constexpr (Rows) {
            Fast512::FinishRows1024(io);
            if constexpr (Inverse && ScaleRowInv) {
                vmuls(UbF(Fast512::kARe), UbF(Fast512::kARe), 9.765625e-4f, kPlaneRep, 1, 1, 8, 8);
                vmuls(UbF(Fast512::kAIm), UbF(Fast512::kAIm), -9.765625e-4f, kPlaneRep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
            }
        }
        if constexpr (wideOwnerRows) {
            Fast512::FinalInterleaveOwner1024(io);
        } else if constexpr (!ownerColumns && (!Rows || kLength == kLong)) {
            if constexpr (!Rows && Inverse) {
                static_assert(Width == kLong || Width == kWide, "unsupported inverse width");
                if constexpr (Width == kWide) {
                    vmuls(UbF(Fast512::kARe), UbF(Fast512::kARe), 9.5367431640625e-7f, kPlaneRep, 1, 1, 8, 8);
                    vmuls(UbF(Fast512::kAIm), UbF(Fast512::kAIm), -9.5367431640625e-7f, kPlaneRep, 1, 1, 8, 8);
                } else {
                    vmuls(UbF(Fast512::kARe), UbF(Fast512::kARe), 1.9073486328125e-6f, kPlaneRep, 1, 1, 8, 8);
                    vmuls(UbF(Fast512::kAIm), UbF(Fast512::kAIm), -1.9073486328125e-6f, kPlaneRep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
            }
#pragma unroll
            for (uint32_t i = 0U; i < 8U; ++i) {
                const uint32_t pos = i * kShort * kBytes;
                vgather(UbU32(io + 2U * pos), UbU32(Fast512::kInterMap), UbAddr(Fast512::kARe + pos), 8, 16);
            }
        }
        SetFlag<HardEvent::V_MTE3>(cur);
        WaitFlag<HardEvent::V_MTE3>(cur);
        if constexpr (ownerColumns) {
            constexpr uint32_t tilesPerBatch = kShort / kRadix;
            constexpr uint32_t bandFloats = kRadix * kRadix;
            constexpr uint16_t burst = bandFloats / kBlockFloats;
            constexpr uint16_t dstGap = kIoBytes / kDmaBytes - burst;
            const uint64_t base = static_cast<uint64_t>(tile / tilesPerBatch) * kShort * kShort * 2ULL
                + (tile % tilesPerBatch) * bandFloats;
            copy_ubuf_to_gm(y + base, UbF(Fast512::kARe), 0, tilesPerBatch, burst, 0, dstGap);
            copy_ubuf_to_gm(y + base + kTile, UbF(Fast512::kAIm), 0, tilesPerBatch, burst, 0, dstGap);
            if (tile + cores < totalTiles) SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        } else if constexpr (Rows) {
            copy_ubuf_to_gm(y + offset, UbF(io), 0, 1, kIoBytes / kDmaBytes, 0, 0);
        } else {
            copy_ubuf_to_gm(y + offset, UbF(io), 0, kShort, kBurst, 0, kGap);
        }
        if (tile + 2U * cores < totalTiles) SetFlag<HardEvent::MTE3_MTE2>(cur);
    }
    PipeBarrier<PIPE_ALL>();
}

template <uint32_t Width, bool Inverse, bool OutputOwner = false>
__aicore__ inline void RunCols1024(__gm__ float *x, __gm__ float *y, uint32_t batches,
                                  uint32_t core, uint32_t cores) {
    static_assert(!OutputOwner || (Width == kLong && !Inverse));
    constexpr uint32_t kHalfN = 512U;
    constexpr uint32_t kLanes = 8U;
    constexpr uint32_t kBands = Width / kLanes;
    constexpr uint16_t kBurst = 2U;
    constexpr uint16_t kLoadGap = static_cast<uint16_t>((2U * Width - kLanes) / 4U);
    constexpr uint16_t kStoreGap = static_cast<uint16_t>((Width - kLanes) / 4U);
    constexpr uint32_t kEvenRe = Fast512::kIo0;          // 16384 B (BG0)
    constexpr uint32_t kEvenIm = Fast512::kIo0 + 16640U; // 16384 B (BG1)
    constexpr uint32_t kIo     = Fast512::kIo1;          // 33280 B (BG0)
    const uint32_t totalTiles = batches * kBands;
    if (core >= totalTiles) return;

    Fast512::InitTwiddles(true, true);

    auto tileBase = [](uint32_t t) -> uint64_t {
        return (static_cast<uint64_t>(t / kBands) * 1024ULL * Width + (t % kBands) * kLanes) * 2ULL;
    };

    copy_gm_to_ubuf(UbF(kIo), x + tileBase(core), 0, kHalfN, kBurst, kLoadGap, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto ign = UbU32(Fast512::kScrBG0);

    for (uint32_t tile = core, tIdx = 0U; tile < totalTiles; tile += cores, ++tIdx) {
        const uint64_t base = tileBase(tile);
        // 1. Even rows: wait for the current load and the previous tile's stores.
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (tIdx != 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        vreducev2(UbU32(Fast512::kBRe), UbU32(kIo), ign, kIoRep, 1, 1, 8, 0);
        vreducev2(UbU32(Fast512::kBIm), UbU32(kIo), ign, kIoRep, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        copy_gm_to_ubuf(UbF(kIo), x + base + static_cast<uint64_t>(Width) * 2ULL, 0, kHalfN, kBurst, kLoadGap, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        Fast512::Compute512ZeroBG(Fast512::kIo0);
        vadds(UbF(kEvenRe), UbF(Fast512::kARe), 0.0f, kPlaneRep, 1, 1, 8, 8);
        vadds(UbF(kEvenIm), UbF(Fast512::kAIm), 0.0f, kPlaneRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        // 2. Odd 512 rows: deinterleave into kBRe/kBIm, compute using kIo as scratch!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        vreducev2(UbU32(Fast512::kBRe), UbU32(kIo), ign, kIoRep, 1, 1, 8, 0);
        vreducev2(UbU32(Fast512::kBIm), UbU32(kIo), ign, kIoRep, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();
        Fast512::Compute512ZeroBG(kIo);

        // 3. Zero-BG W_1024 multiply: odd=(kARe BG0, kAIm BG1) * tw=(kBRe BG1, kBIm BG0)
        // Broadcast W_1024 Re -> kBRe(BG1), Im -> kBIm(BG0)
        vbrcb(UbU32(Fast512::kBRe), UbU32(Fast512::kMergeBuf), 1, 8, 64);
        vbrcb(UbU32(Fast512::kBIm), UbU32(Fast512::kMergeBuf + kShort * kBytes), 1, 8, 64);
        PipeBarrier<PIPE_V>();
        // Split 64 reps into 2x32 reps using kIo(0..8KiB BG0, 8448..16640 BG1, 16640..24832 BG1, 25088..33280 BG0)
        // Note: need opposite BG for kARe(BG0)*kBIm(BG0) -> copy kBIm -> kScrBG1(BG1) per half (or swap!)
        const uint32_t p0 = kIo + 0U;      // BG0
        const uint32_t p1 = kIo + 8448U;   // BG1
        const uint32_t p2 = kIo + 25088U;  // BG0
        const uint32_t p3 = kIo + 16640U;  // BG1
#pragma unroll
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t off = h * 2048U;
            // kScrBG1(BG1) = twIm, kScrBG0(BG0) = twRe
            vadds(UbF(Fast512::kScrBG1, 0U), UbF(Fast512::kBIm, off), 0.0f, 32, 1, 1, 8, 8);
            vadds(UbF(Fast512::kScrBG0, 0U), UbF(Fast512::kBRe, off), 0.0f, 32, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            Fast512::VMul(p0, 0U, Fast512::kARe, off, Fast512::kBRe,    off, 32); // BG0 * BG1
            Fast512::VMul(p1, 0U, Fast512::kAIm, off, Fast512::kBIm,    off, 32); // BG1 * BG0
            Fast512::VMul(p2, 0U, Fast512::kARe, off, Fast512::kScrBG1, 0U,  32); // BG0 * BG1
            Fast512::VMul(p3, 0U, Fast512::kAIm, off, Fast512::kScrBG0, 0U,  32); // BG1 * BG0
            PipeBarrier<PIPE_V>();
            // Store rotated odd into kBRe(BG1) and kBIm(BG0) so even(BG0/BG1) +/- odd(BG1/BG0) has 0% BG conflict!
            Fast512::VSub(Fast512::kBRe, off, p0, 0U, p1, 0U, 32); // BG0 - BG1 -> BG1
            Fast512::VAdd(Fast512::kBIm, off, p2, 0U, p3, 0U, 32); // BG0 + BG1 -> BG0
            PipeBarrier<PIPE_V>();
        }

        // 4. Radix-2 merge: upper -> (kARe BG0, kAIm BG1), lower -> (kEvenRe BG0, kEvenIm BG1)
        Fast512::VAdd(Fast512::kARe, 0U, kEvenRe, 0U, Fast512::kBRe, 0U, kPlaneRep); // BG0 + BG1
        Fast512::VSub(kEvenRe,       0U, kEvenRe, 0U, Fast512::kBRe, 0U, kPlaneRep); // BG0 - BG1
        Fast512::VAdd(Fast512::kAIm, 0U, kEvenIm, 0U, Fast512::kBIm, 0U, kPlaneRep); // BG1 + BG0
        Fast512::VSub(kEvenIm,       0U, kEvenIm, 0U, Fast512::kBIm, 0U, kPlaneRep); // BG1 - BG0
        PipeBarrier<PIPE_V>();

        if constexpr (Inverse) {
            if constexpr (Width == 1024U) {
                vmuls(UbF(Fast512::kARe), UbF(Fast512::kARe),  9.5367431640625e-7f, kPlaneRep, 1, 1, 8, 8);
                vmuls(UbF(Fast512::kAIm), UbF(Fast512::kAIm), -9.5367431640625e-7f, kPlaneRep, 1, 1, 8, 8);
                vmuls(UbF(kEvenRe),       UbF(kEvenRe),        9.5367431640625e-7f, kPlaneRep, 1, 1, 8, 8);
                vmuls(UbF(kEvenIm),       UbF(kEvenIm),       -9.5367431640625e-7f, kPlaneRep, 1, 1, 8, 8);
            } else {
                vmuls(UbF(Fast512::kARe), UbF(Fast512::kARe),  4.76837158203125e-7f, kPlaneRep, 1, 1, 8, 8);
                vmuls(UbF(Fast512::kAIm), UbF(Fast512::kAIm), -4.76837158203125e-7f, kPlaneRep, 1, 1, 8, 8);
                vmuls(UbF(kEvenRe),       UbF(kEvenRe),        4.76837158203125e-7f, kPlaneRep, 1, 1, 8, 8);
                vmuls(UbF(kEvenIm),       UbF(kEvenIm),       -4.76837158203125e-7f, kPlaneRep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
        }

        if constexpr (OutputOwner) {
            // y layout: [batch][owner:4 rows][component][band][row:4][column:8].
            constexpr uint16_t kOwnersPerHalf = kHalfN / kOwner1024Rows;
            constexpr uint16_t kOwnerBurst = kOwner1024Band / kBlockFloats;
            constexpr uint16_t kOwnerGap = kIoBytes / kDmaBytes - kOwnerBurst;
            const uint64_t upper = static_cast<uint64_t>(tile / kBands) * kLong * kLong * 2ULL
                                 + (tile % kBands) * kOwner1024Band;
            const uint64_t lower = upper + kOwnersPerHalf * 2U * kTile;
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (tile + cores < totalTiles) {
                // Neither planar store uses kIo; load the next even half into it now.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                copy_gm_to_ubuf(UbF(kIo), x + tileBase(tile + cores), 0, kHalfN, kBurst, kLoadGap, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            copy_ubuf_to_gm(y + upper, UbF(Fast512::kARe), 0, kOwnersPerHalf, kOwnerBurst, 0, kOwnerGap);
            copy_ubuf_to_gm(y + upper + kTile, UbF(Fast512::kAIm), 0, kOwnersPerHalf, kOwnerBurst, 0, kOwnerGap);
            copy_ubuf_to_gm(y + lower, UbF(kEvenRe), 0, kOwnersPerHalf, kOwnerBurst, 0, kOwnerGap);
            copy_ubuf_to_gm(y + lower + kTile, UbF(kEvenIm), 0, kOwnersPerHalf, kOwnerBurst, 0, kOwnerGap);
            if (tile + cores < totalTiles) SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            continue;
        }

        // 5. Interleave & write upper half via kIo, lower half via kBRe (32 KiB at 33024..65792!)
#pragma unroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            const uint32_t pos = i * kShort * kBytes;
            vgather(UbU32(kIo + 2U * pos), UbU32(Fast512::kInterMap), UbAddr(Fast512::kARe + pos), 8, 16);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
#pragma unroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            const uint32_t pos = i * kShort * kBytes;
            vgather(UbU32(Fast512::kBRe + 2U * pos), UbU32(Fast512::kInterMap), UbAddr(kEvenRe + pos), 8, 16);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);

        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(y + base, UbF(kIo), 0, kHalfN, kBurst, 0, kStoreGap);
        if (tile + cores < totalTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            copy_gm_to_ubuf(UbF(kIo), x + tileBase(tile + cores), 0, kHalfN, kBurst, kLoadGap, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        copy_ubuf_to_gm(y + base + static_cast<uint64_t>(kHalfN) * Width * 2ULL,
                        UbF(Fast512::kBRe), 0, kHalfN, kBurst, 0, kStoreGap);
        if (tile + cores < totalTiles) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <uint32_t Width, bool Inverse>
__aicore__ inline void Run(__gm__ float *x, __gm__ float *y, uint32_t batches,
                           uint32_t core, uint32_t cores) {
    static_assert(Width == kShort || Width == kLong || Width == kWide, "unsupported grouped DIF length");
    if constexpr (Width == kWide) {
        RunContiguousRows<kWide>(x, y, batches * kShort, core, cores, Inverse, false, 1.0f);
    } else {
        RunPass<Width, Inverse, true>(x, y, batches, core, cores);
    }
    GlobalSync(cores);
    RunPass<Width, Inverse, false>(x, y, batches, core, cores);
}

__aicore__ inline void RunSquareOwner(__gm__ float *x, __gm__ float *y, uint32_t batches,
                                    uint32_t core, uint32_t cores) {
    // Each second-pass tile reads and overwrites its own GM range only.
    RunPass<kShort, false, false, false, true>(x, y, batches, core, cores);
    GlobalSync(cores);
    RunPass<kShort, false, true, false, true>(x, y, batches, core, cores);
}

__aicore__ inline void RunWideOwner(__gm__ float *x, __gm__ float *y, uint32_t batches,
                                  uint32_t core, uint32_t cores) {
    RunCols1024<kLong, false, true>(x, y, batches, core, cores);
    GlobalSync(cores);
    RunPass<kLong, false, true, false, true>(x, y, batches, core, cores, kLong);
}
} // namespace Packed512
