#pragma once

// Zero-BG-conflict grouped forward 256-pt DIF (16 x 4 x 4) with 16 independent lanes,
// with a column-first output-owner layout and double-buffered tile IO.
namespace Packed256 {
constexpr uint32_t kLength = 256U;
constexpr uint32_t kLanes = 16U;
constexpr uint32_t kElems = kLength * kLanes;
constexpr uint32_t kBands = kLength / kLanes;
constexpr uint32_t kGroupFloats = kLanes * kLanes;
constexpr float kInvSq2 = 0.70710678118654752440f;
constexpr float kC16_1 = 0.92387953251128673848f;
constexpr float kS16_1 = 0.38268343236508977173f;

// Exact BG0/BG1 UB layout (256B bank-group alternation; total 191,744 B <= 196,608 B):
constexpr uint32_t kARe        =      0U; // 16384 B (BG0: 0 mod 512)
constexpr uint32_t kAIm        =  16640U; // 16384 B (BG1: 256 mod 512)
constexpr uint32_t kBRe        =  33024U; // 16384 B (BG1: 256 mod 512)
constexpr uint32_t kBIm        =  49664U; // 16384 B (BG0: 0 mod 512)
constexpr uint32_t kW256Re_BG1 =  66304U; // 15360 B (BG1: 256 mod 512)
constexpr uint32_t kW256Im_BG1 =  81664U; // 15360 B (BG1: 256 mod 512)
constexpr uint32_t kTw16Re_BG0 =  97280U; //  1536 B (BG0/BG1 interleaved)
constexpr uint32_t kTw16Re_BG1 =  97536U;
constexpr uint32_t kTw16Im_BG0 =  98816U; //  1536 B (BG0/BG1 interleaved)
constexpr uint32_t kTw16Im_BG1 =  99072U;
constexpr uint32_t kTwRaw      = 100352U; //  3456 B (864 floats, init only)
constexpr uint32_t kInterMap   = 104448U;
constexpr uint32_t kIo0        = 108544U; // 33280 B (BG0: 0 mod 512)
constexpr uint32_t kIo1        = 141824U; // 33280 B (BG0: 0 mod 512)
constexpr uint32_t kS2cT2      = 175104U; //  8192 B (BG0: 0 mod 512)
constexpr uint32_t kS2cT3      = 183552U; //  8192 B (BG1: 256 mod 512)

static_assert((kARe & 511U) == 0U && (kAIm & 511U) == 256U);
static_assert((kBRe & 511U) == 256U && (kBIm & 511U) == 0U);
static_assert((kW256Re_BG1 & 511U) == 256U && (kW256Im_BG1 & 511U) == 256U);
static_assert((kIo0 & 511U) == 0U && (kIo1 & 511U) == 0U);
static_assert((kS2cT2 & 511U) == 0U && (kS2cT3 & 511U) == 256U);
static_assert(kS2cT3 + 8192U <= 192U * 1024U, "Packed256 ZeroBG UB overflow");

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

__aicore__ inline void InitTwiddles() {
    copy_gm_to_ubuf(UbF(kTwRaw), LargeOwnerFFT::kAllTwiddles, 0, 1, 108, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);

    // Expand W_256 into BG1 (240 -> 3840 floats via vbrcb)
    vbrcb(UbU32(kW256Re_BG1, 0U), UbU32(kTwRaw, 0U), 2, 16, 30);
    vbrcb(UbU32(kW256Re_BG1, 8U), UbU32(kTwRaw, 0U), 2, 16, 30);
    vbrcb(UbU32(kW256Im_BG1, 0U), UbU32(kTwRaw, 240U), 2, 16, 30);
    vbrcb(UbU32(kW256Im_BG1, 8U), UbU32(kTwRaw, 240U), 2, 16, 30);

    // Expand W_16 into BG0/BG1 interleaved pairs
    vadds(UbF(kTw16Re_BG0, 0U), UbF(kTwRaw, 480U), 0.0f, 3, 1, 1, 16, 8);
    vadds(UbF(kTw16Re_BG1, 0U), UbF(kTwRaw, 480U), 0.0f, 3, 1, 1, 16, 8);
    vadds(UbF(kTw16Im_BG0, 0U), UbF(kTwRaw, 672U), 0.0f, 3, 1, 1, 16, 8);
    vadds(UbF(kTw16Im_BG1, 0U), UbF(kTwRaw, 672U), 0.0f, 3, 1, 1, 16, 8);
    PipeBarrier<PIPE_V>();
}

// Input:  kARe[0..2047](BG0), kBRe[0..2047](BG1), kAIm[0..2047](BG1), kBIm[0..2047](BG0)
// Output: kARe[0..4095](BG0), kAIm[0..4095](BG1) in natural frequency order [k=0..255][lane=0..15]
// Scratch: `io` (33280 B, BG0-aligned) + kS2cT2 (BG0) + kS2cT3 (BG1)
__aicore__ inline void ForwardZeroBG(uint32_t io) {
    const uint32_t t2_0 = io + 0U;      // BG0
    const uint32_t t2_1 = io + 8448U;   // BG1
    const uint32_t t3_0 = io + 16640U;  // BG1
    const uint32_t t3_1 = io + 25088U;  // BG0

    // Stage 1: Exact Zero-BG OuterRadix16 -> writes Re to kARe(BG0), Im to kBIm(BG0)!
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

    // Final combine: Re -> kARe (BG0), Im -> kBIm (BG0) so single BG1 W_256 table has 0% conflict!
    VAdd(kARe, 0U,    t2_0, 0U,    t2_1, 0U,    16);
    VSub(kARe, 2048U, t2_0, 0U,    t2_1, 0U,    16);
    VAdd(kBIm, 0U,    t3_0, 0U,    t3_1, 0U,    16);
    VSub(kBIm, 2048U, t3_0, 0U,    t3_1, 0U,    16);
    VAdd(kARe, 1024U, t2_0, 1024U, t3_0, 1024U, 16);
    VSub(kARe, 3072U, t2_0, 1024U, t3_0, 1024U, 16);
    VSub(kBIm, 1024U, t3_1, 1024U, t2_1, 1024U, 16);
    VAdd(kBIm, 3072U, t3_1, 1024U, t2_1, 1024U, 16);
    PipeBarrier<PIPE_V>();

    // Twiddle 1: SINGLE-BATCH 60-rep ZERO-BG W_256 with vmla FMA (kARe=BG0, kBIm=BG0, kW256=BG1)
    const uint32_t wT0 = io + 0U;      // BG0 (15360 B)
    VMul(wT0,  0U,   kARe, 256U, kW256Re_BG1, 0U, 60);
    VMul(kBRe, 0U,   kBIm, 256U, kW256Im_BG1, 0U, 60);
    VMul(kAIm, 256U, kARe, 256U, kW256Im_BG1, 0U, 60);
    vadds(UbF(kAIm, 0U), UbF(kBIm, 0U), 0.0f, 4, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();
    VSub(kARe, 256U, wT0,  0U,   kBRe, 0U, 60);
    vmla(UbF(kAIm, 256U), UbF(kBIm, 256U), UbF(kW256Re_BG1, 0U), 60, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // Stage 2a: CONTIGUOUS 16-rep Radix-4 on a=0..3
    vadd(UbF(t2_0, 0U),    UbF(kARe, 0U),   UbF(kARe, 128U), 16, 1, 1, 1, 8, 32, 32);
    vsub(UbF(t2_0, 1024U), UbF(kARe, 0U),   UbF(kARe, 128U), 16, 1, 1, 1, 8, 32, 32);
    vadd(UbF(t2_1, 0U),    UbF(kARe, 64U),  UbF(kARe, 192U), 16, 1, 1, 1, 8, 32, 32);
    vsub(UbF(t2_1, 1024U), UbF(kARe, 64U),  UbF(kARe, 192U), 16, 1, 1, 1, 8, 32, 32);
    vadd(UbF(t3_0, 0U),    UbF(kAIm, 0U),   UbF(kAIm, 128U), 16, 1, 1, 1, 8, 32, 32);
    vsub(UbF(t3_1, 1024U), UbF(kAIm, 0U),   UbF(kAIm, 128U), 16, 1, 1, 1, 8, 32, 32);
    vadd(UbF(t3_1, 0U),    UbF(kAIm, 64U),  UbF(kAIm, 192U), 16, 1, 1, 1, 8, 32, 32);
    vsub(UbF(t3_0, 1024U), UbF(kAIm, 64U),  UbF(kAIm, 192U), 16, 1, 1, 1, 8, 32, 32);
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

    // Stage 2b: CONTIGUOUS ZERO-BG W_16 (48-rep)
    const uint32_t mT0 = io + 0U;      // BG0 (12288 B)
    const uint32_t mT3 = io + 12544U;  // BG1 (12288 B)
#pragma unroll
    for (uint32_t k1 = 1U; k1 < 4U; ++k1) {
        const uint32_t off   = k1 * 1024U;
        const uint32_t tOff  = (k1 - 1U) * 1024U;
        const uint32_t twOff = (k1 - 1U) * 128U;
        vmul(UbF(mT0,  tOff), UbF(kARe, off), UbF(kTw16Re_BG1, twOff), 16, 1, 1, 1, 8, 8, 0);
        vmul(UbF(kBRe, tOff), UbF(kAIm, off), UbF(kTw16Im_BG0, twOff), 16, 1, 1, 1, 8, 8, 0);
        vmul(UbF(kBIm, tOff), UbF(kARe, off), UbF(kTw16Im_BG1, twOff), 16, 1, 1, 1, 8, 8, 0);
        vmul(UbF(mT3,  tOff), UbF(kAIm, off), UbF(kTw16Re_BG0, twOff), 16, 1, 1, 1, 8, 8, 0);
    }
    PipeBarrier<PIPE_V>();
    VSub(kARe, 1024U, mT0,  0U, kBRe, 0U, 48);
    VAdd(kAIm, 1024U, kBIm, 0U, mT3,  0U, 48);
    PipeBarrier<PIPE_V>();

    // Stage 2c: CONTIGUOUS ZERO-BG Radix-4 on b=0..3
    const uint32_t sT0 = io + 256U;    // BG1 (16384 B)
    const uint32_t sT1 = io + 16896U;  // BG0 (16384 B)
    set_vector_mask(0, 0x00000000FFFFFFFFULL);
    vadds(UbF(sT0, 0U), UbF(kARe, 32U), 0.0f, 64, 1, 1, 8, 8);
    vadds(UbF(sT1, 0U), UbF(kAIm, 32U), 0.0f, 64, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0, 0x000000000000FFFFULL);
    vadd(UbF(kBRe,   0U),    UbF(kARe, 0U),  UbF(sT0, 0U),  64, 1, 1, 1, 2, 8, 8);
    vsub(UbF(kBRe,   1024U), UbF(kARe, 0U),  UbF(sT0, 0U),  64, 1, 1, 1, 2, 8, 8);
    vadd(UbF(kBIm,   0U),    UbF(kARe, 16U), UbF(sT0, 16U), 64, 1, 1, 1, 2, 8, 8);
    vsub(UbF(kBIm,   1024U), UbF(kARe, 16U), UbF(sT0, 16U), 64, 1, 1, 1, 2, 8, 8);
    vadd(UbF(kS2cT2, 0U),    UbF(kAIm, 0U),  UbF(sT1, 0U),  64, 1, 1, 1, 2, 8, 8);
    vsub(UbF(kS2cT3, 1024U), UbF(kAIm, 0U),  UbF(sT1, 0U),  64, 1, 1, 1, 2, 8, 8);
    vadd(UbF(kS2cT3, 0U),    UbF(kAIm, 16U), UbF(sT1, 16U), 64, 1, 1, 1, 2, 8, 8);
    vsub(UbF(kS2cT2, 1024U), UbF(kAIm, 16U), UbF(sT1, 16U), 64, 1, 1, 1, 2, 8, 8);
    PipeBarrier<PIPE_V>();

    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
    VAdd(kARe, 0U,    kBRe,   0U,    kBIm,   0U,    16);
    VSub(kARe, 2048U, kBRe,   0U,    kBIm,   0U,    16);
    VAdd(kAIm, 0U,    kS2cT2, 0U,    kS2cT3, 0U,    16);
    VSub(kAIm, 2048U, kS2cT2, 0U,    kS2cT3, 0U,    16);
    VAdd(kARe, 1024U, kBRe,   1024U, kS2cT2, 1024U, 16);
    VSub(kARe, 3072U, kBRe,   1024U, kS2cT2, 1024U, 16);
    VSub(kAIm, 1024U, kS2cT3, 1024U, kBIm,   1024U, 16);
    VAdd(kAIm, 3072U, kS2cT3, 1024U, kBIm,   1024U, 16);
    PipeBarrier<PIPE_V>();
}

// Row-major input for a sparse wave: fewer VA setups than the owner layout.
__aicore__ inline void RowsToSplitLanes(uint32_t io) {
#pragma unroll
    for (uint32_t half = 0U; half < 2U; ++half) {
        uint64_t in[16], out[16];
        const uint32_t dRe = half == 0U ? kARe : kBRe;
        const uint32_t dIm = half == 0U ? kAIm : kBIm;
#pragma unroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            in[i] = UbAddr(io + i * 2048U + half * 1024U);
            in[8U + i] = UbAddr(io + (8U + i) * 2048U + half * 1024U);
            out[2U * i] = UbAddr(((i & 1U) == 0U ? dRe : dIm) + (i >> 1U) * 64U);
            out[2U * i + 1U] = out[2U * i] + 32U;
        }
        set_va_reg_sb(VA0, out);
        set_va_reg_sb(VA1, out + 8);
        set_va_reg_sb(VA2, in);
        set_va_reg_sb(VA3, in + 8);
        scatter_vnchwconv_b32(VA0, VA2, 32, 8, 1);
    }
}

// [component][column band][row lane][inner column] -> split [column][row lane].
__aicore__ inline void OwnerToSplitLanes(uint32_t io) {
#pragma unroll
    for (uint32_t plane = 0U; plane < 2U; ++plane) {
#pragma unroll
        for (uint32_t half = 0U; half < 2U; ++half) {
            const uint32_t dst = plane == 0U ? (half == 0U ? kARe : kBRe)
                                            : (half == 0U ? kAIm : kBIm);
#pragma unroll
            for (uint32_t octet = 0U; octet < 2U; ++octet) {
                const uint32_t src = io + (plane * kElems + half * (kElems / 2U)) * 4U + octet * 32U;
                uint64_t in[16], out[16];
#pragma unroll
                for (uint32_t i = 0U; i < 8U; ++i) {
                    in[i] = UbAddr(src + i * 64U);
                    in[i + 8U] = UbAddr(src + (i + 8U) * 64U);
                    out[2U * i] = UbAddr(dst + (octet * 8U + i) * 64U);
                    out[2U * i + 1U] = out[2U * i] + 32U;
                }
                set_va_reg_sb(VA0, out);
                set_va_reg_sb(VA1, out + 8);
                set_va_reg_sb(VA2, in);
                set_va_reg_sb(VA3, in + 8);
                // Each repeat advances one 16x16 group in GM order and 16 columns in UB.
                scatter_vnchwconv_b32(VA0, VA2, kBands / 2U, 32, 32);
            }
        }
    }
}

// Transpose + interleave [k 0..255][row 0..15] SoA (kARe, kAIm) -> [row 0..15][k 0..255] AoS in io
__aicore__ inline void NaturalLanesToRows(uint32_t io) {
#pragma unroll
    for (uint32_t half = 0U; half < 2U; ++half) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            in[2U * i] = UbAddr(kARe + i * 64U + half * 32U);
            in[2U * i + 1U] = UbAddr(kAIm + i * 64U + half * 32U);
            out[2U * i] = UbAddr(io + (half * 8U + i) * 2048U);
            out[2U * i + 1U] = out[2U * i] + 32U;
        }
        set_va_reg_sb(VA0, out);
        set_va_reg_sb(VA1, out + 8);
        set_va_reg_sb(VA2, in);
        set_va_reg_sb(VA3, in + 8);
        scatter_vnchwconv_b32(VA0, VA2, 32, 2, 16);
    }
}

__aicore__ inline uint64_t TileOffset(uint32_t tile, uint32_t bandStride) {
    return static_cast<uint64_t>(tile / kBands) * kLength * kLength * 2ULL
        + (tile % kBands) * bandStride;
}

template <bool Rows>
__aicore__ inline void LoadTile(__gm__ float *src, uint32_t tile, uint32_t io) {
    if constexpr (Rows) {
        copy_gm_to_ubuf(UbF(io), src + TileOffset(tile, 2U * kElems), 0, 1, kElems / 4U, 0, 0);
    } else {
        copy_gm_to_ubuf(UbF(io), src + TileOffset(tile, 2U * kLanes),
                        0, kLength, kLanes / 4U, (kLength - kLanes) / 4U, 0);
    }
}

template <bool Rows, bool Owner>
__aicore__ inline void RunPass(__gm__ float *src, __gm__ float *y, uint32_t batches,
                               uint32_t core, uint32_t cores) {
    const uint32_t total = batches * kBands;
    if (core >= total) return;
    constexpr bool ownerColumns = Owner && !Rows;
    if constexpr (Rows != Owner) InitTwiddles();
    if constexpr (!Rows && !Owner) {
        copy_gm_to_ubuf(UbU32(kInterMap), kInter512_AIm.v, 0, 1, 128, 0, 0);
    }

    LoadTile<Rows>(src, core, kIo0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto ign = UbU32(kS2cT2);
    for (uint32_t tile = core, index = 0U; tile < total; tile += cores, ++index) {
        const bool odd = (index & 1U) != 0U;
        const auto cur = odd ? EVENT_ID1 : EVENT_ID0;
        const auto next = odd ? EVENT_ID0 : EVENT_ID1;
        const uint32_t io = odd ? kIo1 : kIo0;
        if (tile + cores < total) {
            if (index != 0U) {
                if constexpr (!ownerColumns) WaitFlag<HardEvent::MTE3_MTE2>(next);
                else WaitFlag<HardEvent::V_MTE2>(next);
            }
            LoadTile<Rows>(src, tile + cores, odd ? kIo0 : kIo1);
            SetFlag<HardEvent::MTE2_V>(next);
        }
        WaitFlag<HardEvent::MTE2_V>(cur);
        if constexpr (Rows) {
            if constexpr (Owner) OwnerToSplitLanes(io);
            else RowsToSplitLanes(io);
        } else {
            // The prior store reads both A planes until MTE3 releases them.
            if constexpr (ownerColumns) {
                if (index != 0U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);
            }
            vreducev2(UbU32(kARe), UbU32(io), ign, 64, 1, 1, 8, 0);
            vreducev2(UbU32(kAIm), UbU32(io), ign, 64, 1, 2, 8, 0);
            vreducev2(UbU32(kBRe), UbU32(io + 16384U), ign, 64, 1, 1, 8, 0);
            vreducev2(UbU32(kBIm), UbU32(io + 16384U), ign, 64, 1, 2, 8, 0);
        }
        PipeBarrier<PIPE_V>();
        ForwardZeroBG(io);
        if constexpr (Rows) {
            NaturalLanesToRows(io);
        } else if constexpr (ownerColumns) {
            // Column stores do not use io; only the FFT owns this slot.
            if (tile + 2U * cores < total) SetFlag<HardEvent::V_MTE2>(cur);
        } else {
#pragma unroll
            for (uint32_t i = 0U; i < 8U; ++i) {
                vgather(UbU32(io + i * 4096U), UbU32(kInterMap), UbAddr(kARe + i * 2048U), 8, 16);
            }
        }
        SetFlag<HardEvent::V_MTE3>(cur);
        WaitFlag<HardEvent::V_MTE3>(cur);
        if constexpr (Rows) {
            copy_ubuf_to_gm(y + TileOffset(tile, 2U * kElems), UbF(io), 0, 1, kElems / 4U, 0, 0);
            if (tile + 2U * cores < total) SetFlag<HardEvent::MTE3_MTE2>(cur);
        } else if constexpr (ownerColumns) {
            // One group per row owner, placed at this tile's column-band offset.
            constexpr uint16_t burst = kGroupFloats / 8U;
            constexpr uint16_t gap = (2U * kElems - kGroupFloats) / 8U;
            const uint64_t base = TileOffset(tile, kGroupFloats);
            copy_ubuf_to_gm(y + base, UbF(kARe), 0, kBands, burst, 0, gap);
            copy_ubuf_to_gm(y + base + kElems, UbF(kAIm), 0, kBands, burst, 0, gap);
            if (tile + cores < total) SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        } else {
            copy_ubuf_to_gm(y + TileOffset(tile, 2U * kLanes), UbF(io),
                            0, kLength, kLanes / 4U, 0, (kLength - kLanes) / 4U);
            if (tile + 2U * cores < total) SetFlag<HardEvent::MTE3_MTE2>(cur);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Run(__gm__ float *x, __gm__ float *y, uint32_t b, uint32_t core, uint32_t cores) {
    // Sparse waves favor the smaller row-major prologue; at higher occupancy
    // the owner layout removes the strided intermediate read and final write.
    if (2U * b * kBands < cores) {
        RunPass<true, false>(x, y, b, core, cores);
        GlobalSync(cores);
        RunPass<false, false>(y, y, b, core, cores);
    } else {
        RunPass<false, true>(x, y, b, core, cores);
        GlobalSync(cores);
        RunPass<true, true>(y, y, b, core, cores);
    }
}
} // namespace Packed256
