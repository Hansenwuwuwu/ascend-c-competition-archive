#pragma once

// Zero-Sync Heterogeneous AIC + AIV Batch-Split Co-Execution for 128 x 128 Inverse (B >= 16):
//   - ZERO CrossCoreSync, ZERO SyncAll, ZERO workspace!
//   - AIC side (20/24 AICs): runs PureAicDft::Run<128> on batches [0, bAic)
//   - AIV side (40/48 AIVs): runs 1-batch-per-AIV FP16 Packed128H (100% in UB, 3-stage Radix-8 x Radix-4 x Radix-4,
//     pre-scaled W_128*0.125, vmla FMA, contiguous Stage-3 writes, zero post-transpose copies, ping-pong Load/Store!)

namespace CoExec128Inv {

__aicore__ inline __ubuf__ half *UbH(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ half *>(LargeBandFFT::UbAddr(byteOff));
}
__aicore__ inline __ubuf__ uint16_t *UbU16(uint32_t byteOff) {
    return reinterpret_cast<__ubuf__ uint16_t *>(LargeBandFFT::UbAddr(byteOff));
}

// UB Layout (182,400 B used, within 192 KiB):
constexpr uint32_t kARe       =      0U; // 32768 B (BG0) [128 rows][128 halfs = 256B]
constexpr uint32_t kAIm       =  33024U; // 32768 B (BG1) delta = 33024 B
constexpr uint32_t kBRe       =  65792U; // 32768 B (BG1)
constexpr uint32_t kBIm       =  98816U; // 32768 B (BG0) delta = 33024 B
constexpr uint32_t kIo0       = 131584U; // 16384 B (BG0) ping-pong 16 rows FP32 AoS / scratch
constexpr uint32_t kIo1       = 148224U; // 16384 B (BG1) ping-pong 16 rows FP32 AoS / scratch
constexpr uint32_t kScr0      = 164864U; //  8192 B (BG0) 32 vectors of 128 halfs
constexpr uint32_t kScr1      = 173312U; //  8192 B (BG1) 32 vectors of 128 halfs
constexpr uint32_t kTw128Re   = 181504U; //   448 B (7 branches x 2 halves of 8, each 32B-aligned)
constexpr uint32_t kTw128Im   = 181952U; //   448 B

static_assert((kARe & 511U) == 0U && (kAIm & 511U) == 256U);
static_assert((kBRe & 511U) == 256U && (kBIm & 511U) == 0U);
static_assert((kAIm - kARe) == (kBIm - kBRe));
static_assert((kIo0 & 511U) == 0U && (kIo1 & 511U) == 256U);
static_assert((kScr0 & 511U) == 0U && (kScr1 & 511U) == 256U);
static_assert(kTw128Im + 448U <= 192U * 1024U, "CoExec128Inv UB overflow");

struct Tw128R8Bank {
    uint16_t twRe[224]; // 7 branches (q0=1..7) x 2 groups (j=0..7, j=8..15) x 16 halfs (32B-aligned!)
    uint16_t twIm[224]; // pre-scaled by 1/8 (0.125)
};

constexpr Tw128R8Bank MakeTw128R8Bank() {
    Tw128R8Bank t{};
    constexpr auto roots = LargeBandFFT::MakeQuarterCos8192();
    for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t g = (q0 - 1U) * 2U + h;
            for (uint32_t i = 0U; i < 8U; ++i) {
                const uint32_t j = h * 8U + i;
                const uint32_t ph = (q0 * j * 64U) & 8191U;
                const double re =  0.125 * static_cast<double>(LargeBandFFT::Cos8192(roots, ph));
                const double im = -0.125 * static_cast<double>(LargeBandFFT::NegSin8192(roots, ph));
                t.twRe[g * 16U + i] = PureAicSmall::SplitHalfBits(re);
                t.twIm[g * 16U + i] = PureAicSmall::SplitHalfBits(im);
            }
        }
    }
    return t;
}

alignas(256) static __gm__ constexpr auto kTwBankH   = MakeTw128R8Bank();

// Multiply 16 rows (4096 B) at (srcRe, srcIm) by 16 pre-scaled complex scalars at (twRe, twIm) -> (dstRe, dstIm).
// Uses kIo0 (4096B) & kIo1 (4096B) for expanded twiddles, kScr0 (4096B) & kScr1 (4096B) for intermediate products.
__aicore__ inline void Mul16RowsScalarTw(uint32_t dstRe, uint32_t dstIm,
                                         uint32_t srcRe, uint32_t srcIm,
                                         uint32_t twRe, uint32_t twIm) {
#pragma unroll
    for (uint32_t p = 0U; p < 8U; ++p) {
        vbrcb(UbU16(kIo0 +         p * 32U), UbU16(twRe),       8, 8, 1);
        vbrcb(UbU16(kIo0 + 2048U + p * 32U), UbU16(twRe + 32U), 8, 8, 1);
        vbrcb(UbU16(kIo1 +         p * 32U), UbU16(twIm),       8, 8, 1);
        vbrcb(UbU16(kIo1 + 2048U + p * 32U), UbU16(twIm + 32U), 8, 8, 1);
    }
    PipeBarrier<PIPE_V>();
    vmul(UbH(kScr0), UbH(srcRe), UbH(kIo0), 16, 1, 1, 1, 8, 8, 8);
    vmul(UbH(kScr1), UbH(srcIm), UbH(kIo1), 16, 1, 1, 1, 8, 8, 8);
    vmul(UbH(dstIm), UbH(srcRe), UbH(kIo1), 16, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vsub(UbH(dstRe), UbH(kScr0), UbH(kScr1), 16, 1, 1, 1, 8, 8, 8);
    vmla(UbH(dstIm), UbH(srcIm), UbH(kIo0),  16, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
}

// 128-pt Inverse FFT along outer dimension [128 rows][128 halfs = 256B]:
// Input:  (kARe, kAIm)
// Output: (kBRe, kBIm) in natural frequency order k = 0..127, scaled by 1/128!
__aicore__ inline void Ifft128OuterH() {
    half hZero       = static_cast<half>(0.0f);
    half hEighth     = static_cast<half>(0.125f);
    half hQtr        = static_cast<half>(0.25f);
    half hNQtr       = static_cast<half>(-0.25f);
    half hInvSq2     = static_cast<half>(0.70710678118654752440f);
    half hNegInvSq2  = static_cast<half>(-0.70710678118654752440f);
    // Pre-scaled by 0.25 for Stage 2 (eliminates vmuls(hQtr) on jj=1..3!)
    half hC16_1_q    = static_cast<half>(0.25f * 0.92387953251128673848f);
    half hS16_1_q    = static_cast<half>(0.25f * 0.38268343236508977173f);
    half hInvSq2_q   = static_cast<half>(0.25f * 0.70710678118654752440f);
    half hNegInvSq2_q= static_cast<half>(-0.25f * 0.70710678118654752440f);
    half hNegS16_1_q = static_cast<half>(-0.25f * 0.38268343236508977173f);
    half hNegC16_1_q = static_cast<half>(-0.25f * 0.92387953251128673848f);

    // ---- Stage 1: Radix-8 (rep=16, ZERO sub-loops!) + pre-scaled W_128*0.125 -> (kBRe, kBIm) ----
    // Even 4-pt (x0, x2, x4, x6) -> E0..E3 in (kIo0, kIo1)
    vadd(UbH(kScr0 +    0U), UbH(kARe +     0U), UbH(kARe + 16384U), 16, 1, 1, 1, 8, 8, 8); // a0R
    vsub(UbH(kScr0 + 4096U), UbH(kARe +     0U), UbH(kARe + 16384U), 16, 1, 1, 1, 8, 8, 8); // a1R
    vadd(UbH(kScr1 +    0U), UbH(kARe +  8192U), UbH(kARe + 24576U), 16, 1, 1, 1, 8, 8, 8); // a2R
    vsub(UbH(kScr1 + 4096U), UbH(kARe +  8192U), UbH(kARe + 24576U), 16, 1, 1, 1, 8, 8, 8); // a3R
    vadd(UbH(kBRe  +    0U), UbH(kAIm +     0U), UbH(kAIm + 16384U), 16, 1, 1, 1, 8, 8, 8); // a0I
    vsub(UbH(kBRe  + 4096U), UbH(kAIm +     0U), UbH(kAIm + 16384U), 16, 1, 1, 1, 8, 8, 8); // a1I
    vadd(UbH(kBRe  + 8192U), UbH(kAIm +  8192U), UbH(kAIm + 24576U), 16, 1, 1, 1, 8, 8, 8); // a2I
    vsub(UbH(kBRe  +12288U), UbH(kAIm +  8192U), UbH(kAIm + 24576U), 16, 1, 1, 1, 8, 8, 8); // a3I
    PipeBarrier<PIPE_V>();
    vadd(UbH(kIo0 +     0U), UbH(kScr0 +    0U), UbH(kScr1 +    0U), 16, 1, 1, 1, 8, 8, 8); // E0R
    vsub(UbH(kIo0 +  8192U), UbH(kScr0 +    0U), UbH(kScr1 +    0U), 16, 1, 1, 1, 8, 8, 8); // E2R
    vsub(UbH(kIo0 +  4096U), UbH(kScr0 + 4096U), UbH(kBRe  +12288U), 16, 1, 1, 1, 8, 8, 8); // E1R = a1R - a3I
    vadd(UbH(kIo0 + 12288U), UbH(kScr0 + 4096U), UbH(kBRe  +12288U), 16, 1, 1, 1, 8, 8, 8); // E3R = a1R + a3I
    vadd(UbH(kIo1 +     0U), UbH(kBRe  +    0U), UbH(kBRe  + 8192U), 16, 1, 1, 1, 8, 8, 8); // E0I
    vsub(UbH(kIo1 +  8192U), UbH(kBRe  +    0U), UbH(kBRe  + 8192U), 16, 1, 1, 1, 8, 8, 8); // E2I
    vadd(UbH(kIo1 +  4096U), UbH(kBRe  + 4096U), UbH(kScr1 + 4096U), 16, 1, 1, 1, 8, 8, 8); // E1I = a1I + a3R
    vsub(UbH(kIo1 + 12288U), UbH(kBRe  + 4096U), UbH(kScr1 + 4096U), 16, 1, 1, 1, 8, 8, 8); // E3I = a1I - a3R
    PipeBarrier<PIPE_V>();

    // Odd 4-pt (x1, x3, x5, x7) -> O0..O3 in (kBRe+16384, kBIm+16384)
    vadd(UbH(kScr0 +    0U), UbH(kARe +  4096U), UbH(kARe + 20480U), 16, 1, 1, 1, 8, 8, 8); // b0R
    vsub(UbH(kScr0 + 4096U), UbH(kARe +  4096U), UbH(kARe + 20480U), 16, 1, 1, 1, 8, 8, 8); // b1R
    vadd(UbH(kScr1 +    0U), UbH(kARe + 12288U), UbH(kARe + 28672U), 16, 1, 1, 1, 8, 8, 8); // b2R
    vsub(UbH(kScr1 + 4096U), UbH(kARe + 12288U), UbH(kARe + 28672U), 16, 1, 1, 1, 8, 8, 8); // b3R
    vadd(UbH(kBRe  +    0U), UbH(kAIm +  4096U), UbH(kAIm + 20480U), 16, 1, 1, 1, 8, 8, 8); // b0I
    vsub(UbH(kBRe  + 4096U), UbH(kAIm +  4096U), UbH(kAIm + 20480U), 16, 1, 1, 1, 8, 8, 8); // b1I
    vadd(UbH(kBRe  + 8192U), UbH(kAIm + 12288U), UbH(kAIm + 28672U), 16, 1, 1, 1, 8, 8, 8); // b2I
    vsub(UbH(kBRe  +12288U), UbH(kAIm + 12288U), UbH(kAIm + 28672U), 16, 1, 1, 1, 8, 8, 8); // b3I
    PipeBarrier<PIPE_V>();
    vadd(UbH(kBRe + 16384U), UbH(kScr0 +    0U), UbH(kScr1 +    0U), 16, 1, 1, 1, 8, 8, 8); // O0R
    vsub(UbH(kBRe + 24576U), UbH(kScr0 +    0U), UbH(kScr1 +    0U), 16, 1, 1, 1, 8, 8, 8); // O2R
    vsub(UbH(kBRe + 20480U), UbH(kScr0 + 4096U), UbH(kBRe  +12288U), 16, 1, 1, 1, 8, 8, 8); // O1R
    vadd(UbH(kBRe + 28672U), UbH(kScr0 + 4096U), UbH(kBRe  +12288U), 16, 1, 1, 1, 8, 8, 8); // O3R
    vadd(UbH(kBIm + 16384U), UbH(kBRe  +    0U), UbH(kBRe  + 8192U), 16, 1, 1, 1, 8, 8, 8); // O0I
    vsub(UbH(kBIm + 24576U), UbH(kBRe  +    0U), UbH(kBRe  + 8192U), 16, 1, 1, 1, 8, 8, 8); // O2I
    vadd(UbH(kBIm + 20480U), UbH(kBRe  + 4096U), UbH(kScr1 + 4096U), 16, 1, 1, 1, 8, 8, 8); // O1I
    vsub(UbH(kBIm + 28672U), UbH(kBRe  + 4096U), UbH(kScr1 + 4096U), 16, 1, 1, 1, 8, 8, 8); // O3I
    PipeBarrier<PIPE_V>();

    // t1 = W_8^{+1}*O1 = c*(O1R-O1I, O1R+O1I), t3 = W_8^{+3}*O3 = (-c*(O3R+O3I), c*(O3R-O3I))
    vsub(UbH(kBRe +    0U), UbH(kBRe + 20480U), UbH(kBIm + 20480U), 16, 1, 1, 1, 8, 8, 8);
    vadd(UbH(kBRe + 4096U), UbH(kBRe + 20480U), UbH(kBIm + 20480U), 16, 1, 1, 1, 8, 8, 8);
    vadd(UbH(kBRe + 8192U), UbH(kBRe + 28672U), UbH(kBIm + 28672U), 16, 1, 1, 1, 8, 8, 8);
    vsub(UbH(kBRe +12288U), UbH(kBRe + 28672U), UbH(kBIm + 28672U), 16, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vmuls(UbH(kScr0 +    0U), UbH(kBRe +    0U), hInvSq2,    16, 1, 1, 8, 8); // t1R
    vmuls(UbH(kScr0 + 4096U), UbH(kBRe + 4096U), hInvSq2,    16, 1, 1, 8, 8); // t1I
    vmuls(UbH(kScr1 +    0U), UbH(kBRe + 8192U), hNegInvSq2, 16, 1, 1, 8, 8); // t3R
    vmuls(UbH(kScr1 + 4096U), UbH(kBRe +12288U), hInvSq2,    16, 1, 1, 8, 8); // t3I
    PipeBarrier<PIPE_V>();

    // Combine E + W_8*O -> (kARe, kAIm)
    vadd(UbH(kARe +     0U), UbH(kIo0 +     0U), UbH(kBRe + 16384U), 16, 1, 1, 1, 8, 8, 8); // y0R
    vsub(UbH(kARe + 16384U), UbH(kIo0 +     0U), UbH(kBRe + 16384U), 16, 1, 1, 1, 8, 8, 8); // y4R
    vadd(UbH(kAIm +     0U), UbH(kIo1 +     0U), UbH(kBIm + 16384U), 16, 1, 1, 1, 8, 8, 8); // y0I
    vsub(UbH(kAIm + 16384U), UbH(kIo1 +     0U), UbH(kBIm + 16384U), 16, 1, 1, 1, 8, 8, 8); // y4I
    vadd(UbH(kARe +  4096U), UbH(kIo0 +  4096U), UbH(kScr0 +    0U), 16, 1, 1, 1, 8, 8, 8); // y1R
    vsub(UbH(kARe + 20480U), UbH(kIo0 +  4096U), UbH(kScr0 +    0U), 16, 1, 1, 1, 8, 8, 8); // y5R
    vadd(UbH(kAIm +  4096U), UbH(kIo1 +  4096U), UbH(kScr0 + 4096U), 16, 1, 1, 1, 8, 8, 8); // y1I
    vsub(UbH(kAIm + 20480U), UbH(kIo1 +  4096U), UbH(kScr0 + 4096U), 16, 1, 1, 1, 8, 8, 8); // y5I
    vsub(UbH(kARe +  8192U), UbH(kIo0 +  8192U), UbH(kBIm + 24576U), 16, 1, 1, 1, 8, 8, 8); // y2R = E2R - O2I
    vadd(UbH(kARe + 24576U), UbH(kIo0 +  8192U), UbH(kBIm + 24576U), 16, 1, 1, 1, 8, 8, 8); // y6R = E2R + O2I
    vadd(UbH(kAIm +  8192U), UbH(kIo1 +  8192U), UbH(kBRe + 24576U), 16, 1, 1, 1, 8, 8, 8); // y2I = E2I + O2R
    vsub(UbH(kAIm + 24576U), UbH(kIo1 +  8192U), UbH(kBRe + 24576U), 16, 1, 1, 1, 8, 8, 8); // y6I = E2I - O2R
    vadd(UbH(kARe + 12288U), UbH(kIo0 + 12288U), UbH(kScr1 +    0U), 16, 1, 1, 1, 8, 8, 8); // y3R
    vsub(UbH(kARe + 28672U), UbH(kIo0 + 12288U), UbH(kScr1 +    0U), 16, 1, 1, 1, 8, 8, 8); // y7R
    vadd(UbH(kAIm + 12288U), UbH(kIo1 + 12288U), UbH(kScr1 + 4096U), 16, 1, 1, 1, 8, 8, 8); // y3I
    vsub(UbH(kAIm + 28672U), UbH(kIo1 + 12288U), UbH(kScr1 + 4096U), 16, 1, 1, 1, 8, 8, 8); // y7I
    PipeBarrier<PIPE_V>();

    // Twiddle W_128^{+q0*j} * 0.125 -> (kBRe, kBIm)
    vmuls(UbH(kBRe), UbH(kARe), hEighth, 16, 1, 1, 8, 8);
    vmuls(UbH(kBIm), UbH(kAIm), hEighth, 16, 1, 1, 8, 8);
    for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
        const uint32_t rowOff = q0 * 4096U;
        const uint32_t twOff  = (q0 - 1U) * 64U;
        Mul16RowsScalarTw(kBRe + rowOff, kBIm + rowOff,
                          kARe + rowOff, kAIm + rowOff,
                          kTw128Re + twOff, kTw128Im + twOff);
    }

    // ---- Stage 2: Radix-4 on 8 groups of 16 (rep=8, stride=128) + pre-scaled W_16*0.25 -> (kARe, kAIm) ----
    for (uint32_t jj = 0U; jj < 4U; ++jj) {
        const uint32_t jOff = jj * 256U;
        vadd(UbH(kScr0 +    0U), UbH(kBRe +    0U + jOff), UbH(kBRe + 2048U + jOff), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr0 + 2048U), UbH(kBRe +    0U + jOff), UbH(kBRe + 2048U + jOff), 8, 1, 1, 1, 8, 128, 128);
        vadd(UbH(kScr0 + 4096U), UbH(kBRe + 1024U + jOff), UbH(kBRe + 3072U + jOff), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr0 + 6144U), UbH(kBRe + 1024U + jOff), UbH(kBRe + 3072U + jOff), 8, 1, 1, 1, 8, 128, 128);
        vadd(UbH(kScr1 +    0U), UbH(kBIm +    0U + jOff), UbH(kBIm + 2048U + jOff), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr1 + 2048U), UbH(kBIm +    0U + jOff), UbH(kBIm + 2048U + jOff), 8, 1, 1, 1, 8, 128, 128);
        vadd(UbH(kScr1 + 4096U), UbH(kBIm + 1024U + jOff), UbH(kBIm + 3072U + jOff), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr1 + 6144U), UbH(kBIm + 1024U + jOff), UbH(kBIm + 3072U + jOff), 8, 1, 1, 1, 8, 128, 128);
        PipeBarrier<PIPE_V>();

        const uint32_t y0R = kIo0 +     0U, y0I = kIo0 +  2048U;
        const uint32_t y1R = kIo0 +  4096U, y1I = kIo0 +  6144U;
        const uint32_t y2R = kIo0 +  8192U, y2I = kIo0 + 10240U;
        const uint32_t y3R = kIo0 + 12288U, y3I = kIo0 + 14336U;
        vadd(UbH(y0R), UbH(kScr0 +    0U), UbH(kScr0 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vadd(UbH(y0I), UbH(kScr1 +    0U), UbH(kScr1 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(y1R), UbH(kScr0 + 2048U), UbH(kScr1 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        vadd(UbH(y1I), UbH(kScr1 + 2048U), UbH(kScr0 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(y2R), UbH(kScr0 +    0U), UbH(kScr0 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(y2I), UbH(kScr1 +    0U), UbH(kScr1 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vadd(UbH(y3R), UbH(kScr0 + 2048U), UbH(kScr1 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(y3I), UbH(kScr1 + 2048U), UbH(kScr0 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        // q=0 always scaled by 0.25 -> direct to kARe/kAIm
        vmuls(UbH(kARe + 0U + jOff), UbH(y0R), hQtr, 8, 1, 1, 128, 8);
        vmuls(UbH(kAIm + 0U + jOff), UbH(y0I), hQtr, 8, 1, 1, 128, 8);
        if (jj == 0U) {
            vmuls(UbH(kARe + 1024U + jOff), UbH(y1R), hQtr, 8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 1024U + jOff), UbH(y1I), hQtr, 8, 1, 1, 128, 8);
            vmuls(UbH(kARe + 2048U + jOff), UbH(y2R), hQtr, 8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 2048U + jOff), UbH(y2I), hQtr, 8, 1, 1, 128, 8);
            vmuls(UbH(kARe + 3072U + jOff), UbH(y3R), hQtr, 8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 3072U + jOff), UbH(y3I), hQtr, 8, 1, 1, 128, 8);
        } else if (jj == 1U) {
            vmuls(UbH(kScr0 +    0U), UbH(y1R), hC16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 +    0U), UbH(y1I), hS16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr0 + 2048U), UbH(y1R), hS16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 + 2048U), UbH(y1I), hC16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr0 + 4096U), UbH(y3R), hS16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 + 4096U), UbH(y3I), hC16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr0 + 6144U), UbH(y3R), hC16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 + 6144U), UbH(y3I), hS16_1_q, 8, 1, 1, 8, 8);
            vsub(UbH(kIo1 +    0U), UbH(y2R), UbH(y2I), 8, 1, 1, 1, 8, 8, 8);
            vadd(UbH(kIo1 + 2048U), UbH(y2R), UbH(y2I), 8, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vsub(UbH(kARe + 1024U + jOff), UbH(kScr0 +    0U), UbH(kScr1 +    0U), 8, 1, 1, 1, 128, 8, 8);
            vadd(UbH(kAIm + 1024U + jOff), UbH(kScr0 + 2048U), UbH(kScr1 + 2048U), 8, 1, 1, 1, 128, 8, 8);
            vmuls(UbH(kARe + 2048U + jOff), UbH(kIo1 +    0U), hInvSq2_q, 8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 2048U + jOff), UbH(kIo1 + 2048U), hInvSq2_q, 8, 1, 1, 128, 8);
            vsub(UbH(kARe + 3072U + jOff), UbH(kScr0 + 4096U), UbH(kScr1 + 4096U), 8, 1, 1, 1, 128, 8, 8);
            vadd(UbH(kAIm + 3072U + jOff), UbH(kScr0 + 6144U), UbH(kScr1 + 6144U), 8, 1, 1, 1, 128, 8, 8);
        } else if (jj == 2U) {
            vsub(UbH(kScr0 +    0U), UbH(y1R), UbH(y1I), 8, 1, 1, 1, 8, 8, 8);
            vadd(UbH(kScr1 +    0U), UbH(y1R), UbH(y1I), 8, 1, 1, 1, 8, 8, 8);
            vadd(UbH(kScr0 + 2048U), UbH(y3R), UbH(y3I), 8, 1, 1, 1, 8, 8, 8);
            vsub(UbH(kScr1 + 2048U), UbH(y3R), UbH(y3I), 8, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmuls(UbH(kARe + 1024U + jOff), UbH(kScr0 +    0U), hInvSq2_q,    8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 1024U + jOff), UbH(kScr1 +    0U), hInvSq2_q,    8, 1, 1, 128, 8);
            vmuls(UbH(kARe + 2048U + jOff), UbH(y2I),           hNQtr,        8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 2048U + jOff), UbH(y2R),           hQtr,         8, 1, 1, 128, 8);
            vmuls(UbH(kARe + 3072U + jOff), UbH(kScr0 + 2048U), hNegInvSq2_q, 8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 3072U + jOff), UbH(kScr1 + 2048U), hInvSq2_q,    8, 1, 1, 128, 8);
        } else {
            vmuls(UbH(kScr0 +    0U), UbH(y1R), hS16_1_q,    8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 +    0U), UbH(y1I), hC16_1_q,    8, 1, 1, 8, 8);
            vmuls(UbH(kScr0 + 2048U), UbH(y1R), hC16_1_q,    8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 + 2048U), UbH(y1I), hS16_1_q,    8, 1, 1, 8, 8);
            vmuls(UbH(kScr0 + 4096U), UbH(y3R), hNegC16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 + 4096U), UbH(y3I), hNegS16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr0 + 6144U), UbH(y3R), hNegS16_1_q, 8, 1, 1, 8, 8);
            vmuls(UbH(kScr1 + 6144U), UbH(y3I), hNegC16_1_q, 8, 1, 1, 8, 8);
            vadd(UbH(kIo1 +    0U), UbH(y2R), UbH(y2I), 8, 1, 1, 1, 8, 8, 8);
            vsub(UbH(kIo1 + 2048U), UbH(y2R), UbH(y2I), 8, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vsub(UbH(kARe + 1024U + jOff), UbH(kScr0 +    0U), UbH(kScr1 +    0U), 8, 1, 1, 1, 128, 8, 8);
            vadd(UbH(kAIm + 1024U + jOff), UbH(kScr0 + 2048U), UbH(kScr1 + 2048U), 8, 1, 1, 1, 128, 8, 8);
            vmuls(UbH(kARe + 2048U + jOff), UbH(kIo1 +    0U), hNegInvSq2_q, 8, 1, 1, 128, 8);
            vmuls(UbH(kAIm + 2048U + jOff), UbH(kIo1 + 2048U), hInvSq2_q,    8, 1, 1, 128, 8);
            vsub(UbH(kARe + 3072U + jOff), UbH(kScr0 + 4096U), UbH(kScr1 + 4096U), 8, 1, 1, 1, 128, 8, 8);
            vadd(UbH(kAIm + 3072U + jOff), UbH(kScr0 + 6144U), UbH(kScr1 + 6144U), 8, 1, 1, 1, 128, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }

    // ---- Stage 3: Radix-4 on 32 groups of 4 (ONLY 4 iterations of rep=8, CONTIGUOUS writes!) -> (kBRe, kBIm) ----
    // Natural order: k = q2*32 + q1*8 + q0 (q0=0..7 contiguous in output!)
    for (uint32_t q1 = 0U; q1 < 4U; ++q1) {
        const uint32_t sBase = q1 * 1024U; // 4 rows * 256B
        const uint32_t dBase = q1 * 2048U; // 8 rows * 256B
        vadd(UbH(kScr0 +    0U), UbH(kARe + sBase +   0U), UbH(kARe + sBase + 512U), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr0 + 2048U), UbH(kARe + sBase +   0U), UbH(kARe + sBase + 512U), 8, 1, 1, 1, 8, 128, 128);
        vadd(UbH(kScr0 + 4096U), UbH(kARe + sBase + 256U), UbH(kARe + sBase + 768U), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr0 + 6144U), UbH(kARe + sBase + 256U), UbH(kARe + sBase + 768U), 8, 1, 1, 1, 8, 128, 128);
        vadd(UbH(kScr1 +    0U), UbH(kAIm + sBase +   0U), UbH(kAIm + sBase + 512U), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr1 + 2048U), UbH(kAIm + sBase +   0U), UbH(kAIm + sBase + 512U), 8, 1, 1, 1, 8, 128, 128);
        vadd(UbH(kScr1 + 4096U), UbH(kAIm + sBase + 256U), UbH(kAIm + sBase + 768U), 8, 1, 1, 1, 8, 128, 128);
        vsub(UbH(kScr1 + 6144U), UbH(kAIm + sBase + 256U), UbH(kAIm + sBase + 768U), 8, 1, 1, 1, 8, 128, 128);
        PipeBarrier<PIPE_V>();
        vmuls(UbH(kScr0), UbH(kScr0), hQtr, 32, 1, 1, 8, 8);
        vmuls(UbH(kScr1), UbH(kScr1), hQtr, 32, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(UbH(kBRe + dBase +     0U), UbH(kScr0 +    0U), UbH(kScr0 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(kBRe + dBase +  8192U), UbH(kScr0 + 2048U), UbH(kScr1 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(kBRe + dBase + 16384U), UbH(kScr0 +    0U), UbH(kScr0 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vadd(UbH(kBRe + dBase + 24576U), UbH(kScr0 + 2048U), UbH(kScr1 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        vadd(UbH(kBIm + dBase +     0U), UbH(kScr1 +    0U), UbH(kScr1 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vadd(UbH(kBIm + dBase +  8192U), UbH(kScr1 + 2048U), UbH(kScr0 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(kBIm + dBase + 16384U), UbH(kScr1 +    0U), UbH(kScr1 + 4096U), 8, 1, 1, 1, 8, 8, 8);
        vsub(UbH(kBIm + dBase + 24576U), UbH(kScr1 + 2048U), UbH(kScr0 + 6144U), 8, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    (void)hZero;
}

// 128x128 FP16 in-UB transpose (8 scatter_vnchwconv_b16 instructions per plane)
__aicore__ inline void Transpose128H(uint32_t dst, uint32_t src) {
#pragma unroll
    for (uint32_t rBlk = 0U; rBlk < 8U; ++rBlk) {
        uint64_t in[16], out[16];
#pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            in[i]  = LargeBandFFT::UbAddr(src + (rBlk * 16U + i) * 256U);
            out[i] = LargeBandFFT::UbAddr(dst + i * 256U + rBlk * 32U);
        }
        set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
        set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
        scatter_vnchwconv_b16(VA0, VA2, 8, 128, 1);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void RunAivBatches(__gm__ float *xGm, __gm__ float *yGm,
                                     uint32_t bStart, uint32_t B, uint32_t aivIdx, uint32_t numAiv) {
    if (bStart + aivIdx >= B) return;
    set_mask_norm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    copy_gm_to_ubuf(UbU16(kTw128Re), kTwBankH.twRe, 0, 1, 28, 0, 0); // 448 halfs = 896B = 28 blks
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);

    auto ign = UbU16(kScr0);
    constexpr uint64_t kBatchFloats = 128ULL * 128ULL * 2ULL; // 32768 floats = 128 KiB

    for (uint32_t b = bStart + aivIdx; b < B; b += numAiv) {
        __gm__ float *xb = xGm + b * kBatchFloats;
        __gm__ float *yb = yGm + b * kBatchFloats;

        // 1. Ping-pong Load 128x128 FP32 AoS -> FP16 planar (kARe, kAIm) in 8 chunks of 16 KiB (overlapped MTE2!)
        copy_gm_to_ubuf(LargeBandFFT::UbF(kIo0), xb, 0, 1, 512, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t c = 0U; c < 8U; ++c) {
            const bool odd = (c & 1U) != 0U;
            const uint32_t curBuf = odd ? kIo1 : kIo0;
            const uint32_t nxtBuf = odd ? kIo0 : kIo1;
            const auto curEv = odd ? EVENT_ID1 : EVENT_ID0;
            const auto nxtEv = odd ? EVENT_ID0 : EVENT_ID1;
            if (c + 1U < 8U) {
                if (c >= 1U) WaitFlag<HardEvent::V_MTE2>(nxtEv);
                copy_gm_to_ubuf(LargeBandFFT::UbF(nxtBuf), xb + (c + 1U) * 4096U, 0, 1, 512, 0, 0);
                SetFlag<HardEvent::MTE2_V>(nxtEv);
            }
            WaitFlag<HardEvent::MTE2_V>(curEv);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f322f16(UbH(kBRe), LargeBandFFT::UbF(curBuf), 64, 1, 1, 4, 8);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            if (c + 2U < 8U) SetFlag<HardEvent::V_MTE2>(curEv);
            PipeBarrier<PIPE_V>();
            vreducev2(UbU16(kARe + c * 4096U), UbU16(kBRe), ign, 32, 1, 1, 8, 0);
            vreducev2(UbU16(kAIm + c * 4096U), UbU16(kBRe), ign, 32, 1, 2, 8, 0);
            PipeBarrier<PIPE_V>();
        }

        // Compute both axes; the last output transpose is fused with the interleave below.
        Ifft128OuterH();
        Transpose128H(kARe, kBRe);
        Transpose128H(kAIm, kBIm);
        Ifft128OuterH();

        // 3. Ping-pong Interleave FP16 -> FP32 AoS -> Store 128x128 in 8 chunks of 16 KiB (overlapped MTE3!)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const bool odd = (c & 1U) != 0U;
            const uint32_t curBuf = odd ? kIo1 : kIo0;
            const auto curEv = odd ? EVENT_ID3 : EVENT_ID2;
            if (c >= 2U) WaitFlag<HardEvent::MTE3_V>(curEv);
            // A repeat covers eight columns of sixteen rows, with both components.
            uint64_t in[16], out[16];
#pragma unroll
            for (uint32_t i = 0U; i < 16U; ++i) {
                const uint32_t plane = (i & 1U) == 0U ? kBRe : kBIm;
                in[i] = LargeBandFFT::UbAddr(plane + (i >> 1U) * 256U + c * 32U);
                out[i] = LargeBandFFT::UbAddr(kARe + i * 512U);
            }
            set_va_reg_sb(VA0, out); set_va_reg_sb(VA1, out + 8);
            set_va_reg_sb(VA2, in);  set_va_reg_sb(VA3, in + 8);
            scatter_vnchwconv_b16(VA0, VA2, 16, 1, 64);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(LargeBandFFT::UbF(curBuf), UbH(kARe), 64, 1, 1, 8, 4);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            SetFlag<HardEvent::V_MTE3>(curEv);
            WaitFlag<HardEvent::V_MTE3>(curEv);
            copy_ubuf_to_gm(yb + c * 4096U, LargeBandFFT::UbF(curBuf), 0, 1, 512, 0, 0);
            if (c + 2U < 8U) SetFlag<HardEvent::MTE3_V>(curEv);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    const uint32_t B = t.B;
    const uint32_t numAic = t.numCores;
    const uint32_t numAiv = numAic * 2U;
    uint32_t bAiv = (B * 60U) / 100U;
    if (bAiv > numAiv && B <= numAiv * 2U) {
        bAiv = numAiv;
    }
    const uint32_t bAic = B - bAiv;

    if ASCEND_IS_AIC {
        if (bAic > 0U) {
            FourierTransform2DTilingData tAic = t;
            tAic.B = bAic;
            PureAicDft::Run<128>(x, y, &tAic);
        }
    } else {
        RunAivBatches(reinterpret_cast<__gm__ float *>(x), reinterpret_cast<__gm__ float *>(y),
                      bAic, B, GetBlockIdx(), numAiv);
    }
}
} // namespace CoExec128Inv
