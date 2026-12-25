#pragma once

// v4band: Universal ZERO-WORKSPACE Pure-AIV Bandwidth-Oriented 2D FFT Engine
// Covers ALL large shapes (max(N, M) >= 1024 && N * M > 8192, plus optional 512x512)
// with ZERO user workspace, ZERO runtime scalar twiddle loops, and 100% wide/contiguous DMA:
//   subMode 10: Class A/B1 - Square & Wide-Multiple Squares (N in {512..8192}, M = K*N, K >= 1)
//   subMode 11: Class C2   - Tall K-Block DIT (N = K*M, N in {1024..8192}, M in {64..4096})
//   subMode 12: Class C1   - Tall Narrow Aggregate-UB (N in {1024..8192}, M in {2..32})
//   subMode 13: Class B2   - Wide Direct Global Sync (N in {2..512}, M in {1024..8192})
//   subMode 14: Class B2   - Wide Direct Per-Batch Independent (0 SyncAll, large B)
//
// Inverse uses the exact 2D Conjugate Trick: IFFT2D(x) = (1/(N*M)) * conj(FFT2D(conj(x))).

namespace LargeBandFFT {

// ==================== Compile-Time FP64 -> FP32 Tables ====================

struct QuarterCos8192 {
    float v[2049];
};

constexpr QuarterCos8192 MakeQuarterCos8192() {
    QuarterCos8192 q{};
    for (uint32_t k = 0; k <= 2048U; ++k) {
        const double x = 6.283185307179586476925286766559 * static_cast<double>(k) / 8192.0;
        const double x2 = x * x;
        double cv = 1.0, ct = 1.0;
        for (uint32_t j = 1; j <= 14U; ++j) {
            ct *= -x2 / (static_cast<double>(2U * j - 1U) * static_cast<double>(2U * j));
            cv += ct;
        }
        q.v[k] = static_cast<float>(cv);
    }
    return q;
}

constexpr float Cos8192(const QuarterCos8192 &q, uint32_t p) {
    p &= 8191U;
    if (p <= 2048U) return q.v[p];
    if (p <= 4096U) return -q.v[4096U - p];
    if (p <= 6144U) return -q.v[p - 4096U];
    return q.v[8192U - p];
}

constexpr float NegSin8192(const QuarterCos8192 &q, uint32_t p) {
    // -sin(theta) = cos(theta + pi/2) = Cos8192(p + 2048)
    return Cos8192(q, p + 2048U);
}

// Unified Stage Twiddle Tables (all forward W_L^k = exp(-2*pi*i*k/L)):
// - tw64[7][64] Re/Im: W_64^(b * (idx & 7)) repeated 8x per vector (896 floats = 3.5 KiB)
// - tw512[7][64] Re/Im: W_512^(b * idx) (896 floats = 3.5 KiB)
// - tw1024[1][512] Re/Im: W_1024^idx (1024 floats = 4 KiB)
// - tw2048[3][512] Re/Im: W_2048^(b * idx) (3072 floats = 12 KiB)
// - tw4096[7][512] Re/Im: W_4096^(b * idx) (7168 floats = 28 KiB)
// - tw8192Base[512] Re/Im: W_8192^idx (1024 floats = 4 KiB)
// - tw256[3][64] Re/Im: W_256^(b * idx) (384 floats = 1.5 KiB)
// - tw128[1][64] Re/Im: W_128^idx (128 floats = 0.5 KiB)
struct BandTwiddleBank {
    float tw64Re[448];
    float tw64Im[448];
    float tw512Re[448];
    float tw512Im[448];
    float tw1024Re[512];
    float tw1024Im[512];
    float tw2048Re[1536];
    float tw2048Im[1536];
    float tw4096Re[3584];
    float tw4096Im[3584];
    float tw8192Re[512];
    float tw8192Im[512];
    float tw256Re[192];
    float tw256Im[192];
    float tw128Re[64];
    float tw128Im[64];
};

constexpr BandTwiddleBank MakeBandTwiddleBank() {
    constexpr auto q = MakeQuarterCos8192();
    BandTwiddleBank t{};
    // Stage 1 (W=8, rad=8): W_64^(b * (i & 7)), step = 8192 / 64 = 128
    for (uint32_t b = 1U; b < 8U; ++b) {
        const uint32_t base = (b - 1U) * 64U;
        for (uint32_t i = 0; i < 64U; ++i) {
            const uint32_t p = (b * (i & 7U) * 128U) & 8191U;
            t.tw64Re[base + i] = Cos8192(q, p);
            t.tw64Im[base + i] = NegSin8192(q, p);
        }
    }
    // Stage 2 (W=64, rad=8): W_512^(b * i), step = 8192 / 512 = 16
    for (uint32_t b = 1U; b < 8U; ++b) {
        const uint32_t base = (b - 1U) * 64U;
        for (uint32_t i = 0; i < 64U; ++i) {
            const uint32_t p = (b * i * 16U) & 8191U;
            t.tw512Re[base + i] = Cos8192(q, p);
            t.tw512Im[base + i] = NegSin8192(q, p);
        }
    }
    // Stage 3 for L=1024 (W=512, rad=2): W_1024^i, step = 8
    for (uint32_t i = 0; i < 512U; ++i) {
        const uint32_t p = (i * 8U) & 8191U;
        t.tw1024Re[i] = Cos8192(q, p);
        t.tw1024Im[i] = NegSin8192(q, p);
    }
    // Stage 3 for L=2048 (W=512, rad=4): W_2048^(b * i), step = 4
    for (uint32_t b = 1U; b < 4U; ++b) {
        const uint32_t base = (b - 1U) * 512U;
        for (uint32_t i = 0; i < 512U; ++i) {
            const uint32_t p = (b * i * 4U) & 8191U;
            t.tw2048Re[base + i] = Cos8192(q, p);
            t.tw2048Im[base + i] = NegSin8192(q, p);
        }
    }
    // Stage 3 for L=4096, 8192 (W=512, rad=8): W_4096^(b * i), step = 2
    for (uint32_t b = 1U; b < 8U; ++b) {
        const uint32_t base = (b - 1U) * 512U;
        for (uint32_t i = 0; i < 512U; ++i) {
            const uint32_t p = (b * i * 2U) & 8191U;
            t.tw4096Re[base + i] = Cos8192(q, p);
            t.tw4096Im[base + i] = NegSin8192(q, p);
        }
    }
    // Stage 4 base for L=8192 (W=4096, rad=2): W_8192^i, step = 1
    for (uint32_t i = 0; i < 512U; ++i) {
        t.tw8192Re[i] = Cos8192(q, i);
        t.tw8192Im[i] = NegSin8192(q, i);
    }
    // Stage 2 for L=256 (W=64, rad=4): W_256^(b * i), step = 32
    for (uint32_t b = 1U; b < 4U; ++b) {
        const uint32_t base = (b - 1U) * 64U;
        for (uint32_t i = 0; i < 64U; ++i) {
            const uint32_t p = (b * i * 32U) & 8191U;
            t.tw256Re[base + i] = Cos8192(q, p);
            t.tw256Im[base + i] = NegSin8192(q, p);
        }
    }
    // Stage 2 for L=128 (W=64, rad=2): W_128^i, step = 64
    for (uint32_t i = 0; i < 64U; ++i) {
        const uint32_t p = (i * 64U) & 8191U;
        t.tw128Re[i] = Cos8192(q, p);
        t.tw128Im[i] = NegSin8192(q, p);
    }
    return t;
}

// Full 8192-point half-period cos/-sin table (4096 Re + 4096 Im = 32 KiB) for K-block/Direct twiddles
struct FullRoot8192 {
    float re[4096];
    float im[4096];
};

constexpr FullRoot8192 MakeFullRoot8192() {
    constexpr auto q = MakeQuarterCos8192();
    FullRoot8192 r{};
    for (uint32_t i = 0; i < 4096U; ++i) {
        r.re[i] = Cos8192(q, i);
        r.im[i] = NegSin8192(q, i);
    }
    return r;
}

// Compile-time Gather Tables (byte offsets for vgather):
// 1. Interleave 512 complex from planar (Re at base, Im at base + ImDeltaBytes) -> 1024 AoS floats
template <uint32_t ImDeltaBytes>
struct Interleave512Table {
    uint32_t v[1024];
};

template <uint32_t ImDeltaBytes>
constexpr Interleave512Table<ImDeltaBytes> MakeInterleave512() {
    Interleave512Table<ImDeltaBytes> g{};
    for (uint32_t i = 0; i < 512U; ++i) {
        g.v[2U * i] = i * 4U;
        g.v[2U * i + 1U] = ImDeltaBytes + i * 4U;
    }
    return g;
}

// 2. 32x32 AoS complex64 transpose gather table (2048 floats = 8 KiB)
struct Trans32x32Table {
    uint32_t v[2048];
};

constexpr Trans32x32Table MakeTrans32x32() {
    Trans32x32Table g{};
    for (uint32_t c = 0; c < 32U; ++c) {
        for (uint32_t r = 0; r < 32U; ++r) {
            const uint32_t dst = (c * 32U + r) * 2U;
            const uint32_t src = (r * 32U + c) * 8U;
            g.v[dst] = src;
            g.v[dst + 1U] = src + 4U;
        }
    }
    return g;
}

// W_16^g for g=0..7 (exact FP32 constants for Stage 4 of L=8192)
struct ScalarW16 {
    float re[8];
    float im[8];
};

constexpr ScalarW16 MakeScalarW16() {
    constexpr auto q = MakeQuarterCos8192();
    ScalarW16 s{};
    for (uint32_t g = 0; g < 8U; ++g) {
        s.re[g] = Cos8192(q, g * 512U);
        s.im[g] = NegSin8192(q, g * 512U);
    }
    return s;
}

alignas(256) static __gm__ constexpr auto kTwBank = MakeBandTwiddleBank();
alignas(256) static __gm__ constexpr auto kRoot8192 = MakeFullRoot8192();
alignas(256) static __gm__ constexpr auto kInter512_16K = MakeInterleave512<16384U>();
alignas(256) static __gm__ constexpr auto kInter512_32K = MakeInterleave512<32768U>();
alignas(256) static __gm__ constexpr auto kTrans32x32 = MakeTrans32x32();
static constexpr auto kW16 = MakeScalarW16();
static constexpr float kInvSq2 = 0.70710678118654752440f;

// ==================== Raw UB Helpers ====================

__aicore__ inline uintptr_t UbAddr(uint32_t byteOff) {
#ifdef FFT2D_CPU_EMU
    return reinterpret_cast<uintptr_t>(gUB) + static_cast<uintptr_t>(byteOff);
#else
    return static_cast<uintptr_t>(byteOff);
#endif
}

__aicore__ inline __ubuf__ float *UbF(uint32_t byteOff, uint32_t elemOff = 0U) {
    return reinterpret_cast<__ubuf__ float *>(UbAddr(byteOff) + static_cast<uintptr_t>(elemOff) * 4U);
}

__aicore__ inline __ubuf__ uint32_t *UbU32(uint32_t byteOff, uint32_t elemOff = 0U) {
    return reinterpret_cast<__ubuf__ uint32_t *>(UbAddr(byteOff) + static_cast<uintptr_t>(elemOff) * 4U);
}

__aicore__ inline void GlobalSync(uint32_t numCores) {
    PipeBarrier<PIPE_ALL>();
    if (numCores > 1U) {
        SyncAll<true>();
        PipeBarrier<PIPE_ALL>();
    }
}

// Single-instruction hardware transpose [8, Q] -> [Q, 8] for float32 (Q >= 8, Q multiple of 8).
// For Q == 8 (L=64): 8x8 uses 1 repeat with in[8..15] dummy; for Q >= 16: Q/16 repeats.
__aicore__ inline void Transpose8xQ(uint32_t dstByte, uint32_t srcByte, uint32_t Q) {
    uint64_t in[16], out[16];
    if (Q == 8U) {
        // 8x8 float32 transpose: 1 repeat, out[2*c] gets column c (r=0..7)
#pragma unroll
        for (uint32_t i = 0; i < 8U; ++i) {
            in[i] = static_cast<uint64_t>(UbAddr(srcByte + i * 32U));
            in[8U + i] = static_cast<uint64_t>(UbAddr(srcByte));
            out[2U * i] = static_cast<uint64_t>(UbAddr(dstByte + i * 32U));
            out[2U * i + 1U] = static_cast<uint64_t>(UbAddr(dstByte + 256U + i * 32U)); // scratch tail
        }
        set_va_reg_sb(VA0, out);
        set_va_reg_sb(VA1, out + 8);
        set_va_reg_sb(VA2, in);
        set_va_reg_sb(VA3, in + 8);
        scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        return;
    }
    const uint32_t rep = Q / 16U;
    const uint16_t ds = (rep == 1U) ? 0U : 16U;
    const uint16_t ss = (rep == 1U) ? 0U : 2U;
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        in[i] = static_cast<uint64_t>(UbAddr(srcByte + i * Q * 4U));
        in[8U + i] = static_cast<uint64_t>(UbAddr(srcByte + i * Q * 4U + 32U));
        out[2U * i] = static_cast<uint64_t>(UbAddr(dstByte + i * 32U));
        out[2U * i + 1U] = static_cast<uint64_t>(UbAddr(dstByte + (8U + i) * 32U));
    }
    set_va_reg_sb(VA0, out);
    set_va_reg_sb(VA1, out + 8);
    set_va_reg_sb(VA2, in);
    set_va_reg_sb(VA3, in + 8);
    scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(rep), ds, ss);
}

// Forward Radix-8 butterfly on 8 branches of `len` floats (len in {64, 128, 256, 512}, multiple of 64).
// Uses `tmpByte` (16 KiB = 8 x 512 floats) as scratch.
// Writes branch p (0..7) to `dstReByte + p * dstBranchElemOff * 4` with (dstBlkStride, dstRepStride).
template <uint8_t DstBlkStride, uint8_t DstRepStride>
__aicore__ inline void Radix8Chunk(
    uint32_t dstReByte, uint32_t dstImByte, uint32_t dstBranchElems,
    uint32_t srcReByte, uint32_t srcImByte, uint32_t srcBranchElems,
    uint32_t tmpByte, uint8_t rep) {
    const uint32_t bS = srcBranchElems;
    const uint32_t bD = dstBranchElems;

    // === EVEN HALF (y0, y2, y4, y6): depends ONLY on s0..s3 ===
    const uint32_t e0R = tmpByte + 0U * 2048U;
    const uint32_t e1R = tmpByte + 1U * 2048U;
    const uint32_t e2R = tmpByte + 2U * 2048U;
    const uint32_t e3R = tmpByte + 3U * 2048U;
    const uint32_t s0I = tmpByte + 4U * 2048U;
    const uint32_t s1I = tmpByte + 5U * 2048U;
    const uint32_t s2I = tmpByte + 6U * 2048U;
    const uint32_t s3I = tmpByte + 7U * 2048U;

    vadd(UbF(e0R), UbF(srcReByte, 0U * bS), UbF(srcReByte, 4U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(e1R), UbF(srcReByte, 1U * bS), UbF(srcReByte, 5U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(e2R), UbF(srcReByte, 2U * bS), UbF(srcReByte, 6U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(e3R), UbF(srcReByte, 3U * bS), UbF(srcReByte, 7U * bS), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // Slots 4..7: e0R, e2R, e1R, e3R
    vadd(UbF(s0I), UbF(e0R), UbF(e2R), rep, 1, 1, 1, 8, 8, 8); // slot4 = e0R
    vsub(UbF(s1I), UbF(e0R), UbF(e2R), rep, 1, 1, 1, 8, 8, 8); // slot5 = e2R
    vadd(UbF(s2I), UbF(e1R), UbF(e3R), rep, 1, 1, 1, 8, 8, 8); // slot6 = e1R
    vsub(UbF(s3I), UbF(e1R), UbF(e3R), rep, 1, 1, 1, 8, 8, 8); // slot7 = e3R
    PipeBarrier<PIPE_V>();

    // Write y0R, y4R (frees slots 4, 6!)
    vadd(UbF(dstReByte, 0U * bD), UbF(s0I), UbF(s2I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstReByte, 4U * bD), UbF(s0I), UbF(s2I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    // Load s0I..s3I into slots 0..3
    vadd(UbF(e0R), UbF(srcImByte, 0U * bS), UbF(srcImByte, 4U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(e1R), UbF(srcImByte, 1U * bS), UbF(srcImByte, 5U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(e2R), UbF(srcImByte, 2U * bS), UbF(srcImByte, 6U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(e3R), UbF(srcImByte, 3U * bS), UbF(srcImByte, 7U * bS), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    // e0I -> slot4, e1I -> slot6
    vadd(UbF(s0I), UbF(e0R), UbF(e2R), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(s2I), UbF(e1R), UbF(e3R), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    // Write y0I, y4I
    vadd(UbF(dstImByte, 0U * bD), UbF(s0I), UbF(s2I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstImByte, 4U * bD), UbF(s0I), UbF(s2I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    // e2I -> slot4, e3I -> slot6 (slots 5=e2R, 7=e3R still live!)
    vsub(UbF(s0I), UbF(e0R), UbF(e2R), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(s2I), UbF(e1R), UbF(e3R), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    // Write y2, y6: y2 = (e2R + e3I, e2I - e3R), y6 = (e2R - e3I, e2I + e3R)
    vadd(UbF(dstReByte, 2U * bD), UbF(s1I), UbF(s2I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstReByte, 6U * bD), UbF(s1I), UbF(s2I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstImByte, 2U * bD), UbF(s0I), UbF(s3I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vadd(UbF(dstImByte, 6U * bD), UbF(s0I), UbF(s3I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    PipeBarrier<PIPE_V>();

    // === ODD HALF (y1, y3, y5, y7): depends ONLY on d0..d3 ===
    // Slots 0..3: d0R, d1R, d2R, d3R; Slots 4..7: d0I, d1I, d2I, d3I
    // Wait: we need o0 = (d0R + d2I, d0I - d2R), o2 = (d0R - d2I, d0I + d2R)
    //           t1 = (d1R + d3I, d1I - d3R), t3 = (d1R - d3I, d1I + d3R)
    // Notice (d0, d2) and (d1, d3) are completely independent!
    // First compute d1, d3 -> t1, t3 -> w1, w3 into slots 4..7 (w1R, w1I, w3R, w3I)!
    // Then compute d0, d2 -> o0, o2 into slots 0..3 (o0R, o0I, o2R, o2I)!
    // Then write y1 = o0 + w1, y5 = o0 - w1, y3 = o2 + w3, y7 = o2 - w3!
    // ONLY 8 SLOTS TOTAL! ZERO CLOBBER!
    const uint32_t t0 = tmpByte + 0U * 2048U;
    const uint32_t t1 = tmpByte + 1U * 2048U;
    const uint32_t t2 = tmpByte + 2U * 2048U;
    const uint32_t t3 = tmpByte + 3U * 2048U;
    const uint32_t w1R = tmpByte + 4U * 2048U;
    const uint32_t w1I = tmpByte + 5U * 2048U;
    const uint32_t w3R = tmpByte + 6U * 2048U;
    const uint32_t w3I = tmpByte + 7U * 2048U;

    // d1R, d3R, d1I, d3I -> t0..t3
    vsub(UbF(t0), UbF(srcReByte, 1U * bS), UbF(srcReByte, 5U * bS), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(t1), UbF(srcReByte, 3U * bS), UbF(srcReByte, 7U * bS), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(t2), UbF(srcImByte, 1U * bS), UbF(srcImByte, 5U * bS), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(t3), UbF(srcImByte, 3U * bS), UbF(srcImByte, 7U * bS), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    // t1R=d1R+d3I -> w1R, t1I=d1I-d3R -> w1I, t3R=d1R-d3I -> w3R, t3I=d1I+d3R -> w3I
    vadd(UbF(w1R), UbF(t0), UbF(t3), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(w1I), UbF(t2), UbF(t1), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(w3R), UbF(t0), UbF(t3), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(w3I), UbF(t2), UbF(t1), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    // Rotate t1 by W_8^1 = (1-i)/sqrt(2), t3 by W_8^3 = (-1-i)/sqrt(2)
    // t0 = t1R + t1I, t1 = t1I - t1R, t2 = t3I - t3R, t3 = t3R + t3I
    vadd(UbF(t0), UbF(w1R), UbF(w1I), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(t1), UbF(w1I), UbF(w1R), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(t2), UbF(w3I), UbF(w3R), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(t3), UbF(w3R), UbF(w3I), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    float invSq2 = kInvSq2;
    vmuls(UbF(w1R), UbF(t0),  invSq2, rep, 1, 1, 8, 8);
    vmuls(UbF(w1I), UbF(t1),  invSq2, rep, 1, 1, 8, 8);
    vmuls(UbF(w3R), UbF(t2),  invSq2, rep, 1, 1, 8, 8);
    vmuls(UbF(w3I), UbF(t3), -invSq2, rep, 1, 1, 8, 8);
    PipeBarrier<PIPE_V>();

    // Now compute d0R, d2R, d0I, d2I -> t0..t3 (wait: need 4 outputs o0R,o0I,o2R,o2I, so fold into dst directly? No!)
    // Actually we can compute d0R, d2I -> o0R, o2R first, write y1R, y5R, y3R, y7R (uses w1R, w3R -> frees w1R, w3R!),
    // then compute d0I, d2R -> o0I, o2I, write y1I, y5I, y3I, y7I!
    vsub(UbF(t0), UbF(srcReByte, 0U * bS), UbF(srcReByte, 4U * bS), rep, 1, 1, 1, 8, 8, 8); // d0R
    vsub(UbF(t1), UbF(srcImByte, 2U * bS), UbF(srcImByte, 6U * bS), rep, 1, 1, 1, 8, 8, 8); // d2I
    PipeBarrier<PIPE_V>();
    vadd(UbF(t2), UbF(t0), UbF(t1), rep, 1, 1, 1, 8, 8, 8); // o0R = d0R + d2I
    vsub(UbF(t3), UbF(t0), UbF(t1), rep, 1, 1, 1, 8, 8, 8); // o2R = d0R - d2I
    PipeBarrier<PIPE_V>();
    vadd(UbF(dstReByte, 1U * bD), UbF(t2), UbF(w1R), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstReByte, 5U * bD), UbF(t2), UbF(w1R), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vadd(UbF(dstReByte, 3U * bD), UbF(t3), UbF(w3R), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstReByte, 7U * bD), UbF(t3), UbF(w3R), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);

    vsub(UbF(t0), UbF(srcImByte, 0U * bS), UbF(srcImByte, 4U * bS), rep, 1, 1, 1, 8, 8, 8); // d0I
    vsub(UbF(t1), UbF(srcReByte, 2U * bS), UbF(srcReByte, 6U * bS), rep, 1, 1, 1, 8, 8, 8); // d2R
    PipeBarrier<PIPE_V>();
    vsub(UbF(t2), UbF(t0), UbF(t1), rep, 1, 1, 1, 8, 8, 8); // o0I = d0I - d2R
    vadd(UbF(t3), UbF(t0), UbF(t1), rep, 1, 1, 1, 8, 8, 8); // o2I = d0I + d2R
    PipeBarrier<PIPE_V>();
    vadd(UbF(dstImByte, 1U * bD), UbF(t2), UbF(w1I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstImByte, 5U * bD), UbF(t2), UbF(w1I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vadd(UbF(dstImByte, 3U * bD), UbF(t3), UbF(w3I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    vsub(UbF(dstImByte, 7U * bD), UbF(t3), UbF(w3I), rep, DstBlkStride, 1, 1, DstRepStride, 8, 8);
    PipeBarrier<PIPE_V>();
}

// Forward Radix-4 butterfly on 4 branches (rep * 64 floats, rep <= 8).
__aicore__ inline void Radix4Contig(
    uint32_t dstReByte, uint32_t dstImByte, uint32_t dstBranchElems,
    uint32_t srcReByte, uint32_t srcImByte, uint32_t srcBranchElems,
    uint32_t tmpByte, uint8_t rep) {
    const uint32_t e0R = tmpByte + 0U * 2048U;
    const uint32_t e1R = tmpByte + 1U * 2048U;
    const uint32_t o0R = tmpByte + 2U * 2048U;
    const uint32_t o1R = tmpByte + 3U * 2048U;
    const uint32_t e0I = tmpByte + 4U * 2048U;
    const uint32_t e1I = tmpByte + 5U * 2048U;
    const uint32_t o0I = tmpByte + 6U * 2048U;
    const uint32_t o1I = tmpByte + 7U * 2048U;
    const uint32_t bS = srcBranchElems;
    const uint32_t bD = dstBranchElems;

    vadd(UbF(e0R), UbF(srcReByte, 0U * bS), UbF(srcReByte, 2U * bS), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(e1R), UbF(srcReByte, 0U * bS), UbF(srcReByte, 2U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(o0R), UbF(srcReByte, 1U * bS), UbF(srcReByte, 3U * bS), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(o1R), UbF(srcReByte, 1U * bS), UbF(srcReByte, 3U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(e0I), UbF(srcImByte, 0U * bS), UbF(srcImByte, 2U * bS), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(e1I), UbF(srcImByte, 0U * bS), UbF(srcImByte, 2U * bS), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(o0I), UbF(srcImByte, 1U * bS), UbF(srcImByte, 3U * bS), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(o1I), UbF(srcImByte, 1U * bS), UbF(srcImByte, 3U * bS), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    vadd(UbF(dstReByte, 0U * bD), UbF(e0R), UbF(o0R), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(dstReByte, 2U * bD), UbF(e0R), UbF(o0R), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(dstImByte, 0U * bD), UbF(e0I), UbF(o0I), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(dstImByte, 2U * bD), UbF(e0I), UbF(o0I), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(dstReByte, 1U * bD), UbF(e1R), UbF(o1I), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(dstReByte, 3U * bD), UbF(e1R), UbF(o1I), rep, 1, 1, 1, 8, 8, 8);
    vsub(UbF(dstImByte, 1U * bD), UbF(e1I), UbF(o1R), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(dstImByte, 3U * bD), UbF(e1I), UbF(o1R), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
}

// Multiply branch `b` in-place by complex twiddle (src1RepStride = 0 for broadcast, 8 for contiguous)
template <uint8_t TwRepStride>
__aicore__ inline void MulTwiddleInPlace(
    uint32_t reByte, uint32_t imByte,
    uint32_t twReByte, uint32_t twImByte,
    uint32_t tmpByte, uint8_t rep) {
    const uint32_t t0 = tmpByte + 0U * 2048U;
    const uint32_t t1 = tmpByte + 1U * 2048U;
    const uint32_t t2 = tmpByte + 2U * 2048U;
    const uint32_t t3 = tmpByte + 3U * 2048U;
    vmul(UbF(t0), UbF(reByte), UbF(twReByte), rep, 1, 1, 1, 8, 8, TwRepStride);
    vmul(UbF(t1), UbF(imByte), UbF(twImByte), rep, 1, 1, 1, 8, 8, TwRepStride);
    vmul(UbF(t2), UbF(reByte), UbF(twImByte), rep, 1, 1, 1, 8, 8, TwRepStride);
    vmul(UbF(t3), UbF(imByte), UbF(twReByte), rep, 1, 1, 1, 8, 8, TwRepStride);
    PipeBarrier<PIPE_V>();
    vsub(UbF(reByte), UbF(t0), UbF(t1), rep, 1, 1, 1, 8, 8, 8);
    vadd(UbF(imByte), UbF(t2), UbF(t3), rep, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
}

// ==================== UB Layout & Fast 1D FFT Core (L in {64..8192}) ====================

struct RowFftUb {
    // Layout for L <= 4096 (with 2-slot 32 KiB double-buffered IO):
    static constexpr uint32_t kIo0      = 0U;          // 32 KiB (4096 complex AoS)
    static constexpr uint32_t kIo1      = 32768U;      // 32 KiB (4096 complex AoS)
    static constexpr uint32_t kARe      = 65536U;      // 16 KiB (4096 floats)
    static constexpr uint32_t kAIm      = 81920U;      // 16 KiB (4096 floats) -> ImDelta = 16384!
    static constexpr uint32_t kBRe      = 98304U;      // 16 KiB
    static constexpr uint32_t kBIm      = 114688U;     // 16 KiB -> ImDelta = 16384!
    static constexpr uint32_t kTmp      = 131072U;     // 16 KiB (8 x 512 floats)
    static constexpr uint32_t kInterIdx = 147456U;     // 4 KiB (1024 uint32)
    static constexpr uint32_t kTwBase   = 151552U;     // up to 39 KiB (tw64 + tw512 + stage3 + stage4)
    static_assert(kTwBase + 39936U <= 196608U, "RowFftUb overflow");

    // Layout for L == 8192 (single-row 64 KiB AoS in kBRe+kBIm, SoA in kARe/kAIm <-> kBRe/kBIm):
    static constexpr uint32_t k8ARe     = 0U;          // 32 KiB (8192 floats)
    static constexpr uint32_t k8AIm     = 32768U;      // 32 KiB -> ImDelta = 32768!
    static constexpr uint32_t k8BRe     = 65536U;      // 32 KiB
    static constexpr uint32_t k8BIm     = 98304U;      // 32 KiB -> ImDelta = 32768!
    // kTmp = 131072, kInterIdx = 147456, kTwBase = 151552 (identical!)

    // Offsets inside kTwBase:
    // tw64: 3584 B (448 Re + 448 Im)
    // tw512: 3584 B (448 Re + 448 Im) -> total 7168 B
    // stage3: starts at kTwBase + 7168U (max 28672 B for L=4096/8192)
    // stage4 (L=8192 only): starts at kTwBase + 35840U (4096 B) -> ends at 191488 <= 196608!
    static constexpr uint32_t kTw64Re   = kTwBase + 0U;
    static constexpr uint32_t kTw64Im   = kTwBase + 448U * 4U;
    static constexpr uint32_t kTw512Re  = kTwBase + 896U * 4U;
    static constexpr uint32_t kTw512Im  = kTwBase + 1344U * 4U;
    static constexpr uint32_t kTwS3Re   = kTwBase + 1792U * 4U;
    static constexpr uint32_t kTwS4Re   = kTwBase + 8960U * 4U;
    static constexpr uint32_t kTwS4Im   = kTwBase + 9472U * 4U;
    static_assert(kTwS4Im + 512U * 4U <= 196608U, "Twiddle UB overflow");
};

template <uint32_t L>
__aicore__ inline void LoadRowTwiddles() {
    if constexpr (L == 8192U) {
        copy_gm_to_ubuf(UbU32(RowFftUb::kInterIdx), kInter512_32K.v, 0, 1, 128, 0, 0);
    } else {
        copy_gm_to_ubuf(UbU32(RowFftUb::kInterIdx), kInter512_16K.v, 0, 1, 128, 0, 0);
    }
    // Load tw64 (112 blocks of 32B = 3584B)
    copy_gm_to_ubuf(UbF(RowFftUb::kTw64Re), kTwBank.tw64Re, 0, 1, 112, 0, 0);
    if constexpr (L >= 512U) {
        copy_gm_to_ubuf(UbF(RowFftUb::kTw512Re), kTwBank.tw512Re, 0, 1, 112, 0, 0);
    } else if constexpr (L == 256U) {
        copy_gm_to_ubuf(UbF(RowFftUb::kTw512Re), kTwBank.tw256Re, 0, 1, 48, 0, 0);
    } else if constexpr (L == 128U) {
        copy_gm_to_ubuf(UbF(RowFftUb::kTw512Re), kTwBank.tw128Re, 0, 1, 16, 0, 0);
    }
    if constexpr (L == 1024U) {
        copy_gm_to_ubuf(UbF(RowFftUb::kTwS3Re), kTwBank.tw1024Re, 0, 1, 128, 0, 0);
    } else if constexpr (L == 2048U) {
        copy_gm_to_ubuf(UbF(RowFftUb::kTwS3Re), kTwBank.tw2048Re, 0, 1, 384, 0, 0);
    } else if constexpr (L == 4096U || L == 8192U) {
        copy_gm_to_ubuf(UbF(RowFftUb::kTwS3Re), kTwBank.tw4096Re, 0, 1, 896, 0, 0);
    }
    if constexpr (L == 8192U) {
        copy_gm_to_ubuf(UbF(RowFftUb::kTwS4Re), kTwBank.tw8192Re, 0, 1, 128, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
}

// Execute forward 1D FFT of length L (L in {64, 128, 256, 512, 1024, 2048, 4096, 8192})
// Input in (aRe, aIm), ping-pong with (bRe, bIm). Returns true if output is in A, false if in B.
template <uint32_t L>
__aicore__ inline bool Fft1D_Forward(uint32_t aRe, uint32_t aIm, uint32_t bRe, uint32_t bIm) {
    constexpr uint32_t tmp = RowFftUb::kTmp;
    if constexpr (L == 64U) {
        // 64 = 8 x 8: Stage 0 (q=8, W=1) -> Transpose8x8 -> Stage 1 (q=1, W=8)
        // Use mask = 8 for Stage 0 (8 floats per branch) and Stage 1 (8 floats per branch)!
        set_vector_mask(0, 0x00000000000000FFULL);
        Radix8Chunk<1, 8>(bRe, bIm, 8U, aRe, aIm, 8U, tmp, 1);
        set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
        Transpose8xQ(aRe, bRe, 8U);
        Transpose8xQ(aIm, bIm, 8U);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, 0x00000000000000FFULL);
#pragma unroll
        for (uint32_t b = 1U; b < 8U; ++b) {
            MulTwiddleInPlace<0>(aRe + b * 32U, aIm + b * 32U,
                                 RowFftUb::kTw64Re + (b - 1U) * 256U,
                                 RowFftUb::kTw64Im + (b - 1U) * 256U, tmp, 1);
        }
        Radix8Chunk<1, 8>(bRe, bIm, 8U, aRe, aIm, 8U, tmp, 1);
        set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
        return false; // result in B
    } else if constexpr (L == 128U || L == 256U) {
        // 128 = 8 x 8 x 2; 256 = 8 x 8 x 4
        constexpr uint32_t q0 = L / 8U; // 16 or 32
        constexpr uint64_t mask0 = (q0 == 16U) ? 0x000000000000FFFFULL : 0x00000000FFFFFFFFULL;
        set_vector_mask(0, mask0);
        Radix8Chunk<1, 8>(bRe, bIm, q0, aRe, aIm, q0, tmp, 1);
        set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
        Transpose8xQ(aRe, bRe, q0);
        Transpose8xQ(aIm, bIm, q0);
        PipeBarrier<PIPE_V>();
        // Stage 1 (rad=8, q1 = L/64 in {2, 4}, W=8): branchLen = q1*8 in {16, 32}
        set_vector_mask(0, mask0);
#pragma unroll
        for (uint32_t b = 1U; b < 8U; ++b) {
            MulTwiddleInPlace<0>(aRe + b * q0 * 4U, aIm + b * q0 * 4U,
                                 RowFftUb::kTw64Re + (b - 1U) * 256U,
                                 RowFftUb::kTw64Im + (b - 1U) * 256U, tmp, 1);
        }
        Radix8Chunk<8, 64>(bRe, bIm, 8U, aRe, aIm, q0, tmp, 1);
        set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
        // Stage 2: W=64, rad = L/64 in {2, 4}
        if constexpr (L == 128U) {
            MulTwiddleInPlace<8>(bRe + 64U * 4U, bIm + 64U * 4U,
                                 RowFftUb::kTw512Re, RowFftUb::kTw512Re + 64U * 4U, tmp, 1);
            vadd(UbF(aRe, 0U),  UbF(bRe, 0U), UbF(bRe, 64U), 1, 1, 1, 1, 8, 8, 8);
            vsub(UbF(aRe, 64U), UbF(bRe, 0U), UbF(bRe, 64U), 1, 1, 1, 1, 8, 8, 8);
            vadd(UbF(aIm, 0U),  UbF(bIm, 0U), UbF(bIm, 64U), 1, 1, 1, 1, 8, 8, 8);
            vsub(UbF(aIm, 64U), UbF(bIm, 0U), UbF(bIm, 64U), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            return true;
        } else {
#pragma unroll
            for (uint32_t b = 1U; b < 4U; ++b) {
                MulTwiddleInPlace<8>(bRe + b * 64U * 4U, bIm + b * 64U * 4U,
                                     RowFftUb::kTw512Re + (b - 1U) * 256U,
                                     RowFftUb::kTw512Re + 192U * 4U + (b - 1U) * 256U, tmp, 1);
            }
            Radix4Contig(aRe, aIm, 64U, bRe, bIm, 64U, tmp, 1);
            return true;
        }
    } else if constexpr (L == 512U || L == 1024U || L == 2048U || L == 4096U) {
        constexpr uint32_t q0 = L / 8U;         // 64, 128, 256, 512
        constexpr uint8_t rep = static_cast<uint8_t>(q0 / 64U); // 1, 2, 4, 8
        constexpr uint32_t q2 = L / 512U;       // 1, 2, 4, 8

        // Stage 0: rad=8, q=L/8, W=1 -> B, then Transpose8xQ -> A
        Radix8Chunk<1, 8>(bRe, bIm, q0, aRe, aIm, q0, tmp, rep);
        Transpose8xQ(aRe, bRe, q0);
        Transpose8xQ(aIm, bIm, q0);
        PipeBarrier<PIPE_V>();

        // Stage 1: rad=8, q=L/64, W=8 -> B (fused dstBlkStride=8, dstRepStride=64!)
#pragma unroll
        for (uint32_t b = 1U; b < 8U; ++b) {
            MulTwiddleInPlace<0>(aRe + b * q0 * 4U, aIm + b * q0 * 4U,
                                 RowFftUb::kTw64Re + (b - 1U) * 256U,
                                 RowFftUb::kTw64Im + (b - 1U) * 256U, tmp, rep);
        }
        Radix8Chunk<8, 64>(bRe, bIm, 8U, aRe, aIm, q0, tmp, rep);

        // Stage 2: rad=8, q=L/512, W=64 -> A (fused dstBlkStride=1, dstRepStride=64!)
#pragma unroll
        for (uint32_t b = 1U; b < 8U; ++b) {
            MulTwiddleInPlace<0>(bRe + b * q0 * 4U, bIm + b * q0 * 4U,
                                 RowFftUb::kTw512Re + (b - 1U) * 256U,
                                 RowFftUb::kTw512Im + (b - 1U) * 256U, tmp, rep);
        }
        constexpr uint8_t s2RepStride = (q2 == 1U) ? 8U : 64U;
        Radix8Chunk<1, s2RepStride>(aRe, aIm, 64U, bRe, bIm, q0, tmp, rep);

        if constexpr (L == 512U) {
            return true; // Result in A!
        } else if constexpr (L == 1024U) {
            // Stage 3: rad=2, q=1, W=512 (8 repeats)
            MulTwiddleInPlace<8>(aRe + 512U * 4U, aIm + 512U * 4U,
                                 RowFftUb::kTwS3Re, RowFftUb::kTwS3Re + 512U * 4U, tmp, 8);
            vadd(UbF(bRe, 0U),    UbF(aRe, 0U), UbF(aRe, 512U), 8, 1, 1, 1, 8, 8, 8);
            vsub(UbF(bRe, 512U),  UbF(aRe, 0U), UbF(aRe, 512U), 8, 1, 1, 1, 8, 8, 8);
            vadd(UbF(bIm, 0U),    UbF(aIm, 0U), UbF(aIm, 512U), 8, 1, 1, 1, 8, 8, 8);
            vsub(UbF(bIm, 512U),  UbF(aIm, 0U), UbF(aIm, 512U), 8, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            return false; // Result in B!
        } else if constexpr (L == 2048U) {
            // Stage 3: rad=4, q=1, W=512 (8 repeats)
#pragma unroll
            for (uint32_t b = 1U; b < 4U; ++b) {
                MulTwiddleInPlace<8>(aRe + b * 512U * 4U, aIm + b * 512U * 4U,
                                     RowFftUb::kTwS3Re + (b - 1U) * 2048U,
                                     RowFftUb::kTwS3Re + 1536U * 4U + (b - 1U) * 2048U, tmp, 8);
            }
            Radix4Contig(bRe, bIm, 512U, aRe, aIm, 512U, tmp, 8);
            return false; // Result in B!
        } else {
            // L == 4096U: Stage 3: rad=8, q=1, W=512 (8 repeats)
#pragma unroll
            for (uint32_t b = 1U; b < 8U; ++b) {
                MulTwiddleInPlace<8>(aRe + b * 512U * 4U, aIm + b * 512U * 4U,
                                     RowFftUb::kTwS3Re + (b - 1U) * 2048U,
                                     RowFftUb::kTwS3Re + 3584U * 4U + (b - 1U) * 2048U, tmp, 8);
            }
            Radix8Chunk<1, 8>(bRe, bIm, 512U, aRe, aIm, 512U, tmp, 8);
            return false; // Result in B!
        }
    } else {
        // L == 8192U: 8 x 8 x 8 x 8 x 2 (each half-chunk = 512 floats = 8 repeats)
        // Stage 0: rad=8, q=1024, W=1 -> B, then Transpose8x1024 -> A
#pragma unroll
        for (uint32_t h = 0; h < 2U; ++h) {
            Radix8Chunk<1, 8>(bRe + h * 2048U, bIm + h * 2048U, 1024U,
                              aRe + h * 2048U, aIm + h * 2048U, 1024U, tmp, 8);
        }
        Transpose8xQ(aRe, bRe, 1024U);
        Transpose8xQ(aIm, bIm, 1024U);
        PipeBarrier<PIPE_V>();

        // Stage 1: rad=8, q=128, W=8 -> B
#pragma unroll
        for (uint32_t h = 0; h < 2U; ++h) {
#pragma unroll
            for (uint32_t b = 1U; b < 8U; ++b) {
                MulTwiddleInPlace<0>(aRe + (b * 1024U + h * 512U) * 4U,
                                     aIm + (b * 1024U + h * 512U) * 4U,
                                     RowFftUb::kTw64Re + (b - 1U) * 256U,
                                     RowFftUb::kTw64Im + (b - 1U) * 256U, tmp, 8);
            }
            Radix8Chunk<8, 64>(bRe + h * 4096U * 4U, bIm + h * 4096U * 4U, 8U,
                               aRe + h * 512U * 4U,  aIm + h * 512U * 4U, 1024U, tmp, 8);
        }

        // Stage 2: rad=8, q=16, W=64 -> A
#pragma unroll
        for (uint32_t h = 0; h < 2U; ++h) {
#pragma unroll
            for (uint32_t b = 1U; b < 8U; ++b) {
                MulTwiddleInPlace<0>(bRe + (b * 1024U + h * 512U) * 4U,
                                     bIm + (b * 1024U + h * 512U) * 4U,
                                     RowFftUb::kTw512Re + (b - 1U) * 256U,
                                     RowFftUb::kTw512Im + (b - 1U) * 256U, tmp, 8);
            }
            Radix8Chunk<1, 64>(aRe + h * 4096U * 4U, aIm + h * 4096U * 4U, 64U,
                               bRe + h * 512U * 4U,  bIm + h * 512U * 4U, 1024U, tmp, 8);
        }

        // Stage 3: rad=8, q=2, W=512 -> B ([2, 4096])
#pragma unroll
        for (uint32_t j = 0; j < 2U; ++j) {
#pragma unroll
            for (uint32_t b = 1U; b < 8U; ++b) {
                MulTwiddleInPlace<8>(aRe + (b * 1024U + j * 512U) * 4U,
                                     aIm + (b * 1024U + j * 512U) * 4U,
                                     RowFftUb::kTwS3Re + (b - 1U) * 2048U,
                                     RowFftUb::kTwS3Re + 3584U * 4U + (b - 1U) * 2048U, tmp, 8);
            }
            Radix8Chunk<1, 8>(bRe + j * 4096U * 4U, bIm + j * 4096U * 4U, 512U,
                              aRe + j * 512U * 4U,  aIm + j * 512U * 4U, 1024U, tmp, 8);
        }

        // Stage 4: rad=2, q=1, W=4096 -> A (factored W_8192^(512*g + r) = W_16^g * W_8192^r)
        const uint32_t twGR = tmp + 4U * 2048U;
        const uint32_t twGI = tmp + 5U * 2048U;
        const uint32_t t0   = tmp + 0U * 2048U;
        const uint32_t t1   = tmp + 1U * 2048U;
        const uint32_t t2   = tmp + 2U * 2048U;
        const uint32_t t3   = tmp + 3U * 2048U;
#pragma unroll
        for (uint32_t g = 0; g < 8U; ++g) {
            const uint32_t off = g * 512U * 4U;
            const uint32_t b1R = bRe + 4096U * 4U + off;
            const uint32_t b1I = bIm + 4096U * 4U + off;
            if (g == 0U) {
                MulTwiddleInPlace<8>(b1R, b1I, RowFftUb::kTwS4Re, RowFftUb::kTwS4Im, tmp, 8);
            } else {
                float wr = kW16.re[g];
                float wi = kW16.im[g];
                vmuls(UbF(t0), UbF(RowFftUb::kTwS4Re), wr, 8, 1, 1, 8, 8);
                vmuls(UbF(t1), UbF(RowFftUb::kTwS4Im), wi, 8, 1, 1, 8, 8);
                vmuls(UbF(t2), UbF(RowFftUb::kTwS4Re), wi, 8, 1, 1, 8, 8);
                vmuls(UbF(t3), UbF(RowFftUb::kTwS4Im), wr, 8, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vsub(UbF(twGR), UbF(t0), UbF(t1), 8, 1, 1, 1, 8, 8, 8);
                vadd(UbF(twGI), UbF(t2), UbF(t3), 8, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                MulTwiddleInPlace<8>(b1R, b1I, twGR, twGI, tmp, 8);
            }
            vadd(UbF(aRe + off),             UbF(bRe + off), UbF(b1R), 8, 1, 1, 1, 8, 8, 8);
            vsub(UbF(aRe + 4096U * 4U + off), UbF(bRe + off), UbF(b1R), 8, 1, 1, 1, 8, 8, 8);
            vadd(UbF(aIm + off),             UbF(bIm + off), UbF(b1I), 8, 1, 1, 1, 8, 8, 8);
            vsub(UbF(aIm + 4096U * 4U + off), UbF(bIm + off), UbF(b1I), 8, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        return true; // Result in A!
    }
}

// Deinterleave `L` complex AoS (at srcByte) -> SoA (dstReByte, dstImByte)
// If conjIn == true, negate Im right after deinterleave.
template <uint32_t L>
__aicore__ inline void DeinterleaveRows(uint32_t dstReByte, uint32_t dstImByte,
                                        uint32_t srcByte, bool conjIn) {
    auto ign = UbU32(RowFftUb::kTmp);
    if constexpr (L <= 4096U) {
        constexpr uint8_t rep = static_cast<uint8_t>((2U * L) / 64U); // 2, 4, 8, 16, 32, 64, 128
        vreducev2(UbU32(dstReByte), UbU32(srcByte), ign, rep, 1, 1, 8, 0);
        vreducev2(UbU32(dstImByte), UbU32(srcByte), ign, rep, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();
        if (conjIn) {
            constexpr uint8_t sRep = static_cast<uint8_t>(L / 64U);
            vmuls(UbF(dstImByte), UbF(dstImByte), -1.0f, sRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
    } else {
        // L == 8192: split into two 4096-complex halves (rep = 128 each)
        vreducev2(UbU32(dstReByte),             UbU32(srcByte),              ign, 128, 1, 1, 8, 0);
        vreducev2(UbU32(dstImByte),             UbU32(srcByte),              ign, 128, 1, 2, 8, 0);
        vreducev2(UbU32(dstReByte + 16384U),    UbU32(srcByte + 32768U),     ign, 128, 1, 1, 8, 0);
        vreducev2(UbU32(dstImByte + 16384U),    UbU32(srcByte + 32768U),     ign, 128, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();
        if (conjIn) {
            vmuls(UbF(dstImByte), UbF(dstImByte), -1.0f, 128, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
    }
}

// Interleave `L` complex SoA (srcReByte, srcImByte = srcReByte + ImDelta) -> AoS (dstByte)
// If scaleConjOut == true, Re *= invScale and Im *= -invScale before interleave.
template <uint32_t L>
__aicore__ inline void InterleaveRows(uint32_t dstByte, uint32_t srcReByte, uint32_t srcImByte,
                                      bool scaleConjOut, float invScale) {
    if (scaleConjOut) {
        constexpr uint8_t sRep = static_cast<uint8_t>(L / 64U); // 1..128
        vmuls(UbF(srcReByte), UbF(srcReByte),  invScale, sRep, 1, 1, 8, 8);
        vmuls(UbF(srcImByte), UbF(srcImByte), -invScale, sRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (L < 512U) {
        constexpr uint8_t rep = static_cast<uint8_t>((2U * L) / 64U); // 2, 4, 8
        vgather(UbU32(dstByte), UbU32(RowFftUb::kInterIdx), UbAddr(srcReByte), 8, rep);
    } else {
        constexpr uint32_t chunks = L / 512U;
#pragma unroll
        for (uint32_t c = 0; c < chunks; ++c) {
            vgather(UbU32(dstByte + c * 4096U), UbU32(RowFftUb::kInterIdx),
                    UbAddr(srcReByte + c * 2048U), 8, 16);
        }
    }
    PipeBarrier<PIPE_V>();
}

// ==================== High-Throughput Contiguous Row FFT Pass ====================
// Transforms `totalRows` contiguous rows of length `L` from `srcGm` -> `dstGm`.
// Uses 2-slot MTE2/V/MTE3 double-buffering for L <= 4096 (4096 complex = 32 KiB per DMA burst!).
template <uint32_t L>
__aicore__ inline void RunContiguousRows(
    __gm__ float *srcGm, __gm__ float *dstGm,
    uint32_t totalRows, uint32_t coreIdx, uint32_t numCores,
    bool conjIn, bool scaleConjOut, float invScale) {
    LoadRowTwiddles<L>();

    if constexpr (L == 8192U) {
        // 1 row = 8192 complex = 64 KiB = 2048 blocks of 32B
        for (uint32_t r = coreIdx; r < totalRows; r += numCores) {
            const uint64_t off = static_cast<uint64_t>(r) * (2ULL * 8192ULL);
            copy_gm_to_ubuf(UbF(RowFftUb::k8BRe), srcGm + off, 0, 1, 2048, 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            DeinterleaveRows<8192U>(RowFftUb::k8ARe, RowFftUb::k8AIm, RowFftUb::k8BRe, conjIn);
            const bool inA = Fft1D_Forward<8192U>(RowFftUb::k8ARe, RowFftUb::k8AIm,
                                                  RowFftUb::k8BRe, RowFftUb::k8BIm);
            const uint32_t outRe = inA ? RowFftUb::k8ARe : RowFftUb::k8BRe;
            const uint32_t outIm = inA ? RowFftUb::k8AIm : RowFftUb::k8BIm;
            const uint32_t ioDst = inA ? RowFftUb::k8BRe : RowFftUb::k8ARe;
            InterleaveRows<8192U>(ioDst, outRe, outIm, scaleConjOut, invScale);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm(dstGm + off, UbF(ioDst), 0, 1, 2048, 0, 0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        return;
    }

    // L <= 4096: pack BatchRows = min(4096 / L, totalRows) rows per 32 KiB ping-pong IO slot!
    constexpr uint32_t kMaxBatch = 4096U / L;
    uint32_t batchRows = kMaxBatch;
    while (batchRows > 1U && (totalRows / batchRows) < numCores) {
        batchRows >>= 1U;
    }
    if (totalRows % batchRows != 0U) {
        batchRows = 1U;
    }
    const uint32_t totalChunks = totalRows / batchRows;
    const uint16_t burstBlocks = static_cast<uint16_t>((batchRows * L * 2U) / 8U); // <= 1024 blocks

    // 2-slot ping-pong MTE2 / Vector / MTE3 pipeline
    uint32_t myCount = 0U;
    if (coreIdx < totalChunks) {
        myCount = (totalChunks - 1U - coreIdx) / numCores + 1U;
    }
    if (myCount == 0U) return;

    const uint32_t ioSlot[2] = {RowFftUb::kIo0, RowFftUb::kIo1};
    // Prime slot 0
    {
        const uint64_t off0 = static_cast<uint64_t>(coreIdx) * batchRows * (2ULL * L);
        copy_gm_to_ubuf(UbF(ioSlot[0]), srcGm + off0, 0, 1, burstBlocks, 0, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    for (uint32_t idx = 0; idx < myCount; ++idx) {
        const uint32_t s = idx & 1U;
        const uint32_t ns = s ^ 1U;
        const uint32_t evCur = s ? EVENT_ID1 : EVENT_ID0;
        const uint32_t evNxt = ns ? EVENT_ID1 : EVENT_ID0;

        // Prefetch next chunk into slot ns while we compute slot s!
        if (idx + 1U < myCount) {
            if (idx >= 1U) {
                WaitFlag<HardEvent::MTE3_MTE2>(evNxt);
            }
            const uint32_t nxtChunk = coreIdx + (idx + 1U) * numCores;
            const uint64_t nxtOff = static_cast<uint64_t>(nxtChunk) * batchRows * (2ULL * L);
            copy_gm_to_ubuf(UbF(ioSlot[ns]), srcGm + nxtOff, 0, 1, burstBlocks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(evNxt);
        }

        WaitFlag<HardEvent::MTE2_V>(evCur);
        for (uint32_t rr = 0; rr < batchRows; ++rr) {
            const uint32_t rowIo = ioSlot[s] + rr * L * 8U;
            DeinterleaveRows<L>(RowFftUb::kARe, RowFftUb::kAIm, rowIo, conjIn);
            const bool inA = Fft1D_Forward<L>(RowFftUb::kARe, RowFftUb::kAIm,
                                              RowFftUb::kBRe, RowFftUb::kBIm);
            const uint32_t outRe = inA ? RowFftUb::kARe : RowFftUb::kBRe;
            const uint32_t outIm = inA ? RowFftUb::kAIm : RowFftUb::kBIm;
            InterleaveRows<L>(rowIo, outRe, outIm, scaleConjOut, invScale);
        }
        SetFlag<HardEvent::V_MTE3>(evCur);
        WaitFlag<HardEvent::V_MTE3>(evCur);

        const uint32_t curChunk = coreIdx + idx * numCores;
        const uint64_t curOff = static_cast<uint64_t>(curChunk) * batchRows * (2ULL * L);
        copy_ubuf_to_gm(dstGm + curOff, UbF(ioSlot[s]), 0, 1, burstBlocks, 0, 0);
        if (idx + 2U < myCount) {
            SetFlag<HardEvent::MTE3_MTE2>(evCur);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline uint64_t TallKBlockSrcRowOffset(
    uint32_t t, uint32_t rowsPerBatch, uint32_t K, uint32_t M) {
    const uint32_t b = t / rowsPerBatch;
    const uint32_t rem = t % rowsPerBatch;
    const uint32_t k = rem / M;
    const uint32_t r = rem % M;
    const uint32_t srcRow = r * K + k;
    return (static_cast<uint64_t>(b) * rowsPerBatch + srcRow) * (2ULL * M);
}

__aicore__ inline uint64_t TallKBlockDstRowOffset(uint32_t t, uint32_t M) {
    return static_cast<uint64_t>(t) * (2ULL * M);
}

// Class C2 Pass 1: Read row `r*K + k` of xGm [B, K*M, M], run Fft1D<M>, write to yGm [B, K, M, M] at [b, k, r, :]
template <uint32_t M>
__aicore__ inline void RunTallKBlockPass1(
    __gm__ float *xGm, __gm__ float *yGm,
    uint32_t B, uint32_t K, uint32_t coreIdx, uint32_t numCores, bool conjIn) {
    LoadRowTwiddles<M>();
    const uint32_t rowsPerBatch = K * M;
    const uint32_t totalRows = B * rowsPerBatch;
    const uint16_t burstBlocks = static_cast<uint16_t>((2U * M) / 8U);
    const uint32_t ioSlot[2] = {RowFftUb::kIo0, RowFftUb::kIo1};

    uint32_t myCount = 0U;
    if (coreIdx < totalRows) {
        myCount = (totalRows - 1U - coreIdx) / numCores + 1U;
    }
    if (myCount == 0U) return;

    copy_gm_to_ubuf(UbF(ioSlot[0]), xGm + TallKBlockSrcRowOffset(coreIdx, rowsPerBatch, K, M),
                    0, 1, burstBlocks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t idx = 0; idx < myCount; ++idx) {
        const uint32_t s = idx & 1U;
        const uint32_t ns = s ^ 1U;
        const uint32_t evCur = s ? EVENT_ID1 : EVENT_ID0;
        const uint32_t evNxt = ns ? EVENT_ID1 : EVENT_ID0;

        if (idx + 1U < myCount) {
            if (idx >= 1U) WaitFlag<HardEvent::MTE3_MTE2>(evNxt);
            copy_gm_to_ubuf(
                UbF(ioSlot[ns]),
                xGm + TallKBlockSrcRowOffset(coreIdx + (idx + 1U) * numCores, rowsPerBatch, K, M),
                0, 1, burstBlocks, 0, 0);
            SetFlag<HardEvent::MTE2_V>(evNxt);
        }
        WaitFlag<HardEvent::MTE2_V>(evCur);
        DeinterleaveRows<M>(RowFftUb::kARe, RowFftUb::kAIm, ioSlot[s], conjIn);
        const bool inA = Fft1D_Forward<M>(RowFftUb::kARe, RowFftUb::kAIm,
                                          RowFftUb::kBRe, RowFftUb::kBIm);
        const uint32_t outRe = inA ? RowFftUb::kARe : RowFftUb::kBRe;
        const uint32_t outIm = inA ? RowFftUb::kAIm : RowFftUb::kBIm;
        InterleaveRows<M>(ioSlot[s], outRe, outIm, false, 1.0f);
        SetFlag<HardEvent::V_MTE3>(evCur);
        WaitFlag<HardEvent::V_MTE3>(evCur);

        copy_ubuf_to_gm(yGm + TallKBlockDstRowOffset(coreIdx + idx * numCores, M),
                        UbF(ioSlot[s]), 0, 1, burstBlocks, 0, 0);
        if (idx + 2U < myCount) SetFlag<HardEvent::MTE3_MTE2>(evCur);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void DecodeSquareTransposeTask(
    uint32_t task, uint32_t tasksPerSq, uint32_t T, uint32_t tileSize, uint32_t sq,
    uint32_t sideBySideK, uint32_t rowStride, uint64_t batchFloats,
    uint64_t &offIJ, uint64_t &offJI, bool &diag) {
    const uint32_t sqIdx = task / tasksPerSq;
    uint32_t rem = task % tasksPerSq;
    const uint32_t b = sqIdx / sideBySideK;
    const uint32_t k = sqIdx % sideBySideK;
    uint32_t ti = 0U;
    uint32_t rowLen = T;
    while (rem >= rowLen) {
        rem -= rowLen;
        ++ti;
        --rowLen;
    }
    const uint32_t tj = ti + rem;
    const uint64_t base = static_cast<uint64_t>(b) * batchFloats + static_cast<uint64_t>(k) * sq * 2ULL;
    offIJ = base + (static_cast<uint64_t>(ti * tileSize) * rowStride + tj * tileSize) * 2ULL;
    offJI = base + (static_cast<uint64_t>(tj * tileSize) * rowStride + ti * tileSize) * 2ULL;
    diag = (ti == tj);
}

// ==================== Double-Buffered 32x32 In-Place Square Transpose ====================
// Transposes `numSquares` independent `sq x sq` complex64 squares in-place in `yGm`.
// Layout modes:
//   - If `sideBySideK == 1`: squares are stacked contiguously (stride = sq), e.g., B*K blocks of sq x sq.
//   - If `sideBySideK > 1`: each batch has K squares side-by-side in [sq, K*sq] (stride = K*sq).
__aicore__ inline void InPlaceSquareTranspose32(
    __gm__ float *yGm, uint32_t B, uint32_t sq, uint32_t sideBySideK,
    uint32_t coreIdx, uint32_t numCores) {
    // UB layout (72 KiB total):
    constexpr uint32_t kIdx  = 0U;        // 8 KiB (2048 uint32)
    constexpr uint32_t kA0_0 = 8192U;     // 8 KiB
    constexpr uint32_t kA1_0 = 16384U;    // 8 KiB
    constexpr uint32_t kB0_0 = 24576U;    // 8 KiB
    constexpr uint32_t kB1_0 = 32768U;    // 8 KiB
    constexpr uint32_t kA0_1 = 40960U;    // 8 KiB
    constexpr uint32_t kA1_1 = 49152U;    // 8 KiB
    constexpr uint32_t kB0_1 = 57344U;    // 8 KiB
    constexpr uint32_t kB1_1 = 65536U;    // 8 KiB

    copy_gm_to_ubuf(UbU32(kIdx), kTrans32x32.v, 0, 1, 256, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);

    const uint32_t T = sq / 32U;
    const uint32_t tasksPerSq = T * (T + 1U) / 2U;
    const uint32_t totalSq = B * sideBySideK;
    const uint32_t totalTasks = totalSq * tasksPerSq;
    const uint32_t rowStride = sq * sideBySideK;
    const uint16_t gmGap = static_cast<uint16_t>((rowStride - 32U) / 4U);
    const uint64_t batchFloats = static_cast<uint64_t>(sq) * rowStride * 2ULL;

    // Block partitioning: spreads cores across distinct (ti, tj) row bands to avoid HBM bank conflicts!
    const uint32_t baseCount = totalTasks / numCores;
    const uint32_t remCount = totalTasks % numCores;
    const uint32_t myCount = baseCount + ((coreIdx < remCount) ? 1U : 0U);
    if (myCount == 0U) return;
    const uint32_t myStart = coreIdx * baseCount + ((coreIdx < remCount) ? coreIdx : remCount);

    const uint32_t a0S[2] = {kA0_0, kA0_1};
    const uint32_t a1S[2] = {kA1_0, kA1_1};
    const uint32_t b0S[2] = {kB0_0, kB0_1};
    const uint32_t b1S[2] = {kB1_0, kB1_1};

    uint64_t curIJ = 0, curJI = 0, nxtIJ = 0, nxtJI = 0;
    bool curDiag = false, nxtDiag = false;
    DecodeSquareTransposeTask(myStart, tasksPerSq, T, 32U, sq, sideBySideK, rowStride, batchFloats,
                              curIJ, curJI, curDiag);
    copy_gm_to_ubuf(UbF(a0S[0]), yGm + curIJ, 0, 32, 8, gmGap, 0);
    if (!curDiag) {
        copy_gm_to_ubuf(UbF(a1S[0]), yGm + curJI, 0, 32, 8, gmGap, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t idx = 0; idx < myCount; ++idx) {
        const uint32_t s = idx & 1U;
        const uint32_t ns = s ^ 1U;
        const uint32_t evCur = s ? EVENT_ID1 : EVENT_ID0;
        const uint32_t evNxt = ns ? EVENT_ID1 : EVENT_ID0;

        if (idx + 1U < myCount) {
            if (idx >= 1U) WaitFlag<HardEvent::MTE3_MTE2>(evNxt);
            DecodeSquareTransposeTask(myStart + idx + 1U, tasksPerSq, T, 32U, sq,
                                      sideBySideK, rowStride, batchFloats, nxtIJ, nxtJI, nxtDiag);
            copy_gm_to_ubuf(UbF(a0S[ns]), yGm + nxtIJ, 0, 32, 8, gmGap, 0);
            if (!nxtDiag) {
                copy_gm_to_ubuf(UbF(a1S[ns]), yGm + nxtJI, 0, 32, 8, gmGap, 0);
            }
            SetFlag<HardEvent::MTE2_V>(evNxt);
        }

        WaitFlag<HardEvent::MTE2_V>(evCur);
        vgather(UbU32(b0S[s]), UbU32(kIdx), UbAddr(a0S[s]), 8, 32);
        if (!curDiag) {
            vgather(UbU32(b1S[s]), UbU32(kIdx), UbAddr(a1S[s]), 8, 32);
        }
        SetFlag<HardEvent::V_MTE3>(evCur);
        WaitFlag<HardEvent::V_MTE3>(evCur);

        if (curDiag) {
            copy_ubuf_to_gm(yGm + curIJ, UbF(b0S[s]), 0, 32, 8, 0, gmGap);
        } else {
            copy_ubuf_to_gm(yGm + curJI, UbF(b0S[s]), 0, 32, 8, 0, gmGap);
            copy_ubuf_to_gm(yGm + curIJ, UbF(b1S[s]), 0, 32, 8, 0, gmGap);
        }
        if (idx + 2U < myCount) SetFlag<HardEvent::MTE3_MTE2>(evCur);

        curIJ = nxtIJ;
        curJI = nxtJI;
        curDiag = nxtDiag;
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ReadRoot8192Ub(
    uint32_t rootReByte, uint32_t rootImByte, uint32_t p8192, float &cr, float &ci) {
    p8192 &= 8191U;
    if (p8192 < 4096U) {
        cr = *UbF(rootReByte, p8192);
        ci = *UbF(rootImByte, p8192);
    } else {
        cr = -(*UbF(rootReByte, p8192 - 4096U));
        ci = -(*UbF(rootImByte, p8192 - 4096U));
    }
}

// ==================== Vectorized Outer-Axis FFT (for Class C2 Cross-K & Class B2 Columns) ====================
// Computes `W` parallel forward 1D FFTs of length `L` (L in {2, 4, 8, 16, 32, 64, 128, 256, 512},
// L * W <= 4096, W multiple of 8, W >= 8) stored as [L, W] planar in (aRe, aIm) <-> (bRe, bIm).
// Uses `rootReByte`/`rootImByte` (4096-entry half-period root table in UB = 32 KiB) for twiddles.
// Returns true if result is in A, false if in B.
__aicore__ inline bool OuterAxisFft_Forward(
    uint32_t aRe, uint32_t aIm, uint32_t bRe, uint32_t bIm,
    uint32_t tmpByte, uint32_t rootReByte, uint32_t rootImByte,
    uint32_t L, uint32_t W) {
    uint32_t curR = aRe, curI = aIm;
    uint32_t nxtR = bRe, nxtI = bIm;
    bool inA = true;

    // Stockham DIT outer-axis Radix-4 / Radix-2 (W >= 8, total <= 4096, so every stage is vectorized!)
    uint32_t s = 1U;
    while (s < L) {
        const uint32_t rad = (L / s >= 4U) ? 4U : 2U;
        const uint32_t q = L / (rad * s);
        const uint32_t spanW = s * W; // contiguous elements per branch per group
        const uint32_t branchStride = q * spanW;
        const uint32_t step8192 = 8192U / (rad * s);

        if (rad == 2U) {
            // Input [2, q, s, W] -> Output [q, 2, s, W]
            for (uint32_t j = 0; j < q; ++j) {
                for (uint32_t k = 0; k < s; ++k) {
                    const uint32_t i0 = (j * s + k) * W;
                    const uint32_t i1 = branchStride + i0;
                    const uint32_t o0 = (j * 2U * s + k) * W;
                    const uint32_t o1 = o0 + spanW;
                    // Process W floats (multiple of 8; use mask=min(W,64))
                    const uint32_t vecLen = (W < 64U) ? W : 64U;
                    const uint8_t rep = static_cast<uint8_t>(W / vecLen);
                    if (vecLen < 64U) {
                        set_vector_mask(0, (1ULL << vecLen) - 1ULL);
                    }
                    if (k == 0U) {
                        vadd(UbF(nxtR, o0), UbF(curR, i0), UbF(curR, i1), rep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtR, o1), UbF(curR, i0), UbF(curR, i1), rep, 1, 1, 1, 8, 8, 8);
                        vadd(UbF(nxtI, o0), UbF(curI, i0), UbF(curI, i1), rep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtI, o1), UbF(curI, i0), UbF(curI, i1), rep, 1, 1, 1, 8, 8, 8);
                    } else {
                        float wr, wi;
                        ReadRoot8192Ub(rootReByte, rootImByte, k * step8192, wr, wi);
                        const uint32_t t0 = tmpByte + 0U * 2048U;
                        const uint32_t t1 = tmpByte + 1U * 2048U;
                        const uint32_t t2 = tmpByte + 2U * 2048U;
                        const uint32_t t3 = tmpByte + 3U * 2048U;
                        vmuls(UbF(t0), UbF(curR, i1), wr, rep, 1, 1, 8, 8);
                        vmuls(UbF(t1), UbF(curI, i1), wi, rep, 1, 1, 8, 8);
                        vmuls(UbF(t2), UbF(curR, i1), wi, rep, 1, 1, 8, 8);
                        vmuls(UbF(t3), UbF(curI, i1), wr, rep, 1, 1, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vsub(UbF(t0), UbF(t0), UbF(t1), rep, 1, 1, 1, 8, 8, 8);
                        vadd(UbF(t2), UbF(t2), UbF(t3), rep, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vadd(UbF(nxtR, o0), UbF(curR, i0), UbF(t0), rep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtR, o1), UbF(curR, i0), UbF(t0), rep, 1, 1, 1, 8, 8, 8);
                        vadd(UbF(nxtI, o0), UbF(curI, i0), UbF(t2), rep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtI, o1), UbF(curI, i0), UbF(t2), rep, 1, 1, 1, 8, 8, 8);
                    }
                    if (vecLen < 64U) {
                        set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        } else {
            // Radix-4: Input [4, q, s, W] -> Output [q, 4, s, W]
            // tmpByte has 8 slots of 512 floats (chunk W by 512 if W > 512)
            const uint32_t wChunk = (W <= 512U) ? W : 512U;
            const uint32_t cVec = (wChunk < 64U) ? wChunk : 64U;
            const uint8_t cRep = static_cast<uint8_t>(wChunk / cVec);
            if (cVec < 64U) {
                set_vector_mask(0, (1ULL << cVec) - 1ULL);
            }
            const uint32_t e0R = tmpByte + 0U * 2048U;
            const uint32_t e1R = tmpByte + 1U * 2048U;
            const uint32_t o0R = tmpByte + 2U * 2048U;
            const uint32_t o1R = tmpByte + 3U * 2048U;
            const uint32_t e0I = tmpByte + 4U * 2048U;
            const uint32_t e1I = tmpByte + 5U * 2048U;
            const uint32_t o0I = tmpByte + 6U * 2048U;
            const uint32_t o1I = tmpByte + 7U * 2048U;

            for (uint32_t k = 0; k < s; ++k) {
                float w1r = 1.0f, w1i = 0.0f, w2r = 1.0f, w2i = 0.0f, w3r = 1.0f, w3i = 0.0f;
                if (k > 0U) {
                    ReadRoot8192Ub(rootReByte, rootImByte, 1U * k * step8192, w1r, w1i);
                    ReadRoot8192Ub(rootReByte, rootImByte, 2U * k * step8192, w2r, w2i);
                    ReadRoot8192Ub(rootReByte, rootImByte, 3U * k * step8192, w3r, w3i);
                }
                for (uint32_t j = 0; j < q; ++j) {
                    for (uint32_t wo = 0; wo < W; wo += wChunk) {
                        const uint32_t i0 = (j * s + k) * W + wo;
                        const uint32_t i1 = i0 + branchStride;
                        const uint32_t i2 = i1 + branchStride;
                        const uint32_t i3 = i2 + branchStride;
                        const uint32_t o0 = (j * 4U * s + k) * W + wo;
                        const uint32_t o1 = o0 + spanW;
                        const uint32_t o2 = o1 + spanW;
                        const uint32_t o3 = o2 + spanW;
                        if (k == 0U) {
                            vadd(UbF(e0R), UbF(curR, i0), UbF(curR, i2), cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(e1R), UbF(curR, i0), UbF(curR, i2), cRep, 1, 1, 1, 8, 8, 8);
                            vadd(UbF(o0R), UbF(curR, i1), UbF(curR, i3), cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(o1R), UbF(curR, i1), UbF(curR, i3), cRep, 1, 1, 1, 8, 8, 8);
                            vadd(UbF(e0I), UbF(curI, i0), UbF(curI, i2), cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(e1I), UbF(curI, i0), UbF(curI, i2), cRep, 1, 1, 1, 8, 8, 8);
                            vadd(UbF(o0I), UbF(curI, i1), UbF(curI, i3), cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(o1I), UbF(curI, i1), UbF(curI, i3), cRep, 1, 1, 1, 8, 8, 8);
                            PipeBarrier<PIPE_V>();
                        } else {
                            // Multiply b2 into (e0R, e0I), b1 into (o0R, o0I), b3 into (o1R, o1I)
                            vmuls(UbF(e0R), UbF(curR, i2), w2r, cRep, 1, 1, 8, 8);
                            vmuls(UbF(e1R), UbF(curI, i2), w2i, cRep, 1, 1, 8, 8);
                            vmuls(UbF(e0I), UbF(curR, i2), w2i, cRep, 1, 1, 8, 8);
                            vmuls(UbF(e1I), UbF(curI, i2), w2r, cRep, 1, 1, 8, 8);
                            vmuls(UbF(o0R), UbF(curR, i1), w1r, cRep, 1, 1, 8, 8);
                            vmuls(UbF(o1R), UbF(curI, i1), w1i, cRep, 1, 1, 8, 8);
                            vmuls(UbF(o0I), UbF(curR, i1), w1i, cRep, 1, 1, 8, 8);
                            vmuls(UbF(o1I), UbF(curI, i1), w1r, cRep, 1, 1, 8, 8);
                            PipeBarrier<PIPE_V>();
                            vsub(UbF(e0R), UbF(e0R), UbF(e1R), cRep, 1, 1, 1, 8, 8, 8); // b2R
                            vadd(UbF(e0I), UbF(e0I), UbF(e1I), cRep, 1, 1, 1, 8, 8, 8); // b2I
                            vsub(UbF(o0R), UbF(o0R), UbF(o1R), cRep, 1, 1, 1, 8, 8, 8); // b1R
                            vadd(UbF(o0I), UbF(o0I), UbF(o1I), cRep, 1, 1, 1, 8, 8, 8); // b1I
                            PipeBarrier<PIPE_V>();
                            // Fold (b0, b2) -> (e0R, e1R, e0I, e1I) — wait: save b2R/I in (e1R, e1I) or compute b3 first!
                            // Compute b3 using e1R/e1I/o1R/o1I? Wait: we have 4 free slots (e1R, e1I, o1R, o1I)!
                            vmuls(UbF(e1R), UbF(curR, i3), w3r, cRep, 1, 1, 8, 8);
                            vmuls(UbF(o1R), UbF(curI, i3), w3i, cRep, 1, 1, 8, 8);
                            vmuls(UbF(e1I), UbF(curR, i3), w3i, cRep, 1, 1, 8, 8);
                            vmuls(UbF(o1I), UbF(curI, i3), w3r, cRep, 1, 1, 8, 8);
                            PipeBarrier<PIPE_V>();
                            vsub(UbF(o1R), UbF(e1R), UbF(o1R), cRep, 1, 1, 1, 8, 8, 8); // b3R
                            vadd(UbF(o1I), UbF(e1I), UbF(o1I), cRep, 1, 1, 1, 8, 8, 8); // b3I
                            PipeBarrier<PIPE_V>();
                            // Now: e0R=b2R, e0I=b2I, o0R=b1R, o0I=b1I, o1R=b3R, o1I=b3I; e1R, e1I FREE!
                            vsub(UbF(e1R), UbF(curR, i0), UbF(e0R), cRep, 1, 1, 1, 8, 8, 8); // b0R - b2R
                            vadd(UbF(e0R), UbF(curR, i0), UbF(e0R), cRep, 1, 1, 1, 8, 8, 8); // b0R + b2R
                            vsub(UbF(e1I), UbF(curI, i0), UbF(e0I), cRep, 1, 1, 1, 8, 8, 8); // b0I - b2I
                            vadd(UbF(e0I), UbF(curI, i0), UbF(e0I), cRep, 1, 1, 1, 8, 8, 8); // b0I + b2I
                            PipeBarrier<PIPE_V>();
                            // Write b1+b3, b1-b3 directly into nxtR[o0]/nxtR[o2]? No, use curR[i1]/curR[i3] (already read!)
                            // Or just write: b1R+b3R -> curR[i1] (wait: curR[i1] is read ONLY for this (j,k,wo)!)
                            // Even cleaner: copy o0R->curR[i1] not needed, write o0R+o1R directly to curR[i1]? Safe!
                            vsub(UbF(curR, i1), UbF(o0R), UbF(o1R), cRep, 1, 1, 1, 8, 8, 8); // o1R_new
                            vadd(UbF(o0R),      UbF(o0R), UbF(o1R), cRep, 1, 1, 1, 8, 8, 8); // o0R_new
                            vsub(UbF(curI, i1), UbF(o0I), UbF(o1I), cRep, 1, 1, 1, 8, 8, 8); // o1I_new
                            vadd(UbF(o0I),      UbF(o0I), UbF(o1I), cRep, 1, 1, 1, 8, 8, 8); // o0I_new
                            PipeBarrier<PIPE_V>();
                            vadd(UbF(nxtR, o0), UbF(e0R), UbF(o0R),      cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(nxtR, o2), UbF(e0R), UbF(o0R),      cRep, 1, 1, 1, 8, 8, 8);
                            vadd(UbF(nxtI, o0), UbF(e0I), UbF(o0I),      cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(nxtI, o2), UbF(e0I), UbF(o0I),      cRep, 1, 1, 1, 8, 8, 8);
                            vadd(UbF(nxtR, o1), UbF(e1R), UbF(curI, i1), cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(nxtR, o3), UbF(e1R), UbF(curI, i1), cRep, 1, 1, 1, 8, 8, 8);
                            vsub(UbF(nxtI, o1), UbF(e1I), UbF(curR, i1), cRep, 1, 1, 1, 8, 8, 8);
                            vadd(UbF(nxtI, o3), UbF(e1I), UbF(curR, i1), cRep, 1, 1, 1, 8, 8, 8);
                            PipeBarrier<PIPE_V>();
                            continue;
                        }
                        vadd(UbF(nxtR, o0), UbF(e0R), UbF(o0R), cRep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtR, o2), UbF(e0R), UbF(o0R), cRep, 1, 1, 1, 8, 8, 8);
                        vadd(UbF(nxtI, o0), UbF(e0I), UbF(o0I), cRep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtI, o2), UbF(e0I), UbF(o0I), cRep, 1, 1, 1, 8, 8, 8);
                        vadd(UbF(nxtR, o1), UbF(e1R), UbF(o1I), cRep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtR, o3), UbF(e1R), UbF(o1I), cRep, 1, 1, 1, 8, 8, 8);
                        vsub(UbF(nxtI, o1), UbF(e1I), UbF(o1R), cRep, 1, 1, 1, 8, 8, 8);
                        vadd(UbF(nxtI, o3), UbF(e1I), UbF(o1R), cRep, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            if (cVec < 64U) {
                set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
            }
        }

        const uint32_t tr = curR, ti = curI;
        curR = nxtR; curI = nxtI;
        nxtR = tr;   nxtI = ti;
        inA = !inA;
        s *= rad;
    }
    return inA;
}

// ==================== Class C2 Step 3b: Cross-K Twiddle W_N^(q*k) + Length-K FFT ====================
// Input/Output in yGm [B, K, M, M] (row m, col q contiguous).
// For each (b, m, qChunk), loads K strips of `chunk` complex (K*chunk <= 4096),
// multiplies strip k by W_N^((q0+r)*k), runs length-K FFT along k -> p, scales/conj if inverse, writes back!
__aicore__ inline void RunTallKBlockCombine(
    __gm__ float *yGm, uint32_t B, uint32_t N, uint32_t M,
    uint32_t coreIdx, uint32_t numCores, bool scaleConjOut, float invScale) {
    const uint32_t K = N / M;
    uint32_t chunk = 4096U / K;
    if (chunk > 256U) chunk = 256U;
    if (chunk > M) chunk = M;
    // Ensure chunk >= 32 (M >= 64, K <= 128 -> 4096/128 = 32, ALWAYS >= 32!)
    const uint32_t chunksPerRow = M / chunk;
    const uint32_t totalTasks = B * M * chunksPerRow;
    const uint16_t stripBlocks = static_cast<uint16_t>((2U * chunk) / 8U);
    const uint64_t blockFloats = static_cast<uint64_t>(M) * M * 2ULL;
    const uint64_t batchFloats = static_cast<uint64_t>(K) * blockFloats;

    // UB layout (<= 192 KiB):
    // kARe: 0..16KiB, kAIm: 16..32KiB (ImDelta=16384!), kBRe: 32..48KiB, kBIm: 48..64KiB
    // kIo: 64..96KiB (32 KiB AoS scratch), kTmp: 96..112KiB (16 KiB)
    // kInterIdx: 112..116KiB (4 KiB), kTwStepRe: 116..118KiB, kTwStepIm: 118..120KiB
    // kRootRe: 120..136KiB (16 KiB), kRootIm: 136..152KiB (16 KiB) -> Total = 152 KiB!
    constexpr uint32_t kARe = 0U;
    constexpr uint32_t kAIm = 16384U;
    constexpr uint32_t kBRe = 32768U;
    constexpr uint32_t kBIm = 49152U;
    constexpr uint32_t kIo  = 65536U;
    constexpr uint32_t kTmp = 98304U;
    constexpr uint32_t kIdx = 114688U;
    constexpr uint32_t kTwR = 118784U; // 256 floats = 1 KiB
    constexpr uint32_t kTwI = 119808U; // 256 floats = 1 KiB
    constexpr uint32_t kRootRe = 122880U; // 16 KiB (4096 floats)
    constexpr uint32_t kRootIm = 139264U; // 16 KiB (4096 floats)
    static_assert(kRootIm + 16384U <= 196608U, "Combine UB overflow");

    copy_gm_to_ubuf(UbU32(kIdx), kInter512_16K.v, 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(UbF(kRootRe), kRoot8192.re, 0, 1, 512, 0, 0);
    copy_gm_to_ubuf(UbF(kRootIm), kRoot8192.im, 0, 1, 512, 0, 0);
    PipeBarrier<PIPE_ALL>();

    const uint32_t step8192 = 8192U / N;
    const uint32_t totalElems = K * chunk;
    const uint8_t deintRep = static_cast<uint8_t>((2U * totalElems) / 64U);
    const uint8_t totalRep = static_cast<uint8_t>(totalElems / 64U);
    auto ign = UbU32(kTmp);
    uint32_t lastQ0 = 0xFFFFFFFFU;

    for (uint32_t task = coreIdx; task < totalTasks; task += numCores) {
        const uint32_t b = task / (M * chunksPerRow);
        const uint32_t rem = task % (M * chunksPerRow);
        const uint32_t m = rem / chunksPerRow;
        const uint32_t q0 = (rem % chunksPerRow) * chunk;
        const uint64_t bBase = static_cast<uint64_t>(b) * batchFloats +
                               (static_cast<uint64_t>(m) * M + q0) * 2ULL;

        // Load K strips contiguously into kIo
        for (uint32_t k = 0; k < K; ++k) {
            copy_gm_to_ubuf(UbF(kIo + k * chunk * 8U), yGm + bBase + static_cast<uint64_t>(k) * blockFloats,
                            0, 1, stripBlocks, 0, 0);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Deinterleave K*chunk AoS -> SoA (kARe, kAIm)
        vreducev2(UbU32(kARe), UbU32(kIo), ign, deintRep, 1, 1, 8, 0);
        vreducev2(UbU32(kAIm), UbU32(kIo), ign, deintRep, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        // Apply twiddle W_N^((q0 + r) * k) to strip k (k = 1..K-1)
        // Build base vector w1[r] = W_N^(q0 + r) in (kTwR, kTwI) using direct gather from kRootRe/Im?
        // Even faster: (q0 + r) * step8192 < 8192 / K <= 4096 (always in first half of kRoot8192!!)!
        // Check: max(q0 + r) = M - 1, (M - 1) * (8192 / (K*M)) < 8192 / K <= 4096!
        // So W_N^(q0+r) is CONTIGUOUS at stride step8192 in kRootRe/kRootIm!
        // And for k = 1..K-1, compute w_k = w_{k-1} * w_1 via vectorized complex mul (6 cycles per k)!
        {
            if (q0 != lastQ0) {
                PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < chunk; ++r) {
                    const uint32_t idx = (q0 + r) * step8192;
                    *UbF(kTwR, r) = *UbF(kRootRe, idx);
                    *UbF(kTwI, r) = *UbF(kRootIm, idx);
                }
                lastQ0 = q0;
                PipeBarrier<PIPE_ALL>();
            }
            const uint32_t cVec = (chunk < 64U) ? chunk : 64U;
            const uint8_t cRep = static_cast<uint8_t>(chunk / cVec);
            if (cVec < 64U) set_vector_mask(0, (1ULL << cVec) - 1ULL);
            const uint32_t curWr = kTmp + 4U * 2048U;
            const uint32_t curWi = kTmp + 5U * 2048U;
            const uint32_t t0 = kTmp + 0U * 2048U;
            const uint32_t t1 = kTmp + 1U * 2048U;
            const uint32_t t2 = kTmp + 2U * 2048U;
            const uint32_t t3 = kTmp + 3U * 2048U;
            vadds(UbF(curWr), UbF(kTwR), 0.0f, cRep, 1, 1, 8, 8);
            vadds(UbF(curWi), UbF(kTwI), 0.0f, cRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 1U; k < K; ++k) {
                if (k > 1U && (k & 7U) == 0U) {
                    // Re-anchor exact twiddle every 8 steps to prevent FP32 phase drift for K=32,64,128
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < chunk; ++r) {
                        const uint32_t p = ((q0 + r) * k * step8192) & 8191U;
                        if (p < 4096U) {
                            *UbF(curWr, r) = *UbF(kRootRe, p);
                            *UbF(curWi, r) = *UbF(kRootIm, p);
                        } else {
                            *UbF(curWr, r) = -(*UbF(kRootRe, p - 4096U));
                            *UbF(curWi, r) = -(*UbF(kRootIm, p - 4096U));
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                MulTwiddleInPlace<8>(kARe + k * chunk * 4U, kAIm + k * chunk * 4U, curWr, curWi, kTmp, cRep);
                if (k + 1U < K && ((k + 1U) & 7U) != 0U) {
                    // curW *= w1
                    vmul(UbF(t0), UbF(curWr), UbF(kTwR), cRep, 1, 1, 1, 8, 8, 8);
                    vmul(UbF(t1), UbF(curWi), UbF(kTwI), cRep, 1, 1, 1, 8, 8, 8);
                    vmul(UbF(t2), UbF(curWr), UbF(kTwI), cRep, 1, 1, 1, 8, 8, 8);
                    vmul(UbF(t3), UbF(curWi), UbF(kTwR), cRep, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vsub(UbF(curWr), UbF(t0), UbF(t1), cRep, 1, 1, 1, 8, 8, 8);
                    vadd(UbF(curWi), UbF(t2), UbF(t3), cRep, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (cVec < 64U) set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
        }

        // Length-K FFT along outer dimension K with W = chunk lanes!
        const bool inA = OuterAxisFft_Forward(kARe, kAIm, kBRe, kBIm, kTmp, kRootRe, kRootIm, K, chunk);
        const uint32_t outRe = inA ? kARe : kBRe;
        const uint32_t outIm = inA ? kAIm : kBIm;

        if (scaleConjOut) {
            vmuls(UbF(outRe), UbF(outRe),  invScale, totalRep, 1, 1, 8, 8);
            vmuls(UbF(outIm), UbF(outIm), -invScale, totalRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        // Interleave back to kIo (512-complex chunks)
        const uint32_t iChunks = totalElems / 512U;
        if (iChunks == 0U) {
            const uint8_t gRep = static_cast<uint8_t>((2U * totalElems) / 64U);
            vgather(UbU32(kIo), UbU32(kIdx), UbAddr(outRe), 8, gRep);
        } else {
            for (uint32_t c = 0; c < iChunks; ++c) {
                vgather(UbU32(kIo + c * 4096U), UbU32(kIdx),
                        UbAddr(outRe + c * 2048U), 8, 16);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        for (uint32_t p = 0; p < K; ++p) {
            copy_ubuf_to_gm(yGm + bBase + static_cast<uint64_t>(p) * blockFloats,
                            UbF(kIo + p * chunk * 8U), 0, 1, stripBlocks, 0, 0);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}

// ==================== Class B2 Pass 2: Wide Direct Column Band FFT (N <= 512, M >= 1024) ====================
__aicore__ inline void RunWideDirectColPass(
    __gm__ float *yGm, uint32_t firstBatch, uint32_t batchCount,
    uint32_t N, uint32_t M, uint32_t tileStart, uint32_t tileStep,
    bool scaleConjOut, float invScale) {
    uint32_t W = 4096U / N;
    if (W > 256U) W = 256U;
    if (W > M) W = M;
    // Shrink W to maximize parallelism across cores while keeping N*W >= 64
    while (W > 16U && N * (W >> 1U) >= 64U && batchCount * (M / W) < tileStep) {
        W >>= 1U;
    }
    const uint32_t bandsPerBatch = M / W;
    const uint32_t totalBands = batchCount * bandsPerBatch;
    const uint32_t totalElems = N * W; // <= 4096
    const uint16_t blocks = static_cast<uint16_t>(W / 4U);
    const uint16_t gmGap = static_cast<uint16_t>((M - W) / 4U);

    constexpr uint32_t kARe = 0U;
    constexpr uint32_t kAIm = 16384U;
    constexpr uint32_t kBRe = 32768U;
    constexpr uint32_t kBIm = 49152U;
    constexpr uint32_t kIo  = 65536U;
    constexpr uint32_t kTmp = 98304U;
    constexpr uint32_t kIdx = 114688U;
    constexpr uint32_t kRootRe = 122880U;
    constexpr uint32_t kRootIm = 139264U;

    copy_gm_to_ubuf(UbU32(kIdx), kInter512_16K.v, 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(UbF(kRootRe), kRoot8192.re, 0, 1, 512, 0, 0);
    copy_gm_to_ubuf(UbF(kRootIm), kRoot8192.im, 0, 1, 512, 0, 0);
    PipeBarrier<PIPE_ALL>();

    const uint8_t deintRep = static_cast<uint8_t>((2U * totalElems) / 64U);
    const uint8_t totalRep = static_cast<uint8_t>(totalElems / 64U);
    auto ign = UbU32(kTmp);

    for (uint32_t t = tileStart; t < totalBands; t += tileStep) {
        const uint32_t b = firstBatch + t / bandsPerBatch;
        const uint32_t c0 = (t % bandsPerBatch) * W;
        const uint64_t off = (static_cast<uint64_t>(b) * N * M + c0) * 2ULL;

        copy_gm_to_ubuf(UbF(kIo), yGm + off, 0, static_cast<uint16_t>(N), blocks, gmGap, 0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        vreducev2(UbU32(kARe), UbU32(kIo), ign, deintRep, 1, 1, 8, 0);
        vreducev2(UbU32(kAIm), UbU32(kIo), ign, deintRep, 1, 2, 8, 0);
        PipeBarrier<PIPE_V>();

        const bool inA = OuterAxisFft_Forward(kARe, kAIm, kBRe, kBIm, kTmp, kRootRe, kRootIm, N, W);
        const uint32_t outRe = inA ? kARe : kBRe;
        const uint32_t outIm = inA ? kAIm : kBIm;

        if (scaleConjOut) {
            vmuls(UbF(outRe), UbF(outRe),  invScale, totalRep, 1, 1, 8, 8);
            vmuls(UbF(outIm), UbF(outIm), -invScale, totalRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        const uint32_t iChunks = totalElems / 512U;
        if (iChunks == 0U) {
            const uint8_t gRep = static_cast<uint8_t>((2U * totalElems) / 64U);
            vgather(UbU32(kIo), UbU32(kIdx), UbAddr(outRe), 8, gRep);
        } else {
            for (uint32_t c = 0; c < iChunks; ++c) {
                vgather(UbU32(kIo + c * 4096U), UbU32(kIdx),
                        UbAddr(outRe + c * 2048U), 8, 16);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        copy_ubuf_to_gm(yGm + off, UbF(kIo), 0, static_cast<uint16_t>(N), blocks, 0, gmGap);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    PipeBarrier<PIPE_ALL>();
}

// ==================== Class C1: Tall Narrow Aggregate-UB (N in {1024..8192}, M in {2..32}) ====================
// Processes batch-by-batch with ZERO workspace:
//   Pass 1: x[N, M] -> short length-M row FFT + transpose -> y_T[M, N]
//   Pass 2: y_T[M, N] -> RunContiguousRows<N> (length-N Fast1DFftCore) -> y_T[M, N]
//   Pass 3: Active P <= 32 cores each read M x (N/P) into UB (<= 64 KiB), transpose -> SyncAll -> write y[N, M]!
__aicore__ inline void DispatchContigRows(
    __gm__ float *srcGm, __gm__ float *dstGm,
    uint32_t L, uint32_t totalRows, uint32_t coreIdx, uint32_t numCores,
    bool conjIn, bool scaleConjOut, float invScale) {
    switch (L) {
        case 64U:   RunContiguousRows<64U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
        case 128U:  RunContiguousRows<128U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
        case 256U:  RunContiguousRows<256U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
        case 512U:  RunContiguousRows<512U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
        case 1024U: RunContiguousRows<1024U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
        case 2048U: RunContiguousRows<2048U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
        case 4096U: RunContiguousRows<4096U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
        default:    RunContiguousRows<8192U>(srcGm, dstGm, totalRows, coreIdx, numCores, conjIn, scaleConjOut, invScale); break;
    }
}

__aicore__ inline void RunTallNarrowAggUB(
    __gm__ float *xGm, __gm__ float *yGm,
    uint32_t B, uint32_t N, uint32_t M, uint32_t inverse,
    uint32_t coreIdx, uint32_t numCores) {
    // Choose active power-of-2 cores P <= numCores (max 32) such that (N/P)*M <= 4096 (<= 32 KiB per core!)
    // Exception: N=8192, M=32 -> 262144 / 32 = 8192 complex = 64 KiB per core (fits in 64 KiB + 64 KiB!).
    uint32_t P = 1U;
    while ((P << 1U) <= numCores && (P << 1U) <= 32U && (N / (P << 1U)) >= 16U) {
        P <<= 1U;
    }
    const uint32_t R = N / P;          // rows per core (>= 32)
    const uint32_t sliceElems = R * M; // <= 8192 complex (<= 64 KiB)
    const float invScale = 1.0f / static_cast<float>(static_cast<int32_t>(N * M));
    const uint64_t batchFloats = static_cast<uint64_t>(N) * M * 2ULL;

    // UB layout for Pass 1 (max 4096 complex per sub-chunk so M*subR <= 4096) & Pass 3 (up to 8192 complex):
    // Pass 1: subR = min(R, 4096/M) (>= 128), total <= 4096 complex = 32 KiB
    const uint32_t subR = (R * M <= 4096U) ? R : (4096U / M);
    const uint32_t subElems = subR * M;

    for (uint32_t b = 0; b < B; ++b) {
        __gm__ float *xb = xGm + static_cast<uint64_t>(b) * batchFloats;
        __gm__ float *yb = yGm + static_cast<uint64_t>(b) * batchFloats;

        // Pass 1: x[N, M] -> short row FFT (length M) + transpose [subR, M] -> y_T[M, N]
        if (coreIdx < P) {
            constexpr uint32_t kARe = 0U;
            constexpr uint32_t kAIm = 16384U;
            constexpr uint32_t kBRe = 32768U;
            constexpr uint32_t kBIm = 49152U;
            constexpr uint32_t kIo  = 65536U;
            constexpr uint32_t kTmp = 98304U;
            constexpr uint32_t kIdx = 114688U;
            constexpr uint32_t kTransOff = 118784U; // up to 4096 uint32 = 16 KiB
            constexpr uint32_t kRootRe = 139264U;   // 16 KiB
            constexpr uint32_t kRootIm = 155648U;   // 16 KiB
            static_assert(kRootIm + 16384U <= 196608U, "TallNarrow P1 UB overflow");

            copy_gm_to_ubuf(UbU32(kIdx), kInter512_16K.v, 0, 1, 128, 0, 0);
            copy_gm_to_ubuf(UbF(kRootRe), kRoot8192.re, 0, 1, 512, 0, 0);
            copy_gm_to_ubuf(UbF(kRootIm), kRoot8192.im, 0, 1, 512, 0, 0);
            // Build transpose index [subR, M] -> [M, subR] (subElems floats Re, same for Im)
            // Byte offset for dst[m * subR + r] = src[r * M + m] * 4
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < subR; ++r) {
                    *UbU32(kTransOff, m * subR + r) = (r * M + m) * 4U;
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
            PipeBarrier<PIPE_ALL>();

            const uint16_t inBlocks = static_cast<uint16_t>((2U * subElems) / 8U);
            const uint16_t rowBlocks = static_cast<uint16_t>((2U * subR) / 8U);
            const uint8_t deintRep = static_cast<uint8_t>((2U * subElems) / 64U);
            const uint8_t subRep = static_cast<uint8_t>(subElems / 64U);
            auto ign = UbU32(kTmp);

            for (uint32_t r0 = coreIdx * R; r0 < (coreIdx + 1U) * R; r0 += subR) {
                copy_gm_to_ubuf(UbF(kIo), xb + static_cast<uint64_t>(r0) * M * 2ULL, 0, 1, inBlocks, 0, 0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                // Deinterleave [subR, M] AoS -> SoA in kBRe, kBIm
                vreducev2(UbU32(kBRe), UbU32(kIo), ign, deintRep, 1, 1, 8, 0);
                vreducev2(UbU32(kBIm), UbU32(kIo), ign, deintRep, 1, 2, 8, 0);
                PipeBarrier<PIPE_V>();
                if (inverse != 0U) {
                    vmuls(UbF(kBIm), UbF(kBIm), -1.0f, subRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
                // Transpose [subR, M] -> [M, subR] into kARe, kAIm!
                vgather(UbU32(kARe), UbU32(kTransOff), UbAddr(kBRe), 8, subRep);
                vgather(UbU32(kAIm), UbU32(kTransOff), UbAddr(kBIm), 8, subRep);
                PipeBarrier<PIPE_V>();

                // Now layout is [M, subR] (subR >= 128 contiguous lanes!) -> OuterAxisFft_Forward(L=M, W=subR)!
                const bool inA = OuterAxisFft_Forward(kARe, kAIm, kBRe, kBIm, kTmp, kRootRe, kRootIm, M, subR);
                const uint32_t outRe = inA ? kARe : kBRe;

                // Interleave [M, subR] -> kIo (contiguous rows of subR complex!)
                for (uint32_t c = 0; c < subElems / 512U; ++c) {
                    vgather(UbU32(kIo + c * 4096U), UbU32(kIdx),
                            UbAddr(outRe + c * 2048U), 8, 16);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

                for (uint32_t m = 0; m < M; ++m) {
                    copy_ubuf_to_gm(yb + (static_cast<uint64_t>(m) * N + r0) * 2ULL,
                                    UbF(kIo + m * subR * 8U), 0, 1, rowBlocks, 0, 0);
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
        GlobalSync(numCores);

        // Pass 2: Contiguous length-N FFT on all M rows of y_T[M, N] (with conjugate + invScale if inverse)
        DispatchContigRows(yb, yb, N, M, coreIdx, numCores, false, (inverse != 0U), invScale);
        GlobalSync(numCores);

        // Pass 3: Aggregate-UB Transpose y_T[M, N] -> UB -> GlobalSync -> y[N, M] (ZERO workspace!)
        if (coreIdx < P) {
            constexpr uint32_t kSrc = 0U;       // up to 64 KiB ([M, R] AoS)
            constexpr uint32_t kDst = 65536U;   // up to 64 KiB ([R, M] AoS)
            constexpr uint32_t kGath = 131072U; // up to 64 KiB? Wait: 16384 uint32 = 64 KiB!
            // Check: for sliceElems = 8192 complex = 16384 floats, gather table = 64 KiB -> 131072 + 65536 = 196608!
            // Even cleaner: gather in chunks of subElems <= 4096 complex (32 KiB gather table = 8192 uint32 = 32 KiB)!
            // kSrc (64 KiB) + kDst (64 KiB) + kGath (32 KiB) = 160 KiB <= 192 KiB!
            const uint16_t rowBlocks = static_cast<uint16_t>((2U * R) / 8U);
            const uint32_t r0 = coreIdx * R;
            for (uint32_t m = 0; m < M; ++m) {
                copy_gm_to_ubuf(UbF(kSrc + m * R * 8U),
                                yb + (static_cast<uint64_t>(m) * N + r0) * 2ULL, 0, 1, rowBlocks, 0, 0);
            }
            // Build AoS transpose gather table for [M, R] -> [subR, M] (2*subElems uint32 <= 32 KiB)
            for (uint32_t r = 0; r < subR; ++r) {
                for (uint32_t m = 0; m < M; ++m) {
                    const uint32_t dst = (r * M + m) * 2U;
                    const uint32_t src = (m * R + r) * 8U;
                    *UbU32(kGath, dst) = src;
                    *UbU32(kGath, dst + 1U) = src + 4U;
                }
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();

            const uint8_t gRep = static_cast<uint8_t>((2U * subElems) / 64U); // <= 128
            for (uint32_t sr = 0; sr < R; sr += subR) {
                vgather(UbU32(kDst + sr * M * 8U), UbU32(kGath),
                        UbAddr(kSrc + sr * 8U), 8, gRep);
            }
            PipeBarrier<PIPE_V>();
        }
        // ALL cores have finished reading y_T[M, N] into UB -> safe to overwrite yGm in [N, M]!
        GlobalSync(numCores);
        if (coreIdx < P) {
            constexpr uint32_t kDst = 65536U;
            const uint16_t outBlocks = static_cast<uint16_t>((2U * sliceElems) / 8U);
            copy_ubuf_to_gm(yb + static_cast<uint64_t>(coreIdx * R) * M * 2ULL,
                            UbF(kDst), 0, 1, outBlocks, 0, 0);
        }
        GlobalSync(numCores);
    }
}

#include "narrow_fast_fft.h"
#include "packed256_fft.h"
#include "packed512_fft.h"

// ==================== Top-Level Dispatcher ====================

__aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    __gm__ float *xGm = reinterpret_cast<__gm__ float *>(x);
    __gm__ float *yGm = reinterpret_cast<__gm__ float *>(y);
    const uint32_t B = t.B;
    const uint32_t N = t.N;
    const uint32_t M = t.M;
    const uint32_t inverse = t.inverse;
    const uint32_t subMode = t.subMode;
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = t.numCores;
    const float invScale = 1.0f / static_cast<float>(static_cast<int32_t>(N * M));

    set_mask_norm();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);

    if (subMode == kPacked512SubMode) {
        if (M == Packed512::kShort) {
            Packed512::RunSquareOwner(xGm, yGm, B, coreIdx, numCores);
        } else if (M == Packed512::kLong) {
            Packed512::Run<Packed512::kLong, true>(xGm, yGm, B, coreIdx, numCores);
        } else {
            Packed512::Run<Packed512::kWide, true>(xGm, yGm, B, coreIdx, numCores);
        }
        return;
    }

    if (subMode == kNarrowFastSubMode) {
        RunNarrowFast(xGm, yGm, t, invScale);
        return;
    }

    if (subMode == 15U) {
        Packed256::Run(xGm, yGm, B, coreIdx, numCores);
    } else if (subMode == 10U) {
        // Class A & B1: Square (N == M) or Wide-Multiple Squares (M = K * N, N >= 256)
        const uint32_t K = M / N;
        if (N == 1024U && M == 1024U && inverse == 0U) {
            Packed512::RunWideOwner(xGm, yGm, B, coreIdx, numCores);
        } else if (N == 1024U && M == 2048U && inverse != 0U) {
            DispatchContigRows(xGm, yGm, 2048U, B * 1024U, coreIdx, numCores, true, false, 1.0f);
            GlobalSync(numCores);
            Packed512::RunCols1024<2048U, true>(yGm, yGm, B, coreIdx, numCores);
        } else {
            DispatchContigRows(xGm, yGm, M, B * N, coreIdx, numCores, (inverse != 0U), false, 1.0f);
            GlobalSync(numCores);
            InPlaceSquareTranspose32(yGm, B, N, K, coreIdx, numCores);
            GlobalSync(numCores);
            DispatchContigRows(yGm, yGm, N, B * M, coreIdx, numCores, false, (inverse != 0U), invScale);
            GlobalSync(numCores);
            InPlaceSquareTranspose32(yGm, B, N, K, coreIdx, numCores);
        }
    } else if (subMode == 11U) {
        // Class C2: Tall K-Block DIT (N = K * M, M >= 64, N >= 1024)
        const uint32_t K = N / M;
        switch (M) {
            case 64U:   RunTallKBlockPass1<64U>(xGm, yGm, B, K, coreIdx, numCores, (inverse != 0U)); break;
            case 128U:  RunTallKBlockPass1<128U>(xGm, yGm, B, K, coreIdx, numCores, (inverse != 0U)); break;
            case 256U:  RunTallKBlockPass1<256U>(xGm, yGm, B, K, coreIdx, numCores, (inverse != 0U)); break;
            case 512U:  RunTallKBlockPass1<512U>(xGm, yGm, B, K, coreIdx, numCores, (inverse != 0U)); break;
            case 1024U: RunTallKBlockPass1<1024U>(xGm, yGm, B, K, coreIdx, numCores, (inverse != 0U)); break;
            case 2048U: RunTallKBlockPass1<2048U>(xGm, yGm, B, K, coreIdx, numCores, (inverse != 0U)); break;
            default:    RunTallKBlockPass1<4096U>(xGm, yGm, B, K, coreIdx, numCores, (inverse != 0U)); break;
        }
        GlobalSync(numCores);
        InPlaceSquareTranspose32(yGm, B * K, M, 1U, coreIdx, numCores);
        GlobalSync(numCores);
        DispatchContigRows(yGm, yGm, M, B * K * M, coreIdx, numCores, false, false, 1.0f);
        GlobalSync(numCores);
        RunTallKBlockCombine(yGm, B, N, M, coreIdx, numCores, (inverse != 0U), invScale);
        GlobalSync(numCores);
        InPlaceSquareTranspose32(yGm, B * K, M, 1U, coreIdx, numCores);
    } else if (subMode == 12U) {
        // Class C1: Tall Narrow Aggregate-UB (N in {1024..8192}, M in {2..32})
        RunTallNarrowAggUB(xGm, yGm, B, N, M, inverse, coreIdx, numCores);
    } else if (subMode == 13U) {
        // Class B2 Global: Wide Direct (N <= 512, M >= 1024)
        DispatchContigRows(xGm, yGm, M, B * N, coreIdx, numCores, (inverse != 0U), false, 1.0f);
        GlobalSync(numCores);
        RunWideDirectColPass(yGm, 0U, B, N, M, coreIdx, numCores, (inverse != 0U), invScale);
    } else {
        // subMode == 14U: Class B2 Per-Batch Independent (0 SyncAll, large B!)
        const uint64_t batchFloats = static_cast<uint64_t>(N) * M * 2ULL;
        for (uint32_t b = coreIdx; b < B; b += numCores) {
            __gm__ float *xb = xGm + static_cast<uint64_t>(b) * batchFloats;
            __gm__ float *yb = yGm + static_cast<uint64_t>(b) * batchFloats;
            DispatchContigRows(xb, yb, M, N, 0U, 1U, (inverse != 0U), false, 1.0f);
            RunWideDirectColPass(yb, 0U, 1U, N, M, 0U, 1U, (inverse != 0U), invScale);
        }
    }
}

__aicore__ inline void RunPacked256Key(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    __gm__ float *xGm = reinterpret_cast<__gm__ float *>(x);
    __gm__ float *yGm = reinterpret_cast<__gm__ float *>(y);
    set_mask_norm();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
    Packed256::Run(xGm, yGm, t.B, GetBlockIdx(), t.numCores);
}

__aicore__ inline void RunPacked512Key(GM_ADDR x, GM_ADDR y, const FourierTransform2DTilingData &t) {
    __gm__ float *xGm = reinterpret_cast<__gm__ float *>(x);
    __gm__ float *yGm = reinterpret_cast<__gm__ float *>(y);
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t numCores = t.numCores;
    set_mask_norm();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
    if (t.N == 512U) {
        if (t.M == Packed512::kShort) {
            Packed512::Run<Packed512::kShort, false>(xGm, yGm, t.B, coreIdx, numCores);
        } else if (t.M == Packed512::kLong) {
            Packed512::Run<Packed512::kLong, true>(xGm, yGm, t.B, coreIdx, numCores);
        } else {
            Packed512::Run<Packed512::kWide, true>(xGm, yGm, t.B, coreIdx, numCores);
        }
    } else if (t.M == 1024U) {
        Packed512::RunPass<1024U, false, true>(xGm, yGm, t.B, coreIdx, numCores, 1024U);
        GlobalSync(numCores);
        Packed512::RunCols1024<1024U, false>(yGm, yGm, t.B, coreIdx, numCores);
    } else {
        RunContiguousRows<2048U>(xGm, yGm, t.B * 1024U, coreIdx, numCores, true, false, 1.0f);
        GlobalSync(numCores);
        Packed512::RunCols1024<2048U, true>(yGm, yGm, t.B, coreIdx, numCores);
    }
}

} // namespace LargeBandFFT
