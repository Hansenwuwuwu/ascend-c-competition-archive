#include "kernel_operator.h"
#include <cstdint>
#include "fourier_transform2_d_tiling.h"

namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}




namespace ft2d_opt {
using namespace AscendC;

// =========================================================================
// Exact Compile-Time Trig, VA, & FP16 Hi+Lo Table Generators
// =========================================================================
constexpr double kTwoPi  = 6.283185307179586476925286766559;
constexpr double kPi     = 3.1415926535897932384626433832795;
constexpr double kHalfPi = 1.5707963267948966192313216916398;

constexpr double c_cos_red(double x) {
    double x2 = x * x, term = 1.0, sum = 1.0;
    for (int k = 1; k <= 10; ++k) {
        term = -term * x2 / static_cast<double>((2 * k - 1) * (2 * k));
        sum += term;
    }
    return sum;
}

constexpr double c_cos(double ang) {
    long long q = static_cast<long long>(ang / kTwoPi);
    double x = ang - static_cast<double>(q) * kTwoPi;
    if (x < 0.0) x += kTwoPi;
    if (x <= kHalfPi) return c_cos_red(x);
    if (x <= kPi)     return -c_cos_red(kPi - x);
    if (x <= 3.0 * kHalfPi) return -c_cos_red(x - kPi);
    return c_cos_red(kTwoPi - x);
}

constexpr double c_sin(double ang) {
    return c_cos(ang - kHalfPi);
}

constexpr uint16_t d_to_f16_bits(double v) {
    if (v == 0.0) return 0u;
    uint16_t sign = (v < 0.0) ? 0x8000u : 0u;
    double a = (v < 0.0) ? -v : v;
    int exp = 0;
    while (a >= 2.0) { a *= 0.5; ++exp; }
    while (a < 1.0 && exp > -25) { a *= 2.0; --exp; }
    int e16 = exp + 15;
    if (e16 <= 0) {
        double scaled = a * 1024.0;
        for (int s = 0; s < 1 - e16; ++s) scaled *= 0.5;
        uint32_t m = static_cast<uint32_t>(scaled + 0.5);
        return static_cast<uint16_t>(sign | (m & 0x3FFu));
    }
    if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t m = static_cast<uint32_t>((a - 1.0) * 1024.0 + 0.5);
    if (m >= 1024u) { m = 0u; ++e16; }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e16) << 10) | (m & 0x3FFu));
}

constexpr double f16_bits_to_d(uint16_t h) {
    int sign = (h >> 15) & 1;
    int exp  = (h >> 10) & 31;
    int mant = h & 0x3FF;
    double val = 0.0;
    if (exp == 0) {
        val = static_cast<double>(mant) / (1024.0 * 16384.0);
    } else {
        val = 1.0 + static_cast<double>(mant) / 1024.0;
        int e = exp - 15;
        while (e > 0) { val *= 2.0; --e; }
        while (e < 0) { val *= 0.5; ++e; }
    }
    return sign ? -val : val;
}

#define va_blk(byteOff) static_cast<uint64_t>(((byteOff) >> 5) & 0x1FFFu)
#define pack4_va(b0, b1, b2, b3) \
    (va_blk(b0) | (va_blk(b1) << 16) | (va_blk(b2) << 32) | (va_blk(b3) << 48))

template <int SZ> struct alignas(512) F32Tbl { float data[SZ]; };
template <int SZ> struct alignas(512) F16Tbl { uint16_t data[SZ]; };

constexpr F16Tbl<1024> make_neg_eye32() {
    F16Tbl<1024> t{};
    for (int mb = 0; mb < 2; ++mb)
        for (int kb = 0; kb < 2; ++kb)
            for (int mi = 0; mi < 16; ++mi)
                for (int ki = 0; ki < 16; ++ki) {
                    int m = mb * 16 + mi;
                    int k = kb * 16 + ki;
                    t.data[((mb * 2 + kb) * 16 + mi) * 16 + ki] = (m == k) ? 0xBC00u : 0x0000u;
                }
    return t;
}

template <int M_DIM, bool INV, int SPLIT_LO>
constexpr F16Tbl<8 * M_DIM * M_DIM> make_w2_f16(double scale) {
    F16Tbl<8 * M_DIM * M_DIM> t{};
    uint16_t lutC[M_DIM]{}, lutNC[M_DIM]{}, lutS[M_DIM]{}, lutNS[M_DIM]{};
    double sdir = INV ? 1.0 : -1.0;
    for (int k = 0; k < M_DIM; ++k) {
        double ang = kTwoPi * static_cast<double>(k) / static_cast<double>(M_DIM);
        double c = c_cos(ang) * scale;
        double s = sdir * c_sin(ang) * scale;
        auto enc = [](double v) -> uint16_t {
            uint16_t hi = d_to_f16_bits(v);
            return (SPLIT_LO == 0) ? hi : d_to_f16_bits(v - f16_bits_to_d(hi));
        };
        lutC[k]  = enc(c);
        lutNC[k] = enc(-c);
        lutS[k]  = enc(s);
        lutNS[k] = enc(-s);
    }
    constexpr int K = 4 * M_DIM;
    constexpr int N = 2 * M_DIM;
    constexpr int KB_NUM = K / 16;
    constexpr int NB_NUM = N / 16;
    for (int kb = 0; kb < KB_NUM; ++kb) {
        for (int nb = 0; nb < NB_NUM; ++nb) {
            for (int ni = 0; ni < 16; ++ni) {
                int col = nb * 16 + ni;
                int j = col >> 1;
                int colIm = col & 1;
                for (int ki = 0; ki < 16; ++ki) {
                    int row = kb * 16 + ki;
                    int isB = (row >= 2 * M_DIM) ? 1 : 0;
                    int localRow = row - isB * 2 * M_DIM;
                    int m = localRow >> 1;
                    int rowIm = localRow & 1;
                    int idx = (m * j) & (M_DIM - 1);
                    uint16_t bits = 0u;
                    if (!colIm) {
                        if (!isB) bits = (!rowIm) ? lutC[idx]  : lutNS[idx];
                        else      bits = (!rowIm) ? lutNS[idx] : lutNC[idx];
                    } else {
                        if (!isB) bits = (!rowIm) ? lutS[idx]  : lutC[idx];
                        else      bits = (!rowIm) ? lutC[idx]  : lutNS[idx];
                    }
                    t.data[((kb * NB_NUM + nb) * 16 + ni) * 16 + ki] = bits;
                }
            }
        }
    }
    return t;
}

template <int M_DIM, bool INV, int SPLIT_LO = 0>
constexpr F16Tbl<8 * M_DIM * M_DIM> make_w2_f16_interleaved_ab(double scale) {
    F16Tbl<8 * M_DIM * M_DIM> t{};
    uint16_t lutC[M_DIM]{}, lutNC[M_DIM]{}, lutS[M_DIM]{}, lutNS[M_DIM]{};
    double sdir = INV ? 1.0 : -1.0;
    for (int k = 0; k < M_DIM; ++k) {
        double ang = kTwoPi * static_cast<double>(k) / static_cast<double>(M_DIM);
        double c = c_cos(ang) * scale;
        double s = sdir * c_sin(ang) * scale;
        auto enc = [](double v) -> uint16_t {
            uint16_t hi = d_to_f16_bits(v);
            return (SPLIT_LO == 0) ? hi : d_to_f16_bits(v - f16_bits_to_d(hi));
        };
        lutC[k]  = enc(c);
        lutNC[k] = enc(-c);
        lutS[k]  = enc(s);
        lutNS[k] = enc(-s);
    }
    constexpr int K = 4 * M_DIM, N = 2 * M_DIM, KB_NUM = K / 16, NB_NUM = N / 16;
    for (int kb = 0; kb < KB_NUM; ++kb) {
        int isB = kb & 1;
        int localKb = kb >> 1;
        for (int nb = 0; nb < NB_NUM; ++nb) {
            for (int ni = 0; ni < 16; ++ni) {
                int col = nb * 16 + ni, j = col >> 1, colIm = col & 1;
                for (int ki = 0; ki < 16; ++ki) {
                    int localRow = localKb * 16 + ki;
                    int m = localRow >> 1, rowIm = localRow & 1;
                    int idx = (m * j) & (M_DIM - 1);
                    uint16_t bits = 0u;
                    if (!colIm) bits = (!isB) ? ((!rowIm) ? lutC[idx] : lutNS[idx]) : ((!rowIm) ? lutNS[idx] : lutNC[idx]);
                    else        bits = (!isB) ? ((!rowIm) ? lutS[idx] : lutC[idx])  : ((!rowIm) ? lutC[idx]  : lutNS[idx]);
                    t.data[((kb * NB_NUM + nb) * 16 + ni) * 16 + ki] = bits;
                }
            }
        }
    }
    return t;
}

constexpr F32Tbl<256> make_c1_w1() {
    F32Tbl<256> t{};
    for (int mb = 0; mb < 2; ++mb)
        for (int mi = 0; mi < 16; ++mi)
            for (int ki = 0; ki < 8; ++ki) {
                float v = 0.0f;
                if (mi < 8) {
                    double ang = kTwoPi * static_cast<double>((mi * ki) & 7) / 8.0;
                    v = (mb == 0) ? static_cast<float>(c_cos(ang)) : static_cast<float>(-c_sin(ang));
                }
                t.data[(mb * 16 + mi) * 8 + ki] = v;
            }
    return t;
}

constexpr F32Tbl<256> make_c3_w1_k8() {
    F32Tbl<256> t{};
    for (int mb = 0; mb < 2; ++mb)
        for (int mi = 0; mi < 16; ++mi)
            for (int ki = 0; ki < 8; ++ki) {
                float v = 0.0f;
                if (mi < 8 && ((mi >> 2) == (ki >> 2))) {
                    int n0 = mi & 3, k0 = ki & 3;
                    double ang = kTwoPi * static_cast<double>((n0 * k0) & 3) / 4.0;
                    v = (mb == 0) ? static_cast<float>(c_cos(ang)) : static_cast<float>(c_sin(ang));
                }
                t.data[(mb * 16 + mi) * 8 + ki] = v;
            }
    return t;
}

constexpr F32Tbl<512> make_c4_w1() {
    F32Tbl<512> t{};
    double sc = 1.0 / 16.0;
    for (int mb = 0; mb < 2; ++mb)
        for (int kb = 0; kb < 2; ++kb)
            for (int mi = 0; mi < 16; ++mi)
                for (int ki = 0; ki < 8; ++ki) {
                    int k = kb * 8 + ki;
                    double ang = kTwoPi * static_cast<double>((mi * k) & 15) / 16.0;
                    float v = (mb == 0) ? static_cast<float>(c_cos(ang) * sc) : static_cast<float>(c_sin(ang) * sc);
                    t.data[((mb * 2 + kb) * 16 + mi) * 8 + ki] = v;
                }
    return t;
}

struct alignas(4096) C5L0AAllTbl {
    float    c[1024];
    float    s[1024];
    uint16_t negI[1024];
};

constexpr C5L0AAllTbl make_c5_l0a_all() {
    C5L0AAllTbl t{};
    for (int mb = 0; mb < 2; ++mb)
        for (int kb = 0; kb < 4; ++kb)
            for (int mi = 0; mi < 16; ++mi)
                for (int ki = 0; ki < 8; ++ki) {
                    int m = mb * 16 + mi;
                    int k = kb * 8 + ki;
                    double ang = kTwoPi * static_cast<double>((m * k) & 31) / 32.0;
                    int idx = ((mb * 4 + kb) * 16 + mi) * 8 + ki;
                    t.c[idx] = static_cast<float>(c_cos(ang));
                    t.s[idx] = static_cast<float>(-c_sin(ang));
                }
    auto eye = make_neg_eye32();
    for (int i = 0; i < 1024; ++i) t.negI[i] = eye.data[i];
    return t;
}

struct alignas(32768) C5W2HiLoTbl {
    uint16_t hi[8192];
    uint16_t lo[8192];
};

constexpr C5W2HiLoTbl make_c5_w2_hilo() {
    C5W2HiLoTbl t{};
    auto hiTbl = make_w2_f16<32, false, 0>(1.0);
    auto loTbl = make_w2_f16<32, false, 1>(1.0);
    for (int i = 0; i < 8192; ++i) {
        t.hi[i] = hiTbl.data[i];
        t.lo[i] = loTbl.data[i];
    }
    return t;
}

__gm__ constexpr F32Tbl<256>   kC3_W1_K8   = make_c3_w1_k8();
__gm__ constexpr F16Tbl<2048>  kC3_W2      = make_w2_f16_interleaved_ab<16, true>(1.0 / 64.0);

__gm__ constexpr F32Tbl<512>   kC4_W1      = make_c4_w1();
__gm__ constexpr F16Tbl<8192>  kC4_W2      = make_w2_f16_interleaved_ab<32, true>(1.0 / 32.0);

__gm__ constexpr C5L0AAllTbl   kC5_L0A_All = make_c5_l0a_all();
__gm__ constexpr C5W2HiLoTbl   kC5_W2_HiLo = make_c5_w2_hilo();

// =========================================================================
// Case 2: [1, 2, 2], inv=false — Pure AIV_ONLY Scalar (1.08us oj)
// =========================================================================
__aicore__ inline void RunC2_2x2Fwd(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIC { return; }
    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __ubuf__ float* p = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));
    copy_gm_to_ubuf(p, xGm, 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    float r00 = p[0], i00 = p[1], r01 = p[2], i01 = p[3];
    float r10 = p[4], i10 = p[5], r11 = p[6], i11 = p[7];
    float a0r = r00 + r01, a0i = i00 + i01;
    float a1r = r00 - r01, a1i = i00 - i01;
    float b0r = r10 + r11, b0i = i10 + i11;
    float b1r = r10 - r11, b1i = i10 - i11;
    p[0] = a0r + b0r; p[1] = a0i + b0i;
    p[2] = a1r + b1r; p[3] = a1i + b1i;
    p[4] = a0r - b0r; p[5] = a0i - b0i;
    p[6] = a1r - b1r; p[7] = a1i - b1i;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(yGm, p, 0, 1, 1, 0, 0);
}

// =========================================================================
// Case 1: [1, 8, 8], inv=false — AIV_ONLY split-VA + 2-vaxpy algebraic FFT
// =========================================================================
__aicore__ inline void RunC1_8x8Fwd(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIC { return; }
    set_mask_norm();
    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);

    constexpr uint32_t kRaw = 0U, kA = 512U, kB = 1280U, kT = 2048U, kU = 2816U;
    __ubuf__ float* raw = reinterpret_cast<__ubuf__ float*>(uintptr_t(kRaw));
    __ubuf__ float* a   = reinterpret_cast<__ubuf__ float*>(uintptr_t(kA));
    __ubuf__ float* b   = reinterpret_cast<__ubuf__ float*>(uintptr_t(kB));
    __ubuf__ float* t   = reinterpret_cast<__ubuf__ float*>(uintptr_t(kT));
    __ubuf__ float* u   = reinterpret_cast<__ubuf__ float*>(uintptr_t(kU));

    copy_gm_to_ubuf(raw, xGm, 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint64_t va[8];
    #pragma unroll
    for (uint32_t q = 0U; q < 4U; ++q) {
        va[2U * q]      = kA + q * 32U;
        va[2U * q + 1U] = kA + 256U + q * 32U;
    }
    set_va_reg_sb(VA0, va);
    #pragma unroll
    for (uint32_t q = 0U; q < 4U; ++q) {
        va[2U * q]      = kA + 128U + q * 32U;
        va[2U * q + 1U] = kA + 384U + q * 32U;
    }
    set_va_reg_sb(VA1, va);
    #pragma unroll
    for (uint32_t q = 0U; q < 8U; ++q) va[q] = kB + q * 32U;
    set_va_reg_sb(VA2, va);
    #pragma unroll
    for (uint32_t q = 0U; q < 8U; ++q) va[q] = kB + 256U + q * 32U;
    set_va_reg_sb(VA3, va);
    // Preload VA4..VA7 behind MTE2 (eliminates mid-kernel scalar stall!)
    #pragma unroll
    for (uint32_t q = 0U; q < 8U; ++q) va[q] = kRaw + q * 32U;
    set_va_reg_sb(VA4, va);
    #pragma unroll
    for (uint32_t q = 0U; q < 8U; ++q) va[q] = kRaw + 256U + q * 32U;
    set_va_reg_sb(VA5, va);
    #pragma unroll
    for (uint32_t q = 0U; q < 4U; ++q) {
        va[2U * q]      = kB + q * 32U;
        va[2U * q + 1U] = kB + 256U + q * 32U;
    }
    set_va_reg_sb(VA6, va);
    #pragma unroll
    for (uint32_t q = 0U; q < 4U; ++q) {
        va[2U * q]      = kB + 128U + q * 32U;
        va[2U * q + 1U] = kB + 384U + q * 32U;
    }
    set_va_reg_sb(VA7, va);

    float cPos =  0.70710678118654752440f;
    float cNeg = -0.70710678118654752440f;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(a),        reinterpret_cast<__ubuf__ uint32_t*>(raw),
              reinterpret_cast<__ubuf__ uint32_t*>(raw), 2, 1, 1, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(a + 64U),  reinterpret_cast<__ubuf__ uint32_t*>(raw),
              reinterpret_cast<__ubuf__ uint32_t*>(raw), 2, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);

    #pragma unroll
    for (uint32_t pass = 0; pass < 2U; ++pass) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadd(t,      a, a + 32U, 2, 1, 1, 1, 8, 8, 8);
        vsub(t + 32, a, a + 32U, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(u,       t, t + 16U, 2, 1, 1, 1, 8, 8, 8);
        vsub(u + 128, t, t + 16U, 2, 1, 1, 1, 8, 8, 8);
        vadd(u + 32U, t +  40U, t + 104U, 1, 1, 2, 2, 8, 8, 8); // [s5, s7, x, x]
        vsub(u + 96U, t + 104U, t +  40U, 1, 1, 2, 2, 8, 8, 8); // [d5, d7, x, x]

        set_vector_mask(0ULL, 0xFFULL);
        vadd(b +  8U, t + 32U, t + 112U, 2, 1, 1, 1, 4, 0, 0);
        vsub(b + 72U, t + 96U, t +  48U, 2, 1, 1, 1, 4, 0, 0);
        vsub(b + 24U, t + 32U, t + 112U, 2, 1, 1, 1, 4, 0, 0);
        vadd(b + 88U, t + 96U, t +  48U, 2, 1, 1, 1, 4, 0, 0);
        pipe_barrier(PIPE_V);

        vadd(b,        u,        u +   8U, 2, 1, 1, 1, 8, 8, 8);
        vsub(b + 32U,  u,        u +   8U, 2, 1, 1, 1, 8, 8, 8);
        vadd(b +  16U, u + 128U, u + 200U, 1, 1, 1, 1, 8, 8, 8);
        vsub(b +  80U, u + 192U, u + 136U, 1, 1, 1, 1, 8, 8, 8);
        vsub(b +  48U, u + 128U, u + 200U, 1, 1, 1, 1, 8, 8, 8);
        vadd(b + 112U, u + 192U, u + 136U, 1, 1, 1, 1, 8, 8, 8);

        vadd(t,       u +  32U, u + 104U, 1, 1, 1, 1, 8, 8, 8); // tr0 = s5 + d7
        vadd(t +  8U, u +  96U, u +  40U, 1, 1, 1, 1, 8, 8, 8); // tr1 = d5 + s7
        vsub(t + 64U, u +  96U, u +  40U, 1, 1, 1, 1, 8, 8, 8); // ti0 = d5 - s7
        vsub(t + 72U, u + 104U, u +  32U, 1, 1, 1, 1, 8, 8, 8); // -ti1 = d7 - s5
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFULL);
        vaxpy(b +  8U, t, cPos, 2, 2, 1, 8, 8);
        vaxpy(b + 40U, t, cNeg, 2, 2, 1, 8, 8);
        pipe_barrier(PIPE_V);

        if (pass == 0U) {
            scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
            pipe_barrier(PIPE_V);
        } else {
            scatter_vnchwconv_b32(VA4, VA6, 1, 0, 0);
        }
    }

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(yGm, raw, 0, 1, 16, 0, 0);
}

// =========================================================================
// Case 3: [2, 4, 16], inv=true — AIC_ONLY grid=1 K=8 + X-first + hidden HF32
// =========================================================================
__aicore__ inline void RunC3_AicOnly_K8(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIV { return; }
    __gm__ float* xGm  = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm  = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* w1Gm = const_cast<__gm__ float*>(kC3_W1_K8.data);
    __gm__ half*  w2Gm = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kC3_W2.data));

    __cbuf__ float* l1X   = reinterpret_cast<__cbuf__ float*>(uintptr_t(0));
    __cbuf__ half*  l1AB  = reinterpret_cast<__cbuf__ half*>(uintptr_t(4096));

    __ca__ float* l0A_f32 = reinterpret_cast<__ca__ float*>(uintptr_t(0));
    __cb__ float* l0B_f32 = reinterpret_cast<__cb__ float*>(uintptr_t(0));
    __ca__ half*  l0A_f16 = reinterpret_cast<__ca__ half*>(uintptr_t(32768));
    __cb__ half*  l0B_f16 = reinterpret_cast<__cb__ half*>(uintptr_t(16384));
    __cc__ float* l0C0    = reinterpret_cast<__cc__ float*>(uintptr_t(0));
    __cc__ float* l0C1    = reinterpret_cast<__cc__ float*>(uintptr_t(16384));

    set_nd_para(1ULL);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X, xGm, 0, 1, 8, 32, 0, 32, 16, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_gm_to_ca(l0A_f32, w1Gm, 0, 2, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    load_gm_to_cb(l0B_f16, w2Gm, 0, 8, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);

    set_ctrl(sbitset1(get_ctrl(), 46)); // HF32 hidden behind MTE2
    set_fmatrix(1ULL | (16ULL << 16));

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    img2colv2_cbuf_to_cb(l0B_f32, l1X, 32, 8, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, 32);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C0, l0A_f32, l0B_f32, 32, 8, 32, 3, 0, 0, 1);
    copy_matrix_cc_to_cbuf(l1AB, l0C0, 0, 32, 32, 32, 32, 3, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);

    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(l0A_f16, l1AB, 0, 4, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0C1, l0A_f16, l0B_f16, 16, 64, 32, 3, 0, 0, 1);
    copy_matrix_cc_to_gm(yGm, l0C1, 0, 32, 8, 32, 16, 3, QuantMode_t::NoQuant, 0, false, true);
}

// =========================================================================
// Case 4: [4, 16, 32], inv=true — AIC_ONLY grid=2 (overlapped Pass 1+2 + unit_flag=3!)
// =========================================================================
__aicore__ inline void RunC4_AicOnly_Grid2(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIV { return; }
    uint32_t bid = get_block_idx();
    __gm__ float* xGm0 = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(bid * 2U) * 1024ULL;
    __gm__ float* xGm1 = xGm0 + 1024U;
    __gm__ float* yGm0 = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(bid * 2U) * 1024ULL;
    __gm__ float* yGm1 = yGm0 + 1024U;
    __gm__ float* w1Gm = const_cast<__gm__ float*>(kC4_W1.data);
    __gm__ half*  w2Gm = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kC4_W2.data));

    __cbuf__ float* l1X0   = reinterpret_cast<__cbuf__ float*>(uintptr_t(0));
    __cbuf__ float* l1X1   = reinterpret_cast<__cbuf__ float*>(uintptr_t(4096));
    __cbuf__ half*  l1AB0  = reinterpret_cast<__cbuf__ half*>(uintptr_t(8192));
    __cbuf__ half*  l1AB1  = reinterpret_cast<__cbuf__ half*>(uintptr_t(12288));

    __ca__ float* l0A_W1   = reinterpret_cast<__ca__ float*>(uintptr_t(0));
    __ca__ half*  l0A_AB1  = reinterpret_cast<__ca__ half*>(uintptr_t(4096));
    __ca__ half*  l0A_AB0  = reinterpret_cast<__ca__ half*>(uintptr_t(32768));

    __cb__ float* l0B_X0   = reinterpret_cast<__cb__ float*>(uintptr_t(0));
    __cb__ float* l0B_X1   = reinterpret_cast<__cb__ float*>(uintptr_t(4096));
    __cb__ half*  l0B_W2   = reinterpret_cast<__cb__ half*>(uintptr_t(16384));

    __cc__ float* l0C0     = reinterpret_cast<__cc__ float*>(uintptr_t(0));
    __cc__ float* l0C1     = reinterpret_cast<__cc__ float*>(uintptr_t(8192));
    __cc__ float* l0CY0    = reinterpret_cast<__cc__ float*>(uintptr_t(16384));
    __cc__ float* l0CY1    = reinterpret_cast<__cc__ float*>(uintptr_t(24576));

    set_nd_para(1ULL);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X0, xGm0, 0, 1, 16, 64, 0, 64, 16, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_gm_to_ca(l0A_W1, w1Gm, 0, 4, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X1, xGm1, 0, 1, 16, 64, 0, 64, 16, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    load_gm_to_cb(l0B_W2, w2Gm, 0, 32, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);

    set_ctrl(sbitset1(get_ctrl(), 46)); // HF32 hidden behind MTE2
    set_fmatrix(1ULL | (16ULL << 16));  // fmatrix after MTE2

    // Batch 0 Pass 1 (single-Fixpipe + unit_flag=3!)
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    img2colv2_cbuf_to_cb(l0B_X0, l1X0, 64, 16, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, 64);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C0, l0A_W1, l0B_X0, 32, 16, 64, 3, 0, 0, 1);
    copy_matrix_cc_to_cbuf(l1AB0, l0C0, 0, 64, 32, 32, 32, 3, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);

    // Batch 1 Pass 1 overlapped with Batch 0 L0C->L1
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    img2colv2_cbuf_to_cb(l0B_X1, l1X1, 64, 16, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, 64);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0C1, l0A_W1, l0B_X1, 32, 16, 64, 3, 0, 0, 1);
    copy_matrix_cc_to_cbuf(l1AB1, l0C1, 0, 64, 32, 32, 32, 3, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);

    // Batch 0 Pass 2 (unit_flag=3 direct M->FIX handoff!)
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(l0A_AB0, l1AB0, 0, 8, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    mad(l0CY0, l0A_AB0, l0B_W2, 16, 128, 64, 3, 0, 0, 1);
    copy_matrix_cc_to_gm(yGm0, l0CY0, 0, 64, 16, 64, 16, 3, QuantMode_t::NoQuant, 0, false, true);

    // Batch 1 Pass 2 (unit_flag=3 direct M->FIX handoff!)
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
    load_cbuf_to_ca(l0A_AB1, l1AB1, 0, 8, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    mad(l0CY1, l0A_AB1, l0B_W2, 16, 128, 64, 3, 0, 0, 1);
    copy_matrix_cc_to_gm(yGm1, l0CY1, 0, 64, 16, 64, 16, 3, QuantMode_t::NoQuant, 0, false, true);
}

// =========================================================================
// Case 5: [8, 32, 32], inv=false — ZERO-BOUNCE AIC_ONLY + merged L0A/W2 MTE2 (grid=8)
// =========================================================================
__aicore__ inline void RunC5_AicOnly_ZeroBounce(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIV { return; }
    uint32_t bid = get_block_idx();
    __gm__ float* xGm      = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(bid) * 2048ULL;
    __gm__ float* yGm      = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(bid) * 2048ULL;
    __gm__ float* l0aAllGm = const_cast<__gm__ float*>(kC5_L0A_All.c);
    __gm__ half*  w2HiLoGm = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kC5_W2_HiLo.hi));

    __cbuf__ float* l1X   = reinterpret_cast<__cbuf__ float*>(uintptr_t(0));
    __cbuf__ half*  l1AHi = reinterpret_cast<__cbuf__ half*>(uintptr_t(8192));
    __cbuf__ half*  l1BHi = reinterpret_cast<__cbuf__ half*>(uintptr_t(12288));
    __cbuf__ half*  l1ALo = reinterpret_cast<__cbuf__ half*>(uintptr_t(16384));
    __cbuf__ half*  l1BLo = reinterpret_cast<__cbuf__ half*>(uintptr_t(20480));

    __ca__ float* l0AC    = reinterpret_cast<__ca__ float*>(uintptr_t(0));
    __ca__ float* l0AS    = reinterpret_cast<__ca__ float*>(uintptr_t(4096));
    __ca__ half*  l0ANegI = reinterpret_cast<__ca__ half*>(uintptr_t(8192));
    __ca__ half*  l0A_Lo  = reinterpret_cast<__ca__ half*>(uintptr_t(16384));      // Bank 0
    __ca__ half*  l0A_Hi  = reinterpret_cast<__ca__ half*>(uintptr_t(32768));      // Bank 1

    __cb__ float* l0BX    = reinterpret_cast<__cb__ float*>(uintptr_t(0));
    __cb__ half*  l0BAHi  = reinterpret_cast<__cb__ half*>(uintptr_t(8192));
    __cb__ half*  l0BBHi  = reinterpret_cast<__cb__ half*>(uintptr_t(12288));
    __cb__ half*  l0BW2Hi = reinterpret_cast<__cb__ half*>(uintptr_t(16384));
    __cb__ half*  l0BW2Lo = reinterpret_cast<__cb__ half*>(uintptr_t(32768));

    __cc__ float* l0CA    = reinterpret_cast<__cc__ float*>(uintptr_t(0));
    __cc__ float* l0CB    = reinterpret_cast<__cc__ float*>(uintptr_t(16384));
    __cc__ float* l0CY    = reinterpret_cast<__cc__ float*>(uintptr_t(32768));

    set_nd_para(1ULL);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X, xGm, 0, 1, 32, 64, 0, 64, 32, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_gm_to_ca(l0AC, l0aAllGm, 0, 8, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    load_gm_to_ca(l0AS, l0aAllGm + 1024U, 0, 12, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    load_gm_to_cb(l0BW2Hi, w2HiLoGm, 0, 64, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID2);

    set_ctrl(sbitset0(get_ctrl(), 46));
    set_fmatrix(1ULL | (32ULL << 16));

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    img2colv2_cbuf_to_cb(l0BX, l1X, 64, 32, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, 64);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    // Pair 1: A = C*X -> FIX(l1AHi) via unit_flag=3
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0CA, l0AC, l0BX, 32, 32, 64, 3, 0, 0, 1);
    copy_matrix_cc_to_cbuf(l1AHi, l0CA, 0, 64, 32, 32, 32, 3, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);

    // Pair 2: B = S*X -> FIX(l1BHi) via unit_flag=3
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    mad(l0CB, l0AS, l0BX, 32, 32, 64, 3, 0, 0, 1);
    copy_matrix_cc_to_cbuf(l1BHi, l0CB, 0, 64, 32, 32, 32, 3, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);

    // Pair 3: load l0BAHi -> A residual MAD -> FIX(l1ALo); hoist l0A_Hi(A) behind l1BHi FIX!
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_cb(l0BAHi,        l1AHi,        0, 4, 2, 0, 0, 1, inc);
    load_cbuf_to_cb(l0BAHi + 1024, l1AHi + 256U, 0, 4, 2, 0, 0, 1, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    load_cbuf_to_ca(l0A_Hi,        l1AHi,        0, 4, 2, 0, 0, 0, inc);
    load_cbuf_to_ca(l0A_Hi + 2048, l1AHi + 256U, 0, 4, 2, 0, 0, 0, inc);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0CA, l0ANegI, l0BAHi, 32, 32, 64, 3, 0, 0, 0);
    copy_matrix_cc_to_cbuf(l1ALo, l0CA, 0, 64, 32, 32, 32, 3, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);

    // Pair 4: load l0BBHi -> B residual MAD -> FIX(l1BLo); finish l0A_Hi(B) immediately!
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
    load_cbuf_to_cb(l0BBHi,        l1BHi,        0, 4, 2, 0, 0, 1, inc);
    load_cbuf_to_cb(l0BBHi + 1024, l1BHi + 256U, 0, 4, 2, 0, 0, 1, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    load_cbuf_to_ca(l0A_Hi + 1024, l1BHi,        0, 4, 2, 0, 0, 0, inc);
    load_cbuf_to_ca(l0A_Hi + 3072, l1BHi + 256U, 0, 4, 2, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    mad(l0CB, l0ANegI, l0BBHi, 32, 32, 64, 3, 0, 0, 0);
    copy_matrix_cc_to_cbuf(l1BLo, l0CB, 0, 64, 32, 32, 32, 3, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID3);

    // Launch Pass 2 Hi MADs -> overlaps with l0A_Lo MTE1 load!
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    mad(l0CY, l0A_Hi, l0BW2Hi, 32, 128, 64, 0, 0, 0, 1);
    mad(l0CY, l0A_Hi, l0BW2Lo, 32, 128, 64, 0, 0, 0, 0);

    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
    load_cbuf_to_ca(l0A_Lo,        l1ALo,        0, 4, 2, 0, 0, 0, inc);
    load_cbuf_to_ca(l0A_Lo + 2048, l1ALo + 256U, 0, 4, 2, 0, 0, 0, inc);
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID3);
    load_cbuf_to_ca(l0A_Lo + 1024, l1BLo,        0, 4, 2, 0, 0, 0, inc);
    load_cbuf_to_ca(l0A_Lo + 3072, l1BLo + 256U, 0, 4, 2, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    // Pair 5: Pass 2 Lo MAD -> FIX(yGm) via unit_flag=3!
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    mad(l0CY, l0A_Lo, l0BW2Hi, 32, 128, 64, 3, 0, 0, 0);
    copy_matrix_cc_to_gm(yGm, l0CY, 0, 64, 32, 64, 32, 3, QuantMode_t::NoQuant, 0, false, true);
}

} // namespace ft2d_opt


namespace ft2d_mix_j16 {
using namespace AscendC;

constexpr ft2d_opt::F16Tbl<256> make_j16() {
    ft2d_opt::F16Tbl<256> t{};
    for (uint32_t q = 0; q < 8U; ++q) {
        t.data[(2U * q) * 16U + (2U * q + 1U)] = 0xBC00u;
        t.data[(2U * q + 1U) * 16U + (2U * q)] = 0x3C00u;
    }
    return t;
}

template <uint32_t N_DIM>
constexpr ft2d_opt::F16Tbl<2U * N_DIM * N_DIM> make_wn_f16() {
    ft2d_opt::F16Tbl<2U * N_DIM * N_DIM> t{};
    uint16_t lutC[N_DIM]{}, lutS[N_DIM]{};
    constexpr double s2 = 16.0 / (static_cast<double>(N_DIM) * 128.0);
    for (uint32_t i = 0; i < N_DIM; ++i) {
        double ang = ft2d_opt::kTwoPi * static_cast<double>(i) / static_cast<double>(N_DIM);
        lutC[i] = ft2d_opt::d_to_f16_bits(ft2d_opt::c_cos(ang) * s2);
        lutS[i] = ft2d_opt::d_to_f16_bits(ft2d_opt::c_sin(ang) * s2);
    }
    uint32_t idx = 0;
    for (uint32_t isIm = 0; isIm < 2U; ++isIm) {
        for (uint32_t m1 = 0; m1 < N_DIM / 16U; ++m1) {
            for (uint32_t k1 = 0; k1 < N_DIM / 16U; ++k1) {
                for (uint32_t m0 = 0; m0 < 16U; ++m0) {
                    uint32_t p = m1 * 16U + m0;
                    for (uint32_t k0 = 0; k0 < 16U; ++k0) {
                        uint32_t n = k1 * 16U + k0;
                        uint32_t a = (p * n) & (N_DIM - 1U);
                        t.data[idx++] = isIm ? lutS[a] : lutC[a];
                    }
                }
            }
        }
    }
    return t;
}

} // namespace ft2d_mix_j16

namespace ft2d_aic_c67 {
using namespace AscendC;

template <uint32_t SLICES>
constexpr ft2d_opt::F32Tbl<65536> make_m1_128_f32() {
    ft2d_opt::F32Tbl<65536> t{};
    float lutC[128]{}, lutS[128]{};
    constexpr double s1 = 1.0 / 16.0;
    for (int i = 0; i < 128; ++i) {
        double ang = ft2d_opt::kTwoPi * static_cast<double>(i) / 128.0;
        lutC[i] = static_cast<float>(ft2d_opt::c_cos(ang) * s1);
        lutS[i] = static_cast<float>(ft2d_opt::c_sin(ang) * s1);
    }
    constexpr uint32_t M_COLS = 256U / SLICES;
    constexpr uint32_t N_FRACS = M_COLS / 16U;
    uint32_t idx = 0;
    for (uint32_t sl = 0; sl < SLICES; ++sl) {
        uint32_t c0 = sl * M_COLS;
        for (uint32_t kt = 0; kt < 4U; ++kt) {
            uint32_t r0 = kt * 64U;
            for (uint32_t k1 = 0; k1 < 8U; ++k1) {
                for (uint32_t n1 = 0; n1 < N_FRACS; ++n1) {
                    for (uint32_t n0 = 0; n0 < 16U; ++n0) {
                        uint32_t c = c0 + n1 * 16U + n0;
                        uint32_t m = c >> 1;
                        uint32_t co = c & 1U;
                        for (uint32_t k0 = 0; k0 < 8U; ++k0) {
                            uint32_t r = r0 + k1 * 8U + k0;
                            uint32_t k = r >> 1;
                            uint32_t ro = r & 1U;
                            uint32_t a = (k * m) & 127U;
                            float v = 0.0f;
                            if (ro == 0U && co == 0U) v = lutC[a];
                            else if (ro == 1U && co == 0U) v = -lutS[a];
                            else if (ro == 0U && co == 1U) v = lutS[a];
                            else v = lutC[a];
                            t.data[idx++] = v;
                        }
                    }
                }
            }
        }
    }
    return t;
}

// Order A tables: FP16 M1_128 [256, 256] (128KB, shared by C6 & C7) + FP32 W64/W128 L0A tables
constexpr ft2d_opt::F16Tbl<65536> make_m1_128_f16() {
    ft2d_opt::F16Tbl<65536> t{};
    uint16_t lutC[128]{}, lutS[128]{}, lutNS[128]{};
    constexpr double s2 = 1.0 / 1024.0;
    for (int i = 0; i < 128; ++i) {
        double ang = ft2d_opt::kTwoPi * static_cast<double>(i) / 128.0;
        double c = ft2d_opt::c_cos(ang) * s2;
        double s = ft2d_opt::c_sin(ang) * s2;
        lutC[i]  = ft2d_opt::d_to_f16_bits(c);
        lutS[i]  = ft2d_opt::d_to_f16_bits(s);
        lutNS[i] = ft2d_opt::d_to_f16_bits(-s);
    }
    uint32_t idx = 0;
    for (uint32_t ns = 0; ns < 2U; ++ns) {
        for (uint32_t kt = 0; kt < 4U; ++kt) {
            uint32_t r0 = kt * 64U;
            for (uint32_t k1 = 0; k1 < 4U; ++k1) {
                for (uint32_t n1 = ns * 8U; n1 < (ns + 1U) * 8U; ++n1) {
                    for (uint32_t n0 = 0; n0 < 16U; ++n0) {
                        uint32_t c = n1 * 16U + n0;
                        uint32_t m = c >> 1;
                        uint32_t co = c & 1U;
                        for (uint32_t k0 = 0; k0 < 16U; ++k0) {
                            uint32_t r = r0 + k1 * 16U + k0;
                            uint32_t k = r >> 1;
                            uint32_t ro = r & 1U;
                            uint32_t a = (k * m) & 127U;
                            uint16_t v = 0;
                            if (ro == 0U && co == 0U) v = lutC[a];
                            else if (ro == 1U && co == 0U) v = lutNS[a];
                            else if (ro == 0U && co == 1U) v = lutS[a];
                            else v = lutC[a];
                            t.data[idx++] = v;
                        }
                    }
                }
            }
        }
    }
    return t;
}

template <uint32_t N_DIM, uint32_t SLICE_ROWS = 32U>
constexpr ft2d_opt::F32Tbl<2U * N_DIM * N_DIM> make_wn_f32_l0a() {
    ft2d_opt::F32Tbl<2U * N_DIM * N_DIM> t{};
    float lutC[N_DIM]{}, lutS[N_DIM]{};
    constexpr double s1 = (N_DIM == 64U) ? (1.0 / 8.0) : (1.0 / 16.0);
    for (uint32_t i = 0; i < N_DIM; ++i) {
        double ang = ft2d_opt::kTwoPi * static_cast<double>(i) / static_cast<double>(N_DIM);
        lutC[i] = static_cast<float>(ft2d_opt::c_cos(ang) * s1);
        lutS[i] = static_cast<float>(ft2d_opt::c_sin(ang) * s1);
    }
    constexpr uint32_t ROW_SLICES = N_DIM / SLICE_ROWS;
    constexpr uint32_t K_TILES = N_DIM / 64U;
    constexpr uint32_t M1_CNT = SLICE_ROWS / 16U;
    uint32_t idx = 0;
    for (uint32_t sl = 0; sl < ROW_SLICES; ++sl) {
        uint32_t pBase = sl * SLICE_ROWS;
        for (uint32_t kt = 0; kt < K_TILES; ++kt) {
            uint32_t nBase = kt * 64U;
            // Store S_N (Im) first, then C_N (Re), each [SLICE_ROWS, 64] FP32 in zZ L0A layout
            for (uint32_t isRe = 0; isRe < 2U; ++isRe) {
                for (uint32_t m1 = 0; m1 < M1_CNT; ++m1) {
                    for (uint32_t k1 = 0; k1 < 8U; ++k1) {
                        for (uint32_t m0 = 0; m0 < 16U; ++m0) {
                            uint32_t p = pBase + m1 * 16U + m0;
                            for (uint32_t k0 = 0; k0 < 8U; ++k0) {
                                uint32_t n = nBase + k1 * 8U + k0;
                                uint32_t a = (p * n) & (N_DIM - 1U);
                                t.data[idx++] = isRe ? lutC[a] : lutS[a];
                            }
                        }
                    }
                }
            }
        }
    }
    return t;
}

// C6/C7/C9 Forced odd-4KB-page constant wrappers (independent constexpr eval, zero .data.rel.ro)
// alignas(8192) + 4KB pad guarantees .tbl always lands on an odd 4KB page (addr & 0x1000 == 0x1000).
template <typename T, size_t ALIGN, size_t PAD_4K>
struct alignas(ALIGN) ForcedAlignedTbl {
    uint8_t pad[PAD_4K * 4096];
    alignas(4096) T tbl;
};

template <size_t ALIGN, size_t PAD_4K, typename T>
constexpr ForcedAlignedTbl<T, ALIGN, PAD_4K> wrap_aligned(const T& v) {
    return ForcedAlignedTbl<T, ALIGN, PAD_4K>{{}, v};
}

__gm__ static constexpr auto kM1_128_f16_w = wrap_aligned<32768, 3>(make_m1_128_f16());
__gm__ static constexpr auto kW64_f32_w    = wrap_aligned<8192, 1>(make_wn_f32_l0a<64U, 64U>());
__gm__ static constexpr auto kW128_f32_w   = wrap_aligned<8192, 1>(make_wn_f32_l0a<128U, 64U>());
__gm__ static constexpr auto kM1_128_w     = wrap_aligned<8192, 1>(make_m1_128_f32<2U>());
__gm__ static constexpr auto kWN128_w      = wrap_aligned<8192, 1>(ft2d_mix_j16::make_wn_f16<128U>());
alignas(4096) __gm__ static constexpr auto kJ16_c67 = ft2d_mix_j16::make_j16();

// C7 (Key 5, grid=8): Order A (1 batch/core) + Half-Tile Pipelined l1B/J16/l1V + Split-N Early-FixPipe!
__aicore__ inline void RunC7_OrderA_Grid16(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIV { return; }
    uint32_t b = get_block_idx();

    __gm__ float* xGm  = reinterpret_cast<__gm__ float*>(reinterpret_cast<uintptr_t>(x) + 0x100000000000ULL)
                         + static_cast<uint64_t>(b) * 16384ULL; // 1 batch/core: bypass L2 so X never evicts M1/W64!
    __gm__ float* yGm  = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(b) * 16384ULL;
    __gm__ float* wGm  = const_cast<__gm__ float*>(kW64_f32_w.tbl.data);
    __gm__ half*  m1Gm = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kM1_128_f16_w.tbl.data));
    __gm__ half*  jGm  = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kJ16_c67.data));

    __cbuf__ float* l1X0  = reinterpret_cast<__cbuf__ float*>(uintptr_t(0));       // 32K
    __cbuf__ float* l1X1  = reinterpret_cast<__cbuf__ float*>(uintptr_t(32768));   // 32K
    __cbuf__ half*  l1M1R = reinterpret_cast<__cbuf__ half*>(uintptr_t(65536));    // 64K (M1_right[0..3])
    __cbuf__ half*  l1B   = reinterpret_cast<__cbuf__ half*>(uintptr_t(131072));   // 32K
    __cbuf__ half*  l1V   = reinterpret_cast<__cbuf__ half*>(uintptr_t(163840));   // 32K

    __ca__ float* l0AS0   = reinterpret_cast<__ca__ float*>(uintptr_t(0));         // 16K (S64 [64,64])
    __ca__ float* l0AC0   = reinterpret_cast<__ca__ float*>(uintptr_t(16384));     // 16K (C64 [64,64])
    __cb__ float* l0B0_f  = reinterpret_cast<__cb__ float*>(uintptr_t(0));         // 32K (X[:, 0..127])
    __cb__ float* l0B1_f  = reinterpret_cast<__cb__ float*>(uintptr_t(32768));     // 32K (X[:, 128..255])

    __ca__ half*  l0A_h   = reinterpret_cast<__ca__ half*>(uintptr_t(32768));      // 32K (l1B for J16, then all 4 kt of l1V)
    __cb__ half*  l0B0_h  = reinterpret_cast<__cb__ half*>(uintptr_t(0));          // J16 (512B), then M1_L[2..3], M1_R[2..3]
    __cb__ half*  l0B1_h  = reinterpret_cast<__cb__ half*>(uintptr_t(32768));      // M1_L[0..1], M1_R[0..1]

    __cc__ float* l0C0    = reinterpret_cast<__cc__ float*>(uintptr_t(0));         // 64K (A -> A+iB -> l1V, then Y_right!)
    __cc__ float* l0C1    = reinterpret_cast<__cc__ float*>(uintptr_t(65536));     // 64K (B -> l1B, then Y_left!)

    set_nd_para(1ULL);

    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X0, xGm, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_gm_to_ca(l0AS0, wGm, 0, 32, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    load_gm_to_ca(l0AC0, wGm + 4096U, 0, 32, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID3);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X1, xGm + 128U, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    set_ctrl(sbitset1(get_ctrl(), 46)); // Enable HF32

    // Pass 1 (HF32): Half-tile pipeline! Drain l1B_L immediately while C64@X0 and S64@X1 run!
    set_fmatrix_b(64U | (1U << 16));
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    img2colv2_cbuf_to_cb(l0B0_f, l1X0, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    img2colv2_cbuf_to_cb(l0B1_f, l1X1, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C1, l0AS0, l0B0_f, 64, 64, 128, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    copy_matrix_cc_to_cbuf(l1B, l0C1, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0); // l1B_L ready early!

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID3);
    mad(l0C0, l0AC0, l0B0_f, 64, 64, 128, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    load_gm_to_cb(l0B0_h, jGm, 0, 1, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0C1 + 8192U, l0AS0, l0B1_f, 64, 64, 128, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    copy_matrix_cc_to_cbuf(l1B + 8192U, l0C1 + 8192U, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2); // l1B_R ready!
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);    // l0C1 free for Y_left!

    mad(l0C0 + 8192U, l0AC0, l0B1_f, 64, 64, 128, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID1);
    load_gm_to_cb(l0B1_h, m1Gm, 0, 64, 1, 0, 0, inc); // M1_left[kt=0..1] (32KB)
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);

    set_ctrl(sbitset0(get_ctrl(), 46)); // Reset HF32

    // Step 1.5 Left (FP16): release l0A_h[0..8191] right after J16_L!
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(l0A_h, l1B, 0, 32, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C0, l0A_h, l0B0_h, 512, 16, 16, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // l0A_h[0..8191] free early for l1V_L!
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    copy_matrix_cc_to_cbuf(l1V, l0C0, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1); // l1V_L (kt=0..1) ready early!

    // Step 1.5 Right (FP16): overlap FIX(l1V_R) with Step 2A kt=0..1!
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
    load_cbuf_to_ca(l0A_h + 8192U, l1B + 8192U, 0, 32, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0C0 + 8192U, l0A_h + 8192U, l0B0_h, 512, 16, 16, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // l0A_h[8192..16383] free for l1V_R!
    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    copy_matrix_cc_to_cbuf(l1V + 8192U, l0C0 + 8192U, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID3); // l1V_R (kt=2..3) ready!
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);    // l0C0 free for Y_right!

    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    load_gm_to_cb(l0B0_h, m1Gm + 16384U, 0, 64, 1, 0, 0, inc); // M1_left[kt=2..3] (32KB)
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    copy_gm_to_cbuf(l1M1R,          m1Gm + 32768U, 0, 1, 1024, 0, 0, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    copy_gm_to_cbuf(l1M1R + 16384U, m1Gm + 49152U, 0, 1, 1024, 0, 0, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    // Step 2A: Y_left [64, 128] -> l0C1 -> EARLY FixPipe to GM
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
    #pragma unroll
    for (uint32_t kt = 0U; kt < 2U; ++kt) {
        #pragma unroll
        for (uint32_t m1 = 0U; m1 < 4U; ++m1) {
            load_cbuf_to_ca(l0A_h + kt * 4096U + m1 * 1024U, l1V + kt * 4096U + m1 * 256U, 0, 4, 4, 0, 0, 0, inc);
        }
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    mad(l0C1, l0A_h,         l0B1_h,         64, 64, 128, 0, 0, 0, 1);
    mad(l0C1, l0A_h + 4096U, l0B1_h + 8192U, 64, 64, 128, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // l0B1_h free for M1_right[0..1]

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID3);
    #pragma unroll
    for (uint32_t kt = 2U; kt < 4U; ++kt) {
        #pragma unroll
        for (uint32_t m1 = 0U; m1 < 4U; ++m1) {
            load_cbuf_to_ca(l0A_h + kt * 4096U + m1 * 1024U, l1V + kt * 4096U + m1 * 256U, 0, 4, 4, 0, 0, 0, inc);
        }
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    mad(l0C1, l0A_h + 8192U,  l0B0_h,         64, 64, 128, 0, 0, 0, 0);
    mad(l0C1, l0A_h + 12288U, l0B0_h + 8192U, 64, 64, 128, 3, 0, 0, 0);
    copy_matrix_cc_to_gm(yGm, l0C1, 0, 128, 64, 256, 64, 3, QuantMode_t::NoQuant, 0, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); // l0B0_h free for M1_right[2..3]

    // Step 2B: Stream M1_right from L1 -> L0B while Y_left FixPipe drains!
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    load_cbuf_to_cb(l0B1_h, l1M1R, 0, 64, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    mad(l0C0, l0A_h,         l0B1_h,         64, 64, 128, 0, 0, 0, 1);
    mad(l0C0, l0A_h + 4096U, l0B1_h + 8192U, 64, 64, 128, 0, 0, 0, 0);

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    load_cbuf_to_cb(l0B0_h, l1M1R + 16384U, 0, 64, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    mad(l0C0, l0A_h + 8192U,  l0B0_h,         64, 64, 128, 0, 0, 0, 0);
    mad(l0C0, l0A_h + 12288U, l0B0_h + 8192U, 64, 64, 128, 3, 0, 0, 0);
    copy_matrix_cc_to_gm(yGm + 128U, l0C0, 0, 128, 64, 256, 64, 3, QuantMode_t::NoQuant, 0, false, true);
}

// C6 (Key 5, grid=8): Order A (2 cores/batch, 64 rows/core) + Half-Tile Pipelined l1B/J16/l1V + Split-N Early-FixPipe!
__aicore__ inline void RunC6_AicOnly_8(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIV { return; }
    uint32_t cid = get_block_idx();
    uint32_t b = cid >> 1;
    uint32_t s = cid & 1U;

    __gm__ float* xGm  = reinterpret_cast<__gm__ float*>(x) + static_cast<uint64_t>(b) * 32768ULL; // Shared by 2 cores in L2!
    __gm__ float* yGm  = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(b) * 32768ULL
                         + static_cast<uint64_t>(s) * 16384ULL;
    __gm__ float* wGm  = const_cast<__gm__ float*>(kW128_f32_w.tbl.data) + static_cast<uint64_t>(s) * 16384ULL;
    __gm__ half*  m1Gm = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kM1_128_f16_w.tbl.data));
    __gm__ half*  jGm  = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kJ16_c67.data));

    __cbuf__ float* l1X0_L = reinterpret_cast<__cbuf__ float*>(uintptr_t(0));       // 32K
    __cbuf__ float* l1X0_R = reinterpret_cast<__cbuf__ float*>(uintptr_t(32768));   // 32K
    __cbuf__ float* l1X1_L = reinterpret_cast<__cbuf__ float*>(uintptr_t(65536));   // 32K
    __cbuf__ float* l1X1_R = reinterpret_cast<__cbuf__ float*>(uintptr_t(98304));   // 32K
    __cbuf__ half*  l1B    = reinterpret_cast<__cbuf__ half*>(uintptr_t(131072));   // 32K
    __cbuf__ half*  l1V    = reinterpret_cast<__cbuf__ half*>(uintptr_t(163840));   // 32K
    __cbuf__ half*  l1M1R  = reinterpret_cast<__cbuf__ half*>(uintptr_t(196608));   // 64K (M1_right[0..3]!)

    __ca__ float* l0AS0    = reinterpret_cast<__ca__ float*>(uintptr_t(0));         // 16K (S128 kt=0)
    __ca__ float* l0AC0    = reinterpret_cast<__ca__ float*>(uintptr_t(16384));     // 16K (C128 kt=0)
    __ca__ float* l0AS1    = reinterpret_cast<__ca__ float*>(uintptr_t(32768));     // 16K (S128 kt=1)
    __ca__ float* l0AC1    = reinterpret_cast<__ca__ float*>(uintptr_t(49152));     // 16K (C128 kt=1)
    __cb__ float* l0B0_f   = reinterpret_cast<__cb__ float*>(uintptr_t(0));         // 32K
    __cb__ float* l0B1_f   = reinterpret_cast<__cb__ float*>(uintptr_t(32768));     // 32K

    __ca__ half*  l0A_h    = reinterpret_cast<__ca__ half*>(uintptr_t(0));          // 32K (reuses l0AS0/l0AC0 after kt=0!)
    __cb__ half*  l0B0_h   = reinterpret_cast<__cb__ half*>(uintptr_t(0));          // J16, then M1_L[2..3], M1_R[2..3]
    __cb__ half*  l0B1_h   = reinterpret_cast<__cb__ half*>(uintptr_t(32768));      // M1_L[0..1], M1_R[0..1]

    __cc__ float* l0C0     = reinterpret_cast<__cc__ float*>(uintptr_t(0));         // 64K (A -> A+iB -> l1V, then Y_right!)
    __cc__ float* l0C1     = reinterpret_cast<__cc__ float*>(uintptr_t(65536));     // 64K (B -> l1B, then Y_left!)

    set_nd_para(1ULL);

    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X0_L, xGm, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_gm_to_ca(l0AS0, wGm, 0, 32, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    load_gm_to_ca(l0AC0, wGm + 4096U, 0, 32, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X0_R, xGm + 128U, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X1_L, xGm + 16384U, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    load_gm_to_ca(l0AS1, wGm + 8192U, 0, 32, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID4);
    load_gm_to_ca(l0AC1, wGm + 12288U, 0, 32, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID5);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X1_R, xGm + 16512U, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    set_ctrl(sbitset1(get_ctrl(), 46)); // Enable HF32
    set_fmatrix_b(64U | (1U << 16));

    // Pass 1 kt=0 (HF32): init l0C1, l0C0
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    img2colv2_cbuf_to_cb(l0B0_f, l1X0_L, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    img2colv2_cbuf_to_cb(l0B1_f, l1X0_R, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C1, l0AS0, l0B0_f, 64, 64, 128, 0, 0, 0, 1);
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    mad(l0C0, l0AC0, l0B0_f, 64, 64, 128, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // l0B0_f free for X1_L

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0C1 + 8192U, l0AS0, l0B1_f, 64, 64, 128, 0, 0, 0, 1);
    mad(l0C0 + 8192U, l0AC0, l0B1_f, 64, 64, 128, 0, 0, 0, 1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // l0B1_f free for X1_R, l0AS0/l0AC0 free for l0A_h!

    // Pass 1 kt=1 (HF32): Half-tile pipeline! Drain l1B_L immediately after S128@X1_L!
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    img2colv2_cbuf_to_cb(l0B0_f, l1X1_L, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    img2colv2_cbuf_to_cb(l0B1_f, l1X1_R, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C1, l0AS1, l0B0_f, 64, 64, 128, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    copy_matrix_cc_to_cbuf(l1B, l0C1, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0); // l1B_L ready early!

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID5);
    mad(l0C0, l0AC1, l0B0_f, 64, 64, 128, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    load_gm_to_cb(l0B0_h, jGm, 0, 1, 1, 0, 0, inc);
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0C1 + 8192U, l0AS1, l0B1_f, 64, 64, 128, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    copy_matrix_cc_to_cbuf(l1B + 8192U, l0C1 + 8192U, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2); // l1B_R ready!
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);    // l0C1 free for Y_left!

    mad(l0C0 + 8192U, l0AC1, l0B1_f, 64, 64, 128, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID1);
    load_gm_to_cb(l0B1_h, m1Gm, 0, 64, 1, 0, 0, inc); // M1_left[kt=0..1] (32KB)
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);

    set_ctrl(sbitset0(get_ctrl(), 46)); // Reset HF32

    // Step 1.5 Left (FP16): release l0A_h[0..8191] right after J16_L!
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(l0A_h, l1B, 0, 32, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0C0, l0A_h, l0B0_h, 512, 16, 16, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // l0A_h[0..8191] free early for l1V_L!
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    copy_matrix_cc_to_cbuf(l1V, l0C0, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1); // l1V_L (kt=0..1) ready early!

    // Step 1.5 Right (FP16): overlap FIX(l1V_R) with Step 2A kt=0..1!
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
    load_cbuf_to_ca(l0A_h + 8192U, l1B + 8192U, 0, 32, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0C0 + 8192U, l0A_h + 8192U, l0B0_h, 512, 16, 16, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // l0A_h[8192..16383] free for l1V_R!
    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    copy_matrix_cc_to_cbuf(l1V + 8192U, l0C0 + 8192U, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID3); // l1V_R (kt=2..3) ready!
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);    // l0C0 free for Y_right!

    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    load_gm_to_cb(l0B0_h, m1Gm + 16384U, 0, 64, 1, 0, 0, inc); // M1_left[kt=2..3] (32KB)
    set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    copy_gm_to_cbuf(l1M1R,          m1Gm + 32768U, 0, 1, 1024, 0, 0, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    copy_gm_to_cbuf(l1M1R + 16384U, m1Gm + 49152U, 0, 1, 1024, 0, 0, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

    // Step 2A: Y_left [64, 128] -> l0C1 -> EARLY FixPipe to GM while MTE1+Cube compute Y_right!
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
    #pragma unroll
    for (uint32_t kt = 0U; kt < 2U; ++kt) {
        #pragma unroll
        for (uint32_t m1 = 0U; m1 < 4U; ++m1) {
            load_cbuf_to_ca(l0A_h + kt * 4096U + m1 * 1024U, l1V + kt * 4096U + m1 * 256U, 0, 4, 4, 0, 0, 0, inc);
        }
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    mad(l0C1, l0A_h,         l0B1_h,         64, 64, 128, 0, 0, 0, 1);
    mad(l0C1, l0A_h + 4096U, l0B1_h + 8192U, 64, 64, 128, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // l0B1_h free for M1_right[0..1] from L1!

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID3);
    #pragma unroll
    for (uint32_t kt = 2U; kt < 4U; ++kt) {
        #pragma unroll
        for (uint32_t m1 = 0U; m1 < 4U; ++m1) {
            load_cbuf_to_ca(l0A_h + kt * 4096U + m1 * 1024U, l1V + kt * 4096U + m1 * 256U, 0, 4, 4, 0, 0, 0, inc);
        }
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
    mad(l0C1, l0A_h + 8192U,  l0B0_h,         64, 64, 128, 0, 0, 0, 0);
    mad(l0C1, l0A_h + 12288U, l0B0_h + 8192U, 64, 64, 128, 3, 0, 0, 0);
    copy_matrix_cc_to_gm(yGm, l0C1, 0, 128, 64, 256, 64, 3, QuantMode_t::NoQuant, 0, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); // l0B0_h free for M1_right[2..3] from L1!

    // Step 2B: Stream M1_right from L1 -> L0B on idle MTE1 while Y_left FixPipe drains!
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    load_cbuf_to_cb(l0B1_h, l1M1R, 0, 64, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    mad(l0C0, l0A_h,         l0B1_h,         64, 64, 128, 0, 0, 0, 1);
    mad(l0C0, l0A_h + 4096U, l0B1_h + 8192U, 64, 64, 128, 0, 0, 0, 0);

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    load_cbuf_to_cb(l0B0_h, l1M1R + 16384U, 0, 64, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    mad(l0C0, l0A_h + 8192U,  l0B0_h,         64, 64, 128, 0, 0, 0, 0);
    mad(l0C0, l0A_h + 12288U, l0B0_h + 8192U, 64, 64, 128, 3, 0, 0, 0);
    copy_matrix_cc_to_gm(yGm + 128U, l0C0, 0, 128, 64, 256, 64, 3, QuantMode_t::NoQuant, 0, false, true);
}

__aicore__ inline void RunC7_AicOnly_16(GM_ADDR x, GM_ADDR y) {
    RunC7_OrderA_Grid16(x, y);
}

} // namespace ft2d_aic_c67


namespace Ft2dTwiddles {
constexpr double kPiD     = 3.1415926535897932384626433832795;
constexpr double kTwoPiD  = 6.2831853071795864769252867665590;
constexpr double kHalfPiD = 1.5707963267948966192313216916398;

constexpr double c_cos_red(double x) {
    double x2 = x * x, term = 1.0, sum = 1.0;
    for (int k = 1; k <= 10; ++k) {
        term = -term * x2 / static_cast<double>((2 * k - 1) * (2 * k));
        sum += term;
    }
    return sum;
}
constexpr double c_cos(double ang) {
    long long q = static_cast<long long>(ang / kTwoPiD);
    double x = ang - static_cast<double>(q) * kTwoPiD;
    if (x < 0.0) x += kTwoPiD;
    if (x <= kHalfPiD) return c_cos_red(x);
    if (x <= kPiD)     return -c_cos_red(kPiD - x);
    if (x <= 3.0 * kHalfPiD) return -c_cos_red(x - kPiD);
    return c_cos_red(kTwoPiD - x);
}
constexpr double c_sin(double ang) { return c_cos(ang - kHalfPiD); }

struct alignas(512) Case8TwCompact {
    float tw512Re[448];    // k0=1..7, m=0..63
    float tw512Im[448];
    float tw64VecRe[64];   // k1=0..7, n2=0..7
    float tw64VecIm[64];
};

constexpr Case8TwCompact make_compact() {
    Case8TwCompact t{};
    for (int k0 = 1; k0 < 8; ++k0) {
        for (int m = 0; m < 64; ++m) {
            double ang = -kTwoPiD * static_cast<double>(k0 * m) / 512.0;
            t.tw512Re[(k0 - 1) * 64 + m] = static_cast<float>(c_cos(ang));
            t.tw512Im[(k0 - 1) * 64 + m] = static_cast<float>(c_sin(ang));
        }
    }
    for (int k1 = 0; k1 < 8; ++k1) {
        for (int n2 = 0; n2 < 8; ++n2) {
            double ang = -kTwoPiD * static_cast<double>(k1 * n2) / 64.0;
            t.tw64VecRe[k1 * 8 + n2] = static_cast<float>(c_cos(ang));
            t.tw64VecIm[k1 * 8 + n2] = static_cast<float>(c_sin(ang));
        }
    }
    return t;
}

__gm__ constexpr Case8TwCompact kCase8TwFwdCompact = make_compact();
}  // namespace Ft2dTwiddles


namespace ft2d_common {
using namespace AscendC;

constexpr double kPi       = 3.1415926535897932384626433832795;
constexpr double kTwoPi    = 6.2831853071795864769252867665590;
constexpr float  kInvSqrt2 = 0.70710678118654752440f;

constexpr double c_sin_small(double x) {
    double x2 = x * x, term = x, sum = x;
    for (int k = 1; k <= 12; ++k) { term = -term * x2 / ((2 * k) * (2 * k + 1)); sum += term; }
    return sum;
}
constexpr double c_cos_small(double x) {
    double x2 = x * x, term = 1.0, sum = 1.0;
    for (int k = 1; k <= 12; ++k) { term = -term * x2 / ((2 * k - 1) * (2 * k)); sum += term; }
    return sum;
}
constexpr void c_sincos_frac(int idx, int period, double& c, double& s) {
    int m = idx % period;
    if (m < 0) m += period;
    int q = period / 4;
    int quad = m / q, rem = m % q;
    double ang = (2.0 * kPi * rem) / period;
    double cc = c_cos_small(ang), ss = c_sin_small(ang);
    if (quad == 0)      { c =  cc; s =  ss; }
    else if (quad == 1) { c = -ss; s =  cc; }
    else if (quad == 2) { c = -cc; s = -ss; }
    else                { c =  ss; s = -cc; }
}

constexpr uint16_t d_to_f16_bits(double v) {
    if (v == 0.0) return 0u;
    uint16_t sign = (v < 0.0) ? 0x8000u : 0u;
    double a = (v < 0.0) ? -v : v;
    int exp = 0;
    while (a >= 2.0) { a *= 0.5; ++exp; }
    while (a < 1.0 && exp > -25) { a *= 2.0; --exp; }
    int e16 = exp + 15;
    if (e16 <= 0) {
        double scaled = a * 1024.0;
        for (int s = 0; s < 1 - e16; ++s) scaled *= 0.5;
        uint32_t m = static_cast<uint32_t>(scaled + 0.5);
        return static_cast<uint16_t>(sign | (m & 0x3FFu));
    }
    if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t m = static_cast<uint32_t>((a - 1.0) * 1024.0 + 0.5);
    if (m >= 1024u) { m = 0u; ++e16; }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e16) << 10) | (m & 0x3FFu));
}

template <int SZ> struct alignas(512) F32Tbl { float data[SZ]; };
template <int SZ> struct alignas(512) F16Tbl { uint16_t data[SZ]; };

template <bool BYPASS_L2 = true>
__aicore__ inline __gm__ float* ReadOnlyX(GM_ADDR x) {
    if constexpr (BYPASS_L2) {
        return reinterpret_cast<__gm__ float*>(reinterpret_cast<uintptr_t>(x) + 0x100000000000ULL);
    } else {
        return reinterpret_cast<__gm__ float*>(x);
    }
}

} // namespace ft2d_common

namespace Ft2dC9Aic {
using namespace AscendC;
using namespace ft2d_common;

static __aicore__ __attribute__((noinline)) void RunC9_AicOnly_1Batch16(GM_ADDR x, GM_ADDR y) {
    if ASCEND_IS_AIV { return; }
    uint32_t b = get_block_idx();
    if (b >= 16U) return;

    __gm__ float* xGm  = ReadOnlyX<true>(x) + static_cast<uint64_t>(b) * 32768ULL;
    __gm__ float* yGm  = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(b) * 32768ULL;
    __gm__ float* wGm  = const_cast<__gm__ float*>(ft2d_aic_c67::kW128_f32_w.tbl.data);
    __gm__ half*  m1Gm = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(ft2d_aic_c67::kM1_128_f16_w.tbl.data));
    __gm__ half*  jGm  = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(ft2d_aic_c67::kJ16_c67.data));

    // Order A Split-Col Pass 1 (ONLY 4 img2colv2 + all mad(128,64,128)!) + Fused-128-Row Pass 2 + ZERO MTE2 stalls!
    // L1 layout (480.5KB < 512KB): X(128K), W128(128K), M1(128K), B(32K), VL(32K), VR(32K), J16(512B)
    __cbuf__ float* l1X0_L = reinterpret_cast<__cbuf__ float*>(uintptr_t(0));       // 32K
    __cbuf__ float* l1X1_L = reinterpret_cast<__cbuf__ float*>(uintptr_t(32768));   // 32K
    __cbuf__ float* l1X0_R = reinterpret_cast<__cbuf__ float*>(uintptr_t(65536));   // 32K
    __cbuf__ float* l1X1_R = reinterpret_cast<__cbuf__ float*>(uintptr_t(98304));   // 32K
    __cbuf__ float* l1W    = reinterpret_cast<__cbuf__ float*>(uintptr_t(131072));  // 128K (W128_f32)
    __cbuf__ half*  l1M1L  = reinterpret_cast<__cbuf__ half*>(uintptr_t(262144));   // 64K (M1_left[0..3])
    __cbuf__ half*  l1M1R  = reinterpret_cast<__cbuf__ half*>(uintptr_t(327680));   // 64K (M1_right[0..3])
    __cbuf__ half*  l1B    = reinterpret_cast<__cbuf__ half*>(uintptr_t(393216));   // 32K
    __cbuf__ half*  l1VL   = reinterpret_cast<__cbuf__ half*>(uintptr_t(425984));   // 32K (V[:, 0..127] [128,128])
    __cbuf__ half*  l1VR   = reinterpret_cast<__cbuf__ half*>(uintptr_t(458752));   // 32K (V[:, 128..255] [128,128])
    __cbuf__ half*  l1J16  = reinterpret_cast<__cbuf__ half*>(uintptr_t(491520));   // 512B

    __ca__ float* l0AS     = reinterpret_cast<__ca__ float*>(uintptr_t(0));         // 32K (S128 [128,64])
    __ca__ float* l0AC     = reinterpret_cast<__ca__ float*>(uintptr_t(32768));     // 32K (C128 [128,64])
    __cb__ float* l0B0_f   = reinterpret_cast<__cb__ float*>(uintptr_t(0));         // 32K (X0)
    __cb__ float* l0B1_f   = reinterpret_cast<__cb__ float*>(uintptr_t(32768));     // 32K (X1)

    __ca__ half*  l0A_h    = reinterpret_cast<__ca__ half*>(uintptr_t(0));          // 64K (l1B for J16, then 128x256 V)
    __cb__ half*  l0B0_h   = reinterpret_cast<__cb__ half*>(uintptr_t(0));          // J16, M1_L[2..3], M1_R[2..3]
    __cb__ half*  l0B1_h   = reinterpret_cast<__cb__ half*>(uintptr_t(32768));      // M1_L[0..1], M1_R[0..1]

    __cc__ float* l0C0     = reinterpret_cast<__cc__ float*>(uintptr_t(0));         // 64K (A -> A+iB -> l1V, Y_right)
    __cc__ float* l0C1     = reinterpret_cast<__cc__ float*>(uintptr_t(65536));     // 64K (B -> l1B, Y_left)

    set_nd_para(1ULL);

    // Pure burst MTE2 stream (NO cold-start stall, M1_L bypasses L1 via load_gm_to_cb!)
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X0_L, xGm, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    copy_gm_to_cbuf(l1W,          wGm,          0, 1, 1024, 0, 0, PAD_NONE); // sl=0 kt=0 (32KB)
    copy_gm_to_cbuf(l1W + 16384U, wGm + 16384U, 0, 1, 1024, 0, 0, PAD_NONE); // sl=1 kt=0 (32KB)
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X1_L, xGm + 16384U, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    copy_gm_to_cbuf(l1W + 8192U,  wGm + 8192U,  0, 1, 1024, 0, 0, PAD_NONE); // sl=0 kt=1 (32KB)
    copy_gm_to_cbuf(l1W + 24576U, wGm + 24576U, 0, 1, 1024, 0, 0, PAD_NONE); // sl=1 kt=1 (32KB)
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    copy_gm_to_cbuf(l1J16, jGm, 0, 1, 16, 0, 0, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X1_R, xGm + 16512U, 0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
    copy_gm_to_cbuf_multi_nd2nz_b32s(l1X0_R, xGm + 128U,   0, 1, 64, 128, 0, 256, 64, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    copy_gm_to_cbuf(l1M1R, m1Gm + 32768U, 0, 1, 2048, 0, 0, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    set_fmatrix_b(64U | (1U << 16));

    // ================= PASS 1 (col=0: X_L -> l1VL, col=1: X_R -> l1VR): ALL mad(128,64,128)! =================
    for (uint32_t col = 0U; col < 2U; ++col) {
        __cbuf__ float* x0 = (col == 0U) ? l1X0_L : l1X0_R;
        __cbuf__ float* x1 = (col == 0U) ? l1X1_L : l1X1_R;
        set_ctrl(sbitset1(get_ctrl(), 46)); // Enable HF32

        // kt=0: start img2colv2(X0) IMMEDIATELY without waiting for l1W!
        if (col == 0U) { wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0); }
        else {
            wait_flag(PIPE_M,    PIPE_MTE1, EVENT_ID2); // l0A_h & l0B0_h free from col=0 J16
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5); // X0_R ready
        }
        img2colv2_cbuf_to_cb(l0B0_f, x0, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
        if (col == 0U) { wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2); }
        load_cbuf_to_ca(l0AS,          l1W,          0, 32, 1, 0, 0, 0, inc);
        load_cbuf_to_ca(l0AS + 4096U,  l1W + 16384U, 0, 32, 1, 0, 0, 0, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        load_cbuf_to_ca(l0AC,          l1W + 4096U,  0, 32, 1, 0, 0, 0, inc);
        load_cbuf_to_ca(l0AC + 4096U,  l1W + 20480U, 0, 32, 1, 0, 0, 0, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

        if (col == 0U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            img2colv2_cbuf_to_cb(l0B1_f, x1, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        }

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (col == 1U) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); } // l0C1 free from col=0 l1B
        mad(l0C1, l0AS, l0B0_f, 128, 64, 128, 0, 0, 0, 1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // l0AS free for S128_kt1!

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        if (col == 1U) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1); } // l0C0 free from col=0 l1VL
        mad(l0C0, l0AC, l0B0_f, 128, 64, 128, 0, 0, 0, 1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // l0AC & l0B0_f free for C128_kt1 & J16!

        // kt=1: load S128_kt1 -> l0AS, C128_kt1 -> l0AC
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        if (col == 0U) { wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3); }
        load_cbuf_to_ca(l0AS,          l1W + 8192U,  0, 32, 1, 0, 0, 0, inc);
        load_cbuf_to_ca(l0AS + 4096U,  l1W + 24576U, 0, 32, 1, 0, 0, 0, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        if (col == 0U) { wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4); }
        load_cbuf_to_cb(l0B0_h, l1J16, 0, 1, 1, 0, 0, 0, inc);
        load_cbuf_to_ca(l0AC,          l1W + 12288U, 0, 32, 1, 0, 0, 0, inc);
        load_cbuf_to_ca(l0AC + 4096U,  l1W + 28672U, 0, 32, 1, 0, 0, 0, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        mad(l0C1, l0AS, l0B1_f, 128, 64, 128, 0, 0, 0, 0);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // l0AS (l0A[0..32K]) free for l1B!
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_cbuf(l1B, l0C1, 0, 128, 128, 128, 128, 0, QuantMode_t::F322F16, 0, false, false);
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        mad(l0C0, l0AC, l0B1_f, 128, 64, 128, 0, 0, 0, 0);
        if (col == 0U) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // l0AC & l0B1_f free!
        } else {
            set_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
            load_gm_to_cb(l0B1_h, m1Gm, 0, 64, 1, 0, 0, inc); // M1_left[0..1] direct GM->L0B!
            set_flag(PIPE_MTE2, PIPE_M, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // l0A[32K..64K] free!
        }
        set_ctrl(sbitset0(get_ctrl(), 46)); // Reset HF32

        // Step 1.5 (FP16): In-place J16 accumulate: l0C0 += l1B @ J16 -> l1VL / l1VR
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        load_cbuf_to_ca(l0A_h, l1B, 0, 64, 1, 0, 0, 0, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        mad(l0C0, l0A_h, l0B0_h, 1024, 16, 16, 0, 0, 0, 0);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); // l0A_h & l0B0_h free!
        if (col == 1U) {
            set_flag(PIPE_M, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID1);
            load_gm_to_cb(l0B0_h, m1Gm + 16384U, 0, 64, 1, 0, 0, inc); // M1_left[2..3] direct GM->L0B!
            set_flag(PIPE_MTE2, PIPE_M, EVENT_ID1);
        }

        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_cbuf((col == 0U) ? l1VL : l1VR, l0C0, 0, 128, 128, 128, 128, 0, QuantMode_t::F322F16, 0, false, false);
        set_flag(PIPE_FIX, PIPE_MTE1, (col == 0U) ? EVENT_ID2 : EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

        // OVERLAP col=1 X1_R img2colv2 with col=0 l1VL FixPipe (never delays J16 mad)!
        if (col == 0U) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            img2colv2_cbuf_to_cb(l0B1_f, l1X1_R, 128, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 128);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        }
    }

    // ================= FUSED-128-ROW PASS 2A: Y_left [128, 128] -> l0C1 -> Early FixPipe =================
    // Compact loops (keeps .text < 0x20000!) + pre-issue M1_right[0..1] in parallel with Y_left kt=2..3!
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);    // l0A[0..32K] free
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);  // l1VL ready
    for (uint32_t kt = 0U; kt < 2U; ++kt) {
        for (uint32_t m1 = 0U; m1 < 8U; ++m1) {
            load_cbuf_to_ca(l0A_h + kt * 8192U + m1 * 1024U, l1VL + kt * 8192U + m1 * 256U, 0, 4, 8, 0, 0, 0, inc);
        }
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID0); // M1_left[0..1]
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);  // l0C1 free
    mad(l0C1, l0A_h,         l0B1_h,         128, 64, 128, 0, 0, 0, 1);
    mad(l0C1, l0A_h + 8192U, l0B1_h + 8192U, 128, 64, 128, 0, 0, 0, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // l0B1_h free for M1_right[0..1]

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);   // l0A[32K..64K] free
    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1); // l1VR ready
    for (uint32_t kt = 0U; kt < 2U; ++kt) {
        for (uint32_t m1 = 0U; m1 < 8U; ++m1) {
            load_cbuf_to_ca(l0A_h + (kt + 2U) * 8192U + m1 * 1024U, l1VR + kt * 8192U + m1 * 256U, 0, 4, 8, 0, 0, 0, inc);
        }
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    // Pre-issue M1_right[0..1] -> l0B1_h in parallel with Y_left kt=2..3!
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7); // l1M1R ready
    load_cbuf_to_cb(l0B1_h, l1M1R, 0, 64, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID1); // M1_left[2..3]
    mad(l0C1, l0A_h + 16384U, l0B0_h,         128, 64, 128, 0, 0, 0, 0);
    mad(l0C1, l0A_h + 24576U, l0B0_h + 8192U, 128, 64, 128, 3, 0, 0, 0);
    copy_matrix_cc_to_gm(yGm, l0C1, 0, 128, 128, 256, 128, 3, QuantMode_t::NoQuant, 0, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // l0B0_h free for M1_right[2..3]

    // ================= FUSED-128-ROW PASS 2B: Y_right [128, 128] -> l0C0 -> FixPipe =================
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1); // l0C0 free from col=1 l1VR
    mad(l0C0, l0A_h,         l0B1_h,         128, 64, 128, 0, 0, 0, 1);
    mad(l0C0, l0A_h + 8192U, l0B1_h + 8192U, 128, 64, 128, 0, 0, 0, 0);

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    load_cbuf_to_cb(l0B0_h, l1M1R + 16384U, 0, 64, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    mad(l0C0, l0A_h + 16384U, l0B0_h,         128, 64, 128, 0, 0, 0, 0);
    mad(l0C0, l0A_h + 24576U, l0B0_h + 8192U, 128, 64, 128, 3, 0, 0, 0);
    copy_matrix_cc_to_gm(yGm + 128U, l0C0, 0, 128, 128, 256, 128, 3, QuantMode_t::NoQuant, 0, false, true);
}

} // namespace Ft2dC9Aic

namespace Ft2dHybrid64 {
using namespace AscendC;
using namespace ft2d_common;

struct W64L0ATables { float wRe[4096]; float wIm[4096]; float wNeg[4096]; };
constexpr W64L0ATables MakeW64L0A() {
    W64L0ATables t{};
    float cs[64]{}, sn[64]{};
    for (int i = 0; i < 64; ++i) {
        double cv = 0.0, sv = 0.0; c_sincos_frac(i, 64, cv, sv);
        cs[i] = static_cast<float>(cv); sn[i] = static_cast<float>(sv);
    }
    for (int mb = 0; mb < 4; ++mb)
        for (int kb = 0; kb < 8; ++kb)
            for (int mi = 0; mi < 16; ++mi) {
                int r = mb * 16 + mi;
                for (int ki = 0; ki < 8; ++ki) {
                    int c = kb * 8 + ki, a = (r * c) & 63;
                    int idx = ((mb * 8 + kb) * 16 + mi) * 8 + ki;
                    t.wRe[idx] = cs[a]; t.wIm[idx] = -sn[a]; t.wNeg[idx] = sn[a];
                }
            }
    return t;
}
alignas(512) __gm__ static constexpr W64L0ATables kW64L0A = MakeW64L0A();

struct M64L0BTable { float m64[16384]; };
template <bool PERM4, bool SPLIT32 = false>
constexpr M64L0BTable MakeM64L0B() {
    M64L0BTable t{};
    float cs[64]{}, sn[64]{};
    for (int i = 0; i < 64; ++i) {
        double cv = 0.0, sv = 0.0; c_sincos_frac(i, 64, cv, sv);
        cs[i] = static_cast<float>(cv); sn[i] = static_cast<float>(sv);
    }
    for (int kb = 0; kb < 16; ++kb)
        for (int c = 0; c < 128; ++c) {
            int k1 = (c < 64) ? c : (c - 64);
            bool cIm = (c >= 64);
            for (int ki = 0; ki < 8; ++ki) {
                int r = kb * 8 + ki;
                int q = 0;
                bool rIm = false;
                if constexpr (SPLIT32) {
                    rIm = ((r >> 5) & 1) != 0;
                    q   = ((r >> 6) << 5) | (r & 31);
                } else {
                    q   = (r < 64) ? r : (r - 64);
                    rIm = (r >= 64);
                }
                int n1 = PERM4 ? ((q & ~15) + ((q & 7) << 1) + ((q >> 3) & 1)) : q;
                int a = (n1 * k1) & 63;
                float val = 0.0f;
                if (!rIm && !cIm)      val = cs[a];
                else if (rIm && !cIm)  val = sn[a];
                else if (!rIm && cIm)  val = -sn[a];
                else                   val = cs[a];
                t.m64[(kb * 128 + c) * 8 + ki] = val;
            }
        }
    return t;
}
alignas(512) __gm__ static constexpr M64L0BTable kM64L0B     = MakeM64L0B<false, false>();
alignas(512) __gm__ static constexpr M64L0BTable kM64L0B_P4  = MakeM64L0B<true,  false>();
alignas(512) __gm__ static constexpr M64L0BTable kM64L0B_S32 = MakeM64L0B<false, true>();

struct W32L0ATables { float wRe[1024]; float wIm[1024]; float wNeg[1024]; };
constexpr W32L0ATables MakeW32L0A() {
    W32L0ATables t{};
    float cs[32]{}, sn[32]{};
    for (int i = 0; i < 32; ++i) {
        double cv = 0.0, sv = 0.0; c_sincos_frac(i, 32, cv, sv);
        cs[i] = static_cast<float>(cv); sn[i] = static_cast<float>(sv);
    }
    for (int mb = 0; mb < 2; ++mb)
        for (int kb = 0; kb < 4; ++kb)
            for (int mi = 0; mi < 16; ++mi) {
                int r = mb * 16 + mi;
                for (int ki = 0; ki < 8; ++ki) {
                    int c = kb * 8 + ki, a = (r * c) & 31;
                    int idx = ((mb * 4 + kb) * 16 + mi) * 8 + ki;
                    t.wRe[idx] = cs[a]; t.wIm[idx] = -sn[a]; t.wNeg[idx] = sn[a];
                }
            }
    return t;
}
alignas(512) __gm__ static constexpr W32L0ATables kW32L0A = MakeW32L0A();

struct M32L0BTable { float m32[4096]; };
constexpr M32L0BTable MakeM32L0B() {
    M32L0BTable t{};
    float cs[32]{}, sn[32]{};
    for (int i = 0; i < 32; ++i) {
        double cv = 0.0, sv = 0.0; c_sincos_frac(i, 32, cv, sv);
        cs[i] = static_cast<float>(cv); sn[i] = static_cast<float>(sv);
    }
    for (int kb = 0; kb < 8; ++kb)
        for (int c = 0; c < 64; ++c) {
            int k1 = (c < 32) ? c : (c - 32);
            bool cIm = (c >= 32);
            for (int ki = 0; ki < 8; ++ki) {
                int r = kb * 8 + ki;
                int n1 = (r < 32) ? r : (r - 32);
                bool rIm = (r >= 32);
                int a = (n1 * k1) & 31;
                float val = 0.0f;
                if (!rIm && !cIm)      val = cs[a];
                else if (rIm && !cIm)  val = sn[a];
                else if (!rIm && cIm)  val = -sn[a];
                else                   val = cs[a];
                t.m32[(kb * 64 + c) * 8 + ki] = val;
            }
        }
    return t;
}
alignas(512) __gm__ static constexpr M32L0BTable kM32L0B = MakeM32L0B();

struct HybridTw512_R16 { float re[480]; float im[480]; float neg[480]; };
constexpr HybridTw512_R16 MakeHybridTw512_R16() {
    HybridTw512_R16 t{};
    for (int a = 1; a < 16; ++a)
        for (int b = 0; b < 32; ++b) {
            double c = 0.0, s = 0.0; c_sincos_frac(a * b, 512, c, s);
            int idx = (a - 1) * 32 + b;
            t.re[idx] = static_cast<float>(c);
            t.im[idx] = static_cast<float>(-s);
            t.neg[idx] = static_cast<float>(s);
        }
    return t;
}
alignas(512) __gm__ static constexpr HybridTw512_R16 kTw512_R16 = MakeHybridTw512_R16();

struct HybridTw256_R8 { float re[224]; float im[224]; float neg[224]; };
constexpr HybridTw256_R8 MakeHybridTw256_R8() {
    HybridTw256_R8 t{};
    for (int a = 1; a < 8; ++a)
        for (int b = 0; b < 32; ++b) {
            double c = 0.0, s = 0.0; c_sincos_frac(a * b, 256, c, s);
            int idx = (a - 1) * 32 + b;
            t.re[idx] = static_cast<float>(c);
            t.im[idx] = static_cast<float>(-s);
            t.neg[idx] = static_cast<float>(s);
        }
    return t;
}
alignas(512) __gm__ static constexpr HybridTw256_R8 kTw256_R8 = MakeHybridTw256_R8();

template <int R>
struct HybridTw {
    float re[(R - 1) * 64];
    float im[(R - 1) * 64];
    float neg[(R - 1) * 64];
};
template <int R>
constexpr HybridTw<R> MakeHybridTw() {
    HybridTw<R> t{};
    constexpr int P = R * 64;
    for (int a = 1; a < R; ++a)
        for (int b = 0; b < 64; ++b) {
            double c = 0.0, s = 0.0; c_sincos_frac(a * b, P, c, s);
            int idx = (a - 1) * 64 + b;
            t.re[idx]  = static_cast<float>(c);
            t.im[idx]  = static_cast<float>(-s);
            t.neg[idx] = static_cast<float>(s);
        }
    return t;
}
alignas(512) __gm__ static constexpr HybridTw<4>  kTw256  = MakeHybridTw<4>();
alignas(512) __gm__ static constexpr HybridTw<8>  kTw512  = MakeHybridTw<8>();
alignas(512) __gm__ static constexpr HybridTw<16> kTw1024 = MakeHybridTw<16>();

struct Tw16Tbl { float re[16]; float im[16]; };
constexpr Tw16Tbl MakeTw16() {
    Tw16Tbl t{};
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            double c = 0.0, s = 0.0; c_sincos_frac(a * b, 16, c, s);
            t.re[a * 4 + b] = static_cast<float>(c);
            t.im[a * 4 + b] = static_cast<float>(-s);
        }
    return t;
}
alignas(512) __gm__ static constexpr Tw16Tbl kTw16 = MakeTw16();

// ---- AIC Helpers ----
__aicore__ inline void LoadL1ToL0B_64x64(uint32_t l0ByteOff, uint32_t l1ByteOff) {
    if ASCEND_IS_AIC {
        img2colv2_cbuf_to_cb(
            reinterpret_cast<__cb__ float*>(uintptr_t(l0ByteOff)),
            reinterpret_cast<__cbuf__ float*>(uintptr_t(l1ByteOff)),
            64, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
    }
}
__aicore__ inline void LoadL1ToL0B_64x32(uint32_t l0ByteOff, uint32_t l1ByteOff) {
    if ASCEND_IS_AIC {
        img2colv2_cbuf_to_cb(
            reinterpret_cast<__cb__ float*>(uintptr_t(l0ByteOff)),
            reinterpret_cast<__cbuf__ float*>(uintptr_t(l1ByteOff)),
            32, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 32);
    }
}
__aicore__ inline void LoadL1ToL0B_64x16(uint32_t l0ByteOff, uint32_t l1ByteOff) {
    if ASCEND_IS_AIC {
        img2colv2_cbuf_to_cb(
            reinterpret_cast<__cb__ float*>(uintptr_t(l0ByteOff)),
            reinterpret_cast<__cbuf__ float*>(uintptr_t(l1ByteOff)),
            16, 64, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 16);
    }
}
__aicore__ inline void LoadL1ToL0B_32x64(uint32_t l0ByteOff, uint32_t l1ByteOff) {
    if ASCEND_IS_AIC {
        img2colv2_cbuf_to_cb(
            reinterpret_cast<__cb__ float*>(uintptr_t(l0ByteOff)),
            reinterpret_cast<__cbuf__ float*>(uintptr_t(l1ByteOff)),
            64, 32, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, 64);
    }
}
__aicore__ inline void LoadL1ToL0A_64x128(uint32_t l0ByteOff, uint32_t l1ByteOff) {
    if ASCEND_IS_AIC {
        __ca__ float* l0A   = reinterpret_cast<__ca__ float*>(uintptr_t(l0ByteOff));
        __cbuf__ float* l1A = reinterpret_cast<__cbuf__ float*>(uintptr_t(l1ByteOff));
        #pragma unroll
        for (uint32_t i = 0; i < 4U; ++i)
            load_cbuf_to_ca(l0A + i * 2048U, l1A + i * 128U, 0, 16, 4, 0, 0, false, inc);
    }
}

// ---- AIV Interleave helper for 2048 complex (16 KB) ----
// Hoisted-VA Interleave: VA0..VA3 (Pass 1) & VA6..VA7 (Pass 2 src) preloaded ONCE before AIV2!
__aicore__ inline void InitInterleaveF32_VA(
    __ubuf__ float* srcRe, __ubuf__ float* srcIm,
    __ubuf__ float* t0, __ubuf__ float* t1)
{
    if ASCEND_IS_AIV {
        uint64_t sa[16], da[16];
        #pragma unroll
        for (uint32_t q = 0U; q < 8U; ++q) {
            sa[q]           = reinterpret_cast<uint64_t>(srcRe + q * 8U);
            sa[q + 8U]      = reinterpret_cast<uint64_t>(srcIm + q * 8U);
            da[2U * q]      = reinterpret_cast<uint64_t>(t0 + q * 8U);
            da[2U * q + 1U] = reinterpret_cast<uint64_t>(t1 + q * 8U);
        }
        set_va_reg_sb(VA0, da); set_va_reg_sb(VA1, da + 8);
        set_va_reg_sb(VA2, sa); set_va_reg_sb(VA3, sa + 8);
        #pragma unroll
        for (uint32_t k = 0U; k < 8U; ++k) {
            sa[2U * k]      = reinterpret_cast<uint64_t>(t0 + k * 8U);
            sa[2U * k + 1U] = reinterpret_cast<uint64_t>(t1 + k * 8U);
        }
        set_va_reg_sb(VA6, sa); set_va_reg_sb(VA7, sa + 8);
    }
}

__aicore__ inline void InterleaveF32_2048(
    __ubuf__ float* dstAoS, __ubuf__ float* srcRe, __ubuf__ float* srcIm,
    __ubuf__ float* t0, __ubuf__ float* t1)
{
    if ASCEND_IS_AIV {
        (void)srcRe; (void)srcIm; (void)t0; (void)t1;
        scatter_vnchwconv_b32(VA0, VA2, 32, 8, 8);
        uint64_t da[16];
        #pragma unroll
        for (uint32_t c = 0U; c < 8U; ++c) {
            da[2U * c]      = reinterpret_cast<uint64_t>(dstAoS + c * 16U);
            da[2U * c + 1U] = reinterpret_cast<uint64_t>(dstAoS + c * 16U + 8U);
        }
        set_va_reg_sb(VA4, da); set_va_reg_sb(VA5, da + 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, 32, 16, 8);
        pipe_barrier(PIPE_V);
    }
}

// ---- AIV2 Wave kernels (each processes 16 KB = 2048 complex = R_rows rows!) ----
__aicore__ inline void Aiv2Wave_R4_8Rows(
    __ubuf__ float* rawBuf,
    __ubuf__ float* aRe, __ubuf__ float* aIm,
    __ubuf__ float* bRe, __ubuf__ float* bIm,
    __ubuf__ float* t0,  __ubuf__ float* t1,
    __ubuf__ float* twRe, __ubuf__ float* twIm, __ubuf__ float* twNeg)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t S = 512U; // 8 rows * 64 floats
        constexpr uint32_t SP = 576U;
        set_vector_mask(~0ULL, ~0ULL);
        // W_256^(n0 * k1) for n0 = 1..3 (stride between rows = 4*128 = 512 floats = 64 blocks!)
        #pragma unroll
        for (uint32_t n0 = 1U; n0 < 4U; ++n0) {
            uint32_t dOff = n0 * S, sOff = n0 * 128U, tOff = (n0 - 1U) * 64U;
            vmul(aRe + dOff, rawBuf + sOff, twRe + tOff, 8, 1, 1, 1, 8, 64, 0);
            vmul(aIm + dOff, rawBuf + sOff, twIm + tOff, 8, 1, 1, 1, 8, 64, 0);
        }
        pipe_barrier(PIPE_V);
        #pragma unroll
        for (uint32_t n0 = 1U; n0 < 4U; ++n0) {
            uint32_t dOff = n0 * S, sOff = n0 * 128U + 64U, tOff = (n0 - 1U) * 64U;
            vmla(aRe + dOff, rawBuf + sOff, twNeg + tOff, 8, 1, 1, 1, 8, 64, 0);
            vmla(aIm + dOff, rawBuf + sOff, twRe  + tOff, 8, 1, 1, 1, 8, 64, 0);
        }
        pipe_barrier(PIPE_V);

        // Radix-4 (n0=0 directly from rawBuf, src0RepStride=64!)
        vadd(t0 + 0U * SP, rawBuf,       aRe + 2U * S, 8, 1, 1, 1, 8, 64, 8);
        vadd(t1 + 0U * SP, rawBuf + 64U, aIm + 2U * S, 8, 1, 1, 1, 8, 64, 8);
        vsub(t0 + 2U * SP, rawBuf,       aRe + 2U * S, 8, 1, 1, 1, 8, 64, 8);
        vsub(t1 + 2U * SP, rawBuf + 64U, aIm + 2U * S, 8, 1, 1, 1, 8, 64, 8);
        vadd(t0 + 1U * SP, aRe + 1U * S, aRe + 3U * S, 8, 1, 1, 1, 8,  8, 8);
        vadd(t1 + 1U * SP, aIm + 1U * S, aIm + 3U * S, 8, 1, 1, 1, 8,  8, 8);
        vsub(t0 + 3U * SP, aRe + 1U * S, aRe + 3U * S, 8, 1, 1, 1, 8,  8, 8);
        vsub(t1 + 3U * SP, aIm + 1U * S, aIm + 3U * S, 8, 1, 1, 1, 8,  8, 8);
        pipe_barrier(PIPE_V);

        // Scatter directly into [8_rows, 4_k0, 64_k1] (dstRepStride = 32 blocks = 256 floats!)
        vadd(bRe +   0U, t0 + 0U * SP, t0 + 1U * SP, 8, 1, 1, 1, 32, 8, 8);
        vadd(bIm +   0U, t1 + 0U * SP, t1 + 1U * SP, 8, 1, 1, 1, 32, 8, 8);
        vsub(bRe + 128U, t0 + 0U * SP, t0 + 1U * SP, 8, 1, 1, 1, 32, 8, 8);
        vsub(bIm + 128U, t1 + 0U * SP, t1 + 1U * SP, 8, 1, 1, 1, 32, 8, 8);
        vadd(bRe +  64U, t0 + 2U * SP, t1 + 3U * SP, 8, 1, 1, 1, 32, 8, 8);
        vsub(bIm +  64U, t1 + 2U * SP, t0 + 3U * SP, 8, 1, 1, 1, 32, 8, 8);
        vsub(bRe + 192U, t0 + 2U * SP, t1 + 3U * SP, 8, 1, 1, 1, 32, 8, 8);
        vadd(bIm + 192U, t1 + 2U * SP, t0 + 3U * SP, 8, 1, 1, 1, 32, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void Aiv2Wave_R8_4Rows(
    __ubuf__ float* rawBuf,
    __ubuf__ float* aRe, __ubuf__ float* aIm,
    __ubuf__ float* bRe, __ubuf__ float* bIm,
    __ubuf__ float* t0,  __ubuf__ float* t1,
    __ubuf__ float* twRe, __ubuf__ float* twIm, __ubuf__ float* twNeg)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t S = 256U, SP = 320U;
        float cPos = kInvSqrt2;
        set_vector_mask(~0ULL, ~0ULL);
        #pragma unroll
        for (uint32_t n0 = 1U; n0 < 8U; ++n0) {
            uint32_t dOff = n0 * S, sOff = n0 * 128U, tOff = (n0 - 1U) * 64U;
            vmul(aRe + dOff, rawBuf + sOff, twRe + tOff, 4, 1, 1, 1, 8, 128, 0);
            vmul(aIm + dOff, rawBuf + sOff, twIm + tOff, 4, 1, 1, 1, 8, 128, 0);
        }
        pipe_barrier(PIPE_V);
        #pragma unroll
        for (uint32_t n0 = 1U; n0 < 8U; ++n0) {
            uint32_t dOff = n0 * S, sOff = n0 * 128U + 64U, tOff = (n0 - 1U) * 64U;
            vmla(aRe + dOff, rawBuf + sOff, twNeg + tOff, 4, 1, 1, 1, 8, 128, 0);
            vmla(aIm + dOff, rawBuf + sOff, twRe  + tOff, 4, 1, 1, 1, 8, 128, 0);
        }
        pipe_barrier(PIPE_V);

        vadd(t0 + 0U * SP, rawBuf,       aRe + 4U * S, 4, 1, 1, 1, 8, 128, 8);
        vadd(t1 + 0U * SP, rawBuf + 64U, aIm + 4U * S, 4, 1, 1, 1, 8, 128, 8);
        vsub(t0 + 4U * SP, rawBuf,       aRe + 4U * S, 4, 1, 1, 1, 8, 128, 8);
        vsub(t1 + 4U * SP, rawBuf + 64U, aIm + 4U * S, 4, 1, 1, 1, 8, 128, 8);
        #pragma unroll
        for (uint32_t j = 1U; j < 4U; ++j) {
            vadd(t0 + j * SP,        aRe + j * S, aRe + (j + 4U) * S, 4, 1, 1, 1, 8, 8, 8);
            vadd(t1 + j * SP,        aIm + j * S, aIm + (j + 4U) * S, 4, 1, 1, 1, 8, 8, 8);
            vsub(t0 + (j + 4U) * SP, aRe + j * S, aRe + (j + 4U) * S, 4, 1, 1, 1, 8, 8, 8);
            vsub(t1 + (j + 4U) * SP, aIm + j * S, aIm + (j + 4U) * S, 4, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);

        vadd(aRe + 0U * SP, t0 + 0U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(aIm + 0U * SP, t1 + 0U * SP, t1 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(aRe + 1U * SP, t0 + 1U * SP, t0 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(aIm + 1U * SP, t1 + 1U * SP, t1 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aRe + 2U * SP, t0 + 0U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aIm + 2U * SP, t1 + 0U * SP, t1 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aRe + 3U * SP, t0 + 1U * SP, t0 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aIm + 3U * SP, t1 + 1U * SP, t1 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
        {
            __ubuf__ float* d0r = t0 + 4U * SP; __ubuf__ float* d0i = t1 + 4U * SP;
            __ubuf__ float* d1r = t0 + 5U * SP; __ubuf__ float* d1i = t1 + 5U * SP;
            __ubuf__ float* d2r = t0 + 6U * SP; __ubuf__ float* d2i = t1 + 6U * SP;
            __ubuf__ float* d3r = t0 + 7U * SP; __ubuf__ float* d3i = t1 + 7U * SP;
            vadd(aRe + 5U * SP, d1r, d1i, 4, 1, 1, 1, 8, 8, 8);
            vsub(aIm + 5U * SP, d1i, d1r, 4, 1, 1, 1, 8, 8, 8);
            vsub(aRe + 7U * SP, d3i, d3r, 4, 1, 1, 1, 8, 8, 8);
            vadd(aIm + 7U * SP, d3r, d3i, 4, 1, 1, 1, 8, 8, 8);
            vadd(aRe + 4U * SP, d0r, d2i, 4, 1, 1, 1, 8, 8, 8);
            vsub(aIm + 4U * SP, d0i, d2r, 4, 1, 1, 1, 8, 8, 8);
            vsub(aRe + 6U * SP, d0r, d2i, 4, 1, 1, 1, 8, 8, 8);
            vadd(aIm + 6U * SP, d0i, d2r, 4, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);

        vadd(t0 + 0U * S, aRe + 5U * SP, aRe + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 1U * S, aIm + 5U * SP, aIm + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 2U * S, aRe + 5U * SP, aRe + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(t0 + 3U * S, aIm + 5U * SP, aIm + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(bRe + 0U * 64U, aRe + 0U * SP, aRe + 1U * SP, 4, 1, 1, 1, 64, 8, 8);
        vadd(bIm + 0U * 64U, aIm + 0U * SP, aIm + 1U * SP, 4, 1, 1, 1, 64, 8, 8);
        vsub(bRe + 4U * 64U, aRe + 0U * SP, aRe + 1U * SP, 4, 1, 1, 1, 64, 8, 8);
        vsub(bIm + 4U * 64U, aIm + 0U * SP, aIm + 1U * SP, 4, 1, 1, 1, 64, 8, 8);
        vadd(bRe + 2U * 64U, aRe + 2U * SP, aIm + 3U * SP, 4, 1, 1, 1, 64, 8, 8);
        vsub(bIm + 2U * 64U, aIm + 2U * SP, aRe + 3U * SP, 4, 1, 1, 1, 64, 8, 8);
        vsub(bRe + 6U * 64U, aRe + 2U * SP, aIm + 3U * SP, 4, 1, 1, 1, 64, 8, 8);
        vadd(bIm + 6U * 64U, aIm + 2U * SP, aRe + 3U * SP, 4, 1, 1, 1, 64, 8, 8);
        pipe_barrier(PIPE_V);

        vmuls(t0, t0, cPos, 16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(bRe + 1U * 64U, aRe + 4U * SP, t0 + 0U * S, 4, 1, 1, 1, 64, 8, 8);
        vadd(bIm + 1U * 64U, aIm + 4U * SP, t0 + 1U * S, 4, 1, 1, 1, 64, 8, 8);
        vsub(bRe + 5U * 64U, aRe + 4U * SP, t0 + 0U * S, 4, 1, 1, 1, 64, 8, 8);
        vsub(bIm + 5U * 64U, aIm + 4U * SP, t0 + 1U * S, 4, 1, 1, 1, 64, 8, 8);
        vadd(bRe + 3U * 64U, aRe + 6U * SP, t0 + 3U * S, 4, 1, 1, 1, 64, 8, 8);
        vsub(bIm + 3U * 64U, aIm + 6U * SP, t0 + 2U * S, 4, 1, 1, 1, 64, 8, 8);
        vsub(bRe + 7U * 64U, aRe + 6U * SP, t0 + 3U * S, 4, 1, 1, 1, 64, 8, 8);
        vadd(bIm + 7U * 64U, aIm + 6U * SP, t0 + 2U * S, 4, 1, 1, 1, 64, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void Aiv2Wave_R16_2Rows(
    __ubuf__ float* rawBuf,
    __ubuf__ float* aRe, __ubuf__ float* aIm,
    __ubuf__ float* bRe, __ubuf__ float* bIm,
    __ubuf__ float* t0,  __ubuf__ float* t1,
    __ubuf__ float* twRe, __ubuf__ float* twIm, __ubuf__ float* twNeg)
{
    if ASCEND_IS_AIV {
        // 2 rows x [16_n0, (64_Re, 64_Im)] = 4096 floats (16 KB) in rawBuf!
        // Pack into aRe/aIm [16_n0, 2_rows, 64_k1] (S = 128 floats per n0!)
        constexpr uint32_t S = 128U, S4 = 576U; // 4 * 576 = 2304 floats <= 4096!
        float kC1 = 0.9238795325112867f, kS1 = -0.3826834323650898f;
        float kC2 = 0.7071067811865475f, kS2 = -0.7071067811865475f;
        float kC3 = 0.3826834323650898f, kS3 = -0.9238795325112867f;
        float kC6 = -0.7071067811865475f, kS6 = -0.7071067811865475f;
        float kC9 = -0.9238795325112867f, kS9 =  0.3826834323650898f;
        float kNeg1 = -1.0f;
        set_vector_mask(~0ULL, ~0ULL);
        // n0 = 0 copy
        vadds(aRe,       rawBuf,         0.0f, 1, 1, 1, 8, 8);
        vadds(aRe + 64U, rawBuf + 2048U, 0.0f, 1, 1, 1, 8, 8);
        vadds(aIm,       rawBuf +   64U, 0.0f, 1, 1, 1, 8, 8);
        vadds(aIm + 64U, rawBuf + 2112U, 0.0f, 1, 1, 1, 8, 8);
        // Vectorized W_1024^(n0 * k1): 8 x repeat=15 replaces 120 x repeat=1!
        vmul(aRe + 128U, rawBuf +  128U, twRe, 15, 1, 1, 1, 16, 16, 8);
        vmul(aRe + 192U, rawBuf + 2176U, twRe, 15, 1, 1, 1, 16, 16, 8);
        vmul(aIm + 128U, rawBuf +  128U, twIm, 15, 1, 1, 1, 16, 16, 8);
        vmul(aIm + 192U, rawBuf + 2176U, twIm, 15, 1, 1, 1, 16, 16, 8);
        pipe_barrier(PIPE_V);
        vmla(aRe + 128U, rawBuf +  192U, twNeg, 15, 1, 1, 1, 16, 16, 8);
        vmla(aRe + 192U, rawBuf + 2240U, twNeg, 15, 1, 1, 1, 16, 16, 8);
        vmla(aIm + 128U, rawBuf +  192U, twRe,  15, 1, 1, 1, 16, 16, 8);
        vmla(aIm + 192U, rawBuf + 2240U, twRe,  15, 1, 1, 1, 16, 16, 8);
        pipe_barrier(PIPE_V);

        // Radix-16 (4 x 4) on [4_a, 4_b, 128] -> bRe/bIm [2_rows, 16_k0, 64_k1]!
        // Stage 1: Radix-4 along 4_a (each slice is 4*128 = 512 floats = 8 reps!)
        vadd(t0 + 0U * S4, aRe +    0U, aRe + 1024U, 8, 1, 1, 1, 8, 8, 8);
        vadd(t1 + 0U * S4, aIm +    0U, aIm + 1024U, 8, 1, 1, 1, 8, 8, 8);
        vadd(t0 + 1U * S4, aRe +  512U, aRe + 1536U, 8, 1, 1, 1, 8, 8, 8);
        vadd(t1 + 1U * S4, aIm +  512U, aIm + 1536U, 8, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 2U * S4, aRe +    0U, aRe + 1024U, 8, 1, 1, 1, 8, 8, 8);
        vsub(t1 + 2U * S4, aIm +    0U, aIm + 1024U, 8, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 3U * S4, aRe +  512U, aRe + 1536U, 8, 1, 1, 1, 8, 8, 8);
        vsub(t1 + 3U * S4, aIm +  512U, aIm + 1536U, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(bRe +    0U, t0 + 0U * S4, t0 + 1U * S4, 8, 1, 1, 1, 8, 8, 8);
        vadd(bIm +    0U, t1 + 0U * S4, t1 + 1U * S4, 8, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 1024U, t0 + 0U * S4, t0 + 1U * S4, 8, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 1024U, t1 + 0U * S4, t1 + 1U * S4, 8, 1, 1, 1, 8, 8, 8);
        vadd(bRe +  512U, t0 + 2U * S4, t1 + 3U * S4, 8, 1, 1, 1, 8, 8, 8);
        vsub(bIm +  512U, t1 + 2U * S4, t0 + 3U * S4, 8, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 1536U, t0 + 2U * S4, t1 + 3U * S4, 8, 1, 1, 1, 8, 8, 8);
        vadd(bIm + 1536U, t1 + 2U * S4, t0 + 3U * S4, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Twiddle W_16^(ka * b) on [4_ka, 4_b, 128]: bb=0 stays in bRe/bIm (0 copy!), ka=0 copies bb=1..3 (rep=6), (2,2)=-j!
        vadds(aRe + 128U, bRe + 128U, 0.0f, 6, 1, 1, 8, 8);
        vadds(aIm + 128U, bIm + 128U, 0.0f, 6, 1, 1, 8, 8);
        // ka=1: bb=1 (W^1), bb=2 (W^2), bb=3 (W^3)
        vmuls(aRe +  640U, bRe +  640U, kC1, 2, 1, 1, 8, 8); vmuls(aIm +  640U, bRe +  640U, kS1, 2, 1, 1, 8, 8);
        vmuls(aRe +  768U, bRe +  768U, kC2, 2, 1, 1, 8, 8); vmuls(aIm +  768U, bRe +  768U, kS2, 2, 1, 1, 8, 8);
        vmuls(aRe +  896U, bRe +  896U, kC3, 2, 1, 1, 8, 8); vmuls(aIm +  896U, bRe +  896U, kS3, 2, 1, 1, 8, 8);
        // ka=2: bb=1 (W^2), bb=2 (-j), bb=3 (W^6)
        vmuls(aRe + 1152U, bRe + 1152U, kC2, 2, 1, 1, 8, 8); vmuls(aIm + 1152U, bRe + 1152U, kS2, 2, 1, 1, 8, 8);
        vadds(aRe + 1280U, bIm + 1280U, 0.0f, 2, 1, 1, 8, 8); vmuls(aIm + 1280U, bRe + 1280U, kNeg1, 2, 1, 1, 8, 8);
        vmuls(aRe + 1408U, bRe + 1408U, kC6, 2, 1, 1, 8, 8); vmuls(aIm + 1408U, bRe + 1408U, kS6, 2, 1, 1, 8, 8);
        // ka=3: bb=1 (W^3), bb=2 (W^6), bb=3 (W^9)
        vmuls(aRe + 1664U, bRe + 1664U, kC3, 2, 1, 1, 8, 8); vmuls(aIm + 1664U, bRe + 1664U, kS3, 2, 1, 1, 8, 8);
        vmuls(aRe + 1792U, bRe + 1792U, kC6, 2, 1, 1, 8, 8); vmuls(aIm + 1792U, bRe + 1792U, kS6, 2, 1, 1, 8, 8);
        vmuls(aRe + 1920U, bRe + 1920U, kC9, 2, 1, 1, 8, 8); vmuls(aIm + 1920U, bRe + 1920U, kS9, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(aRe +  640U, bIm +  640U, -kS1, 2, 1, 1, 8, 8); vaxpy(aIm +  640U, bIm +  640U, kC1, 2, 1, 1, 8, 8);
        vaxpy(aRe +  768U, bIm +  768U, -kS2, 2, 1, 1, 8, 8); vaxpy(aIm +  768U, bIm +  768U, kC2, 2, 1, 1, 8, 8);
        vaxpy(aRe +  896U, bIm +  896U, -kS3, 2, 1, 1, 8, 8); vaxpy(aIm +  896U, bIm +  896U, kC3, 2, 1, 1, 8, 8);
        vaxpy(aRe + 1152U, bIm + 1152U, -kS2, 2, 1, 1, 8, 8); vaxpy(aIm + 1152U, bIm + 1152U, kC2, 2, 1, 1, 8, 8);
        vaxpy(aRe + 1408U, bIm + 1408U, -kS6, 2, 1, 1, 8, 8); vaxpy(aIm + 1408U, bIm + 1408U, kC6, 2, 1, 1, 8, 8);
        vaxpy(aRe + 1664U, bIm + 1664U, -kS3, 2, 1, 1, 8, 8); vaxpy(aIm + 1664U, bIm + 1664U, kC3, 2, 1, 1, 8, 8);
        vaxpy(aRe + 1792U, bIm + 1792U, -kS6, 2, 1, 1, 8, 8); vaxpy(aIm + 1792U, bIm + 1792U, kC6, 2, 1, 1, 8, 8);
        vaxpy(aRe + 1920U, bIm + 1920U, -kS9, 2, 1, 1, 8, 8); vaxpy(aIm + 1920U, bIm + 1920U, kC9, 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Stage 2: Radix-4 along 4_b (bb=0 reads bRe/bIm directly!) -> t0/t1 [4, 4_ka, 2_rows, 64_k1]
        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            uint32_t rOff = r * 64U;
            vadd(t0 + 0U * S4 + rOff, bRe +   0U + rOff, aRe + 256U + rOff, 4, 1, 1, 1, 16, 64, 64);
            vadd(t1 + 0U * S4 + rOff, bIm +   0U + rOff, aIm + 256U + rOff, 4, 1, 1, 1, 16, 64, 64);
            vadd(t0 + 1U * S4 + rOff, aRe + 128U + rOff, aRe + 384U + rOff, 4, 1, 1, 1, 16, 64, 64);
            vadd(t1 + 1U * S4 + rOff, aIm + 128U + rOff, aIm + 384U + rOff, 4, 1, 1, 1, 16, 64, 64);
            vsub(t0 + 2U * S4 + rOff, bRe +   0U + rOff, aRe + 256U + rOff, 4, 1, 1, 1, 16, 64, 64);
            vsub(t1 + 2U * S4 + rOff, bIm +   0U + rOff, aIm + 256U + rOff, 4, 1, 1, 1, 16, 64, 64);
            vsub(t0 + 3U * S4 + rOff, aRe + 128U + rOff, aRe + 384U + rOff, 4, 1, 1, 1, 16, 64, 64);
            vsub(t1 + 3U * S4 + rOff, aIm + 128U + rOff, aIm + 384U + rOff, 4, 1, 1, 1, 16, 64, 64);
        }
        pipe_barrier(PIPE_V);
        // Output k0 = kb*4 + ka -> bRe/bIm [2_rows, 4_kb, 4_ka, 64_k1]
        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            uint32_t dR = r * 1024U, sR = r * 64U;
            vadd(bRe + dR +   0U, t0 + 0U * S4 + sR, t0 + 1U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
            vadd(bIm + dR +   0U, t1 + 0U * S4 + sR, t1 + 1U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
            vsub(bRe + dR + 512U, t0 + 0U * S4 + sR, t0 + 1U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
            vsub(bIm + dR + 512U, t1 + 0U * S4 + sR, t1 + 1U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
            vadd(bRe + dR + 256U, t0 + 2U * S4 + sR, t1 + 3U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
            vsub(bIm + dR + 256U, t1 + 2U * S4 + sR, t0 + 3U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
            vsub(bRe + dR + 768U, t0 + 2U * S4 + sR, t1 + 3U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
            vadd(bIm + dR + 768U, t1 + 2U * S4 + sR, t0 + 3U * S4 + sR, 4, 1, 1, 1, 8, 16, 16);
        }
        pipe_barrier(PIPE_V);
    }
}

// ---- Main Unified Hybrid Engine (R = 4 -> 256x256, R = 8 -> 512x512, R = 16 -> 1024x1024) ----
template <uint32_t R, uint32_t H = 1U, bool BYPASS_L2 = (R != 4U)>
__aicore__ inline void RunHybridFwd(GM_ADDR x, GM_ADDR y, uint32_t B, uint32_t grid) {
    __gm__ float* xGm  = ReadOnlyX<BYPASS_L2>(x);
    __gm__ float* yGm  = reinterpret_cast<__gm__ float*>(y);
    __gm__ half*  yGmH = reinterpret_cast<__gm__ half*>(y);
    constexpr uint32_t N = R * 64U;
    constexpr uint64_t kBatchFloats = static_cast<uint64_t>(N) * N * 2ULL;
    constexpr uint64_t kBatchHalfs  = kBatchFloats * 2ULL;

    if ASCEND_IS_AIV {
        set_mask_norm();
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        uint32_t sub = static_cast<uint32_t>(get_subblockid());
        if (cid >= grid) return;
        uint32_t numAiv = grid << 1;
        uint32_t aid = (cid << 1) + sub;

        // ==================== PHASE 1: AIV1 (R-pt FFT along N + Twiddle + Repack -> y) ====================
        if constexpr (R == 4U) {
            __ubuf__ float* raw0   = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));       // 16KB
            __ubuf__ float* raw1   = reinterpret_cast<__ubuf__ float*>(uintptr_t(16384));   // 16KB
            __ubuf__ float* uRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(33024));   // BG1 9216B
            __ubuf__ float* uIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(42496));   // BG2 9216B
            __ubuf__ float* t0     = reinterpret_cast<__ubuf__ float*>(uintptr_t(51968));   // BG3 9216B (4*576*4=9216B!)
            __ubuf__ float* t1     = reinterpret_cast<__ubuf__ float*>(uintptr_t(61440));   // BG0 9216B
            __ubuf__ float* bRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(70912));   // BG1 8192B
            __ubuf__ float* bIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(79360));   // BG2 8192B
            __ubuf__ float* twRe   = reinterpret_cast<__ubuf__ float*>(uintptr_t(88064));   // 192*3 floats = 2304B
            __ubuf__ float* twIm   = twRe + 192U;
            __ubuf__ float* twNeg  = twRe + 384U;

            copy_gm_to_ubuf(twRe, const_cast<__gm__ float*>(kTw256.re), 0, 1, 72, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            // H=2 (C10) / H=1 (C15) compile-time AIV1
            uint32_t halfChunks = (B / H) * 32U;
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            for (uint32_t h = 0U; h < H; ++h) {
                uint32_t cBase  = h * halfChunks;
                uint32_t cStart = cBase + (halfChunks * aid) / numAiv;
                uint32_t cEnd   = cBase + (halfChunks * (aid + 1U)) / numAiv;
                if (cStart < cEnd) {
                    uint32_t b0 = cStart >> 5, r1_0 = (cStart & 31U) * 2U;
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf(raw0, xGm + static_cast<uint64_t>(b0) * kBatchFloats + static_cast<uint64_t>(r1_0) * 512ULL, 0, 4, 128, 3968, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }

                for (uint32_t cc = cStart; cc < cEnd; ++cc) {
                    uint32_t p = (cc - cStart) & 1U;
                    event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                    __ubuf__ float* raw = p ? raw1 : raw0;
                    if (cc + 1U < cEnd) {
                        uint32_t nb = (cc + 1U) >> 5, nr1 = ((cc + 1U) & 31U) * 2U;
                        event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                        __ubuf__ float* nRaw = p ? raw0 : raw1;
                        wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                        copy_gm_to_ubuf(nRaw, xGm + static_cast<uint64_t>(nb) * kBatchFloats + static_cast<uint64_t>(nr1) * 512ULL, 0, 4, 128, 3968, 0);
                        set_flag(PIPE_MTE2, PIPE_V, nEv);
                    }
                    uint32_t b = cc >> 5, r1s = (cc & 31U) * 2U;
                    wait_flag(PIPE_MTE2, PIPE_V, ev);
                    set_vector_mask(~0ULL, ~0ULL);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(uRe), reinterpret_cast<__ubuf__ uint32_t*>(raw), reinterpret_cast<__ubuf__ uint32_t*>(raw), 64, 1, 1, 8, 0);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(uIm), reinterpret_cast<__ubuf__ uint32_t*>(raw), reinterpret_cast<__ubuf__ uint32_t*>(raw), 64, 1, 2, 8, 0);
                    pipe_barrier(PIPE_V);

                    constexpr uint32_t S = 512U;
                    vadd(t0 + 0U * S, uRe + 0U * S, uRe + 2U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 0U * S, uIm + 0U * S, uIm + 2U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(t0 + 1U * S, uRe + 1U * S, uRe + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 1U * S, uIm + 1U * S, uIm + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 2U * S, uRe + 0U * S, uRe + 2U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 2U * S, uIm + 0U * S, uIm + 2U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 3U * S, uRe + 1U * S, uRe + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 3U * S, uIm + 1U * S, uIm + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    vadd(bRe + 0U * S, t0 + 0U * S, t0 + 1U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 0U * S, t1 + 0U * S, t1 + 1U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 2U * S, t0 + 0U * S, t0 + 1U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 2U * S, t1 + 0U * S, t1 + 1U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 1U * S, t0 + 2U * S, t1 + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 1U * S, t1 + 2U * S, t0 + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 3U * S, t0 + 2U * S, t1 + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 3U * S, t1 + 2U * S, t0 + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    float cV[6], sV[6];
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 4U; ++kr0)
                        #pragma unroll
                        for (uint32_t dr1 = 0U; dr1 < 2U; ++dr1) {
                            uint32_t id = (kr0 - 1U) * 2U + dr1;
                            uint32_t twI = (kr0 - 1U) * 64U + r1s + dr1;
                            cV[id] = twRe[twI]; sV[id] = twIm[twI];
                            uint32_t off = kr0 * S + dr1 * 256U;
                            vmuls(t0 + off, bRe + off, cV[id], 4, 1, 1, 8, 8);
                            vmuls(t1 + off, bRe + off, sV[id], 4, 1, 1, 8, 8);
                        }
                    pipe_barrier(PIPE_V);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 4U; ++kr0)
                        #pragma unroll
                        for (uint32_t dr1 = 0U; dr1 < 2U; ++dr1) {
                            uint32_t id = (kr0 - 1U) * 2U + dr1;
                            uint32_t off = kr0 * S + dr1 * 256U;
                            vaxpy(t0 + off, bIm + off, -sV[id], 4, 1, 1, 8, 8);
                            vaxpy(t1 + off, bIm + off,  cV[id], 4, 1, 1, 8, 8);
                        }
                    pipe_barrier(PIPE_V);

                    uint64_t sa[16], da[16];
                    #pragma unroll
                    for (uint32_t dr1 = 0U; dr1 < 2U; ++dr1)
                        #pragma unroll
                        for (uint32_t kr0 = 0U; kr0 < 4U; ++kr0) {
                            __ubuf__ float* sRe = ((kr0 == 0U) ? bRe : t0) + kr0 * S + dr1 * 256U;
                            __ubuf__ float* sIm = ((kr0 == 0U) ? bIm : t1) + kr0 * S + dr1 * 256U;
                            __ubuf__ float* dst = raw + (dr1 * 4U + kr0) * 512U;
                            #pragma unroll
                            for (uint32_t i = 0U; i < 8U; ++i) {
                                sa[i]      = reinterpret_cast<uint64_t>(sRe + i * 8U);
                                sa[i + 8U] = reinterpret_cast<uint64_t>(sIm + i * 8U);
                            }
                            #pragma unroll
                            for (uint32_t j = 0U; j < 4U; ++j) {
                                da[2U * j]            = reinterpret_cast<uint64_t>(dst + j * 128U +  0U);
                                da[2U * j + 1U]       = reinterpret_cast<uint64_t>(dst + j * 128U + 64U);
                                da[2U * (j + 4U)]     = reinterpret_cast<uint64_t>(dst + j * 128U +  8U);
                                da[2U * (j + 4U) + 1U]= reinterpret_cast<uint64_t>(dst + j * 128U + 72U);
                            }
                            set_va_reg_sb(VA0, da); set_va_reg_sb(VA1, da + 8);
                            set_va_reg_sb(VA2, sa); set_va_reg_sb(VA3, sa + 8);
                            scatter_vnchwconv_b32(VA0, VA2, 4, 2, 8);
                        }
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE3, ev);
                    wait_flag(PIPE_V, PIPE_MTE3, ev);
                    copy_ubuf_to_gm(yGm + static_cast<uint64_t>(b) * kBatchFloats + static_cast<uint64_t>(r1s) * 2048ULL, raw, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(4U + (h & 1U));
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

            // ==================== PHASE 3: H-way AIV2 (R=4) ====================
            InitInterleaveF32_VA(bRe, bIm, t0, t1);
            uint32_t halfWaves = (B / H) * 16U;
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            for (uint32_t h = 0U; h < H; ++h) {
                uint32_t effCid = ((h & 1U) == 0U) ? cid : (grid - 1U - cid);
                uint32_t wStart = h * halfWaves + (halfWaves * effCid) / grid;
                uint32_t wEnd   = h * halfWaves + (halfWaves * (effCid + 1U)) / grid;
                if constexpr (H > 1U) { if (h + 1U < H) CrossCoreWaitFlag(10U + (h & 1U)); }
                if (wStart < wEnd) {
                    if constexpr (H == 1U) CrossCoreWaitFlag(10U);
                    else if (h + 1U == H) CrossCoreWaitFlag(12U);
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf(raw0, yGm + static_cast<uint64_t>(wStart) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
                for (uint32_t w = wStart; w < wEnd; ++w) {
                    uint32_t wi = w - wStart;
                    uint32_t p = wi & 1U;
                    event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                    __ubuf__ float* wBuf = p ? raw1 : raw0;
                    uint64_t wOff = static_cast<uint64_t>(w) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL;
                    wait_flag(PIPE_MTE2, PIPE_V, ev);
                    Aiv2Wave_R4_8Rows(wBuf, uRe, uIm, bRe, bIm, t0, t1, twRe, twIm, twNeg);
                    if (w + 1U < wEnd) {
                        event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                        __ubuf__ float* nBuf = p ? raw0 : raw1;
                        if constexpr (H == 1U) CrossCoreWaitFlag(10U + ((wi + 1U) & 3U));
                        else if (h + 1U == H) CrossCoreWaitFlag(12U + ((wi + 1U) & 3U));
                        wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                        copy_gm_to_ubuf(nBuf, yGm + static_cast<uint64_t>(w + 1U) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                        set_flag(PIPE_MTE2, PIPE_V, nEv);
                    }
                    InterleaveF32_2048(wBuf, bRe, bIm, t0, t1);
                    set_flag(PIPE_V, PIPE_MTE3, ev);
                    wait_flag(PIPE_V, PIPE_MTE3, ev);
                    copy_ubuf_to_gm(yGm + wOff, wBuf, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
                }
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        } else if constexpr (R == 8U) {
            // C11 [4, 512, 512]: 32 KB double-buffered AIV1 (Radix-8 + W_512 + Repack)!
            __ubuf__ float* raw0   = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));       // 32KB
            __ubuf__ float* raw1   = reinterpret_cast<__ubuf__ float*>(uintptr_t(32768));   // 32KB
            __ubuf__ float* uRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(65792));   // BG1 18432B
            __ubuf__ float* uIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(84480));   // BG2 18432B
            __ubuf__ float* t0     = reinterpret_cast<__ubuf__ float*>(uintptr_t(103168));  // BG3 18432B
            __ubuf__ float* t1     = reinterpret_cast<__ubuf__ float*>(uintptr_t(121856));  // BG0 18432B
            __ubuf__ float* bRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(140544));  // 16384B
            __ubuf__ float* bIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(157184));  // 16384B
            __ubuf__ float* twRe   = reinterpret_cast<__ubuf__ float*>(uintptr_t(174080));  // 448*3 floats = 5376B
            __ubuf__ float* twIm   = twRe + 448U;
            __ubuf__ float* twNeg  = twRe + 896U;

            copy_gm_to_ubuf(twRe, const_cast<__gm__ float*>(kTw512.re), 0, 1, 168, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            // Hoist VA0..VA1 (m0=0..3), VA4..VA5 (m0=4..7), and precompute sa for raw0/raw1 ONCE!
            uint64_t sa0P[2][16], sa1P[2][16];
            {
                uint64_t da0[16], da1[16];
                #pragma unroll
                for (uint32_t k = 0U; k < 4U; ++k) {
                    da0[4U * k + 0U] = reinterpret_cast<uint64_t>(uRe + k * 512U);
                    da0[4U * k + 1U] = reinterpret_cast<uint64_t>(uRe + k * 512U + 8U);
                    da0[4U * k + 2U] = reinterpret_cast<uint64_t>(uIm + k * 512U);
                    da0[4U * k + 3U] = reinterpret_cast<uint64_t>(uIm + k * 512U + 8U);
                    da1[4U * k + 0U] = reinterpret_cast<uint64_t>(uRe + (k + 4U) * 512U);
                    da1[4U * k + 1U] = reinterpret_cast<uint64_t>(uRe + (k + 4U) * 512U + 8U);
                    da1[4U * k + 2U] = reinterpret_cast<uint64_t>(uIm + (k + 4U) * 512U);
                    da1[4U * k + 3U] = reinterpret_cast<uint64_t>(uIm + (k + 4U) * 512U + 8U);
                }
                set_va_reg_sb(VA0, da0); set_va_reg_sb(VA1, da0 + 8);
                set_va_reg_sb(VA4, da1); set_va_reg_sb(VA5, da1 + 8);
                #pragma unroll
                for (uint32_t i = 0U; i < 16U; ++i) {
                    sa0P[0][i] = reinterpret_cast<uint64_t>(raw0 + i * 16U);
                    sa1P[0][i] = reinterpret_cast<uint64_t>(raw0 + i * 16U + 8U);
                    sa0P[1][i] = reinterpret_cast<uint64_t>(raw1 + i * 16U);
                    sa1P[1][i] = reinterpret_cast<uint64_t>(raw1 + i * 16U + 8U);
                }
            }

            // H=2 / H=1 compile-time AIV1 (R=8)
            uint32_t halfChunks = (B / H) * 64U;
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            for (uint32_t h = 0U; h < H; ++h) {
                uint32_t effAid = ((h & 1U) == 0U) ? aid : (numAiv - 1U - aid);
                uint32_t cBase  = h * halfChunks;
                uint32_t cStart = cBase + (halfChunks * effAid) / numAiv;
                uint32_t cEnd   = cBase + (halfChunks * (effAid + 1U)) / numAiv;
                if (cStart < cEnd) {
                    uint32_t b0 = cStart >> 6, r1_0 = cStart & 63U;
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf(raw0, xGm + static_cast<uint64_t>(b0) * kBatchFloats + static_cast<uint64_t>(r1_0) * 1024ULL, 0, 8, 128, 8064, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }

                for (uint32_t cc = cStart; cc < cEnd; ++cc) {
                    uint32_t p = (cc - cStart) & 1U;
                    event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                    __ubuf__ float* raw = p ? raw1 : raw0;
                    if (cc + 1U < cEnd) {
                        uint32_t nb = (cc + 1U) >> 6, nr1 = (cc + 1U) & 63U;
                        event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                        __ubuf__ float* nRaw = p ? raw0 : raw1;
                        wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                        copy_gm_to_ubuf(nRaw, xGm + static_cast<uint64_t>(nb) * kBatchFloats + static_cast<uint64_t>(nr1) * 1024ULL, 0, 8, 128, 8064, 0);
                        set_flag(PIPE_MTE2, PIPE_V, nEv);
                    }
                    uint32_t b = cc >> 6, r1 = cc & 63U;
                    // Hoist twiddle scalar reads while waiting for MTE2!
                    float cV[7], sV[7];
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                        uint32_t twI = (kr0 - 1U) * 64U + r1;
                        cV[kr0 - 1U] = twRe[twI];
                        sV[kr0 - 1U] = twIm[twI];
                    }
                    set_va_reg_sb(VA2, sa0P[p]); set_va_reg_sb(VA3, sa0P[p] + 8);
                    set_va_reg_sb(VA6, sa1P[p]); set_va_reg_sb(VA7, sa1P[p] + 8);

                    wait_flag(PIPE_MTE2, PIPE_V, ev);
                    // Fused Deinterleave + Transpose [r0=8, m1=64, m0=8, Re/Im=2] -> [m0=8, r0=8, m1=64] in 2 vnchwconv!
                    scatter_vnchwconv_b32(VA0, VA2, 32, 2, 32);
                    scatter_vnchwconv_b32(VA4, VA6, 32, 2, 32);
                    pipe_barrier(PIPE_V);

                    set_vector_mask(~0ULL, ~0ULL);
                    constexpr uint32_t S = 512U, SP = 576U;
                    float cPos = kInvSqrt2;
                    #pragma unroll
                    for (uint32_t j = 0U; j < 4U; ++j) {
                        vadd(t0 + j * SP,        uRe + j * 64U, uRe + (j + 4U) * 64U, 8, 1, 1, 1, 8, 64, 64);
                        vadd(t1 + j * SP,        uIm + j * 64U, uIm + (j + 4U) * 64U, 8, 1, 1, 1, 8, 64, 64);
                        vsub(t0 + (j + 4U) * SP, uRe + j * 64U, uRe + (j + 4U) * 64U, 8, 1, 1, 1, 8, 64, 64);
                        vsub(t1 + (j + 4U) * SP, uIm + j * 64U, uIm + (j + 4U) * 64U, 8, 1, 1, 1, 8, 64, 64);
                    }
                    pipe_barrier(PIPE_V);
                    vadd(uRe + 0U * SP, t0 + 0U * SP, t0 + 2U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(uIm + 0U * SP, t1 + 0U * SP, t1 + 2U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(uRe + 1U * SP, t0 + 1U * SP, t0 + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(uIm + 1U * SP, t1 + 1U * SP, t1 + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(uRe + 2U * SP, t0 + 0U * SP, t0 + 2U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(uIm + 2U * SP, t1 + 0U * SP, t1 + 2U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(uRe + 3U * SP, t0 + 1U * SP, t0 + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(uIm + 3U * SP, t1 + 1U * SP, t1 + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    {
                        __ubuf__ float* d0r = t0 + 4U * SP; __ubuf__ float* d0i = t1 + 4U * SP;
                        __ubuf__ float* d1r = t0 + 5U * SP; __ubuf__ float* d1i = t1 + 5U * SP;
                        __ubuf__ float* d2r = t0 + 6U * SP; __ubuf__ float* d2i = t1 + 6U * SP;
                        __ubuf__ float* d3r = t0 + 7U * SP; __ubuf__ float* d3i = t1 + 7U * SP;
                        vadd(uRe + 5U * SP, d1r, d1i, 8, 1, 1, 1, 8, 8, 8);
                        vsub(uIm + 5U * SP, d1i, d1r, 8, 1, 1, 1, 8, 8, 8);
                        vsub(uRe + 7U * SP, d3i, d3r, 8, 1, 1, 1, 8, 8, 8);
                        vadd(uIm + 7U * SP, d3r, d3i, 8, 1, 1, 1, 8, 8, 8);
                        vadd(uRe + 4U * SP, d0r, d2i, 8, 1, 1, 1, 8, 8, 8);
                        vsub(uIm + 4U * SP, d0i, d2r, 8, 1, 1, 1, 8, 8, 8);
                        vsub(uRe + 6U * SP, d0r, d2i, 8, 1, 1, 1, 8, 8, 8);
                        vadd(uIm + 6U * SP, d0i, d2r, 8, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    vadd(t0 + 0U * SP, uRe + 5U * SP, uRe + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 1U * SP, uIm + 5U * SP, uIm + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 2U * SP, uRe + 5U * SP, uRe + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(t0 + 3U * SP, uIm + 5U * SP, uIm + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    // kr0 = 0 writes DIRECTLY to raw (dstRepStride = 16 -> [m0=8, Re(64), Im(64)])!
                    vadd(raw +    0U,  uRe + 0U * SP, uRe + 1U * SP, 8, 1, 1, 1, 16, 8, 8);
                    vadd(raw +   64U,  uIm + 0U * SP, uIm + 1U * SP, 8, 1, 1, 1, 16, 8, 8);
                    vsub(bRe + 4U * S, uRe + 0U * SP, uRe + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 4U * S, uIm + 0U * SP, uIm + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 2U * S, uRe + 2U * SP, uIm + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 2U * S, uIm + 2U * SP, uRe + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 6U * S, uRe + 2U * SP, uIm + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 6U * S, uIm + 2U * SP, uRe + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmuls(t0, t0, cPos, 36, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(bRe + 1U * S, uRe + 4U * SP, t0 + 0U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 1U * S, uIm + 4U * SP, t0 + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 5U * S, uRe + 4U * SP, t0 + 0U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 5U * S, uIm + 4U * SP, t0 + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 3U * S, uRe + 6U * SP, t0 + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 3U * S, uIm + 6U * SP, t0 + 2U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 7U * S, uRe + 6U * SP, t0 + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 7U * S, uIm + 6U * SP, t0 + 2U * SP, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    // Twiddle kr0=1..7 writes DIRECTLY into raw[kr0*1024 + m0*128 + {0,64}]! Zero trailing vnchwconv!
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                        uint32_t off = kr0 * S;
                        __ubuf__ float* dst = raw + kr0 * 1024U;
                        vmuls(dst,       bRe + off, cV[kr0 - 1U], 8, 1, 1, 16, 8);
                        vmuls(dst + 64U, bRe + off, sV[kr0 - 1U], 8, 1, 1, 16, 8);
                    }
                    pipe_barrier(PIPE_V);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                        uint32_t off = kr0 * S;
                        __ubuf__ float* dst = raw + kr0 * 1024U;
                        vaxpy(dst,       bIm + off, -sV[kr0 - 1U], 8, 1, 1, 16, 8);
                        vaxpy(dst + 64U, bIm + off,  cV[kr0 - 1U], 8, 1, 1, 16, 8);
                    }
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE3, ev);
                    wait_flag(PIPE_V, PIPE_MTE3, ev);
                    copy_ubuf_to_gm(yGm + static_cast<uint64_t>(b) * kBatchFloats + static_cast<uint64_t>(r1) * 8192ULL, raw, 0, 1, 1024, 0, 0);
                    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(4U + (h & 1U));
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

            // ==================== PHASE 3: H-way AIV2 (R=8, wave-by-wave mode=2 in BOTH h=0 and h=1!) ====================
            InitInterleaveF32_VA(bRe, bIm, t0, t1);
            uint64_t daInt[2][16];
            #pragma unroll
            for (uint32_t c = 0U; c < 8U; ++c) {
                daInt[0][2U * c]      = reinterpret_cast<uint64_t>(raw0 + c * 16U);
                daInt[0][2U * c + 1U] = reinterpret_cast<uint64_t>(raw0 + c * 16U + 8U);
                daInt[1][2U * c]      = reinterpret_cast<uint64_t>(raw1 + c * 16U);
                daInt[1][2U * c + 1U] = reinterpret_cast<uint64_t>(raw1 + c * 16U + 8U);
            }
            uint32_t halfWaves = (B / H) * 64U;
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            for (uint32_t h = 0U; h < H; ++h) {
                uint32_t effCid = ((h & 1U) == 0U) ? cid : (grid - 1U - cid);
                uint32_t wStart = h * halfWaves + (halfWaves * effCid) / grid;
                uint32_t wEnd   = h * halfWaves + (halfWaves * (effCid + 1U)) / grid;
                if (wStart < wEnd) {
                    if constexpr (H == 1U) CrossCoreWaitFlag(10U);
                    else if (h == 0U) CrossCoreWaitFlag(10U);
                    else CrossCoreWaitFlag(12U);
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf(raw0, yGm + static_cast<uint64_t>(wStart) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
                for (uint32_t w = wStart; w < wEnd; ++w) {
                    uint32_t wi = w - wStart;
                    uint32_t p = wi & 1U;
                    event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                    __ubuf__ float* wBuf = p ? raw1 : raw0;
                    uint64_t wOff = static_cast<uint64_t>(w) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL;
                    wait_flag(PIPE_MTE2, PIPE_V, ev);
                    Aiv2Wave_R8_4Rows(wBuf, uRe, uIm, bRe, bIm, t0, t1, twRe, twIm, twNeg);
                    if (w + 1U < wEnd) {
                        event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                        __ubuf__ float* nBuf = p ? raw0 : raw1;
                        if constexpr (H == 1U) CrossCoreWaitFlag(10U + ((wi + 1U) & 3U));
                        else if (h == 0U) CrossCoreWaitFlag(10U + ((wi + 1U) & 1U));
                        else CrossCoreWaitFlag(12U + ((wi + 1U) & 3U));
                        wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                        copy_gm_to_ubuf(nBuf, yGm + static_cast<uint64_t>(w + 1U) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                        set_flag(PIPE_MTE2, PIPE_V, nEv);
                    }
                    scatter_vnchwconv_b32(VA0, VA2, 32, 8, 8);
                    set_va_reg_sb(VA4, daInt[p]); set_va_reg_sb(VA5, daInt[p] + 8);
                    pipe_barrier(PIPE_V);
                    scatter_vnchwconv_b32(VA4, VA6, 32, 16, 8);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE3, ev);
                    wait_flag(PIPE_V, PIPE_MTE3, ev);
                    copy_ubuf_to_gm(yGm + wOff, wBuf, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
                }
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        } else {
            // C13 [1, 1024, 1024]: R = 16! 32 KB double-buffered AIV1 (Radix-16 + W_1024 + Repack)!
            __ubuf__ float* raw0   = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));       // 32KB
            __ubuf__ float* raw1   = reinterpret_cast<__ubuf__ float*>(uintptr_t(32768));   // 32KB
            __ubuf__ float* uRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(65792));   // BG1 18432B
            __ubuf__ float* uIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(84480));   // BG2 18432B
            __ubuf__ float* t0     = reinterpret_cast<__ubuf__ float*>(uintptr_t(103168));  // BG3 18432B
            __ubuf__ float* t1     = reinterpret_cast<__ubuf__ float*>(uintptr_t(121856));  // BG0 18432B
            __ubuf__ float* bRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(140544));  // 16384B
            __ubuf__ float* bIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(157184));  // 16384B
            __ubuf__ float* twRe   = reinterpret_cast<__ubuf__ float*>(uintptr_t(174080));  // 960*3 floats = 11520B (ends 185600)
            __ubuf__ float* twIm   = twRe + 960U;
            __ubuf__ float* twNeg  = twRe + 1920U;

            copy_gm_to_ubuf(twRe, const_cast<__gm__ float*>(kTw1024.re), 0, 1, 360, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            // Hoist da_q0 into VA0..VA1 and da_q1 into VA4..VA5 ONCE!
            uint64_t daQ2[16], daQ3[16];
            {
                uint64_t da0[16], da1[16];
                #pragma unroll
                for (uint32_t k = 0U; k < 4U; ++k) {
                    da0[4U * k + 0U]  = reinterpret_cast<uint64_t>(uRe + k * 16U);
                    da0[4U * k + 1U]  = reinterpret_cast<uint64_t>(uRe + k * 16U + 8U);
                    da0[4U * k + 2U]  = reinterpret_cast<uint64_t>(uIm + k * 16U);
                    da0[4U * k + 3U]  = reinterpret_cast<uint64_t>(uIm + k * 16U + 8U);
                    da1[4U * k + 0U]  = da0[4U * k + 0U] + 256ULL;
                    da1[4U * k + 1U]  = da0[4U * k + 1U] + 256ULL;
                    da1[4U * k + 2U]  = da0[4U * k + 2U] + 256ULL;
                    da1[4U * k + 3U]  = da0[4U * k + 3U] + 256ULL;
                    daQ2[4U * k + 0U] = da0[4U * k + 0U] + 512ULL;
                    daQ2[4U * k + 1U] = da0[4U * k + 1U] + 512ULL;
                    daQ2[4U * k + 2U] = da0[4U * k + 2U] + 512ULL;
                    daQ2[4U * k + 3U] = da0[4U * k + 3U] + 512ULL;
                    daQ3[4U * k + 0U] = da0[4U * k + 0U] + 768ULL;
                    daQ3[4U * k + 1U] = da0[4U * k + 1U] + 768ULL;
                    daQ3[4U * k + 2U] = da0[4U * k + 2U] + 768ULL;
                    daQ3[4U * k + 3U] = da0[4U * k + 3U] + 768ULL;
                }
                set_va_reg_sb(VA0, da0); set_va_reg_sb(VA1, da0 + 8);
                set_va_reg_sb(VA4, da1); set_va_reg_sb(VA5, da1 + 8);
            }

            // 2-half mTile pipeline: mtHalf=0 (mTile 0,1) -> AIC1(mtHalf=0) || AIV1(mtHalf=1) -> AIC1(mtHalf=1)
            uint32_t halfChunks = 128U; // 64 r1 x 2 mTile per half

            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

            for (uint32_t mtHalf = 0U; mtHalf < 2U; ++mtHalf) {
                uint32_t effAid = (mtHalf == 0U) ? aid : (numAiv - 1U - aid);
                uint32_t cStart = (halfChunks * effAid) / numAiv;
                uint32_t cEnd   = (halfChunks * (effAid + 1U)) / numAiv;
                uint32_t mtBase = mtHalf << 1;
                if (cStart < cEnd) {
                    uint32_t r1_0 = cStart >> 1, mt0 = mtBase | (cStart & 1U);
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                    copy_gm_to_ubuf(raw0, xGm + static_cast<uint64_t>(r1_0) * 2048ULL + static_cast<uint64_t>(mt0) * 512ULL, 0, 16, 64, 16320, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
                for (uint32_t cc = cStart; cc < cEnd; ++cc) {
                    uint32_t p = (cc - cStart) & 1U;
                    event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                    __ubuf__ float* raw = p ? raw1 : raw0;
                    if (cc + 1U < cEnd) {
                        uint32_t nr1 = (cc + 1U) >> 1, nmt = mtBase | ((cc + 1U) & 1U);
                        event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                        __ubuf__ float* nRaw = p ? raw0 : raw1;
                        wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                        copy_gm_to_ubuf(nRaw, xGm + static_cast<uint64_t>(nr1) * 2048ULL + static_cast<uint64_t>(nmt) * 512ULL, 0, 16, 64, 16320, 0);
                        set_flag(PIPE_MTE2, PIPE_V, nEv);
                    }
                    uint32_t r1 = cc >> 1, mTile = mtBase | (cc & 1U);
                    // Hoist twiddle scalar reads while waiting for MTE2!
                    float cV[15], sV[15];
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 16U; ++kr0) {
                        uint32_t twI = (kr0 - 1U) * 64U + r1;
                        cV[kr0 - 1U] = twRe[twI];
                        sV[kr0 - 1U] = twIm[twI];
                    }
                    // Hoist sa0 setup BEFORE wait_flag(PIPE_MTE2, PIPE_V, ev)!
                    uint64_t sa[16];
                    #pragma unroll
                    for (uint32_t i = 0U; i < 16U; ++i) sa[i] = reinterpret_cast<uint64_t>(raw + i * 32U);
                    set_va_reg_sb(VA2, sa); set_va_reg_sb(VA3, sa + 8);
                    #pragma unroll
                    for (uint32_t i = 0U; i < 16U; ++i) sa[i] += 32ULL;
                    set_va_reg_sb(VA6, sa); set_va_reg_sb(VA7, sa + 8);

                    wait_flag(PIPE_MTE2, PIPE_V, ev);
                    // Fused Deinterleave + Transpose [r0=16, m1=16, m0=16, Re/Im=2] -> [r0=16, m0=16, m1=16]
                    scatter_vnchwconv_b32(VA0, VA2, 16, 32, 64);
                    scatter_vnchwconv_b32(VA4, VA6, 16, 32, 64);
                    #pragma unroll
                    for (uint32_t i = 0U; i < 16U; ++i) sa[i] += 32ULL;
                    set_va_reg_sb(VA2, sa); set_va_reg_sb(VA3, sa + 8);
                    set_va_reg_sb(VA6, daQ2); set_va_reg_sb(VA7, daQ2 + 8);
                    scatter_vnchwconv_b32(VA6, VA2, 16, 32, 64);
                    #pragma unroll
                    for (uint32_t i = 0U; i < 16U; ++i) sa[i] += 32ULL;
                    set_va_reg_sb(VA2, sa); set_va_reg_sb(VA3, sa + 8);
                    set_va_reg_sb(VA6, daQ3); set_va_reg_sb(VA7, daQ3 + 8);
                    scatter_vnchwconv_b32(VA6, VA2, 16, 32, 64);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~0ULL, ~0ULL);

                    constexpr uint32_t S4 = 1088U;
                    vadd(t0 + 0U * S4, uRe +    0U, uRe + 2048U, 16, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 0U * S4, uIm +    0U, uIm + 2048U, 16, 1, 1, 1, 8, 8, 8);
                    vadd(t0 + 1U * S4, uRe + 1024U, uRe + 3072U, 16, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 1U * S4, uIm + 1024U, uIm + 3072U, 16, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 2U * S4, uRe +    0U, uRe + 2048U, 16, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 2U * S4, uIm +    0U, uIm + 2048U, 16, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 3U * S4, uRe + 1024U, uRe + 3072U, 16, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 3U * S4, uIm + 1024U, uIm + 3072U, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    vadd(bRe +    0U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm +    0U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 2048U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 2048U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 1024U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 1024U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 3072U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 3072U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    // Twiddle W_16^(ka*bb): ZERO copies for ka=0 and bb=0 (read bRe/bIm directly in Stage 2!) + (2,2)=-j!
                    {
                        float kC1 = 0.9238795325112867f, kS1 = -0.3826834323650898f;
                        float kC2 = 0.7071067811865475f, kS2 = -0.7071067811865475f;
                        float kC3 = 0.3826834323650898f, kS3 = -0.9238795325112867f;
                        float kC6 = -0.7071067811865475f, kS6 = -0.7071067811865475f;
                        float kC9 = -0.9238795325112867f, kS9 =  0.3826834323650898f;
                        float kNeg1 = -1.0f;
                        vmuls(uRe + 1280U, bRe + 1280U, kC1, 4, 1, 1, 8, 8); vmuls(uIm + 1280U, bRe + 1280U, kS1, 4, 1, 1, 8, 8);
                        vmuls(uRe + 1536U, bRe + 1536U, kC2, 4, 1, 1, 8, 8); vmuls(uIm + 1536U, bRe + 1536U, kS2, 4, 1, 1, 8, 8);
                        vmuls(uRe + 1792U, bRe + 1792U, kC3, 4, 1, 1, 8, 8); vmuls(uIm + 1792U, bRe + 1792U, kS3, 4, 1, 1, 8, 8);
                        vmuls(uRe + 2304U, bRe + 2304U, kC2, 4, 1, 1, 8, 8); vmuls(uIm + 2304U, bRe + 2304U, kS2, 4, 1, 1, 8, 8);
                        vadds(uRe + 2560U, bIm + 2560U, 0.0f, 4, 1, 1, 8, 8); vmuls(uIm + 2560U, bRe + 2560U, kNeg1, 4, 1, 1, 8, 8);
                        vmuls(uRe + 2816U, bRe + 2816U, kC6, 4, 1, 1, 8, 8); vmuls(uIm + 2816U, bRe + 2816U, kS6, 4, 1, 1, 8, 8);
                        vmuls(uRe + 3328U, bRe + 3328U, kC3, 4, 1, 1, 8, 8); vmuls(uIm + 3328U, bRe + 3328U, kS3, 4, 1, 1, 8, 8);
                        vmuls(uRe + 3584U, bRe + 3584U, kC6, 4, 1, 1, 8, 8); vmuls(uIm + 3584U, bRe + 3584U, kS6, 4, 1, 1, 8, 8);
                        vmuls(uRe + 3840U, bRe + 3840U, kC9, 4, 1, 1, 8, 8); vmuls(uIm + 3840U, bRe + 3840U, kS9, 4, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vaxpy(uRe + 1280U, bIm + 1280U, -kS1, 4, 1, 1, 8, 8); vaxpy(uIm + 1280U, bIm + 1280U, kC1, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 1536U, bIm + 1536U, -kS2, 4, 1, 1, 8, 8); vaxpy(uIm + 1536U, bIm + 1536U, kC2, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 1792U, bIm + 1792U, -kS3, 4, 1, 1, 8, 8); vaxpy(uIm + 1792U, bIm + 1792U, kC3, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 2304U, bIm + 2304U, -kS2, 4, 1, 1, 8, 8); vaxpy(uIm + 2304U, bIm + 2304U, kC2, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 2816U, bIm + 2816U, -kS6, 4, 1, 1, 8, 8); vaxpy(uIm + 2816U, bIm + 2816U, kC6, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 3328U, bIm + 3328U, -kS3, 4, 1, 1, 8, 8); vaxpy(uIm + 3328U, bIm + 3328U, kC3, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 3584U, bIm + 3584U, -kS6, 4, 1, 1, 8, 8); vaxpy(uIm + 3584U, bIm + 3584U, kC6, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 3840U, bIm + 3840U, -kS9, 4, 1, 1, 8, 8); vaxpy(uIm + 3840U, bIm + 3840U, kC9, 4, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);

                    // ka = 0 reads bRe/bIm directly!
                    vadd(t0 + 0U * S4, bRe +   0U, bRe + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 0U * S4, bIm +   0U, bIm + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vadd(t0 + 1U * S4, bRe + 256U, bRe + 768U, 4, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 1U * S4, bIm + 256U, bIm + 768U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 2U * S4, bRe +   0U, bRe + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 2U * S4, bIm +   0U, bIm + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 3U * S4, bRe + 256U, bRe + 768U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 3U * S4, bIm + 256U, bIm + 768U, 4, 1, 1, 1, 8, 8, 8);
                    #pragma unroll
                    for (uint32_t ka = 1U; ka < 4U; ++ka) {
                        uint32_t sB = ka * 1024U, tB = ka * 256U;
                        vadd(t0 + 0U * S4 + tB, bRe + sB +   0U, uRe + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vadd(t1 + 0U * S4 + tB, bIm + sB +   0U, uIm + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vadd(t0 + 1U * S4 + tB, uRe + sB + 256U, uRe + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                        vadd(t1 + 1U * S4 + tB, uIm + sB + 256U, uIm + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t0 + 2U * S4 + tB, bRe + sB +   0U, uRe + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t1 + 2U * S4 + tB, bIm + sB +   0U, uIm + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t0 + 3U * S4 + tB, uRe + sB + 256U, uRe + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t1 + 3U * S4 + tB, uIm + sB + 256U, uIm + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    vadd(bRe +    0U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm +    0U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 2048U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 2048U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 1024U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 1024U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 3072U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 3072U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    // Full mask=64 twiddle into t0/t1 (240 reps instead of 960!) + 4x vadds(mask=32) interleave [Re(16f),Im(16f)] -> raw!
                    vadds(t0, bRe, 0.0f, 4, 1, 1, 8, 8);
                    vadds(t1, bIm, 0.0f, 4, 1, 1, 8, 8);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 16U; ++kr0) {
                        uint32_t off = kr0 * 256U;
                        vmuls(t0 + off, bRe + off, cV[kr0 - 1U], 4, 1, 1, 8, 8);
                        vmuls(t1 + off, bRe + off, sV[kr0 - 1U], 4, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 16U; ++kr0) {
                        uint32_t off = kr0 * 256U;
                        vaxpy(t0 + off, bIm + off, -sV[kr0 - 1U], 4, 1, 1, 8, 8);
                        vaxpy(t1 + off, bIm + off,  cV[kr0 - 1U], 4, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vadds(raw +  0U, t0 + 0U, 0.0f, 64, 4, 2, 16, 8);
                    vadds(raw +  8U, t0 + 8U, 0.0f, 64, 4, 2, 16, 8);
                    vadds(raw + 16U, t1 + 0U, 0.0f, 64, 4, 2, 16, 8);
                    vadds(raw + 24U, t1 + 8U, 0.0f, 64, 4, 2, 16, 8);
                    set_vector_mask(~0ULL, ~0ULL);
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE3, ev);
                    wait_flag(PIPE_V, PIPE_MTE3, ev);
                    uint64_t yBase = static_cast<uint64_t>(r1) * 32768ULL + static_cast<uint64_t>(mtHalf) * 64ULL + static_cast<uint64_t>(mTile & 1U) * 32ULL;
                    copy_ubuf_to_gm(yGm + yBase, raw, 0, 256, 4, 0, 12);
                    set_flag(PIPE_MTE3, PIPE_MTE2, ev);
                }
                CrossCoreSetFlag<2, PIPE_MTE3>(4U + mtHalf);
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

            // ==================== PHASE 3: AIV2 (R=16, hoisted VA + Interleave||MTE2(w+1) prefetch!) ====================
            InitInterleaveF32_VA(bRe, bIm, t0, t1);
            uint64_t daInt[2][16];
            #pragma unroll
            for (uint32_t c = 0U; c < 8U; ++c) {
                daInt[0][2U * c]      = reinterpret_cast<uint64_t>(raw0 + c * 16U);
                daInt[0][2U * c + 1U] = reinterpret_cast<uint64_t>(raw0 + c * 16U + 8U);
                daInt[1][2U * c]      = reinterpret_cast<uint64_t>(raw1 + c * 16U);
                daInt[1][2U * c + 1U] = reinterpret_cast<uint64_t>(raw1 + c * 16U + 8U);
            }
            uint32_t totalWaves = 256U;
            uint32_t wStart = (totalWaves * cid) / grid;
            uint32_t wEnd   = (totalWaves * (cid + 1U)) / grid;
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            if (wStart < wEnd) {
                CrossCoreWaitFlag(10U);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(raw0, yGm + static_cast<uint64_t>(wStart) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            for (uint32_t w = wStart; w < wEnd; ++w) {
                uint32_t wi = w - wStart;
                uint32_t p = wi & 1U;
                event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                __ubuf__ float* wBuf = p ? raw1 : raw0;
                uint64_t wOff = static_cast<uint64_t>(w) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL;
                wait_flag(PIPE_MTE2, PIPE_V, ev);
                Aiv2Wave_R16_2Rows(wBuf, uRe, uIm, bRe, bIm, t0, t1, twRe, twIm, twNeg);
                if (w + 1U < wEnd) {
                    event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                    __ubuf__ float* nBuf = p ? raw0 : raw1;
                    CrossCoreWaitFlag(10U + ((wi + 1U) & 3U));
                    wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                    copy_gm_to_ubuf(nBuf, yGm + static_cast<uint64_t>(w + 1U) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, nEv);
                }
                scatter_vnchwconv_b32(VA0, VA2, 32, 8, 8);
                set_va_reg_sb(VA4, daInt[p]); set_va_reg_sb(VA5, daInt[p] + 8);
                pipe_barrier(PIPE_V);
                scatter_vnchwconv_b32(VA4, VA6, 32, 16, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                copy_ubuf_to_gm(yGm + wOff, wBuf, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        }
    } else if ASCEND_IS_AIC {
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        if (cid >= grid) return;

        set_nd_para(1ULL);
        set_ctrl(sbitset0(get_ctrl(), 46)); // Pure FP32 Cube!
        constexpr uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1, 64, padList, FmatrixMode::FMATRIX_RIGHT);

        constexpr uint32_t kL1W64   = 0U;      // 48 KB (FP16 W_64 Hi+Lo: 6 x 8KB!)
        constexpr uint32_t kL1M64   = 49152U;  // 64 KB (FP32 M_64)
        constexpr uint32_t kL1Base  = 114688U; // 4 slots x 32 KB = 128 KB (FP16 ReHi/ImHi/ReLo/ImLo!)
        constexpr uint32_t kRowStride  = R * R * 128U; // floats: C10/15: 2048, C11: 8192, C13: 32768
        constexpr uint32_t kRowStrideH = R * R * 256U; // halfs:  C10/15: 4096, C11: 16384, C13: 65536

        // Preload W_64 -> L0A (48KB) and FP32 M_64 -> L1 (64KB) during AIV1 (100% hidden!)
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W64)),
                        const_cast<__gm__ float*>(kW64L0A.wRe), 0, 1, 1536, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        const __gm__ float* m64Src = (R == 4U) ? kM64L0B_P4.m64 : ((R == 16U) ? kM64L0B_S32.m64 : kM64L0B.m64);
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1M64)),
                        const_cast<__gm__ float*>(m64Src), 0, 1, 2048, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        load_cbuf_to_ca(reinterpret_cast<__ca__ float*>(uintptr_t(0U)),
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W64)), 0, 96, 1, 0, 0, false, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        __ca__ float* l0AWReF   = reinterpret_cast<__ca__ float*>(uintptr_t(0U));
        __ca__ float* l0AWImF   = reinterpret_cast<__ca__ float*>(uintptr_t(16384U));
        __ca__ float* l0AWNegF  = reinterpret_cast<__ca__ float*>(uintptr_t(32768U));

        // ==================== Compile-time H AIC1 + AIC2 || AIV2 ====================
        constexpr uint32_t kTilesPerB = R * R;
        uint32_t bPerH = B / H;
        uint32_t halfTiles = bPerH * kTilesPerB;
        __cb__ float* l0BM64 = reinterpret_cast<__cb__ float*>(uintptr_t(0U));
        uint32_t totalWi = 0U;

        for (uint32_t h = 0U; h < H; ++h) {
            if (h > 0U) {
                load_cbuf_to_ca(reinterpret_cast<__ca__ float*>(uintptr_t(0U)),
                                reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W64)), 0, 96, 1, 0, 0, false, inc);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            }
            uint32_t effCid = ((h & 1U) == 0U) ? cid : (grid - 1U - cid);
            uint32_t tStart = h * halfTiles + (halfTiles * effCid) / grid;
            uint32_t tEnd   = h * halfTiles + (halfTiles * (effCid + 1U)) / grid;
            uint32_t nTiles = tEnd - tStart;

            if constexpr (R == 16U) {
                for (uint32_t mtHalf = 0U; mtHalf < 2U; ++mtHalf) {
                    CrossCoreWaitFlag(4U + mtHalf);
                    CrossCoreSetFlag<0, PIPE_FIX>(mtHalf);
                    CrossCoreWaitFlag(mtHalf);
                    uint32_t mtCid  = (mtHalf == 0U) ? cid : (grid - 1U - cid);
                    uint32_t mtStart = (halfTiles * mtCid) / grid;
                    uint32_t mtEnd   = (halfTiles * (mtCid + 1U)) / grid;
                    uint32_t mtTiles = mtEnd - mtStart;
                    uint64_t mtOff = static_cast<uint64_t>(mtHalf) * 64ULL;

                    uint32_t pre0 = (mtTiles < 4U) ? mtTiles : 4U;
                    for (uint32_t k = 0U; k < pre0; ++k) {
                        uint32_t tk = mtStart + k;
                        __gm__ float* pRe = yGm + static_cast<uint64_t>(tk) * 128ULL + mtOff;
                        copy_gm_to_cbuf_multi_nd2nz_b32s(
                            reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1Base + k * 16384U)),
                            pRe, 0, 1, 64, 64, 0, kRowStride, 64, 1, 0);
                        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
                    }
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

                    for (uint32_t i = 0U; i < mtTiles; ++i) {
                        uint32_t l1Slot = i & 3U;
                        uint32_t bSlot  = i & 1U;
                        uint32_t cSlot  = i % 3U;
                        event_t eL1     = static_cast<event_t>(2U + l1Slot);
                        event_t eB      = bSlot ? EVENT_ID1 : EVENT_ID0;
                        event_t e1ToM   = bSlot ? EVENT_ID6 : EVENT_ID5;
                        event_t eC      = static_cast<event_t>(cSlot);

                        uint32_t l1BaseSlot = kL1Base + l1Slot * 16384U;
                        uint32_t l0BSlot    = bSlot * 16384U;
                        __cc__ float* l0CRe0 = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U +     0U));
                        __cc__ float* l0CRe1 = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U +  4096U));
                        __cc__ float* l0CIm0 = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U +  8192U));
                        __cc__ float* l0CIm1 = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U + 12288U));

                        wait_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                        wait_flag(PIPE_M,    PIPE_MTE1, eB);
                        LoadL1ToL0B_64x16(l0BSlot +     0U, l1BaseSlot +     0U);
                        LoadL1ToL0B_64x16(l0BSlot +  4096U, l1BaseSlot +  4096U);
                        LoadL1ToL0B_64x16(l0BSlot +  8192U, l1BaseSlot +  8192U);
                        LoadL1ToL0B_64x16(l0BSlot + 12288U, l1BaseSlot + 12288U);
                        set_flag(PIPE_MTE1, PIPE_M, e1ToM);

                        if (i + 4U < mtTiles) {
                            uint32_t tn = mtStart + i + 4U;
                            set_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                            wait_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                            __gm__ float* pRe = yGm + static_cast<uint64_t>(tn) * 128ULL + mtOff;
                            copy_gm_to_cbuf_multi_nd2nz_b32s(
                                reinterpret_cast<__cbuf__ float*>(uintptr_t(l1BaseSlot)),
                                pRe, 0, 1, 64, 64, 0, kRowStride, 64, 1, 0);
                            set_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                        }

                        wait_flag(PIPE_MTE1, PIPE_M, e1ToM);
                        wait_flag(PIPE_FIX,  PIPE_M, eC);
                        uint32_t tc = mtStart + i;
                        __gm__ float* gmRe  = yGm + static_cast<uint64_t>(tc) * 128ULL + mtOff;
                        __cb__ float* pBRe0 = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot +     0U));
                        __cb__ float* pBIm0 = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot +  4096U));
                        __cb__ float* pBRe1 = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot +  8192U));
                        __cb__ float* pBIm1 = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot + 12288U));
                        mad(l0CRe0, l0AWReF,  pBRe0, 64, 64, 16, 0, false, false, true);
                        mad(l0CIm0, l0AWImF,  pBRe0, 64, 64, 16, 0, false, false, true);
                        mad(l0CRe0, l0AWNegF, pBIm0, 64, 64, 16, 0, false, false, false);
                        mad(l0CIm0, l0AWReF,  pBIm0, 64, 64, 16, 0, false, false, false);
                        mad(l0CRe1, l0AWReF,  pBRe1, 64, 64, 16, 0, false, false, true);
                        mad(l0CIm1, l0AWImF,  pBRe1, 64, 64, 16, 0, false, false, true);
                        mad(l0CRe1, l0AWNegF, pBIm1, 64, 64, 16, 0, false, false, false);
                        mad(l0CIm1, l0AWReF,  pBIm1, 64, 64, 16, 0, false, false, false);
                        set_flag(PIPE_M, PIPE_MTE1, eB);
                        set_flag(PIPE_M, PIPE_FIX,  eC);
                        wait_flag(PIPE_M, PIPE_FIX, eC);
                        copy_matrix_cc_to_gm(gmRe, l0CRe0, 0, 64, 64, kRowStride, 64, 0, QuantMode_t::NoQuant, 0, false, true);
                        set_flag(PIPE_FIX, PIPE_M, eC);
                    }
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                }
            } else {
                CrossCoreWaitFlag(4U + (h & 1U));
                CrossCoreSetFlag<0, PIPE_FIX>(0U + (h & 1U));
                CrossCoreWaitFlag(0U + (h & 1U));

                uint32_t pre0 = (nTiles < 4U) ? nTiles : 4U;
                for (uint32_t k = 0U; k < pre0; ++k) {
                    uint32_t tk = tStart + k;
                    __gm__ float* pTk = yGm + static_cast<uint64_t>(tk / kTilesPerB) * kBatchFloats + static_cast<uint64_t>(tk % kTilesPerB) * 128ULL;
                    copy_gm_to_cbuf_multi_nd2nz_b32s(
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1Base + k * 32768U)),
                        pTk, 0, 1, 64, 128, 0, kRowStride, 64, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
                }

                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

                for (uint32_t i = 0U; i < nTiles; ++i) {
                    uint32_t l1Slot = i & 3U;
                    uint32_t bSlot  = i & 1U;
                    uint32_t cSlot  = i % 3U;
                    event_t eL1     = static_cast<event_t>(2U + l1Slot);
                    event_t eB      = bSlot ? EVENT_ID1 : EVENT_ID0;
                    event_t e1ToM   = bSlot ? EVENT_ID6 : EVENT_ID5;
                    event_t eC      = static_cast<event_t>(cSlot);

                    uint32_t l1BaseSlot = kL1Base + l1Slot * 32768U;
                    uint32_t l0BSlot    = bSlot * 32768U;
                    __cc__ float* l0CRe = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 32768U));
                    __cc__ float* l0CIm = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 32768U + 16384U));

                    wait_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                    wait_flag(PIPE_M,    PIPE_MTE1, eB);
                    LoadL1ToL0B_64x64(l0BSlot +     0U, l1BaseSlot +     0U);
                    LoadL1ToL0B_64x64(l0BSlot + 16384U, l1BaseSlot + 16384U);
                    set_flag(PIPE_MTE1, PIPE_M, e1ToM);

                    if (i + 4U < nTiles) {
                        uint32_t tn = tStart + i + 4U;
                        set_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                        wait_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                        __gm__ float* pTn = yGm + static_cast<uint64_t>(tn / kTilesPerB) * kBatchFloats + static_cast<uint64_t>(tn % kTilesPerB) * 128ULL;
                        copy_gm_to_cbuf_multi_nd2nz_b32s(
                            reinterpret_cast<__cbuf__ float*>(uintptr_t(l1BaseSlot)),
                            pTn, 0, 1, 64, 128, 0, kRowStride, 64, 1, 0);
                        set_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                    }

                    wait_flag(PIPE_MTE1, PIPE_M, e1ToM);
                    wait_flag(PIPE_FIX,  PIPE_M, eC);
                    uint32_t tc = tStart + i;
                    __gm__ float* gmRe = yGm + static_cast<uint64_t>(tc / kTilesPerB) * kBatchFloats + static_cast<uint64_t>(tc % kTilesPerB) * 128ULL;
                    __cb__ float* pBRe = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot +     0U));
                    __cb__ float* pBIm = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot + 16384U));
                    mad(l0CRe, l0AWReF,  pBRe, 64, 64, 64, 0, false, false, true);
                    mad(l0CIm, l0AWImF,  pBRe, 64, 64, 64, 0, false, false, true);
                    mad(l0CRe, l0AWNegF, pBIm, 64, 64, 64, 0, false, false, false);
                    mad(l0CIm, l0AWReF,  pBIm, 64, 64, 64, 0, false, false, false);
                    set_flag(PIPE_M, PIPE_MTE1, eB);
                    set_flag(PIPE_M, PIPE_FIX,  eC);
                    wait_flag(PIPE_M, PIPE_FIX, eC);
                    copy_matrix_cc_to_gm(gmRe, l0CRe, 0, 128, 64, kRowStride, 64, 0, QuantMode_t::NoQuant, 0, false, true);
                    set_flag(PIPE_FIX, PIPE_M, eC);
                }
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            }

            // Sync AIC1(h) -> AIC2(h), hiding M_64 L1->L0B inside sync!
            CrossCoreSetFlag<0, PIPE_FIX>(8U + (h & 1U));
            if (h == 0U) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            load_cbuf_to_cb(reinterpret_cast<__cb__ float*>(uintptr_t(0U)),
                            reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1M64)), 0, 128, 1, 0, 0, false, inc);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            CrossCoreWaitFlag(8U + (h & 1U));

            // AIC2(h): exact same (tStart..tEnd) wave range as paired AIV2(h)!
            uint32_t wStart = tStart;
            uint32_t nWaves = nTiles;

            uint32_t pre1 = (nWaves < 4U) ? nWaves : 4U;
            for (uint32_t k = 0U; k < pre1; ++k) {
                copy_gm_to_cbuf_multi_nd2nz_b32s(
                    reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1Base + k * 32768U)),
                    yGm + static_cast<uint64_t>(wStart + k) * 8192ULL, 0, 1, 64, 128, 0, 128, 64, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
            }

            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

            for (uint32_t wi = 0U; wi < nWaves; ++wi) {
                uint32_t l1Slot = wi & 3U;
                uint32_t aSlot  = wi & 1U;
                uint32_t cSlot  = wi % 3U;
                event_t eL1     = static_cast<event_t>(2U + l1Slot);
                event_t eA      = aSlot ? EVENT_ID1 : EVENT_ID0;
                event_t e1ToM   = aSlot ? EVENT_ID6 : EVENT_ID5;
                event_t eC      = static_cast<event_t>(cSlot);

                uint32_t l1Off = kL1Base + l1Slot * 32768U;
                uint32_t l0AOff = aSlot * 32768U;
                __cc__ float* l0C = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 32768U));

                wait_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                wait_flag(PIPE_M,    PIPE_MTE1, eA);
                LoadL1ToL0A_64x128(l0AOff, l1Off);
                set_flag(PIPE_MTE1, PIPE_M, e1ToM);

                if (wi + 4U < nWaves) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    copy_gm_to_cbuf_multi_nd2nz_b32s(
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(l1Off)),
                        yGm + static_cast<uint64_t>(wStart + wi + 4U) * 8192ULL, 0, 1, 64, 128, 0, 128, 64, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                }

                wait_flag(PIPE_MTE1, PIPE_M, e1ToM);
                wait_flag(PIPE_FIX,  PIPE_M, eC);
                mad(l0C, reinterpret_cast<__ca__ float*>(uintptr_t(l0AOff)), l0BM64, 64, 128, 128, 3, false, false, true);
                copy_matrix_cc_to_gm(yGm + static_cast<uint64_t>(wStart + wi) * 8192ULL, l0C, 0, 128, 64, 128, 64, 3, QuantMode_t::NoQuant, 0, false, true);
                if constexpr (H == 1U) {
                    CrossCoreSetFlag<2, PIPE_FIX>(10U + (wi & 3U));
                } else if constexpr (R == 8U) {
                    if (h == 0U) CrossCoreSetFlag<2, PIPE_FIX>(10U + (wi & 1U));
                    else CrossCoreSetFlag<2, PIPE_FIX>(12U + (wi & 3U));
                } else {
                    if (h + 1U == H) CrossCoreSetFlag<2, PIPE_FIX>(12U + (wi & 3U));
                }
                set_flag(PIPE_FIX, PIPE_M, eC);
                set_flag(PIPE_M, PIPE_MTE1, eA);
                ++totalWi;
            }
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            if constexpr (H > 1U && R != 8U) {
                if (h + 1U < H) CrossCoreSetFlag<2, PIPE_FIX>(10U + (h & 1U));
            }
        }
    }
}

// ---- V8 Asymmetric Pure FP32 ZGB Engine: N = 8x32 (32-pt AIC1, 2x faster!), M = 4x64 (fast Radix-4 AIV2!) ----
template <bool BYPASS_L2 = false>
__aicore__ inline void RunHybridFwd256_ZGB(GM_ADDR x, GM_ADDR y, uint32_t B, uint32_t grid) {
    __gm__ float* xGm = ReadOnlyX<BYPASS_L2>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    constexpr uint64_t kBatchFloats = 256ULL * 256ULL * 2ULL;
    uint32_t split2 = (grid == (B << 1)) ? 1U : 0U;

    if ASCEND_IS_AIV {
        set_mask_norm();
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        uint32_t sub = static_cast<uint32_t>(get_subblockid());
        if (cid >= grid) return;

        __ubuf__ float* raw0   = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));       // 16KB
        __ubuf__ float* raw1   = reinterpret_cast<__ubuf__ float*>(uintptr_t(16384));   // 16KB
        __ubuf__ float* uRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(33024));   // BG1 10240B
        __ubuf__ float* uIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(43520));   // BG2 10240B
        __ubuf__ float* t0     = reinterpret_cast<__ubuf__ float*>(uintptr_t(54016));   // BG3 10240B
        __ubuf__ float* t1     = reinterpret_cast<__ubuf__ float*>(uintptr_t(64512));   // BG0 10240B
        __ubuf__ float* bRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(75008));   // BG1 8192B
        __ubuf__ float* bIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(83456));   // BG2 8192B
        __ubuf__ float* tw1Re  = reinterpret_cast<__ubuf__ float*>(uintptr_t(92160));   // 224*3 floats = 2688B (R=8)
        __ubuf__ float* tw1Im  = tw1Re + 224U;
        __ubuf__ float* tw2Re  = reinterpret_cast<__ubuf__ float*>(uintptr_t(95232));   // 192*3 floats = 2304B (R=4)
        __ubuf__ float* tw2Im  = tw2Re + 192U;
        __ubuf__ float* tw2Neg = tw2Re + 384U;

        copy_gm_to_ubuf(tw1Re, const_cast<__gm__ float*>(kTw256_R8.re), 0, 1, 84, 0, 0);
        copy_gm_to_ubuf(tw2Re, const_cast<__gm__ float*>(kTw256.re),    0, 1, 72, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        uint32_t hPart  = split2 ? (cid & 1U) : 0U;
        uint32_t cStart = split2 ? ((hPart * 2U + sub) * 8U) : (sub * 16U);
        uint32_t cEnd   = cStart + (split2 ? 8U : 16U);
        uint32_t wStart = split2 ? (hPart * 8U) : 0U;
        uint32_t nWaves = split2 ? 8U : 16U;
        uint32_t bStart = split2 ? (cid >> 1) : cid;
        uint32_t bStep  = split2 ? (grid >> 1) : grid;

        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        for (uint32_t b = bStart; b < B; b += bStep) {
            uint64_t bOff = static_cast<uint64_t>(b) * kBatchFloats;

            // ==================== PHASE 1: AIV1 (1-shot vnchwconv + full mask=64 Radix-8 + 16KB contiguous write!) ====================
            {
                uint64_t da[16], sa0[16], sa1[16];
                #pragma unroll
                for (uint32_t j = 0U; j < 4U; ++j) {
                    da[4U * j + 0U] = reinterpret_cast<uint64_t>(uRe + j * 512U + 0U);
                    da[4U * j + 1U] = reinterpret_cast<uint64_t>(uRe + j * 512U + 8U);
                    da[4U * j + 2U] = reinterpret_cast<uint64_t>(uIm + j * 512U + 0U);
                    da[4U * j + 3U] = reinterpret_cast<uint64_t>(uIm + j * 512U + 8U);
                }
                #pragma unroll
                for (uint32_t i = 0U; i < 8U; ++i) {
                    sa0[i]      = reinterpret_cast<uint64_t>(raw0 + (2U * i) * 8U);
                    sa0[i + 8U] = reinterpret_cast<uint64_t>(raw0 + (2U * i + 1U) * 8U);
                    sa1[i]      = reinterpret_cast<uint64_t>(raw1 + (2U * i) * 8U);
                    sa1[i + 8U] = reinterpret_cast<uint64_t>(raw1 + (2U * i + 1U) * 8U);
                }
                set_va_reg_sb(VA0, da);  set_va_reg_sb(VA1, da + 8);
                set_va_reg_sb(VA2, sa0); set_va_reg_sb(VA3, sa0 + 8);
                set_va_reg_sb(VA6, sa1); set_va_reg_sb(VA7, sa1 + 8);
            }
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(raw0, xGm + bOff + static_cast<uint64_t>(cStart) * 512ULL, 0, 8, 64, 1984, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }

            for (uint32_t r1 = cStart; r1 < cEnd; ++r1) {
                uint32_t p = (r1 - cStart) & 1U;
                event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                __ubuf__ float* raw = p ? raw1 : raw0;
                if (r1 + 1U < cEnd) {
                    event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                    __ubuf__ float* nRaw = p ? raw0 : raw1;
                    wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                    copy_gm_to_ubuf(nRaw, xGm + bOff + static_cast<uint64_t>(r1 + 1U) * 512ULL, 0, 8, 64, 1984, 0);
                    set_flag(PIPE_MTE2, PIPE_V, nEv);
                }
                float cV[7], sV[7];
                #pragma unroll
                for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                    uint32_t twI = (kr0 - 1U) * 32U + r1;
                    cV[kr0 - 1U] = tw1Re[twI];
                    sV[kr0 - 1U] = tw1Im[twI];
                }
                wait_flag(PIPE_MTE2, PIPE_V, ev);
                set_vector_mask(~0ULL, ~0ULL);
                if (p == 0U) {
                    scatter_vnchwconv_b32(VA0, VA2, 32, 2, 16);
                } else {
                    scatter_vnchwconv_b32(VA0, VA6, 32, 2, 16);
                }
                pipe_barrier(PIPE_V);

                constexpr uint32_t S = 256U, SP = 320U;
                float cPos = kInvSqrt2;
                #pragma unroll
                for (uint32_t j = 0U; j < 4U; ++j) {
                    vadd(t0 + j * SP,        uRe + j * 64U, uRe + (j + 4U) * 64U, 4, 1, 1, 1, 8, 64, 64);
                    vadd(t1 + j * SP,        uIm + j * 64U, uIm + (j + 4U) * 64U, 4, 1, 1, 1, 8, 64, 64);
                    vsub(t0 + (j + 4U) * SP, uRe + j * 64U, uRe + (j + 4U) * 64U, 4, 1, 1, 1, 8, 64, 64);
                    vsub(t1 + (j + 4U) * SP, uIm + j * 64U, uIm + (j + 4U) * 64U, 4, 1, 1, 1, 8, 64, 64);
                }
                pipe_barrier(PIPE_V);
                vadd(uRe + 0U * SP, t0 + 0U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(uIm + 0U * SP, t1 + 0U * SP, t1 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(uRe + 1U * SP, t0 + 1U * SP, t0 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(uIm + 1U * SP, t1 + 1U * SP, t1 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(uRe + 2U * SP, t0 + 0U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(uIm + 2U * SP, t1 + 0U * SP, t1 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(uRe + 3U * SP, t0 + 1U * SP, t0 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(uIm + 3U * SP, t1 + 1U * SP, t1 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                {
                    __ubuf__ float* d0r = t0 + 4U * SP; __ubuf__ float* d0i = t1 + 4U * SP;
                    __ubuf__ float* d1r = t0 + 5U * SP; __ubuf__ float* d1i = t1 + 5U * SP;
                    __ubuf__ float* d2r = t0 + 6U * SP; __ubuf__ float* d2i = t1 + 6U * SP;
                    __ubuf__ float* d3r = t0 + 7U * SP; __ubuf__ float* d3i = t1 + 7U * SP;
                    vadd(uRe + 5U * SP, d1r, d1i, 4, 1, 1, 1, 8, 8, 8);
                    vsub(uIm + 5U * SP, d1i, d1r, 4, 1, 1, 1, 8, 8, 8);
                    vsub(uRe + 7U * SP, d3i, d3r, 4, 1, 1, 1, 8, 8, 8);
                    vadd(uIm + 7U * SP, d3r, d3i, 4, 1, 1, 1, 8, 8, 8);
                    vadd(uRe + 4U * SP, d0r, d2i, 4, 1, 1, 1, 8, 8, 8);
                    vsub(uIm + 4U * SP, d0i, d2r, 4, 1, 1, 1, 8, 8, 8);
                    vsub(uRe + 6U * SP, d0r, d2i, 4, 1, 1, 1, 8, 8, 8);
                    vadd(uIm + 6U * SP, d0i, d2r, 4, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vadd(t0 + 0U * SP, uRe + 5U * SP, uRe + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(t0 + 1U * SP, uIm + 5U * SP, uIm + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(t0 + 2U * SP, uRe + 5U * SP, uRe + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(t0 + 3U * SP, uIm + 5U * SP, uIm + 7U * SP, 4, 1, 1, 1, 8, 8, 8);
                // kr0 = 0 writes DIRECTLY into raw[0..511] (dstRepStride = 16 -> [m0=4, Re(64), Im(64)])!
                vadd(raw +    0U,  uRe + 0U * SP, uRe + 1U * SP, 4, 1, 1, 1, 16, 8, 8);
                vadd(raw +   64U,  uIm + 0U * SP, uIm + 1U * SP, 4, 1, 1, 1, 16, 8, 8);
                vsub(bRe + 4U * S, uRe + 0U * SP, uRe + 1U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(bIm + 4U * S, uIm + 0U * SP, uIm + 1U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(bRe + 2U * S, uRe + 2U * SP, uIm + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(bIm + 2U * S, uIm + 2U * SP, uRe + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(bRe + 6U * S, uRe + 2U * SP, uIm + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(bIm + 6U * S, uIm + 2U * SP, uRe + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vmuls(t0, t0, cPos, 20, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(bRe + 1U * S, uRe + 4U * SP, t0 + 0U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(bIm + 1U * S, uIm + 4U * SP, t0 + 1U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(bRe + 5U * S, uRe + 4U * SP, t0 + 0U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(bIm + 5U * S, uIm + 4U * SP, t0 + 1U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(bRe + 3U * S, uRe + 6U * SP, t0 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(bIm + 3U * S, uIm + 6U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
                vsub(bRe + 7U * S, uRe + 6U * SP, t0 + 3U * SP, 4, 1, 1, 1, 8, 8, 8);
                vadd(bIm + 7U * S, uIm + 6U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                // Twiddle kr0=1..7 writes DIRECTLY into raw[kr0*512 + m0*128 + {0,64}] at FULL mask=64!
                #pragma unroll
                for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                    uint32_t off = kr0 * S;
                    __ubuf__ float* dst = raw + kr0 * 512U;
                    vmuls(dst,       bRe + off, cV[kr0 - 1U], 4, 1, 1, 16, 8);
                    vmuls(dst + 64U, bRe + off, sV[kr0 - 1U], 4, 1, 1, 16, 8);
                }
                pipe_barrier(PIPE_V);
                #pragma unroll
                for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                    uint32_t off = kr0 * S;
                    __ubuf__ float* dst = raw + kr0 * 512U;
                    vaxpy(dst,       bIm + off, -sV[kr0 - 1U], 4, 1, 1, 16, 8);
                    vaxpy(dst + 64U, bIm + off,  cV[kr0 - 1U], 4, 1, 1, 16, 8);
                }
                pipe_barrier(PIPE_V);

                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                copy_ubuf_to_gm(yGm + bOff + static_cast<uint64_t>(r1) * 4096ULL, raw, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(4U);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

            // ==================== PHASE 3: Fast Radix-4 AIV2 overlapped with AIC2 via mode=2! ====================
            InitInterleaveF32_VA(bRe, bIm, t0, t1);
            uint64_t daW0[16], daW1[16];
            #pragma unroll
            for (uint32_t c = 0U; c < 8U; ++c) {
                daW0[2U * c]      = reinterpret_cast<uint64_t>(raw0 + c * 16U);
                daW0[2U * c + 1U] = reinterpret_cast<uint64_t>(raw0 + c * 16U + 8U);
                daW1[2U * c]      = reinterpret_cast<uint64_t>(raw1 + c * 16U);
                daW1[2U * c + 1U] = reinterpret_cast<uint64_t>(raw1 + c * 16U + 8U);
            }
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

            CrossCoreWaitFlag(10U);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(raw0, yGm + bOff + static_cast<uint64_t>(wStart) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            for (uint32_t wi = 0U; wi < nWaves; ++wi) {
                uint32_t p = wi & 1U;
                event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                __ubuf__ float* wBuf = p ? raw1 : raw0;
                uint64_t wOff = bOff + static_cast<uint64_t>(wStart + wi) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL;
                wait_flag(PIPE_MTE2, PIPE_V, ev);
                Aiv2Wave_R4_8Rows(wBuf, uRe, uIm, bRe, bIm, t0, t1, tw2Re, tw2Im, tw2Neg);
                if (wi + 1U < nWaves) {
                    event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                    __ubuf__ float* nBuf = p ? raw0 : raw1;
                    CrossCoreWaitFlag(10U + ((wi + 1U) & 3U));
                    wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                    copy_gm_to_ubuf(nBuf, yGm + bOff + static_cast<uint64_t>(wStart + wi + 1U) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, nEv);
                }
                scatter_vnchwconv_b32(VA0, VA2, 32, 8, 8);
                if (p == 0U) {
                    set_va_reg_sb(VA4, daW0); set_va_reg_sb(VA5, daW0 + 8);
                } else {
                    set_va_reg_sb(VA4, daW1); set_va_reg_sb(VA5, daW1 + 8);
                }
                pipe_barrier(PIPE_V);
                scatter_vnchwconv_b32(VA4, VA6, 32, 16, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                copy_ubuf_to_gm(yGm + wOff, wBuf, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        }
    } else if ASCEND_IS_AIC {
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        if (cid >= grid) return;

        set_nd_para(1ULL);
        set_ctrl(sbitset0(get_ctrl(), 46)); // Pure FP32 Cube!
        constexpr uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1, 32, padList, FmatrixMode::FMATRIX_RIGHT);

        constexpr uint32_t kL1W32  = 0U;      // 12 KB
        constexpr uint32_t kL1M64  = 16384U;  // 64 KB
        constexpr uint32_t kL1Base = 81920U;  // 4 slots x 32 KB = 128 KB

        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W32)),
                        const_cast<__gm__ float*>(kW32L0A.wRe), 0, 1, 384, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1M64)),
                        const_cast<__gm__ float*>(kM64L0B_P4.m64), 0, 1, 2048, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        load_cbuf_to_ca(reinterpret_cast<__ca__ float*>(uintptr_t(0U)),
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W32)), 0, 24, 1, 0, 0, false, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        __ca__ float* l0AWReF  = reinterpret_cast<__ca__ float*>(uintptr_t(0U));
        __ca__ float* l0AWImF  = reinterpret_cast<__ca__ float*>(uintptr_t(4096U));
        __ca__ float* l0AWNegF = reinterpret_cast<__ca__ float*>(uintptr_t(8192U));
        __cb__ float* l0BM64   = reinterpret_cast<__cb__ float*>(uintptr_t(0U));

        uint32_t hPart  = split2 ? (cid & 1U) : 0U;
        uint32_t tStart = split2 ? (hPart * 16U) : 0U;
        uint32_t nTiles = split2 ? 16U : 32U; // 32 tiles of 32x128 floats (16KB each!)
        uint32_t wStart = split2 ? (hPart * 8U) : 0U;
        uint32_t nWaves = split2 ? 8U : 16U;
        uint32_t bStart = split2 ? (cid >> 1) : cid;
        uint32_t bStep  = split2 ? (grid >> 1) : grid;

        for (uint32_t b = bStart; b < B; b += bStep) {
            uint64_t bOff = static_cast<uint64_t>(b) * kBatchFloats;
            if (b != bStart) {
                load_cbuf_to_ca(reinterpret_cast<__ca__ float*>(uintptr_t(0U)),
                                reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W32)), 0, 24, 1, 0, 0, false, inc);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            }

            CrossCoreWaitFlag(4U);
            if (split2) {
                CrossCoreSetFlag<0, PIPE_FIX>(0U);
                CrossCoreWaitFlag(0U);
            }

            for (uint32_t k = 0U; k < 4U; ++k) {
                copy_gm_to_cbuf_multi_nd2nz_b32s(
                    reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1Base + k * 16384U)),
                    yGm + bOff + static_cast<uint64_t>(tStart + k) * 128ULL, 0, 1, 32, 128, 0, 4096, 32, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
            }

            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

            for (uint32_t i = 0U; i < nTiles; ++i) {
                uint32_t l1Slot = i & 3U;
                uint32_t bSlot  = i & 1U;
                uint32_t cSlot  = i % 3U;
                event_t eL1     = static_cast<event_t>(2U + l1Slot);
                event_t eB      = bSlot ? EVENT_ID1 : EVENT_ID0;
                event_t e1ToM   = bSlot ? EVENT_ID6 : EVENT_ID5;
                event_t eC      = static_cast<event_t>(cSlot);

                uint32_t l1BaseSlot = kL1Base + l1Slot * 16384U;
                uint32_t l0BSlot    = bSlot * 16384U;
                __cc__ float* l0CRe = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U));
                __cc__ float* l0CIm = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U + 8192U));

                wait_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                wait_flag(PIPE_M,    PIPE_MTE1, eB);
                LoadL1ToL0B_32x64(l0BSlot +    0U, l1BaseSlot +    0U);
                LoadL1ToL0B_32x64(l0BSlot + 8192U, l1BaseSlot + 8192U);
                set_flag(PIPE_MTE1, PIPE_M, e1ToM);

                if (i + 4U < nTiles) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    copy_gm_to_cbuf_multi_nd2nz_b32s(
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(l1BaseSlot)),
                        yGm + bOff + static_cast<uint64_t>(tStart + i + 4U) * 128ULL, 0, 1, 32, 128, 0, 4096, 32, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                }

                wait_flag(PIPE_MTE1, PIPE_M, e1ToM);
                wait_flag(PIPE_FIX,  PIPE_M, eC);
                __gm__ float* gmRe = yGm + bOff + static_cast<uint64_t>(tStart + i) * 128ULL;
                __cb__ float* pBRe = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot +    0U));
                __cb__ float* pBIm = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot + 8192U));
                mad(l0CRe, l0AWReF,  pBRe, 32, 32, 64, 0, false, false, true);
                mad(l0CIm, l0AWImF,  pBRe, 32, 32, 64, 0, false, false, true);
                mad(l0CRe, l0AWNegF, pBIm, 32, 32, 64, 0, false, false, false);
                mad(l0CIm, l0AWReF,  pBIm, 32, 32, 64, 0, false, false, false);
                set_flag(PIPE_M, PIPE_MTE1, eB);
                set_flag(PIPE_M, PIPE_FIX,  eC);
                wait_flag(PIPE_M, PIPE_FIX, eC);
                copy_matrix_cc_to_gm(gmRe, l0CRe, 0, 128, 32, 4096, 32, 0, QuantMode_t::NoQuant, 0, false, true);
                set_flag(PIPE_FIX, PIPE_M, eC);
            }
            if (split2) {
                CrossCoreSetFlag<0, PIPE_FIX>(8U);
            } else {
                set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
            }
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            if (b == bStart) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            load_cbuf_to_cb(l0BM64, reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1M64)), 0, 128, 1, 0, 0, false, inc);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            if (split2) {
                CrossCoreWaitFlag(8U);
            } else {
                wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
            }

            // ==================== PHASE 2b: Contiguous AIC2 (64x128 @ 128x128) || AIV2 via mode=2 ====================
            for (uint32_t k = 0U; k < 4U; ++k) {
                copy_gm_to_cbuf_multi_nd2nz_b32s(
                    reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1Base + k * 32768U)),
                    yGm + bOff + static_cast<uint64_t>(wStart + k) * 8192ULL, 0, 1, 64, 128, 0, 128, 64, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
            }

            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

            for (uint32_t wi = 0U; wi < nWaves; ++wi) {
                uint32_t l1Slot = wi & 3U;
                uint32_t aSlot  = wi & 1U;
                uint32_t cSlot  = wi % 3U;
                event_t eL1     = static_cast<event_t>(2U + l1Slot);
                event_t eA      = aSlot ? EVENT_ID1 : EVENT_ID0;
                event_t e1ToM   = aSlot ? EVENT_ID6 : EVENT_ID5;
                event_t eC      = static_cast<event_t>(cSlot);

                uint32_t l1Off  = kL1Base + l1Slot * 32768U;
                uint32_t l0AOff = aSlot * 32768U;
                __cc__ float* l0C = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 32768U));

                wait_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                wait_flag(PIPE_M,    PIPE_MTE1, eA);
                LoadL1ToL0A_64x128(l0AOff, l1Off);
                set_flag(PIPE_MTE1, PIPE_M, e1ToM);

                if (wi + 4U < nWaves) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    copy_gm_to_cbuf_multi_nd2nz_b32s(
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(l1Off)),
                        yGm + bOff + static_cast<uint64_t>(wStart + wi + 4U) * 8192ULL, 0, 1, 64, 128, 0, 128, 64, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                }

                wait_flag(PIPE_MTE1, PIPE_M, e1ToM);
                wait_flag(PIPE_FIX,  PIPE_M, eC);
                mad(l0C, reinterpret_cast<__ca__ float*>(uintptr_t(l0AOff)), l0BM64, 64, 128, 128, 3, false, false, true);
                copy_matrix_cc_to_gm(yGm + bOff + static_cast<uint64_t>(wStart + wi) * 8192ULL, l0C, 0, 128, 64, 128, 64, 3, QuantMode_t::NoQuant, 0, false, true);
                CrossCoreSetFlag<2, PIPE_FIX>(10U + (wi & 3U));
                set_flag(PIPE_FIX, PIPE_M, eC);
                set_flag(PIPE_M, PIPE_MTE1, eA);
            }
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
    }
}

// ---- V8 Asymmetric Pure FP32 Engine for C11 [4, 512, 512]: N = 16x32 (32-pt AIC1!), M = 8x64 (Radix-8 AIV2!), H = 2 ----
__aicore__ inline void RunHybridFwd512_Asym(GM_ADDR x, GM_ADDR y, uint32_t B, uint32_t grid) {
    __gm__ float* xGm = ReadOnlyX<true>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    constexpr uint64_t kBatchFloats = 512ULL * 512ULL * 2ULL;

    if ASCEND_IS_AIV {
        set_mask_norm();
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        uint32_t sub = static_cast<uint32_t>(get_subblockid());
        if (cid >= grid) return;
        uint32_t numAiv = grid << 1;
        uint32_t aid = (cid << 1) + sub;

        __ubuf__ float* raw    = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));       // 64KB
        __ubuf__ float* uRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(65792));   // 16KB (uRe+uIm = 32KB contiguous outBuf!)
        __ubuf__ float* uIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(82176));   // 16KB
        __ubuf__ float* t0     = reinterpret_cast<__ubuf__ float*>(uintptr_t(99072));   // BG3 17408B
        __ubuf__ float* t1     = reinterpret_cast<__ubuf__ float*>(uintptr_t(116736));  // BG0 17408B
        __ubuf__ float* bRe    = reinterpret_cast<__ubuf__ float*>(uintptr_t(134400));  // BG1 16384B
        __ubuf__ float* bIm    = reinterpret_cast<__ubuf__ float*>(uintptr_t(151040));  // BG2 16384B
        __ubuf__ float* tw1Re  = reinterpret_cast<__ubuf__ float*>(uintptr_t(167936));  // 480*3 floats = 5760B
        __ubuf__ float* tw1Im  = tw1Re + 480U;
        __ubuf__ float* tw2Re  = reinterpret_cast<__ubuf__ float*>(uintptr_t(174080));  // 448*3 floats = 5376B
        __ubuf__ float* tw2Im  = tw2Re + 448U;
        __ubuf__ float* tw2Neg = tw2Re + 896U;

        copy_gm_to_ubuf(tw1Re, const_cast<__gm__ float*>(kTw512_R16.re), 0, 1, 180, 0, 0);
        copy_gm_to_ubuf(tw2Re, const_cast<__gm__ float*>(kTw512.re),     0, 1, 168, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        // Hoist VA0..VA1 (da -> uRe/uIm [4_m0, 16_r0, 64_m1]), VA2..VA3 (sa m0Half=0), VA6..VA7 (sa m0Half=1) ONCE!
        {
            uint64_t da[16], sa0[16], sa1[16];
            #pragma unroll
            for (uint32_t k = 0U; k < 4U; ++k) {
                da[4U * k + 0U] = reinterpret_cast<uint64_t>(uRe + k * 1024U);
                da[4U * k + 1U] = reinterpret_cast<uint64_t>(uRe + k * 1024U + 8U);
                da[4U * k + 2U] = reinterpret_cast<uint64_t>(uIm + k * 1024U);
                da[4U * k + 3U] = reinterpret_cast<uint64_t>(uIm + k * 1024U + 8U);
            }
            #pragma unroll
            for (uint32_t i = 0U; i < 16U; ++i) {
                sa0[i] = reinterpret_cast<uint64_t>(raw + i * 16U);
                sa1[i] = reinterpret_cast<uint64_t>(raw + i * 16U + 8U);
            }
            set_va_reg_sb(VA0, da);  set_va_reg_sb(VA1, da + 8);
            set_va_reg_sb(VA2, sa0); set_va_reg_sb(VA3, sa0 + 8);
            set_va_reg_sb(VA6, sa1); set_va_reg_sb(VA7, sa1 + 8);
        }

        uint32_t halfChunks = (B >> 1) * 32U; // 64 chunks per half -> 2 chunks/AIV/half!
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        for (uint32_t h = 0U; h < 2U; ++h) {
            uint32_t effAid = ((h & 1U) == 0U) ? aid : (numAiv - 1U - aid);
            uint32_t cBase  = h * halfChunks;
            uint32_t cStart = cBase + (halfChunks * effAid) / numAiv;
            uint32_t cEnd   = cBase + (halfChunks * (effAid + 1U)) / numAiv;
            if (cStart < cEnd) {
                uint32_t b0 = cStart >> 5, r1_0 = cStart & 31U;
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                copy_gm_to_ubuf(raw, xGm + static_cast<uint64_t>(b0) * kBatchFloats + static_cast<uint64_t>(r1_0) * 1024ULL, 0, 16, 128, 3968, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }

            for (uint32_t cc = cStart; cc < cEnd; ++cc) {
                uint32_t b = cc >> 5, r1 = cc & 31U;
                float cV[15], sV[15];
                #pragma unroll
                for (uint32_t kr0 = 1U; kr0 < 16U; ++kr0) {
                    uint32_t twI = (kr0 - 1U) * 32U + r1;
                    cV[kr0 - 1U] = tw1Re[twI];
                    sV[kr0 - 1U] = tw1Im[twI];
                }
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

                for (uint32_t m0Half = 0U; m0Half < 2U; ++m0Half) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    if (m0Half == 0U) {
                        scatter_vnchwconv_b32(VA0, VA2, 64, 2, 32);
                    } else {
                        scatter_vnchwconv_b32(VA0, VA6, 64, 2, 32);
                    }
                    pipe_barrier(PIPE_V);
                    if (m0Half == 1U) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                        if (cc + 1U < cEnd) {
                            uint32_t nb = (cc + 1U) >> 5, nr1 = (cc + 1U) & 31U;
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                            copy_gm_to_ubuf(raw, xGm + static_cast<uint64_t>(nb) * kBatchFloats + static_cast<uint64_t>(nr1) * 1024ULL, 0, 16, 128, 3968, 0);
                            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        }
                    }

                    set_vector_mask(~0ULL, ~0ULL);
                    constexpr uint32_t S4 = 1088U;
                    // Stage 1: Radix-4 along a (uRe [m0=4, a=4, bb=4, m1=64] -> t0 [4, bb=4, m0=4, m1=64])
                    #pragma unroll
                    for (uint32_t bb = 0U; bb < 4U; ++bb) {
                        uint32_t sOff = bb * 64U, dOff = bb * 256U;
                        vadd(t0 + 0U * S4 + dOff, uRe +   0U + sOff, uRe + 512U + sOff, 4, 1, 1, 1, 8, 128, 128);
                        vadd(t1 + 0U * S4 + dOff, uIm +   0U + sOff, uIm + 512U + sOff, 4, 1, 1, 1, 8, 128, 128);
                        vadd(t0 + 1U * S4 + dOff, uRe + 256U + sOff, uRe + 768U + sOff, 4, 1, 1, 1, 8, 128, 128);
                        vadd(t1 + 1U * S4 + dOff, uIm + 256U + sOff, uIm + 768U + sOff, 4, 1, 1, 1, 8, 128, 128);
                        vsub(t0 + 2U * S4 + dOff, uRe +   0U + sOff, uRe + 512U + sOff, 4, 1, 1, 1, 8, 128, 128);
                        vsub(t1 + 2U * S4 + dOff, uIm +   0U + sOff, uIm + 512U + sOff, 4, 1, 1, 1, 8, 128, 128);
                        vsub(t0 + 3U * S4 + dOff, uRe + 256U + sOff, uRe + 768U + sOff, 4, 1, 1, 1, 8, 128, 128);
                        vsub(t1 + 3U * S4 + dOff, uIm + 256U + sOff, uIm + 768U + sOff, 4, 1, 1, 1, 8, 128, 128);
                    }
                    pipe_barrier(PIPE_V);

                    vadd(bRe +    0U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm +    0U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 2048U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 2048U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 1024U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 1024U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 3072U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 3072U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    // Twiddle W_16^(ka*bb): ZERO copies for ka=0 and bb=0 + (2,2)=-j!
                    {
                        float kC1 = 0.9238795325112867f, kS1 = -0.3826834323650898f;
                        float kC2 = 0.7071067811865475f, kS2 = -0.7071067811865475f;
                        float kC3 = 0.3826834323650898f, kS3 = -0.9238795325112867f;
                        float kC6 = -0.7071067811865475f, kS6 = -0.7071067811865475f;
                        float kC9 = -0.9238795325112867f, kS9 =  0.3826834325112867f;
                        float kNeg1 = -1.0f;
                        vmuls(uRe + 1280U, bRe + 1280U, kC1, 4, 1, 1, 8, 8); vmuls(uIm + 1280U, bRe + 1280U, kS1, 4, 1, 1, 8, 8);
                        vmuls(uRe + 1536U, bRe + 1536U, kC2, 4, 1, 1, 8, 8); vmuls(uIm + 1536U, bRe + 1536U, kS2, 4, 1, 1, 8, 8);
                        vmuls(uRe + 1792U, bRe + 1792U, kC3, 4, 1, 1, 8, 8); vmuls(uIm + 1792U, bRe + 1792U, kS3, 4, 1, 1, 8, 8);
                        vmuls(uRe + 2304U, bRe + 2304U, kC2, 4, 1, 1, 8, 8); vmuls(uIm + 2304U, bRe + 2304U, kS2, 4, 1, 1, 8, 8);
                        vadds(uRe + 2560U, bIm + 2560U, 0.0f, 4, 1, 1, 8, 8); vmuls(uIm + 2560U, bRe + 2560U, kNeg1, 4, 1, 1, 8, 8);
                        vmuls(uRe + 2816U, bRe + 2816U, kC6, 4, 1, 1, 8, 8); vmuls(uIm + 2816U, bRe + 2816U, kS6, 4, 1, 1, 8, 8);
                        vmuls(uRe + 3328U, bRe + 3328U, kC3, 4, 1, 1, 8, 8); vmuls(uIm + 3328U, bRe + 3328U, kS3, 4, 1, 1, 8, 8);
                        vmuls(uRe + 3584U, bRe + 3584U, kC6, 4, 1, 1, 8, 8); vmuls(uIm + 3584U, bRe + 3584U, kS6, 4, 1, 1, 8, 8);
                        vmuls(uRe + 3840U, bRe + 3840U, kC9, 4, 1, 1, 8, 8); vmuls(uIm + 3840U, bRe + 3840U, kS9, 4, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vaxpy(uRe + 1280U, bIm + 1280U, -kS1, 4, 1, 1, 8, 8); vaxpy(uIm + 1280U, bIm + 1280U, kC1, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 1536U, bIm + 1536U, -kS2, 4, 1, 1, 8, 8); vaxpy(uIm + 1536U, bIm + 1536U, kC2, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 1792U, bIm + 1792U, -kS3, 4, 1, 1, 8, 8); vaxpy(uIm + 1792U, bIm + 1792U, kC3, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 2304U, bIm + 2304U, -kS2, 4, 1, 1, 8, 8); vaxpy(uIm + 2304U, bIm + 2304U, kC2, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 2816U, bIm + 2816U, -kS6, 4, 1, 1, 8, 8); vaxpy(uIm + 2816U, bIm + 2816U, kC6, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 3328U, bIm + 3328U, -kS3, 4, 1, 1, 8, 8); vaxpy(uIm + 3328U, bIm + 3328U, kC3, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 3584U, bIm + 3584U, -kS6, 4, 1, 1, 8, 8); vaxpy(uIm + 3584U, bIm + 3584U, kC6, 4, 1, 1, 8, 8);
                        vaxpy(uRe + 3840U, bIm + 3840U, -kS9, 4, 1, 1, 8, 8); vaxpy(uIm + 3840U, bIm + 3840U, kC9, 4, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);

                    // Stage 2: Radix-4 along bb -> t0/t1 -> bRe/bIm [kr0=16, m0=4, m1=64]
                    vadd(t0 + 0U * S4, bRe +   0U, bRe + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 0U * S4, bIm +   0U, bIm + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vadd(t0 + 1U * S4, bRe + 256U, bRe + 768U, 4, 1, 1, 1, 8, 8, 8);
                    vadd(t1 + 1U * S4, bIm + 256U, bIm + 768U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 2U * S4, bRe +   0U, bRe + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 2U * S4, bIm +   0U, bIm + 512U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 3U * S4, bRe + 256U, bRe + 768U, 4, 1, 1, 1, 8, 8, 8);
                    vsub(t1 + 3U * S4, bIm + 256U, bIm + 768U, 4, 1, 1, 1, 8, 8, 8);
                    #pragma unroll
                    for (uint32_t ka = 1U; ka < 4U; ++ka) {
                        uint32_t sB = ka * 1024U, tB = ka * 256U;
                        vadd(t0 + 0U * S4 + tB, bRe + sB +   0U, uRe + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vadd(t1 + 0U * S4 + tB, bIm + sB +   0U, uIm + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vadd(t0 + 1U * S4 + tB, uRe + sB + 256U, uRe + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                        vadd(t1 + 1U * S4 + tB, uIm + sB + 256U, uIm + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t0 + 2U * S4 + tB, bRe + sB +   0U, uRe + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t1 + 2U * S4 + tB, bIm + sB +   0U, uIm + sB + 512U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t0 + 3U * S4 + tB, uRe + sB + 256U, uRe + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                        vsub(t1 + 3U * S4 + tB, uIm + sB + 256U, uIm + sB + 768U, 4, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    vadd(bRe +    0U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm +    0U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 2048U, t0 + 0U * S4, t0 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 2048U, t1 + 0U * S4, t1 + 1U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 1024U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 1024U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 3072U, t0 + 2U * S4, t1 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 3072U, t1 + 2U * S4, t0 + 3U * S4, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    // Twiddle kr0=0..15 writes DIRECTLY into outBuf (= uRe, 32KB contiguous) as [kr0=16, m0=4, Re(64), Im(64)]!
                    __ubuf__ float* outBuf = uRe;
                    vadds(outBuf +  0U, bRe, 0.0f, 4, 1, 1, 16, 8);
                    vadds(outBuf + 64U, bIm, 0.0f, 4, 1, 1, 16, 8);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 16U; ++kr0) {
                        uint32_t off = kr0 * 256U;
                        __ubuf__ float* dst = outBuf + kr0 * 512U;
                        vmuls(dst,       bRe + off, cV[kr0 - 1U], 4, 1, 1, 16, 8);
                        vmuls(dst + 64U, bRe + off, sV[kr0 - 1U], 4, 1, 1, 16, 8);
                    }
                    pipe_barrier(PIPE_V);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 16U; ++kr0) {
                        uint32_t off = kr0 * 256U;
                        __ubuf__ float* dst = outBuf + kr0 * 512U;
                        vaxpy(dst,       bIm + off, -sV[kr0 - 1U], 4, 1, 1, 16, 8);
                        vaxpy(dst + 64U, bIm + off,  cV[kr0 - 1U], 4, 1, 1, 16, 8);
                    }
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    copy_ubuf_to_gm(yGm + static_cast<uint64_t>(b) * kBatchFloats + static_cast<uint64_t>(r1) * 16384ULL + static_cast<uint64_t>(m0Half) * 512ULL,
                                    outBuf, 0, 16, 64, 0, 64);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                }
            }
            CrossCoreSetFlag<2, PIPE_MTE3>(4U + (h & 1U));
        }
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

        // ==================== PHASE 3: H-way Radix-8 AIV2 (100% identical to original C11!) ====================
        __ubuf__ float* raw0 = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));
        __ubuf__ float* raw1 = reinterpret_cast<__ubuf__ float*>(uintptr_t(32768));
        __ubuf__ float* uRe2 = reinterpret_cast<__ubuf__ float*>(uintptr_t(65792));
        __ubuf__ float* uIm2 = reinterpret_cast<__ubuf__ float*>(uintptr_t(84480));
        __ubuf__ float* t0_2 = reinterpret_cast<__ubuf__ float*>(uintptr_t(103168));
        __ubuf__ float* t1_2 = reinterpret_cast<__ubuf__ float*>(uintptr_t(121856));
        __ubuf__ float* bRe2 = reinterpret_cast<__ubuf__ float*>(uintptr_t(140544));
        __ubuf__ float* bIm2 = reinterpret_cast<__ubuf__ float*>(uintptr_t(157184));
        InitInterleaveF32_VA(bRe2, bIm2, t0_2, t1_2);
        uint64_t daInt[2][16];
        #pragma unroll
        for (uint32_t c = 0U; c < 8U; ++c) {
            daInt[0][2U * c]      = reinterpret_cast<uint64_t>(raw0 + c * 16U);
            daInt[0][2U * c + 1U] = reinterpret_cast<uint64_t>(raw0 + c * 16U + 8U);
            daInt[1][2U * c]      = reinterpret_cast<uint64_t>(raw1 + c * 16U);
            daInt[1][2U * c + 1U] = reinterpret_cast<uint64_t>(raw1 + c * 16U + 8U);
        }
        uint32_t halfWaves = (B >> 1) * 64U;
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        for (uint32_t h = 0U; h < 2U; ++h) {
            uint32_t effCid = ((h & 1U) == 0U) ? cid : (grid - 1U - cid);
            uint32_t wStart = h * halfWaves + (halfWaves * effCid) / grid;
            uint32_t wEnd   = h * halfWaves + (halfWaves * (effCid + 1U)) / grid;
            if (wStart < wEnd) {
                if (h == 0U) CrossCoreWaitFlag(10U);
                else         CrossCoreWaitFlag(12U);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(raw0, yGm + static_cast<uint64_t>(wStart) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            for (uint32_t w = wStart; w < wEnd; ++w) {
                uint32_t wi = w - wStart;
                uint32_t p = wi & 1U;
                event_t ev = p ? EVENT_ID1 : EVENT_ID0;
                __ubuf__ float* wBuf = p ? raw1 : raw0;
                uint64_t wOff = static_cast<uint64_t>(w) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL;
                wait_flag(PIPE_MTE2, PIPE_V, ev);
                Aiv2Wave_R8_4Rows(wBuf, uRe2, uIm2, bRe2, bIm2, t0_2, t1_2, tw2Re, tw2Im, tw2Neg);
                if (w + 1U < wEnd) {
                    event_t nEv = p ? EVENT_ID0 : EVENT_ID1;
                    __ubuf__ float* nBuf = p ? raw0 : raw1;
                    if (h == 0U) CrossCoreWaitFlag(10U + ((wi + 1U) & 1U));
                    else         CrossCoreWaitFlag(12U + ((wi + 1U) & 3U));
                    wait_flag(PIPE_MTE3, PIPE_MTE2, nEv);
                    copy_gm_to_ubuf(nBuf, yGm + static_cast<uint64_t>(w + 1U) * 8192ULL + static_cast<uint64_t>(sub) * 4096ULL, 0, 1, 512, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, nEv);
                }
                scatter_vnchwconv_b32(VA0, VA2, 32, 8, 8);
                set_va_reg_sb(VA4, daInt[p]); set_va_reg_sb(VA5, daInt[p] + 8);
                pipe_barrier(PIPE_V);
                scatter_vnchwconv_b32(VA4, VA6, 32, 16, 8);
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                copy_ubuf_to_gm(yGm + wOff, wBuf, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            }
        }
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else if ASCEND_IS_AIC {
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        if (cid >= grid) return;

        set_nd_para(1ULL);
        set_ctrl(sbitset0(get_ctrl(), 46)); // Pure FP32 Cube!
        constexpr uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1, 32, padList, FmatrixMode::FMATRIX_RIGHT);

        constexpr uint32_t kL1W32  = 0U;      // 12 KB
        constexpr uint32_t kL1M64  = 16384U;  // 64 KB
        constexpr uint32_t kL1Base = 81920U;  // 4 slots x 32 KB = 128 KB

        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W32)),
                        const_cast<__gm__ float*>(kW32L0A.wRe), 0, 1, 384, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1M64)),
                        const_cast<__gm__ float*>(kM64L0B.m64), 0, 1, 2048, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        load_cbuf_to_ca(reinterpret_cast<__ca__ float*>(uintptr_t(0U)),
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W32)), 0, 24, 1, 0, 0, false, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        __ca__ float* l0AWReF  = reinterpret_cast<__ca__ float*>(uintptr_t(0U));
        __ca__ float* l0AWImF  = reinterpret_cast<__ca__ float*>(uintptr_t(4096U));
        __ca__ float* l0AWNegF = reinterpret_cast<__ca__ float*>(uintptr_t(8192U));
        __cb__ float* l0BM64   = reinterpret_cast<__cb__ float*>(uintptr_t(0U));

        uint32_t halfTiles = (B >> 1) * 128U; // 256 tiles per half -> 16 tiles/AIC/half!
        uint32_t halfWaves = (B >> 1) * 64U;  // 128 waves per half -> 8 waves/AIC/half!

        for (uint32_t h = 0U; h < 2U; ++h) {
            if (h > 0U) {
                load_cbuf_to_ca(reinterpret_cast<__ca__ float*>(uintptr_t(0U)),
                                reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1W32)), 0, 24, 1, 0, 0, false, inc);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            }
            uint32_t effCid = ((h & 1U) == 0U) ? cid : (grid - 1U - cid);
            uint32_t tStart = h * halfTiles + (halfTiles * effCid) / grid;
            uint32_t tEnd   = h * halfTiles + (halfTiles * (effCid + 1U)) / grid;
            uint32_t nTiles = tEnd - tStart;

            CrossCoreWaitFlag(4U + (h & 1U));
            CrossCoreSetFlag<0, PIPE_FIX>(0U + (h & 1U));
            CrossCoreWaitFlag(0U + (h & 1U));

            uint32_t pre0 = (nTiles < 4U) ? nTiles : 4U;
            for (uint32_t k = 0U; k < pre0; ++k) {
                uint32_t tk = tStart + k;
                __gm__ float* pTk = yGm + static_cast<uint64_t>(tk >> 7) * kBatchFloats + static_cast<uint64_t>(tk & 127U) * 128ULL;
                copy_gm_to_cbuf_multi_nd2nz_b32s(
                    reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1Base + k * 16384U)),
                    pTk, 0, 1, 32, 128, 0, 16384, 32, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
            }

            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

            for (uint32_t i = 0U; i < nTiles; ++i) {
                uint32_t l1Slot = i & 3U;
                uint32_t bSlot  = i & 1U;
                uint32_t cSlot  = i % 3U;
                event_t eL1     = static_cast<event_t>(2U + l1Slot);
                event_t eB      = bSlot ? EVENT_ID1 : EVENT_ID0;
                event_t e1ToM   = bSlot ? EVENT_ID6 : EVENT_ID5;
                event_t eC      = static_cast<event_t>(cSlot);

                uint32_t l1BaseSlot = kL1Base + l1Slot * 16384U;
                uint32_t l0BSlot    = bSlot * 16384U;
                __cc__ float* l0CRe = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U));
                __cc__ float* l0CIm = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 16384U + 8192U));

                wait_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                wait_flag(PIPE_M,    PIPE_MTE1, eB);
                LoadL1ToL0B_32x64(l0BSlot +    0U, l1BaseSlot +    0U);
                LoadL1ToL0B_32x64(l0BSlot + 8192U, l1BaseSlot + 8192U);
                set_flag(PIPE_MTE1, PIPE_M, e1ToM);

                if (i + 4U < nTiles) {
                    uint32_t tn = tStart + i + 4U;
                    set_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    __gm__ float* pTn = yGm + static_cast<uint64_t>(tn >> 7) * kBatchFloats + static_cast<uint64_t>(tn & 127U) * 128ULL;
                    copy_gm_to_cbuf_multi_nd2nz_b32s(
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(l1BaseSlot)),
                        pTn, 0, 1, 32, 128, 0, 16384, 32, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                }

                wait_flag(PIPE_MTE1, PIPE_M, e1ToM);
                wait_flag(PIPE_FIX,  PIPE_M, eC);
                uint32_t tc = tStart + i;
                __gm__ float* gmRe = yGm + static_cast<uint64_t>(tc >> 7) * kBatchFloats + static_cast<uint64_t>(tc & 127U) * 128ULL;
                __cb__ float* pBRe = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot +    0U));
                __cb__ float* pBIm = reinterpret_cast<__cb__ float*>(uintptr_t(l0BSlot + 8192U));
                mad(l0CRe, l0AWReF,  pBRe, 32, 32, 64, 0, false, false, true);
                mad(l0CIm, l0AWImF,  pBRe, 32, 32, 64, 0, false, false, true);
                mad(l0CRe, l0AWNegF, pBIm, 32, 32, 64, 0, false, false, false);
                mad(l0CIm, l0AWReF,  pBIm, 32, 32, 64, 0, false, false, false);
                set_flag(PIPE_M, PIPE_MTE1, eB);
                set_flag(PIPE_M, PIPE_FIX,  eC);
                wait_flag(PIPE_M, PIPE_FIX, eC);
                copy_matrix_cc_to_gm(gmRe, l0CRe, 0, 128, 32, 16384, 32, 0, QuantMode_t::NoQuant, 0, false, true);
                set_flag(PIPE_FIX, PIPE_M, eC);
            }
            CrossCoreSetFlag<0, PIPE_FIX>(8U + (h & 1U));
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            if (h == 0U) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            load_cbuf_to_cb(l0BM64, reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1M64)), 0, 128, 1, 0, 0, false, inc);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            CrossCoreWaitFlag(8U + (h & 1U));

            // AIC2(h): exact same wave range as paired AIV2(h)!
            uint32_t wStart = h * halfWaves + (halfWaves * effCid) / grid;
            uint32_t wEnd   = h * halfWaves + (halfWaves * (effCid + 1U)) / grid;
            uint32_t nWaves = wEnd - wStart;

            uint32_t pre1 = (nWaves < 4U) ? nWaves : 4U;
            for (uint32_t k = 0U; k < pre1; ++k) {
                copy_gm_to_cbuf_multi_nd2nz_b32s(
                    reinterpret_cast<__cbuf__ float*>(uintptr_t(kL1Base + k * 32768U)),
                    yGm + static_cast<uint64_t>(wStart + k) * 8192ULL, 0, 1, 64, 128, 0, 128, 64, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
            }

            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

            for (uint32_t wi = 0U; wi < nWaves; ++wi) {
                uint32_t l1Slot = wi & 3U;
                uint32_t aSlot  = wi & 1U;
                uint32_t cSlot  = wi % 3U;
                event_t eL1     = static_cast<event_t>(2U + l1Slot);
                event_t eA      = aSlot ? EVENT_ID1 : EVENT_ID0;
                event_t e1ToM   = aSlot ? EVENT_ID6 : EVENT_ID5;
                event_t eC      = static_cast<event_t>(cSlot);

                uint32_t l1Off  = kL1Base + l1Slot * 32768U;
                uint32_t l0AOff = aSlot * 32768U;
                __cc__ float* l0C = reinterpret_cast<__cc__ float*>(uintptr_t(cSlot * 32768U));

                wait_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                wait_flag(PIPE_M,    PIPE_MTE1, eA);
                LoadL1ToL0A_64x128(l0AOff, l1Off);
                set_flag(PIPE_MTE1, PIPE_M, e1ToM);

                if (wi + 4U < nWaves) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, eL1);
                    copy_gm_to_cbuf_multi_nd2nz_b32s(
                        reinterpret_cast<__cbuf__ float*>(uintptr_t(l1Off)),
                        yGm + static_cast<uint64_t>(wStart + wi + 4U) * 8192ULL, 0, 1, 64, 128, 0, 128, 64, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, eL1);
                }

                wait_flag(PIPE_MTE1, PIPE_M, e1ToM);
                wait_flag(PIPE_FIX,  PIPE_M, eC);
                mad(l0C, reinterpret_cast<__ca__ float*>(uintptr_t(l0AOff)), l0BM64, 64, 128, 128, 3, false, false, true);
                copy_matrix_cc_to_gm(yGm + static_cast<uint64_t>(wStart + wi) * 8192ULL, l0C, 0, 128, 64, 128, 64, 3, QuantMode_t::NoQuant, 0, false, true);
                if (h == 0U) CrossCoreSetFlag<2, PIPE_FIX>(10U + (wi & 1U));
                else         CrossCoreSetFlag<2, PIPE_FIX>(12U + (wi & 3U));
                set_flag(PIPE_FIX, PIPE_M, eC);
                set_flag(PIPE_M, PIPE_MTE1, eA);
            }
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
    }
}

} // namespace Ft2dHybrid64

// Inlined ft2d_inv_f16.h
// =========================================================================
// CASES 12 & 14: V3 BATCH-PIPELINED FUSED-L1 FP16-CUBE (4096 MAC/cyc) MIX_AIC_1_2!
//   C12 [2, 256, 2048] inv (R1=4, R2=32), C14 [2, 512, 1024] inv (R1=8, R2=16)
//   - Non-power-of-2 wsBH stride = 16448 halfs (+128B) kills 32KB L2 set thrashing in AIC!
//   - Deferred twM/twBc load (after AIV1(B1)) eliminates 24KB AIV1 startup stall!
//   - FP16 Interleave (4x fewer vnchwconv_b16 vs FP32) + balanced 3A/3B/3C core rotation (13 max waves)!
//   - ws = 0, maxAic=20/24 (40/48 AIV) safe!
// =========================================================================
namespace Ft2dHybrid64Inv {
using namespace AscendC;
using namespace ft2d_common;

constexpr uint32_t kWsRowStrideH = 16384U; // exact 32KB/row = 2MiB/batch, 512B aligned for FixPipe/MTE2!
__aicore__ inline uint64_t WaveOffH(uint32_t w) {
    return static_cast<uint64_t>(w) * 4096ULL;
}

struct W64InvF16Tables { uint16_t wRe[4096]; uint16_t wIm[4096]; uint16_t wNeg[4096]; };
constexpr W64InvF16Tables MakeW64InvF16() {
    W64InvF16Tables t{};
    constexpr double kS = 1.0 / 16.0;
    uint16_t cs[64]{}, sn[64]{}, nsn[64]{};
    for (int i = 0; i < 64; ++i) {
        double cv = 0.0, sv = 0.0; c_sincos_frac(i, 64, cv, sv);
        cs[i]  = d_to_f16_bits( cv * kS);
        sn[i]  = d_to_f16_bits( sv * kS);
        nsn[i] = d_to_f16_bits(-sv * kS);
    }
    for (int mb = 0; mb < 4; ++mb)
        for (int kb = 0; kb < 4; ++kb)
            for (int mi = 0; mi < 16; ++mi) {
                int r = mb * 16 + mi;
                for (int ki = 0; ki < 16; ++ki) {
                    int c = kb * 16 + ki, a = (r * c) & 63;
                    int idx = ((mb * 4 + kb) * 16 + mi) * 16 + ki;
                    t.wRe[idx] = cs[a]; t.wIm[idx] = sn[a]; t.wNeg[idx] = nsn[a];
                }
            }
    return t;
}
alignas(512) __gm__ static constexpr W64InvF16Tables kW64InvF16 = MakeW64InvF16();

struct M64InvF16Table { uint16_t m64[16384]; };
constexpr M64InvF16Table MakeM64InvF16() {
    M64InvF16Table t{};
    constexpr double kS = 1.0 / 16.0;
    uint16_t cs[64]{}, sn[64]{}, nsn[64]{};
    for (int i = 0; i < 64; ++i) {
        double cv = 0.0, sv = 0.0; c_sincos_frac(i, 64, cv, sv);
        cs[i]  = d_to_f16_bits( cv * kS);
        sn[i]  = d_to_f16_bits( sv * kS);
        nsn[i] = d_to_f16_bits(-sv * kS);
    }
    uint32_t idx = 0U;
    for (int kb = 0; kb < 8; ++kb)
        for (int nb = 0; nb < 8; ++nb)
            for (int ni = 0; ni < 16; ++ni) {
                int c = nb * 16 + ni;
                int k1 = (c < 64) ? c : (c - 64);
                bool cIm = (c >= 64);
                for (int ki = 0; ki < 16; ++ki) {
                    int r = kb * 16 + ki;
                    int n1 = (r < 64) ? r : (r - 64);
                    bool rIm = (r >= 64);
                    int a = (n1 * k1) & 63;
                    uint16_t v = 0;
                    if (!rIm && !cIm)     v = cs[a];
                    else if (rIm && !cIm) v = nsn[a];
                    else if (!rIm && cIm) v = sn[a];
                    else                  v = cs[a];
                    t.m64[idx++] = v;
                }
            }
    return t;
}
alignas(512) __gm__ static constexpr M64InvF16Table kM64InvF16 = MakeM64InvF16();

template <int R>
struct HybridTwInvH {
    uint16_t re[(R - 1) * 64];
    uint16_t im[(R - 1) * 64];
    uint16_t neg[(R - 1) * 64];
};
template <int R>
constexpr HybridTwInvH<R> MakeHybridTwInvH() {
    HybridTwInvH<R> t{};
    constexpr int P = R * 64;
    for (int a = 1; a < R; ++a)
        for (int b = 0; b < 64; ++b) {
            double c = 0.0, s = 0.0; c_sincos_frac(a * b, P, c, s);
            int idx = (a - 1) * 64 + b;
            t.re[idx]  = d_to_f16_bits(c);
            t.im[idx]  = d_to_f16_bits(s);
            t.neg[idx] = d_to_f16_bits(-s);
        }
    return t;
}
alignas(512) __gm__ static constexpr HybridTwInvH<4>  kTw256InvH  = MakeHybridTwInvH<4>();
alignas(512) __gm__ static constexpr HybridTwInvH<8>  kTw512InvH  = MakeHybridTwInvH<8>();
alignas(512) __gm__ static constexpr HybridTwInvH<16> kTw1024InvH = MakeHybridTwInvH<16>();
alignas(512) __gm__ static constexpr HybridTwInvH<32> kTw2048InvH = MakeHybridTwInvH<32>();

struct BcastTw16H { uint16_t re[2048]; uint16_t im[2048]; uint16_t neg[2048]; };
constexpr BcastTw16H MakeBcastTw16H() {
    BcastTw16H t{};
    constexpr double kInvScale = 1.0 / 2048.0;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            double c = 0.0, s = 0.0; c_sincos_frac(a * b, 16, c, s);
            uint16_t cr = d_to_f16_bits(c * kInvScale), ci = d_to_f16_bits(s * kInvScale), cn = d_to_f16_bits(-s * kInvScale);
            int base = (a * 4 + b) * 128;
            for (int k = 0; k < 128; ++k) { t.re[base + k] = cr; t.im[base + k] = ci; t.neg[base + k] = cn; }
        }
    return t;
}
struct BcastTw32H { uint16_t re[2048]; uint16_t im[2048]; uint16_t neg[2048]; };
constexpr BcastTw32H MakeBcastTw32H() {
    BcastTw32H t{};
    constexpr double kInvScale = 1.0 / 2048.0;
    for (int a = 0; a < 8; ++a)
        for (int b = 0; b < 4; ++b) {
            double c = 0.0, s = 0.0; c_sincos_frac(a * b, 32, c, s);
            uint16_t cr = d_to_f16_bits(c * kInvScale), ci = d_to_f16_bits(s * kInvScale), cn = d_to_f16_bits(-s * kInvScale);
            int base = (a * 4 + b) * 64;
            for (int k = 0; k < 64; ++k) { t.re[base + k] = cr; t.im[base + k] = ci; t.neg[base + k] = cn; }
        }
    return t;
}
alignas(512) __gm__ static constexpr BcastTw16H kBcastTw16H = MakeBcastTw16H();
alignas(512) __gm__ static constexpr BcastTw32H kBcastTw32H = MakeBcastTw32H();

// Hoisted-VA Fast FP16 Interleave: VA0..VA3 (Pass 1 b16) & VA4..VA7 (Pass 2 b32) preloaded ONCE before 3A!
__aicore__ inline void InitInterleaveF16_VA(
    __ubuf__ half* srcRe, __ubuf__ half* srcIm,
    __ubuf__ half* t0, __ubuf__ half* t1, __ubuf__ half* aoSH)
{
    if ASCEND_IS_AIV {
        uint64_t sa[16], da[16];
        #pragma unroll
        for (uint32_t q = 0U; q < 8U; ++q) {
            sa[2U * q]      = reinterpret_cast<uint64_t>(srcRe + q * 16U);
            sa[2U * q + 1U] = reinterpret_cast<uint64_t>(srcIm + q * 16U);
            da[q]           = reinterpret_cast<uint64_t>(t0 + q * 16U);
            da[q + 8U]      = reinterpret_cast<uint64_t>(t1 + q * 16U);
        }
        set_va_reg_sb(VA0, da); set_va_reg_sb(VA1, da + 8);
        set_va_reg_sb(VA2, sa); set_va_reg_sb(VA3, sa + 8);
        #pragma unroll
        for (uint32_t j = 0U; j < 8U; ++j) {
            sa[j]           = reinterpret_cast<uint64_t>(t0 + j * 16U);
            sa[j + 8U]      = reinterpret_cast<uint64_t>(t1 + j * 16U);
            da[2U * j]      = reinterpret_cast<uint64_t>(aoSH + j * 32U);
            da[2U * j + 1U] = reinterpret_cast<uint64_t>(aoSH + j * 32U + 16U);
        }
        set_va_reg_sb(VA4, da); set_va_reg_sb(VA5, da + 8);
        set_va_reg_sb(VA6, sa); set_va_reg_sb(VA7, sa + 8);
    }
}

__aicore__ inline void InterleaveF16_2048_ToF32(
    __ubuf__ float* dstAoS, __ubuf__ half* srcRe, __ubuf__ half* srcIm,
    __ubuf__ half* t0, __ubuf__ half* t1, __ubuf__ half* aoSH)
{
    if ASCEND_IS_AIV {
        (void)srcRe; (void)srcIm; (void)t0; (void)t1;
        scatter_vnchwconv_b16(VA0, VA2, 16, 8, 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, 16, 16, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ULL, ~0ULL);
        vconv_f162f32(dstAoS, aoSH, 64, 1, 1, 8, 4);
    }
}

// ---- Fully Vectorized AIV2 Wave for C14 (R2 = 16, 2 rows = 8 KB FP16 -> 16 KB FP32!) ----
__aicore__ inline void Aiv2Wave_InvF16_R16_2Rows(
    __ubuf__ half* rawH,
    __ubuf__ half* aRe, __ubuf__ half* aIm,
    __ubuf__ half* bRe, __ubuf__ half* bIm,
    __ubuf__ half* t0,  __ubuf__ half* t1,
    __ubuf__ half* twRe, __ubuf__ half* twIm, __ubuf__ half* twNeg,
    __ubuf__ half* w16Re, __ubuf__ half* w16Im, __ubuf__ half* w16Neg,
    __ubuf__ half* aoSH, __ubuf__ float* outF)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t S4 = 576U;
        half zeroH = static_cast<half>(0.0f);
        set_vector_mask(0ULL, ~0ULL);
        vadds(aRe, rawH,       zeroH, 2, 1, 1, 4, 128);
        vadds(aIm, rawH + 64U, zeroH, 2, 1, 1, 4, 128);
        vmul(aRe + 128U, rawH +  128U, twRe, 15, 1, 1, 1, 8, 8, 4);
        vmul(aRe + 192U, rawH + 2176U, twRe, 15, 1, 1, 1, 8, 8, 4);
        vmul(aIm + 128U, rawH +  128U, twIm, 15, 1, 1, 1, 8, 8, 4);
        vmul(aIm + 192U, rawH + 2176U, twIm, 15, 1, 1, 1, 8, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(aRe + 128U, rawH +  192U, twNeg, 15, 1, 1, 1, 8, 8, 4);
        vmla(aRe + 192U, rawH + 2240U, twNeg, 15, 1, 1, 1, 8, 8, 4);
        vmla(aIm + 128U, rawH +  192U, twRe,  15, 1, 1, 1, 8, 8, 4);
        vmla(aIm + 192U, rawH + 2240U, twRe,  15, 1, 1, 1, 8, 8, 4);
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ULL, ~0ULL);
        vadd(t0 + 0U * S4, aRe +    0U, aRe + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t1 + 0U * S4, aIm +    0U, aIm + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t0 + 1U * S4, aRe +  512U, aRe + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t1 + 1U * S4, aIm +  512U, aIm + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 2U * S4, aRe +    0U, aRe + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t1 + 2U * S4, aIm +    0U, aIm + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 3U * S4, aRe +  512U, aRe + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t1 + 3U * S4, aIm +  512U, aIm + 1536U, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(bRe +    0U, t0 + 0U * S4, t0 + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bIm +    0U, t1 + 0U * S4, t1 + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 1024U, t0 + 0U * S4, t0 + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 1024U, t1 + 0U * S4, t1 + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bRe +  512U, t0 + 2U * S4, t1 + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bIm +  512U, t1 + 2U * S4, t0 + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bRe + 1536U, t0 + 2U * S4, t1 + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 1536U, t1 + 2U * S4, t0 + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(aRe, bRe, w16Re, 16, 1, 1, 1, 8, 8, 8);
        vmul(aIm, bRe, w16Im, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(aRe, bIm, w16Neg, 16, 1, 1, 1, 8, 8, 8);
        vmla(aIm, bIm, w16Re,  16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(t0 + 0U * S4, aRe +   0U, aRe + 256U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t1 + 0U * S4, aIm +   0U, aIm + 256U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t0 + 1U * S4, aRe + 128U, aRe + 384U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t1 + 1U * S4, aIm + 128U, aIm + 384U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t0 + 2U * S4, aRe +   0U, aRe + 256U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t1 + 2U * S4, aIm +   0U, aIm + 256U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t0 + 3U * S4, aRe + 128U, aRe + 384U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t1 + 3U * S4, aIm + 128U, aIm + 384U, 4, 1, 1, 1, 8, 32, 32);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, ~0ULL);
        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            uint32_t dR = r * 1024U, sR = r * 64U;
            vadd(bRe + dR +   0U, t0 + 0U * S4 + sR, t0 + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bIm + dR +   0U, t1 + 0U * S4 + sR, t1 + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bRe + dR + 512U, t0 + 0U * S4 + sR, t0 + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bIm + dR + 512U, t1 + 0U * S4 + sR, t1 + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bRe + dR + 256U, t0 + 2U * S4 + sR, t1 + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bIm + dR + 256U, t1 + 2U * S4 + sR, t0 + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bRe + dR + 768U, t0 + 2U * S4 + sR, t1 + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bIm + dR + 768U, t1 + 2U * S4 + sR, t0 + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
        }
        pipe_barrier(PIPE_V);
        InterleaveF16_2048_ToF32(outF, bRe, bIm, t0, t1, aoSH);
    }
}

// ---- Fully Vectorized AIV2 Wave for C12 (R2 = 32, 1 row = 8 KB FP16 -> 16 KB FP32!) ----
__aicore__ inline void Aiv2Wave_InvF16_R32_1Row(
    __ubuf__ half* rawH,
    __ubuf__ half* aRe, __ubuf__ half* aIm,
    __ubuf__ half* bRe, __ubuf__ half* bIm,
    __ubuf__ half* t0,  __ubuf__ half* t1,
    __ubuf__ half* twRe, __ubuf__ half* twIm, __ubuf__ half* twNeg,
    __ubuf__ half* w32Re, __ubuf__ half* w32Im, __ubuf__ half* w32Neg,
    __ubuf__ half* aoSH, __ubuf__ float* outF)
{
    if ASCEND_IS_AIV {
        half zeroH = static_cast<half>(0.0f);
        half cPosH = static_cast<half>(kInvSqrt2);
        set_vector_mask(0ULL, ~0ULL);
        vadds(aRe, rawH,       zeroH, 1, 1, 1, 8, 8);
        vadds(aIm, rawH + 64U, zeroH, 1, 1, 1, 8, 8);
        vmul(aRe + 64U, rawH + 128U, twRe,  31, 1, 1, 1, 4, 8, 4);
        vmul(aIm + 64U, rawH + 128U, twIm,  31, 1, 1, 1, 4, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(aRe + 64U, rawH + 192U, twNeg, 31, 1, 1, 1, 4, 8, 4);
        vmla(aIm + 64U, rawH + 192U, twRe,  31, 1, 1, 1, 4, 8, 4);
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ULL, ~0ULL);
        constexpr uint32_t S = 256U, SP = 256U;
        vadd(t0,           aRe, aRe + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vadd(t1,           aIm, aIm + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 4U * SP, aRe, aRe + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vsub(t1 + 4U * SP, aIm, aIm + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(aRe + 0U * SP, t0 + 0U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(aIm + 0U * SP, t1 + 0U * SP, t1 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aRe + 2U * SP, t0 + 0U * SP, t0 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aIm + 2U * SP, t1 + 0U * SP, t1 + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        {
            __ubuf__ half* d0r = t0 + 4U * SP; __ubuf__ half* d0i = t1 + 4U * SP;
            __ubuf__ half* d1r = t0 + 5U * SP; __ubuf__ half* d1i = t1 + 5U * SP;
            __ubuf__ half* d2r = t0 + 6U * SP; __ubuf__ half* d2i = t1 + 6U * SP;
            __ubuf__ half* d3r = t0 + 7U * SP; __ubuf__ half* d3i = t1 + 7U * SP;
            vsub(aRe + 5U * SP, d1r, d1i, 2, 1, 1, 1, 8, 8, 8);
            vadd(aIm + 5U * SP, d1r, d1i, 2, 1, 1, 1, 8, 8, 8);
            vadd(aRe + 7U * SP, d3r, d3i, 2, 1, 1, 1, 8, 8, 8);
            vsub(aIm + 7U * SP, d3r, d3i, 2, 1, 1, 1, 8, 8, 8);
            vsub(aRe + 4U * SP, d0r, d2i, 2, 1, 1, 1, 8, 8, 8);
            vadd(aIm + 4U * SP, d0i, d2r, 2, 1, 1, 1, 8, 8, 8);
            vadd(aRe + 6U * SP, d0r, d2i, 2, 1, 1, 1, 8, 8, 8);
            vsub(aIm + 6U * SP, d0i, d2r, 2, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vsub(t0 + 0U * S, aRe + 5U * SP, aRe + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(t0 + 1U * S, aIm + 5U * SP, aIm + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(t0 + 2U * S, aRe + 5U * SP, aRe + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(t0 + 3U * S, aIm + 5U * SP, aIm + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bRe + 0U * S, aRe + 0U * SP, aRe + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bIm + 0U * S, aIm + 0U * SP, aIm + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 4U * S, aRe + 0U * SP, aRe + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 4U * S, aIm + 0U * SP, aIm + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 2U * S, aRe + 2U * SP, aIm + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bIm + 2U * S, aIm + 2U * SP, aRe + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bRe + 6U * S, aRe + 2U * SP, aIm + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 6U * S, aIm + 2U * SP, aRe + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(aRe, t0, cPosH, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(bRe + 1U * S, aRe + 4U * SP, aRe + 0U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bIm + 1U * S, aIm + 4U * SP, aRe + 1U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 5U * S, aRe + 4U * SP, aRe + 0U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 5U * S, aIm + 4U * SP, aRe + 1U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 3U * S, aRe + 6U * SP, aRe + 3U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bIm + 3U * S, aIm + 6U * SP, aRe + 2U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bRe + 7U * S, aRe + 6U * SP, aRe + 3U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 7U * S, aIm + 6U * SP, aRe + 2U * S, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(aRe, bRe, w32Re, 16, 1, 1, 1, 8, 8, 8);
        vmul(aIm, bRe, w32Im, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(aRe, bIm, w32Neg, 16, 1, 1, 1, 8, 8, 8);
        vmla(aIm, bIm, w32Re,  16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, ~0ULL);
        constexpr uint32_t T4 = 512U;
        vadd(t0 + 0U * T4, aRe +   0U, aRe + 128U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t1 + 0U * T4, aIm +   0U, aIm + 128U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t0 + 1U * T4, aRe +  64U, aRe + 192U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t1 + 1U * T4, aIm +  64U, aIm + 192U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t0 + 2U * T4, aRe +   0U, aRe + 128U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t1 + 2U * T4, aIm +   0U, aIm + 128U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t0 + 3U * T4, aRe +  64U, aRe + 192U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t1 + 3U * T4, aIm +  64U, aIm + 192U, 8, 1, 1, 1, 4, 16, 16);
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ULL, ~0ULL);
        vadd(bRe +    0U, t0 + 0U * T4, t0 + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bIm +    0U, t1 + 0U * T4, t1 + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bRe + 1024U, t0 + 0U * T4, t0 + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 1024U, t1 + 0U * T4, t1 + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bRe +  512U, t0 + 2U * T4, t1 + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bIm +  512U, t1 + 2U * T4, t0 + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bRe + 1536U, t0 + 2U * T4, t1 + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bIm + 1536U, t1 + 2U * T4, t0 + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        InterleaveF16_2048_ToF32(outF, bRe, bIm, t0, t1, aoSH);
    }
}

// ---- 2-Wave Batched AIV2 for C14 (4 rows = 16 KB FP16 -> 32 KB FP32, 50% fewer pipe_barriers & masks!) ----
__aicore__ inline void Aiv2Wave2_InvF16_R16(
    __ubuf__ half* rawH, __gm__ half* nextGm, uint16_t nextBlks,
    __ubuf__ half* aRe, __ubuf__ half* aIm,
    __ubuf__ half* bRe, __ubuf__ half* bIm,
    __ubuf__ half* t0,  __ubuf__ half* t1,
    __ubuf__ half* twRe, __ubuf__ half* twIm, __ubuf__ half* twNeg,
    __ubuf__ half* w16Re, __ubuf__ half* w16Im, __ubuf__ half* w16Neg,
    __ubuf__ half* aoSH, __ubuf__ float* outF)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t S4 = 576U;
        __ubuf__ half* rawA = rawH;           __ubuf__ half* rawB = rawH + 4096U;
        __ubuf__ half* aReA = aRe;            __ubuf__ half* aReB = aRe  + 2048U;
        __ubuf__ half* aImA = aIm;            __ubuf__ half* aImB = aIm  + 2048U;
        __ubuf__ half* bReA = bRe;            __ubuf__ half* bReB = bRe  + 2048U;
        __ubuf__ half* bImA = bIm;            __ubuf__ half* bImB = bIm  + 2048U;
        __ubuf__ half* t0A  = t0;             __ubuf__ half* t0B  = t0   + 2304U;
        __ubuf__ half* t1A  = t1;             __ubuf__ half* t1B  = t1   + 2304U;
        half zeroH = static_cast<half>(0.0f);

        set_vector_mask(0ULL, ~0ULL);
        vadds(aReA, rawA,       zeroH, 2, 1, 1, 4, 128);
        vadds(aImA, rawA + 64U, zeroH, 2, 1, 1, 4, 128);
        vadds(aReB, rawB,       zeroH, 2, 1, 1, 4, 128);
        vadds(aImB, rawB + 64U, zeroH, 2, 1, 1, 4, 128);
        vmul(aReA + 128U, rawA +  128U, twRe, 15, 1, 1, 1, 8, 8, 4);
        vmul(aReA + 192U, rawA + 2176U, twRe, 15, 1, 1, 1, 8, 8, 4);
        vmul(aImA + 128U, rawA +  128U, twIm, 15, 1, 1, 1, 8, 8, 4);
        vmul(aImA + 192U, rawA + 2176U, twIm, 15, 1, 1, 1, 8, 8, 4);
        vmul(aReB + 128U, rawB +  128U, twRe, 15, 1, 1, 1, 8, 8, 4);
        vmul(aReB + 192U, rawB + 2176U, twRe, 15, 1, 1, 1, 8, 8, 4);
        vmul(aImB + 128U, rawB +  128U, twIm, 15, 1, 1, 1, 8, 8, 4);
        vmul(aImB + 192U, rawB + 2176U, twIm, 15, 1, 1, 1, 8, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(aReA + 128U, rawA +  192U, twNeg, 15, 1, 1, 1, 8, 8, 4);
        vmla(aReA + 192U, rawA + 2240U, twNeg, 15, 1, 1, 1, 8, 8, 4);
        vmla(aImA + 128U, rawA +  192U, twRe,  15, 1, 1, 1, 8, 8, 4);
        vmla(aImA + 192U, rawA + 2240U, twRe,  15, 1, 1, 1, 8, 8, 4);
        vmla(aReB + 128U, rawB +  192U, twNeg, 15, 1, 1, 1, 8, 8, 4);
        vmla(aReB + 192U, rawB + 2240U, twNeg, 15, 1, 1, 1, 8, 8, 4);
        vmla(aImB + 128U, rawB +  192U, twRe,  15, 1, 1, 1, 8, 8, 4);
        vmla(aImB + 192U, rawB + 2240U, twRe,  15, 1, 1, 1, 8, 8, 4);
        if (nextBlks != 0U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(rawH, nextGm, 0, 1, nextBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ULL, ~0ULL);
        vadd(t0A + 0U * S4, aReA +    0U, aReA + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t1A + 0U * S4, aImA +    0U, aImA + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t0A + 1U * S4, aReA +  512U, aReA + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t1A + 1U * S4, aImA +  512U, aImA + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0A + 2U * S4, aReA +    0U, aReA + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t1A + 2U * S4, aImA +    0U, aImA + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0A + 3U * S4, aReA +  512U, aReA + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t1A + 3U * S4, aImA +  512U, aImA + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t0B + 0U * S4, aReB +    0U, aReB + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t1B + 0U * S4, aImB +    0U, aImB + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t0B + 1U * S4, aReB +  512U, aReB + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vadd(t1B + 1U * S4, aImB +  512U, aImB + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0B + 2U * S4, aReB +    0U, aReB + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t1B + 2U * S4, aImB +    0U, aImB + 1024U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t0B + 3U * S4, aReB +  512U, aReB + 1536U, 4, 1, 1, 1, 8, 8, 8);
        vsub(t1B + 3U * S4, aImB +  512U, aImB + 1536U, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(bReA +    0U, t0A + 0U * S4, t0A + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImA +    0U, t1A + 0U * S4, t1A + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReA + 1024U, t0A + 0U * S4, t0A + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 1024U, t1A + 0U * S4, t1A + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReA +  512U, t0A + 2U * S4, t1A + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImA +  512U, t1A + 2U * S4, t0A + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bReA + 1536U, t0A + 2U * S4, t1A + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 1536U, t1A + 2U * S4, t0A + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bReB +    0U, t0B + 0U * S4, t0B + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImB +    0U, t1B + 0U * S4, t1B + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReB + 1024U, t0B + 0U * S4, t0B + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 1024U, t1B + 0U * S4, t1B + 1U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReB +  512U, t0B + 2U * S4, t1B + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImB +  512U, t1B + 2U * S4, t0B + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bReB + 1536U, t0B + 2U * S4, t1B + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 1536U, t1B + 2U * S4, t0B + 3U * S4, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(aReA, bReA, w16Re, 16, 1, 1, 1, 8, 8, 8);
        vmul(aImA, bReA, w16Im, 16, 1, 1, 1, 8, 8, 8);
        vmul(aReB, bReB, w16Re, 16, 1, 1, 1, 8, 8, 8);
        vmul(aImB, bReB, w16Im, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(aReA, bImA, w16Neg, 16, 1, 1, 1, 8, 8, 8);
        vmla(aImA, bImA, w16Re,  16, 1, 1, 1, 8, 8, 8);
        vmla(aReB, bImB, w16Neg, 16, 1, 1, 1, 8, 8, 8);
        vmla(aImB, bImB, w16Re,  16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(t0A + 0U * S4, aReA +   0U, aReA + 256U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t1A + 0U * S4, aImA +   0U, aImA + 256U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t0A + 1U * S4, aReA + 128U, aReA + 384U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t1A + 1U * S4, aImA + 128U, aImA + 384U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t0A + 2U * S4, aReA +   0U, aReA + 256U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t1A + 2U * S4, aImA +   0U, aImA + 256U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t0A + 3U * S4, aReA + 128U, aReA + 384U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t1A + 3U * S4, aImA + 128U, aImA + 384U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t0B + 0U * S4, aReB +   0U, aReB + 256U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t1B + 0U * S4, aImB +   0U, aImB + 256U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t0B + 1U * S4, aReB + 128U, aReB + 384U, 4, 1, 1, 1, 8, 32, 32);
        vadd(t1B + 1U * S4, aImB + 128U, aImB + 384U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t0B + 2U * S4, aReB +   0U, aReB + 256U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t1B + 2U * S4, aImB +   0U, aImB + 256U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t0B + 3U * S4, aReB + 128U, aReB + 384U, 4, 1, 1, 1, 8, 32, 32);
        vsub(t1B + 3U * S4, aImB + 128U, aImB + 384U, 4, 1, 1, 1, 8, 32, 32);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, ~0ULL);
        #pragma unroll
        for (uint32_t r = 0U; r < 2U; ++r) {
            uint32_t dR = r * 1024U, sR = r * 64U;
            vadd(bReA + dR +   0U, t0A + 0U * S4 + sR, t0A + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bImA + dR +   0U, t1A + 0U * S4 + sR, t1A + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bReA + dR + 512U, t0A + 0U * S4 + sR, t0A + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bImA + dR + 512U, t1A + 0U * S4 + sR, t1A + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bReA + dR + 256U, t0A + 2U * S4 + sR, t1A + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bImA + dR + 256U, t1A + 2U * S4 + sR, t0A + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bReA + dR + 768U, t0A + 2U * S4 + sR, t1A + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bImA + dR + 768U, t1A + 2U * S4 + sR, t0A + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bReB + dR +   0U, t0B + 0U * S4 + sR, t0B + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bImB + dR +   0U, t1B + 0U * S4 + sR, t1B + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bReB + dR + 512U, t0B + 0U * S4 + sR, t0B + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bImB + dR + 512U, t1B + 0U * S4 + sR, t1B + 1U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bReB + dR + 256U, t0B + 2U * S4 + sR, t1B + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bImB + dR + 256U, t1B + 2U * S4 + sR, t0B + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vadd(bReB + dR + 768U, t0B + 2U * S4 + sR, t1B + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
            vsub(bImB + dR + 768U, t1B + 2U * S4 + sR, t0B + 3U * S4 + sR, 4, 1, 1, 1, 4, 8, 8);
        }
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b16(VA0, VA2, 32, 8, 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, 32, 16, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_vector_mask(~0ULL, ~0ULL);
        vconv_f162f32(outF, aoSH, 128, 1, 1, 8, 4);
    }
}

// ---- 2-Wave Batched AIV2 for C12 (2 rows = 16 KB FP16 -> 32 KB FP32, 50% fewer pipe_barriers & masks!) ----
__aicore__ inline void Aiv2Wave2_InvF16_R32(
    __ubuf__ half* rawH, __gm__ half* nextGm, uint16_t nextBlks,
    __ubuf__ half* aRe, __ubuf__ half* aIm,
    __ubuf__ half* bRe, __ubuf__ half* bIm,
    __ubuf__ half* t0,  __ubuf__ half* t1,
    __ubuf__ half* twRe, __ubuf__ half* twIm, __ubuf__ half* twNeg,
    __ubuf__ half* w32Re, __ubuf__ half* w32Im, __ubuf__ half* w32Neg,
    __ubuf__ half* aoSH, __ubuf__ float* outF)
{
    if ASCEND_IS_AIV {
        __ubuf__ half* rawA = rawH;           __ubuf__ half* rawB = rawH + 4096U;
        __ubuf__ half* aReA = aRe;            __ubuf__ half* aReB = aRe  + 2048U;
        __ubuf__ half* aImA = aIm;            __ubuf__ half* aImB = aIm  + 2048U;
        __ubuf__ half* bReA = bRe;            __ubuf__ half* bReB = bRe  + 2048U;
        __ubuf__ half* bImA = bIm;            __ubuf__ half* bImB = bIm  + 2048U;
        __ubuf__ half* t0A  = t0;             __ubuf__ half* t0B  = t0   + 2048U;
        __ubuf__ half* t1A  = t1;             __ubuf__ half* t1B  = t1   + 2048U;
        half zeroH = static_cast<half>(0.0f);
        half cPosH = static_cast<half>(kInvSqrt2);

        set_vector_mask(0ULL, ~0ULL);
        vadds(aReA, rawA,       zeroH, 1, 1, 1, 8, 8);
        vadds(aImA, rawA + 64U, zeroH, 1, 1, 1, 8, 8);
        vadds(aReB, rawB,       zeroH, 1, 1, 1, 8, 8);
        vadds(aImB, rawB + 64U, zeroH, 1, 1, 1, 8, 8);
        vmul(aReA + 64U, rawA + 128U, twRe,  31, 1, 1, 1, 4, 8, 4);
        vmul(aImA + 64U, rawA + 128U, twIm,  31, 1, 1, 1, 4, 8, 4);
        vmul(aReB + 64U, rawB + 128U, twRe,  31, 1, 1, 1, 4, 8, 4);
        vmul(aImB + 64U, rawB + 128U, twIm,  31, 1, 1, 1, 4, 8, 4);
        pipe_barrier(PIPE_V);
        vmla(aReA + 64U, rawA + 192U, twNeg, 31, 1, 1, 1, 4, 8, 4);
        vmla(aImA + 64U, rawA + 192U, twRe,  31, 1, 1, 1, 4, 8, 4);
        vmla(aReB + 64U, rawB + 192U, twNeg, 31, 1, 1, 1, 4, 8, 4);
        vmla(aImB + 64U, rawB + 192U, twRe,  31, 1, 1, 1, 4, 8, 4);
        if (nextBlks != 0U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(rawH, nextGm, 0, 1, nextBlks, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ULL, ~0ULL);
        constexpr uint32_t S = 256U, SP = 256U;
        vadd(t0A,           aReA, aReA + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vadd(t1A,           aImA, aImA + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vsub(t0A + 4U * SP, aReA, aReA + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vsub(t1A + 4U * SP, aImA, aImA + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vadd(t0B,           aReB, aReB + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vadd(t1B,           aImB, aImB + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vsub(t0B + 4U * SP, aReB, aReB + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        vsub(t1B + 4U * SP, aImB, aImB + 4U * S, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(aReA + 0U * SP, t0A + 0U * SP, t0A + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(aImA + 0U * SP, t1A + 0U * SP, t1A + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aReA + 2U * SP, t0A + 0U * SP, t0A + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aImA + 2U * SP, t1A + 0U * SP, t1A + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aReA + 5U * SP, t0A + 5U * SP, t1A + 5U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aImA + 5U * SP, t0A + 5U * SP, t1A + 5U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aReA + 7U * SP, t0A + 7U * SP, t1A + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(aImA + 7U * SP, t0A + 7U * SP, t1A + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(aReA + 4U * SP, t0A + 4U * SP, t1A + 6U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aImA + 4U * SP, t1A + 4U * SP, t0A + 6U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aReA + 6U * SP, t0A + 4U * SP, t1A + 6U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(aImA + 6U * SP, t1A + 4U * SP, t0A + 6U * SP, 2, 1, 1, 1, 8, 8, 8);

        vadd(aReB + 0U * SP, t0B + 0U * SP, t0B + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vadd(aImB + 0U * SP, t1B + 0U * SP, t1B + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aReB + 2U * SP, t0B + 0U * SP, t0B + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aImB + 2U * SP, t1B + 0U * SP, t1B + 2U * SP, 4, 1, 1, 1, 8, 8, 8);
        vsub(aReB + 5U * SP, t0B + 5U * SP, t1B + 5U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aImB + 5U * SP, t0B + 5U * SP, t1B + 5U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aReB + 7U * SP, t0B + 7U * SP, t1B + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(aImB + 7U * SP, t0B + 7U * SP, t1B + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(aReB + 4U * SP, t0B + 4U * SP, t1B + 6U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aImB + 4U * SP, t1B + 4U * SP, t0B + 6U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(aReB + 6U * SP, t0B + 4U * SP, t1B + 6U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(aImB + 6U * SP, t1B + 4U * SP, t0B + 6U * SP, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vsub(t0A + 0U * S, aReA + 5U * SP, aReA + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(t0A + 1U * S, aImA + 5U * SP, aImA + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(t0A + 2U * S, aReA + 5U * SP, aReA + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(t0A + 3U * S, aImA + 5U * SP, aImA + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bReA + 0U * S, aReA + 0U * SP, aReA + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImA + 0U * S, aImA + 0U * SP, aImA + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReA + 4U * S, aReA + 0U * SP, aReA + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 4U * S, aImA + 0U * SP, aImA + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReA + 2U * S, aReA + 2U * SP, aImA + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImA + 2U * S, aImA + 2U * SP, aReA + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bReA + 6U * S, aReA + 2U * SP, aImA + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 6U * S, aImA + 2U * SP, aReA + 3U * SP, 2, 1, 1, 1, 8, 8, 8);

        vsub(t0B + 0U * S, aReB + 5U * SP, aReB + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(t0B + 1U * S, aImB + 5U * SP, aImB + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(t0B + 2U * S, aReB + 5U * SP, aReB + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(t0B + 3U * S, aImB + 5U * SP, aImB + 7U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bReB + 0U * S, aReB + 0U * SP, aReB + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImB + 0U * S, aImB + 0U * SP, aImB + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReB + 4U * S, aReB + 0U * SP, aReB + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 4U * S, aImB + 0U * SP, aImB + 1U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReB + 2U * S, aReB + 2U * SP, aImB + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImB + 2U * S, aImB + 2U * SP, aReB + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vadd(bReB + 6U * S, aReB + 2U * SP, aImB + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 6U * S, aImB + 2U * SP, aReB + 3U * SP, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmuls(aReA, t0A, cPosH, 8, 1, 1, 8, 8);
        vmuls(aReB, t0B, cPosH, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(bReA + 1U * S, aReA + 4U * SP, aReA + 0U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImA + 1U * S, aImA + 4U * SP, aReA + 1U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReA + 5U * S, aReA + 4U * SP, aReA + 0U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 5U * S, aImA + 4U * SP, aReA + 1U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReA + 3U * S, aReA + 6U * SP, aReA + 3U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImA + 3U * S, aImA + 6U * SP, aReA + 2U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bReA + 7U * S, aReA + 6U * SP, aReA + 3U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 7U * S, aImA + 6U * SP, aReA + 2U * S, 2, 1, 1, 1, 8, 8, 8);

        vadd(bReB + 1U * S, aReB + 4U * SP, aReB + 0U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImB + 1U * S, aImB + 4U * SP, aReB + 1U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReB + 5U * S, aReB + 4U * SP, aReB + 0U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 5U * S, aImB + 4U * SP, aReB + 1U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bReB + 3U * S, aReB + 6U * SP, aReB + 3U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bImB + 3U * S, aImB + 6U * SP, aReB + 2U * S, 2, 1, 1, 1, 8, 8, 8);
        vadd(bReB + 7U * S, aReB + 6U * SP, aReB + 3U * S, 2, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 7U * S, aImB + 6U * SP, aReB + 2U * S, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmul(aReA, bReA, w32Re, 16, 1, 1, 1, 8, 8, 8);
        vmul(aImA, bReA, w32Im, 16, 1, 1, 1, 8, 8, 8);
        vmul(aReB, bReB, w32Re, 16, 1, 1, 1, 8, 8, 8);
        vmul(aImB, bReB, w32Im, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(aReA, bImA, w32Neg, 16, 1, 1, 1, 8, 8, 8);
        vmla(aImA, bImA, w32Re,  16, 1, 1, 1, 8, 8, 8);
        vmla(aReB, bImB, w32Neg, 16, 1, 1, 1, 8, 8, 8);
        vmla(aImB, bImB, w32Re,  16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, ~0ULL);
        constexpr uint32_t T4 = 512U;
        vadd(t0A + 0U * T4, aReA +   0U, aReA + 128U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t1A + 0U * T4, aImA +   0U, aImA + 128U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t0A + 1U * T4, aReA +  64U, aReA + 192U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t1A + 1U * T4, aImA +  64U, aImA + 192U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t0A + 2U * T4, aReA +   0U, aReA + 128U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t1A + 2U * T4, aImA +   0U, aImA + 128U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t0A + 3U * T4, aReA +  64U, aReA + 192U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t1A + 3U * T4, aImA +  64U, aImA + 192U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t0B + 0U * T4, aReB +   0U, aReB + 128U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t1B + 0U * T4, aImB +   0U, aImB + 128U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t0B + 1U * T4, aReB +  64U, aReB + 192U, 8, 1, 1, 1, 4, 16, 16);
        vadd(t1B + 1U * T4, aImB +  64U, aImB + 192U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t0B + 2U * T4, aReB +   0U, aReB + 128U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t1B + 2U * T4, aImB +   0U, aImB + 128U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t0B + 3U * T4, aReB +  64U, aReB + 192U, 8, 1, 1, 1, 4, 16, 16);
        vsub(t1B + 3U * T4, aImB +  64U, aImB + 192U, 8, 1, 1, 1, 4, 16, 16);
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ULL, ~0ULL);
        vadd(bReA +    0U, t0A + 0U * T4, t0A + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImA +    0U, t1A + 0U * T4, t1A + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReA + 1024U, t0A + 0U * T4, t0A + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 1024U, t1A + 0U * T4, t1A + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReA +  512U, t0A + 2U * T4, t1A + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImA +  512U, t1A + 2U * T4, t0A + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bReA + 1536U, t0A + 2U * T4, t1A + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImA + 1536U, t1A + 2U * T4, t0A + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bReB +    0U, t0B + 0U * T4, t0B + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImB +    0U, t1B + 0U * T4, t1B + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReB + 1024U, t0B + 0U * T4, t0B + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 1024U, t1B + 0U * T4, t1B + 1U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bReB +  512U, t0B + 2U * T4, t1B + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bImB +  512U, t1B + 2U * T4, t0B + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vadd(bReB + 1536U, t0B + 2U * T4, t1B + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        vsub(bImB + 1536U, t1B + 2U * T4, t0B + 3U * T4, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b16(VA0, VA2, 32, 8, 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, 32, 16, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_vector_mask(~0ULL, ~0ULL);
        vconv_f162f32(outF, aoSH, 128, 1, 1, 8, 4);
    }
}

template <bool IS_C12>
__aicore__ inline void RunHybridInvF16(GM_ADDR x, GM_ADDR y, uint32_t grid) {
    // A/B verified on 910B3: C12 prefers L2 bypass on x; C14 wins -1.15us with L2 cache on x!
    __gm__ float* xGm   = ReadOnlyX<!IS_C12>(x);
    __gm__ float* yF    = reinterpret_cast<__gm__ float*>(y);
    // Exact 2 MiB each, strictly inside y[4..8MiB) with ZERO overlap against 3A y[0..4MiB) or 3B y[4..6MiB)!
    __gm__ half*  wsB0H = reinterpret_cast<__gm__ half*>(y) + 2097152ULL; // byte 4 MiB
    __gm__ half*  wsB1H = reinterpret_cast<__gm__ half*>(y) + 3145728ULL; // byte 6 MiB

    if ASCEND_IS_AIV {
        set_mask_norm();
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        uint32_t sub = static_cast<uint32_t>(get_subblockid());
        if (cid >= grid) return;
        uint32_t numAiv = grid << 1;
        uint32_t aid = (cid << 1) + sub;

        // ==================== PHASE 1: BATCH-PIPELINED DOUBLE-BUFFERED AIV1 ====================
        __ubuf__ float* buf0 = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));
        __ubuf__ float* buf1 = reinterpret_cast<__ubuf__ float*>(uintptr_t(32768));
        __ubuf__ half*  uRe  = reinterpret_cast<__ubuf__ half*>(uintptr_t(65536));
        __ubuf__ half*  uIm  = reinterpret_cast<__ubuf__ half*>(uintptr_t(81920));
        __ubuf__ half*  outH = uRe;
        __ubuf__ half*  t0   = reinterpret_cast<__ubuf__ half*>(uintptr_t(98560));
        __ubuf__ half*  t1   = reinterpret_cast<__ubuf__ half*>(uintptr_t(115200));
        __ubuf__ half*  bRe  = reinterpret_cast<__ubuf__ half*>(uintptr_t(131840));
        __ubuf__ half*  bIm  = reinterpret_cast<__ubuf__ half*>(uintptr_t(148224));
        __ubuf__ half*  twN  = reinterpret_cast<__ubuf__ half*>(uintptr_t(164864));
        __ubuf__ half*  twM  = reinterpret_cast<__ubuf__ half*>(uintptr_t(168704)); // BG3, ends 180608
        __ubuf__ half*  twBc = reinterpret_cast<__ubuf__ half*>(uintptr_t(181248)); // BG0, ends 193536 <= 196608

        // Load ONLY tiny twN (1-2.7 KB) before AIV1(B0) -> ZERO 24KB startup stall!
        if constexpr (IS_C12)
            copy_gm_to_ubuf(twN, const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kTw256InvH.re)), 0, 1, 36, 0, 0);
        else
            copy_gm_to_ubuf(twN, const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kTw512InvH.re)), 0, 1, 84, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

        // Preload AIV1 fused de-interleave+transpose VA0..VA7 ONCE before batch loop (C14: 0 VA setup in loop!)
        if constexpr (!IS_C12) {
            uint64_t sa0[16], da0[16], sa1[16], da1[16];
            #pragma unroll
            for (uint32_t i = 0U; i < 16U; ++i) {
                sa0[i] = reinterpret_cast<uint64_t>(bRe + i * 32U);
                sa1[i] = reinterpret_cast<uint64_t>(bRe + i * 32U + 16U);
            }
            #pragma unroll
            for (uint32_t k = 0U; k < 8U; ++k) {
                da0[2U * k]      = reinterpret_cast<uint64_t>(uRe + k * 512U);
                da0[2U * k + 1U] = reinterpret_cast<uint64_t>(uIm + k * 512U);
                da1[2U * k]      = reinterpret_cast<uint64_t>(uRe + (8U + k) * 512U);
                da1[2U * k + 1U] = reinterpret_cast<uint64_t>(uIm + (8U + k) * 512U);
            }
            set_va_reg_sb(VA0, da0); set_va_reg_sb(VA1, da0 + 8);
            set_va_reg_sb(VA2, sa0); set_va_reg_sb(VA3, sa0 + 8);
            set_va_reg_sb(VA4, da1); set_va_reg_sb(VA5, da1 + 8);
            set_va_reg_sb(VA6, sa1); set_va_reg_sb(VA7, sa1 + 8);
        }

        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        for (uint32_t b = 0U; b < 2U; ++b) {
            uint32_t effAid = (b == 0U) ? aid : (numAiv - 1U - aid);
            uint32_t cStart = (64U * effAid) / numAiv;
            uint32_t cEnd   = (64U * (effAid + 1U)) / numAiv;
            __gm__ float* xB = xGm + static_cast<uint64_t>(b) * 1048576ULL;
            __gm__ half*  wB = (b == 0U) ? wsB0H : wsB1H;

            if (cStart < cEnd) {
                if constexpr (IS_C12) {
                    copy_gm_to_ubuf(buf0, xB + static_cast<uint64_t>(cStart) * 4096ULL, 0, 2, 512, 32256, 0);
                    copy_gm_to_ubuf(buf1, xB + static_cast<uint64_t>(128U + cStart) * 4096ULL, 0, 2, 512, 32256, 0);
                } else {
                    copy_gm_to_ubuf(buf0, xB + static_cast<uint64_t>(cStart) * 2048ULL, 0, 4, 256, 16128, 0);
                    copy_gm_to_ubuf(buf1, xB + static_cast<uint64_t>(256U + cStart) * 2048ULL, 0, 4, 256, 16128, 0);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            if (b == 0U) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

            for (uint32_t r1 = cStart; r1 < cEnd; ++r1) {
                // Hoist scalar twiddle loads before wait_flag(MTE2->V) to hide behind MTE2!
                half cV[7], sV[7], nV[7];
                if constexpr (IS_C12) {
                    __ubuf__ half* twNIm  = twN + 192U;
                    __ubuf__ half* twNNeg = twN + 384U;
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 4U; ++kr0) {
                        uint32_t twI = (kr0 - 1U) * 64U + r1;
                        cV[kr0 - 1U] = twN[twI]; sV[kr0 - 1U] = twNIm[twI]; nV[kr0 - 1U] = twNNeg[twI];
                    }
                } else {
                    __ubuf__ half* twNIm  = twN + 448U;
                    __ubuf__ half* twNNeg = twN + 896U;
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                        uint32_t twI = (kr0 - 1U) * 64U + r1;
                        cV[kr0 - 1U] = twN[twI]; sV[kr0 - 1U] = twNIm[twI]; nV[kr0 - 1U] = twNNeg[twI];
                    }
                }

                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                set_vector_mask(~0ULL, ~0ULL);
                vconv_f322f16r(bRe, buf0, 128, 1, 1, 4, 8);
                vconv_f322f16r(bIm, buf1, 128, 1, 1, 4, 8);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                if (r1 + 1U < cEnd) {
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                    if constexpr (IS_C12) {
                        copy_gm_to_ubuf(buf0, xB + static_cast<uint64_t>(r1 + 1U) * 4096ULL, 0, 2, 512, 32256, 0);
                        copy_gm_to_ubuf(buf1, xB + static_cast<uint64_t>(128U + r1 + 1U) * 4096ULL, 0, 2, 512, 32256, 0);
                    } else {
                        copy_gm_to_ubuf(buf0, xB + static_cast<uint64_t>(r1 + 1U) * 2048ULL, 0, 4, 256, 16128, 0);
                        copy_gm_to_ubuf(buf1, xB + static_cast<uint64_t>(256U + r1 + 1U) * 2048ULL, 0, 4, 256, 16128, 0);
                    }
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                } else {
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                }

                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                pipe_barrier(PIPE_V);

                if constexpr (IS_C12) {
                    // Fused De-interleave + Transpose [4, 64, 32] complex -> uRe/uIm [32, 4, 64] (0 vreducev2, 0 end repack!)
                    uint64_t sa0[16], da0[16], sa1[16], da1[16];
                    #pragma unroll
                    for (uint32_t m2b = 0U; m2b < 4U; m2b += 2U) {
                        #pragma unroll
                        for (uint32_t i = 0U; i < 16U; ++i) {
                            sa0[i] = reinterpret_cast<uint64_t>(bRe + i * 64U + m2b * 16U);
                            sa1[i] = reinterpret_cast<uint64_t>(bRe + i * 64U + (m2b + 1U) * 16U);
                        }
                        #pragma unroll
                        for (uint32_t k = 0U; k < 8U; ++k) {
                            da0[2U * k]      = reinterpret_cast<uint64_t>(uRe + (m2b * 8U + k) * 256U);
                            da0[2U * k + 1U] = reinterpret_cast<uint64_t>(uIm + (m2b * 8U + k) * 256U);
                            da1[2U * k]      = reinterpret_cast<uint64_t>(uRe + ((m2b + 1U) * 8U + k) * 256U);
                            da1[2U * k + 1U] = reinterpret_cast<uint64_t>(uIm + ((m2b + 1U) * 8U + k) * 256U);
                        }
                        set_va_reg_sb(VA0, da0); set_va_reg_sb(VA1, da0 + 8);
                        set_va_reg_sb(VA2, sa0); set_va_reg_sb(VA3, sa0 + 8);
                        scatter_vnchwconv_b16(VA0, VA2, 16, 1, 64);
                        set_va_reg_sb(VA4, da1); set_va_reg_sb(VA5, da1 + 8);
                        set_va_reg_sb(VA6, sa1); set_va_reg_sb(VA7, sa1 + 8);
                        scatter_vnchwconv_b16(VA4, VA6, 16, 1, 64);
                    }
                    pipe_barrier(PIPE_V);

                    // Stage 1 Radix-4 simultaneously transposes [32, 4, 64] -> [4, 32, 64] contiguous!
                    constexpr uint32_t S = 2048U;
                    set_vector_mask(0ULL, ~0ULL);
                    vadd(t0 + 0U * S, uRe +   0U, uRe + 128U, 32, 1, 1, 1, 4, 16, 16);
                    vadd(t1 + 0U * S, uIm +   0U, uIm + 128U, 32, 1, 1, 1, 4, 16, 16);
                    vadd(t0 + 1U * S, uRe +  64U, uRe + 192U, 32, 1, 1, 1, 4, 16, 16);
                    vadd(t1 + 1U * S, uIm +  64U, uIm + 192U, 32, 1, 1, 1, 4, 16, 16);
                    vsub(t0 + 2U * S, uRe +   0U, uRe + 128U, 32, 1, 1, 1, 4, 16, 16);
                    vsub(t1 + 2U * S, uIm +   0U, uIm + 128U, 32, 1, 1, 1, 4, 16, 16);
                    vsub(t0 + 3U * S, uRe +  64U, uRe + 192U, 32, 1, 1, 1, 4, 16, 16);
                    vsub(t1 + 3U * S, uIm +  64U, uIm + 192U, 32, 1, 1, 1, 4, 16, 16);
                    pipe_barrier(PIPE_V);

                    set_vector_mask(~0ULL, ~0ULL);
                    vadd(bRe + 0U * S, t0 + 0U * S, t0 + 1U * S, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 0U * S, t1 + 0U * S, t1 + 1U * S, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 2U * S, t0 + 0U * S, t0 + 1U * S, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 2U * S, t1 + 0U * S, t1 + 1U * S, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 1U * S, t0 + 2U * S, t1 + 3U * S, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 1U * S, t1 + 2U * S, t0 + 3U * S, 16, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 3U * S, t0 + 2U * S, t1 + 3U * S, 16, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 3U * S, t1 + 2U * S, t0 + 3U * S, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    // Twiddle + direct pack into outH[kr0*4096 + m2*128 + (0|64)] (ZERO end repack!)
                    half zeroH = static_cast<half>(0.0f);
                    set_vector_mask(0ULL, ~0ULL);
                    vadds(outH +  0U, bRe, zeroH, 32, 1, 1, 8, 4);
                    vadds(outH + 64U, bIm, zeroH, 32, 1, 1, 8, 4);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 4U; ++kr0) {
                        uint32_t sOff = kr0 * S;
                        uint32_t dOff = kr0 * 4096U;
                        vmuls(outH + dOff +  0U, bRe + sOff, cV[kr0 - 1U], 32, 1, 1, 8, 4);
                        vmuls(outH + dOff + 64U, bRe + sOff, sV[kr0 - 1U], 32, 1, 1, 8, 4);
                    }
                    pipe_barrier(PIPE_V);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 4U; ++kr0) {
                        uint32_t sOff = kr0 * S;
                        uint32_t dOff = kr0 * 4096U;
                        vaxpy(outH + dOff +  0U, bIm + sOff, nV[kr0 - 1U], 32, 1, 1, 8, 4);
                        vaxpy(outH + dOff + 64U, bIm + sOff, cV[kr0 - 1U], 32, 1, 1, 8, 4);
                    }
                } else {
                    // Fused De-interleave + Transpose [8, 64, 16] complex -> uRe/uIm [16, 8, 64] (0 VA setup, 0 vreducev2, 0 end repack!)
                    scatter_vnchwconv_b16(VA0, VA2, 32, 1, 32);
                    scatter_vnchwconv_b16(VA4, VA6, 32, 1, 32);
                    pipe_barrier(PIPE_V);

                    // Stage 1 Radix-8 simultaneously transposes [16, 8, 64] -> [8, 16, 64] contiguous!
                    half cPosH = static_cast<half>(kInvSqrt2);
                    constexpr uint32_t S = 1024U, SP = 1024U;
                    set_vector_mask(0ULL, ~0ULL);
                    #pragma unroll
                    for (uint32_t r = 0U; r < 4U; ++r) {
                        vadd(t0 + r * SP,        uRe + r * 64U, uRe + (r + 4U) * 64U, 16, 1, 1, 1, 4, 32, 32);
                        vadd(t1 + r * SP,        uIm + r * 64U, uIm + (r + 4U) * 64U, 16, 1, 1, 1, 4, 32, 32);
                        vsub(t0 + (r + 4U) * SP, uRe + r * 64U, uRe + (r + 4U) * 64U, 16, 1, 1, 1, 4, 32, 32);
                        vsub(t1 + (r + 4U) * SP, uIm + r * 64U, uIm + (r + 4U) * 64U, 16, 1, 1, 1, 4, 32, 32);
                    }
                    pipe_barrier(PIPE_V);

                    set_vector_mask(~0ULL, ~0ULL);
                    vadd(uRe + 0U * SP, t0 + 0U * SP, t0 + 2U * SP, 16, 1, 1, 1, 8, 8, 8);
                    vadd(uIm + 0U * SP, t1 + 0U * SP, t1 + 2U * SP, 16, 1, 1, 1, 8, 8, 8);
                    vsub(uRe + 2U * SP, t0 + 0U * SP, t0 + 2U * SP, 16, 1, 1, 1, 8, 8, 8);
                    vsub(uIm + 2U * SP, t1 + 0U * SP, t1 + 2U * SP, 16, 1, 1, 1, 8, 8, 8);
                    {
                        __ubuf__ half* d0r = t0 + 4U * SP; __ubuf__ half* d0i = t1 + 4U * SP;
                        __ubuf__ half* d1r = t0 + 5U * SP; __ubuf__ half* d1i = t1 + 5U * SP;
                        __ubuf__ half* d2r = t0 + 6U * SP; __ubuf__ half* d2i = t1 + 6U * SP;
                        __ubuf__ half* d3r = t0 + 7U * SP; __ubuf__ half* d3i = t1 + 7U * SP;
                        vsub(uRe + 5U * SP, d1r, d1i, 8, 1, 1, 1, 8, 8, 8);
                        vadd(uIm + 5U * SP, d1r, d1i, 8, 1, 1, 1, 8, 8, 8);
                        vadd(uRe + 7U * SP, d3r, d3i, 8, 1, 1, 1, 8, 8, 8);
                        vsub(uIm + 7U * SP, d3r, d3i, 8, 1, 1, 1, 8, 8, 8);
                        vsub(uRe + 4U * SP, d0r, d2i, 8, 1, 1, 1, 8, 8, 8);
                        vadd(uIm + 4U * SP, d0i, d2r, 8, 1, 1, 1, 8, 8, 8);
                        vadd(uRe + 6U * SP, d0r, d2i, 8, 1, 1, 1, 8, 8, 8);
                        vsub(uIm + 6U * SP, d0i, d2r, 8, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    vsub(t0 + 0U * S, uRe + 5U * SP, uRe + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(t0 + 1U * S, uIm + 5U * SP, uIm + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(t0 + 2U * S, uRe + 5U * SP, uRe + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(t0 + 3U * S, uIm + 5U * SP, uIm + 7U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 0U * S, uRe + 0U * SP, uRe + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 0U * S, uIm + 0U * SP, uIm + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 4U * S, uRe + 0U * SP, uRe + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 4U * S, uIm + 0U * SP, uIm + 1U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 2U * S, uRe + 2U * SP, uIm + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 2U * S, uIm + 2U * SP, uRe + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 6U * S, uRe + 2U * SP, uIm + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 6U * S, uIm + 2U * SP, uRe + 3U * SP, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmuls(uRe, t0, cPosH, 32, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(bRe + 1U * S, uRe + 4U * SP, uRe + 0U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 1U * S, uIm + 4U * SP, uRe + 1U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 5U * S, uRe + 4U * SP, uRe + 0U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 5U * S, uIm + 4U * SP, uRe + 1U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bRe + 3U * S, uRe + 6U * SP, uRe + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bIm + 3U * S, uIm + 6U * SP, uRe + 2U * S, 8, 1, 1, 1, 8, 8, 8);
                    vadd(bRe + 7U * S, uRe + 6U * SP, uRe + 3U * S, 8, 1, 1, 1, 8, 8, 8);
                    vsub(bIm + 7U * S, uIm + 6U * SP, uRe + 2U * S, 8, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);

                    // Twiddle + direct pack into outH[kr0*2048 + m2*128 + (0|64)] (ZERO end repack!)
                    half zeroH = static_cast<half>(0.0f);
                    set_vector_mask(0ULL, ~0ULL);
                    vadds(outH +  0U, bRe, zeroH, 16, 1, 1, 8, 4);
                    vadds(outH + 64U, bIm, zeroH, 16, 1, 1, 8, 4);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                        uint32_t sOff = kr0 * S;
                        uint32_t dOff = kr0 * 2048U;
                        vmuls(outH + dOff +  0U, bRe + sOff, cV[kr0 - 1U], 16, 1, 1, 8, 4);
                        vmuls(outH + dOff + 64U, bRe + sOff, sV[kr0 - 1U], 16, 1, 1, 8, 4);
                    }
                    pipe_barrier(PIPE_V);
                    #pragma unroll
                    for (uint32_t kr0 = 1U; kr0 < 8U; ++kr0) {
                        uint32_t sOff = kr0 * S;
                        uint32_t dOff = kr0 * 2048U;
                        vaxpy(outH + dOff +  0U, bIm + sOff, nV[kr0 - 1U], 16, 1, 1, 8, 4);
                        vaxpy(outH + dOff + 64U, bIm + sOff, cV[kr0 - 1U], 16, 1, 1, 8, 4);
                    }
                }
                pipe_barrier(PIPE_V);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(wB + static_cast<uint64_t>(r1) * static_cast<uint64_t>(kWsRowStrideH), outH, 0, 1, 1024, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }

            CrossCoreSetFlag<2, PIPE_MTE3>(4U + b);
        }
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        // Load twM & twBc NOW (hidden behind AIC(B0) finishing!)
        if constexpr (IS_C12) {
            copy_gm_to_ubuf(twM,  const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kTw2048InvH.re)), 0, 1, 372, 0, 0);
            copy_gm_to_ubuf(twBc, const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kBcastTw32H.re)), 0, 1, 384, 0, 0);
        } else {
            copy_gm_to_ubuf(twM,  const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kTw1024InvH.re)), 0, 1, 180, 0, 0);
            copy_gm_to_ubuf(twBc, const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kBcastTw16H.re)), 0, 1, 384, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        // ==================== PHASE 3: 2-WAVE BATCHED AIV2 (50% fewer pipe_barriers, 16KB MTE2 / 32KB MTE3 bursts!) ====================
        __ubuf__ half*  rawH0 = reinterpret_cast<__ubuf__ half*>(uintptr_t(0));       // 16KB (2 waves)
        __ubuf__ float* outF0 = reinterpret_cast<__ubuf__ float*>(uintptr_t(16384));  // 32KB (2 waves FP32)
        __ubuf__ half*  saveH = reinterpret_cast<__ubuf__ half*>(uintptr_t(49152));   // 48KB (6 x 8KB, grid>=12 safe!)
        __ubuf__ half*  aRe2  = reinterpret_cast<__ubuf__ half*>(uintptr_t(98560));   // BG1 (8192B)
        __ubuf__ half*  aIm2  = reinterpret_cast<__ubuf__ half*>(uintptr_t(107008));  // BG2 (8192B)
        __ubuf__ half*  t0_2  = reinterpret_cast<__ubuf__ half*>(uintptr_t(115456));  // BG3 (9216B)
        __ubuf__ half*  t1_2  = reinterpret_cast<__ubuf__ half*>(uintptr_t(124928));  // BG0 (9216B)
        __ubuf__ half*  bRe2  = reinterpret_cast<__ubuf__ half*>(uintptr_t(134912));  // BG3 (8192B, 0 conflict vs aRe2[BG1] & twBc[BG0]!)
        __ubuf__ half*  bIm2  = reinterpret_cast<__ubuf__ half*>(uintptr_t(143872));  // BG2 (8192B, 0 conflict vs aRe2[BG1] & twBc[BG0]!)
        __ubuf__ half*  aoSH  = reinterpret_cast<__ubuf__ half*>(uintptr_t(152320));  // BG3 (16384B, ends 168704 <= 168704)

        __ubuf__ half* twMRe  = twM;
        __ubuf__ half* twMIm  = twM + (IS_C12 ? 1984U : 960U);
        __ubuf__ half* twMNeg = twM + (IS_C12 ? 3968U : 1920U);
        __ubuf__ half* wBcRe  = twBc;
        __ubuf__ half* wBcIm  = twBc + 2048U;
        __ubuf__ half* wBcNeg = twBc + 4096U;

        // Preload VA0..VA7 ONCE for ALL waves of 3A/3B/3C (works for both repeat=32 2-wave and repeat=16 1-wave!)
        InitInterleaveF16_VA(bRe2, bIm2, t0_2, t1_2, aoSH);

        // ---- 3A: Half-Batch Streamed Batch 0 (Half0 tiles 0..63 -> Flag 9; Half1 tiles 64..127 -> Flag 14!) ----
        // Eliminates AIV idle wait behind AIC(B0) second half!
        {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            #pragma unroll
            for (uint32_t hPart = 0U; hPart < 2U; ++hPart) {
                if (hPart == 0U) {
                    CrossCoreWaitFlag(9U);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                } else {
                    CrossCoreWaitFlag(14U);
                }
                uint32_t effA = (hPart == 0U) ? aid : (numAiv - 1U - aid);
                uint32_t iStart = (128U * effA) / numAiv;
                uint32_t iEnd   = (128U * (effA + 1U)) / numAiv;
                if (iStart < iEnd) {
                    uint32_t w0 = ((iStart >> 1) << 2) + (hPart << 1) + (iStart & 1U);
                    uint16_t b0 = (((iStart & 1U) == 0U) && (iStart + 1U < iEnd)) ? 512U : 256U;
                    copy_gm_to_ubuf(rawH0, wsB0H + WaveOffH(w0), 0, 1, b0, 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
                uint32_t idx = iStart;
                while (idx < iEnd) {
                    uint32_t w = ((idx >> 1) << 2) + (hPart << 1) + (idx & 1U);
                    if (((idx & 1U) == 0U) && (idx + 1U < iEnd)) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        uint32_t nIdx = idx + 2U;
                        __gm__ half* pNextGm = wsB0H;
                        uint16_t nBlks = 0U;
                        if (nIdx < iEnd) {
                            uint32_t nw = ((nIdx >> 1) << 2) + (hPart << 1) + (nIdx & 1U);
                            pNextGm = wsB0H + WaveOffH(nw);
                            nBlks = (((nIdx & 1U) == 0U) && (nIdx + 1U < iEnd)) ? 512U : 256U;
                        }
                        if constexpr (IS_C12)
                            Aiv2Wave2_InvF16_R32(rawH0, pNextGm, nBlks, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                        else
                            Aiv2Wave2_InvF16_R16(rawH0, pNextGm, nBlks, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        copy_ubuf_to_gm(yF + static_cast<uint64_t>(w) * 4096ULL, outF0, 0, 1, 1024, 0, 0);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        idx += 2U;
                    } else {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        if constexpr (IS_C12)
                            Aiv2Wave_InvF16_R32_1Row(rawH0, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                        else
                            Aiv2Wave_InvF16_R16_2Rows(rawH0, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                        uint32_t nIdx = idx + 1U;
                        if (nIdx < iEnd) {
                            uint32_t nw = ((nIdx >> 1) << 2) + (hPart << 1) + (nIdx & 1U);
                            uint16_t nBlks = (((nIdx & 1U) == 0U) && (nIdx + 1U < iEnd)) ? 512U : 256U;
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                            copy_gm_to_ubuf(rawH0, wsB0H + WaveOffH(nw), 0, 1, nBlks, 0, 0);
                            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                        }
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        copy_ubuf_to_gm(yF + static_cast<uint64_t>(w) * 4096ULL, outF0, 0, 1, 512, 0, 0);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                        idx += 1U;
                    }
                }
                if (hPart == 0U) {
                    // Ensure hPart==0's last wave is done reading rawH0 before hPart==1 loads rawH0!
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
            }
            CrossCoreSetFlag<2, PIPE_MTE2>(6U);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        // Barrier 2 fused with AIC(B1) completion on AIC: wait Flag 11!
        CrossCoreWaitFlag(11U);

        // ---- 3B (120 waves = 5/AIV on 24 AIVs!) + Contiguous Preload 3C (136 waves, <=6 on 24 AIVs)! ----
        uint32_t effAidC = (aid + 32U) % numAiv;
        uint32_t wStartC = 120U + (136U * effAidC) / numAiv;
        uint32_t wEndC   = 120U + (136U * (effAidC + 1U)) / numAiv;
        uint32_t nWC     = wEndC - wStartC;

        // ---- 3B: Batch 1a (waves 0..119 -> writes y[4..5.875MiB), ZERO OVERLAP WITH wsB1H y[6..8MiB)!) ----
        {
            uint32_t effAidB = (aid + 16U) % numAiv;
            uint32_t wStart = (120U * effAidB) / numAiv;
            uint32_t wEnd   = (120U * (effAidB + 1U)) / numAiv;
            uint32_t nW     = wEnd - wStart;
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            if (nW > 0U) {
                uint16_t b0 = (nW >= 2U) ? 512U : 256U;
                copy_gm_to_ubuf(rawH0, wsB1H + WaveOffH(wStart), 0, 1, b0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            // Preload ALL of 3C saveH in ONE single contiguous burst right behind 3B's first load!
            if (nWC > 0U) {
                copy_gm_to_ubuf(saveH, wsB1H + WaveOffH(wStartC), 0, 1, static_cast<uint16_t>(nWC * 256U), 0, 0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            uint32_t w = wStart;
            for (; w + 1U < wEnd; w += 2U) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                __gm__ half* pNextGm = (w + 2U < wEnd) ? (wsB1H + WaveOffH(w + 2U)) : wsB1H;
                uint16_t nBlks = (w + 2U < wEnd) ? ((w + 3U < wEnd) ? 512U : 256U) : 0U;
                if constexpr (IS_C12)
                    Aiv2Wave2_InvF16_R32(rawH0, pNextGm, nBlks, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                else
                    Aiv2Wave2_InvF16_R16(rawH0, pNextGm, nBlks, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(yF + 1048576ULL + static_cast<uint64_t>(w) * 4096ULL, outF0, 0, 1, 1024, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
            if (w < wEnd) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                if constexpr (IS_C12)
                    Aiv2Wave_InvF16_R32_1Row(rawH0, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                else
                    Aiv2Wave_InvF16_R16_2Rows(rawH0, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(yF + 1048576ULL + static_cast<uint64_t>(w) * 4096ULL, outF0, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
            CrossCoreSetFlag<0, PIPE_MTE2>(12U);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        // ---- 3C: Direct AIV Barrier 3 AFTER 3B guarantees ALL AIVs done reading BOTH 3C preload AND 3B wsB1H before writing y[6..8MiB)! ----
        CrossCoreWaitFlag(12U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            uint32_t i = 0U;
            for (; i + 1U < nWC; i += 2U) {
                __ubuf__ half* rH = saveH + i * 4096U;
                if constexpr (IS_C12)
                    Aiv2Wave2_InvF16_R32(rH, wsB1H, 0U, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                else
                    Aiv2Wave2_InvF16_R16(rH, wsB1H, 0U, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(yF + 1048576ULL + static_cast<uint64_t>(wStartC + i) * 4096ULL, outF0, 0, 1, 1024, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
            if (i < nWC) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                __ubuf__ half* rH = saveH + i * 4096U;
                if constexpr (IS_C12)
                    Aiv2Wave_InvF16_R32_1Row(rH, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                else
                    Aiv2Wave_InvF16_R16_2Rows(rH, aRe2, aIm2, bRe2, bIm2, t0_2, t1_2, twMRe, twMIm, twMNeg, wBcRe, wBcIm, wBcNeg, aoSH, outF0);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(yF + 1048576ULL + static_cast<uint64_t>(wStartC + i) * 4096ULL, outF0, 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    } else if ASCEND_IS_AIC {
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        if (cid >= grid) return;

        set_nd_para(1ULL);
        set_ctrl(sbitset0(get_ctrl(), 46)); // FP16 4096 MAC/cyc!

        constexpr uint32_t kL1W64 = 0U;      // 24KB
        constexpr uint32_t kL1M64 = 24576U;  // 32KB
        constexpr uint32_t kL1Z   = 65536U;  // 4 x 16KB = 64KB
        constexpr uint32_t kL1U   = 131072U; // 2 x 16KB = 32KB

        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1W64)),
                        const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kW64InvF16.wRe)), 0, 1, 768, 0, 0, PAD_NONE);
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1M64)),
                        const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kM64InvF16.m64)), 0, 1, 1024, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        load_cbuf_to_ca(reinterpret_cast<__ca__ half*>(uintptr_t(0U)),
                        reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1W64)), 0, 48, 1, 0, 0, false, inc);
        load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(uintptr_t(32768U)),
                        reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1M64)), 0, 64, 1, 0, 0, false, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        __ca__ half* l0AWRe  = reinterpret_cast<__ca__ half*>(uintptr_t(0U));
        __ca__ half* l0AWIm  = reinterpret_cast<__ca__ half*>(uintptr_t(8192U));
        __ca__ half* l0AWNeg = reinterpret_cast<__ca__ half*>(uintptr_t(16384U));
        __cb__ half* l0BM64  = reinterpret_cast<__cb__ half*>(uintptr_t(32768U));

        // AIC: 3 chunks: B0-Half0 (tiles 0..63 -> Flag 9!), B0-Half1 (tiles 64..127 -> Flag 14!), B1 (tiles 0..127 -> Flag 11!)
        for (uint32_t stage = 0U; stage < 3U; ++stage) {
            if (stage == 0U) {
                CrossCoreWaitFlag(4U);
                CrossCoreSetFlag<0, PIPE_FIX>(0U);
                CrossCoreWaitFlag(0U);
            }
            __gm__ half* wB = (stage < 2U) ? wsB0H : wsB1H;
            uint32_t tStart = 0U, tEnd = 0U;
            if (stage == 0U) {
                tStart = (64U * cid) / grid;
                tEnd   = (64U * (cid + 1U)) / grid;
            } else if (stage == 1U) {
                uint32_t rCid = grid - 1U - cid;
                tStart = 64U + (64U * rCid) / grid;
                tEnd   = 64U + (64U * (rCid + 1U)) / grid;
            } else {
                uint32_t rCid = grid - 1U - cid;
                tStart = (128U * rCid) / grid;
                tEnd   = (128U * (rCid + 1U)) / grid;
            }
            uint32_t nTiles = tEnd - tStart;

            uint32_t pre0 = (nTiles < 4U) ? nTiles : 4U;
            for (uint32_t k = 0U; k < pre0; ++k) {
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1Z + k * 16384U)),
                    wB + static_cast<uint64_t>(tStart + k) * 128ULL, 0, 1, 64, 128, 0, kWsRowStrideH, 64, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(2U + k));
            }

            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID6);
            set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID7);

            for (uint32_t i = 0U; i <= nTiles; ++i) {
                if (i < nTiles) {
                    uint32_t zSlot = i & 3U;
                    uint32_t p     = i & 1U;
                    event_t eZ     = static_cast<event_t>(2U + zSlot);
                    event_t eLB    = p ? EVENT_ID1 : EVENT_ID0;
                    event_t eC1    = p ? EVENT_ID1 : EVENT_ID0;
                    event_t eU     = p ? EVENT_ID7 : EVENT_ID6;

                    __cbuf__ half*  l1ZRe  = reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1Z + zSlot * 16384U));
                    __cbuf__ half*  l1ZIm  = l1ZRe + 4096U;
                    __cbuf__ half*  l1U    = reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1U + p * 16384U));
                    __cb__   half*  l0BRe  = reinterpret_cast<__cb__ half*>(uintptr_t(p * 16384U));
                    __cb__   half*  l0BIm  = l0BRe + 4096U;
                    __cc__   float* l0C1Re = reinterpret_cast<__cc__ float*>(uintptr_t(p * 32768U));
                    __cc__   float* l0C1Im = l0C1Re + 4096U;

                    wait_flag(PIPE_MTE2, PIPE_MTE1, eZ);
                    wait_flag(PIPE_M,    PIPE_MTE1, eLB);
                    #pragma unroll
                    for (uint32_t kb = 0U; kb < 4U; ++kb) {
                        load_cbuf_to_cb(l0BRe + kb * 1024U, l1ZRe + kb * 256U, 0, 4, 4, 0, 0, 1, inc);
                        load_cbuf_to_cb(l0BIm + kb * 1024U, l1ZIm + kb * 256U, 0, 4, 4, 0, 0, 1, inc);
                    }
                    set_flag(PIPE_MTE1, PIPE_M, eLB);

                    if (i + 4U < nTiles) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, eZ);
                        wait_flag(PIPE_MTE1, PIPE_MTE2, eZ);
                        copy_gm_to_cbuf_multi_nd2nz_b16(l1ZRe, wB + static_cast<uint64_t>(tStart + i + 4U) * 128ULL, 0, 1, 64, 128, 0, kWsRowStrideH, 64, 1, 0);
                        set_flag(PIPE_MTE2, PIPE_MTE1, eZ);
                    }

                    wait_flag(PIPE_MTE1, PIPE_M, eLB);
                    wait_flag(PIPE_FIX,  PIPE_M, eC1);
                    mad(l0C1Re, l0AWRe,  l0BRe, 64, 64, 64, 0, 0, 0, 1);
                    mad(l0C1Im, l0AWIm,  l0BRe, 64, 64, 64, 0, 0, 0, 1);
                    mad(l0C1Re, l0AWNeg, l0BIm, 64, 64, 64, 0, 0, 0, 0);
                    mad(l0C1Im, l0AWRe,  l0BIm, 64, 64, 64, 0, 0, 0, 0);
                    set_flag(PIPE_M, PIPE_MTE1, eLB);
                    set_flag(PIPE_M, PIPE_FIX,  eC1);
                    wait_flag(PIPE_M, PIPE_FIX, eC1);
                    wait_flag(PIPE_MTE1, PIPE_FIX, eU);
                    copy_matrix_cc_to_cbuf(l1U, l0C1Re, 0, 128, 64, 64, 64, 0, QuantMode_t::F322F16, 0, false, false);
                    set_flag(PIPE_FIX, PIPE_M,    eC1);
                    set_flag(PIPE_FIX, PIPE_MTE1, eU);
                }

                if (i >= 1U) {
                    uint32_t j  = i - 1U;
                    uint32_t pj = j & 1U;
                    event_t eLA = pj ? EVENT_ID3 : EVENT_ID2;
                    event_t eC2 = pj ? EVENT_ID3 : EVENT_ID2;
                    event_t eU  = pj ? EVENT_ID7 : EVENT_ID6;

                    __cbuf__ half*  l1U  = reinterpret_cast<__cbuf__ half*>(uintptr_t(kL1U + pj * 16384U));
                    __ca__   half*  l0AU = reinterpret_cast<__ca__ half*>(uintptr_t(32768U + pj * 16384U));
                    __cc__   float* l0C2 = reinterpret_cast<__cc__ float*>(uintptr_t(65536U + pj * 32768U));

                    wait_flag(PIPE_FIX, PIPE_MTE1, eU);
                    wait_flag(PIPE_M,   PIPE_MTE1, eLA);
                    #pragma unroll
                    for (uint32_t mb = 0U; mb < 4U; ++mb)
                        load_cbuf_to_ca(l0AU + mb * 2048U, l1U + mb * 256U, 0, 8, 4, 0, 0, 0, inc);
                    set_flag(PIPE_MTE1, PIPE_FIX, eU);
                    set_flag(PIPE_MTE1, PIPE_M,   eLA);

                    wait_flag(PIPE_MTE1, PIPE_M, eLA);
                    wait_flag(PIPE_FIX,  PIPE_M, eC2);
                    mad(l0C2, l0AU, l0BM64, 64, 128, 128, 3, 0, 0, 1);
                    set_flag(PIPE_M, PIPE_MTE1, eLA);
                    copy_matrix_cc_to_gm(wB + static_cast<uint64_t>(tStart + j) * 128ULL, l0C2, 0, 128, 64, kWsRowStrideH, 64, 3, QuantMode_t::F322F16, 0, false, true);
                    set_flag(PIPE_FIX, PIPE_M, eC2);
                }
            }
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID6);
            wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID7);

            if (stage == 0U) {
                // Release AIV2(3A-Half0) immediately after tiles 0..63!
                CrossCoreSetFlag<0, PIPE_FIX>(8U);
                CrossCoreWaitFlag(8U);
                CrossCoreSetFlag<2, PIPE_FIX>(9U);
            } else if (stage == 1U) {
                // Fused AIV1(B1) barrier + release AIV2(3A-Half1)!
                CrossCoreWaitFlag(5U);
                CrossCoreSetFlag<0, PIPE_FIX>(13U);
                CrossCoreWaitFlag(13U);
                CrossCoreSetFlag<2, PIPE_FIX>(14U);
            } else {
                // Fused Barrier 2 + release AIV2(3B)!
                CrossCoreWaitFlag(6U);
                CrossCoreSetFlag<0, PIPE_FIX>(10U);
                CrossCoreWaitFlag(10U);
                CrossCoreSetFlag<2, PIPE_FIX>(11U);
            }
        }
        // AIC exits early right after releasing 3B (AIV uses direct Barrier 3)!
    }
}

} // namespace Ft2dHybrid64Inv



namespace {
using namespace AscendC;

constexpr float kTwoPi    = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

__aicore__ inline void ExactSinCosRatio(uint32_t idx, uint32_t period, float sign, float& s, float& c) {
    uint32_t rem = idx & (period - 1U);
    float sSign = (sign < 0.0f) ? -1.0f : 1.0f;
    float cSign = 1.0f;
    uint32_t halfP = period >> 1;
    uint32_t quatP = period >> 2;
    uint32_t octP  = period >> 3;

    if (rem == 0U)            { s = 0.0f;   c = 1.0f;  return; }
    if (rem == halfP)         { s = 0.0f;   c = -1.0f; return; }
    if (rem == quatP)         { s = sSign;  c = 0.0f;  return; }
    if (rem == halfP + quatP) { s = -sSign; c = 0.0f;  return; }

    uint32_t qRem = rem;
    if (rem < quatP) {
        qRem = rem;
    } else if (rem < halfP) {
        qRem = halfP - rem;
        cSign = -1.0f;
    } else if (rem < halfP + quatP) {
        qRem = rem - halfP;
        sSign = -sSign;
        cSign = -1.0f;
    } else {
        qRem = period - rem;
        sSign = -sSign;
    }

    bool swapSC = false;
    if (octP > 0U && qRem > octP) {
        qRem = quatP - qRem;
        swapSC = true;
    }
    float r = static_cast<float>(static_cast<int32_t>(qRem)) * (kTwoPi / static_cast<float>(static_cast<int32_t>(period)));
    float r2 = r * r;
    float sv = r * (1.0f + r2 * (-1.66666667e-1f + r2 * (8.33333333e-3f + r2 * (-1.98412698e-4f + r2 * 2.75573192e-6f))));
    float cv = 1.0f + r2 * (-0.5f + r2 * (4.16666667e-2f + r2 * (-1.38888889e-3f + r2 * 2.48015873e-5f)));
    if (swapSC) {
        s = sSign * cv;
        c = cSign * sv;
    } else {
        s = sSign * sv;
        c = cSign * cv;
    }
}

__aicore__ inline void PrecomputeRoots(__ubuf__ float* rootRe, __ubuf__ float* rootIm, uint32_t L, float sign) {
    uint32_t half = L >> 1;
    for (uint32_t k = 0; k < half; ++k) {
        float s, c;
        ExactSinCosRatio(k, L, sign, s, c);
        rootRe[k] = c;
        rootIm[k] = s;
    }
}

// (Direct Cube Mode 2 vetoed for Cases 6/7 by Iron Law #1 optimistic floor 9.73/14.17us > tbest;
//  replaced by Pure AIV_ONLY Radix-8x8 + scatter_vnchwconv_b32 in ft2d_med_aiv.h!)

// =========================================================================
// General AIV Fallback (v3 verified 15/15 PASS) for Mode 0 & Mode 1
// =========================================================================
__aicore__ inline bool StockhamAxis0Radix4(
    LocalTensor<float>& aRe, LocalTensor<float>& aIm,
    LocalTensor<float>& bRe, LocalTensor<float>& bIm,
    LocalTensor<float>& twRe, LocalTensor<float>& twIm,
    LocalTensor<float>& t0, LocalTensor<float>& t1,
    __ubuf__ float* rootRe, __ubuf__ float* rootIm,
    uint32_t L, uint32_t K, float sign, uint32_t tCap)
{
    bool inB = false;
    uint32_t half = L >> 1;
    uint32_t quat = L >> 2;
    uint8_t blkK = static_cast<uint8_t>(K >> 3);

    uint32_t m = 1;
    uint32_t log2L = 0;
    for (uint32_t tmp = L; tmp > 1; tmp >>= 1) ++log2L;

    if ((log2L & 1U) != 0U) {
        BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(2U * blkK), blkK, blkK};
        for (uint32_t j0 = 0; j0 < half; j0 += 255U) {
            uint32_t cnt = half - j0;
            if (cnt > 255U) cnt = 255U;
            Add(bRe[(j0 << 1) * K],        aRe[j0 * K], aRe[(j0 + half) * K], K, static_cast<uint8_t>(cnt), rp);
            Add(bIm[(j0 << 1) * K],        aIm[j0 * K], aIm[(j0 + half) * K], K, static_cast<uint8_t>(cnt), rp);
            Sub(bRe[((j0 << 1) + 1U) * K], aRe[j0 * K], aRe[(j0 + half) * K], K, static_cast<uint8_t>(cnt), rp);
            Sub(bIm[((j0 << 1) + 1U) * K], aIm[j0 * K], aIm[(j0 + half) * K], K, static_cast<uint8_t>(cnt), rp);
        }
        PipeBarrier<PIPE_V>();
        inB = true;
        m = 2;
    }

    while (m < L) {
        LocalTensor<float>& sRe = inB ? bRe : aRe;
        LocalTensor<float>& sIm = inB ? bIm : aIm;
        LocalTensor<float>& dRe = inB ? aRe : bRe;
        LocalTensor<float>& dIm = inB ? aIm : bIm;
        uint32_t q = quat / m;

        if (m == 1U && (4U * blkK <= 255U)) {
            uint32_t maxJ = tCap / K;
            if (maxJ > 255U) maxJ = 255U;
            if (maxJ == 0U) maxJ = 1U;
            BinaryRepeatParams rpOut{1, 1, 1, static_cast<uint8_t>(4U * blkK), blkK, blkK};
            for (uint32_t j0 = 0; j0 < q; j0 += maxJ) {
                uint32_t cnt = q - j0;
                if (cnt > maxJ) cnt = maxJ;
                uint32_t len = cnt * K;
                uint32_t i0 = j0 * K;
                uint32_t i1 = (j0 + quat) * K;
                uint32_t i2 = (j0 + 2U * quat) * K;
                uint32_t i3 = (j0 + 3U * quat) * K;
                Add(t0,   sRe[i0], sRe[i2], len);
                Add(t1,   sIm[i0], sIm[i2], len);
                Sub(twRe, sRe[i0], sRe[i2], len);
                Sub(twIm, sIm[i0], sIm[i2], len);
                PipeBarrier<PIPE_V>();
                Add(sRe[i0], sRe[i1], sRe[i3], len);
                Add(sIm[i0], sIm[i1], sIm[i3], len);
                Sub(sRe[i2], sRe[i1], sRe[i3], len);
                Sub(sIm[i2], sIm[i1], sIm[i3], len);
                PipeBarrier<PIPE_V>();

                uint32_t o0 = (j0 * 4U) * K;
                uint32_t o1 = (j0 * 4U + 1U) * K;
                uint32_t o2 = (j0 * 4U + 2U) * K;
                uint32_t o3 = (j0 * 4U + 3U) * K;
                Add(dRe[o0], t0, sRe[i0], K, static_cast<uint8_t>(cnt), rpOut);
                Add(dIm[o0], t1, sIm[i0], K, static_cast<uint8_t>(cnt), rpOut);
                Sub(dRe[o2], t0, sRe[i0], K, static_cast<uint8_t>(cnt), rpOut);
                Sub(dIm[o2], t1, sIm[i0], K, static_cast<uint8_t>(cnt), rpOut);
                if (sign < 0.0f) {
                    Add(dRe[o1], twRe, sIm[i2], K, static_cast<uint8_t>(cnt), rpOut);
                    Sub(dIm[o1], twIm, sRe[i2], K, static_cast<uint8_t>(cnt), rpOut);
                    Sub(dRe[o3], twRe, sIm[i2], K, static_cast<uint8_t>(cnt), rpOut);
                    Add(dIm[o3], twIm, sRe[i2], K, static_cast<uint8_t>(cnt), rpOut);
                } else {
                    Sub(dRe[o1], twRe, sIm[i2], K, static_cast<uint8_t>(cnt), rpOut);
                    Add(dIm[o1], twIm, sRe[i2], K, static_cast<uint8_t>(cnt), rpOut);
                    Add(dRe[o3], twRe, sIm[i2], K, static_cast<uint8_t>(cnt), rpOut);
                    Sub(dIm[o3], twIm, sRe[i2], K, static_cast<uint8_t>(cnt), rpOut);
                }
                PipeBarrier<PIPE_V>();
            }
            inB = !inB;
            m <<= 2;
        } else {
            uint32_t q2 = half / m;
            uint32_t stride = half / m;
            uint32_t mK = m * K;

            if (m == 2U && (4U * blkK <= 255U)) {
                BinaryRepeatParams rp{1, 1, 1, static_cast<uint8_t>(4U * blkK), static_cast<uint8_t>(2U * blkK), static_cast<uint8_t>(2U * blkK)};
                for (uint32_t j0 = 0; j0 < q2; j0 += 255U) {
                    uint32_t cnt = q2 - j0;
                    if (cnt > 255U) cnt = 255U;
                    uint32_t i0 = (j0 * 2U) * K;
                    uint32_t i1 = (j0 * 2U + half) * K;
                    uint32_t o0 = (j0 * 4U) * K;
                    uint32_t o1 = (j0 * 4U + 2U) * K;
                    Add(dRe[o0], sRe[i0], sRe[i1], K, static_cast<uint8_t>(cnt), rp);
                    Add(dIm[o0], sIm[i0], sIm[i1], K, static_cast<uint8_t>(cnt), rp);
                    Sub(dRe[o1], sRe[i0], sRe[i1], K, static_cast<uint8_t>(cnt), rp);
                    Sub(dIm[o1], sIm[i0], sIm[i1], K, static_cast<uint8_t>(cnt), rp);
                    i0 += K; i1 += K; o0 += K; o1 += K;
                    if (sign < 0.0f) {
                        Add(dRe[o0], sRe[i0], sIm[i1], K, static_cast<uint8_t>(cnt), rp);
                        Sub(dIm[o0], sIm[i0], sRe[i1], K, static_cast<uint8_t>(cnt), rp);
                        Sub(dRe[o1], sRe[i0], sIm[i1], K, static_cast<uint8_t>(cnt), rp);
                        Add(dIm[o1], sIm[i0], sRe[i1], K, static_cast<uint8_t>(cnt), rp);
                    } else {
                        Sub(dRe[o0], sRe[i0], sIm[i1], K, static_cast<uint8_t>(cnt), rp);
                        Add(dIm[o0], sIm[i0], sRe[i1], K, static_cast<uint8_t>(cnt), rp);
                        Add(dRe[o1], sRe[i0], sIm[i1], K, static_cast<uint8_t>(cnt), rp);
                        Sub(dIm[o1], sIm[i0], sRe[i1], K, static_cast<uint8_t>(cnt), rp);
                    }
                }
                PipeBarrier<PIPE_V>();
            } else {
                for (uint32_t k = 0; k < m; ++k) {
                    float wr = rootRe[k * stride];
                    float wi = rootIm[k * stride];
                    Duplicate(twRe[k * K], wr, K);
                    Duplicate(twIm[k * K], wi, K);
                }
                PipeBarrier<PIPE_V>();

                for (uint32_t j = 0; j < q2; ++j) {
                    uint32_t i0Base = (j * m) * K;
                    uint32_t i1Base = (j * m + half) * K;
                    uint32_t o0Base = (j * (m << 1)) * K;
                    uint32_t o1Base = (j * (m << 1) + m) * K;
                    for (uint32_t off = 0; off < mK; off += tCap) {
                        uint32_t len = mK - off;
                        if (len > tCap) len = tCap;
                        Mul(t0, sRe[i1Base + off], twRe[off], len);
                        Mul(t1, sIm[i1Base + off], twIm[off], len);
                        PipeBarrier<PIPE_V>();
                        Sub(t0, t0, t1, len);
                        PipeBarrier<PIPE_V>();
                        Add(dRe[o0Base + off], sRe[i0Base + off], t0, len);
                        Sub(dRe[o1Base + off], sRe[i0Base + off], t0, len);
                        PipeBarrier<PIPE_V>();

                        Mul(t0, sRe[i1Base + off], twIm[off], len);
                        Mul(t1, sIm[i1Base + off], twRe[off], len);
                        PipeBarrier<PIPE_V>();
                        Add(t0, t0, t1, len);
                        PipeBarrier<PIPE_V>();
                        Add(dIm[o0Base + off], sIm[i0Base + off], t0, len);
                        Sub(dIm[o1Base + off], sIm[i0Base + off], t0, len);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            inB = !inB;
            m <<= 1;
        }
    }
    return inB;
}

__aicore__ inline uint32_t FallbackFactor1(uint32_t L) {
    if (L <= 16U) return L;
    if (L == 32U) return 4U;
    if (L == 64U || L == 128U) return 8U;
    if (L == 256U || L == 512U) return 16U;
    if (L == 1024U || L == 2048U) return 32U;
    return 64U;
}
__aicore__ inline void RunAivFallback(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const FourierTransform2DTilingData& t) {
    uint32_t fbB = t.B, fbN = t.N, fbM = t.M;
    uint32_t fbMode = (fbN * fbM <= 2048U) ? 0U : 1U;
    uint32_t fbColK = 64U;
    while (fbColK > 8U && (fbN * fbColK > 4096U || fbColK > fbM)) fbColK >>= 1;
    if (fbColK > fbM) fbColK = fbM;
    if (fbColK < 8U) fbColK = fbM;
    uint32_t fbTilesPerBatch = (fbM + fbColK - 1U) / fbColK;
    uint32_t fbTotalColTiles = fbB * fbTilesPerBatch;
    while (fbTotalColTiles < 20U && fbColK > 8U && (fbM % (fbColK >> 1) == 0U)) {
        fbColK >>= 1;
        fbTilesPerBatch = fbM / fbColK;
        fbTotalColTiles = fbB * fbTilesPerBatch;
    }
    uint32_t fbTotalRows = fbB * fbN;
    uint32_t fbRowM1 = FallbackFactor1(fbM);
    uint32_t fbRowM2 = fbM / fbRowM1;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 186 * 1024);

    uint32_t aivId = static_cast<uint32_t>(GetBlockIdx());
    uint32_t totalAiv = t.numAiv;
    if (aivId >= totalAiv) return;

    GlobalTensor<float> xGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), static_cast<uint64_t>(t.B) * t.N * t.M * 2ULL);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), static_cast<uint64_t>(t.B) * t.N * t.M * 2ULL);
    LocalTensor<float> base = ubBuf.Get<float>();
    float sign = t.inverse ? 1.0f : -1.0f;

    if (fbMode == 0) {
        uint32_t N = t.N, M = t.M, NM = N * M;
        if (N == 2U && M == 2U) {
            LocalTensor<float> raw = base[0];
            float sc = t.inverse ? 0.25f : 1.0f;
            for (uint32_t b = aivId; b < t.B; b += totalAiv) {
                uint64_t gmOff = static_cast<uint64_t>(b) * 8ULL;
                DataCopy(raw, xGm[gmOff], 8);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                __ubuf__ float* p = reinterpret_cast<__ubuf__ float*>(raw.GetPhyAddr());
                float r00 = p[0], i00 = p[1], r01 = p[2], i01 = p[3];
                float r10 = p[4], i10 = p[5], r11 = p[6], i11 = p[7];
                float a0r = r00 + r01, a0i = i00 + i01;
                float a1r = r00 - r01, a1i = i00 - i01;
                float b0r = r10 + r11, b0i = i10 + i11;
                float b1r = r10 - r11, b1i = i10 - i11;
                p[0] = (a0r + b0r) * sc; p[1] = (a0i + b0i) * sc;
                p[2] = (a1r + b1r) * sc; p[3] = (a1i + b1i) * sc;
                p[4] = (a0r - b0r) * sc; p[5] = (a0i - b0i) * sc;
                p[6] = (a1r - b1r) * sc; p[7] = (a1i - b1i) * sc;
                SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
                DataCopy(yGm[gmOff], raw, 8);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            return;
        }
        uint32_t rawFloats = (2U * NM + 7U) & ~7U;
        uint32_t Npad = (N < 8U) ? 8U : N;
        uint32_t Mpad = (M < 8U) ? 8U : M;
        uint32_t bufCap = (N * Mpad > M * Npad) ? (N * Mpad) : (M * Npad);
        bufCap = (bufCap + 63U) & ~63U;

        LocalTensor<float> raw  = base[0];
        LocalTensor<float> aRe  = base[rawFloats];
        LocalTensor<float> aIm  = base[rawFloats + bufCap];
        LocalTensor<float> bRe  = base[rawFloats + 2 * bufCap];
        LocalTensor<float> bIm  = base[rawFloats + 3 * bufCap];
        LocalTensor<float> twRe = base[rawFloats + 4 * bufCap];
        LocalTensor<float> twIm = base[rawFloats + 5 * bufCap];
        LocalTensor<float> t0   = base[rawFloats + 6 * bufCap];
        LocalTensor<float> t1   = base[rawFloats + 7 * bufCap];
        LocalTensor<float> rNRe = base[rawFloats + 8 * bufCap];
        LocalTensor<float> rNIm = base[rawFloats + 8 * bufCap + 512];
        LocalTensor<float> rMRe = base[rawFloats + 8 * bufCap + 1024];
        LocalTensor<float> rMIm = base[rawFloats + 8 * bufCap + 1536];
        LocalTensor<uint32_t> trIdx  = base[rawFloats + 8 * bufCap + 2048].ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> outIdx = base[rawFloats + 9 * bufCap + 2048].ReinterpretCast<uint32_t>();

        __ubuf__ float* pRNRe = reinterpret_cast<__ubuf__ float*>(rNRe.GetPhyAddr());
        __ubuf__ float* pRNIm = reinterpret_cast<__ubuf__ float*>(rNIm.GetPhyAddr());
        __ubuf__ float* pRMRe = reinterpret_cast<__ubuf__ float*>(rMRe.GetPhyAddr());
        __ubuf__ float* pRMIm = reinterpret_cast<__ubuf__ float*>(rMIm.GetPhyAddr());
        PrecomputeRoots(pRNRe, pRNIm, N, sign);
        PrecomputeRoots(pRMRe, pRMIm, M, sign);

        {
            __ubuf__ uint32_t* pTr = reinterpret_cast<__ubuf__ uint32_t*>(trIdx.GetPhyAddr());
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < Npad; ++n)
                    pTr[m * Npad + n] = (((n < N) ? n : 0U) * Mpad + m) * sizeof(float);
            __ubuf__ uint32_t* pOut = reinterpret_cast<__ubuf__ uint32_t*>(outIdx.GetPhyAddr());
            uint32_t imByteOff = bufCap * sizeof(float);
            for (uint32_t n = 0; n < N; ++n)
                for (uint32_t m = 0; m < M; ++m) {
                    uint32_t dst = n * M + m;
                    uint32_t src = m * Npad + n;
                    pOut[2 * dst]     = src * sizeof(float);
                    pOut[2 * dst + 1] = imByteOff + src * sizeof(float);
                }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (uint32_t b = aivId; b < t.B; b += totalAiv) {
            uint64_t gmOff = static_cast<uint64_t>(b) * NM * 2ULL;
            DataCopy(raw, xGm[gmOff], rawFloats);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (M >= 8U && (2U * NM) >= 64U) {
                uint64_t rsvd = 0;
                uint32_t total2 = 2U * NM;
                for (uint32_t off = 0; off < total2; off += 255 * 64) {
                    uint32_t chunk = total2 - off;
                    if (chunk > 255 * 64) chunk = 255 * 64;
                    GatherMaskParams p{1, static_cast<uint8_t>(chunk / 64U), 8, 0};
                    GatherMask(aRe[off >> 1], raw[off], 1, false, 64, p, rsvd);
                    GatherMask(aIm[off >> 1], raw[off], 2, false, 64, p, rsvd);
                }
                PipeBarrier<PIPE_V>();
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                __ubuf__ float* pRaw = reinterpret_cast<__ubuf__ float*>(raw.GetPhyAddr());
                __ubuf__ float* pR = reinterpret_cast<__ubuf__ float*>(aRe.GetPhyAddr());
                __ubuf__ float* pI = reinterpret_cast<__ubuf__ float*>(aIm.GetPhyAddr());
                for (uint32_t n = 0; n < N; ++n)
                    for (uint32_t m = 0; m < M; ++m) {
                        pR[n * Mpad + m] = pRaw[2 * (n * M + m)];
                        pI[n * Mpad + m] = pRaw[2 * (n * M + m) + 1];
                    }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }

            bool inB = StockhamAxis0Radix4(aRe, aIm, bRe, bIm, twRe, twIm, t0, t1, pRNRe, pRNIm, N, Mpad, sign, bufCap);
            LocalTensor<float>& cRe = inB ? bRe : aRe;
            LocalTensor<float>& cIm = inB ? bIm : aIm;
            LocalTensor<float>& nRe = inB ? aRe : bRe;
            LocalTensor<float>& nIm = inB ? aIm : bIm;
            Gather(nRe, cRe, trIdx, 0, M * Npad);
            Gather(nIm, cIm, trIdx, 0, M * Npad);
            PipeBarrier<PIPE_V>();
            bool inB2 = StockhamAxis0Radix4(nRe, nIm, cRe, cIm, twRe, twIm, t0, t1, pRMRe, pRMIm, M, Npad, sign, bufCap);
            LocalTensor<float>& fRe = inB2 ? cRe : nRe;
            Gather(raw, fRe, outIdx, 0, 2U * NM);
            PipeBarrier<PIPE_V>();
            if (t.inverse) {
                Muls(raw, raw, t.invNM, 2U * NM);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if ((2U * NM) % 8U == 0U) {
                DataCopy(yGm[gmOff], raw, 2U * NM);
            } else {
                DataCopyExtParams ext{1, static_cast<uint32_t>(2U * NM * sizeof(float)), 0, 0, 0};
                DataCopyPad(yGm[gmOff], raw, ext);
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        return;
    }

    // Mode 1: General 2-Pass AIV
    GlobalTensor<float> wsReGm, wsImGm;
    uint64_t planeElems = static_cast<uint64_t>(t.B) * t.N * t.M;
    uint64_t planeFloatsAligned = (planeElems + 127ULL) & ~127ULL;
    wsReGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace), planeFloatsAligned);
    wsImGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace) + planeFloatsAligned, planeFloatsAligned);

    {
        uint32_t N = t.N, K = fbColK, NK = N * K, halfNK = NK >> 1;
        uint32_t tCap = (halfNK > 1024U) ? 1024U : halfNK;
        LocalTensor<float> aRe  = base[0];
        LocalTensor<float> aIm  = base[NK];
        LocalTensor<float> bRe  = base[2 * NK];
        LocalTensor<float> bIm  = base[3 * NK];
        LocalTensor<float> twRe = base[4 * NK];
        LocalTensor<float> twIm = base[4 * NK + halfNK];
        LocalTensor<float> t0   = base[5 * NK];
        LocalTensor<float> t1   = base[5 * NK + tCap];
        LocalTensor<float> rNRe = base[5 * NK + 2 * tCap];
        LocalTensor<float> rNIm = base[5 * NK + 2 * tCap + 512];
        __ubuf__ float* pRNRe = reinterpret_cast<__ubuf__ float*>(rNRe.GetPhyAddr());
        __ubuf__ float* pRNIm = reinterpret_cast<__ubuf__ float*>(rNIm.GetPhyAddr());
        PrecomputeRoots(pRNRe, pRNIm, N, sign);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        uint32_t tilesPerBatch = t.M / K;
        uint32_t srcBlockLen = (2U * K) >> 3, srcStride = (2U * (t.M - K)) >> 3;
        uint32_t dstBlockLen = K >> 3, dstStride = (t.M - K) >> 3;
        LocalTensor<float> rawTile = base[2 * NK];

        for (uint32_t tileIdx = aivId; tileIdx < fbTotalColTiles; tileIdx += totalAiv) {
            uint32_t b = tileIdx / tilesPerBatch;
            uint32_t m0 = (tileIdx % tilesPerBatch) * K;
            uint64_t gmOff = (static_cast<uint64_t>(b) * N * t.M + m0) * 2ULL;
            DataCopyParams cpIn{static_cast<uint16_t>(N), static_cast<uint16_t>(srcBlockLen),
                                static_cast<uint16_t>(srcStride), 0};
            DataCopy(rawTile, xGm[gmOff], cpIn);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            uint64_t rsvd = 0;
            uint32_t total2NK = 2U * NK;
            for (uint32_t off = 0; off < total2NK; off += 255 * 64) {
                uint32_t chunk = total2NK - off;
                if (chunk > 255 * 64) chunk = 255 * 64;
                GatherMaskParams p{1, static_cast<uint8_t>(chunk / 64U), 8, 0};
                GatherMask(aRe[off >> 1], rawTile[off], 1, false, 64, p, rsvd);
                GatherMask(aIm[off >> 1], rawTile[off], 2, false, 64, p, rsvd);
            }
            PipeBarrier<PIPE_V>();
            bool inB = StockhamAxis0Radix4(aRe, aIm, bRe, bIm, twRe, twIm, t0, t1, pRNRe, pRNIm, N, K, sign, tCap);
            LocalTensor<float>& outRe = inB ? bRe : aRe;
            LocalTensor<float>& outIm = inB ? bIm : aIm;
            uint64_t wsOff = static_cast<uint64_t>(b) * N * t.M + m0;
            DataCopyParams cpOut{static_cast<uint16_t>(N), static_cast<uint16_t>(dstBlockLen),
                                 0, static_cast<uint16_t>(dstStride)};
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(wsReGm[wsOff], outRe, cpOut);
            DataCopy(wsImGm[wsOff], outIm, cpOut);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    SyncAll();

    {
        uint32_t M = t.M, M1 = fbRowM1, M2 = fbRowM2;
        uint32_t R = 2048U / M;
        if (R == 0U) R = 1U;
        uint32_t RM = R * M;

        LocalTensor<float> aRe     = base[0];
        LocalTensor<float> aIm     = base[RM];
        LocalTensor<float> bRe     = base[2 * RM];
        LocalTensor<float> bIm     = base[3 * RM];
        LocalTensor<float> outAoS  = base[4 * RM];
        LocalTensor<float> tw2Re   = base[6 * RM];
        LocalTensor<float> tw2Im   = base[6 * RM + M];
        LocalTensor<float> stgTwRe = base[6 * RM + 2 * M];
        LocalTensor<float> stgTwIm = base[6 * RM + 3 * M];
        LocalTensor<float> t0      = base[6 * RM + 4 * M];
        LocalTensor<float> t1      = base[6 * RM + 5 * M];
        LocalTensor<float> r1Re    = base[6 * RM + 6 * M];
        LocalTensor<float> r1Im    = base[6 * RM + 6 * M + 128];
        LocalTensor<float> r2Re    = base[6 * RM + 6 * M + 256];
        LocalTensor<float> r2Im    = base[6 * RM + 6 * M + 384];
        LocalTensor<uint32_t> transIdx = base[6 * RM + 6 * M + 512].ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> interIdx = base[6 * RM + 7 * M + 512].ReinterpretCast<uint32_t>();

        __ubuf__ float* pR1Re = reinterpret_cast<__ubuf__ float*>(r1Re.GetPhyAddr());
        __ubuf__ float* pR1Im = reinterpret_cast<__ubuf__ float*>(r1Im.GetPhyAddr());
        __ubuf__ float* pR2Re = reinterpret_cast<__ubuf__ float*>(r2Re.GetPhyAddr());
        __ubuf__ float* pR2Im = reinterpret_cast<__ubuf__ float*>(r2Im.GetPhyAddr());
        PrecomputeRoots(pR1Re, pR1Im, M1, sign);
        PrecomputeRoots(pR2Re, pR2Im, M2, sign);
        {
            __ubuf__ float* pTwR = reinterpret_cast<__ubuf__ float*>(tw2Re.GetPhyAddr());
            __ubuf__ float* pTwI = reinterpret_cast<__ubuf__ float*>(tw2Im.GetPhyAddr());
            for (uint32_t k1 = 0; k1 < M1; ++k1)
                for (uint32_t n2 = 0; n2 < M2; ++n2) {
                    float s, c;
                    ExactSinCosRatio(k1 * n2, M, sign, s, c);
                    pTwR[k1 * M2 + n2] = c;
                    pTwI[k1 * M2 + n2] = s;
                }
            __ubuf__ uint32_t* pTr = reinterpret_cast<__ubuf__ uint32_t*>(transIdx.GetPhyAddr());
            for (uint32_t n2 = 0; n2 < M2; ++n2)
                for (uint32_t k1 = 0; k1 < M1; ++k1)
                    pTr[n2 * M1 + k1] = (k1 * M2 + n2) * sizeof(float);
            __ubuf__ uint32_t* pIn = reinterpret_cast<__ubuf__ uint32_t*>(interIdx.GetPhyAddr());
            uint32_t imByteOff = RM * sizeof(float);
            for (uint32_t i = 0; i < M; ++i) {
                pIn[2 * i]     = i * sizeof(float);
                pIn[2 * i + 1] = imByteOff + i * sizeof(float);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        uint32_t rowsPerCore = (fbTotalRows + totalAiv - 1U) / totalAiv;
        uint32_t rowStart = aivId * rowsPerCore;
        uint32_t rowEnd = rowStart + rowsPerCore;
        if (rowEnd > fbTotalRows) rowEnd = fbTotalRows;

        for (uint32_t r0 = rowStart; r0 < rowEnd; r0 += R) {
            uint32_t curR = rowEnd - r0;
            if (curR > R) curR = R;
            uint32_t curRM = curR * M;
            uint64_t wsOff = static_cast<uint64_t>(r0) * M;
            DataCopy(aRe, wsReGm[wsOff], curRM);
            DataCopy(aIm, wsImGm[wsOff], curRM);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t r = 0; r < curR; ++r) {
                uint32_t roff = r * M;
                LocalTensor<float> raRe = aRe[roff], raIm = aIm[roff], rbRe = bRe[roff], rbIm = bIm[roff];
                bool inB = StockhamAxis0Radix4(raRe, raIm, rbRe, rbIm, stgTwRe, stgTwIm, t0, t1, pR1Re, pR1Im, M1, M2, sign, M);
                LocalTensor<float>& sRe = inB ? rbRe : raRe;
                LocalTensor<float>& sIm = inB ? rbIm : raIm;
                LocalTensor<float>& dRe = inB ? raRe : rbRe;
                LocalTensor<float>& dIm = inB ? raIm : rbIm;
                Mul(dRe, sRe, tw2Re, M);
                Mul(t0,  sIm, tw2Im, M);
                PipeBarrier<PIPE_V>();
                Sub(dRe, dRe, t0, M);
                Mul(dIm, sRe, tw2Im, M);
                Mul(t1,  sIm, tw2Re, M);
                PipeBarrier<PIPE_V>();
                Add(dIm, dIm, t1, M);
                PipeBarrier<PIPE_V>();
                Gather(sRe, dRe, transIdx, 0, M);
                Gather(sIm, dIm, transIdx, 0, M);
                PipeBarrier<PIPE_V>();
                bool inB2 = StockhamAxis0Radix4(sRe, sIm, dRe, dIm, stgTwRe, stgTwIm, t0, t1, pR2Re, pR2Im, M2, M1, sign, M);
                LocalTensor<float>& fRe = inB2 ? dRe : sRe;
                Gather(outAoS[2 * roff], fRe, interIdx, 0, 2U * M);
                PipeBarrier<PIPE_V>();
            }
            if (t.inverse) {
                Muls(outAoS, outAoS, t.invNM, 2U * curRM);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(yGm[wsOff * 2ULL], outAoS, 2U * curRM);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

} // namespace



namespace c8_2stage {
using namespace AscendC;

constexpr double kTwoPi  = 6.283185307179586476925286766559;
constexpr double kPi     = 3.1415926535897932384626433832795;
constexpr double kHalfPi = 1.5707963267948966192313216916398;

constexpr double c_cos_red(double x) {
    double x2 = x * x, term = 1.0, sum = 1.0;
    for (int k = 1; k <= 10; ++k) {
        term = -term * x2 / static_cast<double>((2 * k - 1) * (2 * k));
        sum += term;
    }
    return sum;
}

constexpr double c_cos(double ang) {
    long long q = static_cast<long long>(ang / kTwoPi);
    double x = ang - static_cast<double>(q) * kTwoPi;
    if (x < 0.0) x += kTwoPi;
    if (x <= kHalfPi) return c_cos_red(x);
    if (x <= kPi)     return -c_cos_red(kPi - x);
    if (x <= 3.0 * kHalfPi) return -c_cos_red(x - kPi);
    return c_cos_red(kTwoPi - x);
}

constexpr double c_sin(double ang) {
    return c_cos(ang - kHalfPi);
}

constexpr uint16_t d_to_f16_bits(double v) {
    if (v == 0.0) return 0u;
    uint16_t sign = (v < 0.0) ? 0x8000u : 0u;
    double a = (v < 0.0) ? -v : v;
    int exp = 0;
    while (a >= 2.0) { a *= 0.5; ++exp; }
    while (a < 1.0 && exp > -25) { a *= 2.0; --exp; }
    int e16 = exp + 15;
    if (e16 <= 0) {
        double scaled = a * 1024.0;
        for (int s = 0; s < 1 - e16; ++s) scaled *= 0.5;
        uint32_t m = static_cast<uint32_t>(scaled + 0.5);
        return static_cast<uint16_t>(sign | (m & 0x3FFu));
    }
    if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t m = static_cast<uint32_t>((a - 1.0) * 1024.0 + 0.5);
    if (m >= 1024u) { m = 0u; ++e16; }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e16) << 10) | (m & 0x3FFu));
}

constexpr double f16_bits_to_d(uint16_t h) {
    int sign = (h >> 15) & 1;
    int exp  = (h >> 10) & 31;
    int mant = h & 0x3FF;
    double val = 0.0;
    if (exp == 0) {
        val = static_cast<double>(mant) / (1024.0 * 16384.0);
    } else {
        val = 1.0 + static_cast<double>(mant) / 1024.0;
        int e = exp - 15;
        while (e > 0) { val *= 2.0; --e; }
        while (e < 0) { val *= 0.5; ++e; }
    }
    return sign ? -val : val;
}

// =========================================================================
// Compile-Time Tables (~136 KB total .rodata, ZERO .data.rel.ro!)
// =========================================================================
struct alignas(512) RowTwTable {
    float s1Re[448];
    float s1Im[448];
    float pad[128];
    float s2Re[448];
    float s2Im[448];
};

constexpr RowTwTable MakeRowTw() {
    RowTwTable t{};
    for (int k1 = 1; k1 < 8; ++k1) {
        for (int n3 = 0; n3 < 8; ++n3) {
            for (int n2 = 0; n2 < 8; ++n2) {
                int j = 8 * n2 + n3;
                double ang = kTwoPi * static_cast<double>(k1 * j) / 512.0;
                int idx = (k1 - 1) * 64 + n3 * 8 + n2;
                t.s1Re[idx] = static_cast<float>(c_cos(ang));
                t.s1Im[idx] = static_cast<float>(c_sin(ang));
            }
        }
    }
    for (int k2 = 1; k2 < 8; ++k2) {
        for (int n3 = 0; n3 < 8; ++n3) {
            double ang = kTwoPi * static_cast<double>(k2 * n3) / 64.0;
            float c = static_cast<float>(c_cos(ang));
            float s = static_cast<float>(c_sin(ang));
            for (int k1 = 0; k1 < 8; ++k1) {
                int idx = (k2 - 1) * 64 + n3 * 8 + k1;
                t.s2Re[idx] = c;
                t.s2Im[idx] = s;
            }
        }
    }
    return t;
}

struct alignas(512) J16Table {
    uint16_t data[256];
};

constexpr J16Table MakeJ16Fwd() {
    J16Table t{};
    for (uint32_t q = 0; q < 8U; ++q) {
        t.data[(2U * q) * 16U + (2U * q + 1U)] = 0x3C00u;
        t.data[(2U * q + 1U) * 16U + (2U * q)] = 0xBC00u;
    }
    return t;
}

struct alignas(512) W64TwSplitTable {
    uint16_t band[4][4 * 4096];
};

constexpr W64TwSplitTable MakeW64TwSplit() {
    W64TwSplitTable t{};
    uint16_t lutCHi[256]{}, lutCLo[256]{}, lutSHi[256]{}, lutSLo[256]{};
    for (uint32_t a = 0; a < 256U; ++a) {
        double ang = kTwoPi * static_cast<double>(a) / 256.0;
        double cv  = c_cos(ang);
        double sv  = c_sin(ang);
        uint16_t ch = d_to_f16_bits(cv);
        uint16_t sh = d_to_f16_bits(sv);
        lutCHi[a] = ch;
        lutCLo[a] = d_to_f16_bits(cv - f16_bits_to_d(ch));
        lutSHi[a] = sh;
        lutSLo[a] = d_to_f16_bits(sv - f16_bits_to_d(sh));
    }
    for (uint32_t r = 0; r < 4U; ++r) {
        uint32_t base = 0U;
        for (uint32_t mat = 0; mat < 4U; ++mat) {
            const uint16_t* lut = (mat == 0U) ? lutCHi : ((mat == 1U) ? lutCLo : ((mat == 2U) ? lutSHi : lutSLo));
            for (uint32_t m1 = 0; m1 < 4U; ++m1) {
                for (uint32_t k1 = 0; k1 < 3U; ++k1) {
                    for (uint32_t m0 = 0; m0 < 16U; ++m0) {
                        uint32_t k = 4U * (m1 * 16U + m0) + r;
                        for (uint32_t k0 = 0; k0 < 16U; ++k0) {
                            uint32_t n2 = k1 * 16U + k0;
                            t.band[r][base++] = lut[(k * n2) & 255U];
                        }
                    }
                }
            }
        }
        for (uint32_t mat = 0; mat < 4U; ++mat) {
            const uint16_t* lut = (mat == 0U) ? lutCHi : ((mat == 1U) ? lutCLo : ((mat == 2U) ? lutSHi : lutSLo));
            for (uint32_t m1 = 0; m1 < 4U; ++m1) {
                for (uint32_t m0 = 0; m0 < 16U; ++m0) {
                    uint32_t k = 4U * (m1 * 16U + m0) + r;
                    for (uint32_t k0 = 0; k0 < 16U; ++k0) {
                        uint32_t n2 = 48U + k0;
                        t.band[r][base++] = lut[(k * n2) & 255U];
                    }
                }
            }
        }
    }
    return t;
}

alignas(512) __gm__ static constexpr RowTwTable      kRowTw  = MakeRowTw();
alignas(512) __gm__ static constexpr J16Table        kJ16Fwd = MakeJ16Fwd();
alignas(131072) __gm__ static constexpr W64TwSplitTable kW64Tw  = MakeW64TwSplit();

template <bool BYPASS_L2 = false>
__aicore__ inline __gm__ float* ReadOnlyX(GM_ADDR x) {
    if constexpr (BYPASS_L2) {
        return reinterpret_cast<__gm__ float*>(reinterpret_cast<uintptr_t>(x) + 0x100000000000ULL);
    } else {
        return reinterpret_cast<__gm__ float*>(x);
    }
}

// =========================================================================
// Stage 1 (AIV): Compact 2-Copy BG-Packed Radix-8 Butterfly (keeps .text < 0x20000)
// =========================================================================
template <bool IS_PASS2>
__aicore__ inline void Radix8FwdConst(
    __ubuf__ float* outRe, __ubuf__ float* outIm,
    __ubuf__ float* inRe,  __ubuf__ float* inIm,
    __ubuf__ float* scr,
    __ubuf__ float* x0Re, __ubuf__ float* x0Im,
    uint8_t R, uint32_t inLaneStep, uint8_t inRepStride,
    uint8_t x0BlkStride, uint8_t x0RepStride)
{
    uint32_t S = 64U * static_cast<uint32_t>(R);
    constexpr uint8_t outBlkStride = 1U;
    constexpr uint8_t outRepStride = IS_PASS2 ? 68U : 8U;
    float             kS2          = 0.7071067811865475244f;

    __ubuf__ float* b0 = scr;
    __ubuf__ float* b1 = b0 +  8U * S + 64U;
    __ubuf__ float* b2 = b1 +  8U * S + 64U;
    __ubuf__ float* b3 = b2 + 10U * S + 64U;

    __ubuf__ float* t0r = b0 + 0U * S;
    __ubuf__ float* t1r = b0 + 1U * S;
    __ubuf__ float* t0i = b0 + 2U * S;
    __ubuf__ float* t1i = b0 + 3U * S;
    __ubuf__ float* u0r = b0 + 4U * S;
    __ubuf__ float* u1r = b0 + 5U * S;
    __ubuf__ float* u0i = b0 + 6U * S;
    __ubuf__ float* u1i = b0 + 7U * S;

    __ubuf__ float* t2r = b1 + 0U * S;
    __ubuf__ float* t3i = b1 + 1U * S;
    __ubuf__ float* t2i = b1 + 2U * S;
    __ubuf__ float* t3r = b1 + 3U * S;
    __ubuf__ float* u2r = b1 + 4U * S;
    __ubuf__ float* u3i = b1 + 5U * S;
    __ubuf__ float* u2i = b1 + 6U * S;
    __ubuf__ float* u3r = b1 + 7U * S;

    __ubuf__ float* e0r    = b2 + 0U * S;
    __ubuf__ float* e2r    = b2 + 1U * S;
    __ubuf__ float* e1r    = b2 + 2U * S;
    __ubuf__ float* e3r    = b2 + 3U * S;
    __ubuf__ float* e0i    = b2 + 4U * S;
    __ubuf__ float* e2i    = b2 + 5U * S;
    __ubuf__ float* e1i    = b2 + 6U * S;
    __ubuf__ float* e3i    = b2 + 7U * S;
    __ubuf__ float* o1i_s2 = b2 + 8U * S;
    __ubuf__ float* o3i_s2 = b2 + 9U * S;

    __ubuf__ float* o0r = b3 + 0U * S;
    __ubuf__ float* o2r = b3 + 1U * S;
    __ubuf__ float* o0i = b3 + 2U * S;
    __ubuf__ float* o2i = b3 + 3U * S;
    __ubuf__ float* o1r = b3 + 4U * S;
    __ubuf__ float* o3r = b3 + 5U * S;
    __ubuf__ float* o1i = b3 + 6U * S;
    __ubuf__ float* o3i = b3 + 7U * S;

    uint32_t l0 = 0U * inLaneStep, l1 = 1U * inLaneStep, l2 = 2U * inLaneStep, l3 = 3U * inLaneStep;
    uint32_t l4 = 4U * inLaneStep, l5 = 5U * inLaneStep, l6 = 6U * inLaneStep, l7 = 7U * inLaneStep;

    vadd(t0r, inRe + l0, inRe + l4, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(t1r, inRe + l0, inRe + l4, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vadd(t0i, inIm + l0, inIm + l4, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(t1i, inIm + l0, inIm + l4, R, 1, 1, 1, 8, inRepStride, inRepStride);

    vadd(t2r, inRe + l2, inRe + l6, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(t3r, inRe + l2, inRe + l6, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vadd(t2i, inIm + l2, inIm + l6, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(t3i, inIm + l2, inIm + l6, R, 1, 1, 1, 8, inRepStride, inRepStride);

    vadd(u0r, inRe + l1, inRe + l5, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(u1r, inRe + l1, inRe + l5, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vadd(u0i, inIm + l1, inIm + l5, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(u1i, inIm + l1, inIm + l5, R, 1, 1, 1, 8, inRepStride, inRepStride);

    vadd(u2r, inRe + l3, inRe + l7, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(u3r, inRe + l3, inRe + l7, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vadd(u2i, inIm + l3, inIm + l7, R, 1, 1, 1, 8, inRepStride, inRepStride);
    vsub(u3i, inIm + l3, inIm + l7, R, 1, 1, 1, 8, inRepStride, inRepStride);

    pipe_barrier(PIPE_V);
    vadd(e0r, t0r, t2r, R, 1, 1, 1, 8, 8, 8);
    vsub(e2r, t0r, t2r, R, 1, 1, 1, 8, 8, 8);
    vadd(e0i, t0i, t2i, R, 1, 1, 1, 8, 8, 8);
    vsub(e2i, t0i, t2i, R, 1, 1, 1, 8, 8, 8);
    vadd(e1r, t1r, t3i, R, 1, 1, 1, 8, 8, 8);
    vsub(e3r, t1r, t3i, R, 1, 1, 1, 8, 8, 8);
    vsub(e1i, t1i, t3r, R, 1, 1, 1, 8, 8, 8);
    vadd(e3i, t1i, t3r, R, 1, 1, 1, 8, 8, 8);

    vadd(o0r,    u0r, u2r, R, 1, 1, 1, 8, 8, 8);
    vsub(o2r,    u0r, u2r, R, 1, 1, 1, 8, 8, 8);
    vadd(o0i,    u0i, u2i, R, 1, 1, 1, 8, 8, 8);
    vsub(o2i,    u0i, u2i, R, 1, 1, 1, 8, 8, 8);
    vadd(o1r,    u1r, u3i, R, 1, 1, 1, 8, 8, 8);
    vsub(o3r,    u1r, u3i, R, 1, 1, 1, 8, 8, 8);
    vsub(o1i_s2, u1i, u3r, R, 1, 1, 1, 8, 8, 8);
    vadd(o3i_s2, u1i, u3r, R, 1, 1, 1, 8, 8, 8);

    __ubuf__ float* p1r = b0 + 0U * S;
    __ubuf__ float* p3r = b0 + 1U * S;
    __ubuf__ float* p1i = b1 + 0U * S;
    __ubuf__ float* p3i = b1 + 1U * S;

    uint32_t d1 = IS_PASS2 ?  64U : (0U * S);
    uint32_t d2 = IS_PASS2 ? 128U : (1U * S);
    uint32_t d3 = IS_PASS2 ? 192U : (2U * S);
    uint32_t d4 = IS_PASS2 ? 256U : (3U * S);
    uint32_t d5 = IS_PASS2 ? 320U : (4U * S);
    uint32_t d6 = IS_PASS2 ? 384U : (5U * S);
    uint32_t d7 = IS_PASS2 ? 448U : (6U * S);

    pipe_barrier(PIPE_V);
    vadd(p1r, o1r,    o1i_s2, R, 1, 1, 1, 8, 8, 8);
    vsub(p1i, o1i_s2, o1r,    R, 1, 1, 1, 8, 8, 8);
    vsub(p3r, o3i_s2, o3r,    R, 1, 1, 1, 8, 8, 8);
    vadd(p3i, o3r,    o3i_s2, R, 1, 1, 1, 8, 8, 8);

    pipe_barrier(PIPE_V);
    vmuls(o1r, p1r, kS2, R, 1, 1, 8, 8);
    vmuls(o1i, p1i, kS2, R, 1, 1, 8, 8);
    vmuls(o3r, p3r, kS2, R, 1, 1, 8, 8);
    vmuls(o3i, p3i, kS2, R, 1, 1, 8, 8);
    vadd(x0Re,       e0r, o0r, R, x0BlkStride,  1, 1, x0RepStride,  8, 8);
    vadd(x0Im,       e0i, o0i, R, x0BlkStride,  1, 1, x0RepStride,  8, 8);
    vsub(outRe + d4, e0r, o0r, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vsub(outIm + d4, e0i, o0i, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vadd(outRe + d2, e2r, o2i, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vsub(outRe + d6, e2r, o2i, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vsub(outIm + d2, e2i, o2r, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vadd(outIm + d6, e2i, o2r, R, outBlkStride, 1, 1, outRepStride, 8, 8);

    pipe_barrier(PIPE_V);
    vadd(outRe + d1, e1r, o1r, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vsub(outRe + d5, e1r, o1r, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vadd(outIm + d1, e1i, o1i, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vsub(outIm + d5, e1i, o1i, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vadd(outRe + d3, e3r, o3r, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vsub(outRe + d7, e3r, o3r, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vsub(outIm + d3, e3i, o3i, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    vadd(outIm + d7, e3i, o3i, R, outBlkStride, 1, 1, outRepStride, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void RunAivWave(
    __ubuf__ float* bufARe, __ubuf__ float* bufAIm,
    __ubuf__ float* bufBRe, __ubuf__ float* bufBIm,
    __ubuf__ float* tRe,    __ubuf__ float* tIm,
    __ubuf__ half*  oB,     __ubuf__ float* scr,
    __ubuf__ float* twS1Re, __ubuf__ float* twS1Im, __ubuf__ float* twS1NegIm,
    __ubuf__ float* twS2Re, __ubuf__ float* twS2Im, __ubuf__ float* twS2NegIm,
    __ubuf__ float* raw2,   __gm__ float* xGm,
    uint32_t aid, uint8_t R)
{
    uint32_t S       = 64U * static_cast<uint32_t>(R);
    uint32_t kLane   = S + 16U;
    uint32_t gCnt    = (R == 8U) ? 2U : 1U;
    uint8_t  convRep = (R == 8U) ? 64U : 32U;
    uint32_t hiHalfs = (R == 8U) ? 4096U : 2048U;
    uint8_t  vnchRep = (R == 8U) ? 64U : 32U;
    uint8_t  trRep   = static_cast<uint8_t>(4U * R);

    // Pass 0: Radix-8 across n1 + 0%-conflict vmul/vmla twiddle
    Radix8FwdConst<false>(tRe, tIm, bufARe, bufAIm, scr, bufBRe, bufBIm, R, 64U, 64U, 1U, 8U);
    if (R == 8U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vmuls(twS1NegIm, twS1Im, -1.0f, 7, 1, 1, 8, 8);
        vmuls(twS2NegIm, twS2Im, -1.0f, 7, 1, 1, 8, 8);
    }
    for (uint32_t j = 0U; j < 7U; ++j) {
        uint32_t sOff = j * S;
        uint32_t tOff = j * 64U;
        uint32_t dOff = (j + 1U) * kLane;
        vmul(bufBRe + dOff, tRe + sOff, twS1Re + tOff, R, 1, 1, 1, 8, 8, 0);
        vmul(bufBIm + dOff, tIm + sOff, twS1Re + tOff, R, 1, 1, 1, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t j = 0U; j < 7U; ++j) {
        uint32_t sOff = j * S;
        uint32_t tOff = j * 64U;
        uint32_t dOff = (j + 1U) * kLane;
        vmla(bufBRe + dOff, tIm + sOff, twS1Im    + tOff, R, 1, 1, 1, 8, 8, 0);
        vmla(bufBIm + dOff, tRe + sOff, twS1NegIm + tOff, R, 1, 1, 1, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);

    // Single-shot 0%-conflict (k1, n2c) transpose: hide Im VA setup behind Re vnchwconv!
    {
        uint64_t saRe[16], daRe[16];
        #pragma unroll
        for (uint32_t k1 = 0U; k1 < 8U; ++k1) {
            saRe[k1]      = reinterpret_cast<uint64_t>(bufBRe + k1 * kLane);
            saRe[k1 + 8U] = reinterpret_cast<uint64_t>(bufBRe + k1 * kLane + 8U);
        }
        #pragma unroll
        for (uint32_t n2c = 0U; n2c < 8U; ++n2c) {
            daRe[2U * n2c]      = reinterpret_cast<uint64_t>(bufARe + n2c * kLane);
            daRe[2U * n2c + 1U] = reinterpret_cast<uint64_t>(bufARe + n2c * kLane + 8U);
        }
        set_va_reg_sb(VA0, daRe); set_va_reg_sb(VA1, daRe + 8);
        set_va_reg_sb(VA2, saRe); set_va_reg_sb(VA3, saRe + 8);
        scatter_vnchwconv_b32(VA0, VA2, trRep, 2, 2);

        uint64_t saIm[16], daIm[16];
        #pragma unroll
        for (uint32_t k1 = 0U; k1 < 8U; ++k1) {
            saIm[k1]      = reinterpret_cast<uint64_t>(bufBIm + k1 * kLane);
            saIm[k1 + 8U] = reinterpret_cast<uint64_t>(bufBIm + k1 * kLane + 8U);
        }
        #pragma unroll
        for (uint32_t n2c = 0U; n2c < 8U; ++n2c) {
            daIm[2U * n2c]      = reinterpret_cast<uint64_t>(bufAIm + n2c * kLane);
            daIm[2U * n2c + 1U] = reinterpret_cast<uint64_t>(bufAIm + n2c * kLane + 8U);
        }
        set_va_reg_sb(VA4, daIm); set_va_reg_sb(VA5, daIm + 8);
        set_va_reg_sb(VA6, saIm); set_va_reg_sb(VA7, saIm + 8);
        scatter_vnchwconv_b32(VA4, VA6, trRep, 2, 2);
        pipe_barrier(PIPE_V);
    }

    // Pass 1: 0%-conflict Radix-8 across n2c + vmul/vmla twiddle + FREE (k2, n3) transpose
    Radix8FwdConst<false>(tRe, tIm, bufARe, bufAIm, scr, bufBRe, bufBIm, R, kLane, 8U, 10U, 80U);
    for (uint32_t j = 0U; j < 7U; ++j) {
        uint32_t sOff = j * S;
        uint32_t tOff = j * 64U;
        uint32_t dOff = (j + 1U) * 8U;
        vmul(bufBRe + dOff, tRe + sOff, twS2Re + tOff, R, 10, 1, 1, 80, 8, 0);
        vmul(bufBIm + dOff, tIm + sOff, twS2Re + tOff, R, 10, 1, 1, 80, 8, 0);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t j = 0U; j < 7U; ++j) {
        uint32_t sOff = j * S;
        uint32_t tOff = j * 64U;
        uint32_t dOff = (j + 1U) * 8U;
        vmla(bufBRe + dOff, tIm + sOff, twS2Im    + tOff, R, 10, 1, 1, 80, 8, 0);
        vmla(bufBIm + dOff, tRe + sOff, twS2NegIm + tOff, R, 10, 1, 1, 80, 8, 0);
    }
    pipe_barrier(PIPE_V);

    // Pass 2: 0%-conflict Radix-8 across n3 -> bufA[r * 544 + k]
    Radix8FwdConst<true>(bufARe, bufAIm, bufBRe, bufBIm, scr, bufARe, bufAIm, R, 80U, 80U, 1U, 68U);

    // Prefetch Wave 1 raw2 right after Wave 0 Pass 2!
    if (R == 8U && aid < 16U) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(raw2, xGm + static_cast<uint64_t>(48U + aid) * 1024ULL, 0, 4, 128, 8064, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }

    // 5. 0%-Conflict DIF-R4
    {
        uint32_t kBandPad = gCnt * 544U;
        uint32_t kSlotF   = gCnt * 512U;
        __ubuf__ float* t0r = scr + 0U * kSlotF;
        __ubuf__ float* t1r = scr + 1U * kSlotF;
        __ubuf__ float* t0i = scr + 2U * kSlotF;
        __ubuf__ float* t1i = scr + 3U * kSlotF;
        __ubuf__ float* t2r = scr + 64U + 4U * kSlotF;
        __ubuf__ float* t3r = scr + 64U + 5U * kSlotF;
        __ubuf__ float* t2i = scr + 64U + 6U * kSlotF;
        __ubuf__ float* t3i = scr + 64U + 7U * kSlotF;

        for (uint32_t g = 0U; g < gCnt; ++g) {
            uint32_t sOff = g * 544U;
            uint32_t dOff = g * 512U;
            vadd(t0r + dOff, bufARe + 0U * kBandPad + sOff, bufARe + 2U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);
            vsub(t1r + dOff, bufARe + 0U * kBandPad + sOff, bufARe + 2U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);
            vadd(t0i + dOff, bufAIm + 0U * kBandPad + sOff, bufAIm + 2U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);
            vsub(t1i + dOff, bufAIm + 0U * kBandPad + sOff, bufAIm + 2U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);

            vadd(t2r + dOff, bufARe + 1U * kBandPad + sOff, bufARe + 3U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);
            vsub(t3r + dOff, bufARe + 1U * kBandPad + sOff, bufARe + 3U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);
            vadd(t2i + dOff, bufAIm + 1U * kBandPad + sOff, bufAIm + 3U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);
            vsub(t3i + dOff, bufAIm + 1U * kBandPad + sOff, bufAIm + 3U * kBandPad + sOff, 8, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);

        uint8_t  r4Rep  = static_cast<uint8_t>(8U * gCnt);
        uint32_t r4Span = 512U * gCnt;
        vadd(bufARe + 0U * r4Span, t0r, t2r, r4Rep, 1, 1, 1, 8, 8, 8);
        vadd(bufAIm + 0U * r4Span, t0i, t2i, r4Rep, 1, 1, 1, 8, 8, 8);
        vsub(bufARe + 2U * r4Span, t0r, t2r, r4Rep, 1, 1, 1, 8, 8, 8);
        vsub(bufAIm + 2U * r4Span, t0i, t2i, r4Rep, 1, 1, 1, 8, 8, 8);
        vadd(bufARe + 1U * r4Span, t1r, t3i, r4Rep, 1, 1, 1, 8, 8, 8);
        vsub(bufAIm + 1U * r4Span, t1i, t3r, r4Rep, 1, 1, 1, 8, 8, 8);
        vsub(bufARe + 3U * r4Span, t1r, t3i, r4Rep, 1, 1, 1, 8, 8, 8);
        vadd(bufAIm + 3U * r4Span, t1i, t3r, r4Rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    // 6. 0%-Conflict FP16 Hi+Lo split
    __ubuf__ half*  zRe   = reinterpret_cast<__ubuf__ half*>(bufBRe);
    __ubuf__ half*  zIm   = reinterpret_cast<__ubuf__ half*>(bufBIm);
    __ubuf__ float* errRe = scr + 128U;                    // BG2
    __ubuf__ float* errIm = scr + 256U + hiHalfs;          // BG0

    vconv_f322f16r(zRe, bufARe, convRep, 1, 1, 4, 8);
    vconv_f322f16r(zIm, bufAIm, convRep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    vconv_f162f32(tRe, zRe, convRep, 1, 1, 8, 4);
    vconv_f162f32(tIm, zIm, convRep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    vsub(errRe, bufARe, tRe, convRep, 1, 1, 1, 8, 8, 8);
    vsub(errIm, bufAIm, tIm, convRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vconv_f322f16r(zRe + hiHalfs, errRe, convRep, 1, 1, 4, 8);
    vconv_f322f16r(zIm + hiHalfs, errIm, convRep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    // 7. 2-step contiguous FP16 AoS interleave: hide step-2 VA setup behind b16!
    {
        __ubuf__ half*  tmpH = reinterpret_cast<__ubuf__ half*>(scr);
        __ubuf__ float* tmpF = scr;
        __ubuf__ float* oBF  = reinterpret_cast<__ubuf__ float*>(oB);
        uint64_t sa1[16], da1[16];
        #pragma unroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            sa1[2U * i]      = reinterpret_cast<uint64_t>(zRe + i * 16U);
            sa1[2U * i + 1U] = reinterpret_cast<uint64_t>(zIm + i * 16U);
        }
        #pragma unroll
        for (uint32_t c = 0U; c < 16U; ++c) {
            da1[c] = reinterpret_cast<uint64_t>(tmpH + c * 16U);
        }
        set_va_reg_sb(VA0, da1); set_va_reg_sb(VA1, da1 + 8);
        set_va_reg_sb(VA2, sa1); set_va_reg_sb(VA3, sa1 + 8);
        scatter_vnchwconv_b16(VA0, VA2, vnchRep, 16, 8);

        uint64_t sa2[16], da2[16];
        #pragma unroll
        for (uint32_t c = 0U; c < 16U; ++c) {
            sa2[c] = reinterpret_cast<uint64_t>(tmpF + c * 8U);
        }
        #pragma unroll
        for (uint32_t i = 0U; i < 8U; ++i) {
            da2[2U * i]      = reinterpret_cast<uint64_t>(oBF + (2U * i) * 8U);
            da2[2U * i + 1U] = reinterpret_cast<uint64_t>(oBF + (2U * i + 1U) * 8U);
        }
        set_va_reg_sb(VA4, da2); set_va_reg_sb(VA5, da2 + 8);
        set_va_reg_sb(VA6, sa2); set_va_reg_sb(VA7, sa2 + 8);
        pipe_barrier(PIPE_V);
        scatter_vnchwconv_b32(VA4, VA6, vnchRep, 16, 16);
        pipe_barrier(PIPE_V);
    }
}

// =========================================================================
// Stage 2 (AIC): L1 NZ -> L0B Zn helper (K=48, nFr N-fractals)
// =========================================================================
__aicore__ inline void LoadL1ToL0B_48xTile(__cb__ half* dst, __cbuf__ half* src, uint8_t nFr) {
    uint32_t kbStride = static_cast<uint32_t>(nFr) * 256U;
    #pragma unroll
    for (uint32_t kb = 0U; kb < 3U; ++kb) {
        load_cbuf_to_cb(dst + kb * kbStride, src + kb * 256U, 0, nFr, 3, 0, 0, 1, inc);
    }
}

// =========================================================================
// Main 2-Stage K-Split Overlapped Hybrid Entry (blockDim = 12, ws = 0)
// =========================================================================
__aicore__ inline void RunC8_2Stage(GM_ADDR x, GM_ADDR y) {
    constexpr uint32_t kGrid = 12U;

    if ASCEND_IS_AIV {
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        if (cid >= kGrid) return;
        uint32_t sub = static_cast<uint32_t>(get_subblockid());
        uint32_t aid = cid * 2U + sub; // 0..23

        __gm__ float* xGm  = ReadOnlyX<true>(x);
        __gm__ half*  yGmH = reinterpret_cast<__gm__ half*>(y);

        // Strictly BG-aligned UB layout (disjoint BG1/BG3 for zRe/zIm, ends 194,304 <= 195,520!)
        __ubuf__ float* raw    = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));       // 32 KB (BG0)
        __ubuf__ half*  outBuf = reinterpret_cast<__ubuf__ half*>(uintptr_t(0));        // 32 KB (BG0)
        __ubuf__ float* tmpRe  = reinterpret_cast<__ubuf__ float*>(uintptr_t(0));       // 16 KB (BG0)
        __ubuf__ float* tmpIm  = reinterpret_cast<__ubuf__ float*>(uintptr_t(16640));   // 16 KB (BG1)
        __ubuf__ float* twBuf  = reinterpret_cast<__ubuf__ float*>(uintptr_t(33792));   // 11 KB (BG0: 7.5KB DMA + 3.5KB neg)
        __ubuf__ float* bufARe = reinterpret_cast<__ubuf__ float*>(uintptr_t(45824));   // 17.4 KB (BG3)
        __ubuf__ float* bufAIm = reinterpret_cast<__ubuf__ float*>(uintptr_t(64000));   // 17.4 KB (BG2)
        __ubuf__ float* bufBRe = reinterpret_cast<__ubuf__ float*>(uintptr_t(82176));   // 20.5 KB (BG1)
        __ubuf__ float* bufBIm = reinterpret_cast<__ubuf__ float*>(uintptr_t(103168));  // 20.5 KB (BG3)
        __ubuf__ float* scr    = reinterpret_cast<__ubuf__ float*>(uintptr_t(123904));  // 70.4 KB (BG0)

        // Wave 1 (R=4) disjoint region [163840..180480)
        __ubuf__ float* raw2   = reinterpret_cast<__ubuf__ float*>(uintptr_t(163840));  // 16 KB (BG0)
        __ubuf__ half*  out2   = reinterpret_cast<__ubuf__ half*>(uintptr_t(163840));   // 16 KB (BG0)
        __ubuf__ float* tmp2Re = reinterpret_cast<__ubuf__ float*>(uintptr_t(163840));  //  8 KB (BG0)
        __ubuf__ float* tmp2Im = reinterpret_cast<__ubuf__ float*>(uintptr_t(172288));  //  8 KB (BG1)

        uint32_t g0Start = aid * 2U;

        copy_gm_to_ubuf(twBuf, const_cast<__gm__ float*>(kRowTw.s1Re), 0, 1, 240, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        copy_gm_to_ubuf(raw +    0U, xGm + static_cast<uint64_t>(g0Start +   0U) * 1024ULL, 0, 2, 256, 7936, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        copy_gm_to_ubuf(raw + 4096U, xGm + static_cast<uint64_t>(g0Start + 128U) * 1024ULL, 0, 2, 256, 7936, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

        __ubuf__ float* twS1Re    = twBuf +    0U;
        __ubuf__ float* twS1Im    = twBuf +  448U;
        __ubuf__ float* twS2Re    = twBuf + 1024U;
        __ubuf__ float* twS2Im    = twBuf + 1472U;
        __ubuf__ float* twS1NegIm = twBuf + 1920U;
        __ubuf__ float* twS2NegIm = twBuf + 2368U;

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);

        uint32_t numWaves = (aid < 16U) ? 2U : 1U;
        #pragma clang loop unroll(disable)
        for (uint32_t wave = 0U; wave < numWaves; ++wave) {
            if (wave == 0U) {
                uint64_t daIn0[16], saIn0[16];
                #pragma unroll
                for (uint32_t p = 0U; p < 4U; ++p) {
                    daIn0[4U * p + 0U] = reinterpret_cast<uint64_t>(bufARe + p * 8U);
                    daIn0[4U * p + 1U] = reinterpret_cast<uint64_t>(bufARe + (4U + p) * 8U);
                    daIn0[4U * p + 2U] = reinterpret_cast<uint64_t>(bufAIm + p * 8U);
                    daIn0[4U * p + 3U] = reinterpret_cast<uint64_t>(bufAIm + (4U + p) * 8U);
                }
                #pragma unroll
                for (uint32_t i = 0U; i < 8U; ++i) {
                    saIn0[i]      = reinterpret_cast<uint64_t>(raw + (2U * i) * 8U);
                    saIn0[i + 8U] = reinterpret_cast<uint64_t>(raw + (2U * i + 1U) * 8U);
                }
                set_va_reg_sb(VA0, daIn0); set_va_reg_sb(VA1, daIn0 + 8);
                set_va_reg_sb(VA2, saIn0); set_va_reg_sb(VA3, saIn0 + 8);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                scatter_vnchwconv_b32(VA0, VA2, 32, 8, 16);

                uint64_t daIn1[16], saIn1[16];
                #pragma unroll
                for (uint32_t p = 0U; p < 4U; ++p) {
                    daIn1[4U * p + 0U] = reinterpret_cast<uint64_t>(bufARe + 2048U + p * 8U);
                    daIn1[4U * p + 1U] = reinterpret_cast<uint64_t>(bufARe + 2048U + (4U + p) * 8U);
                    daIn1[4U * p + 2U] = reinterpret_cast<uint64_t>(bufAIm + 2048U + p * 8U);
                    daIn1[4U * p + 3U] = reinterpret_cast<uint64_t>(bufAIm + 2048U + (4U + p) * 8U);
                }
                #pragma unroll
                for (uint32_t i = 0U; i < 8U; ++i) {
                    saIn1[i]      = reinterpret_cast<uint64_t>(raw + 4096U + (2U * i) * 8U);
                    saIn1[i + 8U] = reinterpret_cast<uint64_t>(raw + 4096U + (2U * i + 1U) * 8U);
                }
                set_va_reg_sb(VA4, daIn1); set_va_reg_sb(VA5, daIn1 + 8);
                set_va_reg_sb(VA6, saIn1); set_va_reg_sb(VA7, saIn1 + 8);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                scatter_vnchwconv_b32(VA4, VA6, 32, 8, 16);
                pipe_barrier(PIPE_V);
            } else {
                uint64_t daIn2[16], saIn2[16];
                #pragma unroll
                for (uint32_t p = 0U; p < 4U; ++p) {
                    daIn2[4U * p + 0U] = reinterpret_cast<uint64_t>(bufARe + p * 8U);
                    daIn2[4U * p + 1U] = reinterpret_cast<uint64_t>(bufARe + (4U + p) * 8U);
                    daIn2[4U * p + 2U] = reinterpret_cast<uint64_t>(bufAIm + p * 8U);
                    daIn2[4U * p + 3U] = reinterpret_cast<uint64_t>(bufAIm + (4U + p) * 8U);
                }
                #pragma unroll
                for (uint32_t i = 0U; i < 8U; ++i) {
                    saIn2[i]      = reinterpret_cast<uint64_t>(raw2 + (2U * i) * 8U);
                    saIn2[i + 8U] = reinterpret_cast<uint64_t>(raw2 + (2U * i + 1U) * 8U);
                }
                set_va_reg_sb(VA0, daIn2); set_va_reg_sb(VA1, daIn2 + 8);
                set_va_reg_sb(VA2, saIn2); set_va_reg_sb(VA3, saIn2 + 8);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                scatter_vnchwconv_b32(VA0, VA2, 32, 8, 16);
                pipe_barrier(PIPE_V);
            }

            RunAivWave(bufARe, bufAIm, bufBRe, bufBIm,
                       (wave == 0U) ? tmpRe : tmp2Re,
                       (wave == 0U) ? tmpIm : tmp2Im,
                       (wave == 0U) ? outBuf : out2,
                       scr, twS1Re, twS1Im, twS1NegIm, twS2Re, twS2Im, twS2NegIm, raw2, xGm, aid,
                       (wave == 0U) ? 8U : 4U);

            if (wave == 0U) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(yGmH + static_cast<uint64_t>(g0Start) * 1024ULL, outBuf, 0, 8, 128, 0, 3968);
                CrossCoreSetFlag<2, PIPE_MTE3>(4U);
            } else {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                copy_ubuf_to_gm(yGmH + static_cast<uint64_t>(48U + aid) * 1024ULL, out2, 0, 8, 64, 0, 4032);
            }
        }

        CrossCoreSetFlag<2, PIPE_MTE3>(5U);
        return;
    } else if ASCEND_IS_AIC {
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        if (cid >= kGrid) return;

        uint32_t r        = cid / 3U;
        uint32_t sub      = cid - r * 3U;
        uint32_t colBase  = (sub == 0U) ? 0U : ((sub == 1U) ? 384U : 768U);
        bool     hasT2    = (sub < 2U);
        uint32_t numTiles = hasT2 ? 3U : 2U;
        uint16_t totCols  = hasT2 ? 384U : 256U;
        uint16_t remCols  = hasT2 ? 256U : 128U;
        uint8_t  totFr16  = hasT2 ? 24U : 16U;

        __gm__ half*  yGmHi = reinterpret_cast<__gm__ half*>(y) + static_cast<uint64_t>(r) * 65536ULL;
        __gm__ half*  yGmLo = reinterpret_cast<__gm__ half*>(y) + static_cast<uint64_t>(4U + r) * 65536ULL;
        __gm__ float* yGmF  = reinterpret_cast<__gm__ float*>(y) + static_cast<uint64_t>(r) * 1024ULL;
        __gm__ half*  wGm   = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kW64Tw.band[r]));
        __gm__ half*  jGm   = const_cast<__gm__ half*>(reinterpret_cast<const __gm__ half*>(kJ16Fwd.data));

        __cbuf__ half* l1Hi48[3]   = { reinterpret_cast<__cbuf__ half*>(uintptr_t(0)),      reinterpret_cast<__cbuf__ half*>(uintptr_t(12288)),  reinterpret_cast<__cbuf__ half*>(uintptr_t(24576)) };
        __cbuf__ half* l1Lo48[3]   = { reinterpret_cast<__cbuf__ half*>(uintptr_t(36864)),  reinterpret_cast<__cbuf__ half*>(uintptr_t(49152)),  reinterpret_cast<__cbuf__ half*>(uintptr_t(61440)) };
        __cbuf__ half* l1SwHi48[3] = { reinterpret_cast<__cbuf__ half*>(uintptr_t(73728)),  reinterpret_cast<__cbuf__ half*>(uintptr_t(86016)),  reinterpret_cast<__cbuf__ half*>(uintptr_t(98304)) };
        __cbuf__ half* l1SwLo48[3] = { reinterpret_cast<__cbuf__ half*>(uintptr_t(110592)), reinterpret_cast<__cbuf__ half*>(uintptr_t(122880)), reinterpret_cast<__cbuf__ half*>(uintptr_t(135168)) };

        __cbuf__ half* l1Hi16   = reinterpret_cast<__cbuf__ half*>(uintptr_t(147456));
        __cbuf__ half* l1Lo16   = reinterpret_cast<__cbuf__ half*>(uintptr_t(159744));
        __cbuf__ half* l1SwHi16 = reinterpret_cast<__cbuf__ half*>(uintptr_t(172032));
        __cbuf__ half* l1SwLo16 = reinterpret_cast<__cbuf__ half*>(uintptr_t(184320));

        __ca__ half* l0ASw0   = reinterpret_cast<__ca__ half*>(uintptr_t(0));
        __ca__ half* l0ASw1   = reinterpret_cast<__ca__ half*>(uintptr_t(16384));
        __ca__ half* l0ACHi48 = reinterpret_cast<__ca__ half*>(uintptr_t(32768));
        __ca__ half* l0ACLo48 = reinterpret_cast<__ca__ half*>(uintptr_t(38912));
        __ca__ half* l0ASHi48 = reinterpret_cast<__ca__ half*>(uintptr_t(45056));
        __ca__ half* l0ASLo48 = reinterpret_cast<__ca__ half*>(uintptr_t(51200));
        __ca__ half* l0ACHi16 = reinterpret_cast<__ca__ half*>(uintptr_t(57344));
        __ca__ half* l0ACLo16 = reinterpret_cast<__ca__ half*>(uintptr_t(59392));
        __ca__ half* l0ASHi16 = reinterpret_cast<__ca__ half*>(uintptr_t(61440));
        __ca__ half* l0ASLo16 = reinterpret_cast<__ca__ half*>(uintptr_t(63488));

        __cb__ half* l0BS0  = reinterpret_cast<__cb__ half*>(uintptr_t(0));
        __cb__ half* l0BS1  = reinterpret_cast<__cb__ half*>(uintptr_t(16384));
        __cb__ half* l0BS2  = reinterpret_cast<__cb__ half*>(uintptr_t(32768));
        __cb__ half* l0BS3  = reinterpret_cast<__cb__ half*>(uintptr_t(49152));
        __cb__ half* l0BJ16 = reinterpret_cast<__cb__ half*>(uintptr_t(64512));

        __cc__ float* l0COut[3] = {
            reinterpret_cast<__cc__ float*>(uintptr_t(0)),
            reinterpret_cast<__cc__ float*>(uintptr_t(32768)),
            reinterpret_cast<__cc__ float*>(uintptr_t(65536))
        };
        __cc__ float* l0CSw = reinterpret_cast<__cc__ float*>(uintptr_t(98304));

        set_nd_para(1ULL);
        SetHF32Mode(false);

        load_gm_to_ca(l0ACHi48, wGm, 0, 64, 1, 0, 0, inc);
        load_gm_to_cb(l0BJ16, jGm, 0, 1, 1, 0, 0, inc);
        set_flag(PIPE_MTE2, PIPE_M, EVENT_ID7);

        // ==================== AIC WAVE 0 (K=48, Software-Pipelined 3-Tile 128x3!) ====================
        CrossCoreWaitFlag(4U);
        CrossCoreSetFlag<0, PIPE_FIX>(0U);
        CrossCoreWaitFlag(0U);

        copy_gm_to_cbuf_multi_nd2nz_b16(l1Hi48[0], yGmHi + colBase,        0, 1, 48, 128,     0, 1024, 48, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        copy_gm_to_cbuf_multi_nd2nz_b16(l1Lo48[0], yGmLo + colBase,        0, 1, 48, 128,     0, 1024, 48, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        copy_gm_to_cbuf_multi_nd2nz_b16(l1Hi48[1], yGmHi + colBase + 128U, 0, 1, 48, remCols, 0, 1024, 48, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        copy_gm_to_cbuf_multi_nd2nz_b16(l1Lo48[1], yGmLo + colBase + 128U, 0, 1, 48, remCols, 0, 1024, 48, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

        wait_flag(PIPE_MTE2, PIPE_M, EVENT_ID7);

        // Prologue: Load tile 0 Hi & Lo into L0A/L0B
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        load_cbuf_to_ca(l0ASw0, l1Hi48[0], 0, 24, 1, 0, 0, 0, inc);
        LoadL1ToL0B_48xTile(l0BS0, l1Hi48[0], 8U);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        load_cbuf_to_ca(l0ASw1, l1Lo48[0], 0, 24, 1, 0, 0, 0, inc);
        LoadL1ToL0B_48xTile(l0BS1, l1Lo48[0], 8U);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

        for (uint32_t t = 0U; t < numTiles; ++t) {
            bool hasNext = (t + 1U < numTiles);
            __cc__ float* l0CSwB = (t == 0U) ? l0COut[1] : ((t == 1U) ? l0COut[2] : l0CSw);

            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (t > 0U) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); }
            mad(l0CSw, l0ASw0, l0BJ16, 384, 16, 16, 3, 0, 0, 1);
            copy_matrix_cc_to_cbuf(l1SwHi48[t], l0CSw, 0, 16, 384, 384, 384, 3, QuantMode_t::F322F16, 0, false, false);
            set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
            if (t < 2U)  { set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); }
            if (t == 2U) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID2); }

            if (t > 0U) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1); }
            mad(l0COut[t], l0ACHi48, l0BS0, 64, 48, 128, 0, 0, 0, 1);
            mad(l0COut[t], l0ACLo48, l0BS0, 64, 48, 128, 0, 0, 0, 0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            mad(l0COut[t], l0ACHi48, l0BS1, 64, 48, 128, 0, 0, 0, 0);
            if (t == 2U) { wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2); }
            mad(l0CSwB, l0ASw1, l0BJ16, 384, 16, 16, 3, 0, 0, 1);
            copy_matrix_cc_to_cbuf(l1SwLo48[t], l0CSwB, 0, 16, 384, 384, 384, 3, QuantMode_t::F322F16, 0, false, false);
            set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
            if (hasNext) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID1); }
            if (t == 2U) { set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); }
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

            wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
            if (t > 0U) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); }
            LoadL1ToL0B_48xTile(l0BS2, l1SwHi48[t], 8U);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

            if (hasNext) {
                if (t == 0U) { wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2); }
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                load_cbuf_to_ca(l0ASw0, l1Hi48[t + 1U], 0, 24, 1, 0, 0, 0, inc);
                LoadL1ToL0B_48xTile(l0BS0, l1Hi48[t + 1U], 8U);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            }

            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
            mad(l0COut[t], l0ASHi48, l0BS2, 64, 48, 128, 0, 0, 0, 0);
            mad(l0COut[t], l0ASLo48, l0BS2, 64, 48, 128, 0, 0, 0, 0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

            wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
            if (t > 0U) { wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); }
            LoadL1ToL0B_48xTile(l0BS3, l1SwLo48[t], 8U);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

            if (hasNext) {
                if (t == 0U) { wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3); }
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                load_cbuf_to_ca(l0ASw1, l1Lo48[t + 1U], 0, 24, 1, 0, 0, 0, inc);
                LoadL1ToL0B_48xTile(l0BS1, l1Lo48[t + 1U], 8U);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            }

            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
            mad(l0COut[t], l0ASHi48, l0BS3, 64, 48, 128, 0, 0, 0, 0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }

        // ==================== FUSED AIC WAVE 1 (K=16, 4-slot L0B + zero-stall SwHi->SwLo!) ====================
        CrossCoreWaitFlag(5U);
        CrossCoreSetFlag<0, PIPE_MTE2>(1U);
        CrossCoreWaitFlag(1U);

        __gm__ half* yGmHi16 = yGmHi + 48ULL * 1024ULL;
        __gm__ half* yGmLo16 = yGmLo + 48ULL * 1024ULL;

        copy_gm_to_cbuf_multi_nd2nz_b16(l1Hi16, yGmHi16 + colBase, 0, 1, 16, totCols, 0, 1024, 16, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        copy_gm_to_cbuf_multi_nd2nz_b16(l1Lo16, yGmLo16 + colBase, 0, 1, 16, totCols, 0, 1024, 16, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        CrossCoreSetFlag<0, PIPE_MTE2>(8U);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        load_cbuf_to_ca(l0ASw0, l1Hi16, 0, totFr16, 1, 0, 0, 0, inc);
        load_cbuf_to_cb(l0BS0,  l1Hi16, 0, totFr16, 1, 0, 0, 1, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        load_cbuf_to_ca(l0ASw1, l1Lo16, 0, totFr16, 1, 0, 0, 0, inc);
        load_cbuf_to_cb(l0BS1,  l1Lo16, 0, totFr16, 1, 0, 0, 1, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        mad(l0CSw, l0ASw0, l0BJ16, totCols, 16, 16, 3, 0, 0, 1);
        copy_matrix_cc_to_cbuf(l1SwHi16, l0CSw, 0, 16, totCols, totCols, totCols, 3, QuantMode_t::F322F16, 0, false, false);
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

        mad(l0COut[0], l0ACHi16, l0BS0, 64, 16, totCols, 0, 0, 0, 0);
        mad(l0COut[0], l0ACLo16, l0BS0, 64, 16, totCols, 0, 0, 0, 0);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        mad(l0COut[0], l0ACHi16, l0BS1, 64, 16, totCols, 0, 0, 0, 0);

        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        load_cbuf_to_cb(l0BS2, l1SwHi16, 0, totFr16, 1, 0, 0, 1, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        mad(l0CSw, l0ASw1, l0BJ16, totCols, 16, 16, 3, 0, 0, 1);
        copy_matrix_cc_to_cbuf(l1SwLo16, l0CSw, 0, 16, totCols, totCols, totCols, 3, QuantMode_t::F322F16, 0, false, false);
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        mad(l0COut[0], l0ASHi16, l0BS2, 64, 16, totCols, 0, 0, 0, 0);
        mad(l0COut[0], l0ASLo16, l0BS2, 64, 16, totCols, 0, 0, 0, 0);

        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        load_cbuf_to_cb(l0BS3, l1SwLo16, 0, totFr16, 1, 0, 0, 1, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        mad(l0COut[0], l0ASHi16, l0BS3, 64, 16, totCols, 3, 0, 0, 0);
        CrossCoreWaitFlag(8U);
        copy_matrix_cc_to_gm(yGmF + colBase, l0COut[0], 0, totCols, 64, 4096, 64, 3, QuantMode_t::NoQuant, 0, false, true);
    }
}

} // namespace c8_2stage

extern "C" __global__ __aicore__ void fourier_transform2_d(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FourierTransform2DTilingData);

    if (TILING_KEY_IS(99)) {
        // Occupy PG 0 (0x0000..0x0fff) so _0 lands at exact 0x1000 (PG=1 start)
        KERNEL_TASK_TYPE(99, KERNEL_TYPE_AIV_ONLY);
        #pragma unroll
        for (int i = 0; i < 62; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pipe_barrier(PIPE_ALL);
            }
        }
    } else if (TILING_KEY_IS(0)) {
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIV_ONLY);
        ft2d_opt::RunC2_2x2Fwd(x, y);
    } else if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_AIV_ONLY);
        ft2d_opt::RunC1_8x8Fwd(x, y);
    } else if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_AIC_ONLY);
        ft2d_opt::RunC3_AicOnly_K8(x, y);
    } else if (TILING_KEY_IS(3)) {
        KERNEL_TASK_TYPE(3, KERNEL_TYPE_AIC_ONLY);
        ft2d_opt::RunC4_AicOnly_Grid2(x, y);
    } else if (TILING_KEY_IS(4)) {
        KERNEL_TASK_TYPE(4, KERNEL_TYPE_AIC_ONLY);
        ft2d_opt::RunC5_AicOnly_ZeroBounce(x, y);
    } else if (TILING_KEY_IS(5)) {
        KERNEL_TASK_TYPE(5, KERNEL_TYPE_AIC_ONLY);
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, t, tiling);
        if (t.B == 8U) {
            ft2d_aic_c67::RunC7_AicOnly_16(x, y);
        } else if (t.B == 4U) {
            ft2d_aic_c67::RunC6_AicOnly_8(x, y);
        } else {
            Ft2dC9Aic::RunC9_AicOnly_1Batch16(x, y);
        }
    } else if (TILING_KEY_IS(98)) {
        // Pad between _5 and _8 so _8_mix_aic lands at exact PG=9 (0x9000, PG%8==1)
        KERNEL_TASK_TYPE(98, KERNEL_TYPE_AIV_ONLY);
        #pragma unroll
        for (int i = 0; i < 397; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pipe_barrier(PIPE_ALL);
            }
        }
        #pragma unroll
        for (int j = 0; j < 11; ++j) {
            pipe_barrier(PIPE_ALL);
        }
    } else if (TILING_KEY_IS(8)) {
        KERNEL_TASK_TYPE(8, KERNEL_TYPE_MIX_AIC_1_2);
        c8_2stage::RunC8_2Stage(x, y);
    } else if (TILING_KEY_IS(93)) {
        // Pad +888 B between _8 and _9 so _9 lands at 0xb134 (PG=11) and _11/_12/_13/_14 stay at PG 17/25/33/43
        KERNEL_TASK_TYPE(93, KERNEL_TYPE_AIV_ONLY);
        #pragma unroll
        for (int i = 0; i < 11; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pipe_barrier(PIPE_ALL);
            }
        }
        #pragma unroll
        for (int j = 0; j < 14; ++j) {
            pipe_barrier(PIPE_ALL);
        }
    } else if (TILING_KEY_IS(9)) {
        // _9_mix_aic/aiv land in PG=11 (PG%8==3, optimal for C10/C15)
        KERNEL_TASK_TYPE(9, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, t, tiling);
        Ft2dHybrid64::RunHybridFwd256_ZGB<true>(x, y, t.B, t.numAiv);
    } else if (TILING_KEY_IS(97)) {
        // Pad so _11_mix_aic lands at exact PG=17 (0x11000, PG%8==1)
        KERNEL_TASK_TYPE(97, KERNEL_TYPE_AIV_ONLY);
        #pragma unroll
        for (int i = 0; i < 298; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pipe_barrier(PIPE_ALL);
            }
        }
        #pragma unroll
        for (int j = 0; j < 13; ++j) {
            pipe_barrier(PIPE_ALL);
        }
    } else if (TILING_KEY_IS(11)) {
        KERNEL_TASK_TYPE(11, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, t, tiling);
        Ft2dHybrid64Inv::RunHybridInvF16<true>(x, y, t.numAiv);
    } else if (TILING_KEY_IS(96)) {
        // Pad so _12_mix_aic lands at exact PG=25 (0x19000, PG%8==1)
        KERNEL_TASK_TYPE(96, KERNEL_TYPE_AIV_ONLY);
        #pragma unroll
        for (int i = 0; i < 273; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pipe_barrier(PIPE_ALL);
            }
        }
        #pragma unroll
        for (int j = 0; j < 14; ++j) {
            pipe_barrier(PIPE_ALL);
        }
    } else if (TILING_KEY_IS(12)) {
        KERNEL_TASK_TYPE(12, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, t, tiling);
        Ft2dHybrid64::RunHybridFwd512_Asym(x, y, t.B, t.numAiv);
    } else if (TILING_KEY_IS(95)) {
        // Pad so _13_mix_aic lands at exact PG=33 (0x21000, PG%8==1)
        KERNEL_TASK_TYPE(95, KERNEL_TYPE_AIV_ONLY);
        #pragma unroll
        for (int i = 0; i < 404; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pipe_barrier(PIPE_ALL);
            }
        }
    } else if (TILING_KEY_IS(13)) {
        KERNEL_TASK_TYPE(13, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, t, tiling);
        Ft2dHybrid64::RunHybridFwd<16U, 1U, true>(x, y, t.B, t.numAiv);
    } else if (TILING_KEY_IS(94)) {
        // Pad so _14_mix_aic lands at exact PG=43 (0x2b000, PG%8==3, optimal for C14)
        KERNEL_TASK_TYPE(94, KERNEL_TYPE_AIV_ONLY);
        #pragma unroll
        for (int i = 0; i < 500; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                pipe_barrier(PIPE_ALL);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            pipe_barrier(PIPE_ALL);
        }
    } else if (TILING_KEY_IS(14)) {
        KERNEL_TASK_TYPE(14, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, t, tiling);
        Ft2dHybrid64Inv::RunHybridInvF16<false>(x, y, t.numAiv);
    } else if (TILING_KEY_IS(10)) {
        KERNEL_TASK_TYPE(10, KERNEL_TYPE_MIX_AIV_1_0);
        if ASCEND_IS_AIC { return; }
        GET_TILING_DATA_WITH_STRUCT(FourierTransform2DTilingData, tiling_data, tiling);
        GM_ADDR rawWs = reinterpret_cast<GM_ADDR>(GetSysWorkSpacePtr());
        RunAivFallback(x, y, rawWs, tiling_data);
    }
}
