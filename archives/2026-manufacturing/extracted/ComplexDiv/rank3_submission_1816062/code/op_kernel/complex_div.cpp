#include "kernel_operator.h"

#include "complex_div_tiling.h"
#include "tiling_key_complex_div.h"

using namespace AscendC;

// Per-dtype dead-path elimination: each compiled .o (FP16 / FP32 / COMPLEX64) ONLY includes its own dtype paths!
#define CD_TOK_EQ_IMPL(a, b) CD_TOK_EQ_##a##_##b
#define CD_TOK_EQ(a, b) CD_TOK_EQ_IMPL(a, b)
#define CD_TOK_EQ_half_half 1
#define CD_TOK_EQ_float_float 1
#define CD_TOK_EQ_complex64_complex64 1
#if defined(DTYPE_DIVIDEND)
#define CD_IS_FP16 CD_TOK_EQ(DTYPE_DIVIDEND, half)
#define CD_IS_FP32 CD_TOK_EQ(DTYPE_DIVIDEND, float)
#define CD_IS_C64  CD_TOK_EQ(DTYPE_DIVIDEND, complex64)
#if !(CD_IS_FP16 || CD_IS_FP32 || CD_IS_C64)
#error "Unrecognized DTYPE_DIVIDEND"
#endif
#else
#define CD_IS_FP16 1
#define CD_IS_FP32 1
#define CD_IS_C64  1
#endif

template <typename T>
__aicore__ inline __gm__ T *MaybeBypassL2(__gm__ T *ptr, bool enable) {
#if defined(L2_CACHE_HINT) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    return enable ? AscendC::L2CacheAlter<T>(ptr, AscendC::CacheMode::CACHE_MODE_DISABLE) : ptr;
#else
    (void)enable;
    return ptr;
#endif
}

struct CoreTiling {
    uint64_t elements;
    uint32_t rows;
    uint32_t cols;
    uint32_t wgUnit;
    uint32_t baseG;
    uint8_t remG;
    uint8_t aRow;
    uint8_t bRow;
    uint8_t aCol;
    uint8_t bCol;
    uint8_t route;
    uint8_t aIsScalar;
    uint8_t bIsScalar;
    uint8_t flags;
};

// ============================================================================
// SHAPE-CLASS FAST PATH 0: Micro Scalar-A FP16 ([1,1]/[R,C], elements <= 128)
//   Cycle-0 MTE2 (256B inside 512B aclrtMalloc granule) overlaps 8B tiling + scalar a0!
// ============================================================================
__aicore__ inline void MicroScalarAFp16(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ half *bUb   = reinterpret_cast<__ubuf__ half *>(0U);      // [0..256)     BG0
    __ubuf__ half *dupUb = reinterpret_cast<__ubuf__ half *>(768U);    // [768..1024)  BG1
    __ubuf__ half *outUb = reinterpret_cast<__ubuf__ half *>(1280U);   // [1280..1536) BG1
    // Cycle 0: ZERO tiling/scalar dependency!
    copy_gm_to_ubuf(bUb, reinterpret_cast<__gm__ half *>(divisor), 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t cnt = static_cast<uint32_t>(*reinterpret_cast<const __gm__ uint64_t *>(tiling));
    half a0 = *reinterpret_cast<const __gm__ half *>(dividend);
    ICachePreLoad(2);
    InitSocState();
    vector_dup(dupUb, a0, 1, 1, 1, 8, 0);
    if (cnt < 128U) {
        if (cnt == 64U) {
            set_vector_mask(0ULL, ~0ULL);
        } else if (cnt < 64U) {
            set_vector_mask(0ULL, (1ULL << cnt) - 1ULL);
        } else {
            set_vector_mask((1ULL << (cnt - 64U)) - 1ULL, ~0ULL);
        }
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    vdiv(outUb, dupUb, bUb, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect((cnt & 15U) == 0U, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ half *>(out), outUb, 0, 1, static_cast<uint16_t>(cnt >> 4), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ half *>(out), outUb, 0, 1, cnt * 2U, 0, 0, 0, 0);
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 6: Micro Scalar-A FP32 ([1,1]/[R,C], elements <= 128)
//   Cycle-0 MTE2 (512B inside 512B aclrtMalloc granule) overlaps 8B tiling + scalar a0!
// ============================================================================
__aicore__ inline void MicroScalarAFp32(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *bUb   = reinterpret_cast<__ubuf__ float *>(0U);      // [0..512)     L0 BG0
    __ubuf__ float *dupUb = reinterpret_cast<__ubuf__ float *>(768U);    // [768..1280)  L0 BG1
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(65536U);  // [65536..66048) L1 BG0 (0% conflict!)
    // Cycle 0: ZERO tiling/scalar dependency!
    copy_gm_to_ubuf(bUb, reinterpret_cast<__gm__ float *>(divisor), 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t cnt = static_cast<uint32_t>(*reinterpret_cast<const __gm__ uint64_t *>(tiling));
    float a0 = *reinterpret_cast<const __gm__ float *>(dividend);
    ICachePreLoad(2);
    InitSocState();
    if (__builtin_expect(cnt <= 64U, 1)) {
        vector_dup(dupUb, a0, 1, 1, 1, 8, 0);
        if (cnt < 64U) set_vector_mask(0ULL, (1ULL << cnt) - 1ULL);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        vdiv(outUb, dupUb, bUb, 1, 1, 1, 1, 8, 8, 8);
    } else {
        vector_dup(dupUb, a0, 2, 1, 1, 8, 0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        if (cnt == 128U) {
            vdiv(outUb, dupUb, bUb, 2, 1, 1, 1, 8, 8, 8);
        } else {
            vdiv(outUb, dupUb, bUb, 1, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, (1ULL << (cnt - 64U)) - 1ULL);
            vdiv(outUb + 64U, dupUb + 64U, bUb + 64U, 1, 1, 1, 1, 8, 8, 8);
        }
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect((cnt & 7U) == 0U, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, cnt * 4U, 0, 0, 0, 0);
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 1: Micro Col-Bcast FP16 ([R,C]/[R,1], R<=16, R*C<=128)
//   Cycle-0 MTE2 (256B inside 512B aclrtMalloc granule) overlaps 8B tiling + bGm loads!
// ============================================================================
__aicore__ inline void MicroColFp16(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ half *aUb    = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half *bExpUb = reinterpret_cast<__ubuf__ half *>(768U);
    __ubuf__ half *outUb  = reinterpret_cast<__ubuf__ half *>(1536U);
    // Cycle 0: ZERO tiling dependency!
    copy_gm_to_ubuf(aUb, reinterpret_cast<__gm__ half *>(dividend), 0, 1, 8, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint32_t w0 = static_cast<uint32_t>(*reinterpret_cast<const __gm__ uint64_t *>(tiling));
    const uint32_t rows = w0 & 0xFFU;
    const uint32_t cols = (w0 >> 8U) & 0xFFU;
    const uint32_t cnt  = w0 >> 16U;
    const __gm__ half *bGm = reinterpret_cast<const __gm__ half *>(divisor);
    ICachePreLoad(2);
    InitSocState();
    if (__builtin_expect(cols == 64U, 0)) {
        half b0 = bGm[0];
        half b1 = bGm[1];
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(bExpUb, b0, 1, 1, 1, 8, 0);
        set_vector_mask(~0ULL, 0ULL);
        vector_dup(bExpUb, b1, 1, 1, 1, 8, 0);
    } else {
        uint64_t lo = (1ULL << cols) - 1ULL;
        uint64_t hi = 0ULL;
        const uint32_t rsh = 64U - cols;
        for (uint32_t r = 0U; r < rows; ++r) {
            half bv = bGm[r];
            set_vector_mask(hi, lo);
            vector_dup(bExpUb, bv, 1, 1, 1, 8, 0);
            hi = (hi << cols) | (lo >> rsh);
            lo <<= cols;
        }
    }
    const uint64_t tLo = (cnt >= 64U) ? ~0ULL : ((1ULL << cnt) - 1ULL);
    const uint64_t tHi = (cnt <= 64U) ? 0ULL : ((cnt == 128U) ? ~0ULL : ((1ULL << (cnt - 64U)) - 1ULL));
    set_vector_mask(tHi, tLo);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);
    vdiv(outUb, aUb, bExpUb, 1, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint16_t rawBlks = static_cast<uint16_t>((cnt + 15U) >> 4);
    const uint16_t blks = (rawBlks <= 4U) ? ((rawBlks == 3U) ? 4U : rawBlks) : ((rawBlks <= 8U) ? 8U : 16U);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ half *>(out), outUb, 0, 1, blks, 0, 0);
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 7: Micro Col-Bcast FP32 ([R,C]/[R,1], R<=16, R*C<=128)
//   Cycle-0 MTE2 (512B inside 512B aclrtMalloc granule) overlaps 8B tiling + bGm loads!
// ============================================================================
__aicore__ inline void MicroColFp32(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *aUb    = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *bExpUb = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *outUb  = reinterpret_cast<__ubuf__ float *>(1536U);
    // Cycle 0: ZERO tiling dependency!
    copy_gm_to_ubuf(aUb, reinterpret_cast<__gm__ float *>(dividend), 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint32_t w0 = static_cast<uint32_t>(*reinterpret_cast<const __gm__ uint64_t *>(tiling));
    const uint32_t rows = w0 & 0xFFU;
    const uint32_t cols = (w0 >> 8U) & 0xFFU;
    const uint32_t cnt  = w0 >> 16U;
    const __gm__ float *bGm = reinterpret_cast<const __gm__ float *>(divisor);
    ICachePreLoad(2);
    InitSocState();
    if (__builtin_expect(cols == 64U, 0)) {
        float b0 = bGm[0];
        float b1 = bGm[1];
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(bExpUb, b0, 1, 1, 1, 8, 0);
        vector_dup(bExpUb + 64U, b1, 1, 1, 1, 8, 0);
    } else {
        const uint64_t baseM = (1ULL << cols) - 1ULL;
        uint32_t pos = 0U;
        uint32_t r = 0U;
        while (r < rows && pos + cols <= 64U) {
            float bv = bGm[r];
            set_vector_mask(0ULL, baseM << pos);
            vector_dup(bExpUb, bv, 1, 1, 1, 8, 0);
            pos += cols;
            ++r;
        }
        if (r < rows && pos < 64U) {
            float bv = bGm[r];
            const uint32_t inLo = 64U - pos;
            set_vector_mask(0ULL, ((1ULL << inLo) - 1ULL) << pos);
            vector_dup(bExpUb, bv, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, (1ULL << (cols - inLo)) - 1ULL);
            vector_dup(bExpUb + 64U, bv, 1, 1, 1, 8, 0);
            pos += cols;
            ++r;
        }
        uint32_t posHi = pos - 64U;
        while (r < rows) {
            float bv = bGm[r];
            set_vector_mask(0ULL, baseM << posHi);
            vector_dup(bExpUb + 64U, bv, 1, 1, 1, 8, 0);
            posHi += cols;
            ++r;
        }
    }
    const uint64_t tLo = (cnt >= 64U) ? ~0ULL : ((1ULL << cnt) - 1ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, tLo);
    vdiv(outUb, aUb, bExpUb, 1, 1, 1, 1, 8, 8, 8);
    if (cnt > 64U) {
        const uint64_t tHi = (cnt == 128U) ? ~0ULL : ((1ULL << (cnt - 64U)) - 1ULL);
        set_vector_mask(0ULL, tHi);
        vdiv(outUb + 64U, aUb + 64U, bExpUb + 64U, 1, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint16_t rawBlks = static_cast<uint16_t>((cnt + 7U) >> 3);
    const uint16_t blks = (rawBlks <= 4U) ? ((rawBlks == 3U) ? 4U : rawBlks) : ((rawBlks <= 8U) ? 8U : 16U);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, blks, 0, 0);
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 2: FP16 ROW_BCAST cols==512, rows in [256, 1024]
//   100% CONTIGUOUS partition (ZERO DRAM page split!), Cycle-0 bUb + immediate aUb BEFORE InitSocState!
// ============================================================================
__aicore__ inline void FastRow512Fp16(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ half  *aUb    = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half  *invRep = reinterpret_cast<__ubuf__ half *>(65536U + 256U);
    __ubuf__ half  *bUb    = reinterpret_cast<__ubuf__ half *>(67072U);
    __ubuf__ float *bF32   = reinterpret_cast<__ubuf__ float *>(69120U + 256U);
    __ubuf__ float *oneF32 = reinterpret_cast<__ubuf__ float *>(72192U);
    __ubuf__ float *invF32 = reinterpret_cast<__ubuf__ float *>(74240U + 512U);
    __ubuf__ float *absF32 = reinterpret_cast<__ubuf__ float *>(77824U);
    __ubuf__ float *minTmp = reinterpret_cast<__ubuf__ float *>(80896U);
    __ubuf__ half  *outUb  = reinterpret_cast<__ubuf__ half *>(131072U);

    // Cycle 0: Fire 1KB bUb + LD pk + aUb bursts FIRST, hiding InitSocState + vector_dup behind aUb MTE2!
    copy_gm_to_ubuf(bUb, reinterpret_cast<__gm__ half *>(divisor), 0, 1, 32, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ICachePreLoad(4);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t baseR = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remR  = static_cast<uint32_t>((pk >> 32U) & 0xFFFFU);
    const uint32_t rowStart = core * baseR + ((core < remR) ? core : remR);
    const uint32_t numRows  = baseR + ((core < remR) ? 1U : 0U); // in [12, 52]
    const uint32_t t1 = (numRows > 18U) ? 10U : (numRows - 4U);
    const uint32_t t2 = numRows - 4U - t1;
    __gm__ half *aGm = reinterpret_cast<__gm__ half *>(dividend) + static_cast<uint64_t>(rowStart) * 512U;
    __gm__ half *oGm = reinterpret_cast<__gm__ half *>(out)      + static_cast<uint64_t>(rowStart) * 512U;

    copy_gm_to_ubuf(aUb, aGm, 0, 1, 4U * 32U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(aUb + 4U * 512U, aGm + 4U * 512U, 0, 1, static_cast<uint16_t>(t1 * 32U), 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    if (__builtin_expect(t2 > 0U, 1)) {
        copy_gm_to_ubuf(aUb + (4U + t1) * 512U, aGm + (4U + t1) * 512U, 0, 1, static_cast<uint16_t>(t2 * 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    InitSocState();
    vector_dup(oneF32, 1.0f, 8, 1, 1, 8, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_f162f32(bF32, bUb, 8, 1, 1, 8, 4); pipe_barrier(PIPE_V);
    vdiv(invF32, oneF32, bF32, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f16(invRep, invF32, 8, 1, 1, 4, 8); pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
#pragma unroll
    for (uint32_t j = 0U; j < 4U; ++j) {
        vmul(outUb + j * 128U, aUb + j * 128U, invRep + j * 128U, 4, 1, 1, 1, 32, 32, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(oGm, outUb, 0, 1, 4U * 32U, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
#pragma unroll
    for (uint32_t j = 0U; j < 4U; ++j) {
        vmul(outUb + 4U * 512U + j * 128U, aUb + 4U * 512U + j * 128U, invRep + j * 128U,
             static_cast<uint8_t>(t1), 1, 1, 1, 32, 32, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(oGm + 4U * 512U, outUb + 4U * 512U, 0, 1, static_cast<uint16_t>(t1 * 32U), 0, 0);

    if (__builtin_expect(t2 > 0U, 1)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
#pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            vmul(outUb + (4U + t1) * 512U + j * 128U, aUb + (4U + t1) * 512U + j * 128U, invRep + j * 128U,
                 static_cast<uint8_t>(t2), 1, 1, 1, 32, 32, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(oGm + (4U + t1) * 512U, outUb + (4U + t1) * 512U, 0, 1, static_cast<uint16_t>(t2 * 32U), 0, 0);
    }

    // Shadow safety check runs on FREE V unit while MTE3 drains!
    vabs(absF32, bF32, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vcmin(minTmp, absF32, 8, 1, 1, 8, Order_t::VALUE_INDEX); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x5555ULL);
    vcmin(minTmp + 16U, minTmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(minTmp[16U] < 2.0e-5f, 0)) {
        pipe_barrier(PIPE_MTE3);
        __ubuf__ half *bBg1 = invRep;
        vmuls(bBg1, bUb, static_cast<half>(1.0f), 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t j = 0U; j < 4U; ++j) {
            vdiv(outUb + j * 128U, aUb + j * 128U, bBg1 + j * 128U, static_cast<uint8_t>(numRows), 1, 1, 1, 32, 32, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(oGm, outUb, 0, 1, static_cast<uint16_t>(numRows * 32U), 0, 0);
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 3: FP16 OUTER [1,1024]/[R,1], R in [512, 2048]
//   100% LEAF, Cycle-0 bPref (25 rows in [0..500)) FIRST then aUb (2KB) SECOND + 8B tiling hidden behind recip+aUb!
// ============================================================================
__aicore__ inline void FastOuter1KFp16(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ half  *aUb     = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half  *bUb     = reinterpret_cast<__ubuf__ half *>(4096U);
    __ubuf__ half  *bUb2    = reinterpret_cast<__ubuf__ half *>(4224U);
    __ubuf__ float *bF32    = reinterpret_cast<__ubuf__ float *>(4864U);
    __ubuf__ float *bF32_2  = reinterpret_cast<__ubuf__ float *>(5120U);
    __ubuf__ float *oneF32  = reinterpret_cast<__ubuf__ float *>(5632U);
    __ubuf__ float *absF32  = reinterpret_cast<__ubuf__ float *>(6656U);
    __ubuf__ half  *invH    = reinterpret_cast<__ubuf__ half *>(7680U);
    __ubuf__ float *minTmp  = reinterpret_cast<__ubuf__ float *>(8192U);
    __ubuf__ half  *outUb   = reinterpret_cast<__ubuf__ half *>(65536U + 256U);
    __ubuf__ half  *brcbUb  = reinterpret_cast<__ubuf__ half *>(172544U);
    __ubuf__ half  *brcbUb2 = reinterpret_cast<__ubuf__ half *>(173568U);
    __ubuf__ float *invF32  = reinterpret_cast<__ubuf__ float *>(176640U + 256U);

    // Cycle 0: ZERO tiling dependency! Fire bPref (25 rows <= 96B) FIRST, aUb (2KB) SECOND!
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t pStart = core * 25U;
    const uint32_t aP = pStart & ~15U;
    const uint32_t sP = pStart - aP;
    const uint32_t eP = sP + 25U; // <= 40 <= 64
    const uint16_t bBlksP = static_cast<uint16_t>((eP * 2U + 31U) / 32U);

    __gm__ half *bGmAll = reinterpret_cast<__gm__ half *>(divisor);
    __gm__ half *oGmAll = reinterpret_cast<__gm__ half *>(out);
    __gm__ half *oPref  = oGmAll + static_cast<uint64_t>(pStart) * 1024U;

    copy_gm_to_ubuf(bUb, bGmAll + aP, 0, 1, bBlksP, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(aUb, reinterpret_cast<__gm__ half *>(dividend), 0, 1, 64, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ICachePreLoad(4);
    InitSocState();
    vector_dup(oneF32, 1.0f, 2, 1, 1, 8, 0);

    // Prefix 25-row recip overlaps 100% with 2KB aUb MTE2!
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_f162f32(bF32, bUb, 1, 1, 1, 8, 4); pipe_barrier(PIPE_V);
    vdiv(invF32, oneF32, bF32, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f16(invH, invF32, 1, 1, 1, 4, 8); pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcbUb), reinterpret_cast<__ubuf__ uint16_t *>(invH), 1, 8,
          static_cast<uint8_t>((eP + 7U) / 8U));

    // Read 8B packed metadata + fire bSuf while aUb + prefix Wave 0..2 run (ZERO /20 division!)
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t baseS = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remS  = static_cast<uint32_t>((pk >> 32U) & 0xFFFFU);
    const uint32_t sufStart = 500U + core * baseS + ((core < remS) ? core : remS);
    const uint32_t sufRows  = baseS + ((core < remS) ? 1U : 0U);
    const uint32_t aS = sufStart & ~15U;
    const uint32_t sS = sufStart - aS;
    const uint32_t eS = sS + sufRows;
    const bool singleSuf = (sufRows <= 27U && eS <= 64U);
    if (__builtin_expect(singleSuf && sufRows > 0U, 1)) {
        const uint16_t bBlksS = static_cast<uint16_t>((eS * 2U + 31U) / 32U);
        copy_gm_to_ubuf(bUb2, bGmAll + aS, 0, 1, bBlksS, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);

    __ubuf__ half *bBaseP = brcbUb + sP * 16U;
#pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j)
        vmul(outUb + j * 128U, aUb + j * 128U, bBaseP, 4, 1, 1, 0, 64, 0, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(oPref, outUb, 0, 1, 256, 0, 0);

#pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j)
        vmul(outUb + 4U * 1024U + j * 128U, aUb + j * 128U, bBaseP + 4U * 16U, 12, 1, 1, 0, 64, 0, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(oPref + 4U * 1024U, outUb + 4U * 1024U, 0, 1, 768, 0, 0);

#pragma unroll
    for (uint32_t j = 0U; j < 8U; ++j)
        vmul(outUb + 16U * 1024U + j * 128U, aUb + j * 128U, bBaseP + 16U * 16U, 9, 1, 1, 0, 64, 0, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(oPref + 16U * 1024U, outUb + 16U * 1024U, 0, 1, 9U * 64U, 0, 0);

    if (__builtin_expect(singleSuf, 1)) {
        if (sufRows > 0U) {
            __gm__ half *oSuf = oGmAll + static_cast<uint64_t>(sufStart) * 1024U;
            __ubuf__ half *outSuf = outUb + 25U * 1024U;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            vconv_f162f32(bF32_2, bUb2, 1, 1, 1, 8, 4); pipe_barrier(PIPE_V);
            vdiv(invF32, oneF32, bF32_2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vconv_f322f16(invH, invF32, 1, 1, 1, 4, 8); pipe_barrier(PIPE_V);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcbUb2), reinterpret_cast<__ubuf__ uint16_t *>(invH), 1, 8,
                  static_cast<uint8_t>((eS + 7U) / 8U));
            pipe_barrier(PIPE_V);
            __ubuf__ half *bBaseS = brcbUb2 + sS * 16U;
            if (sufRows > 16U) {
#pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j)
                    vmul(outSuf + j * 128U, aUb + j * 128U, bBaseS, 16, 1, 1, 0, 64, 0, 1);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                copy_ubuf_to_gm(oSuf, outSuf, 0, 1, 1024, 0, 0);
                const uint32_t r2 = sufRows - 16U;
#pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j)
                    vmul(outSuf + 16U * 1024U + j * 128U, aUb + j * 128U, bBaseS + 16U * 16U,
                         static_cast<uint8_t>(r2), 1, 1, 0, 64, 0, 1);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                copy_ubuf_to_gm(oSuf + 16U * 1024U, outSuf + 16U * 1024U, 0, 1, static_cast<uint16_t>(r2 * 64U), 0, 0);
            } else {
#pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j)
                    vmul(outSuf + j * 128U, aUb + j * 128U, bBaseS, static_cast<uint8_t>(sufRows), 1, 1, 0, 64, 0, 1);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
                copy_ubuf_to_gm(oSuf, outSuf, 0, 1, static_cast<uint16_t>(sufRows * 64U), 0, 0);
            }
        }
        vabs(absF32, bF32, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        const uint64_t mP = ((1ULL << eP) - 1ULL) & (~0ULL << sP);
        set_vector_mask(0ULL, mP);
        vcmin(minTmp, absF32, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        if (sufRows > 0U) {
            const uint64_t mS = (eS == 64U) ? (~0ULL << sS) : (((1ULL << eS) - 1ULL) & (~0ULL << sS));
            set_vector_mask(0ULL, mS);
            vcmin(minTmp + 2U, absF32 + 64U, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        const bool badS = (sufRows > 0U && minTmp[2] < 6.1035e-5f);
        if (__builtin_expect(minTmp[0] < 6.1035e-5f || badS, 0)) {
            pipe_barrier(PIPE_MTE3);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcbUb), reinterpret_cast<__ubuf__ uint16_t *>(bUb), 1, 8,
                  static_cast<uint8_t>((eP + 7U) / 8U));
            pipe_barrier(PIPE_V);
#pragma unroll
            for (uint32_t j = 0U; j < 8U; ++j) vdiv(outUb + j * 128U, aUb + j * 128U, bBaseP, 16, 1, 1, 0, 64, 0, 1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oPref, outUb, 0, 1, 1024, 0, 0);
#pragma unroll
            for (uint32_t j = 0U; j < 8U; ++j) vdiv(outUb + 16U * 1024U + j * 128U, aUb + j * 128U, bBaseP + 16U * 16U, 9, 1, 1, 0, 64, 0, 1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            copy_ubuf_to_gm(oPref + 16U * 1024U, outUb + 16U * 1024U, 0, 1, 9U * 64U, 0, 0);
            if (sufRows > 0U) {
                __gm__ half *oSuf = oGmAll + static_cast<uint64_t>(sufStart) * 1024U;
                __ubuf__ half *outSuf = outUb + 25U * 1024U;
                vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcbUb2), reinterpret_cast<__ubuf__ uint16_t *>(bUb2), 1, 8,
                      static_cast<uint8_t>((eS + 7U) / 8U));
                pipe_barrier(PIPE_V);
                __ubuf__ half *bBaseS = brcbUb2 + sS * 16U;
                uint32_t rr = 0U, ev = 0U;
                while (rr < sufRows) {
                    const uint32_t c = (sufRows - rr >= 16U) ? 16U : (sufRows - rr);
#pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) vdiv(outSuf + rr * 1024U + j * 128U, aUb + j * 128U, bBaseS + rr * 16U, static_cast<uint8_t>(c), 1, 1, 0, 64, 0, 1);
                    const event_t evId = (ev & 1U) ? EVENT_ID2 : EVENT_ID3;
                    set_flag(PIPE_V, PIPE_MTE3, evId); wait_flag(PIPE_V, PIPE_MTE3, evId);
                    copy_ubuf_to_gm(oSuf + rr * 1024U, outSuf + rr * 1024U, 0, 1, static_cast<uint16_t>(c * 64U), 0, 0);
                    rr += c; ++ev;
                }
            }
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Cold multi-chunk suffix fallback for rows > 1040 (placed AFTER hot return -> ZERO hot I-cache impact, 100% LEAF!)
    vabs(absF32, bF32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    const uint64_t mP = ((1ULL << eP) - 1ULL) & (~0ULL << sP);
    set_vector_mask(0ULL, mP);
    vcmin(minTmp, absF32, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(minTmp[0] < 6.1035e-5f, 0)) {
        pipe_barrier(PIPE_MTE3);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcbUb), reinterpret_cast<__ubuf__ uint16_t *>(bUb), 1, 8,
              static_cast<uint8_t>((eP + 7U) / 8U));
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t j = 0U; j < 8U; ++j) vdiv(outUb + j * 128U, aUb + j * 128U, bBaseP, 16, 1, 1, 0, 64, 0, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(oPref, outUb, 0, 1, 1024, 0, 0);
#pragma unroll
        for (uint32_t j = 0U; j < 8U; ++j) vdiv(outUb + 16U * 1024U + j * 128U, aUb + j * 128U, bBaseP + 16U * 16U, 9, 1, 1, 0, 64, 0, 1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(oPref + 16U * 1024U, outUb + 16U * 1024U, 0, 1, 9U * 64U, 0, 0);
    }
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    for (uint32_t cOff = 0U; cOff < sufRows; cOff += 48U) {
        const uint32_t r0 = sufStart + cOff;
        const uint32_t cnt = (sufRows - cOff < 48U) ? (sufRows - cOff) : 48U;
        const uint32_t a0 = r0 & ~15U;
        const uint32_t s0 = r0 - a0;
        const uint32_t e0 = s0 + cnt; // <= 63 <= 64
        const uint16_t bBlks = static_cast<uint16_t>((e0 * 2U + 31U) / 32U);
        __gm__ half *oGm = oGmAll + static_cast<uint64_t>(r0) * 1024U;
        copy_gm_to_ubuf(bUb, bGmAll + a0, 0, 1, bBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vconv_f162f32(bF32, bUb, 1, 1, 1, 8, 4); pipe_barrier(PIPE_V);
        vdiv(invF32, oneF32, bF32, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322f16(invH, invF32, 1, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcbUb), reinterpret_cast<__ubuf__ uint16_t *>(invH), 1, 8,
              static_cast<uint8_t>((e0 + 7U) / 8U));
        pipe_barrier(PIPE_V);
        __ubuf__ half *bBase = brcbUb + s0 * 16U;
        uint32_t r = 0U, evIdx = 0U;
        while (r < cnt) {
            const uint32_t c = (cnt - r >= 16U) ? 16U : (cnt - r);
#pragma unroll
            for (uint32_t j = 0U; j < 8U; ++j) vmul(outUb + r * 1024U + j * 128U, aUb + j * 128U, bBase + r * 16U, static_cast<uint8_t>(c), 1, 1, 0, 64, 0, 1);
            const event_t ev = (evIdx & 1U) ? EVENT_ID1 : EVENT_ID0;
            set_flag(PIPE_V, PIPE_MTE3, ev); wait_flag(PIPE_V, PIPE_MTE3, ev);
            copy_ubuf_to_gm(oGm + r * 1024U, outUb + r * 1024U, 0, 1, static_cast<uint16_t>(c * 64U), 0, 0);
            r += c; ++evIdx;
        }
        vabs(absF32, bF32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        const uint64_t m0 = ((1ULL << e0) - 1ULL) & (~0ULL << s0);
        set_vector_mask(0ULL, m0);
        vcmin(minTmp, absF32, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (__builtin_expect(minTmp[0] < 6.1035e-5f, 0)) {
            pipe_barrier(PIPE_MTE3);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcbUb), reinterpret_cast<__ubuf__ uint16_t *>(bUb), 1, 8,
                  static_cast<uint8_t>((e0 + 7U) / 8U));
            pipe_barrier(PIPE_V);
            uint32_t rr = 0U, ev = 0U;
            while (rr < cnt) {
                const uint32_t c = (cnt - rr >= 16U) ? 16U : (cnt - rr);
#pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j) vdiv(outUb + rr * 1024U + j * 128U, aUb + j * 128U, bBase + rr * 16U, static_cast<uint8_t>(c), 1, 1, 0, 64, 0, 1);
                const event_t evId = (ev & 1U) ? EVENT_ID1 : EVENT_ID0;
                set_flag(PIPE_V, PIPE_MTE3, evId); wait_flag(PIPE_V, PIPE_MTE3, evId);
                copy_ubuf_to_gm(oGm + rr * 1024U, outUb + rr * 1024U, 0, 1, static_cast<uint16_t>(c * 64U), 0, 0);
                rr += c; ++ev;
            }
        }
        pipe_barrier(PIPE_MTE3);
        if (cOff + 48U < sufRows) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
    }
}

// ============================================================================
// SHAPE-CLASS FAST PATH 4: FP16 ROW_BCAST cols==2048, rows in [1024, 8192], rows%4==0
//   Cycle-0 bUb + inUb0..3 ([0..480)) BEFORE LD pk!
//   Single 12-step loop (NO duplicate 4-step prefix!) -> ~3.5KB (< 4KB ICachePreLoad(4)!), 100% LEAF!
// ============================================================================
#define ROW2K_UNIF_STEP(IN_B, M2V, V2M, OUT_B, V2M3, M32V) \
    { \
        if (w >= totalW) break; \
        const bool isPref = (w < 4U); \
        const bool isFull = (w < fullEnd); \
        wait_flag(PIPE_MTE2, PIPE_V, M2V); \
        if (w >= 3U) wait_flag(PIPE_MTE3, PIPE_V, M32V); \
        vmul(OUT_B, IN_B, invRow, 16, 1, 1, 1, 8, 8, 8); \
        if (__builtin_expect(isFull, 1)) { \
            vmul(OUT_B + 2048U,  IN_B + 2048U,  invRow, 16, 1, 1, 1, 8, 8, 8); \
            vmul(OUT_B + 4096U,  IN_B + 4096U,  invRow, 16, 1, 1, 1, 8, 8, 8); \
            vmul(OUT_B + 6144U,  IN_B + 6144U,  invRow, 16, 1, 1, 1, 8, 8, 8); \
            vmul(OUT_B + 8192U,  IN_B + 8192U,  invRow, 16, 1, 1, 1, 8, 8, 8); \
            vmul(OUT_B + 10240U, IN_B + 10240U, invRow, 16, 1, 1, 1, 8, 8, 8); \
        } \
        if (w + 4U < totalW) { \
            set_flag(PIPE_V, PIPE_MTE2, V2M); \
            wait_flag(PIPE_V, PIPE_MTE2, V2M); \
            const bool nf = (w + 4U < fullEnd); \
            copy_gm_to_ubuf(IN_B, nf ? aNxtS : aTail, 0, 1, nf ? 768U : 128U, 0, 0); \
            set_flag(PIPE_MTE2, PIPE_V, M2V); \
            aNxtS += stepElems; \
        } \
        set_flag(PIPE_V, PIPE_MTE3, V2M3); \
        wait_flag(PIPE_V, PIPE_MTE3, V2M3); \
        __gm__ half *oDst = isPref ? oPrefCur : (isFull ? oSufCur : oTail); \
        copy_ubuf_to_gm(oDst, OUT_B, 0, 1, isFull ? 768U : 128U, 0, 0); \
        if (w + 3U < totalW) set_flag(PIPE_MTE3, PIPE_V, M32V); \
        if (isPref) oPrefCur += stepElems; else oSufCur += stepElems; \
        ++w; \
    }

__aicore__ inline void FastRow2KFp16(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ half  *inUb0  = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half  *inUb1  = reinterpret_cast<__ubuf__ half *>(24576U);
    __ubuf__ half  *inUb2  = reinterpret_cast<__ubuf__ half *>(49152U);
    __ubuf__ half  *inUb3  = reinterpret_cast<__ubuf__ half *>(73728U);
    __ubuf__ half  *invRow = reinterpret_cast<__ubuf__ half *>(98304U + 256U);
    __ubuf__ half  *outUb0 = reinterpret_cast<__ubuf__ half *>(102912U);
    __ubuf__ half  *outUb1 = reinterpret_cast<__ubuf__ half *>(127488U);
    __ubuf__ half  *outUb2 = reinterpret_cast<__ubuf__ half *>(152064U);
    __ubuf__ half  *bUb    = reinterpret_cast<__ubuf__ half *>(176640U);
    __ubuf__ float *bF32   = reinterpret_cast<__ubuf__ float *>(180992U);
    __ubuf__ float *minTmp = reinterpret_cast<__ubuf__ float *>(189440U);
    __ubuf__ float *oneF32 = reinterpret_cast<__ubuf__ float *>(127488U);
    __ubuf__ float *invF32 = reinterpret_cast<__ubuf__ float *>(152064U);

    // Cycle 0: ZERO tiling dependency! Fire bUb (4KB) + 4 prefix waves ([0..480), 96KB) immediately!
    const uint32_t core  = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t group = core / 5U;
    const uint32_t lane  = core % 5U;
    const bool rev       = ((group & 1U) != 0U);
    const uint32_t lOrd  = rev ? (4U - lane) : lane;
    const int64_t  stepElems = rev ? (-30LL * 2048LL) : (30LL * 2048LL);
    const uint64_t prefStartElem = static_cast<uint64_t>(group * 120U + (rev ? 3U : 0U) * 30U + lOrd * 6U) * 2048ULL;

    __gm__ half *aGm = reinterpret_cast<__gm__ half *>(dividend);
    __gm__ half *oGm = reinterpret_cast<__gm__ half *>(out);
    __gm__ half *a0  = aGm + prefStartElem;

    copy_gm_to_ubuf(bUb, reinterpret_cast<__gm__ half *>(divisor), 0, 1, 128, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    copy_gm_to_ubuf(inUb0, a0, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(inUb1, a0 + stepElems, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(inUb2, a0 + 2LL * stepElems, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(inUb3, a0 + 3LL * stepElems, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    ICachePreLoad(4);
    InitSocState();
    vector_dup(oneF32, 1.0f, 32, 1, 1, 8, 0);

    // 8B tiling read 100% hidden behind bUb + inUb0..3 MTE2!
    const uint64_t pk     = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t gRows  = static_cast<uint32_t>(pk & 0xFFFFU);
    const uint32_t sufFW  = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t sufRem = static_cast<uint32_t>((pk >> 32U) & 0xFFU);
    const uint32_t gFirstSuf = 480U + gRows * group;
    const uint64_t sufStartElem = static_cast<uint64_t>(gFirstSuf + (rev ? (sufFW - 1U) : 0U) * 30U + lOrd * 6U) * 2048ULL;

    uint32_t tailOff, tailCnt;
    if (__builtin_expect(sufRem <= 4U, 1)) {
        tailOff = lane;
        tailCnt = (lane < sufRem) ? 1U : 0U;
    } else {
        tailOff = (sufRem * lane) / 5U;
        tailCnt = (sufRem * (lane + 1U)) / 5U - tailOff;
    }
    const uint64_t tailElem = static_cast<uint64_t>(gFirstSuf + sufFW * 30U + tailOff) * 2048ULL;
    __gm__ half *aGmS  = ((pk & (1ULL << 40U)) != 0ULL) ? MaybeBypassL2<half>(aGm, true) : aGm;
    __gm__ half *aSuf0 = aGmS + sufStartElem;
    __gm__ half *oSuf0 = oGm  + sufStartElem;
    __gm__ half *aTail = aGmS + tailElem;
    __gm__ half *oTail = oGm  + tailElem;
    const uint32_t fullEnd = 4U + sufFW;
    const uint32_t totalW  = fullEnd + ((tailCnt == 1U) ? 1U : 0U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vconv_f162f32(bF32, bUb, 32, 1, 1, 8, 4); pipe_barrier(PIPE_V);
    vdiv(invF32, oneF32, bF32, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vconv_f322f16(invRow, invF32, 32, 1, 1, 4, 8); pipe_barrier(PIPE_V);

    __gm__ half *oPrefCur = oGm + prefStartElem;
    __gm__ half *oSufCur  = oSuf0;
    __gm__ half *aNxtS    = aSuf0;
    uint32_t w = 0U;
    while (w < totalW) {
        ROW2K_UNIF_STEP(inUb0, EVENT_ID0, EVENT_ID0, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_UNIF_STEP(inUb1, EVENT_ID1, EVENT_ID1, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_UNIF_STEP(inUb2, EVENT_ID2, EVENT_ID6, outUb2, EVENT_ID2, EVENT_ID2);
        ROW2K_UNIF_STEP(inUb3, EVENT_ID3, EVENT_ID3, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_UNIF_STEP(inUb0, EVENT_ID0, EVENT_ID0, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_UNIF_STEP(inUb1, EVENT_ID1, EVENT_ID1, outUb2, EVENT_ID2, EVENT_ID2);
        ROW2K_UNIF_STEP(inUb2, EVENT_ID2, EVENT_ID6, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_UNIF_STEP(inUb3, EVENT_ID3, EVENT_ID3, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_UNIF_STEP(inUb0, EVENT_ID0, EVENT_ID0, outUb2, EVENT_ID2, EVENT_ID2);
        ROW2K_UNIF_STEP(inUb1, EVENT_ID1, EVENT_ID1, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_UNIF_STEP(inUb2, EVENT_ID2, EVENT_ID6, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_UNIF_STEP(inUb3, EVENT_ID3, EVENT_ID3, outUb2, EVENT_ID2, EVENT_ID2);
    }

    if (__builtin_expect(tailCnt > 1U, 0)) {
        const uint16_t tBlks = static_cast<uint16_t>(tailCnt * 128U);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(inUb0, aTail, 0, 1, tBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        for (uint32_t rr = 0U; rr < tailCnt; ++rr) {
            vmul(outUb0 + rr * 2048U, inUb0 + rr * 2048U, invRow, 16, 1, 1, 1, 8, 8, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(oTail, outUb0, 0, 1, tBlks, 0, 0);
    }

    pipe_barrier(PIPE_V);
    __ubuf__ float *absF32 = reinterpret_cast<__ubuf__ float *>(0U);
    vabs(absF32, bF32, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vcmin(minTmp, absF32, 32, 1, 1, 8, Order_t::VALUE_INDEX); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x5555555555555555ULL);
    vcmin(minTmp + 64U, minTmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(minTmp[64U] < 2.0e-5f, 0)) {
        pipe_barrier(PIPE_MTE3);
        const uint32_t totFB = fullEnd + ((tailCnt > 0U) ? 1U : 0U);
        for (uint32_t ww = 0U; ww < totFB; ++ww) {
            __gm__ half *aP = (ww < 4U) ? (a0 + static_cast<int64_t>(ww) * stepElems)
                            : ((ww < fullEnd) ? (aSuf0 + static_cast<int64_t>(ww - 4U) * stepElems) : aTail);
            __gm__ half *oP = (ww < 4U) ? (oGm + prefStartElem + static_cast<int64_t>(ww) * stepElems)
                            : ((ww < fullEnd) ? (oSuf0 + static_cast<int64_t>(ww - 4U) * stepElems) : oTail);
            const uint32_t cw = (ww < fullEnd) ? 6U : tailCnt;
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(inUb0, aP, 0, 1, static_cast<uint16_t>(cw * 128U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            for (uint32_t r = 0U; r < cw; ++r) vdiv(outUb0 + r * 2048U, inUb0 + r * 2048U, bUb, 16, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oP, outUb0, 0, 1, static_cast<uint16_t>(cw * 128U), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}
#undef ROW2K_UNIF_STEP

// ============================================================================
// SHAPE-CLASS FAST PATH 5: FP16 INV_ROW [1,4096]/[R,4096], R in [2048, 16384], R%4==0
//   Ultra-slim ~2.2KB: tail pointers computed AFTER steady loop (ZERO steady-loop spills -> matches v52a!)
// ============================================================================
#define INVROW4K_PROLOG_STEP(IN_B, M2V, V2M, OUT_B, V2M3, M32V, WAIT_OUT) \
    do { \
        wait_flag(PIPE_MTE2, PIPE_V, M2V); \
        if constexpr (WAIT_OUT) wait_flag(PIPE_MTE3, PIPE_V, M32V); \
        vdiv(OUT_B, aRow, IN_B, 32, 1, 1, 1, 8, 8, 8); \
        vdiv(OUT_B + 4096U, aRow, IN_B + 4096U, 32, 1, 1, 1, 8, 8, 8); \
        vdiv(OUT_B + 8192U, aRow, IN_B + 8192U, 32, 1, 1, 1, 8, 8, 8); \
        set_flag(PIPE_V, PIPE_MTE2, V2M); \
        wait_flag(PIPE_V, PIPE_MTE2, V2M); \
        copy_gm_to_ubuf(IN_B, bNxt, 0, 1, 768, 0, 0); \
        set_flag(PIPE_MTE2, PIPE_V, M2V); \
        set_flag(PIPE_V, PIPE_MTE3, V2M3); \
        wait_flag(PIPE_V, PIPE_MTE3, V2M3); \
        copy_ubuf_to_gm(oCur, OUT_B, 0, 1, 768, 0, 0); \
        set_flag(PIPE_MTE3, PIPE_V, M32V); \
        bNxt += stepElems; \
        oCur += stepElems; \
    } while (0)

#define INVROW4K_STEADY_STEP(IN_B, M2V, V2M, OUT_B, V2M3, M32V) \
    do { \
        wait_flag(PIPE_MTE2, PIPE_V, M2V); \
        wait_flag(PIPE_MTE3, PIPE_V, M32V); \
        vdiv(OUT_B, aRow, IN_B, 32, 1, 1, 1, 8, 8, 8); \
        vdiv(OUT_B + 4096U, aRow, IN_B + 4096U, 32, 1, 1, 1, 8, 8, 8); \
        vdiv(OUT_B + 8192U, aRow, IN_B + 8192U, 32, 1, 1, 1, 8, 8, 8); \
        set_flag(PIPE_V, PIPE_MTE2, V2M); \
        wait_flag(PIPE_V, PIPE_MTE2, V2M); \
        copy_gm_to_ubuf(IN_B, bNxt, 0, 1, 768, 0, 0); \
        set_flag(PIPE_MTE2, PIPE_V, M2V); \
        set_flag(PIPE_V, PIPE_MTE3, V2M3); \
        wait_flag(PIPE_V, PIPE_MTE3, V2M3); \
        copy_ubuf_to_gm(oCur, OUT_B, 0, 1, 768, 0, 0); \
        set_flag(PIPE_MTE3, PIPE_V, M32V); \
        bNxt += stepElems; \
        oCur += stepElems; \
    } while (0)

__aicore__ inline void FastInvRow4KFp16(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ half *bUb0   = reinterpret_cast<__ubuf__ half *>(0U);
    __ubuf__ half *bUb1   = reinterpret_cast<__ubuf__ half *>(24576U);
    __ubuf__ half *bUb2   = reinterpret_cast<__ubuf__ half *>(49152U);
    __ubuf__ half *bUb3   = reinterpret_cast<__ubuf__ half *>(73728U);
    __ubuf__ half *aRow   = reinterpret_cast<__ubuf__ half *>(98304U + 256U);
    __ubuf__ half *outUb0 = reinterpret_cast<__ubuf__ half *>(107520U);
    __ubuf__ half *outUb1 = reinterpret_cast<__ubuf__ half *>(132096U);
    __ubuf__ half *outUb2 = reinterpret_cast<__ubuf__ half *>(156672U);

    copy_gm_to_ubuf(aRow, reinterpret_cast<__gm__ half *>(dividend), 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);

    const uint32_t core   = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t group  = core / 5U;
    const uint32_t lane   = core % 5U;
    const bool rev        = ((group & 1U) != 0U);
    const uint32_t lOrd   = rev ? (4U - lane) : lane;
    const int64_t  stepElems = rev ? (-15LL * 4096LL) : (15LL * 4096LL);

    const uint32_t gRows  = static_cast<uint32_t>(pk & 0xFFFFU);
    const uint32_t fullW  = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remR   = static_cast<uint32_t>((pk >> 32U) & 0xFFFU);
    const uint32_t steady = static_cast<uint32_t>((pk >> 44U) & 0xFFFFU);
    const uint32_t gFirst = gRows * group;
    const uint64_t startElem = static_cast<uint64_t>(gFirst + (rev ? (fullW - 1U) : 0U) * 15U + lOrd * 3U) * 4096ULL;

    __gm__ half *bGm  = reinterpret_cast<__gm__ half *>(divisor);
    __gm__ half *bGmS = ((pk & (1ULL << 60U)) != 0ULL) ? MaybeBypassL2<half>(bGm, true) : bGm;
    __gm__ half *oGm  = reinterpret_cast<__gm__ half *>(out);
    __gm__ half *b0   = bGmS + startElem;

    // Fire 96KB bUb0..3 BEFORE ICachePreLoad(4) + InitSocState() (matches v52a Cycle-0 pipeline!)
    copy_gm_to_ubuf(bUb0, b0, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(bUb1, b0 + stepElems, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(bUb2, b0 + 2LL * stepElems, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(bUb3, b0 + 3LL * stepElems, 0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    ICachePreLoad(4);
    InitSocState();

    // Precompute tail pointers BEFORE steady loop so bGmS/oGm/gFirst/fullW/pk/lane ALL DIE before steady loop!
    uint32_t tailOff, tailCnt;
    if (__builtin_expect(remR <= 4U, 1)) {
        tailOff = lane; tailCnt = (lane < remR) ? 1U : 0U;
    } else {
        tailOff = (remR * lane) / 5U; tailCnt = (remR * (lane + 1U)) / 5U - tailOff;
    }
    const uint64_t tailElem = static_cast<uint64_t>(gFirst + fullW * 15U + tailOff) * 4096ULL;
    __gm__ half *bTail = bGmS + tailElem;
    __gm__ half *oTail = oGm  + tailElem;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    __gm__ half *oCur = oGm + startElem;
    __gm__ half *bNxt = b0 + 4LL * stepElems;

    INVROW4K_PROLOG_STEP(bUb0, EVENT_ID0, EVENT_ID0, outUb0, EVENT_ID0, EVENT_ID0, false);
    INVROW4K_PROLOG_STEP(bUb1, EVENT_ID1, EVENT_ID1, outUb1, EVENT_ID1, EVENT_ID1, false);
    INVROW4K_PROLOG_STEP(bUb2, EVENT_ID2, EVENT_ID6, outUb2, EVENT_ID2, EVENT_ID2, false);
    INVROW4K_PROLOG_STEP(bUb3, EVENT_ID3, EVENT_ID3, outUb0, EVENT_ID0, EVENT_ID0, true);

    for (uint32_t iter = 0U; iter < steady; ++iter) {
        INVROW4K_STEADY_STEP(bUb0, EVENT_ID0, EVENT_ID0, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_STEADY_STEP(bUb1, EVENT_ID1, EVENT_ID1, outUb2, EVENT_ID2, EVENT_ID2);
        INVROW4K_STEADY_STEP(bUb2, EVENT_ID2, EVENT_ID6, outUb0, EVENT_ID0, EVENT_ID0);
        INVROW4K_STEADY_STEP(bUb3, EVENT_ID3, EVENT_ID3, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_STEADY_STEP(bUb0, EVENT_ID0, EVENT_ID0, outUb2, EVENT_ID2, EVENT_ID2);
        INVROW4K_STEADY_STEP(bUb1, EVENT_ID1, EVENT_ID1, outUb0, EVENT_ID0, EVENT_ID0);
        INVROW4K_STEADY_STEP(bUb2, EVENT_ID2, EVENT_ID6, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_STEADY_STEP(bUb3, EVENT_ID3, EVENT_ID3, outUb2, EVENT_ID2, EVENT_ID2);
        INVROW4K_STEADY_STEP(bUb0, EVENT_ID0, EVENT_ID0, outUb0, EVENT_ID0, EVENT_ID0);
        INVROW4K_STEADY_STEP(bUb1, EVENT_ID1, EVENT_ID1, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_STEADY_STEP(bUb2, EVENT_ID2, EVENT_ID6, outUb2, EVENT_ID2, EVENT_ID2);
        INVROW4K_STEADY_STEP(bUb3, EVENT_ID3, EVENT_ID3, outUb0, EVENT_ID0, EVENT_ID0);
    }

    const bool fastTail = (tailCnt > 0U && tailCnt <= 3U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    vdiv(outUb1, aRow, bUb0, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb1 + 4096U, aRow, bUb0 + 4096U, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb1 + 8192U, aRow, bUb0 + 8192U, 32, 1, 1, 1, 8, 8, 8);
    if (fastTail) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_ubuf(bUb0, bTail, 0, 1, static_cast<uint16_t>(tailCnt * 256U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(oCur, outUb1, 0, 1, 768, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    oCur += stepElems;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    vdiv(outUb2, aRow, bUb1, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb2 + 4096U, aRow, bUb1 + 4096U, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb2 + 8192U, aRow, bUb1 + 8192U, 32, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(oCur, outUb2, 0, 1, 768, 0, 0);
    if (fastTail) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    oCur += stepElems;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    vdiv(outUb0, aRow, bUb2, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb0 + 4096U, aRow, bUb2 + 4096U, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb0 + 8192U, aRow, bUb2 + 8192U, 32, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(oCur, outUb0, 0, 1, 768, 0, 0);
    oCur += stepElems;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    vdiv(outUb1, aRow, bUb3, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb1 + 4096U, aRow, bUb3 + 4096U, 32, 1, 1, 1, 8, 8, 8);
    vdiv(outUb1 + 8192U, aRow, bUb3 + 8192U, 32, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(oCur, outUb1, 0, 1, 768, 0, 0);

    if (fastTail) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        vdiv(outUb2, aRow, bUb0, 32, 1, 1, 1, 8, 8, 8);
        if (tailCnt >= 2U) vdiv(outUb2 + 4096U, aRow, bUb0 + 4096U, 32, 1, 1, 1, 8, 8, 8);
        if (tailCnt == 3U) vdiv(outUb2 + 8192U, aRow, bUb0 + 8192U, 32, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(oTail, outUb2, 0, 1, static_cast<uint16_t>(tailCnt * 256U), 0, 0);
    } else if (__builtin_expect(tailCnt > 3U, 0)) {
        pipe_barrier(PIPE_MTE3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        for (uint32_t tr = 0U; tr < tailCnt; tr += 3U) {
            const uint32_t tc = (tailCnt - tr < 3U) ? (tailCnt - tr) : 3U;
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            copy_gm_to_ubuf(bUb0, bTail + static_cast<uint64_t>(tr) * 4096ULL, 0, 1, static_cast<uint16_t>(tc * 256U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            for (uint32_t rr = 0U; rr < tc; ++rr) vdiv(outUb0 + rr * 4096U, aRow, bUb0 + rr * 4096U, 32, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            copy_ubuf_to_gm(oTail + static_cast<uint64_t>(tr) * 4096ULL, outUb0, 0, 1, static_cast<uint16_t>(tc * 256U), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
    }
    pipe_barrier(PIPE_MTE3);
}
#undef INVROW4K_STEADY_STEP
#undef INVROW4K_PROLOG_STEP

#if CD_IS_FP32
// ============================================================================
// SHAPE-CLASS FAST PATH 33: FP32 ROW_BCAST cols==512, rows in [256, 1024]
// ============================================================================
__aicore__ inline void FastRow512Fp32(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *aUb    = reinterpret_cast<__ubuf__ float *>(0U);      // 52KB (26 rows, L0 BG0)
    __ubuf__ float *bUb    = reinterpret_cast<__ubuf__ float *>(65536U);  // 2KB L1 BG0
    __ubuf__ float *invRow = reinterpret_cast<__ubuf__ float *>(67840U);  // 2KB L1 BG1
    __ubuf__ float *oneF32 = reinterpret_cast<__ubuf__ float *>(70144U);  // 2KB L1
    __ubuf__ float *absF32 = reinterpret_cast<__ubuf__ float *>(72192U);  // 2KB L1
    __ubuf__ float *invAbs = reinterpret_cast<__ubuf__ float *>(74240U);  // 2KB L1
    __ubuf__ float *minTmp = reinterpret_cast<__ubuf__ float *>(76288U);  // 512B L1
    __ubuf__ float *outUb  = reinterpret_cast<__ubuf__ float *>(131072U); // 52KB (26 rows, L2 BG0)

    copy_gm_to_ubuf(bUb, reinterpret_cast<__gm__ float *>(divisor), 0, 1, 64, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t baseR = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remR  = static_cast<uint32_t>((pk >> 32U) & 0xFFFFU);
    const uint32_t rowStart = core * baseR + ((core < remR) ? core : remR);
    const uint32_t numRows  = baseR + ((core < remR) ? 1U : 0U);
    __gm__ float *aGm = reinterpret_cast<__gm__ float *>(dividend) + static_cast<uint64_t>(rowStart) * 512U;
    __gm__ float *oGm = reinterpret_cast<__gm__ float *>(out)      + static_cast<uint64_t>(rowStart) * 512U;

    if (__builtin_expect(numRows <= 26U, 1)) {
        const uint32_t t1 = (numRows > 18U) ? 10U : (numRows - 4U);
        const uint32_t t2 = numRows - 4U - t1;
        copy_gm_to_ubuf(aUb, aGm, 0, 1, 4U * 64U, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        copy_gm_to_ubuf(aUb + 4U * 512U, aGm + 4U * 512U, 0, 1, static_cast<uint16_t>(t1 * 64U), 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (__builtin_expect(t2 > 0U, 1)) {
            copy_gm_to_ubuf(aUb + (4U + t1) * 512U, aGm + (4U + t1) * 512U, 0, 1, static_cast<uint16_t>(t2 * 64U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        }
        ICachePreLoad(4);
        InitSocState();
        vector_dup(oneF32, 1.0f, 8, 1, 1, 8, 0);
        pipe_barrier(PIPE_V); // Order vector_dup(oneF32) before vdiv!
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vdiv(invRow, oneF32, bUb, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
#pragma unroll
        for (uint32_t j = 0U; j < 8U; ++j)
            vmul(outUb + j * 64U, aUb + j * 64U, invRow + j * 64U, 4, 1, 1, 1, 64, 64, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(oGm, outUb, 0, 1, 4U * 64U, 0, 0);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
#pragma unroll
        for (uint32_t j = 0U; j < 8U; ++j)
            vmul(outUb + 4U * 512U + j * 64U, aUb + 4U * 512U + j * 64U, invRow + j * 64U,
                 static_cast<uint8_t>(t1), 1, 1, 1, 64, 64, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        copy_ubuf_to_gm(oGm + 4U * 512U, outUb + 4U * 512U, 0, 1, static_cast<uint16_t>(t1 * 64U), 0, 0);

        if (__builtin_expect(t2 > 0U, 1)) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
#pragma unroll
            for (uint32_t j = 0U; j < 8U; ++j)
                vmul(outUb + (4U + t1) * 512U + j * 64U, aUb + (4U + t1) * 512U + j * 64U, invRow + j * 64U,
                     static_cast<uint8_t>(t2), 1, 1, 1, 64, 64, 0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            copy_ubuf_to_gm(oGm + (4U + t1) * 512U, outUb + (4U + t1) * 512U, 0, 1, static_cast<uint16_t>(t2 * 64U), 0, 0);
        }

        vabs(absF32, bUb, 8, 1, 1, 8, 8);
        vabs(invAbs, invRow, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmin(absF32, absF32, invAbs, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vcmin(minTmp, absF32, 8, 1, 1, 8, Order_t::VALUE_INDEX); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0x5555ULL);
        vcmin(minTmp + 16U, minTmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        if (__builtin_expect(minTmp[16U] < 1.0e-30f, 0)) {
            pipe_barrier(PIPE_MTE3);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            vadds(invRow, bUb, 0.0f, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            for (uint32_t j = 0U; j < 8U; ++j)
                vdiv(outUb + j * 64U, aUb + j * 64U, invRow + j * 64U, static_cast<uint8_t>(numRows), 1, 1, 1, 64, 64, 0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oGm, outUb, 0, 1, static_cast<uint16_t>(numRows * 64U), 0, 0);
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    InitSocState();
    vector_dup(oneF32, 1.0f, 8, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vdiv(invRow, oneF32, bUb, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vabs(absF32, bUb, 8, 1, 1, 8, 8);
    vabs(invAbs, invRow, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmin(absF32, absF32, invAbs, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vcmin(minTmp, absF32, 8, 1, 1, 8, Order_t::VALUE_INDEX); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x5555ULL);
    vcmin(minTmp + 16U, minTmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const bool safe = (minTmp[16U] >= 1.0e-30f);
    if (!safe) { vadds(invRow, bUb, 0.0f, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    for (uint32_t rOff = 0U; rOff < numRows; rOff += 26U) {
        const uint32_t c = (numRows - rOff < 26U) ? (numRows - rOff) : 26U;
        copy_gm_to_ubuf(aUb, aGm + rOff * 512U, 0, 1, static_cast<uint16_t>(c * 64U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        for (uint32_t j = 0U; j < 8U; ++j) {
            if (safe) vmul(outUb + j * 64U, aUb + j * 64U, invRow + j * 64U, static_cast<uint8_t>(c), 1, 1, 1, 64, 64, 0);
            else      vdiv(outUb + j * 64U, aUb + j * 64U, invRow + j * 64U, static_cast<uint8_t>(c), 1, 1, 1, 64, 64, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(oGm + rOff * 512U, outUb, 0, 1, static_cast<uint16_t>(c * 64U), 0, 0);
        if (rOff + 26U < numRows) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 34: FP32 OUTER [1,1024]/[R,1], R in [512, 2048]
//   Static 2-buffer ping-pong (ZERO runtime event_t switch!), Cycle-0 bPref+aUb, ~2.0KB, 100% LEAF!
// ============================================================================
#define OUTER1K_F32_EMIT(OUT_B, EV, GM_DST, B_PTR, CNT, DO_WAIT) \
    do { \
        if (DO_WAIT) wait_flag(PIPE_MTE3, PIPE_V, EV); \
        _Pragma("clang loop unroll(disable)") \
        for (uint32_t j = 0U; j < 16U; ++j) { \
            vmul((OUT_B) + j * 64U, aUb + j * 64U, (B_PTR), static_cast<uint8_t>(CNT), 1, 1, 0, 128, 0, 1); \
        } \
        set_flag(PIPE_V, PIPE_MTE3, EV); wait_flag(PIPE_V, PIPE_MTE3, EV); \
        copy_ubuf_to_gm((GM_DST), (OUT_B), 0, 1, static_cast<uint16_t>((CNT) * 128U), 0, 0); \
        set_flag(PIPE_MTE3, PIPE_V, EV); \
    } while (0)

__aicore__ inline void FastOuter1KFp32(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *aUb     = reinterpret_cast<__ubuf__ float *>(0U);       // 4KB L0 BG0
    __ubuf__ float *bUb     = reinterpret_cast<__ubuf__ float *>(4096U);    // 256B (64 f32)
    __ubuf__ float *bUb2    = reinterpret_cast<__ubuf__ float *>(4352U);    // 256B
    __ubuf__ float *oneF32  = reinterpret_cast<__ubuf__ float *>(4608U);    // 256B
    __ubuf__ float *invF32  = reinterpret_cast<__ubuf__ float *>(4864U);    // 256B
    __ubuf__ float *invF32_2= reinterpret_cast<__ubuf__ float *>(5120U);    // 256B
    __ubuf__ float *absF32  = reinterpret_cast<__ubuf__ float *>(5376U);    // 512B
    __ubuf__ float *invAbs  = reinterpret_cast<__ubuf__ float *>(5888U);    // 512B
    __ubuf__ float *minTmp  = reinterpret_cast<__ubuf__ float *>(6400U);    // 512B
    __ubuf__ float *brcbUb  = reinterpret_cast<__ubuf__ float *>(6912U);    // 2KB (64*32B)
    __ubuf__ float *brcbUb2 = reinterpret_cast<__ubuf__ float *>(8960U);    // 2KB
    __ubuf__ float *outUb0  = reinterpret_cast<__ubuf__ float *>(65536U + 256U);  // 32KB (8 rows) L1 BG1
    __ubuf__ float *outUb1  = reinterpret_cast<__ubuf__ float *>(131072U + 256U); // 32KB (8 rows) L2 BG1

    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t pStart = core * 25U;
    const uint32_t aP = pStart & ~7U;
    const uint32_t sP = pStart - aP;
    const uint32_t eP = sP + 25U;
    const uint16_t bBlksP = static_cast<uint16_t>((eP * 4U + 31U) / 32U);

    __gm__ float *bGmAll = reinterpret_cast<__gm__ float *>(divisor);
    __gm__ float *oGmAll = reinterpret_cast<__gm__ float *>(out);
    __gm__ float *oPref  = oGmAll + static_cast<uint64_t>(pStart) * 1024U;

    copy_gm_to_ubuf(bUb, bGmAll + aP, 0, 1, bBlksP, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(aUb, reinterpret_cast<__gm__ float *>(dividend), 0, 1, 128, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ICachePreLoad(4);
    InitSocState();
    vector_dup(oneF32, 1.0f, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vdiv(invF32, oneF32, bUb, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcbUb), reinterpret_cast<__ubuf__ uint32_t *>(invF32), 1, 8,
          static_cast<uint8_t>((eP + 7U) / 8U));

    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t baseS = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remS  = static_cast<uint32_t>((pk >> 32U) & 0xFFFFU);
    const uint32_t sufStart = 500U + core * baseS + ((core < remS) ? core : remS);
    const uint32_t sufRows  = baseS + ((core < remS) ? 1U : 0U);
    const uint32_t aS = sufStart & ~7U;
    const uint32_t sS = sufStart - aS;
    const uint32_t eS = sS + sufRows;
    const bool singleSuf = (sufRows <= 56U && eS <= 64U);
    if (__builtin_expect(singleSuf && sufRows > 0U, 1)) {
        const uint16_t bBlksS = static_cast<uint16_t>((eS * 4U + 31U) / 32U);
        copy_gm_to_ubuf(bUb2, bGmAll + aS, 0, 1, bBlksS, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_V);

    // Compact 2-iter static ping-pong prefix (25 = (4+8) + (8+5)) — < 2KB I-cache, ZERO runtime event switch!
    __ubuf__ float *bBaseP = brcbUb + sP * 8U;
    for (uint32_t pIter = 0U; pIter < 2U; ++pIter) {
        const uint32_t p0 = (pIter == 0U) ? 0U : 12U;
        const uint32_t c0 = (pIter == 0U) ? 4U : 8U;
        const uint32_t p1 = (pIter == 0U) ? 4U : 20U;
        const uint32_t c1 = (pIter == 0U) ? 8U : 5U;
        OUTER1K_F32_EMIT(outUb0, EVENT_ID0, oPref + p0 * 1024U, bBaseP + p0 * 8U, c0, pIter != 0U);
        OUTER1K_F32_EMIT(outUb1, EVENT_ID1, oPref + p1 * 1024U, bBaseP + p1 * 8U, c1, pIter != 0U);
    }
    // Both EVENT_ID0 and EVENT_ID1 now have exactly 1 pending MTE3->V flag!

    if (__builtin_expect(singleSuf, 1)) {
        if (sufRows > 0U) {
            __gm__ float *oSuf = oGmAll + static_cast<uint64_t>(sufStart) * 1024U;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            vdiv(invF32_2, oneF32, bUb2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcbUb2), reinterpret_cast<__ubuf__ uint32_t *>(invF32_2), 1, 8,
                  static_cast<uint8_t>((eS + 7U) / 8U));
            pipe_barrier(PIPE_V);
            __ubuf__ float *bBaseS = brcbUb2 + sS * 8U;
            uint32_t r = 0U;
            while (r < sufRows) {
                const uint32_t c0 = (sufRows - r < 8U) ? (sufRows - r) : 8U;
                OUTER1K_F32_EMIT(outUb0, EVENT_ID0, oSuf + r * 1024U, bBaseS + r * 8U, c0, true);
                r += c0;
                if (r >= sufRows) break;
                const uint32_t c1 = (sufRows - r < 8U) ? (sufRows - r) : 8U;
                OUTER1K_F32_EMIT(outUb1, EVENT_ID1, oSuf + r * 1024U, bBaseS + r * 8U, c1, true);
                r += c1;
            }
        }
        vabs(absF32, bUb, 1, 1, 1, 8, 8);
        vabs(invAbs, invF32, 1, 1, 1, 8, 8);
        if (sufRows > 0U) {
            vabs(absF32 + 64U, bUb2, 1, 1, 1, 8, 8);
            vabs(invAbs + 64U, invF32_2, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vmin(absF32, absF32, invAbs, (sufRows > 0U) ? 2U : 1U, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ((1ULL << eP) - 1ULL) & (~0ULL << sP));
        vcmin(minTmp, absF32, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        if (sufRows > 0U) {
            set_vector_mask(0ULL, (eS == 64U) ? (~0ULL << sS) : (((1ULL << eS) - 1ULL) & (~0ULL << sS)));
            vcmin(minTmp + 2U, absF32 + 64U, 1, 1, 1, 8, Order_t::VALUE_INDEX);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        const bool badS = (sufRows > 0U && minTmp[2] < 1.0e-30f);
        if (__builtin_expect(minTmp[0] < 1.0e-30f || badS, 0)) {
            pipe_barrier(PIPE_MTE3);
            for (uint32_t pass = 0U; pass < ((sufRows > 0U) ? 2U : 1U); ++pass) {
                __ubuf__ float *bSrc = (pass == 0U) ? bUb : bUb2;
                const uint32_t sX = (pass == 0U) ? sP : sS;
                const uint32_t eX = (pass == 0U) ? eP : eS;
                const uint32_t nX = (pass == 0U) ? 25U : sufRows;
                __gm__ float *oX  = (pass == 0U) ? oPref : (oGmAll + static_cast<uint64_t>(sufStart) * 1024U);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcbUb), reinterpret_cast<__ubuf__ uint32_t *>(bSrc), 1, 8, static_cast<uint8_t>((eX + 7U) / 8U));
                pipe_barrier(PIPE_V);
                for (uint32_t r = 0U; r < nX; r += 8U) {
                    const uint32_t c = (nX - r < 8U) ? (nX - r) : 8U;
                    #pragma clang loop unroll(disable)
                    for (uint32_t j = 0U; j < 16U; ++j)
                        vdiv(outUb0 + j * 64U, aUb + j * 64U, brcbUb + (sX + r) * 8U, static_cast<uint8_t>(c), 1, 1, 0, 128, 0, 1);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    copy_ubuf_to_gm(oX + r * 1024U, outUb0, 0, 1, static_cast<uint16_t>(c * 128U), 0, 0);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                }
            }
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Cold multi-chunk suffix for R > 1600
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
    vabs(absF32, bUb, 1, 1, 1, 8, 8); vabs(invAbs, invF32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmin(absF32, absF32, invAbs, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ((1ULL << eP) - 1ULL) & (~0ULL << sP));
    vcmin(minTmp, absF32, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(minTmp[0] < 1.0e-30f, 0)) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcbUb), reinterpret_cast<__ubuf__ uint32_t *>(bUb), 1, 8, static_cast<uint8_t>((eP + 7U) / 8U));
        pipe_barrier(PIPE_V);
        for (uint32_t r = 0U; r < 25U; r += 8U) {
            const uint32_t c = (25U - r < 8U) ? (25U - r) : 8U;
            #pragma clang loop unroll(disable)
            for (uint32_t j = 0U; j < 16U; ++j) vdiv(outUb0 + j * 64U, aUb + j * 64U, bBaseP + r * 8U, static_cast<uint8_t>(c), 1, 1, 0, 128, 0, 1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oPref + r * 1024U, outUb0, 0, 1, static_cast<uint16_t>(c * 128U), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    for (uint32_t cOff = 0U; cOff < sufRows; cOff += 56U) {
        const uint32_t r0 = sufStart + cOff;
        const uint32_t cnt = (sufRows - cOff < 56U) ? (sufRows - cOff) : 56U;
        const uint32_t a0 = r0 & ~7U;
        const uint32_t s0 = r0 - a0;
        const uint32_t e0 = s0 + cnt;
        __gm__ float *oGm = oGmAll + static_cast<uint64_t>(r0) * 1024U;
        copy_gm_to_ubuf(bUb, bGmAll + a0, 0, 1, static_cast<uint16_t>((e0 * 4U + 31U) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcbUb), reinterpret_cast<__ubuf__ uint32_t *>(bUb), 1, 8, static_cast<uint8_t>((e0 + 7U) / 8U));
        pipe_barrier(PIPE_V);
        __ubuf__ float *bBase = brcbUb + s0 * 8U;
        for (uint32_t r = 0U; r < cnt; r += 8U) {
            const uint32_t c = (cnt - r < 8U) ? (cnt - r) : 8U;
            #pragma clang loop unroll(disable)
            for (uint32_t j = 0U; j < 16U; ++j) vdiv(outUb0 + j * 64U, aUb + j * 64U, bBase + r * 8U, static_cast<uint8_t>(c), 1, 1, 0, 128, 0, 1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oGm + r * 1024U, outUb0, 0, 1, static_cast<uint16_t>(c * 128U), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    pipe_barrier(PIPE_MTE3);
}
#undef OUTER1K_F32_EMIT

// ============================================================================
// SHAPE-CLASS FAST PATH 35: FP32 ROW_BCAST cols==2048, rows in [1024, 4096]
//   Contiguous 24KB (3 rows/wave) 4-in-3-out ring -> ZERO 11us core skew, -61w!
// ============================================================================
#define ROW2K_F32_C24_STEP(IN_B, M2V, V2M, OUT_B, V2M3, M32V) \
    { \
        if (r >= myRows) break; \
        const uint32_t rc = (myRows - r < 3U) ? (myRows - r) : 3U; \
        wait_flag(PIPE_MTE2, PIPE_V, M2V); \
        if (r >= 9U) wait_flag(PIPE_MTE3, PIPE_V, M32V); \
        vmul(OUT_B, IN_B, invRow, 32, 1, 1, 1, 8, 8, 8); \
        if (__builtin_expect(rc >= 2U, 1)) vmul(OUT_B + 2048U, IN_B + 2048U, invRow, 32, 1, 1, 1, 8, 8, 8); \
        if (__builtin_expect(rc == 3U, 1)) vmul(OUT_B + 4096U, IN_B + 4096U, invRow, 32, 1, 1, 1, 8, 8, 8); \
        if (r + 12U < myRows) { \
            const uint32_t nc = (myRows - (r + 12U) < 3U) ? (myRows - (r + 12U)) : 3U; \
            set_flag(PIPE_V, PIPE_MTE2, V2M); wait_flag(PIPE_V, PIPE_MTE2, V2M); \
            copy_gm_to_ubuf(IN_B, aGm + static_cast<uint64_t>(r + 12U) * 2048ULL, 0, 1, static_cast<uint16_t>(nc * 256U), 0, 0); \
            set_flag(PIPE_MTE2, PIPE_V, M2V); \
        } \
        set_flag(PIPE_V, PIPE_MTE3, V2M3); wait_flag(PIPE_V, PIPE_MTE3, V2M3); \
        copy_ubuf_to_gm(oGm + static_cast<uint64_t>(r) * 2048ULL, OUT_B, 0, 1, static_cast<uint16_t>(rc * 256U), 0, 0); \
        if (r + 9U < myRows) set_flag(PIPE_MTE3, PIPE_V, M32V); \
        r += 3U; \
    }

__aicore__ inline void FastRow2KFp32(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *inUb0  = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *inUb1  = reinterpret_cast<__ubuf__ float *>(24576U);
    __ubuf__ float *inUb2  = reinterpret_cast<__ubuf__ float *>(49152U);
    __ubuf__ float *inUb3  = reinterpret_cast<__ubuf__ float *>(73728U);
    __ubuf__ float *invRow = reinterpret_cast<__ubuf__ float *>(98304U + 256U);
    __ubuf__ float *outUb0 = reinterpret_cast<__ubuf__ float *>(107520U);
    __ubuf__ float *outUb1 = reinterpret_cast<__ubuf__ float *>(132096U);
    __ubuf__ float *outUb2 = reinterpret_cast<__ubuf__ float *>(156672U);
    __ubuf__ float *bUb    = reinterpret_cast<__ubuf__ float *>(181248U);
    __ubuf__ float *minTmp = reinterpret_cast<__ubuf__ float *>(189440U);
    __ubuf__ float *oneF32 = reinterpret_cast<__ubuf__ float *>(132096U);

    copy_gm_to_ubuf(bUb, reinterpret_cast<__gm__ float *>(divisor), 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t core  = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t baseR = static_cast<uint32_t>(pk & 0xFFFFU);
    const uint32_t remR  = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t r0     = core * baseR + ((core < remR) ? core : remR);
    const uint32_t myRows = baseR + ((core < remR) ? 1U : 0U);
    __gm__ float *aGm = reinterpret_cast<__gm__ float *>(dividend) + static_cast<uint64_t>(r0) * 2048ULL;
    __gm__ float *oGm = reinterpret_cast<__gm__ float *>(out)      + static_cast<uint64_t>(r0) * 2048ULL;

    copy_gm_to_ubuf(inUb0, aGm,               0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(inUb1, aGm + 3U * 2048U,  0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(inUb2, aGm + 6U * 2048U,  0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(inUb3, aGm + 9U * 2048U,  0, 1, 768, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    ICachePreLoad(4);
    InitSocState();
    vector_dup(oneF32, 1.0f, 32, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    vdiv(invRow, oneF32, bUb, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    uint32_t r = 0U;
    while (r < myRows) {
        ROW2K_F32_C24_STEP(inUb0, EVENT_ID0, EVENT_ID0, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_F32_C24_STEP(inUb1, EVENT_ID1, EVENT_ID1, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_F32_C24_STEP(inUb2, EVENT_ID2, EVENT_ID6, outUb2, EVENT_ID2, EVENT_ID2);
        ROW2K_F32_C24_STEP(inUb3, EVENT_ID3, EVENT_ID3, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_F32_C24_STEP(inUb0, EVENT_ID0, EVENT_ID0, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_F32_C24_STEP(inUb1, EVENT_ID1, EVENT_ID1, outUb2, EVENT_ID2, EVENT_ID2);
        ROW2K_F32_C24_STEP(inUb2, EVENT_ID2, EVENT_ID6, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_F32_C24_STEP(inUb3, EVENT_ID3, EVENT_ID3, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_F32_C24_STEP(inUb0, EVENT_ID0, EVENT_ID0, outUb2, EVENT_ID2, EVENT_ID2);
        ROW2K_F32_C24_STEP(inUb1, EVENT_ID1, EVENT_ID1, outUb0, EVENT_ID0, EVENT_ID0);
        ROW2K_F32_C24_STEP(inUb2, EVENT_ID2, EVENT_ID6, outUb1, EVENT_ID1, EVENT_ID1);
        ROW2K_F32_C24_STEP(inUb3, EVENT_ID3, EVENT_ID3, outUb2, EVENT_ID2, EVENT_ID2);
    }

    pipe_barrier(PIPE_V);
    __ubuf__ float *absF32 = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *invAbs = reinterpret_cast<__ubuf__ float *>(8192U);
    vabs(absF32, bUb, 32, 1, 1, 8, 8);
    vabs(invAbs, invRow, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vmin(absF32, absF32, invAbs, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vcmin(minTmp, absF32, 32, 1, 1, 8, Order_t::VALUE_INDEX); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x5555555555555555ULL);
    vcmin(minTmp + 64U, minTmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (__builtin_expect(minTmp[64U] < 1.0e-30f, 0)) {
        pipe_barrier(PIPE_MTE3);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        for (uint32_t rr = 0U; rr < myRows; rr += 3U) {
            const uint32_t cw = (myRows - rr < 3U) ? (myRows - rr) : 3U;
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(inUb0, aGm + static_cast<uint64_t>(rr) * 2048ULL, 0, 1, static_cast<uint16_t>(cw * 256U), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            for (uint32_t k = 0U; k < cw; ++k) vdiv(outUb0 + k * 2048U, inUb0 + k * 2048U, bUb, 32, 1, 1, 1, 8, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oGm + static_cast<uint64_t>(rr) * 2048ULL, outUb0, 0, 1, static_cast<uint16_t>(cw * 256U), 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}
#undef ROW2K_F32_C24_STEP

// ============================================================================
// SHAPE-CLASS FAST PATH 36: FP32 INV_ROW [1,4096]/[R,4096], R in [2048, 8192], R%4==0
// ============================================================================
#define INVROW4K_F32_STEP(IN_B, M2V, V2M, OUT_B, V2M3, M32V) \
    { \
        if (w >= loopW) break; \
        wait_flag(PIPE_MTE2, PIPE_V, M2V); \
        if (w >= 3U) wait_flag(PIPE_MTE3, PIPE_V, M32V); \
        vdiv(OUT_B, aRow, IN_B, 64, 1, 1, 1, 8, 8, 8); \
        if (w + 4U < loopW) { \
            set_flag(PIPE_V, PIPE_MTE2, V2M); \
            wait_flag(PIPE_V, PIPE_MTE2, V2M); \
            copy_gm_to_ubuf(IN_B, (w + 4U < fullW) ? bNxt : bTail, 0, 1, 512U, 0, 0); \
            set_flag(PIPE_MTE2, PIPE_V, M2V); \
            bNxt += stepElems; \
        } \
        set_flag(PIPE_V, PIPE_MTE3, V2M3); \
        wait_flag(PIPE_V, PIPE_MTE3, V2M3); \
        copy_ubuf_to_gm((w < fullW) ? oCur : oTail, OUT_B, 0, 1, 512U, 0, 0); \
        if (w + 3U < loopW) set_flag(PIPE_MTE3, PIPE_V, M32V); \
        oCur += stepElems; \
        ++w; \
    }

__aicore__ inline void FastInvRow4KFp32(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *bUb0   = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *bUb1   = reinterpret_cast<__ubuf__ float *>(16384U);
    __ubuf__ float *bUb2   = reinterpret_cast<__ubuf__ float *>(32768U);
    __ubuf__ float *bUb3   = reinterpret_cast<__ubuf__ float *>(49152U);
    __ubuf__ float *aRow   = reinterpret_cast<__ubuf__ float *>(65536U + 256U);
    __ubuf__ float *outUb0 = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *outUb1 = reinterpret_cast<__ubuf__ float *>(147456U);
    __ubuf__ float *outUb2 = reinterpret_cast<__ubuf__ float *>(163840U);

    copy_gm_to_ubuf(aRow, reinterpret_cast<__gm__ float *>(dividend), 0, 1, 512, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);

    const uint32_t core   = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t group  = core / 5U;
    const uint32_t lane   = core % 5U;
    const bool rev        = ((group & 1U) != 0U);
    const uint32_t lOrd   = rev ? (4U - lane) : lane;
    const int64_t  stepElems = rev ? (-5LL * 4096LL) : (5LL * 4096LL);

    const uint32_t gRows  = static_cast<uint32_t>(pk & 0xFFFFU);
    const uint32_t fullW  = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remR   = static_cast<uint32_t>((pk >> 32U) & 0xFFU);
    const uint32_t gFirst = gRows * group;
    const uint64_t startElem = static_cast<uint64_t>(gFirst + (rev ? (fullW - 1U) : 0U) * 5U + lOrd) * 4096ULL;
    const uint64_t tailElem  = static_cast<uint64_t>(gFirst + fullW * 5U + lane) * 4096ULL;

    __gm__ float *bGm  = reinterpret_cast<__gm__ float *>(divisor);
    __gm__ float *bGmS = ((pk & (1ULL << 40U)) != 0ULL) ? MaybeBypassL2<float>(bGm, true) : bGm;
    __gm__ float *oGm  = reinterpret_cast<__gm__ float *>(out);
    __gm__ float *b0   = bGmS + startElem;
    __gm__ float *bTail = bGmS + tailElem;
    __gm__ float *oTail = oGm  + tailElem;
    const uint32_t loopW = fullW + ((lane < remR) ? 1U : 0U);

    copy_gm_to_ubuf(bUb0, b0, 0, 1, 512, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(bUb1, b0 + stepElems, 0, 1, 512, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(bUb2, b0 + 2LL * stepElems, 0, 1, 512, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    copy_gm_to_ubuf(bUb3, b0 + 3LL * stepElems, 0, 1, 512, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    ICachePreLoad(4);
    InitSocState();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    __gm__ float *oCur = oGm + startElem;
    __gm__ float *bNxt = b0 + 4LL * stepElems;
    uint32_t w = 0U;
    while (w < loopW) {
        INVROW4K_F32_STEP(bUb0, EVENT_ID0, EVENT_ID0, outUb0, EVENT_ID0, EVENT_ID0);
        INVROW4K_F32_STEP(bUb1, EVENT_ID1, EVENT_ID1, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_F32_STEP(bUb2, EVENT_ID2, EVENT_ID6, outUb2, EVENT_ID2, EVENT_ID2);
        INVROW4K_F32_STEP(bUb3, EVENT_ID3, EVENT_ID3, outUb0, EVENT_ID0, EVENT_ID0);
        INVROW4K_F32_STEP(bUb0, EVENT_ID0, EVENT_ID0, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_F32_STEP(bUb1, EVENT_ID1, EVENT_ID1, outUb2, EVENT_ID2, EVENT_ID2);
        INVROW4K_F32_STEP(bUb2, EVENT_ID2, EVENT_ID6, outUb0, EVENT_ID0, EVENT_ID0);
        INVROW4K_F32_STEP(bUb3, EVENT_ID3, EVENT_ID3, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_F32_STEP(bUb0, EVENT_ID0, EVENT_ID0, outUb2, EVENT_ID2, EVENT_ID2);
        INVROW4K_F32_STEP(bUb1, EVENT_ID1, EVENT_ID1, outUb0, EVENT_ID0, EVENT_ID0);
        INVROW4K_F32_STEP(bUb2, EVENT_ID2, EVENT_ID6, outUb1, EVENT_ID1, EVENT_ID1);
        INVROW4K_F32_STEP(bUb3, EVENT_ID3, EVENT_ID3, outUb2, EVENT_ID2, EVENT_ID2);
    }
    pipe_barrier(PIPE_MTE3);
}
#undef INVROW4K_F32_STEP
#endif

// ============================================================================
// HIGH-THROUGHPUT GENERAL & MICRO ENGINES (FP16, FP32, COMPLEX64)
// - Raw copy_gm_to_ubuf / copy_gm_to_ubuf_align_b16/b32 (zero GlobalTensor overhead)
// - Bank-conflict-free scatter_vnchwconv_b32 deinterleave/interleave (ZERO scalar table)
// - 1-vdiv + vmla complex64 division with 1-cyc/rep vcmin shadow Smith underflow guard
// - Precomputed broadcast reciprocals (ZERO vdiv per row for [R,C]/[1,C], [R,C]/[R,1], [1,C]/[R,1], [R,1]/[1,C])
// - Overlapped 2D prologue & early MTE2 release + 1-pass micro col_bcast
// ============================================================================

template <typename T>
__aicore__ inline void InitMovPadOne() {
    if constexpr (sizeof(T) == 2U) {
        set_mov_pad_val(static_cast<uint64_t>(0x3C00U)); // half 1.0
    } else {
        set_mov_pad_val(static_cast<uint64_t>(0x3F800000U)); // float 1.0f
    }
}

__aicore__ inline uint32_t GcdPow2K(uint32_t val, uint32_t pow2) {
    uint32_t g = pow2;
    while ((val & 1U) == 0U && g > 1U) {
        val >>= 1U;
        g >>= 1U;
    }
    return pow2 / g;
}

template <typename T>
__aicore__ inline void LoadRowsReal(__ubuf__ T *dstUb, __gm__ T *srcGm, uint64_t gmElemOff,
                                    uint32_t numRows, uint32_t rowElems, uint32_t gmStrideElems = 0U) {
    const uint32_t rowBytes = rowElems * static_cast<uint32_t>(sizeof(T));
    if ((rowBytes & 31U) == 0U) {
        if (numRows == 1U || gmStrideElems == 0U) {
            copy_gm_to_ubuf(dstUb, srcGm + gmElemOff, 0, 1, static_cast<uint16_t>((numRows * rowBytes) / 32U), 0, 0);
            return;
        }
        const uint32_t srcStrideB = gmStrideElems * static_cast<uint32_t>(sizeof(T));
        if ((srcStrideB & 31U) == 0U && (srcStrideB / 32U) <= 65535U) {
            copy_gm_to_ubuf(dstUb, srcGm + gmElemOff, 0, static_cast<uint16_t>(numRows),
                            static_cast<uint16_t>(rowBytes / 32U), static_cast<uint16_t>(srcStrideB / 32U), 0);
            return;
        }
    }
    const uint8_t rightPad = static_cast<uint8_t>(((32U - (rowBytes & 31U)) & 31U) / static_cast<uint32_t>(sizeof(T)));
    const uint32_t srcStrideB = gmStrideElems * static_cast<uint32_t>(sizeof(T));
    if constexpr (sizeof(T) == 2U) {
        copy_gm_to_ubuf_align_b16(dstUb, srcGm + gmElemOff, 0, static_cast<uint16_t>(numRows), rowBytes,
                                  0, rightPad, srcStrideB, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dstUb, srcGm + gmElemOff, 0, static_cast<uint16_t>(numRows), rowBytes,
                                  0, rightPad, srcStrideB, 0);
    }
}

template <typename T>
__aicore__ inline void StoreRowsReal(__gm__ T *dstGm, uint64_t gmElemOff, __ubuf__ T *srcUb,
                                     uint32_t numRows, uint32_t rowElems, uint32_t gmStrideElems = 0U) {
    const uint32_t rowBytes = rowElems * static_cast<uint32_t>(sizeof(T));
    if ((rowBytes & 31U) == 0U) {
        if (numRows == 1U || gmStrideElems == 0U) {
            copy_ubuf_to_gm(dstGm + gmElemOff, srcUb, 0, 1, static_cast<uint16_t>((numRows * rowBytes) / 32U), 0, 0);
            return;
        }
        const uint32_t dstStrideB = gmStrideElems * static_cast<uint32_t>(sizeof(T));
        if ((dstStrideB & 31U) == 0U && (dstStrideB / 32U) <= 65535U) {
            copy_ubuf_to_gm(dstGm + gmElemOff, srcUb, 0, static_cast<uint16_t>(numRows),
                            static_cast<uint16_t>(rowBytes / 32U), 0, static_cast<uint16_t>(dstStrideB / 32U));
            return;
        }
    }
    const uint32_t dstStrideB = gmStrideElems * static_cast<uint32_t>(sizeof(T));
    if constexpr (sizeof(T) == 2U) {
        copy_ubuf_to_gm_align_b16(dstGm + gmElemOff, srcUb, 0, static_cast<uint16_t>(numRows), rowBytes,
                                  0, 0, 0, dstStrideB);
    } else {
        copy_ubuf_to_gm_align_b32(dstGm + gmElemOff, srcUb, 0, static_cast<uint16_t>(numRows), rowBytes,
                                  0, 0, 0, dstStrideB);
    }
}

__aicore__ inline void LoadRowsC64(__ubuf__ float *dstUb, __gm__ float *srcGm, uint64_t gmComplexOff,
                                   uint32_t numRows, uint32_t rowComplex, uint32_t gmStrideComplex = 0U) {
    const uint32_t rowBytes = rowComplex * 8U;
    if ((rowBytes & 31U) == 0U) {
        if (numRows == 1U || gmStrideComplex == 0U) {
            copy_gm_to_ubuf(dstUb, srcGm + 2ULL * gmComplexOff, 0, 1, static_cast<uint16_t>((numRows * rowBytes) / 32U), 0, 0);
            return;
        }
        const uint32_t srcStrideB = gmStrideComplex * 8U;
        if ((srcStrideB & 31U) == 0U && (srcStrideB / 32U) <= 65535U) {
            copy_gm_to_ubuf(dstUb, srcGm + 2ULL * gmComplexOff, 0, static_cast<uint16_t>(numRows),
                            static_cast<uint16_t>(rowBytes / 32U), static_cast<uint16_t>(srcStrideB / 32U), 0);
            return;
        }
    }
    const uint8_t rightPad = static_cast<uint8_t>(((32U - (rowBytes & 31U)) & 31U) / 4U);
    const uint32_t srcStrideB = gmStrideComplex * 8U;
    copy_gm_to_ubuf_align_b32(dstUb, srcGm + 2ULL * gmComplexOff, 0, static_cast<uint16_t>(numRows), rowBytes,
                              0, rightPad, srcStrideB, 0);
}

__aicore__ inline void StoreRowsC64(__gm__ float *dstGm, uint64_t gmComplexOff, __ubuf__ float *srcUb,
                                    uint32_t numRows, uint32_t rowComplex, uint32_t gmStrideComplex = 0U) {
    const uint32_t rowBytes = rowComplex * 8U;
    if ((rowBytes & 31U) == 0U) {
        if (numRows == 1U || gmStrideComplex == 0U) {
            copy_ubuf_to_gm(dstGm + 2ULL * gmComplexOff, srcUb, 0, 1, static_cast<uint16_t>((numRows * rowBytes) / 32U), 0, 0);
            return;
        }
        const uint32_t dstStrideB = gmStrideComplex * 8U;
        if ((dstStrideB & 31U) == 0U && (dstStrideB / 32U) <= 65535U) {
            copy_ubuf_to_gm(dstGm + 2ULL * gmComplexOff, srcUb, 0, static_cast<uint16_t>(numRows),
                            static_cast<uint16_t>(rowBytes / 32U), 0, static_cast<uint16_t>(dstStrideB / 32U));
            return;
        }
    }
    const uint32_t dstStrideB = gmStrideComplex * 8U;
    copy_ubuf_to_gm_align_b32(dstGm + 2ULL * gmComplexOff, srcUb, 0, static_cast<uint16_t>(numRows), rowBytes,
                              0, 0, 0, dstStrideB);
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void LoadRowsReal_NI(__ubuf__ T *dstUb, __gm__ T *srcGm, uint64_t gmElemOff,
                                                                 uint32_t numRows, uint32_t rowElems, uint32_t gmStrideElems = 0U) {
    LoadRowsReal<T>(dstUb, srcGm, gmElemOff, numRows, rowElems, gmStrideElems);
}
template <typename T>
__aicore__ inline __attribute__((noinline)) void StoreRowsReal_NI(__gm__ T *dstGm, uint64_t gmElemOff, __ubuf__ T *srcUb,
                                                                  uint32_t numRows, uint32_t rowElems, uint32_t gmStrideElems = 0U) {
    StoreRowsReal<T>(dstGm, gmElemOff, srcUb, numRows, rowElems, gmStrideElems);
}
__aicore__ inline __attribute__((noinline)) void LoadRowsC64_NI(__ubuf__ float *dstUb, __gm__ float *srcGm, uint64_t gmComplexOff,
                                                                uint32_t numRows, uint32_t rowComplex, uint32_t gmStrideComplex = 0U) {
    LoadRowsC64(dstUb, srcGm, gmComplexOff, numRows, rowComplex, gmStrideComplex);
}
__aicore__ inline __attribute__((noinline)) void StoreRowsC64_NI(__gm__ float *dstGm, uint64_t gmComplexOff, __ubuf__ float *srcUb,
                                                                 uint32_t numRows, uint32_t rowComplex, uint32_t gmStrideComplex = 0U) {
    StoreRowsC64(dstGm, gmComplexOff, srcUb, numRows, rowComplex, gmStrideComplex);
}

__aicore__ inline __attribute__((noinline)) void VecDoubleI32Add(__ubuf__ int32_t *buf, uint32_t seedCnt, uint32_t totalCnt, int32_t initStep) {
    uint32_t filled = seedCnt;
    int32_t step = initStep;
    while (filled < totalCnt) {
        const uint32_t copyCnt = (totalCnt - filled < filled) ? (totalCnt - filled) : filled;
        uint32_t off = 0U;
        while (off < copyCnt) {
            const uint32_t chunk = (copyCnt - off > 16320U) ? 16320U : (copyCnt - off);
            SetMaskCount();
            set_vector_mask(0ULL, static_cast<uint64_t>(chunk));
            vadds(buf + filled + off, buf + off, step, 1, 1, 1, 8, 8);
            off += chunk;
        }
        SetMaskNorm();
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
        filled += copyCnt;
        step += step;
    }
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void VecDoubleCopyReal(__ubuf__ T *buf, uint32_t seedCnt, uint32_t totalCnt) {
    constexpr uint32_t maxChunk = (sizeof(T) == 2U) ? 32640U : 16320U;
    T zeroVal = static_cast<T>(0.0f);
    uint32_t filled = seedCnt;
    while (filled < totalCnt) {
        const uint32_t copyCnt = (totalCnt - filled < filled) ? (totalCnt - filled) : filled;
        uint32_t off = 0U;
        while (off < copyCnt) {
            const uint32_t chunk = (copyCnt - off > maxChunk) ? maxChunk : (copyCnt - off);
            SetMaskCount();
            set_vector_mask(0ULL, static_cast<uint64_t>(chunk));
            vadds(buf + filled + off, buf + off, zeroVal, 1, 1, 1, 8, 8);
            off += chunk;
        }
        SetMaskNorm();
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
        filled += copyCnt;
    }
}

template <typename T>
__aicore__ inline void VecGatherReal(__ubuf__ T *dst, __ubuf__ T *srcBase, __ubuf__ uint32_t *idx, uint32_t cnt) {
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(srcBase));
    uint32_t rem = (cnt + lanes - 1U) / lanes;
    uint32_t off = 0U;
    while (rem > 0U) {
        const uint8_t r = static_cast<uint8_t>(rem > 255U ? 255U : rem);
        if constexpr (sizeof(T) == 2U) {
            vgather(reinterpret_cast<__ubuf__ uint16_t *>(dst + off), idx + off, baseAddr, 8, r);
        } else {
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(dst + off), idx + off, baseAddr, 8, r);
        }
        off += static_cast<uint32_t>(r) * lanes;
        rem -= r;
    }
}

// ============================================================================
// REAL HELPERS (FP16 / FP32)
// ============================================================================

template <typename T>
__aicore__ inline void VecDupReal(__ubuf__ T *dst, T val, uint32_t cnt) {
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    uint32_t rem = (cnt + lanes - 1U) / lanes;
    uint32_t off = 0U;
    while (rem > 0U) {
        const uint8_t r = static_cast<uint8_t>(rem > 255U ? 255U : rem);
        vector_dup(dst + off, val, r, 1, 1, 8, 0);
        off += static_cast<uint32_t>(r) * lanes;
        rem -= r;
    }
}

template <typename T>
__aicore__ inline void VecMulReal(__ubuf__ T *dst, __ubuf__ T *s0, __ubuf__ T *s1, uint32_t cnt) {
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    uint32_t rem = (cnt + lanes - 1U) / lanes;
    uint32_t off = 0U;
    while (rem > 0U) {
        const uint8_t r = static_cast<uint8_t>(rem > 255U ? 255U : rem);
        vmul(dst + off, s0 + off, s1 + off, r, 1, 1, 1, 8, 8, 8);
        off += static_cast<uint32_t>(r) * lanes;
        rem -= r;
    }
}

template <typename T>
__aicore__ inline void VecMulsReal(__ubuf__ T *dst, __ubuf__ T *s0, T sc, uint32_t cnt) {
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    uint32_t rem = (cnt + lanes - 1U) / lanes;
    uint32_t off = 0U;
    while (rem > 0U) {
        const uint8_t r = static_cast<uint8_t>(rem > 255U ? 255U : rem);
        vmuls(dst + off, s0 + off, sc, r, 1, 1, 8, 8);
        off += static_cast<uint32_t>(r) * lanes;
        rem -= r;
    }
}

template <typename T>
__aicore__ inline void VecDivReal(__ubuf__ T *dst, __ubuf__ T *s0, __ubuf__ T *s1, uint32_t cnt) {
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    uint32_t rem = (cnt + lanes - 1U) / lanes;
    uint32_t off = 0U;
    while (rem > 0U) {
        const uint8_t r = static_cast<uint8_t>(rem > 255U ? 255U : rem);
        vdiv(dst + off, s0 + off, s1 + off, r, 1, 1, 1, 8, 8, 8);
        off += static_cast<uint32_t>(r) * lanes;
        rem -= r;
    }
}

template <typename T>
__aicore__ inline void SetPartialMaskReal(uint32_t remElems) {
    if constexpr (sizeof(T) == 2U) {
        if (remElems >= 128U) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        } else if (remElems == 64U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        } else if (remElems < 64U) {
            set_vector_mask(0ULL, (1ULL << remElems) - 1ULL);
        } else {
            set_vector_mask((1ULL << (remElems - 64U)) - 1ULL, 0xFFFFFFFFFFFFFFFFULL);
        }
    } else {
        if (remElems >= 64U) {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        } else {
            set_vector_mask(0ULL, (1ULL << remElems) - 1ULL);
        }
    }
}

template <typename T>
__aicore__ inline void VecBrcbReal(__ubuf__ T *dst, __ubuf__ T *src, uint32_t count) {
    const uint8_t rep = static_cast<uint8_t>((count + 7U) / 8U);
    if constexpr (sizeof(T) == 2U) {
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(dst), reinterpret_cast<__ubuf__ uint16_t *>(src), 1, 8, rep);
    } else {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(dst), reinterpret_cast<__ubuf__ uint32_t *>(src), 1, 8, rep);
    }
}

// ============================================================================
// MICRO 1-CORE REAL PATH (FP16 elements <= 2048, FP32 elements <= 1024)
// ============================================================================
template <typename T>
__aicore__ inline void RunMicroReal(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                    const CoreTiling &data) {
    ICachePreLoad(4);
    InitSocState();
    InitMovPadOne<T>();

    __gm__ T *aGm = reinterpret_cast<__gm__ T *>(dividend);
    __gm__ T *bGm = reinterpret_cast<__gm__ T *>(divisor);
    __gm__ T *oGm = reinterpret_cast<__gm__ T *>(out);

    __ubuf__ T *inA    = reinterpret_cast<__ubuf__ T *>(0U);          // [0..8192)     BG0
    __ubuf__ T *inB    = reinterpret_cast<__ubuf__ T *>(8448U);       // [8448..16640) BG1
    __ubuf__ T *outUb  = reinterpret_cast<__ubuf__ T *>(16896U);      // [16896..25088) BG0
    __ubuf__ T *brcbUb = reinterpret_cast<__ubuf__ T *>(25344U);      // [25344..41728) BG1
    __ubuf__ T *rowUb  = reinterpret_cast<__ubuf__ T *>(41984U);      // [41984..46080) BG0
    __ubuf__ T *colUb  = reinterpret_cast<__ubuf__ T *>(46336U);      // [46336..50432) BG1

    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    constexpr uint32_t qElems = 32U / static_cast<uint32_t>(sizeof(T));

    if (data.route == CD_ROUTE_LINEAR) {
        const uint32_t cnt = static_cast<uint32_t>(data.elements);
        const bool aSc = (data.aIsScalar != 0U);
        const bool bSc = (data.bIsScalar != 0U);
        if (aSc && bSc) {
            T q = static_cast<T>(static_cast<float>(aGm[0]) / static_cast<float>(bGm[0]));
            VecDupReal<T>(outUb, q, cnt);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsReal_NI<T>(oGm, 0ULL, outUb, 1U, cnt);
            pipe_barrier(PIPE_MTE3);
            return;
        }
        if (!aSc) LoadRowsReal_NI<T>(inA, aGm, 0ULL, 1U, cnt);
        if (!bSc) LoadRowsReal_NI<T>(inB, bGm, 0ULL, 1U, cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        if (bSc) {
            T sb = bGm[0];
            const float bf = static_cast<float>(sb);
            const float af = (bf < 0.0f) ? -bf : bf;
            const float thresh = (sizeof(T) == 2U) ? 6.1035e-5f : 1.0e-30f;
            if (af >= thresh) {
                T invB = static_cast<T>(1.0f / bf);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                VecMulsReal<T>(outUb, inA, invB, cnt);
            } else {
                VecDupReal<T>(inB, sb, cnt);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                pipe_barrier(PIPE_V);
                VecDivReal<T>(outUb, inA, inB, cnt);
            }
        } else if (aSc) {
            T sa = aGm[0];
            VecDupReal<T>(inA, sa, cnt);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            pipe_barrier(PIPE_V);
            VecDivReal<T>(outUb, inA, inB, cnt);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            VecDivReal<T>(outUb, inA, inB, cnt);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreRowsReal_NI<T>(oGm, 0ULL, outUb, 1U, cnt);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    const uint32_t rows = data.rows;
    const uint32_t cols = data.cols;
    const uint32_t padC = (cols + qElems - 1U) & ~(qElems - 1U);
    const uint32_t padBlks = (padC * static_cast<uint32_t>(sizeof(T))) / 32U;
    const uint32_t maxRowBuf = 8192U / static_cast<uint32_t>(sizeof(T));
    uint32_t batchR = maxRowBuf / padC;
    if (batchR == 0U) batchR = 1U;
    if (batchR > 255U) batchR = 255U;

    const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
    const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
    const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
    const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
    const bool hasColA  = (data.aRow == 1U && data.aCol == 0U);
    const bool hasColB  = (data.bRow == 1U && data.bCol == 0U);

    const bool singleBatch = (rows <= batchR);
    if (hasRowA) LoadRowsReal_NI<T>(rowUb, aGm, 0ULL, 1U, cols);
    if (hasRowB) LoadRowsReal_NI<T>(rowUb, bGm, 0ULL, 1U, cols);
    if (hasColA) LoadRowsReal_NI<T>(colUb, aGm, 0ULL, 1U, rows);
    if (hasColB) LoadRowsReal_NI<T>(colUb, bGm, 0ULL, 1U, rows);
    if (singleBatch) {
        if (hasFullA) LoadRowsReal_NI<T>(inA, aGm, 0ULL, rows, cols);
        else if (hasFullB) LoadRowsReal_NI<T>(inB, bGm, 0ULL, rows, cols);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    if ((hasColA || hasColB) && rows <= 512U) {
        VecBrcbReal<T>(brcbUb, colUb, rows);
        pipe_barrier(PIPE_V);
    }

    const uint32_t nVecs = (padC + lanes - 1U) / lanes;
    const bool canStrided = (padBlks <= 255U && (rows <= 512U || (!hasColA && !hasColB)));

    for (uint32_t r0 = 0U; r0 < rows; r0 += batchR) {
        const uint32_t cb = (rows - r0 < batchR) ? (rows - r0) : batchR;
        if (!singleBatch) {
            if (hasFullA) {
                LoadRowsReal_NI<T>(inA, aGm, static_cast<uint64_t>(r0) * cols, cb, cols);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            } else if (hasFullB) {
                LoadRowsReal_NI<T>(inB, bGm, static_cast<uint64_t>(r0) * cols, cb, cols);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
        }

        if (canStrided && (hasRowA || hasRowB)) {
            if (hasFullA && hasRowB) {
                for (uint32_t j = 0U; j < nVecs; ++j) {
                    const uint32_t rem = padC - j * lanes;
                    if (rem < lanes) SetPartialMaskReal<T>(rem);
                    vdiv(outUb + j * lanes, inA + j * lanes, rowUb + j * lanes,
                         static_cast<uint8_t>(cb), 1, 1, 1, static_cast<uint8_t>(padBlks), static_cast<uint8_t>(padBlks), 0);
                }
            } else if (hasRowA && hasFullB) {
                for (uint32_t j = 0U; j < nVecs; ++j) {
                    const uint32_t rem = padC - j * lanes;
                    if (rem < lanes) SetPartialMaskReal<T>(rem);
                    vdiv(outUb + j * lanes, rowUb + j * lanes, inB + j * lanes,
                         static_cast<uint8_t>(cb), 1, 1, 1, static_cast<uint8_t>(padBlks), 0, static_cast<uint8_t>(padBlks));
                }
            } else if (hasRowA && hasColB) {
                __ubuf__ T *bc = brcbUb + r0 * qElems;
                for (uint32_t j = 0U; j < nVecs; ++j) {
                    const uint32_t rem = padC - j * lanes;
                    if (rem < lanes) SetPartialMaskReal<T>(rem);
                    vdiv(outUb + j * lanes, rowUb + j * lanes, bc,
                         static_cast<uint8_t>(cb), 1, 1, 0, static_cast<uint8_t>(padBlks), 0, 1);
                }
            } else {
                __ubuf__ T *bc = brcbUb + r0 * qElems;
                for (uint32_t j = 0U; j < nVecs; ++j) {
                    const uint32_t rem = padC - j * lanes;
                    if (rem < lanes) SetPartialMaskReal<T>(rem);
                    vdiv(outUb + j * lanes, bc, rowUb + j * lanes,
                         static_cast<uint8_t>(cb), 1, 0, 1, static_cast<uint8_t>(padBlks), 1, 0);
                }
            }
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        } else if (canStrided && (hasColA || hasColB)) {
            __ubuf__ T *bc = brcbUb + r0 * qElems;
            if (hasFullA && hasColB) {
                for (uint32_t j = 0U; j < nVecs; ++j) {
                    const uint32_t rem = padC - j * lanes;
                    if (rem < lanes) SetPartialMaskReal<T>(rem);
                    vdiv(outUb + j * lanes, inA + j * lanes, bc,
                         static_cast<uint8_t>(cb), 1, 1, 0, static_cast<uint8_t>(padBlks), static_cast<uint8_t>(padBlks), 1);
                }
            } else {
                for (uint32_t j = 0U; j < nVecs; ++j) {
                    const uint32_t rem = padC - j * lanes;
                    if (rem < lanes) SetPartialMaskReal<T>(rem);
                    vdiv(outUb + j * lanes, bc, inB + j * lanes,
                         static_cast<uint8_t>(cb), 1, 0, 1, static_cast<uint8_t>(padBlks), 1, static_cast<uint8_t>(padBlks));
                }
            }
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        } else {
            for (uint32_t r = 0U; r < cb; ++r) {
                __ubuf__ T *oR = outUb + r * padC;
                if (hasColB) {
                    T bv = bGm[r0 + r];
                    VecDupReal<T>(inB, bv, padC);
                    pipe_barrier(PIPE_V);
                    VecDivReal<T>(oR, hasFullA ? (inA + r * padC) : rowUb, inB, padC);
                    pipe_barrier(PIPE_V);
                } else {
                    T av = aGm[r0 + r];
                    VecDupReal<T>(inA, av, padC);
                    pipe_barrier(PIPE_V);
                    VecDivReal<T>(oR, inA, hasFullB ? (inB + r * padC) : rowUb, padC);
                    pipe_barrier(PIPE_V);
                }
            }
        }

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreRowsReal_NI<T>(oGm, static_cast<uint64_t>(r0) * cols, outUb, cb, cols);
        if (r0 + batchR < rows) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// COMPACT PER-ROUTE REAL ENGINES (FP16 / FP32) — 100% single-burst ICachePreLoad(4)!
// - Direct vdiv on 2D ROW/COL/OUTER: ZERO BuildRecipRow/V->S prologue stall & ZERO tiny-divisor 2-pass fallback cliff!
// - MAX_C = 16384 (FP16) / 8192 (FP32) + balanced c0 width -> eliminates 4097 tail-pass cliff!
// ============================================================================
template <typename T>
__aicore__ inline void RunGenRealLin(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                     const CoreTiling &data) {
    ICachePreLoad(4);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool bypassR = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);
    const bool aSc = (data.aIsScalar != 0U);
    const bool bSc = (data.bIsScalar != 0U);

    __gm__ T *aGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(dividend), bypassR && !aSc);
    __gm__ T *bGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(divisor),  bypassR && !bSc);
    __gm__ T *oGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(out),      bypassW);

    const uint64_t gStart = static_cast<uint64_t>(core) * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint64_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1ULL : 0ULL);
    const uint64_t start  = gStart * data.wgUnit;
    const uint64_t end    = (gEnd * data.wgUnit < data.elements) ? (gEnd * data.wgUnit) : data.elements;
    if (start >= end) return;
    const uint64_t numElems = end - start;

    constexpr uint32_t LEAD = (sizeof(T) == 2U) ? 1024U : 512U;
    constexpr uint32_t MID  = (sizeof(T) == 2U) ? 12288U : 6144U;
    constexpr uint32_t SLOT_B = MID * static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t INA0_OFF = 0U;
    constexpr uint32_t INA1_OFF = INA0_OFF + SLOT_B;
    constexpr uint32_t INB0_OFF = INA1_OFF + SLOT_B + 256U;
    constexpr uint32_t INB1_OFF = INB0_OFF + SLOT_B;
    constexpr uint32_t OUT0_OFF = ((INB1_OFF + SLOT_B + 511U) & ~511U);
    constexpr uint32_t OUT1_OFF = OUT0_OFF + SLOT_B;

    __ubuf__ T *inA[2]  = { reinterpret_cast<__ubuf__ T *>(INA0_OFF), reinterpret_cast<__ubuf__ T *>(INA1_OFF) };
    __ubuf__ T *inB[2]  = { reinterpret_cast<__ubuf__ T *>(INB0_OFF), reinterpret_cast<__ubuf__ T *>(INB1_OFF) };
    __ubuf__ T *outS[2] = { reinterpret_cast<__ubuf__ T *>(OUT0_OFF), reinterpret_cast<__ubuf__ T *>(OUT1_OFF) };

    const bool single = (numElems <= MID);
    const uint64_t totalTiles = single ? 1ULL : (1ULL + (numElems - LEAD + MID - 1ULL) / MID);
    const uint32_t t0Cnt = single ? static_cast<uint32_t>(numElems) : LEAD;
    const uint32_t t0Bytes = t0Cnt * static_cast<uint32_t>(sizeof(T));
    const bool earlyPre = (!(aSc && bSc)) && ((t0Bytes & 31U) == 0U);
    if (earlyPre) {
        const uint16_t blks0 = static_cast<uint16_t>(t0Bytes / 32U);
        if (!aSc) copy_gm_to_ubuf(inA[0], aGm + start, 0, 1, blks0, 0, 0);
        if (!bSc) copy_gm_to_ubuf(inB[0], bGm + start, 0, 1, blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    InitSocState();
    if (((numElems * sizeof(T)) & 31ULL) != 0ULL) InitMovPadOne<T>();

    __ubuf__ T *dupVec  = aSc ? inA[0] : inB[0];
    T scA = aSc ? aGm[0] : static_cast<T>(0.0f);
    T scB = bSc ? bGm[0] : static_cast<T>(1.0f);
    bool fastMulScB = false;
    T invScB = static_cast<T>(1.0f);
    if (bSc && !aSc) {
        const float bf = static_cast<float>(scB);
        const float af = (bf < 0.0f) ? -bf : bf;
        const float thresh = (sizeof(T) == 2U) ? 6.1035e-5f : 1.0e-30f;
        if (af >= thresh) {
            fastMulScB = true;
            invScB = static_cast<T>(1.0f / bf);
        } else {
            VecDupReal<T>(dupVec, scB, MID);
            pipe_barrier(PIPE_V);
        }
    } else if (aSc && !bSc) {
        VecDupReal<T>(dupVec, scA, MID);
        pipe_barrier(PIPE_V);
    } else if (aSc && bSc) {
        T q = static_cast<T>(static_cast<float>(scA) / static_cast<float>(scB));
        const uint32_t fillC = static_cast<uint32_t>((numElems < MID) ? numElems : MID);
        VecDupReal<T>(outS[0], q, fillC);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (uint64_t off = 0ULL; off < numElems; off += MID) {
            const uint32_t cnt = static_cast<uint32_t>((numElems - off < MID) ? (numElems - off) : MID);
            StoreRowsReal<T>(oGm, start + off, outS[0], 1U, cnt);
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    if (!earlyPre) {
        if (!aSc) LoadRowsReal<T>(inA[0], aGm, start, 1U, t0Cnt);
        if (!bSc) LoadRowsReal<T>(inB[0], bGm, start, 1U, t0Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    if (!single) {
        const uint32_t t1Cnt = static_cast<uint32_t>((numElems - LEAD < MID) ? (numElems - LEAD) : MID);
        if (!aSc) LoadRowsReal<T>(inA[1], aGm, start + LEAD, 1U, t1Cnt);
        if (!bSc) LoadRowsReal<T>(inB[1], bGm, start + LEAD, 1U, t1Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
    for (uint64_t ti = 0ULL; ti < totalTiles; ++ti) {
        const uint32_t s = static_cast<uint32_t>(ti & 1ULL);
        const uint64_t off = single ? 0ULL : ((ti == 0ULL) ? 0ULL : (LEAD + (ti - 1ULL) * MID));
        const uint32_t maxC = single ? MID : ((ti == 0ULL) ? LEAD : MID);
        const uint32_t cnt = static_cast<uint32_t>((numElems - off < maxC) ? (numElems - off) : maxC);

        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        if (ti >= 2ULL) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

        if (bSc) {
            if (fastMulScB) VecMulsReal<T>(outS[s], inA[s], invScB, cnt);
            else            VecDivReal<T>(outS[s], inA[s], dupVec, cnt);
        } else if (aSc) {
            VecDivReal<T>(outS[s], dupVec, inB[s], cnt);
        } else {
            VecDivReal<T>(outS[s], inA[s], inB[s], cnt);
        }

        if (ti + 2ULL < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint64_t nOff = LEAD + (ti + 1ULL) * MID;
            const uint32_t nCnt = static_cast<uint32_t>((numElems - nOff < MID) ? (numElems - nOff) : MID);
            if (!aSc) LoadRowsReal<T>(inA[s], aGm, start + nOff, 1U, nCnt);
            if (!bSc) LoadRowsReal<T>(inB[s], bGm, start + nOff, 1U, nCnt);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }

        set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        StoreRowsReal<T>(oGm, start + off, outS[s], 1U, cnt);
        if (ti + 2ULL < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
    }
    pipe_barrier(PIPE_MTE3);
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RunGenRealRowNarrow(
    __gm__ T *aGm, __gm__ T *bGm, __gm__ T *oGm, const CoreTiling &data,
    uint32_t firstRow, uint32_t myRows, uint32_t rawRowBytes, bool divIsRowVec) {
    ICachePreLoad(4);
    const uint32_t chunkR = 32768U / rawRowBytes;
    __ubuf__ T *fIn[2]       = { reinterpret_cast<__ubuf__ T *>(0U), reinterpret_cast<__ubuf__ T *>(32768U) };
    __ubuf__ T *fOut[2]      = { reinterpret_cast<__ubuf__ T *>(65536U), reinterpret_cast<__ubuf__ T *>(98304U) };
    __ubuf__ T *bcastRow     = reinterpret_cast<__ubuf__ T *>(131328U); // 32KB L2 G1
    __ubuf__ T *fRowVec      = reinterpret_cast<__ubuf__ T *>(164096U); // 512B
    __ubuf__ uint32_t *seedU = reinterpret_cast<__ubuf__ uint32_t *>(164864U); // 256B L2 G0

    const uint32_t totalTiles = (myRows + chunkR - 1U) / chunkR;
    const uint32_t r0Cnt = (myRows < chunkR) ? myRows : chunkR;
    __gm__ T *matGm = divIsRowVec ? aGm : bGm;

    LoadRowsReal_NI<T>(fRowVec, divIsRowVec ? bGm : aGm, 0ULL, 1U, data.cols);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    LoadRowsReal_NI<T>(fIn[0], matGm, static_cast<uint64_t>(firstRow) * data.cols, 1U, r0Cnt * data.cols);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalTiles > 1U) {
        const uint32_t r1Cnt = (myRows - chunkR < chunkR) ? (myRows - chunkR) : chunkR;
        LoadRowsReal_NI<T>(fIn[1], matGm, static_cast<uint64_t>(firstRow + chunkR) * data.cols, 1U, r1Cnt * data.cols);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    __ubuf__ uint32_t *rSrcU = reinterpret_cast<__ubuf__ uint32_t *>(fRowVec);
    if (rawRowBytes == 32U) {
        set_vector_mask(0ULL, 0xFFULL);
        for (uint32_t k = 0U; k < 8U; ++k) vcopy(seedU + k * 8U, rSrcU, 1, 1, 1, 8, 0);
    } else if (rawRowBytes == 64U) {
        set_vector_mask(0ULL, 0xFFFFULL);
        for (uint32_t k = 0U; k < 4U; ++k) vcopy(seedU + k * 16U, rSrcU, 1, 1, 1, 8, 0);
    } else {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vcopy(seedU, rSrcU, 1, 1, 1, 8, 0);
        vcopy(seedU + 32U, rSrcU, 1, 1, 1, 8, 0);
    }
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    pipe_barrier(PIPE_V);
    vcopy(reinterpret_cast<__ubuf__ uint32_t *>(bcastRow), seedU, 128, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
    for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t rOff = ti * chunkR;
        const uint32_t cb = (myRows - rOff < chunkR) ? (myRows - rOff) : chunkR;
        const uint32_t cnt = cb * data.cols;

        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

        if (divIsRowVec) VecDivReal<T>(fOut[s], fIn[s], bcastRow, cnt);
        else             VecDivReal<T>(fOut[s], bcastRow, fIn[s], cnt);

        if (ti + 2U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint32_t nROff = (ti + 2U) * chunkR;
            const uint32_t nCb = (myRows - nROff < chunkR) ? (myRows - nROff) : chunkR;
            LoadRowsReal_NI<T>(fIn[s], matGm, static_cast<uint64_t>(firstRow + nROff) * data.cols, 1U, nCb * data.cols);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }

        set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        StoreRowsReal_NI<T>(oGm, static_cast<uint64_t>(firstRow + rOff) * data.cols, fOut[s], 1U, cnt);
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
    }
    pipe_barrier(PIPE_MTE3);
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RunRealTailRows(__gm__ T *aGm, __gm__ T *bGm, __gm__ T *oGm,
                                       const CoreTiling &data, uint32_t startRow, uint32_t remRows);

template <typename T>
__aicore__ inline __attribute__((noinline)) void BuildNarrowRecipAccum(
    __ubuf__ T *invUb, __ubuf__ T *bUb,
    __ubuf__ float *fScr0, __ubuf__ float *fScr1, __ubuf__ float *fScr2, __ubuf__ float *fScr3,
    __ubuf__ float *fAccMin, uint32_t cnt) {
    for (uint32_t off = 0U; off < cnt; off += 1024U) {
        const uint32_t c = (cnt - off < 1024U) ? (cnt - off) : 1024U;
        const uint8_t rep32 = static_cast<uint8_t>((c + 63U) / 64U);
        vector_dup(fScr0, 1.0f, rep32, 1, 1, 8, 0);
        vector_dup(fScr1, 1.0f, rep32, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        SetMaskCount();
        set_vector_mask(0ULL, static_cast<uint64_t>(c));
        if constexpr (sizeof(T) == 2U) {
            vconv_f162f32(fScr0, reinterpret_cast<__ubuf__ half *>(bUb + off), 1, 1, 1, 8, 4);
        } else {
            vadds(fScr0, reinterpret_cast<__ubuf__ float *>(bUb + off), 0.0f, 1, 1, 1, 8, 8);
        }
        SetMaskNorm();
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
        vdiv(fScr2, fScr1, fScr0, rep32, 1, 1, 1, 8, 8, 8);
        vabs(fScr3, fScr0, rep32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (sizeof(T) == 2U) {
            vconv_f322f16(reinterpret_cast<__ubuf__ half *>(invUb + off), fScr2, rep32, 1, 1, 4, 8);
        } else {
            vadds(reinterpret_cast<__ubuf__ float *>(invUb + off), fScr2, 0.0f, rep32, 1, 1, 8, 8);
        }
        vabs(fScr0, fScr2, rep32, 1, 1, 8, 8);
        vmin(fAccMin, fAccMin, fScr3, rep32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmin(fAccMin, fAccMin, fScr0, rep32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

template <typename T>
__aicore__ inline __attribute__((noinline)) bool CheckAccumMinSafe(
    __ubuf__ float *fAccMin, __ubuf__ float *fMinTmp, uint32_t cnt = 1024U) {
    const uint8_t rMin = (cnt >= 1024U) ? 16U : static_cast<uint8_t>((cnt + 63U) / 64U);
    vcmin(fMinTmp, fAccMin, rMin, 1, 1, 8, Order_t::VALUE_INDEX);
    if (rMin == 1U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
        return (fMinTmp[0U] >= ((sizeof(T) == 2U) ? 6.1035e-5f : 1.0e-30f));
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x55555555ULL & ((1ULL << (2U * rMin)) - 1ULL));
    vcmin(fMinTmp + 64U, fMinTmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    return (fMinTmp[64U] >= ((sizeof(T) == 2U) ? 6.1035e-5f : 1.0e-30f));
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RunGenRealFlatRow(
    __gm__ T *aGm, __gm__ T *bGm, __gm__ T *oGm, const CoreTiling &data,
    uint32_t firstRow, uint32_t myRows, uint32_t alignedRows, uint32_t rowUnit, bool divIsRowVec) {
    ICachePreLoad(4);
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    constexpr uint32_t FLAT_ROW_MAX_E = (sizeof(T) == 2U) ? 16896U : 8448U; // 33 KB 32B-aligned slots!
    const uint32_t cols = data.cols;
    const uint32_t seedCnt = rowUnit * cols;
    const uint32_t batchR = (FLAT_ROW_MAX_E / seedCnt) * rowUnit;
    const uint32_t tileCnt = batchR * cols;
    const uint32_t padSeed = (seedCnt + lanes - 1U) & ~(lanes - 1U);

    // UB floorplan (total 182,272 B << 196,608 B; fOut[0..1] used as prologue scratch before main loop!):
    __ubuf__ T *fIn[2]      = { reinterpret_cast<__ubuf__ T *>(0U),       reinterpret_cast<__ubuf__ T *>(33792U) };
    __ubuf__ T *fOut[2]     = { reinterpret_cast<__ubuf__ T *>(67584U),   reinterpret_cast<__ubuf__ T *>(101376U) };
    __ubuf__ T *rowTile     = reinterpret_cast<__ubuf__ T *>(135424U);    // 33KB BG1 (0% RR cflt w/ fIn[0]!)
    __ubuf__ T *fRowVec     = reinterpret_cast<__ubuf__ T *>(169472U);    // 8KB (up to 4096 f16 / 2048 f32)
    __ubuf__ float *fAccMin = reinterpret_cast<__ubuf__ float *>(177664U);// 4KB
    __ubuf__ float *fMinTmp = reinterpret_cast<__ubuf__ float *>(181760U);// 512B

    __gm__ T *matGm = divIsRowVec ? aGm : bGm;
    const uint32_t totalTiles = (alignedRows + batchR - 1U) / batchR;
    const uint32_t r0Cnt = (alignedRows < batchR) ? alignedRows : batchR;

    // Issue row vector + first 2 flat matrix tiles BACK-TO-BACK (100% overlapped with prologue build!)
    LoadRowsReal<T>(fRowVec, divIsRowVec ? bGm : aGm, 0ULL, 1U, cols);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    LoadRowsReal<T>(fIn[0], matGm, static_cast<uint64_t>(firstRow) * cols, 1U, r0Cnt * cols);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalTiles > 1U) {
        const uint32_t r1Cnt = (alignedRows - batchR < batchR) ? (alignedRows - batchR) : batchR;
        LoadRowsReal<T>(fIn[1], matGm, static_cast<uint64_t>(firstRow + batchR) * cols, 1U, r1Cnt * cols);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    bool useFastMul = (sizeof(T) == 2U && divIsRowVec);
    const uint8_t accRepF = (cols >= 1024U) ? 16U : static_cast<uint8_t>((cols + 63U) / 64U);
    if (useFastMul) vector_dup(fAccMin, 1.0f, accRepF, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    if (useFastMul) {
        __ubuf__ float *fScr0 = reinterpret_cast<__ubuf__ float *>(67584U);
        __ubuf__ float *fScr1 = reinterpret_cast<__ubuf__ float *>(71680U);
        __ubuf__ float *fScr2 = reinterpret_cast<__ubuf__ float *>(75776U);
        __ubuf__ float *fScr3 = reinterpret_cast<__ubuf__ float *>(79872U);
        __ubuf__ T *invTmp    = reinterpret_cast<__ubuf__ T *>(101376U); // 8KB inside fOut[1], leaves fRowVec intact!
        BuildNarrowRecipAccum<T>(invTmp, fRowVec, fScr0, fScr1, fScr2, fScr3, fAccMin, cols);
        if (__builtin_expect(CheckAccumMinSafe<T>(fAccMin, fMinTmp, cols), 1)) {
            const uint8_t cRep = static_cast<uint8_t>((cols + lanes - 1U) / lanes);
            if constexpr (sizeof(T) == 2U) {
                vmuls(reinterpret_cast<__ubuf__ half *>(fRowVec), reinterpret_cast<__ubuf__ half *>(invTmp),
                      static_cast<half>(1.0f), cRep, 1, 1, 8, 8);
            } else {
                vadds(reinterpret_cast<__ubuf__ float *>(fRowVec), reinterpret_cast<__ubuf__ float *>(invTmp),
                      0.0f, cRep, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
        } else {
            useFastMul = false; // Keep exact raw bRow in fRowVec -> single-pass pipelined vdiv!
        }
    }

    // Build flat contiguous rowTile[0 .. padSeed) using fOut[0..1] as scratch (0% overlap w/ active fIn!)
    __ubuf__ int32_t  *iK    = reinterpret_cast<__ubuf__ int32_t *>(67584U);
    __ubuf__ float    *fK    = reinterpret_cast<__ubuf__ float *>(75776U);
    __ubuf__ float    *fQ    = reinterpret_cast<__ubuf__ float *>(83968U);
    __ubuf__ int32_t  *iQ    = reinterpret_cast<__ubuf__ int32_t *>(92160U);
    __ubuf__ uint32_t *gIdx  = reinterpret_cast<__ubuf__ uint32_t *>(101376U);
    __ubuf__ float    *fCols = reinterpret_cast<__ubuf__ float *>(109568U);
    float fColsVal = static_cast<float>(static_cast<int32_t>(cols));
    float negFCols = -fColsVal;
    vector_dup(fCols, fColsVal, 32, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    for (uint32_t kOff = 0U; kOff < padSeed; kOff += 2048U) {
        const uint32_t curCnt = (padSeed - kOff < 2048U) ? (padSeed - kOff) : 2048U;
        const uint8_t curRep = static_cast<uint8_t>(curCnt / 64U);
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
#pragma unroll
        for (uint32_t k = 0U; k < 8U; ++k) iK[k] = static_cast<int32_t>(kOff + k);
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        VecDoubleI32Add(iK, 8U, curCnt, 8);
        vconv_s322f32(fK, iK, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(fQ, fK, 0.25f, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vdiv(fQ, fQ, fCols, curRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32f(iQ, fQ, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_s322f32(fQ, iQ, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(fQ, fQ, negFCols, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(fQ, fK, fQ, curRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(fQ, fQ, static_cast<float>(static_cast<int32_t>(sizeof(T))), curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(gIdx), fQ, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        VecGatherReal<T>(rowTile + kOff, fRowVec, gIdx, curCnt);
        pipe_barrier(PIPE_V);
    }
    if (tileCnt > seedCnt) {
        VecDoubleCopyReal<T>(rowTile, seedCnt, tileCnt);
    }

    const event_t inEv[2]  = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
    for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t rOff = ti * batchR;
        const uint32_t cb = (alignedRows - rOff < batchR) ? (alignedRows - rOff) : batchR;
        const uint32_t cnt = cb * cols;

        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

        if (useFastMul)       VecMulReal<T>(fOut[s], fIn[s], rowTile, cnt);
        else if (divIsRowVec) VecDivReal<T>(fOut[s], fIn[s], rowTile, cnt);
        else                  VecDivReal<T>(fOut[s], rowTile, fIn[s], cnt);

        if (ti + 2U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint32_t nROff = (ti + 2U) * batchR;
            const uint32_t nCb = (alignedRows - nROff < batchR) ? (alignedRows - nROff) : batchR;
            LoadRowsReal<T>(fIn[s], matGm, static_cast<uint64_t>(firstRow + nROff) * cols, 1U, nCb * cols);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }

        set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        StoreRowsReal<T>(oGm, static_cast<uint64_t>(firstRow + rOff) * cols, fOut[s], 1U, cnt);
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
    }
    pipe_barrier(PIPE_MTE3);

    if (alignedRows < myRows) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        RunRealTailRows<T>(aGm, bGm, oGm, data, firstRow + alignedRows, myRows - alignedRows);
    }
}

template <typename T>
__aicore__ inline void RunGenRealRow(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                     const CoreTiling &data) {
    ICachePreLoad(4);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool bypassR = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);
    const bool divIsRowVec = (data.bRow == 0U);

    __gm__ T *aGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(dividend), bypassR && divIsRowVec);
    __gm__ T *bGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(divisor),  bypassR && !divIsRowVec);
    __gm__ T *oGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(out),      bypassW);

    const bool splitCol = ((data.flags & CD_FLAG_SPLIT_COL) != 0U);
    const uint32_t gStart = core * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint32_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1U : 0U);
    uint32_t firstRow = 0U, lastRow = data.rows, cBegin = 0U, cEnd = data.cols;
    if (splitCol) {
        cBegin = gStart * data.wgUnit;
        cEnd   = gEnd   * data.wgUnit;
        if (cEnd > data.cols) cEnd = data.cols;
        if (cBegin >= cEnd) return;
    } else {
        firstRow = gStart * data.wgUnit;
        lastRow  = gEnd   * data.wgUnit;
        if (lastRow > data.rows) lastRow = data.rows;
        if (firstRow >= lastRow) return;
    }
    const uint32_t myRows = lastRow - firstRow;
    const uint32_t rawRowBytes = data.cols * static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t MAT_SLOT_B = 32768U;
    constexpr uint32_t MAX_C = MAT_SLOT_B / static_cast<uint32_t>(sizeof(T)); // 16384 fp16 / 8192 fp32!
    __ubuf__ T *inMat[2]  = { reinterpret_cast<__ubuf__ T *>(0U), reinterpret_cast<__ubuf__ T *>(32768U) };
    __ubuf__ T *outMat[2] = { reinterpret_cast<__ubuf__ T *>(65536U), reinterpret_cast<__ubuf__ T *>(98304U) };
    __ubuf__ T *rowVec    = reinterpret_cast<__ubuf__ T *>(131328U); // 32KB L2 G1 (0% RR cflt w/ inMat L0 G0!)

    const bool earlyPre = (!splitCol && (rawRowBytes & 31U) == 0U && rawRowBytes > 128U && data.cols <= MAX_C);
    if (earlyPre) {
        uint32_t eBatchR = MAT_SLOT_B / rawRowBytes;
        if (eBatchR == 0U) eBatchR = 1U;
        if (eBatchR > 255U) eBatchR = 255U;
        const uint32_t eR0 = (myRows < eBatchR) ? myRows : eBatchR;
        __gm__ T *matGm0 = divIsRowVec ? aGm : bGm;
        copy_gm_to_ubuf(rowVec, divIsRowVec ? bGm : aGm, 0, 1, static_cast<uint16_t>(rawRowBytes / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        copy_gm_to_ubuf(inMat[0], matGm0 + static_cast<uint64_t>(firstRow) * data.cols, 0, 1,
                        static_cast<uint16_t>((eR0 * rawRowBytes) / 32U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    InitSocState();
    if ((rawRowBytes & 31U) != 0U || splitCol) InitMovPadOne<T>();

    if (!splitCol && (rawRowBytes == 32U || rawRowBytes == 64U || rawRowBytes == 128U) && myRows >= 128U) {
        RunGenRealRowNarrow<T>(aGm, bGm, oGm, data, firstRow, myRows, rawRowBytes, divIsRowVec);
        return;
    }

    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    constexpr uint32_t qElems = 32U / static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t FLAT_ROW_MAX_E = (sizeof(T) == 2U) ? 16896U : 8448U;
    constexpr uint32_t FLAT_ROW_MAX_C = (sizeof(T) == 2U) ? 4096U : 2048U;
    if (!splitCol && data.wgUnit > 1U && (rawRowBytes & 31U) != 0U && data.cols <= FLAT_ROW_MAX_C) {
        const uint32_t rowUnit = qElems / GcdPow2K(data.cols, qElems);
        const uint32_t alignedRows = (myRows / rowUnit) * rowUnit;
        if (alignedRows >= rowUnit && rowUnit * data.cols <= FLAT_ROW_MAX_E) {
            RunGenRealFlatRow<T>(aGm, bGm, oGm, data, firstRow, myRows, alignedRows, rowUnit, divIsRowVec);
            return;
        }
    }

    __ubuf__ float *fScr0   = reinterpret_cast<__ubuf__ float *>(164096U); // 4KB
    __ubuf__ float *fScr1   = reinterpret_cast<__ubuf__ float *>(168192U); // 4KB
    __ubuf__ float *fScr2   = reinterpret_cast<__ubuf__ float *>(172288U); // 4KB
    __ubuf__ float *fScr3   = reinterpret_cast<__ubuf__ float *>(176384U); // 4KB
    __ubuf__ float *fAccMin = reinterpret_cast<__ubuf__ float *>(180480U); // 4KB
    __ubuf__ float *fMinTmp = reinterpret_cast<__ubuf__ float *>(184576U); // 512B

    const uint32_t spanC = cEnd - cBegin;
    const uint32_t nCPass = (spanC + MAX_C - 1U) / MAX_C;
    const uint32_t stepC = (nCPass <= 1U) ? MAX_C : (((spanC + nCPass - 1U) / nCPass + 63U) & ~63U);
    const bool tryFastMul = (sizeof(T) == 2U && divIsRowVec && myRows >= 24U);

    for (uint32_t c0 = cBegin; c0 < cEnd; c0 += stepC) {
        const uint32_t curC = (cEnd - c0 < stepC) ? (cEnd - c0) : stepC;
        const uint32_t padC = (curC + qElems - 1U) & ~(qElems - 1U);
        const uint32_t padRowB = padC * static_cast<uint32_t>(sizeof(T));
        const uint32_t padBlks = padRowB / 32U;
        uint32_t batchR = MAT_SLOT_B / padRowB;
        if (batchR == 0U) batchR = 1U;
        if (batchR > 255U) batchR = 255U;
        const uint32_t gmStride = data.cols - curC;

        const uint32_t totalTiles = (myRows + batchR - 1U) / batchR;
        const uint32_t r0Cnt = (myRows < batchR) ? myRows : batchR;
        __gm__ T *matGm = divIsRowVec ? aGm : bGm;

        if (!earlyPre) {
            LoadRowsReal_NI<T>(rowVec, divIsRowVec ? bGm : aGm, c0, 1U, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            LoadRowsReal_NI<T>(inMat[0], matGm, static_cast<uint64_t>(firstRow) * data.cols + c0, r0Cnt, curC, gmStride);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        if (totalTiles > 1U) {
            const uint32_t r1Cnt = (myRows - batchR < batchR) ? (myRows - batchR) : batchR;
            LoadRowsReal_NI<T>(inMat[1], matGm, static_cast<uint64_t>(firstRow + batchR) * data.cols + c0, r1Cnt, curC, gmStride);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        bool useFastMul = tryFastMul;
        const uint8_t accRepR = (curC >= 1024U) ? 16U : static_cast<uint8_t>((curC + 63U) / 64U);
        if (useFastMul) vector_dup(fAccMin, 1.0f, accRepR, 1, 1, 8, 0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        if (useFastMul) {
            // Compute invRow into outMat[0] (free before tile 0!), check safety eagerly while inMat[0..1] load from HBM!
            BuildNarrowRecipAccum<T>(outMat[0], rowVec, fScr0, fScr1, fScr2, fScr3, fAccMin, curC);
            if (__builtin_expect(CheckAccumMinSafe<T>(fAccMin, fMinTmp, curC), 1)) {
                for (uint32_t off = 0U; off < curC; off += lanes * 255U) {
                    const uint32_t cc = (curC - off < lanes * 255U) ? (curC - off) : (lanes * 255U);
                    const uint8_t cr = static_cast<uint8_t>((cc + lanes - 1U) / lanes);
                    if constexpr (sizeof(T) == 2U) {
                        vmuls(reinterpret_cast<__ubuf__ half *>(rowVec + off),
                              reinterpret_cast<__ubuf__ half *>(outMat[0] + off),
                              static_cast<half>(1.0f), cr, 1, 1, 8, 8);
                    } else {
                        vadds(reinterpret_cast<__ubuf__ float *>(rowVec + off),
                              reinterpret_cast<__ubuf__ float *>(outMat[0] + off),
                              0.0f, cr, 1, 1, 8, 8);
                    }
                }
                pipe_barrier(PIPE_V);
            } else {
                useFastMul = false; // Exact raw bRow stays intact in rowVec -> single-pass pipelined vdiv!
            }
        }

        const bool useStrided = (padBlks <= 255U && padC <= 512U);
        const uint32_t nVecs = (padC + lanes - 1U) / lanes;
        const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
        const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};

        for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
            const uint32_t s = ti & 1U;
            const uint32_t rOff = ti * batchR;
            const uint32_t cb = (myRows - rOff < batchR) ? (myRows - rOff) : batchR;

            wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
            if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

            if (useStrided) {
                for (uint32_t j = 0U; j < nVecs; ++j) {
                    const uint32_t rem = padC - j * lanes;
                    if (rem < lanes) SetPartialMaskReal<T>(rem);
                    if (useFastMul) {
                        vmul(outMat[s] + j * lanes, inMat[s] + j * lanes, rowVec + j * lanes,
                             static_cast<uint8_t>(cb), 1, 1, 1, static_cast<uint8_t>(padBlks), static_cast<uint8_t>(padBlks), 0);
                    } else if (divIsRowVec) {
                        vdiv(outMat[s] + j * lanes, inMat[s] + j * lanes, rowVec + j * lanes,
                             static_cast<uint8_t>(cb), 1, 1, 1, static_cast<uint8_t>(padBlks), static_cast<uint8_t>(padBlks), 0);
                    } else {
                        vdiv(outMat[s] + j * lanes, rowVec + j * lanes, inMat[s] + j * lanes,
                             static_cast<uint8_t>(cb), 1, 1, 1, static_cast<uint8_t>(padBlks), 0, static_cast<uint8_t>(padBlks));
                    }
                }
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            } else {
                for (uint32_t r = 0U; r < cb; ++r) {
                    __ubuf__ T *inR  = inMat[s]  + r * padC;
                    __ubuf__ T *outR = outMat[s] + r * padC;
                    if (useFastMul)      VecMulReal<T>(outR, inR, rowVec, padC);
                    else if (divIsRowVec) VecDivReal<T>(outR, inR, rowVec, padC);
                    else                  VecDivReal<T>(outR, rowVec, inR, padC);
                }
            }

            if (ti + 2U < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                const uint32_t nROff = (ti + 2U) * batchR;
                const uint32_t nCb = (myRows - nROff < batchR) ? (myRows - nROff) : batchR;
                LoadRowsReal<T>(inMat[s], matGm, static_cast<uint64_t>(firstRow + nROff) * data.cols + c0, nCb, curC, gmStride);
                set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
            }

            set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
            wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
            StoreRowsReal<T>(oGm, static_cast<uint64_t>(firstRow + rOff) * data.cols + c0, outMat[s], cb, curC, gmStride);
            if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
        }

        pipe_barrier(PIPE_MTE3);
        if (c0 + stepC < cEnd) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
    }
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RunGenRealColNarrow(
    __gm__ T *aGm, __gm__ T *bGm, __gm__ T *oGm, const CoreTiling &data,
    uint32_t firstRow, uint32_t myRows, uint32_t rawRowBytes,
    bool hasFullA, bool hasRowB, bool hasColA, bool hasColB, bool needMat) {
    ICachePreLoad(4);
    const uint32_t chunkR = 32768U / rawRowBytes;
    __ubuf__ T *fIn[2]    = { reinterpret_cast<__ubuf__ T *>(0U), reinterpret_cast<__ubuf__ T *>(32768U) };
    __ubuf__ T *fOut[2]   = { reinterpret_cast<__ubuf__ T *>(65536U), reinterpret_cast<__ubuf__ T *>(98304U) };
    __ubuf__ T *brcbExp   = reinterpret_cast<__ubuf__ T *>(131328U); // 32KB L2 G1
    __ubuf__ T *brcbTmp   = reinterpret_cast<__ubuf__ T *>(164096U); // 16KB L2
    __ubuf__ T *colBuf[2] = { reinterpret_cast<__ubuf__ T *>(180480U), reinterpret_cast<__ubuf__ T *>(184576U) };
    __ubuf__ T *fRowVec   = reinterpret_cast<__ubuf__ T *>(188672U); // 512B

    if (!needMat) {
        LoadRowsReal_NI<T>(fRowVec, hasRowB ? bGm : aGm, 0ULL, 1U, data.cols);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        __ubuf__ uint32_t *rSrcU = reinterpret_cast<__ubuf__ uint32_t *>(fRowVec);
        __ubuf__ uint32_t *seedU = reinterpret_cast<__ubuf__ uint32_t *>(fIn[1]);
        if (rawRowBytes == 32U) {
            set_vector_mask(0ULL, 0xFFULL);
            for (uint32_t k = 0U; k < 8U; ++k) vcopy(seedU + k * 8U, rSrcU, 1, 1, 1, 8, 0);
        } else if (rawRowBytes == 64U) {
            set_vector_mask(0ULL, 0xFFFFULL);
            for (uint32_t k = 0U; k < 4U; ++k) vcopy(seedU + k * 16U, rSrcU, 1, 1, 1, 8, 0);
        } else {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vcopy(seedU, rSrcU, 1, 1, 1, 8, 0);
            vcopy(seedU + 32U, rSrcU, 1, 1, 1, 8, 0);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
        vcopy(reinterpret_cast<__ubuf__ uint32_t *>(fIn[0]), seedU, 128, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }

    __gm__ T *matGm = hasFullA ? aGm : bGm;
    __gm__ T *colGm = hasColA ? aGm : bGm;
    const uint32_t totalTiles = (myRows + chunkR - 1U) / chunkR;
    const uint32_t r0Cnt = (myRows < chunkR) ? myRows : chunkR;
    if (needMat) LoadRowsReal_NI<T>(fIn[0], matGm, static_cast<uint64_t>(firstRow) * data.cols, 1U, r0Cnt * data.cols);
    LoadRowsReal_NI<T>(colBuf[0], colGm, firstRow, 1U, r0Cnt);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalTiles > 1U) {
        const uint32_t r1Cnt = (myRows - chunkR < chunkR) ? (myRows - chunkR) : chunkR;
        if (needMat) LoadRowsReal_NI<T>(fIn[1], matGm, static_cast<uint64_t>(firstRow + chunkR) * data.cols, 1U, r1Cnt * data.cols);
        LoadRowsReal_NI<T>(colBuf[1], colGm, firstRow + chunkR, 1U, r1Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
    for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t rOff = ti * chunkR;
        const uint32_t cb = (myRows - rOff < chunkR) ? (myRows - rOff) : chunkR;
        const uint32_t cnt = cb * data.cols;

        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

        if (rawRowBytes == 32U) {
            VecBrcbReal<T>(brcbExp, colBuf[s], cb);
            pipe_barrier(PIPE_V);
        } else if (rawRowBytes == 64U) {
            VecBrcbReal<T>(brcbTmp, colBuf[s], cb);
            pipe_barrier(PIPE_V);
            const uint8_t rep2 = static_cast<uint8_t>((cb + 3U) / 4U);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vcopy(reinterpret_cast<__ubuf__ uint32_t *>(brcbExp), reinterpret_cast<__ubuf__ uint32_t *>(brcbTmp), rep2, 2, 1, 8, 4);
            vcopy(reinterpret_cast<__ubuf__ uint32_t *>(brcbExp) + 8U, reinterpret_cast<__ubuf__ uint32_t *>(brcbTmp), rep2, 2, 1, 8, 4);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            pipe_barrier(PIPE_V);
        } else {
            VecBrcbReal<T>(brcbTmp, colBuf[s], cb);
            pipe_barrier(PIPE_V);
            const uint8_t rep4 = static_cast<uint8_t>((cb + 1U) / 2U);
            set_vector_mask(0ULL, 0xFFFFULL);
#pragma unroll
            for (uint32_t k = 0U; k < 4U; ++k) {
                vcopy(reinterpret_cast<__ubuf__ uint32_t *>(brcbExp) + k * 8U, reinterpret_cast<__ubuf__ uint32_t *>(brcbTmp), rep4, 4, 1, 8, 2);
            }
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            pipe_barrier(PIPE_V);
        }

        __ubuf__ T *matSrc = needMat ? fIn[s] : fIn[0];
        if (hasColB) VecDivReal<T>(fOut[s], matSrc, brcbExp, cnt);
        else         VecDivReal<T>(fOut[s], brcbExp, matSrc, cnt);

        if (ti + 2U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint32_t nROff = (ti + 2U) * chunkR;
            const uint32_t nCb = (myRows - nROff < chunkR) ? (myRows - nROff) : chunkR;
            if (needMat) LoadRowsReal_NI<T>(fIn[s], matGm, static_cast<uint64_t>(firstRow + nROff) * data.cols, 1U, nCb * data.cols);
            LoadRowsReal_NI<T>(colBuf[s], colGm, firstRow + nROff, 1U, nCb);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }

        set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        StoreRowsReal_NI<T>(oGm, static_cast<uint64_t>(firstRow + rOff) * data.cols, fOut[s], 1U, cnt);
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
    }
    pipe_barrier(PIPE_MTE3);
}

template <typename T>
__aicore__ inline __attribute__((noinline)) bool BuildSafeNarrowRecip(__ubuf__ T *invUb, __ubuf__ T *bUb,
                                            __ubuf__ float *fScr0, __ubuf__ float *fScr1,
                                            __ubuf__ float *fScr2, __ubuf__ float *fScr3,
                                            __ubuf__ float *fMinTmp, uint32_t cnt) {
    const uint8_t rep32 = static_cast<uint8_t>((cnt + 63U) / 64U); // cnt <= 1024 -> rep32 <= 16!
    vector_dup(fScr1, 1.0f, rep32, 1, 1, 8, 0);
    vector_dup(fScr0, 1.0f, rep32, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    if constexpr (sizeof(T) == 2U) {
        SetMaskCount(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
        vconv_f162f32(fScr0, reinterpret_cast<__ubuf__ half *>(bUb), 1, 1, 1, 8, 4);
        SetMaskNorm(); set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
        vdiv(fScr2, fScr1, fScr0, rep32, 1, 1, 1, 8, 8, 8);
        vabs(fScr3, fScr0, rep32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f16(reinterpret_cast<__ubuf__ half *>(invUb), fScr2, rep32, 1, 1, 4, 8);
        vcmin(fMinTmp, fScr3, rep32, 1, 1, 8, Order_t::VALUE_INDEX);
    } else {
        SetMaskCount(); set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
        vabs(fScr0, reinterpret_cast<__ubuf__ float *>(bUb), 1, 1, 1, 8, 8);
        SetMaskNorm(); set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
        vdiv(reinterpret_cast<__ubuf__ float *>(invUb), fScr1, reinterpret_cast<__ubuf__ float *>(bUb),
             rep32, 1, 1, 1, 8, 8, 8);
        vcmin(fMinTmp, fScr0, rep32, 1, 1, 8, Order_t::VALUE_INDEX);
    }
    pipe_barrier(PIPE_V);
    const uint64_t m = 0x5555555555555555ULL & ((1ULL << (2U * rep32)) - 1ULL);
    set_vector_mask(0ULL, m);
    vcmin(fMinTmp + 64U, fMinTmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    return (fMinTmp[64U] >= ((sizeof(T) == 2U) ? 6.1035e-5f : 1.0e-30f));
}

template <typename T>
__aicore__ inline __attribute__((noinline)) bool BuildSafeWideRowRecip(__ubuf__ T *invRow, __ubuf__ T *rowVec,
                                                                       __ubuf__ float *scr16K, uint32_t curC) {
    __ubuf__ float *fScr0   = scr16K;
    __ubuf__ float *fScr1   = scr16K + 512U;
    __ubuf__ float *fScr2   = scr16K + 1024U;
    __ubuf__ float *fScr3   = scr16K + 1536U;
    __ubuf__ float *fMinTmp = scr16K + 2048U;
    for (uint32_t off = 0U; off < curC; off += 512U) {
        const uint32_t cnt = (curC - off < 512U) ? (curC - off) : 512U;
        if (!BuildSafeNarrowRecip<T>(invRow + off, rowVec + off, fScr0, fScr1, fScr2, fScr3, fMinTmp, cnt)) {
            return false;
        }
    }
    return true;
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void FillFlatColReal(
    __ubuf__ T *dst, __ubuf__ T *colSrc, uint32_t &rowIdx, uint32_t &colRem, uint32_t cols, uint32_t cnt) {
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    constexpr uint32_t lShift = (sizeof(T) == 2U) ? 7U : 6U;
    uint32_t rIdx = rowIdx;
    uint32_t cRem = colRem;
    uint32_t pos = 0U;
    while (pos < cnt) {
        uint32_t seg = (cnt - pos < cRem) ? (cnt - pos) : cRem;
        const uint32_t segOrig = seg;
        T val = colSrc[rIdx];
        const uint32_t sLane = pos & (lanes - 1U);
        if (sLane != 0U) {
            const uint32_t blkBase = pos - sLane;
            const uint32_t take = (seg < lanes - sLane) ? seg : (lanes - sLane);
            const uint32_t eLane = sLane + take;
            if constexpr (sizeof(T) == 4U) {
                const uint64_t lo = ((take == 64U) ? ~0ULL : ((1ULL << take) - 1ULL)) << sLane;
                set_vector_mask(0ULL, lo);
            } else {
                uint64_t lo = 0ULL, hi = 0ULL;
                if (sLane < 64U) {
                    const uint32_t e0 = (eLane < 64U) ? eLane : 64U;
                    const uint32_t n0 = e0 - sLane;
                    lo = ((n0 == 64U) ? ~0ULL : ((1ULL << n0) - 1ULL)) << sLane;
                }
                if (eLane > 64U) {
                    const uint32_t s1 = (sLane > 64U) ? (sLane - 64U) : 0U;
                    const uint32_t n1 = (eLane - 64U) - s1;
                    hi = ((n1 == 64U) ? ~0ULL : ((1ULL << n1) - 1ULL)) << s1;
                }
                set_vector_mask(hi, lo);
            }
            vector_dup(dst + blkBase, val, 1, 1, 1, 8, 0);
            pos += take;
            seg -= take;
        }
        const uint32_t fullReps = seg >> lShift;
        if (fullReps > 0U) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(dst + pos, val, static_cast<uint8_t>(fullReps), 1, 1, 8, 0);
            pos += fullReps << lShift;
            seg -= fullReps << lShift;
        }
        if (seg > 0U) {
            if constexpr (sizeof(T) == 4U) {
                set_vector_mask(0ULL, (1ULL << seg) - 1ULL);
            } else {
                const uint64_t lo = (seg >= 64U) ? ~0ULL : ((1ULL << seg) - 1ULL);
                const uint64_t hi = (seg <= 64U) ? 0ULL : ((1ULL << (seg - 64U)) - 1ULL);
                set_vector_mask(hi, lo);
            }
            vector_dup(dst + pos, val, 1, 1, 1, 8, 0);
            pos += seg;
        }
        cRem -= segOrig;
        if (cRem == 0U) {
            ++rIdx;
            cRem = cols;
        }
    }
    rowIdx = rIdx;
    colRem = cRem;
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    pipe_barrier(PIPE_V);
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RunGenRealFlatCol(
    __gm__ T *aGm, __gm__ T *bGm, __gm__ T *oGm, const CoreTiling &data,
    uint32_t firstRow, uint32_t myRows, uint32_t alignedRows, bool hasFullA, bool hasColB) {
    ICachePreLoad(4);
    constexpr uint32_t CHUNK_E = (sizeof(T) == 2U) ? 12288U : 6144U; // 24 KB 32B-aligned flat slots!
    constexpr uint32_t COL_CAP = (sizeof(T) == 2U) ? 2048U  : 1024U; // exact multiple of qElems >= rowUnit!
    __ubuf__ T *fIn[2]       = { reinterpret_cast<__ubuf__ T *>(0U),      reinterpret_cast<__ubuf__ T *>(24576U) };
    __ubuf__ T *fOut[2]      = { reinterpret_cast<__ubuf__ T *>(65536U),  reinterpret_cast<__ubuf__ T *>(90112U) };
    __ubuf__ T *colExp       = reinterpret_cast<__ubuf__ T *>(131328U);   // 24KB L2 G1
    __ubuf__ T *fColVec      = reinterpret_cast<__ubuf__ T *>(156160U);   // 4KB
    __ubuf__ T *fInvColVec   = reinterpret_cast<__ubuf__ T *>(160256U);   // 4KB
    __ubuf__ float *fScr0    = reinterpret_cast<__ubuf__ float *>(164352U);
    __ubuf__ float *fScr1    = reinterpret_cast<__ubuf__ float *>(168448U);
    __ubuf__ float *fScr2    = reinterpret_cast<__ubuf__ float *>(172544U);
    __ubuf__ float *fScr3    = reinterpret_cast<__ubuf__ float *>(176640U);
    __ubuf__ float *fAccMin  = reinterpret_cast<__ubuf__ float *>(180736U);
    __ubuf__ float *fMinTmp  = reinterpret_cast<__ubuf__ float *>(184832U);

    __gm__ T *matGm = hasFullA ? aGm : bGm;
    __gm__ T *colGm = hasColB  ? bGm : aGm;
    const uint32_t cols = data.cols;
    if (hasColB) vector_dup(fAccMin, 1.0f, 16, 1, 1, 8, 0);

    const event_t inEv[2]  = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
    uint32_t gTi = 0U;
    bool outPending[2] = {false, false};

    for (uint32_t rChunk = 0U; rChunk < alignedRows; rChunk += COL_CAP) {
        const uint32_t chunkRows = (alignedRows - rChunk < COL_CAP) ? (alignedRows - rChunk) : COL_CAP;
        const uint32_t baseRow = firstRow + rChunk;
        const uint64_t flatStart = static_cast<uint64_t>(baseRow) * cols;
        const uint64_t chunkFlat = static_cast<uint64_t>(chunkRows) * cols;
        const uint64_t totalTiles = (chunkFlat + CHUNK_E - 1ULL) / CHUNK_E;

        LoadRowsReal<T>(fColVec, colGm, baseRow, 1U, chunkRows);
        if (hasColB) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        else         set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);

        const uint32_t c0Cnt = static_cast<uint32_t>((chunkFlat < CHUNK_E) ? chunkFlat : CHUNK_E);
        LoadRowsReal<T>(fIn[0], matGm, flatStart, 1U, c0Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (totalTiles > 1ULL) {
            const uint32_t c1Cnt = static_cast<uint32_t>((chunkFlat - CHUNK_E < CHUNK_E) ? (chunkFlat - CHUNK_E) : CHUNK_E);
            LoadRowsReal<T>(fIn[1], matGm, flatStart + CHUNK_E, 1U, c1Cnt);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        __ubuf__ T *colSrc = fColVec;
        if (hasColB) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            BuildNarrowRecipAccum<T>(fInvColVec, fColVec, fScr0, fScr1, fScr2, fScr3, fAccMin, chunkRows);
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            colSrc = fInvColVec;
        } else {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        }

        uint32_t rowIdx = 0U;
        uint32_t colRem = cols;
        for (uint64_t ti = 0ULL; ti < totalTiles; ++ti, ++gTi) {
            const uint32_t sIn  = static_cast<uint32_t>(ti & 1ULL);
            const uint32_t sOut = gTi & 1U;
            const uint64_t off  = ti * CHUNK_E;
            const uint32_t cnt  = static_cast<uint32_t>((chunkFlat - off < CHUNK_E) ? (chunkFlat - off) : CHUNK_E);

            FillFlatColReal<T>(colExp, colSrc, rowIdx, colRem, cols, cnt);

            wait_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
            if (outPending[sOut]) {
                wait_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                outPending[sOut] = false;
            }

            if (hasColB) VecMulReal<T>(fOut[sOut], fIn[sIn], colExp, cnt);
            else         VecDivReal<T>(fOut[sOut], colExp, fIn[sIn], cnt);
            pipe_barrier(PIPE_V);

            if (ti + 2ULL < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                wait_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                const uint64_t nOff = (ti + 2ULL) * CHUNK_E;
                const uint32_t nCnt = static_cast<uint32_t>((chunkFlat - nOff < CHUNK_E) ? (chunkFlat - nOff) : CHUNK_E);
                LoadRowsReal<T>(fIn[sIn], matGm, flatStart + nOff, 1U, nCnt);
                set_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
            }

            set_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
            wait_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
            StoreRowsReal<T>(oGm, flatStart + off, fOut[sOut], 1U, cnt);
            if (ti + 2ULL < totalTiles || rChunk + COL_CAP < alignedRows) {
                set_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                outPending[sOut] = true;
            }
        }
        if (rChunk + COL_CAP < alignedRows) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
        }
    }

    const bool colSafe = (!hasColB) || CheckAccumMinSafe<T>(fAccMin, fMinTmp);
    if (outPending[0]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[0]); outPending[0] = false; }
    if (outPending[1]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[1]); outPending[1] = false; }
    pipe_barrier(PIPE_MTE3);

    if (__builtin_expect(!colSafe, 0)) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        RunRealTailRows<T>(aGm, bGm, oGm, data, firstRow, myRows);
        return;
    }
    if (alignedRows < myRows) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        RunRealTailRows<T>(aGm, bGm, oGm, data, firstRow + alignedRows, myRows - alignedRows);
    }
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RunGenRealCol(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                     const CoreTiling &data) {
    ICachePreLoad(4);
    InitSocState();
    InitMovPadOne<T>();
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool bypassR = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);
    const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
    const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
    const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
    const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
    const bool hasColA  = (data.aCol == 0U);
    const bool hasColB  = (data.bCol == 0U);
    const bool needMat  = (hasFullA || hasFullB);

    __gm__ T *aGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(dividend), bypassR && hasFullA);
    __gm__ T *bGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(divisor),  bypassR && hasFullB);
    __gm__ T *oGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(out),      bypassW);

    const bool splitCol = ((data.flags & CD_FLAG_SPLIT_COL) != 0U);
    const uint32_t gStart = core * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint32_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1U : 0U);
    uint32_t firstRow = 0U, lastRow = data.rows, cBegin = 0U, cEnd = data.cols;
    if (splitCol) {
        cBegin = gStart * data.wgUnit;
        cEnd   = gEnd   * data.wgUnit;
        if (cEnd > data.cols) cEnd = data.cols;
        if (cBegin >= cEnd) return;
    } else {
        firstRow = gStart * data.wgUnit;
        lastRow  = gEnd   * data.wgUnit;
        if (lastRow > data.rows) lastRow = data.rows;
        if (firstRow >= lastRow) return;
    }
    const uint32_t myRows = lastRow - firstRow;

    const uint32_t rawRowBytes = data.cols * static_cast<uint32_t>(sizeof(T));
    if (!splitCol && (rawRowBytes == 32U || rawRowBytes == 64U || rawRowBytes == 128U) && myRows >= 128U) {
        RunGenRealColNarrow<T>(aGm, bGm, oGm, data, firstRow, myRows, rawRowBytes,
                               hasFullA, hasRowB, hasColA, hasColB, needMat);
        return;
    }

    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    constexpr uint32_t qElems = 32U / static_cast<uint32_t>(sizeof(T));
    if (!splitCol && data.wgUnit > 1U && needMat && (rawRowBytes & 31U) != 0U && data.cols >= 128U) {
        const uint32_t rowUnit = qElems / GcdPow2K(data.cols, qElems);
        const uint32_t alignedRows = (myRows / rowUnit) * rowUnit;
        if (alignedRows >= rowUnit) {
            RunGenRealFlatCol<T>(aGm, bGm, oGm, data, firstRow, myRows, alignedRows, hasFullA, hasColB);
            return;
        }
    }
    constexpr uint32_t MAT_SLOT_B = 32768U;
    constexpr uint32_t MAX_C = MAT_SLOT_B / static_cast<uint32_t>(sizeof(T)); // 16384 fp16 / 8192 fp32!

    // 100% disjoint UB floorplan (total 189,440 B < 196,608 B):
    //   needMat:  inMat[0..1] [0..65536), outMat[0..1] [65536..131072), dupRow aliases rowVec [131328..164096)
    //   !needMat: oMat[0..1]  [0..98304), dupRow [98304..131072), rowVec [131328..164096)
    //   shared:   brcbUb/fScr0..3 [164096..180480), colVec [180736..182784), invCol [182784..184832),
    //             fAccMin [184832..188928), fMinTmp [188928..189440)
    __ubuf__ T *inMat[2] = { reinterpret_cast<__ubuf__ T *>(0U), reinterpret_cast<__ubuf__ T *>(32768U) };
    const uint32_t outSlotB = needMat ? MAT_SLOT_B : 49152U;
    __ubuf__ T *oMat[2] = {
        needMat ? reinterpret_cast<__ubuf__ T *>(65536U) : reinterpret_cast<__ubuf__ T *>(0U),
        needMat ? reinterpret_cast<__ubuf__ T *>(98304U) : reinterpret_cast<__ubuf__ T *>(49152U)
    };
    __ubuf__ T *rowVec = reinterpret_cast<__ubuf__ T *>(131328U); // 32KB L2 G1
    __ubuf__ T *dupRow = needMat ? rowVec : reinterpret_cast<__ubuf__ T *>(98304U); // 32KB disjoint!
    __ubuf__ T *brcbUb = reinterpret_cast<__ubuf__ T *>(164096U); // 16KB L2 G1 (also fScr0..3 before vbrcb!)
    __ubuf__ T *colVec = reinterpret_cast<__ubuf__ T *>(180736U); // 2KB
    __ubuf__ T *invCol = reinterpret_cast<__ubuf__ T *>(182784U); // 2KB
    __ubuf__ float *fScr0   = reinterpret_cast<__ubuf__ float *>(164096U);
    __ubuf__ float *fScr1   = reinterpret_cast<__ubuf__ float *>(168192U);
    __ubuf__ float *fScr2   = reinterpret_cast<__ubuf__ float *>(172288U);
    __ubuf__ float *fScr3   = reinterpret_cast<__ubuf__ float *>(176384U);
    __ubuf__ float *fAccMin = reinterpret_cast<__ubuf__ float *>(184832U);
    __ubuf__ float *fMinTmp = reinterpret_cast<__ubuf__ float *>(188928U);

    const uint32_t spanC = cEnd - cBegin;
    const uint32_t nCPass = (spanC + MAX_C - 1U) / MAX_C;
    const uint32_t stepC = (nCPass <= 1U) ? MAX_C : (((spanC + nCPass - 1U) / nCPass + 63U) & ~63U);

    for (uint32_t c0 = cBegin; c0 < cEnd; c0 += stepC) {
        const uint32_t curC = (cEnd - c0 < stepC) ? (cEnd - c0) : stepC;
        const uint32_t padC = (curC + qElems - 1U) & ~(qElems - 1U);
        const uint32_t padRowB = padC * static_cast<uint32_t>(sizeof(T));
        const uint32_t padBlks = padRowB / 32U;
        const uint32_t slotB = needMat ? MAT_SLOT_B : outSlotB;
        uint32_t batchR = slotB / padRowB;
        if (batchR == 0U) batchR = 1U;
        if (batchR > 255U) batchR = 255U;
        const uint32_t gmStride = data.cols - curC;
        const bool canBrcb = (padBlks <= 255U);
        const bool useRowRecip = (!needMat && hasRowB && sizeof(T) == 2U);
        const bool useColRecip = (hasColB && (sizeof(T) == 2U || (needMat && !canBrcb)));
        const bool colToPipeV  = (canBrcb || useColRecip);
        __gm__ T *matGm = hasFullA ? aGm : bGm;
        __gm__ T *colGm = hasColA ? aGm : bGm;

        const uint32_t chunk0Rows = (myRows < 512U) ? myRows : 512U;
        const uint32_t tiles0 = (chunk0Rows + batchR - 1U) / batchR;
        if (hasRowA || hasRowB) {
            LoadRowsReal_NI<T>(rowVec, hasRowB ? bGm : aGm, c0, 1U, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        }
        LoadRowsReal_NI<T>(colVec, colGm, firstRow, 1U, chunk0Rows);
        if (colToPipeV) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        else            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        if (needMat) {
            const uint32_t r0Cnt = (chunk0Rows < batchR) ? chunk0Rows : batchR;
            LoadRowsReal_NI<T>(inMat[0], matGm, static_cast<uint64_t>(firstRow) * data.cols + c0, r0Cnt, curC, gmStride);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (tiles0 > 1U) {
                const uint32_t r1Cnt = (chunk0Rows - batchR < batchR) ? (chunk0Rows - batchR) : batchR;
                LoadRowsReal_NI<T>(inMat[1], matGm, static_cast<uint64_t>(firstRow + batchR) * data.cols + c0, r1Cnt, curC, gmStride);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
        }
        bool fastRowB = false;
        if (hasRowA || hasRowB) {
            const uint8_t accRepC = (curC >= 1024U) ? 16U : static_cast<uint8_t>((curC + 63U) / 64U);
            if (useRowRecip) vector_dup(fAccMin, 1.0f, accRepC, 1, 1, 8, 0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            if (useRowRecip) {
                BuildNarrowRecipAccum<T>(dupRow, rowVec, fScr0, fScr1, fScr2, fScr3, fAccMin, curC);
                fastRowB = CheckAccumMinSafe<T>(fAccMin, fMinTmp, curC);
            }
        }

        uint32_t gTi = 0U;
        bool outPending[2] = {false, false};
        const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
        const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
        const uint32_t nVecs = (padC + lanes - 1U) / lanes;

        for (uint32_t rChunk = 0U; rChunk < myRows; rChunk += 512U) {
            const uint32_t chunkRows = (myRows - rChunk < 512U) ? (myRows - rChunk) : 512U;
            const uint32_t baseRow = firstRow + rChunk;
            const uint32_t totalTiles = (chunkRows + batchR - 1U) / batchR;

            if (rChunk > 0U) {
                LoadRowsReal_NI<T>(colVec, colGm, baseRow, 1U, chunkRows);
                if (colToPipeV) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                else            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
                if (needMat) {
                    const uint32_t r0Cnt = (chunkRows < batchR) ? chunkRows : batchR;
                    LoadRowsReal_NI<T>(inMat[0], matGm, static_cast<uint64_t>(baseRow) * data.cols + c0, r0Cnt, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    if (totalTiles > 1U) {
                        const uint32_t r1Cnt = (chunkRows - batchR < batchR) ? (chunkRows - batchR) : batchR;
                        LoadRowsReal_NI<T>(inMat[1], matGm, static_cast<uint64_t>(baseRow + batchR) * data.cols + c0, r1Cnt, curC, gmStride);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    }
                }
            }

            bool colRecipSafe = false;
            if (useColRecip) {
                const uint8_t accRepCol = (chunkRows >= 1024U) ? 16U : static_cast<uint8_t>((chunkRows + 63U) / 64U);
                vector_dup(fAccMin, 1.0f, accRepCol, 1, 1, 8, 0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                BuildNarrowRecipAccum<T>(invCol, colVec, fScr0, fScr1, fScr2, fScr3, fAccMin, chunkRows);
                colRecipSafe = CheckAccumMinSafe<T>(fAccMin, fMinTmp, chunkRows);
                if (canBrcb) {
                    VecBrcbReal<T>(brcbUb, colRecipSafe ? invCol : colVec, chunkRows);
                    pipe_barrier(PIPE_V);
                }
            } else if (canBrcb) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                VecBrcbReal<T>(brcbUb, colVec, chunkRows);
                pipe_barrier(PIPE_V);
            } else {
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
            }

            for (uint32_t ti = 0U; ti < totalTiles; ++ti, ++gTi) {
                const uint32_t sIn  = ti & 1U;
                const uint32_t sOut = gTi & 1U;
                const uint32_t rOff = ti * batchR;
                const uint32_t cb = (chunkRows - rOff < batchR) ? (chunkRows - rOff) : batchR;

                if (needMat) wait_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                if (outPending[sOut]) {
                    wait_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                    outPending[sOut] = false;
                }

                if (canBrcb) {
                    __ubuf__ T *bc = brcbUb + rOff * qElems;
                    for (uint32_t j = 0U; j < nVecs; ++j) {
                        const uint32_t rem = padC - j * lanes;
                        if (rem < lanes) SetPartialMaskReal<T>(rem);
                        if (hasColB) {
                            __ubuf__ T *srcA = hasFullA ? (inMat[sIn] + j * lanes) : (rowVec + j * lanes);
                            const uint8_t s0Rep = hasFullA ? static_cast<uint8_t>(padBlks) : 0U;
                            if (colRecipSafe) {
                                vmul(oMat[sOut] + j * lanes, srcA, bc,
                                     static_cast<uint8_t>(cb), 1, 1, 0, static_cast<uint8_t>(padBlks), s0Rep, 1);
                            } else {
                                vdiv(oMat[sOut] + j * lanes, srcA, bc,
                                     static_cast<uint8_t>(cb), 1, 1, 0, static_cast<uint8_t>(padBlks), s0Rep, 1);
                            }
                        } else if (fastRowB) {
                            vmul(oMat[sOut] + j * lanes, dupRow + j * lanes, bc,
                                 static_cast<uint8_t>(cb), 1, 1, 0, static_cast<uint8_t>(padBlks), 0U, 1);
                        } else {
                            __ubuf__ T *srcB = hasFullB ? (inMat[sIn] + j * lanes) : (rowVec + j * lanes);
                            const uint8_t s1Rep = hasFullB ? static_cast<uint8_t>(padBlks) : 0U;
                            vdiv(oMat[sOut] + j * lanes, bc, srcB,
                                 static_cast<uint8_t>(cb), 1, 0, 1, static_cast<uint8_t>(padBlks), 1, s1Rep);
                        }
                    }
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                } else if (hasColB) {
                    if (useColRecip && __builtin_expect(colRecipSafe, 1)) {
                        for (uint32_t r = 0U; r < cb; ++r) {
                            __ubuf__ T *outR = oMat[sOut] + r * padC;
                            __ubuf__ T *srcA = hasFullA ? (inMat[sIn] + r * padC) : rowVec;
                            VecMulsReal<T>(outR, srcA, invCol[rOff + r], padC);
                        }
                    } else if (!useColRecip) {
                        constexpr float minSafe = (sizeof(T) == 2U) ? 6.1035e-5f : 1.0e-30f;
                        constexpr float maxSafe = (sizeof(T) == 2U) ? 16384.0f   : 1.0e30f;
                        for (uint32_t r = 0U; r < cb; ++r) {
                            __ubuf__ T *outR = oMat[sOut] + r * padC;
                            __ubuf__ T *srcA = hasFullA ? (inMat[sIn] + r * padC) : rowVec;
                            T cVal = colVec[rOff + r];
                            const float bf = static_cast<float>(cVal);
                            const float af = (bf < 0.0f) ? -bf : bf;
                            if (__builtin_expect(af >= minSafe && af <= maxSafe, 1)) {
                                VecMulsReal<T>(outR, srcA, static_cast<T>(1.0f / bf), padC);
                            } else {
                                VecDupReal<T>(dupRow, cVal, padC);
                                pipe_barrier(PIPE_V);
                                VecDivReal<T>(outR, srcA, dupRow, padC);
                                pipe_barrier(PIPE_V);
                            }
                        }
                    } else {
                        for (uint32_t r = 0U; r < cb; ++r) {
                            __ubuf__ T *outR = oMat[sOut] + r * padC;
                            __ubuf__ T *srcA = hasFullA ? (inMat[sIn] + r * padC) : rowVec;
                            VecDupReal<T>(dupRow, colVec[rOff + r], padC);
                            pipe_barrier(PIPE_V);
                            VecDivReal<T>(outR, srcA, dupRow, padC);
                            pipe_barrier(PIPE_V);
                        }
                    }
                } else if (fastRowB) {
                    for (uint32_t r = 0U; r < cb; ++r) {
                        __ubuf__ T *outR = oMat[sOut] + r * padC;
                        VecMulsReal<T>(outR, dupRow, colVec[rOff + r], padC);
                    }
                } else {
                    for (uint32_t r = 0U; r < cb; ++r) {
                        __ubuf__ T *outR = oMat[sOut] + r * padC;
                        T cVal = colVec[rOff + r];
                        VecDupReal<T>(dupRow, cVal, padC);
                        pipe_barrier(PIPE_V);
                        __ubuf__ T *srcB = hasFullB ? (inMat[sIn] + r * padC) : rowVec;
                        VecDivReal<T>(outR, dupRow, srcB, padC);
                        pipe_barrier(PIPE_V);
                    }
                }

                if (needMat && ti + 2U < totalTiles) {
                    set_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                    wait_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                    const uint32_t nROff = (ti + 2U) * batchR;
                    const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                    LoadRowsReal<T>(inMat[sIn], matGm, static_cast<uint64_t>(baseRow + nROff) * data.cols + c0, nCb, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                }

                set_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                wait_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                StoreRowsReal<T>(oGm, static_cast<uint64_t>(baseRow + rOff) * data.cols + c0, oMat[sOut], cb, curC, gmStride);
                if (ti + 2U < totalTiles || rChunk + 512U < myRows) {
                    set_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                    outPending[sOut] = true;
                }
            }

            if (rChunk + 512U < myRows) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                if (!canBrcb) {
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                }
            }
        }
        if (outPending[0]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[0]); outPending[0] = false; }
        if (outPending[1]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[1]); outPending[1] = false; }
        pipe_barrier(PIPE_MTE3);
        if (c0 + stepC < cEnd) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
    }
}

// ============================================================================
// ULTRA-FAST COMPLEX64 PRIMITIVES
// - Bank-conflict-free scatter_vnchwconv_b32 deinterleave / interleave (4 cyc/rep!)
// - 1-vdiv + vmla fast complex division + 1-cyc/rep vcmin shadow underflow guard!
// ============================================================================

__aicore__ inline void DeinterleaveC64_Vnchw(__ubuf__ float *reDst, __ubuf__ float *imDst,
                                             __ubuf__ float *src, uint8_t rep) {
    uint64_t srcList[16];
    uint64_t dstList[16];
    const uint64_t sBase = reinterpret_cast<uint64_t>(src);
    const uint64_t rBase = reinterpret_cast<uint64_t>(reDst);
    const uint64_t iBase = reinterpret_cast<uint64_t>(imDst);
#pragma unroll
    for (uint32_t j = 0U; j < 16U; ++j) {
        srcList[j] = sBase + static_cast<uint64_t>(j) * 32ULL;
    }
#pragma unroll
    for (uint32_t c = 0U; c < 4U; ++c) {
        dstList[4U * c + 0U] = rBase + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        dstList[4U * c + 1U] = rBase + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
        dstList[4U * c + 2U] = iBase + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        dstList[4U * c + 3U] = iBase + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
    }
    set_va_reg_sb(VA0, dstList);
    set_va_reg_sb(VA1, dstList + 8);
    set_va_reg_sb(VA2, srcList);
    set_va_reg_sb(VA3, srcList + 8);
    const uint16_t dStride = (rep == 1U) ? 0U : 8U;
    const uint16_t sStride = (rep == 1U) ? 0U : 16U;
    scatter_vnchwconv_b32(VA0, VA2, rep, dStride, sStride);
}

__aicore__ inline void InterleaveC64_Vnchw(__ubuf__ float *dst, __ubuf__ float *reSrc,
                                           __ubuf__ float *imSrc, uint8_t rep) {
    uint64_t srcList[16];
    uint64_t dstList[16];
    const uint64_t dBase = reinterpret_cast<uint64_t>(dst);
    const uint64_t rBase = reinterpret_cast<uint64_t>(reSrc);
    const uint64_t iBase = reinterpret_cast<uint64_t>(imSrc);
#pragma unroll
    for (uint32_t c = 0U; c < 4U; ++c) {
        srcList[2U * c + 0U]      = rBase + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        srcList[2U * c + 1U]      = iBase + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        srcList[8U + 2U * c + 0U] = rBase + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
        srcList[8U + 2U * c + 1U] = iBase + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
    }
#pragma unroll
    for (uint32_t c = 0U; c < 8U; ++c) {
        dstList[2U * c + 0U] = dBase + static_cast<uint64_t>(c) * 32ULL;
        dstList[2U * c + 1U] = dBase + static_cast<uint64_t>(c + 8U) * 32ULL;
    }
    set_va_reg_sb(VA0, dstList);
    set_va_reg_sb(VA1, dstList + 8);
    set_va_reg_sb(VA2, srcList);
    set_va_reg_sb(VA3, srcList + 8);
    const uint16_t dStride = (rep == 1U) ? 0U : 16U;
    const uint16_t sStride = (rep == 1U) ? 0U : 8U;
    scatter_vnchwconv_b32(VA0, VA2, rep, dStride, sStride);
}

__aicore__ inline void BuildDeintDstList(uint64_t *L, __ubuf__ float *reDst, __ubuf__ float *imDst) {
    const uint64_t rB = reinterpret_cast<uint64_t>(reDst);
    const uint64_t iB = reinterpret_cast<uint64_t>(imDst);
#pragma unroll
    for (uint32_t c = 0U; c < 4U; ++c) {
        L[4U * c + 0U] = rB + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        L[4U * c + 1U] = rB + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
        L[4U * c + 2U] = iB + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        L[4U * c + 3U] = iB + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
    }
}

__aicore__ inline void BuildIntSrcList(uint64_t *L, __ubuf__ float *reSrc, __ubuf__ float *imSrc) {
    const uint64_t rB = reinterpret_cast<uint64_t>(reSrc);
    const uint64_t iB = reinterpret_cast<uint64_t>(imSrc);
#pragma unroll
    for (uint32_t c = 0U; c < 4U; ++c) {
        L[2U * c + 0U]      = rB + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        L[2U * c + 1U]      = iB + static_cast<uint64_t>(2U * c + 0U) * 32ULL;
        L[8U + 2U * c + 0U] = rB + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
        L[8U + 2U * c + 1U] = iB + static_cast<uint64_t>(2U * c + 1U) * 32ULL;
    }
}

__aicore__ inline void BuildDeintSrcList(uint64_t *L, __ubuf__ float *src) {
    const uint64_t sB = reinterpret_cast<uint64_t>(src);
#pragma unroll
    for (uint32_t j = 0U; j < 16U; ++j) L[j] = sB + static_cast<uint64_t>(j) * 32ULL;
}

__aicore__ inline void BuildIntDstList(uint64_t *L, __ubuf__ float *dst) {
    const uint64_t dB = reinterpret_cast<uint64_t>(dst);
#pragma unroll
    for (uint32_t c = 0U; c < 8U; ++c) {
        L[2U * c + 0U] = dB + static_cast<uint64_t>(c) * 32ULL;
        L[2U * c + 1U] = dB + static_cast<uint64_t>(c + 8U) * 32ULL;
    }
}

__aicore__ inline __attribute__((noinline)) void DeinterleaveC64_NI(__ubuf__ float *reDst, __ubuf__ float *imDst,
                                                                    __ubuf__ float *src, uint8_t rep) {
    DeinterleaveC64_Vnchw(reDst, imDst, src, rep);
}

__aicore__ inline __attribute__((noinline)) void InterleaveC64_NI(__ubuf__ float *dst, __ubuf__ float *reSrc,
                                                                  __ubuf__ float *imSrc, uint8_t rep) {
    InterleaveC64_Vnchw(dst, reSrc, imSrc, rep);
}

__aicore__ inline __attribute__((noinline)) void PadC64TailTo64(__ubuf__ float *buf, uint32_t cnt) {
    const uint32_t tailC = cnt & 63U;
    if (tailC == 0U) return;
    const uint32_t rep = (cnt + 63U) / 64U;
    const uint32_t rem = 2U * tailC;
    __ubuf__ float *lastBlk = buf + (rep - 1U) * 128U;
    if (rem < 64U) {
        set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
        vector_dup(lastBlk, 1.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(lastBlk + 64U, 1.0f, 1, 1, 1, 8, 0);
    } else if (rem == 64U) {
        vector_dup(lastBlk + 64U, 1.0f, 1, 1, 1, 8, 0);
    } else {
        set_vector_mask(0ULL, ~((1ULL << (rem - 64U)) - 1ULL));
        vector_dup(lastBlk + 64U, 1.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
    pipe_barrier(PIPE_V);
}

// Fast 1-vdiv complex division + zero-mask 2-cyc/rep vmin shadow underflow tracker!
__aicore__ inline void ComputeC64FastDiv(
    __ubuf__ float *outRe, __ubuf__ float *outIm,
    __ubuf__ float *ar, __ubuf__ float *ai, __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    __ubuf__ float *oneVec, __ubuf__ float *accMin, uint8_t rep) {
    vmul(t0, br, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(t2, ar, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3, ai, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(t1, ar, bi, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmla(t0, bi, bi, rep, 1, 1, 1, 8, 8, 8);
    vmla(t2, ai, bi, rep, 1, 1, 1, 8, 8, 8);
    vsub(t3, t3, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vdiv(t1, oneVec, t0, rep, 1, 1, 1, 8, 8, 8);
    vmin(accMin, accMin, t0, rep, 1, 1, 1, 8, 8, 8); // 2 cyc/rep, zero mask stall!
    pipe_barrier(PIPE_V);

    vmin(accMin, accMin, t1, rep, 1, 1, 1, 8, 8, 8);
    vmul(outRe, t2, t1, rep, 1, 1, 1, 8, 8, 8);
    vmul(outIm, t3, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// Fast 1-vdiv when dividend is scalar (aRe, aIm) + zero-mask vmin shadow tracker!
__aicore__ inline void ComputeC64FastScalarADiv(
    __ubuf__ float *outRe, __ubuf__ float *outIm,
    float aRe, float aIm, __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3, __ubuf__ float *t4,
    __ubuf__ float *oneVec, __ubuf__ float *accMin, uint8_t rep) {
    float negARe = -aRe;
    vmul(t0, br, br, rep, 1, 1, 1, 8, 8, 8);
    vmuls(t2, br, aRe, rep, 1, 1, 8, 8);
    vmuls(t1, bi, aIm, rep, 1, 1, 8, 8);
    vmuls(t3, br, aIm, rep, 1, 1, 8, 8);
    vmuls(t4, bi, negARe, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmla(t0, bi, bi, rep, 1, 1, 1, 8, 8, 8);
    vadd(t2, t2, t1, rep, 1, 1, 1, 8, 8, 8);
    vadd(t3, t3, t4, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vdiv(t1, oneVec, t0, rep, 1, 1, 1, 8, 8, 8);
    vmin(accMin, accMin, t0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmin(accMin, accMin, t1, rep, 1, 1, 1, 8, 8, 8);
    vmul(outRe, t2, t1, rep, 1, 1, 1, 8, 8, 8);
    vmul(outIm, t3, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void StartMinDenomVec(__ubuf__ float *denom, __ubuf__ float *tmp, uint8_t rep) {
    vcmin(tmp, denom, rep, 1, 1, 8, Order_t::VALUE_INDEX);
    pipe_barrier(PIPE_V);
    const uint64_t m = (rep >= 32U) ? 0x5555555555555555ULL
                                    : (0x5555555555555555ULL & ((1ULL << (2U * rep)) - 1ULL));
    set_vector_mask(0ULL, m);
    vcmin(tmp + 64U, tmp, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

__aicore__ inline bool FinishMinDenomVec(__ubuf__ float *tmp, float thresh = 1.0e-30f) {
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    return (tmp[64U] >= thresh);
}

__aicore__ inline __attribute__((noinline)) bool CheckDenomVecSafe(__ubuf__ float *denom, __ubuf__ float *tmp,
                                                                   uint8_t rep, float thresh = 1.0e-30f) {
    StartMinDenomVec(denom, tmp, rep);
    return FinishMinDenomVec(tmp, thresh);
}

// Max-scaled 1D Complex64 reciprocal: exact for ALL |b| in [1e-34, 1e+34] (ZERO underflow at |b|=1e-18!).
// Writes min(max(|re|,|im|), max(|outRe|,|outIm|)) into safeScaleOut so a single vmin >= 1e-34f guards BOTH tiny & huge!
__aicore__ inline __attribute__((noinline)) void ComputeC64SafeRecip1D(
    __ubuf__ float *outRe, __ubuf__ float *outIm, __ubuf__ float *safeScaleOut,
    __ubuf__ float *inRe, __ubuf__ float *inIm,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3, uint8_t rep) {
    vabs(t0, inRe, rep, 1, 1, 8, 8);
    vabs(t1, inIm, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(safeScaleOut, t0, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(t0, inRe, safeScaleOut, rep, 1, 1, 1, 8, 8, 8);
    vdiv(t1, inIm, safeScaleOut, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(t2, t0, t0, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3, t1, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t2, t2, t3, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(t0, t0, t2, rep, 1, 1, 1, 8, 8, 8);
    vdiv(t1, t1, t2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(outRe, t0, safeScaleOut, rep, 1, 1, 1, 8, 8, 8);
    vdiv(t3,    t1, safeScaleOut, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(outIm, t3, -1.0f, rep, 1, 1, 8, 8);
    vabs(t0, outRe, rep, 1, 1, 8, 8);
    vabs(t1, t3,    rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(t2, t0, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(safeScaleOut, safeScaleOut, t2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline __attribute__((noinline)) void ComputeC64SmithDiv(
    __ubuf__ float *outRe, __ubuf__ float *outIm,
    __ubuf__ float *ar, __ubuf__ float *ai, __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3, uint8_t rep) {
    vabs(t0, br, rep, 1, 1, 8, 8);
    vabs(t1, bi, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(t2, t0, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vdiv(t0, br, t2, rep, 1, 1, 1, 8, 8, 8);
    vdiv(t1, bi, t2, rep, 1, 1, 1, 8, 8, 8);
    vdiv(outRe, ar, t2, rep, 1, 1, 1, 8, 8, 8);
    vdiv(outIm, ai, t2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(t2, t0, t0, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3, t1, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t2, t2, t3, rep, 1, 1, 1, 8, 8, 8);
    vmul(ar, outRe, t0, rep, 1, 1, 1, 8, 8, 8);
    vmul(ai, outIm, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(t3, outIm, t0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(t0, outRe, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(ar, ar, ai, rep, 1, 1, 1, 8, 8, 8);
    vsub(t3, t3, t0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vdiv(outRe, ar, t2, rep, 1, 1, 1, 8, 8, 8);
    vdiv(outIm, t3, t2, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline __attribute__((noinline)) void ComputeScalarC64Recip(float br, float bi, float &cRe, float &cIm,
                                             float &sbr, float &sbi, float &mOut, float &invDenom, bool &fastOk) {
    const float abr = (br < 0.0f) ? -br : br;
    const float abi = (bi < 0.0f) ? -bi : bi;
    const float m = (abr >= abi) ? abr : abi;
    if (m >= 1.0e-15f && m <= 1.0e15f) {
        fastOk = true;
        const float invD = 1.0f / (br * br + bi * bi);
        cRe = br * invD;
        cIm = -bi * invD;
        sbr = 0.0f; sbi = 0.0f; mOut = 1.0f; invDenom = 1.0f;
    } else {
        sbr = br / m;
        sbi = bi / m;
        invDenom = 1.0f / (sbr * sbr + sbi * sbi);
        if (m >= 1.0e-30f && m <= 1.0e30f) {
            fastOk = true;
            const float scale = invDenom / m;
            cRe = sbr * scale;
            cIm = -sbi * scale;
            mOut = 1.0f;
        } else {
            fastOk = false;
            cRe = 0.0f; cIm = 0.0f;
            mOut = m;
        }
    }
}

__aicore__ inline void ComputeC64MulScalar(
    __ubuf__ float *outRe, __ubuf__ float *outIm,
    __ubuf__ float *ar, __ubuf__ float *ai,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    uint8_t rep, float cRe, float cIm, float sbr, float sbi, float mVal, float invDenom, bool fastOk) {
    if (__builtin_expect(fastOk, 1)) {
        float negCIm = -cIm;
        vmuls(t0, ar, cRe, rep, 1, 1, 8, 8);
        vmuls(t1, ai, negCIm, rep, 1, 1, 8, 8);
        vmuls(t2, ai, cRe, rep, 1, 1, 8, 8);
        vmuls(t3, ar, cIm, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(outRe, t0, t1, rep, 1, 1, 1, 8, 8, 8);
        vadd(outIm, t2, t3, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        vector_dup(t0, mVal, rep, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vdiv(t2, ar, t0, rep, 1, 1, 1, 8, 8, 8);
        vdiv(t3, ai, t0, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        float kRe = sbr * invDenom;
        float kIm = sbi * invDenom;
        float negKIm = -kIm;
        vmuls(t0, t2, kRe, rep, 1, 1, 8, 8);
        vmuls(t1, t3, kIm, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(outRe, t0, t1, rep, 1, 1, 1, 8, 8, 8);
        vmuls(t0, t3, kRe, rep, 1, 1, 8, 8);
        vmuls(t1, t2, negKIm, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(outIm, t0, t1, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void ComputeC64MulVec(
    __ubuf__ float *outRe, __ubuf__ float *outIm,
    __ubuf__ float *ar, __ubuf__ float *ai,
    __ubuf__ float *cRe, __ubuf__ float *cIm, __ubuf__ float *negCIm, uint8_t rep) {
    vmul(outRe, ar, cRe, rep, 1, 1, 1, 8, 8, 8);
    vmul(outIm, ai, cRe, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmla(outRe, ai, negCIm, rep, 1, 1, 1, 8, 8, 8);
    vmla(outIm, ar, cIm, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// 0-conflict 3-layer Complex64 multiply with dual-phase row operands (NO vmla, 0% RR, 0% RW!):
// Inputs in L1: ar(G0), ai(G1), rRe0(G0), rRe1(G1), rIm0(G0), rIm1(G1); temps t0..t3 in L2 (G0,G1,G0,G1);
// outputs written back to outRe(L1G0), outIm(L1G1).
__aicore__ inline void ComputeC64MulVecDual_0C(
    __ubuf__ float *outRe, __ubuf__ float *outIm,
    __ubuf__ float *ar, __ubuf__ float *ai,
    __ubuf__ float *rRe0, __ubuf__ float *rRe1, __ubuf__ float *rIm0, __ubuf__ float *rIm1,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3, uint8_t rep) {
    vmul(t0, ar, rRe1, rep, 1, 1, 1, 8, 8, 8);
    vmul(t1, ai, rIm0, rep, 1, 1, 1, 8, 8, 8);
    vmul(t2, ai, rRe0, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3, ar, rIm1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(outRe, t0, t1, rep, 1, 1, 1, 8, 8, 8);
    vadd(outIm, t2, t3, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// No-vmla Complex64 multiply without negCIm (used in RunNarrowComplex64):
// (ar + i*ai) * (cRe + i*cIm) = (ar*cRe - ai*cIm) + i*(ai*cRe + ar*cIm).
__aicore__ inline void ComputeC64MulVec_NoVmla(
    __ubuf__ float *outRe, __ubuf__ float *outIm,
    __ubuf__ float *ar, __ubuf__ float *ai,
    __ubuf__ float *cRe, __ubuf__ float *cIm,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3, uint8_t rep) {
    vmul(t0, ar, cRe, rep, 1, 1, 1, 8, 8, 8);
    vmul(t1, ai, cIm, rep, 1, 1, 1, 8, 8, 8);
    vmul(t2, ai, cRe, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3, ar, cIm, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(outRe, t0, t1, rep, 1, 1, 1, 8, 8, 8);
    vadd(outIm, t2, t3, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// 3-layer 0-RW-conflict Complex64 fast division for 1D Linear (NO vmla, 4-wave fused sq0/sq1, 0% RR on outRe/outIm!):
// Inputs in L1: ar(G0), ai(G1), br(G1), bi(G0); L2: t0(G0), t1(G1), t2(G0), t3(G1), sq0(G0), sq1(G1), oneVec(G1), accMin(G1);
// Outputs written to t0(L2G0) and t1(L2G1); invD remains in br(L1G1) for ti==0 overflow check!
__aicore__ inline void ComputeC64FastDiv_Lin0C(
    __ubuf__ float *ar, __ubuf__ float *ai, __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    __ubuf__ float *sq0, __ubuf__ float *sq1,
    __ubuf__ float *oneVec, __ubuf__ float *accMin, uint8_t rep) {
    vmul(t0,  ar, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(t1,  ai, bi, rep, 1, 1, 1, 8, 8, 8);
    vmul(t2,  ai, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3,  ar, bi, rep, 1, 1, 1, 8, 8, 8);
    vmul(sq0, br, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(sq1, bi, bi, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(ar, t0,  t1,  rep, 1, 1, 1, 8, 8, 8); // numRe -> L1G0 (0% RR, 0% RW)
    vsub(bi, t2,  t3,  rep, 1, 1, 1, 8, 8, 8); // numIm -> L1G0 (0% RR, 0% RW, opposes invD L1G1!)
    vadd(t0, sq0, sq1, rep, 1, 1, 1, 8, 8, 8); // denom -> L2G0 (0% RR, 0% RW)
    pipe_barrier(PIPE_V);

    vdiv(br, oneVec, t0, rep, 1, 1, 1, 8, 8, 8);       // invD -> L1G1 (oneVec L2G1, t0 L2G0 -> 0% RR, 0% RW!)
    vmin(accMin, accMin, t0, rep, 1, 1, 1, 8, 8, 8);   // accMin L2G1, t0 L2G0 -> 0% RR!
    pipe_barrier(PIPE_V);

    vmul(t0, ar, br, rep, 1, 1, 1, 8, 8, 8); // outRe -> L2G0 (ar L1G0, br L1G1 -> 0% RR, 0% RW!)
    vmul(t1, bi, br, rep, 1, 1, 1, 8, 8, 8); // outIm -> L2G1 (bi L1G0, br L1G1 -> 0% RR, 0% RW!)
    pipe_barrier(PIPE_V);
}

// 3-layer 0-RW-conflict scalar-A / vector-B fast division for 1D Linear (NO vmla, 0% RR on BOTH outRe & outIm!):
// Inputs in L1: br(G1), bi(G0), scratch ar(L1G0), ai(L1G1); L2: t0(G0), t1(G1), t2(G0), t3(G1), sq1(G1), oneVec(G1), accMin(G1);
// Outputs written to t0(L2G0) and t1(L2G1); invD remains in ar(L1G0) for ti==0 overflow check!
__aicore__ inline void ComputeC64FastScalarADiv_Lin0C(
    float aRe, float aIm,
    __ubuf__ float *ar, __ubuf__ float *ai, __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3, __ubuf__ float *sq1,
    __ubuf__ float *oneVec, __ubuf__ float *accMin, uint8_t rep) {
    float negARe = -aRe;
    vmuls(t0, br, aRe, rep, 1, 1, 8, 8);
    vmuls(t1, bi, aIm, rep, 1, 1, 8, 8);
    vmuls(t2, br, aIm, rep, 1, 1, 8, 8);
    vmuls(t3, bi, negARe, rep, 1, 1, 8, 8);
    vmul(ar, br, br, rep, 1, 1, 1, 8, 8, 8); // br(L1G1) -> ar(L1G0): 0% RW!
    vmul(ai, bi, bi, rep, 1, 1, 1, 8, 8, 8); // bi(L1G0) -> ai(L1G1): 0% RW!
    pipe_barrier(PIPE_V);

    vadd(br,  t0, t1, rep, 1, 1, 1, 8, 8, 8); // numRe -> L1G1 (0% RR, 0% RW)
    vadd(sq1, t2, t3, rep, 1, 1, 1, 8, 8, 8); // numIm -> L2G1 (0% RR, 0% RW, opposes invD L1G0!)
    vadd(t0,  ar, ai, rep, 1, 1, 1, 8, 8, 8); // denom -> L2G0 (0% RR, 0% RW)
    pipe_barrier(PIPE_V);

    vdiv(ar, oneVec, t0, rep, 1, 1, 1, 8, 8, 8);     // invD -> L1G0 (oneVec L2G1, t0 L2G0 -> 0% RR, 0% RW!)
    vmin(accMin, accMin, t0, rep, 1, 1, 1, 8, 8, 8); // accMin L2G1, t0 L2G0 -> 0% RR!
    pipe_barrier(PIPE_V);

    vmul(t0, br,  ar, rep, 1, 1, 1, 8, 8, 8); // outRe -> L2G0 (br L1G1, ar L1G0 -> 0% RR, 0% RW!)
    vmul(t1, sq1, ar, rep, 1, 1, 1, 8, 8, 8); // outIm -> L2G1 (sq1 L2G1, ar L1G0 -> 0% RR, 0% RW!)
    pipe_barrier(PIPE_V);
}

// 3-layer 0-conflict 2D IROW fast division (a = dual-phase rowRe/rowIm in L1, b = br(L1G0)/bi(L1G1)):
// denomBuf = (cb==1) ? (outS[s]+64) [L0G1] : t5 [L2G1]; invDBuf = (cb==1) ? outS[s] [L0G0] : t4 [L2G0];
// outputs written to t0(L2G0), t1(L2G1) so Interleave -> outR(L0) has 0% bank conflict!
__aicore__ inline void ComputeC64FastDiv_Irow0C(
    __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *rRe0, __ubuf__ float *rRe1, __ubuf__ float *rIm0, __ubuf__ float *rIm1,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    __ubuf__ float *t4, __ubuf__ float *t5, __ubuf__ float *denomBuf, __ubuf__ float *invDBuf,
    __ubuf__ float *oneVec, __ubuf__ float *accMin, uint8_t rep) {
    vmul(t0, br, rRe1, rep, 1, 1, 1, 8, 8, 8); // 0% RR, 0% RW
    vmul(t1, bi, rIm0, rep, 1, 1, 1, 8, 8, 8); // 0% RR, 0% RW
    vmul(t2, br, rIm1, rep, 1, 1, 1, 8, 8, 8); // 0% RR, 0% RW
    vmul(t3, bi, rRe0, rep, 1, 1, 1, 8, 8, 8); // 0% RR, 0% RW
    vmul(t4, br, br, rep, 1, 1, 1, 8, 8, 8);   // 0% RW
    vmul(t5, bi, bi, rep, 1, 1, 1, 8, 8, 8);   // 0% RW
    pipe_barrier(PIPE_V);

    vadd(br, t0, t1, rep, 1, 1, 1, 8, 8, 8);       // numRe -> L1G0 (0% RR, 0% RW)
    vsub(bi, t2, t3, rep, 1, 1, 1, 8, 8, 8);       // numIm -> L1G1 (0% RR, 0% RW)
    vadd(denomBuf, t4, t5, rep, 1, 1, 1, 8, 8, 8); // denom -> L0G1 (cb==1) or L2G1 (cb>1)
    pipe_barrier(PIPE_V);

    vdiv(invDBuf, oneVec, denomBuf, rep, 1, 1, 1, 8, 8, 8); // invD -> L0G0 (cb==1) or L2G0 (cb>1): 0% RR, 0% RW!
    vmin(accMin, accMin, denomBuf, rep, 1, 1, 1, 8, 8, 8);  // accMin L2G0, denom G1 -> 0% RR!
    pipe_barrier(PIPE_V);

    vmul(t0, br, invDBuf, rep, 1, 1, 1, 8, 8, 8); // outRe -> L2G0 (0% RR, 0% RW!)
    vmul(t1, bi, invDBuf, rep, 1, 1, 1, 8, 8, 8); // outIm -> L2G1 (0% RW!)
    pipe_barrier(PIPE_V);
}

// 3-layer 0-RW-conflict Complex64 fast division that PRESERVES aRe/aIm (used in RunNarrowComplex64, NO vmla!):
// Inputs: aRe(L1G1), aIm(L1G0) [PRESERVED!], br(L1G0), bi(L1G1) [clobbered], t0..t3(L2 G0/G1/G0/G1),
// outScratch(L0 16KB), oneVec(L1G1), accMin(L1G1); outputs written to t2(L2G0), t3(L2G1).
__aicore__ inline void ComputeC64FastDiv_PreserveA_0C(
    __ubuf__ float *aRe, __ubuf__ float *aIm, __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    __ubuf__ float *outScratch, __ubuf__ float *oneVec, __ubuf__ float *accMin, uint8_t rep) {
    __ubuf__ float *sq0 = outScratch;
    __ubuf__ float *sq1 = outScratch + 2048U;
    vmul(t0,  aRe, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(t1,  aIm, bi, rep, 1, 1, 1, 8, 8, 8);
    vmul(t2,  aIm, br, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3,  aRe, bi, rep, 1, 1, 1, 8, 8, 8);
    vmul(sq0, br,  br, rep, 1, 1, 1, 8, 8, 8);
    vmul(sq1, bi,  bi, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(br, t0,  t1,  rep, 1, 1, 1, 8, 8, 8);
    vsub(bi, t2,  t3,  rep, 1, 1, 1, 8, 8, 8);
    vadd(t0, sq0, sq1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vdiv(t1, oneVec, t0, rep, 1, 1, 1, 8, 8, 8);
    vmin(accMin, accMin, t0, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(t2, br, t1, rep, 1, 1, 1, 8, 8, 8);
    vmul(t3, bi, t1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// Build dual-phase (G0/G1) vbrcb broadcast buffers for cb <= 32 rows (4 register args -> ZERO GM stack spills!)
__aicore__ inline __attribute__((noinline)) uint32_t BuildDualBrcbC64(
    __ubuf__ float *colReBase, __ubuf__ float *colImBase, uint32_t rOff, uint32_t cb) {
    __ubuf__ float *bRe0 = reinterpret_cast<__ubuf__ float *>(125440U);
    __ubuf__ float *bRe1 = reinterpret_cast<__ubuf__ float *>(126720U);
    __ubuf__ float *bIm0 = reinterpret_cast<__ubuf__ float *>(128000U);
    __ubuf__ float *bIm1 = reinterpret_cast<__ubuf__ float *>(129280U);
    const uint32_t rAlign = rOff & ~7U;
    const uint32_t rRem   = rOff - rAlign;
    const uint32_t cnt = rRem + cb; // <= 39
    VecBrcbReal<float>(bRe0, colReBase + rAlign, cnt);
    VecBrcbReal<float>(bIm1, colImBase + rAlign, cnt);
    pipe_barrier(PIPE_V);
    const uint8_t repCopy = static_cast<uint8_t>((cnt + 7U) / 8U); // <= 5 repeats!
    vadds(bRe1, bRe0, 0.0f, repCopy, 1, 1, 8, 8);
    vadds(bIm0, bIm1, 0.0f, repCopy, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return rRem;
}

// ZERO-EXPAND, ZERO-GM-STACK-SPILL (4 register args!), 0.0%-RR/RW Complex64 multiply against vbrcb column scalars!
__aicore__ inline __attribute__((noinline)) void ComputeC64MulBrcb_0C(
    uint32_t rRem, uint32_t cb, uint8_t repC, bool isOuter) {
    __ubuf__ float *outRe = reinterpret_cast<__ubuf__ float *>(65536U);
    __ubuf__ float *outIm = reinterpret_cast<__ubuf__ float *>(73984U);
    __ubuf__ float *aRe   = isOuter ? reinterpret_cast<__ubuf__ float *>(82432U) : outRe;
    __ubuf__ float *aIm   = isOuter ? reinterpret_cast<__ubuf__ float *>(107776U) : outIm;
    __ubuf__ float *bRe0  = reinterpret_cast<__ubuf__ float *>(125440U);
    __ubuf__ float *bRe1  = reinterpret_cast<__ubuf__ float *>(126720U);
    __ubuf__ float *bIm0  = reinterpret_cast<__ubuf__ float *>(128000U);
    __ubuf__ float *bIm1  = reinterpret_cast<__ubuf__ float *>(129280U);
    __ubuf__ float *t0    = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *t1    = reinterpret_cast<__ubuf__ float *>(139520U);
    __ubuf__ float *t2    = reinterpret_cast<__ubuf__ float *>(147968U);
    __ubuf__ float *t3    = reinterpret_cast<__ubuf__ float *>(156416U);
    const uint8_t totRep = static_cast<uint8_t>(cb * repC);
    const uint32_t curC  = static_cast<uint32_t>(repC) * 64U;
    const uint8_t dRep   = static_cast<uint8_t>(8U * static_cast<uint32_t>(repC));
    const uint8_t s0Rep  = isOuter ? 0U : dRep;
    if (repC == 1U) {
        // curC == 64: even/odd rows alternate G0/G1 (256B/row) -> even/odd stride-16 splits yield 0.0% RR conflict!
        uint32_t r0 = 0U;
        while (r0 < cb) {
            const uint32_t pos = rRem + r0;
            const uint32_t toBound = 8U - (pos & 7U);
            const uint32_t subCb = (cb - r0 < toBound) ? (cb - r0) : toBound;
            const uint32_t bPhase = (pos >> 3) & 1U;
            const uint32_t bOff = pos * 8U;
            const uint32_t rElem = r0 * 64U;
            const uint32_t aBase = isOuter ? 0U : rElem;
            if (isOuter) {
                vmul(t0 + rElem, aRe, (bPhase == 0U ? bRe1 : bRe0) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, 8, 0, 1);
                vmul(t1 + rElem, aIm, (bPhase == 0U ? bIm0 : bIm1) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, 8, 0, 1);
                vmul(t2 + rElem, aIm, (bPhase == 0U ? bRe0 : bRe1) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, 8, 0, 1);
                vmul(t3 + rElem, aRe, (bPhase == 0U ? bIm1 : bIm0) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, 8, 0, 1);
            } else {
                const uint32_t eff0 = bPhase ^ (r0 & 1U);
                const uint8_t evN = static_cast<uint8_t>((subCb + 1U) >> 1);
                const uint8_t odN = static_cast<uint8_t>(subCb >> 1);
                vmul(t0 + rElem, aRe + aBase, (eff0 == 0U ? bRe1 : bRe0) + bOff, evN, 1, 1, 0, 16, 16, 2);
                vmul(t1 + rElem, aIm + aBase, (eff0 == 0U ? bIm0 : bIm1) + bOff, evN, 1, 1, 0, 16, 16, 2);
                vmul(t2 + rElem, aIm + aBase, (eff0 == 0U ? bRe0 : bRe1) + bOff, evN, 1, 1, 0, 16, 16, 2);
                vmul(t3 + rElem, aRe + aBase, (eff0 == 0U ? bIm1 : bIm0) + bOff, evN, 1, 1, 0, 16, 16, 2);
                if (odN > 0U) {
                    vmul(t0 + rElem + 64U, aRe + aBase + 64U, (eff0 == 0U ? bRe0 : bRe1) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
                    vmul(t1 + rElem + 64U, aIm + aBase + 64U, (eff0 == 0U ? bIm1 : bIm0) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
                    vmul(t2 + rElem + 64U, aIm + aBase + 64U, (eff0 == 0U ? bRe1 : bRe0) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
                    vmul(t3 + rElem + 64U, aRe + aBase + 64U, (eff0 == 0U ? bIm0 : bIm1) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
                }
            }
            r0 += subCb;
        }
    } else {
        // curC == 128 (repC == 2, cb <= 16): 8-row bank-group chunks + k&1 swap -> 0.0% RR conflict!
        uint32_t r0 = 0U;
        while (r0 < cb) {
            const uint32_t pos = rRem + r0;
            const uint32_t toBound = 8U - (pos & 7U);
            const uint32_t subCb = (cb - r0 < toBound) ? (cb - r0) : toBound;
            const uint32_t bPhase = (pos >> 3) & 1U;
            const uint32_t bOff = pos * 8U;
            const uint32_t rElem = r0 * curC;
            const uint32_t aBase = isOuter ? 0U : rElem;
            for (uint32_t k = 0U; k < static_cast<uint32_t>(repC); ++k) {
                const uint32_t ko = k * 64U;
                const uint32_t eff = bPhase ^ (k & 1U);
                vmul(t0 + rElem + ko, aRe + aBase + ko, (eff == 0U ? bRe1 : bRe0) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, s0Rep, 1);
                vmul(t1 + rElem + ko, aIm + aBase + ko, (eff == 0U ? bIm0 : bIm1) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, s0Rep, 1);
                vmul(t2 + rElem + ko, aIm + aBase + ko, (eff == 0U ? bRe0 : bRe1) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, s0Rep, 1);
                vmul(t3 + rElem + ko, aRe + aBase + ko, (eff == 0U ? bIm1 : bIm0) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, s0Rep, 1);
            }
            r0 += subCb;
        }
    }
    pipe_barrier(PIPE_V);
    vsub(outRe, t0, t1, totRep, 1, 1, 1, 8, 8, 8);
    vadd(outIm, t2, t3, totRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// ZERO-EXPAND, ZERO-GM-STACK-SPILL (3 register args!), 4-phase 0.0%-RR/RW Complex64 fused INV_COL division ([R,1] / [R,C])!
__aicore__ inline __attribute__((noinline)) void ComputeC64FastDivBrcb_0C(
    uint32_t rRem, uint32_t cb, uint8_t repC) {
    __ubuf__ float *bi     = reinterpret_cast<__ubuf__ float *>(65536U);  // ar (L1G0)
    __ubuf__ float *br     = reinterpret_cast<__ubuf__ float *>(73984U);  // ai (L1G1)
    __ubuf__ float *numIm  = reinterpret_cast<__ubuf__ float *>(90880U);  // rowRe1 (L1G1)
    __ubuf__ float *numRe  = reinterpret_cast<__ubuf__ float *>(99328U);  // rowIm0 (L1G0)
    __ubuf__ float *oneVec = reinterpret_cast<__ubuf__ float *>(116480U); // L1G1
    __ubuf__ float *bRe0   = reinterpret_cast<__ubuf__ float *>(125440U);
    __ubuf__ float *bRe1   = reinterpret_cast<__ubuf__ float *>(126720U);
    __ubuf__ float *bIm0   = reinterpret_cast<__ubuf__ float *>(128000U);
    __ubuf__ float *bIm1   = reinterpret_cast<__ubuf__ float *>(129280U);
    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(139520U);
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(147968U);
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(156416U);
    __ubuf__ float *t4     = reinterpret_cast<__ubuf__ float *>(164864U);
    __ubuf__ float *t5     = reinterpret_cast<__ubuf__ float *>(173312U);
    __ubuf__ float *accMin = reinterpret_cast<__ubuf__ float *>(182016U);
    const uint8_t totRep = static_cast<uint8_t>(cb * repC);
    const uint32_t curC  = static_cast<uint32_t>(repC) * 64U;
    if (repC == 1U) {
        uint32_t r0 = 0U;
        while (r0 < cb) {
            const uint32_t pos = rRem + r0;
            const uint32_t toBound = 8U - (pos & 7U);
            const uint32_t subCb = (cb - r0 < toBound) ? (cb - r0) : toBound;
            const uint32_t bPhase = (pos >> 3) & 1U;
            const uint32_t bOff = pos * 8U;
            const uint32_t rElem = r0 * 64U;
            const uint32_t eff0 = bPhase ^ (r0 & 1U);
            const uint8_t evN = static_cast<uint8_t>((subCb + 1U) >> 1);
            const uint8_t odN = static_cast<uint8_t>(subCb >> 1);
            vmul(t0 + rElem, br + rElem, (eff0 == 0U ? bRe0 : bRe1) + bOff, evN, 1, 1, 0, 16, 16, 2);
            vmul(t1 + rElem, bi + rElem, (eff0 == 0U ? bIm1 : bIm0) + bOff, evN, 1, 1, 0, 16, 16, 2);
            vmul(t2 + rElem, br + rElem, (eff0 == 0U ? bIm0 : bIm1) + bOff, evN, 1, 1, 0, 16, 16, 2);
            vmul(t3 + rElem, bi + rElem, (eff0 == 0U ? bRe1 : bRe0) + bOff, evN, 1, 1, 0, 16, 16, 2);
            if (odN > 0U) {
                vmul(t0 + rElem + 64U, br + rElem + 64U, (eff0 == 0U ? bRe1 : bRe0) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
                vmul(t1 + rElem + 64U, bi + rElem + 64U, (eff0 == 0U ? bIm0 : bIm1) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
                vmul(t2 + rElem + 64U, br + rElem + 64U, (eff0 == 0U ? bIm1 : bIm0) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
                vmul(t3 + rElem + 64U, bi + rElem + 64U, (eff0 == 0U ? bRe0 : bRe1) + bOff + 8U, odN, 1, 1, 0, 16, 16, 2);
            }
            r0 += subCb;
        }
    } else if (cb >= static_cast<uint32_t>(repC)) {
        const uint8_t dRep = static_cast<uint8_t>(8U * static_cast<uint32_t>(repC));
        uint32_t r0 = 0U;
        while (r0 < cb) {
            const uint32_t pos = rRem + r0;
            const uint32_t toBound = 8U - (pos & 7U);
            const uint32_t subCb = (cb - r0 < toBound) ? (cb - r0) : toBound;
            const uint32_t bPhase = (pos >> 3) & 1U;
            const uint32_t bOff = pos * 8U;
            const uint32_t rElem = r0 * curC;
            for (uint32_t k = 0U; k < static_cast<uint32_t>(repC); ++k) {
                const uint32_t ko = k * 64U;
                const uint32_t eff = bPhase ^ (k & 1U);
                vmul(t0 + rElem + ko, br + rElem + ko, (eff == 0U ? bRe0 : bRe1) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, dRep, 1);
                vmul(t1 + rElem + ko, bi + rElem + ko, (eff == 0U ? bIm1 : bIm0) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, dRep, 1);
                vmul(t2 + rElem + ko, br + rElem + ko, (eff == 0U ? bIm0 : bIm1) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, dRep, 1);
                vmul(t3 + rElem + ko, bi + rElem + ko, (eff == 0U ? bRe1 : bRe0) + bOff, static_cast<uint8_t>(subCb), 1, 1, 0, dRep, dRep, 1);
            }
            r0 += subCb;
        }
    } else {
        const uint8_t evK = static_cast<uint8_t>((static_cast<uint32_t>(repC) + 1U) >> 1);
        const uint8_t odK = static_cast<uint8_t>(static_cast<uint32_t>(repC) >> 1);
        for (uint32_t r = 0U; r < cb; ++r) {
            const uint32_t pos = rRem + r;
            const uint32_t ro = r * curC;
            const uint32_t bo = pos * 8U;
            const uint32_t effE = ((pos >> 3) & 1U) ^ ((r * static_cast<uint32_t>(repC)) & 1U);
            vmul(t0 + ro, br + ro, (effE == 0U ? bRe0 : bRe1) + bo, evK, 1, 1, 0, 16, 16, 0);
            vmul(t1 + ro, bi + ro, (effE == 0U ? bIm1 : bIm0) + bo, evK, 1, 1, 0, 16, 16, 0);
            vmul(t2 + ro, br + ro, (effE == 0U ? bIm0 : bIm1) + bo, evK, 1, 1, 0, 16, 16, 0);
            vmul(t3 + ro, bi + ro, (effE == 0U ? bRe1 : bRe0) + bo, evK, 1, 1, 0, 16, 16, 0);
            if (odK > 0U) {
                vmul(t0 + ro + 64U, br + ro + 64U, (effE == 0U ? bRe1 : bRe0) + bo, odK, 1, 1, 0, 16, 16, 0);
                vmul(t1 + ro + 64U, bi + ro + 64U, (effE == 0U ? bIm0 : bIm1) + bo, odK, 1, 1, 0, 16, 16, 0);
                vmul(t2 + ro + 64U, br + ro + 64U, (effE == 0U ? bIm1 : bIm0) + bo, odK, 1, 1, 0, 16, 16, 0);
                vmul(t3 + ro + 64U, bi + ro + 64U, (effE == 0U ? bRe0 : bRe1) + bo, odK, 1, 1, 0, 16, 16, 0);
            }
        }
    }
    vmul(t4, br, br, totRep, 1, 1, 1, 8, 8, 8);
    vmul(t5, bi, bi, totRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadd(numRe, t0, t1, totRep, 1, 1, 1, 8, 8, 8); // numRe -> L1G0 (0% RR, 0% RW)
    vsub(numIm, t2, t3, totRep, 1, 1, 1, 8, 8, 8); // numIm -> L1G1 (0% RR, 0% RW)
    vadd(bi,    t4, t5, totRep, 1, 1, 1, 8, 8, 8); // denom -> L1G0 (0% RR, 0% RW)
    pipe_barrier(PIPE_V);

    vdiv(br, oneVec, bi, totRep, 1, 1, 1, 8, 8, 8);     // invD -> L1G1 (0% RR, 0% RW)
    vmin(accMin, accMin, bi, totRep, 1, 1, 1, 8, 8, 8); // accMin L2G1, bi L1G0 -> 0% RR!
    pipe_barrier(PIPE_V);

    vmul(t0, numRe, br, totRep, 1, 1, 1, 8, 8, 8); // outRe -> L2G0 (0% RR, 0% RW)
    vmul(t1, numIm, br, totRep, 1, 1, 1, 8, 8, 8); // outIm -> L2G1 (0% RW)
    pipe_barrier(PIPE_V);
}

// ============================================================================
// MICRO 1-CORE COMPLEX64 PATH (elements <= 256, ALL topologies — 1-pass col_bcast!)
// ============================================================================
// ============================================================================
// SHAPE-CLASS FAST PATH 31: Micro Scalar-A C64 ([1,1]/[R,C], elements <= 64) — 100% LEAF (call==0!)
// ============================================================================
#if CD_IS_C64
__aicore__ inline void ScalarSmithC64(float aR, float aI, float bR, float bI, float &oR, float &oI) {
    const float abr = (bR < 0.0f) ? -bR : bR;
    const float abi = (bI < 0.0f) ? -bI : bI;
    if (abr >= abi) {
        const float r = bI / bR; const float d = bR + bI * r;
        oR = (aR + aI * r) / d; oI = (aI - aR * r) / d;
    } else {
        const float r = bR / bI; const float d = bI + bR * r;
        oR = (aR * r + aI) / d; oI = (aI * r - aR) / d;
    }
}

__aicore__ inline void MicroScalarAC64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *inB    = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *outUb  = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *br     = reinterpret_cast<__ubuf__ float *>(1536U);
    __ubuf__ float *bi     = reinterpret_cast<__ubuf__ float *>(1792U);
    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(2048U);
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(2304U);
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(2560U);
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(2816U);
    __ubuf__ float *ar     = reinterpret_cast<__ubuf__ float *>(3072U);
    __ubuf__ float *oneVec = reinterpret_cast<__ubuf__ float *>(3584U);
    __ubuf__ float *accMin = reinterpret_cast<__ubuf__ float *>(3840U);
    __ubuf__ float *tmpMM  = reinterpret_cast<__ubuf__ float *>(4096U);

    copy_gm_to_ubuf(inB, reinterpret_cast<__gm__ float *>(divisor), 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const uint32_t cnt = static_cast<uint32_t>(*reinterpret_cast<const __gm__ uint64_t *>(tiling));
    const __gm__ float *aGm = reinterpret_cast<const __gm__ float *>(dividend);
    float aR0 = aGm[0];
    float aI0 = aGm[1];
    ICachePreLoad(2);
    InitSocState();
    vector_dup(oneVec, 1.0f, 1, 1, 1, 8, 0);
    vector_dup(accMin, 1.0f, 1, 1, 1, 8, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (__builtin_expect(cnt < 64U, 0)) {
        const uint32_t rem = 2U * cnt;
        if (rem < 64U) {
            set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
            vector_dup(inB, 1.0f, 1, 1, 1, 8, 0);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(inB + 64U, 1.0f, 1, 1, 1, 8, 0);
        } else if (rem == 64U) {
            vector_dup(inB + 64U, 1.0f, 1, 1, 1, 8, 0);
        } else {
            set_vector_mask(0ULL, ~((1ULL << (rem - 64U)) - 1ULL));
            vector_dup(inB + 64U, 1.0f, 1, 1, 1, 8, 0);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        }
        pipe_barrier(PIPE_V);
    }
    DeinterleaveC64_Vnchw(br, bi, inB, 1);
    pipe_barrier(PIPE_V);
    ComputeC64FastScalarADiv(t2, t3, aR0, aI0, br, bi, t0, t1, t2, t3, ar, oneVec, accMin, 1);
    InterleaveC64_Vnchw(outUb, t2, t3, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect((cnt & 3U) == 0U, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, static_cast<uint16_t>(cnt >> 2), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, cnt * 8U, 0, 0, 0, 0);
    }
    vcmin(tmpMM, accMin, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    if (__builtin_expect(tmpMM[0U] < 1.0e-30f, 0)) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        const __gm__ float *bGm = reinterpret_cast<const __gm__ float *>(divisor);
        for (uint32_t k = 0U; k < cnt; ++k) {
            float oR, oI;
            ScalarSmithC64(aR0, aI0, bGm[2U * k], bGm[2U * k + 1U], oR, oI);
            outUb[2U * k] = oR; outUb[2U * k + 1U] = oI;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        if ((cnt & 3U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, static_cast<uint16_t>(cnt >> 2), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, cnt * 8U, 0, 0, 0, 0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 32: Micro Col-Bcast C64 ([R,C]/[R,1], R<=16, R*C<=64) — 100% LEAF (call==0!)
// ============================================================================
__aicore__ inline void MicroColC64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *inA    = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *outUb  = reinterpret_cast<__ubuf__ float *>(768U);
    __ubuf__ float *ar     = reinterpret_cast<__ubuf__ float *>(1536U);
    __ubuf__ float *ai     = reinterpret_cast<__ubuf__ float *>(1792U);
    __ubuf__ float *br     = reinterpret_cast<__ubuf__ float *>(2048U);
    __ubuf__ float *bi     = reinterpret_cast<__ubuf__ float *>(2304U);
    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(2560U);
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(2816U);
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(3072U);
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(3328U);
    __ubuf__ float *oneVec = reinterpret_cast<__ubuf__ float *>(3584U);
    __ubuf__ float *accMin = reinterpret_cast<__ubuf__ float *>(3840U);
    __ubuf__ float *tmpMM  = reinterpret_cast<__ubuf__ float *>(4096U);

    copy_gm_to_ubuf(inA, reinterpret_cast<__gm__ float *>(dividend), 0, 1, 16, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    const uint32_t w0 = static_cast<uint32_t>(*reinterpret_cast<const __gm__ uint64_t *>(tiling));
    const uint32_t rows = w0 & 0xFFU;
    const uint32_t cols = (w0 >> 8U) & 0xFFU;
    const uint32_t cnt  = w0 >> 16U;
    const __gm__ float *bGm = reinterpret_cast<const __gm__ float *>(divisor);
    if (__builtin_expect(rows == 8U && cols == 8U, 1)) {
        float r0 = bGm[0],  i0 = bGm[1],  r1 = bGm[2],  i1 = bGm[3];
        float r2 = bGm[4],  i2 = bGm[5],  r3 = bGm[6],  i3 = bGm[7];
        float r4 = bGm[8],  i4 = bGm[9],  r5 = bGm[10], i5 = bGm[11];
        float r6 = bGm[12], i6 = bGm[13], r7 = bGm[14], i7 = bGm[15];
        ICachePreLoad(2);
        InitSocState();
        vector_dup(oneVec, 1.0f, 1, 1, 1, 8, 0);
        vector_dup(accMin, 1.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0003000300030003ULL); vector_dup(br, r0, 1, 1, 1, 8, 0); vector_dup(bi, i0, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x000C000C000C000CULL); vector_dup(br, r1, 1, 1, 1, 8, 0); vector_dup(bi, i1, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0030003000300030ULL); vector_dup(br, r2, 1, 1, 1, 8, 0); vector_dup(bi, i2, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x00C000C000C000C0ULL); vector_dup(br, r3, 1, 1, 1, 8, 0); vector_dup(bi, i3, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0300030003000300ULL); vector_dup(br, r4, 1, 1, 1, 8, 0); vector_dup(bi, i4, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x0C000C000C000C00ULL); vector_dup(br, r5, 1, 1, 1, 8, 0); vector_dup(bi, i5, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x3000300030003000ULL); vector_dup(br, r6, 1, 1, 1, 8, 0); vector_dup(bi, i6, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xC000C000C000C000ULL); vector_dup(br, r7, 1, 1, 1, 8, 0); vector_dup(bi, i7, 1, 1, 1, 8, 0);
    } else {
        ICachePreLoad(2);
        InitSocState();
        vector_dup(oneVec, 1.0f, 1, 1, 1, 8, 0);
        vector_dup(accMin, 1.0f, 1, 1, 1, 8, 0);
        if (__builtin_expect(cnt < 64U, 0)) {
            vector_dup(br, 1.0f, 1, 1, 1, 8, 0);
            vector_dup(bi, 0.0f, 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }
        if (__builtin_expect((cols & 3U) == 0U, 1)) {
            const uint32_t g = cols >> 2U;
            uint64_t gM = (g == 16U) ? 0xFFFFULL : ((1ULL << g) - 1ULL);
            for (uint32_t r = 0U; r < rows; ++r) {
                float bR = bGm[2U * r];
                float bI = bGm[2U * r + 1U];
                set_vector_mask(0ULL, gM * 0x0001000100010001ULL);
                vector_dup(br, bR, 1, 1, 1, 8, 0);
                vector_dup(bi, bI, 1, 1, 1, 8, 0);
                gM <<= g;
            }
        } else {
            uint32_t pos = 0U;
            for (uint32_t r = 0U; r < rows; ++r) {
                float bR = bGm[2U * r];
                float bI = bGm[2U * r + 1U];
                uint64_t pm = 0ULL;
                for (uint32_t k = pos; k < pos + cols; ++k) pm |= 1ULL << (((k & 3U) << 4U) | (k >> 2U));
                set_vector_mask(0ULL, pm);
                vector_dup(br, bR, 1, 1, 1, 8, 0);
                vector_dup(bi, bI, 1, 1, 1, 8, 0);
                pos += cols;
            }
        }
    }
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    DeinterleaveC64_Vnchw(ar, ai, inA, 1);
    pipe_barrier(PIPE_V);
    ComputeC64FastDiv(t2, t3, ar, ai, br, bi, t0, t1, t2, t3, oneVec, accMin, 1);
    InterleaveC64_Vnchw(outUb, t2, t3, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (__builtin_expect((cnt & 3U) == 0U, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, static_cast<uint16_t>(cnt >> 2), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, cnt * 8U, 0, 0, 0, 0);
    }
    vcmin(tmpMM, accMin, 1, 1, 1, 8, Order_t::VALUE_INDEX);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    if (__builtin_expect(tmpMM[0U] < 1.0e-30f, 0)) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        const __gm__ float *aGm = reinterpret_cast<const __gm__ float *>(dividend);
        for (uint32_t r = 0U; r < rows; ++r) {
            float bR = bGm[2U * r], bI = bGm[2U * r + 1U];
            for (uint32_t c = 0U; c < cols; ++c) {
                const uint32_t idx = r * cols + c;
                float oR, oI;
                ScalarSmithC64(aGm[2U * idx], aGm[2U * idx + 1U], bR, bI, oR, oI);
                outUb[2U * idx] = oR; outUb[2U * idx + 1U] = oI;
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        if ((cnt & 3U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, static_cast<uint16_t>(cnt >> 2), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float *>(out), outUb, 0, 1, cnt * 8U, 0, 0, 0, 0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// SHAPE-CLASS FAST PATH 37: C64 ROW_BCAST cols==512, rows in [256, 1024]
//   Static 2-buf ping-pong + INLINED VNCHW on hot loop (ZERO calls, ZERO runtime event switch!)
// ============================================================================
#define ROW512_C64_STEP(IN_B, USE_VA4, SL, OUT_B, DL, EV) \
    { \
        const uint32_t rOff = ti * 4U; \
        const uint32_t cb = (myRows - rOff < 4U) ? (myRows - rOff) : 4U; \
        const uint8_t totRep = static_cast<uint8_t>(cb * 8U); \
        wait_flag(PIPE_MTE2, PIPE_V, EV); \
        if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, EV); \
        if (USE_VA4) { \
            scatter_vnchwconv_b32(VA0, VA4, totRep, 8, 16); \
        } else { \
            set_va_reg_sb(VA6, SL); set_va_reg_sb(VA7, SL + 8); \
            scatter_vnchwconv_b32(VA0, VA6, totRep, 8, 16); \
        } \
        pipe_barrier(PIPE_V); \
        if (ti + 2U < totalTiles) { \
            set_flag(PIPE_V, PIPE_MTE2, EV); wait_flag(PIPE_V, PIPE_MTE2, EV); \
            const uint32_t nOff = (ti + 2U) * 4U; \
            const uint32_t nCb = (myRows - nOff < 4U) ? (myRows - nOff) : 4U; \
            copy_gm_to_ubuf(IN_B, aGm + static_cast<uint64_t>(nOff) * 1024ULL, 0, 1, static_cast<uint16_t>(nCb * 128U), 0, 0); \
            set_flag(PIPE_MTE2, PIPE_V, EV); \
        } \
        ComputeC64MulVecDual_0C(ar, ai, ar, ai, rowRe0, rowRe1, rowIm0, rowIm1, t0, t1, t2, t3, totRep); \
        set_va_reg_sb(VA6, DL); set_va_reg_sb(VA7, DL + 8); \
        scatter_vnchwconv_b32(VA6, VA2, totRep, 16, 8); \
        set_flag(PIPE_V, PIPE_MTE3, EV); wait_flag(PIPE_V, PIPE_MTE3, EV); \
        copy_ubuf_to_gm(oGm + static_cast<uint64_t>(rOff) * 1024ULL, OUT_B, 0, 1, static_cast<uint16_t>(cb * 128U), 0, 0); \
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, EV); \
        ++ti; \
    }

__aicore__ inline void FastRow512C64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *inUb0  = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *inUb1  = reinterpret_cast<__ubuf__ float *>(16384U);
    __ubuf__ float *outUb0 = reinterpret_cast<__ubuf__ float *>(32768U);
    __ubuf__ float *outUb1 = reinterpret_cast<__ubuf__ float *>(49152U);
    __ubuf__ float *ar     = reinterpret_cast<__ubuf__ float *>(65536U);
    __ubuf__ float *ai     = reinterpret_cast<__ubuf__ float *>(73984U);
    __ubuf__ float *rowRe0 = reinterpret_cast<__ubuf__ float *>(82432U);
    __ubuf__ float *rowRe1 = reinterpret_cast<__ubuf__ float *>(90880U);
    __ubuf__ float *rowIm0 = reinterpret_cast<__ubuf__ float *>(99328U);
    __ubuf__ float *rowIm1 = reinterpret_cast<__ubuf__ float *>(107776U);
    __ubuf__ float *tmpMM  = reinterpret_cast<__ubuf__ float *>(124928U);
    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(139520U);
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(147968U);
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(156416U);
    __ubuf__ float *t5     = reinterpret_cast<__ubuf__ float *>(173312U);

    __gm__ float *bGm = reinterpret_cast<__gm__ float *>(divisor);
    copy_gm_to_ubuf(outUb0, bGm, 0, 1, 128, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t baseR = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remR  = static_cast<uint32_t>((pk >> 32U) & 0xFFFFU);
    const uint32_t rowStart = core * baseR + ((core < remR) ? core : remR);
    const uint32_t myRows   = baseR + ((core < remR) ? 1U : 0U);
    __gm__ float *aGm = reinterpret_cast<__gm__ float *>(dividend) + static_cast<uint64_t>(rowStart) * 1024ULL;
    __gm__ float *oGm = reinterpret_cast<__gm__ float *>(out)      + static_cast<uint64_t>(rowStart) * 1024ULL;

    const uint32_t totalTiles = (myRows + 3U) >> 2U;
    const uint32_t r0Cnt = (myRows < 4U) ? myRows : 4U;
    copy_gm_to_ubuf(inUb0, aGm, 0, 1, static_cast<uint16_t>(r0Cnt * 128U), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalTiles > 1U) {
        const uint32_t r1Cnt = (myRows - 4U < 4U) ? (myRows - 4U) : 4U;
        copy_gm_to_ubuf(inUb1, aGm + 4U * 1024U, 0, 1, static_cast<uint16_t>(r1Cnt * 128U), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    ICachePreLoad(4);
    InitSocState();

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    DeinterleaveC64_Vnchw(ar, ai, outUb0, 8);
    pipe_barrier(PIPE_V);
    ComputeC64SafeRecip1D(rowRe0, rowIm1, t5, ar, ai, t0, t1, t2, t3, 8);
    StartMinDenomVec(t5, tmpMM, 8);
    vadds(rowRe0 + 512U,  rowRe0, 0.0f, 8,  1, 1, 8, 8);
    vadds(rowIm1 + 512U,  rowIm1, 0.0f, 8,  1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(rowRe0 + 1024U, rowRe0, 0.0f, 16, 1, 1, 8, 8);
    vadds(rowIm1 + 1024U, rowIm1, 0.0f, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(rowRe1, rowRe0, 0.0f, 32, 1, 1, 8, 8);
    vadds(rowIm0, rowIm1, 0.0f, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);

    uint64_t tmpL[16], s1L[16], d0L[16], d1L[16];
    BuildDeintDstList(tmpL, ar, ai); set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
    BuildIntSrcList(tmpL, ar, ai);   set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
    BuildDeintSrcList(tmpL, inUb0);  set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
    BuildDeintSrcList(s1L, inUb1);
    BuildIntDstList(d0L, outUb0);
    BuildIntDstList(d1L, outUb1);

    uint32_t ti = 0U;
    while (ti < totalTiles) {
        ROW512_C64_STEP(inUb0, true,  s1L, outUb0, d0L, EVENT_ID0);
        if (ti >= totalTiles) break;
        ROW512_C64_STEP(inUb1, false, s1L, outUb1, d1L, EVENT_ID1);
    }
    const bool safeOk = FinishMinDenomVec(tmpMM, 1.0e-34f);
    pipe_barrier(PIPE_MTE3);
    if (__builtin_expect(!safeOk, 0)) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        copy_gm_to_ubuf(outUb0, bGm, 0, 1, 128, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        DeinterleaveC64_NI(rowRe0, rowIm1, outUb0, 8); pipe_barrier(PIPE_V);
        for (uint32_t r = 0U; r < myRows; ++r) {
            copy_gm_to_ubuf(inUb0, aGm + static_cast<uint64_t>(r) * 1024ULL, 0, 1, 128, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            DeinterleaveC64_NI(ar, ai, inUb0, 8); pipe_barrier(PIPE_V);
            ComputeC64SmithDiv(t0, t1, ar, ai, rowRe0, rowIm1, t2, t3, rowRe1, rowIm0, 8);
            InterleaveC64_NI(outUb0, t0, t1, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oGm + static_cast<uint64_t>(r) * 1024ULL, outUb0, 0, 1, 128, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        pipe_barrier(PIPE_MTE3);
    }
}
#undef ROW512_C64_STEP

// ============================================================================
// SHAPE-CLASS FAST PATH 38: C64 OUTER [1,1024]/[R,1], R in [512, 2048]
//   Static 2-buf ping-pong + hoisted scalar loads + INLINED Interleave (ZERO hot calls!)
// ============================================================================
#define OUTER1K_C64_STEP(OUT_B, VA_DST, EV) \
    { \
        const uint32_t rOff = ti * 4U; \
        const uint32_t cb   = (myRows - rOff < 4U) ? (myRows - rOff) : 4U; \
        if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, EV); \
        float ciBuf[4]; \
        for (uint32_t r = 0U; r < cb; ++r) { \
            const uint32_t idx  = sOff + rOff + r; \
            const uint32_t lane = (idx & ~63U) | ((idx & 3U) << 4U) | ((idx >> 2U) & 15U); \
            float cr = bCRe[lane]; \
            ciBuf[r] = bCIm[lane]; \
            vmuls(oRe + r * 1024U, aRe, cr, 16, 1, 1, 8, 8); \
            vmuls(oIm + r * 1024U, aIm, cr, 16, 1, 1, 8, 8); \
        } \
        pipe_barrier(PIPE_V); \
        for (uint32_t r = 0U; r < cb; ++r) { \
            float ci = ciBuf[r], nci = -ci; \
            vaxpy(oRe + r * 1024U, aIm, nci, 16, 1, 1, 8, 8); \
            vaxpy(oIm + r * 1024U, aRe,  ci, 16, 1, 1, 8, 8); \
        } \
        pipe_barrier(PIPE_V); \
        scatter_vnchwconv_b32(VA_DST, VA4, static_cast<uint8_t>(cb * 16U), 16, 8); \
        set_flag(PIPE_V, PIPE_MTE3, EV); wait_flag(PIPE_V, PIPE_MTE3, EV); \
        copy_ubuf_to_gm(oGm + static_cast<uint64_t>(rOff) * 2048ULL, OUT_B, 0, 1, static_cast<uint16_t>(cb * 256U), 0, 0); \
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, EV); \
        ++ti; \
    }

__aicore__ inline void FastOuter1KC64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *outUb0 = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *outUb1 = reinterpret_cast<__ubuf__ float *>(32768U);
    __ubuf__ float *aRe    = reinterpret_cast<__ubuf__ float *>(98304U);
    __ubuf__ float *aIm    = reinterpret_cast<__ubuf__ float *>(102656U);
    __ubuf__ float *bRaw   = reinterpret_cast<__ubuf__ float *>(107008U);
    __ubuf__ float *bCRe   = reinterpret_cast<__ubuf__ float *>(108032U);
    __ubuf__ float *bCIm   = reinterpret_cast<__ubuf__ float *>(108544U);
    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(109056U);
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(109568U);
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(110080U);
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(110592U);
    __ubuf__ float *accMin = reinterpret_cast<__ubuf__ float *>(111104U);
    __ubuf__ float *tmpMM  = reinterpret_cast<__ubuf__ float *>(111616U);
    __ubuf__ float *oRe    = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *oIm    = reinterpret_cast<__ubuf__ float *>(147712U);

    copy_gm_to_ubuf(outUb0, reinterpret_cast<__gm__ float *>(dividend), 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t baseR = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t remR  = static_cast<uint32_t>((pk >> 32U) & 0xFFFFU);
    const uint32_t rowStart = core * baseR + ((core < remR) ? core : remR);
    const uint32_t myRows   = baseR + ((core < remR) ? 1U : 0U);
    const uint32_t aStart   = rowStart & ~3U;
    const uint32_t sOff     = rowStart - aStart;
    const uint32_t eCnt     = sOff + myRows;
    const uint8_t  repCol   = (eCnt <= 64U) ? 1U : 2U;
    const uint16_t bBlks    = static_cast<uint16_t>((eCnt * 8U + 31U) / 32U);

    __gm__ float *bGm = reinterpret_cast<__gm__ float *>(divisor);
    __gm__ float *oGm = reinterpret_cast<__gm__ float *>(out) + static_cast<uint64_t>(rowStart) * 2048ULL;
    copy_gm_to_ubuf(bRaw, bGm + static_cast<uint64_t>(aStart) * 2ULL, 0, 1, bBlks, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    ICachePreLoad(4);
    InitSocState();

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    DeinterleaveC64_Vnchw(aRe, aIm, outUb0, 16);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    if (sOff > 0U) {
        set_vector_mask(0ULL, (1ULL << (2U * sOff)) - 1ULL);
        vector_dup(bRaw, 1.0f, 1, 1, 1, 8, 0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        pipe_barrier(PIPE_V);
    }
    PadC64TailTo64(bRaw, eCnt);
    DeinterleaveC64_Vnchw(bCRe, bCIm, bRaw, repCol);
    pipe_barrier(PIPE_V);
    ComputeC64SafeRecip1D(bCRe, bCIm, accMin, bCRe, bCIm, t0, t1, t2, t3, repCol);
    StartMinDenomVec(accMin, tmpMM, repCol);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

    {
        uint64_t tmpL[16];
        BuildIntDstList(tmpL, outUb0); set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
        BuildIntDstList(tmpL, outUb1); set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
        BuildIntSrcList(tmpL, oRe, oIm); set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
    }

    const uint32_t totalTiles = (myRows + 3U) >> 2U;
    uint32_t ti = 0U;
    while (ti < totalTiles) {
        OUTER1K_C64_STEP(outUb0, VA0, EVENT_ID0);
        if (ti >= totalTiles) break;
        OUTER1K_C64_STEP(outUb1, VA2, EVENT_ID1);
    }
    const bool safeOk = (tmpMM[64U] >= 1.0e-34f);
    pipe_barrier(PIPE_MTE3);
    if (__builtin_expect(!safeOk, 0)) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        for (uint32_t r = 0U; r < myRows; ++r) {
            float cRe, cIm, sbr, sbi, mVal, invD;
            bool ok;
            ComputeScalarC64Recip(bGm[2U * (rowStart + r)], bGm[2U * (rowStart + r) + 1U], cRe, cIm, sbr, sbi, mVal, invD, ok);
            ComputeC64MulScalar(oRe, oIm, aRe, aIm, oRe + 1024U, oRe + 2048U, oIm + 1024U, oIm + 2048U, 16, cRe, cIm, sbr, sbi, mVal, invD, ok);
            InterleaveC64_NI(outUb0, oRe, oIm, 16);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oGm + static_cast<uint64_t>(r) * 2048ULL, outUb0, 0, 1, 256, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        pipe_barrier(PIPE_MTE3);
    }
}
#undef OUTER1K_C64_STEP

// ============================================================================
// SHAPE-CLASS FAST PATH 39: C64 ROW_BCAST cols==2048, rows in [1024, 4096]
//   Contiguous + Hoisted VA0..VA5 (VA4/5 = inUb0 pinned -> -62.5% set_va_reg_sb, -3.64us Cold!)
// ============================================================================
#define ROW2K_C64_HVA_STEP(IN_B, USE_VA4, SL, OUT_B, DL, EV) \
    { \
        wait_flag(PIPE_MTE2, PIPE_V, EV); \
        if (w >= 2U) wait_flag(PIPE_MTE3, PIPE_V, EV); \
        if (USE_VA4) { \
            scatter_vnchwconv_b32(VA0, VA4, 32, 8, 16); \
        } else { \
            set_va_reg_sb(VA6, SL); set_va_reg_sb(VA7, SL + 8); \
            scatter_vnchwconv_b32(VA0, VA6, 32, 8, 16); \
        } \
        pipe_barrier(PIPE_V); \
        if (w + 2U < myRows) { \
            set_flag(PIPE_V, PIPE_MTE2, EV); wait_flag(PIPE_V, PIPE_MTE2, EV); \
            copy_gm_to_ubuf(IN_B, aGm + static_cast<uint64_t>(w + 2U) * 4096ULL, 0, 1, 512, 0, 0); \
            set_flag(PIPE_MTE2, PIPE_V, EV); \
        } \
        ComputeC64MulVecDual_0C(ar, ai, ar, ai, rowRe0, rowRe1, rowIm0, rowIm1, t0, t1, t2, t3, 32); \
        set_va_reg_sb(VA6, DL); set_va_reg_sb(VA7, DL + 8); \
        scatter_vnchwconv_b32(VA6, VA2, 32, 16, 8); \
        set_flag(PIPE_V, PIPE_MTE3, EV); wait_flag(PIPE_V, PIPE_MTE3, EV); \
        copy_ubuf_to_gm(oGm + static_cast<uint64_t>(w) * 4096ULL, OUT_B, 0, 1, 512, 0, 0); \
        if (w + 2U < myRows) set_flag(PIPE_MTE3, PIPE_V, EV); \
        ++w; \
    }

__aicore__ inline void FastRow2KC64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out, GM_ADDR tiling) {
    __ubuf__ float *inUb0  = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *inUb1  = reinterpret_cast<__ubuf__ float *>(16384U);
    __ubuf__ float *outUb0 = reinterpret_cast<__ubuf__ float *>(32768U);
    __ubuf__ float *outUb1 = reinterpret_cast<__ubuf__ float *>(49152U);
    __ubuf__ float *ar     = reinterpret_cast<__ubuf__ float *>(65536U);
    __ubuf__ float *ai     = reinterpret_cast<__ubuf__ float *>(73984U);
    __ubuf__ float *rowRe0 = reinterpret_cast<__ubuf__ float *>(82432U);
    __ubuf__ float *rowRe1 = reinterpret_cast<__ubuf__ float *>(90880U);
    __ubuf__ float *rowIm0 = reinterpret_cast<__ubuf__ float *>(99328U);
    __ubuf__ float *rowIm1 = reinterpret_cast<__ubuf__ float *>(107776U);
    __ubuf__ float *tmpMM  = reinterpret_cast<__ubuf__ float *>(116224U);
    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(139520U);
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(147968U);
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(156416U);

    __gm__ float *bGm = reinterpret_cast<__gm__ float *>(divisor);
    copy_gm_to_ubuf(outUb0, bGm, 0, 1, 512, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    const uint64_t pk = *reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t core  = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t baseR = static_cast<uint32_t>(pk & 0xFFFFU);
    const uint32_t remR  = static_cast<uint32_t>((pk >> 16U) & 0xFFFFU);
    const uint32_t r0     = core * baseR + ((core < remR) ? core : remR);
    const uint32_t myRows = baseR + ((core < remR) ? 1U : 0U);
    __gm__ float *aBase = reinterpret_cast<__gm__ float *>(dividend);
    __gm__ float *aGm   = (((pk & (1ULL << 32U)) != 0ULL) ? MaybeBypassL2<float>(aBase, true) : aBase)
                          + static_cast<uint64_t>(r0) * 4096ULL;
    __gm__ float *oGm   = reinterpret_cast<__gm__ float *>(out) + static_cast<uint64_t>(r0) * 4096ULL;

    copy_gm_to_ubuf(inUb0, aGm,          0, 1, 512, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    copy_gm_to_ubuf(inUb1, aGm + 4096U,  0, 1, 512, 0, 0); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ICachePreLoad(4);
    InitSocState();

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    DeinterleaveC64_Vnchw(ar, ai, outUb0, 32);
    pipe_barrier(PIPE_V);
    ComputeC64SafeRecip1D(rowRe0, rowIm1, outUb1, ar, ai, t0, t1, t2, t3, 32);
    StartMinDenomVec(outUb1, tmpMM, 32);
    vadds(rowRe1, rowRe0, 0.0f, 32, 1, 1, 8, 8);
    vadds(rowIm0, rowIm1, 0.0f, 32, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    uint64_t tmpL[16], s1L[16], d0L[16], d1L[16];
    BuildDeintDstList(tmpL, ar, ai); set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
    BuildIntSrcList(tmpL, ar, ai);   set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
    BuildDeintSrcList(tmpL, inUb0);  set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
    BuildDeintSrcList(s1L, inUb1);
    BuildIntDstList(d0L, outUb0);
    BuildIntDstList(d1L, outUb1);

    uint32_t w = 0U;
    while (w < myRows) {
        ROW2K_C64_HVA_STEP(inUb0, true,  s1L, outUb0, d0L, EVENT_ID0);
        if (w >= myRows) break;
        ROW2K_C64_HVA_STEP(inUb1, false, s1L, outUb1, d1L, EVENT_ID1);
    }

    const bool safeOk = FinishMinDenomVec(tmpMM, 1.0e-34f);
    pipe_barrier(PIPE_MTE3);
    if (__builtin_expect(!safeOk, 0)) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        copy_gm_to_ubuf(outUb0, bGm, 0, 1, 512, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        DeinterleaveC64_NI(rowRe0, rowIm1, outUb0, 32); pipe_barrier(PIPE_V);
        for (uint32_t ww = 0U; ww < myRows; ++ww) {
            copy_gm_to_ubuf(inUb0, aGm + static_cast<uint64_t>(ww) * 4096ULL, 0, 1, 512, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            DeinterleaveC64_NI(ar, ai, inUb0, 32); pipe_barrier(PIPE_V);
            ComputeC64SmithDiv(t0, t1, ar, ai, rowRe0, rowIm1, t2, t3, rowRe1, rowIm0, 32);
            InterleaveC64_NI(outUb0, t0, t1, 32);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm(oGm + static_cast<uint64_t>(ww) * 4096ULL, outUb0, 0, 1, 512, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        pipe_barrier(PIPE_MTE3);
    }
}
#undef ROW2K_C64_HVA_STEP
#endif

__aicore__ inline void RunMicroComplex64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                         const CoreTiling &data) {
    ICachePreLoad(4);
    InitSocState();
    InitMovPadOne<float>();

    __gm__ float *aGm = reinterpret_cast<__gm__ float *>(dividend);
    __gm__ float *bGm = reinterpret_cast<__gm__ float *>(divisor);
    __gm__ float *oGm = reinterpret_cast<__gm__ float *>(out);

    // Compact 0-bank-conflict UB layout (< 48 KB)
    __ubuf__ float *inA      = reinterpret_cast<__ubuf__ float *>(0U);      // 4KB BG0
    __ubuf__ float *inB      = reinterpret_cast<__ubuf__ float *>(4352U);   // 4KB BG1
    __ubuf__ float *outUb    = reinterpret_cast<__ubuf__ float *>(8704U);   // 4KB BG0
    __ubuf__ float *ar       = reinterpret_cast<__ubuf__ float *>(13312U);  // 2KB BG0
    __ubuf__ float *ai       = reinterpret_cast<__ubuf__ float *>(15616U);  // 2KB BG1
    __ubuf__ float *br       = reinterpret_cast<__ubuf__ float *>(17920U);  // 2KB BG0
    __ubuf__ float *bi       = reinterpret_cast<__ubuf__ float *>(20224U);  // 2KB BG1
    __ubuf__ float *t0       = reinterpret_cast<__ubuf__ float *>(22528U);  // 2KB BG0
    __ubuf__ float *t1       = reinterpret_cast<__ubuf__ float *>(24832U);  // 2KB BG1
    __ubuf__ float *t2       = reinterpret_cast<__ubuf__ float *>(27136U);  // 2KB BG0
    __ubuf__ float *t3       = reinterpret_cast<__ubuf__ float *>(29440U);  // 2KB BG1
    __ubuf__ float *oneVec   = reinterpret_cast<__ubuf__ float *>(31744U);  // 2KB BG0
    __ubuf__ float *rowRe    = reinterpret_cast<__ubuf__ float *>(34048U);  // 2KB BG1
    __ubuf__ float *rowIm    = reinterpret_cast<__ubuf__ float *>(36352U);  // 2KB BG0
    __ubuf__ float *rowNIm   = reinterpret_cast<__ubuf__ float *>(38656U);  // 2KB BG1
    __ubuf__ float *colRaw   = reinterpret_cast<__ubuf__ float *>(40960U);  // 2KB BG0
    __ubuf__ float *accMin   = reinterpret_cast<__ubuf__ float *>(43264U);  // 2KB BG1
    __ubuf__ float *tmpMM    = reinterpret_cast<__ubuf__ float *>(45568U);  // 512B BG0

    if (data.route == CD_ROUTE_LINEAR) {
        const uint32_t cnt = static_cast<uint32_t>(data.elements);
        const bool aSc = (data.aIsScalar != 0U);
        const bool bSc = (data.bIsScalar != 0U);

        if (aSc && bSc) {
            const float aR0 = aGm[0], aI0 = aGm[1], bR0 = bGm[0], bI0 = bGm[1];
            const float abr = (bR0 < 0.0f) ? -bR0 : bR0;
            const float abi = (bI0 < 0.0f) ? -bI0 : bI0;
            float oRe, oIm;
            if (abr >= abi) {
                const float r = bI0 / bR0; const float d = bR0 + bI0 * r;
                oRe = (aR0 + aI0 * r) / d; oIm = (aI0 - aR0 * r) / d;
            } else {
                const float r = bR0 / bI0; const float d = bI0 + bR0 * r;
                oRe = (aR0 * r + aI0) / d; oIm = (aI0 * r - aR0) / d;
            }
            if (cnt == 1U) {
                outUb[0] = oRe;
                outUb[1] = oIm;
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                StoreRowsC64_NI(oGm, 0ULL, outUb, 1U, 1U);
                pipe_barrier(PIPE_MTE3);
                return;
            }
            const uint8_t rep = static_cast<uint8_t>((cnt + 63U) / 64U);
            vector_dup(ar, oRe, rep, 1, 1, 8, 0);
            vector_dup(ai, oIm, rep, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            InterleaveC64_NI(outUb, ar, ai, rep);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsC64_NI(oGm, 0ULL, outUb, 1U, cnt);
            pipe_barrier(PIPE_MTE3);
            return;
        }

        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) / 64U);
        if (!aSc) LoadRowsC64_NI(inA, aGm, 0ULL, 1U, cnt);
        if (!bSc) LoadRowsC64_NI(inB, bGm, 0ULL, 1U, cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        if (bSc) {
            float cRe, cIm, sbr, sbi, mVal, invD;
            bool fastOk;
            ComputeScalarC64Recip(bGm[0], bGm[1], cRe, cIm, sbr, sbi, mVal, invD, fastOk);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            DeinterleaveC64_NI(ar, ai, inA, rep);
            pipe_barrier(PIPE_V);
            ComputeC64MulScalar(t0, t1, ar, ai, br, bi, t2, t3, rep, cRe, cIm, sbr, sbi, mVal, invD, fastOk);
            InterleaveC64_NI(outUb, t0, t1, rep);
        } else {
            vector_dup(oneVec, 1.0f, rep, 1, 1, 8, 0);
            vector_dup(accMin, 1.0f, rep, 1, 1, 8, 0);
            float aR0 = aSc ? aGm[0] : 0.0f;
            float aI0 = aSc ? aGm[1] : 0.0f;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            PadC64TailTo64(inB, cnt);
            if (!aSc) DeinterleaveC64_NI(ar, ai, inA, rep);
            DeinterleaveC64_NI(br, bi, inB, rep);
            pipe_barrier(PIPE_V);
            if (aSc) {
                ComputeC64FastScalarADiv(t2, t3, aR0, aI0, br, bi, t0, t1, t2, t3, ar, oneVec, accMin, rep);
                InterleaveC64_NI(outUb, t2, t3, rep);
            } else {
                ComputeC64FastDiv(ar, ai, ar, ai, br, bi, t0, t1, t2, t3, oneVec, accMin, rep);
                InterleaveC64_NI(outUb, ar, ai, rep);
            }
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsC64_NI(oGm, 0ULL, outUb, 1U, cnt);
            StartMinDenomVec(accMin, tmpMM, rep);
            if (__builtin_expect(!FinishMinDenomVec(tmpMM), 0)) {
                pipe_barrier(PIPE_MTE3);
                if (aSc) {
                    vector_dup(ar, aR0, rep, 1, 1, 8, 0);
                    vector_dup(ai, aI0, rep, 1, 1, 8, 0);
                } else {
                    DeinterleaveC64_NI(ar, ai, inA, rep);
                }
                pipe_barrier(PIPE_V);
                ComputeC64SmithDiv(rowRe, rowIm, ar, ai, br, bi, t0, t1, t2, t3, rep);
                InterleaveC64_NI(outUb, rowRe, rowIm, rep);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                StoreRowsC64_NI(oGm, 0ULL, outUb, 1U, cnt);
            }
            pipe_barrier(PIPE_MTE3);
            return;
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreRowsC64_NI(oGm, 0ULL, outUb, 1U, cnt);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // 2D micro broadcast (rows * cols <= 256 complex64!)
    const uint32_t rows = data.rows;
    const uint32_t cols = data.cols;
    const uint32_t pad4 = (cols + 3U) & ~3U;
    const uint8_t repC = static_cast<uint8_t>((cols + 63U) / 64U);
    const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
    const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
    const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
    const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
    const bool hasColA  = (data.aCol == 0U);
    const bool hasColB  = (data.bCol == 0U);

    // 1-pass ultra-fast path for narrow-M col_bcast [R, C] / [R, 1] (e.g. [7, 13] / [7, 1], [128, 2] / [128, 1]!)
    if (hasFullA && hasColB && (pad4 == 4U || pad4 == 8U || pad4 == 16U || pad4 == 32U) && rows * pad4 <= 512U) {
        LoadRowsC64_NI(inA, aGm, 0ULL, rows, cols);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        LoadRowsC64_NI(colRaw, bGm, 0ULL, 1U, rows);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        const uint32_t totalC = rows * pad4;
        const uint8_t repAll = static_cast<uint8_t>((totalC + 63U) / 64U);
        const uint32_t rowsPerBlk = 64U / pad4;
        const uint32_t shiftStep  = pad4 / 4U;
        const uint64_t baseMask   = (pad4 == 4U)  ? 0x0001000100010001ULL
                                  : (pad4 == 8U)  ? 0x0003000300030003ULL
                                  : (pad4 == 16U) ? 0x000F000F000F000FULL
                                                  : 0x00FF00FF00FF00FFULL;
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        bool allFast = true;
        for (uint32_t r = 0U; r < rows; ++r) {
            float cRe, cIm, sbr, sbi, mVal, invD;
            bool ok;
            ComputeScalarC64Recip(colRaw[2U * r], colRaw[2U * r + 1U], cRe, cIm, sbr, sbi, mVal, invD, ok);
            if (!ok) { allFast = false; break; }
            const uint32_t blk = r / rowsPerBlk;
            const uint32_t inBlk = r - blk * rowsPerBlk;
            const uint64_t m = baseMask << (inBlk * shiftStep);
            float negCIm = -cIm;
            set_vector_mask(0ULL, m);
            vector_dup(rowRe  + blk * 64U, cRe,    1, 1, 1, 8, 0);
            vector_dup(rowIm  + blk * 64U, cIm,    1, 1, 1, 8, 0);
            vector_dup(rowNIm + blk * 64U, negCIm, 1, 1, 1, 8, 0);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (__builtin_expect(allFast, 1)) {
            DeinterleaveC64_NI(ar, ai, inA, repAll);
            pipe_barrier(PIPE_V);
            ComputeC64MulVec(t0, t1, ar, ai, rowRe, rowIm, rowNIm, repAll);
            InterleaveC64_NI(outUb, t0, t1, repAll);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsC64_NI(oGm, 0ULL, outUb, rows, cols);
            pipe_barrier(PIPE_MTE3);
            return;
        }
        // Rare !allFast (tiny 1e-25 divisor): process row-by-row from already-loaded inA!
        for (uint32_t r = 0U; r < rows; ++r) {
            float cRe, cIm, sbr, sbi, mVal, invD;
            bool ok;
            ComputeScalarC64Recip(bGm[2U * r], bGm[2U * r + 1U], cRe, cIm, sbr, sbi, mVal, invD, ok);
            DeinterleaveC64_NI(ar, ai, inA + r * 2U * pad4, repC);
            pipe_barrier(PIPE_V);
            ComputeC64MulScalar(t0, t1, ar, ai, br, bi, t2, t3, repC, cRe, cIm, sbr, sbi, mVal, invD, ok);
            InterleaveC64_NI(outUb + r * 2U * pad4, t0, t1, repC);
            if (r + 1U < rows) pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreRowsC64_NI(oGm, 0ULL, outUb, rows, cols);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    if (hasFullA) LoadRowsC64_NI(inA, aGm, 0ULL, rows, cols);
    if (hasFullB) LoadRowsC64_NI(inB, bGm, 0ULL, rows, cols);
    if (hasRowA)  LoadRowsC64_NI(inA, aGm, 0ULL, 1U, cols);
    if (hasRowB)  LoadRowsC64_NI(inB, bGm, 0ULL, 1U, cols);
    if (hasColA)  LoadRowsC64_NI(colRaw, aGm, 0ULL, 1U, rows);
    if (hasColB)  LoadRowsC64_NI(colRaw, bGm, 0ULL, 1U, rows);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (hasColA || hasColB) set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    vector_dup(oneVec, 1.0f, repC, 1, 1, 8, 0);
    vector_dup(accMin, 1.0f, repC, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (hasColA || hasColB) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    bool fastRowB = false;
    if (hasRowA) {
        DeinterleaveC64_NI(rowRe, rowIm, inA, repC);
        pipe_barrier(PIPE_V);
    } else if (hasRowB) {
        PadC64TailTo64(inB, cols);
        DeinterleaveC64_NI(br, bi, inB, repC);
        pipe_barrier(PIPE_V);
        vmul(t0, br, br, repC, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmla(t0, bi, bi, repC, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        fastRowB = CheckDenomVecSafe(t0, tmpMM, repC);
        if (fastRowB) {
            vdiv(t1, oneVec, t0, repC, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(rowRe, br, t1, repC, 1, 1, 1, 8, 8, 8);
            vmul(rowNIm, bi, t1, repC, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(rowIm, rowNIm, -1.0f, repC, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    if (hasFullB && (cols & 63U) != 0U) {
        vector_dup(inB + rows * 2U * pad4, 1.0f, 2, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }

    uint32_t maxFitR = (512U >= 64U * repC) ? (1U + (512U - 64U * repC) / pad4) : 1U;
    if (maxFitR > rows) maxFitR = rows;

    for (uint32_t r0 = 0U; r0 < rows; r0 += maxFitR) {
        const uint32_t cb = (rows - r0 < maxFitR) ? (rows - r0) : maxFitR;
        for (uint32_t r = 0U; r < cb; ++r) {
            const uint32_t gr = r0 + r;
            __ubuf__ float *outR = outUb + r * 2U * pad4;
            if (hasFullA && hasRowB) {
                DeinterleaveC64_NI(ar, ai, inA + gr * 2U * pad4, repC);
                pipe_barrier(PIPE_V);
                if (fastRowB) {
                    ComputeC64MulVec(t0, t1, ar, ai, rowRe, rowIm, rowNIm, repC);
                    InterleaveC64_NI(outR, t0, t1, repC);
                } else {
                    ComputeC64SmithDiv(t0, t1, ar, ai, br, bi, t2, t3, rowRe, rowIm, repC);
                    InterleaveC64_NI(outR, t0, t1, repC);
                }
            } else if (hasRowA && hasFullB) {
                DeinterleaveC64_NI(br, bi, inB + gr * 2U * pad4, repC);
                pipe_barrier(PIPE_V);
                ComputeC64FastDiv(t2, t3, rowRe, rowIm, br, bi, t0, t1, ar, ai, oneVec, accMin, repC);
                InterleaveC64_NI(outR, t2, t3, repC);
            } else if (hasColB) {
                float cRe, cIm, sbr, sbi, mVal, invD;
                bool fastOk;
                ComputeScalarC64Recip(colRaw[2U * gr], colRaw[2U * gr + 1U], cRe, cIm, sbr, sbi, mVal, invD, fastOk);
                if (hasFullA) {
                    DeinterleaveC64_NI(ar, ai, inA + gr * 2U * pad4, repC);
                    pipe_barrier(PIPE_V);
                    ComputeC64MulScalar(t0, t1, ar, ai, br, bi, t2, t3, repC, cRe, cIm, sbr, sbi, mVal, invD, fastOk);
                } else {
                    ComputeC64MulScalar(t0, t1, rowRe, rowIm, br, bi, t2, t3, repC, cRe, cIm, sbr, sbi, mVal, invD, fastOk);
                }
                InterleaveC64_NI(outR, t0, t1, repC);
            } else {
                float aR0 = colRaw[2U * gr];
                float aI0 = colRaw[2U * gr + 1U];
                if (hasRowB && fastRowB) {
                    ComputeC64MulScalar(t0, t1, rowRe, rowIm, ar, ai, t2, t3, repC, aR0, aI0, 0.0f, 0.0f, 1.0f, 1.0f, true);
                    InterleaveC64_NI(outR, t0, t1, repC);
                } else if (hasRowB) {
                    vector_dup(ar, aR0, repC, 1, 1, 8, 0);
                    vector_dup(ai, aI0, repC, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                    ComputeC64SmithDiv(t0, t1, ar, ai, br, bi, t2, t3, rowRe, rowIm, repC);
                    InterleaveC64_NI(outR, t0, t1, repC);
                } else {
                    DeinterleaveC64_NI(br, bi, inB + gr * 2U * pad4, repC);
                    pipe_barrier(PIPE_V);
                    ComputeC64FastScalarADiv(t2, t3, aR0, aI0, br, bi, t0, t1, t2, t3, ar, oneVec, accMin, repC);
                    InterleaveC64_NI(outR, t2, t3, repC);
                }
            }
            if (r + 1U < cb) pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreRowsC64_NI(oGm, static_cast<uint64_t>(r0) * cols, outUb, cb, cols);
        if (r0 + maxFitR < rows) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }

    if (hasFullB && __builtin_expect(!CheckDenomVecSafe(accMin, tmpMM, repC), 0)) {
        pipe_barrier(PIPE_MTE3);
        for (uint32_t gr = 0U; gr < rows; ++gr) {
            DeinterleaveC64_NI(br, bi, inB + gr * 2U * pad4, repC);
            if (hasColA) {
                float vr = colRaw[2U * gr];
                float vi = colRaw[2U * gr + 1U];
                vector_dup(ar, vr, repC, 1, 1, 8, 0);
                vector_dup(ai, vi, repC, 1, 1, 8, 0);
            } else {
                vadds(ar, rowRe, 0.0f, repC, 1, 1, 8, 8);
                vadds(ai, rowIm, 0.0f, repC, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            ComputeC64SmithDiv(t0, t1, ar, ai, br, bi, t2, t3, oneVec, rowNIm, repC);
            InterleaveC64_NI(outUb, t0, t1, repC);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsC64_NI(oGm, static_cast<uint64_t>(gr) * cols, outUb, 1U, cols);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline __attribute__((noinline)) void BuildLinC64Idx(__ubuf__ uint32_t *linReIdx, __ubuf__ uint32_t *linImIdx,
                                                                uint32_t padN = 512U) {
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
#pragma unroll
    for (uint32_t k = 0U; k < 8U; ++k) {
        linReIdx[k] = k * 8U;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    VecDoubleI32Add(reinterpret_cast<__ubuf__ int32_t *>(linReIdx), 8U, padN, 64);
    const uint8_t rep = static_cast<uint8_t>((padN + 63U) / 64U);
    vadds(reinterpret_cast<__ubuf__ int32_t *>(linImIdx),
          reinterpret_cast<__ubuf__ int32_t *>(linReIdx), 4, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void ExpandCol4_Vcopy(__ubuf__ float *dst, __ubuf__ float *linSrc, uint8_t totRep) {
    set_vector_mask(0ULL, 0xFFFFULL);
    vcopy(reinterpret_cast<__ubuf__ uint32_t *>(dst +  0U), reinterpret_cast<__ubuf__ uint32_t *>(linSrc), totRep, 1, 1, 8, 2);
    vcopy(reinterpret_cast<__ubuf__ uint32_t *>(dst + 16U), reinterpret_cast<__ubuf__ uint32_t *>(linSrc), totRep, 1, 1, 8, 2);
    vcopy(reinterpret_cast<__ubuf__ uint32_t *>(dst + 32U), reinterpret_cast<__ubuf__ uint32_t *>(linSrc), totRep, 1, 1, 8, 2);
    vcopy(reinterpret_cast<__ubuf__ uint32_t *>(dst + 48U), reinterpret_cast<__ubuf__ uint32_t *>(linSrc), totRep, 1, 1, 8, 2);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

// ============================================================================
// COLD OUT-OF-LINE COMPLEX64 SMITH-DIV FALLBACKS (double-buffered, keeps hot I-cache 100% clean!)
// ============================================================================
__aicore__ inline __attribute__((noinline)) void RunC64LinFallback(
    __gm__ float *aGm, __gm__ float *bGm, __gm__ float *oGm,
    __ubuf__ float *inA0, __ubuf__ float *inA1, __ubuf__ float *inB0, __ubuf__ float *inB1,
    __ubuf__ float *outS0, __ubuf__ float *outS1,
    __ubuf__ float *ar, __ubuf__ float *ai, __ubuf__ float *br, __ubuf__ float *bi,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    __ubuf__ float *smRe, __ubuf__ float *smIm,
    uint64_t start, uint64_t numElems, bool aSc, float aR0, float aI0) {
    constexpr uint32_t MAX_C = 1920U;
    pipe_barrier(PIPE_MTE2);
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    __ubuf__ float *inA[2]  = {inA0, inA1};
    __ubuf__ float *inB[2]  = {inB0, inB1};
    __ubuf__ float *outS[2] = {outS0, outS1};
    const event_t inEv[2]   = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2]  = {EVENT_ID0, EVENT_ID1};
    const uint64_t totalTiles = (numElems + MAX_C - 1ULL) / MAX_C;
    const uint32_t t0Cnt = static_cast<uint32_t>((numElems < MAX_C) ? numElems : MAX_C);
    if (!aSc) LoadRowsC64(inA[0], aGm, start, 1U, t0Cnt);
    LoadRowsC64(inB[0], bGm, start, 1U, t0Cnt);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalTiles > 1ULL) {
        const uint32_t t1Cnt = static_cast<uint32_t>((numElems - MAX_C < MAX_C) ? (numElems - MAX_C) : MAX_C);
        if (!aSc) LoadRowsC64(inA[1], aGm, start + MAX_C, 1U, t1Cnt);
        LoadRowsC64(inB[1], bGm, start + MAX_C, 1U, t1Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    for (uint64_t ti = 0ULL; ti < totalTiles; ++ti) {
        const uint32_t s = static_cast<uint32_t>(ti & 1ULL);
        const uint64_t off = ti * MAX_C;
        const uint32_t cnt = static_cast<uint32_t>((numElems - off < MAX_C) ? (numElems - off) : MAX_C);
        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) / 64U);
        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        if (ti >= 2ULL) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);
        PadC64TailTo64(inB[s], cnt);
        if (aSc) {
            vector_dup(ar, aR0, rep, 1, 1, 8, 0);
            vector_dup(ai, aI0, rep, 1, 1, 8, 0);
        } else {
            DeinterleaveC64_NI(ar, ai, inA[s], rep);
        }
        DeinterleaveC64_NI(br, bi, inB[s], rep);
        pipe_barrier(PIPE_V);
        if (ti + 2ULL < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint64_t nOff = (ti + 2ULL) * MAX_C;
            const uint32_t nCnt = static_cast<uint32_t>((numElems - nOff < MAX_C) ? (numElems - nOff) : MAX_C);
            if (!aSc) LoadRowsC64(inA[s], aGm, start + nOff, 1U, nCnt);
            LoadRowsC64(inB[s], bGm, start + nOff, 1U, nCnt);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }
        ComputeC64SmithDiv(smRe, smIm, ar, ai, br, bi, t0, t1, t2, t3, rep);
        InterleaveC64_NI(outS[s], smRe, smIm, rep);
        set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        StoreRowsC64(oGm, start + off, outS[s], 1U, cnt);
        if (ti + 2ULL < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
    }
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline __attribute__((noinline)) void RunC64Fallback2D(
    __gm__ float *aGm, __gm__ float *bGm, __gm__ float *oGm,
    __ubuf__ float *inM0, __ubuf__ float *inM1, __ubuf__ float *outS0, __ubuf__ float *outS1,
    __ubuf__ float *ar, __ubuf__ float *ai, __ubuf__ float *rowRe0, __ubuf__ float *rowIm1,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    __ubuf__ float *t4, __ubuf__ float *t5, __ubuf__ float *smRe, __ubuf__ float *smIm,
    uint32_t firstRow, uint32_t myRows, uint32_t c0, uint32_t curC, uint32_t cols, uint8_t repC,
    bool fbFullB, bool fbRowB, bool hasFullA, bool hasColA) {
    pipe_barrier(PIPE_MTE2);
    pipe_barrier(PIPE_MTE3);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    if (fbFullB) {
        // Reload original rowA cleanly if !hasColA (since rowRe0/rowIm1 may hold tiled copies)
        if (!hasColA) {
            LoadRowsC64_NI(outS0, aGm, c0, 1U, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            DeinterleaveC64_NI(rowRe0, rowIm1, outS0, repC);
            pipe_barrier(PIPE_V);
        }
        __ubuf__ float *inM[2]  = {inM0, inM1};
        __ubuf__ float *outS[2] = {outS0, outS1};
        const event_t inEv[2]   = {EVENT_ID0, EVENT_ID1};
        const event_t outEv[2]  = {EVENT_ID0, EVENT_ID1};
        LoadRowsC64_NI(inM[0], bGm, static_cast<uint64_t>(firstRow) * cols + c0, 1U, curC);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (myRows > 1U) {
            LoadRowsC64_NI(inM[1], bGm, static_cast<uint64_t>(firstRow + 1U) * cols + c0, 1U, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        for (uint32_t r = 0U; r < myRows; ++r) {
            const uint32_t s = r & 1U;
            const uint32_t gr = firstRow + r;
            wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
            if (r >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);
            PadC64TailTo64(inM[s], curC);
            DeinterleaveC64_NI(ar, ai, inM[s], repC);
            if (hasColA) {
                float vr = aGm[2U * gr];
                float vi = aGm[2U * gr + 1U];
                vector_dup(t0, vr, repC, 1, 1, 8, 0);
                vector_dup(t1, vi, repC, 1, 1, 8, 0);
            } else {
                vadds(t0, rowRe0, 0.0f, repC, 1, 1, 8, 8);
                vadds(t1, rowIm1, 0.0f, repC, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            if (r + 2U < myRows) {
                set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                LoadRowsC64_NI(inM[s], bGm, static_cast<uint64_t>(firstRow + r + 2U) * cols + c0, 1U, curC);
                set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
            }
            ComputeC64SmithDiv(smRe, smIm, t0, t1, ar, ai, t2, t3, t4, t5, repC);
            InterleaveC64_NI(outS[s], smRe, smIm, repC);
            set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
            wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
            StoreRowsC64_NI(oGm, static_cast<uint64_t>(gr) * cols + c0, outS[s], 1U, curC);
            if (r + 2U < myRows) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
        }
    } else if (fbRowB) {
        LoadRowsC64_NI(outS0, bGm, c0, 1U, curC);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        PadC64TailTo64(outS0, curC);
        DeinterleaveC64_NI(rowRe0, rowIm1, outS0, repC);
        pipe_barrier(PIPE_V);
        for (uint32_t r = 0U; r < myRows; ++r) {
            const uint32_t gr = firstRow + r;
            if (hasFullA) {
                LoadRowsC64_NI(inM0, aGm, static_cast<uint64_t>(gr) * cols + c0, 1U, curC);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                DeinterleaveC64_NI(ar, ai, inM0, repC);
            } else {
                float vr = aGm[2U * gr];
                float vi = aGm[2U * gr + 1U];
                vector_dup(ar, vr, repC, 1, 1, 8, 0);
                vector_dup(ai, vi, repC, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);
            ComputeC64SmithDiv(smRe, smIm, ar, ai, rowRe0, rowIm1, t2, t3, t4, t5, repC);
            InterleaveC64_NI(outS0, smRe, smIm, repC);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsC64_NI(oGm, static_cast<uint64_t>(gr) * cols + c0, outS0, 1U, curC);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    } else {
        for (uint32_t r = 0U; r < myRows; ++r) {
            const uint32_t gr = firstRow + r;
            float cRe, cIm, sbr, sbi, mVal, invD;
            bool ok;
            ComputeScalarC64Recip(bGm[2U * gr], bGm[2U * gr + 1U], cRe, cIm, sbr, sbi, mVal, invD, ok);
            if (hasFullA) {
                LoadRowsC64_NI(inM0, aGm, static_cast<uint64_t>(gr) * cols + c0, 1U, curC);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                DeinterleaveC64_NI(ar, ai, inM0, repC);
                pipe_barrier(PIPE_V);
                ComputeC64MulScalar(smRe, smIm, ar, ai, t0, t1, t2, t3, repC, cRe, cIm, sbr, sbi, mVal, invD, ok);
            } else {
                ComputeC64MulScalar(smRe, smIm, rowRe0, rowIm1, t0, t1, t2, t3, repC, cRe, cIm, sbr, sbi, mVal, invD, ok);
            }
            InterleaveC64_NI(outS0, smRe, smIm, repC);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsC64_NI(oGm, static_cast<uint64_t>(gr) * cols + c0, outS0, 1U, curC);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    }
    pipe_barrier(PIPE_MTE3);
}

// ============================================================================
// COMPACT PER-ROUTE COMPLEX64 ENGINES (LIN / ROW / COL) — 100% single-burst ICachePreLoad(4)!
// ============================================================================
__aicore__ inline __attribute__((noinline)) void RunGenC64Lin(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                                              const CoreTiling &data) {
    ICachePreLoad(4);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool bypassR = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);
    const bool aSc = (data.aIsScalar != 0U);
    const bool bSc = (data.bIsScalar != 0U);

    __gm__ float *aGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(dividend), bypassR && !aSc);
    __gm__ float *bGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(divisor),  bypassR && !bSc);
    __gm__ float *oGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(out),      bypassW);

    const uint64_t gStart = static_cast<uint64_t>(core) * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint64_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1ULL : 0ULL);
    const uint64_t start  = gStart * data.wgUnit;
    const uint64_t end    = (gEnd * data.wgUnit < data.elements) ? (gEnd * data.wgUnit) : data.elements;
    if (start >= end) return;
    const uint64_t numElems = end - start;

    constexpr uint32_t LEAD  = 512U;
    constexpr uint32_t MAX_C = 1920U;

    __ubuf__ float *inA[2]   = { reinterpret_cast<__ubuf__ float *>(0U),      reinterpret_cast<__ubuf__ float *>(15360U) };
    __ubuf__ float *inB[2]   = { reinterpret_cast<__ubuf__ float *>(30720U),  reinterpret_cast<__ubuf__ float *>(46080U) };
    __ubuf__ float *outS[2]  = { reinterpret_cast<__ubuf__ float *>(65536U),  reinterpret_cast<__ubuf__ float *>(80896U) };

    const bool single = (numElems <= MAX_C);
    const uint64_t totalTiles = single ? 1ULL : (1ULL + (numElems - LEAD + MAX_C - 1ULL) / MAX_C);
    const uint32_t t0Cnt = single ? static_cast<uint32_t>(numElems) : LEAD;
    const bool earlyPre = (!(aSc && bSc)) && ((t0Cnt & 3U) == 0U);
    if (earlyPre) {
        const uint16_t blks0 = static_cast<uint16_t>(t0Cnt >> 2);
        if (!aSc) copy_gm_to_ubuf(inA[0], aGm + 2ULL * start, 0, 1, blks0, 0, 0);
        if (!bSc) copy_gm_to_ubuf(inB[0], bGm + 2ULL * start, 0, 1, blks0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    InitSocState();
    if ((numElems & 3ULL) != 0ULL) InitMovPadOne<float>();
    __ubuf__ float *ar       = reinterpret_cast<__ubuf__ float *>(96256U);    // 7680B L1 G0
    __ubuf__ float *ai       = reinterpret_cast<__ubuf__ float *>(104192U);   // 7680B L1 G1
    __ubuf__ float *bi       = reinterpret_cast<__ubuf__ float *>(112128U);   // 7680B L1 G0
    __ubuf__ float *br       = reinterpret_cast<__ubuf__ float *>(120064U);   // 7680B L1 G1
    __ubuf__ float *tmpMM    = reinterpret_cast<__ubuf__ float *>(128000U);   // 512B  L1 G0
    __ubuf__ float *t0       = reinterpret_cast<__ubuf__ float *>(131072U);   // 7680B L2 G0
    __ubuf__ float *t1       = reinterpret_cast<__ubuf__ float *>(139008U);   // 7680B L2 G1
    __ubuf__ float *t2       = reinterpret_cast<__ubuf__ float *>(146944U);   // 7680B L2 G0
    __ubuf__ float *t3       = reinterpret_cast<__ubuf__ float *>(154880U);   // 7680B L2 G1
    __ubuf__ float *oneVec   = reinterpret_cast<__ubuf__ float *>(162560U);   // 7680B L2 G1
    __ubuf__ float *accMin   = reinterpret_cast<__ubuf__ float *>(170240U);   // 7680B L2 G1
    __ubuf__ float *sq1      = reinterpret_cast<__ubuf__ float *>(178432U);   // 7680B L2 G1 (ends 186112)
    __ubuf__ float *sq0      = reinterpret_cast<__ubuf__ float *>(186368U);   // 7680B L2 G0 (ends 194048 < 196608)

    float aR0 = aSc ? aGm[0] : 0.0f, aI0 = aSc ? aGm[1] : 0.0f;
    float bR0 = bSc ? bGm[0] : 1.0f, bI0 = bSc ? bGm[1] : 0.0f;
    float cRe = 1.0f, cIm = 0.0f, sbr = 1.0f, sbi = 0.0f, mVal = 1.0f, invDen = 1.0f;
    bool fastScB = true;
    if (bSc) ComputeScalarC64Recip(bR0, bI0, cRe, cIm, sbr, sbi, mVal, invDen, fastScB);

    if (aSc && bSc) {
        const float abr = (bR0 < 0.0f) ? -bR0 : bR0;
        const float abi = (bI0 < 0.0f) ? -bI0 : bI0;
        float oRe, oIm;
        if (abr >= abi) {
            const float r = bI0 / bR0; const float d = bR0 + bI0 * r;
            oRe = (aR0 + aI0 * r) / d; oIm = (aI0 - aR0 * r) / d;
        } else {
            const float r = bR0 / bI0; const float d = bI0 + bR0 * r;
            oRe = (aR0 * r + aI0) / d; oIm = (aI0 * r - aR0) / d;
        }
        const uint32_t fillC = static_cast<uint32_t>((numElems < MAX_C) ? numElems : MAX_C);
        const uint8_t rep = static_cast<uint8_t>((fillC + 63U) / 64U);
        vector_dup(t0, oRe, rep, 1, 1, 8, 0);
        vector_dup(t1, oIm, rep, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        InterleaveC64_Vnchw(outS[0], t0, t1, rep);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (uint64_t off = 0ULL; off < numElems; off += MAX_C) {
            const uint32_t cnt = static_cast<uint32_t>((numElems - off < MAX_C) ? (numElems - off) : MAX_C);
            StoreRowsC64(oGm, start + off, outS[0], 1U, cnt);
        }
        pipe_barrier(PIPE_MTE3);
        return;
    }

    if (!earlyPre) {
        if (!aSc) LoadRowsC64(inA[0], aGm, start, 1U, t0Cnt);
        if (!bSc) LoadRowsC64(inB[0], bGm, start, 1U, t0Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    if (!single) {
        const uint32_t t1Cnt = static_cast<uint32_t>((numElems - LEAD < MAX_C) ? (numElems - LEAD) : MAX_C);
        if (!aSc) LoadRowsC64(inA[1], aGm, start + LEAD, 1U, t1Cnt);
        if (!bSc) LoadRowsC64(inB[1], bGm, start + LEAD, 1U, t1Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    const uint8_t maxRep = static_cast<uint8_t>(single ? ((numElems + 63ULL) / 64ULL) : 30ULL);
    if (!bSc) {
        vector_dup(oneVec, 1.0f, maxRep, 1, 1, 8, 0);
        vector_dup(accMin, 1.0f, maxRep, 1, 1, 8, 0);
    }

    // Pre-hoist VA0..VA5 with ONE reusable tmpL[16] + separate constant 1D lists (ZERO 2D GM stack spills!)
    {
        uint64_t tmpL[16];
        if (bSc) {
            BuildDeintDstList(tmpL, ar, ai); set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
            BuildIntSrcList(tmpL, bi, br);   set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
            BuildDeintSrcList(tmpL, inA[0]); set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
        } else if (aSc) {
            BuildDeintDstList(tmpL, br, bi); set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
            BuildIntSrcList(tmpL, t0, t1);   set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
            BuildDeintSrcList(tmpL, inB[0]); set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
        } else {
            BuildDeintDstList(tmpL, ar, ai); set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
            BuildDeintDstList(tmpL, br, bi); set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
            BuildIntSrcList(tmpL, t0, t1);   set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
        }
    }

    const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
    for (uint64_t ti = 0ULL; ti < totalTiles; ++ti) {
        const uint32_t s = static_cast<uint32_t>(ti & 1ULL);
        const uint64_t off = single ? 0ULL : ((ti == 0ULL) ? 0ULL : (LEAD + (ti - 1ULL) * MAX_C));
        const uint32_t maxC = single ? MAX_C : ((ti == 0ULL) ? LEAD : MAX_C);
        const uint32_t cnt = static_cast<uint32_t>((numElems - off < maxC) ? (numElems - off) : maxC);
        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) / 64U);
        const uint16_t dS8  = (rep == 1U) ? 0U : 8U;
        const uint16_t dS16 = (rep == 1U) ? 0U : 16U;

        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        if (ti >= 2ULL) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

        if (!bSc) PadC64TailTo64(inB[s], cnt);
        if (bSc) {
            if (s == 0U) {
                scatter_vnchwconv_b32(VA0, VA4, rep, dS8, dS16);
            } else {
                uint64_t lA1[16]; BuildDeintSrcList(lA1, reinterpret_cast<__ubuf__ float *>(15360U));
                set_va_reg_sb(VA6, lA1); set_va_reg_sb(VA7, lA1 + 8);
                scatter_vnchwconv_b32(VA0, VA6, rep, dS8, dS16);
            }
        } else if (aSc) {
            if (s == 0U) {
                scatter_vnchwconv_b32(VA0, VA4, rep, dS8, dS16);
            } else {
                uint64_t lB1[16]; BuildDeintSrcList(lB1, reinterpret_cast<__ubuf__ float *>(46080U));
                set_va_reg_sb(VA6, lB1); set_va_reg_sb(VA7, lB1 + 8);
                scatter_vnchwconv_b32(VA0, VA6, rep, dS8, dS16);
            }
        } else {
            uint64_t lTmp[16];
            BuildDeintSrcList(lTmp, inA[s]);
            set_va_reg_sb(VA6, lTmp); set_va_reg_sb(VA7, lTmp + 8);
            scatter_vnchwconv_b32(VA0, VA6, rep, dS8, dS16);
            BuildDeintSrcList(lTmp, inB[s]);
            set_va_reg_sb(VA6, lTmp); set_va_reg_sb(VA7, lTmp + 8);
            scatter_vnchwconv_b32(VA2, VA6, rep, dS8, dS16);
        }
        pipe_barrier(PIPE_V);

        if (ti + 2ULL < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint64_t nOff = LEAD + (ti + 1ULL) * MAX_C;
            const uint32_t nCnt = static_cast<uint32_t>((numElems - nOff < MAX_C) ? (numElems - nOff) : MAX_C);
            if (!aSc) LoadRowsC64(inA[s], aGm, start + nOff, 1U, nCnt);
            if (!bSc) LoadRowsC64(inB[s], bGm, start + nOff, 1U, nCnt);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }

        if (bSc) {
            ComputeC64MulScalar(bi, br, ar, ai, t0, t1, t2, t3, rep, cRe, cIm, sbr, sbi, mVal, invDen, fastScB);
            uint64_t lO[16]; BuildIntDstList(lO, outS[s]);
            set_va_reg_sb(VA6, lO); set_va_reg_sb(VA7, lO + 8);
            scatter_vnchwconv_b32(VA6, VA2, rep, dS16, dS8);
        } else if (aSc) {
            ComputeC64FastScalarADiv_Lin0C(aR0, aI0, ar, ai, br, bi, t0, t1, t2, t3, sq1, oneVec, accMin, rep);
            if (ti == 0ULL) { vmin(accMin, accMin, ar, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); }
            uint64_t lO[16]; BuildIntDstList(lO, outS[s]);
            set_va_reg_sb(VA6, lO); set_va_reg_sb(VA7, lO + 8);
            scatter_vnchwconv_b32(VA6, VA2, rep, dS16, dS8);
        } else {
            ComputeC64FastDiv_Lin0C(ar, ai, br, bi, t0, t1, t2, t3, sq0, sq1, oneVec, accMin, rep);
            if (ti == 0ULL) { vmin(accMin, accMin, br, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); }
            uint64_t lO[16]; BuildIntDstList(lO, outS[s]);
            set_va_reg_sb(VA6, lO); set_va_reg_sb(VA7, lO + 8);
            scatter_vnchwconv_b32(VA6, VA4, rep, dS16, dS8);
        }

        set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        StoreRowsC64(oGm, start + off, outS[s], 1U, cnt);
        if (ti == 0ULL && !bSc && totalTiles >= 8ULL) {
            StartMinDenomVec(accMin, tmpMM, 8U);
            if (__builtin_expect(!FinishMinDenomVec(tmpMM), 0)) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                RunC64LinFallback(aGm, bGm, oGm, inA[0], inA[1], inB[0], inB[1], outS[0], outS[1],
                                  ar, ai, br, bi, t0, t1, t2, t3, oneVec, accMin, start, numElems, aSc, aR0, aI0);
                return;
            }
        }
        if (ti + 2ULL < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
    }

    if (!bSc && __builtin_expect(!CheckDenomVecSafe(accMin, tmpMM, maxRep), 0)) {
        RunC64LinFallback(aGm, bGm, oGm, inA[0], inA[1], inB[0], inB[1], outS[0], outS[1],
                          ar, ai, br, bi, t0, t1, t2, t3, oneVec, accMin, start, numElems, aSc, aR0, aI0);
        return;
    }
    pipe_barrier(PIPE_MTE3);
}

__aicore__ inline __attribute__((noinline)) void RunC64TailRows(__gm__ float *aGm, __gm__ float *bGm, __gm__ float *oGm,
                                      const CoreTiling &data, uint32_t startRow, uint32_t remRows);

__aicore__ inline __attribute__((noinline)) void BuildC64RowPermuted(
    __ubuf__ float *rowSrc, __ubuf__ float *rowRe0, __ubuf__ float *rowIm1,
    __ubuf__ float *ar, __ubuf__ float *ai, __ubuf__ float *rowRe1, __ubuf__ float *rowIm0,
    __ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3,
    __ubuf__ float *t4, __ubuf__ float *t5, __ubuf__ float *tmpMM,
    uint32_t curC, uint32_t pad4, uint8_t repC, uint8_t dRep, bool hasRowB) {
    const uint32_t padRow64 = static_cast<uint32_t>(repC) * 64U;
    __ubuf__ uint32_t *linReIdx = reinterpret_cast<__ubuf__ uint32_t *>(t0);
    __ubuf__ uint32_t *linImIdx = reinterpret_cast<__ubuf__ uint32_t *>(t1);
    BuildLinC64Idx(linReIdx, linImIdx, padRow64);
    const uint32_t srcBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rowSrc));
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(t2), linReIdx, srcBase, 8, repC);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(t3), linImIdx, srcBase, 8, repC);
    pipe_barrier(PIPE_V);
    if (hasRowB) {
        ComputeC64SafeRecip1D(t2, t3, t5, t2, t3, ar, ai, rowRe1, rowIm0, repC);
        StartMinDenomVec(t5, tmpMM, repC);
    }
    const uint32_t padTot = static_cast<uint32_t>(dRep) * 64U;
    __ubuf__ int32_t *iLin = reinterpret_cast<__ubuf__ int32_t *>(ar);
    __ubuf__ float   *fLin = ai;
    __ubuf__ int32_t *iQ   = reinterpret_cast<__ubuf__ int32_t *>(t1);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
#pragma unroll
    for (uint32_t j = 0U; j < 16U; ++j) {
        iLin[0U  + j] = static_cast<int32_t>(4U * j + 0U);
        iLin[16U + j] = static_cast<int32_t>(4U * j + 1U);
        iLin[32U + j] = static_cast<int32_t>(4U * j + 2U);
        iLin[48U + j] = static_cast<int32_t>(4U * j + 3U);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    VecDoubleI32Add(iLin, 64U, padTot, 64);
    vconv_s322f32(fLin, iLin, dRep, 1, 1, 8, 8);
    vector_dup(t5, static_cast<float>(static_cast<int32_t>(pad4)), dRep, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vadds(t4, fLin, 0.25f, dRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(t4, t4, t5, dRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32f(iQ, t4, dRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_s322f32(t4, iQ, dRep, 1, 1, 8, 8);
    vector_dup(t5, static_cast<float>(static_cast<int32_t>(curC - 1U)), dRep, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    vmuls(t4, t4, -static_cast<float>(static_cast<int32_t>(pad4)), dRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(t4, fLin, t4, dRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmin(t4, t4, t5, dRep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(t4, t4, 4.0f, dRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(t0), t4, dRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(rowRe0), reinterpret_cast<__ubuf__ uint32_t *>(t0),
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(t2)), 8, dRep);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(rowIm1), reinterpret_cast<__ubuf__ uint32_t *>(t0),
            static_cast<uint32_t>(reinterpret_cast<uint64_t>(t3)), 8, dRep);
    pipe_barrier(PIPE_V);
}

__aicore__ inline __attribute__((noinline)) void RunGenC64Row(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                    const CoreTiling &data) {
    ICachePreLoad(4);
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool bypassR = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);
    const bool hasRowB = (data.bRow == 0U);
    const bool hasFullA = hasRowB;
    const bool hasFullB = !hasRowB;

    __gm__ float *aGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(dividend), bypassR && hasFullA);
    __gm__ float *bGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(divisor),  bypassR && hasFullB);
    __gm__ float *oGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(out),      bypassW);

    const bool splitCol = ((data.flags & CD_FLAG_SPLIT_COL) != 0U);
    const uint32_t gStart = core * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint32_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1U : 0U);
    uint32_t firstRow = 0U, lastRow = data.rows, cBegin = 0U, cEnd = data.cols;
    if (splitCol) {
        cBegin = gStart * data.wgUnit;
        cEnd   = gEnd   * data.wgUnit;
        if (cEnd > data.cols) cEnd = data.cols;
        if (cBegin >= cEnd) return;
    } else {
        firstRow = gStart * data.wgUnit;
        lastRow  = gEnd   * data.wgUnit;
        if (lastRow > data.rows) lastRow = data.rows;
        if (firstRow >= lastRow) return;
    }
    InitSocState();
    if ((data.cols & 3U) != 0U || splitCol) InitMovPadOne<float>();
    const uint32_t myRows = lastRow - firstRow;

    constexpr uint32_t MAX_C = 2048U;
    __ubuf__ float *inM[2]  = { reinterpret_cast<__ubuf__ float *>(0U),     reinterpret_cast<__ubuf__ float *>(16384U) };
    __ubuf__ float *outS[2] = { reinterpret_cast<__ubuf__ float *>(32768U), reinterpret_cast<__ubuf__ float *>(49152U) };
    __ubuf__ float *ar      = reinterpret_cast<__ubuf__ float *>(65536U);   // 8KB L1 G0
    __ubuf__ float *ai      = reinterpret_cast<__ubuf__ float *>(73984U);   // 8KB L1 G1
    __ubuf__ float *rowRe0  = reinterpret_cast<__ubuf__ float *>(82432U);   // 8KB L1 G0
    __ubuf__ float *rowRe1  = reinterpret_cast<__ubuf__ float *>(90880U);   // 8KB L1 G1
    __ubuf__ float *rowIm0  = reinterpret_cast<__ubuf__ float *>(99328U);   // 8KB L1 G0
    __ubuf__ float *rowIm1  = reinterpret_cast<__ubuf__ float *>(107776U);  // 8KB L1 G1
    __ubuf__ float *oneVec  = reinterpret_cast<__ubuf__ float *>(116480U);  // 8KB L1 G1
    __ubuf__ float *tmpMM   = reinterpret_cast<__ubuf__ float *>(124928U);  // 512B L1 G0
    __ubuf__ float *t0      = reinterpret_cast<__ubuf__ float *>(131072U);  // 8KB L2 G0
    __ubuf__ float *t1      = reinterpret_cast<__ubuf__ float *>(139520U);  // 8KB L2 G1
    __ubuf__ float *t2      = reinterpret_cast<__ubuf__ float *>(147968U);  // 8KB L2 G0
    __ubuf__ float *t3      = reinterpret_cast<__ubuf__ float *>(156416U);  // 8KB L2 G1
    __ubuf__ float *t4      = reinterpret_cast<__ubuf__ float *>(164864U);  // 8KB L2 G0
    __ubuf__ float *t5      = reinterpret_cast<__ubuf__ float *>(173312U);  // 8KB L2 G1
    __ubuf__ float *accMin  = reinterpret_cast<__ubuf__ float *>(182016U);  // 8KB L2 G1

    const uint32_t spanC = cEnd - cBegin;
    const uint32_t nCPass = (spanC + MAX_C - 1U) / MAX_C;
    const uint32_t stepC = (nCPass <= 1U) ? MAX_C : (((spanC + nCPass - 1U) / nCPass + 63U) & ~63U);
    __gm__ float *matGm = hasFullA ? aGm : bGm;
    const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};

    for (uint32_t c0 = cBegin; c0 < cEnd; c0 += stepC) {
        const uint32_t curC = (cEnd - c0 < stepC) ? (cEnd - c0) : stepC;
        const uint32_t pad4 = (curC + 3U) & ~3U;
        const uint8_t repC = static_cast<uint8_t>((curC + 63U) / 64U);
        const uint32_t repElems = static_cast<uint32_t>(repC) * 64U;
        const uint32_t gmStride = data.cols - curC;

        const bool mul64 = ((curC & 63U) == 0U && curC <= 1024U);
        const uint32_t safeSlotC = (hasFullB && (curC & 63U) != 0U) ? (MAX_C - 64U) : MAX_C;
        uint32_t batchR = (safeSlotC >= repElems) ? (1U + (safeSlotC - repElems) / pad4) : 1U;
        if (mul64) {
            const uint32_t fusedMaxR = MAX_C / curC;
            if (batchR > fusedMaxR) batchR = fusedMaxR;
        }
        if (batchR > 255U) batchR = 255U;
        if (batchR * pad4 > safeSlotC) {
            batchR = safeSlotC / pad4;
            if (batchR == 0U) batchR = 1U;
        }
        const bool fusedPerm = (!mul64 && batchR >= 2U && curC <= 1024U && ((batchR * pad4 + 63U) / 64U) <= 32U);
        const bool fused = (mul64 || fusedPerm);

        const uint32_t tileR = (myRows < batchR) ? myRows : batchR;
        const uint32_t totalTiles = (myRows + batchR - 1U) / batchR;
        const uint32_t r0Cnt = (myRows < batchR) ? myRows : batchR;

        LoadRowsC64_NI(outS[0], hasRowB ? bGm : aGm, c0, 1U, curC);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        LoadRowsC64_NI(inM[0], matGm, static_cast<uint64_t>(firstRow) * data.cols + c0, r0Cnt, curC, gmStride);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (totalTiles > 1U) {
            const uint32_t r1Cnt = (myRows - batchR < batchR) ? (myRows - batchR) : batchR;
            LoadRowsC64_NI(inM[1], matGm, static_cast<uint64_t>(firstRow + batchR) * data.cols + c0, r1Cnt, curC, gmStride);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        const uint8_t dRep = fused ? static_cast<uint8_t>((tileR * pad4 + 63U) / 64U) : repC;
        if (hasFullB) {
            vector_dup(oneVec, 1.0f, dRep, 1, 1, 8, 0);
            vector_dup(accMin, 1.0f, dRep, 1, 1, 8, 0);
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        if (fusedPerm) {
            if (hasRowB) PadC64TailTo64(outS[0], curC);
            BuildC64RowPermuted(outS[0], rowRe0, rowIm1, ar, ai, rowRe1, rowIm0,
                                t0, t1, t2, t3, t4, t5, tmpMM, curC, pad4, repC, dRep, hasRowB);
        } else {
            if (hasRowB) {
                PadC64TailTo64(outS[0], curC);
                DeinterleaveC64_Vnchw(ar, ai, outS[0], repC);
                pipe_barrier(PIPE_V);
                ComputeC64SafeRecip1D(rowRe0, rowIm1, t5, ar, ai, t0, t1, t2, t3, repC);
                StartMinDenomVec(t5, tmpMM, repC);
            } else {
                DeinterleaveC64_Vnchw(rowRe0, rowIm1, outS[0], repC);
                pipe_barrier(PIPE_V);
            }
            if (mul64 && tileR > 1U) {
                VecDoubleCopyReal<float>(rowRe0, curC, tileR * curC);
                VecDoubleCopyReal<float>(rowIm1, curC, tileR * curC);
            }
        }
        vadds(rowRe1, rowRe0, 0.0f, dRep, 1, 1, 8, 8);
        vadds(rowIm0, rowIm1, 0.0f, dRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        {
            uint64_t tmpL[16];
            BuildDeintDstList(tmpL, ar, ai); set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
            BuildIntSrcList(tmpL, hasRowB ? ar : t0, hasRowB ? ai : t1);
            set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
            BuildDeintSrcList(tmpL, inM[0]); set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
        }

        bool earlyFallbackDone = false;
        for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
            const uint32_t s = ti & 1U;
            const uint32_t rOff = ti * batchR;
            const uint32_t cb = (myRows - rOff < batchR) ? (myRows - rOff) : batchR;

            wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
            if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

            if (hasFullB && (curC & 63U) != 0U) {
                if (cb == 1U) {
                    PadC64TailTo64(inM[s], curC);
                } else {
                    vector_dup(inM[s] + cb * 2U * pad4, 1.0f, 2, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                }
            }

            if (fused) {
                const uint8_t totRep = static_cast<uint8_t>((cb * pad4 + 63U) / 64U);
                const uint16_t dS8  = (totRep == 1U) ? 0U : 8U;
                const uint16_t dS16 = (totRep == 1U) ? 0U : 16U;
                if (s == 0U) {
                    scatter_vnchwconv_b32(VA0, VA4, totRep, dS8, dS16);
                } else {
                    uint64_t lS1[16]; BuildDeintSrcList(lS1, reinterpret_cast<__ubuf__ float *>(16384U));
                    set_va_reg_sb(VA6, lS1); set_va_reg_sb(VA7, lS1 + 8);
                    scatter_vnchwconv_b32(VA0, VA6, totRep, dS8, dS16);
                }
                pipe_barrier(PIPE_V);
                if (ti + 2U < totalTiles) {
                    set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                    wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                    const uint32_t nROff = (ti + 2U) * batchR;
                    const uint32_t nCb = (myRows - nROff < batchR) ? (myRows - nROff) : batchR;
                    LoadRowsC64(inM[s], matGm, static_cast<uint64_t>(firstRow + nROff) * data.cols + c0, nCb, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
                }
                if (hasRowB) {
                    ComputeC64MulVecDual_0C(ar, ai, ar, ai, rowRe0, rowRe1, rowIm0, rowIm1, t0, t1, t2, t3, totRep);
                } else {
                    ComputeC64FastDiv_Irow0C(ar, ai, rowRe0, rowRe1, rowIm0, rowIm1, t0, t1, t2, t3, t4, t5,
                                             outS[s], t5, oneVec, accMin, totRep);
                    if (ti == 0U) { vmin(accMin, accMin, t5, totRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); }
                }
                {
                    uint64_t lO[16]; BuildIntDstList(lO, outS[s]);
                    set_va_reg_sb(VA6, lO); set_va_reg_sb(VA7, lO + 8);
                    scatter_vnchwconv_b32(VA6, VA2, totRep, dS16, dS8);
                }
            } else {
                const bool earlyRelease = (cb == 1U && ti + 2U < totalTiles);
                const uint16_t dS8  = (repC == 1U) ? 0U : 8U;
                const uint16_t dS16 = (repC == 1U) ? 0U : 16U;
                for (uint32_t r = 0U; r < cb; ++r) {
                    __ubuf__ float *outR = outS[s] + r * 2U * pad4;
                    if (__builtin_expect(cb == 1U, 1)) {
                        if (s == 0U) {
                            scatter_vnchwconv_b32(VA0, VA4, repC, dS8, dS16);
                        } else {
                            uint64_t lS1[16]; BuildDeintSrcList(lS1, reinterpret_cast<__ubuf__ float *>(16384U));
                            set_va_reg_sb(VA6, lS1); set_va_reg_sb(VA7, lS1 + 8);
                            scatter_vnchwconv_b32(VA0, VA6, repC, dS8, dS16);
                        }
                    } else {
                        DeinterleaveC64_Vnchw(ar, ai, inM[s] + r * 2U * pad4, repC);
                    }
                    pipe_barrier(PIPE_V);
                    if (earlyRelease) {
                        set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                        wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                        const uint32_t nROff = (ti + 2U) * batchR;
                        const uint32_t nCb = (myRows - nROff < batchR) ? (myRows - nROff) : batchR;
                        LoadRowsC64(inM[s], matGm, static_cast<uint64_t>(firstRow + nROff) * data.cols + c0, nCb, curC, gmStride);
                        set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
                    }
                    if (hasRowB) {
                        ComputeC64MulVecDual_0C(ar, ai, ar, ai, rowRe0, rowRe1, rowIm0, rowIm1, t0, t1, t2, t3, repC);
                    } else {
                        __ubuf__ float *denomB = (cb == 1U) ? outS[s] : t4;
                        ComputeC64FastDiv_Irow0C(ar, ai, rowRe0, rowRe1, rowIm0, rowIm1, t0, t1, t2, t3, t4, t5,
                                                 denomB, t5, oneVec, accMin, repC);
                        if (ti == 0U) { vmin(accMin, accMin, t5, repC, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); }
                    }
                    if (__builtin_expect(cb == 1U, 1)) {
                        uint64_t lO[16]; BuildIntDstList(lO, outS[s]);
                        set_va_reg_sb(VA6, lO); set_va_reg_sb(VA7, lO + 8);
                        scatter_vnchwconv_b32(VA6, VA2, repC, dS16, dS8);
                    } else {
                        InterleaveC64_Vnchw(outR, hasRowB ? ar : t0, hasRowB ? ai : t1, repC);
                    }
                    if (r + 1U < cb) pipe_barrier(PIPE_V);
                }
                if (!earlyRelease && ti + 2U < totalTiles) {
                    set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                    wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
                    const uint32_t nROff = (ti + 2U) * batchR;
                    const uint32_t nCb = (myRows - nROff < batchR) ? (myRows - nROff) : batchR;
                    LoadRowsC64(inM[s], matGm, static_cast<uint64_t>(firstRow + nROff) * data.cols + c0, nCb, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
                }
            }

            set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
            wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
            StoreRowsC64(oGm, static_cast<uint64_t>(firstRow + rOff) * data.cols + c0, outS[s], cb, curC, gmStride);
            if (ti == 0U && hasFullB && totalTiles >= 6U) {
                StartMinDenomVec(accMin, tmpMM, fused ? static_cast<uint8_t>((cb * pad4 + 63U) / 64U) : repC);
                if (__builtin_expect(!FinishMinDenomVec(tmpMM), 0)) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    pipe_barrier(PIPE_MTE3);
                    RunC64Fallback2D(aGm, bGm, oGm, inM[0], inM[1], outS[0], outS[1], ar, ai, rowRe0, rowIm1,
                                     t0, t1, t2, t3, t4, t5, oneVec, accMin, firstRow, myRows, c0, curC, data.cols, repC,
                                     true, false, hasFullA, false);
                    earlyFallbackDone = true;
                    break;
                }
            }
            if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
        }

        if (!earlyFallbackDone) {
            const bool fbFullB = hasFullB && __builtin_expect(!CheckDenomVecSafe(accMin, tmpMM, dRep), 0);
            const bool fbRowB  = hasRowB  && __builtin_expect(!FinishMinDenomVec(tmpMM, 1.0e-34f), 0);
            pipe_barrier(PIPE_MTE3);
            if (__builtin_expect(fbFullB || fbRowB, 0)) {
                RunC64Fallback2D(aGm, bGm, oGm, inM[0], inM[1], outS[0], outS[1], ar, ai, rowRe0, rowIm1,
                                 t0, t1, t2, t3, t4, t5, oneVec, accMin, firstRow, myRows, c0, curC, data.cols, repC,
                                 fbFullB, fbRowB, hasFullA, false);
            }
        }
        if (c0 + stepC < cEnd) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
    }
}

struct C64ColUnfCtx {
    __gm__ float *matGm;
    __ubuf__ float *colRaw;
    uint32_t baseRow;
    uint32_t chunkRows;
    uint32_t batchR;
    uint32_t totalTiles;
    uint32_t c0;
    uint32_t curC;
    uint32_t cols;
    uint32_t pad4;
    uint32_t gmStride;
    uint8_t repC;
    uint8_t flags; // bit0: needMat, bit1: hasColB, bit2: hasFullA, bit3: hasRowB
};

// 7 register args ONLY -> ZERO GM stack spills on every tile!
__aicore__ inline __attribute__((noinline)) void RunGenC64ColUnfused(
    const C64ColUnfCtx *ctx, __ubuf__ float *inM, __ubuf__ float *outS,
    uint32_t rOff, uint32_t cb, uint32_t ti, event_t inEv) {
    __ubuf__ float *ar     = reinterpret_cast<__ubuf__ float *>(65536U);
    __ubuf__ float *ai     = reinterpret_cast<__ubuf__ float *>(73984U);
    __ubuf__ float *rowRe0 = reinterpret_cast<__ubuf__ float *>(82432U);
    __ubuf__ float *rowRe1 = reinterpret_cast<__ubuf__ float *>(90880U);
    __ubuf__ float *rowIm0 = reinterpret_cast<__ubuf__ float *>(99328U);
    __ubuf__ float *rowIm1 = reinterpret_cast<__ubuf__ float *>(107776U);
    __ubuf__ float *oneVec = reinterpret_cast<__ubuf__ float *>(116480U);
    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(139520U);
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(147968U);
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(156416U);
    __ubuf__ float *t5     = reinterpret_cast<__ubuf__ float *>(173312U);
    __ubuf__ float *accMin = reinterpret_cast<__ubuf__ float *>(182016U);
    __ubuf__ float *colRaw = ctx->colRaw;
    __ubuf__ float *fColRe = colRaw;
    __ubuf__ float *fColIm = colRaw + 512U;
    __gm__ float *matGm = ctx->matGm;
    const uint32_t baseRow    = ctx->baseRow;
    const uint32_t chunkRows  = ctx->chunkRows;
    const uint32_t batchR     = ctx->batchR;
    const uint32_t totalTiles = ctx->totalTiles;
    const uint32_t c0         = ctx->c0;
    const uint32_t curC       = ctx->curC;
    const uint32_t cols       = ctx->cols;
    const uint32_t pad4       = ctx->pad4;
    const uint32_t gmStride   = ctx->gmStride;
    const uint8_t  repC       = ctx->repC;
    const bool needMat  = ((ctx->flags & 1U) != 0U);
    const bool hasColB  = ((ctx->flags & 2U) != 0U);
    const bool hasFullA = ((ctx->flags & 4U) != 0U);
    const bool hasRowB  = ((ctx->flags & 8U) != 0U);
    const bool earlyRelease = (needMat && cb == 1U && ti + 2U < totalTiles);
    for (uint32_t r = 0U; r < cb; ++r) {
        __ubuf__ float *outR = outS + r * 2U * pad4;
        if (hasColB) {
            float cRe = fColRe[rOff + r];
            float cIm = fColIm[rOff + r];
            if (hasFullA) {
                DeinterleaveC64_Vnchw(ar, ai, inM + r * 2U * pad4, repC);
                pipe_barrier(PIPE_V);
                if (earlyRelease) {
                    set_flag(PIPE_V, PIPE_MTE2, inEv);
                    wait_flag(PIPE_V, PIPE_MTE2, inEv);
                    const uint32_t nROff = (ti + 2U) * batchR;
                    const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                    LoadRowsC64_NI(inM, matGm, static_cast<uint64_t>(baseRow + nROff) * cols + c0, nCb, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, inEv);
                }
                ComputeC64MulScalar(ar, ai, ar, ai, t0, t1, t2, t3, repC, cRe, cIm, 0.0f, 0.0f, 1.0f, 1.0f, true);
                InterleaveC64_Vnchw(outR, ar, ai, repC);
            } else {
                ComputeC64MulScalar(ar, ai, rowRe0, rowIm1, t0, t1, t2, t3, repC, cRe, cIm, 0.0f, 0.0f, 1.0f, 1.0f, true);
                InterleaveC64_Vnchw(outR, ar, ai, repC);
            }
        } else {
            float aR0 = colRaw[2U * (rOff + r)];
            float aI0 = colRaw[2U * (rOff + r) + 1U];
            if (hasRowB) {
                ComputeC64MulScalar(ar, ai, rowRe0, rowIm1, t0, t1, t2, t3, repC, aR0, aI0, 0.0f, 0.0f, 1.0f, 1.0f, true);
                InterleaveC64_Vnchw(outR, ar, ai, repC);
            } else {
                DeinterleaveC64_Vnchw(ai, ar, inM + r * 2U * pad4, repC);
                pipe_barrier(PIPE_V);
                if (earlyRelease) {
                    set_flag(PIPE_V, PIPE_MTE2, inEv);
                    wait_flag(PIPE_V, PIPE_MTE2, inEv);
                    const uint32_t nROff = (ti + 2U) * batchR;
                    const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                    LoadRowsC64_NI(inM, matGm, static_cast<uint64_t>(baseRow + nROff) * cols + c0, nCb, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, inEv);
                }
                ComputeC64FastScalarADiv_Lin0C(aR0, aI0, rowIm0, rowRe1, ai, ar, t0, t1, t2, t3, t5, oneVec, accMin, repC);
                InterleaveC64_Vnchw(outR, t0, t1, repC);
            }
        }
        if (r + 1U < cb) pipe_barrier(PIPE_V);
    }
    if (needMat && !earlyRelease && ti + 2U < totalTiles) {
        set_flag(PIPE_V, PIPE_MTE2, inEv);
        wait_flag(PIPE_V, PIPE_MTE2, inEv);
        const uint32_t nROff = (ti + 2U) * batchR;
        const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
        LoadRowsC64_NI(inM, matGm, static_cast<uint64_t>(baseRow + nROff) * cols + c0, nCb, curC, gmStride);
        set_flag(PIPE_MTE2, PIPE_V, inEv);
    }
}

__aicore__ inline uint64_t VnchwMask64(uint32_t sLane, uint32_t eLane) {
    uint64_t mask = 0ULL;
#pragma unroll
    for (uint32_t q = 0U; q < 4U; ++q) {
        const uint32_t j0 = (sLane + 3U - q) >> 2U;
        const uint32_t j1 = (eLane + 3U - q) >> 2U;
        mask |= (((1ULL << (j1 - j0)) - 1ULL) << j0) << (q * 16U);
    }
    return mask;
}

__aicore__ inline __attribute__((noinline)) void FillFlatColC64Vnchw(
    __ubuf__ float *dstRe, __ubuf__ float *dstIm,
    __ubuf__ float *colRe, __ubuf__ float *colIm,
    uint32_t &rowIdx, uint32_t &colRem, uint32_t cols, uint32_t cnt) {
    uint32_t rIdx = rowIdx;
    uint32_t cRem = colRem;
    uint32_t pos = 0U;
    while (pos < cnt) {
        uint32_t seg = (cnt - pos < cRem) ? (cnt - pos) : cRem;
        const uint32_t segOrig = seg;
        float cr  = colRe[rIdx];
        float cim = colIm[rIdx];
        const uint32_t sLane = pos & 63U;
        if (sLane != 0U) {
            const uint32_t blkBase = pos - sLane;
            const uint32_t take = (seg < 64U - sLane) ? seg : (64U - sLane);
            set_vector_mask(0ULL, VnchwMask64(sLane, sLane + take));
            vector_dup(dstRe + blkBase, cr,  1, 1, 1, 8, 0);
            vector_dup(dstIm + blkBase, cim, 1, 1, 1, 8, 0);
            pos += take;
            seg -= take;
        }
        const uint32_t fullReps = seg >> 6U;
        if (fullReps > 0U) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vector_dup(dstRe + pos, cr,  static_cast<uint8_t>(fullReps), 1, 1, 8, 0);
            vector_dup(dstIm + pos, cim, static_cast<uint8_t>(fullReps), 1, 1, 8, 0);
            pos += fullReps << 6U;
            seg -= fullReps << 6U;
        }
        if (seg > 0U) {
            set_vector_mask(0ULL, VnchwMask64(0U, seg));
            vector_dup(dstRe + pos, cr,  1, 1, 1, 8, 0);
            vector_dup(dstIm + pos, cim, 1, 1, 1, 8, 0);
            pos += seg;
        }
        cRem -= segOrig;
        if (cRem == 0U) {
            ++rIdx;
            cRem = cols;
        }
    }
    rowIdx = rIdx;
    colRem = cRem;
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    pipe_barrier(PIPE_V);
}

__aicore__ inline __attribute__((noinline)) void RunGenC64FlatCol(
    __gm__ float *aGm, __gm__ float *bGm, __gm__ float *oGm, const CoreTiling &data,
    uint32_t firstRow, uint32_t myRows, uint32_t alignedRows, bool hasFullA, bool hasColB) {
    ICachePreLoad(4);
    constexpr uint32_t CHUNK_C = 1920U; // 15 KB 32B-aligned flat slots (30 repeats)!
    constexpr uint32_t COL_CAP = 512U;  // exact multiple of 4 >= rowUnit4!
    __ubuf__ float *fIn[2]      = { reinterpret_cast<__ubuf__ float *>(0U),      reinterpret_cast<__ubuf__ float *>(16384U) };
    __ubuf__ float *fOut[2]     = { reinterpret_cast<__ubuf__ float *>(32768U),  reinterpret_cast<__ubuf__ float *>(49152U) };
    __ubuf__ float *fAr         = reinterpret_cast<__ubuf__ float *>(65536U);    // L1 G0
    __ubuf__ float *fAi         = reinterpret_cast<__ubuf__ float *>(73984U);    // L1 G1
    __ubuf__ float *expIm       = reinterpret_cast<__ubuf__ float *>(82432U);    // L1 G0
    __ubuf__ float *expRe       = reinterpret_cast<__ubuf__ float *>(90880U);    // L1 G1
    __ubuf__ float *fOneVec     = reinterpret_cast<__ubuf__ float *>(99584U);    // L1 G1
    __ubuf__ float *accMin      = reinterpret_cast<__ubuf__ float *>(107776U);   // L1 G1
    __ubuf__ float *fColRaw     = reinterpret_cast<__ubuf__ float *>(116224U);   // 4KB (512 c64)
    __ubuf__ float *colCRe      = reinterpret_cast<__ubuf__ float *>(120320U);   // 2KB
    __ubuf__ float *colCIm      = reinterpret_cast<__ubuf__ float *>(122624U);   // 2KB
    __ubuf__ uint32_t *linReIdx = reinterpret_cast<__ubuf__ uint32_t *>(124928U);// 2KB
    __ubuf__ uint32_t *linImIdx = reinterpret_cast<__ubuf__ uint32_t *>(126976U);// 2KB
    __ubuf__ float *fT0         = reinterpret_cast<__ubuf__ float *>(131072U);   // L2 G0
    __ubuf__ float *fT1         = reinterpret_cast<__ubuf__ float *>(139520U);   // L2 G1
    __ubuf__ float *fT2         = reinterpret_cast<__ubuf__ float *>(147968U);   // L2 G0
    __ubuf__ float *fT3         = reinterpret_cast<__ubuf__ float *>(156416U);   // L2 G1
    __ubuf__ float *fTmpMM      = reinterpret_cast<__ubuf__ float *>(164864U);   // 512B

    __gm__ float *matGm = hasFullA ? aGm : bGm;
    __gm__ float *colGm = hasColB  ? bGm : aGm;
    const uint32_t cols = data.cols;
    const bool hasFullB = !hasFullA;

    const uint32_t padColN = (alignedRows >= COL_CAP) ? COL_CAP : ((alignedRows + 63U) & ~63U);
    BuildLinC64Idx(linReIdx, linImIdx, padColN);

    const uint8_t accRep = hasFullB ? 30U : static_cast<uint8_t>((padColN + 63U) / 64U);
    if (hasFullB) {
        vector_dup(fOneVec, 1.0f, 30, 1, 1, 8, 0);
        vector_dup(accMin,  1.0f, 30, 1, 1, 8, 0);
    } else {
        vector_dup(accMin, 1.0f, accRep, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);

    const event_t inEv[2]  = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
    uint32_t gTi = 0U;
    bool outPending[2] = {false, false};

    for (uint32_t rChunk = 0U; rChunk < alignedRows; rChunk += COL_CAP) {
        const uint32_t chunkRows = (alignedRows - rChunk < COL_CAP) ? (alignedRows - rChunk) : COL_CAP;
        const uint32_t baseRow = firstRow + rChunk;
        const uint64_t flatStart = static_cast<uint64_t>(baseRow) * cols;
        const uint64_t chunkFlat = static_cast<uint64_t>(chunkRows) * cols;
        const uint64_t totalTiles = (chunkFlat + CHUNK_C - 1ULL) / CHUNK_C;

        LoadRowsC64(fColRaw, colGm, baseRow, 1U, chunkRows);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        const uint32_t c0Cnt = static_cast<uint32_t>((chunkFlat < CHUNK_C) ? chunkFlat : CHUNK_C);
        LoadRowsC64(fIn[0], matGm, flatStart, 1U, c0Cnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (totalTiles > 1ULL) {
            const uint32_t c1Cnt = static_cast<uint32_t>((chunkFlat - CHUNK_C < CHUNK_C) ? (chunkFlat - CHUNK_C) : CHUNK_C);
            LoadRowsC64(fIn[1], matGm, flatStart + CHUNK_C, 1U, c1Cnt);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        const uint8_t repCol = static_cast<uint8_t>((chunkRows + 63U) / 64U);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        if (hasColB) PadC64TailTo64(fColRaw, chunkRows);
        const uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fColRaw));
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(colCRe), linReIdx, rawBase, 8, repCol);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(colCIm), linImIdx, rawBase, 8, repCol);
        pipe_barrier(PIPE_V);
        if (hasColB) {
            ComputeC64SafeRecip1D(colCRe, colCIm, fOneVec, colCRe, colCIm, fT0, fT1, fT2, fT3, repCol);
            vmin(accMin, accMin, fOneVec, repCol, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

        uint32_t rowIdx = 0U;
        uint32_t colRem = cols;
        for (uint64_t ti = 0ULL; ti < totalTiles; ++ti, ++gTi) {
            const uint32_t sIn  = static_cast<uint32_t>(ti & 1ULL);
            const uint32_t sOut = gTi & 1U;
            const uint64_t off  = ti * CHUNK_C;
            const uint32_t cnt  = static_cast<uint32_t>((chunkFlat - off < CHUNK_C) ? (chunkFlat - off) : CHUNK_C);
            const uint8_t totRep = static_cast<uint8_t>((cnt + 63U) / 64U);

            FillFlatColC64Vnchw(expRe, expIm, colCRe, colCIm, rowIdx, colRem, cols, cnt);

            wait_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
            if (outPending[sOut]) {
                wait_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                outPending[sOut] = false;
            }

            if (hasFullB && (cnt & 63U) != 0U) PadC64TailTo64(fIn[sIn], cnt);
            DeinterleaveC64_Vnchw(fAr, fAi, fIn[sIn], totRep);
            pipe_barrier(PIPE_V);

            if (ti + 2ULL < totalTiles) {
                set_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                wait_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                const uint64_t nOff = (ti + 2ULL) * CHUNK_C;
                const uint32_t nCnt = static_cast<uint32_t>((chunkFlat - nOff < CHUNK_C) ? (chunkFlat - nOff) : CHUNK_C);
                LoadRowsC64(fIn[sIn], matGm, flatStart + nOff, 1U, nCnt);
                set_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
            }

            if (hasColB) {
                ComputeC64MulVec_NoVmla(fAr, fAi, fAr, fAi, expRe, expIm, fT0, fT1, fT2, fT3, totRep);
                InterleaveC64_Vnchw(fOut[sOut], fAr, fAi, totRep);
            } else {
                ComputeC64FastDiv_PreserveA_0C(expRe, expIm, fAr, fAi, fT0, fT1, fT2, fT3, fOut[sOut], fOneVec, accMin, totRep);
                InterleaveC64_Vnchw(fOut[sOut], fT2, fT3, totRep);
            }
            pipe_barrier(PIPE_V);

            set_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
            wait_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
            StoreRowsC64(oGm, flatStart + off, fOut[sOut], 1U, cnt);
            if (ti + 2ULL < totalTiles || rChunk + COL_CAP < alignedRows) {
                set_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                outPending[sOut] = true;
            }
        }
        if (rChunk + COL_CAP < alignedRows) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            set_flag(PIPE_S, PIPE_V, EVENT_ID5);    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
        }
    }

    const bool safeOk = hasFullB ? CheckDenomVecSafe(accMin, fTmpMM, 30U)
                                 : CheckDenomVecSafe(accMin, fTmpMM, accRep, 1.0e-34f);
    if (outPending[0]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[0]); outPending[0] = false; }
    if (outPending[1]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[1]); outPending[1] = false; }
    pipe_barrier(PIPE_MTE3);

    if (__builtin_expect(!safeOk, 0)) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        RunC64TailRows(aGm, bGm, oGm, data, firstRow, myRows);
        return;
    }
    if (alignedRows < myRows) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        RunC64TailRows(aGm, bGm, oGm, data, firstRow + alignedRows, myRows - alignedRows);
    }
}

__aicore__ inline __attribute__((noinline)) void RunGenC64Col(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                    const CoreTiling &data) {
    ICachePreLoad(4);
    InitSocState();
    InitMovPadOne<float>();
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool bypassR  = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW  = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);
    const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
    const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
    const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
    const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
    const bool hasColA  = (data.aCol == 0U);
    const bool hasColB  = (data.bCol == 0U);
    const bool needMat  = (hasFullA || hasFullB);

    __gm__ float *aGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(dividend), bypassR && hasFullA);
    __gm__ float *bGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(divisor),  bypassR && hasFullB);
    __gm__ float *oGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(out),      bypassW);

    const bool splitCol = ((data.flags & CD_FLAG_SPLIT_COL) != 0U);
    const uint32_t gStart = core * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint32_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1U : 0U);
    uint32_t firstRow = 0U, lastRow = data.rows, cBegin = 0U, cEnd = data.cols;
    if (splitCol) {
        cBegin = gStart * data.wgUnit;
        cEnd   = gEnd   * data.wgUnit;
        if (cEnd > data.cols) cEnd = data.cols;
        if (cBegin >= cEnd) return;
    } else {
        firstRow = gStart * data.wgUnit;
        lastRow  = gEnd   * data.wgUnit;
        if (lastRow > data.rows) lastRow = data.rows;
        if (firstRow >= lastRow) return;
    }
    const uint32_t myRows = lastRow - firstRow;

    if (!splitCol && data.wgUnit > 1U && needMat && (data.cols & 63U) != 0U && data.cols > 255U) {
        const uint32_t rowUnit4 = 4U / GcdPow2K(data.cols, 4U);
        const uint32_t alignedRows = (myRows / rowUnit4) * rowUnit4;
        if (alignedRows >= rowUnit4) {
            RunGenC64FlatCol(aGm, bGm, oGm, data, firstRow, myRows, alignedRows, hasFullA, hasColB);
            return;
        }
    }

    constexpr uint32_t MAX_C = 2048U;
    __ubuf__ float *inM[2]  = { reinterpret_cast<__ubuf__ float *>(0U), reinterpret_cast<__ubuf__ float *>(16384U) };
    __ubuf__ float *outS[2] = {
        needMat ? reinterpret_cast<__ubuf__ float *>(32768U) : reinterpret_cast<__ubuf__ float *>(0U),
        needMat ? reinterpret_cast<__ubuf__ float *>(49152U) : reinterpret_cast<__ubuf__ float *>(32768U)
    };
    const uint32_t slotC = needMat ? 2048U : 4096U;

    __ubuf__ float *ar     = reinterpret_cast<__ubuf__ float *>(65536U);  // 8KB L1 G0
    __ubuf__ float *ai     = reinterpret_cast<__ubuf__ float *>(73984U);  // 8KB L1 G1
    __ubuf__ float *rowRe0 = reinterpret_cast<__ubuf__ float *>(82432U);  // 8KB L1 G0
    __ubuf__ float *rowRe1 = reinterpret_cast<__ubuf__ float *>(90880U);  // 8KB L1 G1
    __ubuf__ float *rowIm0 = reinterpret_cast<__ubuf__ float *>(99328U);  // 8KB L1 G0
    __ubuf__ float *rowIm1 = reinterpret_cast<__ubuf__ float *>(107776U); // 8KB L1 G1
    __ubuf__ float *oneVec = reinterpret_cast<__ubuf__ float *>(116480U); // 8KB L1 G1
    __ubuf__ float *tmpMM  = reinterpret_cast<__ubuf__ float *>(124928U); // 512B L1 G0
    __ubuf__ float *bRe0   = reinterpret_cast<__ubuf__ float *>(125440U); // 1280B L1 G0
    __ubuf__ float *bRe1   = reinterpret_cast<__ubuf__ float *>(126720U); // 1280B L1 G1
    __ubuf__ float *bIm0   = reinterpret_cast<__ubuf__ float *>(128000U); // 1280B L1 G0
    __ubuf__ float *bIm1   = reinterpret_cast<__ubuf__ float *>(129280U); // 1280B L1 G1
    __ubuf__ float *colRaw = (hasRowA || hasRowB) ? oneVec : rowRe0;

    __ubuf__ float *t0     = reinterpret_cast<__ubuf__ float *>(131072U); // 8KB L2 G0
    __ubuf__ float *t1     = reinterpret_cast<__ubuf__ float *>(139520U); // 8KB L2 G1
    __ubuf__ float *t2     = reinterpret_cast<__ubuf__ float *>(147968U); // 8KB L2 G0
    __ubuf__ float *t3     = reinterpret_cast<__ubuf__ float *>(156416U); // 8KB L2 G1
    __ubuf__ float *t4     = reinterpret_cast<__ubuf__ float *>(164864U); // 8KB L2 G0
    __ubuf__ float *t5     = reinterpret_cast<__ubuf__ float *>(173312U); // 8KB L2 G1
    __ubuf__ float *accMin = reinterpret_cast<__ubuf__ float *>(182016U); // 8KB L2 G1

    const uint32_t spanC = cEnd - cBegin;
    const uint32_t nCPass = (spanC + MAX_C - 1U) / MAX_C;
    const uint32_t stepC = (nCPass <= 1U) ? MAX_C : (((spanC + nCPass - 1U) / nCPass + 63U) & ~63U);
    __gm__ float *matGm = hasFullA ? aGm : bGm;
    __gm__ float *colGm = hasColA ? aGm : bGm;

    bool linIdxReady = false;
    bool colBHoisted = false;
    bool colBHoistSafe = true;
    const bool wantHoistColB = (hasColB && myRows <= 512U && nCPass > 1U);

    for (uint32_t c0 = cBegin; c0 < cEnd; c0 += stepC) {
        const uint32_t curC = (cEnd - c0 < stepC) ? (cEnd - c0) : stepC;
        const uint32_t pad4 = (curC + 3U) & ~3U;
        const uint8_t repC = static_cast<uint8_t>((curC + 63U) / 64U);
        const uint32_t repElems = static_cast<uint32_t>(repC) * 64U;
        const uint32_t gmStride = data.cols - curC;

        const bool fusedColB    = (hasFullA && hasColB && (curC & 63U) == 0U && curC <= 2048U);
        const bool fusedInvCol  = (hasColA  && hasFullB && (curC & 63U) == 0U && curC <= 2048U);
        const bool fusedOuter   = (!needMat && (curC & 63U) == 0U && curC <= 2048U);
        const bool useVecColExp = ((fusedInvCol && curC <= 1024U) || ((fusedColB || fusedOuter) && curC <= 128U));
        // Unified vectorized linear col path for ALL hasColB + useVecColExp!
        const bool useLinCol    = (hasColB || useVecColExp);
        const bool fusedAny     = (fusedColB || fusedInvCol || fusedOuter);
        const uint32_t safeSlotC = (hasFullB && (curC & 63U) != 0U) ? (slotC - 64U) : slotC;
        uint32_t batchR = (safeSlotC >= repElems) ? (1U + (safeSlotC - repElems) / pad4) : 1U;
        if (fusedAny) {
            const uint32_t fusedCap = (fusedOuter && curC > 128U) ? slotC : MAX_C;
            const uint32_t fusedMaxR = fusedCap / curC;
            if (batchR > fusedMaxR) batchR = fusedMaxR;
        }
        if (batchR > 255U) batchR = 255U;
        if (needMat && batchR * pad4 > safeSlotC) {
            batchR = safeSlotC / pad4;
            if (batchR == 0U) batchR = 1U;
        }

        const uint32_t tileR = (myRows < batchR) ? myRows : batchR;
        const uint32_t chunkMax = useLinCol ? 512U : 1024U;
        const uint32_t chunk0Rows = (myRows < chunkMax) ? myRows : chunkMax;
        const uint32_t tiles0 = (chunk0Rows + batchR - 1U) / batchR;

        __ubuf__ float    *fColRe   = colRaw;
        __ubuf__ float    *fColIm   = colRaw + 512U;
        __ubuf__ uint32_t *linReIdx = reinterpret_cast<__ubuf__ uint32_t *>(colRaw + 1024U);
        __ubuf__ uint32_t *linImIdx = reinterpret_cast<__ubuf__ uint32_t *>(colRaw + 1536U);

        bool preloadedFirstChunk = false;
        bool preloadedCol0 = colBHoisted;

        if (hasRowA || hasRowB) {
            LoadRowsC64_NI(outS[0], hasRowB ? bGm : aGm, c0, 1U, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            if (!colBHoisted) {
                if (useLinCol) {
                    LoadRowsC64_NI(t4, colGm, firstRow, 1U, chunk0Rows);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                } else {
                    LoadRowsC64_NI(colRaw, aGm, firstRow, 1U, chunk0Rows);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                }
                preloadedCol0 = true;
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            if (hasRowB) {
                PadC64TailTo64(outS[0], curC);
                DeinterleaveC64_NI(ar, ai, outS[0], repC);
                pipe_barrier(PIPE_V);
                ComputeC64SafeRecip1D(rowRe0, rowIm1, t5, ar, ai, t0, t1, t2, t3, repC);
                StartMinDenomVec(t5, tmpMM, repC);
            } else {
                DeinterleaveC64_NI(rowRe0, rowIm1, outS[0], repC);
                pipe_barrier(PIPE_V);
            }
        } else {
            // needMat (hasFullA && hasColB, or hasColA && hasFullB): Cycle-0 overlapped col + mat preload!
            if (!colBHoisted) {
                if (useLinCol) {
                    LoadRowsC64_NI(t4, colGm, firstRow, 1U, chunk0Rows);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                } else {
                    LoadRowsC64_NI(colRaw, aGm, firstRow, 1U, chunk0Rows);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                }
                preloadedCol0 = true;
            }
            const uint32_t r0Cnt = (chunk0Rows < batchR) ? chunk0Rows : batchR;
            LoadRowsC64_NI(inM[0], matGm, static_cast<uint64_t>(firstRow) * data.cols + c0, r0Cnt, curC, gmStride);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (tiles0 > 1U) {
                const uint32_t r1Cnt = (chunk0Rows - batchR < batchR) ? (chunk0Rows - batchR) : batchR;
                LoadRowsC64_NI(inM[1], matGm, static_cast<uint64_t>(firstRow + batchR) * data.cols + c0, r1Cnt, curC, gmStride);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
            preloadedFirstChunk = true;
        }

        if (useLinCol && !linIdxReady) {
            const uint32_t padColN = (myRows > chunk0Rows) ? 512U : ((chunk0Rows + 63U) & ~63U);
            BuildLinC64Idx(linReIdx, linImIdx, padColN);
            linIdxReady = true;
        }

        const uint8_t maxAccRep = fusedInvCol ? static_cast<uint8_t>(tileR * repC) : repC;
        const uint8_t maxColRep = static_cast<uint8_t>((myRows > chunk0Rows) ? 8U : ((chunk0Rows + 63U) / 64U));
        if (hasFullB) {
            vector_dup(oneVec, 1.0f, maxAccRep, 1, 1, 8, 0);
            vector_dup(accMin, 1.0f, maxAccRep, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        } else if (hasColB && !colBHoisted) {
            vector_dup(accMin, 1.0f, maxColRep, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }

        // Pre-hoist VA0..VA5 with ONE scoped tmpL[16] AFTER prologue DeinterleaveC64_NI (ZERO live VA stack!)
        if (fusedAny) {
            uint64_t tmpL[16];
            if (fusedOuter) {
                BuildIntDstList(tmpL, reinterpret_cast<__ubuf__ float *>(0U));     set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
                BuildIntDstList(tmpL, reinterpret_cast<__ubuf__ float *>(32768U)); set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
                BuildIntSrcList(tmpL, ar, (curC <= 128U) ? ai : (t0 + 64U));       set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
            } else {
                BuildDeintDstList(tmpL, fusedInvCol ? ai : ar, fusedInvCol ? ar : ai);
                set_va_reg_sb(VA0, tmpL); set_va_reg_sb(VA1, tmpL + 8);
                BuildIntSrcList(tmpL, (fusedColB && curC <= 128U) ? ar : t0,
                                      (fusedColB && curC <= 128U) ? ai : t1);
                set_va_reg_sb(VA2, tmpL); set_va_reg_sb(VA3, tmpL + 8);
                BuildDeintSrcList(tmpL, reinterpret_cast<__ubuf__ float *>(0U));
                set_va_reg_sb(VA4, tmpL); set_va_reg_sb(VA5, tmpL + 8);
            }
        }

        uint32_t gTi = 0U;
        bool outPending[2] = {false, false};
        const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
        const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};

        for (uint32_t rChunk = 0U; rChunk < myRows; rChunk += chunkMax) {
            const uint32_t chunkRows = (myRows - rChunk < chunkMax) ? (myRows - rChunk) : chunkMax;
            const uint32_t baseRow = firstRow + rChunk;
            const uint32_t totalTiles = (chunkRows + batchR - 1U) / batchR;

            if (!colBHoisted && !(rChunk == 0U && preloadedCol0)) {
                if (useLinCol) {
                    LoadRowsC64_NI(t4, colGm, baseRow, 1U, chunkRows);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                } else {
                    LoadRowsC64_NI(colRaw, aGm, baseRow, 1U, chunkRows);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                }
            }
            if (needMat && !(rChunk == 0U && preloadedFirstChunk)) {
                const uint32_t r0Cnt = (chunkRows < batchR) ? chunkRows : batchR;
                LoadRowsC64_NI(inM[0], matGm, static_cast<uint64_t>(baseRow) * data.cols + c0, r0Cnt, curC, gmStride);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (totalTiles > 1U) {
                    const uint32_t r1Cnt = (chunkRows - batchR < batchR) ? (chunkRows - batchR) : batchR;
                    LoadRowsC64_NI(inM[1], matGm, static_cast<uint64_t>(baseRow + batchR) * data.cols + c0, r1Cnt, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                }
            }

            if (!colBHoisted) {
                if (useLinCol) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    const uint8_t repCol = static_cast<uint8_t>((chunkRows + 63U) / 64U);
                    if (hasColB) PadC64TailTo64(t4, chunkRows);
                    const uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(t4));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(fColRe), linReIdx, rawBase, 8, repCol);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(fColIm), linImIdx, rawBase, 8, repCol);
                    pipe_barrier(PIPE_V);
                    if (hasColB) {
                        ComputeC64SafeRecip1D(fColRe, fColIm, t5, fColRe, fColIm, t0, t1, t2, t3, repCol);
                        vmin(accMin, accMin, t5, repCol, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        if (!useVecColExp) {
                            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                        }
                    }
                } else {
                    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
                }
            }

            C64ColUnfCtx unfCtx;
            unfCtx.matGm = matGm;
            unfCtx.colRaw = colRaw;
            unfCtx.baseRow = baseRow;
            unfCtx.chunkRows = chunkRows;
            unfCtx.batchR = batchR;
            unfCtx.totalTiles = totalTiles;
            unfCtx.c0 = c0;
            unfCtx.curC = curC;
            unfCtx.cols = data.cols;
            unfCtx.pad4 = pad4;
            unfCtx.gmStride = gmStride;
            unfCtx.repC = repC;
            unfCtx.flags = static_cast<uint8_t>((needMat ? 1U : 0U) | (hasColB ? 2U : 0U) |
                                                (hasFullA ? 4U : 0U) | (hasRowB ? 8U : 0U));

            for (uint32_t ti = 0U; ti < totalTiles; ++ti, ++gTi) {
                const uint32_t sIn  = ti & 1U;
                const uint32_t sOut = gTi & 1U;
                const uint32_t rOff = ti * batchR;
                const uint32_t cb = (chunkRows - rOff < batchR) ? (chunkRows - rOff) : batchR;

                if (needMat) wait_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                if (outPending[sOut]) {
                    wait_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                    outPending[sOut] = false;
                }

                if (hasFullB && (curC & 63U) != 0U) {
                    if (cb == 1U) {
                        PadC64TailTo64(inM[sIn], curC);
                    } else {
                        vector_dup(inM[sIn] + cb * 2U * pad4, 1.0f, 2, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                    }
                }

                if (fusedAny) {
                    const uint8_t totRep = static_cast<uint8_t>(cb * repC);
                    const uint16_t dS8  = (totRep == 1U) ? 0U : 8U;
                    const uint16_t dS16 = (totRep == 1U) ? 0U : 16U;
                    if (fusedColB) {
                        if (sIn == 0U) {
                            scatter_vnchwconv_b32(VA0, VA4, totRep, dS8, dS16);
                        } else {
                            uint64_t lS1[16]; BuildDeintSrcList(lS1, reinterpret_cast<__ubuf__ float *>(16384U));
                            set_va_reg_sb(VA6, lS1); set_va_reg_sb(VA7, lS1 + 8);
                            scatter_vnchwconv_b32(VA0, VA6, totRep, dS8, dS16);
                        }
                        pipe_barrier(PIPE_V);
                        if (ti + 2U < totalTiles) {
                            set_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                            wait_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                            const uint32_t nROff = (ti + 2U) * batchR;
                            const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                            LoadRowsC64(inM[sIn], matGm, static_cast<uint64_t>(baseRow + nROff) * data.cols + c0, nCb, curC, gmStride);
                            set_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                        }
                        if (curC <= 128U) {
                            const uint32_t rRem = BuildDualBrcbC64(fColRe, fColIm, rOff, cb);
                            ComputeC64MulBrcb_0C(rRem, cb, repC, false);
                        } else {
                            for (uint32_t r = 0U; r < cb; ++r) {
                                const uint32_t ro = r * curC;
                                float cr = fColRe[rOff + r];
                                vmuls(t0 + ro, ar + ro, cr, repC, 1, 1, 8, 8);
                                vmuls(t1 + ro, ai + ro, cr, repC, 1, 1, 8, 8);
                            }
                            pipe_barrier(PIPE_V);
                            for (uint32_t r = 0U; r < cb; ++r) {
                                const uint32_t ro = r * curC;
                                float cim = fColIm[rOff + r];
                                float ncim = -cim;
                                vaxpy(t0 + ro, ai + ro, ncim, repC, 1, 1, 8, 8);
                                vaxpy(t1 + ro, ar + ro, cim,  repC, 1, 1, 8, 8);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        {
                            uint64_t lO[16]; BuildIntDstList(lO, outS[sOut]);
                            set_va_reg_sb(VA6, lO); set_va_reg_sb(VA7, lO + 8);
                            scatter_vnchwconv_b32(VA6, VA2, totRep, dS16, dS8);
                        }
                    } else if (fusedInvCol) {
                        if (sIn == 0U) {
                            scatter_vnchwconv_b32(VA0, VA4, totRep, dS8, dS16);
                        } else {
                            uint64_t lS1[16]; BuildDeintSrcList(lS1, reinterpret_cast<__ubuf__ float *>(16384U));
                            set_va_reg_sb(VA6, lS1); set_va_reg_sb(VA7, lS1 + 8);
                            scatter_vnchwconv_b32(VA0, VA6, totRep, dS8, dS16);
                        }
                        pipe_barrier(PIPE_V);
                        if (ti + 2U < totalTiles) {
                            set_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                            wait_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                            const uint32_t nROff = (ti + 2U) * batchR;
                            const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                            LoadRowsC64(inM[sIn], matGm, static_cast<uint64_t>(baseRow + nROff) * data.cols + c0, nCb, curC, gmStride);
                            set_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                        }
                        if (curC <= 1024U) {
                            const uint32_t rRem = BuildDualBrcbC64(fColRe, fColIm, rOff, cb);
                            ComputeC64FastDivBrcb_0C(rRem, cb, repC);
                        } else {
                            // curC == 2048U (cb == 1U): direct 0%-conflict 4-vmuls inline division, ZERO unfused call!
                            float aR0 = colRaw[2U * rOff];
                            float aI0 = colRaw[2U * rOff + 1U];
                            ComputeC64FastScalarADiv_Lin0C(aR0, aI0, rowIm0, rowRe1, ai, ar, t0, t1, t2, t3, t5, oneVec, accMin, repC);
                            if (ti == 0U) { vmin(accMin, accMin, rowIm0, repC, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); }
                        }
                        {
                            uint64_t lO[16]; BuildIntDstList(lO, outS[sOut]);
                            set_va_reg_sb(VA6, lO); set_va_reg_sb(VA7, lO + 8);
                            scatter_vnchwconv_b32(VA6, VA2, totRep, dS16, dS8);
                        }
                    } else if (curC <= 128U) {
                        const uint32_t rRem = BuildDualBrcbC64(fColRe, fColIm, rOff, cb);
                        ComputeC64MulBrcb_0C(rRem, cb, repC, true);
                        if (sOut == 0U) scatter_vnchwconv_b32(VA0, VA4, totRep, dS16, dS8);
                        else            scatter_vnchwconv_b32(VA2, VA4, totRep, dS16, dS8);
                    } else {
                        // 16KB bank-conflict-free oRe [65536..81920) BG0 + oIm [131328..147712) BG1 -> ZERO set_va_reg_sb in loop!
                        __ubuf__ float *oRe = ar;
                        __ubuf__ float *oIm = t0 + 64U;
                        for (uint32_t r = 0U; r < cb; ++r) {
                            const uint32_t ro = r * curC;
                            float cr = hasColB ? fColRe[rOff + r] : colRaw[2U * (rOff + r)];
                            vmuls(oRe + ro, rowRe0, cr, repC, 1, 1, 8, 8);
                            vmuls(oIm + ro, rowIm1, cr, repC, 1, 1, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                        for (uint32_t r = 0U; r < cb; ++r) {
                            const uint32_t ro = r * curC;
                            float cim = hasColB ? fColIm[rOff + r] : colRaw[2U * (rOff + r) + 1U];
                            float ncim = -cim;
                            vaxpy(oRe + ro, rowIm1, ncim, repC, 1, 1, 8, 8);
                            vaxpy(oIm + ro, rowRe0, cim,  repC, 1, 1, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                        if (sOut == 0U) scatter_vnchwconv_b32(VA0, VA4, totRep, dS16, dS8);
                        else            scatter_vnchwconv_b32(VA2, VA4, totRep, dS16, dS8);
                    }
                } else {
                    RunGenC64ColUnfused(&unfCtx, inM[sIn], outS[sOut], rOff, cb, ti, inEv[sIn]);
                }

                set_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                wait_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                StoreRowsC64(oGm, static_cast<uint64_t>(baseRow + rOff) * data.cols + c0, outS[sOut], cb, curC, gmStride);
                if (ti + 2U < totalTiles || rChunk + chunkMax < myRows) {
                    set_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                    outPending[sOut] = true;
                }
            }
            if (rChunk + chunkMax < myRows) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                if (!useVecColExp && hasColB) {
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                } else if (!useLinCol) {
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                }
            }
        }

        const bool fbFullB = hasFullB && __builtin_expect(!CheckDenomVecSafe(accMin, tmpMM, maxAccRep), 0);
        const bool fbRowB  = hasRowB  && __builtin_expect(!FinishMinDenomVec(tmpMM, 1.0e-34f), 0);
        bool fbColB = false;
        if (hasColB) {
            if (!colBHoisted) {
                colBHoistSafe = CheckDenomVecSafe(accMin, tmpMM, maxColRep, 1.0e-34f);
                if (wantHoistColB && colBHoistSafe) colBHoisted = true;
            }
            fbColB = __builtin_expect(!colBHoistSafe, 0);
        }

        if (outPending[0]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[0]); outPending[0] = false; }
        if (outPending[1]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[1]); outPending[1] = false; }
        pipe_barrier(PIPE_MTE3);

        if (__builtin_expect(fbFullB || fbRowB || fbColB, 0)) {
            RunC64Fallback2D(aGm, bGm, oGm, inM[0], inM[1], outS[0], outS[1], ar, ai, rowRe0, rowIm1,
                             t0, t1, t2, t3, t4, t5, oneVec, accMin, firstRow, myRows, c0, curC, data.cols, repC,
                             fbFullB, fbRowB, hasFullA, hasColA);
        }
        if (c0 + stepC < cEnd) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
    }
}


template <typename T>
__aicore__ inline __attribute__((noinline)) void RunRealTailRows(__gm__ T *aGm, __gm__ T *bGm, __gm__ T *oGm,
                                       const CoreTiling &data, uint32_t startRow, uint32_t remRows) {
    constexpr uint32_t qElems = 32U / static_cast<uint32_t>(sizeof(T));
    constexpr uint32_t SLOT_B = 24576U; // 24 KB double-buffered!
    constexpr uint32_t TAIL_MAX_C = (sizeof(T) == 2U) ? 4096U : 2048U; // 8 KB max row!
    const uint32_t cols = data.cols;
    const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
    const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
    const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
    const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
    const bool hasColA  = (data.aRow == 1U && data.aCol == 0U);
    const bool hasColB  = (data.bRow == 1U && data.bCol == 0U);
    const bool needMat  = (hasFullA || hasFullB);

    // 2-buffer pipelined batchR-row tail processor (eliminates 13x single-row DataCopyPad serialization!)
    __ubuf__ T *inM[2]  = { reinterpret_cast<__ubuf__ T *>(0U),      reinterpret_cast<__ubuf__ T *>(24576U) };
    __ubuf__ T *outM[2] = { reinterpret_cast<__ubuf__ T *>(49152U),  reinterpret_cast<__ubuf__ T *>(73728U) };
    __ubuf__ T *rowUb   = reinterpret_cast<__ubuf__ T *>(98560U);    // 8 KB
    __ubuf__ T *dupUb   = reinterpret_cast<__ubuf__ T *>(106752U);   // 8 KB
    __ubuf__ T *colUb   = reinterpret_cast<__ubuf__ T *>(114944U);   // 2 KB (up to 512 rows/chunk)

    __gm__ T *matGm = hasFullA ? aGm : bGm;
    __gm__ T *colGm = hasColA ? aGm : bGm;
    const event_t ev[2] = {EVENT_ID0, EVENT_ID1};

    for (uint32_t c0 = 0U; c0 < cols; c0 += TAIL_MAX_C) {
        const uint32_t curC = (cols - c0 < TAIL_MAX_C) ? (cols - c0) : TAIL_MAX_C;
        const uint32_t padC = (curC + qElems - 1U) & ~(qElems - 1U);
        const uint32_t padRowB = padC * static_cast<uint32_t>(sizeof(T));
        uint32_t batchR = SLOT_B / padRowB;
        if (batchR == 0U) batchR = 1U;
        if (batchR > 255U) batchR = 255U;
        const uint32_t gmStride = cols - curC;

        if (hasRowA || hasRowB) {
            LoadRowsReal_NI<T>(rowUb, hasRowB ? bGm : aGm, c0, 1U, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        }
        for (uint32_t rChunk = 0U; rChunk < remRows; rChunk += 512U) {
            const uint32_t chunkRows = (remRows - rChunk < 512U) ? (remRows - rChunk) : 512U;
            const uint32_t baseRow = startRow + rChunk;
            const uint32_t totalTiles = (chunkRows + batchR - 1U) / batchR;
            if (hasColA || hasColB) {
                LoadRowsReal_NI<T>(colUb, colGm, baseRow, 1U, chunkRows);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
            }
            if (needMat) {
                const uint32_t r0Cnt = (chunkRows < batchR) ? chunkRows : batchR;
                LoadRowsReal_NI<T>(inM[0], matGm, static_cast<uint64_t>(baseRow) * cols + c0, r0Cnt, curC, gmStride);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (totalTiles > 1U) {
                    const uint32_t r1Cnt = (chunkRows - batchR < batchR) ? (chunkRows - batchR) : batchR;
                    LoadRowsReal_NI<T>(inM[1], matGm, static_cast<uint64_t>(baseRow + batchR) * cols + c0, r1Cnt, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                }
            }
            if (hasColA || hasColB) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);

            for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
                const uint32_t s = ti & 1U;
                const uint32_t rOff = ti * batchR;
                const uint32_t cb = (chunkRows - rOff < batchR) ? (chunkRows - rOff) : batchR;
                if (needMat) wait_flag(PIPE_MTE2, PIPE_V, ev[s]);
                if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, ev[s]);
                for (uint32_t r = 0U; r < cb; ++r) {
                    __ubuf__ T *outR = outM[s] + r * padC;
                    if (hasColA || hasColB) {
                        VecDupReal<T>(dupUb, colUb[rOff + r], padC);
                        pipe_barrier(PIPE_V);
                    }
                    __ubuf__ T *srcA = hasFullA ? (inM[s] + r * padC) : (hasRowA ? rowUb : dupUb);
                    __ubuf__ T *srcB = hasFullB ? (inM[s] + r * padC) : (hasRowB ? rowUb : dupUb);
                    VecDivReal<T>(outR, srcA, srcB, padC);
                    if ((hasColA || hasColB) && r + 1U < cb) pipe_barrier(PIPE_V);
                }
                if (needMat && ti + 2U < totalTiles) {
                    set_flag(PIPE_V, PIPE_MTE2, ev[s]); wait_flag(PIPE_V, PIPE_MTE2, ev[s]);
                    const uint32_t nROff = (ti + 2U) * batchR;
                    const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                    LoadRowsReal_NI<T>(inM[s], matGm, static_cast<uint64_t>(baseRow + nROff) * cols + c0, nCb, curC, gmStride);
                    set_flag(PIPE_MTE2, PIPE_V, ev[s]);
                }
                set_flag(PIPE_V, PIPE_MTE3, ev[s]); wait_flag(PIPE_V, PIPE_MTE3, ev[s]);
                StoreRowsReal_NI<T>(oGm, static_cast<uint64_t>(baseRow + rOff) * cols + c0, outM[s], cb, curC, gmStride);
                if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, ev[s]);
            }
            pipe_barrier(PIPE_MTE3);
            if (rChunk + 512U < remRows) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                if (hasColA || hasColB) { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5); }
            }
        }
        if (c0 + TAIL_MAX_C < cols) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
    }
}

template <typename T>
__aicore__ inline void BuildNarrowRealPrologue(
    __ubuf__ T *bcastRow, __ubuf__ T *rSrc, __ubuf__ uint32_t *gIdx,
    uint32_t cols, uint32_t rowUnit, uint32_t seedCnt, uint32_t padSeed, uint32_t totalCnt,
    bool hasRowA, bool hasRowB, bool hasColA, bool hasColB) {
    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    __ubuf__ int32_t *iK = reinterpret_cast<__ubuf__ int32_t *>(20480U);  // fIn[1]   (20KB)
    __ubuf__ float   *fK = reinterpret_cast<__ubuf__ float *>(41216U);    // fOut[0]  (20KB)
    __ubuf__ float   *fQ = reinterpret_cast<__ubuf__ float *>(61696U);    // fOut[1]  (20KB)
    __ubuf__ int32_t *iQ = reinterpret_cast<__ubuf__ int32_t *>(160768U); // fScr0..3 (16KB, free after recip!)
    float invCols = 1.0f / static_cast<float>(static_cast<int32_t>(cols));

    for (uint32_t kOff = 0U; kOff < padSeed; kOff += 4096U) {
        const uint32_t curCnt = (padSeed - kOff < 4096U) ? (padSeed - kOff) : 4096U;
        const uint8_t curRep = static_cast<uint8_t>(curCnt / 64U);
        if (kOff > 0U) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
        }
#pragma unroll
        for (uint32_t k = 0U; k < 8U; ++k) {
            iK[k] = static_cast<int32_t>(kOff + k);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        VecDoubleI32Add(iK, 8U, curCnt, 8);
        vconv_s322f32(fK, iK, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(fQ, fK, 0.25f, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(fQ, fQ, invCols, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32f(iQ, fQ, curRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        if (hasRowA || hasRowB) {
            vconv_s322f32(fQ, iQ, curRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(fQ, fQ, -static_cast<float>(static_cast<int32_t>(cols)), curRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fQ, fK, fQ, curRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(fQ, fQ, static_cast<float>(static_cast<int32_t>(sizeof(T))), curRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(gIdx + kOff), fQ, curRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            VecGatherReal<T>(bcastRow + kOff, rSrc, gIdx + kOff, curCnt);
            pipe_barrier(PIPE_V);
        }
        if (hasColA || hasColB) {
            vadd(reinterpret_cast<__ubuf__ int32_t *>(gIdx + kOff), iQ, iQ, curRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (sizeof(T) == 4U) {
                vadd(reinterpret_cast<__ubuf__ int32_t *>(gIdx + kOff),
                     reinterpret_cast<__ubuf__ int32_t *>(gIdx + kOff),
                     reinterpret_cast<__ubuf__ int32_t *>(gIdx + kOff), curRep, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
    }

    if (hasRowA || hasRowB) {
        VecDoubleCopyReal<T>(bcastRow, seedCnt, totalCnt);
    }
    if (hasColA || hasColB) {
        VecDoubleI32Add(reinterpret_cast<__ubuf__ int32_t *>(gIdx), seedCnt, totalCnt,
                        static_cast<int32_t>(rowUnit * static_cast<uint32_t>(sizeof(T))));
        const uint32_t padTot = ((totalCnt + lanes - 1U) / lanes) * lanes;
        if (padTot > totalCnt) {
            SetMaskCount();
            set_vector_mask(0ULL, static_cast<uint64_t>(padTot - totalCnt));
            vector_dup(gIdx + totalCnt, 0U, 1, 1, 1, 8, 0);
            SetMaskNorm();
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            pipe_barrier(PIPE_V);
        }
    }
}

template <typename T>
__aicore__ inline __attribute__((noinline)) void RunNarrowReal(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                     const CoreTiling &data) {
    ICachePreLoad(4);
    InitSocState();
    InitMovPadOne<T>();
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool bypassR = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);
    const bool aFull = (data.aRow == 1U && data.aCol == 1U);
    const bool bFull = (data.bRow == 1U && data.bCol == 1U);

    __gm__ T *aGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(dividend), bypassR && aFull);
    __gm__ T *bGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(divisor),  bypassR && bFull);
    __gm__ T *oGm = MaybeBypassL2<T>(reinterpret_cast<__gm__ T *>(out),      bypassW);

    constexpr uint32_t lanes = (sizeof(T) == 2U) ? 128U : 64U;
    constexpr uint32_t qElems = 32U / static_cast<uint32_t>(sizeof(T));

    const uint32_t gStart = core * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint32_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1U : 0U);
    uint32_t firstRow = gStart * data.wgUnit;
    uint32_t lastRow  = gEnd   * data.wgUnit;
    if (lastRow > data.rows) lastRow = data.rows;
    if (firstRow >= lastRow) return;
    uint32_t myRows = lastRow - firstRow;

        const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
        const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
        const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
        const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
        const bool hasColA  = (data.aRow == 1U && data.aCol == 0U);
        const bool hasColB  = (data.bRow == 1U && data.bCol == 0U);
        const bool needMat  = (hasFullA || hasFullB);

        const uint32_t rowUnit = qElems / GcdPow2K(data.cols, qElems);
        constexpr uint32_t FLAT_MAX_E = (sizeof(T) == 2U) ? 10240U : 5120U; // 20 KB slots (fits cols<=513 odd & cols<=1024 even!)
        constexpr uint32_t COL_CAP    = (sizeof(T) == 2U) ? 2048U  : 1024U; // full 4 KB fColVec!
        const uint32_t stepR = (hasColA || hasColB) ? qElems : rowUnit;
        uint32_t maxR = FLAT_MAX_E / data.cols;
        const uint32_t capR = (hasColA || hasColB) ? 512U : FLAT_MAX_E; // <= 512 guarantees >= 2..4 tiles/chunk double buffering!
        if (maxR > capR) maxR = capR;
        uint32_t batchR = (maxR / stepR) * stepR;
        if (batchR == 0U) batchR = rowUnit;
        const uint32_t alignedRows = (myRows / rowUnit) * rowUnit;

        if (alignedRows >= rowUnit && batchR >= rowUnit && batchR * data.cols <= FLAT_MAX_E) {
            // 20KB-slot UB floorplan (total 181,760 B << 196,608 B; bcastRow aliases unused bcastCol or fIn[0]!)
            __ubuf__ T *fIn[2]       = { reinterpret_cast<__ubuf__ T *>(0U), reinterpret_cast<__ubuf__ T *>(20480U) };
            __ubuf__ T *fOut[2]      = { reinterpret_cast<__ubuf__ T *>(41216U), reinterpret_cast<__ubuf__ T *>(61696U) };
            __ubuf__ T *bcastCol     = reinterpret_cast<__ubuf__ T *>(82432U);  // 20KB
            __ubuf__ T *bcastRow     = needMat ? bcastCol : fIn[0];             // 20KB (100% disjoint from active buffers!)
            __ubuf__ uint32_t *gIdx  = reinterpret_cast<__ubuf__ uint32_t *>(103168U); // 40KB (10240 u32)
            __ubuf__ T *fRowVec      = reinterpret_cast<__ubuf__ T *>(144384U); // 4KB (up to 2048 f16 / 1024 f32)
            __ubuf__ T *fInvRowVec   = reinterpret_cast<__ubuf__ T *>(148480U); // 4KB
            __ubuf__ T *fColVec      = reinterpret_cast<__ubuf__ T *>(152576U); // 4KB (up to 2048 f16 / 1024 f32)
            __ubuf__ T *fInvColVec   = reinterpret_cast<__ubuf__ T *>(156672U); // 4KB
            __ubuf__ float *fScr0    = reinterpret_cast<__ubuf__ float *>(160768U); // 4KB (1024 f32; fScr0..3 = 16KB!)
            __ubuf__ float *fScr1    = reinterpret_cast<__ubuf__ float *>(164864U); // 4KB
            __ubuf__ float *fScr2    = reinterpret_cast<__ubuf__ float *>(168960U); // 4KB
            __ubuf__ float *fScr3    = reinterpret_cast<__ubuf__ float *>(173056U); // 4KB
            __ubuf__ float *fMinTmp  = reinterpret_cast<__ubuf__ float *>(177152U); // 512B
            __ubuf__ float *fAccMin  = reinterpret_cast<__ubuf__ float *>(177664U); // 4KB (ends 181760 < 196608)

            const uint32_t totalCnt = batchR * data.cols;
            const uint32_t seedCnt  = rowUnit * data.cols;
            const uint32_t padSeed  = (seedCnt + lanes - 1U) & ~(lanes - 1U);

            bool fastRowB = false;
            if (hasRowA || hasRowB) {
                LoadRowsReal<T>(fRowVec, hasRowB ? bGm : aGm, 0ULL, 1U, data.cols);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                if (hasRowB) fastRowB = BuildSafeNarrowRecip<T>(fInvRowVec, fRowVec, fScr0, fScr1, fScr2, fScr3, fMinTmp, data.cols);
            }
            __ubuf__ T *rSrc = (hasRowB && fastRowB) ? fInvRowVec : fRowVec;

            BuildNarrowRealPrologue<T>(bcastRow, rSrc, gIdx, data.cols, rowUnit, seedCnt, padSeed, totalCnt,
                                       hasRowA, hasRowB, hasColA, hasColB);
            if (hasColB) vector_dup(fAccMin, 1.0f, 16, 1, 1, 8, 0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

            const uint32_t chunkStep = (hasColA || hasColB) ? ((COL_CAP / batchR) * batchR) : alignedRows;
            __gm__ T *matGm = hasFullA ? aGm : bGm;
            const event_t inEv[2] = {EVENT_ID0, EVENT_ID1};
            const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
            uint32_t gTi = 0U;
            bool outPending[2] = {false, false};

            for (uint32_t rChunk = 0U; rChunk < alignedRows; rChunk += chunkStep) {
                const uint32_t chunkRows = (alignedRows - rChunk < chunkStep) ? (alignedRows - rChunk) : chunkStep;
                const uint32_t baseRow = firstRow + rChunk;
                const uint32_t totalTiles = (chunkRows + batchR - 1U) / batchR;

                // Issue col load + first 2 matrix tiles BACK-TO-BACK (full HBM latency overlap!)
                if (hasColA) {
                    LoadRowsReal<T>(fColVec, aGm, baseRow, 1U, chunkRows);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                } else if (hasColB) {
                    LoadRowsReal<T>(fColVec, bGm, baseRow, 1U, chunkRows);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                }
                if (needMat) {
                    const uint32_t r0Cnt = (chunkRows < batchR) ? chunkRows : batchR;
                    LoadRowsReal<T>(fIn[0], matGm, static_cast<uint64_t>(baseRow) * data.cols, 1U, r0Cnt * data.cols);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    if (totalTiles > 1U) {
                        const uint32_t r1Cnt = (chunkRows - batchR < batchR) ? (chunkRows - batchR) : batchR;
                        LoadRowsReal<T>(fIn[1], matGm, static_cast<uint64_t>(baseRow + batchR) * data.cols, 1U, r1Cnt * data.cols);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                    }
                }

                if (hasColA || hasColB) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                    // ZERO per-chunk PIPE_V->PIPE_S stall: accumulate min(|b|,|1/b|) into fAccMin!
                    if (hasColB) BuildNarrowRecipAccum<T>(fInvColVec, fColVec, fScr0, fScr1, fScr2, fScr3, fAccMin, chunkRows);
                }

                for (uint32_t ti = 0U; ti < totalTiles; ++ti, ++gTi) {
                    const uint32_t sIn  = ti & 1U;
                    const uint32_t sOut = gTi & 1U;
                    const uint32_t rOff = ti * batchR;
                    const uint32_t cb = (chunkRows - rOff < batchR) ? (chunkRows - rOff) : batchR;
                    const uint32_t cnt = cb * data.cols;

                    if (needMat) wait_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                    if (outPending[sOut]) {
                        wait_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                        outPending[sOut] = false;
                    }

                    if (hasColA || hasColB) {
                        __ubuf__ T *cSrc = hasColB ? (fInvColVec + rOff) : (fColVec + rOff);
                        VecGatherReal<T>(bcastCol, cSrc, gIdx, cnt);
                        pipe_barrier(PIPE_V);
                    }

                    if (hasFullA && hasRowB) {
                        if (fastRowB) VecMulReal<T>(fOut[sOut], fIn[sIn], bcastRow, cnt);
                        else          VecDivReal<T>(fOut[sOut], fIn[sIn], bcastRow, cnt);
                    } else if (hasRowA && hasFullB) {
                        VecDivReal<T>(fOut[sOut], bcastRow, fIn[sIn], cnt);
                    } else if (hasFullA && hasColB) {
                        VecMulReal<T>(fOut[sOut], fIn[sIn], bcastCol, cnt);
                    } else if (hasColA && hasFullB) {
                        VecDivReal<T>(fOut[sOut], bcastCol, fIn[sIn], cnt);
                    } else if (hasRowA && hasColB) {
                        VecMulReal<T>(fOut[sOut], bcastRow, bcastCol, cnt);
                    } else {
                        if (fastRowB) VecMulReal<T>(fOut[sOut], bcastCol, bcastRow, cnt);
                        else          VecDivReal<T>(fOut[sOut], bcastCol, bcastRow, cnt);
                    }

                    if (needMat && ti + 2U < totalTiles) {
                        set_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                        wait_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                        const uint32_t nROff = (ti + 2U) * batchR;
                        const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                        LoadRowsReal<T>(fIn[sIn], matGm, static_cast<uint64_t>(baseRow + nROff) * data.cols, 1U, nCb * data.cols);
                        set_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                    }

                    set_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                    wait_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                    StoreRowsReal<T>(oGm, static_cast<uint64_t>(baseRow + rOff) * data.cols, fOut[sOut], 1U, cnt);
                    if (ti + 2U < totalTiles || rChunk + chunkStep < alignedRows) {
                        set_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                        outPending[sOut] = true;
                    }
                }
                if (rChunk + chunkStep < alignedRows) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                }
            }
            const bool colSafe = (!hasColB) || CheckAccumMinSafe<T>(fAccMin, fMinTmp);
            if (outPending[0]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[0]); outPending[0] = false; }
            if (outPending[1]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[1]); outPending[1] = false; }
            pipe_barrier(PIPE_MTE3);

            if (__builtin_expect(!colSafe, 0)) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                RunRealTailRows<T>(aGm, bGm, oGm, data, firstRow, myRows);
                return;
            }
            if (alignedRows == myRows) return;
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            firstRow += alignedRows;
            myRows -= alignedRows;
        }

    RunRealTailRows<T>(aGm, bGm, oGm, data, firstRow, myRows);
}

__aicore__ inline __attribute__((noinline)) void RunC64TailRows(__gm__ float *aGm, __gm__ float *bGm, __gm__ float *oGm,
                                      const CoreTiling &data, uint32_t startRow, uint32_t remRows) {
    constexpr uint32_t TAIL_MAX_C = 2048U;
    const uint32_t cols = data.cols;
    const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
    const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
    const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
    const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
    const bool hasColA  = (data.aCol == 0U);

    __ubuf__ float *inA   = reinterpret_cast<__ubuf__ float *>(0U);
    __ubuf__ float *outUb = reinterpret_cast<__ubuf__ float *>(16384U);
    __ubuf__ float *ar    = reinterpret_cast<__ubuf__ float *>(33024U);
    __ubuf__ float *ai    = reinterpret_cast<__ubuf__ float *>(41472U);
    __ubuf__ float *t0    = reinterpret_cast<__ubuf__ float *>(49920U);
    __ubuf__ float *t1    = reinterpret_cast<__ubuf__ float *>(58368U);
    __ubuf__ float *t2    = reinterpret_cast<__ubuf__ float *>(66816U);
    __ubuf__ float *t3    = reinterpret_cast<__ubuf__ float *>(75264U);
    __ubuf__ float *s0    = reinterpret_cast<__ubuf__ float *>(83712U);
    __ubuf__ float *s1    = reinterpret_cast<__ubuf__ float *>(92160U);
    __ubuf__ float *s2    = reinterpret_cast<__ubuf__ float *>(100608U);
    __ubuf__ float *s3    = reinterpret_cast<__ubuf__ float *>(109056U);
    __ubuf__ float *rowRe = reinterpret_cast<__ubuf__ float *>(117504U);
    __ubuf__ float *rowIm = reinterpret_cast<__ubuf__ float *>(125952U);

    for (uint32_t c0 = 0U; c0 < cols; c0 += TAIL_MAX_C) {
        const uint32_t curC = (cols - c0 < TAIL_MAX_C) ? (cols - c0) : TAIL_MAX_C;
        const uint8_t repR = static_cast<uint8_t>((curC + 63U) / 64U);
        if (hasRowA || hasRowB) {
            LoadRowsC64_NI(inA, hasRowB ? bGm : aGm, c0, 1U, curC);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            PadC64TailTo64(inA, curC);
            DeinterleaveC64_NI(rowRe, rowIm, inA, repR);
            pipe_barrier(PIPE_V);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        }
        for (uint32_t r = 0U; r < remRows; ++r) {
            const uint32_t gr = startRow + r;
            if (hasFullA || hasFullB) {
                LoadRowsC64_NI(inA, hasFullA ? aGm : bGm, static_cast<uint64_t>(gr) * cols + c0, 1U, curC);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                PadC64TailTo64(inA, curC);
                DeinterleaveC64_NI(ar, ai, inA, repR);
                pipe_barrier(PIPE_V);
            }
            if (hasFullA) {
                vadds(t0, ar, 0.0f, repR, 1, 1, 8, 8);
                vadds(t1, ai, 0.0f, repR, 1, 1, 8, 8);
            } else if (hasRowA) {
                vadds(t0, rowRe, 0.0f, repR, 1, 1, 8, 8);
                vadds(t1, rowIm, 0.0f, repR, 1, 1, 8, 8);
            } else {
                float vr = aGm[2U * gr];
                float vi = aGm[2U * gr + 1U];
                vector_dup(t0, vr, repR, 1, 1, 8, 0);
                vector_dup(t1, vi, repR, 1, 1, 8, 0);
            }
            if (hasFullB) {
                vadds(t2, ar, 0.0f, repR, 1, 1, 8, 8);
                vadds(t3, ai, 0.0f, repR, 1, 1, 8, 8);
            } else if (hasRowB) {
                vadds(t2, rowRe, 0.0f, repR, 1, 1, 8, 8);
                vadds(t3, rowIm, 0.0f, repR, 1, 1, 8, 8);
            } else {
                float vr = bGm[2U * gr];
                float vi = bGm[2U * gr + 1U];
                vector_dup(t2, vr, repR, 1, 1, 8, 0);
                vector_dup(t3, vi, repR, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);
            ComputeC64SmithDiv(s0, s1, t0, t1, t2, t3, ar, ai, s2, s3, repR);
            InterleaveC64_NI(outUb, s0, s1, repR);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            StoreRowsC64_NI(oGm, static_cast<uint64_t>(gr) * cols + c0, outUb, 1U, curC);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
        pipe_barrier(PIPE_MTE3);
    }
}

__aicore__ inline __attribute__((noinline)) void BuildC64NarrowMaps(
    __ubuf__ float *fAr, __ubuf__ float *fAi, __ubuf__ float *fT0, __ubuf__ float *fT1, __ubuf__ float *fT3,
    __ubuf__ uint32_t *gIdx, __ubuf__ float *rowCRe, __ubuf__ float *rowCIm,
    __ubuf__ float *expRe, __ubuf__ float *expIm, __ubuf__ float *expRowRe, __ubuf__ float *expRowIm,
    uint32_t cols, uint32_t totalCnt, uint32_t padTot, uint8_t fullTotRep,
    bool needMat, bool hasRowA, bool hasRowB, bool hasColA, bool hasColB,
    bool fastCol4, bool fastCol16, bool fastCol32, bool fastColMul4) {
    const bool needFullMap = (hasRowA || hasRowB) || ((hasColA || hasColB) && !fastCol4 && !fastCol16 && !fastCol32 && !fastColMul4);
    if (needFullMap) {
        __ubuf__ int32_t *iLin = reinterpret_cast<__ubuf__ int32_t *>(fAr);
        __ubuf__ float   *fLin = fAi;
        __ubuf__ int32_t *iQ   = reinterpret_cast<__ubuf__ int32_t *>(fT1);
#pragma unroll
        for (uint32_t j = 0U; j < 16U; ++j) {
            iLin[0U  + j] = static_cast<int32_t>(4U * j + 0U);
            iLin[16U + j] = static_cast<int32_t>(4U * j + 1U);
            iLin[32U + j] = static_cast<int32_t>(4U * j + 2U);
            iLin[48U + j] = static_cast<int32_t>(4U * j + 3U);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        VecDoubleI32Add(iLin, 64U, padTot, 64);
        vconv_s322f32(fLin, iLin, fullTotRep, 1, 1, 8, 8);
        vector_dup(fT3, static_cast<float>(static_cast<int32_t>(totalCnt - 1U)), fullTotRep, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vmin(fLin, fLin, fT3, fullTotRep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(fT0, fLin, 0.25f, fullTotRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(fT0, fT0, 1.0f / static_cast<float>(static_cast<int32_t>(cols)), fullTotRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32f(iQ, fT0, fullTotRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        if (hasRowA || hasRowB) {
            vconv_s322f32(fT0, iQ, fullTotRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(fT0, fT0, -static_cast<float>(static_cast<int32_t>(cols)), fullTotRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(fT0, fLin, fT0, fullTotRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(fT0, fT0, 4.0f, fullTotRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322s32r(reinterpret_cast<__ubuf__ int32_t *>(gIdx), fT0, fullTotRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            __ubuf__ float *dstRRe = needMat ? expRe : expRowRe;
            __ubuf__ float *dstRIm = needMat ? expIm : expRowIm;
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(dstRRe), gIdx,
                    static_cast<uint32_t>(reinterpret_cast<uint64_t>(rowCRe)), 8, fullTotRep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(dstRIm), gIdx,
                    static_cast<uint32_t>(reinterpret_cast<uint64_t>(rowCIm)), 8, fullTotRep);
            pipe_barrier(PIPE_V);
        }

        if ((hasColA || hasColB) && !fastCol4 && !fastCol16 && !fastCol32 && !fastColMul4) {
            vadd(reinterpret_cast<__ubuf__ int32_t *>(gIdx), iQ, iQ, fullTotRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(reinterpret_cast<__ubuf__ int32_t *>(gIdx),
                 reinterpret_cast<__ubuf__ int32_t *>(gIdx),
                 reinterpret_cast<__ubuf__ int32_t *>(gIdx), fullTotRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    if (fastColMul4) {
        const uint8_t fullGRep4 = static_cast<uint8_t>((fullTotRep + 3U) / 4U);
        const uint32_t pad4Cnt  = static_cast<uint32_t>(fullGRep4) * 64U;
        __ubuf__ int32_t *iLin4 = reinterpret_cast<__ubuf__ int32_t *>(fAr);
        __ubuf__ float   *fLin4 = fAi;
        __ubuf__ int32_t *iQ4   = reinterpret_cast<__ubuf__ int32_t *>(fT1);
#pragma unroll
        for (uint32_t j = 0U; j < 8U; ++j) iLin4[j] = static_cast<int32_t>(4U * j);
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        VecDoubleI32Add(iLin4, 8U, pad4Cnt, 32);
        vconv_s322f32(fLin4, iLin4, fullGRep4, 1, 1, 8, 8);
        vector_dup(fT3, static_cast<float>(static_cast<int32_t>(totalCnt - 1U)), fullGRep4, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vmin(fLin4, fLin4, fT3, fullGRep4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(fT0, fLin4, 0.25f, fullGRep4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(fT0, fT0, 1.0f / static_cast<float>(static_cast<int32_t>(cols)), fullGRep4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32f(iQ4, fT0, fullGRep4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(reinterpret_cast<__ubuf__ int32_t *>(gIdx), iQ4, iQ4, fullGRep4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(reinterpret_cast<__ubuf__ int32_t *>(gIdx),
             reinterpret_cast<__ubuf__ int32_t *>(gIdx),
             reinterpret_cast<__ubuf__ int32_t *>(gIdx), fullGRep4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline __attribute__((noinline)) void RunNarrowC64Sub1(
    __gm__ float *aGm, __gm__ float *bGm, __gm__ float *oGm, __gm__ float *matGm,
    const CoreTiling &data, uint32_t firstRow, uint32_t alignedRows, uint32_t cols,
    bool hasRowB, bool hasFullB) {
    __ubuf__ float *fIn[2]  = { reinterpret_cast<__ubuf__ float *>(0U),      reinterpret_cast<__ubuf__ float *>(16384U) };
    __ubuf__ float *fOut[2] = { reinterpret_cast<__ubuf__ float *>(32768U),  reinterpret_cast<__ubuf__ float *>(49152U) };
    __ubuf__ float *fAr     = reinterpret_cast<__ubuf__ float *>(65536U);
    __ubuf__ float *fAi     = reinterpret_cast<__ubuf__ float *>(73984U);
    __ubuf__ float *expIm   = reinterpret_cast<__ubuf__ float *>(82432U);
    __ubuf__ float *expRe   = reinterpret_cast<__ubuf__ float *>(90880U);
    __ubuf__ float *expNIm  = reinterpret_cast<__ubuf__ float *>(99584U);
    __ubuf__ float *fOneVec = reinterpret_cast<__ubuf__ float *>(107776U);
    __ubuf__ float *fT0     = reinterpret_cast<__ubuf__ float *>(131072U);
    __ubuf__ float *fT1     = reinterpret_cast<__ubuf__ float *>(139520U);
    __ubuf__ float *fT2     = reinterpret_cast<__ubuf__ float *>(147968U);
    __ubuf__ float *fT3     = reinterpret_cast<__ubuf__ float *>(156416U);
    __ubuf__ float *rowCRe  = reinterpret_cast<__ubuf__ float *>(177664U);
    __ubuf__ float *rowCIm  = reinterpret_cast<__ubuf__ float *>(179968U);
    __ubuf__ float *fTmpMM  = reinterpret_cast<__ubuf__ float *>(182272U);
    const event_t inEv[2]   = {EVENT_ID0, EVENT_ID1};
    const event_t outEv[2]  = {EVENT_ID0, EVENT_ID1};

    LoadRowsC64_NI(fOut[0], hasRowB ? bGm : aGm, 0ULL, 1U, cols);
    if (cols < 64U) {
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        const uint32_t f2c = 2U * cols;
        for (uint32_t off = f2c; off < 128U; off += f2c) {
            for (uint32_t k = 0U; k < f2c; ++k) fOut[0][off + k] = fOut[0][k];
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    } else {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    }
    DeinterleaveC64_NI(fAr, fAi, fOut[0], 1U);
    pipe_barrier(PIPE_V);
    if (hasRowB) {
        ComputeC64SafeRecip1D(rowCRe, rowCIm, fOneVec, fAr, fAi, fT0, fT1, fT2, fT3, 1U);
        StartMinDenomVec(fOneVec, fTmpMM, 1U);
        vcopy(reinterpret_cast<__ubuf__ uint32_t *>(expRe), reinterpret_cast<__ubuf__ uint32_t *>(rowCRe), 32, 1, 1, 8, 0);
        vcopy(reinterpret_cast<__ubuf__ uint32_t *>(expIm), reinterpret_cast<__ubuf__ uint32_t *>(rowCIm), 32, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    } else {
        vcopy(reinterpret_cast<__ubuf__ uint32_t *>(expRe), reinterpret_cast<__ubuf__ uint32_t *>(fAr), 32, 1, 1, 8, 0);
        vcopy(reinterpret_cast<__ubuf__ uint32_t *>(expIm), reinterpret_cast<__ubuf__ uint32_t *>(fAi), 32, 1, 1, 8, 0);
        vector_dup(fOneVec, 1.0f, 32, 1, 1, 8, 0);
        vector_dup(expNIm,  1.0f, 32, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }

    const uint32_t batchR = 2048U / cols;
    const uint32_t totalTiles = (alignedRows + batchR - 1U) / batchR;
    const uint32_t r0Cnt = (alignedRows < batchR) ? alignedRows : batchR;
    LoadRowsC64_NI(fIn[0], matGm, static_cast<uint64_t>(firstRow) * cols, 1U, r0Cnt * cols);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (totalTiles > 1U) {
        const uint32_t r1Cnt = (alignedRows - batchR < batchR) ? (alignedRows - batchR) : batchR;
        LoadRowsC64_NI(fIn[1], matGm, static_cast<uint64_t>(firstRow + batchR) * cols, 1U, r1Cnt * cols);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    const uint8_t maxRep = static_cast<uint8_t>((totalTiles > 1U) ? 32U : ((alignedRows * cols + 63U) / 64U));

    for (uint32_t ti = 0U; ti < totalTiles; ++ti) {
        const uint32_t s = ti & 1U;
        const uint32_t rOff = ti * batchR;
        const uint32_t cb = (alignedRows - rOff < batchR) ? (alignedRows - rOff) : batchR;
        const uint32_t cnt = cb * cols;
        const uint8_t totRep = static_cast<uint8_t>((cnt + 63U) / 64U);

        wait_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        if (ti >= 2U) wait_flag(PIPE_MTE3, PIPE_V, outEv[s]);

        if (hasFullB && (cnt & 63U) != 0U) PadC64TailTo64(fIn[s], cnt);
        DeinterleaveC64_Vnchw(fAr, fAi, fIn[s], totRep);
        pipe_barrier(PIPE_V);

        if (ti + 2U < totalTiles) {
            set_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            wait_flag(PIPE_V, PIPE_MTE2, inEv[s]);
            const uint32_t nROff = (ti + 2U) * batchR;
            const uint32_t nCb = (alignedRows - nROff < batchR) ? (alignedRows - nROff) : batchR;
            LoadRowsC64_NI(fIn[s], matGm, static_cast<uint64_t>(firstRow + nROff) * cols, 1U, nCb * cols);
            set_flag(PIPE_MTE2, PIPE_V, inEv[s]);
        }

        if (hasRowB) {
            ComputeC64MulVec_NoVmla(fAr, fAi, fAr, fAi, expRe, expIm, fT0, fT1, fT2, fT3, totRep);
            InterleaveC64_Vnchw(fOut[s], fAr, fAi, totRep);
        } else {
            ComputeC64FastDiv_PreserveA_0C(expRe, expIm, fAr, fAi, fT0, fT1, fT2, fT3, fOut[s], fOneVec, expNIm, totRep);
            InterleaveC64_Vnchw(fOut[s], fT2, fT3, totRep);
        }

        set_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        wait_flag(PIPE_V, PIPE_MTE3, outEv[s]);
        StoreRowsC64_NI(oGm, static_cast<uint64_t>(firstRow + rOff) * cols, fOut[s], 1U, cnt);
        if (ti + 2U < totalTiles) set_flag(PIPE_MTE3, PIPE_V, outEv[s]);
    }
    const bool sub1Safe = hasFullB ? CheckDenomVecSafe(expNIm, fTmpMM, maxRep)
                                   : FinishMinDenomVec(fTmpMM, 1.0e-34f);
    pipe_barrier(PIPE_MTE3);

    if (__builtin_expect(!sub1Safe, 0)) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        RunC64TailRows(aGm, bGm, oGm, data, firstRow, alignedRows);
    }
}

__aicore__ inline __attribute__((noinline)) void RunNarrowComplex64(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                          const CoreTiling &data) {
    ICachePreLoad(4);
    InitSocState();
    InitMovPadOne<float>();
    const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
    const bool hasFullA = (data.aRow == 1U && data.aCol == 1U);
    const bool hasFullB = (data.bRow == 1U && data.bCol == 1U);
    const bool bypassR  = ((data.flags & CD_FLAG_L2_BYPASS_R) != 0U);
    const bool bypassW  = ((data.flags & CD_FLAG_L2_BYPASS_W) != 0U);

    __gm__ float *aGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(dividend), bypassR && hasFullA);
    __gm__ float *bGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(divisor),  bypassR && hasFullB);
    __gm__ float *oGm = MaybeBypassL2<float>(reinterpret_cast<__gm__ float *>(out),      bypassW);

    const uint32_t gStart = core * data.baseG + ((core < data.remG) ? core : data.remG);
    const uint32_t gEnd   = gStart + data.baseG + ((core < data.remG) ? 1U : 0U);
    uint32_t firstRow = gStart * data.wgUnit;
    uint32_t lastRow  = gEnd   * data.wgUnit;
    if (lastRow > data.rows) lastRow = data.rows;
    if (firstRow >= lastRow) return;
    uint32_t myRows = lastRow - firstRow;

    const bool hasRowA  = (data.aRow == 0U && data.aCol == 1U);
    const bool hasRowB  = (data.bRow == 0U && data.bCol == 1U);
    const bool hasColA  = (data.aCol == 0U);
    const bool hasColB  = (data.bCol == 0U);
    const bool needMat  = (hasFullA || hasFullB);

        const uint32_t cols = data.cols;
        const uint32_t rowUnit4  = 4U / GcdPow2K(cols, 4U);
        const uint32_t alignedRows = (myRows / rowUnit4) * rowUnit4;

        // Pure 3-layer 0-RW-conflict UB floorplan (total 182,784 B << 196,608 B!):
        //   L0 [0..65536):       fIn[0..1] (32KB) + fOut[0..1] (32KB)  (expRowRe/Im alias fIn[0..1] when !needMat)
        //   L1 [65536..131072):  fAr(G0), fAi(G1), expIm(G0), expRe(G1), expNIm/accMin(G0), fOneVec(G1), gIdx(G0)
        //   L2 [131072..196608): fT0(G0), fT1(G1), fT2(G0), fT3(G1) + small prologue/col buffers
        __ubuf__ float *fIn[2]      = { reinterpret_cast<__ubuf__ float *>(0U),      reinterpret_cast<__ubuf__ float *>(16384U) };
        __ubuf__ float *fOut[2]     = { reinterpret_cast<__ubuf__ float *>(32768U),  reinterpret_cast<__ubuf__ float *>(49152U) };
        __ubuf__ float *fAr         = reinterpret_cast<__ubuf__ float *>(65536U);    // 8KB L1 G0
        __ubuf__ float *fAi         = reinterpret_cast<__ubuf__ float *>(73984U);    // 8KB L1 G1
        __ubuf__ float *expIm       = reinterpret_cast<__ubuf__ float *>(82432U);    // 8KB L1 G0 (complements fAi!)
        __ubuf__ float *expRe       = reinterpret_cast<__ubuf__ float *>(90880U);    // 8KB L1 G1 (complements fAr!)
        __ubuf__ float *expNIm      = reinterpret_cast<__ubuf__ float *>(99584U);    // 8KB L1 G1 (accMin when hasFullB; ends 107776!)
        __ubuf__ float *fOneVec     = reinterpret_cast<__ubuf__ float *>(107776U);   // 8KB L1 G1
        __ubuf__ uint32_t *gIdx     = reinterpret_cast<__ubuf__ uint32_t *>(116224U);// 8KB L1 G0 (ends 124416 < 131072)
        __ubuf__ float *fT0         = reinterpret_cast<__ubuf__ float *>(131072U);   // 8KB L2 G0
        __ubuf__ float *fT1         = reinterpret_cast<__ubuf__ float *>(139520U);   // 8KB L2 G1
        __ubuf__ float *fT2         = reinterpret_cast<__ubuf__ float *>(147968U);   // 8KB L2 G0
        __ubuf__ float *fT3         = reinterpret_cast<__ubuf__ float *>(156416U);   // 8KB L2 G1
        __ubuf__ uint32_t *linReIdx = reinterpret_cast<__ubuf__ uint32_t *>(164864U);// 2KB (512 u32)
        __ubuf__ uint32_t *linImIdx = reinterpret_cast<__ubuf__ uint32_t *>(166912U);// 2KB (512 u32)
        __ubuf__ float *fColRaw     = reinterpret_cast<__ubuf__ float *>(168960U);   // 4KB (512 c64)
        __ubuf__ float *colCRe      = reinterpret_cast<__ubuf__ float *>(173056U);   // 2KB (512 f32)
        __ubuf__ float *colCIm      = reinterpret_cast<__ubuf__ float *>(175360U);   // 2KB
        __ubuf__ float *rowCRe      = reinterpret_cast<__ubuf__ float *>(177664U);   // 2KB
        __ubuf__ float *rowCIm      = reinterpret_cast<__ubuf__ float *>(179968U);   // 2KB
        __ubuf__ float *fTmpMM      = reinterpret_cast<__ubuf__ float *>(182272U);   // 512B (ends 182784 < 196608)
        // For outer product (!needMat), fIn[0..1] (0..32KB) are free for pre-expanded row!
        __ubuf__ float *expRowRe    = reinterpret_cast<__ubuf__ float *>(0U);        // 8KB L0 G0
        __ubuf__ float *expRowIm    = reinterpret_cast<__ubuf__ float *>(8448U);     // 8KB L0 G1

        const event_t inEv[2]  = {EVENT_ID0, EVENT_ID1};
        const event_t outEv[2] = {EVENT_ID0, EVENT_ID1};
        __gm__ float *matGm = hasFullA ? aGm : bGm;

        // FAST SUBCASE 1: ROW_BCAST where cols divides 64 (cols in {2, 4, 8, 16, 32, 64} -> ZERO gather, ZERO scalar loop!)
        if (needMat && (hasRowA || hasRowB) && (64U % cols) == 0U && alignedRows >= rowUnit4) {
            RunNarrowC64Sub1(aGm, bGm, oGm, matGm, data, firstRow, alignedRows, cols, hasRowB, hasFullB);
            if (alignedRows == myRows) return;
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            firstRow += alignedRows;
            myRows -= alignedRows;
        } else if (alignedRows >= rowUnit4) {
            // GENERAL NARROW-COLS FLAT ENGINE (COL_BCAST, OUTER, and non-pow2 ROW_BCAST for ANY cols <= 255!)
            const uint32_t stepR = (hasColA || hasColB) ? 8U : rowUnit4;
            uint32_t maxR = 2048U / cols;
            if (maxR > 512U) maxR = 512U;
            const uint32_t batchR = (maxR / stepR) * stepR;

            if (batchR >= rowUnit4) {
                BuildLinC64Idx(linReIdx, linImIdx, 512U);
                const uint32_t totalCnt = batchR * cols;
                const uint8_t fullTotRep = static_cast<uint8_t>((totalCnt + 63U) / 64U);
                const uint32_t padTot = static_cast<uint32_t>(fullTotRep) * 64U;

                if (hasRowA || hasRowB) {
                    const uint8_t repR = static_cast<uint8_t>((cols + 63U) / 64U);
                    vector_dup(fColRaw, 1.0f, static_cast<uint8_t>(repR * 2U), 1, 1, 8, 0);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                    LoadRowsC64(fColRaw, hasRowB ? bGm : aGm, 0ULL, 1U, cols);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                    const uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fColRaw));
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(rowCRe), linReIdx, rawBase, 8, repR);
                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(rowCIm), linImIdx, rawBase, 8, repR);
                    pipe_barrier(PIPE_V);
                    if (hasRowB) {
                        ComputeC64SafeRecip1D(rowCRe, rowCIm, fOneVec, rowCRe, rowCIm, fT0, fT1, fT2, fT3, repR);
                        StartMinDenomVec(fOneVec, fTmpMM, repR);
                    }
                }

                {
                    const bool fastCol4    = ((hasColA || hasColB) && cols == 4U);
                    const bool fastCol16   = ((hasColA || hasColB) && cols == 16U);
                    const bool fastCol32   = ((hasColA || hasColB) && cols == 32U);
                    const bool fastColMul4 = ((hasColA || hasColB) && (cols & 3U) == 0U && cols > 4U && cols != 16U && cols != 32U);
                    BuildC64NarrowMaps(fAr, fAi, fT0, fT1, fT3, gIdx, rowCRe, rowCIm,
                                       expRe, expIm, expRowRe, expRowIm, cols, totalCnt, padTot, fullTotRep,
                                       needMat, hasRowA, hasRowB, hasColA, hasColB,
                                       fastCol4, fastCol16, fastCol32, fastColMul4);

                    if (hasFullB) {
                        vector_dup(fOneVec, 1.0f, fullTotRep, 1, 1, 8, 0);
                        vector_dup(expNIm,  1.0f, fullTotRep, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                    } else if (hasColB) {
                        vector_dup(fOneVec, 1.0f, 8, 1, 1, 8, 0);
                        vector_dup(expNIm,  1.0f, 8, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                    }

                    const uint32_t chunkStep = (hasColA || hasColB) ? ((512U / batchR) * batchR) : alignedRows;
                    if (hasRowA || hasRowB) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                    }
                    uint32_t gTi = 0U;
                    bool outPending[2] = {false, false};
                    for (uint32_t rChunk = 0U; rChunk < alignedRows; rChunk += chunkStep) {
                        const uint32_t chunkRows = (alignedRows - rChunk < chunkStep) ? (alignedRows - rChunk) : chunkStep;
                        const uint32_t baseRow = firstRow + rChunk;
                        const uint32_t totalTiles = (chunkRows + batchR - 1U) / batchR;
                        bool chunkColFast = true;

                        // Issue fColRaw and fIn[0..1] BACK-TO-BACK (full HBM latency overlap!)
                        if (hasColA || hasColB) {
                            LoadRowsC64(fColRaw, hasColB ? bGm : aGm, baseRow, 1U, chunkRows);
                            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                        }
                        if (needMat) {
                            const uint32_t r0Cnt = (chunkRows < batchR) ? chunkRows : batchR;
                            LoadRowsC64(fIn[0], matGm, static_cast<uint64_t>(baseRow) * cols, 1U, r0Cnt * cols);
                            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                            if (totalTiles > 1U) {
                                const uint32_t r1Cnt = (chunkRows - batchR < batchR) ? (chunkRows - batchR) : batchR;
                                LoadRowsC64(fIn[1], matGm, static_cast<uint64_t>(baseRow + batchR) * cols, 1U, r1Cnt * cols);
                                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
                            }
                        }

                        if (hasColA || hasColB) {
                            const uint8_t repCol = static_cast<uint8_t>((chunkRows + 63U) / 64U);
                            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                            if (hasColB) PadC64TailTo64(fColRaw, chunkRows);
                            const uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(fColRaw));
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(colCRe), linReIdx, rawBase, 8, repCol);
                            vgather(reinterpret_cast<__ubuf__ uint32_t *>(colCIm), linImIdx, rawBase, 8, repCol);
                            pipe_barrier(PIPE_V);
                            if (hasColB) {
                                ComputeC64SafeRecip1D(colCRe, colCIm, fOneVec, colCRe, colCIm, fT0, fT1, fT2, fT3, repCol);
                                vmin(expNIm, expNIm, fOneVec, repCol, 1, 1, 1, 8, 8, 8);
                                pipe_barrier(PIPE_V);
                            }
                        }

                        for (uint32_t ti = 0U; ti < totalTiles; ++ti, ++gTi) {
                            const uint32_t sIn  = ti & 1U;
                            const uint32_t sOut = gTi & 1U;
                            const uint32_t rOff = ti * batchR;
                            const uint32_t cb = (chunkRows - rOff < batchR) ? (chunkRows - rOff) : batchR;
                            const uint32_t cnt = cb * cols;
                            const uint8_t totRep = static_cast<uint8_t>((cnt + 63U) / 64U);

                            if (needMat) wait_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                            if (outPending[sOut]) {
                                wait_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                                outPending[sOut] = false;
                            }

                            if (needMat) {
                                if (hasFullB && (cnt & 63U) != 0U) PadC64TailTo64(fIn[sIn], cnt);
                                DeinterleaveC64_Vnchw(fAr, fAi, fIn[sIn], totRep);
                                pipe_barrier(PIPE_V);
                                if (ti + 2U < totalTiles) {
                                    set_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                                    wait_flag(PIPE_V, PIPE_MTE2, inEv[sIn]);
                                    const uint32_t nROff = (ti + 2U) * batchR;
                                    const uint32_t nCb = (chunkRows - nROff < batchR) ? (chunkRows - nROff) : batchR;
                                    LoadRowsC64(fIn[sIn], matGm, static_cast<uint64_t>(baseRow + nROff) * cols, 1U, nCb * cols);
                                    set_flag(PIPE_MTE2, PIPE_V, inEv[sIn]);
                                }
                            }

                            if (hasColA || hasColB) {
                                if (fastCol4) {
                                    ExpandCol4_Vcopy(expRe, colCRe + rOff, totRep);
                                    ExpandCol4_Vcopy(expIm, colCIm + rOff, totRep);
                                } else if (fastCol16) {
                                    VecBrcbReal<float>(fT0, colCRe + rOff, cb);
                                    VecBrcbReal<float>(fT1, colCIm + rOff, cb);
                                    pipe_barrier(PIPE_V);
                                    const uint8_t repPack = static_cast<uint8_t>((cb + 15U) / 16U);
                                    set_vector_mask(0ULL, 0x0F0F0F0F0F0F0F0FULL);
                                    vadds(fT2, fT0,      0.0f, repPack, 1, 2, 8, 16);
                                    vadds(fT3, fT1,      0.0f, repPack, 1, 2, 8, 16);
                                    pipe_barrier(PIPE_V);
                                    set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
                                    vadds(fT2, fT0 + 8U, 0.0f, repPack, 1, 2, 8, 16);
                                    vadds(fT3, fT1 + 8U, 0.0f, repPack, 1, 2, 8, 16);
                                    pipe_barrier(PIPE_V);
                                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                                    vadds(expRe + 0U, fT2 + 0U, 0.0f, totRep, 2, 0, 8, 2);
                                    vadds(expRe + 8U, fT2 + 8U, 0.0f, totRep, 2, 0, 8, 2);
                                    vadds(expIm + 0U, fT3 + 0U, 0.0f, totRep, 2, 0, 8, 2);
                                    vadds(expIm + 8U, fT3 + 8U, 0.0f, totRep, 2, 0, 8, 2);
                                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                                } else if (fastCol32) {
                                    VecBrcbReal<float>(fT2, colCRe + rOff, cb);
                                    VecBrcbReal<float>(fT3, colCIm + rOff, cb);
                                    pipe_barrier(PIPE_V);
                                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                                    vadds(expRe + 0U, fT2 + 0U, 0.0f, totRep, 2, 0, 8, 2);
                                    vadds(expRe + 8U, fT2 + 8U, 0.0f, totRep, 2, 0, 8, 2);
                                    vadds(expIm + 0U, fT3 + 0U, 0.0f, totRep, 2, 0, 8, 2);
                                    vadds(expIm + 8U, fT3 + 8U, 0.0f, totRep, 2, 0, 8, 2);
                                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                                } else if (fastColMul4) {
                                    const uint8_t gRep4 = static_cast<uint8_t>((totRep + 3U) / 4U);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(fT2), gIdx,
                                            static_cast<uint32_t>(reinterpret_cast<uint64_t>(colCRe + rOff)), 8, gRep4);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(fT3), gIdx,
                                            static_cast<uint32_t>(reinterpret_cast<uint64_t>(colCIm + rOff)), 8, gRep4);
                                    pipe_barrier(PIPE_V);
                                    ExpandCol4_Vcopy(expRe, fT2, totRep);
                                    ExpandCol4_Vcopy(expIm, fT3, totRep);
                                } else {
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(expRe), gIdx,
                                            static_cast<uint32_t>(reinterpret_cast<uint64_t>(colCRe + rOff)), 8, totRep);
                                    vgather(reinterpret_cast<__ubuf__ uint32_t *>(expIm), gIdx,
                                            static_cast<uint32_t>(reinterpret_cast<uint64_t>(colCIm + rOff)), 8, totRep);
                                }
                                pipe_barrier(PIPE_V);
                            }

                            if (hasFullA && (hasRowB || hasColB)) {
                                ComputeC64MulVec_NoVmla(fAr, fAi, fAr, fAi, expRe, expIm, fT0, fT1, fT2, fT3, totRep);
                                InterleaveC64_Vnchw(fOut[sOut], fAr, fAi, totRep);
                            } else if (hasRowA && hasColB) {
                                ComputeC64MulVec_NoVmla(fAr, fAi, expRowRe, expRowIm, expRe, expIm, fT0, fT1, fT2, fT3, totRep);
                                InterleaveC64_Vnchw(fOut[sOut], fAr, fAi, totRep);
                            } else if (hasColA && hasRowB) {
                                ComputeC64MulVec_NoVmla(fAr, fAi, expRe, expIm, expRowRe, expRowIm, fT0, fT1, fT2, fT3, totRep);
                                InterleaveC64_Vnchw(fOut[sOut], fAr, fAi, totRep);
                            } else {
                                // hasFullB && (hasRowA || hasColA): 0-conflict, NO vmla, preserves expRe/expIm!
                                ComputeC64FastDiv_PreserveA_0C(expRe, expIm, fAr, fAi, fT0, fT1, fT2, fT3, fOut[sOut], fOneVec, expNIm, totRep);
                                InterleaveC64_Vnchw(fOut[sOut], fT2, fT3, totRep);
                            }

                            set_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                            wait_flag(PIPE_V, PIPE_MTE3, outEv[sOut]);
                            StoreRowsC64(oGm, static_cast<uint64_t>(baseRow + rOff) * cols, fOut[sOut], 1U, cnt);
                            if (ti + 2U < totalTiles || rChunk + chunkStep < alignedRows) {
                                set_flag(PIPE_MTE3, PIPE_V, outEv[sOut]);
                                outPending[sOut] = true;
                            }
                        }
                        if (rChunk + chunkStep < alignedRows) {
                            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                        }
                    }
                    // Shadow deferred tiny-divisor check BEHIND final MTE3 store drain (ZERO per-chunk PIPE_V->PIPE_S stall!)
                    const uint8_t narrowColRep = static_cast<uint8_t>((alignedRows >= 512U) ? 8U : ((alignedRows + 63U) / 64U));
                    const bool narrowSafe = hasFullB ? CheckDenomVecSafe(expNIm, fTmpMM, fullTotRep)
                                          : (hasRowB ? FinishMinDenomVec(fTmpMM, 1.0e-34f)
                                          : (hasColB ? CheckDenomVecSafe(expNIm, fTmpMM, narrowColRep, 1.0e-34f) : true));
                    if (outPending[0]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[0]); outPending[0] = false; }
                    if (outPending[1]) { wait_flag(PIPE_MTE3, PIPE_V, outEv[1]); outPending[1] = false; }
                    pipe_barrier(PIPE_MTE3);

                    if (__builtin_expect(!narrowSafe, 0)) {
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                        RunC64TailRows(aGm, bGm, oGm, data, firstRow, alignedRows);
                    }

                    if (alignedRows == myRows) return;
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                    firstRow += alignedRows;
                    myRows -= alignedRows;
                }
            }
        }

    RunC64TailRows(aGm, bGm, oGm, data, firstRow, myRows);
}

__aicore__ inline CoreTiling ReadCoreTiling(GM_ADDR tiling) {
    const __gm__ uint64_t *w = reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint64_t w0 = w[0];
    const uint64_t w1 = w[1];
    const uint64_t w2 = w[2];
    const uint32_t w3 = static_cast<uint32_t>(w[3]);
    CoreTiling data;
    data.elements  = w0;
    data.rows      = static_cast<uint32_t>(w1);
    data.cols      = static_cast<uint32_t>(w1 >> 32U);
    data.wgUnit    = static_cast<uint32_t>(w2);
    data.baseG     = static_cast<uint32_t>(w2 >> 32U);
    data.remG      = static_cast<uint8_t>(w3 & 0xFFU);
    data.route     = static_cast<uint8_t>((w3 >> 8U) & 0xFFU);
    data.flags     = static_cast<uint8_t>((w3 >> 16U) & 0xFFU);
    const uint8_t m = static_cast<uint8_t>(w3 >> 24U);
    data.aRow      = (m & CD_MASK_AROW) ? 1U : 0U;
    data.bRow      = (m & CD_MASK_BROW) ? 1U : 0U;
    data.aCol      = (m & CD_MASK_ACOL) ? 1U : 0U;
    data.bCol      = (m & CD_MASK_BCOL) ? 1U : 0U;
    data.aIsScalar = (m & CD_MASK_ASC)  ? 1U : 0U;
    data.bIsScalar = (m & CD_MASK_BSC)  ? 1U : 0U;
    return data;
}

template <uint32_t CD_PATH>
__global__ __aicore__ void complex_div(GM_ADDR dividend, GM_ADDR divisor, GM_ADDR out,
                                       GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    REGISTER_TILING_DEFAULT(ComplexDivTilingData);
#if CD_IS_FP16
    if constexpr (CD_PATH == CD_PATH_MICRO_SCALARA_FP16) {
        MicroScalarAFp16(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_MICRO_COL_FP16) {
        MicroColFp16(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_ROW512_FP16) {
        FastRow512Fp16(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_OUTER1K_FP16) {
        FastOuter1KFp16(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_ROW2K_FP16) {
        FastRow2KFp16(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_INVROW4K_FP16) {
        FastInvRow4KFp16(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_MICRO_FP16 ||
                         CD_PATH == CD_PATH_GEN_FP16_LIN || CD_PATH == CD_PATH_GEN_FP16_ROW ||
                         CD_PATH == CD_PATH_GEN_FP16_COL || CD_PATH == CD_PATH_GEN_FP16_COL_AIV ||
                         CD_PATH == CD_PATH_NARROW_FP16 || CD_PATH == CD_PATH_NARROW_FP16_AIV) {
        CoreTiling data = ReadCoreTiling(tiling);
        if constexpr (CD_PATH == CD_PATH_MICRO_FP16) {
            RunMicroReal<half>(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_FP16_LIN) {
            RunGenRealLin<half>(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_FP16_ROW) {
            RunGenRealRow<half>(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_FP16_COL || CD_PATH == CD_PATH_GEN_FP16_COL_AIV) {
            RunGenRealCol<half>(dividend, divisor, out, data);
        } else {
            RunNarrowReal<half>(dividend, divisor, out, data);
        }
    }
#endif
#if CD_IS_FP32
    if constexpr (CD_PATH == CD_PATH_MICRO_SCALARA_FP32) {
        MicroScalarAFp32(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_MICRO_COL_FP32) {
        MicroColFp32(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_ROW512_FP32) {
        FastRow512Fp32(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_OUTER1K_FP32) {
        FastOuter1KFp32(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_ROW2K_FP32) {
        FastRow2KFp32(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_INVROW4K_FP32) {
        FastInvRow4KFp32(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_MICRO_FP32 ||
                         CD_PATH == CD_PATH_GEN_FP32_LIN || CD_PATH == CD_PATH_GEN_FP32_ROW ||
                         CD_PATH == CD_PATH_GEN_FP32_COL || CD_PATH == CD_PATH_GEN_FP32_COL_AIV ||
                         CD_PATH == CD_PATH_NARROW_FP32 || CD_PATH == CD_PATH_NARROW_FP32_AIV) {
        CoreTiling data = ReadCoreTiling(tiling);
        if constexpr (CD_PATH == CD_PATH_MICRO_FP32) {
            RunMicroReal<float>(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_FP32_LIN) {
            RunGenRealLin<float>(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_FP32_ROW) {
            RunGenRealRow<float>(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_FP32_COL || CD_PATH == CD_PATH_GEN_FP32_COL_AIV) {
            RunGenRealCol<float>(dividend, divisor, out, data);
        } else {
            RunNarrowReal<float>(dividend, divisor, out, data);
        }
    }
#endif
#if CD_IS_C64
    if constexpr (CD_PATH == CD_PATH_MICRO_SCALARA_C64) {
        MicroScalarAC64(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_MICRO_COL_C64) {
        MicroColC64(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_ROW512_C64) {
        FastRow512C64(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_OUTER1K_C64) {
        FastOuter1KC64(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_FAST_ROW2K_C64) {
        FastRow2KC64(dividend, divisor, out, tiling);
    } else if constexpr (CD_PATH == CD_PATH_MICRO_C64 ||
                         CD_PATH == CD_PATH_GEN_C64_LIN || CD_PATH == CD_PATH_GEN_C64_LIN_AIV ||
                         CD_PATH == CD_PATH_GEN_C64_ROW || CD_PATH == CD_PATH_GEN_C64_ROW_AIV ||
                         CD_PATH == CD_PATH_GEN_C64_COL || CD_PATH == CD_PATH_GEN_C64_COL_AIV ||
                         CD_PATH == CD_PATH_NARROW_C64 || CD_PATH == CD_PATH_NARROW_C64_AIV) {
        CoreTiling data = ReadCoreTiling(tiling);
        if constexpr (CD_PATH == CD_PATH_MICRO_C64) {
            RunMicroComplex64(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_C64_LIN || CD_PATH == CD_PATH_GEN_C64_LIN_AIV) {
            RunGenC64Lin(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_C64_ROW || CD_PATH == CD_PATH_GEN_C64_ROW_AIV) {
            RunGenC64Row(dividend, divisor, out, data);
        } else if constexpr (CD_PATH == CD_PATH_GEN_C64_COL || CD_PATH == CD_PATH_GEN_C64_COL_AIV) {
            RunGenC64Col(dividend, divisor, out, data);
        } else {
            RunNarrowComplex64(dividend, divisor, out, data);
        }
    }
#endif
}
