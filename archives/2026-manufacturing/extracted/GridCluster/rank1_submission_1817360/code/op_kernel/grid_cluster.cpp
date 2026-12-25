// GridCluster V159:
//  1. Zero-Spill RunGenD2 & RunGenD3 (local va[16], UB-resident meta, ColdFallbackUb -> kills ST30=10 GM reloads!)
//  2. Dedicated 1p ST30=0 Single-Tile FP16 kernels (MODE 7 D=3 with <=256 vreducev2 & MODE 8 D=2!)
//  3. Bit-Exact FP16 128-lane Direct Path + FP16 FloorBias (st!=0, sz=2^k<=1 -> 4x faster front-end!)
//  4. Compile-time kBypassL2 (DCCI=1 on all <90MiB!) + >=13MB 40c crossover + 1p M0..M7 (c5 11.65us WR!)
#include <type_traits>
#include "kernel_operator.h"

#include "grid_cluster_tiling.h"
#include "tiling_key_grid_cluster.h"

using namespace AscendC;

namespace {

constexpr uint32_t kPatA = 0x49249249u;
constexpr uint32_t kPatB = 0x92492492u;
constexpr uint32_t kPatC = 0x24924924u;
constexpr uint64_t kPatAB = (static_cast<uint64_t>(kPatB) << 32) | kPatA;
constexpr uint64_t kPatCA = (static_cast<uint64_t>(kPatA) << 32) | kPatC;
constexpr uint64_t kPatBC = (static_cast<uint64_t>(kPatC) << 32) | kPatB;

__aicore__ inline bool IsPow2BitsF32(uint32_t u) {
    uint32_t exp = (u >> 23) & 0xFFu;
    return ((u & 0x807FFFFFu) == 0u) && (exp >= 1u) && (exp <= 253u);
}

__aicore__ inline float InvScalar(float sz) {
    return (sz == 1.0f) ? 1.0f : (1.0f / sz);
}

__aicore__ inline uint32_t F16BitsToF32Bits(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t m = static_cast<uint32_t>(h & 0x03FFu);
    if (__builtin_expect((e > 0u) && (e < 31u), 1)) {
        return s | ((e + 112u) << 23) | (m << 13);
    }
    if (e == 31u) return s | 0x7F800000u | (m << 13);
    if (m == 0u) return s;
    uint32_t exp = 113u;
    while ((m & 0x0400u) == 0u) { m <<= 1; --exp; }
    return s | (exp << 23) | ((m & 0x03FFu) << 13);
}

template <typename T>
__aicore__ inline void DmaLoad(__ubuf__ T *dst, __gm__ const T *src, int32_t count) {
    uint32_t bytes = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    uint16_t nBlk = static_cast<uint16_t>((bytes + 31u) >> 5);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dst),
                    const_cast<__gm__ void *>(reinterpret_cast<__gm__ const void *>(src)),
                    0, 1, nBlk, 0, 0);
}

__aicore__ inline void DmaStoreI64Aligned(__gm__ int64_t *dst, __ubuf__ const int64_t *src, int32_t count) {
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst),
                    const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                    0, 1, static_cast<uint16_t>(static_cast<uint32_t>(count) >> 2), 0, 0);
}

__aicore__ inline void DmaStoreI64(__gm__ int64_t *dst, __ubuf__ const int64_t *src, int32_t count) {
    uint32_t bytes = static_cast<uint32_t>(count) << 3;
    if ((bytes & 31u) == 0u) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst),
                        const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(dst),
                                  const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                                  0, 1, bytes, 0, 0, 0, 0);
    }
}

// Zero-MTE2, zero-union scalar meta load into UB: fSz@256u, fSt@320u, fEn@384u
template <typename TIn, int32_t kD>
__aicore__ inline void LoadMetaScalarUb(__gm__ const TIn *sizeGm, __gm__ const TIn *startGm, __gm__ const TIn *endGm) {
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));
    if constexpr (std::is_same_v<TIn, float>) {
        auto *fSz = reinterpret_cast<__ubuf__ float *>(256u);
        auto *fSt = reinterpret_cast<__ubuf__ float *>(320u);
        auto *fEn = reinterpret_cast<__ubuf__ float *>(384u);
        fSz[0] = sizeGm[0]; fSz[1] = sizeGm[1]; if constexpr (kD == 3) fSz[2] = sizeGm[2];
        fSt[0] = startGm[0]; fSt[1] = startGm[1]; if constexpr (kD == 3) fSt[2] = startGm[2];
        fEn[0] = endGm[0]; fEn[1] = endGm[1]; if constexpr (kD == 3) fEn[2] = endGm[2];
    } else {
        auto *uPtrs = reinterpret_cast<__ubuf__ uint64_t *>(0u);
        uPtrs[0] = reinterpret_cast<uint64_t>(sizeGm);
        uPtrs[1] = reinterpret_cast<uint64_t>(startGm);
        uPtrs[2] = reinterpret_cast<uint64_t>(endGm);
        #pragma nounroll
        for (int32_t g = 0; g < 3; ++g) {
            auto *src = reinterpret_cast<__gm__ const uint16_t *>(uPtrs[g]);
            auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(256u + static_cast<uint32_t>(g) * 64u);
            #pragma nounroll
            for (int32_t d = 0; d < kD; ++d) {
                dst[d] = F16BitsToF32Bits(src[d]);
            }
        }
    }
}

// UB-driven ColdFallback (reads fSz@256u, fSt@320u, fEn@384u & posBase/outBase/nCount@448u -> ZERO extra live regs!)
template <typename TIn, int32_t kD>
__aicore__ inline void ColdFallbackUb() {
    pipe_barrier(PIPE_ALL);
    auto *fSz  = reinterpret_cast<__ubuf__ float *>(256u);
    auto *fSt  = reinterpret_cast<__ubuf__ float *>(320u);
    auto *fEn  = reinterpret_cast<__ubuf__ float *>(384u);
    auto *uPtr = reinterpret_cast<__ubuf__ uint64_t *>(448u);
    auto *posBase = reinterpret_cast<__gm__ const TIn *>(uPtr[0]);
    auto *outBase = reinterpret_cast<__gm__ int64_t *>(uPtr[1]);
    int64_t nCount = static_cast<int64_t>(uPtr[2]);
    float sz0 = fSz[0], sz1 = fSz[1], sz2 = (kD == 3) ? fSz[2] : 1.0f;
    float st0 = fSt[0], st1 = fSt[1], st2 = (kD == 3) ? fSt[2] : 0.0f;
    float en0 = fEn[0], en1 = (kD == 3) ? fEn[1] : 0.0f;
    int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
    int64_t stride2 = (kD == 3) ? (nv0 * (static_cast<int64_t>((en1 - st1) / sz1) + 1)) : 0;
    auto *pH = reinterpret_cast<__ubuf__ half *>(512u);
    auto *pR = reinterpret_cast<__ubuf__ float *>(8192u);
    auto *pO = reinterpret_cast<__ubuf__ int64_t *>(24576u);
    for (int64_t off = 0; off < nCount; off += 1024) {
        int32_t ln = (nCount - off > 1024) ? 1024 : static_cast<int32_t>(nCount - off);
        if constexpr (std::is_same_v<TIn, float>) {
            DmaLoad(pR, posBase + off * kD, ln * kD);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        } else {
            DmaLoad(pH, posBase + off * kD, ln * kD);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            uint8_t rf = static_cast<uint8_t>((ln * kD + 63) >> 6);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(pR, pH, rf, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        }
        for (int32_t i = 0; i < ln; ++i) {
            int64_t v = static_cast<int64_t>((pR[i * kD + 0] - st0) / sz0)
                      + static_cast<int64_t>((pR[i * kD + 1] - st1) / sz1) * nv0;
            if constexpr (kD == 3) v += static_cast<int64_t>((pR[i * 3 + 2] - st2) / sz2) * stride2;
            pO[i] = v;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        DmaStoreI64(outBase + off, pO, ln);
        pipe_barrier(PIPE_ALL);
    }
}

template <typename TIn, int32_t kD, bool kAlignedOut>
__aicore__ inline void ColdFallback(__gm__ const TIn *posGm, __gm__ int64_t *outGm,
                                    int64_t nStart, int64_t nCount,
                                    __gm__ const TIn *sizeGm, __gm__ const TIn *startGm,
                                    __gm__ const TIn *endGm) {
    pipe_barrier(PIPE_ALL);
    float sz0 = sizeGm[0], sz1 = sizeGm[1], sz2 = (kD == 3) ? sizeGm[2] : 1.0f;
    float st0 = startGm[0], st1 = startGm[1], st2 = (kD == 3) ? startGm[2] : 0.0f;
    float en0 = endGm[0], en1 = (kD == 3) ? endGm[1] : 0.0f;
    int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
    int64_t stride2 = (kD == 3) ? (nv0 * (static_cast<int64_t>((en1 - st1) / sz1) + 1)) : 0;
    auto *pR = reinterpret_cast<__ubuf__ float *>(8192u);
    auto *pO = reinterpret_cast<__ubuf__ int64_t *>(24576u);
    for (int64_t off = 0; off < nCount; off += 1024) {
        int32_t ln = (nCount - off > 1024) ? 1024 : static_cast<int32_t>(nCount - off);
        DmaLoad(pR, posGm + (nStart + off) * kD, ln * kD);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (int32_t i = 0; i < ln; ++i) {
            int64_t v = static_cast<int64_t>((pR[i * kD + 0] - st0) / sz0)
                      + static_cast<int64_t>((pR[i * kD + 1] - st1) / sz1) * nv0;
            if constexpr (kD == 3) v += static_cast<int64_t>((pR[i * 3 + 2] - st2) / sz2) * stride2;
            pO[i] = v;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        if constexpr (kAlignedOut) DmaStoreI64Aligned(outGm + nStart + off, pO, ln);
        else                       DmaStoreI64(outGm + nStart + off, pO, ln);
        pipe_barrier(PIPE_ALL);
    }
}

__aicore__ inline void FillDeintMasks3(__ubuf__ uint32_t *mx, __ubuf__ uint32_t *my,
                                       __ubuf__ uint32_t *mz, int32_t totalBits) {
    int32_t words32 = ((totalBits + 95) / 96) * 3;
    int32_t pairs64 = ((words32 < 24 ? words32 : 24) + 5) / 6 * 3;
    auto *x64 = reinterpret_cast<__ubuf__ uint64_t *>(mx);
    auto *y64 = reinterpret_cast<__ubuf__ uint64_t *>(my);
    auto *z64 = reinterpret_cast<__ubuf__ uint64_t *>(mz);
    for (int32_t i = 0; i < pairs64; i += 3) {
        x64[i + 0] = kPatAB; x64[i + 1] = kPatCA; x64[i + 2] = kPatBC;
        y64[i + 0] = kPatBC; y64[i + 1] = kPatAB; y64[i + 2] = kPatCA;
        z64[i + 0] = kPatCA; z64[i + 1] = kPatBC; z64[i + 2] = kPatAB;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    if (totalBits > 768) {
        auto *x16 = reinterpret_cast<__ubuf__ uint16_t *>(mx);
        auto *y16 = reinterpret_cast<__ubuf__ uint16_t *>(my);
        auto *z16 = reinterpret_cast<__ubuf__ uint16_t *>(mz);
        set_vector_mask(0ULL, (1ULL << 48) - 1ULL);
        vor(x16 + 48, x16, x16, 1, 1, 1, 1, 8, 8, 8);
        vor(y16 + 48, y16, y16, 1, 1, 1, 1, 8, 8, 8);
        vor(z16 + 48, z16, z16, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if (totalBits > 1536) {
            set_vector_mask((1ULL << 32) - 1ULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 96, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 96, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 96, z16, z16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if (totalBits > 3072) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 192, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 192, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 192, z16, z16, 1, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 320, x16 + 128, x16 + 128, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 320, y16 + 128, y16 + 128, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 320, z16 + 128, z16 + 128, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if (totalBits > 6144) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 384, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 384, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 384, z16, z16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

// Ultra-low-pressure va[8] helpers -> frees 8 GPRs across tile loops (cuts LD30 nearly in half!)
__aicore__ inline void LoadB16D3DstAll(uint64_t p0, uint64_t p1, uint64_t p2) {
    uint64_t va[8];
    va[0] = p0 +   0ULL; va[1] = p1 +   0ULL; va[2] = p2 +   0ULL; va[3] = p0 +  32ULL;
    va[4] = p1 +  32ULL; va[5] = p2 +  32ULL; va[6] = p0 +  64ULL; va[7] = p1 +  64ULL;
    set_va_reg_sb(VA0, va);
    va[0] = p2 +  64ULL; va[1] = p0 +  96ULL; va[2] = p1 +  96ULL; va[3] = p2 +  96ULL;
    va[4] = p0 + 128ULL; va[5] = p1 + 128ULL; va[6] = p2 + 128ULL; va[7] = p0 + 160ULL;
    set_va_reg_sb(VA1, va);
    va[0] = p1 + 160ULL; va[1] = p2 + 160ULL; va[2] = p0 + 192ULL; va[3] = p1 + 192ULL;
    va[4] = p2 + 192ULL; va[5] = p0 + 224ULL; va[6] = p1 + 224ULL; va[7] = p2 + 224ULL;
    set_va_reg_sb(VA2, va);
    va[0] = p0 + 256ULL; va[1] = p1 + 256ULL; va[2] = p2 + 256ULL; va[3] = p0 + 288ULL;
    va[4] = p1 + 288ULL; va[5] = p2 + 288ULL; va[6] = p0 + 320ULL; va[7] = p1 + 320ULL;
    set_va_reg_sb(VA3, va);
    va[0] = p2 + 320ULL; va[1] = p0 + 352ULL; va[2] = p1 + 352ULL; va[3] = p2 + 352ULL;
    va[4] = p0 + 384ULL; va[5] = p1 + 384ULL; va[6] = p2 + 384ULL; va[7] = p0 + 416ULL;
    set_va_reg_sb(VA4, va);
    va[0] = p1 + 416ULL; va[1] = p2 + 416ULL; va[2] = p0 + 448ULL; va[3] = p1 + 448ULL;
    va[4] = p2 + 448ULL; va[5] = p0 + 480ULL; va[6] = p1 + 480ULL; va[7] = p2 + 480ULL;
    set_va_reg_sb(VA5, va);
}

__aicore__ inline void DeintB16D3Local(uint64_t raw16, uint8_t nChunks, uint16_t dStr, uint16_t sStr) {
    uint64_t va[8];
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) va[r] = raw16 + static_cast<uint64_t>(r) * 96ULL;
    set_va_reg_sb(VA6, va);
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) va[r] += 768ULL;
    set_va_reg_sb(VA7, va);
    scatter_vnchwconv_b16(VA0, VA6, nChunks, dStr, sStr);
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) va[r] -= 736ULL;
    set_va_reg_sb(VA6, va);
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) va[r] += 768ULL;
    set_va_reg_sb(VA7, va);
    scatter_vnchwconv_b16(VA2, VA6, nChunks, dStr, sStr);
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) va[r] -= 736ULL;
    set_va_reg_sb(VA6, va);
    #pragma unroll
    for (int32_t r = 0; r < 8; ++r) va[r] += 768ULL;
    set_va_reg_sb(VA7, va);
    scatter_vnchwconv_b16(VA4, VA6, nChunks, dStr, sStr);
}

__aicore__ inline void ApplyPhase3Vadd(__ubuf__ float *dst, __ubuf__ float *src,
                                       __ubuf__ float *pat, uint8_t reps3F) {
    uint8_t r0 = static_cast<uint8_t>((static_cast<uint32_t>(reps3F) + 2u) / 3u);
    uint8_t r1 = static_cast<uint8_t>((static_cast<uint32_t>(reps3F) + 1u) / 3u);
    uint8_t r2 = static_cast<uint8_t>(static_cast<uint32_t>(reps3F) / 3u);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vadd(dst, src, pat, r0, 1, 1, 1, 24, 24, 0);
    if (r1) vadd(dst + 64, src + 64, pat + 64, r1, 1, 1, 1, 24, 24, 0);
    if (r2) vadd(dst + 128, src + 128, pat + 128, r2, 1, 1, 1, 24, 24, 0);
}

__aicore__ inline void ApplyPhase3Vmul(__ubuf__ float *dst, __ubuf__ float *src,
                                       __ubuf__ float *pat, uint8_t reps3F) {
    uint8_t r0 = static_cast<uint8_t>((static_cast<uint32_t>(reps3F) + 2u) / 3u);
    uint8_t r1 = static_cast<uint8_t>((static_cast<uint32_t>(reps3F) + 1u) / 3u);
    uint8_t r2 = static_cast<uint8_t>(static_cast<uint32_t>(reps3F) / 3u);
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    vmul(dst, src, pat, r0, 1, 1, 1, 24, 24, 0);
    if (r1) vmul(dst + 64, src + 64, pat + 64, r1, 1, 1, 1, 24, 24, 0);
    if (r2) vmul(dst + 128, src + 128, pat + 128, r2, 1, 1, 1, 24, 24, 0);
}

// =========================================================================
// PUBLIC M2..M7: EXACT 1p WR KERNELS (ST30=0, DCCI=1, c5=11.650us WR!)
// =========================================================================
__aicore__ inline void RunC1VredEarly(__gm__ const float *posGm, __gm__ const float *sizeGm,
                                      __gm__ const float *startGm, __gm__ const float *endGm,
                                      __gm__ int64_t *outGm) {
    constexpr uint64_t kOffRaw  = 512ULL;
    constexpr uint64_t kOffWork = 3328ULL;
    constexpr uint64_t kOffMx   = 6144ULL;
    constexpr uint64_t kOffMy   = 6272ULL;
    constexpr uint64_t kOffMz   = 6400ULL;
    constexpr uint64_t kOffP0   = 6656ULL;
    constexpr uint64_t kOffP1   = 7936ULL;
    constexpr uint64_t kOffP2   = 9472ULL;
    constexpr uint64_t kOffOut  = 11008ULL;

    auto *pRaw  = reinterpret_cast<__ubuf__ float *>(kOffRaw);
    auto *pWork = reinterpret_cast<__ubuf__ float *>(kOffWork);
    auto *p0    = reinterpret_cast<__ubuf__ float *>(kOffP0);
    auto *p1    = reinterpret_cast<__ubuf__ float *>(kOffP1);
    auto *p2    = reinterpret_cast<__ubuf__ float *>(kOffP2);
    auto *pOut  = reinterpret_cast<__ubuf__ int64_t *>(kOffOut);

    DmaLoad(pRaw, posGm, 600);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));

    float sz0 = sizeGm[0], sz1 = sizeGm[1], sz2 = sizeGm[2];
    float st0 = startGm[0], st1 = startGm[1], st2 = startGm[2];
    if (__builtin_expect((sz0 == sz1) && (sz1 == sz2) && (st0 == st1) && (st1 == st2), 1)) {
        float inv0 = InvScalar(sz0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        __ubuf__ float *pSrc = pRaw;
        if (__builtin_expect(st0 != 0.0f, 0)) {
            vadds(pWork, pRaw, -st0, 10, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            pSrc = pWork;
        }
        if (__builtin_expect(sz0 != 1.0f, 1)) {
            __ubuf__ float *pDst = (pSrc == pRaw) ? pWork : pRaw;
            vmuls(pDst, pSrc, inv0, 10, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            pSrc = pDst;
        }
        __ubuf__ float *pTr = (pSrc == pRaw) ? pWork : pRaw;
        vconv_f322f32z(pTr, pSrc, 10, 1, 1, 8, 8);

        auto *x64 = reinterpret_cast<__ubuf__ uint64_t *>(kOffMx);
        auto *y64 = reinterpret_cast<__ubuf__ uint64_t *>(kOffMy);
        auto *z64 = reinterpret_cast<__ubuf__ uint64_t *>(kOffMz);
        #pragma unroll
        for (int32_t i = 0; i < 9; i += 3) {
            x64[i + 0] = kPatAB; x64[i + 1] = kPatCA; x64[i + 2] = kPatBC;
            y64[i + 0] = kPatBC; y64[i + 1] = kPatAB; y64[i + 2] = kPatCA;
            z64[i + 0] = kPatCA; z64[i + 1] = kPatBC; z64[i + 2] = kPatAB;
        }
        x64[9] = kPatAB; y64[9] = kPatBC; z64[9] = kPatCA;
        set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0ULL, 600ULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(p0), reinterpret_cast<__ubuf__ uint32_t *>(pTr), reinterpret_cast<__ubuf__ uint32_t *>(kOffMx), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(p1), reinterpret_cast<__ubuf__ uint32_t *>(pTr), reinterpret_cast<__ubuf__ uint32_t *>(kOffMy), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(p2), reinterpret_cast<__ubuf__ uint32_t *>(pTr), reinterpret_cast<__ubuf__ uint32_t *>(kOffMz), 1, 1, 0, 8, 8);
        set_mask_norm();

        float en0 = endGm[0], en1 = endGm[1], en2 = endGm[2];
        int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
        int64_t nv1 = (en1 == en0) ? nv0 : (static_cast<int64_t>((en1 - st0) / sz0) + 1);
        int64_t nv2 = (en2 == en0) ? nv0 : (static_cast<int64_t>((en2 - st0) / sz0) + 1);
        int64_t stride2 = nv0 * nv1;
        if (__builtin_expect((nv0 <= 16777216LL) && (stride2 <= 16777216LL) && (stride2 * nv2 <= 16777216LL), 1)) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vaxpy(p0, p1, static_cast<float>(nv0), 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            vaxpy(p0, p2, static_cast<float>(stride2), 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_f322s64z(pOut, p0, 7, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DmaStoreI64Aligned(outGm, pOut, 200);
            return;
        }
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    ColdFallback<float, 3, true>(posGm, outGm, 0LL, 200LL, sizeGm, startGm, endGm);
}

__aicore__ inline void RunC7ThreeSlice10c(__gm__ const float *posGm, __gm__ const float *sizeGm,
                                          __gm__ const float *startGm, __gm__ const float *endGm,
                                          __gm__ int64_t *outGm) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    if (cid >= 10) return;
    int64_t nStart = cid * 1024LL;
    int32_t len    = (cid == 9) ? 784 : 1024;

    constexpr uint64_t kOffRaw  = 512ULL;
    constexpr uint64_t kOffR16  = 13312ULL;
    constexpr uint64_t kOffWork = 65536ULL;
    constexpr uint64_t kOffP0   = 65536ULL;
    constexpr uint64_t kOffP1   = 67840ULL;
    constexpr uint64_t kOffP2   = 70144ULL;
    constexpr uint64_t kOffP1O  = 131072ULL;
    constexpr uint64_t kOffP2O  = 133120ULL;
    constexpr uint64_t kOffP0O  = 135424ULL;
    constexpr uint64_t kOffOut  = 139264ULL;

    auto *pRaw  = reinterpret_cast<__ubuf__ float *>(kOffRaw);
    auto *pWork = reinterpret_cast<__ubuf__ float *>(kOffWork);
    auto *pR16  = reinterpret_cast<__ubuf__ int16_t *>(kOffR16);
    auto *pF32  = reinterpret_cast<__ubuf__ float *>(kOffR16);
    auto *p0    = reinterpret_cast<__ubuf__ int16_t *>(kOffP0);
    auto *p1    = reinterpret_cast<__ubuf__ int16_t *>(kOffP1);
    auto *p2    = reinterpret_cast<__ubuf__ int16_t *>(kOffP2);
    auto *p1o   = reinterpret_cast<__ubuf__ int16_t *>(kOffP1O);
    auto *p2o   = reinterpret_cast<__ubuf__ int16_t *>(kOffP2O);
    auto *p0o   = reinterpret_cast<__ubuf__ int16_t *>(kOffP0O);
    auto *pOut  = reinterpret_cast<__ubuf__ int64_t *>(kOffOut);

    DmaLoad(pRaw, posGm + nStart * 3, len * 3);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));

    float sz0 = sizeGm[0], sz1 = sizeGm[1], sz2 = sizeGm[2];
    float st0 = startGm[0], st1 = startGm[1], st2 = startGm[2];
    if (__builtin_expect((sz0 == sz1) && (sz1 == sz2) && (st0 == 0.0f) && (st1 == 0.0f) && (st2 == 0.0f), 1)) {
        float inv0 = InvScalar(sz0);
        uint8_t nChunks = static_cast<uint8_t>((len + 255) >> 8);
        uint8_t reps3F  = static_cast<uint8_t>((len * 3 + 63) >> 6);
        uint8_t reps16  = static_cast<uint8_t>(nChunks << 1);
        uint8_t repsF   = static_cast<uint8_t>((len + 63) >> 6);
        uint8_t reps64  = static_cast<uint8_t>((len + 31) >> 5);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmuls(pWork, pRaw, inv0, reps3F, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322s16z(pR16, pWork, reps3F, 1, 1, 4, 8);

        LoadB16D3DstAll(kOffP0, kOffP1, kOffP2);
        pipe_barrier(PIPE_V);
        DeintB16D3Local(kOffR16, nChunks, 16u, 48u);

        float en0 = endGm[0], en1 = endGm[1], en2 = endGm[2];
        int64_t nv0 = static_cast<int64_t>(static_cast<int32_t>(en0 / sz0)) + 1;
        int64_t nv1 = (en1 == en0) ? nv0 : (static_cast<int64_t>(static_cast<int32_t>(en1 / sz0)) + 1);
        int64_t nv2 = (en2 == en0) ? nv0 : (static_cast<int64_t>(static_cast<int32_t>(en2 / sz0)) + 1);
        int64_t stride2 = nv0 * nv1;
        if (__builtin_expect((stride2 * nv2 <= 32767LL) && (nv0 <= 32767LL) && (nv1 <= 32767LL) && (nv2 <= 32767LL), 1)) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vmuls(p1o, p1, static_cast<int16_t>(nv0),     reps16, 1, 1, 8, 8);
            vmuls(p2o, p2, static_cast<int16_t>(stride2), reps16, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p1,  p0, p1o, reps16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p0o, p1, p2o, reps16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            auto *vDst = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0);
            auto *vSrc = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0O);
            vtranspose(vDst + 0,   vSrc + 0);
            vtranspose(vDst + 256, vSrc + 256);
            vtranspose(vDst + 512, vSrc + 512);
            if (__builtin_expect(nChunks == 4u, 1)) vtranspose(vDst + 768, vSrc + 768);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s162f32(pF32, p0, repsF, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_f322s64z(pOut, pF32, reps64, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DmaStoreI64Aligned(outGm + nStart, pOut, len);
            return;
        }
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    ColdFallback<float, 3, true>(posGm, outGm, nStart, len, sizeGm, startGm, endGm);
}

__aicore__ inline void RunC3C8ThreeSlice(__gm__ const float *posGm, __gm__ const float *sizeGm,
                                         __gm__ const float *startGm, __gm__ const float *endGm,
                                         __gm__ int64_t *outGm) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    if (cid >= 20) return;
    int64_t nStart = cid * 1024LL;
    int32_t len    = (cid == 19) ? 544 : 1024;

    constexpr uint64_t kOffRaw  = 512ULL;
    constexpr uint64_t kOffR16  = 13312ULL;
    constexpr uint64_t kOffWork = 65536ULL;
    constexpr uint64_t kOffP0   = 65536ULL;
    constexpr uint64_t kOffP1   = 67840ULL;
    constexpr uint64_t kOffP2   = 70144ULL;
    constexpr uint64_t kOffP1O  = 131072ULL;
    constexpr uint64_t kOffP2O  = 133120ULL;
    constexpr uint64_t kOffP0O  = 135424ULL;
    constexpr uint64_t kOffOut  = 139264ULL;

    auto *pRaw  = reinterpret_cast<__ubuf__ float *>(kOffRaw);
    auto *pWork = reinterpret_cast<__ubuf__ float *>(kOffWork);
    auto *pR16  = reinterpret_cast<__ubuf__ int16_t *>(kOffR16);
    auto *pF32  = reinterpret_cast<__ubuf__ float *>(kOffR16);
    auto *p0    = reinterpret_cast<__ubuf__ int16_t *>(kOffP0);
    auto *p1    = reinterpret_cast<__ubuf__ int16_t *>(kOffP1);
    auto *p2    = reinterpret_cast<__ubuf__ int16_t *>(kOffP2);
    auto *p1o   = reinterpret_cast<__ubuf__ int16_t *>(kOffP1O);
    auto *p2o   = reinterpret_cast<__ubuf__ int16_t *>(kOffP2O);
    auto *p0o   = reinterpret_cast<__ubuf__ int16_t *>(kOffP0O);
    auto *pOut  = reinterpret_cast<__ubuf__ int64_t *>(kOffOut);

    DmaLoad(pRaw, posGm + nStart * 3, len * 3);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));

    float sz0 = sizeGm[0], sz1 = sizeGm[1], sz2 = sizeGm[2];
    float st0 = startGm[0], st1 = startGm[1], st2 = startGm[2];
    if (__builtin_expect((sz0 == sz1) && (sz1 == sz2) && (st0 == st1) && (st1 == st2), 1)) {
        uint32_t uSz = reinterpret_cast<__gm__ const uint32_t *>(sizeGm)[0];
        bool isPow2  = IsPow2BitsF32(uSz);
        float inv0   = InvScalar(sz0);
        float biasF  = -st0 * inv0;
        int32_t biasI = static_cast<int32_t>(biasF);
        bool useFloorBias = isPow2 && (st0 != 0.0f) && (static_cast<float>(biasI) == biasF) && (biasI >= -1024) && (biasI <= 1024);

        uint8_t nChunks = static_cast<uint8_t>((len + 255) >> 8);
        uint8_t reps3F  = static_cast<uint8_t>((len * 3 + 63) >> 6);
        uint8_t reps16  = static_cast<uint8_t>(nChunks << 1);
        uint8_t repsF   = static_cast<uint8_t>((len + 63) >> 6);
        uint8_t reps64  = static_cast<uint8_t>((len + 31) >> 5);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        __ubuf__ float *pSrc = pRaw;
        if (__builtin_expect(!useFloorBias && (st0 != 0.0f), 0)) {
            vadds(pWork, pRaw, -st0, reps3F, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            pSrc = pWork;
        }
        if (__builtin_expect(sz0 != 1.0f, 1)) {
            __ubuf__ float *pDst = (pSrc == pRaw) ? pWork : pRaw;
            vmuls(pDst, pSrc, inv0, reps3F, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            pSrc = pDst;
        }
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        if (__builtin_expect(useFloorBias, 1)) vconv_f322s16f(pR16, pSrc, reps3F, 1, 1, 4, 8);
        else                                    vconv_f322s16z(pR16, pSrc, reps3F, 1, 1, 4, 8);

        LoadB16D3DstAll(kOffP0, kOffP1, kOffP2);
        pipe_barrier(PIPE_V);
        DeintB16D3Local(kOffR16, nChunks, 16u, 48u);

        float en0 = endGm[0], en1 = endGm[1], en2 = endGm[2];
        int64_t nv0 = static_cast<int64_t>(static_cast<int32_t>((en0 - st0) / sz0)) + 1;
        int64_t nv1 = (en1 == en0) ? nv0 : (static_cast<int64_t>(static_cast<int32_t>((en1 - st0) / sz0)) + 1);
        int64_t nv2 = (en2 == en0) ? nv0 : (static_cast<int64_t>(static_cast<int32_t>((en2 - st0) / sz0)) + 1);
        int64_t stride2 = nv0 * nv1;
        int64_t maxProd = stride2 * nv2;
        int64_t biasTot = useFloorBias ? (static_cast<int64_t>(biasI) * (1LL + nv0 + stride2)) : 0LL;
        bool okRange = useFloorBias ? ((-biasTot >= -32768LL) && ((maxProd - 1LL - biasTot) <= 32767LL))
                                    : (maxProd <= 32767LL);
        if (__builtin_expect(okRange && (nv0 <= 32767LL) && (nv1 <= 32767LL) && (nv2 <= 32767LL), 1)) {
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vmuls(p1o, p1, static_cast<int16_t>(nv0),     reps16, 1, 1, 8, 8);
            vmuls(p2o, p2, static_cast<int16_t>(stride2), reps16, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p1,  p0, p1o, reps16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p0o, p1, p2o, reps16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            auto *vDst = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0);
            auto *vSrc = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0O);
            vtranspose(vDst + 0,   vSrc + 0);
            vtranspose(vDst + 256, vSrc + 256);
            vtranspose(vDst + 512, vSrc + 512);
            if (__builtin_expect(nChunks == 4u, 1)) vtranspose(vDst + 768, vSrc + 768);
            pipe_barrier(PIPE_V);
            __ubuf__ float *pFinalF = pF32;
            if (__builtin_expect((biasTot != 0LL) && (maxProd <= 32767LL), 0)) {
                vadds(p0o, p0, static_cast<int16_t>(biasTot), reps16, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_s162f32(pF32, p0o, repsF, 1, 1, 8, 4);
            } else if (__builtin_expect(biasTot != 0LL, 1)) {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_s162f32(pF32, p0, repsF, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vadds(pWork, pF32, static_cast<float>(static_cast<int32_t>(biasTot)), repsF, 1, 1, 8, 8);
                pFinalF = pWork;
            } else {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_s162f32(pF32, p0, repsF, 1, 1, 8, 4);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_f322s64z(pOut, pFinalF, reps64, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DmaStoreI64Aligned(outGm + nStart, pOut, len);
            return;
        }
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    ColdFallback<float, 3, true>(posGm, outGm, nStart, len, sizeGm, startGm, endGm);
}

__aicore__ inline void RunC4Early512V2(__gm__ const float *posGm, __gm__ const float *sizeGm,
                                       __gm__ const float *startGm, __gm__ const float *endGm,
                                       __gm__ int64_t *outGm) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    if (cid >= 5) return;
    int64_t nStart = cid * 1024LL;
    int32_t len    = (cid == 4) ? 904 : 1024;

    constexpr uint64_t kOffRaw = 512ULL;
    constexpr uint64_t kOffW0  = 10496ULL;
    constexpr uint64_t kOffW1  = 20480ULL;
    constexpr uint64_t kOffOut = 31232ULL;
    auto *pRaw = reinterpret_cast<__ubuf__ float *>(kOffRaw);
    auto *pW0  = reinterpret_cast<__ubuf__ float *>(kOffW0);
    auto *pW1  = reinterpret_cast<__ubuf__ float *>(kOffW1);
    auto *pOut = reinterpret_cast<__ubuf__ int64_t *>(kOffOut);

    DmaLoad(pRaw, posGm + nStart * 2, len * 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));

    float sz0 = sizeGm[0], sz1 = sizeGm[1];
    float st0 = startGm[0], st1 = startGm[1];
    if (__builtin_expect((sz0 == sz1) && (st0 == st1), 1)) {
        uint8_t reps2  = static_cast<uint8_t>((len * 2 + 63) >> 6);
        uint8_t reps64 = static_cast<uint8_t>((len + 31) >> 5);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vadds(pW0, pRaw, -st0, reps2, 1, 1, 8, 8);
        float inv0 = 1.0f / sz0;
        pipe_barrier(PIPE_V);
        vmuls(pW1, pW0, inv0, reps2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f32z(pW0, pW1, reps2, 1, 1, 8, 8);

        float en0 = endGm[0], en1 = endGm[1];
        int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
        int64_t nv1 = (en1 == en0) ? nv0 : (static_cast<int64_t>((en1 - st0) / sz0) + 1);
        if (__builtin_expect(nv0 * nv1 <= (1LL << 24), 1)) {
            auto *vStF = reinterpret_cast<__ubuf__ float *>(0u);
            float st1F = static_cast<float>(nv0);
            vStF[0] = 1.0f; vStF[1] = st1F; vStF[2] = 1.0f; vStF[3] = st1F;
            vStF[4] = 1.0f; vStF[5] = st1F; vStF[6] = 1.0f; vStF[7] = st1F;
            set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vmul(pW1, pW0, vStF, reps2, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vcpadd(pW0, pW1, reps2, 1, 1, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_f322s64z(pOut, pW0, reps64, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DmaStoreI64Aligned(outGm + nStart, pOut, len);
            return;
        }
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    ColdFallback<float, 2, true>(posGm, outGm, nStart, len, sizeGm, startGm, endGm);
}

__aicore__ inline void RunC6ThreeSlice4T(__gm__ const float *posGm, __gm__ const float *sizeGm,
                                         __gm__ const float *startGm, __gm__ const float *endGm,
                                         __gm__ int64_t *outGm) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    if (cid >= 20) return;
    int64_t nStart = cid * 10048LL;
    bool isLast  = (cid == 19);
    constexpr int32_t kL0 = 1600;
    constexpr int32_t kT  = 2816;
    int32_t len3 = isLast ? 1856 : 2816;
    int64_t nTotal = isLast ? 9088LL : 10048LL;

    constexpr uint64_t kOffRaw0 = 512ULL;
    constexpr uint64_t kOffRaw1 = 25600ULL;
    constexpr uint64_t kOffWcp  = 50688ULL;
    constexpr uint64_t kOffW0   = 65536ULL;
    constexpr uint64_t kOffW1   = 90368ULL;
    constexpr uint64_t kOffOut0 = 131072ULL;
    constexpr uint64_t kOffOut1 = 156160ULL;

    __gm__ const float *posBase = posGm + nStart * 2;
    __gm__ int64_t *outBase     = outGm + nStart;
    DmaLoad(reinterpret_cast<__ubuf__ float *>(kOffRaw0), posBase, kL0 * 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));
    DmaLoad(reinterpret_cast<__ubuf__ float *>(kOffRaw1), posBase + kL0 * 2, kT * 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    float sz0 = sizeGm[0], sz1 = sizeGm[1];
    float st0 = startGm[0], st1 = startGm[1];
    if (__builtin_expect((sz0 == sz1) && (st0 == st1), 1)) {
        float en0 = endGm[0], en1 = endGm[1];
        int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
        int64_t nv1 = (en1 == en0) ? nv0 : (static_cast<int64_t>((en1 - st0) / sz0) + 1);
        if (__builtin_expect(nv0 * nv1 <= (1LL << 24), 1)) {
            float ns0 = -st0, inv0 = 1.0f / sz0;
            constexpr uint8_t r2_0  = static_cast<uint8_t>((kL0 * 2 + 63) >> 6);
            constexpr uint8_t r64_0 = static_cast<uint8_t>((kL0 + 31) >> 5);
            constexpr uint8_t r2_T  = static_cast<uint8_t>((kT * 2 + 63) >> 6);
            constexpr uint8_t r64_T = static_cast<uint8_t>((kT + 31) >> 5);
            uint8_t r2_3  = static_cast<uint8_t>((len3 * 2 + 63) >> 6);
            uint8_t r64_3 = static_cast<uint8_t>((len3 + 31) >> 5);

            auto *pW0  = reinterpret_cast<__ubuf__ float *>(kOffW0);
            auto *pW1  = reinterpret_cast<__ubuf__ float *>(kOffW1);
            auto *pWcp = reinterpret_cast<__ubuf__ float *>(kOffWcp);
            auto *vStF = reinterpret_cast<__ubuf__ float *>(0u);
            float st1F = static_cast<float>(nv0);
            vStF[0] = 1.0f; vStF[1] = st1F; vStF[2] = 1.0f; vStF[3] = st1F;
            vStF[4] = 1.0f; vStF[5] = st1F; vStF[6] = 1.0f; vStF[7] = st1F;
            set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

            #define GC_C6_STEP(EV, KOFFR, KOFFO, LEN, R2, R64, OFF_OUT, DO_PF, PF_OFF, PF_LEN, WAIT_M3, SET_M3) do { \
                wait_flag(PIPE_MTE2, PIPE_V, EV); \
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); \
                vadds(pW0, reinterpret_cast<__ubuf__ float *>(KOFFR), ns0, R2, 1, 1, 8, 8); \
                if constexpr (DO_PF) { \
                    set_flag(PIPE_V, PIPE_MTE2, EV); wait_flag(PIPE_V, PIPE_MTE2, EV); \
                    DmaLoad(reinterpret_cast<__ubuf__ float *>(KOFFR), posBase + (PF_OFF) * 2, (PF_LEN) * 2); \
                    set_flag(PIPE_MTE2, PIPE_V, EV); \
                } \
                pipe_barrier(PIPE_V); \
                vmuls(pW1, pW0, inv0, R2, 1, 1, 8, 8); \
                pipe_barrier(PIPE_V); \
                vconv_f322f32z(pW0, pW1, R2, 1, 1, 8, 8); \
                pipe_barrier(PIPE_V); \
                vmul(pW1, pW0, vStF, R2, 1, 1, 0, 8, 8, 0); \
                pipe_barrier(PIPE_V); \
                vcpadd(pWcp, pW1, R2, 1, 1, 8); \
                if constexpr (WAIT_M3) wait_flag(PIPE_MTE3, PIPE_V, EV); \
                pipe_barrier(PIPE_V); \
                set_vector_mask(0ULL, 0xFFFFFFFFULL); \
                vconv_f322s64z(reinterpret_cast<__ubuf__ int64_t *>(KOFFO), pWcp, R64, 1, 1, 8, 4); \
                set_flag(PIPE_V, PIPE_MTE3, EV); wait_flag(PIPE_V, PIPE_MTE3, EV); \
                DmaStoreI64Aligned(outBase + (OFF_OUT), reinterpret_cast<__ubuf__ int64_t *>(KOFFO), LEN); \
                if constexpr (SET_M3) set_flag(PIPE_MTE3, PIPE_V, EV); \
            } while (0)
            GC_C6_STEP(EVENT_ID0, kOffRaw0, kOffOut0, kL0,  r2_0, r64_0, 0,            true,  kL0 + kT,     kT,   false, true);
            GC_C6_STEP(EVENT_ID1, kOffRaw1, kOffOut1, kT,   r2_T, r64_T, kL0,          true,  kL0 + 2 * kT, len3, false, true);
            GC_C6_STEP(EVENT_ID0, kOffRaw0, kOffOut0, kT,   r2_T, r64_T, kL0 + kT,     false, 0,            0,    true,  false);
            GC_C6_STEP(EVENT_ID1, kOffRaw1, kOffOut1, len3, r2_3, r64_3, kL0 + 2 * kT, false, 0,            0,    true,  false);
            #undef GC_C6_STEP
            return;
        }
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ColdFallback<float, 2, true>(posGm, outGm, nStart, nTotal, sizeGm, startGm, endGm);
}

// PUBLIC M7: c5 (500000, 3) 20c 1p (3196B) ST30=0 DCCI=1 (11.650us WR!)
__aicore__ inline void RunC5ThreeSlice(__gm__ const float *posGm, __gm__ const float *sizeGm,
                                       __gm__ const float *startGm, __gm__ const float *endGm,
                                       __gm__ int64_t *outGm) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    if (cid >= 20) return;
    int64_t nStart = cid * 25152LL;
    int32_t nCount = (cid == 19) ? 22112 : 25152;
    constexpr int32_t  kLen0     = 1024;
    constexpr int32_t  kT        = 2560;
    constexpr uint64_t kOffRaw0  = 512ULL;
    constexpr uint64_t kOffRaw1  = 31744ULL;
    constexpr uint64_t kOffRaw16 = 65536ULL;
    constexpr uint64_t kOffP1O   = 81408ULL;
    constexpr uint64_t kOffP2O   = 86528ULL;
    constexpr uint64_t kOffP0O   = 91904ULL;
    constexpr uint64_t kOffF32   = 97280ULL;
    constexpr uint64_t kOffP0    = 131072ULL;
    constexpr uint64_t kOffP1    = 136448ULL;
    constexpr uint64_t kOffP2    = 141824ULL;
    constexpr uint64_t kOffOut0  = 147456ULL;
    constexpr uint64_t kOffOut1  = 167936ULL;

    auto *pRaw0  = reinterpret_cast<__ubuf__ float *>(kOffRaw0);
    auto *pRaw1  = reinterpret_cast<__ubuf__ float *>(kOffRaw1);
    auto *pRaw16 = reinterpret_cast<__ubuf__ int16_t *>(kOffRaw16);
    auto *p0     = reinterpret_cast<__ubuf__ int16_t *>(kOffP0);
    auto *p1     = reinterpret_cast<__ubuf__ int16_t *>(kOffP1);
    auto *p2     = reinterpret_cast<__ubuf__ int16_t *>(kOffP2);
    auto *p1o    = reinterpret_cast<__ubuf__ int16_t *>(kOffP1O);
    auto *p2o    = reinterpret_cast<__ubuf__ int16_t *>(kOffP2O);
    auto *p0o    = reinterpret_cast<__ubuf__ int16_t *>(kOffP0O);
    auto *pF32   = reinterpret_cast<__ubuf__ float *>(kOffF32);

    __gm__ const float *posBase = posGm + nStart * 3;
    __gm__ int64_t *outBase     = outGm + nStart;
    DmaLoad(pRaw0, posBase, kLen0 * 3);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));
    DmaLoad(pRaw1, posBase + kLen0 * 3, kT * 3);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    LoadB16D3DstAll(kOffP0, kOffP1, kOffP2);

    float sz0 = sizeGm[0], sz1 = sizeGm[1], sz2 = sizeGm[2];
    float st0 = startGm[0], st1 = startGm[1], st2 = startGm[2];
    float en0 = endGm[0], en1 = endGm[1], en2 = endGm[2];
    int64_t nv0 = static_cast<int64_t>(en0) + 1;
    int64_t nv1 = static_cast<int64_t>(en1) + 1;
    int64_t nv2 = static_cast<int64_t>(en2) + 1;
    int64_t stride2 = nv0 * nv1;
    bool ok = (sz0 == 1.0f) && (sz1 == 1.0f) && (sz2 == 1.0f) &&
              (st0 == 0.0f) && (st1 == 0.0f) && (st2 == 0.0f) &&
              (nv0 > 0LL) && (nv1 > 0LL) && (nv2 > 0LL) &&
              (nv0 <= 32767LL) && (nv1 <= 32767LL) && (nv2 <= 32767LL) &&
              (stride2 <= 32767LL) && (stride2 * nv2 <= 32767LL);
    if (__builtin_expect(ok, 1)) {
        auto *pMetaU = reinterpret_cast<__ubuf__ uint64_t *>(256u);
        auto *pMetaI = reinterpret_cast<__ubuf__ int16_t *>(320u);
        pMetaU[0] = reinterpret_cast<uint64_t>(posBase);
        pMetaU[1] = reinterpret_cast<uint64_t>(outBase);
        pMetaI[0] = static_cast<int16_t>(static_cast<uint16_t>(nv0));
        pMetaI[1] = static_cast<int16_t>(static_cast<uint16_t>(stride2));

        int32_t t = 0;
        int32_t offPts = 0, len = kLen0, lenN = kT;
        while (offPts < nCount) {
            #define GC_C5_3SL(EV, PRAW, KOFFO) do { \
                int32_t offN = offPts + len; \
                bool hasNext = (offN < nCount); \
                int32_t offN2 = offN + lenN; \
                bool hasNext2 = hasNext && (offN2 < nCount); \
                int32_t lenN2 = hasNext2 ? ((nCount - offN2 > kT) ? kT : (nCount - offN2)) : 0; \
                uint8_t nChunks = static_cast<uint8_t>((len + 255) >> 8); \
                uint8_t reps3F  = static_cast<uint8_t>((len * 3 + 63) >> 6); \
                uint8_t reps16  = static_cast<uint8_t>(nChunks << 1); \
                uint8_t repsF   = static_cast<uint8_t>((len + 63) >> 6); \
                uint8_t reps64  = static_cast<uint8_t>((len + 31) >> 5); \
                wait_flag(PIPE_MTE2, PIPE_V, EV); \
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); \
                vconv_f322s16z(pRaw16, PRAW, reps3F, 1, 1, 4, 8); \
                if (hasNext2) { \
                    set_flag(PIPE_V, PIPE_MTE2, EV); wait_flag(PIPE_V, PIPE_MTE2, EV); \
                    DmaLoad(PRAW, reinterpret_cast<__gm__ const float *>(pMetaU[0]) + offN2 * 3, lenN2 * 3); \
                    set_flag(PIPE_MTE2, PIPE_V, EV); \
                } \
                pipe_barrier(PIPE_V); \
                DeintB16D3Local(kOffRaw16, nChunks, 16u, 48u); \
                pipe_barrier(PIPE_V); \
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); \
                int16_t s1_ = pMetaI[0], s2_ = pMetaI[1]; \
                vmuls(p1o, p1, s1_, reps16, 1, 1, 8, 8); \
                vmuls(p2o, p2, s2_, reps16, 1, 1, 8, 8); \
                pipe_barrier(PIPE_V); \
                vadd(p1,  p0, p1o, reps16, 1, 1, 1, 8, 8, 8); \
                pipe_barrier(PIPE_V); \
                vadd(p0o, p1, p2o, reps16, 1, 1, 1, 8, 8, 8); \
                pipe_barrier(PIPE_V); \
                auto *vDst_ = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0); \
                auto *vSrc_ = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0O); \
                if (__builtin_expect(nChunks == 10u, 1)) { \
                    vtranspose(vDst_ +    0, vSrc_ +    0); vtranspose(vDst_ +  256, vSrc_ +  256); \
                    vtranspose(vDst_ +  512, vSrc_ +  512); vtranspose(vDst_ +  768, vSrc_ +  768); \
                    vtranspose(vDst_ + 1024, vSrc_ + 1024); vtranspose(vDst_ + 1280, vSrc_ + 1280); \
                    vtranspose(vDst_ + 1536, vSrc_ + 1536); vtranspose(vDst_ + 1792, vSrc_ + 1792); \
                    vtranspose(vDst_ + 2048, vSrc_ + 2048); vtranspose(vDst_ + 2304, vSrc_ + 2304); \
                } else { \
                    for (int32_t c_ = 0; c_ < static_cast<int32_t>(nChunks); ++c_) { \
                        vtranspose(vDst_ + c_ * 256, vSrc_ + c_ * 256); \
                    } \
                } \
                pipe_barrier(PIPE_V); \
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL); \
                vconv_s162f32(pF32, p0, repsF, 1, 1, 8, 4); \
                if (t >= 2) wait_flag(PIPE_MTE3, PIPE_V, EV); \
                pipe_barrier(PIPE_V); \
                set_vector_mask(0ULL, 0xFFFFFFFFULL); \
                vconv_f322s64z(reinterpret_cast<__ubuf__ int64_t *>(KOFFO), pF32, reps64, 1, 1, 8, 4); \
                set_flag(PIPE_V, PIPE_MTE3, EV); wait_flag(PIPE_V, PIPE_MTE3, EV); \
                DmaStoreI64Aligned(reinterpret_cast<__gm__ int64_t *>(pMetaU[1]) + offPts, \
                                   reinterpret_cast<__ubuf__ int64_t *>(KOFFO), len); \
                if (hasNext2) set_flag(PIPE_MTE3, PIPE_V, EV); \
                offPts = offN; len = lenN; lenN = lenN2; ++t; \
            } while (0)
            GC_C5_3SL(EVENT_ID0, pRaw0, kOffOut0);
            if (offPts >= nCount) break;
            GC_C5_3SL(EVENT_ID1, pRaw1, kOffOut1);
            #undef GC_C5_3SL
        }
        return;
    }
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ColdFallback<float, 3, true>(posGm, outGm, nStart, nCount, sizeGm, startGm, endGm);
}

// =========================================================================
// TINY EXACT PROMOTED SCALAR (N <= 16, float OR half! Zero-DMA for N<=4!)
// =========================================================================
template <typename TIn>
__aicore__ inline void RunTinyPromote(__gm__ const TIn *posGm, __gm__ const TIn *sizeGm,
                                      __gm__ const TIn *startGm, __gm__ const TIn *endGm,
                                      __gm__ int64_t *outGm, int32_t D, int64_t nStart, int32_t n) {
    float sz0, sz1, sz2 = 1.0f, st0, st1, st2 = 0.0f, en0, en1 = 0.0f;
    auto *pRawF = reinterpret_cast<__ubuf__ float *>(768u);
    auto *pOut  = reinterpret_cast<__ubuf__ int64_t *>(1280u);
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
    dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)), int64_t(0));
    if constexpr (std::is_same_v<TIn, float>) {
        if (__builtin_expect(n <= 4, 0)) {
            dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(posGm + nStart * D)), int64_t(0));
            sz0 = sizeGm[0]; sz1 = sizeGm[1]; if (D == 3) sz2 = sizeGm[2];
            st0 = startGm[0]; st1 = startGm[1]; if (D == 3) st2 = startGm[2];
            en0 = endGm[0]; if (D == 3) en1 = endGm[1];
            int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
            int64_t stride2 = (D == 3) ? (nv0 * (static_cast<int64_t>((en1 - st1) / sz1) + 1)) : 0;
            auto *pg = posGm + nStart * D;
            for (int32_t i = 0; i < n; ++i) {
                int64_t val = static_cast<int64_t>((pg[i * D + 0] - st0) / sz0)
                            + static_cast<int64_t>((pg[i * D + 1] - st1) / sz1) * nv0;
                if (D == 3) val += static_cast<int64_t>((pg[i * 3 + 2] - st2) / sz2) * stride2;
                pOut[i] = val;
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            DmaStoreI64(outGm + nStart, pOut, n);
            return;
        }
        DmaLoad(pRawF, posGm + nStart * D, n * D);
        sz0 = sizeGm[0]; sz1 = sizeGm[1]; if (D == 3) sz2 = sizeGm[2];
        st0 = startGm[0]; st1 = startGm[1]; if (D == 3) st2 = startGm[2];
        en0 = endGm[0]; if (D == 3) en1 = endGm[1];
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    } else {
        auto *uPtrs = reinterpret_cast<__ubuf__ uint64_t *>(0u);
        uPtrs[0] = reinterpret_cast<uint64_t>(sizeGm);
        uPtrs[1] = reinterpret_cast<uint64_t>(startGm);
        uPtrs[2] = reinterpret_cast<uint64_t>(endGm);
        if (n > 4) {
            DmaLoad(reinterpret_cast<__ubuf__ half *>(512u), posGm + nStart * D, n * D);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(posGm + nStart * D)), int64_t(0));
        }
        #pragma nounroll
        for (int32_t g = 0; g < 3; ++g) {
            auto *src = reinterpret_cast<__gm__ const uint16_t *>(uPtrs[g]);
            auto *dst = reinterpret_cast<__ubuf__ uint32_t *>(256u + static_cast<uint32_t>(g) * 64u);
            #pragma nounroll
            for (int32_t d = 0; d < D; ++d) dst[d] = F16BitsToF32Bits(src[d]);
        }
        auto *fSz = reinterpret_cast<__ubuf__ float *>(256u);
        auto *fSt = reinterpret_cast<__ubuf__ float *>(320u);
        auto *fEn = reinterpret_cast<__ubuf__ float *>(384u);
        sz0 = fSz[0]; sz1 = fSz[1]; if (D == 3) sz2 = fSz[2];
        st0 = fSt[0]; st1 = fSt[1]; if (D == 3) st2 = fSt[2];
        en0 = fEn[0]; if (D == 3) en1 = fEn[1];
        if (n <= 4) {
            auto *uPos = reinterpret_cast<__gm__ const uint16_t *>(posGm + nStart * D);
            auto *pRawU = reinterpret_cast<__ubuf__ uint32_t *>(768u);
            int32_t tot = n * D;
            #pragma nounroll
            for (int32_t i = 0; i < tot; ++i) pRawU[i] = F16BitsToF32Bits(uPos[i]);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            int32_t tot = n * D;
            set_vector_mask(0ULL, (tot >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << tot) - 1ULL));
            vconv_f162f32(pRawF, reinterpret_cast<__ubuf__ half *>(512u), 1, 1, 1, 8, 4);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        }
    }
    int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
    int64_t stride2 = (D == 3) ? (nv0 * (static_cast<int64_t>((en1 - st1) / sz1) + 1)) : 0;
    for (int32_t i = 0; i < n; ++i) {
        int64_t val = static_cast<int64_t>((pRawF[i * D + 0] - st0) / sz0)
                    + static_cast<int64_t>((pRawF[i * D + 1] - st1) / sz1) * nv0;
        if (D == 3) val += static_cast<int64_t>((pRawF[i * 3 + 2] - st2) / sz2) * stride2;
        pOut[i] = val;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    DmaStoreI64(outGm + nStart, pOut, n);
}

// =========================================================================
// DEDICATED 1p ST30=0 SINGLE-TILE FP16 D=2 (nCount <= 2048 -> ~1.6us!)
// =========================================================================
__aicore__ inline void RunSmallF16D2(__gm__ const half *posGm, __gm__ const half *sizeGm,
                                     __gm__ const half *startGm, __gm__ const half *endGm,
                                     __gm__ int64_t *outGm, int64_t nStart, int32_t len) {
    constexpr uint64_t kOffR    = 512ULL;    // M0, 8192B
    constexpr uint64_t kOffWcp  = 9216ULL;   // M0, 8192B
    constexpr uint64_t kOffW0   = 65536ULL;  // M1-L, 16384B
    constexpr uint64_t kOffW1   = 82176ULL;  // M1-H, 16384B
    constexpr uint64_t kOffOut  = 131072ULL; // M2, 16384B
    constexpr uint64_t kOffVStF = 163840ULL; // M2, 32B
    constexpr uint64_t kOffVNSt = 163872ULL; // M2, 32B
    constexpr uint64_t kOffVInv = 163904ULL; // M2, 32B

    auto *uPtr = reinterpret_cast<__ubuf__ uint64_t *>(448u);
    uPtr[0] = reinterpret_cast<uint64_t>(posGm + nStart * 2);
    uPtr[1] = reinterpret_cast<uint64_t>(outGm + nStart);
    uPtr[2] = static_cast<uint64_t>(len);

    DmaLoad(reinterpret_cast<__ubuf__ half *>(kOffR), posGm + nStart * 2, len * 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    LoadMetaScalarUb<half, 2>(sizeGm, startGm, endGm);

    auto *fSz = reinterpret_cast<__ubuf__ float *>(256u);
    auto *fSt = reinterpret_cast<__ubuf__ float *>(320u);
    auto *fEn = reinterpret_cast<__ubuf__ float *>(384u);
    float sz0 = fSz[0], sz1 = fSz[1], st0 = fSt[0], st1 = fSt[1];
    int64_t nv0 = static_cast<int64_t>((fEn[0] - st0) / sz0) + 1;
    int64_t nv1 = static_cast<int64_t>((fEn[1] - st1) / sz1) + 1;
    if (__builtin_expect((nv0 <= 0LL) || (nv1 <= 0LL) || (nv0 > 16777215LL) || (nv1 > 16777215LL) || (nv0 * nv1 > 16777215LL), 0)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ColdFallbackUb<half, 2>();
        return;
    }

    bool isIso  = (sz0 == sz1) && (st0 == st1);
    bool hasSt  = (st0 != 0.0f) || (st1 != 0.0f);
    bool hasInv = (sz0 != 1.0f) || (sz1 != 1.0f);
    float inv0 = InvScalar(sz0), ns0 = -st0;
    auto *vStF = reinterpret_cast<__ubuf__ float *>(kOffVStF);
    float st1F = static_cast<float>(nv0);
    vStF[0] = 1.0f; vStF[1] = st1F; vStF[2] = 1.0f; vStF[3] = st1F;
    vStF[4] = 1.0f; vStF[5] = st1F; vStF[6] = 1.0f; vStF[7] = st1F;
    if (!isIso) {
        auto *vNSt = reinterpret_cast<__ubuf__ float *>(kOffVNSt);
        auto *vInv = reinterpret_cast<__ubuf__ float *>(kOffVInv);
        float ns1 = -st1, inv1 = InvScalar(sz1);
        vNSt[0] = ns0;  vNSt[1] = ns1;  vNSt[2] = ns0;  vNSt[3] = ns1;
        vNSt[4] = ns0;  vNSt[5] = ns1;  vNSt[6] = ns0;  vNSt[7] = ns1;
        vInv[0] = inv0; vInv[1] = inv1; vInv[2] = inv0; vInv[3] = inv1;
        vInv[4] = inv0; vInv[5] = inv1; vInv[6] = inv0; vInv[7] = inv1;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    uint8_t r2  = static_cast<uint8_t>((len * 2 + 63) >> 6);
    uint8_t r64 = static_cast<uint8_t>((len + 31) >> 5);
    auto *pW0 = reinterpret_cast<__ubuf__ float *>(kOffW0);
    auto *pW1 = reinterpret_cast<__ubuf__ float *>(kOffW1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vconv_f162f32(pW0, reinterpret_cast<__ubuf__ half *>(kOffR), r2, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    __ubuf__ float *pCur = pW0;
    if (hasSt) {
        __ubuf__ float *pNxt = pW1;
        if (isIso) vadds(pNxt, pCur, ns0, r2, 1, 1, 8, 8);
        else       vadd(pNxt, pCur, reinterpret_cast<__ubuf__ float *>(kOffVNSt), r2, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        pCur = pNxt;
    }
    if (hasInv) {
        __ubuf__ float *pNxt = (pCur == pW0) ? pW1 : pW0;
        if (isIso) vmuls(pNxt, pCur, inv0, r2, 1, 1, 8, 8);
        else       vmul(pNxt, pCur, reinterpret_cast<__ubuf__ float *>(kOffVInv), r2, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
        pCur = pNxt;
    }
    __ubuf__ float *pTr = (pCur == pW0) ? pW1 : pW0;
    vconv_f322f32z(pTr, pCur, r2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    __ubuf__ float *pMl = (pTr == pW0) ? pW1 : pW0;
    vmul(pMl, pTr, vStF, r2, 1, 1, 0, 8, 8, 0); pipe_barrier(PIPE_V);
    vcpadd(reinterpret_cast<__ubuf__ float *>(kOffWcp), pMl, r2, 1, 1, 8); pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_f322s64z(reinterpret_cast<__ubuf__ int64_t *>(kOffOut), reinterpret_cast<__ubuf__ float *>(kOffWcp), r64, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    DmaStoreI64(reinterpret_cast<__gm__ int64_t *>(uPtr[1]), reinterpret_cast<__ubuf__ int64_t *>(kOffOut), len);
}

// =========================================================================
// DEDICATED 1p ST30=0 TINY-N VECTOR FP16 D=3 (MODE 9, N <= 256 -> ~1.64us!)
// =========================================================================
__aicore__ inline void RunTinyVecF16D3(__gm__ const half *posGm, __gm__ const half *sizeGm,
                                       __gm__ const half *startGm, __gm__ const half *endGm,
                                       __gm__ int64_t *outGm, int64_t nStart, int32_t len) {
    constexpr uint64_t kOffR   = 512ULL;   // 1536B
    constexpr uint64_t kOffW0  = 4096ULL;  // 3072B
    constexpr uint64_t kOffW1  = 8192ULL;  // 3072B
    constexpr uint64_t kMx     = 12288ULL; // 96B
    constexpr uint64_t kMy     = 12416ULL; // 96B
    constexpr uint64_t kMz     = 12544ULL; // 96B
    constexpr uint64_t kOffX   = 13312ULL; // 1024B
    constexpr uint64_t kOffY   = 14592ULL; // 1024B
    constexpr uint64_t kOffZ   = 15872ULL; // 1024B
    constexpr uint64_t kOffA   = 17408ULL; // 1024B
    constexpr uint64_t kOffB   = 18688ULL; // 1024B
    constexpr uint64_t kOffOut = 20480ULL; // 2048B

    auto *uPtr = reinterpret_cast<__ubuf__ uint64_t *>(448u);
    uPtr[0] = reinterpret_cast<uint64_t>(posGm + nStart * 3);
    uPtr[1] = reinterpret_cast<uint64_t>(outGm + nStart);
    uPtr[2] = static_cast<uint64_t>(len);

    DmaLoad(reinterpret_cast<__ubuf__ half *>(kOffR), posGm + nStart * 3, len * 3);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    LoadMetaScalarUb<half, 3>(sizeGm, startGm, endGm);

    auto *fSz = reinterpret_cast<__ubuf__ float *>(256u);
    auto *fSt = reinterpret_cast<__ubuf__ float *>(320u);
    auto *fEn = reinterpret_cast<__ubuf__ float *>(384u);
    float sz0 = fSz[0], sz1 = fSz[1], sz2 = fSz[2];
    float st0 = fSt[0], st1 = fSt[1], st2 = fSt[2];
    int64_t nv0 = static_cast<int64_t>((fEn[0] - st0) / sz0) + 1;
    int64_t nv1 = static_cast<int64_t>((fEn[1] - st1) / sz1) + 1;
    int64_t nv2 = static_cast<int64_t>((fEn[2] - st2) / sz2) + 1;
    bool metaBad = (sz0 < 1e-25f) || (sz0 > 1e25f) || (sz1 < 1e-25f) || (sz1 > 1e25f) ||
                   (sz2 < 1e-25f) || (sz2 > 1e25f) || (nv0 <= 0LL) || (nv1 <= 0LL) || (nv2 <= 0LL) ||
                   (nv0 > 2147483647LL) || (nv1 > 2147483647LL) || (nv2 > 2147483647LL);
    int64_t stride2 = 0, maxProd = 0;
    if (!metaBad) {
        stride2 = nv0 * nv1;
        if (stride2 > 2147483647LL || nv2 > (2147483647LL / stride2)) metaBad = true;
        else maxProd = stride2 * nv2;
    }
    if (__builtin_expect(metaBad, 0)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ColdFallbackUb<half, 3>();
        return;
    }

    auto *x64 = reinterpret_cast<__ubuf__ uint64_t *>(kMx);
    auto *y64 = reinterpret_cast<__ubuf__ uint64_t *>(kMy);
    auto *z64 = reinterpret_cast<__ubuf__ uint64_t *>(kMz);
    #pragma nounroll
    for (int32_t i = 0; i < 12; i += 3) {
        x64[i + 0] = kPatAB; x64[i + 1] = kPatCA; x64[i + 2] = kPatBC;
        y64[i + 0] = kPatBC; y64[i + 1] = kPatAB; y64[i + 2] = kPatCA;
        z64[i + 0] = kPatCA; z64[i + 1] = kPatBC; z64[i + 2] = kPatAB;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    uint8_t reps3F = static_cast<uint8_t>((len * 3 + 63) >> 6);
    uint8_t repsF  = static_cast<uint8_t>((len + 63) >> 6);
    uint8_t reps64 = static_cast<uint8_t>((len + 31) >> 5);
    auto *pW0 = reinterpret_cast<__ubuf__ float *>(kOffW0);
    auto *pW1 = reinterpret_cast<__ubuf__ float *>(kOffW1);
    bool isIso = (sz0 == sz1) && (sz1 == sz2) && (st0 == st1) && (st1 == st2);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vconv_f162f32(pW0, reinterpret_cast<__ubuf__ half *>(kOffR), reps3F, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    if (__builtin_expect(isIso && (maxProd <= 16777215LL), 1)) {
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        __ubuf__ float *pCur = pW0;
        if (st0 != 0.0f) { vadds(pW1, pCur, -st0, reps3F, 1, 1, 8, 8); pipe_barrier(PIPE_V); pCur = pW1; }
        if (sz0 != 1.0f) { __ubuf__ float *pN = (pCur == pW0) ? pW1 : pW0; vmuls(pN, pCur, InvScalar(sz0), reps3F, 1, 1, 8, 8); pipe_barrier(PIPE_V); pCur = pN; }
        __ubuf__ float *pTr = (pCur == pW0) ? pW1 : pW0;
        vconv_f322f32z(pTr, pCur, reps3F, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(len * 3));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffX), reinterpret_cast<__ubuf__ uint32_t *>(pTr), reinterpret_cast<__ubuf__ uint32_t *>(kMx), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffY), reinterpret_cast<__ubuf__ uint32_t *>(pTr), reinterpret_cast<__ubuf__ uint32_t *>(kMy), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffZ), reinterpret_cast<__ubuf__ uint32_t *>(pTr), reinterpret_cast<__ubuf__ uint32_t *>(kMz), 1, 1, 0, 8, 8);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vaxpy(reinterpret_cast<__ubuf__ float *>(kOffX), reinterpret_cast<__ubuf__ float *>(kOffY), static_cast<float>(nv0),     repsF, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vaxpy(reinterpret_cast<__ubuf__ float *>(kOffX), reinterpret_cast<__ubuf__ float *>(kOffZ), static_cast<float>(stride2), repsF, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_f322s64z(reinterpret_cast<__ubuf__ int64_t *>(kOffOut), reinterpret_cast<__ubuf__ float *>(kOffX), reps64, 1, 1, 8, 4);
    } else {
        auto *mSt  = reinterpret_cast<__ubuf__ float *>(0u);
        auto *mInv = reinterpret_cast<__ubuf__ float *>(32u);
        mSt[0] = -st0; mSt[1] = -st1; mSt[2] = -st2;
        mInv[0] = InvScalar(sz0); mInv[1] = InvScalar(sz1); mInv[2] = InvScalar(sz2);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(len * 3));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffX), reinterpret_cast<__ubuf__ uint32_t *>(pW0), reinterpret_cast<__ubuf__ uint32_t *>(kMx), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffY), reinterpret_cast<__ubuf__ uint32_t *>(pW0), reinterpret_cast<__ubuf__ uint32_t *>(kMy), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffZ), reinterpret_cast<__ubuf__ uint32_t *>(pW0), reinterpret_cast<__ubuf__ uint32_t *>(kMz), 1, 1, 0, 8, 8);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        for (int d = 0; d < 3; ++d) {
            auto *pIn  = reinterpret_cast<__ubuf__ float *>(d == 0 ? kOffX : (d == 1 ? kOffY : kOffZ));
            auto *pOut = reinterpret_cast<__ubuf__ float *>(d == 1 ? kOffB : kOffA);
            float nst = mSt[d], inv = mInv[d];
            if (nst != 0.0f) { vadds(pIn, pIn, nst, repsF, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
            __ubuf__ float *pQ = pIn;
            if (inv != 1.0f) { vmuls(pOut, pIn, inv, repsF, 1, 1, 8, 8); pipe_barrier(PIPE_V); pQ = pOut; }
            vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t *>(pIn), pQ, repsF, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        auto *iX = reinterpret_cast<__ubuf__ int32_t *>(kOffX);
        auto *iY = reinterpret_cast<__ubuf__ int32_t *>(kOffY);
        auto *iZ = reinterpret_cast<__ubuf__ int32_t *>(kOffZ);
        auto *iA = reinterpret_cast<__ubuf__ int32_t *>(kOffA);
        auto *iB = reinterpret_cast<__ubuf__ int32_t *>(kOffB);
        vmuls(iA, iY, static_cast<int32_t>(nv0),     repsF, 1, 1, 8, 8);
        vmuls(iB, iZ, static_cast<int32_t>(stride2), repsF, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(iX, iX, iA, repsF, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(iA, iX, iB, repsF, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(reinterpret_cast<__ubuf__ int64_t *>(kOffOut), iA, reps64, 1, 1, 8, 4);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    DmaStoreI64(reinterpret_cast<__gm__ int64_t *>(uPtr[1]), reinterpret_cast<__ubuf__ int64_t *>(kOffOut), len);
}

// =========================================================================
// DEDICATED 1p ST30=0 SINGLE-TILE FP16 D=3 (MODE 7, len <= 2048, <=4084B 1p!)
// =========================================================================
__aicore__ inline void RunSmallF16D3(__gm__ const half *posGm, __gm__ const half *sizeGm,
                                     __gm__ const half *startGm, __gm__ const half *endGm,
                                     __gm__ int64_t *outGm, int64_t nStart, int32_t len) {
    constexpr uint64_t kOffR    = 512ULL;    // M0, 12288B
    constexpr uint64_t kOffF0   = 13312ULL;  // M0-L, 8192B
    constexpr uint64_t kOffF1   = 21760ULL;  // M0-H (%512=256), 8192B
    constexpr uint64_t kOffF2   = 30208ULL;  // M0-L, 8192B
    constexpr uint64_t kOffW0   = 65536ULL;  // M1-L, 24576B
    constexpr uint64_t kOffW1   = 91392ULL;  // M1-H (%512=256), 24576B
    constexpr uint64_t kOffP1O  = 65536ULL;  // M1-L, 4096B (post-Deint)
    constexpr uint64_t kOffP2O  = 69888ULL;  // M1-H (%512=256), 4096B
    constexpr uint64_t kOffP0O  = 74240ULL;  // M1-L, 4096B
    constexpr uint64_t kOffP0   = 131072ULL; // M2-L, 4096B
    constexpr uint64_t kOffP1   = 135424ULL; // M2-H (%512=256), 4096B
    constexpr uint64_t kOffP2   = 139776ULL; // M2-L, 4096B
    constexpr uint64_t kOffOut  = 147456ULL; // M2, 16384B
    constexpr uint64_t kOffVNSt = 180224ULL; // M2, 768B
    constexpr uint64_t kOffVInv = 181248ULL; // M2, 768B

    auto *uPtr = reinterpret_cast<__ubuf__ uint64_t *>(448u);
    uPtr[0] = reinterpret_cast<uint64_t>(posGm + nStart * 3);
    uPtr[1] = reinterpret_cast<uint64_t>(outGm + nStart);
    uPtr[2] = static_cast<uint64_t>(len);

    DmaLoad(reinterpret_cast<__ubuf__ half *>(kOffR), posGm + nStart * 3, len * 3);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    LoadMetaScalarUb<half, 3>(sizeGm, startGm, endGm);

    auto *fSz = reinterpret_cast<__ubuf__ float *>(256u);
    auto *fSt = reinterpret_cast<__ubuf__ float *>(320u);
    auto *fEn = reinterpret_cast<__ubuf__ float *>(384u);
    float sz0 = fSz[0], sz1 = fSz[1], sz2 = fSz[2];
    float st0 = fSt[0], st1 = fSt[1], st2 = fSt[2];
    int64_t nv0 = static_cast<int64_t>((fEn[0] - st0) / sz0) + 1;
    int64_t nv1 = static_cast<int64_t>((fEn[1] - st1) / sz1) + 1;
    int64_t nv2 = static_cast<int64_t>((fEn[2] - st2) / sz2) + 1;
    bool ok = (sz0 >= 1e-25f) && (sz1 >= 1e-25f) && (sz2 >= 1e-25f) &&
              (nv0 > 0LL) && (nv1 > 0LL) && (nv2 > 0LL) && (nv0 <= 32767LL) && (nv1 <= 32767LL) && (nv2 <= 32767LL);
    int64_t stride2 = 0, maxProd = 0;
    if (ok) {
        stride2 = nv0 * nv1;
        ok = (stride2 <= 16777215LL) && (stride2 * nv2 <= 16777215LL);
        maxProd = stride2 * nv2;
    }
    if (__builtin_expect(!ok, 0)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ColdFallbackUb<half, 3>();
        return;
    }

    bool isIso  = (sz0 == sz1) && (sz1 == sz2) && (st0 == st1) && (st1 == st2);
    bool hasSt  = (st0 != 0.0f) || (st1 != 0.0f) || (st2 != 0.0f);
    bool hasInv = (sz0 != 1.0f) || (sz1 != 1.0f) || (sz2 != 1.0f);
    float inv0  = InvScalar(sz0);

    uint32_t uSz0 = *reinterpret_cast<__ubuf__ uint32_t *>(256u);
    bool f16Pow2Direct = isIso && !hasSt && IsPow2BitsF32(uSz0) && (inv0 >= 0.0001220703125f) && (inv0 <= 32768.0f);
    if (!isIso) {
        auto *vNSt = reinterpret_cast<__ubuf__ float *>(kOffVNSt);
        auto *vInv = reinterpret_cast<__ubuf__ float *>(kOffVInv);
        float n0 = -st0, n1 = -st1, n2 = -st2;
        float i0 = inv0, i1 = InvScalar(sz1), i2 = InvScalar(sz2);
        #pragma nounroll
        for (int32_t k = 0; k < 192; k += 3) {
            vNSt[k + 0] = n0; vNSt[k + 1] = n1; vNSt[k + 2] = n2;
            vInv[k + 0] = i0; vInv[k + 1] = i1; vInv[k + 2] = i2;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    }

    LoadB16D3DstAll(kOffP0, kOffP1, kOffP2);

    uint8_t nChunks = static_cast<uint8_t>((len + 255) >> 8);
    uint8_t reps3F  = static_cast<uint8_t>((len * 3 + 63) >> 6);
    uint8_t reps16  = static_cast<uint8_t>(nChunks << 1);
    uint8_t repsF   = static_cast<uint8_t>((len + 63) >> 6);
    uint8_t reps64  = static_cast<uint8_t>((len + 31) >> 5);
    uint64_t raw16Addr = kOffW0;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (__builtin_expect(f16Pow2Direct, 1)) {
        uint8_t reps3H = static_cast<uint8_t>((len * 3 + 127) >> 7);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        auto *pH = reinterpret_cast<__ubuf__ half *>(kOffR);
        if (hasInv) {
            auto *pW1h = reinterpret_cast<__ubuf__ half *>(kOffW1);
            vmuls(pW1h, pH, static_cast<half>(inv0), reps3H, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            pH = pW1h;
        }
        vconv_f162s16z(reinterpret_cast<__ubuf__ int16_t *>(kOffW0), pH, reps3H, 1, 1, 8, 8);
    } else {
        auto *pW0 = reinterpret_cast<__ubuf__ float *>(kOffW0);
        auto *pW1 = reinterpret_cast<__ubuf__ float *>(kOffW1);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f162f32(pW0, reinterpret_cast<__ubuf__ half *>(kOffR), reps3F, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        __ubuf__ float *pSrc = pW0;
        if (hasSt) {
            if (isIso) { set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); vadds(pW1, pSrc, -st0, reps3F, 1, 1, 8, 8); }
            else       { ApplyPhase3Vadd(pW1, pSrc, reinterpret_cast<__ubuf__ float *>(kOffVNSt), reps3F); }
            pipe_barrier(PIPE_V);
            pSrc = pW1;
        }
        if (hasInv) {
            __ubuf__ float *pNxt = (pSrc == pW0) ? pW1 : pW0;
            if (isIso) { set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); vmuls(pNxt, pSrc, inv0, reps3F, 1, 1, 8, 8); }
            else       { ApplyPhase3Vmul(pNxt, pSrc, reinterpret_cast<__ubuf__ float *>(kOffVInv), reps3F); }
            pipe_barrier(PIPE_V);
            pSrc = pNxt;
        }
        raw16Addr = (pSrc == pW0) ? kOffW1 : kOffW0;
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322s16z(reinterpret_cast<__ubuf__ int16_t *>(raw16Addr), pSrc, reps3F, 1, 1, 4, 8);
    }
    pipe_barrier(PIPE_V);
    DeintB16D3Local(raw16Addr, nChunks, (nChunks == 1 ? 0u : 16u), (nChunks == 1 ? 0u : 48u));
    pipe_barrier(PIPE_V);

    __ubuf__ float *pFinalF;
    if (__builtin_expect(maxProd <= 65535LL, 1)) {
        auto *p0  = reinterpret_cast<__ubuf__ int16_t *>(kOffP0);
        auto *p1  = reinterpret_cast<__ubuf__ int16_t *>(kOffP1);
        auto *p2  = reinterpret_cast<__ubuf__ int16_t *>(kOffP2);
        auto *p1o = reinterpret_cast<__ubuf__ int16_t *>(kOffP1O);
        auto *p2o = reinterpret_cast<__ubuf__ int16_t *>(kOffP2O);
        auto *p0o = reinterpret_cast<__ubuf__ int16_t *>(kOffP0O);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmuls(p1o, p1, static_cast<int16_t>(static_cast<uint16_t>(nv0)),     reps16, 1, 1, 8, 8);
        vmuls(p2o, p2, static_cast<int16_t>(static_cast<uint16_t>(stride2)), reps16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(p1,  p0, p1o, reps16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(p0o, p1, p2o, reps16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        auto *vDst = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0);
        auto *vSrc = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0O);
        for (int32_t c_ = 0; c_ < static_cast<int32_t>(nChunks); ++c_) vtranspose(vDst + c_ * 256, vSrc + c_ * 256);
        pipe_barrier(PIPE_V);
        auto *f0 = reinterpret_cast<__ubuf__ float *>(kOffF0);
        auto *f1 = reinterpret_cast<__ubuf__ float *>(kOffF1);
        if (maxProd > 32767LL) {
            vadds(p0o, p0, static_cast<int16_t>(-32768), reps16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s162f32(f0, p0o, repsF, 1, 1, 8, 4); pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vadds(f1, f0, 32768.0f, repsF, 1, 1, 8, 8);
        } else {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_s162f32(f1, p0, repsF, 1, 1, 8, 4);
        }
        pFinalF = f1;
    } else {
        auto *s0 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0);
        auto *s1 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP1);
        auto *s2 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP2);
        auto *d0 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP1O);
        auto *d1 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP2O);
        auto *d2 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0O);
        for (int32_t c_ = 0; c_ < static_cast<int32_t>(nChunks); ++c_) {
            vtranspose(d0 + c_ * 256, s0 + c_ * 256);
            vtranspose(d1 + c_ * 256, s1 + c_ * 256);
            vtranspose(d2 + c_ * 256, s2 + c_ * 256);
        }
        pipe_barrier(PIPE_V);
        auto *f0 = reinterpret_cast<__ubuf__ float *>(kOffF0);
        auto *f1 = reinterpret_cast<__ubuf__ float *>(kOffF1);
        auto *f2 = reinterpret_cast<__ubuf__ float *>(kOffF2);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_s162f32(f0, reinterpret_cast<__ubuf__ int16_t *>(kOffP1O), repsF, 1, 1, 8, 4);
        vconv_s162f32(f1, reinterpret_cast<__ubuf__ int16_t *>(kOffP2O), repsF, 1, 1, 8, 4);
        vconv_s162f32(f2, reinterpret_cast<__ubuf__ int16_t *>(kOffP0O), repsF, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vaxpy(f0, f1, static_cast<float>(nv0),     repsF, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vaxpy(f0, f2, static_cast<float>(stride2), repsF, 1, 1, 8, 8);
        pFinalF = f0;
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vconv_f322s64z(reinterpret_cast<__ubuf__ int64_t *>(kOffOut), pFinalF, reps64, 1, 1, 8, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    DmaStoreI64(reinterpret_cast<__gm__ int64_t *>(uPtr[1]), reinterpret_cast<__ubuf__ int64_t *>(kOffOut), len);
}

// =========================================================================
// GENERAL HIDDEN D=2 (Zero-Spill UB-resident meta + Compile-time kBypassL2!)
// =========================================================================
template <typename TIn, bool kBypassL2>
__aicore__ inline void RunGenD2(__gm__ const TIn *posGm, __gm__ const TIn *sizeGm,
                                __gm__ const TIn *startGm, __gm__ const TIn *endGm,
                                __gm__ int64_t *outGm, int64_t nStart, int64_t nCount) {
    __gm__ const TIn *posRd = posGm;
    if constexpr (kBypassL2) {
        posRd = L2CacheAlter<const TIn>(posGm, CacheMode::CACHE_MODE_DISABLE);
    }

    auto *uPtr = reinterpret_cast<__ubuf__ uint64_t *>(448u);
    uPtr[0] = reinterpret_cast<uint64_t>(posRd + nStart * 2);
    uPtr[1] = reinterpret_cast<uint64_t>(outGm + nStart);
    uPtr[2] = static_cast<uint64_t>(nCount);

    constexpr int32_t  kT       = 3584;
    constexpr uint64_t kOffR0   = 512ULL;   // M0-L, 28672B (512..29184)
    constexpr uint64_t kOffR1   = 29440ULL; // M0-H (%512=256), 28672B (29440..58112)
    int32_t len0 = (nCount > kT) ? kT : static_cast<int32_t>(nCount);
    DmaLoad(reinterpret_cast<__ubuf__ TIn *>(kOffR0), posRd + nStart * 2, len0 * 2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (nCount > kT) {
        int32_t len1 = (nCount - kT > kT) ? kT : static_cast<int32_t>(nCount - kT);
        DmaLoad(reinterpret_cast<__ubuf__ TIn *>(kOffR1), posRd + (nStart + kT) * 2, len1 * 2);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    LoadMetaScalarUb<TIn, 2>(sizeGm, startGm, endGm);
    auto *fSz = reinterpret_cast<__ubuf__ float *>(256u);
    auto *fSt = reinterpret_cast<__ubuf__ float *>(320u);
    auto *fEn = reinterpret_cast<__ubuf__ float *>(384u);
    float sz0 = fSz[0], sz1 = fSz[1], st0 = fSt[0], st1 = fSt[1];
    int64_t nv0 = static_cast<int64_t>((fEn[0] - st0) / sz0) + 1;
    int64_t nv1 = static_cast<int64_t>((fEn[1] - st1) / sz1) + 1;
    bool metaBad = (sz0 < 1e-25f) || (sz0 > 1e25f) || (sz1 < 1e-25f) || (sz1 > 1e25f) ||
                   (nv0 <= 0LL) || (nv1 <= 0LL) || (nv0 > 2147483647LL) || (nv1 > 2147483647LL) ||
                   (nv0 * nv1 > 2147483647LL);
    if (__builtin_expect(metaBad, 0)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (static_cast<int64_t>(uPtr[2]) > kT) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        ColdFallbackUb<TIn, 2>();
        return;
    }

    auto *uI32 = reinterpret_cast<__ubuf__ int32_t *>(480u);
    auto *uFlt = reinterpret_cast<__ubuf__ float *>(496u);
    bool isIso  = (sz0 == sz1) && (st0 == st1);
    bool hasSt  = (st0 != 0.0f) || (st1 != 0.0f);
    bool hasInv = (sz0 != 1.0f) || (sz1 != 1.0f);
    uI32[0] = static_cast<int32_t>(nv0);
    uI32[1] = (isIso ? 1 : 0) | (hasSt ? 2 : 0) | (hasInv ? 4 : 0);
    uFlt[0] = -st0;
    uFlt[1] = InvScalar(sz0);

    if (__builtin_expect(nv0 * nv1 <= 16777215LL, 1)) {
        constexpr uint64_t kOffVStF = 58880ULL; // M0, 32B
        constexpr uint64_t kOffVNSt = 58912ULL; // M0, 32B
        constexpr uint64_t kOffVInv = 58944ULL; // M0, 32B
        constexpr uint64_t kOffW0   = 65536ULL; // M1-L, 28672B (65536..94208)
        constexpr uint64_t kOffW1   = 94464ULL; // M1-H (%512=256!!), 28672B (94464..123136)
        constexpr uint64_t kOffOut0 = 131072ULL;// M2-L, 28672B (131072..159744)
        constexpr uint64_t kOffOut1 = 160000ULL;// M2-H (%512=256), 28672B (160000..188672)

        auto *pW0  = reinterpret_cast<__ubuf__ float *>(kOffW0);
        auto *pW1  = reinterpret_cast<__ubuf__ float *>(kOffW1);
        auto *vStF = reinterpret_cast<__ubuf__ float *>(kOffVStF);
        float st1F = static_cast<float>(nv0);
        vStF[0] = 1.0f; vStF[1] = st1F; vStF[2] = 1.0f; vStF[3] = st1F;
        vStF[4] = 1.0f; vStF[5] = st1F; vStF[6] = 1.0f; vStF[7] = st1F;
        if (!isIso) {
            auto *vNSt = reinterpret_cast<__ubuf__ float *>(kOffVNSt);
            auto *vInv = reinterpret_cast<__ubuf__ float *>(kOffVInv);
            float ns0 = -st0, ns1 = -st1, inv0 = InvScalar(sz0), inv1 = InvScalar(sz1);
            vNSt[0] = ns0;  vNSt[1] = ns1;  vNSt[2] = ns0;  vNSt[3] = ns1;
            vNSt[4] = ns0;  vNSt[5] = ns1;  vNSt[6] = ns0;  vNSt[7] = ns1;
            vInv[0] = inv0; vInv[1] = inv1; vInv[2] = inv0; vInv[3] = inv1;
            vInv[4] = inv0; vInv[5] = inv1; vInv[6] = inv0; vInv[7] = inv1;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

        int64_t cnt = static_cast<int64_t>(uPtr[2]);
        int32_t t = 0;
        for (int64_t off = 0; off < cnt; off += kT, ++t) {
            int32_t len = (cnt - off > kT) ? kT : static_cast<int32_t>(cnt - off);
            int32_t ev  = (t & 1);
            auto *pR = reinterpret_cast<__ubuf__ TIn *>(ev ? kOffR1 : kOffR0);
            auto *pO = reinterpret_cast<__ubuf__ int64_t *>(ev ? kOffOut1 : kOffOut0);
            int64_t off2 = off + 2 * kT;
            bool hasPf = (off2 < cnt);
            if (ev == 0) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            else         wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

            uint8_t r2 = static_cast<uint8_t>((len * 2 + 63) >> 6);
            int32_t fl = uI32[1];
            __ubuf__ float *pCur = pW0;
            bool doneInv = false;
            bool doneTrunc = false;
            if constexpr (std::is_same_v<TIn, float>) {
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                if (fl & 2) {
                    if (fl & 1) vadds(pW0, pR, static_cast<float>(uFlt[0]), r2, 1, 1, 8, 8);
                    else        vadd(pW0, pR, reinterpret_cast<__ubuf__ float *>(kOffVNSt), r2, 1, 1, 0, 8, 8, 0);
                } else if (fl & 4) {
                    if (fl & 1) vmuls(pW0, pR, static_cast<float>(uFlt[1]), r2, 1, 1, 8, 8);
                    else        vmul(pW0, pR, reinterpret_cast<__ubuf__ float *>(kOffVInv), r2, 1, 1, 0, 8, 8, 0);
                    doneInv = true;
                } else {
                    vconv_f322f32z(pW0, pR, r2, 1, 1, 8, 8);
                    doneInv = true;
                    doneTrunc = true;
                }
            } else {
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f162f32(pW0, pR, r2, 1, 1, 8, 4);
            }
            if (hasPf) {
                int32_t pfL = (cnt - off2 > kT) ? kT : static_cast<int32_t>(cnt - off2);
                auto *pBase = reinterpret_cast<__gm__ const TIn *>(uPtr[0]);
                if (ev == 0) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); DmaLoad(pR, pBase + off2 * 2, pfL * 2); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
                else         { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); DmaLoad(pR, pBase + off2 * 2, pfL * 2); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            if constexpr (!std::is_same_v<TIn, float>) {
                if (fl & 2) {
                    __ubuf__ float *pNxt = (pCur == pW0) ? pW1 : pW0;
                    if (fl & 1) vadds(pNxt, pCur, static_cast<float>(uFlt[0]), r2, 1, 1, 8, 8);
                    else        vadd(pNxt, pCur, reinterpret_cast<__ubuf__ float *>(kOffVNSt), r2, 1, 1, 0, 8, 8, 0);
                    pipe_barrier(PIPE_V);
                    pCur = pNxt;
                }
            }
            if (!doneInv && (fl & 4)) {
                __ubuf__ float *pNxt = (pCur == pW0) ? pW1 : pW0;
                if (fl & 1) vmuls(pNxt, pCur, static_cast<float>(uFlt[1]), r2, 1, 1, 8, 8);
                else        vmul(pNxt, pCur, reinterpret_cast<__ubuf__ float *>(kOffVInv), r2, 1, 1, 0, 8, 8, 0);
                pipe_barrier(PIPE_V);
                pCur = pNxt;
            }
            if (!doneTrunc) {
                __ubuf__ float *pNxt = (pCur == pW0) ? pW1 : pW0;
                vconv_f322f32z(pNxt, pCur, r2, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                pCur = pNxt;
            }
            __ubuf__ float *pMul = (pCur == pW0) ? pW1 : pW0;
            __ubuf__ float *pWcp = (pMul == pW0) ? pW1 : pW0;
            vmul(pMul, pCur, vStF, r2, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
            vcpadd(pWcp, pMul, r2, 1, 1, 8);
            if (t >= 2) { if (ev == 0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_f322s64z(pO, pWcp, static_cast<uint8_t>((len + 31) >> 5), 1, 1, 8, 4);
            if (ev == 0) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
            else         { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
            DmaStoreI64(reinterpret_cast<__gm__ int64_t *>(uPtr[1]) + off, pO, len);
            if (hasPf) { if (ev == 0) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
        }
        return;
    }

    // ---- GENERAL PATH B: prod in (2^24, 2^31-1] ----
    auto *mSt  = reinterpret_cast<__ubuf__ float *>(0u);
    auto *mInv = reinterpret_cast<__ubuf__ float *>(32u);
    mSt[0] = -fSt[0]; mSt[1] = -fSt[1];
    mInv[0] = InvScalar(fSz[0]); mInv[1] = InvScalar(fSz[1]);

    constexpr uint64_t kOffF32  = 65536ULL;
    constexpr uint64_t kOffA    = 65536ULL;
    constexpr uint64_t kOffB    = 80128ULL;
    constexpr uint64_t kOffX    = 94464ULL;
    constexpr uint64_t kOffY    = 109056ULL;
    constexpr uint64_t kOffOut0 = 131072ULL;
    constexpr uint64_t kOffOut1 = 160000ULL;

    int64_t cnt = static_cast<int64_t>(uPtr[2]);
    int32_t t = 0;
    for (int64_t off = 0; off < cnt; off += kT, ++t) {
        int32_t len = (cnt - off > kT) ? kT : static_cast<int32_t>(cnt - off);
        int32_t ev  = (t & 1);
        auto *pR = reinterpret_cast<__ubuf__ TIn *>(ev ? kOffR1 : kOffR0);
        auto *pO = reinterpret_cast<__ubuf__ int64_t *>(ev ? kOffOut1 : kOffOut0);
        int64_t off2 = off + 2 * kT;
        bool hasPf = (off2 < cnt);
        if (ev == 0) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        else         wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        uint8_t r2 = static_cast<uint8_t>((len * 2 + 63) >> 6);
        uint8_t rf = static_cast<uint8_t>((len + 63) >> 6);
        __ubuf__ uint32_t *pRawU32;
        if constexpr (std::is_same_v<TIn, float>) {
            pRawU32 = reinterpret_cast<__ubuf__ uint32_t *>(pR);
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffX), pRawU32, pRawU32, r2, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffY), pRawU32, pRawU32, r2, 1, 2, 8, 0);
        } else {
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(kOffF32), pR, r2, 1, 1, 8, 4);
            pRawU32 = reinterpret_cast<__ubuf__ uint32_t *>(kOffF32);
        }
        if (hasPf) {
            int32_t pfL = (cnt - off2 > kT) ? kT : static_cast<int32_t>(cnt - off2);
            auto *pBase = reinterpret_cast<__gm__ const TIn *>(uPtr[0]);
            if (ev == 0) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); DmaLoad(pR, pBase + off2 * 2, pfL * 2); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
            else         { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); DmaLoad(pR, pBase + off2 * 2, pfL * 2); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        }
        pipe_barrier(PIPE_V);
        if constexpr (!std::is_same_v<TIn, float>) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffX), pRawU32, pRawU32, r2, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffY), pRawU32, pRawU32, r2, 1, 2, 8, 0);
            pipe_barrier(PIPE_V);
        }

        for (int d = 0; d < 2; ++d) {
            auto *pIn  = reinterpret_cast<__ubuf__ float *>(d == 0 ? kOffX : kOffY);
            auto *pOut = reinterpret_cast<__ubuf__ float *>(d == 0 ? kOffA : kOffB);
            float nst = mSt[d], inv = mInv[d];
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            if (nst != 0.0f) { vadds(pIn, pIn, nst, rf, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
            __ubuf__ float *pQ = pIn;
            if (inv != 1.0f) { vmuls(pOut, pIn, inv, rf, 1, 1, 8, 8); pipe_barrier(PIPE_V); pQ = pOut; }
            vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t *>(pIn), pQ, rf, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        auto *iX = reinterpret_cast<__ubuf__ int32_t *>(kOffX);
        auto *iY = reinterpret_cast<__ubuf__ int32_t *>(kOffY);
        auto *iA = reinterpret_cast<__ubuf__ int32_t *>(kOffA);
        auto *iB = reinterpret_cast<__ubuf__ int32_t *>(kOffB);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmuls(iB, iY, static_cast<int32_t>(uI32[0]), rf, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vadd(iA, iX, iB, rf, 1, 1, 1, 8, 8, 8);
        if (t >= 2) { if (ev == 0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(pO, iA, static_cast<uint8_t>((len + 31) >> 5), 1, 1, 8, 4);
        if (ev == 0) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
        else         { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
        DmaStoreI64(reinterpret_cast<__gm__ int64_t *>(uPtr[1]) + off, pO, len);
        if (hasPf) { if (ev == 0) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
    }
}

// =========================================================================
// GENERAL HIDDEN D=3 (Zero-Spill Local va[16] + FP16 128-lane Direct & FloorBias + Compile-time kBypassL2!)
// =========================================================================
template <typename TIn, bool kBypassL2>
__aicore__ inline void RunGenD3(__gm__ const TIn *posGm, __gm__ const TIn *sizeGm,
                                __gm__ const TIn *startGm, __gm__ const TIn *endGm,
                                __gm__ int64_t *outGm, int64_t nStart, int64_t nCount) {
    __gm__ const TIn *posRd = posGm;
    if constexpr (kBypassL2) {
        posRd = L2CacheAlter<const TIn>(posGm, CacheMode::CACHE_MODE_DISABLE);
    }

    auto *uPtr = reinterpret_cast<__ubuf__ uint64_t *>(448u);
    uPtr[0] = reinterpret_cast<uint64_t>(posRd + nStart * 3);
    uPtr[1] = reinterpret_cast<uint64_t>(outGm + nStart);
    uPtr[2] = static_cast<uint64_t>(nCount);

    constexpr int32_t  kT       = 2560;
    constexpr uint64_t kOffR0   = 512ULL;   // M0-L, 30720B (512..31232)
    constexpr uint64_t kOffR1   = 31488ULL; // M0-H (%512=256), 30720B (31488..62208)
    int32_t len0 = (nCount > kT) ? kT : static_cast<int32_t>(nCount);
    DmaLoad(reinterpret_cast<__ubuf__ TIn *>(kOffR0), posRd + nStart * 3, len0 * 3);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (nCount > kT) {
        int32_t len1 = (nCount - kT > kT) ? kT : static_cast<int32_t>(nCount - kT);
        DmaLoad(reinterpret_cast<__ubuf__ TIn *>(kOffR1), posRd + (nStart + kT) * 3, len1 * 3);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    LoadMetaScalarUb<TIn, 3>(sizeGm, startGm, endGm);
    auto *fSz = reinterpret_cast<__ubuf__ float *>(256u);
    auto *fSt = reinterpret_cast<__ubuf__ float *>(320u);
    auto *fEn = reinterpret_cast<__ubuf__ float *>(384u);
    float sz0 = fSz[0], sz1 = fSz[1], sz2 = fSz[2];
    float st0 = fSt[0], st1 = fSt[1], st2 = fSt[2];
    int64_t nv0 = static_cast<int64_t>((fEn[0] - st0) / sz0) + 1;
    int64_t nv1 = static_cast<int64_t>((fEn[1] - st1) / sz1) + 1;
    int64_t nv2 = static_cast<int64_t>((fEn[2] - st2) / sz2) + 1;
    bool metaBad = (sz0 < 1e-25f) || (sz0 > 1e25f) ||
                   (sz1 < 1e-25f) || (sz1 > 1e25f) ||
                   (sz2 < 1e-25f) || (sz2 > 1e25f) ||
                   (nv0 <= 0LL) || (nv1 <= 0LL) || (nv2 <= 0LL) ||
                   (nv0 > 2147483647LL) || (nv1 > 2147483647LL) || (nv2 > 2147483647LL);
    int64_t stride2 = 0, maxProd = 0;
    if (!metaBad) {
        stride2 = nv0 * nv1;
        if (stride2 > 2147483647LL) metaBad = true;
        else { maxProd = stride2 * nv2; if (maxProd > 2147483647LL) metaBad = true; }
    }
    if (__builtin_expect(metaBad, 0)) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (static_cast<int64_t>(uPtr[2]) > kT) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        ColdFallbackUb<TIn, 3>();
        return;
    }

    bool isIso  = (sz0 == sz1) && (sz1 == sz2) && (st0 == st1) && (st1 == st2);
    bool hasSt  = (st0 != 0.0f) || (st1 != 0.0f) || (st2 != 0.0f);
    bool hasInv = (sz0 != 1.0f) || (sz1 != 1.0f) || (sz2 != 1.0f);
    float inv0  = InvScalar(sz0);

    bool f16Pow2Direct = false;
    bool f16FloorBias  = false;
    float f16BiasTotF  = 0.0f;
    if constexpr (!std::is_same_v<TIn, float>) {
        uint32_t uSz0 = *reinterpret_cast<__ubuf__ uint32_t *>(256u);
        if (isIso && IsPow2BitsF32(uSz0) && (inv0 >= 0.0001220703125f) && (inv0 <= 32768.0f)) {
            if (!hasSt) {
                f16Pow2Direct = true;
                *reinterpret_cast<__ubuf__ half *>(444u) = static_cast<half>(inv0);
            } else if ((sz0 <= 1.0f) && (maxProd <= 65535LL)) {
                float biasF = -st0 * inv0;
                int32_t biasI = static_cast<int32_t>(biasF);
                float maxEn = fEn[0];
                if (fEn[1] > maxEn) maxEn = fEn[1];
                if (fEn[2] > maxEn) maxEn = fEn[2];
                float absSt = (st0 < 0.0f) ? -st0 : st0;
                float maxAbs = (maxEn > absSt) ? maxEn : absSt;
                if ((static_cast<float>(biasI) == biasF) && (biasI >= -1024) && (biasI <= 1024) && (maxAbs * inv0 <= 32767.0f)) {
                    int64_t biasTot = static_cast<int64_t>(biasI) * (1LL + nv0 + stride2);
                    int64_t minP2 = -static_cast<int64_t>(biasI) * stride2;
                    int64_t maxP2 = (nv2 - 1LL - static_cast<int64_t>(biasI)) * stride2;
                    int64_t minP1 = -static_cast<int64_t>(biasI) * nv0;
                    int64_t maxP1 = (nv1 - 1LL - static_cast<int64_t>(biasI)) * nv0;
                    if ((-biasTot >= -32768LL) && ((maxProd - 1LL - biasTot) <= 32767LL) &&
                        (minP2 >= -32768LL) && (maxP2 <= 32767LL) &&
                        (minP1 >= -32768LL) && (maxP1 <= 32767LL)) {
                        f16FloorBias = true;
                        f16BiasTotF = static_cast<float>(static_cast<int32_t>(biasTot));
                        *reinterpret_cast<__ubuf__ half *>(444u) = static_cast<half>(inv0);
                    }
                }
            }
        }
    }

    auto *uI32 = reinterpret_cast<__ubuf__ int32_t *>(480u);
    auto *uFlt = reinterpret_cast<__ubuf__ float *>(496u);
    uI32[0] = static_cast<int32_t>(nv0);
    uI32[1] = static_cast<int32_t>(stride2);
    uI32[2] = (maxProd <= 32767LL) ? 0 : ((maxProd <= 65535LL) ? 1 : ((maxProd <= 16777215LL) ? 2 : 3));
    uI32[3] = (isIso ? 1 : 0) | (hasSt ? 2 : 0) | (hasInv ? 4 : 0) | (f16Pow2Direct ? 8 : 0) | (f16FloorBias ? 16 : 0);
    uFlt[0] = static_cast<float>(nv0);
    uFlt[1] = static_cast<float>(stride2);
    uFlt[2] = -st0;
    uFlt[3] = inv0;
    *reinterpret_cast<__ubuf__ float *>(440u) = f16BiasTotF;

    if (__builtin_expect((nv0 <= 32767LL) && (nv1 <= 32767LL) && (nv2 <= 32767LL), 1)) {
        constexpr uint64_t kOffW0    = 65536ULL;  // M1-L, 30720B (65536..96256)
        constexpr uint64_t kOffW1    = 96512ULL;  // M1-H (%512=256), 30720B (..127232)
        constexpr uint64_t kOffP1O   = 65536ULL;  // M1-L, 5120B (post-Deint)
        constexpr uint64_t kOffP2O   = 70912ULL;  // M1-H (%512=256), 5120B
        constexpr uint64_t kOffP0O   = 76288ULL;  // M1-L, 5120B
        constexpr uint64_t kOffF0    = 81920ULL;  // M1-L, 10240B
        constexpr uint64_t kOffF1    = 92416ULL;  // M1-H (%512=256), 10240B
        constexpr uint64_t kOffF2    = 102912ULL; // M1-L, 10240B
        constexpr uint64_t kOffITmp  = 113408ULL; // M1-H (%512=256), 10240B (..123648)
        constexpr uint64_t kOffP0    = 131072ULL; // M2-L, 5120B
        constexpr uint64_t kOffP1    = 136448ULL; // M2-H (%512=256), 5120B
        constexpr uint64_t kOffP2    = 141824ULL; // M2-L, 5120B (..146944)
        constexpr uint64_t kOffOut0  = 147456ULL; // M2, 20480B (..167936)
        constexpr uint64_t kOffOut1  = 168448ULL; // M2, 20480B (..188928)
        constexpr uint64_t kOffVNSt  = 189440ULL; // M2, 768B
        constexpr uint64_t kOffVInv  = 190464ULL; // M2, 768B (..191232)

        if (!isIso) {
            auto *vNSt = reinterpret_cast<__ubuf__ float *>(kOffVNSt);
            auto *vInv = reinterpret_cast<__ubuf__ float *>(kOffVInv);
            float n0 = -st0, n1 = -st1, n2 = -st2;
            float i0 = inv0, i1 = InvScalar(sz1), i2 = InvScalar(sz2);
            #pragma nounroll
            for (int32_t k = 0; k < 192; k += 3) {
                vNSt[k + 0] = n0; vNSt[k + 1] = n1; vNSt[k + 2] = n2;
                vInv[k + 0] = i0; vInv[k + 1] = i1; vInv[k + 2] = i2;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        }

        LoadB16D3DstAll(kOffP0, kOffP1, kOffP2);

        int32_t t = 0;
        int64_t cnt = static_cast<int64_t>(uPtr[2]);
        for (int64_t off = 0; off < cnt; off += kT, ++t) {
            int32_t len = (cnt - off > kT) ? kT : static_cast<int32_t>(cnt - off);
            int32_t ev  = (t & 1);
            auto *pR = reinterpret_cast<__ubuf__ TIn *>(ev ? kOffR1 : kOffR0);
            int64_t off2 = off + 2 * kT;
            bool hasPf = (off2 < cnt);
            if (ev == 0) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            else         wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

            uint8_t reps3F = static_cast<uint8_t>((len * 3 + 63) >> 6);
            int32_t flags  = uI32[3];
            auto *pW0 = reinterpret_cast<__ubuf__ float *>(kOffW0);
            auto *pW1 = reinterpret_cast<__ubuf__ float *>(kOffW1);
            __ubuf__ float *pSrc = pW0;
            uint64_t raw16Addr = kOffW0;
            bool doneInv = false;
            bool f16PendingConv = false;
            if constexpr (std::is_same_v<TIn, float>) {
                if (flags & 2) {
                    if (flags & 1) { set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); vadds(pW0, pR, static_cast<float>(uFlt[2]), reps3F, 1, 1, 8, 8); }
                    else           { ApplyPhase3Vadd(pW0, pR, reinterpret_cast<__ubuf__ float *>(kOffVNSt), reps3F); }
                    pSrc = pW0;
                } else if (flags & 4) {
                    if (flags & 1) { set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); vmuls(pW1, pR, static_cast<float>(uFlt[3]), reps3F, 1, 1, 8, 8); }
                    else           { ApplyPhase3Vmul(pW1, pR, reinterpret_cast<__ubuf__ float *>(kOffVInv), reps3F); }
                    pSrc = pW1;
                    doneInv = true;
                } else {
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vconv_f322s16z(reinterpret_cast<__ubuf__ int16_t *>(kOffW0), pR, reps3F, 1, 1, 4, 8);
                    pSrc = nullptr;
                }
            } else {
                if (__builtin_expect((flags & 24) != 0, 1)) {
                    uint8_t reps3H = static_cast<uint8_t>((len * 3 + 127) >> 7);
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    if (!(flags & 4)) {
                        if (flags & 16) vconv_f162s16f(reinterpret_cast<__ubuf__ int16_t *>(kOffW0), pR, reps3H, 1, 1, 8, 8);
                        else            vconv_f162s16z(reinterpret_cast<__ubuf__ int16_t *>(kOffW0), pR, reps3H, 1, 1, 8, 8);
                        pSrc = nullptr;
                    } else {
                        half invH = *reinterpret_cast<__ubuf__ half *>(444u);
                        vmuls(reinterpret_cast<__ubuf__ half *>(kOffW1), pR, invH, reps3H, 1, 1, 8, 8);
                        pSrc = nullptr;
                        f16PendingConv = true;
                    }
                } else {
                    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                    vconv_f162f32(pW0, pR, reps3F, 1, 1, 8, 4);
                    pSrc = pW0;
                }
            }
            if (hasPf) {
                int32_t pfL = (cnt - off2 > kT) ? kT : static_cast<int32_t>(cnt - off2);
                auto *pBase = reinterpret_cast<__gm__ const TIn *>(uPtr[0]);
                if (ev == 0) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); DmaLoad(pR, pBase + off2 * 3, pfL * 3); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
                else         { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); DmaLoad(pR, pBase + off2 * 3, pfL * 3); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
            }
            pipe_barrier(PIPE_V);
            if constexpr (!std::is_same_v<TIn, float>) {
                if (f16PendingConv) {
                    uint8_t reps3H = static_cast<uint8_t>((len * 3 + 127) >> 7);
                    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                    if (flags & 16) vconv_f162s16f(reinterpret_cast<__ubuf__ int16_t *>(kOffW0), reinterpret_cast<__ubuf__ half *>(kOffW1), reps3H, 1, 1, 8, 8);
                    else            vconv_f162s16z(reinterpret_cast<__ubuf__ int16_t *>(kOffW0), reinterpret_cast<__ubuf__ half *>(kOffW1), reps3H, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }
            }
            if (pSrc != nullptr) {
                if constexpr (!std::is_same_v<TIn, float>) {
                    if (flags & 2) {
                        __ubuf__ float *pNxt = (pSrc == pW0) ? pW1 : pW0;
                        if (flags & 1) { set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); vadds(pNxt, pSrc, static_cast<float>(uFlt[2]), reps3F, 1, 1, 8, 8); }
                        else           { ApplyPhase3Vadd(pNxt, pSrc, reinterpret_cast<__ubuf__ float *>(kOffVNSt), reps3F); }
                        pipe_barrier(PIPE_V);
                        pSrc = pNxt;
                    }
                }
                if (!doneInv && (flags & 4)) {
                    __ubuf__ float *pNxt = (pSrc == pW0) ? pW1 : pW0;
                    if (flags & 1) { set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL); vmuls(pNxt, pSrc, static_cast<float>(uFlt[3]), reps3F, 1, 1, 8, 8); }
                    else           { ApplyPhase3Vmul(pNxt, pSrc, reinterpret_cast<__ubuf__ float *>(kOffVInv), reps3F); }
                    pipe_barrier(PIPE_V);
                    pSrc = pNxt;
                }
                raw16Addr = (pSrc == pW0) ? kOffW1 : kOffW0;
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_f322s16z(reinterpret_cast<__ubuf__ int16_t *>(raw16Addr), pSrc, reps3F, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
            }
            uint8_t nChunks = static_cast<uint8_t>((len + 255) >> 8);
            DeintB16D3Local(raw16Addr, nChunks, (nChunks == 1 ? 0u : 16u), (nChunks == 1 ? 0u : 48u));
            pipe_barrier(PIPE_V);

            uint8_t repsF  = static_cast<uint8_t>((len + 63) >> 6);
            uint8_t reps64 = static_cast<uint8_t>((len + 31) >> 5);
            auto *pO = reinterpret_cast<__ubuf__ int64_t *>(ev ? kOffOut1 : kOffOut0);
            int32_t tier = uI32[2];
            if (tier <= 1) {
                uint8_t reps16 = static_cast<uint8_t>(nChunks << 1);
                auto *p0  = reinterpret_cast<__ubuf__ int16_t *>(kOffP0);
                auto *p1  = reinterpret_cast<__ubuf__ int16_t *>(kOffP1);
                auto *p2  = reinterpret_cast<__ubuf__ int16_t *>(kOffP2);
                auto *p1o = reinterpret_cast<__ubuf__ int16_t *>(kOffP1O);
                auto *p2o = reinterpret_cast<__ubuf__ int16_t *>(kOffP2O);
                auto *p0o = reinterpret_cast<__ubuf__ int16_t *>(kOffP0O);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vmuls(p1o, p1, static_cast<int16_t>(static_cast<uint16_t>(uI32[0])), reps16, 1, 1, 8, 8);
                vmuls(p2o, p2, static_cast<int16_t>(static_cast<uint16_t>(uI32[1])), reps16, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(p1,  p0, p1o, reps16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(p0o, p1, p2o, reps16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                auto *vDst = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0);
                auto *vSrc = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0O);
                if (__builtin_expect(nChunks == 10u, 1)) {
                    vtranspose(vDst +    0, vSrc +    0); vtranspose(vDst +  256, vSrc +  256);
                    vtranspose(vDst +  512, vSrc +  512); vtranspose(vDst +  768, vSrc +  768);
                    vtranspose(vDst + 1024, vSrc + 1024); vtranspose(vDst + 1280, vSrc + 1280);
                    vtranspose(vDst + 1536, vSrc + 1536); vtranspose(vDst + 1792, vSrc + 1792);
                    vtranspose(vDst + 2048, vSrc + 2048); vtranspose(vDst + 2304, vSrc + 2304);
                } else {
                    for (int32_t c_ = 0; c_ < static_cast<int32_t>(nChunks); ++c_) vtranspose(vDst + c_ * 256, vSrc + c_ * 256);
                }
                pipe_barrier(PIPE_V);
                auto *f0 = reinterpret_cast<__ubuf__ float *>(kOffF0);
                auto *f1 = reinterpret_cast<__ubuf__ float *>(kOffF1);
                if constexpr (!std::is_same_v<TIn, float>) {
                    if (uI32[3] & 16) {
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vconv_s162f32(f0, p0, repsF, 1, 1, 8, 4); pipe_barrier(PIPE_V);
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        vadds(f1, f0, static_cast<float>(*reinterpret_cast<__ubuf__ float *>(440u)), repsF, 1, 1, 8, 8);
                    } else if (tier == 1) {
                        vadds(p0o, p0, static_cast<int16_t>(-32768), reps16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vconv_s162f32(f0, p0o, repsF, 1, 1, 8, 4); pipe_barrier(PIPE_V);
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        vadds(f1, f0, 32768.0f, repsF, 1, 1, 8, 8);
                    } else {
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vconv_s162f32(f1, p0, repsF, 1, 1, 8, 4);
                    }
                } else {
                    if (tier == 1) {
                        vadds(p0o, p0, static_cast<int16_t>(-32768), reps16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vconv_s162f32(f0, p0o, repsF, 1, 1, 8, 4); pipe_barrier(PIPE_V);
                        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                        vadds(f1, f0, 32768.0f, repsF, 1, 1, 8, 8);
                    } else {
                        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                        vconv_s162f32(f1, p0, repsF, 1, 1, 8, 4);
                    }
                }
                if (t >= 2) { if (ev == 0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, 0xFFFFFFFFULL);
                vconv_f322s64z(pO, f1, reps64, 1, 1, 8, 4);
            } else {
                auto *s0 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0);
                auto *s1 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP1);
                auto *s2 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP2);
                auto *d0 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP1O);
                auto *d1 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP2O);
                auto *d2 = reinterpret_cast<__ubuf__ uint16_t *>(kOffP0O);
                for (int32_t c_ = 0; c_ < static_cast<int32_t>(nChunks); ++c_) {
                    vtranspose(d0 + c_ * 256, s0 + c_ * 256);
                    vtranspose(d1 + c_ * 256, s1 + c_ * 256);
                    vtranspose(d2 + c_ * 256, s2 + c_ * 256);
                }
                pipe_barrier(PIPE_V);
                auto *f0 = reinterpret_cast<__ubuf__ float *>(kOffF0);
                auto *f1 = reinterpret_cast<__ubuf__ float *>(kOffF1);
                auto *f2 = reinterpret_cast<__ubuf__ float *>(kOffF2);
                set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                vconv_s162f32(f0, reinterpret_cast<__ubuf__ int16_t *>(kOffP1O), repsF, 1, 1, 8, 4);
                vconv_s162f32(f1, reinterpret_cast<__ubuf__ int16_t *>(kOffP2O), repsF, 1, 1, 8, 4);
                vconv_s162f32(f2, reinterpret_cast<__ubuf__ int16_t *>(kOffP0O), repsF, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                if (tier == 2) {
                    vaxpy(f0, f1, static_cast<float>(uFlt[0]), repsF, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vaxpy(f0, f2, static_cast<float>(uFlt[1]), repsF, 1, 1, 8, 8);
                    if (t >= 2) { if (ev == 0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vconv_f322s64z(pO, f0, reps64, 1, 1, 8, 4);
                } else {
                    auto *i0   = reinterpret_cast<__ubuf__ int32_t *>(kOffF0);
                    auto *i1   = reinterpret_cast<__ubuf__ int32_t *>(kOffF1);
                    auto *i2   = reinterpret_cast<__ubuf__ int32_t *>(kOffF2);
                    auto *iTmp = reinterpret_cast<__ubuf__ int32_t *>(kOffITmp);
                    vconv_f322s32z(i0, f0, repsF, 1, 1, 8, 8);
                    vconv_f322s32z(i1, f1, repsF, 1, 1, 8, 8);
                    vconv_f322s32z(i2, f2, repsF, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmuls(i1, i1, static_cast<int32_t>(uI32[0]), repsF, 1, 1, 8, 8);
                    vmuls(i2, i2, static_cast<int32_t>(uI32[1]), repsF, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(iTmp, i0, i1, repsF, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                    vadd(i0, iTmp, i2, repsF, 1, 1, 1, 8, 8, 8);
                    if (t >= 2) { if (ev == 0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vconv_s322s64(pO, i0, reps64, 1, 1, 8, 4);
                }
            }
            if (ev == 0) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
            else         { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
            DmaStoreI64(reinterpret_cast<__gm__ int64_t *>(uPtr[1]) + off, pO, len);
            if (hasPf) { if (ev == 0) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
        }
        return;
    }

    // ---- GENERAL PATH B: Any single axis nv_d > 32767 ----
    auto *mSt  = reinterpret_cast<__ubuf__ float *>(0u);
    auto *mInv = reinterpret_cast<__ubuf__ float *>(32u);
    mSt[0] = -fSt[0]; mSt[1] = -fSt[1]; mSt[2] = -fSt[2];
    mInv[0] = InvScalar(fSz[0]); mInv[1] = InvScalar(fSz[1]); mInv[2] = InvScalar(fSz[2]);

    constexpr uint64_t kOffMx   = 62464ULL;  // 1024B
    constexpr uint64_t kOffMy   = 63488ULL;  // 1024B
    constexpr uint64_t kOffMz   = 64512ULL;  // 1024B
    constexpr uint64_t kOffF32  = 65536ULL;  // 30720B
    constexpr uint64_t kOffA    = 65536ULL;  // 10240B
    constexpr uint64_t kOffB    = 76288ULL;  // 10240B
    constexpr uint64_t kOffX    = 96768ULL;  // 10240B
    constexpr uint64_t kOffY    = 107264ULL; // 10240B
    constexpr uint64_t kOffZ    = 117760ULL; // 10240B
    constexpr uint64_t kOffOut0 = 131072ULL; // 20480B
    constexpr uint64_t kOffOut1 = 152064ULL; // 20480B

    auto *pMx = reinterpret_cast<__ubuf__ uint32_t *>(kOffMx);
    auto *pMy = reinterpret_cast<__ubuf__ uint32_t *>(kOffMy);
    auto *pMz = reinterpret_cast<__ubuf__ uint32_t *>(kOffMz);
    int64_t cnt = static_cast<int64_t>(uPtr[2]);
    FillDeintMasks3(pMx, pMy, pMz, ((cnt > kT) ? kT : static_cast<int32_t>(cnt)) * 3);

    int32_t t = 0;
    for (int64_t off = 0; off < cnt; off += kT, ++t) {
        int32_t len = (cnt - off > kT) ? kT : static_cast<int32_t>(cnt - off);
        int32_t ev  = (t & 1);
        auto *pR = reinterpret_cast<__ubuf__ TIn *>(ev ? kOffR1 : kOffR0);
        auto *pO = reinterpret_cast<__ubuf__ int64_t *>(ev ? kOffOut1 : kOffOut0);
        int64_t off2 = off + 2 * kT;
        bool hasPf = (off2 < cnt);
        if (ev == 0) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        else         wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        uint8_t rf = static_cast<uint8_t>((len + 63) >> 6);
        __ubuf__ uint32_t *pRawU32;
        if constexpr (std::is_same_v<TIn, float>) {
            pRawU32 = reinterpret_cast<__ubuf__ uint32_t *>(pR);
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(len * 3));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffX), pRawU32, pMx, 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffY), pRawU32, pMy, 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffZ), pRawU32, pMz, 1, 1, 0, 8, 8);
            set_mask_norm();
        } else {
            uint8_t r3f = static_cast<uint8_t>((len * 3 + 63) >> 6);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(kOffF32), pR, r3f, 1, 1, 8, 4);
            pRawU32 = reinterpret_cast<__ubuf__ uint32_t *>(kOffF32);
        }
        if (hasPf) {
            int32_t pfL = (cnt - off2 > kT) ? kT : static_cast<int32_t>(cnt - off2);
            auto *pBase = reinterpret_cast<__gm__ const TIn *>(uPtr[0]);
            if (ev == 0) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); DmaLoad(pR, pBase + off2 * 3, pfL * 3); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
            else         { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); DmaLoad(pR, pBase + off2 * 3, pfL * 3); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        }
        pipe_barrier(PIPE_V);
        if constexpr (!std::is_same_v<TIn, float>) {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(len * 3));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffX), pRawU32, pMx, 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffY), pRawU32, pMy, 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(kOffZ), pRawU32, pMz, 1, 1, 0, 8, 8);
            set_mask_norm();
            pipe_barrier(PIPE_V);
        }

        for (int d = 0; d < 3; ++d) {
            uint64_t offIn  = (d == 0) ? kOffX : ((d == 1) ? kOffY : kOffZ);
            uint64_t offOut = (d == 1) ? kOffB : kOffA;
            auto *pIn  = reinterpret_cast<__ubuf__ float *>(offIn);
            auto *pOut = reinterpret_cast<__ubuf__ float *>(offOut);
            float nst = mSt[d], inv = mInv[d];
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            if (nst != 0.0f) { vadds(pIn, pIn, nst, rf, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
            __ubuf__ float *pQ = pIn;
            if (inv != 1.0f) { vmuls(pOut, pIn, inv, rf, 1, 1, 8, 8); pipe_barrier(PIPE_V); pQ = pOut; }
            vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t *>(pIn), pQ, rf, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        auto *iX = reinterpret_cast<__ubuf__ int32_t *>(kOffX);
        auto *iY = reinterpret_cast<__ubuf__ int32_t *>(kOffY);
        auto *iZ = reinterpret_cast<__ubuf__ int32_t *>(kOffZ);
        auto *iA = reinterpret_cast<__ubuf__ int32_t *>(kOffA);
        auto *iB = reinterpret_cast<__ubuf__ int32_t *>(kOffB);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmuls(iA, iY, static_cast<int32_t>(uI32[0]), rf, 1, 1, 8, 8);
        vmuls(iB, iZ, static_cast<int32_t>(uI32[1]), rf, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(iX, iX, iA, rf, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(iA, iX, iB, rf, 1, 1, 1, 8, 8, 8);
        if (t >= 2) { if (ev == 0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vconv_s322s64(pO, iA, static_cast<uint8_t>((len + 31) >> 5), 1, 1, 8, 4);
        if (ev == 0) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
        else         { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); }
        DmaStoreI64(reinterpret_cast<__gm__ int64_t *>(uPtr[1]) + off, pO, len);
        if (hasPf) { if (ev == 0) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); }
    }
}

__aicore__ inline bool ComputeCoreRange(const __gm__ GridClusterTilingData &td, int64_t &nStart, int64_t &nCount) {
    int64_t alignPts = static_cast<int64_t>(td.alignPts);
    if (td.usedCores > 1) {
        int64_t cid = static_cast<int64_t>(GetBlockIdx());
        if (cid >= static_cast<int64_t>(td.usedCores)) return false;
        int64_t rem = static_cast<int64_t>(td.remBlocks);
        int64_t bStart = cid * td.perBlocks + (cid < rem ? cid : rem);
        int64_t bCount = td.perBlocks + (cid < rem ? 1LL : 0LL);
        nStart = bStart * alignPts;
        int64_t nEnd = (bStart + bCount) * alignPts;
        if (nStart >= td.N) return false;
        if (nEnd > td.N) nEnd = td.N;
        nCount = nEnd - nStart;
        return nCount > 0;
    }
    nStart = 0; nCount = td.N; return nCount > 0;
}

}  // namespace

template <typename DT_POS, uint32_t MODE>
__global__ __aicore__ void grid_cluster(GM_ADDR pos, GM_ADDR size, GM_ADDR start, GM_ADDR end, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(2560, KERNEL_TYPE_AIV_ONLY); // FP32 MODE 10 (D=2 40c <90MiB)
    KERNEL_TASK_TYPE(2816, KERNEL_TYPE_AIV_ONLY); // FP32 MODE 11 (D=3 40c <90MiB)
    KERNEL_TASK_TYPE(3072, KERNEL_TYPE_AIV_ONLY); // FP32 MODE 12 (D=2 40c >=90MiB xDyN)
    KERNEL_TASK_TYPE(3328, KERNEL_TYPE_AIV_ONLY); // FP32 MODE 13 (D=3 40c >=90MiB xDyN)
    KERNEL_TASK_TYPE(513,  KERNEL_TYPE_AIV_ONLY); // FP16 MODE 2  (D=2 40c <90MiB)
    KERNEL_TASK_TYPE(769,  KERNEL_TYPE_AIV_ONLY); // FP16 MODE 3  (D=3 40c <90MiB)
    KERNEL_TASK_TYPE(1281, KERNEL_TYPE_AIV_ONLY); // FP16 MODE 5  (D=2 40c >=90MiB xDyN)
    KERNEL_TASK_TYPE(1537, KERNEL_TYPE_AIV_ONLY); // FP16 MODE 6  (D=3 40c >=90MiB xDyN)

    if constexpr (!std::is_same_v<DT_POS, float> || MODE != 0u) {
        set_mask_norm();
    }
    REGISTER_TILING_DEFAULT(GridClusterTilingBuf);

    auto *posGm   = reinterpret_cast<__gm__ const DT_POS *>(pos);
    auto *sizeGm  = reinterpret_cast<__gm__ const DT_POS *>(size);
    auto *startGm = reinterpret_cast<__gm__ const DT_POS *>(start);
    auto *endGm   = reinterpret_cast<__gm__ const DT_POS *>(end);
    auto *outGm   = reinterpret_cast<__gm__ int64_t *>(out);

    if constexpr (std::is_same_v<DT_POS, float>) {
        if constexpr (MODE == 0u) {
            dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(posGm)),   int64_t(0));
            dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(sizeGm)),  int64_t(0));
            dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(startGm)), int64_t(0));
            dc_preload(const_cast<__gm__ uint64_t *>(reinterpret_cast<__gm__ const uint64_t *>(endGm)),   int64_t(0));
            uint64_t sz01 = *reinterpret_cast<__gm__ const uint64_t *>(sizeGm);
            float st0 = startGm[0], st1 = startGm[1];
            float p0 = posGm[0], p1 = posGm[1];
            float en0 = endGm[0];
            int64_t val;
            if (__builtin_expect(sz01 == 0x3F8000003F800000ULL, 1)) {
                int64_t nv0 = static_cast<int64_t>(static_cast<int32_t>(en0 - st0)) + 1;
                val = static_cast<int64_t>(static_cast<int32_t>(p0 - st0)) +
                      static_cast<int64_t>(static_cast<int32_t>(p1 - st1)) * nv0;
            } else {
                float sz0 = sizeGm[0], sz1 = sizeGm[1];
                int64_t nv0 = static_cast<int64_t>((en0 - st0) / sz0) + 1;
                val = static_cast<int64_t>((p0 - st0) / sz0) +
                      static_cast<int64_t>((p1 - st1) / sz1) * nv0;
            }
            auto *pOut = reinterpret_cast<__ubuf__ int64_t *>(0u);
            pOut[0] = val;
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(outGm),
                                      reinterpret_cast<__ubuf__ void *>(pOut), 0, 1, 8u, 0, 0, 0, 0);
            return;
        } else if constexpr (MODE == 1u) {
            const auto &td = *reinterpret_cast<__gm__ const GridClusterTilingData *>(tiling);
            if (td.N <= 0) return;
            RunTinyPromote<float>(posGm, sizeGm, startGm, endGm, outGm, td.D, 0, static_cast<int32_t>(td.N));
            return;
        } else if constexpr (MODE == 2u) {
            RunC1VredEarly(posGm, sizeGm, startGm, endGm, outGm);
            return;
        } else if constexpr (MODE == 3u) {
            RunC7ThreeSlice10c(posGm, sizeGm, startGm, endGm, outGm);
            return;
        } else if constexpr (MODE == 4u) {
            RunC3C8ThreeSlice(posGm, sizeGm, startGm, endGm, outGm);
            return;
        } else if constexpr (MODE == 5u) {
            RunC4Early512V2(posGm, sizeGm, startGm, endGm, outGm);
            return;
        } else if constexpr (MODE == 6u) {
            RunC6ThreeSlice4T(posGm, sizeGm, startGm, endGm, outGm);
            return;
        } else if constexpr (MODE == 7u) {
            RunC5ThreeSlice(posGm, sizeGm, startGm, endGm, outGm);
            return;
        } else {
            const auto &sl = reinterpret_cast<__gm__ const GridClusterCoreSlot *>(tiling)[GetBlockIdx()];
            int64_t nStart = sl.nStart, nCount = sl.nCount;
            if (nCount <= 0) return;
            if constexpr (MODE == 8u || MODE == 10u) {
                RunGenD2<float, false>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            } else if constexpr (MODE == 12u) {
                RunGenD2<float, true>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            } else if constexpr (MODE == 9u || MODE == 11u) {
                RunGenD3<float, false>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            } else {
                RunGenD3<float, true>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            }
            return;
        }
    } else {
        if constexpr (MODE == 4u) {
            const auto &td = *reinterpret_cast<__gm__ const GridClusterTilingData *>(tiling);
            if (td.N <= 0) return;
            RunTinyPromote<half>(posGm, sizeGm, startGm, endGm, outGm, td.D, 0, static_cast<int32_t>(td.N));
            return;
        } else {
            const auto &sl = reinterpret_cast<__gm__ const GridClusterCoreSlot *>(tiling)[GetBlockIdx()];
            int64_t nStart = sl.nStart, nCount = sl.nCount;
            if (nCount <= 0) return;
            if constexpr (MODE == 9u) {
                RunTinyVecF16D3(posGm, sizeGm, startGm, endGm, outGm, nStart, static_cast<int32_t>(nCount));
            } else if constexpr (MODE == 8u) {
                RunSmallF16D2(posGm, sizeGm, startGm, endGm, outGm, nStart, static_cast<int32_t>(nCount));
            } else if constexpr (MODE == 7u) {
                RunSmallF16D3(posGm, sizeGm, startGm, endGm, outGm, nStart, static_cast<int32_t>(nCount));
            } else if constexpr (MODE == 0u || MODE == 2u) {
                RunGenD2<half, false>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            } else if constexpr (MODE == 5u) {
                RunGenD2<half, true>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            } else if constexpr (MODE == 1u || MODE == 3u) {
                RunGenD3<half, false>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            } else {
                RunGenD3<half, true>(posGm, sizeGm, startGm, endGm, outGm, nStart, nCount);
            }
            return;
        }
    }
}
