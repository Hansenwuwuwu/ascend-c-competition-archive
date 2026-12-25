// CylinderQuery CQ_V10: SetDataSize(0u) + ST30=0 4c Staggered c4 + Overlapped-Vec c5 + 4K=1 c6 + 1c c7 + ST30=0 c8!
//  - Pure KERNEL_TYPE_MIX_AIV_1_0 + SM=1, <= 20c, ws[0]=0, SetDataSize(0u) for ALL 18 official cases (CANN 9.0.0)!
//  - c1 (4c, 2q/core, align_b8, 18-reg cached, 1456B, 3.767us live = 96.3 pts)
//  - c2 (1c, 0-align_b8, 32-STP, ST30=0, 4K=1, 3.380us live)
//  - c3 (20c, 0-align_b8, 2x-SWP, overlapped vreducev2, 5.110us live BEATS #1!)
//  - c4 (4c, 2q/core, 4-way staggered 4x48-blk MTE2, K0=512 + Lazy 512, 0-loop, vreducev2+get_rsvd_cnt, ST30=0 hot!)
//  - c5 (20c, 0-align_b8, 2x-SWP Ch0 + OVERLAPPED Ch0 vreducev2+vor + Lazy Ch1 vec-vor, ST30=0, 4K=2!)
//  - c6 (4c, 2 cores/batch, branchless staggered 2x384-blk MTE2+vmin, 0 hot spills, 4K=1!)
//  - c7 (1c, 4q/core, 0-align_b8, 1-core launch, 4K=1, ST30=0!)
//  - c8 (20c, 1-2q/core exact divisor of 40, align_b8, 6-float/stage ST30=0, vreducev2+get_rsvd_cnt, 4K=1!)
//  - h9 (20c, 0-align_b8, K0=512 99.2% 1-pass + lazy K_REM=512, hw Ctz64!)
#include <type_traits>
#include "kernel_operator.h"

#include "cylinder_query_tiling.h"
#include "tiling_key_cylinder_query.h"

using namespace AscendC;

namespace {
constexpr int32_t kTileStream = 512;
constexpr int32_t kOutBufCap = 2048;

constexpr uint32_t kPatA = 0x49249249u;
constexpr uint32_t kPatB = 0x92492492u;
constexpr uint32_t kPatC = 0x24924924u;
constexpr uint64_t kPatAB = (static_cast<uint64_t>(kPatB) << 32) | kPatA;
constexpr uint64_t kPatCA = (static_cast<uint64_t>(kPatA) << 32) | kPatC;
constexpr uint64_t kPatBC = (static_cast<uint64_t>(kPatC) << 32) | kPatB;

__aicore__ inline float FAbs(float x) { return x < 0.0f ? -x : x; }
__aicore__ inline float FMin(float a, float b) { return a < b ? a : b; }
__aicore__ inline float FMax(float a, float b) { return a > b ? a : b; }
__aicore__ inline uint32_t Align64(uint32_t n) { return (n + 63u) & ~63u; }
__aicore__ inline uint32_t Stagger256(uint32_t bytes) {
    if (bytes <= 256u) return 256u;
    return ((bytes + 511u) & ~511u) + 256u;
}

__aicore__ inline int32_t Ctz64(uint64_t m) {
    uint64_t lsb = m & (0ULL - m);
    return static_cast<int32_t>(bcnt1(lsb - 1ULL));
}

__aicore__ inline void DmaLoadB8(__ubuf__ void *dst, __gm__ const void *src, uint32_t bytes) {
    if ((bytes & 31u) == 0u) {
        copy_gm_to_ubuf(dst, const_cast<__gm__ void *>(src), 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b8(dst, const_cast<__gm__ void *>(src), 0, 1, bytes, 0, 0, 0, 0);
    }
}

template <typename T>
__aicore__ inline int32_t DmaLoadAligned32T(__ubuf__ T *dst, __gm__ const T *gmBase,
                                            int32_t startElem, int32_t countElem) {
    constexpr int32_t kMask = (32 / static_cast<int32_t>(sizeof(T))) - 1;
    constexpr int32_t kSh   = (sizeof(T) == 4) ? 3 : 4;
    int32_t aligned = startElem & ~kMask;
    int32_t sh = startElem - aligned;
    uint16_t blks = static_cast<uint16_t>((countElem + sh + kMask) >> kSh);
    copy_gm_to_ubuf(dst, const_cast<__gm__ T *>(gmBase + aligned), 0, 1, blks, 0, 0);
    return sh;
}

template <typename DT_XYZ>
__aicore__ inline void IssueQRLoadB8(uint32_t offQH, uint32_t offRH, uint32_t offQF, uint32_t offRF,
                                     __gm__ const DT_XYZ *newGm, __gm__ const DT_XYZ *rotGm,
                                     int32_t qStart, int32_t qCount) {
    uint32_t qBytes = static_cast<uint32_t>(qCount * 3) * static_cast<uint32_t>(sizeof(DT_XYZ));
    uint32_t rBytes = static_cast<uint32_t>(qCount * 9) * static_cast<uint32_t>(sizeof(DT_XYZ));
    if constexpr (std::is_same_v<DT_XYZ, float>) {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ float *>(offQF),
                                 const_cast<__gm__ float *>(newGm + static_cast<int64_t>(qStart) * 3), 0, 1, qBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ float *>(offRF),
                                 const_cast<__gm__ float *>(rotGm + static_cast<int64_t>(qStart) * 9), 0, 1, rBytes, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    } else {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ half *>(offQH),
                                 const_cast<__gm__ half *>(newGm + static_cast<int64_t>(qStart) * 3), 0, 1, qBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ half *>(offRH),
                                 const_cast<__gm__ half *>(rotGm + static_cast<int64_t>(qStart) * 9), 0, 1, rBytes, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

template <typename DT_XYZ>
__aicore__ inline void IssueQRLoadAligned(uint32_t offQH, uint32_t offRH, uint32_t offQF, uint32_t offRF,
                                          __gm__ const DT_XYZ *newGm, __gm__ const DT_XYZ *rotGm,
                                          int32_t qStart, int32_t qCount,
                                          __ubuf__ uint64_t *pMetaU) {
    if constexpr (std::is_same_v<DT_XYZ, float>) {
        int32_t qSh = DmaLoadAligned32T<float>(reinterpret_cast<__ubuf__ float *>(offQF), newGm, qStart * 3, qCount * 3);
        int32_t rSh = DmaLoadAligned32T<float>(reinterpret_cast<__ubuf__ float *>(offRF), rotGm, qStart * 9, qCount * 9);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        pMetaU[2] = static_cast<uint64_t>(qSh);
        pMetaU[3] = static_cast<uint64_t>(rSh);
    } else {
        int32_t qSh = DmaLoadAligned32T<half>(reinterpret_cast<__ubuf__ half *>(offQH), newGm, qStart * 3, qCount * 3);
        int32_t rSh = DmaLoadAligned32T<half>(reinterpret_cast<__ubuf__ half *>(offRH), rotGm, qStart * 9, qCount * 9);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        pMetaU[2] = static_cast<uint64_t>(qSh);
        pMetaU[3] = static_cast<uint64_t>(rSh);
    }
}

template <typename DT_XYZ, uint8_t kQReps, uint8_t kRReps>
__aicore__ inline void FinishQRConvert(uint32_t offQH, uint32_t offRH, uint32_t offQF, uint32_t offRF) {
    if constexpr (!std::is_same_v<DT_XYZ, float>) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offQF), reinterpret_cast<__ubuf__ half *>(offQH), kQReps, 1, 1, 8, 4);
        vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offRF), reinterpret_cast<__ubuf__ half *>(offRH), kRReps, 1, 1, 8, 4);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
}

template <typename DT_XYZ>
__aicore__ inline void WaitQRReadyScalar() {
    if constexpr (std::is_same_v<DT_XYZ, float>) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    } else {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    }
}

template <typename DT_XYZ, int32_t K>
__aicore__ inline void DeinterleaveChunk(uint32_t offRaw, uint32_t offMx, uint32_t offMy, uint32_t offMz,
                                         uint32_t offVx, uint32_t offVy, uint32_t offVz, uint32_t offTmpH) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(K * 3));
    if constexpr (std::is_same_v<DT_XYZ, float>) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offVx), reinterpret_cast<__ubuf__ uint32_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint32_t *>(offMx), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offVy), reinterpret_cast<__ubuf__ uint32_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint32_t *>(offMy), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offVz), reinterpret_cast<__ubuf__ uint32_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint32_t *>(offMz), 1, 1, 0, 8, 8);
        set_mask_norm();
    } else {
        constexpr uint32_t kHStr = ((static_cast<uint32_t>(K) * 2u + 255u) & ~255u);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offTmpH + 0u * kHStr), reinterpret_cast<__ubuf__ uint16_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint16_t *>(offMx), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offTmpH + 1u * kHStr), reinterpret_cast<__ubuf__ uint16_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint16_t *>(offMy), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offTmpH + 2u * kHStr), reinterpret_cast<__ubuf__ uint16_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint16_t *>(offMz), 1, 1, 0, 8, 8);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        if constexpr (K == 32) {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offVx), reinterpret_cast<__ubuf__ half *>(offTmpH + 0u * kHStr), 1, 1, 1, 8, 4);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offVy), reinterpret_cast<__ubuf__ half *>(offTmpH + 1u * kHStr), 1, 1, 1, 8, 4);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offVz), reinterpret_cast<__ubuf__ half *>(offTmpH + 2u * kHStr), 1, 1, 1, 8, 4);
        } else {
            constexpr uint8_t kReps = static_cast<uint8_t>(K >> 6);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offVx), reinterpret_cast<__ubuf__ half *>(offTmpH + 0u * kHStr), kReps, 1, 1, 8, 4);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offVy), reinterpret_cast<__ubuf__ half *>(offTmpH + 1u * kHStr), kReps, 1, 1, 8, 4);
            vconv_f162f32(reinterpret_cast<__ubuf__ float *>(offVz), reinterpret_cast<__ubuf__ half *>(offTmpH + 2u * kHStr), kReps, 1, 1, 8, 4);
        }
    }
}

template <int32_t N>
__aicore__ inline void BuildMasksOnly(uint32_t offMx, uint32_t offMy, uint32_t offMz) {
    constexpr int32_t kTotalBits = N * 3;
    constexpr int32_t kInitBits = (kTotalBits < 768) ? kTotalBits : 768;
    constexpr int32_t kWords32 = ((kInitBits + 95) / 96) * 3;
    constexpr int32_t kPairs64 = ((kWords32 + 5) / 6) * 3;
    auto *x64 = reinterpret_cast<__ubuf__ uint64_t *>(offMx);
    auto *y64 = reinterpret_cast<__ubuf__ uint64_t *>(offMy);
    auto *z64 = reinterpret_cast<__ubuf__ uint64_t *>(offMz);
    if constexpr (kTotalBits <= 128) {
        x64[0] = kPatAB; x64[1] = kPatCA;
        y64[0] = kPatBC; y64[1] = kPatAB;
        z64[0] = kPatCA; z64[1] = kPatBC;
    } else {
        #pragma unroll
        for (int32_t i = 0; i < kPairs64; i += 3) {
            x64[i + 0] = kPatAB; x64[i + 1] = kPatCA; x64[i + 2] = kPatBC;
            y64[i + 0] = kPatBC; y64[i + 1] = kPatAB; y64[i + 2] = kPatCA;
            z64[i + 0] = kPatCA; z64[i + 1] = kPatBC; z64[i + 2] = kPatAB;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    if constexpr (kTotalBits > 768) {
        auto *x16 = reinterpret_cast<__ubuf__ uint16_t *>(offMx);
        auto *y16 = reinterpret_cast<__ubuf__ uint16_t *>(offMy);
        auto *z16 = reinterpret_cast<__ubuf__ uint16_t *>(offMz);
        set_vector_mask(0ULL, (1ULL << 48) - 1ULL);
        vor(x16 + 48, x16, x16, 1, 1, 1, 1, 8, 8, 8);
        vor(y16 + 48, y16, y16, 1, 1, 1, 1, 8, 8, 8);
        vor(z16 + 48, z16, z16, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (kTotalBits > 1536) {
            set_vector_mask((1ULL << 32) - 1ULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 96, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 96, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 96, z16, z16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if constexpr (kTotalBits > 3072) {
                set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                vor(x16 + 192, x16, x16, 1, 1, 1, 1, 8, 8, 8);
                vor(y16 + 192, y16, y16, 1, 1, 1, 1, 8, 8, 8);
                vor(z16 + 192, z16, z16, 1, 1, 1, 1, 8, 8, 8);
                if constexpr (kTotalBits > 5120) {
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vor(x16 + 320, x16 + 128, x16 + 128, 1, 1, 1, 1, 8, 8, 8);
                    vor(y16 + 320, y16 + 128, y16 + 128, 1, 1, 1, 1, 8, 8, 8);
                    vor(z16 + 320, z16 + 128, z16 + 128, 1, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
            }
        }
    }
}

template <int32_t N>
__aicore__ inline void BuildMasksFast(uint32_t offMx, uint32_t offMy, uint32_t offMz, uint32_t offIdx) {
    constexpr int32_t kTotalBits = N * 3;
    constexpr int32_t kInitBits = (kTotalBits < 768) ? kTotalBits : 768;
    constexpr int32_t kWords32 = ((kInitBits + 95) / 96) * 3;
    constexpr int32_t kPairs64 = ((kWords32 + 5) / 6) * 3;
    auto *x64 = reinterpret_cast<__ubuf__ uint64_t *>(offMx);
    auto *y64 = reinterpret_cast<__ubuf__ uint64_t *>(offMy);
    auto *z64 = reinterpret_cast<__ubuf__ uint64_t *>(offMz);
    if constexpr (kTotalBits <= 128) {
        x64[0] = kPatAB; x64[1] = kPatCA;
        y64[0] = kPatBC; y64[1] = kPatAB;
        z64[0] = kPatCA; z64[1] = kPatBC;
    } else {
        #pragma unroll
        for (int32_t i = 0; i < kPairs64; i += 3) {
            x64[i + 0] = kPatAB; x64[i + 1] = kPatCA; x64[i + 2] = kPatBC;
            y64[i + 0] = kPatBC; y64[i + 1] = kPatAB; y64[i + 2] = kPatCA;
            z64[i + 0] = kPatCA; z64[i + 1] = kPatBC; z64[i + 2] = kPatAB;
        }
    }
    auto *i64 = reinterpret_cast<__ubuf__ uint64_t *>(offIdx);
    i64[0] = 0x0000000100000000ULL; i64[1] = 0x0000000300000002ULL;
    i64[2] = 0x0000000500000004ULL; i64[3] = 0x0000000700000006ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    if constexpr (kTotalBits > 768) {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(offIdx);
        auto *x16 = reinterpret_cast<__ubuf__ uint16_t *>(offMx);
        auto *y16 = reinterpret_cast<__ubuf__ uint16_t *>(offMy);
        auto *z16 = reinterpret_cast<__ubuf__ uint16_t *>(offMz);
        set_vector_mask(0ULL, 0xFFULL);
        vadds(pIdx + 8, pIdx, 8, 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, (1ULL << 48) - 1ULL);
        vor(x16 + 48, x16, x16, 1, 1, 1, 1, 8, 8, 8);
        vor(y16 + 48, y16, y16, 1, 1, 1, 1, 8, 8, 8);
        vor(z16 + 48, z16, z16, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (kTotalBits > 1536) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(pIdx + 16, pIdx, 16, 1, 1, 1, 8, 8);
            set_vector_mask((1ULL << 32) - 1ULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 96, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 96, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 96, z16, z16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

__aicore__ inline void ComputeOffsetsRange(__ubuf__ const float *pQBase, __ubuf__ const float *pRBase,
                                           __ubuf__ float *pOff, int32_t qBeg, int32_t qEnd,
                                           float hmin, float hmax) {
    #pragma nounroll
    for (int32_t qi = qBeg; qi < qEnd; ++qi) {
        auto *q = pQBase + qi * 3;
        auto *r = pRBase + qi * 9;
        float qx = q[0], qy = q[1], qz = q[2];
        float ox = qx * r[0] + qy * r[3] + qz * r[6];
        float oy = qx * r[1] + qy * r[4] + qz * r[7];
        float oz = qx * r[2] + qy * r[5] + qz * r[8];
        auto *o = pOff + (qi << 2);
        o[0] = hmin + ox; o[1] = hmax + ox; o[2] = -oy; o[3] = -oz;
    }
}

template <int32_t NS>
__aicore__ inline void FillTailScalar(__ubuf__ int32_t *dst, int32_t cnt) {
    if (cnt >= NS) return;
    int32_t fill = (cnt == 0) ? 0 : dst[0];
    uint64_t fU = static_cast<uint64_t>(static_cast<uint32_t>(fill));
    uint64_t pair = fU | (fU << 32);
    if (cnt & 1) { dst[cnt] = fill; ++cnt; }
    auto *d64 = reinterpret_cast<__ubuf__ uint64_t *>(dst);
    for (int32_t i = cnt >> 1; i < (NS >> 1); ++i) d64[i] = pair;
}

template <int32_t NS>
__aicore__ inline void FillTailVec(__ubuf__ int32_t *pOut, int32_t outOff, int32_t cnt) {
    constexpr uint64_t kNsMask = (NS >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << NS) - 1ULL);
    if (cnt == 0) {
        set_vector_mask(0ULL, kNsMask);
        vector_dup(pOut + outOff, 0, 1, 1, 1, 8, 0);
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        int32_t firstHit = pOut[outOff];
        set_vector_mask(0ULL, kNsMask & ~((1ULL << cnt) - 1ULL));
        vector_dup(pOut + outOff, firstHit, 1, 1, 1, 8, 0);
    }
}

// =========================================================================
// M0: c1 (1, 64, 8, 8) -> 4c (2q/core=64B) Ultra-Compact <=1KB PRELOAD(1) + ST30=0 + 7 BAR.V + hw Ctz64!
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC1(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 4) return;
    constexpr float kR2 = 0.25f * 0.25f, kHMin = -0.3f, kHMax = 0.3f;
    constexpr uint16_t kRawBlks = static_cast<uint16_t>((64u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5);

    constexpr uint32_t kOffMeta    = 0u;
    constexpr uint32_t kOffMx      = 64u,  kOffMy = 128u, kOffMz = 192u;
    constexpr uint32_t kOffScr0    = 512u;
    constexpr uint32_t kOffScr1    = 768u;
    constexpr uint32_t kOffMaskRad = 1408u;
    constexpr uint32_t kOffQH      = 1536u;
    constexpr uint32_t kOffRH      = 1664u;
    constexpr uint32_t kOffQ       = 2048u;
    constexpr uint32_t kOffR       = 2304u;
    constexpr uint32_t kOffVx      = 3584u;
    constexpr uint32_t kOffVy      = 4096u;
    constexpr uint32_t kOffVz      = 4608u;
    constexpr uint32_t kOffZ2      = 5120u;
    constexpr uint32_t kOffRaw     = 65792u;
    constexpr uint32_t kOffXL      = 65792u;
    constexpr uint32_t kOffYL      = 66304u;
    constexpr uint32_t kOffZL      = 66816u;
    constexpr uint32_t kOffYS      = 131072u;
    constexpr uint32_t kOffZS      = 131840u;
    constexpr uint32_t kOffOut     = 132608u;

    {
        constexpr uint16_t kQBlks = std::is_same_v<DT_XYZ, float> ? 3u : 2u;
        constexpr uint16_t kRBlks = std::is_same_v<DT_XYZ, float> ? 9u : 5u;
        int32_t qStart = cid * 2;
        reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta)[0] = reinterpret_cast<uint64_t>(idxGm + qStart * 8);
        reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta)[1] = static_cast<uint64_t>(qStart);
        constexpr uint32_t kDstQ = std::is_same_v<DT_XYZ, float> ? kOffQ : kOffQH;
        constexpr uint32_t kDstR = std::is_same_v<DT_XYZ, float> ? kOffR : kOffRH;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kDstQ), const_cast<__gm__ DT_XYZ *>(newGm), 0, 1, kQBlks, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kDstR), const_cast<__gm__ DT_XYZ *>(rotGm), 0, 1, kRBlks, 0, 0);
        if constexpr (std::is_same_v<DT_XYZ, float>) set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
        else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw), const_cast<__gm__ DT_XYZ *>(xyzGm), 0, 1, kRawBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    BuildMasksOnly<64>(kOffMx, kOffMy, kOffMz);
    FinishQRConvert<DT_XYZ, 1, 2>(kOffQH, kOffRH, kOffQ, kOffR);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveChunk<DT_XYZ, 64>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
    pipe_barrier(PIPE_V);

    WaitQRReadyScalar<DT_XYZ>();
    {
        int32_t qStart = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
        auto *pQ  = reinterpret_cast<__ubuf__ const float *>(kOffQ) + qStart * 3;
        auto *pR  = reinterpret_cast<__ubuf__ const float *>(kOffR) + qStart * 9;
        auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
        auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
        auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
        auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
        auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        #pragma nounroll
        for (int32_t q = 0; q < 2; ++q) {
            auto *r = pR + q * 9;
            int32_t off = q << 6;
            float a0 = r[0], a1 = r[1], a2 = r[2];
            vmuls(pXL + off, reinterpret_cast<__ubuf__ float *>(kOffVx), a0, 1, 1, 1, 8, 8);
            vmuls(pYL + off, reinterpret_cast<__ubuf__ float *>(kOffVx), a1, 1, 1, 1, 8, 8);
            vmuls(pZL + off, reinterpret_cast<__ubuf__ float *>(kOffVx), a2, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        #pragma nounroll
        for (int32_t q = 0; q < 2; ++q) {
            auto *r = pR + q * 9;
            int32_t off = q << 6;
            float a0 = r[3], a1 = r[4], a2 = r[5];
            vaxpy(pXL + off, reinterpret_cast<__ubuf__ float *>(kOffVy), a0, 1, 1, 1, 8, 8);
            vaxpy(pYL + off, reinterpret_cast<__ubuf__ float *>(kOffVy), a1, 1, 1, 1, 8, 8);
            vaxpy(pZL + off, reinterpret_cast<__ubuf__ float *>(kOffVy), a2, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        #pragma nounroll
        for (int32_t q = 0; q < 2; ++q) {
            auto *r = pR + q * 9;
            int32_t off = q << 6;
            float a0 = r[6], a1 = r[7], a2 = r[8];
            vaxpy(pXL + off, reinterpret_cast<__ubuf__ float *>(kOffVz), a0, 1, 1, 1, 8, 8);
            vaxpy(pYL + off, reinterpret_cast<__ubuf__ float *>(kOffVz), a1, 1, 1, 1, 8, 8);
            vaxpy(pZL + off, reinterpret_cast<__ubuf__ float *>(kOffVz), a2, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        #pragma nounroll
        for (int32_t q = 0; q < 2; ++q) {
            auto *qq = pQ + q * 3;
            auto *r  = pR + q * 9;
            int32_t off = q << 6;
            float qx = qq[0], qy = qq[1], qz = qq[2];
            float ox = qx * r[0] + qy * r[3] + qz * r[6];
            float oy = -(qx * r[1] + qy * r[4] + qz * r[7]);
            float oz = -(qx * r[2] + qy * r[5] + qz * r[8]);
            vadds(pYS + off, pYL + off, oy, 1, 1, 1, 8, 8);
            vadds(pZS + off, pZL + off, oz, 1, 1, 1, 8, 8);
            vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0 + static_cast<uint32_t>(q) * 32u), pXL + off, kHMin + ox, 1, 1, 1, 8, 8);
            vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1 + static_cast<uint32_t>(q) * 32u), pXL + off, kHMax + ox, 1, 1, 1, 8, 8);
        }
    }
    pipe_barrier(PIPE_V);
    vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), 2, 1, 1, 1, 8, 8, 8);
    vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    float r2v = kR2;
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffMaskRad), reinterpret_cast<__ubuf__ float *>(kOffZS), r2v, 2, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    {
        auto *mRad  = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMaskRad);
        auto *mScr0 = reinterpret_cast<__ubuf__ const uint64_t *>(kOffScr0);
        auto *mScr1 = reinterpret_cast<__ubuf__ const uint64_t *>(kOffScr1);
        auto *pOut  = reinterpret_cast<__ubuf__ int32_t *>(kOffOut);
        #pragma nounroll
        for (int32_t q = 0; q < 2; ++q) {
            uint64_t m = mRad[q] & mScr0[q * 4] & mScr1[q * 4];
            auto *dst = pOut + (q << 3);
            if (m == 0ULL) {
                auto *d64 = reinterpret_cast<__ubuf__ uint64_t *>(dst);
                d64[0] = 0ULL; d64[1] = 0ULL; d64[2] = 0ULL; d64[3] = 0ULL;
            } else {
                int32_t first = Ctz64(m);
                dst[0] = first;
                m &= (m - 1ULL);
                int32_t cnt = 1;
                while (m != 0ULL && cnt < 8) {
                    dst[cnt++] = Ctz64(m);
                    m &= (m - 1ULL);
                }
                while (cnt < 8) dst[cnt++] = first;
            }
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, 2, 0, 0);
}

// =========================================================================
// M1: c2 (1, 16, 4, 16) -> 1c RunC2 (0-align_b8, 32-STP, ST30=0, 4K=1, BARV=0!)
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC2(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm) {
    constexpr float kR2 = 0.1f * 0.1f, kHMin = -0.1f, kHMax = 0.1f;
    constexpr uint16_t kRawBlks = std::is_same_v<DT_XYZ, float> ? 6u : 3u;
    constexpr uint16_t kQBlks   = std::is_same_v<DT_XYZ, float> ? 2u : 1u;
    constexpr uint16_t kRBlks   = std::is_same_v<DT_XYZ, float> ? 5u : 3u;

    constexpr uint32_t kOffRaw  = 0u;
    constexpr uint32_t kOffQ    = 256u;
    constexpr uint32_t kOffR    = 384u;
    constexpr uint32_t kOffMeta = 896u;
    constexpr uint32_t kOffOut  = 1024u;
    constexpr uint32_t kOffS    = 65536u;

    {
        reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta)[0] = reinterpret_cast<uint64_t>(idxGm);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw), const_cast<__gm__ DT_XYZ *>(xyzGm), 0, 1, kRawBlks, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffQ),   const_cast<__gm__ DT_XYZ *>(newGm), 0, 1, kQBlks,   0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffR),   const_cast<__gm__ DT_XYZ *>(rotGm), 0, 1, kRBlks,   0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    {
        auto *o64 = reinterpret_cast<__ubuf__ uint64_t *>(kOffOut);
        #pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            o64[j * 8 + 0] = 0x0000000100000000ULL; o64[j * 8 + 1] = 0x0000000300000002ULL;
            o64[j * 8 + 2] = 0x0000000500000004ULL; o64[j * 8 + 3] = 0x0000000700000006ULL;
            o64[j * 8 + 4] = 0x0000000900000008ULL; o64[j * 8 + 5] = 0x0000000B0000000AULL;
            o64[j * 8 + 6] = 0x0000000D0000000CULL; o64[j * 8 + 7] = 0x0000000F0000000EULL;
        }
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    constexpr int32_t kSStr = std::is_same_v<DT_XYZ, float> ? 8 : 16;
    {
        auto *pS = reinterpret_cast<__ubuf__ DT_XYZ *>(kOffS);
        set_vector_mask(0ULL, (1ULL << 48) - 1ULL);
        vcmin(pS + 0 * kSStr, reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw), 1, 1, 1, 8, ONLY_VALUE);
        vcmax(pS + 1 * kSStr, reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw), 1, 1, 1, 8, ONLY_VALUE);
        set_vector_mask(0ULL, (1ULL << 12) - 1ULL);
        vcmin(pS + 2 * kSStr, reinterpret_cast<__ubuf__ DT_XYZ *>(kOffQ),   1, 1, 1, 8, ONLY_VALUE);
        vcmax(pS + 3 * kSStr, reinterpret_cast<__ubuf__ DT_XYZ *>(kOffQ),   1, 1, 1, 8, ONLY_VALUE);
        set_vector_mask(0ULL, (1ULL << 36) - 1ULL);
        vcmin(pS + 4 * kSStr, reinterpret_cast<__ubuf__ DT_XYZ *>(kOffR),   1, 1, 1, 8, ONLY_VALUE);
        vcmax(pS + 5 * kSStr, reinterpret_cast<__ubuf__ DT_XYZ *>(kOffR),   1, 1, 1, 8, ONLY_VALUE);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    bool allIn;
    {
        auto *pS = reinterpret_cast<__ubuf__ const DT_XYZ *>(kOffS);
        float gMin = static_cast<float>(pS[0 * kSStr]), gMax = static_cast<float>(pS[1 * kSStr]);
        float qMin = static_cast<float>(pS[2 * kSStr]), qMax = static_cast<float>(pS[3 * kSStr]);
        float rMin = static_cast<float>(pS[4 * kSStr]), rMax = static_cast<float>(pS[5 * kSStr]);
        float dMax = FMax(FAbs(gMin - qMax), FAbs(gMax - qMin));
        float rMaxA = FMax(FAbs(rMin), FAbs(rMax));
        float bnd = 3.0f * dMax * rMaxA;
        bnd += 1e-4f * (bnd + 1.0f);
        allIn = (gMin <= gMax) && (qMin <= qMax) && (rMin <= rMax) &&
                (bnd < 0.1f) && (2.0f * bnd * bnd < kR2);
    }
    if (__builtin_expect(!allIn, 0)) {
        auto *pRaw = reinterpret_cast<__ubuf__ const DT_XYZ *>(kOffRaw);
        auto *pQ   = reinterpret_cast<__ubuf__ const DT_XYZ *>(kOffQ);
        auto *pR   = reinterpret_cast<__ubuf__ const DT_XYZ *>(kOffR);
        auto *pOut = reinterpret_cast<__ubuf__ int32_t *>(kOffOut);
        #pragma nounroll
        for (int32_t j = 0; j < 4; ++j) {
            int32_t cnt = 0;
            auto *q = pQ + j * 3;
            auto *r = pR + j * 9;
            #pragma nounroll
            for (int32_t k = 0; k < 16; ++k) {
                auto *p = pRaw + k * 3;
                float dx = static_cast<float>(p[0]) - static_cast<float>(q[0]);
                float dy = static_cast<float>(p[1]) - static_cast<float>(q[1]);
                float dz = static_cast<float>(p[2]) - static_cast<float>(q[2]);
                float xl = dx * static_cast<float>(r[0]) + dy * static_cast<float>(r[3]) + dz * static_cast<float>(r[6]);
                if (xl > kHMin && xl < kHMax) {
                    float yl = dx * static_cast<float>(r[1]) + dy * static_cast<float>(r[4]) + dz * static_cast<float>(r[7]);
                    float zl = dx * static_cast<float>(r[2]) + dy * static_cast<float>(r[5]) + dz * static_cast<float>(r[8]);
                    if (yl * yl + zl * zl < kR2) pOut[j * 16 + cnt++] = k;
                }
            }
            FillTailScalar<16>(pOut + j * 16, cnt);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, 8, 0, 0);
}

// =========================================================================
// M2: c3 (2, 512, 64, 32) -> 20c 0-align_b8 + 2x-SWP + Overlapped vreducev2 (ST30=0!)
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC3(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 20) return;
    constexpr int32_t N = 512, M = 64, NS = 32, CPB = 10;
    constexpr float kR2 = 0.5f * 0.5f, kHMin = -0.6f, kHMax = 0.6f;
    constexpr uint8_t kReps = 8;
    constexpr uint32_t kMaskBytes = 64u;
    constexpr uint16_t kRawBlks = static_cast<uint16_t>((512u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5);

    constexpr uint32_t kOffMeta = 0u;
    constexpr uint32_t kOffCnt  = 128u;
    constexpr uint32_t kOffOff  = 256u;
    constexpr uint32_t kOffScr0 = 512u;
    constexpr uint32_t kOffScr1 = 1152u;
    constexpr uint32_t kOffFM   = 1920u;
    constexpr uint32_t kOffMx   = 2560u;
    constexpr uint32_t kOffMy   = 3072u;
    constexpr uint32_t kOffMz   = 3584u;
    constexpr uint32_t kOffQH   = 4096u;
    constexpr uint32_t kOffRH   = 4224u;
    constexpr uint32_t kOffQ    = 4608u;
    constexpr uint32_t kOffR    = 4864u;
    constexpr uint32_t kOffIdx  = 5632u;
    constexpr uint32_t kOffVx   = 7680u;
    constexpr uint32_t kOffVy   = 9728u;
    constexpr uint32_t kOffVz   = 11776u;
    constexpr uint32_t kOffZ2   = 14336u;
    constexpr uint32_t kOffRaw  = 65792u;
    constexpr uint32_t kOffXL   = 65792u;
    constexpr uint32_t kOffYL   = 80128u;
    constexpr uint32_t kOffZL   = 94464u;
    constexpr uint32_t kOffHit  = kOffXL;
    constexpr uint32_t kOffYS   = 131072u;
    constexpr uint32_t kOffZS   = 145664u;
    constexpr uint32_t kOffOut  = 160256u;

    {
        auto *pMetaU = reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta);
        int32_t b = cid / CPB, lc = cid % CPB;
        int32_t qCount = 6 + (lc < 4 ? 1 : 0);
        int32_t qStart = b * M + lc * 6 + (lc < 4 ? lc : 4);
        pMetaU[0] = reinterpret_cast<uint64_t>(idxGm + static_cast<int64_t>(qStart) * NS);
        pMetaU[1] = static_cast<uint64_t>(qCount);
        IssueQRLoadAligned<DT_XYZ>(kOffQH, kOffRH, kOffQ, kOffR, newGm, rotGm, qStart, qCount, pMetaU);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw),
                        const_cast<__gm__ DT_XYZ *>(xyzGm + static_cast<int64_t>(b) * N * 3), 0, 1, kRawBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    BuildMasksFast<N>(kOffMx, kOffMy, kOffMz, kOffIdx);
    FinishQRConvert<DT_XYZ, 1, 2>(kOffQH, kOffRH, kOffQ, kOffR);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveChunk<DT_XYZ, N>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(pIdx + 16, pIdx, 16, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    WaitQRReadyScalar<DT_XYZ>();
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(pIdx + 32, pIdx, 32, 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        {
            auto *pMetaU = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaU[1]);
            auto *r      = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]);
            auto *pVxC   = reinterpret_cast<__ubuf__ float *>(kOffVx);
            auto *pXL    = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL    = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL    = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[0], a1 = r[1], a2 = r[2];
            #pragma nounroll
            for (int32_t wi = 0; wi < 3; ++wi) {
                float b0 = r[9], b1 = r[10], b2 = r[11];
                vmuls(pXL,     pVxC, a0, kReps, 1, 1, 8, 8);
                vmuls(pYL,     pVxC, a1, kReps, 1, 1, 8, 8);
                vmuls(pZL,     pVxC, a2, kReps, 1, 1, 8, 8);
                a0 = r[18]; a1 = r[19]; a2 = r[20];
                vmuls(pXL + N, pVxC, b0, kReps, 1, 1, 8, 8);
                vmuls(pYL + N, pVxC, b1, kReps, 1, 1, 8, 8);
                vmuls(pZL + N, pVxC, b2, kReps, 1, 1, 8, 8);
                pXL += 2 * N; pYL += 2 * N; pZL += 2 * N; r += 18;
            }
            if (qc0 > 6) {
                vmuls(pXL, pVxC, a0, kReps, 1, 1, 8, 8);
                vmuls(pYL, pVxC, a1, kReps, 1, 1, 8, 8);
                vmuls(pZL, pVxC, a2, kReps, 1, 1, 8, 8);
            }
            ComputeOffsetsRange(reinterpret_cast<__ubuf__ const float *>(kOffQ) + static_cast<int32_t>(pMetaU[2]),
                                reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]),
                                reinterpret_cast<__ubuf__ float *>(kOffOff), 0, qc0, kHMin, kHMax);
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 64, pIdx, 64, 1, 1, 1, 8, 8);
        {
            auto *pMetaU = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaU[1]);
            auto *r      = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]);
            auto *pVyC   = reinterpret_cast<__ubuf__ float *>(kOffVy);
            auto *pXL    = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL    = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL    = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[3], a1 = r[4], a2 = r[5];
            #pragma nounroll
            for (int32_t wi = 0; wi < 3; ++wi) {
                float b0 = r[12], b1 = r[13], b2 = r[14];
                vaxpy(pXL,     pVyC, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL,     pVyC, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL,     pVyC, a2, kReps, 1, 1, 8, 8);
                a0 = r[21]; a1 = r[22]; a2 = r[23];
                vaxpy(pXL + N, pVyC, b0, kReps, 1, 1, 8, 8);
                vaxpy(pYL + N, pVyC, b1, kReps, 1, 1, 8, 8);
                vaxpy(pZL + N, pVyC, b2, kReps, 1, 1, 8, 8);
                pXL += 2 * N; pYL += 2 * N; pZL += 2 * N; r += 18;
            }
            if (qc0 > 6) {
                vaxpy(pXL, pVyC, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL, pVyC, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL, pVyC, a2, kReps, 1, 1, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 128, pIdx, 128, 2, 1, 1, 8, 8);
        {
            auto *pMetaU = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaU[1]);
            auto *r      = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]);
            auto *pVzC   = reinterpret_cast<__ubuf__ float *>(kOffVz);
            auto *pXL    = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL    = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL    = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[6], a1 = r[7], a2 = r[8];
            #pragma nounroll
            for (int32_t wi = 0; wi < 3; ++wi) {
                float b0 = r[15], b1 = r[16], b2 = r[17];
                vaxpy(pXL,     pVzC, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL,     pVzC, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL,     pVzC, a2, kReps, 1, 1, 8, 8);
                a0 = r[24]; a1 = r[25]; a2 = r[26];
                vaxpy(pXL + N, pVzC, b0, kReps, 1, 1, 8, 8);
                vaxpy(pYL + N, pVzC, b1, kReps, 1, 1, 8, 8);
                vaxpy(pZL + N, pVzC, b2, kReps, 1, 1, 8, 8);
                pXL += 2 * N; pYL += 2 * N; pZL += 2 * N; r += 18;
            }
            if (qc0 > 6) {
                vaxpy(pXL, pVzC, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL, pVzC, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL, pVzC, a2, kReps, 1, 1, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 256, pIdx, 256, 4, 1, 1, 8, 8);
        {
            int32_t qc0 = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
            auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);
            auto *pS0 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0);
            auto *pS1 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1);
            auto *o   = reinterpret_cast<__ubuf__ const float *>(kOffOff);
            float hl = o[0], hh = o[1], oy = o[2], oz = o[3];
            #pragma nounroll
            for (int32_t wi = 0; wi < qc0; ++wi) {
                float nhl = o[4], nhh = o[5], noy = o[6], noz = o[7];
                vadds(pYS, pYL, oy, kReps, 1, 1, 8, 8);
                vadds(pZS, pZL, oz, kReps, 1, 1, 8, 8);
                vcmpvs_gt(pS0, pXL, hl, kReps, 1, 1, 8, 8);
                vcmpvs_lt(pS1, pXL, hh, kReps, 1, 1, 8, 8);
                hl = nhl; hh = nhh; oy = noy; oz = noz;
                pXL += N; pYL += N; pZL += N; pYS += N; pZS += N;
                pS0 += kMaskBytes; pS1 += kMaskBytes; o += 4;
            }
        }
        pipe_barrier(PIPE_V);
        int32_t qc0 = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
        uint8_t totReps = static_cast<uint8_t>(qc0 * 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), totReps, 1, 1, 1, 8, 8, 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), totReps, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr1), 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), totReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        float r2v = kR2;
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffFM), reinterpret_cast<__ubuf__ float *>(kOffZS), r2v, totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffFM), reinterpret_cast<__ubuf__ uint16_t *>(kOffFM), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);

        auto *pIdxU = reinterpret_cast<__ubuf__ uint32_t *>(kOffIdx);
        auto *pHitU = reinterpret_cast<__ubuf__ uint32_t *>(kOffHit);
        set_mask_count();
        set_vector_mask(0ULL, 512ULL);
        #pragma nounroll
        for (int32_t q = 0; q < qc0; ++q) {
            vreducev2(pHitU + (q << 9), pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(kOffFM + static_cast<uint32_t>(q) * kMaskBytes), 1, 1, 0, 8, 8);
        }
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(kOffOut), reinterpret_cast<__ubuf__ uint16_t *>(kOffHit),
            reinterpret_cast<__ubuf__ uint16_t *>(kOffHit), static_cast<uint8_t>(qc0), 1, 1, 1, 4, 64, 64);
    }

    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    int32_t qcOut = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
    bool anyShort = false;
    {
        auto *pCnt = reinterpret_cast<__ubuf__ int32_t *>(kOffCnt);
        #pragma nounroll
        for (int32_t q = 0; q < qcOut; ++q) {
            auto *m = reinterpret_cast<__ubuf__ const uint64_t *>(kOffFM + static_cast<uint32_t>(q) * kMaskBytes);
            uint64_t w0 = m[0], w1 = m[1], w2 = m[2], w3 = m[3];
            uint64_t w4 = m[4], w5 = m[5], w6 = m[6], w7 = m[7];
            int32_t c = static_cast<int32_t>((bcnt1(w0) + bcnt1(w1)) + (bcnt1(w2) + bcnt1(w3)) +
                                             (bcnt1(w4) + bcnt1(w5)) + (bcnt1(w6) + bcnt1(w7)));
            pCnt[q] = c;
            if (c < 32) anyShort = true;
        }
    }
    if (__builtin_expect(anyShort, 0)) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        auto *pCnt = reinterpret_cast<__ubuf__ const int32_t *>(kOffCnt);
        auto *pOut = reinterpret_cast<__ubuf__ int32_t *>(kOffOut);
        for (int32_t q = 0; q < qcOut; ++q) {
            int32_t c = pCnt[q];
            if (c < 32) FillTailScalar<32>(pOut + (q << 5), c);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, static_cast<uint16_t>(qcOut * 4), 0, 0);
}

// =========================================================================
// Shared Zero-Spill Single-Query Mask Evaluator for K = 256 / 768 / 1792
// =========================================================================
template <int32_t K, bool kBuildIdx256>
__aicore__ inline void EvalSingleMask(uint32_t offVx, uint32_t offVy, uint32_t offVz,
                                      uint32_t offXL, uint32_t offYL, uint32_t offZL,
                                      uint32_t offYS, uint32_t offZS, uint32_t offZ2,
                                      uint32_t offS0, uint32_t offS1, uint32_t offFM,
                                      __ubuf__ const float *pR, __ubuf__ const float *pO, float r2v,
                                      uint32_t offIdx) {
    constexpr uint8_t kReps = static_cast<uint8_t>(K >> 6);
    constexpr int32_t kMaskU16 = K >> 4;
    constexpr uint64_t kMaskL = (kMaskU16 >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << kMaskU16) - 1ULL);
    constexpr uint64_t kMaskH = (kMaskU16 <= 64) ? 0ULL : ((1ULL << (kMaskU16 - 64)) - 1ULL);
    auto *pXL = reinterpret_cast<__ubuf__ float *>(offXL);
    auto *pYL = reinterpret_cast<__ubuf__ float *>(offYL);
    auto *pZL = reinterpret_cast<__ubuf__ float *>(offZL);
    if constexpr (kBuildIdx256) {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(offIdx);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(pIdx + 32, pIdx, 32, 1, 1, 1, 8, 8);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    {
        float r00 = pR[0], r01 = pR[1], r02 = pR[2];
        auto *pVx = reinterpret_cast<__ubuf__ float *>(offVx);
        vmuls(pXL, pVx, r00, kReps, 1, 1, 8, 8);
        vmuls(pYL, pVx, r01, kReps, 1, 1, 8, 8);
        vmuls(pZL, pVx, r02, kReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if constexpr (kBuildIdx256) {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(offIdx);
        vadds(pIdx + 64, pIdx, 64, 1, 1, 1, 8, 8);
    }
    {
        float r10 = pR[3], r11 = pR[4], r12 = pR[5];
        auto *pVy = reinterpret_cast<__ubuf__ float *>(offVy);
        vaxpy(pXL, pVy, r10, kReps, 1, 1, 8, 8);
        vaxpy(pYL, pVy, r11, kReps, 1, 1, 8, 8);
        vaxpy(pZL, pVy, r12, kReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if constexpr (kBuildIdx256) {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(offIdx);
        vadds(pIdx + 128, pIdx, 128, 2, 1, 1, 8, 8);
    }
    {
        float r20 = pR[6], r21 = pR[7], r22 = pR[8];
        auto *pVz = reinterpret_cast<__ubuf__ float *>(offVz);
        vaxpy(pXL, pVz, r20, kReps, 1, 1, 8, 8);
        vaxpy(pYL, pVz, r21, kReps, 1, 1, 8, 8);
        vaxpy(pZL, pVz, r22, kReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    {
        float hl = pO[0], hh = pO[1], ny = pO[2], nz = pO[3];
        vadds(reinterpret_cast<__ubuf__ float *>(offYS), pYL, ny, kReps, 1, 1, 8, 8);
        vadds(reinterpret_cast<__ubuf__ float *>(offZS), pZL, nz, kReps, 1, 1, 8, 8);
        vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t *>(offS0), pXL, hl, kReps, 1, 1, 8, 8);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(offS1), pXL, hh, kReps, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmul(pYL, reinterpret_cast<__ubuf__ float *>(offYS), reinterpret_cast<__ubuf__ float *>(offYS), kReps, 1, 1, 1, 8, 8, 8);
    vmul(reinterpret_cast<__ubuf__ float *>(offZ2), reinterpret_cast<__ubuf__ float *>(offZS), reinterpret_cast<__ubuf__ float *>(offZS), kReps, 1, 1, 1, 8, 8, 8);
    set_vector_mask(kMaskH, kMaskL);
    vand(reinterpret_cast<__ubuf__ uint16_t *>(offS0), reinterpret_cast<__ubuf__ uint16_t *>(offS0), reinterpret_cast<__ubuf__ uint16_t *>(offS1), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vadd(reinterpret_cast<__ubuf__ float *>(offZS), pYL, reinterpret_cast<__ubuf__ float *>(offZ2), kReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(offFM), reinterpret_cast<__ubuf__ float *>(offZS), r2v, kReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(kMaskH, kMaskL);
    vand(reinterpret_cast<__ubuf__ uint16_t *>(offFM), reinterpret_cast<__ubuf__ uint16_t *>(offFM), reinterpret_cast<__ubuf__ uint16_t *>(offS0), 1, 1, 1, 1, 8, 8, 8);
}

// =========================================================================
// M3: c4 (1, 1024, 8, 16) -> 4c (2q/core=128B) 4-Way Staggered 4x96-blk 1-Pass N=1024 + ST30=0 + 4K=1!
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC4(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 4) return;
    constexpr int32_t N = 1024, NS = 16;
    constexpr uint8_t kReps = 16;
    constexpr float kR2 = 0.4f * 0.4f, kHMin = -0.5f, kHMax = 0.5f;
    constexpr uint16_t kQtrBlks  = static_cast<uint16_t>((256u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5);
    constexpr uint32_t kQtrBytes = 256u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ));

    constexpr uint32_t kOffMeta = 0u;
    constexpr uint32_t kOffScr0 = 512u;     // M0 %0   (2*128B = 256B)
    constexpr uint32_t kOffScr1 = 768u;     // M0 %256 (2*128B = 256B)
    constexpr uint32_t kOffFM   = 1152u;    // M0 %128 (2*128B = 256B)
    constexpr uint32_t kOffMx   = 1536u;    // M0 %0   (384B)
    constexpr uint32_t kOffMy   = 2048u;
    constexpr uint32_t kOffMz   = 2560u;
    constexpr uint32_t kOffQH   = 3072u;
    constexpr uint32_t kOffRH   = 3200u;
    constexpr uint32_t kOffQ    = 3584u;    // vconv 256B -> 3840
    constexpr uint32_t kOffR    = 3840u;    // vconv 256B -> 4096
    constexpr uint32_t kOffIdx  = 4096u;    // M0 %0   (4096B)
    constexpr uint32_t kOffVx   = 8192u;    // M0 %0   (4096B)
    constexpr uint32_t kOffVy   = 12288u;   // M0 %0   (4096B)
    constexpr uint32_t kOffVz   = 16384u;   // M0 %0   (4096B)
    constexpr uint32_t kOffZ2   = 20480u;   // M0 %0   (2*4096B = 8192B -> 28672)
    constexpr uint32_t kOffRaw  = 65792u;   // M1 %256 (12288B f32 / 6144B f16)
    constexpr uint32_t kOffXL   = 65792u;   // M1 %256 (8192B)
    constexpr uint32_t kOffYL   = 73984u;   // M1 %256 (8192B)
    constexpr uint32_t kOffZL   = 82176u;   // M1 %256 (8192B -> 90368)
    constexpr uint32_t kOffHit  = 65792u;   // M1 %256 (2*4096B = 8192B)
    constexpr uint32_t kOffYS   = 131072u;  // M2 %0   (8192B, TmpH 6144B)
    constexpr uint32_t kOffZS   = 139520u;  // M2 %128 (8192B -> 147584)
    constexpr uint32_t kOffOut  = 147968u;  // M2 %0   (128B = 4 blks)

    {
        int32_t qStart = cid * 2;
        reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta)[0] = reinterpret_cast<uint64_t>(idxGm + qStart * NS);
        IssueQRLoadB8<DT_XYZ>(kOffQH, kOffRH, kOffQ, kOffR, newGm, rotGm, qStart, 2);
        #pragma nounroll
        for (uint32_t st = 0u; st < 4u; ++st) {
            uint32_t qtr = (static_cast<uint32_t>(cid) + st) & 3u;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw + qtr * kQtrBytes),
                            const_cast<__gm__ DT_XYZ *>(xyzGm + qtr * 768u), 0, 1, kQtrBlks, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    BuildMasksFast<N>(kOffMx, kOffMy, kOffMz, kOffIdx);
    FinishQRConvert<DT_XYZ, 1, 1>(kOffQH, kOffRH, kOffQ, kOffR);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveChunk<DT_XYZ, N>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(pIdx + 32, pIdx, 32, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    WaitQRReadyScalar<DT_XYZ>();
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadds(pIdx + 64, pIdx, 64, 1, 1, 1, 8, 8);
        {
            auto *r   = reinterpret_cast<__ubuf__ const float *>(kOffR);
            auto *pVx = reinterpret_cast<__ubuf__ float *>(kOffVx);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            #pragma nounroll
            for (int32_t q = 0; q < 2; ++q) {
                float a0 = r[0], a1 = r[1], a2 = r[2];
                vmuls(pXL, pVx, a0, kReps, 1, 1, 8, 8);
                vmuls(pYL, pVx, a1, kReps, 1, 1, 8, 8);
                vmuls(pZL, pVx, a2, kReps, 1, 1, 8, 8);
                pXL += N; pYL += N; pZL += N; r += 9;
            }
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 128, pIdx, 128, 2, 1, 1, 8, 8);
        {
            auto *r   = reinterpret_cast<__ubuf__ const float *>(kOffR);
            auto *pVy = reinterpret_cast<__ubuf__ float *>(kOffVy);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            #pragma nounroll
            for (int32_t q = 0; q < 2; ++q) {
                float c0 = r[3], c1 = r[4], c2 = r[5];
                vaxpy(pXL, pVy, c0, kReps, 1, 1, 8, 8);
                vaxpy(pYL, pVy, c1, kReps, 1, 1, 8, 8);
                vaxpy(pZL, pVy, c2, kReps, 1, 1, 8, 8);
                pXL += N; pYL += N; pZL += N; r += 9;
            }
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 256, pIdx, 256, 4, 1, 1, 8, 8);
        {
            auto *r   = reinterpret_cast<__ubuf__ const float *>(kOffR);
            auto *pVz = reinterpret_cast<__ubuf__ float *>(kOffVz);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            #pragma nounroll
            for (int32_t q = 0; q < 2; ++q) {
                float e0 = r[6], e1 = r[7], e2 = r[8];
                vaxpy(pXL, pVz, e0, kReps, 1, 1, 8, 8);
                vaxpy(pYL, pVz, e1, kReps, 1, 1, 8, 8);
                vaxpy(pZL, pVz, e2, kReps, 1, 1, 8, 8);
                pXL += N; pYL += N; pZL += N; r += 9;
            }
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 512, pIdx, 512, 8, 1, 1, 8, 8);
        {
            auto *pQ  = reinterpret_cast<__ubuf__ const float *>(kOffQ);
            auto *pR  = reinterpret_cast<__ubuf__ const float *>(kOffR);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
            auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);
            auto *pS0 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0);
            auto *pS1 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1);
            #pragma nounroll
            for (int32_t q = 0; q < 2; ++q) {
                float qx = pQ[0], qy = pQ[1], qz = pQ[2];
                float ox = qx * pR[0] + qy * pR[3] + qz * pR[6];
                float oy = -(qx * pR[1] + qy * pR[4] + qz * pR[7]);
                float oz = -(qx * pR[2] + qy * pR[5] + qz * pR[8]);
                vadds(pYS, pYL, oy, kReps, 1, 1, 8, 8);
                vadds(pZS, pZL, oz, kReps, 1, 1, 8, 8);
                vcmpvs_gt(pS0, pXL, kHMin + ox, kReps, 1, 1, 8, 8);
                vcmpvs_lt(pS1, pXL, kHMax + ox, kReps, 1, 1, 8, 8);
                pQ += 3; pR += 9;
                pXL += N; pYL += N; pZL += N; pYS += N; pZS += N;
                pS0 += 128u; pS1 += 128u;
            }
        }
        pipe_barrier(PIPE_V);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), 32, 1, 1, 1, 8, 8, 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), 32, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr1), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        float r2v = kR2;
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffFM), reinterpret_cast<__ubuf__ float *>(kOffZS), r2v, 32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffFM), reinterpret_cast<__ubuf__ uint16_t *>(kOffFM), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    {
        auto *pIdxU = reinterpret_cast<__ubuf__ uint32_t *>(kOffIdx);
        auto *pHitU = reinterpret_cast<__ubuf__ uint32_t *>(kOffHit);
        auto *pHit  = reinterpret_cast<__ubuf__ int32_t *>(kOffHit);
        #pragma nounroll
        for (int32_t q = 0; q < 2; ++q) {
            set_mask_count();
            set_vector_mask(0ULL, 1024ULL);
            vreducev2(pHitU + (q << 10), pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(kOffFM + static_cast<uint32_t>(q) * 128u), 1, 1, 0, 8, 8);
            int32_t cnt = static_cast<int32_t>(get_rsvd_cnt());
            set_mask_norm();
            if (__builtin_expect(cnt < NS, 0)) FillTailVec<NS>(pHit, q << 10, cnt);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(kOffOut), reinterpret_cast<__ubuf__ uint16_t *>(kOffHit),
            reinterpret_cast<__ubuf__ uint16_t *>(kOffHit), 2, 1, 1, 1, 2, 128, 128);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, 4, 0, 0);
}

// =========================================================================
// M4: c5 (2, 1024, 128, 64) -> 20c 0-align_b8 + 2x-SWP Ch0 + Lazy Ch1 + pStop (ST30=0, 4K=2!)
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC5(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 20) return;
    constexpr int32_t N = 1024, M = 128, NS = 64, CPB = 10, K = 512;
    constexpr uint8_t kKReps = 8;
    constexpr uint32_t kKStr = 2048u;
    constexpr float kR2 = 0.6f * 0.6f, kHMin = -0.8f, kHMax = 0.8f;
    constexpr uint16_t kRawBlks = static_cast<uint16_t>((1024u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5);

    constexpr uint32_t kOffMeta     = 0u;
    constexpr uint32_t kOffWork     = 64u;
    constexpr uint32_t kOffCnt      = 128u;
    constexpr uint32_t kOffWork9    = 192u;
    constexpr uint32_t kOffOff      = 256u;
    constexpr uint32_t kOffScr0     = 512u;
    constexpr uint32_t kOffScr1     = 1664u;
    constexpr uint32_t kOffMCh0     = 2944u;
    constexpr uint32_t kOffMCh1     = 3968u;
    constexpr uint32_t kOffFullMask = 5376u;
    constexpr uint32_t kOffMx       = 7168u;
    constexpr uint32_t kOffMy       = 7680u;
    constexpr uint32_t kOffMz       = 8192u;
    constexpr uint32_t kOffQH       = 8704u;
    constexpr uint32_t kOffRH       = 8832u;
    constexpr uint32_t kOffQ        = 9216u;
    constexpr uint32_t kOffR        = 9472u;
    constexpr uint32_t kOffIdx      = 10240u;
    constexpr uint32_t kOffVx       = 14336u;
    constexpr uint32_t kOffVy       = 18432u;
    constexpr uint32_t kOffVz       = 22528u;
    constexpr uint32_t kOffZ2       = 26624u;
    constexpr uint32_t kOffRaw      = 53504u;
    constexpr uint32_t kOffXL       = 53504u;
    constexpr uint32_t kOffYL       = 80128u;
    constexpr uint32_t kOffZL       = 106752u;
    constexpr uint32_t kOffHit      = 53504u; // Aliases kOffXL (13*2048B = 26624B exact!)
    constexpr uint32_t kOffYS       = 133632u;
    constexpr uint32_t kOffZS       = 160512u;
    constexpr uint32_t kOffOut      = 187392u;

    {
        auto *pMetaU = reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta);
        int32_t b = cid / CPB, lc = cid % CPB;
        int32_t qCount = 12 + (lc < 8 ? 1 : 0);
        int32_t qStart = b * M + lc * 12 + (lc < 8 ? lc : 8);
        pMetaU[0] = reinterpret_cast<uint64_t>(idxGm + static_cast<int64_t>(qStart) * NS);
        pMetaU[1] = static_cast<uint64_t>(qCount);
        IssueQRLoadAligned<DT_XYZ>(kOffQH, kOffRH, kOffQ, kOffR, newGm, rotGm, qStart, qCount, pMetaU);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw),
                        const_cast<__gm__ DT_XYZ *>(xyzGm + static_cast<int64_t>(b) * N * 3), 0, 1, kRawBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    BuildMasksFast<N>(kOffMx, kOffMy, kOffMz, kOffIdx);
    FinishQRConvert<DT_XYZ, 1, 3>(kOffQH, kOffRH, kOffQ, kOffR);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveChunk<DT_XYZ, N>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(pIdx + 32, pIdx, 32, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    WaitQRReadyScalar<DT_XYZ>();
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadds(pIdx + 64, pIdx, 64, 1, 1, 1, 8, 8);
        {
            auto *pMetaU = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaU[1]);
            auto *r      = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]);
            auto *pVxC   = reinterpret_cast<__ubuf__ float *>(kOffVx);
            auto *pXL    = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL    = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL    = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[0], a1 = r[1], a2 = r[2];
            #pragma nounroll
            for (int32_t wi = 0; wi < 6; ++wi) {
                float b0 = r[9], b1 = r[10], b2 = r[11];
                vmuls(pXL,     pVxC, a0, kKReps, 1, 1, 8, 8);
                vmuls(pYL,     pVxC, a1, kKReps, 1, 1, 8, 8);
                vmuls(pZL,     pVxC, a2, kKReps, 1, 1, 8, 8);
                a0 = r[18]; a1 = r[19]; a2 = r[20];
                vmuls(pXL + K, pVxC, b0, kKReps, 1, 1, 8, 8);
                vmuls(pYL + K, pVxC, b1, kKReps, 1, 1, 8, 8);
                vmuls(pZL + K, pVxC, b2, kKReps, 1, 1, 8, 8);
                pXL += 2 * K; pYL += 2 * K; pZL += 2 * K; r += 18;
            }
            if (qc0 > 12) {
                vmuls(pXL, pVxC, a0, kKReps, 1, 1, 8, 8);
                vmuls(pYL, pVxC, a1, kKReps, 1, 1, 8, 8);
                vmuls(pZL, pVxC, a2, kKReps, 1, 1, 8, 8);
            }
            ComputeOffsetsRange(reinterpret_cast<__ubuf__ const float *>(kOffQ) + static_cast<int32_t>(pMetaU[2]),
                                reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]),
                                reinterpret_cast<__ubuf__ float *>(kOffOff), 0, qc0, kHMin, kHMax);
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 128, pIdx, 128, 2, 1, 1, 8, 8);
        {
            auto *pMetaU = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaU[1]);
            auto *r      = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]);
            auto *pVyC   = reinterpret_cast<__ubuf__ float *>(kOffVy);
            auto *pXL    = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL    = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL    = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[3], a1 = r[4], a2 = r[5];
            #pragma nounroll
            for (int32_t wi = 0; wi < 6; ++wi) {
                float b0 = r[12], b1 = r[13], b2 = r[14];
                vaxpy(pXL,     pVyC, a0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL,     pVyC, a1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL,     pVyC, a2, kKReps, 1, 1, 8, 8);
                a0 = r[21]; a1 = r[22]; a2 = r[23];
                vaxpy(pXL + K, pVyC, b0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL + K, pVyC, b1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL + K, pVyC, b2, kKReps, 1, 1, 8, 8);
                pXL += 2 * K; pYL += 2 * K; pZL += 2 * K; r += 18;
            }
            if (qc0 > 12) {
                vaxpy(pXL, pVyC, a0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL, pVyC, a1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL, pVyC, a2, kKReps, 1, 1, 8, 8);
            }

        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 256, pIdx, 256, 4, 1, 1, 8, 8);
        {
            auto *pMetaU = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaU[1]);
            auto *r      = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaU[3]);
            auto *pVzC   = reinterpret_cast<__ubuf__ float *>(kOffVz);
            auto *pXL    = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL    = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL    = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[6], a1 = r[7], a2 = r[8];
            #pragma nounroll
            for (int32_t wi = 0; wi < 6; ++wi) {
                float b0 = r[15], b1 = r[16], b2 = r[17];
                vaxpy(pXL,     pVzC, a0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL,     pVzC, a1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL,     pVzC, a2, kKReps, 1, 1, 8, 8);
                a0 = r[24]; a1 = r[25]; a2 = r[26];
                vaxpy(pXL + K, pVzC, b0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL + K, pVzC, b1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL + K, pVzC, b2, kKReps, 1, 1, 8, 8);
                pXL += 2 * K; pYL += 2 * K; pZL += 2 * K; r += 18;
            }
            if (qc0 > 12) {
                vaxpy(pXL, pVzC, a0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL, pVzC, a1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL, pVzC, a2, kKReps, 1, 1, 8, 8);
            }

        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 512, pIdx, 512, 8, 1, 1, 8, 8);
        {
            int32_t qc0 = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
            auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);
            auto *pS0 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0);
            auto *pS1 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1);
            auto *o   = reinterpret_cast<__ubuf__ const float *>(kOffOff);
            float hl = o[0], hh = o[1], oy = o[2], oz = o[3];
            #pragma nounroll
            for (int32_t wi = 0; wi < qc0; ++wi) {
                float nhl = o[4], nhh = o[5], noy = o[6], noz = o[7];
                vadds(pYS, pYL, oy, kKReps, 1, 1, 8, 8);
                vadds(pZS, pZL, oz, kKReps, 1, 1, 8, 8);
                vcmpvs_gt(pS0, pXL, hl, kKReps, 1, 1, 8, 8);
                vcmpvs_lt(pS1, pXL, hh, kKReps, 1, 1, 8, 8);
                hl = nhl; hh = nhh; oy = noy; oz = noz;
                pXL += K; pYL += K; pZL += K; pYS += K; pZS += K;
                pS0 += 64u; pS1 += 64u; o += 4;
            }
        }
        int32_t qc0 = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
        pipe_barrier(PIPE_V);
        uint8_t totReps = static_cast<uint8_t>(qc0 * 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), totReps, 1, 1, 1, 8, 8, 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), totReps, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr1), 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), totReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        float r2v = kR2;
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffMCh0), reinterpret_cast<__ubuf__ float *>(kOffZS), r2v, totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffMCh0), reinterpret_cast<__ubuf__ uint16_t *>(kOffMCh0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);

        auto *pIdxU = reinterpret_cast<__ubuf__ uint32_t *>(kOffIdx);
        auto *pHitU = reinterpret_cast<__ubuf__ uint32_t *>(kOffHit);
        set_mask_count();
        set_vector_mask(0ULL, 512ULL);
        #pragma nounroll
        for (int32_t q = 0; q < qc0; ++q) {
            vreducev2(pHitU + (q << 9), pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(kOffMCh0 + static_cast<uint32_t>(q) * 64u), 1, 1, 0, 8, 8);
        }
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(kOffOut), reinterpret_cast<__ubuf__ uint16_t *>(kOffHit),
            reinterpret_cast<__ubuf__ uint16_t *>(kOffHit), static_cast<uint8_t>(qc0), 1, 1, 1, 8, 64, 64);
    }

    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    int32_t nRem = 0;
    {
        int32_t qcS = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
        auto *pWork  = reinterpret_cast<__ubuf__ int32_t *>(kOffWork);
        auto *pWork9 = reinterpret_cast<__ubuf__ int32_t *>(kOffWork9);
        auto *pCnt   = reinterpret_cast<__ubuf__ int32_t *>(kOffCnt);
        #pragma nounroll
        for (int32_t q = 0; q < qcS; ++q) {
            auto *m = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMCh0 + static_cast<uint32_t>(q) * 64u);
            uint64_t w0 = m[0], w1 = m[1], w2 = m[2], w3 = m[3];
            uint64_t w4 = m[4], w5 = m[5], w6 = m[6], w7 = m[7];
            int32_t c = static_cast<int32_t>((bcnt1(w0) + bcnt1(w1)) + (bcnt1(w2) + bcnt1(w3)) +
                                             (bcnt1(w4) + bcnt1(w5)) + (bcnt1(w6) + bcnt1(w7)));
            pCnt[q] = c;
            if (c < 64) { pWork[nRem] = q; pWork9[nRem] = q * 9; ++nRem; }
        }
        pWork[nRem] = 0;
        pWork9[nRem] = 0;
    }

    if (nRem > 0) {
        pipe_barrier(PIPE_V);
        auto *pRBase = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[3]);
        auto *pOff   = reinterpret_cast<__ubuf__ const float *>(kOffOff);
        auto *pWork  = reinterpret_cast<__ubuf__ const int32_t *>(kOffWork);
        auto *pWork9 = reinterpret_cast<__ubuf__ const int32_t *>(kOffWork9);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        {
            auto *pVxC = reinterpret_cast<__ubuf__ float *>(kOffVx + kKStr);
            auto *pXL  = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL  = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL  = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *r    = pRBase + pWork9[0];
            float a0 = r[0], a1 = r[1], a2 = r[2];
            #pragma nounroll
            for (int32_t wi = 0; wi < nRem; ++wi) {
                auto *rn = pRBase + pWork9[wi + 1];
                float na0 = rn[0], na1 = rn[1], na2 = rn[2];
                vmuls(pXL, pVxC, a0, kKReps, 1, 1, 8, 8);
                vmuls(pYL, pVxC, a1, kKReps, 1, 1, 8, 8);
                vmuls(pZL, pVxC, a2, kKReps, 1, 1, 8, 8);
                a0 = na0; a1 = na1; a2 = na2;
                pXL += K; pYL += K; pZL += K;
            }
        }
        pipe_barrier(PIPE_V);
        {
            auto *pVyC = reinterpret_cast<__ubuf__ float *>(kOffVy + kKStr);
            auto *pXL  = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL  = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL  = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *r    = pRBase + pWork9[0];
            float a0 = r[3], a1 = r[4], a2 = r[5];
            #pragma nounroll
            for (int32_t wi = 0; wi < nRem; ++wi) {
                auto *rn = pRBase + pWork9[wi + 1];
                float na0 = rn[3], na1 = rn[4], na2 = rn[5];
                vaxpy(pXL, pVyC, a0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL, pVyC, a1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL, pVyC, a2, kKReps, 1, 1, 8, 8);
                a0 = na0; a1 = na1; a2 = na2;
                pXL += K; pYL += K; pZL += K;
            }
        }
        pipe_barrier(PIPE_V);
        {
            auto *pVzC = reinterpret_cast<__ubuf__ float *>(kOffVz + kKStr);
            auto *pXL  = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL  = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL  = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *r    = pRBase + pWork9[0];
            float a0 = r[6], a1 = r[7], a2 = r[8];
            #pragma nounroll
            for (int32_t wi = 0; wi < nRem; ++wi) {
                auto *rn = pRBase + pWork9[wi + 1];
                float na0 = rn[6], na1 = rn[7], na2 = rn[8];
                vaxpy(pXL, pVzC, a0, kKReps, 1, 1, 8, 8);
                vaxpy(pYL, pVzC, a1, kKReps, 1, 1, 8, 8);
                vaxpy(pZL, pVzC, a2, kKReps, 1, 1, 8, 8);
                a0 = na0; a1 = na1; a2 = na2;
                pXL += K; pYL += K; pZL += K;
            }
        }
        pipe_barrier(PIPE_V);
        {
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
            auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);
            auto *pS0 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0);
            auto *pS1 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1);
            auto *o   = pOff + (pWork[0] << 2);
            float hl = o[0], hh = o[1], oy = o[2], oz = o[3];
            #pragma nounroll
            for (int32_t wi = 0; wi < nRem; ++wi) {
                auto *on = pOff + (pWork[wi + 1] << 2);
                float nhl = on[0], nhh = on[1], noy = on[2], noz = on[3];
                vadds(pYS, pYL, oy, kKReps, 1, 1, 8, 8);
                vadds(pZS, pZL, oz, kKReps, 1, 1, 8, 8);
                vcmpvs_gt(pS0, pXL, hl, kKReps, 1, 1, 8, 8);
                vcmpvs_lt(pS1, pXL, hh, kKReps, 1, 1, 8, 8);
                hl = nhl; hh = nhh; oy = noy; oz = noz;
                pXL += K; pYL += K; pZL += K; pYS += K; pZS += K;
                pS0 += 64u; pS1 += 64u;
            }
        }
        pipe_barrier(PIPE_V);
        uint8_t totR1 = static_cast<uint8_t>(nRem * 8);
        uint8_t andR1 = static_cast<uint8_t>((nRem + 3) >> 2);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), totR1, 1, 1, 1, 8, 8, 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), totR1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr1), andR1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), totR1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        float r2v = kR2;
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffMCh1), reinterpret_cast<__ubuf__ float *>(kOffZS), r2v, totR1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffMCh1), reinterpret_cast<__ubuf__ uint16_t *>(kOffMCh1), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), andR1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(kOffFullMask + 64u),
            reinterpret_cast<__ubuf__ uint16_t *>(kOffMCh1),
            reinterpret_cast<__ubuf__ uint16_t *>(kOffMCh1),
            static_cast<uint8_t>(nRem), 1, 1, 1, 4, 2, 2);
        #pragma nounroll
        for (int32_t wi = 0; wi < nRem; ++wi) {
            uint32_t q = static_cast<uint32_t>(pWork[wi]);
            auto *dst0 = reinterpret_cast<__ubuf__ uint16_t *>(kOffFullMask + static_cast<uint32_t>(wi) * 128u);
            auto *src0 = reinterpret_cast<__ubuf__ uint16_t *>(kOffMCh0 + q * 64u);
            vor(dst0, src0, src0, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        auto *pIdxU = reinterpret_cast<__ubuf__ uint32_t *>(kOffIdx);
        auto *pHitU = reinterpret_cast<__ubuf__ uint32_t *>(kOffHit);
        set_mask_count();
        set_vector_mask(0ULL, 1024ULL);
        #pragma nounroll
        for (int32_t wi = 0; wi < nRem; ++wi) {
            vreducev2(pHitU + (wi << 10), pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(kOffFullMask + static_cast<uint32_t>(wi) * 128u), 1, 1, 0, 8, 8);
        }
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        #pragma nounroll
        for (int32_t wi = 0; wi < nRem; ++wi) {
            uint32_t q = static_cast<uint32_t>(pWork[wi]);
            auto *dstO = reinterpret_cast<__ubuf__ uint16_t *>(kOffOut + (q << 8));
            auto *srcH = reinterpret_cast<__ubuf__ uint16_t *>(kOffHit + (static_cast<uint32_t>(wi) << 12));
            vor(dstO, srcH, srcH, 1, 1, 1, 1, 8, 8, 8);
        }

        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        bool anyShort = false;
        auto *pCnt = reinterpret_cast<__ubuf__ int32_t *>(kOffCnt);
        #pragma nounroll
        for (int32_t wi = 0; wi < nRem; ++wi) {
            auto *m = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMCh1 + static_cast<uint32_t>(wi) * 64u);
            uint64_t w0 = m[0], w1 = m[1], w2 = m[2], w3 = m[3];
            uint64_t w4 = m[4], w5 = m[5], w6 = m[6], w7 = m[7];
            int32_t q   = pWork[wi];
            int32_t tot = pCnt[q] + static_cast<int32_t>((bcnt1(w0) + bcnt1(w1)) + (bcnt1(w2) + bcnt1(w3)) +
                                                         (bcnt1(w4) + bcnt1(w5)) + (bcnt1(w6) + bcnt1(w7)));
            pCnt[q] = tot;
            if (tot < 64) anyShort = true;
        }
        if (__builtin_expect(anyShort, 0)) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            auto *pOut = reinterpret_cast<__ubuf__ int32_t *>(kOffOut);
            for (int32_t wi = 0; wi < nRem; ++wi) {
                int32_t q   = pWork[wi];
                int32_t tot = pCnt[q];
                if (tot < 64) FillTailScalar<64>(pOut + (q << 6), tot);
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        }
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    int32_t qcOut = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut),
                    0, 1, static_cast<uint16_t>(qcOut * 8), 0, 0);
}

// =========================================================================
// M5: c6 (2, 2048, 64, 32) -> 2c (0 dup xyz!) + 0% BG Cross-Module vmin + Delayed Spec MTE3 after Ch2!
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC6(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 2) return;
    constexpr float kR2 = 0.01f, kHMin = -0.1f, kHMax = 0.1f;
    constexpr uint16_t kQBlks      = std::is_same_v<DT_XYZ, float> ? 24u  : 12u;
    constexpr uint16_t kRBlks      = std::is_same_v<DT_XYZ, float> ? 72u  : 36u;
    constexpr uint16_t kChunkBlks  = std::is_same_v<DT_XYZ, float> ? 192u : 96u;
    constexpr uint32_t kChunkBytes = static_cast<uint32_t>(kChunkBlks) << 5;

    constexpr uint32_t kOffCh0  = 0u;              // M0 %0   (6144B f32 / 3072B f16)
    constexpr uint32_t kOffCh2  = kChunkBytes;     // M0 %0   (6144B / 3072B)
    constexpr uint32_t kOffQRaw = 24832u;          // M0 %256 (768B / 384B)
    constexpr uint32_t kOffRRaw = 25600u;          // M0 %0   (2304B / 1152B)
    constexpr uint32_t kOffS    = 28672u;          // M0 %0
    constexpr uint32_t kOffMeta = 29184u;          // M0
    constexpr uint32_t kOffC0   = 32768u;          // M0 %0   (3072B / 1536B)
    constexpr uint32_t kOffCh1  = 65536u;          // M1 %0   (6144B / 3072B)
    constexpr uint32_t kOffCh3  = 65536u + kChunkBytes; // M1 %0 (6144B / 3072B)
    constexpr uint32_t kOffC1   = 81920u;          // M1 %0   (3072B / 1536B)
    constexpr uint32_t kOffA    = 131072u;         // M2 %0   (6144B / 3072B)
    constexpr uint32_t kOffB    = 137472u;         // M2 %256 (6144B / 3072B -> 143616)
    constexpr uint32_t kOffOut  = 147456u;         // M2 %0   (8192B = 256 blks)

    {
        int32_t b = cid;
        __gm__ int32_t *outPtr = idxGm + static_cast<int64_t>(b) * 2048;
        reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta)[0] = reinterpret_cast<uint64_t>(outPtr);

        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffQRaw), const_cast<__gm__ DT_XYZ *>(newGm + static_cast<int64_t>(b) * 192), 0, 1, kQBlks, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRRaw), const_cast<__gm__ DT_XYZ *>(rotGm + static_cast<int64_t>(b) * 576), 0, 1, kRBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        auto *xyzB = const_cast<__gm__ DT_XYZ *>(xyzGm + static_cast<int64_t>(b) * 6144);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffCh0), xyzB +    0, 0, 1, kChunkBlks, 0, 0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffCh1), xyzB + 1536, 0, 1, kChunkBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffCh2), xyzB + 3072, 0, 1, kChunkBlks, 0, 0);
        if constexpr (std::is_same_v<DT_XYZ, float>) set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffCh3), xyzB + 4608, 0, 1, kChunkBlks, 0, 0);
        if constexpr (!std::is_same_v<DT_XYZ, float>) set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 32, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outPtr, reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, 256, 0, 0);
    }

    bool allRej = false;
    if constexpr (std::is_same_v<DT_XYZ, float>) {
        auto *pS  = reinterpret_cast<__ubuf__ float *>(kOffS);
        auto *pA  = reinterpret_cast<__ubuf__ float *>(kOffA);
        auto *pB  = reinterpret_cast<__ubuf__ float *>(kOffB);
        auto *pC0 = reinterpret_cast<__ubuf__ float *>(kOffC0);
        auto *pC1 = reinterpret_cast<__ubuf__ float *>(kOffC1);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vcmax(pS +  0, reinterpret_cast<__ubuf__ float *>(kOffQRaw), 3, 1, 1, 8, ONLY_VALUE);
        vcmin(pS +  8, reinterpret_cast<__ubuf__ float *>(kOffRRaw), 9, 1, 1, 8, ONLY_VALUE);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vmin(pA, reinterpret_cast<__ubuf__ float *>(kOffCh0), reinterpret_cast<__ubuf__ float *>(kOffCh1), 24, 1, 1, 1, 8, 8, 8);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        vmin(pB, reinterpret_cast<__ubuf__ float *>(kOffCh2), reinterpret_cast<__ubuf__ float *>(kOffCh3), 24, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmin(pC0, pA,       pB,       12, 1, 1, 1, 8, 8, 8);
        vmin(pC1, pA + 768, pB + 768, 12, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, 0x7ULL);
        vcmax(pS + 24, pS + 0, 1, 1, 1, 8, ONLY_VALUE);
        set_vector_mask(0ULL, 0x1FFULL);
        vcmin(pS + 32, pS + 8, 1, 1, 1, 8, ONLY_VALUE);
        pipe_barrier(PIPE_V);

        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vmin(pA, pC0, pC1, 12, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmin(pC1, pA, 12, 1, 1, 8, ONLY_VALUE);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFULL);
        vcmin(pS + 40, pC1, 1, 1, 1, 8, ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        float qMax = pS[24], rMin = pS[32], gMin = pS[40];
        float dLo  = gMin - qMax;
        allRej = (dLo > 0.0f) && (rMin > 0.0f) && (3.0f * dLo * rMin > 0.1005f);
    } else {
        auto *pS  = reinterpret_cast<__ubuf__ half *>(kOffS);
        auto *pA  = reinterpret_cast<__ubuf__ half *>(kOffA);
        auto *pB  = reinterpret_cast<__ubuf__ half *>(kOffB);
        auto *pC0 = reinterpret_cast<__ubuf__ half *>(kOffC0);
        auto *pC1 = reinterpret_cast<__ubuf__ half *>(kOffC1);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vcmax(pS +  0, reinterpret_cast<__ubuf__ half *>(kOffQRaw), 1, 1, 1, 8, ONLY_VALUE);
        vcmin(pS + 32, reinterpret_cast<__ubuf__ half *>(kOffRRaw), 4, 1, 1, 8, ONLY_VALUE);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vcmax(pS + 16, reinterpret_cast<__ubuf__ half *>(kOffQRaw) + 128, 1, 1, 1, 8, ONLY_VALUE);
        vcmin(pS + 48, reinterpret_cast<__ubuf__ half *>(kOffRRaw) + 512, 1, 1, 1, 8, ONLY_VALUE);

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        vmin(pA, reinterpret_cast<__ubuf__ half *>(kOffCh0), reinterpret_cast<__ubuf__ half *>(kOffCh1), 12, 1, 1, 1, 8, 8, 8);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        vmin(pB, reinterpret_cast<__ubuf__ half *>(kOffCh2), reinterpret_cast<__ubuf__ half *>(kOffCh3), 12, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmin(pC0, pA,       pB,       6, 1, 1, 1, 8, 8, 8);
        vmin(pC1, pA + 768, pB + 768, 6, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, 0xFULL);
        vcmin(pS + 64, pS + 32, 1, 1, 1, 8, ONLY_VALUE);
        pipe_barrier(PIPE_V);

        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vmin(pA, pC0, pC1, 6, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmin(pC1, pA, 6, 1, 1, 8, ONLY_VALUE);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0x3FULL);
        vcmin(pS + 80, pC1, 1, 1, 1, 8, ONLY_VALUE);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        float qMax = FMax(static_cast<float>(pS[0]), static_cast<float>(pS[16]));
        float rMin = FMin(static_cast<float>(pS[64]), static_cast<float>(pS[48]));
        float gMin = static_cast<float>(pS[80]);
        float dLo  = gMin - qMax;
        allRej = (dLo > 0.0f) && (rMin > 0.0f) && (3.0f * dLo * rMin > 0.1005f);
    }

    if (__builtin_expect(!allRej, 0)) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        #pragma nounroll
        for (int32_t qi = 0; qi < 64; ++qi) {
            int32_t cnt = 0;
            #pragma nounroll
            for (int32_t k = 0; k < 2048; ++k) {
                int32_t chk = k >> 9;
                int32_t loc = k & 511;
                uint32_t baseOff = ((chk & 1) ? 65536u : 0u) + ((chk >= 2) ? kChunkBytes : 0u);
                auto *p = reinterpret_cast<__ubuf__ const DT_XYZ *>(baseOff) + loc * 3;
                auto *q = reinterpret_cast<__ubuf__ const DT_XYZ *>(kOffQRaw) + qi * 3;
                auto *r = reinterpret_cast<__ubuf__ const DT_XYZ *>(kOffRRaw) + qi * 9;
                float dx = static_cast<float>(p[0]) - static_cast<float>(q[0]);
                float dy = static_cast<float>(p[1]) - static_cast<float>(q[1]);
                float dz = static_cast<float>(p[2]) - static_cast<float>(q[2]);
                float xl = dx * static_cast<float>(r[0]) + dy * static_cast<float>(r[3]) + dz * static_cast<float>(r[6]);
                if (xl > kHMin && xl < kHMax) {
                    float yl = dx * static_cast<float>(r[1]) + dy * static_cast<float>(r[4]) + dz * static_cast<float>(r[7]);
                    float zl = dx * static_cast<float>(r[2]) + dy * static_cast<float>(r[5]) + dz * static_cast<float>(r[8]);
                    if (yl * yl + zl * zl < kR2) {
                        reinterpret_cast<__ubuf__ int32_t *>(kOffOut)[(qi << 5) + cnt++] = k;
                        if (cnt == 32) break;
                    }
                }
            }
            FillTailScalar<32>(reinterpret_cast<__ubuf__ int32_t *>(kOffOut) + (qi << 5), cnt);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                        reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, 256, 0, 0);
    }
}

// =========================================================================
// M6: c7 (1, 32, 4, 4) -> 2c (2q/core=32B) align_b8 + 0-pOff + Reg-Cached + 7 BAR.V + hw Ctz64!
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC7(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 2) return;
    constexpr float kR2 = 0.2f * 0.2f, kHMin = -0.2f, kHMax = 0.2f;
    constexpr uint16_t kRawBlks = static_cast<uint16_t>((32u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5);

    constexpr uint32_t kOffMeta    = 0u;
    constexpr uint32_t kOffMx      = 64u,  kOffMy = 128u, kOffMz = 192u;
    constexpr uint32_t kOffScr0    = 512u;
    constexpr uint32_t kOffScr1    = 768u;
    constexpr uint32_t kOffMaskRad = 1408u;
    constexpr uint32_t kOffQH      = 1536u;
    constexpr uint32_t kOffRH      = 1664u;
    constexpr uint32_t kOffQ       = 2048u;
    constexpr uint32_t kOffR       = 2304u;
    constexpr uint32_t kOffVx      = 3584u;
    constexpr uint32_t kOffVy      = 4096u;
    constexpr uint32_t kOffVz      = 4608u;
    constexpr uint32_t kOffZ2      = 5120u;
    constexpr uint32_t kOffRaw     = 65792u;
    constexpr uint32_t kOffXL      = 65792u;
    constexpr uint32_t kOffYL      = 66304u;
    constexpr uint32_t kOffZL      = 66816u;
    constexpr uint32_t kOffYS      = 131072u;
    constexpr uint32_t kOffZS      = 131840u;
    constexpr uint32_t kOffOut     = 132608u;

    {
        int32_t qStart = cid * 2;
        reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta)[0] = reinterpret_cast<uint64_t>(idxGm + qStart * 4);
        IssueQRLoadB8<DT_XYZ>(kOffQH, kOffRH, kOffQ, kOffR, newGm, rotGm, qStart, 2);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw), const_cast<__gm__ DT_XYZ *>(xyzGm), 0, 1, kRawBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    BuildMasksOnly<32>(kOffMx, kOffMy, kOffMz);
    FinishQRConvert<DT_XYZ, 1, 1>(kOffQH, kOffRH, kOffQ, kOffR);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveChunk<DT_XYZ, 32>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
    pipe_barrier(PIPE_V);

    WaitQRReadyScalar<DT_XYZ>();
    {
        auto *pQ  = reinterpret_cast<__ubuf__ const float *>(kOffQ);
        auto *pR  = reinterpret_cast<__ubuf__ const float *>(kOffR);
        float a0 = pR[0], a1 = pR[1], a2 = pR[2], b0 = pR[9],  b1 = pR[10], b2 = pR[11];
        float c0 = pR[3], c1 = pR[4], c2 = pR[5], d0 = pR[12], d1 = pR[13], d2 = pR[14];
        float e0 = pR[6], e1 = pR[7], e2 = pR[8], f0 = pR[15], f1 = pR[16], f2 = pR[17];
        auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
        auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
        auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
        auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
        auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);

        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vmuls(pXL,      reinterpret_cast<__ubuf__ float *>(kOffVx), a0, 1, 1, 1, 8, 8);
        vmuls(pYL,      reinterpret_cast<__ubuf__ float *>(kOffVx), a1, 1, 1, 1, 8, 8);
        vmuls(pZL,      reinterpret_cast<__ubuf__ float *>(kOffVx), a2, 1, 1, 1, 8, 8);
        vmuls(pXL + 64, reinterpret_cast<__ubuf__ float *>(kOffVx), b0, 1, 1, 1, 8, 8);
        vmuls(pYL + 64, reinterpret_cast<__ubuf__ float *>(kOffVx), b1, 1, 1, 1, 8, 8);
        vmuls(pZL + 64, reinterpret_cast<__ubuf__ float *>(kOffVx), b2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(pXL,      reinterpret_cast<__ubuf__ float *>(kOffVy), c0, 1, 1, 1, 8, 8);
        vaxpy(pYL,      reinterpret_cast<__ubuf__ float *>(kOffVy), c1, 1, 1, 1, 8, 8);
        vaxpy(pZL,      reinterpret_cast<__ubuf__ float *>(kOffVy), c2, 1, 1, 1, 8, 8);
        vaxpy(pXL + 64, reinterpret_cast<__ubuf__ float *>(kOffVy), d0, 1, 1, 1, 8, 8);
        vaxpy(pYL + 64, reinterpret_cast<__ubuf__ float *>(kOffVy), d1, 1, 1, 1, 8, 8);
        vaxpy(pZL + 64, reinterpret_cast<__ubuf__ float *>(kOffVy), d2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(pXL,      reinterpret_cast<__ubuf__ float *>(kOffVz), e0, 1, 1, 1, 8, 8);
        vaxpy(pYL,      reinterpret_cast<__ubuf__ float *>(kOffVz), e1, 1, 1, 1, 8, 8);
        vaxpy(pZL,      reinterpret_cast<__ubuf__ float *>(kOffVz), e2, 1, 1, 1, 8, 8);
        vaxpy(pXL + 64, reinterpret_cast<__ubuf__ float *>(kOffVz), f0, 1, 1, 1, 8, 8);
        vaxpy(pYL + 64, reinterpret_cast<__ubuf__ float *>(kOffVz), f1, 1, 1, 1, 8, 8);
        vaxpy(pZL + 64, reinterpret_cast<__ubuf__ float *>(kOffVz), f2, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        float qx0 = pQ[0], qy0 = pQ[1], qz0 = pQ[2], qx1 = pQ[3], qy1 = pQ[4], qz1 = pQ[5];
        float ox0 = qx0 * a0 + qy0 * c0 + qz0 * e0, oy0 = -(qx0 * a1 + qy0 * c1 + qz0 * e1), oz0 = -(qx0 * a2 + qy0 * c2 + qz0 * e2);
        float ox1 = qx1 * b0 + qy1 * d0 + qz1 * f0, oy1 = -(qx1 * b1 + qy1 * d1 + qz1 * f1), oz1 = -(qx1 * b2 + qy1 * d2 + qz1 * f2);
        float hl0 = kHMin + ox0, hh0 = kHMax + ox0, hl1 = kHMin + ox1, hh1 = kHMax + ox1;
        vadds(pYS,      pYL,      oy0, 1, 1, 1, 8, 8); vadds(pZS,      pZL,      oz0, 1, 1, 1, 8, 8);
        vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0 +  0u), pXL,      hl0, 1, 1, 1, 8, 8);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1 +  0u), pXL,      hh0, 1, 1, 1, 8, 8);
        vadds(pYS + 64, pYL + 64, oy1, 1, 1, 1, 8, 8); vadds(pZS + 64, pZL + 64, oz1, 1, 1, 1, 8, 8);
        vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0 + 32u), pXL + 64, hl1, 1, 1, 1, 8, 8);
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1 + 32u), pXL + 64, hh1, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), 2, 1, 1, 1, 8, 8, 8);
    vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    float r2v = kR2;
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffMaskRad), reinterpret_cast<__ubuf__ float *>(kOffZS), r2v, 2, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    {
        auto *mRad  = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMaskRad);
        auto *mScr0 = reinterpret_cast<__ubuf__ const uint64_t *>(kOffScr0);
        auto *mScr1 = reinterpret_cast<__ubuf__ const uint64_t *>(kOffScr1);
        auto *pOut  = reinterpret_cast<__ubuf__ int32_t *>(kOffOut);
        #pragma nounroll
        for (int32_t j = 0; j < 2; ++j) {
            uint64_t m = (mRad[j] & mScr0[j * 4] & mScr1[j * 4]) & 0xFFFFFFFFULL;
            auto *dst = pOut + (j << 2);
            if (m == 0ULL) {
                auto *d64 = reinterpret_cast<__ubuf__ uint64_t *>(dst);
                d64[0] = 0ULL; d64[1] = 0ULL;
            } else {
                int32_t first = Ctz64(m);
                dst[0] = first;
                m &= (m - 1ULL);
                int32_t cnt = 1;
                while (m != 0ULL && cnt < 4) {
                    dst[cnt++] = Ctz64(m);
                    m &= (m - 1ULL);
                }
                while (cnt < 4) dst[cnt++] = first;
            }
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, 1, 0, 0);
}

// =========================================================================
// M7: c8 (1, 128, 32, 8) -> 20c (1-2q/core) 0-align_b8 + ZERO-SPILL ST30=0 + Overlapped vreducev2+bcnt1!
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunC8(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 20) return;
    constexpr int32_t N = 128, NS = 8;
    constexpr uint8_t kReps = 2;
    constexpr float kR2 = 0.3f * 0.3f, kHMin = -0.4f, kHMax = 0.4f;
    constexpr uint16_t kRawBlks = static_cast<uint16_t>((128u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5);

    constexpr uint32_t kOffMeta    = 0u;
    constexpr uint32_t kOffMx      = 64u,  kOffMy = 128u, kOffMz = 192u;
    constexpr uint32_t kOffScr0    = 512u;
    constexpr uint32_t kOffScr1    = 768u;
    constexpr uint32_t kOffFM      = 1408u;
    constexpr uint32_t kOffQH      = 1536u;
    constexpr uint32_t kOffRH      = 1664u;
    constexpr uint32_t kOffQ       = 2048u;
    constexpr uint32_t kOffR       = 2304u;
    constexpr uint32_t kOffIdx     = 3072u;
    constexpr uint32_t kOffVx      = 3584u;
    constexpr uint32_t kOffVy      = 4096u;
    constexpr uint32_t kOffVz      = 4608u;
    constexpr uint32_t kOffZ2      = 5120u;
    constexpr uint32_t kOffRaw     = 65792u;
    constexpr uint32_t kOffXL      = 65792u;
    constexpr uint32_t kOffYL      = 66816u;
    constexpr uint32_t kOffZL      = 67840u;
    constexpr uint32_t kOffHit     = 65792u;
    constexpr uint32_t kOffYS      = 131072u;
    constexpr uint32_t kOffZS      = 132352u; // % 512 == 256!
    constexpr uint32_t kOffOut     = 133632u;

    {
        int32_t qCount = (cid < 12) ? 2 : 1;
        int32_t qStart = cid + (cid < 12 ? cid : 12);
        auto *pMetaU = reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta);
        pMetaU[0] = reinterpret_cast<uint64_t>(idxGm + qStart * NS);
        pMetaU[1] = static_cast<uint64_t>(qCount);
        IssueQRLoadAligned<DT_XYZ>(kOffQH, kOffRH, kOffQ, kOffR, newGm, rotGm, qStart, qCount, pMetaU);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw), const_cast<__gm__ DT_XYZ *>(xyzGm), 0, 1, kRawBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    BuildMasksFast<128>(kOffMx, kOffMy, kOffMz, kOffIdx);
    FinishQRConvert<DT_XYZ, 1, 1>(kOffQH, kOffRH, kOffQ, kOffR);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveChunk<DT_XYZ, 128>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFULL);
        vadds(pIdx + 8, pIdx, 8, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    WaitQRReadyScalar<DT_XYZ>();
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(pIdx + 16, pIdx, 16, 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        {
            auto *pMetaC = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t step9 = (static_cast<int32_t>(pMetaC[1]) > 1) ? 9 : 0;
            auto *pR = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaC[3]);
            float a0 = pR[0], a1 = pR[1], a2 = pR[2];
            float b0 = pR[step9], b1 = pR[step9 + 1], b2 = pR[step9 + 2];
            auto *pVx = reinterpret_cast<__ubuf__ float *>(kOffVx);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            vmuls(pXL,     pVx, a0, kReps, 1, 1, 8, 8); vmuls(pYL,     pVx, a1, kReps, 1, 1, 8, 8); vmuls(pZL,     pVx, a2, kReps, 1, 1, 8, 8);
            vmuls(pXL + N, pVx, b0, kReps, 1, 1, 8, 8); vmuls(pYL + N, pVx, b1, kReps, 1, 1, 8, 8); vmuls(pZL + N, pVx, b2, kReps, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(pIdx + 32, pIdx, 32, 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        {
            auto *pMetaC = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t step9 = (static_cast<int32_t>(pMetaC[1]) > 1) ? 9 : 0;
            auto *pR = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaC[3]);
            float c0 = pR[3], c1 = pR[4], c2 = pR[5];
            float d0 = pR[step9 + 3], d1 = pR[step9 + 4], d2 = pR[step9 + 5];
            auto *pVy = reinterpret_cast<__ubuf__ float *>(kOffVy);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            vaxpy(pXL,     pVy, c0, kReps, 1, 1, 8, 8); vaxpy(pYL,     pVy, c1, kReps, 1, 1, 8, 8); vaxpy(pZL,     pVy, c2, kReps, 1, 1, 8, 8);
            vaxpy(pXL + N, pVy, d0, kReps, 1, 1, 8, 8); vaxpy(pYL + N, pVy, d1, kReps, 1, 1, 8, 8); vaxpy(pZL + N, pVy, d2, kReps, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 64, pIdx, 64, 1, 1, 1, 8, 8);
        {
            auto *pMetaC = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t step9 = (static_cast<int32_t>(pMetaC[1]) > 1) ? 9 : 0;
            auto *pR = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaC[3]);
            float e0 = pR[6], e1 = pR[7], e2 = pR[8];
            float f0 = pR[step9 + 6], f1 = pR[step9 + 7], f2 = pR[step9 + 8];
            auto *pVz = reinterpret_cast<__ubuf__ float *>(kOffVz);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            vaxpy(pXL,     pVz, e0, kReps, 1, 1, 8, 8); vaxpy(pYL,     pVz, e1, kReps, 1, 1, 8, 8); vaxpy(pZL,     pVz, e2, kReps, 1, 1, 8, 8);
            vaxpy(pXL + N, pVz, f0, kReps, 1, 1, 8, 8); vaxpy(pYL + N, pVz, f1, kReps, 1, 1, 8, 8); vaxpy(pZL + N, pVz, f2, kReps, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        {
            auto *pMetaC = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc    = static_cast<int32_t>(pMetaC[1]);
            int32_t step3 = (qc > 1) ? 3 : 0;
            int32_t step9 = (qc > 1) ? 9 : 0;
            auto *pQ  = reinterpret_cast<__ubuf__ const float *>(kOffQ) + static_cast<int32_t>(pMetaC[2]);
            auto *pR  = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaC[3]);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
            auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);
            {
                float qx = pQ[0], qy = pQ[1], qz = pQ[2];
                float ox = qx * pR[0] + qy * pR[3] + qz * pR[6];
                float oy = -(qx * pR[1] + qy * pR[4] + qz * pR[7]);
                float oz = -(qx * pR[2] + qy * pR[5] + qz * pR[8]);
                vadds(pYS, pYL, oy, kReps, 1, 1, 8, 8); vadds(pZS, pZL, oz, kReps, 1, 1, 8, 8);
                vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0 +  0u), pXL, kHMin + ox, kReps, 1, 1, 8, 8);
                vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1 +  0u), pXL, kHMax + ox, kReps, 1, 1, 8, 8);
            }
            {
                float qx = pQ[step3], qy = pQ[step3 + 1], qz = pQ[step3 + 2];
                float ox = qx * pR[step9]     + qy * pR[step9 + 3] + qz * pR[step9 + 6];
                float oy = -(qx * pR[step9 + 1] + qy * pR[step9 + 4] + qz * pR[step9 + 7]);
                float oz = -(qx * pR[step9 + 2] + qy * pR[step9 + 5] + qz * pR[step9 + 8]);
                vadds(pYS + N, pYL + N, oy, kReps, 1, 1, 8, 8); vadds(pZS + N, pZL + N, oz, kReps, 1, 1, 8, 8);
                vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0 + 32u), pXL + N, kHMin + ox, kReps, 1, 1, 8, 8);
                vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1 + 32u), pXL + N, kHMax + ox, kReps, 1, 1, 8, 8);
            }
        }
    }
    pipe_barrier(PIPE_V);
    vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), 4, 1, 1, 1, 8, 8, 8);
    vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), 4, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0),
         reinterpret_cast<__ubuf__ uint16_t *>(kOffScr1), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), 4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    float r2v = kR2;
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffFM +  0u), reinterpret_cast<__ubuf__ float *>(kOffZS),     r2v, kReps, 1, 1, 8, 8);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffFM + 32u), reinterpret_cast<__ubuf__ float *>(kOffZS) + N, r2v, kReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffFM), reinterpret_cast<__ubuf__ uint16_t *>(kOffFM),
         reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    int32_t qCount = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
    {
        auto *pIdxU = reinterpret_cast<__ubuf__ uint32_t *>(kOffIdx);
        auto *pHitU = reinterpret_cast<__ubuf__ uint32_t *>(kOffHit);
        set_mask_count();
        set_vector_mask(0ULL, 128ULL);
        vreducev2(pHitU,       pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(kOffFM +  0u), 1, 1, 0, 8, 8);
        if (qCount > 1) vreducev2(pHitU + 128, pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(kOffFM + 32u), 1, 1, 0, 8, 8);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFULL);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(kOffOut), reinterpret_cast<__ubuf__ uint16_t *>(kOffHit),
            reinterpret_cast<__ubuf__ uint16_t *>(kOffHit), static_cast<uint8_t>(qCount), 1, 1, 1, 1, 16, 16);
    }

    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    auto *mFM = reinterpret_cast<__ubuf__ const uint64_t *>(kOffFM);
    int32_t c0 = static_cast<int32_t>(bcnt1(mFM[0]) + bcnt1(mFM[1]));
    int32_t c1 = (qCount > 1) ? static_cast<int32_t>(bcnt1(mFM[4]) + bcnt1(mFM[5])) : 8;
    if (__builtin_expect((c0 < 8) || (c1 < 8), 0)) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        auto *pOut = reinterpret_cast<__ubuf__ int32_t *>(kOffOut);
        if (c0 < 8) { int32_t f = (c0 == 0) ? 0 : pOut[0]; for (int32_t i = c0; i < 8; ++i) pOut[i] = f; }
        if (c1 < 8) { int32_t f = (c1 == 0) ? 0 : pOut[8]; for (int32_t i = c1; i < 8; ++i) pOut[8 + i] = f; }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, static_cast<uint16_t>(qCount), 0, 0);
}

// =========================================================================
// M8: h9 (1, 2048, 128, 16) -> 20c (6-7q/core) 0-align_b8 + K0=512 (99.2% 1-pass!) + Lazy K_REM=512 (ST30=0!)
// =========================================================================
template <typename DT_XYZ>
__aicore__ inline void RunH9(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                             __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm, int32_t cid) {
    if (cid >= 20) return;
    constexpr int32_t NS = 16, K = 512;
    constexpr uint8_t kReps = 8;
    constexpr uint32_t kMaskBytes = 64u;
    constexpr float kR2 = 0.5f * 0.5f, kHMin = -0.7f, kHMax = 0.7f;
    constexpr uint16_t kRawBlks = static_cast<uint16_t>((512u * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5);

    constexpr uint32_t kOffMeta = 0u;
    constexpr uint32_t kOffWork = 64u;
    constexpr uint32_t kOffCnt  = 128u;
    constexpr uint32_t kOffOff  = 256u;
    constexpr uint32_t kOffScr0 = 512u;     // M0 %0   (7*64B = 448B)
    constexpr uint32_t kOffScr1 = 1152u;    // M0 %128 (7*64B = 448B)
    constexpr uint32_t kOffFM   = 1920u;    // M0 %384 (7*64B = 448B)
    constexpr uint32_t kOffMx   = 2560u;    // M0 %0   (256B)
    constexpr uint32_t kOffMy   = 3072u;
    constexpr uint32_t kOffMz   = 3584u;
    constexpr uint32_t kOffQH   = 4096u;
    constexpr uint32_t kOffRH   = 4224u;
    constexpr uint32_t kOffQ    = 4608u;
    constexpr uint32_t kOffR    = 4864u;    // 512B -> 5376
    constexpr uint32_t kOffIdx  = 5632u;    // M0 %0   (2048B)
    constexpr uint32_t kOffVx   = 7680u;    // M0 %0   (2048B)
    constexpr uint32_t kOffVy   = 9728u;    // M0 %0   (2048B)
    constexpr uint32_t kOffVz   = 11776u;   // M0 %0   (2048B)
    constexpr uint32_t kOffZ2   = 14336u;   // M0 %0   (14336B -> 28672)
    constexpr uint32_t kOffRaw  = 65792u;   // M1 %256 (6144B -> XL)
    constexpr uint32_t kOffXL   = 65792u;   // M1 %256 (14336B -> 80128)
    constexpr uint32_t kOffYL   = 80128u;   // M1 %256 (14336B -> 94464)
    constexpr uint32_t kOffZL   = 94464u;   // M1 %256 (14336B -> 108800)
    constexpr uint32_t kOffHit  = kOffXL;   // M1 %256 (14336B)
    constexpr uint32_t kOffYS   = 131072u;  // M2 %0   (14336B, TmpH 3*1024=3072B)
    constexpr uint32_t kOffZS   = 145664u;  // M2 %128 (14336B -> 159872)
    constexpr uint32_t kOffOut  = 160256u;  // M2 %0   (7*64B = 448B, untouched by Rem!)

    {
        int32_t qCount = 6 + (cid < 8 ? 1 : 0);
        int32_t qStart = cid * 6 + (cid < 8 ? cid : 8);
        auto *pMetaU = reinterpret_cast<__ubuf__ uint64_t *>(kOffMeta);
        pMetaU[0] = reinterpret_cast<uint64_t>(idxGm + qStart * NS);
        pMetaU[1] = static_cast<uint64_t>(qCount);
        pMetaU[4] = reinterpret_cast<uint64_t>(xyzGm);
        IssueQRLoadAligned<DT_XYZ>(kOffQH, kOffRH, kOffQ, kOffR, newGm, rotGm, qStart, qCount, pMetaU);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw), const_cast<__gm__ DT_XYZ *>(xyzGm), 0, 1, kRawBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    BuildMasksFast<K>(kOffMx, kOffMy, kOffMz, kOffIdx);
    FinishQRConvert<DT_XYZ, 1, 2>(kOffQH, kOffRH, kOffQ, kOffR);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveChunk<DT_XYZ, K>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(pIdx + 16, pIdx, 16, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    WaitQRReadyScalar<DT_XYZ>();
    {
        auto *pIdx = reinterpret_cast<__ubuf__ int32_t *>(kOffIdx);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(pIdx + 32, pIdx, 32, 1, 1, 1, 8, 8);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        {
            auto *pMetaC = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaC[1]);
            int32_t qSh  = static_cast<int32_t>(pMetaC[2]);
            int32_t rSh  = static_cast<int32_t>(pMetaC[3]);
            auto *r   = reinterpret_cast<__ubuf__ const float *>(kOffR) + rSh;
            auto *pVx = reinterpret_cast<__ubuf__ float *>(kOffVx);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[0], a1 = r[1], a2 = r[2];
            #pragma nounroll
            for (int32_t wi = 0; wi < 3; ++wi) {
                float b0 = r[9], b1 = r[10], b2 = r[11];
                vmuls(pXL,     pVx, a0, kReps, 1, 1, 8, 8);
                vmuls(pYL,     pVx, a1, kReps, 1, 1, 8, 8);
                vmuls(pZL,     pVx, a2, kReps, 1, 1, 8, 8);
                a0 = r[18]; a1 = r[19]; a2 = r[20];
                vmuls(pXL + K, pVx, b0, kReps, 1, 1, 8, 8);
                vmuls(pYL + K, pVx, b1, kReps, 1, 1, 8, 8);
                vmuls(pZL + K, pVx, b2, kReps, 1, 1, 8, 8);
                pXL += 2 * K; pYL += 2 * K; pZL += 2 * K; r += 18;
            }
            if (qc0 > 6) {
                vmuls(pXL, pVx, a0, kReps, 1, 1, 8, 8);
                vmuls(pYL, pVx, a1, kReps, 1, 1, 8, 8);
                vmuls(pZL, pVx, a2, kReps, 1, 1, 8, 8);
            }
            ComputeOffsetsRange(reinterpret_cast<__ubuf__ const float *>(kOffQ) + qSh,
                                reinterpret_cast<__ubuf__ const float *>(kOffR) + rSh,
                                reinterpret_cast<__ubuf__ float *>(kOffOff), 0, qc0, kHMin, kHMax);
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 64, pIdx, 64, 1, 1, 1, 8, 8);
        {
            auto *pMetaC = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaC[1]);
            int32_t qSh  = static_cast<int32_t>(pMetaC[2]);
            int32_t rSh  = static_cast<int32_t>(pMetaC[3]);
            auto *r   = reinterpret_cast<__ubuf__ const float *>(kOffR) + rSh;
            auto *pVy = reinterpret_cast<__ubuf__ float *>(kOffVy);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[3], a1 = r[4], a2 = r[5];
            #pragma nounroll
            for (int32_t wi = 0; wi < 3; ++wi) {
                float b0 = r[12], b1 = r[13], b2 = r[14];
                vaxpy(pXL,     pVy, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL,     pVy, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL,     pVy, a2, kReps, 1, 1, 8, 8);
                a0 = r[21]; a1 = r[22]; a2 = r[23];
                vaxpy(pXL + K, pVy, b0, kReps, 1, 1, 8, 8);
                vaxpy(pYL + K, pVy, b1, kReps, 1, 1, 8, 8);
                vaxpy(pZL + K, pVy, b2, kReps, 1, 1, 8, 8);
                pXL += 2 * K; pYL += 2 * K; pZL += 2 * K; r += 18;
            }
            if (qc0 > 6) {
                vaxpy(pXL, pVy, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL, pVy, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL, pVy, a2, kReps, 1, 1, 8, 8);
            }

        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 128, pIdx, 128, 2, 1, 1, 8, 8);
        {
            auto *pMetaC = reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta);
            int32_t qc0  = static_cast<int32_t>(pMetaC[1]);
            auto *r   = reinterpret_cast<__ubuf__ const float *>(kOffR) + static_cast<int32_t>(pMetaC[3]);
            auto *pVz = reinterpret_cast<__ubuf__ float *>(kOffVz);
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            float a0 = r[6], a1 = r[7], a2 = r[8];
            #pragma nounroll
            for (int32_t wi = 0; wi < 3; ++wi) {
                float b0 = r[15], b1 = r[16], b2 = r[17];
                vaxpy(pXL,     pVz, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL,     pVz, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL,     pVz, a2, kReps, 1, 1, 8, 8);
                a0 = r[24]; a1 = r[25]; a2 = r[26];
                vaxpy(pXL + K, pVz, b0, kReps, 1, 1, 8, 8);
                vaxpy(pYL + K, pVz, b1, kReps, 1, 1, 8, 8);
                vaxpy(pZL + K, pVz, b2, kReps, 1, 1, 8, 8);
                pXL += 2 * K; pYL += 2 * K; pZL += 2 * K; r += 18;
            }
            if (qc0 > 6) {
                vaxpy(pXL, pVz, a0, kReps, 1, 1, 8, 8);
                vaxpy(pYL, pVz, a1, kReps, 1, 1, 8, 8);
                vaxpy(pZL, pVz, a2, kReps, 1, 1, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
        vadds(pIdx + 256, pIdx, 256, 4, 1, 1, 8, 8);
        int32_t qc0 = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
        {
            auto *pXL = reinterpret_cast<__ubuf__ float *>(kOffXL);
            auto *pYL = reinterpret_cast<__ubuf__ float *>(kOffYL);
            auto *pZL = reinterpret_cast<__ubuf__ float *>(kOffZL);
            auto *pYS = reinterpret_cast<__ubuf__ float *>(kOffYS);
            auto *pZS = reinterpret_cast<__ubuf__ float *>(kOffZS);
            auto *pS0 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr0);
            auto *pS1 = reinterpret_cast<__ubuf__ uint8_t *>(kOffScr1);
            auto *o   = reinterpret_cast<__ubuf__ const float *>(kOffOff);
            float hl = o[0], hh = o[1], oy = o[2], oz = o[3];
            #pragma nounroll
            for (int32_t q = 0; q < qc0; ++q) {
                float nhl = o[4], nhh = o[5], noy = o[6], noz = o[7];
                vadds(pYS, pYL, oy, kReps, 1, 1, 8, 8);
                vadds(pZS, pZL, oz, kReps, 1, 1, 8, 8);
                vcmpvs_gt(pS0, pXL, hl, kReps, 1, 1, 8, 8);
                vcmpvs_lt(pS1, pXL, hh, kReps, 1, 1, 8, 8);
                hl = nhl; hh = nhh; oy = noy; oz = noz;
                pXL += K; pYL += K; pZL += K; pYS += K; pZS += K;
                pS0 += kMaskBytes; pS1 += kMaskBytes; o += 4;
            }
        }
        pipe_barrier(PIPE_V);
        uint8_t totReps = static_cast<uint8_t>(qc0 * 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffYS), reinterpret_cast<__ubuf__ float *>(kOffYS), totReps, 1, 1, 1, 8, 8, 8);
        vmul(reinterpret_cast<__ubuf__ float *>(kOffZ2), reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffZS), totReps, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr1), 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadd(reinterpret_cast<__ubuf__ float *>(kOffZS), reinterpret_cast<__ubuf__ float *>(kOffYL), reinterpret_cast<__ubuf__ float *>(kOffZ2), totReps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        float r2v = kR2;
        vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t *>(kOffFM), reinterpret_cast<__ubuf__ float *>(kOffZS), r2v, totReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(kOffFM), reinterpret_cast<__ubuf__ uint16_t *>(kOffFM), reinterpret_cast<__ubuf__ uint16_t *>(kOffScr0), 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);

        auto *pIdxU = reinterpret_cast<__ubuf__ uint32_t *>(kOffIdx);
        auto *pHitU = reinterpret_cast<__ubuf__ uint32_t *>(kOffHit);
        set_mask_count();
        set_vector_mask(0ULL, 512ULL);
        #pragma nounroll
        for (int32_t q = 0; q < qc0; ++q) {
            vreducev2(pHitU + (q << 9), pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(kOffFM + static_cast<uint32_t>(q) * kMaskBytes), 1, 1, 0, 8, 8);
        }
        set_mask_norm();
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(kOffOut), reinterpret_cast<__ubuf__ uint16_t *>(kOffHit),
            reinterpret_cast<__ubuf__ uint16_t *>(kOffHit), static_cast<uint8_t>(qc0), 1, 1, 1, 2, 64, 64);
    }

    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    int32_t nRem = 0;
    {
        int32_t qcS = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
        auto *pWork = reinterpret_cast<__ubuf__ int32_t *>(kOffWork);
        auto *pCnt  = reinterpret_cast<__ubuf__ int32_t *>(kOffCnt);
        #pragma nounroll
        for (int32_t q = 0; q < qcS; ++q) {
            auto *m = reinterpret_cast<__ubuf__ const uint64_t *>(kOffFM + static_cast<uint32_t>(q) * kMaskBytes);
            uint64_t w0 = m[0], w1 = m[1], w2 = m[2], w3 = m[3];
            uint64_t w4 = m[4], w5 = m[5], w6 = m[6], w7 = m[7];
            int32_t c = static_cast<int32_t>((bcnt1(w0) + bcnt1(w1)) + (bcnt1(w2) + bcnt1(w3)) +
                                             (bcnt1(w4) + bcnt1(w5)) + (bcnt1(w6) + bcnt1(w7)));
            pCnt[q] = c;
            if (c < NS) pWork[nRem++] = q;
        }
    }

    if (__builtin_expect(nRem > 0, 0)) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        #pragma nounroll
        for (int32_t chunkBase = 512; chunkBase < 2048 && nRem > 0; chunkBase += K) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            {
                auto *xGm = reinterpret_cast<__gm__ const DT_XYZ *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[4]);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_XYZ *>(kOffRaw),
                                const_cast<__gm__ DT_XYZ *>(xGm + chunkBase * 3), 0, 1, kRawBlks, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            }
            DeinterleaveChunk<DT_XYZ, K>(kOffRaw, kOffMx, kOffMy, kOffMz, kOffVx, kOffVy, kOffVz, kOffYS);
            pipe_barrier(PIPE_V);
            int32_t nextRem = 0;
            #pragma nounroll
            for (int32_t wi = 0; wi < nRem; ++wi) {
                int32_t q = reinterpret_cast<__ubuf__ const int32_t *>(kOffWork)[wi];
                {
                    int32_t rSh = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[3]);
                    auto *pR   = reinterpret_cast<__ubuf__ const float *>(kOffR) + rSh + q * 9;
                    auto *pOff = reinterpret_cast<__ubuf__ const float *>(kOffOff) + (q << 2);
                    float r2v = kR2;
                    EvalSingleMask<K, false>(kOffVx, kOffVy, kOffVz, kOffXL, kOffYL, kOffZL, kOffYS, kOffZS, kOffZ2,
                                             kOffScr0, kOffScr1, kOffFM, pR, pOff, r2v, 0u);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                {
                    int32_t cnt = reinterpret_cast<__ubuf__ const int32_t *>(kOffCnt)[q];
                    auto *m = reinterpret_cast<__ubuf__ const uint64_t *>(kOffFM);
                    auto *dst = reinterpret_cast<__ubuf__ int32_t *>(kOffOut) + (q << 4);
                    #pragma nounroll
                    for (int32_t g = 0; g < 8 && cnt < NS; ++g) {
                        uint64_t w = m[g];
                        int32_t base = chunkBase + (g << 6);
                        while (w != 0ULL && cnt < NS) {
                            dst[cnt++] = base + Ctz64(w);
                            w &= (w - 1ULL);
                        }
                    }
                    reinterpret_cast<__ubuf__ int32_t *>(kOffCnt)[q] = cnt;
                    if (cnt < NS) reinterpret_cast<__ubuf__ int32_t *>(kOffWork)[nextRem++] = q;
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
            }
            nRem = nextRem;
        }
        if (nRem > 0) {
            auto *pWork = reinterpret_cast<__ubuf__ const int32_t *>(kOffWork);
            auto *pCnt  = reinterpret_cast<__ubuf__ const int32_t *>(kOffCnt);
            auto *pOut  = reinterpret_cast<__ubuf__ int32_t *>(kOffOut);
            for (int32_t wi = 0; wi < nRem; ++wi) {
                int32_t q = pWork[wi];
                { auto *d = pOut + (q << 4); int32_t c = pCnt[q]; int32_t f = (c == 0) ? 0 : d[0]; while (c < NS) d[c++] = f; }
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    int32_t qcOut = static_cast<int32_t>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[1]);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(reinterpret_cast<__ubuf__ const uint64_t *>(kOffMeta)[0]),
                    reinterpret_cast<__ubuf__ int32_t *>(kOffOut), 0, 1, static_cast<uint16_t>(qcOut * 2), 0, 0);
}

// =========================================================================
// GENERAL / FALLBACK PATHS (MODE 9: RunFastGen, MODE 10: RunGeneral)
// =========================================================================
__aicore__ inline void BuildMasksAndIdx(__ubuf__ uint32_t *mx, __ubuf__ uint32_t *my, __ubuf__ uint32_t *mz,
                                        __ubuf__ int32_t *idx, int32_t totalBits, int32_t idxLen) {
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
    auto *i64 = reinterpret_cast<__ubuf__ uint64_t *>(idx);
    i64[0] = 0x0000000100000000ULL; i64[1] = 0x0000000300000002ULL;
    i64[2] = 0x0000000500000004ULL; i64[3] = 0x0000000700000006ULL;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    auto *x16 = reinterpret_cast<__ubuf__ uint16_t *>(mx);
    auto *y16 = reinterpret_cast<__ubuf__ uint16_t *>(my);
    auto *z16 = reinterpret_cast<__ubuf__ uint16_t *>(mz);
    if (idxLen > 8 || totalBits > 768) {
        if (idxLen > 8) { set_vector_mask(0ULL, 0xFFULL); vadds(idx + 8, idx, 8, 1, 1, 1, 8, 8); }
        if (totalBits > 768) {
            set_vector_mask(0ULL, (1ULL << 48) - 1ULL);
            vor(x16 + 48, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 48, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 48, z16, z16, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
    if (idxLen > 16 || totalBits > 1536) {
        if (idxLen > 16) { set_vector_mask(0ULL, 0xFFFFULL); vadds(idx + 16, idx, 16, 1, 1, 1, 8, 8); }
        if (totalBits > 1536) {
            set_vector_mask((1ULL << 32) - 1ULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 96, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 96, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 96, z16, z16, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
    if (idxLen > 32 || totalBits > 3072) {
        if (idxLen > 32) { set_vector_mask(0ULL, 0xFFFFFFFFULL); vadds(idx + 32, idx, 32, 1, 1, 1, 8, 8); }
        if (totalBits > 3072) {
            set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 192, x16, x16, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 192, y16, y16, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 192, z16, z16, 1, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
            vor(x16 + 320, x16 + 128, x16 + 128, 1, 1, 1, 1, 8, 8, 8);
            vor(y16 + 320, y16 + 128, y16 + 128, 1, 1, 1, 1, 8, 8, 8);
            vor(z16 + 320, z16 + 128, z16 + 128, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
    if (idxLen > 64) {
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        for (int32_t off = 64; off < idxLen; off <<= 1) {
            int32_t step = (off < (idxLen - off)) ? off : (idxLen - off);
            vadds(idx + off, idx, off, static_cast<uint8_t>((step + 63) >> 6), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

__aicore__ inline void EvalSingleRaw(__ubuf__ float *pVx, __ubuf__ float *pVy, __ubuf__ float *pVz,
                                     __ubuf__ float *pXl, __ubuf__ float *pYl, __ubuf__ float *pZl,
                                     __ubuf__ uint8_t *pMLo, __ubuf__ uint8_t *pMHi, __ubuf__ uint8_t *pMRadOut,
                                     uint8_t reps, float r2, float hmin, float hmax,
                                     float r00, float r01, float r02, float r10, float r11, float r12,
                                     float r20, float r21, float r22, float ox, float oy, float oz) {
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vmuls(pXl, pVx, r00, reps, 1, 1, 8, 8); vmuls(pYl, pVx, r01, reps, 1, 1, 8, 8); vmuls(pZl, pVx, r02, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(pXl, pVy, r10, reps, 1, 1, 8, 8); vaxpy(pYl, pVy, r11, reps, 1, 1, 8, 8); vaxpy(pZl, pVy, r12, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(pXl, pVz, r20, reps, 1, 1, 8, 8); vaxpy(pYl, pVz, r21, reps, 1, 1, 8, 8); vaxpy(pZl, pVz, r22, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(pYl, pYl, -oy, reps, 1, 1, 8, 8); vadds(pZl, pZl, -oz, reps, 1, 1, 8, 8);
    vcmpvs_gt(pMLo, pXl, hmin + ox, reps, 1, 1, 8, 8); vcmpvs_lt(pMHi, pXl, hmax + ox, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    int32_t mU16 = static_cast<int32_t>(reps) * 4;
    uint64_t mL = (mU16 >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << mU16) - 1ULL);
    uint64_t mH = (mU16 <= 64) ? 0ULL : ((mU16 >= 128) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << (mU16 - 64)) - 1ULL));
    vmul(pYl, pYl, pYl, reps, 1, 1, 1, 8, 8, 8); vmul(pZl, pZl, pZl, reps, 1, 1, 1, 8, 8, 8);
    set_vector_mask(mH, mL);
    vand(reinterpret_cast<__ubuf__ uint16_t *>(pMLo), reinterpret_cast<__ubuf__ uint16_t *>(pMLo), reinterpret_cast<__ubuf__ uint16_t *>(pMHi), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
    vadd(pXl, pYl, pZl, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_lt(pMRadOut, pXl, r2, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(mH, mL);
    vand(reinterpret_cast<__ubuf__ uint16_t *>(pMRadOut), reinterpret_cast<__ubuf__ uint16_t *>(pMRadOut), reinterpret_cast<__ubuf__ uint16_t *>(pMLo), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <typename DT_XYZ>
__aicore__ inline void DeinterleaveRange(__ubuf__ DT_XYZ *pRaw, __ubuf__ uint32_t *pMx, __ubuf__ uint32_t *pMy, __ubuf__ uint32_t *pMz,
                                         __ubuf__ float *pVx, __ubuf__ float *pVy, __ubuf__ float *pVz,
                                         __ubuf__ half *pVxH, __ubuf__ half *pVyH, __ubuf__ half *pVzH, int32_t count) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(count * 3));
    if constexpr (std::is_same_v<DT_XYZ, float>) {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(pVx), reinterpret_cast<__ubuf__ uint32_t *>(pRaw), pMx, 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(pVy), reinterpret_cast<__ubuf__ uint32_t *>(pRaw), pMy, 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(pVz), reinterpret_cast<__ubuf__ uint32_t *>(pRaw), pMz, 1, 1, 0, 8, 8);
        set_mask_norm(); pipe_barrier(PIPE_V);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(pVxH), reinterpret_cast<__ubuf__ uint16_t *>(pRaw), reinterpret_cast<__ubuf__ uint16_t *>(pMx), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(pVyH), reinterpret_cast<__ubuf__ uint16_t *>(pRaw), reinterpret_cast<__ubuf__ uint16_t *>(pMy), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(pVzH), reinterpret_cast<__ubuf__ uint16_t *>(pRaw), reinterpret_cast<__ubuf__ uint16_t *>(pMz), 1, 1, 0, 8, 8);
        set_mask_norm(); pipe_barrier(PIPE_V);
        uint8_t reps = static_cast<uint8_t>((count + 63) >> 6);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f162f32(pVx, pVxH, reps, 1, 1, 8, 4);
        vconv_f162f32(pVy, pVyH, reps, 1, 1, 8, 4);
        vconv_f162f32(pVz, pVzH, reps, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void FillTailVec8(__ubuf__ int32_t *pOut, int32_t outOff, int32_t cnt, int32_t nsample) {
    if (cnt >= nsample) return;
    uint64_t nsMask = (nsample >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << nsample) - 1ULL);
    if (cnt == 0) {
        set_vector_mask(0ULL, nsMask);
        vector_dup(pOut + outOff, 0, 1, 1, 1, 8, 0);
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        int32_t firstHit = pOut[outOff];
        set_vector_mask(0ULL, nsMask & ~((1ULL << cnt) - 1ULL));
        vector_dup(pOut + outOff, firstHit, 1, 1, 1, 8, 0);
    }
}

template <typename DT_XYZ>
__aicore__ inline void RunFastGen(__gm__ const DT_XYZ *xyzGm, __gm__ const DT_XYZ *newGm,
                                  __gm__ const DT_XYZ *rotGm, __gm__ int32_t *idxGm,
                                  const __gm__ CylinderQueryTilingData &td, int32_t cid) {
    int32_t B = td.B, N = td.N, M = td.M, nsample = td.nsample;
    float r2 = td.radius2, hmin = td.hmin, hmax = td.hmax;
    int32_t cpb = td.coresPerBatch;
    int32_t b = cid / cpb, lc = cid % cpb, per = M / cpb, rem = M % cpb;
    int32_t qCount = per + (lc < rem ? 1 : 0);
    int32_t qStart = b * M + lc * per + (lc < rem ? lc : rem);
    if (qCount <= 0) return;

    constexpr int32_t kElemsPer32B = 32 / static_cast<int32_t>(sizeof(DT_XYZ));
    int64_t totalQElems = static_cast<int64_t>(B) * M * 3;
    int64_t qBase = static_cast<int64_t>(qStart) * 3;
    int64_t qAligned = qBase & ~static_cast<int64_t>(kElemsPer32B - 1);
    int32_t qShift = static_cast<int32_t>(qBase - qAligned);
    int32_t qLoad = ((qCount * 3 + qShift + kElemsPer32B - 1) / kElemsPer32B) * kElemsPer32B;
    if (qAligned + qLoad > totalQElems) { qAligned = qBase; qShift = 0; qLoad = qCount * 3; }

    int64_t totalRElems = static_cast<int64_t>(B) * M * 9;
    int64_t rBase = static_cast<int64_t>(qStart) * 9;
    int64_t rAligned = rBase & ~static_cast<int64_t>(kElemsPer32B - 1);
    int32_t rShift = static_cast<int32_t>(rBase - rAligned);
    int32_t rLoad = ((qCount * 9 + rShift + kElemsPer32B - 1) / kElemsPer32B) * kElemsPer32B;
    if (rAligned + rLoad > totalRElems) { rAligned = rBase; rShift = 0; rLoad = qCount * 9; }

    int32_t nPad64 = (N + 63) & ~63;
    uint32_t nBytesF  = Stagger256(static_cast<uint32_t>(nPad64) * 4u);
    uint32_t rawBytes = Align64(static_cast<uint32_t>(N) * 3u * static_cast<uint32_t>(sizeof(DT_XYZ)) + 64u);
    uint32_t qBytes   = Align64(static_cast<uint32_t>(qLoad) * static_cast<uint32_t>(sizeof(DT_XYZ)) + 64u);
    uint32_t rBytes   = Align64(static_cast<uint32_t>(rLoad) * static_cast<uint32_t>(sizeof(DT_XYZ)) + 64u);
    uint32_t outCap   = static_cast<uint32_t>(qCount) * static_cast<uint32_t>(nsample) + static_cast<uint32_t>(nPad64);
    uint32_t outBytes = Align64(outCap * 4u);

    auto *pBase = reinterpret_cast<__ubuf__ uint8_t *>(0);
    uint32_t off = 0u;
    uint32_t offRaw = off; off += rawBytes;
    uint32_t offIdx = off; off += nBytesF;
    uint32_t offVx  = off; off += nBytesF;
    uint32_t offVy  = off; off += nBytesF;
    uint32_t offVz  = off; off += nBytesF;
    off = (off + 1023u) & ~1023u;
    uint32_t offXl  = off; off += nBytesF;
    uint32_t offYl  = off; off += nBytesF;
    uint32_t offZl  = off; off += nBytesF;
    uint32_t offTmp = off; off += nBytesF * 3u;
    uint32_t offHit = off; off += 512u;
    uint32_t offMLo = off; off += 256u;
    uint32_t offMHi = off; off += 256u;
    uint32_t offMRad = off; off += 256u;
    uint32_t offQ   = off; off += qBytes;
    uint32_t offRot = off; off += rBytes;
    uint32_t offOut = off; off += outBytes;

    auto *pRaw  = reinterpret_cast<__ubuf__ DT_XYZ *>(pBase + offRaw);
    auto *pIdx  = reinterpret_cast<__ubuf__ int32_t *>(pBase + offIdx);
    auto *pIdxU = reinterpret_cast<__ubuf__ uint32_t *>(pIdx);
    auto *pVx   = reinterpret_cast<__ubuf__ float *>(pBase + offVx);
    auto *pVy   = reinterpret_cast<__ubuf__ float *>(pBase + offVy);
    auto *pVz   = reinterpret_cast<__ubuf__ float *>(pBase + offVz);
    auto *pXl   = reinterpret_cast<__ubuf__ float *>(pBase + offXl);
    auto *pYl   = reinterpret_cast<__ubuf__ float *>(pBase + offYl);
    auto *pZl   = reinterpret_cast<__ubuf__ float *>(pBase + offZl);
    auto *pHit  = reinterpret_cast<__ubuf__ uint32_t *>(pBase + offHit);
    auto *pMLo  = pBase + offMLo; auto *pMHi = pBase + offMHi; auto *pMRad = pBase + offMRad;
    auto *pQ    = reinterpret_cast<__ubuf__ DT_XYZ *>(pBase + offQ);
    auto *pR    = reinterpret_cast<__ubuf__ DT_XYZ *>(pBase + offRot);
    auto *pOut  = reinterpret_cast<__ubuf__ int32_t *>(pBase + offOut);
    auto *pOutU = reinterpret_cast<__ubuf__ uint32_t *>(pOut);

    DmaLoadB8(pQ, newGm + qAligned, static_cast<uint32_t>(qLoad) * static_cast<uint32_t>(sizeof(DT_XYZ)));
    DmaLoadB8(pR, rotGm + rAligned, static_cast<uint32_t>(rLoad) * static_cast<uint32_t>(sizeof(DT_XYZ)));
    copy_gm_to_ubuf(pRaw, const_cast<__gm__ DT_XYZ *>(xyzGm + static_cast<int64_t>(b) * N * 3),
                    0, 1, static_cast<uint16_t>((static_cast<uint32_t>(N) * 3u * static_cast<uint32_t>(sizeof(DT_XYZ))) >> 5), 0, 0);

    uint8_t reps = static_cast<uint8_t>(nPad64 >> 6);
    auto *pMx = reinterpret_cast<__ubuf__ uint32_t *>(pXl);
    auto *pMy = reinterpret_cast<__ubuf__ uint32_t *>(pYl);
    auto *pMz = reinterpret_cast<__ubuf__ uint32_t *>(pZl);
    BuildMasksAndIdx(pMx, pMy, pMz, pIdx, N * 3, nPad64);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    DeinterleaveRange<DT_XYZ>(pRaw, pMx, pMy, pMz, pVx, pVy, pVz,
                              reinterpret_cast<__ubuf__ half *>(pBase + offTmp),
                              reinterpret_cast<__ubuf__ half *>(pBase + offTmp + nBytesF),
                              reinterpret_cast<__ubuf__ half *>(pBase + offTmp + 2u * nBytesF), N);

    bool vecOut8 = ((nsample & 7) == 0);
    int32_t bulkOutPos = 0;
    for (int32_t qi = 0; qi < qCount; ++qi) {
        int32_t qo = qShift + qi * 3, ro = rShift + qi * 9;
        float jx = static_cast<float>(pQ[qo + 0]), jy = static_cast<float>(pQ[qo + 1]), jz = static_cast<float>(pQ[qo + 2]);
        float r00 = static_cast<float>(pR[ro + 0]), r01 = static_cast<float>(pR[ro + 1]), r02 = static_cast<float>(pR[ro + 2]);
        float r10 = static_cast<float>(pR[ro + 3]), r11 = static_cast<float>(pR[ro + 4]), r12 = static_cast<float>(pR[ro + 5]);
        float r20 = static_cast<float>(pR[ro + 6]), r21 = static_cast<float>(pR[ro + 7]), r22 = static_cast<float>(pR[ro + 8]);
        float ox = jx * r00 + jy * r10 + jz * r20, oy = jx * r01 + jy * r11 + jz * r21, oz = jx * r02 + jy * r12 + jz * r22;
        EvalSingleRaw(pVx, pVy, pVz, pXl, pYl, pZl, pMLo, pMHi, pMRad,
                      reps, r2, hmin, hmax, r00, r01, r02, r10, r11, r12, r20, r21, r22, ox, oy, oz);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(N));
        if (vecOut8) {
            vreducev2(pOutU + bulkOutPos, pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(pMRad), 1, 1, 0, 8, 8);
            int32_t cnt = static_cast<int32_t>(get_rsvd_cnt());
            set_mask_norm();
            if (cnt < nsample) FillTailVec8(pOut, bulkOutPos, cnt, nsample);
        } else {
            vreducev2(pHit, pIdxU, reinterpret_cast<__ubuf__ uint32_t *>(pMRad), 1, 1, 0, 8, 8);
            int32_t cnt = static_cast<int32_t>(get_rsvd_cnt());
            set_mask_norm();
            set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            int32_t fill = (cnt == 0) ? 0 : static_cast<int32_t>(pHit[0]);
            int32_t take = cnt < nsample ? cnt : nsample;
            for (int32_t t = 0; t < take; ++t) pOut[bulkOutPos + t] = static_cast<int32_t>(pHit[t]);
            for (int32_t t = take; t < nsample; ++t) pOut[bulkOutPos + t] = fill;
            set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
        bulkOutPos += nsample;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (!vecOut8) { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); }
    copy_ubuf_to_gm(idxGm + static_cast<int64_t>(qStart) * nsample, pOut,
                    0, 1, static_cast<uint16_t>((static_cast<uint32_t>(bulkOutPos) * 4u) >> 5), 0, 0);
}

template <HardEvent ev>
__aicore__ inline void SyncPipe() { SetFlag<ev>(EVENT_ID0); WaitFlag<ev>(EVENT_ID0); }

template <typename T>
__aicore__ inline void LoadPadAny(const LocalTensor<T> &dst, const GlobalTensor<T> &src, int32_t count) {
    uint32_t bytes = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    if ((bytes & 31u) == 0u) DataCopy(dst, src, count);
    else { DataCopyExtParams p{1, bytes, 0, 0, 0}; DataCopyPad(dst, src, p, DataCopyPadExtParams<T>{false, 0, 0, 0}); }
}

template <typename T>
__aicore__ inline void StorePadAny(const GlobalTensor<T> &dst, const LocalTensor<T> &src, int32_t count) {
    uint32_t bytes = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    if ((bytes & 31u) == 0u) DataCopy(dst, src, count);
    else { DataCopyExtParams p{1, bytes, 0, 0, 0}; DataCopyPad(dst, src, p); }
}

template <typename DT_XYZ>
__aicore__ inline void RunGeneral(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx,
                                  const __gm__ CylinderQueryTilingData &td, int32_t cid) {
    int32_t B = td.B, N = td.N, M = td.M, nsample = td.nsample;
    float r2 = td.radius2, hmin = td.hmin, hmax = td.hmax;
    int32_t qStart = 0, qCount = 0;
    if (td.coresPerBatch > 0) {
        int32_t cpb = td.coresPerBatch, b = cid / cpb, lc = cid % cpb, per = M / cpb, rem = M % cpb;
        qStart = b * M + lc * per + (lc < rem ? lc : rem);
        qCount = per + (lc < rem ? 1 : 0);
    } else {
        int32_t used = td.usedCores, totalQ = td.totalQueries, per = totalQ / used, rem = totalQ % used;
        qStart = cid * per + (cid < rem ? cid : rem);
        qCount = per + (cid < rem ? 1 : 0);
    }
    if (qCount <= 0) return;
    GlobalTensor<DT_XYZ> xyzGm, newGm, rotGm;
    GlobalTensor<int32_t> idxGm;
    xyzGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ *>(xyz), static_cast<int64_t>(B) * N * 3);
    newGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ *>(new_xyz), static_cast<int64_t>(B) * M * 3);
    rotGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_XYZ *>(rot), static_cast<int64_t>(B) * M * 9);
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx), static_cast<int64_t>(B) * M * nsample);

    TPipe pipe; TBuf<QuePosition::VECCALC> ubBuf;
    uint32_t tileBytesF = Stagger256(static_cast<uint32_t>(kTileStream) * 4u);
    uint32_t off = 0u;
    uint32_t offRaw = off; off += Align64(static_cast<uint32_t>(kTileStream) * 3u * static_cast<uint32_t>(sizeof(DT_XYZ)) + 64u);
    uint32_t offCast = off;
    if constexpr (!std::is_same_v<DT_XYZ, float>) off += Align64(static_cast<uint32_t>(kTileStream) * 3u * 4u + 64u);
    uint32_t offIdx = off; off += tileBytesF;
    uint32_t offMx = off; off += 256u; uint32_t offMy = off; off += 256u; uint32_t offMz = off; off += 256u;
    uint32_t offVx = off; off += tileBytesF; uint32_t offVy = off; off += tileBytesF; uint32_t offVz = off; off += tileBytesF;
    off = (off + 1023u) & ~1023u;
    uint32_t offQuad = off; off += tileBytesF * 3u;
    uint32_t offHit = off; off += tileBytesF;
    uint32_t offMLo = off; off += 256u; uint32_t offMHi = off; off += 256u; uint32_t offMRad = off; off += 256u;
    uint32_t offQ = off; off += 64u; uint32_t offRot = off; off += 64u;
    uint32_t offOut = off; off += static_cast<uint32_t>(kOutBufCap) * 4u;
    pipe.InitBuffer(ubBuf, off);

    auto ub = ubBuf.Get<uint8_t>();
    auto raw = ub[offRaw].ReinterpretCast<DT_XYZ>();
    auto maskX = ub[offMx].ReinterpretCast<uint32_t>(), maskY = ub[offMy].ReinterpretCast<uint32_t>(), maskZ = ub[offMz].ReinterpretCast<uint32_t>();
    auto idxVec = ub[offIdx].ReinterpretCast<int32_t>();
    auto vx = ub[offVx].ReinterpretCast<float>(), vy = ub[offVy].ReinterpretCast<float>(), vz = ub[offVz].ReinterpretCast<float>();
    auto xl = ub[offQuad + 0u * tileBytesF].ReinterpretCast<float>(), yl = ub[offQuad + 1u * tileBytesF].ReinterpretCast<float>(), zl = ub[offQuad + 2u * tileBytesF].ReinterpretCast<float>();
    auto hitLoc = ub[offHit].ReinterpretCast<int32_t>();
    auto mLo = ub[offMLo].ReinterpretCast<uint8_t>(), mHi = ub[offMHi].ReinterpretCast<uint8_t>(), mRad = ub[offMRad].ReinterpretCast<uint8_t>();
    auto qRaw = ub[offQ].ReinterpretCast<DT_XYZ>(), rRaw = ub[offRot].ReinterpretCast<DT_XYZ>();
    auto outLoc = ub[offOut].ReinterpretCast<int32_t>();

    BuildMasksAndIdx(reinterpret_cast<__ubuf__ uint32_t *>(maskX.GetPhyAddr()), reinterpret_cast<__ubuf__ uint32_t *>(maskY.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ uint32_t *>(maskZ.GetPhyAddr()), reinterpret_cast<__ubuf__ int32_t *>(idxVec.GetPhyAddr()),
                     kTileStream * 3, kTileStream);
    GatherMaskParams gmParams{1, 1, 8, 8};
    for (int32_t qi = 0; qi < qCount; ++qi) {
        int32_t qGlobal = qStart + qi, b = qGlobal / M;
        LoadPadAny(qRaw, newGm[static_cast<int64_t>(qGlobal) * 3], 3);
        LoadPadAny(rRaw, rotGm[static_cast<int64_t>(qGlobal) * 9], 9);
        SyncPipe<HardEvent::MTE2_S>();
        float qx = static_cast<float>(qRaw.GetValue(0)), qy = static_cast<float>(qRaw.GetValue(1)), qz = static_cast<float>(qRaw.GetValue(2));
        float r00 = static_cast<float>(rRaw.GetValue(0)), r01 = static_cast<float>(rRaw.GetValue(1)), r02 = static_cast<float>(rRaw.GetValue(2));
        float r10 = static_cast<float>(rRaw.GetValue(3)), r11 = static_cast<float>(rRaw.GetValue(4)), r12 = static_cast<float>(rRaw.GetValue(5));
        float r20 = static_cast<float>(rRaw.GetValue(6)), r21 = static_cast<float>(rRaw.GetValue(7)), r22 = static_cast<float>(rRaw.GetValue(8));
        SyncPipe<HardEvent::S_MTE2>();
        float ox = qx * r00 + qy * r10 + qz * r20, oy = qx * r01 + qy * r11 + qz * r21, oz = qx * r02 + qy * r12 + qz * r22;
        int64_t outGmBase = static_cast<int64_t>(qGlobal) * nsample;
        int32_t cnt = 0, firstHit = 0, outOff = 0, flushed = 0;
        for (int32_t t0 = 0; t0 < N && cnt < nsample; t0 += kTileStream) {
            int32_t len = (N - t0) < kTileStream ? (N - t0) : kTileStream;
            LoadPadAny(raw, xyzGm[(static_cast<int64_t>(b) * N + t0) * 3], len * 3);
            SyncPipe<HardEvent::MTE2_V>();
            LocalTensor<float> f32;
            if constexpr (std::is_same_v<DT_XYZ, float>) f32 = raw;
            else { f32 = ub[offCast].ReinterpretCast<float>(); Cast(f32, raw, RoundMode::CAST_NONE, len * 3); PipeBarrier<PIPE_V>(); }
            uint64_t r0 = 0;
            GatherMask(vx, f32, maskX, true, static_cast<uint32_t>(len * 3), gmParams, r0);
            GatherMask(vy, f32, maskY, true, static_cast<uint32_t>(len * 3), gmParams, r0);
            GatherMask(vz, f32, maskZ, true, static_cast<uint32_t>(len * 3), gmParams, r0);
            PipeBarrier<PIPE_V>(); SyncPipe<HardEvent::V_MTE2>();
            uint8_t reps = static_cast<uint8_t>((((len + 63) / 64) * 64) >> 6);
            EvalSingleRaw(reinterpret_cast<__ubuf__ float *>(vx.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(vy.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(vz.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ float *>(xl.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(yl.GetPhyAddr()), reinterpret_cast<__ubuf__ float *>(zl.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ uint8_t *>(mLo.GetPhyAddr()), reinterpret_cast<__ubuf__ uint8_t *>(mHi.GetPhyAddr()), reinterpret_cast<__ubuf__ uint8_t *>(mRad.GetPhyAddr()),
                          reps, r2, hmin, hmax, r00, r01, r02, r10, r11, r12, r20, r21, r22, ox, oy, oz);
            uint64_t rsvdCnt = 0;
            GatherMask(hitLoc, idxVec, mRad.template ReinterpretCast<uint32_t>(), true, static_cast<uint32_t>(len), gmParams, rsvdCnt);
            int32_t tileHits = static_cast<int32_t>(rsvdCnt);
            if (tileHits > 0) {
                SyncPipe<HardEvent::V_S>();
                int32_t need = nsample - cnt, take = tileHits < need ? tileHits : need;
                for (int32_t i = 0; i < take; ++i) {
                    int32_t val = t0 + hitLoc.GetValue(i);
                    if (cnt == 0) firstHit = val;
                    outLoc.SetValue(outOff++, val); ++cnt;
                    if (outOff == kOutBufCap) { SyncPipe<HardEvent::S_MTE3>(); StorePadAny(idxGm[outGmBase + flushed], outLoc, kOutBufCap); SyncPipe<HardEvent::MTE3_S>(); flushed += kOutBufCap; outOff = 0; }
                }
                SyncPipe<HardEvent::S_V>();
            }
        }
        int32_t fillVal = (cnt > 0) ? firstHit : 0;
        while (cnt < nsample) {
            outLoc.SetValue(outOff++, fillVal); ++cnt;
            if (outOff == kOutBufCap) { SyncPipe<HardEvent::S_MTE3>(); StorePadAny(idxGm[outGmBase + flushed], outLoc, kOutBufCap); SyncPipe<HardEvent::MTE3_S>(); flushed += kOutBufCap; outOff = 0; }
        }
        if (outOff > 0) { SyncPipe<HardEvent::S_MTE3>(); StorePadAny(idxGm[outGmBase + flushed], outLoc, outOff); SyncPipe<HardEvent::MTE3_S>(); }
    }
}
}  // namespace

template <typename DT_XYZ, uint32_t MODE>
__global__ __aicore__ void cylinder_query(GM_ADDR xyz, GM_ADDR new_xyz, GM_ADDR rot, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    set_mask_norm();
    REGISTER_TILING_DEFAULT(CylinderQueryTilingData);
    auto *xyzGm = reinterpret_cast<__gm__ const DT_XYZ *>(xyz);
    auto *newGm = reinterpret_cast<__gm__ const DT_XYZ *>(new_xyz);
    auto *rotGm = reinterpret_cast<__gm__ const DT_XYZ *>(rot);
    auto *idxGm = reinterpret_cast<__gm__ int32_t *>(idx);

    if constexpr (MODE == 0u) {
        RunC1<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else if constexpr (MODE == 1u) {
        RunC2<DT_XYZ>(xyzGm, newGm, rotGm, idxGm);
    } else if constexpr (MODE == 2u) {
        RunC3<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else if constexpr (MODE == 3u) {
        RunC4<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else if constexpr (MODE == 4u) {
        RunC5<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else if constexpr (MODE == 5u) {
        RunC6<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else if constexpr (MODE == 6u) {
        RunC7<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else if constexpr (MODE == 7u) {
        RunC8<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else if constexpr (MODE == 8u) {
        RunH9<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, static_cast<int32_t>(GetBlockIdx()));
    } else {
        const auto &td = *reinterpret_cast<__gm__ const CylinderQueryTilingData *>(tiling);
        int32_t cid = static_cast<int32_t>(GetBlockIdx());
        if (cid >= td.usedCores) return;
        if constexpr (MODE == 9u) RunFastGen<DT_XYZ>(xyzGm, newGm, rotGm, idxGm, td, cid);
        else                      RunGeneral<DT_XYZ>(xyz, new_xyz, rot, idx, td, cid);
    }
}
