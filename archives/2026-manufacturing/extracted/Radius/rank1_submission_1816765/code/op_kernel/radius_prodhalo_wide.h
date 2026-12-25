#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"

using namespace AscendC;

// Wide-reference single-batch 3D cooperative radius kernel (MIX_AIV_1_0, b40, 0 B workspace).
// - Phase 0: All 40 cores load Y (M <= 5120), derive identical global 2x2x2 octant & 5 Z-slab
//            cuts, and retain owned queries (~M/40) in UB (overlapped with X DMA).
// - Phase 1: Producers pack 1/40 of X into 8 r-halo 4-plane packets (8 B/pt) back-to-back and
//            emit ONE contiguous MTE3 burst + 32 B directory entry into `out`.
// - SyncAll #1.
// - Phase 2: Consumers pull their octant's 40 packets in double-buffered waves and Z-filter
//            on the fly into a resident UB Z-slab (~3.5k pts = 28 KiB).
// - SyncAll #2 (`out` is now 100% free for direct async double-row MTE3 output writes).
// - Phase 3: 100% vectorized GY x GX query binning (ZERO scalar query sort/copy loops!),
//            Y-strip -> X-cell exact query AABB filtering, 3-plane 0-conflict vector scoring,
//            exact FP32 boundary shell verification, first-K compaction, and double-buffered
//            2D MTE3 output writes. Hot Run + ScoreAndStoreWave fit in ONE 16 KiB I-Cache page.
namespace RadiusProdHalo {

constexpr int CORES = 40;
constexpr int OCTANTS = 8;
constexpr int ZSLABS = 5;
constexpr int GX = 4;
constexpr int GY = 4;

constexpr int Y_CAP_ALL = 5120;
constexpr int Q_CAP = 256;
constexpr int X_P_CAP = 1792;
constexpr int SLAB_CAP = 4608;
constexpr int STRIP_CAP = 2304;
constexpr int CELL_CAP = 1024;
constexpr int TILE_C = 512;
constexpr int STAGE_BLKS = 768;
constexpr int WAVE_PTS = STAGE_BLKS * 4;
constexpr int PACK_OUT_BLKS = 1024;
constexpr int RGB_WORDS = 512;
constexpr int DIR_BYTES = CORES * 32;

constexpr int32_t ID_BIAS = 32767;
constexpr int16_t ID_EMPTY = static_cast<int16_t>(-32768);
constexpr uint16_t HALF_NAN = 0x7E00u;
constexpr uint16_t HALF_INF = 0x7C00u;
constexpr int16_t I16_SENT = static_cast<int16_t>(-32768);

struct alignas(32) DirEntry {
    uint16_t cnt[8];
    uint16_t offBlk[8];
};
static_assert(sizeof(DirEntry) == 32);

struct alignas(32) ScoreParams {
    float r2;
    float r2LoS;
    float r2HiS;
    uint32_t ignoreSame;
    uint16_t r2LoBits;
    uint16_t r2HiBits;
    int32_t k;
    int32_t totalM;
};
static_assert(sizeof(ScoreParams) == 32);

__aicore__ inline int MinI(int a, int b) { return a < b ? a : b; }
__aicore__ inline int MaxI(int a, int b) { return a > b ? a : b; }
__aicore__ inline float AbsF(float a) { return a < 0.0f ? -a : a; }
__aicore__ inline float MinF(float a, float b) { return a < b ? a : b; }
__aicore__ inline float MaxF(float a, float b) { return a > b ? a : b; }

template <HardEvent E>
__aicore__ inline void Fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template <typename U>
__aicore__ inline __ubuf__ U *UbPtr(uint32_t off) {
    return reinterpret_cast<__ubuf__ U *>(static_cast<uintptr_t>(off));
}

template <typename DT_X>
__aicore__ inline void FetchCoord3(uint32_t dstOff, __gm__ DT_X *gm, int elemOff, int count) {
    const uint32_t offB = static_cast<uint32_t>(elemOff) * 3u * static_cast<uint32_t>(sizeof(DT_X));
    const uint32_t lenB = static_cast<uint32_t>(count) * 3u * static_cast<uint32_t>(sizeof(DT_X));
    if (((offB | lenB) & 31u) == 0u) {
        copy_gm_to_ubuf(UbPtr<void>(dstOff), gm + static_cast<int64_t>(elemOff) * 3,
                        0, 1, static_cast<uint16_t>(lenB >> 5), 0, 0);
    } else if constexpr (sizeof(DT_X) == 2) {
        copy_gm_to_ubuf_align_b16(UbPtr<void>(dstOff), gm + static_cast<int64_t>(elemOff) * 3,
                                  0, 1, lenB, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(UbPtr<void>(dstOff), gm + static_cast<int64_t>(elemOff) * 3,
                                  0, 1, lenB, 0, 0, 0, 0);
    }
}

// ============================================================================
// Unified UB Arena (<= 190 KiB < 191.75 KiB)
// ============================================================================
template <bool IsHalf>
struct Arena {
    static constexpr int Q_WAVE = IsHalf ? 16 : 8;
    static constexpr int PLANE_ELEMS = Q_WAVE * TILE_C;
    static constexpr int PLANE_BYTES = PLANE_ELEMS * (IsHalf ? 2 : 4); // 16 KiB each
    static constexpr int OUT_ROW_STRIDE = 16;
    static constexpr int OUT_HALF_BYTES = Q_WAVE * OUT_ROW_STRIDE * 8;

    alignas(32) uint32_t rgb[RGB_WORDS];                 //  2,048 B
    alignas(32) int16_t seq16[Y_CAP_ALL];                // 10,240 B
    alignas(32) DirEntry dir[CORES];                     //  1,280 B
    alignas(32) int32_t qGid[Q_CAP];                     //  1,024 B
    alignas(32) float qF[3][Q_CAP];                      //  3,072 B
    alignas(32) float qOrig[3][IsHalf ? 8 : Q_CAP];      //  3,072 B (fp32 only)
    alignas(32) uint16_t qH[3][IsHalf ? Q_CAP : 16];     //  1,536 B (fp16 only)
    alignas(32) int32_t cellGid[Q_CAP];                  //  1,024 B
    alignas(32) float cellQF[3][Q_CAP];                  //  3,072 B
    alignas(32) float cellQOrig[3][IsHalf ? 8 : Q_CAP];  //  3,072 B
    alignas(32) uint16_t cellQH[3][IsHalf ? Q_CAP : 16]; //  1,536 B
    alignas(32) float cvtF[64];                          //    256 B
    alignas(32) uint16_t cvtH[32];                       //     64 B
    alignas(32) ScoreParams sp;                          //     32 B
    alignas(32) uint8_t qXMask[GX][32];                  //    128 B
    alignas(32) uint8_t qYMask[GY][32];                  //    128 B
    alignas(32) uint8_t qCellMask[32];                   //     32 B

    union {
        struct {
            alignas(32) uint8_t xRaw[X_P_CAP * 3 * (IsHalf ? 2 : 4)];
            alignas(32) uint8_t yRaw[Y_CAP_ALL * 3 * (IsHalf ? 2 : 4)];
            alignas(32) uint8_t ySoa[3 * Y_CAP_ALL * (IsHalf ? 2 : 4)];
            alignas(32) uint8_t yMask0[1024];
            alignas(32) uint8_t yMask1[1024];
            alignas(32) float redBuf[3 * 160 + 256];
            alignas(32) float qIdxF[Q_CAP + 64];
        } p0;

        struct {
            alignas(32) uint8_t xRaw[X_P_CAP * 3 * (IsHalf ? 2 : 4)];
            alignas(32) uint8_t xSoa[3 * X_P_CAP * (IsHalf ? 2 : 4)];
            alignas(32) uint16_t xQ16[4][X_P_CAP];
            alignas(32) int32_t xTmp32[X_P_CAP];
            alignas(32) float xTmpF[X_P_CAP];
            alignas(32) uint16_t tmpX[X_P_CAP];
            alignas(32) uint8_t axisMask[6][256];
            alignas(32) uint8_t octMask[256];
            alignas(32) uint8_t tmpMask[256];
            alignas(32) uint16_t packOut[PACK_OUT_BLKS * 16];
        } p1;

        struct {
            alignas(32) uint16_t slab[4][SLAB_CAP];
            union {
                struct {
                    alignas(32) uint16_t stage[2][STAGE_BLKS * 16];
                    alignas(32) uint16_t wave[4][WAVE_PTS];
                    alignas(32) float waveZf[WAVE_PTS];
                    alignas(32) uint8_t waveMask0[512];
                    alignas(32) uint8_t waveMask1[512];
                } p2;

                struct {
                    alignas(32) uint8_t yStripMask[GY][640];
                    alignas(32) uint16_t stripID[STRIP_CAP];
                    alignas(32) uint16_t strip16[3][IsHalf ? 16 : STRIP_CAP];
                    alignas(32) uint8_t stripCoord[3 * STRIP_CAP * (IsHalf ? 2 : 4)];
                    alignas(32) uint16_t cellID[CELL_CAP];
                    alignas(32) uint8_t cellCoord[3 * CELL_CAP * (IsHalf ? 2 : 4)];
                    alignas(32) uint8_t plane0[PLANE_BYTES];
                    alignas(32) uint8_t plane1[PLANE_BYTES];
                    alignas(32) uint8_t plane2[PLANE_BYTES];
                    alignas(32) uint8_t yb0[Q_WAVE * 32];
                    alignas(32) uint8_t yb1[Q_WAVE * 32];
                    alignas(32) uint8_t yb2[Q_WAVE * 32];
                    alignas(32) uint8_t maskSure[Q_WAVE * 64];
                    alignas(32) uint8_t maskMaybe[Q_WAVE * 64];
                    alignas(32) uint8_t maskBand[Q_WAVE * 64];
                    alignas(32) uint8_t cellMasks[6][512];
                    alignas(32) int16_t hits16[Q_WAVE * 16];
                    alignas(32) uint16_t nzIdx[Q_WAVE * 16];
                    alignas(32) float shellX[64 * 8];
                    alignas(32) int64_t outBuf[2][2 * Q_WAVE * OUT_ROW_STRIDE];
                } p3;
            };
        } p23;
    };
};

static_assert(sizeof(Arena<true>) <= 194000, "FP16 ProdHalo Arena exceeds UB budget");
static_assert(sizeof(Arena<false>) <= 194000, "FP32 ProdHalo Arena exceeds UB budget");
static_assert(offsetof(Arena<false>, p23.p3.plane1) == offsetof(Arena<false>, p23.p3.plane0) + Arena<false>::PLANE_BYTES &&
              2 * Arena<false>::PLANE_BYTES >= SLAB_CAP * 4, "plane0+plane1 must hold slabYf");
static_assert(offsetof(Arena<false>, p23.p3.plane0) + 42000u <= 194000u, "Cold scratch must fit at plane0");
static_assert(offsetof(Arena<true>, p23.p3.plane0) + 42000u <= 194000u, "Cold scratch must fit at plane0");

// ============================================================================
// Cold exact streaming fallbacks (isolated from hot 16 KiB I-Cache page)
// ============================================================================
template <typename DT_X>
__attribute__((noinline, section(".radius_prodhalo_cold"))) __aicore__ void ColdExactQueryUb(
    __gm__ DT_X *xGm, __gm__ DT_X *yGm, __gm__ int64_t *outGm,
    const RadiusTilingData &t, const __ubuf__ int32_t *qListUb, int qCnt) {
    if (qCnt <= 0) return;
    constexpr int XTILE = 1024;
    constexpr uint32_t BASE = static_cast<uint32_t>(offsetof(Arena<sizeof(DT_X) == 2>, p23.p3.plane0));
    const int n = static_cast<int>(t.n);
    const int64_t m = t.m;
    const int k = static_cast<int>(t.max_num_neighbors);
    const float r2 = t.r2;
    const bool ign = t.ignore_same_index != 0u;

    auto *yRaw = UbPtr<DT_X>(BASE);
    auto *yF = UbPtr<float>(BASE + 4096u);
    auto *xRaw = UbPtr<DT_X>(BASE + 8192u);
    auto *xF = UbPtr<float>(BASE + 24576u);
    auto *outQ = UbPtr<int64_t>(BASE + 40960u);
    auto *outJ = UbPtr<int64_t>(BASE + 41472u);

    for (int qi = 0; qi < qCnt; ++qi) {
        const int gq = qListUb[qi];
        FetchCoord3<DT_X>(BASE, yGm, gq, 1);
        Fence<HardEvent::MTE2_V>();
        if constexpr (sizeof(DT_X) == 2) {
            set_mask_norm();
            set_vector_mask(0, 0xFull);
            vconv_f162f32(yF, reinterpret_cast<__ubuf__ half *>(yRaw), 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            Fence<HardEvent::V_S>();
        } else {
            Fence<HardEvent::V_S>();
            yF[0] = reinterpret_cast<__ubuf__ float *>(yRaw)[0];
            yF[1] = reinterpret_cast<__ubuf__ float *>(yRaw)[1];
            yF[2] = reinterpret_cast<__ubuf__ float *>(yRaw)[2];
        }
        const float y0 = yF[0], y1 = yF[1], y2 = yF[2];
        int found = 0;
        for (int xb = 0; xb < n && found < k; xb += XTILE) {
            const int take = MinI(XTILE, n - xb);
            Fence<HardEvent::S_MTE2>();
            FetchCoord3<DT_X>(BASE + 8192u, xGm, xb, take);
            Fence<HardEvent::MTE2_V>();
            const __ubuf__ float *xp = reinterpret_cast<__ubuf__ float *>(xRaw);
            if constexpr (sizeof(DT_X) == 2) {
                set_mask_norm();
                set_vector_mask(0, ~0ull);
                const uint8_t reps = static_cast<uint8_t>((3 * take + 63) >> 6);
                vconv_f162f32(xF, reinterpret_cast<__ubuf__ half *>(xRaw), reps, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                xp = xF;
            }
            Fence<HardEvent::V_S>();
            for (int i = 0; i < take && found < k; ++i) {
                const int gj = xb + i;
                if (ign && gj == gq) continue;
                const float dx = xp[3 * i + 0] - y0;
                const float dy = xp[3 * i + 1] - y1;
                const float dz = xp[3 * i + 2] - y2;
                if ((dx * dx + dy * dy) + dz * dz <= r2) {
                    outQ[found] = static_cast<int64_t>(gq);
                    outJ[found] = static_cast<int64_t>(gj);
                    ++found;
                }
            }
        }
        for (int s = found; s < k; ++s) {
            outQ[s] = -1;
            outJ[s] = -1;
        }
        Fence<HardEvent::S_MTE3>();
        GlobalTensor<int64_t> outT;
        outT.SetGlobalBuffer(outGm);
        LocalTensor<int64_t> lq(TPosition::VECCALC, BASE + 40960u, 32);
        LocalTensor<int64_t> lj(TPosition::VECCALC, BASE + 41472u, 32);
        const DataCopyExtParams cp{1, static_cast<uint32_t>(k * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(outT[static_cast<int64_t>(gq) * k], lq, cp);
        DataCopyPad(outT[(m + gq) * k], lj, cp);
        Fence<HardEvent::MTE3_S>();
    }
}

template <typename DT_X>
__attribute__((noinline, section(".radius_prodhalo_cold"))) __aicore__ void ColdExactRange(
    __gm__ DT_X *xGm, __gm__ DT_X *yGm, __gm__ int64_t *outGm,
    const RadiusTilingData &t, int core) {
    const int m = static_cast<int>(t.m);
    const int q0 = (core * m) / CORES;
    const int q1 = ((core + 1) * m) / CORES;
    auto *qUb = UbPtr<int32_t>(offsetof(Arena<sizeof(DT_X) == 2>, qGid));
    for (int base = q0; base < q1; base += Q_CAP) {
        const int cnt = MinI(Q_CAP, q1 - base);
        for (int i = 0; i < cnt; ++i) qUb[i] = base + i;
        ColdExactQueryUb<DT_X>(xGm, yGm, outGm, t, qUb, cnt);
    }
}

template <bool IsHalf>
__attribute__((noinline, section(".radius_prodhalo_cold"))) __aicore__ void StoreCellCold(
    __gm__ int64_t *outGm, int64_t totalM, int k, int nQ,
    const __ubuf__ int32_t *gidP, uint32_t outQOff, uint32_t outJOff) {
    GlobalTensor<int64_t> outT;
    outT.SetGlobalBuffer(outGm);
    LocalTensor<int64_t> lq(TPosition::VECCALC, outQOff, Arena<IsHalf>::Q_WAVE * 16);
    LocalTensor<int64_t> lj(TPosition::VECCALC, outJOff, Arena<IsHalf>::Q_WAVE * 16);
    const DataCopyExtParams cp{1, static_cast<uint32_t>(k * sizeof(int64_t)), 0, 0, 0};
    for (int i = 0; i < nQ; ++i) {
        const int64_t gq = gidP[i];
        DataCopyPad(outT[gq * k], lq[i * 16], cp);
        DataCopyPad(outT[(totalM + gq) * k], lj[i * 16], cp);
    }
}

template <typename DT_X, bool IsHalf>
__attribute__((noinline, section(".radius_prodhalo_cold"))) __aicore__ void FillEmptyQueriesCold(
    __gm__ int64_t *outGm, int64_t totalM, int k, int nQ, const __ubuf__ int32_t *gidP) {
    using A = Arena<IsHalf>;
    auto *negP = UbPtr<int32_t>(offsetof(A, p23.p3.plane0));
    set_mask_norm();
    set_vector_mask(0, ~0ull);
    vector_dup(negP, int32_t(-1), 1, 1, 1, 8, 0);
    Fence<HardEvent::V_MTE3>();
    GlobalTensor<int64_t> outT;
    outT.SetGlobalBuffer(outGm);
    LocalTensor<int64_t> neg64(TPosition::VECCALC, offsetof(A, p23.p3.plane0), 32);
    const DataCopyExtParams cp{1, static_cast<uint32_t>(k * sizeof(int64_t)), 0, 0, 0};
    for (int i = 0; i < nQ; ++i) {
        const int64_t gq = gidP[i];
        DataCopyPad(outT[gq * k], neg64, cp);
        DataCopyPad(outT[(totalM + gq) * k], neg64, cp);
    }
    Fence<HardEvent::MTE3_V>();
}

template <bool IsHalf>
__attribute__((noinline, section(".radius_prodhalo_cold"))) __aicore__ void ClearIgnoreSameCold(
    int nQ, int ncTile, int rowAlignU32, const __ubuf__ int32_t *gidP, const __ubuf__ int16_t *id16P) {
    using A = Arena<IsHalf>;
    auto *sureU32 = UbPtr<uint32_t>(offsetof(A, p23.p3.maskSure));
    Fence<HardEvent::V_S>();
    for (int qi = 0; qi < nQ; ++qi) {
        const int target = gidP[qi] - ID_BIAS;
        if (target < -32767 || target > 32767) continue;
        const int16_t t16 = static_cast<int16_t>(target);
        for (int j = 0; j < ncTile; ++j) {
            if (id16P[j] == t16) {
                sureU32[qi * rowAlignU32 + (j >> 5)] &= ~(1u << (j & 31));
            }
        }
    }
    Fence<HardEvent::S_V>();
}

template <bool IsHalf>
__aicore__ inline void FloatToHalfSmall(int count) {
    using A = Arena<IsHalf>;
    Fence<HardEvent::S_V>();
    set_mask_norm();
    set_vector_mask(0, (count >= 64) ? ~0ull : ((1ull << count) - 1ull));
    vconv_f322f16r(UbPtr<half>(offsetof(A, cvtH)), UbPtr<float>(offsetof(A, cvtF)), 1, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    Fence<HardEvent::V_S>();
}

// ============================================================================
// Hot ProdHaloWideKernel: Run + ScoreAndStoreWave share ONE 16 KiB page!
// ============================================================================
template <typename DT_X, bool IsHalf>
class ProdHaloWideKernel {
    using A = Arena<IsHalf>;
    static constexpr int Q_WAVE = A::Q_WAVE;

    __aicore__ static inline void ScoreTileToMask(__gm__ DT_X *xGm, int q0, int nQ, int ptOff, int ncTile, int &rowAlignBOut) {
        const __ubuf__ ScoreParams *sp = UbPtr<ScoreParams>(offsetof(A, sp));
        const float r2 = sp->r2;
        float r2LoS = sp->r2LoS;
        float r2HiS = sp->r2HiS;
        const uint16_t loB = sp->r2LoBits;
        const uint16_t hiB = sp->r2HiBits;
        half r2LoH = *reinterpret_cast<const half *>(&loB);
        half r2HiH = *reinterpret_cast<const half *>(&hiB);
        const uint32_t ignoreSame = sp->ignoreSame;

        const int W = IsHalf ? ((ncTile + 127) & ~127) : ((ncTile + 63) & ~63);
        const int rowAlignB = (W <= 256) ? 32 : 64;
        const int rowAlignU32 = rowAlignB >> 2;
        const bool fastMask = ((W & 255) == 0);
        rowAlignBOut = rowAlignB;

        auto *sureP = UbPtr<uint8_t>(offsetof(A, p23.p3.maskSure));
        auto *maybeP = UbPtr<uint8_t>(offsetof(A, p23.p3.maskMaybe));
        auto *bandP = UbPtr<uint8_t>(offsetof(A, p23.p3.maskBand));
        const uint8_t mSubRep = static_cast<uint8_t>((nQ * rowAlignB + 255) >> 8);

        set_mask_norm();
        if (!fastMask) {
            set_vector_mask(~0ull, ~0ull);
            vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(sureP), uint16_t(0), mSubRep, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(maybeP), uint16_t(0), mSubRep, 1, 1, 8, 0);
        }

        if constexpr (IsHalf) {
            auto *cx = UbPtr<half>(offsetof(A, p23.p3.cellCoord)) + ptOff;
            auto *cy = cx + CELL_CAP;
            auto *cz = cx + 2 * CELL_CAP;
            if (ncTile < W) {
                if (ncTile & 15) {
                    set_vector_mask(0, 0xFFFFull & ~((1ull << (ncTile & 15)) - 1ull));
                    vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(cx) + (ncTile & ~15), HALF_INF, 1, 1, 1, 8, 0);
                }
                const int next16 = (ncTile + 15) & ~15;
                if (next16 < W) {
                    const int rem = W - next16;
                    set_vector_mask(rem > 64 ? ((1ull << (rem - 64)) - 1ull) : 0ull,
                                    rem >= 64 ? ~0ull : ((1ull << rem) - 1ull));
                    vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(cx) + next16, HALF_INF, 1, 1, 1, 8, 0);
                }
            }

            auto *yb0 = UbPtr<half>(offsetof(A, p23.p3.yb0));
            auto *yb1 = UbPtr<half>(offsetof(A, p23.p3.yb1));
            auto *yb2 = UbPtr<half>(offsetof(A, p23.p3.yb2));
            const uint8_t brcRep = static_cast<uint8_t>((nQ + 7) >> 3);
            auto *qHSrc = UbPtr<uint16_t>(offsetof(A, cellQH)) + q0;
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb0), qHSrc,             1, 8, brcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb1), qHSrc + Q_CAP,     1, 8, brcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb2), qHSrc + 2 * Q_CAP, 1, 8, brcRep);
            pipe_barrier(PIPE_V);

            auto *p0 = UbPtr<half>(offsetof(A, p23.p3.plane0));
            auto *p1 = UbPtr<half>(offsetof(A, p23.p3.plane1));
            auto *p2 = UbPtr<half>(offsetof(A, p23.p3.plane2));
            const uint8_t dstRep = static_cast<uint8_t>(W >> 4);
            const uint8_t reps = static_cast<uint8_t>((nQ * W) >> 7);
            #pragma clang loop unroll(disable)
            for (int col = 0; col < W; col += 128) {
                vsub(p0 + col, cx + col, yb0, static_cast<uint8_t>(nQ), 1, 1, 0, dstRep, 0, 1);
                vsub(p1 + col, cy + col, yb1, static_cast<uint8_t>(nQ), 1, 1, 0, dstRep, 0, 1);
                vsub(p2 + col, cz + col, yb2, static_cast<uint8_t>(nQ), 1, 1, 0, dstRep, 0, 1);
            }
            pipe_barrier(PIPE_V);
            vmul(p0, p0, p0, reps, 1, 1, 1, 8, 8, 8);
            vmul(p1, p1, p1, reps, 1, 1, 1, 8, 8, 8);
            vmul(p2, p2, p2, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p0, p0, p1, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p0, p0, p2, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            if (fastMask) {
                vcmpvs_le(sureP,  p0, r2LoH, reps, 1, 1, 8, 8);
                vcmpvs_le(maybeP, p0, r2HiH, reps, 1, 1, 8, 8);
            } else {
                const uint8_t cRep = static_cast<uint8_t>(W >> 7);
                #pragma clang loop unroll(disable)
                for (int i = 0; i < nQ; ++i) {
                    vcmpvs_le(sureP  + i * rowAlignB, p0 + i * W, r2LoH, cRep, 1, 1, 8, 8);
                    vcmpvs_le(maybeP + i * rowAlignB, p0 + i * W, r2HiH, cRep, 1, 1, 8, 8);
                }
            }
            pipe_barrier(PIPE_V);
            vsub(reinterpret_cast<__ubuf__ int16_t *>(bandP),
                 reinterpret_cast<__ubuf__ int16_t *>(maybeP),
                 reinterpret_cast<__ubuf__ int16_t *>(sureP), mSubRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            auto *cx = UbPtr<float>(offsetof(A, p23.p3.cellCoord)) + ptOff;
            auto *cy = cx + CELL_CAP;
            auto *cz = cx + 2 * CELL_CAP;
            if (ncTile < W) {
                if (ncTile & 7) {
                    set_vector_mask(0, 0xFFull & ~((1ull << (ncTile & 7)) - 1ull));
                    vector_dup(cx + (ncTile & ~7), 1.0e20f, 1, 1, 1, 8, 0);
                }
                const int next8 = (ncTile + 7) & ~7;
                if (next8 < W) {
                    const int rem = W - next8;
                    set_vector_mask(0, (rem >= 64) ? ~0ull : ((1ull << rem) - 1ull));
                    vector_dup(cx + next8, 1.0e20f, 1, 1, 1, 8, 0);
                }
            }

            auto *yb0 = UbPtr<float>(offsetof(A, p23.p3.yb0));
            auto *yb1 = UbPtr<float>(offsetof(A, p23.p3.yb1));
            auto *yb2 = UbPtr<float>(offsetof(A, p23.p3.yb2));
            auto *qFSrc = UbPtr<uint32_t>(offsetof(A, cellQF)) + q0;
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yb0), qFSrc,             1, 8, 1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yb1), qFSrc + Q_CAP,     1, 8, 1);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yb2), qFSrc + 2 * Q_CAP, 1, 8, 1);
            pipe_barrier(PIPE_V);

            auto *p0 = UbPtr<float>(offsetof(A, p23.p3.plane0));
            auto *p1 = UbPtr<float>(offsetof(A, p23.p3.plane1));
            auto *p2 = UbPtr<float>(offsetof(A, p23.p3.plane2));
            const int chunks = W >> 6;
            const uint8_t dstRep = static_cast<uint8_t>(W >> 3);
            const uint8_t reps = static_cast<uint8_t>((nQ * W) >> 6);
            set_vector_mask(0, ~0ull);
            #pragma clang loop unroll(disable)
            for (int r = 0; r < chunks; ++r) {
                vsub(p0 + r * 64, cx + r * 64, yb0, static_cast<uint8_t>(nQ), 1, 1, 0, dstRep, 0, 1);
                vsub(p1 + r * 64, cy + r * 64, yb1, static_cast<uint8_t>(nQ), 1, 1, 0, dstRep, 0, 1);
                vsub(p2 + r * 64, cz + r * 64, yb2, static_cast<uint8_t>(nQ), 1, 1, 0, dstRep, 0, 1);
            }
            pipe_barrier(PIPE_V);
            vmul(p0, p0, p0, reps, 1, 1, 1, 8, 8, 8);
            vmul(p1, p1, p1, reps, 1, 1, 1, 8, 8, 8);
            vmul(p2, p2, p2, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p0, p0, p1, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(p0, p0, p2, reps, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            if (fastMask) {
                vcmpvs_le(sureP,  p0, r2LoS, reps, 1, 1, 8, 8);
                vcmpvs_le(maybeP, p0, r2HiS, reps, 1, 1, 8, 8);
            } else {
                const uint8_t cRep = static_cast<uint8_t>(chunks);
                #pragma clang loop unroll(disable)
                for (int i = 0; i < nQ; ++i) {
                    vcmpvs_le(sureP  + i * rowAlignB, p0 + i * W, r2LoS, cRep, 1, 1, 8, 8);
                    vcmpvs_le(maybeP + i * rowAlignB, p0 + i * W, r2HiS, cRep, 1, 1, 8, 8);
                }
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vsub(reinterpret_cast<__ubuf__ int16_t *>(bandP),
                 reinterpret_cast<__ubuf__ int16_t *>(maybeP),
                 reinterpret_cast<__ubuf__ int16_t *>(sureP), mSubRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        const int totalU32 = nQ * rowAlignU32;
        const int totalU32A = (totalU32 + 63) & ~63;
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vcmpvs_eq(maybeP, reinterpret_cast<__ubuf__ int32_t *>(bandP), int32_t(0),
                  static_cast<uint8_t>(totalU32A >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        vnot(reinterpret_cast<__ubuf__ uint16_t *>(maybeP),
             reinterpret_cast<__ubuf__ uint16_t *>(maybeP),
             static_cast<uint8_t>(((totalU32A >> 4) + 127) >> 7), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0, totalU32);
        vreducev2(UbPtr<uint16_t>(offsetof(A, p23.p3.nzIdx)),
                  UbPtr<uint16_t>(offsetof(A, seq16)),
                  reinterpret_cast<__ubuf__ uint16_t *>(maybeP), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        const uint64_t nNz = get_rsvd_cnt();

        if (nNz > 0) {
            const __ubuf__ uint16_t *nzP = UbPtr<uint16_t>(offsetof(A, p23.p3.nzIdx));
            const __ubuf__ uint32_t *bandU32 = reinterpret_cast<const __ubuf__ uint32_t *>(bandP);
            auto *sureU32 = reinterpret_cast<__ubuf__ uint32_t *>(sureP);
            const int shW = (rowAlignU32 == 8) ? 3 : 4;
            const int lmW = rowAlignU32 - 1;

            if constexpr (IsHalf) {
                auto *xfP = UbPtr<float>(offsetof(A, p23.p3.plane1));
                auto *cxH = UbPtr<half>(offsetof(A, p23.p3.cellCoord)) + ptOff;
                const uint8_t cRepF = static_cast<uint8_t>((ncTile + 63) >> 6);
                set_vector_mask(0, ~0ull);
                vconv_f162f32(xfP,        cxH,                cRepF, 1, 1, 8, 4);
                vconv_f162f32(xfP + 512,  cxH + CELL_CAP,     cRepF, 1, 1, 8, 4);
                vconv_f162f32(xfP + 1024, cxH + 2 * CELL_CAP, cRepF, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const __ubuf__ float *qfP = UbPtr<float>(offsetof(A, cellQF)) + q0;
                for (uint64_t wi = 0; wi < nNz; ++wi) {
                    const int wIdx = static_cast<int>(nzP[wi]);
                    const int qi = wIdx >> shW;
                    const int colW = wIdx & lmW;
                    uint32_t bits = bandU32[wIdx];
                    uint32_t addM = 0;
                    const float y0 = qfP[qi];
                    const float y1 = qfP[Q_CAP + qi];
                    const float y2 = qfP[2 * Q_CAP + qi];
                    while (bits) {
                        const int b = __builtin_ctz(bits);
                        bits &= bits - 1;
                        const int j = (colW << 5) + b;
                        if (j < ncTile) {
                            const float dx = xfP[j] - y0;
                            const float dy = xfP[512 + j] - y1;
                            const float dz = xfP[1024 + j] - y2;
                            if ((dx * dx + dy * dy) + dz * dz <= r2) addM |= (1u << b);
                        }
                    }
                    if (addM) sureU32[wIdx] |= addM;
                }
            } else {
                const __ubuf__ int16_t *idP = UbPtr<int16_t>(offsetof(A, p23.p3.cellID)) + ptOff;
                const __ubuf__ float *qoP = UbPtr<float>(offsetof(A, cellQOrig)) + q0;
                auto *shBuf = UbPtr<float>(offsetof(A, p23.p3.shellX));
                int shWIdx[64], shBit[64], shQi[64];
                int nSh = 0;
                for (uint64_t wi = 0; wi < nNz; ++wi) {
                    const int wIdx = static_cast<int>(nzP[wi]);
                    const int qi = wIdx >> shW;
                    const int colW = wIdx & lmW;
                    uint32_t bits = bandU32[wIdx];
                    while (bits) {
                        const int b = __builtin_ctz(bits);
                        bits &= bits - 1;
                        const int j = (colW << 5) + b;
                        if (j >= ncTile) continue;
                        const int gj = static_cast<int>(idP[j]) + ID_BIAS;
                        copy_gm_to_ubuf_align_b32(shBuf + nSh * 8, xGm + static_cast<int64_t>(gj) * 3,
                                                  0, 1, 12, 0, 0, 0, 0);
                        shWIdx[nSh] = wIdx;
                        shBit[nSh] = b;
                        shQi[nSh] = qi;
                        ++nSh;
                        if (nSh == 64) {
                            Fence<HardEvent::MTE2_S>();
                            for (int s = 0; s < nSh; ++s) {
                                const int q = shQi[s];
                                const float dx = shBuf[s * 8 + 0] - qoP[q];
                                const float dy = shBuf[s * 8 + 1] - qoP[Q_CAP + q];
                                const float dz = shBuf[s * 8 + 2] - qoP[2 * Q_CAP + q];
                                if ((dx * dx + dy * dy) + dz * dz <= r2) sureU32[shWIdx[s]] |= (1u << shBit[s]);
                            }
                            Fence<HardEvent::S_MTE2>();
                            nSh = 0;
                        }
                    }
                }
                if (nSh > 0) {
                    Fence<HardEvent::MTE2_S>();
                    for (int s = 0; s < nSh; ++s) {
                        const int q = shQi[s];
                        const float dx = shBuf[s * 8 + 0] - qoP[q];
                        const float dy = shBuf[s * 8 + 1] - qoP[Q_CAP + q];
                        const float dz = shBuf[s * 8 + 2] - qoP[2 * Q_CAP + q];
                        if ((dx * dx + dy * dy) + dz * dz <= r2) sureU32[shWIdx[s]] |= (1u << shBit[s]);
                    }
                    Fence<HardEvent::S_MTE2>();
                }
            }
            Fence<HardEvent::S_V>();
        }

        if (ignoreSame != 0u) {
            ClearIgnoreSameCold<IsHalf>(nQ, ncTile, rowAlignU32,
                                        UbPtr<int32_t>(offsetof(A, cellGid)) + q0,
                                        UbPtr<int16_t>(offsetof(A, p23.p3.cellID)) + ptOff);
        }
    }

    __attribute__((noinline, section(".radius_prodhalo_cold"))) static __aicore__ void ScoreMultiTileCold(
        __gm__ DT_X *xGm, int q0, int nQ, int nc, int k) {
        auto *hitsP = UbPtr<int16_t>(offsetof(A, p23.p3.hits16));
        auto *packP = UbPtr<int16_t>(offsetof(A, p23.p3.plane0));
        auto *idBase = UbPtr<uint16_t>(offsetof(A, p23.p3.cellID));
        int found[Q_WAVE];
        for (int i = 0; i < nQ; ++i) {
            found[i] = 0;
            for (int s = 0; s < 16; ++s) hitsP[i * 16 + s] = ID_EMPTY;
        }
        Fence<HardEvent::S_V>();
        for (int pos = 0; pos < nc; pos += TILE_C) {
            int active = 0;
            for (int i = 0; i < nQ; ++i) active += (found[i] < k);
            if (!active) break;
            const int take = MinI(TILE_C, nc - pos);
            int rowAlignB = 32;
            ScoreTileToMask(xGm, q0, nQ, pos, take, rowAlignB);
            const int rowAlignU16 = rowAlignB >> 1;
            auto *sure16 = UbPtr<uint16_t>(offsetof(A, p23.p3.maskSure));
            for (int i = 0; i < nQ; ++i) {
                if (found[i] >= k) continue;
                set_mask_count();
                set_vector_mask(0, take);
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(packP), idBase + pos,
                          sure16 + i * rowAlignU16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const int got = static_cast<int>(get_rsvd_cnt());
                const int add = MinI(got, k - found[i]);
                for (int s = 0; s < add; ++s) hitsP[i * 16 + found[i] + s] = packP[s];
                found[i] += add;
            }
            Fence<HardEvent::S_V>();
        }
    }

    __attribute__((noinline, section(".text.radius_prodhalo"))) static __aicore__ uint32_t ScoreAndStoreWave(
        __gm__ DT_X *xGm, __gm__ int64_t *outGm, int q0, int nQ, int nc, uint32_t outState) {
        const __ubuf__ ScoreParams *sp = UbPtr<ScoreParams>(offsetof(A, sp));
        const int k = sp->k;
        const int64_t totalM = sp->totalM;
        const __ubuf__ int32_t *gidP = UbPtr<int32_t>(offsetof(A, cellGid)) + q0;
        if (nc <= 0) {
            FillEmptyQueriesCold<DT_X, IsHalf>(outGm, totalM, k, nQ, gidP);
            return outState;
        }
        auto *hitsP = UbPtr<int16_t>(offsetof(A, p23.p3.hits16));
        if (nc <= TILE_C) {
            int rowAlignB = 32;
            ScoreTileToMask(xGm, q0, nQ, 0, nc, rowAlignB);
            const int rowAlignU16 = rowAlignB >> 1;
            const int packStride16 = MaxI(16, (nc + 15) & ~15);
            auto *pack16P = UbPtr<int16_t>(offsetof(A, p23.p3.plane0));
            auto *sure16 = UbPtr<uint16_t>(offsetof(A, p23.p3.maskSure));
            auto *id16U = UbPtr<uint16_t>(offsetof(A, p23.p3.cellID));
            set_mask_norm();
            set_vector_mask(0, 0xFFFFull);
            vector_dup(pack16P, ID_EMPTY, static_cast<uint8_t>(nQ), 1, 1,
                       static_cast<uint8_t>(packStride16 >> 4), 0);
            pipe_barrier(PIPE_V);
            set_mask_count();
            set_vector_mask(0, nc);
            #pragma clang loop unroll(disable)
            for (int i = 0; i < nQ; ++i) {
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(pack16P + i * packStride16),
                          id16U, sure16 + i * rowAlignU16, 1, 1, 0, 8, 0);
            }
            set_mask_norm();
            pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(hitsP, pack16P, 0, static_cast<uint16_t>(nQ), 1,
                              static_cast<uint16_t>((packStride16 - 16) >> 4), 0);
            pipe_barrier(PIPE_V);
        } else {
            ScoreMultiTileCold(xGm, q0, nQ, nc, k);
        }

        const int slots = nQ * 16;
        const uint8_t rep32 = static_cast<uint8_t>((slots + 63) >> 6);
        const uint8_t rep64 = static_cast<uint8_t>((slots + 31) >> 5);
        const uint8_t brcRep = static_cast<uint8_t>((nQ + 7) >> 3);

        auto *tmpF = UbPtr<float>(offsetof(A, p23.p3.plane0));
        auto *j32 = UbPtr<int32_t>(offsetof(A, p23.p3.plane1));
        auto *q32 = UbPtr<int32_t>(offsetof(A, p23.p3.plane1) + 4096u);
        auto *sign32 = UbPtr<int32_t>(offsetof(A, p23.p3.plane2));

        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vconv_s162f32(tmpF, hitsP, rep32, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vconv_f322s32a(j32, tmpF, rep32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(j32, j32, ID_BIAS, rep32, 1, 1, 8, 8);

        set_vector_mask(~0ull, ~0ull);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(q32),
              reinterpret_cast<__ubuf__ uint32_t *>(const_cast<__ubuf__ int32_t *>(gidP)), 2, 16, brcRep);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(q32 + 8),
              reinterpret_cast<__ubuf__ uint32_t *>(const_cast<__ubuf__ int32_t *>(gidP)), 2, 16, brcRep);
        pipe_barrier(PIPE_V);

        set_vector_mask(0, ~0ull);
        vmins(sign32, j32, int32_t(0), rep32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(q32),
            reinterpret_cast<__ubuf__ uint16_t *>(q32),
            reinterpret_cast<__ubuf__ uint16_t *>(sign32), rep32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        const uint32_t outIdx = outState & 1u;
        uint32_t busyMask = outState >> 1;
        const event_t ev = (outIdx == 0u) ? EVENT_ID2 : EVENT_ID3;
        if (busyMask & (1u << outIdx)) {
            WaitFlag<HardEvent::MTE3_V>(ev);
        }
        const uint32_t outBaseOff = static_cast<uint32_t>(offsetof(A, p23.p3.outBuf)) +
                                    outIdx * (2u * A::OUT_HALF_BYTES);
        const uint32_t outQOff = outBaseOff;
        const uint32_t outJOff = outBaseOff + A::OUT_HALF_BYTES;
        auto *outQ64 = UbPtr<int64_t>(outQOff);
        auto *outJ64 = UbPtr<int64_t>(outJOff);

        set_vector_mask(0, 0xFFFFFFFFull);
        vconv_s322s64(outJ64, j32, rep64, 1, 1, 8, 4);
        vconv_s322s64(outQ64, q32, rep64, 1, 1, 8, 4);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);

        if (((k & 3) == 0) && (totalM - 1) * (k >> 2) <= 65535) {
            const uint16_t rowBlk = static_cast<uint16_t>(k >> 2);
            const uint16_t srcGap = static_cast<uint16_t>((A::OUT_HALF_BYTES >> 5) - rowBlk);
            const uint16_t gmGap = static_cast<uint16_t>((totalM - 1) * rowBlk);
            const __ubuf__ uint64_t *gid64 = reinterpret_cast<const __ubuf__ uint64_t *>(gidP);
            int i = 0;
            for (; i + 2 <= nQ; i += 2) {
                const uint64_t g01 = gid64[i >> 1];
                const int64_t g0 = static_cast<uint32_t>(g01);
                const int64_t g1 = static_cast<uint32_t>(g01 >> 32);
                copy_ubuf_to_gm(outGm + g0 * k, outQ64 + (i + 0) * 16, 0, 2, rowBlk, srcGap, gmGap);
                copy_ubuf_to_gm(outGm + g1 * k, outQ64 + (i + 1) * 16, 0, 2, rowBlk, srcGap, gmGap);
            }
            if (i < nQ) {
                copy_ubuf_to_gm(outGm + static_cast<int64_t>(gidP[i]) * k, outQ64 + i * 16, 0, 2, rowBlk, srcGap, gmGap);
            }
        } else {
            StoreCellCold<IsHalf>(outGm, totalM, k, nQ, gidP, outQOff, outJOff);
        }
        SetFlag<HardEvent::MTE3_V>(ev);
        busyMask |= (1u << outIdx);
        return (busyMask << 1) | (outIdx ^ 1u);
    }

    __aicore__ static inline void ApplyYCond(
        int dim, float fVal, half hVal, bool invert, bool &first,
        uint8_t yCmpRep, uint8_t mWordsRep) {
        auto *m0 = UbPtr<uint8_t>(offsetof(A, p0.yMask0));
        auto *m1 = UbPtr<uint8_t>(offsetof(A, p0.yMask1));
        auto *m0_16 = reinterpret_cast<__ubuf__ uint16_t *>(m0);
        auto *m1_16 = reinterpret_cast<__ubuf__ uint16_t *>(m1);
        auto *dst = first ? m0 : m1;
        if constexpr (IsHalf) {
            set_vector_mask(~0ull, ~0ull);
            vcmpvs_lt(dst, UbPtr<half>(offsetof(A, p0.ySoa)) + dim * Y_CAP_ALL, hVal, yCmpRep, 1, 1, 8, 8);
        } else {
            set_vector_mask(0, ~0ull);
            vcmpvs_lt(dst, UbPtr<float>(offsetof(A, p0.ySoa)) + dim * Y_CAP_ALL, fVal, yCmpRep, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        if (invert) {
            vnot(reinterpret_cast<__ubuf__ uint16_t *>(dst),
                 reinterpret_cast<__ubuf__ uint16_t *>(dst), mWordsRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
        if (!first) {
            vand(m0_16, m0_16, m1_16, mWordsRep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        first = false;
    }

    __aicore__ static inline void IssueWaveMte2(
        __gm__ uint8_t *outU8, const uint32_t *pktMeta,
        uint32_t sliceBytes, int pBeg, int pEnd, int bufId) {
        uint32_t stgBlk = 0;
        auto *stg = UbPtr<uint16_t>(offsetof(A, p23.p2.stage)) + bufId * (STAGE_BLKS * 16);
        #pragma clang loop unroll(disable)
        for (int p = pBeg; p < pEnd; ++p) {
            const uint32_t meta = pktMeta[p];
            const uint32_t c = meta & 0xFFFFu;
            if (c == 0u) continue;
            const uint32_t offB = meta >> 16;
            const uint32_t b = ((c + 15u) & ~15u) >> 2;
            const uint32_t gmOff = DIR_BYTES + static_cast<uint32_t>(p) * sliceBytes + offB * 32u;
            copy_gm_to_ubuf(stg + stgBlk * 16u, outU8 + gmOff, 0, 1, static_cast<uint16_t>(b), 0, 0);
            stgBlk += b;
        }
        SetFlag<HardEvent::MTE2_V>((bufId == 0) ? EVENT_ID0 : EVENT_ID1);
    }

public:
    __attribute__((noinline, aligned(16384), section(".text.radius_prodhalo"))) static __aicore__ void Run(
        GM_ADDR xx, GM_ADDR yy, GM_ADDR oo, const RadiusTilingData &t, GM_ADDR tilingGm) {
        ICachePreLoad(4);
        set_mask_norm();

        const int core = GetBlockIdx();
        const int oct = core / ZSLABS;
        const int sub = core % ZSLABS;
        const int ox = oct & 1;
        const int oy = (oct >> 1) & 1;
        const int oz = (oct >> 2) & 1;

        const int n = static_cast<int>(t.n);
        const int m = static_cast<int>(t.m);
        const int k = static_cast<int>(t.max_num_neighbors);
        const float r = t.r;
        const float r2 = t.r2;

        auto *xGm = reinterpret_cast<__gm__ DT_X *>(xx);
        auto *yGm = reinterpret_cast<__gm__ DT_X *>(yy);
        auto *outGm = reinterpret_cast<__gm__ int64_t *>(oo);
        auto *outU8 = reinterpret_cast<__gm__ uint8_t *>(oo);
        auto *tExtra = reinterpret_cast<__gm__ RadiusMB3DTilingData *>(tilingGm);
        const uint16_t r2LoBits = tExtra->r2LoBits;
        const uint16_t r2HiBits = tExtra->r2HiBits;

        const int xBeg = (core == 0) ? 0 : (((core * n) / CORES) & ~15);
        const int xEnd = (core == CORES - 1) ? n : ((((core + 1) * n) / CORES) & ~15);
        const int nxLoc = xEnd - xBeg;

        FetchCoord3<DT_X>(offsetof(A, p0.yRaw), yGm, 0, m);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (nxLoc > 0) {
            FetchCoord3<DT_X>(offsetof(A, p0.xRaw), xGm, xBeg, nxLoc);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        {
            auto *rgb64 = UbPtr<uint64_t>(offsetof(A, rgb));
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 12; i += 3) {
                rgb64[i + 0] = 0x9249249249249249ULL;
                rgb64[i + 1] = 0x4924924924924924ULL;
                rgb64[i + 2] = 0x2492492492492492ULL;
            }
            auto *sp64 = UbPtr<uint64_t>(offsetof(A, seq16));
            sp64[0] = 0x0003000200010000ULL;
            sp64[1] = 0x0007000600050004ULL;
            sp64[2] = 0x000B000A00090008ULL;
            sp64[3] = 0x000F000E000D000CULL;
            Fence<HardEvent::S_V>();

            auto *rgbU = UbPtr<uint32_t>(offsetof(A, rgb));
            copy_ubuf_to_ubuf(rgbU + 24,  rgbU, 0, 1, 3,  0, 0); pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(rgbU + 48,  rgbU, 0, 1, 6,  0, 0); pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(rgbU + 96,  rgbU, 0, 1, 12, 0, 0); pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(rgbU + 192, rgbU, 0, 1, 24, 0, 0); pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(rgbU + 384, rgbU, 0, 1, 16, 0, 0); pipe_barrier(PIPE_V);

            auto *s16 = UbPtr<int16_t>(offsetof(A, seq16));
            set_vector_mask(0, 0xFFFFull);     vadds(s16 + 16,   s16, int16_t(16),   1,  1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0, 0xFFFFFFFFull); vadds(s16 + 32,   s16, int16_t(32),   1,  1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);         vadds(s16 + 64,   s16, int16_t(64),   1,  1, 1, 8, 8); pipe_barrier(PIPE_V);
            set_vector_mask(~0ull, ~0ull);
            vadds(s16 + 128,  s16, int16_t(128),  1,  1, 1, 8, 8); pipe_barrier(PIPE_V);
            vadds(s16 + 256,  s16, int16_t(256),  2,  1, 1, 8, 8); pipe_barrier(PIPE_V);
            vadds(s16 + 512,  s16, int16_t(512),  4,  1, 1, 8, 8); pipe_barrier(PIPE_V);
            vadds(s16 + 1024, s16, int16_t(1024), 8,  1, 1, 8, 8); pipe_barrier(PIPE_V);
            vadds(s16 + 2048, s16, int16_t(2048), 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            if (m > 4096) {
                vadds(s16 + 4096, s16, int16_t(4096), 8, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0, 3 * m);
        if constexpr (IsHalf) {
            auto *yS = UbPtr<uint16_t>(offsetof(A, p0.ySoa));
            auto *yR = UbPtr<uint16_t>(offsetof(A, p0.yRaw));
            auto *pR = UbPtr<uint16_t>(offsetof(A, rgb));
            vreducev2(yS,                 yR, pR,      1, 1, 0, 8, 0);
            vreducev2(yS + Y_CAP_ALL,     yR, pR + 32, 1, 1, 0, 8, 0);
            vreducev2(yS + 2 * Y_CAP_ALL, yR, pR + 16, 1, 1, 0, 8, 0);
        } else {
            auto *yS = UbPtr<uint32_t>(offsetof(A, p0.ySoa));
            auto *yR = UbPtr<uint32_t>(offsetof(A, p0.yRaw));
            auto *pR = UbPtr<uint32_t>(offsetof(A, rgb));
            vreducev2(yS,                 yR, pR,      1, 1, 0, 8, 0);
            vreducev2(yS + Y_CAP_ALL,     yR, pR + 16, 1, 1, 0, 8, 0);
            vreducev2(yS + 2 * Y_CAP_ALL, yR, pR + 8,  1, 1, 0, 8, 0);
        }
        set_mask_norm();
        pipe_barrier(PIPE_V);

        float yMin0, yMin1, yMin2, yMax0, yMax1, yMax2;
        if constexpr (IsHalf) {
            auto *yH = UbPtr<half>(offsetof(A, p0.ySoa));
            auto *redH = reinterpret_cast<__ubuf__ half *>(UbPtr<float>(offsetof(A, p0.redBuf)));
            auto *extH = redH + 3 * 128;
            auto *extF = UbPtr<float>(offsetof(A, p0.redBuf) + 3 * 256 + 12 * 32);
            const int fullR = m >> 7;
            const int rem = m & 127;
            set_vector_mask(~0ull, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(redH + d * 128,      yH + d * Y_CAP_ALL, static_cast<uint8_t>(fullR), 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(redH + d * 128 + 64, yH + d * Y_CAP_ALL, static_cast<uint8_t>(fullR), 1, 1, 8, Order_t::ONLY_VALUE);
            }
            if (rem > 0) {
                set_vector_mask(rem > 64 ? ((1ull << (rem - 64)) - 1ull) : 0ull,
                                rem >= 64 ? ~0ull : ((1ull << rem) - 1ull));
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    vcmin(extH + (6 + d * 2) * 16,     yH + d * Y_CAP_ALL + fullR * 128, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(extH + (6 + d * 2 + 1) * 16, yH + d * Y_CAP_ALL + fullR * 128, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                }
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, (fullR >= 64) ? ~0ull : ((1ull << fullR) - 1ull));
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(extH + (d * 2) * 16,     redH + d * 128,      1, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(extH + (d * 2 + 1) * 16, redH + d * 128 + 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            vconv_f162f32(extF, extH, 3, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            Fence<HardEvent::V_S>();
            yMin0 = extF[0 * 16]; yMax0 = extF[1 * 16];
            yMin1 = extF[2 * 16]; yMax1 = extF[3 * 16];
            yMin2 = extF[4 * 16]; yMax2 = extF[5 * 16];
            if (rem > 0) {
                yMin0 = MinF(yMin0, extF[6 * 16]);  yMax0 = MaxF(yMax0, extF[7 * 16]);
                yMin1 = MinF(yMin1, extF[8 * 16]);  yMax1 = MaxF(yMax1, extF[9 * 16]);
                yMin2 = MinF(yMin2, extF[10 * 16]); yMax2 = MaxF(yMax2, extF[11 * 16]);
            }
        } else {
            auto *yF = UbPtr<float>(offsetof(A, p0.ySoa));
            auto *redF = UbPtr<float>(offsetof(A, p0.redBuf));
            auto *extF = redF + 3 * 160;
            const int fullR = m >> 6;
            const int rem = m & 63;
            set_vector_mask(0, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(redF + d * 160,      yF + d * Y_CAP_ALL, static_cast<uint8_t>(fullR), 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(redF + d * 160 + 80, yF + d * Y_CAP_ALL, static_cast<uint8_t>(fullR), 1, 1, 8, Order_t::ONLY_VALUE);
            }
            pipe_barrier(PIPE_V);
            const int r0 = MinI(fullR, 64);
            set_vector_mask(0, (r0 == 64) ? ~0ull : ((1ull << r0) - 1ull));
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(extF + (d * 6 + 0) * 8, redF + d * 160,      1, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(extF + (d * 6 + 3) * 8, redF + d * 160 + 80, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            }
            if (fullR > 64) {
                set_vector_mask(0, (1ull << (fullR - 64)) - 1ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    vcmin(extF + (d * 6 + 1) * 8, redF + d * 160 + 64,  1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(extF + (d * 6 + 4) * 8, redF + d * 160 + 144, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                }
            }
            if (rem > 0) {
                set_vector_mask(0, (1ull << rem) - 1ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    vcmin(extF + (d * 6 + 2) * 8, yF + d * Y_CAP_ALL + fullR * 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(extF + (d * 6 + 5) * 8, yF + d * Y_CAP_ALL + fullR * 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                }
            }
            pipe_barrier(PIPE_V);
            Fence<HardEvent::V_S>();
            yMin0 = extF[0 * 8];  yMax0 = extF[3 * 8];
            yMin1 = extF[6 * 8];  yMax1 = extF[9 * 8];
            yMin2 = extF[12 * 8]; yMax2 = extF[15 * 8];
            if (fullR > 64) {
                yMin0 = MinF(yMin0, extF[1 * 8]);  yMax0 = MaxF(yMax0, extF[4 * 8]);
                yMin1 = MinF(yMin1, extF[7 * 8]);  yMax1 = MaxF(yMax1, extF[10 * 8]);
                yMin2 = MinF(yMin2, extF[13 * 8]); yMax2 = MaxF(yMax2, extF[16 * 8]);
            }
            if (rem > 0) {
                yMin0 = MinF(yMin0, extF[2 * 8]);  yMax0 = MaxF(yMax0, extF[5 * 8]);
                yMin1 = MinF(yMin1, extF[8 * 8]);  yMax1 = MaxF(yMax1, extF[11 * 8]);
                yMin2 = MinF(yMin2, extF[14 * 8]); yMax2 = MaxF(yMax2, extF[17 * 8]);
            }
        }

        const float yMin[3] = {yMin0, yMin1, yMin2};
        const float yMax[3] = {yMax0, yMax1, yMax2};
        const float cut0 = 0.5f * (yMin0 + yMax0);
        const float cut1 = 0.5f * (yMin1 + yMax1);
        const float cut2 = 0.5f * (yMin2 + yMax2);
        const float rH0 = r * 1.001f + 1.0e-5f + (AbsF(yMin0) + AbsF(yMax0)) * 1.0e-5f;
        const float rH1 = r * 1.001f + 1.0e-5f + (AbsF(yMin1) + AbsF(yMax1)) * 1.0e-5f;
        const float rH2 = r * 1.001f + 1.0e-5f + (AbsF(yMin2) + AbsF(yMax2)) * 1.0e-5f;
        const float qBoxLo0 = yMin0 - rH0, qBoxHi0 = yMax0 + rH0;
        const float qBoxLo1 = yMin1 - rH1, qBoxHi1 = yMax1 + rH1;
        const float qBoxLo2 = yMin2 - rH2, qBoxHi2 = yMax2 + rH2;
        const float mid0 = 0.5f * (qBoxLo0 + qBoxHi0);
        const float mid1 = 0.5f * (qBoxLo1 + qBoxHi1);
        const float mid2 = 0.5f * (qBoxLo2 + qBoxHi2);
        const float maxHalf = MaxF(0.5f * (qBoxHi0 - qBoxLo0),
                                   MaxF(0.5f * (qBoxHi1 - qBoxLo1), 0.5f * (qBoxHi2 - qBoxLo2)));

        bool geomOk = (yMin0 <= yMax0) && (yMin1 <= yMax1) && (yMin2 <= yMax2) &&
                      ((yMax0 - yMin0) <= 1.0e6f) && ((yMax1 - yMin1) <= 1.0e6f) && ((yMax2 - yMin2) <= 1.0e6f);
        if constexpr (IsHalf) {
            if (r2 < 1.0e-3f || r2 >= 30000.0f) geomOk = false;
        } else {
            if (!(maxHalf > 0.0f && maxHalf < 1.0e15f) || (r / maxHalf) < 1.0e-4f) geomOk = false;
        }
        if (!geomOk) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            ColdExactRange<DT_X>(xGm, yGm, outGm, t, core);
            return;
        }

        float scale = IsHalf ? 1.0f : (31500.0f / maxHalf);
        float rS = r * scale;
        float rLoS = (rS > 0.95f) ? (rS - 0.95f) : 0.0f;
        float rHiS = rS + 0.95f;
        auto *sp = UbPtr<ScoreParams>(offsetof(A, sp));
        sp->r2 = r2;
        sp->r2LoS = rLoS * rLoS * 0.99998f;
        sp->r2HiS = rHiS * rHiS * 1.00002f + 1.0e-4f;
        sp->ignoreSame = t.ignore_same_index;
        sp->r2LoBits = r2LoBits;
        sp->r2HiBits = r2HiBits;
        sp->k = k;
        sp->totalM = m;

        const float octZ0 = (oz == 0) ? yMin2 : cut2;
        const float octZ1 = (oz == 0) ? cut2 : yMax2;
        const float zSlabLoF = octZ0 + (octZ1 - octZ0) * (static_cast<float>(sub) * 0.2f);
        const float zSlabHiF = octZ0 + (octZ1 - octZ0) * (static_cast<float>(sub + 1) * 0.2f);
        const bool hasQZL = (oz != 0) || (sub > 0);
        const bool hasQZH = (oz == 0) || (sub < ZSLABS - 1);
        const float qZL = (oz == 1 && sub == 0) ? cut2 : zSlabLoF;
        const float qZH = (oz == 0 && sub == ZSLABS - 1) ? cut2 : zSlabHiF;

        uint32_t outerMask = 0x3Fu;
        if constexpr (IsHalf) {
            auto *cf = UbPtr<float>(offsetof(A, cvtF));
            const float rHalo = r * 1.005f + 1.5e-3f;
            const float cutArr[3] = {cut0, cut1, cut2};
            outerMask = 0u;
            for (int d = 0; d < 3; ++d) {
                cf[d] = cutArr[d];
                const float lo0 = yMin[d] - rHalo;
                const float lo0S = lo0 - (AbsF(lo0) * 0.002f + 1.0e-3f);
                const float hi0 = cutArr[d] + rHalo;
                const float hi0S = hi0 + (AbsF(hi0) * 0.002f + 1.0e-3f);
                const float lo1 = cutArr[d] - rHalo;
                const float lo1S = lo1 - (AbsF(lo1) * 0.002f + 1.0e-3f);
                const float hi1 = yMax[d] + rHalo;
                const float hi1S = hi1 + (AbsF(hi1) * 0.002f + 1.0e-3f);
                if (lo0S > -65000.0f) outerMask |= (1u << d);
                if (hi1S < 65000.0f)  outerMask |= (1u << (3 + d));
                cf[6 + d * 4 + 0] = (lo0S > -65000.0f) ? lo0S : -65000.0f;
                cf[6 + d * 4 + 1] = (hi0S < 65000.0f) ? hi0S : 65000.0f;
                cf[6 + d * 4 + 2] = (lo1S > -65000.0f) ? lo1S : -65000.0f;
                cf[6 + d * 4 + 3] = (hi1S < 65000.0f) ? hi1S : 65000.0f;
            }
            cf[3] = qZL;
            cf[4] = qZH;
            const float szl = qZL - rHalo - (AbsF(qZL) * 0.002f + 1.0e-3f);
            const float szh = qZH + rHalo + (AbsF(qZH) * 0.002f + 1.0e-3f);
            cf[18] = (szl > -65000.0f) ? szl : -65000.0f;
            cf[19] = (szh < 65000.0f) ? szh : 65000.0f;
            FloatToHalfSmall<IsHalf>(20);
        }

        const __ubuf__ half *ch = UbPtr<half>(offsetof(A, cvtH));
        {
            const uint8_t yCmpRep = static_cast<uint8_t>(IsHalf ? ((m + 127) >> 7) : ((m + 63) >> 6));
            const uint8_t mWordsRep = static_cast<uint8_t>((((m + 15) >> 4) + 127) >> 7);
            bool first = true;
            ApplyYCond(0, cut0, half(ch[0]), ox != 0, first, yCmpRep, mWordsRep);
            ApplyYCond(1, cut1, half(ch[1]), oy != 0, first, yCmpRep, mWordsRep);
            if (hasQZL) ApplyYCond(2, qZL, half(ch[3]), true, first, yCmpRep, mWordsRep);
            if (hasQZH) ApplyYCond(2, qZH, half(ch[4]), false, first, yCmpRep, mWordsRep);
        }

        set_mask_count();
        set_vector_mask(0, m);
        vreducev2(UbPtr<uint16_t>(offsetof(A, p0.yRaw)),
                  UbPtr<uint16_t>(offsetof(A, seq16)),
                  UbPtr<uint16_t>(offsetof(A, p0.yMask0)), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        const int qCount = static_cast<int>(get_rsvd_cnt());
        bool prodOverflow = (qCount > Q_CAP);

        if (!prodOverflow && qCount > 0) {
            const uint8_t qRepF = static_cast<uint8_t>((qCount + 63) >> 6);
            set_mask_norm();
            set_vector_mask(0, ~0ull);
            vconv_s162f32(UbPtr<float>(offsetof(A, p0.qIdxF)), UbPtr<int16_t>(offsetof(A, p0.yRaw)), qRepF, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            vconv_f322s32a(UbPtr<int32_t>(offsetof(A, qGid)), UbPtr<float>(offsetof(A, p0.qIdxF)), qRepF, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            set_mask_count();
            set_vector_mask(0, m);
            if constexpr (IsHalf) {
                auto *yS = UbPtr<uint16_t>(offsetof(A, p0.ySoa));
                auto *mU = UbPtr<uint16_t>(offsetof(A, p0.yMask0));
                auto *qH = UbPtr<uint16_t>(offsetof(A, qH));
                vreducev2(qH,             yS,                 mU, 1, 1, 0, 8, 0);
                vreducev2(qH + Q_CAP,     yS + Y_CAP_ALL,     mU, 1, 1, 0, 8, 0);
                vreducev2(qH + 2 * Q_CAP, yS + 2 * Y_CAP_ALL, mU, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                set_vector_mask(0, ~0ull);
                auto *qF = UbPtr<float>(offsetof(A, qF));
                auto *qHP = UbPtr<half>(offsetof(A, qH));
                vconv_f162f32(qF,             qHP,             qRepF, 1, 1, 8, 4);
                vconv_f162f32(qF + Q_CAP,     qHP + Q_CAP,     qRepF, 1, 1, 8, 4);
                vconv_f162f32(qF + 2 * Q_CAP, qHP + 2 * Q_CAP, qRepF, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            } else {
                auto *yS = UbPtr<uint32_t>(offsetof(A, p0.ySoa));
                auto *mU = UbPtr<uint32_t>(offsetof(A, p0.yMask0));
                auto *qO = UbPtr<uint32_t>(offsetof(A, qOrig));
                vreducev2(qO,             yS,                 mU, 1, 1, 0, 8, 0);
                vreducev2(qO + Q_CAP,     yS + Y_CAP_ALL,     mU, 1, 1, 0, 8, 0);
                vreducev2(qO + 2 * Q_CAP, yS + 2 * Y_CAP_ALL, mU, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                set_vector_mask(0, ~0ull);
                auto *qOF = UbPtr<float>(offsetof(A, qOrig));
                auto *qSF = UbPtr<float>(offsetof(A, qF));
                vadds(qSF + 0 * Q_CAP, qOF + 0 * Q_CAP, -mid0, qRepF, 1, 1, 8, 8);
                vadds(qSF + 1 * Q_CAP, qOF + 1 * Q_CAP, -mid1, qRepF, 1, 1, 8, 8);
                vadds(qSF + 2 * Q_CAP, qOF + 2 * Q_CAP, -mid2, qRepF, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmuls(qSF + 0 * Q_CAP, qSF + 0 * Q_CAP, scale, qRepF, 1, 1, 8, 8);
                vmuls(qSF + 1 * Q_CAP, qSF + 1 * Q_CAP, scale, qRepF, 1, 1, 8, 8);
                vmuls(qSF + 2 * Q_CAP, qSF + 2 * Q_CAP, scale, qRepF, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint32_t outBytes = static_cast<uint32_t>(16 * m * k);
        const uint32_t sliceBytes = ((outBytes - DIR_BYTES) / CORES) & ~31u;
        const uint32_t maxPackBlks = MinI(static_cast<int>(sliceBytes >> 5), PACK_OUT_BLKS);

        auto *dirLocal = UbPtr<DirEntry>(offsetof(A, dir));
        for (int o = 0; o < OCTANTS; ++o) {
            dirLocal->cnt[o] = 0;
            dirLocal->offBlk[o] = 0;
        }

        uint32_t curBlk = 0;
        if (!prodOverflow && nxLoc > 0) {
            set_mask_count();
            set_vector_mask(0, 3 * nxLoc);
            if constexpr (IsHalf) {
                auto *xS = UbPtr<uint16_t>(offsetof(A, p1.xSoa));
                auto *xR = UbPtr<uint16_t>(offsetof(A, p1.xRaw));
                auto *pR = UbPtr<uint16_t>(offsetof(A, rgb));
                vreducev2(xS,               xR, pR,      1, 1, 0, 8, 0);
                vreducev2(xS + X_P_CAP,     xR, pR + 32, 1, 1, 0, 8, 0);
                vreducev2(xS + 2 * X_P_CAP, xR, pR + 16, 1, 1, 0, 8, 0);
            } else {
                auto *xS = UbPtr<uint32_t>(offsetof(A, p1.xSoa));
                auto *xR = UbPtr<uint32_t>(offsetof(A, p1.xRaw));
                auto *pR = UbPtr<uint32_t>(offsetof(A, rgb));
                vreducev2(xS,               xR, pR,      1, 1, 0, 8, 0);
                vreducev2(xS + X_P_CAP,     xR, pR + 16, 1, 1, 0, 8, 0);
                vreducev2(xS + 2 * X_P_CAP, xR, pR + 8,  1, 1, 0, 8, 0);
            }
            set_mask_norm();
            pipe_barrier(PIPE_V);

            set_vector_mask(~0ull, ~0ull);
            vadds(reinterpret_cast<__ubuf__ int16_t *>(UbPtr<uint16_t>(offsetof(A, p1.xQ16)) + 3 * X_P_CAP),
                  UbPtr<int16_t>(offsetof(A, seq16)),
                  static_cast<int16_t>(xBeg - ID_BIAS),
                  static_cast<uint8_t>((nxLoc + 127) >> 7), 1, 1, 8, 8);

            if constexpr (!IsHalf) {
                auto *xF = UbPtr<float>(offsetof(A, p1.xSoa));
                auto *tF = UbPtr<float>(offsetof(A, p1.xTmpF));
                auto *t32 = UbPtr<int32_t>(offsetof(A, p1.xTmp32));
                auto *q16 = UbPtr<uint16_t>(offsetof(A, p1.xQ16));
                const uint8_t rep64 = static_cast<uint8_t>((nxLoc + 63) >> 6);
                const float midArr[3] = {mid0, mid1, mid2};
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    set_mask_norm();
                    set_vector_mask(0, ~0ull);
                    vadds(tF, xF + d * X_P_CAP, -midArr[d], rep64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                    vmuls(tF, tF, scale, rep64, 1, 1, 8, 8);                    pipe_barrier(PIPE_V);
                    vmaxs(tF, tF, -32000.0f, rep64, 1, 1, 8, 8);                pipe_barrier(PIPE_V);
                    vmins(tF, tF, 32000.0f, rep64, 1, 1, 8, 8);                 pipe_barrier(PIPE_V);
                    vconv_f322s32a(t32, tF, rep64, 1, 1, 8, 8);                 pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0, 2 * nxLoc);
                    vreducev2(q16 + d * X_P_CAP,
                              reinterpret_cast<__ubuf__ uint16_t *>(t32),
                              reinterpret_cast<__ubuf__ uint16_t *>(t32), 1, 1, 1, 8, 0);
                    set_mask_norm();
                    pipe_barrier(PIPE_V);
                }
            }

            auto *aMask = UbPtr<uint8_t>(offsetof(A, p1.axisMask));
            auto *tMask = UbPtr<uint8_t>(offsetof(A, p1.tmpMask));
            const uint8_t xCmpRep = static_cast<uint8_t>(IsHalf ? ((nxLoc + 127) >> 7) : ((nxLoc + 63) >> 6));
            const float cutArr[3] = {cut0, cut1, cut2};
            const float rHArr[3] = {rH0, rH1, rH2};
            const float qLoArr[3] = {qBoxLo0, qBoxLo1, qBoxLo2};
            const float qHiArr[3] = {qBoxHi0, qBoxHi1, qBoxHi2};
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                auto *mLo = aMask + (d * 2 + 0) * 256;
                auto *mHi = aMask + (d * 2 + 1) * 256;
                if constexpr (IsHalf) {
                    auto *xH = UbPtr<half>(offsetof(A, p1.xSoa)) + d * X_P_CAP;
                    set_vector_mask(~0ull, ~0ull);
                    vcmpvs_le(mLo, xH, half(ch[6 + d * 4 + 1]), xCmpRep, 1, 1, 8, 8);
                    vcmpvs_ge(mHi, xH, half(ch[6 + d * 4 + 2]), xCmpRep, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (outerMask & (1u << d)) {
                        vcmpvs_ge(tMask, xH, half(ch[6 + d * 4 + 0]), xCmpRep, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mLo),
                             reinterpret_cast<__ubuf__ uint16_t *>(mLo),
                             reinterpret_cast<__ubuf__ uint16_t *>(tMask), 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    if (outerMask & (1u << (3 + d))) {
                        vcmpvs_le(tMask, xH, half(ch[6 + d * 4 + 3]), xCmpRep, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(mHi),
                             reinterpret_cast<__ubuf__ uint16_t *>(mHi),
                             reinterpret_cast<__ubuf__ uint16_t *>(tMask), 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                } else {
                    auto *xF = UbPtr<float>(offsetof(A, p1.xSoa)) + d * X_P_CAP;
                    set_vector_mask(0, ~0ull);
                    vcmpvs_le(mLo, xF, float(cutArr[d] + rHArr[d]), xCmpRep, 1, 1, 8, 8);
                    vcmpvs_ge(tMask, xF, float(qLoArr[d]), xCmpRep, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~0ull, ~0ull);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mLo),
                         reinterpret_cast<__ubuf__ uint16_t *>(mLo),
                         reinterpret_cast<__ubuf__ uint16_t *>(tMask), 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0, ~0ull);
                    vcmpvs_ge(mHi, xF, float(cutArr[d] - rHArr[d]), xCmpRep, 1, 1, 8, 8);
                    vcmpvs_le(tMask, xF, float(qHiArr[d]), xCmpRep, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~0ull, ~0ull);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(mHi),
                         reinterpret_cast<__ubuf__ uint16_t *>(mHi),
                         reinterpret_cast<__ubuf__ uint16_t *>(tMask), 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
            }

            auto *srcCoord16 = IsHalf ? UbPtr<uint16_t>(offsetof(A, p1.xSoa)) : UbPtr<uint16_t>(offsetof(A, p1.xQ16));
            auto *srcID16 = UbPtr<uint16_t>(offsetof(A, p1.xQ16)) + 3 * X_P_CAP;
            auto *oMask = UbPtr<uint16_t>(offsetof(A, p1.octMask));
            auto *tmpX = UbPtr<uint16_t>(offsetof(A, p1.tmpX));
            auto *packOut = UbPtr<uint16_t>(offsetof(A, p1.packOut));
            const uint16_t zSentU16 = IsHalf ? HALF_NAN : static_cast<uint16_t>(I16_SENT);
            const uint32_t maxXBlks = static_cast<uint32_t>((nxLoc + 15) >> 4);

            #pragma clang loop unroll(disable)
            for (int o = 0; o < OCTANTS; ++o) {
                const int bx = o & 1, by = (o >> 1) & 1, bz = (o >> 2) & 1;
                set_mask_norm();
                set_vector_mask(~0ull, ~0ull);
                vand(oMask,
                     reinterpret_cast<__ubuf__ uint16_t *>(aMask + (0 * 2 + bx) * 256),
                     reinterpret_cast<__ubuf__ uint16_t *>(aMask + (1 * 2 + by) * 256), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vand(oMask, oMask,
                     reinterpret_cast<__ubuf__ uint16_t *>(aMask + (2 * 2 + bz) * 256), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                const bool directX = (curBlk + maxXBlks <= maxPackBlks);
                auto *dst = packOut + curBlk * 16u;
                set_mask_count();
                set_vector_mask(0, nxLoc);
                vreducev2(directX ? dst : tmpX, srcCoord16, oMask, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const uint32_t c = static_cast<uint32_t>(get_rsvd_cnt());
                if (c == 0u) continue;
                const uint32_t c16 = (c + 15u) & ~15u;
                const uint32_t cBlks = c16 >> 4;
                if (curBlk + 4u * cBlks > maxPackBlks) {
                    prodOverflow = true;
                    break;
                }
                dirLocal->cnt[o] = static_cast<uint16_t>(c);
                dirLocal->offBlk[o] = static_cast<uint16_t>(curBlk);

                if (!directX) {
                    copy_ubuf_to_ubuf(dst, tmpX, 0, 1, static_cast<uint16_t>(cBlks), 0, 0);
                }
                set_mask_count();
                set_vector_mask(0, nxLoc);
                vreducev2(dst + c16,      srcCoord16 + X_P_CAP,     oMask, 1, 1, 0, 8, 0);
                vreducev2(dst + 2u * c16, srcCoord16 + 2 * X_P_CAP, oMask, 1, 1, 0, 8, 0);
                vreducev2(dst + 3u * c16, srcID16,                  oMask, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);

                if (c & 15u) {
                    set_vector_mask(0, 0xFFFFull & ~((1ull << (c & 15u)) - 1ull));
                    vector_dup(dst + 2u * c16 + (c & ~15u), zSentU16, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                }
                curBlk += 4u * cBlks;
            }
        }

        if (prodOverflow) {
            dirLocal->cnt[0] = 0xFFFFu;
        }
        Fence<HardEvent::S_MTE3>();
        Fence<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(outU8 + static_cast<uint32_t>(core) * 32u, dirLocal, 0, 1, 1, 0, 0);
        if (!prodOverflow && curBlk > 0u) {
            copy_ubuf_to_gm(outU8 + DIR_BYTES + static_cast<uint32_t>(core) * sliceBytes,
                            UbPtr<void>(offsetof(A, p1.packOut)), 0, 1, static_cast<uint16_t>(curBlk), 0, 0);
        }

        pipe_barrier(PIPE_ALL);
        SyncAll<true>();

        copy_gm_to_ubuf(UbPtr<void>(offsetof(A, dir)), outU8, 0, 1, CORES, 0, 0);
        Fence<HardEvent::MTE2_S>();

        const __ubuf__ DirEntry *dirAll = UbPtr<DirEntry>(offsetof(A, dir));
        uint32_t pktMeta[CORES];
        bool anyOverflow = false;
        for (int p = 0; p < CORES; ++p) {
            if (dirAll[p].cnt[0] == 0xFFFFu) anyOverflow = true;
            pktMeta[p] = static_cast<uint32_t>(dirAll[p].cnt[oct]) |
                         (static_cast<uint32_t>(dirAll[p].offBlk[oct]) << 16);
        }
        if (anyOverflow) {
            pipe_barrier(PIPE_ALL);
            SyncAll<true>();
            ColdExactRange<DT_X>(xGm, yGm, outGm, t, core);
            return;
        }

        int wStart[CORES], wEnd[CORES];
        int nWaves = 0;
        {
            int p = 0;
            while (p < CORES) {
                wStart[nWaves] = p;
                uint32_t blks = 0;
                while (p < CORES) {
                    const uint32_t c = pktMeta[p] & 0xFFFFu;
                    const uint32_t b = (c == 0u) ? 0u : (((c + 15u) & ~15u) >> 2);
                    if (blks > 0u && blks + b > STAGE_BLKS) break;
                    blks += b;
                    ++p;
                }
                wEnd[nWaves] = p;
                ++nWaves;
            }
        }

        float slabZLoS = hasQZL ? MaxF(-31600.0f, (qZL - mid2) * scale - (rS + 2.0f)) : -31600.0f;
        float slabZHiS = (qZH - mid2) * scale + (rS + 2.0f);
        half slabZLoH = ch[18];
        half slabZHiH = ch[19];
        const uint16_t ySentU16 = IsHalf ? HALF_NAN : static_cast<uint16_t>(I16_SENT);

        int slabN = 0;
        bool slabOverflow = false;
        if (qCount > 0 && nWaves > 0) {
            IssueWaveMte2(outU8, pktMeta, sliceBytes, wStart[0], wEnd[0], 0);
            for (int w = 0; w < nWaves; ++w) {
                const int curId = w & 1;
                const int nxtId = curId ^ 1;
                if (w + 1 < nWaves) {
                    if (w >= 1) WaitFlag<HardEvent::V_MTE2>((nxtId == 0) ? EVENT_ID0 : EVENT_ID1);
                    IssueWaveMte2(outU8, pktMeta, sliceBytes, wStart[w + 1], wEnd[w + 1], nxtId);
                }
                WaitFlag<HardEvent::MTE2_V>((curId == 0) ? EVENT_ID0 : EVENT_ID1);
                if (slabOverflow) {
                    SetFlag<HardEvent::V_MTE2>((curId == 0) ? EVENT_ID0 : EVENT_ID1);
                    continue;
                }

                auto *stg = UbPtr<uint16_t>(offsetof(A, p23.p2.stage)) + curId * (STAGE_BLKS * 16);
                auto *wP = UbPtr<uint16_t>(offsetof(A, p23.p2.wave));
                uint32_t stgBlk = 0;
                uint32_t waveN = 0;
                const int p0W = wStart[w], p1W = wEnd[w];
                #pragma clang loop unroll(disable)
                for (int p = p0W; p < p1W; ++p) {
                    const uint32_t c = pktMeta[p] & 0xFFFFu;
                    if (c == 0u) continue;
                    const uint32_t c16 = (c + 15u) & ~15u;
                    const uint16_t cBlks = static_cast<uint16_t>(c16 >> 4);
                    auto *src = stg + stgBlk * 16u;
                    copy_ubuf_to_ubuf(wP + 0 * WAVE_PTS + waveN, src + 0u * c16, 0, 1, cBlks, 0, 0);
                    copy_ubuf_to_ubuf(wP + 1 * WAVE_PTS + waveN, src + 1u * c16, 0, 1, cBlks, 0, 0);
                    copy_ubuf_to_ubuf(wP + 2 * WAVE_PTS + waveN, src + 2u * c16, 0, 1, cBlks, 0, 0);
                    copy_ubuf_to_ubuf(wP + 3 * WAVE_PTS + waveN, src + 3u * c16, 0, 1, cBlks, 0, 0);
                    stgBlk += 4u * cBlks;
                    waveN += c16;
                }
                SetFlag<HardEvent::V_MTE2>((curId == 0) ? EVENT_ID0 : EVENT_ID1);
                if (waveN == 0u) continue;
                pipe_barrier(PIPE_V);

                auto *wm0 = UbPtr<uint8_t>(offsetof(A, p23.p2.waveMask0));
                auto *wm1 = UbPtr<uint8_t>(offsetof(A, p23.p2.waveMask1));
                auto *wm0_16 = reinterpret_cast<__ubuf__ uint16_t *>(wm0);
                auto *wm1_16 = reinterpret_cast<__ubuf__ uint16_t *>(wm1);
                const uint8_t mRep = static_cast<uint8_t>((((waveN + 15u) >> 4) + 127u) >> 7);

                if constexpr (IsHalf) {
                    auto *wZH = reinterpret_cast<__ubuf__ half *>(wP + 2 * WAVE_PTS);
                    const uint8_t cRep = static_cast<uint8_t>((waveN + 127u) >> 7);
                    set_mask_norm();
                    set_vector_mask(~0ull, ~0ull);
                    if (hasQZL && hasQZH) {
                        vcmpvs_ge(wm0, wZH, slabZLoH, cRep, 1, 1, 8, 8);
                        vcmpvs_le(wm1, wZH, slabZHiH, cRep, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vand(wm0_16, wm0_16, wm1_16, mRep, 1, 1, 1, 8, 8, 8);
                    } else if (hasQZL) {
                        vcmpvs_ge(wm0, wZH, slabZLoH, cRep, 1, 1, 8, 8);
                    } else {
                        vcmpvs_le(wm0, wZH, slabZHiH, cRep, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                } else {
                    auto *wZf = UbPtr<float>(offsetof(A, p23.p2.waveZf));
                    const uint8_t rep64 = static_cast<uint8_t>((waveN + 63u) >> 6);
                    set_mask_norm();
                    set_vector_mask(0, ~0ull);
                    vconv_s162f32(wZf, reinterpret_cast<__ubuf__ int16_t *>(wP + 2 * WAVE_PTS), rep64, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vcmpvs_ge(wm0, wZf, slabZLoS, rep64, 1, 1, 8, 8);
                    if (hasQZH) {
                        vcmpvs_le(wm1, wZf, slabZHiS, rep64, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        set_vector_mask(~0ull, ~0ull);
                        vand(wm0_16, wm0_16, wm1_16, mRep, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                }

                auto *sl = UbPtr<uint16_t>(offsetof(A, p23.slab));
                const bool directSl = (slabN + static_cast<int>(waveN) <= SLAB_CAP);
                auto *tmpSurv = reinterpret_cast<__ubuf__ uint16_t *>(UbPtr<float>(offsetof(A, p23.p2.waveZf)));
                set_mask_count();
                set_vector_mask(0, waveN);
                vreducev2(directSl ? (sl + 0 * SLAB_CAP + slabN) : tmpSurv, wP + 0 * WAVE_PTS, wm0_16, 1, 1, 0, 8, 0);
                if (directSl) {
                    vreducev2(sl + 1 * SLAB_CAP + slabN, wP + 1 * WAVE_PTS, wm0_16, 1, 1, 0, 8, 0);
                    vreducev2(sl + 2 * SLAB_CAP + slabN, wP + 2 * WAVE_PTS, wm0_16, 1, 1, 0, 8, 0);
                    vreducev2(sl + 3 * SLAB_CAP + slabN, wP + 3 * WAVE_PTS, wm0_16, 1, 1, 0, 8, 0);
                }
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const int surv = static_cast<int>(get_rsvd_cnt());
                if (surv == 0) continue;
                const int surv16 = (surv + 15) & ~15;
                if (!directSl) {
                    if (slabN + surv16 > SLAB_CAP) {
                        slabOverflow = true;
                        continue;
                    }
                    copy_ubuf_to_ubuf(sl + 0 * SLAB_CAP + slabN, tmpSurv, 0, 1, static_cast<uint16_t>(surv16 >> 4), 0, 0);
                    set_mask_count();
                    set_vector_mask(0, waveN);
                    vreducev2(sl + 1 * SLAB_CAP + slabN, wP + 1 * WAVE_PTS, wm0_16, 1, 1, 0, 8, 0);
                    vreducev2(sl + 2 * SLAB_CAP + slabN, wP + 2 * WAVE_PTS, wm0_16, 1, 1, 0, 8, 0);
                    vreducev2(sl + 3 * SLAB_CAP + slabN, wP + 3 * WAVE_PTS, wm0_16, 1, 1, 0, 8, 0);
                    set_mask_norm();
                    pipe_barrier(PIPE_V);
                }
                if (surv & 15) {
                    set_vector_mask(0, 0xFFFFull & ~((1ull << (surv & 15)) - 1ull));
                    vector_dup(sl + 1 * SLAB_CAP + slabN + (surv & ~15), ySentU16, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                }
                slabN += surv16;
            }
            if (nWaves >= 2) {
                WaitFlag<HardEvent::V_MTE2>(((nWaves - 1) & 1) ? EVENT_ID1 : EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(((nWaves - 2) & 1) ? EVENT_ID1 : EVENT_ID0);
            } else {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        pipe_barrier(PIPE_ALL);
        SyncAll<true>();

        if (qCount == 0) return;
        if (slabOverflow) {
            ColdExactQueryUb<DT_X>(xGm, yGm, outGm, t, UbPtr<int32_t>(offsetof(A, qGid)), qCount);
            return;
        }
        if (slabN == 0) {
            FillEmptyQueriesCold<DT_X, IsHalf>(outGm, t.m, k, qCount, UbPtr<int32_t>(offsetof(A, qGid)));
            return;
        }

        const float octX0 = (ox == 0) ? yMin0 : cut0;
        const float octX1 = (ox == 0) ? cut0 : yMax0;
        const float octY0 = (oy == 0) ? yMin1 : cut1;
        const float octY1 = (oy == 0) ? cut1 : yMax1;
        const float gridX0 = IsHalf ? octX0 : ((octX0 - mid0) * scale);
        const float gridX1 = IsHalf ? octX1 : ((octX1 - mid0) * scale);
        const float gridY0 = IsHalf ? octY0 : ((octY0 - mid1) * scale);
        const float gridY1 = IsHalf ? octY1 : ((octY1 - mid1) * scale);
        const float stepX = (gridX1 - gridX0) * (1.0f / static_cast<float>(GX));
        const float stepY = (gridY1 - gridY0) * (1.0f / static_cast<float>(GY));
        const float rHaloCell = IsHalf ? (r * 1.005f + 1.5e-3f) : (rS + 2.0f);

        {
            auto *qFP = UbPtr<float>(offsetof(A, qF));
            auto *qXM = UbPtr<uint8_t>(offsetof(A, qXMask));
            auto *qYM = UbPtr<uint8_t>(offsetof(A, qYMask));
            const uint8_t qRep = static_cast<uint8_t>((qCount + 63) >> 6);
            set_mask_norm();
            set_vector_mask(0, ~0ull);
            vcmpvs_lt(qXM + 0 * 32, qFP + 0 * Q_CAP, float(gridX0 + stepX),        qRep, 1, 1, 8, 8);
            vcmpvs_lt(qXM + 1 * 32, qFP + 0 * Q_CAP, float(gridX0 + 2.0f * stepX), qRep, 1, 1, 8, 8);
            vcmpvs_lt(qXM + 2 * 32, qFP + 0 * Q_CAP, float(gridX0 + 3.0f * stepX), qRep, 1, 1, 8, 8);
            vcmpvs_lt(qYM + 0 * 32, qFP + 1 * Q_CAP, float(gridY0 + stepY),        qRep, 1, 1, 8, 8);
            vcmpvs_lt(qYM + 1 * 32, qFP + 1 * Q_CAP, float(gridY0 + 2.0f * stepY), qRep, 1, 1, 8, 8);
            vcmpvs_lt(qYM + 2 * 32, qFP + 1 * Q_CAP, float(gridY0 + 3.0f * stepY), qRep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0, 0xFFFFull);
            auto *x16 = reinterpret_cast<__ubuf__ int16_t *>(qXM);
            auto *y16 = reinterpret_cast<__ubuf__ int16_t *>(qYM);
            vnot(reinterpret_cast<__ubuf__ uint16_t *>(x16 + 3 * 16), reinterpret_cast<__ubuf__ uint16_t *>(x16 + 2 * 16), 1, 1, 1, 8, 8);
            vnot(reinterpret_cast<__ubuf__ uint16_t *>(y16 + 3 * 16), reinterpret_cast<__ubuf__ uint16_t *>(y16 + 2 * 16), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(x16 + 2 * 16, x16 + 2 * 16, x16 + 1 * 16, 1, 1, 1, 1, 8, 8, 8);
            vsub(y16 + 2 * 16, y16 + 2 * 16, y16 + 1 * 16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(x16 + 1 * 16, x16 + 1 * 16, x16 + 0 * 16, 1, 1, 1, 1, 8, 8, 8);
            vsub(y16 + 1 * 16, y16 + 1 * 16, y16 + 0 * 16, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        {
            auto *sl = UbPtr<uint16_t>(offsetof(A, p23.slab));
            auto *yMasks = UbPtr<uint8_t>(offsetof(A, p23.p3.yStripMask));
            auto *tM = UbPtr<uint8_t>(offsetof(A, p23.p3.cellMasks));
            const uint8_t mRep = static_cast<uint8_t>((((slabN + 15) >> 4) + 127) >> 7);
            auto *cf = UbPtr<float>(offsetof(A, cvtF));
            if constexpr (IsHalf) {
                for (int iy = 0; iy < GY; ++iy) {
                    const float lo = gridY0 + static_cast<float>(iy) * stepY;
                    const float hi = gridY0 + static_cast<float>(iy + 1) * stepY;
                    const float yl = lo - rHaloCell - (AbsF(lo) * 0.002f + 1.0e-3f);
                    const float yh = hi + rHaloCell + (AbsF(hi) * 0.002f + 1.0e-3f);
                    cf[iy * 2 + 0] = MaxF(-65000.0f, yl);
                    cf[iy * 2 + 1] = MinF(65000.0f, yh);
                }
                FloatToHalfSmall<IsHalf>(GY * 2);
                auto *slYH = reinterpret_cast<__ubuf__ half *>(sl + 1 * SLAB_CAP);
                const uint8_t cRep = static_cast<uint8_t>((slabN + 127) >> 7);
                set_mask_norm();
                set_vector_mask(~0ull, ~0ull);
                #pragma clang loop unroll(disable)
                for (int iy = 0; iy < GY; ++iy) {
                    auto *dst = yMasks + iy * 640;
                    vcmpvs_ge(dst, slYH, half(ch[iy * 2 + 0]), cRep, 1, 1, 8, 8);
                    vcmpvs_le(tM,  slYH, half(ch[iy * 2 + 1]), cRep, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(dst),
                         reinterpret_cast<__ubuf__ uint16_t *>(dst),
                         reinterpret_cast<__ubuf__ uint16_t *>(tM), mRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
            } else {
                auto *slabYf = UbPtr<float>(offsetof(A, p23.p3.plane0));
                const uint8_t rep64 = static_cast<uint8_t>((slabN + 63) >> 6);
                set_mask_norm();
                set_vector_mask(0, ~0ull);
                vconv_s162f32(slabYf, reinterpret_cast<__ubuf__ int16_t *>(sl + 1 * SLAB_CAP), rep64, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                #pragma clang loop unroll(disable)
                for (int iy = 0; iy < GY; ++iy) {
                    const float lo = MaxF(-31600.0f, gridY0 + static_cast<float>(iy) * stepY - rHaloCell);
                    const float hi = gridY0 + static_cast<float>(iy + 1) * stepY + rHaloCell;
                    auto *dst = yMasks + iy * 640;
                    set_vector_mask(0, ~0ull);
                    vcmpvs_ge(dst, slabYf, float(lo), rep64, 1, 1, 8, 8);
                    vcmpvs_le(tM,  slabYf, float(hi), rep64, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(~0ull, ~0ull);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(dst),
                         reinterpret_cast<__ubuf__ uint16_t *>(dst),
                         reinterpret_cast<__ubuf__ uint16_t *>(tM), mRep, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
            }
        }

        uint32_t outState = 0u;
        auto *sl = UbPtr<uint16_t>(offsetof(A, p23.slab));
        auto *yMasks = UbPtr<uint8_t>(offsetof(A, p23.p3.yStripMask));
        auto *qXM16 = UbPtr<uint16_t>(offsetof(A, qXMask));
        auto *qYM16 = UbPtr<uint16_t>(offsetof(A, qYMask));
        auto *qCM16 = UbPtr<uint16_t>(offsetof(A, qCellMask));
        auto *qCM32 = reinterpret_cast<__ubuf__ uint32_t *>(qCM16);
        auto *cf = UbPtr<float>(offsetof(A, cvtF));

        #pragma clang loop unroll(disable)
        for (int iy = 0; iy < GY; ++iy) {
            auto *yM16 = reinterpret_cast<__ubuf__ uint16_t *>(yMasks + iy * 640);

            set_mask_count();
            set_vector_mask(0, slabN);
            vreducev2(UbPtr<uint16_t>(offsetof(A, p23.p3.plane0)), sl + 3 * SLAB_CAP, yM16, 1, 1, 0, 8, 0);
            set_mask_norm();
            pipe_barrier(PIPE_V);
            Fence<HardEvent::V_S>();
            const int stripN = static_cast<int>(get_rsvd_cnt());

            if (stripN == 0 || stripN > STRIP_CAP) {
                if (outState & 2u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                if (outState & 4u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                outState &= 1u;
                set_mask_count();
                set_vector_mask(0, qCount);
                vreducev2(UbPtr<uint32_t>(offsetof(A, cellGid)), UbPtr<uint32_t>(offsetof(A, qGid)),
                          reinterpret_cast<__ubuf__ uint32_t *>(qYM16 + iy * 16), 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const int nSQ = static_cast<int>(get_rsvd_cnt());
                if (nSQ > 0) {
                    if (stripN == 0) FillEmptyQueriesCold<DT_X, IsHalf>(outGm, t.m, k, nSQ, UbPtr<int32_t>(offsetof(A, cellGid)));
                    else ColdExactQueryUb<DT_X>(xGm, yGm, outGm, t, UbPtr<int32_t>(offsetof(A, cellGid)), nSQ);
                }
                continue;
            }

            copy_ubuf_to_ubuf(UbPtr<uint16_t>(offsetof(A, p23.p3.stripID)),
                              UbPtr<uint16_t>(offsetof(A, p23.p3.plane0)),
                              0, 1, static_cast<uint16_t>((stripN + 15) >> 4), 0, 0);
            set_mask_count();
            set_vector_mask(0, slabN);
            if constexpr (IsHalf) {
                auto *stH = UbPtr<uint16_t>(offsetof(A, p23.p3.stripCoord));
                vreducev2(stH + 0 * STRIP_CAP, sl + 0 * SLAB_CAP, yM16, 1, 1, 0, 8, 0);
                vreducev2(stH + 1 * STRIP_CAP, sl + 1 * SLAB_CAP, yM16, 1, 1, 0, 8, 0);
                vreducev2(stH + 2 * STRIP_CAP, sl + 2 * SLAB_CAP, yM16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
            } else {
                auto *st16 = UbPtr<uint16_t>(offsetof(A, p23.p3.strip16));
                vreducev2(st16 + 0 * STRIP_CAP, sl + 0 * SLAB_CAP, yM16, 1, 1, 0, 8, 0);
                vreducev2(st16 + 1 * STRIP_CAP, sl + 1 * SLAB_CAP, yM16, 1, 1, 0, 8, 0);
                vreducev2(st16 + 2 * STRIP_CAP, sl + 2 * SLAB_CAP, yM16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                auto *stF = UbPtr<float>(offsetof(A, p23.p3.stripCoord));
                const uint8_t stRepF = static_cast<uint8_t>((stripN + 63) >> 6);
                set_vector_mask(0, ~0ull);
                vconv_s162f32(stF + 0 * STRIP_CAP, reinterpret_cast<__ubuf__ int16_t *>(st16 + 0 * STRIP_CAP), stRepF, 1, 1, 8, 4);
                vconv_s162f32(stF + 1 * STRIP_CAP, reinterpret_cast<__ubuf__ int16_t *>(st16 + 1 * STRIP_CAP), stRepF, 1, 1, 8, 4);
                vconv_s162f32(stF + 2 * STRIP_CAP, reinterpret_cast<__ubuf__ int16_t *>(st16 + 2 * STRIP_CAP), stRepF, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            }

            const uint8_t stCmpRep = static_cast<uint8_t>(IsHalf ? ((stripN + 127) >> 7) : ((stripN + 63) >> 6));
            const uint8_t stMRep = static_cast<uint8_t>((((stripN + 15) >> 4) + 127) >> 7);

            #pragma clang loop unroll(disable)
            for (int ix = 0; ix < GX; ++ix) {
                set_mask_norm();
                set_vector_mask(0, 0xFFFFull);
                vand(qCM16, qYM16 + iy * 16, qXM16 + ix * 16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0, qCount);
                vreducev2(UbPtr<uint32_t>(offsetof(A, cellGid)), UbPtr<uint32_t>(offsetof(A, qGid)), qCM32, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const int nCellQ = static_cast<int>(get_rsvd_cnt());
                if (nCellQ == 0) continue;

                set_mask_count();
                set_vector_mask(0, qCount);
                auto *cQF32 = UbPtr<uint32_t>(offsetof(A, cellQF));
                auto *qF32 = UbPtr<uint32_t>(offsetof(A, qF));
                vreducev2(cQF32 + 0 * Q_CAP, qF32 + 0 * Q_CAP, qCM32, 1, 1, 0, 8, 0);
                vreducev2(cQF32 + 1 * Q_CAP, qF32 + 1 * Q_CAP, qCM32, 1, 1, 0, 8, 0);
                vreducev2(cQF32 + 2 * Q_CAP, qF32 + 2 * Q_CAP, qCM32, 1, 1, 0, 8, 0);
                if constexpr (IsHalf) {
                    auto *cQH16 = UbPtr<uint16_t>(offsetof(A, cellQH));
                    auto *qH16 = UbPtr<uint16_t>(offsetof(A, qH));
                    vreducev2(cQH16 + 0 * Q_CAP, qH16 + 0 * Q_CAP, qCM16, 1, 1, 0, 8, 0);
                    vreducev2(cQH16 + 1 * Q_CAP, qH16 + 1 * Q_CAP, qCM16, 1, 1, 0, 8, 0);
                    vreducev2(cQH16 + 2 * Q_CAP, qH16 + 2 * Q_CAP, qCM16, 1, 1, 0, 8, 0);
                } else {
                    auto *cQO32 = UbPtr<uint32_t>(offsetof(A, cellQOrig));
                    auto *qO32 = UbPtr<uint32_t>(offsetof(A, qOrig));
                    vreducev2(cQO32 + 0 * Q_CAP, qO32 + 0 * Q_CAP, qCM32, 1, 1, 0, 8, 0);
                    vreducev2(cQO32 + 1 * Q_CAP, qO32 + 1 * Q_CAP, qCM32, 1, 1, 0, 8, 0);
                    vreducev2(cQO32 + 2 * Q_CAP, qO32 + 2 * Q_CAP, qCM32, 1, 1, 0, 8, 0);
                }
                set_mask_norm();
                pipe_barrier(PIPE_V);

                float bxLo0, bxHi0, bxLo1, bxHi1, bxLo2, bxHi2;
                if (nCellQ <= 64) {
                    auto *cQFP = UbPtr<float>(offsetof(A, cellQF));
                    set_vector_mask(0, (nCellQ == 64) ? ~0ull : ((1ull << nCellQ) - 1ull));
                    vcmin(cf + 0 * 8, cQFP + 0 * Q_CAP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(cf + 1 * 8, cQFP + 0 * Q_CAP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmin(cf + 2 * 8, cQFP + 1 * Q_CAP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(cf + 3 * 8, cQFP + 1 * Q_CAP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmin(cf + 4 * 8, cQFP + 2 * Q_CAP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(cf + 5 * 8, cQFP + 2 * Q_CAP, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                    pipe_barrier(PIPE_V);
                    Fence<HardEvent::V_S>();
                    bxLo0 = cf[0 * 8]; bxHi0 = cf[1 * 8];
                    bxLo1 = cf[2 * 8]; bxHi1 = cf[3 * 8];
                    bxLo2 = cf[4 * 8]; bxHi2 = cf[5 * 8];
                } else {
                    bxLo0 = gridX0 + static_cast<float>(ix) * stepX;
                    bxHi0 = bxLo0 + stepX;
                    bxLo1 = gridY0 + static_cast<float>(iy) * stepY;
                    bxHi1 = bxLo1 + stepY;
                    bxLo2 = IsHalf ? zSlabLoF : ((zSlabLoF - mid2) * scale);
                    bxHi2 = IsHalf ? zSlabHiF : ((zSlabHiF - mid2) * scale);
                }

                auto *cmBase = UbPtr<uint8_t>(offsetof(A, p23.p3.cellMasks));
                auto *m0 = reinterpret_cast<__ubuf__ uint16_t *>(cmBase + 0 * 512);
                auto *m1 = reinterpret_cast<__ubuf__ uint16_t *>(cmBase + 1 * 512);
                auto *m2 = reinterpret_cast<__ubuf__ uint16_t *>(cmBase + 2 * 512);
                auto *m3 = reinterpret_cast<__ubuf__ uint16_t *>(cmBase + 3 * 512);
                auto *m4 = reinterpret_cast<__ubuf__ uint16_t *>(cmBase + 4 * 512);
                auto *m5 = reinterpret_cast<__ubuf__ uint16_t *>(cmBase + 5 * 512);

                if constexpr (IsHalf) {
                    cf[0] = MaxF(-65000.0f, bxLo0 - rHaloCell - (AbsF(bxLo0) * 0.002f + 1.0e-3f));
                    cf[1] = MinF( 65000.0f, bxHi0 + rHaloCell + (AbsF(bxHi0) * 0.002f + 1.0e-3f));
                    cf[2] = MaxF(-65000.0f, bxLo1 - rHaloCell - (AbsF(bxLo1) * 0.002f + 1.0e-3f));
                    cf[3] = MinF( 65000.0f, bxHi1 + rHaloCell + (AbsF(bxHi1) * 0.002f + 1.0e-3f));
                    cf[4] = MaxF(-65000.0f, bxLo2 - rHaloCell - (AbsF(bxLo2) * 0.002f + 1.0e-3f));
                    cf[5] = MinF( 65000.0f, bxHi2 + rHaloCell + (AbsF(bxHi2) * 0.002f + 1.0e-3f));
                    FloatToHalfSmall<IsHalf>(6);
                    auto *stH = UbPtr<half>(offsetof(A, p23.p3.stripCoord));
                    set_mask_norm();
                    set_vector_mask(~0ull, ~0ull);
                    vcmpvs_ge(cmBase + 0 * 512, stH + 0 * STRIP_CAP, half(ch[0]), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_le(cmBase + 1 * 512, stH + 0 * STRIP_CAP, half(ch[1]), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_ge(cmBase + 2 * 512, stH + 1 * STRIP_CAP, half(ch[2]), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_le(cmBase + 3 * 512, stH + 1 * STRIP_CAP, half(ch[3]), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_ge(cmBase + 4 * 512, stH + 2 * STRIP_CAP, half(ch[4]), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_le(cmBase + 5 * 512, stH + 2 * STRIP_CAP, half(ch[5]), stCmpRep, 1, 1, 8, 8);
                } else {
                    auto *stF = UbPtr<float>(offsetof(A, p23.p3.stripCoord));
                    set_mask_norm();
                    set_vector_mask(0, ~0ull);
                    vcmpvs_ge(cmBase + 0 * 512, stF + 0 * STRIP_CAP, float(bxLo0 - rHaloCell), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_le(cmBase + 1 * 512, stF + 0 * STRIP_CAP, float(bxHi0 + rHaloCell), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_ge(cmBase + 2 * 512, stF + 1 * STRIP_CAP, float(bxLo1 - rHaloCell), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_le(cmBase + 3 * 512, stF + 1 * STRIP_CAP, float(bxHi1 + rHaloCell), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_ge(cmBase + 4 * 512, stF + 2 * STRIP_CAP, float(bxLo2 - rHaloCell), stCmpRep, 1, 1, 8, 8);
                    vcmpvs_le(cmBase + 5 * 512, stF + 2 * STRIP_CAP, float(bxHi2 + rHaloCell), stCmpRep, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(~0ull, ~0ull);
                vand(m0, m0, m1, stMRep, 1, 1, 1, 8, 8, 8);
                vand(m2, m2, m3, stMRep, 1, 1, 1, 8, 8, 8);
                vand(m4, m4, m5, stMRep, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vand(m0, m0, m2, stMRep, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vand(m0, m0, m4, stMRep, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                set_mask_count();
                set_vector_mask(0, stripN);
                vreducev2(UbPtr<uint16_t>(offsetof(A, p23.p3.plane0)),
                          UbPtr<uint16_t>(offsetof(A, p23.p3.stripID)), m0, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const int nc = static_cast<int>(get_rsvd_cnt());

                if (nc > CELL_CAP) {
                    if (outState & 2u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    if (outState & 4u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    outState &= 1u;
                    ColdExactQueryUb<DT_X>(xGm, yGm, outGm, t, UbPtr<int32_t>(offsetof(A, cellGid)), nCellQ);
                    continue;
                }

                if (nc > 0) {
                    copy_ubuf_to_ubuf(UbPtr<uint16_t>(offsetof(A, p23.p3.cellID)),
                                      UbPtr<uint16_t>(offsetof(A, p23.p3.plane0)),
                                      0, 1, static_cast<uint16_t>((nc + 15) >> 4), 0, 0);
                    pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0, stripN);
                    if constexpr (IsHalf) {
                        auto *cH = UbPtr<uint16_t>(offsetof(A, p23.p3.cellCoord));
                        auto *stH = UbPtr<uint16_t>(offsetof(A, p23.p3.stripCoord));
                        vreducev2(cH + 0 * CELL_CAP, stH + 0 * STRIP_CAP, m0, 1, 1, 0, 8, 0);
                        vreducev2(cH + 1 * CELL_CAP, stH + 1 * STRIP_CAP, m0, 1, 1, 0, 8, 0);
                        vreducev2(cH + 2 * CELL_CAP, stH + 2 * STRIP_CAP, m0, 1, 1, 0, 8, 0);
                        set_mask_norm();
                        pipe_barrier(PIPE_V);
                    } else {
                        auto *st16 = UbPtr<uint16_t>(offsetof(A, p23.p3.strip16));
                        auto *tmpC = UbPtr<uint16_t>(offsetof(A, p23.p3.plane0));
                        vreducev2(tmpC + 0 * CELL_CAP, st16 + 0 * STRIP_CAP, m0, 1, 1, 0, 8, 0);
                        vreducev2(tmpC + 1 * CELL_CAP, st16 + 1 * STRIP_CAP, m0, 1, 1, 0, 8, 0);
                        vreducev2(tmpC + 2 * CELL_CAP, st16 + 2 * STRIP_CAP, m0, 1, 1, 0, 8, 0);
                        set_mask_norm();
                        pipe_barrier(PIPE_V);
                        auto *cF = UbPtr<float>(offsetof(A, p23.p3.cellCoord));
                        const uint8_t cRepF = static_cast<uint8_t>((nc + 63) >> 6);
                        set_vector_mask(0, ~0ull);
                        vconv_s162f32(cF + 0 * CELL_CAP, reinterpret_cast<__ubuf__ int16_t *>(tmpC + 0 * CELL_CAP), cRepF, 1, 1, 8, 4);
                        vconv_s162f32(cF + 1 * CELL_CAP, reinterpret_cast<__ubuf__ int16_t *>(tmpC + 1 * CELL_CAP), cRepF, 1, 1, 8, 4);
                        vconv_s162f32(cF + 2 * CELL_CAP, reinterpret_cast<__ubuf__ int16_t *>(tmpC + 2 * CELL_CAP), cRepF, 1, 1, 8, 4);
                        pipe_barrier(PIPE_V);
                    }
                }

                #pragma clang loop unroll(disable)
                for (int q0 = 0; q0 < nCellQ; q0 += Q_WAVE) {
                    const int nQ = MinI(Q_WAVE, nCellQ - q0);
                    outState = ScoreAndStoreWave(xGm, outGm, q0, nQ, nc, outState);
                }
            }
        }

        if (outState & 2u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (outState & 4u) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }
};

}  // namespace RadiusProdHalo

template <typename DT_X>
__aicore__ inline void RunProdHaloWide3D(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y,
                                         GM_ADDR out, const RadiusTilingData &t, GM_ADDR tilingGm) {
    (void)ptr_x;
    (void)ptr_y;
    RadiusProdHalo::ProdHaloWideKernel<DT_X, sizeof(DT_X) == 2>::Run(x, y, out, t, tilingGm);
}
