#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"

using namespace AscendC;

// Resident multi-batch 3D radius kernel (AIV_ONLY, zero SyncAll).
// - Keeps the assigned batch's reference points (N <= 4096) in UB.
// - Distributes cores across non-empty batches by estimated work.
// - Hot FP16 path (HalfSingleShot3D): single 16 KiB I-Cache page (Run + ProcessBatch),
//   host-supplied static lane tables, 3-plane 0-conflict native FP16 scoring (PLANE_H=12288),
//   per-core 3D spatial bricks with halo-balanced cuts, post-extract vectorized ignore_same,
//   and 4x-unrolled 2D MTE3 output writes.
// - Cold path (RunExactFloat3D): exact FP32 scoring for float inputs and extreme-r2 FP16 inputs.
namespace RadiusMB3D {

constexpr int MAX_N = 4096;
constexpr int MAX_B = 16;
constexpr int HITS_CAP = 4608; // 9 KiB in int16 (288 * 16 or 144 * 32)
constexpr int RGB_WORDS = (3 * MAX_N) / 32 + 32;

__aicore__ inline int ClampInt(int64_t v, int hi) {
    return v < 0 ? 0 : (v > hi ? hi : static_cast<int>(v));
}

__aicore__ inline int MinInt(int a, int b) { return a < b ? a : b; }
__aicore__ inline int MaxInt(int a, int b) { return a > b ? a : b; }
__aicore__ inline float AbsF(float a) { return a < 0.0f ? -a : a; }
__aicore__ inline float MinF(float a, float b) { return a < b ? a : b; }

__aicore__ inline half FloatToHalfFast(float f) {
    const uint32_t u = *reinterpret_cast<const uint32_t *>(&f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int exp32 = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant32 = u & 0x7FFFFFu;
    uint16_t h;
    if (exp32 < -14) {
        h = static_cast<uint16_t>(s);
    } else if (exp32 > 15) {
        h = static_cast<uint16_t>(s | 0x7BFFu);
    } else {
        h = static_cast<uint16_t>(s | (static_cast<uint32_t>(exp32 + 15) << 10) | (mant32 >> 13));
    }
    return *reinterpret_cast<const half *>(&h);
}

// Pure integer IEEE-754 half->float conversion (zero __gnu_h2f_ieee call).
__aicore__ inline float HalfBitsToFloat(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 113;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    return *reinterpret_cast<const float *>(&f);
}

template <HardEvent E>
__aicore__ inline void Fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

template <typename U>
__aicore__ inline void LoadPad(const LocalTensor<U> &dst, const GlobalTensor<U> &src, uint32_t count) {
    DataCopyPad(dst, src, {1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0},
                DataCopyPadExtParams<U>{false, 0, 0, 0});
}

__attribute__((noinline, section(".radius_mb3d_cold"))) __aicore__ inline void FillEmptyRange(
    __gm__ int64_t *outRawPtr, uint32_t bufOff, int64_t m, int k, int q0, int q1) {
    const int total = (q1 - q0) * k;
    if (total <= 0) return;
    GlobalTensor<int64_t> outGM;
    outGM.SetGlobalBuffer(outRawPtr);
    LocalTensor<int64_t> buf(TPosition::VECCALC, bufOff, 2048);
    const int chunk = 2048;
    Duplicate(buf.template ReinterpretCast<int32_t>(), int32_t(-1), 2 * MinInt(total, chunk));
    Fence<HardEvent::V_MTE3>();
    for (int done = 0; done < total; done += chunk) {
        const int take = MinInt(chunk, total - done);
        const DataCopyExtParams cp{1, static_cast<uint32_t>(take * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(outGM[static_cast<int64_t>(q0) * k + done], buf, cp);
        DataCopyPad(outGM[(m + q0) * k + done], buf, cp);
    }
    Fence<HardEvent::MTE3_V>();
}

struct BatchAssignment {
    int xb, xe, yb, ye, q0, q1;
    int batchCores, localCore;
    bool valid;
};

__aicore__ inline BatchAssignment AssignCore(const __ubuf__ int64_t *ptrUb,
                                             const RadiusTilingData &t, int core) {
    const int bx = static_cast<int>(t.rx - 1);
    const int by = static_cast<int>(t.ry - 1);
    const int n = static_cast<int>(t.n);
    const int m = static_cast<int>(t.m);
    const int used = static_cast<int>(t.used_cores);

    int xBeg[MAX_B], xEnd[MAX_B], yBeg[MAX_B], yEnd[MAX_B];
    int64_t cost[MAX_B];
    int cores[MAX_B];

    int64_t totalCost = 0;
    int activeBatches = 0;
    for (int b = 0; b < by; ++b) {
        yBeg[b] = (b == 0) ? 0 : ClampInt(ptrUb[20 + b], m);
        yEnd[b] = (b == by - 1) ? m : ClampInt(ptrUb[20 + b + 1], m);
        if (b < bx) {
            xBeg[b] = (b == 0) ? 0 : ClampInt(ptrUb[b], n);
            xEnd[b] = (b == bx - 1) ? n : ClampInt(ptrUb[b + 1], n);
        } else {
            xBeg[b] = n;
            xEnd[b] = n;
        }
        const int my = yEnd[b] - yBeg[b];
        const int nx = xEnd[b] - xBeg[b];
        if (my > 0) {
            int64_t perQ;
            if (nx <= 0) {
                perQ = 32;
            } else if (nx <= 512) {
                perQ = ((nx + 127) & ~127) + 128;
            } else {
                perQ = 896 + (nx >> 3);
            }
            cost[b] = static_cast<int64_t>(my) * perQ;
            totalCost += cost[b];
            cores[b] = 1;
            ++activeBatches;
        } else {
            cost[b] = 0;
            cores[b] = 0;
        }
    }

    int rem = used - activeBatches;
    if (rem > 0 && totalCost > 0) {
        int extraBudget = rem;
        for (int b = 0; b < by; ++b) {
            if (cores[b] == 0) continue;
            const int maxC = yEnd[b] - yBeg[b];
            const int share = static_cast<int>((cost[b] * extraBudget) / totalCost);
            const int add = MinInt(share, MinInt(rem, maxC - 1));
            cores[b] += add;
            rem -= add;
        }
    }
    while (rem > 0) {
        int best = -1;
        for (int b = 0; b < by; ++b) {
            if (cores[b] == 0) continue;
            if (cores[b] >= yEnd[b] - yBeg[b]) continue;
            if (best < 0 || cost[b] * cores[best] > cost[best] * cores[b]) {
                best = b;
            }
        }
        if (best < 0) break;
        ++cores[best];
        --rem;
    }

    int cursor = 0;
    for (int b = 0; b < by; ++b) {
        const int c = cores[b];
        if (c == 0) continue;
        if (core >= cursor && core < cursor + c) {
            const int local = core - cursor;
            const int my = yEnd[b] - yBeg[b];
            const int q0 = yBeg[b] + (my * local) / c;
            const int q1 = yBeg[b] + (my * (local + 1)) / c;
            return {xBeg[b], xEnd[b], yBeg[b], yEnd[b], q0, q1, c, local, q1 > q0};
        }
        cursor += c;
    }
    return {0, 0, 0, 0, 0, 0, 0, 0, false};
}

__aicore__ inline void Factor3D(int c, int &gx, int &gy, int &gz) {
    if (c == 18) { gx = 3; gy = 3; gz = 2; return; }
    if (c == 20) { gx = 5; gy = 2; gz = 2; return; }
    if (c == 16) { gx = 4; gy = 2; gz = 2; return; }
    if (c == 12) { gx = 3; gy = 2; gz = 2; return; }
    if (c == 24) { gx = 4; gy = 3; gz = 2; return; }
    int bestSum = c + 3;
    gx = c;
    gy = 1;
    gz = 1;
    for (int a = 1; a * a * a <= c; ++a) {
        if (c % a != 0) continue;
        const int rem = c / a;
        for (int b = a; b * b <= rem; ++b) {
            if (rem % b != 0) continue;
            const int d = rem / b;
            if (a + b + d < bestSum) {
                bestSum = a + b + d;
                gx = d;
                gy = b;
                gz = a;
            }
        }
    }
}

__aicore__ inline void ExpandRgbPattern(LocalTensor<uint32_t> rgb, int nElems) {
    const int needWords = ((nElems + 31) / 32 + 24 + 23) / 24 * 24;
    const int maxWords = RGB_WORDS & ~7;
    const int target = MinInt(needWords, maxWords);
    int ready = 24;
    while (ready < target) {
        const int take = MinInt(ready, target - ready);
        DataCopy(rgb[ready], rgb, take);
        PipeBarrier<PIPE_V>();
        ready += take;
    }
}

__aicore__ inline void BuildKMaskVec(LocalTensor<uint32_t> kMask, int maxRows, int k, int pitch) {
    const int words = (maxRows * pitch + 31) / 32;
    const int wAlign = (words + 7) & ~7;
    if (pitch == 8) {
        const uint32_t bytePat = (1u << k) - 1u;
        const uint32_t wordPat = bytePat | (bytePat << 8) | (bytePat << 16) | (bytePat << 24);
        Duplicate(kMask, wordPat, wAlign);
    } else if (pitch == 16) {
        const uint32_t halfPat = (k == 16) ? 0xFFFFu : ((1u << k) - 1u);
        const uint32_t wordPat = halfPat | (halfPat << 16);
        Duplicate(kMask, wordPat, wAlign);
    } else if (pitch == 32) {
        const uint32_t wordPat = (k == 32) ? 0xFFFFFFFFu : ((1u << k) - 1u);
        Duplicate(kMask, wordPat, wAlign);
    } else {
        const uint32_t rowPat = (1u << k) - 1u;
        for (int r = 0; r < maxRows; r += 4) {
            const int base = (r / 4) * 3;
            kMask.SetValue(base,     rowPat | (rowPat << 24));
            kMask.SetValue(base + 1, (rowPat >> 8) | (rowPat << 16));
            kMask.SetValue(base + 2, (rowPat >> 16) | (rowPat << 8));
        }
        Fence<HardEvent::S_V>();
    }
}

template <typename U, uint32_t TotalBytes>
__aicore__ inline LocalTensor<U> MakeBuf(uint32_t off) {
    return LocalTensor<U>(TPosition::VECCALC, off, (TotalBytes - off) / sizeof(U));
}

// Cold exact FP32 path: handles float inputs and extreme-r2 FP16 inputs.
template <typename T>
__attribute__((noinline, section(".radius_mb3d_cold"))) __aicore__ void RunExactFloat3D(
    GM_ADDR xx, GM_ADDR yy, GM_ADDR pxx, GM_ADDR pyy, GM_ADDR oo, const RadiusTilingData &t) {
    static constexpr bool IS_HALF = (sizeof(T) == 2);
    static constexpr int PLANE_F = 4096;
    static constexpr int Q_MAX = 32;
    static constexpr int Y_CHUNK = IS_HALF ? 1664 : 640;
    static constexpr int Y_BATCH = 288;

    struct FBufs {
        float xf[3 * MAX_N];
        float pad0[32];
        float plane0[PLANE_F];
        float pad1[64];
        float plane1[PLANE_F];
        float pad2[64];
        float plane2[PLANE_F];
        float pad3[96];
        float plane3[PLANE_F];
        float padBrc[64];
        float yBrc[3 * Q_MAX * 8];
        float yf[3 * Y_BATCH];
        int16_t xIdx16[MAX_N];
        int16_t seqIdx16[Y_CHUNK];
        int32_t seqIdx32[64];
        uint8_t fullSure[4096];
        uint8_t maskTmp[1024];
        int16_t hits16[HITS_CAP];
        uint32_t rgb[RGB_WORDS];
        uint32_t kMask16[160];
        uint32_t kMaskQ[160];
        int64_t ptrs[40];
    };
    static_assert(sizeof(FBufs) <= 186 * 1024);

    SetMaskNorm();

    GlobalTensor<T> xGM, yGM;
    GlobalTensor<int64_t> outGM, pxGM, pyGM;
    xGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xx));
    yGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(yy));
    outGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(oo));
    pxGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(pxx));
    pyGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(pyy));

    auto ptrBuf = MakeBuf<int64_t, sizeof(FBufs)>(offsetof(FBufs, ptrs));
    LoadPad(ptrBuf, pxGM, static_cast<uint32_t>(t.rx));
    LoadPad(ptrBuf[20], pyGM, static_cast<uint32_t>(t.ry));
    Fence<HardEvent::MTE2_S>();

    const BatchAssignment job = AssignCore(reinterpret_cast<const __ubuf__ int64_t *>(offsetof(FBufs, ptrs)),
                                           t, GetBlockIdx());
    if (!job.valid) return;

    const int k = static_cast<int>(t.max_num_neighbors);
    const int pitch16 = (k <= 16) ? 16 : 32;
    const int pitchQ = (k + 7) & ~7;
    const int nx = job.xe - job.xb;
    if (nx <= 0) {
        FillEmptyRange(reinterpret_cast<__gm__ int64_t *>(oo), offsetof(FBufs, plane0), t.m, k, job.q0, job.q1);
        return;
    }

    auto xf = MakeBuf<float, sizeof(FBufs)>(offsetof(FBufs, xf));
    auto plane0 = MakeBuf<float, sizeof(FBufs)>(offsetof(FBufs, plane0));
    auto plane1 = MakeBuf<float, sizeof(FBufs)>(offsetof(FBufs, plane1));
    auto plane2 = MakeBuf<float, sizeof(FBufs)>(offsetof(FBufs, plane2));
    auto plane3 = MakeBuf<float, sizeof(FBufs)>(offsetof(FBufs, plane3));
    auto yBrc = MakeBuf<float, sizeof(FBufs)>(offsetof(FBufs, yBrc));
    auto yf = MakeBuf<float, sizeof(FBufs)>(offsetof(FBufs, yf));
    auto xIdx16 = MakeBuf<int16_t, sizeof(FBufs)>(offsetof(FBufs, xIdx16));
    auto seqIdx16 = MakeBuf<int16_t, sizeof(FBufs)>(offsetof(FBufs, seqIdx16));
    auto seqIdx32 = MakeBuf<int32_t, sizeof(FBufs)>(offsetof(FBufs, seqIdx32));
    auto fullSure = MakeBuf<uint8_t, sizeof(FBufs)>(offsetof(FBufs, fullSure));
    auto maskTmp = MakeBuf<uint8_t, sizeof(FBufs)>(offsetof(FBufs, maskTmp));
    auto hits16 = MakeBuf<int16_t, sizeof(FBufs)>(offsetof(FBufs, hits16));
    auto rgb = MakeBuf<uint32_t, sizeof(FBufs)>(offsetof(FBufs, rgb));
    auto kMask16 = MakeBuf<uint32_t, sizeof(FBufs)>(offsetof(FBufs, kMask16));
    auto kMaskQ = MakeBuf<uint32_t, sizeof(FBufs)>(offsetof(FBufs, kMaskQ));

    LoadPad(plane0.template ReinterpretCast<T>(), xGM[job.xb * 3], static_cast<uint32_t>(nx * 3));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    {
        auto *rgbP = reinterpret_cast<__ubuf__ uint64_t *>(offsetof(FBufs, rgb));
        for (int i = 0; i < 12; i += 3) {
            rgbP[i] = 0x9249249249249249ULL;
            rgbP[i + 1] = 0x4924924924924924ULL;
            rgbP[i + 2] = 0x2492492492492492ULL;
        }
        auto *sp16 = reinterpret_cast<__ubuf__ uint64_t *>(offsetof(FBufs, seqIdx16));
        sp16[0] = 0x0003000200010000ULL;
        sp16[1] = 0x0007000600050004ULL;
        sp16[2] = 0x000B000A00090008ULL;
        sp16[3] = 0x000F000E000D000CULL;
        auto *sp32 = reinterpret_cast<__ubuf__ uint64_t *>(offsetof(FBufs, seqIdx32));
        sp32[0] = 0x0000000100000000ULL;
        sp32[1] = 0x0000000300000002ULL;
        sp32[2] = 0x0000000500000004ULL;
        sp32[3] = 0x0000000700000006ULL;
        Fence<HardEvent::S_V>();
        if (k != pitch16) BuildKMaskVec(kMask16, HITS_CAP / pitch16, k, pitch16);
        if (k != pitchQ) BuildKMaskVec(kMaskQ, 4096 / pitchQ, k, pitchQ);
        for (int s = 8; s < 64; s <<= 1) {
            Adds(seqIdx32[s], seqIdx32, s, s);
            PipeBarrier<PIPE_V>();
        }
        ExpandRgbPattern(rgb, MaxInt(3 * nx, 3 * Y_BATCH));
        for (int s = 16; s < Y_CHUNK; s <<= 1) {
            Adds(seqIdx16[s], seqIdx16, static_cast<int16_t>(s), MinInt(s, Y_CHUNK - s));
            PipeBarrier<PIPE_V>();
        }
        const int nxA16 = (nx + 15) & ~15;
        for (int off = 0; off < nxA16; off += Y_CHUNK) {
            Adds(xIdx16[off], seqIdx16, static_cast<int16_t>(job.xb + off), MinInt(Y_CHUNK, nxA16 - off));
        }
        PipeBarrier<PIPE_V>();
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if constexpr (IS_HALF) {
        auto xH = xf.template ReinterpretCast<half>();
        SetMaskCount();
        set_vector_mask(0, 3 * nx);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, xf)),
                  reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane0)),
                  reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, rgb)), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, xf)) + MAX_N,
                  reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane0)),
                  reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, rgb)) + 32, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, xf)) + 2 * MAX_N,
                  reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane0)),
                  reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, rgb)) + 16, 1, 1, 0, 8, 0);
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
        const int copyH = (nx + 15) & ~15;
        DataCopy(plane0.template ReinterpretCast<half>(), xH, copyH);
        Cast(xf[2 * MAX_N], xH[2 * MAX_N], RoundMode::CAST_NONE, copyH);
        PipeBarrier<PIPE_V>();
        Cast(xf[MAX_N], xH[MAX_N], RoundMode::CAST_NONE, copyH);
        PipeBarrier<PIPE_V>();
        Cast(xf, plane0.template ReinterpretCast<half>(), RoundMode::CAST_NONE, copyH);
        PipeBarrier<PIPE_V>();
    } else {
        SetMaskCount();
        set_vector_mask(0, 3 * nx);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, xf)),
                  reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, plane0)),
                  reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, rgb)), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, xf)) + MAX_N,
                  reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, plane0)),
                  reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, rgb)) + 16, 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, xf)) + 2 * MAX_N,
                  reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, plane0)),
                  reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, rgb)) + 8, 1, 1, 0, 8, 0);
        SetMaskNorm();
        PipeBarrier<PIPE_V>();
    }

    const int nxPad = (nx + 255) & ~255;
    if (nxPad > nx) {
        const float nanf = __builtin_nanf("");
        const int next8 = (nx + 7) & ~7;
        if (next8 > nx) {
            Fence<HardEvent::V_S>();
            auto *xfP = reinterpret_cast<__ubuf__ float *>(offsetof(FBufs, xf));
            for (int i = nx; i < MinInt(next8, nxPad); ++i) xfP[i] = nanf;
            Fence<HardEvent::S_V>();
        }
        if (nxPad > next8) {
            Duplicate(xf[next8], nanf, nxPad - next8);
            PipeBarrier<PIPE_V>();
        }
    }

    const int rowBytes = nxPad >> 3;
    const int rowU32 = rowBytes >> 2;
    const int rowU16 = rowBytes >> 1;
    const bool singleTile = (nxPad <= 512);
    const int qWave = (nxPad <= 256) ? 16 : 8;
    const int packStride16 = MaxInt(pitch16, (nx + 15) & ~15);
    const int batchCap = MinInt(qWave, (3 * PLANE_F * 2) / packStride16);

    int yOutCap = MinInt(Y_BATCH, HITS_CAP / pitch16);
    yOutCap = MinInt(yOutCap, 2048 / k);
    yOutCap = MinInt(yOutCap, 4096 / pitchQ);
    if (yOutCap >= 32) yOutCap &= ~31;
    else if (yOutCap >= 8) yOutCap &= ~7;

    for (int baseQ = job.q0; baseQ < job.q1; baseQ += yOutCap) {
        const int nOut = MinInt(yOutCap, job.q1 - baseQ);
        Fence<HardEvent::V_MTE2>();
        LoadPad(plane0.template ReinterpretCast<T>(), yGM[baseQ * 3], static_cast<uint32_t>(nOut * 3));
        Fence<HardEvent::MTE2_V>();
        if constexpr (IS_HALF) {
            auto yH = plane1.template ReinterpretCast<half>();
            SetMaskCount();
            set_vector_mask(0, 3 * nOut);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane1)),
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane0)),
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, rgb)), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane1)) + Y_BATCH,
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane0)),
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, rgb)) + 32, 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane1)) + 2 * Y_BATCH,
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane0)),
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, rgb)) + 16, 1, 1, 0, 8, 0);
            SetMaskNorm();
            PipeBarrier<PIPE_V>();
            const int nA16 = (nOut + 15) & ~15;
            for (int d = 0; d < 3; ++d) Cast(yf[d * Y_BATCH], yH[d * Y_BATCH], RoundMode::CAST_NONE, nA16);
            PipeBarrier<PIPE_V>();
        } else {
            SetMaskCount();
            set_vector_mask(0, 3 * nOut);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, yf)),
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, plane0)),
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, rgb)), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, yf)) + Y_BATCH,
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, plane0)),
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, rgb)) + 16, 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, yf)) + 2 * Y_BATCH,
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, plane0)),
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, rgb)) + 8, 1, 1, 0, 8, 0);
            SetMaskNorm();
            PipeBarrier<PIPE_V>();
        }

        for (int w0 = 0; w0 < nOut; w0 += qWave) {
            const int rows = MinInt(qWave, nOut - w0);
            for (int d = 0; d < 3; ++d) Brcb(yBrc[d * Q_MAX * 8], yf[d * Y_BATCH + w0], (rows + 7) / 8, {1, 8});
            PipeBarrier<PIPE_V>();

            for (int pos = 0; pos < nxPad; pos += 512) {
                const int W = MinInt(512, nxPad - pos);
                const uint8_t dstRep = static_cast<uint8_t>(W >> 3);
                const uint8_t reps = static_cast<uint8_t>((rows * W) >> 6);
                SetMaskNorm();
                SetVectorMask<float>(64);
                for (int col = 0; col < W; col += 64) {
                    Sub<float, false>(plane0[col], xf[pos + col], yBrc[0], 64, static_cast<uint8_t>(rows), {1, 1, 0, dstRep, 0, 1});
                    Sub<float, false>(plane1[col], xf[MAX_N + pos + col], yBrc[Q_MAX * 8], 64, static_cast<uint8_t>(rows), {1, 1, 0, dstRep, 0, 1});
                    Sub<float, false>(plane2[col], xf[2 * MAX_N + pos + col], yBrc[2 * Q_MAX * 8], 64, static_cast<uint8_t>(rows), {1, 1, 0, dstRep, 0, 1});
                }
                PipeBarrier<PIPE_V>();
                Mul<float, false>(plane3, plane0, plane0, 64, reps, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Mul<float, false>(plane0, plane1, plane1, 64, reps, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Add<float, false>(plane3, plane3, plane0, 64, reps, {1, 1, 1, 8, 8, 8});
                Mul<float, false>(plane1, plane2, plane2, 64, reps, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                Add<float, false>(plane3, plane3, plane1, 64, reps, {1, 1, 1, 8, 8, 8});
                PipeBarrier<PIPE_V>();
                auto dstSure = singleTile ? fullSure : maskTmp;
                CompareScalar<float, uint8_t, false>(dstSure, plane3, t.r2, CMPMODE::LE, 64, reps, {});
                PipeBarrier<PIPE_V>();
                if (!singleTile) {
                    DataCopy(fullSure[pos >> 3], maskTmp, {static_cast<uint16_t>(rows), static_cast<uint16_t>(W >> 8), 0, static_cast<uint16_t>((rowBytes - (W >> 3)) >> 5)});
                    PipeBarrier<PIPE_V>();
                }
            }

            if (t.ignore_same_index && (baseQ + w0) < job.xe && (baseQ + w0 + rows) > job.xb) {
                Fence<HardEvent::V_S>();
                auto *fsU32 = reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, fullSure));
                const int s = (baseQ + w0) > job.xb ? (baseQ + w0) : job.xb;
                const int e = (baseQ + w0 + rows) < job.xe ? (baseQ + w0 + rows) : job.xe;
                for (int gq = s; gq < e; ++gq) {
                    const int qi = gq - (baseQ + w0);
                    const int j = gq - job.xb;
                    const int wIdx = qi * rowU32 + (j >> 5);
                    fsU32[wIdx] &= ~(1u << (j & 31));
                }
                Fence<HardEvent::S_V>();
            }

            auto pack16 = plane0.template ReinterpretCast<int16_t>();
            auto *pack16Addr = reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, plane0));
            auto *xIdx16Addr = reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, xIdx16));
            auto *sure16Addr = reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, fullSure));
            for (int r0 = 0; r0 < rows; r0 += batchCap) {
                const int bRows = MinInt(batchCap, rows - r0);
                if (packStride16 <= 4080) {
                    Duplicate<int16_t, true>(pack16, int16_t(-1), static_cast<uint64_t>(pitch16), static_cast<uint8_t>(bRows), 1, static_cast<uint8_t>(packStride16 >> 4));
                } else {
                    for (int j = 0; j < bRows; ++j) Duplicate(pack16[j * packStride16], int16_t(-1), pitch16);
                }
                PipeBarrier<PIPE_V>();
                SetMaskCount();
                set_vector_mask(0, nx);
                for (int j = 0; j < bRows; ++j) {
                    vreducev2(pack16Addr + j * packStride16, xIdx16Addr, sure16Addr + (r0 + j) * rowU16, 1, 1, 0, 8, 0);
                }
                SetMaskNorm();
                PipeBarrier<PIPE_V>();
                DataCopy(hits16[(w0 + r0) * pitch16], pack16, {static_cast<uint16_t>(bRows), static_cast<uint16_t>(pitch16 >> 4), static_cast<uint16_t>((packStride16 - pitch16) >> 4), 0});
                PipeBarrier<PIPE_V>();
            }
        }

        auto qPad = plane0.template ReinterpretCast<int32_t>();
        auto jComp = plane3.template ReinterpretCast<int32_t>();
        auto qComp = plane3.template ReinterpretCast<int32_t>()[2048];
        auto qIdxBuf = plane2.template ReinterpretCast<int32_t>();
        auto tmpF = plane1;
        auto sign = plane0.template ReinterpretCast<int32_t>();

        const int totalSlots = nOut * k;
        const int slotAlign = (totalSlots + 7) & ~7;
        const int nOutA8 = (nOut + 7) & ~7;

        auto j16Src = hits16;
        if (k != pitch16) {
            auto j16Comp = plane2.template ReinterpretCast<int16_t>()[1024];
            SetMaskCount();
            set_vector_mask(0, nOut * pitch16);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(j16Comp.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, hits16)),
                      reinterpret_cast<__ubuf__ uint16_t *>(offsetof(FBufs, kMask16)), 1, 1, 0, 8, 0);
            SetMaskNorm();
            j16Src = j16Comp;
        }
        Adds(qIdxBuf, seqIdx32, baseQ, MinInt(64, nOutA8));
        PipeBarrier<PIPE_V>();
        for (int s = 64; s < nOutA8; s <<= 1) {
            Adds(qIdxBuf[s], qIdxBuf, s, MinInt(s, nOutA8 - s));
            PipeBarrier<PIPE_V>();
        }
        Cast(tmpF, j16Src, RoundMode::CAST_NONE, slotAlign);
        const int qBlocks = pitchQ >> 3;
        for (int b = 0; b < qBlocks; ++b) {
            Brcb(qPad[b * 8], qIdxBuf, nOutA8 >> 3, {static_cast<uint16_t>(qBlocks), static_cast<uint16_t>(qBlocks * 8)});
        }
        PipeBarrier<PIPE_V>();
        Cast(jComp, tmpF, RoundMode::CAST_RINT, slotAlign);
        if (k != pitchQ) {
            SetMaskCount();
            set_vector_mask(0, nOut * pitchQ);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qComp.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, plane0)),
                      reinterpret_cast<__ubuf__ uint32_t *>(offsetof(FBufs, kMaskQ)), 1, 1, 0, 8, 0);
            SetMaskNorm();
        } else {
            DataCopy(qComp, qPad, slotAlign);
        }
        PipeBarrier<PIPE_V>();
        auto outQ64 = plane1.template ReinterpretCast<int64_t>();
        auto outJ64 = plane2.template ReinterpretCast<int64_t>();
        Cast(outJ64, jComp, RoundMode::CAST_NONE, slotAlign);
        Mins(sign, jComp, int32_t(0), slotAlign);
        PipeBarrier<PIPE_V>();
        Or(qComp.template ReinterpretCast<uint16_t>(), qComp.template ReinterpretCast<uint16_t>(),
           sign.template ReinterpretCast<uint16_t>(), 2 * slotAlign);
        PipeBarrier<PIPE_V>();
        Cast(outQ64, qComp, RoundMode::CAST_NONE, slotAlign);
        Fence<HardEvent::V_MTE3>();
        const DataCopyExtParams cp{1, static_cast<uint32_t>(totalSlots * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(outGM[static_cast<int64_t>(baseQ) * k], outQ64, cp);
        DataCopyPad(outGM[(t.m + baseQ) * k], outJ64, cp);
        Fence<HardEvent::MTE3_V>();
    }
}

// Hot FP16 single-shot resident multi-batch 3D kernel:
// - Single 16 KiB I-Cache page for Run + ProcessBatch (cold helpers out-of-line).
// - 3-plane PLANE_H=12288 zero-conflict scoring (qWave=32 for nxPad=384, qWave=64 for nxPad=128).
// - Host-supplied static rgb + seq16 lane tables (1 MTE2 DMA overlapped with ptr load).
// - Post-extract vectorized ignore_same (zero xIdx32 build, zero per-query vcmpvs_eq!).
// - 4x-unrolled 2D copy_ubuf_to_gm writes both out rows in 1 MTE3 command per query.
class HalfSingleShot3D {
    static constexpr int PLANE_H = 12288;  // 24 KiB in half (exact multiple of 512 B)
    static constexpr int Q_MAX = 64;
    static constexpr int Y_CHUNK = 1664;   // multiple of 128
    static constexpr int Y_BATCH = 288;    // multiple of 32
    static constexpr int MASK_CAP = 12288; // 12 KiB = 3072 uint32s

    struct HBufs {
        // 512 B bank-group quadrants (ZERO conflicts on every vsub, vmul, vadd!):
        // xh: 0 | plane0: 128 | plane1: 256 | plane2: 384
        // yhBrc0: 256 | yhBrc1: 384 | yhBrc2: 128
        half xh[3 * MAX_N];               // 24,576 B (0 mod 512)
        half pad0[64];                    //    128 B
        half plane0[PLANE_H];             // 24,576 B (128 mod 512)
        half pad1[64];                    //    128 B
        half plane1[PLANE_H];             // 24,576 B (256 mod 512)
        half pad2[64];                    //    128 B
        half plane2[PLANE_H];             // 24,576 B (384 mod 512)
        half padB0[192];                  //    384 B -> 256 mod 512
        half yhBrc0[Q_MAX * 16];          //  2,048 B (256 mod 512)
        half padB1[64];                   //    128 B -> 384 mod 512
        half yhBrc1[Q_MAX * 16];          //  2,048 B (384 mod 512)
        half padB2[128];                  //    256 B -> 128 mod 512
        half yhBrc2[Q_MAX * 16];          //  2,048 B (128 mod 512)
        half yhBatch[3 * Y_BATCH];        //  1,728 B
        half yhFilt[3 * Y_CHUNK];         //  9,984 B
        int32_t yIdx32[Y_CHUNK];          //  6,656 B
        int16_t xIdx16[MAX_N];            //  8,192 B
        uint32_t rgb[RADIUS_MB3D_RGB_WORDS]; // 1,600 B (contiguous with seqIdx16!)
        int16_t seqIdx16[3072];           //  6,144 B
        uint8_t allSure[MASK_CAP + 512];  // 12,800 B (+512 B pad for full-repeat vgather)
        uint8_t allBand[MASK_CAP + 256];  // 12,544 B (+256 B pad for tail mReps)
        uint8_t maskMaybe[1536];          //  1,536 B (32*384/8)
        uint8_t maskSure[1024];           //  1,024 B (16*512/8)
        uint8_t maskBand[1024];           //  1,024 B (16*512/8)
        int16_t hits16[HITS_CAP];         //  9,216 B
        uint32_t gatherOff[512];          //  2,048 B
        uint32_t kMask8[160];             //    640 B (0x00FF00FF for 16->8 compact)
        uint32_t kMaskQ[160];             //    640 B (first-k out of extPitch)
        int64_t ptrs[40];                 //    320 B
    };
    static_assert(sizeof(HBufs) <= 186 * 1024);
    static_assert(offsetof(HBufs, xh) % 512 == 0);
    static_assert(offsetof(HBufs, plane0) % 512 == 128);
    static_assert(offsetof(HBufs, plane1) % 512 == 256);
    static_assert(offsetof(HBufs, plane2) % 512 == 384);
    static_assert(offsetof(HBufs, yhBrc0) % 512 == 256);
    static_assert(offsetof(HBufs, yhBrc1) % 512 == 384);
    static_assert(offsetof(HBufs, yhBrc2) % 512 == 128);
    static_assert(offsetof(HBufs, seqIdx16) == offsetof(HBufs, rgb) + RADIUS_MB3D_RGB_WORDS * sizeof(uint32_t));
    static constexpr uint32_t PLANE12_GAP_BLKS = (offsetof(HBufs, plane2) - offsetof(HBufs, plane1)) >> 5;

    template <typename U>
    static __aicore__ inline __ubuf__ U *UbPtr(uint32_t off) {
        return reinterpret_cast<__ubuf__ U *>(static_cast<uintptr_t>(off));
    }

    // Cold fallback: pre-extract ignore_same ONLY when k == 16 or k == 32 (k == pitch16).
    __attribute__((noinline, section(".radius_mb3d_cold"))) static __aicore__ void PreIgnoreSlow(
        bool needRowAlign, int c0, int cRows, bool useBrick, int baseQ, int yIdxOff,
        int nxCur, int nxPad, int rawRowBytes, int alignedRowBytes, int xbBatch, int xeBatch) {
        if (!useBrick) {
            const int s = MaxInt(baseQ + c0, xbBatch);
            const int e = MinInt(baseQ + c0 + cRows, xeBatch);
            if (s >= e) return;
            Fence<HardEvent::V_S>();
            auto *suAll = UbPtr<uint32_t>(offsetof(HBufs, allSure) + c0 * rawRowBytes);
            auto *suOdd = UbPtr<uint32_t>(offsetof(HBufs, plane2));
            const int rU32 = rawRowBytes >> 2;
            const int aU32 = alignedRowBytes >> 2;
            for (int gq = s; gq < e; ++gq) {
                const int qi = gq - (baseQ + c0);
                const int j = gq - xbBatch;
                if (needRowAlign && (qi & 1)) {
                    suOdd[(qi >> 1) * aU32 + (j >> 5)] &= ~(1u << (j & 31));
                } else {
                    suAll[qi * rU32 + (j >> 5)] &= ~(1u << (j & 31));
                }
            }
            Fence<HardEvent::S_V>();
            return;
        }
        const __ubuf__ int32_t *yIdxPtr = UbPtr<int32_t>(offsetof(HBufs, yIdx32)) + yIdxOff + c0;
        if (yIdxPtr[0] >= xeBatch || yIdxPtr[cRows - 1] < xbBatch) return;
        auto *tmpF = UbPtr<float>(offsetof(HBufs, plane0));
        auto *x32 = UbPtr<int32_t>(offsetof(HBufs, plane0) + 8192);
        auto *sameP = UbPtr<uint8_t>(offsetof(HBufs, plane1));
        auto *x16 = UbPtr<int16_t>(offsetof(HBufs, xIdx16));
        for (int ch = 0; ch < nxPad; ch += 2048) {
            const int take = MinInt(2048, nxPad - ch);
            const int valid = MaxInt(0, MinInt(2048, nxCur - ch));
            set_mask_norm();
            set_vector_mask(0, ~0ull);
            vector_dup(x32, int32_t(-1), static_cast<uint8_t>(take >> 6), 1, 1, 8, 0);
            if (valid > 0) {
                const uint8_t rV = static_cast<uint8_t>((valid + 63) >> 6);
                vconv_s162f32(tmpF, x16 + ch, rV, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vconv_f322s32a(x32, tmpF, rV, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (valid & 63) {
                    const uint64_t tailM = ~((1ull << (valid & 63)) - 1ull);
                    set_vector_mask(0, tailM);
                    vector_dup(x32 + (valid & ~63), int32_t(-1), 1, 1, 1, 8, 0);
                    set_vector_mask(0, ~0ull);
                    pipe_barrier(PIPE_V);
                }
            }
            const uint8_t cReps = static_cast<uint8_t>(take >> 6);
            for (int i = 0; i < cRows; ++i) {
                vcmpvs_eq(sameP + i * alignedRowBytes + (ch >> 3), x32, yIdxPtr[i], cReps, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }
        const uint8_t mReps = static_cast<uint8_t>((((cRows * alignedRowBytes) >> 1) + 127) >> 7);
        set_vector_mask(~0ull, ~0ull);
        auto *sm16 = reinterpret_cast<__ubuf__ uint16_t *>(sameP);
        vnot(sm16, sm16, mReps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (!needRowAlign) {
            auto *fs16 = UbPtr<uint16_t>(offsetof(HBufs, allSure) + c0 * rawRowBytes);
            vand(fs16, fs16, sm16, mReps, 1, 1, 1, 8, 8, 8);
        } else {
            auto *all16 = UbPtr<uint16_t>(offsetof(HBufs, allSure) + c0 * rawRowBytes);
            auto *odd16 = UbPtr<uint16_t>(offsetof(HBufs, plane2));
            const int rU16 = rawRowBytes >> 1;
            const int aU16 = alignedRowBytes >> 1;
            const uint64_t rowMask = (1ull << rU16) - 1ull;
            set_vector_mask(0, rowMask);
            for (int i = 0; i < cRows; ++i) {
                auto *dst = (i & 1) ? (odd16 + (i >> 1) * aU16) : (all16 + i * rU16);
                vand(dst, dst, sm16 + i * aU16, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);
    }

    // Cold fallback: unaligned or wide-stride output write + empty brick rows.
    __attribute__((noinline, section(".radius_mb3d_cold"))) static __aicore__ void StoreFallback(
        __gm__ int64_t *outRawPtr, int64_t totalM, int k, bool useBrick, int baseQ,
        int yIdxOff, int nOut, int outRowStride) {
        GlobalTensor<int64_t> outGM;
        outGM.SetGlobalBuffer(outRawPtr);
        LocalTensor<int64_t> outQ64(TPosition::VECCALC, offsetof(HBufs, plane1), 2048);
        LocalTensor<int64_t> outJ64(TPosition::VECCALC, offsetof(HBufs, plane2), 2048);
        if (!useBrick) {
            const DataCopyExtParams cp{1, static_cast<uint32_t>(nOut * k * sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(outGM[static_cast<int64_t>(baseQ) * k], outQ64, cp);
            DataCopyPad(outGM[(totalM + baseQ) * k], outJ64, cp);
        } else if ((k & 3) == 0) {
            const uint16_t blks = static_cast<uint16_t>(k >> 2);
            const __ubuf__ int32_t *yP = UbPtr<int32_t>(offsetof(HBufs, yIdx32)) + yIdxOff;
            auto *ubQ = UbPtr<int64_t>(offsetof(HBufs, plane1));
            auto *ubJ = UbPtr<int64_t>(offsetof(HBufs, plane2));
            for (int i = 0; i < nOut; ++i) {
                const int64_t off = static_cast<int64_t>(yP[i]) * k;
                copy_ubuf_to_gm(outRawPtr + off, ubQ + i * outRowStride, 0, 1, blks, 0, 0);
                copy_ubuf_to_gm(outRawPtr + totalM * k + off, ubJ + i * outRowStride, 0, 1, blks, 0, 0);
            }
        } else {
            const DataCopyExtParams cp{1, static_cast<uint32_t>(k * sizeof(int64_t)), 0, 0, 0};
            const __ubuf__ int32_t *yP = UbPtr<int32_t>(offsetof(HBufs, yIdx32)) + yIdxOff;
            for (int i = 0; i < nOut; ++i) {
                const int64_t gq = yP[i];
                DataCopyPad(outGM[gq * k], outQ64[i * outRowStride], cp);
                DataCopyPad(outGM[(totalM + gq) * k], outJ64[i * outRowStride], cp);
            }
        }
    }

    __attribute__((noinline, section(".radius_mb3d_cold"))) static __aicore__ void VerifyBandSlow(
        float r2, uint32_t ySrcOff, int yStride, int nxCur, int rawRowU32, uint64_t nNz) {
        const __ubuf__ uint16_t *nzIdx = UbPtr<uint16_t>(offsetof(HBufs, plane0));
        const __ubuf__ uint32_t *allBandU32 = UbPtr<uint32_t>(offsetof(HBufs, allBand));
        auto *allSureU32 = UbPtr<uint32_t>(offsetof(HBufs, allSure));
        const __ubuf__ uint16_t *xhBits = UbPtr<uint16_t>(offsetof(HBufs, xh));
        const __ubuf__ uint16_t *yhBits = UbPtr<uint16_t>(ySrcOff);
        for (uint64_t wi = 0; wi < nNz; ++wi) {
            const int wIdx = static_cast<int>(nzIdx[wi]);
            const int qi = wIdx / rawRowU32;
            const int colW = wIdx - qi * rawRowU32;
            uint32_t bits = allBandU32[wIdx];
            uint32_t addMask = 0;
            const float y0 = HalfBitsToFloat(yhBits[qi]);
            const float y1 = HalfBitsToFloat(yhBits[yStride + qi]);
            const float y2 = HalfBitsToFloat(yhBits[2 * yStride + qi]);
            while (bits) {
                const int bit = __builtin_ctz(bits);
                bits &= bits - 1;
                const int j = (colW << 5) + bit;
                if (j < nxCur) {
                    const float dx = HalfBitsToFloat(xhBits[j]) - y0;
                    const float dy = HalfBitsToFloat(xhBits[MAX_N + j]) - y1;
                    const float dz = HalfBitsToFloat(xhBits[2 * MAX_N + j]) - y2;
                    if (dx * dx + dy * dy + dz * dz <= r2) {
                        addMask |= (1u << bit);
                    }
                }
            }
            if (addMask) allSureU32[wIdx] |= addMask;
        }
    }

    __attribute__((noinline, section(".radius_mb3d_cold"))) static __aicore__ void PadInfTail(int nxCur, int nxPad) {
        const int next16 = (nxCur + 15) & ~15;
        if (next16 > nxCur) {
            Fence<HardEvent::V_S>();
            auto *xhU = UbPtr<uint16_t>(offsetof(HBufs, xh));
            for (int i = nxCur; i < MinInt(next16, nxPad); ++i) xhU[i] = 0x7c00u;
            Fence<HardEvent::S_V>();
        }
        if (nxPad > next16) {
            set_mask_norm();
            set_vector_mask(~0ull, ~0ull);
            vector_dup(UbPtr<uint16_t>(offsetof(HBufs, xh)) + next16, uint16_t(0x7c00u),
                       static_cast<uint8_t>((nxPad - next16 + 127) >> 7), 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }
    }

    __attribute__((noinline, section(".radius_mb3d_cold"))) static __aicore__ void CopyXFallback(
        uint32_t xSoaOff, int xb, int nx) {
        auto *seq16P = UbPtr<int16_t>(offsetof(HBufs, seqIdx16));
        auto *xIdxP = UbPtr<int16_t>(offsetof(HBufs, xIdx16));
        set_mask_norm();
        set_vector_mask(~0ull, ~0ull);
        const int take0 = MinInt(nx, 3072);
        vadds(xIdxP, seq16P, static_cast<int16_t>(xb), static_cast<uint8_t>((take0 + 127) >> 7), 1, 1, 8, 8);
        if (nx > 3072) {
            vadds(xIdxP + 3072, seq16P, static_cast<int16_t>(xb + 3072),
                  static_cast<uint8_t>((nx - 3072 + 127) >> 7), 1, 1, 8, 8);
        }
        const uint16_t cBlks = static_cast<uint16_t>((nx + 15) >> 4);
        auto *xSoaP = UbPtr<half>(xSoaOff);
        for (int d = 0; d < 3; ++d)
            copy_ubuf_to_ubuf(UbPtr<half>(offsetof(HBufs, xh)) + d * MAX_N, xSoaP + d * MAX_N, 0, 1, cBlks, 0, 0);
        pipe_barrier(PIPE_V);
    }

    __attribute__((noinline, section(".radius_mb3d_cold"))) static __aicore__ int FilterXLarge(
        uint32_t xSoaOff, int xb, int nx) {
        auto *seq16P = UbPtr<int16_t>(offsetof(HBufs, seqIdx16));
        auto *idDst = UbPtr<int16_t>(offsetof(HBufs, plane1));
        set_mask_norm();
        set_vector_mask(~0ull, ~0ull);
        vadds(idDst, seq16P, static_cast<int16_t>(xb), 24, 1, 1, 8, 8);
        vadds(idDst + 3072, seq16P, static_cast<int16_t>(xb + 3072),
              static_cast<uint8_t>((nx - 3072 + 127) >> 7), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        auto *acc16 = UbPtr<uint16_t>(offsetof(HBufs, allSure));
        set_mask_count();
        set_vector_mask(0, nx);
        vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xh)), UbPtr<uint16_t>(xSoaOff), acc16, 1, 1, 0, 8, 0);
        vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xh)) + MAX_N, UbPtr<uint16_t>(xSoaOff) + MAX_N, acc16, 1, 1, 0, 8, 0);
        vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xh)) + 2 * MAX_N, UbPtr<uint16_t>(xSoaOff) + 2 * MAX_N, acc16, 1, 1, 0, 8, 0);
        vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xIdx16)), UbPtr<uint16_t>(offsetof(HBufs, plane1)), acc16, 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        return static_cast<int>(get_rsvd_cnt());
    }

    __attribute__((noinline, section(".radius_mb3d_cold"))) static __aicore__ void FillEmptyBrick(
        __gm__ int64_t *outRawPtr, int64_t totalM, int k, int myBrick) {
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vector_dup(UbPtr<int32_t>(offsetof(HBufs, plane0)), int32_t(-1), 1, 1, 1, 8, 0);
        Fence<HardEvent::V_MTE3>();
        Fence<HardEvent::V_S>();
        GlobalTensor<int64_t> outGM;
        outGM.SetGlobalBuffer(outRawPtr);
        LocalTensor<int64_t> empty64(TPosition::VECCALC, offsetof(HBufs, plane0), 32);
        const DataCopyExtParams cp{1, static_cast<uint32_t>(k * sizeof(int64_t)), 0, 0, 0};
        const __ubuf__ int32_t *yP = UbPtr<int32_t>(offsetof(HBufs, yIdx32));
        for (int i = 0; i < myBrick; ++i) {
            const int64_t gq = yP[i];
            DataCopyPad(outGM[gq * k], empty64, cp);
            DataCopyPad(outGM[(totalM + gq) * k], empty64, cp);
        }
        Fence<HardEvent::MTE3_V>();
    }

    // Compact bare-CCE ODD-ROWS-ONLY gather table builder for nxPad == 128 or 384!
    // Even rows are already 32B-aligned in allSure; gatherOff packs ONLY odd rows (2x fewer gathers!).
    __attribute__((always_inline)) static __aicore__ inline void BuildRowAlignGather(int nxPad) {
        auto *gI32 = UbPtr<int32_t>(offsetof(HBufs, gatherOff));
        auto *pat = UbPtr<int32_t>(offsetof(HBufs, maskSure));
        auto *seq32 = UbPtr<int32_t>(offsetof(HBufs, plane1));
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vconv_s162f32(UbPtr<float>(offsetof(HBufs, plane0)), UbPtr<int16_t>(offsetof(HBufs, seqIdx16)), 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vconv_f322s32a(seq32, UbPtr<float>(offsetof(HBufs, plane0)), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        auto *p64 = UbPtr<uint64_t>(offsetof(HBufs, maskSure));
        if (nxPad == 128) {
            p64[0] = (20ULL << 32) | 16ULL;
            p64[1] = (28ULL << 32) | 24ULL;
            p64[2] = (20ULL << 32) | 16ULL;
            p64[3] = (28ULL << 32) | 24ULL;
            Fence<HardEvent::S_V>();
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(gI32), reinterpret_cast<__ubuf__ uint32_t *>(seq32), 1, 8, 8);
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            vmuls(gI32, gI32, int32_t(32), 8, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(gI32, gI32, pat, 8, 1, 1, 0, 8, 8, 0);
        } else {
            p64[0] = (52ULL << 32) | 48ULL;
            p64[1] = (60ULL << 32) | 56ULL;
            p64[2] = (68ULL << 32) | 64ULL;
            p64[3] = (76ULL << 32) | 72ULL;
            p64[4] = (84ULL << 32) | 80ULL;
            p64[5] = (92ULL << 32) | 88ULL;
            p64[6] = (48ULL << 32) | 48ULL;
            p64[7] = (48ULL << 32) | 48ULL;
            Fence<HardEvent::S_V>();
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(gI32), reinterpret_cast<__ubuf__ uint32_t *>(seq32), 2, 16, 4);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(gI32 + 8), reinterpret_cast<__ubuf__ uint32_t *>(seq32), 2, 16, 4);
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            vmuls(gI32, gI32, int32_t(96), 8, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(gI32, gI32, pat, 4, 2, 2, 0, 16, 16, 0);
            vadd(gI32 + 8, gI32 + 8, pat + 8, 4, 2, 2, 0, 16, 16, 0);
        }
        pipe_barrier(PIPE_V);
    }

    static __aicore__ inline void FetchHalf(uint32_t dstOff, __gm__ half *baseGm,
                                            int elemOff, int count, int totalElems) {
        const uint32_t offBytes = static_cast<uint32_t>(elemOff * 6);
        const uint32_t bytes = static_cast<uint32_t>(count * 6);
        const uint32_t alignBytes = (bytes + 31u) & ~31u;
        if ((offBytes & 31u) == 0u && offBytes + alignBytes <= static_cast<uint32_t>(totalElems * 6)) {
            copy_gm_to_ubuf(UbPtr<void>(dstOff), baseGm + elemOff * 3, 0, 1,
                            static_cast<uint16_t>(alignBytes >> 5), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(UbPtr<void>(dstOff), baseGm + elemOff * 3, 0, 1, bytes, 0, 0, 0, 0);
        }
    }

    // Ultra-compact bare-CCE hot batch processor: exactly 8 register args (zero GM stack spill!).
    __attribute__((noinline, section(".text.radius_mb3d"))) static __aicore__ void ProcessBatch(
        const RadiusTilingData &t, __gm__ int64_t *outRawPtr, uint32_t r2BitsPack,
        uint32_t ySrcOff, int nOut, int nxCur, int baseOrYOff, uint32_t batchPack) {
        const int64_t totalM = t.m;
        const float r2 = t.r2;
        const uint32_t ignoreSame = t.ignore_same_index;
        const int k = static_cast<int>(t.max_num_neighbors);
        const uint16_t loB = static_cast<uint16_t>(r2BitsPack & 0xFFFFu);
        const uint16_t hiB = static_cast<uint16_t>(r2BitsPack >> 16);
        half r2LoH = *reinterpret_cast<const half *>(&loB);
        half r2HiH = *reinterpret_cast<const half *>(&hiB);

        const int xbBatch = static_cast<int>(batchPack & 0x3FFFu);
        const int xeBatch = static_cast<int>((batchPack >> 14) & 0x3FFFu);
        const bool useBrick = ((batchPack >> 28) & 1u) != 0u;
        const int baseQ = useBrick ? 0 : baseOrYOff;
        const int yIdxOff = useBrick ? baseOrYOff : 0;
        const int yStride = useBrick ? Y_CHUNK : Y_BATCH;

        const int pitch16 = (k <= 16) ? 16 : 32;
        const bool useKStride = (!useBrick || ((k & 3) == 0));
        const int outRowStride = useKStride ? k : pitch16;
        const int extPitch = useKStride ? ((k < 8) ? 8 : ((k < 16) ? 16 : 32)) : pitch16;

        const int nxPad = (nxCur <= 512) ? ((nxCur + 127) & ~127) : ((nxCur + 255) & ~255);
        const bool singleTile = (nxPad <= 512);
        const bool needRowAlign = (nxPad == 128 || nxPad == 384);
        const int rawRowBytes = nxPad >> 3;
        const int rawRowU32 = rawRowBytes >> 2;
        const int rawRowU16 = rawRowBytes >> 1;
        const int alignedRowBytes = (rawRowBytes + 31) & ~31;
        const int alignedRowU32 = alignedRowBytes >> 2;
        const int alignedRowU16 = alignedRowBytes >> 1;
        const int qWave = (nxPad == 128) ? 64 : ((nxPad <= 384) ? 32 : 16);
        const int gChunk = needRowAlign ? ((512 / alignedRowU32) << 1) : 32;
        const int packStride16 = MaxInt(pitch16, (nxCur + 15) & ~15);
        const int packCap16 = needRowAlign ? PLANE_H : (2 * PLANE_H);
        int batchCap = MinInt(gChunk, packCap16 / packStride16);
        if (batchCap >= 2) batchCap &= ~1;

        auto *xhP = UbPtr<half>(offsetof(HBufs, xh));
        auto *p0 = UbPtr<half>(offsetof(HBufs, plane0));
        auto *p1 = UbPtr<half>(offsetof(HBufs, plane1));
        auto *p2 = UbPtr<half>(offsetof(HBufs, plane2));
        auto *yb0 = UbPtr<half>(offsetof(HBufs, yhBrc0));
        auto *yb1 = UbPtr<half>(offsetof(HBufs, yhBrc1));
        auto *yb2 = UbPtr<half>(offsetof(HBufs, yhBrc2));
        auto *ySrcP = UbPtr<half>(ySrcOff);
        auto *allSureP = UbPtr<uint8_t>(offsetof(HBufs, allSure));
        auto *allBandP = UbPtr<uint8_t>(offsetof(HBufs, allBand));
        auto *maskMaybeP = UbPtr<uint8_t>(offsetof(HBufs, maskMaybe));
        auto *maskSureP = UbPtr<uint8_t>(offsetof(HBufs, maskSure));
        auto *maskBandP = UbPtr<uint8_t>(offsetof(HBufs, maskBand));

        // 1. Score ALL waves back-to-back on PIPE_V using 3-plane 0-conflict bare CCE (ZERO V<->S fences!).
        set_mask_norm();
        set_vector_mask(~0ull, ~0ull);
        for (int w0 = 0; w0 < nOut; w0 += qWave) {
            const int rows = MinInt(qWave, nOut - w0);
            const uint8_t brcRep = static_cast<uint8_t>((rows + 7) >> 3);
            auto *ys16 = reinterpret_cast<__ubuf__ uint16_t *>(ySrcP + w0);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb0), ys16, 1, 8, brcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb1), ys16 + yStride, 1, 8, brcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb2), ys16 + 2 * yStride, 1, 8, brcRep);
            pipe_barrier(PIPE_V);

            const int waveByteOff = w0 * rawRowBytes;
            for (int pos = 0; pos < nxPad; pos += 512) {
                const int W = MinInt(512, nxPad - pos);
                const uint8_t dstRep = static_cast<uint8_t>(W >> 4);
                const uint8_t reps = static_cast<uint8_t>((rows * W) >> 7);

                for (int col = 0; col < W; col += 128) {
                    vsub(p0 + col, xhP + pos + col, yb0, rows, 1, 1, 0, dstRep, 0, 1);
                    vsub(p1 + col, xhP + MAX_N + pos + col, yb1, rows, 1, 1, 0, dstRep, 0, 1);
                    vsub(p2 + col, xhP + 2 * MAX_N + pos + col, yb2, rows, 1, 1, 0, dstRep, 0, 1);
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

                auto *dstSureP = singleTile ? (allSureP + waveByteOff) : maskSureP;
                auto *dstBandP = singleTile ? (allBandP + waveByteOff) : maskBandP;
                vcmpvs_le(dstSureP, p0, r2LoH, reps, 1, 1, 8, 8);
                vcmpvs_le(maskMaybeP, p0, r2HiH, reps, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);

                // Since r2LoH <= r2HiH, dstSure is a bit-subset of maskMaybe -> int16 vsub == m & (~s) in 1 op!
                const uint8_t mReps = static_cast<uint8_t>((((rows * W) >> 4) + 127) >> 7);
                vsub(reinterpret_cast<__ubuf__ int16_t *>(dstBandP),
                     reinterpret_cast<__ubuf__ int16_t *>(maskMaybeP),
                     reinterpret_cast<__ubuf__ int16_t *>(dstSureP), mReps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                if (!singleTile) {
                    const uint16_t blkLen = static_cast<uint16_t>(W >> 8);
                    const uint16_t dstStr = static_cast<uint16_t>((rawRowBytes - (W >> 3)) >> 5);
                    copy_ubuf_to_ubuf(allSureP + waveByteOff + (pos >> 3), maskSureP, 0, rows, blkLen, 0, dstStr);
                    copy_ubuf_to_ubuf(allBandP + waveByteOff + (pos >> 3), maskBandP, 0, rows, blkLen, 0, dstStr);
                    pipe_barrier(PIPE_V);
                }
            }
        }

        // 2. ONE SINGLE uint32_t-collapsed band check + bare-CCE fastCast FP32 verification.
        const int totalU32 = nOut * rawRowU32;
        const int totalU32Align = (totalU32 + 63) & ~63;
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vcmpvs_eq(maskMaybeP, reinterpret_cast<__ubuf__ int32_t *>(allBandP), int32_t(0),
                  static_cast<uint8_t>(totalU32Align >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        vnot(reinterpret_cast<__ubuf__ uint16_t *>(maskMaybeP),
             reinterpret_cast<__ubuf__ uint16_t *>(maskMaybeP),
             static_cast<uint8_t>(((totalU32Align >> 4) + 127) >> 7), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0, totalU32);
        vreducev2(UbPtr<uint16_t>(offsetof(HBufs, plane0)),
                  UbPtr<uint16_t>(offsetof(HBufs, seqIdx16)),
                  UbPtr<uint16_t>(offsetof(HBufs, maskMaybe)), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        const uint64_t nNz = get_rsvd_cnt();

        if (nNz > 0) {
            if (nxCur <= 512) {
                auto *xfP = UbPtr<float>(offsetof(HBufs, plane1));
                auto *yfP = UbPtr<float>(offsetof(HBufs, plane2));
                const uint8_t nxRepF = static_cast<uint8_t>((nxCur + 63) >> 6);
                const uint8_t nyRepF = static_cast<uint8_t>((nOut + 63) >> 6);
                set_vector_mask(0, ~0ull);
                for (int d = 0; d < 3; ++d) {
                    vconv_f162f32(xfP + d * 512, xhP + d * MAX_N, nxRepF, 1, 1, 8, 4);
                    vconv_f162f32(yfP + d * Y_BATCH, ySrcP + d * yStride, nyRepF, 1, 1, 8, 4);
                }
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const __ubuf__ uint16_t *nzIdx = UbPtr<uint16_t>(offsetof(HBufs, plane0));
                const __ubuf__ uint32_t *allBandU32 = UbPtr<uint32_t>(offsetof(HBufs, allBand));
                auto *allSureU32 = UbPtr<uint32_t>(offsetof(HBufs, allSure));
                for (uint64_t wi = 0; wi < nNz; ++wi) {
                    const int wIdx = static_cast<int>(nzIdx[wi]);
                    int qi, colW;
                    if (rawRowU32 == 4) {
                        qi = wIdx >> 2;
                        colW = wIdx & 3;
                    } else if (rawRowU32 == 8) {
                        qi = wIdx >> 3;
                        colW = wIdx & 7;
                    } else if (rawRowU32 == 12) {
                        qi = (wIdx * 21846) >> 18;
                        colW = wIdx - qi * 12;
                    } else {
                        qi = wIdx >> 4;
                        colW = wIdx & 15;
                    }
                    uint32_t bits = allBandU32[wIdx];
                    uint32_t addMask = 0;
                    const float y0 = yfP[qi];
                    const float y1 = yfP[Y_BATCH + qi];
                    const float y2 = yfP[2 * Y_BATCH + qi];
                    while (bits) {
                        const int bit = __builtin_ctz(bits);
                        bits &= bits - 1;
                        const int j = (colW << 5) + bit;
                        if (j < nxCur) {
                            const float dx = xfP[j] - y0;
                            const float dy = xfP[512 + j] - y1;
                            const float dz = xfP[1024 + j] - y2;
                            if (dx * dx + dy * dy + dz * dz <= r2) {
                                addMask |= (1u << bit);
                            }
                        }
                    }
                    if (addMask) {
                        allSureU32[wIdx] |= addMask;
                    }
                }
            } else {
                VerifyBandSlow(r2, ySrcOff, yStride, nxCur, rawRowU32, nNz);
            }
            Fence<HardEvent::S_V>();
        }

        // 3. Odd-rows-only vgather row-align (2x less gather!) + uint16 vreducev2 hit extraction!
        auto *pack16P = UbPtr<int16_t>(offsetof(HBufs, plane0));
        auto *pack16U = UbPtr<uint16_t>(offsetof(HBufs, plane0));
        auto *xIdx16U = UbPtr<uint16_t>(offsetof(HBufs, xIdx16));
        auto *odd16U = UbPtr<uint16_t>(offsetof(HBufs, plane2));
        const uint64_t pitchMask = (pitch16 == 16) ? 0xFFFFull : 0xFFFFFFFFull;
        const bool needPreIgnore = (ignoreSame != 0u) && (k == pitch16);

        for (int c0 = 0; c0 < nOut; c0 += gChunk) {
            const int cRows = MinInt(gChunk, nOut - c0);
            const uint32_t allOff = static_cast<uint32_t>(offsetof(HBufs, allSure) + c0 * rawRowBytes);
            if (needRowAlign) {
                const int oddRows = cRows >> 1;
                if (oddRows > 0) {
                    set_mask_norm();
                    set_vector_mask(0, ~0ull);
                    vgather(UbPtr<uint32_t>(offsetof(HBufs, plane2)),
                            UbPtr<uint32_t>(offsetof(HBufs, gatherOff)),
                            allOff, 8, static_cast<uint8_t>((oddRows * alignedRowU32 + 63) >> 6));
                    pipe_barrier(PIPE_V);
                }
            }
            if (needPreIgnore) {
                PreIgnoreSlow(needRowAlign, c0, cRows, useBrick, baseQ, yIdxOff,
                              nxCur, nxPad, rawRowBytes, alignedRowBytes, xbBatch, xeBatch);
            }

            auto *all16U = UbPtr<uint16_t>(allOff);
            for (int r0 = 0; r0 < cRows; r0 += batchCap) {
                const int bRows = MinInt(batchCap, cRows - r0);
                set_mask_norm();
                set_vector_mask(0, pitchMask);
                if (packStride16 <= 4080) {
                    vector_dup(pack16P, int16_t(-1), static_cast<uint8_t>(bRows), 1, 1,
                               static_cast<uint8_t>(packStride16 >> 4), 0);
                } else {
                    for (int j = 0; j < bRows; ++j) {
                        vector_dup(pack16P + j * packStride16, int16_t(-1), 1, 1, 1, 8, 0);
                    }
                }
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0, nxCur);
                if (needRowAlign) {
                    int j = 0;
                    for (; j + 1 < bRows; j += 2) {
                        vreducev2(pack16U + j * packStride16, xIdx16U,
                                  all16U + (r0 + j) * rawRowU16, 1, 1, 0, 8, 0);
                        vreducev2(pack16U + (j + 1) * packStride16, xIdx16U,
                                  odd16U + ((r0 + j) >> 1) * alignedRowU16, 1, 1, 0, 8, 0);
                    }
                    if (j < bRows) {
                        vreducev2(pack16U + j * packStride16, xIdx16U,
                                  all16U + (r0 + j) * rawRowU16, 1, 1, 0, 8, 0);
                    }
                } else {
                    for (int j = 0; j < bRows; ++j) {
                        vreducev2(pack16U + j * packStride16, xIdx16U,
                                  all16U + (r0 + j) * rawRowU16, 1, 1, 0, 8, 0);
                    }
                }
                set_mask_norm();
                pipe_barrier(PIPE_V);
                copy_ubuf_to_ubuf(UbPtr<int16_t>(offsetof(HBufs, hits16)) + (c0 + r0) * pitch16,
                                  pack16P, 0, static_cast<uint16_t>(bRows),
                                  static_cast<uint16_t>(pitch16 >> 4),
                                  static_cast<uint16_t>((packStride16 - pitch16) >> 4), 0);
                pipe_barrier(PIPE_V);
            }
        }

        // 4. Bare-CCE int64 pack + post-extract vectorized ignore_same + 2D MTE3 output write!
        const int nOutA8 = (nOut + 7) & ~7;
        const int extSlots = nOut * extPitch;
        const uint8_t extRep32 = static_cast<uint8_t>((extSlots + 63) >> 6);
        const int totalSlots = nOut * outRowStride;
        const uint8_t rep32 = static_cast<uint8_t>((totalSlots + 63) >> 6);
        const uint8_t rep64 = static_cast<uint8_t>((totalSlots + 31) >> 5);
        const __ubuf__ int32_t *yIdxPtr = UbPtr<int32_t>(offsetof(HBufs, yIdx32)) + yIdxOff;

        __ubuf__ int32_t *qIdxP;
        if (useBrick) {
            qIdxP = UbPtr<int32_t>(offsetof(HBufs, yIdx32)) + yIdxOff;
        } else {
            const uint8_t repQ = static_cast<uint8_t>((nOutA8 + 63) >> 6);
            set_mask_norm();
            set_vector_mask(0, ~0ull);
            vconv_s162f32(UbPtr<float>(offsetof(HBufs, plane2)),
                          UbPtr<int16_t>(offsetof(HBufs, seqIdx16)), repQ, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            qIdxP = UbPtr<int32_t>(offsetof(HBufs, plane0));
            vconv_f322s32a(qIdxP, UbPtr<float>(offsetof(HBufs, plane2)), repQ, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            if (baseQ > 0) {
                vadds(qIdxP, qIdxP, baseQ, repQ, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }

        // Broadcast qIdxP -> qPad (plane1 + 0); compact hits16 -> j16Ext (plane2 + 0) if extPitch < pitch16.
        auto *qPadP = UbPtr<int32_t>(offsetof(HBufs, plane1));
        auto *jExtP = UbPtr<int32_t>(offsetof(HBufs, plane1) + 12288);
        const int extBlocks = extPitch >> 3;
        const uint8_t brcRep = static_cast<uint8_t>(nOutA8 >> 3);
        set_mask_norm();
        set_vector_mask(~0ull, ~0ull);
        for (int b = 0; b < extBlocks; ++b) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qPadP + b * 8),
                  reinterpret_cast<__ubuf__ uint32_t *>(qIdxP),
                  static_cast<uint8_t>(extBlocks), static_cast<uint8_t>(extBlocks * 8), brcRep);
        }
        __ubuf__ int16_t *j16ExtP = UbPtr<int16_t>(offsetof(HBufs, hits16));
        if (extPitch < pitch16) {
            set_mask_count();
            set_vector_mask(0, nOut * pitch16);
            vreducev2(UbPtr<uint16_t>(offsetof(HBufs, plane2)),
                      UbPtr<uint16_t>(offsetof(HBufs, hits16)),
                      UbPtr<uint16_t>(offsetof(HBufs, kMask8)), 1, 1, 0, 8, 0);
            set_mask_norm();
            j16ExtP = UbPtr<int16_t>(offsetof(HBufs, plane2));
        }
        pipe_barrier(PIPE_V);

        set_vector_mask(0, ~0ull);
        vconv_s162f32(UbPtr<float>(offsetof(HBufs, plane0)), j16ExtP, extRep32, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vconv_f322s32a(jExtP, UbPtr<float>(offsetof(HBufs, plane0)), extRep32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Post-extract vectorized ignore_same (checks only slots 0..k-1 against qPad; shifts 0 or 1 hit!).
        const bool fastPostIgnore = (ignoreSame != 0u) && (k < pitch16);
        if (fastPostIgnore) {
            const bool mayOverlap = useBrick
                ? (true)
                : (baseQ < xeBatch && baseQ + nOut > xbBatch);
            if (mayOverlap) {
                auto *diffP = UbPtr<int32_t>(offsetof(HBufs, plane0));
                set_vector_mask(0, ~0ull);
                vsub(diffP, jExtP, qPadP, extRep32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vcmpvs_eq(maskMaybeP, diffP, int32_t(0), extRep32, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (k < extPitch) {
                    set_vector_mask(~0ull, ~0ull);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(maskMaybeP),
                         reinterpret_cast<__ubuf__ uint16_t *>(maskMaybeP),
                         UbPtr<uint16_t>(offsetof(HBufs, kMaskQ)),
                         static_cast<uint8_t>((((extSlots + 15) >> 4) + 127) >> 7), 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_mask_count();
                set_vector_mask(0, extSlots);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, plane2)),
                          UbPtr<uint16_t>(offsetof(HBufs, seqIdx16)),
                          UbPtr<uint16_t>(offsetof(HBufs, maskMaybe)), 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const uint64_t nSelf = get_rsvd_cnt();
                if (nSelf > 0) {
                    const __ubuf__ uint16_t *nzS = UbPtr<uint16_t>(offsetof(HBufs, plane2));
                    const int sh = (extPitch == 8) ? 3 : ((extPitch == 16) ? 4 : 5);
                    const int lm = extPitch - 1;
                    for (uint64_t si = 0; si < nSelf; ++si) {
                        const int idx = static_cast<int>(nzS[si]);
                        const int q = idx >> sh;
                        const int s = idx & lm;
                        const int base = q * extPitch;
                        for (int t = s; t < k; ++t) {
                            jExtP[base + t] = jExtP[base + t + 1];
                        }
                    }
                    Fence<HardEvent::S_V>();
                }
            }
        }

        // Compact qPad/jExt -> qComp (plane0 + 0) and jComp (plane0 + 8192).
        auto *qCompP = UbPtr<int32_t>(offsetof(HBufs, plane0));
        auto *jCompP = UbPtr<int32_t>(offsetof(HBufs, plane0) + 8192);
        auto *signP = UbPtr<int32_t>(offsetof(HBufs, plane0) + 16384);
        if (outRowStride < extPitch) {
            set_mask_count();
            set_vector_mask(0, extSlots);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(qCompP),
                      reinterpret_cast<__ubuf__ uint32_t *>(qPadP),
                      UbPtr<uint32_t>(offsetof(HBufs, kMaskQ)), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(jCompP),
                      reinterpret_cast<__ubuf__ uint32_t *>(jExtP),
                      UbPtr<uint32_t>(offsetof(HBufs, kMaskQ)), 1, 1, 0, 8, 0);
            set_mask_norm();
        } else {
            const uint16_t blks = static_cast<uint16_t>((totalSlots + 7) >> 3);
            copy_ubuf_to_ubuf(qCompP, qPadP, 0, 1, blks, 0, 0);
            copy_ubuf_to_ubuf(jCompP, jExtP, 0, 1, blks, 0, 0);
        }
        pipe_barrier(PIPE_V);

        auto *outQ64P = UbPtr<int64_t>(offsetof(HBufs, plane1));
        auto *outJ64P = UbPtr<int64_t>(offsetof(HBufs, plane2));
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vmins(signP, jCompP, int32_t(0), rep32, 1, 1, 8, 8);
        set_vector_mask(0, 0xffffffffull);
        vconv_s322s64(outJ64P, jCompP, rep64, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        set_vector_mask(~0ull, ~0ull);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(qCompP),
            reinterpret_cast<__ubuf__ uint16_t *>(qCompP),
            reinterpret_cast<__ubuf__ uint16_t *>(signP), rep32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, 0xffffffffull);
        vconv_s322s64(outQ64P, qCompP, rep64, 1, 1, 8, 4);
        Fence<HardEvent::V_MTE3>();

        if (!useBrick && (((nOut * k) & 3) == 0)) {
            const uint16_t blks = static_cast<uint16_t>((nOut * k) >> 2);
            copy_ubuf_to_gm(outRawPtr + static_cast<int64_t>(baseQ) * k, outQ64P, 0, 1, blks, 0, 0);
            copy_ubuf_to_gm(outRawPtr + (totalM + baseQ) * k, outJ64P, 0, 1, blks, 0, 0);
        } else if (useBrick && ((k & 3) == 0) && (totalM - 1) * (k >> 2) <= 65535) {
            const uint16_t rowBlk = static_cast<uint16_t>(k >> 2);
            const uint16_t srcGap = static_cast<uint16_t>(PLANE12_GAP_BLKS - rowBlk);
            const uint16_t gmGap = static_cast<uint16_t>((totalM - 1) * rowBlk);
            const __ubuf__ uint64_t *yIdx64 = reinterpret_cast<const __ubuf__ uint64_t *>(yIdxPtr);
            int i = 0;
            for (; i + 4 <= nOut; i += 4) {
                const uint64_t g01 = yIdx64[i >> 1];
                const uint64_t g23 = yIdx64[(i >> 1) + 1];
                const int64_t g0 = static_cast<uint32_t>(g01);
                const int64_t g1 = static_cast<uint32_t>(g01 >> 32);
                const int64_t g2 = static_cast<uint32_t>(g23);
                const int64_t g3 = static_cast<uint32_t>(g23 >> 32);
                copy_ubuf_to_gm(outRawPtr + g0 * k, outQ64P + (i + 0) * outRowStride, 0, 2, rowBlk, srcGap, gmGap);
                copy_ubuf_to_gm(outRawPtr + g1 * k, outQ64P + (i + 1) * outRowStride, 0, 2, rowBlk, srcGap, gmGap);
                copy_ubuf_to_gm(outRawPtr + g2 * k, outQ64P + (i + 2) * outRowStride, 0, 2, rowBlk, srcGap, gmGap);
                copy_ubuf_to_gm(outRawPtr + g3 * k, outQ64P + (i + 3) * outRowStride, 0, 2, rowBlk, srcGap, gmGap);
            }
            for (; i < nOut; ++i) {
                copy_ubuf_to_gm(outRawPtr + static_cast<int64_t>(yIdxPtr[i]) * k, outQ64P + i * outRowStride, 0, 2, rowBlk, srcGap, gmGap);
            }
        } else {
            StoreFallback(outRawPtr, totalM, k, useBrick, baseQ, yIdxOff, nOut, outRowStride);
        }
        Fence<HardEvent::MTE3_V>();
    }

public:
    __attribute__((noinline, aligned(16384), section(".text.radius_mb3d"))) static __aicore__ void Run(
        GM_ADDR xx, GM_ADDR yy, GM_ADDR pxx, GM_ADDR pyy, GM_ADDR oo,
        const RadiusTilingData &t, GM_ADDR tilingGm) {
        ICachePreLoad(4);
        set_mask_norm();

        const int k = static_cast<int>(t.max_num_neighbors);
        const int pitch16 = (k <= 16) ? 16 : 32;
        auto *xGm = reinterpret_cast<__gm__ half *>(xx);
        auto *yGm = reinterpret_cast<__gm__ half *>(yy);
        auto *outRawPtr = reinterpret_cast<__gm__ int64_t *>(oo);
        auto *tMb = reinterpret_cast<__gm__ RadiusMB3DTilingData *>(tilingGm);

        // Issue ptr MTE2 immediately; overlap with UB constant seeding (ZERO tiling MTE2!).
        copy_gm_to_ubuf_align_b32(UbPtr<void>(offsetof(HBufs, ptrs)),
                                  reinterpret_cast<__gm__ void *>(pxx), 0, 1, static_cast<uint32_t>(t.rx * 8), 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(UbPtr<void>(offsetof(HBufs, ptrs) + 20 * sizeof(int64_t)),
                                  reinterpret_cast<__gm__ void *>(pyy), 0, 1, static_cast<uint32_t>(t.ry * 8), 0, 0, 0, 0);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        const uint32_t r2BitsPack = static_cast<uint32_t>(tMb->r2LoBits) | (static_cast<uint32_t>(tMb->r2HiBits) << 16);

        // Seed 24 rgb words (96 B) + 16 seqIdx16 entries (32 B) directly in UB while ptr loads!
        {
            auto *rgbP = UbPtr<uint64_t>(offsetof(HBufs, rgb));
            for (int i = 0; i < 12; i += 3) {
                rgbP[i] = 0x9249249249249249ULL;
                rgbP[i + 1] = 0x4924924924924924ULL;
                rgbP[i + 2] = 0x2492492492492492ULL;
            }
            auto *sp16 = UbPtr<uint64_t>(offsetof(HBufs, seqIdx16));
            sp16[0] = 0x0003000200010000ULL;
            sp16[1] = 0x0007000600050004ULL;
            sp16[2] = 0x000B000A00090008ULL;
            sp16[3] = 0x000F000E000D000CULL;
            Fence<HardEvent::S_V>();
        }

        // Wait ONLY for ptrs (MTE2_S), then launch X (and Y) MTE2 immediately!
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const BatchAssignment job = AssignCore(UbPtr<int64_t>(offsetof(HBufs, ptrs)), t, GetBlockIdx());
        if (!job.valid) return;

        const int nx = job.xe - job.xb;
        if (nx <= 0) {
            FillEmptyRange(outRawPtr, offsetof(HBufs, plane0), t.m, k, job.q0, job.q1);
            return;
        }

        const bool maybeBrick = (nx > 512 && job.batchCores >= 2);
        bool yPrefetched = false;
        const int totalN = static_cast<int>(t.n);
        const int totalM = static_cast<int>(t.m);

        if (maybeBrick) {
            FetchHalf(offsetof(HBufs, xh), xGm, job.xb, nx, totalN);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            const int yCnt0 = MinInt(Y_CHUNK, job.ye - job.yb);
            FetchHalf(offsetof(HBufs, plane2), yGm, job.yb, yCnt0, totalM);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            yPrefetched = true;
        } else {
            FetchHalf(offsetof(HBufs, plane0), xGm, job.xb, nx, totalN);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            set_vector_mask(~0ull, ~0ull);
            vector_dup(UbPtr<uint16_t>(offsetof(HBufs, xh)), uint16_t(0x7c00u), 4, 1, 1, 8, 0);
        }

        // Interleave rgb expansion and seqIdx16 doubling under shared pipe_barriers (cuts barriers 13 -> 8!).
        auto *rgbU = UbPtr<uint32_t>(offsetof(HBufs, rgb));
        auto *seq16P = UbPtr<int16_t>(offsetof(HBufs, seqIdx16));
        const int maxRgbWords = ((MaxInt(3 * nx, maybeBrick ? (3 * MinInt(Y_CHUNK, job.ye - job.yb)) : (3 * Y_BATCH)) + 31) >> 5) + 24;
        copy_ubuf_to_ubuf(rgbU + 24, rgbU, 0, 1, 3, 0, 0);
        set_vector_mask(0, 0xFFFFull);
        vadds(seq16P + 16, seq16P, int16_t(16), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        copy_ubuf_to_ubuf(rgbU + 48, rgbU, 0, 1, 6, 0, 0);
        set_vector_mask(0, 0xFFFFFFFFull);
        vadds(seq16P + 32, seq16P, int16_t(32), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (maxRgbWords > 96) copy_ubuf_to_ubuf(rgbU + 96, rgbU, 0, 1, 12, 0, 0);
        set_vector_mask(0, ~0ull);
        vadds(seq16P + 64, seq16P, int16_t(64), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (maxRgbWords > 192) copy_ubuf_to_ubuf(rgbU + 192, rgbU, 0, 1, 24, 0, 0);
        set_vector_mask(~0ull, ~0ull);
        vadds(seq16P + 128, seq16P, int16_t(128), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (maxRgbWords > 384) copy_ubuf_to_ubuf(rgbU + 384, rgbU, 0, 1, 2, 0, 0);
        vadds(seq16P + 256, seq16P, int16_t(256), 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(seq16P + 512, seq16P, int16_t(512), 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(seq16P + 1024, seq16P, int16_t(1024), 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(seq16P + 2048, seq16P, int16_t(2048), 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Build xIdx16 only for !maybeBrick (brick path builds it after filtering only nxCur points!).
        if (!maybeBrick) {
            set_vector_mask(~0ull, ~0ull);
            auto *idDst = UbPtr<int16_t>(offsetof(HBufs, xIdx16));
            const int take0 = MinInt(nx, 3072);
            vadds(idDst, seq16P, static_cast<int16_t>(job.xb), static_cast<uint8_t>((take0 + 127) >> 7), 1, 1, 8, 8);
            if (nx > 3072) {
                vadds(idDst + 3072, seq16P, static_cast<int16_t>(job.xb + 3072),
                      static_cast<uint8_t>((nx - 3072 + 127) >> 7), 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }

        // Decode batch X AoS -> SoA in native FP16 (plane0 holds all 3*MAX_N = 24 KiB cleanly!).
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        const uint32_t xSoaOff = maybeBrick ? offsetof(HBufs, plane0) : offsetof(HBufs, xh);
        const uint32_t xRawOff = maybeBrick ? offsetof(HBufs, xh) : offsetof(HBufs, plane0);
        set_mask_count();
        set_vector_mask(0, 3 * nx);
        vreducev2(UbPtr<uint16_t>(xSoaOff), UbPtr<uint16_t>(xRawOff), UbPtr<uint16_t>(offsetof(HBufs, rgb)), 1, 1, 0, 8, 0);
        vreducev2(UbPtr<uint16_t>(xSoaOff) + MAX_N, UbPtr<uint16_t>(xRawOff), UbPtr<uint16_t>(offsetof(HBufs, rgb)) + 32, 1, 1, 0, 8, 0);
        vreducev2(UbPtr<uint16_t>(xSoaOff) + 2 * MAX_N, UbPtr<uint16_t>(xRawOff), UbPtr<uint16_t>(offsetof(HBufs, rgb)) + 16, 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);

        bool useBrick = false;
        int div[3] = {1, 1, 1};
        int side[3] = {0, 0, 0};
        half qLoH[3], qHiH[3], xLoH[3], xHiH[3];
        bool useXLo[3] = {false, false, false};
        bool useXHi[3] = {false, false, false};

        if (maybeBrick) {
            Factor3D(job.batchCores, div[0], div[1], div[2]);
            side[0] = job.localCore % div[0];
            side[1] = (job.localCore / div[0]) % div[1];
            side[2] = job.localCore / (div[0] * div[1]);

            // Fast 4-repeat (512-pt) vcmin/vcmax sample + direct scalar FloatToHalfFast (eliminates 2nd V_S fence!).
            const uint8_t sRep = static_cast<uint8_t>(MinInt(4, nx >> 7));
            auto *xSoaP = UbPtr<half>(xSoaOff);
            auto *redTmp = UbPtr<half>(offsetof(HBufs, yhBatch));
            auto *extH = UbPtr<half>(offsetof(HBufs, yhBatch) + 512);
            auto *extF = UbPtr<float>(offsetof(HBufs, allSure));
            set_vector_mask(~0ull, ~0ull);
            for (int d = 0; d < 3; ++d) {
                vcmin(redTmp + d * 64, xSoaP + d * MAX_N, sRep, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(redTmp + d * 64 + 32, xSoaP + d * MAX_N, sRep, 1, 1, 8, Order_t::ONLY_VALUE);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, (1ull << sRep) - 1ull);
            for (int d = 0; d < 3; ++d) {
                vcmin(extH + d * 16, redTmp + d * 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(extH + d * 16 + 8, redTmp + d * 64 + 32, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, ~0ull);
            vconv_f162f32(extF, extH, 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            Fence<HardEvent::V_S>();

            const __ubuf__ float *extP = UbPtr<float>(offsetof(HBufs, allSure));
            bool anyPrune = false;
            const float rHalo = t.r * 1.004f + 1e-3f;
            for (int d = 0; d < 3; ++d) {
                const float lo = extP[d * 16];
                const float span = extP[d * 16 + 8] - lo;
                if (div[d] > 1 && span > 2.0f * t.r) anyPrune = true;
                // Halo-balanced cuts for div==3: balance corner query wave cap (<=96) vs center nxCur.
                float cLo = 0.0f;
                float cHi = 0.0f;
                if (div[d] == 3) {
                    const float delta = MinF(span * 0.018f, t.r * 0.12f);
                    const float cut1 = lo + span * (1.0f / 3.0f) + delta;
                    const float cut2 = lo + span * (2.0f / 3.0f) - delta;
                    if (side[d] == 1) cLo = cut1;
                    else if (side[d] == 2) cLo = cut2;
                    if (side[d] == 0) cHi = cut1;
                    else if (side[d] == 1) cHi = cut2;
                } else {
                    if (side[d] > 0) cLo = lo + span * static_cast<float>(side[d]) / static_cast<float>(div[d]);
                    if (side[d] + 1 < div[d]) cHi = lo + span * static_cast<float>(side[d] + 1) / static_cast<float>(div[d]);
                }
                qLoH[d] = FloatToHalfFast(cLo);
                qHiH[d] = FloatToHalfFast(cHi);
                if (side[d] > 0) {
                    const float xl = cLo - rHalo;
                    const float xlSafe = xl - (AbsF(cLo) * 0.003f + AbsF(xl) * 0.002f + 5e-4f);
                    if (xlSafe > -65000.0f) {
                        xLoH[d] = FloatToHalfFast(xlSafe);
                        useXLo[d] = true;
                    }
                }
                if (side[d] + 1 < div[d]) {
                    const float xh_f = cHi + rHalo;
                    const float xhSafe = xh_f + (AbsF(cHi) * 0.003f + AbsF(xh_f) * 0.002f + 5e-4f);
                    if (xhSafe < 65000.0f) {
                        xHiH[d] = FloatToHalfFast(xhSafe);
                        useXHi[d] = true;
                    }
                }
            }
            if (anyPrune) {
                useBrick = true;
            }
        }

        int nxCur = nx;
        if (useBrick) {
            set_vector_mask(~0ull, ~0ull);
            vector_dup(UbPtr<uint16_t>(offsetof(HBufs, xh)), uint16_t(0x7c00u), 4, 1, 1, 8, 0);
            const uint8_t xCmpRep = static_cast<uint8_t>((nx + 127) >> 7);
            const uint8_t mAndRep = static_cast<uint8_t>((((xCmpRep << 3) + 127) >> 7));
            auto *xSoaP = UbPtr<half>(xSoaOff);
            auto *accB = UbPtr<uint8_t>(offsetof(HBufs, allSure));
            auto *tmpB = UbPtr<uint8_t>(offsetof(HBufs, allBand));
            auto *acc16 = reinterpret_cast<__ubuf__ uint16_t *>(accB);
            auto *tmp16 = reinterpret_cast<__ubuf__ uint16_t *>(tmpB);
            bool hasMask = false;

            for (int d = 0; d < 3; ++d) {
                if (useXLo[d]) {
                    auto *dst = hasMask ? tmpB : accB;
                    vcmpvs_ge(dst, xSoaP + d * MAX_N, xLoH[d], xCmpRep, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (hasMask) {
                        vand(acc16, acc16, tmp16, mAndRep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    hasMask = true;
                }
                if (useXHi[d]) {
                    auto *dst = hasMask ? tmpB : accB;
                    vcmpvs_le(dst, xSoaP + d * MAX_N, xHiH[d], xCmpRep, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (hasMask) {
                        vand(acc16, acc16, tmp16, mAndRep, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    hasMask = true;
                }
            }

            if (hasMask) {
                if (nx <= 3072) {
                    set_mask_count();
                    set_vector_mask(0, nx);
                    vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xh)), UbPtr<uint16_t>(xSoaOff), acc16, 1, 1, 0, 8, 0);
                    vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xh)) + MAX_N, UbPtr<uint16_t>(xSoaOff) + MAX_N, acc16, 1, 1, 0, 8, 0);
                    vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xh)) + 2 * MAX_N, UbPtr<uint16_t>(xSoaOff) + 2 * MAX_N, acc16, 1, 1, 0, 8, 0);
                    vreducev2(UbPtr<uint16_t>(offsetof(HBufs, xIdx16)), UbPtr<uint16_t>(offsetof(HBufs, seqIdx16)), acc16, 1, 1, 0, 8, 0);
                    set_mask_norm();
                    pipe_barrier(PIPE_V);
                    Fence<HardEvent::V_S>();
                    nxCur = static_cast<int>(get_rsvd_cnt());
                    if (nxCur > 0 && job.xb > 0) {
                        set_vector_mask(~0ull, ~0ull);
                        vadds(UbPtr<int16_t>(offsetof(HBufs, xIdx16)),
                              UbPtr<int16_t>(offsetof(HBufs, xIdx16)),
                              static_cast<int16_t>(job.xb),
                              static_cast<uint8_t>((nxCur + 127) >> 7), 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                } else {
                    nxCur = FilterXLarge(xSoaOff, job.xb, nx);
                }
            } else {
                CopyXFallback(xSoaOff, job.xb, nx);
            }
        } else if (maybeBrick) {
            if (yPrefetched) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                yPrefetched = false;
            }
            CopyXFallback(xSoaOff, job.xb, nx);
        }

        const int nxPad = (nxCur <= 0) ? 128 : (nxCur <= 512 ? ((nxCur + 127) & ~127) : ((nxCur + 255) & ~255));
        const bool needRowAlign = (nxPad == 128 || nxPad == 384);
        const int rawRowBytes = nxPad >> 3;

        const bool useKStride = (!useBrick || ((k & 3) == 0));
        const int outRowStride = useKStride ? k : pitch16;
        const int extPitch = useKStride ? ((k < 8) ? 8 : ((k < 16) ? 16 : 32)) : pitch16;
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        if (extPitch < pitch16) {
            vector_dup(UbPtr<uint32_t>(offsetof(HBufs, kMask8)), 0x00FF00FFu, 3, 1, 1, 8, 0);
        }
        if (k < extPitch) {
            const uint32_t wPat = (extPitch == 8) ? (((1u << k) - 1u) * 0x01010101u)
                                : ((extPitch == 16) ? (((1u << k) - 1u) * 0x00010001u) : ((1u << k) - 1u));
            vector_dup(UbPtr<uint32_t>(offsetof(HBufs, kMaskQ)), wPat, 3, 1, 1, 8, 0);
        }

        int yOutCap = MinInt(Y_BATCH, MASK_CAP / rawRowBytes);
        yOutCap = MinInt(yOutCap, HITS_CAP / pitch16);
        yOutCap = MinInt(yOutCap, 2048 / outRowStride);
        yOutCap = MinInt(yOutCap, 3072 / extPitch);
        yOutCap &= ~15;
        if (yOutCap < 16) yOutCap = 16;

        if (nxCur > 0) {
            if (nxCur > 512 && nxPad > nxCur) {
                PadInfTail(nxCur, nxPad);
            }
            if (needRowAlign) {
                BuildRowAlignGather(nxPad);
            }
        }

        const uint32_t batchPack = static_cast<uint32_t>(job.xb)
                                 | (static_cast<uint32_t>(job.xe) << 14)
                                 | (useBrick ? (1u << 28) : 0u);

        if (!useBrick) {
            for (int baseQ = job.q0; baseQ < job.q1; baseQ += yOutCap) {
                const int nOut = MinInt(yOutCap, job.q1 - baseQ);
                Fence<HardEvent::V_MTE2>();
                FetchHalf(offsetof(HBufs, plane0), yGm, baseQ, nOut, totalM);
                Fence<HardEvent::MTE2_V>();
                set_mask_count();
                set_vector_mask(0, 3 * nOut);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, yhBatch)), UbPtr<uint16_t>(offsetof(HBufs, plane0)), UbPtr<uint16_t>(offsetof(HBufs, rgb)), 1, 1, 0, 8, 0);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, yhBatch)) + Y_BATCH, UbPtr<uint16_t>(offsetof(HBufs, plane0)), UbPtr<uint16_t>(offsetof(HBufs, rgb)) + 32, 1, 1, 0, 8, 0);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, yhBatch)) + 2 * Y_BATCH, UbPtr<uint16_t>(offsetof(HBufs, plane0)), UbPtr<uint16_t>(offsetof(HBufs, rgb)) + 16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                ProcessBatch(t, outRawPtr, r2BitsPack, offsetof(HBufs, yhBatch), nOut, nxCur, baseQ, batchPack);
            }
        } else {
            for (int yBase = job.yb; yBase < job.ye; yBase += Y_CHUNK) {
                const int yCnt = MinInt(Y_CHUNK, job.ye - yBase);
                if (yPrefetched) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    yPrefetched = false;
                } else {
                    Fence<HardEvent::V_MTE2>();
                    FetchHalf(offsetof(HBufs, plane2), yGm, yBase, yCnt, totalM);
                    Fence<HardEvent::MTE2_V>();
                }

                set_mask_count();
                set_vector_mask(0, 3 * yCnt);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, plane0)), UbPtr<uint16_t>(offsetof(HBufs, plane2)), UbPtr<uint16_t>(offsetof(HBufs, rgb)), 1, 1, 0, 8, 0);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, plane0)) + Y_CHUNK, UbPtr<uint16_t>(offsetof(HBufs, plane2)), UbPtr<uint16_t>(offsetof(HBufs, rgb)) + 32, 1, 1, 0, 8, 0);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, plane0)) + 2 * Y_CHUNK, UbPtr<uint16_t>(offsetof(HBufs, plane2)), UbPtr<uint16_t>(offsetof(HBufs, rgb)) + 16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);

                const uint8_t yCmpRep = static_cast<uint8_t>((yCnt + 127) >> 7);
                const uint8_t mAndRep = static_cast<uint8_t>((((yCmpRep << 3) + 127) >> 7));
                auto *yAllP = UbPtr<half>(offsetof(HBufs, plane0));
                auto *accB = UbPtr<uint8_t>(offsetof(HBufs, allSure));
                auto *tmpB = UbPtr<uint8_t>(offsetof(HBufs, allBand));
                auto *acc16 = reinterpret_cast<__ubuf__ uint16_t *>(accB);
                auto *tmp16 = reinterpret_cast<__ubuf__ uint16_t *>(tmpB);
                bool hasMask = false;
                set_vector_mask(~0ull, ~0ull);
                for (int d = 0; d < 3; ++d) {
                    if (side[d] > 0) {
                        auto *dst = hasMask ? tmpB : accB;
                        vcmpvs_ge(dst, yAllP + d * Y_CHUNK, qLoH[d], yCmpRep, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        if (hasMask) {
                            vand(acc16, acc16, tmp16, mAndRep, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                        hasMask = true;
                    }
                    if (side[d] + 1 < div[d]) {
                        auto *dst = hasMask ? tmpB : accB;
                        vcmpvs_lt(dst, yAllP + d * Y_CHUNK, qHiH[d], yCmpRep, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        if (hasMask) {
                            vand(acc16, acc16, tmp16, mAndRep, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                        hasMask = true;
                    }
                }

                set_mask_count();
                set_vector_mask(0, yCnt);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, yhFilt)), UbPtr<uint16_t>(offsetof(HBufs, plane0)), acc16, 1, 1, 0, 8, 0);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, yhFilt)) + Y_CHUNK, UbPtr<uint16_t>(offsetof(HBufs, plane0)) + Y_CHUNK, acc16, 1, 1, 0, 8, 0);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, yhFilt)) + 2 * Y_CHUNK, UbPtr<uint16_t>(offsetof(HBufs, plane0)) + 2 * Y_CHUNK, acc16, 1, 1, 0, 8, 0);
                vreducev2(UbPtr<uint16_t>(offsetof(HBufs, plane1)), UbPtr<uint16_t>(offsetof(HBufs, seqIdx16)), acc16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const int myBrick = static_cast<int>(get_rsvd_cnt());
                if (myBrick == 0) continue;

                const uint8_t myRepF = static_cast<uint8_t>((myBrick + 63) >> 6);
                set_vector_mask(0, ~0ull);
                vconv_s162f32(UbPtr<float>(offsetof(HBufs, plane2)), UbPtr<int16_t>(offsetof(HBufs, plane1)), myRepF, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vconv_f322s32a(UbPtr<int32_t>(offsetof(HBufs, yIdx32)), UbPtr<float>(offsetof(HBufs, plane2)), myRepF, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (yBase > 0) {
                    vadds(UbPtr<int32_t>(offsetof(HBufs, yIdx32)), UbPtr<int32_t>(offsetof(HBufs, yIdx32)), yBase, myRepF, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }

                if (nxCur == 0) {
                    FillEmptyBrick(outRawPtr, t.m, k, myBrick);
                    continue;
                }

                for (int yOff = 0; yOff < myBrick; yOff += yOutCap) {
                    const int nOut = MinInt(yOutCap, myBrick - yOff);
                    ProcessBatch(t, outRawPtr, r2BitsPack, offsetof(HBufs, yhFilt) + yOff * sizeof(half),
                                 nOut, nxCur, yOff, batchPack);
                }
            }
        }
    }
};

}  // namespace RadiusMB3D

template <typename T>
__aicore__ inline void RunMultiBatch3D(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y,
                                       GM_ADDR out, const RadiusTilingData &t, GM_ADDR tilingGm) {
    if constexpr (sizeof(T) == 2) {
        if (t.r2 >= 1e-3f && t.r2 < 30000.0f) {
            RadiusMB3D::HalfSingleShot3D::Run(x, y, ptr_x, ptr_y, out, t, tilingGm);
            return;
        }
    }
    RadiusMB3D::RunExactFloat3D<T>(x, y, ptr_x, ptr_y, out, t);
}
