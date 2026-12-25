#pragma once

#include "kernel_operator.h"
#include "radius_tiling.h"

using namespace AscendC;

// Pure bare-CCE AIV_ONLY zero-SyncAll 3D spatial-brick pull kernel.
// - Stage 1: double-buffered streaming pull of brick queries (Y) and halo references (X) via PackAoS
//   (direct AoS vcmpv_ge/lt/le + bank-staggered 3-axis bit-shift AND + vgather survivors).
// - Stage 2: private UB 2-level Z-slab -> 2x3x4=24 subcell partition (precomputed yCellM[24],
//   FlushZOut-overlapped next-Z-slab zCand+zCandIdx16 prefetch) + zero-conflict scalar-vadds
//   3-plane 64-lane EXACT FP32 scoring + per-Z-slab batched fused ignore_same & int64 packing +
//   double-buffered async 2D MTE3 writes.
// - Cold per-brick exact FP32 fallback handles any capacity overflow or extreme geometry
//   independently without global barriers or workspace.
namespace RadiusPullFP16 {

constexpr int BRICK_DX = 5;
constexpr int BRICK_DY = 4;
constexpr int BRICK_DZ = 2;
constexpr int BRICKS = BRICK_DX * BRICK_DY * BRICK_DZ; // 40

constexpr int Q_CAP = 768;       // multiple of 128 (max ~600 with BrickCut)
constexpr int X_CAP = 1536;      // multiple of 128 (max ~1403)
constexpr int Z_X_CAP = 768;     // multiple of 128 (Z-slab halo points, avg ~510, max ~660)
constexpr int SUB_Q_CAP = 128;   // multiple of 64 (avg ~21)
constexpr int SUB_X_CAP = 512;   // multiple of 128 (0 mod 512 bytes for each float axis!)
constexpr int PLANE_F = 6144;    // 24 KiB in float (exact multiple of 512 B; 32*192 = 24*256 = 6144!)
constexpr int Q_STEP = 32;       // multiple of 8 (covers ~98% of 2x3x4 subcells in 1 call!)

__aicore__ inline int MinInt(int a, int b) { return a < b ? a : b; }
__aicore__ inline int MaxInt(int a, int b) { return a > b ? a : b; }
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

// Bit-identical halo-balanced brick cuts shared by adjacent bricks on all 40 cores.
__aicore__ inline float BrickCut(float lo, float span, float r, int div, int cutIdx) {
    if (div == 4) {
        const float delta = MinF(span * 0.0055f, r * 0.065f);
        if (cutIdx == 1) return lo + span * 0.25f + delta;
        if (cutIdx == 2) return lo + span * 0.50f;
        return lo + span * 0.75f - delta;
    }
    if (div == 5) {
        const float delta = MinF(span * 0.0045f, r * 0.055f);
        if (cutIdx == 1) return lo + span * 0.20f + delta;
        if (cutIdx == 2) return lo + span * 0.40f + delta * 0.33333334f;
        if (cutIdx == 3) return lo + span * 0.60f - delta * 0.33333334f;
        return lo + span * 0.80f - delta;
    }
    return lo + span * static_cast<float>(cutIdx) / static_cast<float>(div);
}

template <typename T>
class PullBrick3D {
    static constexpr bool IS_HALF = (sizeof(T) == 2);
    static constexpr int Z_OUT_CAP = IS_HALF ? 192 : 160; // multiple of 16; fp16 fits 192 (0 mid-slab flushes!)
    static constexpr int TILE_S = IS_HALF ? 5120 : 4096; // 30 KiB (fp16, 4 tiles) / 48 KiB (fp32, 5 tiles)
    static constexpr int TMPL_PTS = IS_HALF ? 1024 : 512; // 6 KiB per template
    static constexpr int RGB_WORDS = IS_HALF ? 528 : 384; // >= MASK_WORDS and multiple of 3 u32
    static constexpr int RAW_BYTES = 3 * TILE_S * static_cast<int>(sizeof(T));
    static constexpr int TMPL_BYTES = 3 * TMPL_PTS * static_cast<int>(sizeof(T));
    static constexpr int MASK_WORDS = (((3 * TILE_S + 2047) >> 11) << 6); // 512 (fp16) / 384 (fp32) u32
    static constexpr int MASK_BYTES = IS_HALF ? 2304 : 1792;              // 256 mod 512 (0% bank conflicts!)
    static constexpr uint32_t OUT_ROW_BYTES = Z_OUT_CAP * 8 * sizeof(int64_t); // 10240 B = 320 blks
    static constexpr uint16_t OUT_SRC_GAP = static_cast<uint16_t>((OUT_ROW_BYTES >> 5) - 2u);
    static constexpr int SURV_CHUNK = 512;

    struct Stage1Area {
        uint8_t raw0[RAW_BYTES];           // 30 KiB (fp16) / 48 KiB (fp32) (0 mod 512)
        uint8_t raw1[RAW_BYTES];           // 30 KiB (fp16) / 48 KiB (fp32) (0 mod 512)
        uint8_t padTmpl0[256];             //  256 B -> loTmpl & hiTmpl at 256 mod 512 (0 conflict vs raw @ 0!)
        uint8_t loTmpl[TMPL_BYTES];        //  6 KiB (256 mod 512)
        uint8_t hiTmpl[TMPL_BYTES];        //  6 KiB (256 mod 512)
        int16_t seq3x16[3 * TILE_S];       // 30 KiB (fp16) / 24 KiB (fp32) (256 mod 512)
        uint32_t offPlus4[MASK_WORDS];     //  2 KiB / 1.5 KiB (256 mod 512)
        uint8_t mLo[MASK_BYTES];           //  256 mod 512
        uint8_t mHi[MASK_BYTES];           //    0 mod 512
        uint8_t mAll[MASK_BYTES];          //  256 mod 512 (opposite rgb @ 0 mod 512!)
        uint8_t wNext[MASK_BYTES];         //    0 mod 512
        uint8_t sh1[MASK_BYTES];           //  256 mod 512
        uint8_t sh2[MASK_WORDS * 4];       //    0 mod 512
        int16_t sel16[TILE_S];             // 10 KiB / 8 KiB
    };

    static constexpr int XSUB_OFF0 = 0;
    static constexpr int XSUB_OFF1 = SUB_X_CAP + 64;        // 576 floats = 2304 B (256 mod 512!)
    static constexpr int XSUB_OFF2 = 2 * SUB_X_CAP + 64;    // 1088 floats = 4352 B (256 mod 512!)

    struct Stage2Area {
        // zCandIdx16 + zCand placed right before xSubF (6400 B dead during FlushZOut MTE3!)
        // so prefetched Level-1 vreducev2 is 100% overflow-safe (max overshoot 3072 B < 6400 B)!
        int16_t zCandIdx16[Z_X_CAP];       //  1,792 B
        T zCand[3 * Z_X_CAP];              // 10,752 B (fp32) / 5,376 B (fp16)
        // Exact 256-byte UB half-page bank alignment (0% conflict on BOTH vadds AND vadd/vmla!):
        // xSubF[0]: 0 mod 512 vs plane0: 256 mod 512
        // xSubF[1,2]: 256 mod 512 vs plane1,2: 0 mod 512
        alignas(512) float xSubF[3 * SUB_X_CAP + 64]; //  6,400 B (0 mod 512, ends at 256 mod 512!)
        float plane0[PLANE_F];             // 24,576 B (256 mod 512)
        float padP1[64];                   //    256 B -> 0 mod 512
        float plane1[PLANE_F];             // 24,576 B (0 mod 512)
        float plane2[PLANE_F];             // 24,576 B (0 mod 512)
        float padYb0[64];                  //    256 B -> 256 mod 512
        float yb0[Q_STEP * 8];             //  1,024 B (256 mod 512)
        float padYb1[64];                  //    256 B -> 0 mod 512
        float yb1[Q_STEP * 8];             //  1,024 B (0 mod 512)
        float yb2[Q_STEP * 8];             //  1,024 B (0 mod 512)
        int64_t outBuf[2][2][Z_OUT_CAP * 8]; // 40,960 B (double-buffered Z-slab 2D MTE3 out!)
        half xSubH[IS_HALF ? (3 * SUB_X_CAP) : 16]; // 3,072 B (fp16 only)
        float yfSub[3 * SUB_Q_CAP + 8];    //  1,568 B
        uint8_t yCellM[24][96];            //  2,304 B (all 24 subcell query masks, 768 bits each!)
        uint8_t xZ[4][256];                //  1,024 B (4 Z-slab halo masks, <= 1664 bits)
        uint8_t zXY[6][128];               //    768 B (2x3 XY halo masks inside Z-slab, <= 896 bits)
        int32_t qSubGlobal32[SUB_Q_CAP];   //    512 B (checked cellNq <= SUB_Q_CAP before vreducev2!)
        int16_t xSubGlobal16[Z_X_CAP];     //  1,792 B (sized Z_X_CAP -> overflow-safe!)
        uint8_t allSure[Q_STEP * 64];      //  2,048 B (32 * 64 B, 100% 32B-aligned per row!)
        uint8_t allSureRaw[1024];          //  1,024 B (single-call vcmpvs_le output for W<=192!)
        uint32_t gatherRowOff[3][Q_STEP * 8]; // 3,072 B (for W=64, 128, 192 -> 32B align)
        uint8_t maskMaybe[512];            //    512 B (for fused ignore_same in FlushZOut)
        int16_t hitsAcc[Z_OUT_CAP * 16];   //  5,120 B
        int32_t qGlobAcc32[Z_OUT_CAP];     //    640 B (aligned to 8 elements = 32 B!)
        uint32_t kMask8[128];              //    512 B (4096 bits >= 192 * 16 = 3072!)
        int16_t seqFlush[Z_OUT_CAP * 8];   //  3,072 B (fp16) / 2,560 B (fp32)
    };

    struct alignas(512) Bufs {
        union {
            Stage1Area s1;
            Stage2Area s2;
        } u;
        float yf[3 * Q_CAP];               //  9,216 B
        int32_t qIdx32[Q_CAP];             //  3,072 B
        T xStore[3 * X_CAP];               // 19,968 B (fp32) / 9,984 B (fp16)
        int16_t xIdx16[X_CAP];             //  3,328 B
        alignas(512) uint32_t rgb[RGB_WORDS]; // 0 mod 512 (opposite mAll @ 256 mod 512!)
        uint16_t validYBits[64];           //    128 B
        uint16_t validXBits[128];          //    256 B
        float scalarF[128];                //    512 B
        half scalarH[IS_HALF ? 128 : 8];   //    256 B (fp16) / 16 B (fp32)
    };
    static_assert(sizeof(Bufs) <= 196096, "PullBrick3D UB budget exceeded");
    static_assert(offsetof(Bufs, u) == 0);
    static_assert(offsetof(Stage1Area, mLo) + 15360 <= sizeof(Stage1Area));
    static_assert((offsetof(Stage1Area, mAll) & 256) != (offsetof(Bufs, rgb) & 256));
    static_assert(offsetof(Stage2Area, zCand) + (2 * Z_X_CAP + X_CAP) * sizeof(T) <= offsetof(Stage2Area, plane0));
    static_assert((offsetof(Stage2Area, xSubF) + XSUB_OFF0 * 4) % 512 == 0);
    static_assert((offsetof(Stage2Area, xSubF) + XSUB_OFF1 * 4) % 512 == 256);
    static_assert((offsetof(Stage2Area, xSubF) + XSUB_OFF2 * 4) % 512 == 256);
    static_assert(offsetof(Stage2Area, plane0) % 512 == 256);
    static_assert(offsetof(Stage2Area, plane1) % 512 == 0);
    static_assert(offsetof(Stage2Area, plane2) % 512 == 0);
    static_assert(offsetof(Stage2Area, yb0) % 512 == 256);
    static_assert(offsetof(Stage2Area, yb1) % 512 == 0);
    static_assert(offsetof(Stage2Area, yb2) % 512 == 0);

    static constexpr uint32_t YH_S1_OFF = offsetof(Bufs, yf) + 3 * Q_CAP * sizeof(half);
    static constexpr uint32_t QIDX16_S1_OFF = offsetof(Bufs, qIdx32);
    static constexpr uint32_t S1_RAW0 = offsetof(Stage1Area, raw0);
    static constexpr uint32_t S1_RAW1 = offsetof(Stage1Area, raw1);
    static constexpr uint32_t S1_SCRATCH_OFF = offsetof(Stage1Area, mLo);

    static __aicore__ inline uint32_t RawOff(int bank) { return bank ? S1_RAW1 : S1_RAW0; }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void FetchRaw(
        uint32_t dstOff, __gm__ T *baseGm, int elemOff, int count, int totalElems) {
        const uint32_t offBytes = static_cast<uint32_t>(elemOff * 3) * static_cast<uint32_t>(sizeof(T));
        const uint32_t bytes = static_cast<uint32_t>(count * 3) * static_cast<uint32_t>(sizeof(T));
        const uint32_t alignBytes = (bytes + 31u) & ~31u;
        if ((offBytes & 31u) == 0u &&
            offBytes + alignBytes <= static_cast<uint32_t>(totalElems * 3) * static_cast<uint32_t>(sizeof(T))) {
            copy_gm_to_ubuf(UbPtr<void>(dstOff), baseGm + elemOff * 3, 0, 1,
                            static_cast<uint16_t>(alignBytes >> 5), 0, 0);
        } else {
            if constexpr (IS_HALF) {
                copy_gm_to_ubuf_align_b16(UbPtr<void>(dstOff), baseGm + elemOff * 3, 0, 1, bytes, 0, 0, 0, 0);
            } else {
                copy_gm_to_ubuf_align_b32(UbPtr<void>(dstOff), baseGm + elemOff * 3, 0, 1, bytes, 0, 0, 0, 0);
            }
        }
    }

    static __aicore__ inline void IssueFetch(int bank, bool bankBusy[2], __gm__ T *gm,
                                             int pos, int n, int totalElems) {
        if (bankBusy[bank]) {
            wait_flag(PIPE_V, PIPE_MTE2, bank ? EVENT_ID2 : EVENT_ID1);
            bankBusy[bank] = false;
        }
        FetchRaw(RawOff(bank), gm, pos, n, totalElems);
        set_flag(PIPE_MTE2, PIPE_V, bank ? EVENT_ID2 : EVENT_ID1);
    }

    static __aicore__ inline void ReleaseBank(int bank, bool bankBusy[2]) {
        set_flag(PIPE_V, PIPE_MTE2, bank ? EVENT_ID2 : EVENT_ID1);
        bankBusy[bank] = true;
    }

    static __aicore__ inline void DrainBanks(bool bankBusy[2]) {
        if (bankBusy[0]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); bankBusy[0] = false; }
        if (bankBusy[1]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); bankBusy[1] = false; }
    }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void MarkValidBits(
        __ubuf__ uint16_t *bits, int base, int cnt) {
        const int w0 = base >> 4;
        const int full = cnt >> 4;
        const int rem = cnt & 15;
        for (int i = 0; i < full; ++i) bits[w0 + i] = 0xFFFFu;
        if (rem) bits[w0 + full] = static_cast<uint16_t>((1u << rem) - 1u);
    }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void BuildBoxTemplates(
        const float loF[3], const float hiF[3], const bool useLo[3], const bool useHi[3]) {
        if constexpr (IS_HALF) {
            auto *scF = UbPtr<float>(offsetof(Bufs, scalarF));
            auto *scH = UbPtr<half>(offsetof(Bufs, scalarH));
            for (int d = 0; d < 3; ++d) {
                scF[d] = useLo[d] ? loF[d] : 0.0f;
                scF[3 + d] = useHi[d] ? hiF[d] : 0.0f;
            }
            Fence<HardEvent::S_V>();
            set_mask_norm();
            set_vector_mask(0, 0x3Full);
            vconv_f322f16r(scH, scF, 1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            Fence<HardEvent::V_S>();
            auto *scU = reinterpret_cast<__ubuf__ uint16_t *>(scH);
            uint16_t loU[3], hiU[3];
            for (int d = 0; d < 3; ++d) {
                loU[d] = useLo[d] ? scU[d] : static_cast<uint16_t>(0xFC00u);
                hiU[d] = useHi[d] ? scU[3 + d] : static_cast<uint16_t>(0x7C00u);
            }
            auto *loP = UbPtr<uint16_t>(offsetof(Stage1Area, loTmpl));
            auto *hiP = UbPtr<uint16_t>(offsetof(Stage1Area, hiTmpl));
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) {
                loP[3 * i + 0] = loU[0]; loP[3 * i + 1] = loU[1]; loP[3 * i + 2] = loU[2];
                hiP[3 * i + 0] = hiU[0]; hiP[3 * i + 1] = hiU[1]; hiP[3 * i + 2] = hiU[2];
            }
            Fence<HardEvent::S_V>();
            set_vector_mask(0, 0xFFull);
            vector_dup(UbPtr<uint32_t>(offsetof(Stage1Area, mAll)) + MASK_WORDS, 0u, 1, 1, 1, 8, 0);
            #pragma clang loop unroll(disable)
            for (int blk = 3; blk < (TMPL_BYTES >> 5); blk <<= 1) {
                copy_ubuf_to_ubuf(loP + blk * 16, loP, 0, 1, static_cast<uint16_t>(blk), 0, 0);
                copy_ubuf_to_ubuf(hiP + blk * 16, hiP, 0, 1, static_cast<uint16_t>(blk), 0, 0);
                pipe_barrier(PIPE_V);
            }
        } else {
            float loV[3], hiV[3];
            for (int d = 0; d < 3; ++d) {
                loV[d] = useLo[d] ? loF[d] : -__builtin_inff();
                hiV[d] = useHi[d] ? hiF[d] : __builtin_inff();
            }
            auto *loP = UbPtr<float>(offsetof(Stage1Area, loTmpl));
            auto *hiP = UbPtr<float>(offsetof(Stage1Area, hiTmpl));
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) {
                loP[3 * i + 0] = loV[0]; loP[3 * i + 1] = loV[1]; loP[3 * i + 2] = loV[2];
                hiP[3 * i + 0] = hiV[0]; hiP[3 * i + 1] = hiV[1]; hiP[3 * i + 2] = hiV[2];
            }
            Fence<HardEvent::S_V>();
            set_mask_norm();
            set_vector_mask(0, 0xFFull);
            vector_dup(UbPtr<uint32_t>(offsetof(Stage1Area, mAll)) + MASK_WORDS, 0u, 1, 1, 1, 8, 0);
            #pragma clang loop unroll(disable)
            for (int blk = 6; blk < (TMPL_BYTES >> 5); blk <<= 1) {
                copy_ubuf_to_ubuf(loP + blk * 8, loP, 0, 1, static_cast<uint16_t>(blk), 0, 0);
                copy_ubuf_to_ubuf(hiP + blk * 8, hiP, 0, 1, static_cast<uint16_t>(blk), 0, 0);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ int FilterBoxAoS(
        int bank, int cn, bool strictHi) {
        auto *rawP = UbPtr<T>(RawOff(bank));
        auto *loP = UbPtr<T>(offsetof(Stage1Area, loTmpl));
        auto *hiP = UbPtr<T>(offsetof(Stage1Area, hiTmpl));
        auto *mLo = UbPtr<uint8_t>(offsetof(Stage1Area, mLo));
        auto *mHi = UbPtr<uint8_t>(offsetof(Stage1Area, mHi));
        auto *mLo32 = reinterpret_cast<__ubuf__ uint32_t *>(mLo);
        auto *mHi32 = reinterpret_cast<__ubuf__ uint32_t *>(mHi);
        auto *mAll = UbPtr<uint32_t>(offsetof(Stage1Area, mAll));
        auto *wNext = UbPtr<uint32_t>(offsetof(Stage1Area, wNext));
        auto *sh1 = UbPtr<uint32_t>(offsetof(Stage1Area, sh1));
        auto *sh2 = UbPtr<uint32_t>(offsetof(Stage1Area, sh2));

        set_mask_norm();
        if constexpr (IS_HALF) {
            set_vector_mask(~0ull, ~0ull);
        } else {
            set_vector_mask(0, ~0ull);
        }

        for (int off = 0; off < cn; off += TMPL_PTS) {
            const int sub = MinInt(TMPL_PTS, cn - off);
            const uint8_t subRep = IS_HALF ? static_cast<uint8_t>((3 * sub + 127) >> 7)
                                           : static_cast<uint8_t>((3 * sub + 63) >> 6);
            const int mByteOff = (off * 3) >> 3;
            vcmpv_ge(mLo + mByteOff, rawP + off * 3, loP, subRep, 1, 1, 1, 8, 8, 8);
            if (strictHi) {
                vcmpv_lt(mHi + mByteOff, rawP + off * 3, hiP, subRep, 1, 1, 1, 8, 8, 8);
            } else {
                vcmpv_le(mHi + mByteOff, rawP + off * 3, hiP, subRep, 1, 1, 1, 8, 8, 8);
            }
        }
        pipe_barrier(PIPE_V);

        const uint8_t repBits = static_cast<uint8_t>((3 * cn + 2047) >> 11);
        set_vector_mask(~0ull, ~0ull);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mLo),
             reinterpret_cast<__ubuf__ uint16_t *>(mHi), repBits, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0, ~0ull);
        vgather(wNext, UbPtr<uint32_t>(offsetof(Stage1Area, offPlus4)),
                static_cast<uint32_t>(offsetof(Stage1Area, mAll)), 8, repBits);
        vshr(mLo32, mAll, 1u, repBits, 1, 1, 8, 8, false);
        vshr(mHi32, mAll, 2u, repBits, 1, 1, 8, 8, false);
        pipe_barrier(PIPE_V);
        vshl(sh2, wNext, 31u, repBits, 1, 1, 8, 8);
        vshl(sh1, wNext, 30u, repBits, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ull, ~0ull);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(sh2),
            reinterpret_cast<__ubuf__ uint16_t *>(mLo),
            reinterpret_cast<__ubuf__ uint16_t *>(sh2), repBits, 1, 1, 1, 8, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(sh1),
            reinterpret_cast<__ubuf__ uint16_t *>(mHi),
            reinterpret_cast<__ubuf__ uint16_t *>(sh1), repBits, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             UbPtr<uint16_t>(offsetof(Bufs, rgb)), repBits, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        // 0% bank conflict: sh2 (0 mod 512) absorbs sh1 (256 mod 512), then ANDs into mAll (256 mod 512)!
        vand(reinterpret_cast<__ubuf__ uint16_t *>(sh2),
             reinterpret_cast<__ubuf__ uint16_t *>(sh2),
             reinterpret_cast<__ubuf__ uint16_t *>(sh1), repBits, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(sh2), repBits, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(3 * cn));
        vreducev2(UbPtr<uint16_t>(offsetof(Stage1Area, sel16)),
                  UbPtr<uint16_t>(offsetof(Stage1Area, seq3x16)),
                  reinterpret_cast<__ubuf__ uint16_t *>(mAll), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        return static_cast<int>(get_rsvd_cnt());
    }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void AppendSurvivors(
        int bank, int pos, int cnt, int dstPos,
        uint32_t dstOff, int dstStride, uint32_t idxBaseOff) {
        auto *sel16 = UbPtr<int16_t>(offsetof(Stage1Area, sel16));
        auto *idxDst = UbPtr<int16_t>(idxBaseOff) + dstPos;
        const uint8_t rep16 = static_cast<uint8_t>((cnt + 127) >> 7);
        set_mask_norm();
        set_vector_mask(~0ull, ~0ull);
        if (pos) {
            vadds(idxDst, sel16, static_cast<int16_t>(pos), rep16, 1, 1, 8, 8);
        } else {
            copy_ubuf_to_ubuf(idxDst, sel16, 0, 1, static_cast<uint16_t>((cnt + 15) >> 4), 0, 0);
        }

        auto *tmpF = UbPtr<float>(S1_SCRATCH_OFF);
        auto *sel32 = UbPtr<int32_t>(S1_SCRATCH_OFF + SURV_CHUNK * 4 + 256); // opposite phase vs tmpF!
        auto *selU = reinterpret_cast<__ubuf__ uint32_t *>(sel32);
        const uint32_t rawBase = RawOff(bank);
        constexpr int32_t elemBytes = static_cast<int32_t>(3 * sizeof(T));

        for (int s0 = 0; s0 < cnt; s0 += SURV_CHUNK) {
            const int take = MinInt(SURV_CHUNK, cnt - s0);
            const uint8_t repF = static_cast<uint8_t>((take + 63) >> 6);
            set_vector_mask(0, ~0ull);
            vconv_s162f32(tmpF, sel16 + s0, repF, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            vconv_f322s32a(sel32, tmpF, repF, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(sel32, sel32, elemBytes, repF, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            if constexpr (IS_HALF) {
                auto *hDst = UbPtr<uint16_t>(dstOff) + dstPos + s0;
                const int full = take >> 7;
                const int rem = take & 127;
                if (full) {
                    set_vector_mask(~0ull, ~0ull);
                    #pragma clang loop unroll(disable)
                    for (int d = 0; d < 3; ++d) {
                        vgather(hDst + d * dstStride, selU, rawBase + 2u * d, 8, static_cast<uint8_t>(full));
                    }
                }
                if (rem) {
                    const uint64_t mLo = (rem >= 64) ? ~0ull : ((1ull << rem) - 1ull);
                    const uint64_t mHi = (rem > 64) ? ((1ull << (rem - 64)) - 1ull) : 0ull;
                    set_vector_mask(mHi, mLo);
                    #pragma clang loop unroll(disable)
                    for (int d = 0; d < 3; ++d) {
                        vgather(hDst + d * dstStride + full * 128, selU + full * 128, rawBase + 2u * d, 8, 1);
                    }
                }
            } else {
                auto *fDst = UbPtr<uint32_t>(dstOff) + dstPos + s0;
                const int full = take >> 6;
                const int rem = take & 63;
                if (full) {
                    set_vector_mask(0, ~0ull);
                    #pragma clang loop unroll(disable)
                    for (int d = 0; d < 3; ++d) {
                        vgather(fDst + d * dstStride, selU, rawBase + 4u * d, 8, static_cast<uint8_t>(full));
                    }
                }
                if (rem) {
                    set_vector_mask(0, (1ull << rem) - 1ull);
                    #pragma clang loop unroll(disable)
                    for (int d = 0; d < 3; ++d) {
                        vgather(fDst + d * dstStride + full * 64, selU + full * 64, rawBase + 4u * d, 8, 1);
                    }
                }
            }
            pipe_barrier(PIPE_V);
        }
    }

    static __aicore__ inline void ComputeMinMax3F(int n, float outLo[3], float outHi[3]) {
        auto *src = UbPtr<float>(offsetof(Bufs, yf));
        auto *red = UbPtr<float>(S1_SCRATCH_OFF);
        auto *extF = UbPtr<float>(offsetof(Bufs, scalarF));
        auto *tailF = UbPtr<float>(offsetof(Bufs, scalarF)) + 64;
        const int full = n >> 6, rem = n & 63;
        set_mask_norm();
        if (full) {
            set_vector_mask(0, ~0ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(red + d * 64, src + d * Q_CAP, static_cast<uint8_t>(full), 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(red + d * 64 + 32, src + d * Q_CAP, static_cast<uint8_t>(full), 1, 1, 8, Order_t::ONLY_VALUE);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(0, (1ull << full) - 1ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(extF + d * 16, red + d * 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(extF + d * 16 + 8, red + d * 64 + 32, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            }
        }
        if (rem) {
            set_vector_mask(0, (1ull << rem) - 1ull);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vcmin(tailF + d * 16, src + d * Q_CAP + full * 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                vcmax(tailF + d * 16 + 8, src + d * Q_CAP + full * 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
            }
        }
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        for (int d = 0; d < 3; ++d) {
            float lo = full ? extF[d * 16] : tailF[d * 16];
            float hi = full ? extF[d * 16 + 8] : tailF[d * 16 + 8];
            if (full && rem) {
                if (tailF[d * 16] < lo || !(lo <= lo)) lo = tailF[d * 16];
                if (tailF[d * 16 + 8] > hi || !(hi <= hi)) hi = tailF[d * 16 + 8];
            }
            outLo[d] = lo; outHi[d] = hi;
        }
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void RunBrickExactCold(
        __gm__ T *xGm, __gm__ int64_t *outGm, const RadiusTilingData &t, int nQ) {
        if (nQ <= 0) return;
        const int n = static_cast<int>(t.n);
        const int64_t totalM = t.m;
        const float r2 = t.r2;
        const bool ignoreSame = (t.ignore_same_index != 0u);

        auto *hits16 = UbPtr<int16_t>(offsetof(Stage2Area, plane1));
        auto *cnt16 = UbPtr<int16_t>(offsetof(Stage2Area, plane1) + Q_CAP * 16);
        set_mask_norm();
        set_vector_mask(~0ull, ~0ull);
        vector_dup(hits16, int16_t(-1), static_cast<uint8_t>((nQ * 8 + 127) >> 7), 1, 1, 8, 0);
        vector_dup(cnt16, int16_t(0), static_cast<uint8_t>((nQ + 127) >> 7), 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();

        const __ubuf__ float *qF = UbPtr<float>(offsetof(Bufs, yf));
        const __ubuf__ int32_t *qIdx = UbPtr<int32_t>(offsetof(Bufs, qIdx32));
        constexpr int CHUNK_X = 256;
        const uint32_t xRawOff = static_cast<uint32_t>(offsetof(Stage2Area, plane2));
        auto *xF = UbPtr<float>(offsetof(Stage2Area, plane2) + 8192);
        auto *outQ = UbPtr<int64_t>(offsetof(Stage2Area, outBuf));
        auto *outJ = UbPtr<int64_t>(offsetof(Stage2Area, outBuf) + OUT_ROW_BYTES);

        for (int pos = 0; pos < n; pos += CHUNK_X) {
            const int cn = MinInt(CHUNK_X, n - pos);
            Fence<HardEvent::V_MTE2>();
            FetchRaw(xRawOff, xGm, pos, cn, n);
            Fence<HardEvent::MTE2_V>();
            set_mask_norm();
            set_vector_mask(0, ~0ull);
            if constexpr (IS_HALF) {
                vconv_f162f32(xF, UbPtr<half>(xRawOff), static_cast<uint8_t>((3 * cn + 63) >> 6), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
            } else {
                copy_ubuf_to_ubuf(xF, UbPtr<float>(xRawOff), 0, 1, static_cast<uint16_t>((3 * cn + 7) >> 3), 0, 0);
                pipe_barrier(PIPE_V);
            }
            Fence<HardEvent::V_S>();
            for (int q = 0; q < nQ; ++q) {
                int c = static_cast<int>(cnt16[q]);
                if (c >= 8) continue;
                const int qi = qIdx[q];
                const float y0 = qF[q], y1 = qF[Q_CAP + q], y2 = qF[2 * Q_CAP + q];
                for (int j = 0; j < cn; ++j) {
                    const int gj = pos + j;
                    if (ignoreSame && gj == qi) continue;
                    {
#pragma clang fp contract(off)
                        const float dx = xF[3 * j] - y0;
                        const float dy = xF[3 * j + 1] - y1;
                        const float dz = xF[3 * j + 2] - y2;
                        const float d2 = (dx * dx + dy * dy) + dz * dz;
                        if (d2 <= r2) {
                            hits16[q * 8 + c] = static_cast<int16_t>(gj);
                            if (++c == 8) break;
                        }
                    }
                }
                cnt16[q] = static_cast<int16_t>(c);
            }
            Fence<HardEvent::S_V>();
        }

        const uint16_t gmGap = static_cast<uint16_t>((totalM - 1) * 2);
        for (int q0 = 0; q0 < nQ; q0 += Z_OUT_CAP) {
            const int take = MinInt(Z_OUT_CAP, nQ - q0);
            for (int i = 0; i < take; ++i) {
                const int q = q0 + i;
                const int64_t gq = static_cast<int64_t>(qIdx[q]);
                for (int s = 0; s < 8; ++s) {
                    const int16_t hv = hits16[q * 8 + s];
                    outQ[i * 8 + s] = (hv >= 0) ? gq : -1;
                    outJ[i * 8 + s] = (hv >= 0) ? static_cast<int64_t>(hv) : -1;
                }
            }
            Fence<HardEvent::S_MTE3>();
            for (int i = 0; i < take; ++i) {
                const int64_t gq = static_cast<int64_t>(qIdx[q0 + i]);
                copy_ubuf_to_gm(outGm + gq * 8, outQ + i * 8, 0, 2, 2, OUT_SRC_GAP, gmGap);
            }
            Fence<HardEvent::MTE3_S>();
        }
    }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void ExtractZCand(
        __ubuf__ uint16_t *xZM16, int nXPad) {
        set_mask_count();
        if constexpr (IS_HALF) {
            auto *xhU = UbPtr<uint16_t>(offsetof(Bufs, xStore));
            auto *zCU = UbPtr<uint16_t>(offsetof(Stage2Area, zCand));
            set_vector_mask(0, static_cast<uint64_t>(nXPad));
            vreducev2(zCU,               xhU,             xZM16, 1, 1, 0, 8, 0);
            vreducev2(zCU + Z_X_CAP,     xhU + X_CAP,     xZM16, 1, 1, 0, 8, 0);
            vreducev2(zCU + 2 * Z_X_CAP, xhU + 2 * X_CAP, xZM16, 1, 1, 0, 8, 0);
        } else {
            auto *xf32 = UbPtr<uint32_t>(offsetof(Bufs, xStore));
            auto *zC32 = UbPtr<uint32_t>(offsetof(Stage2Area, zCand));
            auto *xZM32 = reinterpret_cast<__ubuf__ uint32_t *>(xZM16);
            set_vector_mask(0, static_cast<uint64_t>(MaxInt(128, nXPad)));
            vreducev2(zC32,               xf32,             xZM32, 1, 1, 0, 8, 0);
            vreducev2(zC32 + Z_X_CAP,     xf32 + X_CAP,     xZM32, 1, 1, 0, 8, 0);
            vreducev2(zC32 + 2 * Z_X_CAP, xf32 + 2 * X_CAP, xZM32, 1, 1, 0, 8, 0);
            set_vector_mask(0, static_cast<uint64_t>(nXPad));
        }
        vreducev2(UbPtr<uint16_t>(offsetof(Stage2Area, zCandIdx16)),
                  UbPtr<uint16_t>(offsetof(Bufs, xIdx16)), xZM16, 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void FixSelfHitsCold(
        uint64_t nSelf, __ubuf__ int64_t *outQ64, __ubuf__ int64_t *outJ64) {
        const __ubuf__ uint16_t *nzS = UbPtr<uint16_t>(offsetof(Stage2Area, plane1));
        const __ubuf__ int16_t *hitsAccP = UbPtr<int16_t>(offsetof(Stage2Area, hitsAcc));
        const __ubuf__ int32_t *qGlobAcc = UbPtr<int32_t>(offsetof(Stage2Area, qGlobAcc32));
        for (uint64_t si = 0; si < nSelf; ++si) {
            const int idx = static_cast<int>(nzS[si]);
            const int q = idx >> 3;
            const int s = idx & 7;
            const int base = q * 8;
            for (int t = s; t < 7; ++t) {
                outQ64[base + t] = outQ64[base + t + 1];
                outJ64[base + t] = outJ64[base + t + 1];
            }
            const int16_t hv = hitsAccP[q * 16 + 8];
            const int64_t gq = static_cast<int64_t>(qGlobAcc[q]);
            outQ64[base + 7] = (hv >= 0) ? gq : -1;
            outJ64[base + 7] = (hv >= 0) ? static_cast<int64_t>(hv) : -1;
        }
        Fence<HardEvent::S_MTE3>();
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void WriteEmptyBrickCold(
        __gm__ int64_t *outGm, int64_t totalM, int nQ) {
        uint32_t outState = 0u;
        for (int q0 = 0; q0 < nQ; q0 += SUB_Q_CAP) {
            const int take = MinInt(SUB_Q_CAP, nQ - q0);
            copy_ubuf_to_ubuf(UbPtr<int32_t>(offsetof(Stage2Area, qSubGlobal32)),
                              UbPtr<int32_t>(offsetof(Bufs, qIdx32)) + q0,
                              0, 1, static_cast<uint16_t>((take + 7) >> 3), 0, 0);
            Fence<HardEvent::V_S>();
            WriteEmptySubcell(outGm, totalM, take, outState);
        }
        DrainOut(outState);
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void MaskSmallZXCold(
        int nZX) {
        auto *tmpM16 = UbPtr<uint16_t>(offsetof(Stage2Area, plane2));
        auto *zXY16 = UbPtr<uint16_t>(offsetof(Stage2Area, zXY));
        for (int w = 0; w < 8; ++w) tmpM16[w] = 0u;
        MarkValidBits(tmpM16, 0, nZX);
        Fence<HardEvent::S_V>();
        set_mask_norm();
        set_vector_mask(0, 0xFFull);
        for (int ixy = 0; ixy < 6; ++ixy) {
            vand(zXY16 + ixy * 64, zXY16 + ixy * 64, tmpM16, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void FlushZOut(
        __gm__ int64_t *outGm, int64_t totalM, int nAcc, uint32_t &outState,
        __ubuf__ uint16_t *nextXZM16 = nullptr, int nXPad = 0) {
        if (nAcc <= 0) return;
        pipe_barrier(PIPE_V); // ensure final subcell's copy_ubuf_to_ubuf into hitsAcc completed
        auto *hitsAccP = UbPtr<int16_t>(offsetof(Stage2Area, hitsAcc));
        auto *qGlobAcc = UbPtr<int32_t>(offsetof(Stage2Area, qGlobAcc32));
        const int nAccA8 = (nAcc + 7) & ~7;
        const int totalSlots = nAcc * 8;
        const uint8_t rep32 = static_cast<uint8_t>((totalSlots + 63) >> 6);
        const uint8_t rep64 = static_cast<uint8_t>((totalSlots + 31) >> 5);

        auto *j16Comp = UbPtr<int16_t>(offsetof(Stage2Area, plane0));
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(nAcc * 16));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(j16Comp),
                  reinterpret_cast<__ubuf__ uint16_t *>(hitsAccP),
                  UbPtr<uint16_t>(offsetof(Stage2Area, kMask8)), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);

        auto *tmpF = UbPtr<float>(offsetof(Stage2Area, plane1));
        auto *negM32 = UbPtr<int32_t>(offsetof(Stage2Area, plane1));
        auto *j32 = UbPtr<int32_t>(offsetof(Stage2Area, plane2) + 256); // 256 mod 512: 0-conflict vs tmpF, negM32, outJ64!
        auto *q32 = UbPtr<int32_t>(offsetof(Stage2Area, plane0) + 4096);
        auto *diff32 = UbPtr<int32_t>(offsetof(Stage2Area, plane0) + 12288);
        auto *maskMaybeP = UbPtr<uint8_t>(offsetof(Stage2Area, maskMaybe));

        set_vector_mask(0, ~0ull);
        vconv_s162f32(tmpF, j16Comp, rep32, 1, 1, 8, 4);
        set_vector_mask(~0ull, ~0ull);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(q32),
              reinterpret_cast<__ubuf__ uint32_t *>(qGlobAcc),
              1, 8, static_cast<uint8_t>(nAccA8 >> 3));
        pipe_barrier(PIPE_V);
        set_vector_mask(0, ~0ull);
        vconv_f322s32a(j32, tmpF, rep32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Speculative nSelf==0 fast path: overlap vmins + vor + 2x vconv_s322s64 with ignore_same detect!
        vsub(diff32, j32, q32, rep32, 1, 1, 1, 8, 8, 8);
        vmins(negM32, j32, int32_t(0), rep32, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_eq(maskMaybeP, diff32, int32_t(0), rep32, 1, 1, 8, 8);
        set_vector_mask(~0ull, ~0ull);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(q32),
            reinterpret_cast<__ubuf__ uint16_t *>(q32),
            reinterpret_cast<__ubuf__ uint16_t *>(negM32), rep32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        const int slot = static_cast<int>(outState & 1u);
        const uint32_t busyBit = 1u << (slot + 1);
        const int evId = slot ? EVENT_ID3 : EVENT_ID2;
        if (outState & busyBit) {
            wait_flag(PIPE_MTE3, PIPE_V, evId);
            outState &= ~busyBit;
        }
        auto *outQ64 = UbPtr<int64_t>(offsetof(Stage2Area, outBuf) + slot * (2u * OUT_ROW_BYTES));
        auto *outJ64 = outQ64 + Z_OUT_CAP * 8;
        set_vector_mask(0, 0xFFFFFFFFull);
        vconv_s322s64(outQ64, q32, rep64, 1, 1, 8, 4);
        vconv_s322s64(outJ64, j32, rep64, 1, 1, 8, 4);
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(totalSlots));
        vreducev2(UbPtr<uint16_t>(offsetof(Stage2Area, plane1)),
                  UbPtr<uint16_t>(offsetof(Stage2Area, seqFlush)),
                  UbPtr<uint16_t>(offsetof(Stage2Area, maskMaybe)), 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        const uint64_t nSelf = get_rsvd_cnt();
        const __ubuf__ uint64_t *qGlob64 = reinterpret_cast<const __ubuf__ uint64_t *>(qGlobAcc);
        uint64_t w0 = qGlob64[0], w1 = qGlob64[1];
        uint64_t m0 = qGlob64[2], m1 = qGlob64[3];
        if (nSelf > 0) {
            FixSelfHitsCold(nSelf, outQ64, outJ64);
        }
        set_flag(PIPE_V, PIPE_MTE3, evId);
        wait_flag(PIPE_V, PIPE_MTE3, evId);

        if (nextXZM16 != nullptr) {
            ExtractZCand(nextXZM16, nXPad);
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        }

        const uint16_t gmGap = static_cast<uint16_t>((totalM - 1) * 2);
        const int nW = nAcc >> 1; // nAcc is a multiple of 8 -> nW >= 4
        #pragma clang loop unroll(disable)
        for (int i = 0; i < nAcc; i += 4) {
            const int wi = (i >> 1) + 4;
            uint64_t n0 = 0, n1 = 0;
            if (wi < nW) {
                n0 = qGlob64[wi];
                n1 = qGlob64[wi + 1];
            }
            const int64_t g0 = static_cast<int32_t>(w0);
            const int64_t g1 = static_cast<int32_t>(w0 >> 32);
            const int64_t g2 = static_cast<int32_t>(w1);
            const int64_t g3 = static_cast<int32_t>(w1 >> 32);
            if (g0 >= 0) copy_ubuf_to_gm(outGm + g0 * 8, outQ64 + (i + 0) * 8, 0, 2, 2, OUT_SRC_GAP, gmGap);
            if (g1 >= 0) copy_ubuf_to_gm(outGm + g1 * 8, outQ64 + (i + 1) * 8, 0, 2, 2, OUT_SRC_GAP, gmGap);
            if (g2 >= 0) copy_ubuf_to_gm(outGm + g2 * 8, outQ64 + (i + 2) * 8, 0, 2, 2, OUT_SRC_GAP, gmGap);
            if (g3 >= 0) copy_ubuf_to_gm(outGm + g3 * 8, outQ64 + (i + 3) * 8, 0, 2, 2, OUT_SRC_GAP, gmGap);
            w0 = m0; w1 = m1;
            m0 = n0; m1 = n1;
        }
        set_flag(PIPE_MTE3, PIPE_V, evId);
        outState = (outState | busyBit) ^ 1u;
    }

    // Pure PIPE_V 3-plane 64-lane EXACT FP32 zero-conflict scoring with long-repeat col-outer vsub!
    // For IS_HALF, pipelines xSubH->xSubF cast right into vbrcb's barrier!
    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void ScoreSubcellExactF32(
        float r2, int qOff, int nOut, int nxCur, int accPos) {
        const int nxPad64 = (nxCur + 63) & ~63;
        const int maskBytes = (nxPad64 <= 256) ? 32 : 64;
        const int rawRowU16 = maskBytes >> 1;
        const int tileWMax = (nxPad64 <= 256) ? nxPad64 : 256;
        const int qWave = (tileWMax <= 192) ? 32 : 24;

        auto *xfP = UbPtr<float>(offsetof(Stage2Area, xSubF));
        auto *p0 = UbPtr<float>(offsetof(Stage2Area, plane0));
        auto *p1 = UbPtr<float>(offsetof(Stage2Area, plane1));
        auto *p2 = UbPtr<float>(offsetof(Stage2Area, plane2));
        auto *yb0 = UbPtr<float>(offsetof(Stage2Area, yb0));
        auto *yb1 = UbPtr<float>(offsetof(Stage2Area, yb1));
        auto *yb2 = UbPtr<float>(offsetof(Stage2Area, yb2));
        auto *ySrcP = UbPtr<float>(offsetof(Stage2Area, yfSub)) + qOff;
        auto *allSureP = UbPtr<uint8_t>(offsetof(Stage2Area, allSure));
        auto *pack16P = UbPtr<int16_t>(offsetof(Stage2Area, plane1));
        auto *pack16U = UbPtr<uint16_t>(offsetof(Stage2Area, plane1));
        const int packStride16 = MaxInt(16, (nxCur + 15) & ~15);
        int batchCap = (PLANE_F * 2) / packStride16;
        if (batchCap > nOut) batchCap = nOut;

        set_mask_norm();
        for (int w0 = 0; w0 < nOut; w0 += qWave) {
            const int rows = MinInt(qWave, nOut - w0);
            const uint8_t brcRep = static_cast<uint8_t>((rows + 7) >> 3);
            auto *ys32 = reinterpret_cast<__ubuf__ uint32_t *>(ySrcP + w0);
            if constexpr (IS_HALF) {
                if (w0 == 0 && qOff == 0) {
                    auto *xhP = UbPtr<half>(offsetof(Stage2Area, xSubH));
                    const uint8_t repX = static_cast<uint8_t>(nxPad64 >> 6);
                    set_vector_mask(0, ~0ull);
                    vconv_f162f32(xfP + XSUB_OFF0, xhP,                 repX, 1, 1, 8, 4);
                    vconv_f162f32(xfP + XSUB_OFF1, xhP + SUB_X_CAP,     repX, 1, 1, 8, 4);
                    vconv_f162f32(xfP + XSUB_OFF2, xhP + 2 * SUB_X_CAP, repX, 1, 1, 8, 4);
                }
            }
            set_vector_mask(~0ull, ~0ull);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yb0), ys32,                 1, 8, brcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yb1), ys32 + SUB_Q_CAP,     1, 8, brcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(yb2), ys32 + 2 * SUB_Q_CAP, 1, 8, brcRep);
            pipe_barrier(PIPE_V);

            set_vector_mask(0, ~0ull);
            for (int pos = 0; pos < nxPad64; pos += 256) {
                const int W = MinInt(256, nxPad64 - pos);
                const uint8_t dstRep = static_cast<uint8_t>(W >> 3);
                const uint8_t chunks = static_cast<uint8_t>(W >> 6);
                const uint8_t reps = static_cast<uint8_t>((rows * W) >> 6);
                for (int col = 0; col < W; col += 64) {
                    vsub(p0 + col, xfP + XSUB_OFF0 + pos + col, yb0, rows, 1, 1, 0, dstRep, 0, 1);
                    vsub(p1 + col, xfP + XSUB_OFF1 + pos + col, yb1, rows, 1, 1, 0, dstRep, 0, 1);
                    vsub(p2 + col, xfP + XSUB_OFF2 + pos + col, yb2, rows, 1, 1, 0, dstRep, 0, 1);
                }
                pipe_barrier(PIPE_V);
                // Exact IEEE non-FMA d2 (0% bank conflict: p0@256 vs p1,p2@0; avoids vmla in-place stall).
                vmul(p0, p0, p0, reps, 1, 1, 1, 8, 8, 8);
                vmul(p1, p1, p1, reps, 1, 1, 1, 8, 8, 8);
                vmul(p2, p2, p2, reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(p0, p0, p1, reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(p0, p0, p2, reps, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);

                if (W == 256 && maskBytes == 32) {
                    vcmpvs_le(allSureP + w0 * 32, p0, r2, reps, 1, 1, 8, 8);
                } else if (maskBytes == 32) {
                    auto *rawP = UbPtr<uint8_t>(offsetof(Stage2Area, allSureRaw));
                    vcmpvs_le(rawP, p0, r2, reps, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    auto *tbl = UbPtr<uint32_t>(offsetof(Stage2Area, gatherRowOff)) + ((W >> 6) - 1) * (Q_STEP * 8);
                    auto *dst32 = reinterpret_cast<__ubuf__ uint32_t *>(allSureP + w0 * 32);
                    const uint32_t rawOff = static_cast<uint32_t>(offsetof(Stage2Area, allSureRaw));
                    const int fullG = rows >> 3, remG = rows & 7;
                    if (fullG) {
                        set_vector_mask(0, ~0ull);
                        vgather(dst32, tbl, rawOff, 8, static_cast<uint8_t>(fullG));
                    }
                    if (remG) {
                        set_vector_mask(0, (1ull << (remG * 8)) - 1ull);
                        vgather(dst32 + fullG * 64, tbl + fullG * 64, rawOff, 8, 1);
                    }
                    set_vector_mask(0, ~0ull);
                } else if (W == 256) {
                    auto *rawP = UbPtr<uint8_t>(offsetof(Stage2Area, allSureRaw));
                    vcmpvs_le(rawP, p0, r2, reps, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    copy_ubuf_to_ubuf(allSureP + w0 * 64 + (pos >> 3), rawP, 0, static_cast<uint16_t>(rows), 1, 0, 1);
                } else {
                    auto *rowBase = allSureP + w0 * maskBytes + (pos >> 3);
                    #pragma clang loop unroll(disable)
                    for (int r = 0; r < rows; ++r) {
                        vcmpvs_le(rowBase + r * maskBytes, p0 + r * W, r2, chunks, 1, 1, 8, 8);
                    }
                }
                if (w0 + qWave >= nOut && pos + 256 >= nxPad64) {
                    set_vector_mask(0, 0xFFFFull);
                    vector_dup(pack16P, int16_t(-1), static_cast<uint8_t>(batchCap), 1, 1,
                               static_cast<uint8_t>(packStride16 >> 4), 0);
                }
                pipe_barrier(PIPE_V);
            }
        }

        // Direct uint16 vreducev2 hit extract into hitsAcc[accPos * 16] (ZERO V<->S!).
        auto *xIdx16U = UbPtr<uint16_t>(offsetof(Stage2Area, xSubGlobal16));
        auto *all16U = UbPtr<uint16_t>(offsetof(Stage2Area, allSure));
        auto *hitsAccP = UbPtr<int16_t>(offsetof(Stage2Area, hitsAcc)) + accPos * 16;

        for (int r0 = 0; r0 < nOut; r0 += batchCap) {
            const int bRows = MinInt(batchCap, nOut - r0);
            if (r0 > 0) {
                set_mask_norm();
                set_vector_mask(0, 0xFFFFull);
                vector_dup(pack16P, int16_t(-1), static_cast<uint8_t>(bRows), 1, 1,
                           static_cast<uint8_t>(packStride16 >> 4), 0);
                pipe_barrier(PIPE_V);
            }
            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(nxCur));
            int j = 0;
            #pragma clang loop unroll(disable)
            for (; j + 4 <= bRows; j += 4) {
                vreducev2(pack16U + (j + 0) * packStride16, xIdx16U, all16U + (r0 + j + 0) * rawRowU16, 1, 1, 0, 8, 0);
                vreducev2(pack16U + (j + 1) * packStride16, xIdx16U, all16U + (r0 + j + 1) * rawRowU16, 1, 1, 0, 8, 0);
                vreducev2(pack16U + (j + 2) * packStride16, xIdx16U, all16U + (r0 + j + 2) * rawRowU16, 1, 1, 0, 8, 0);
                vreducev2(pack16U + (j + 3) * packStride16, xIdx16U, all16U + (r0 + j + 3) * rawRowU16, 1, 1, 0, 8, 0);
            }
            #pragma clang loop unroll(disable)
            for (; j < bRows; ++j) {
                vreducev2(pack16U + j * packStride16, xIdx16U, all16U + (r0 + j) * rawRowU16, 1, 1, 0, 8, 0);
            }
            set_mask_norm();
            pipe_barrier(PIPE_V);
            copy_ubuf_to_ubuf(hitsAccP + r0 * 16, pack16P, 0, static_cast<uint16_t>(bRows),
                              1, static_cast<uint16_t>((packStride16 - 16) >> 4), 0);
            if (r0 + batchCap < nOut) pipe_barrier(PIPE_V);
        }
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void WriteEmptySubcell(
        __gm__ int64_t *outGm, int64_t totalM, int nSubQ, uint32_t &outState, uint32_t qGlobOff = offsetof(Stage2Area, qSubGlobal32)) {
        const int slot = static_cast<int>(outState & 1u);
        const uint32_t busyBit = 1u << (slot + 1);
        const int evId = slot ? EVENT_ID3 : EVENT_ID2;
        if (outState & busyBit) { wait_flag(PIPE_MTE3, PIPE_V, evId); outState &= ~busyBit; }
        auto *outQ64 = UbPtr<int64_t>(offsetof(Stage2Area, outBuf) + slot * (2u * OUT_ROW_BYTES));
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        vector_dup(reinterpret_cast<__ubuf__ int32_t *>(outQ64), int32_t(-1), 2, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, evId);
        wait_flag(PIPE_V, PIPE_MTE3, evId);
        const uint16_t gmGap = static_cast<uint16_t>((totalM - 1) * 2);
        const __ubuf__ int32_t *qGlob = UbPtr<int32_t>(qGlobOff);
        for (int i = 0; i < nSubQ; ++i) {
            const int64_t gq = static_cast<int64_t>(qGlob[i]);
            copy_ubuf_to_gm(outGm + gq * 8, outQ64, 0, 2, 2, 0, gmGap);
        }
        set_flag(PIPE_MTE3, PIPE_V, evId);
        outState = (outState | busyBit) ^ 1u;
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void WriteEmptyMaskedCold(
        __gm__ int64_t *outGm, int64_t totalM, int nSubQ, int nQSafe, __ubuf__ uint32_t *cm32, uint32_t &outState) {
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(nQSafe));
        vreducev2(UbPtr<uint32_t>(offsetof(Stage2Area, qSubGlobal32)),
                  UbPtr<uint32_t>(offsetof(Bufs, qIdx32)), cm32, 1, 1, 0, 8, 0);
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        WriteEmptySubcell(outGm, totalM, nSubQ, outState);
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void WriteEmptyAccCold(
        __gm__ int64_t *outGm, int64_t totalM, int nSubQ, int nSubQPad, int zAcc, uint32_t &outState) {
        WriteEmptySubcell(outGm, totalM, nSubQ, outState,
                          static_cast<uint32_t>(offsetof(Stage2Area, qGlobAcc32) + zAcc * 4));
        auto *qAccP = UbPtr<int32_t>(offsetof(Stage2Area, qGlobAcc32)) + zAcc;
        for (int k = 0; k < nSubQPad; ++k) qAccP[k] = int32_t(-100000);
        Fence<HardEvent::S_V>();
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void MidSlabFlushCold(
        __gm__ int64_t *outGm, int64_t totalM, int &zAcc, uint32_t &outState) {
        FlushZOut(outGm, totalM, zAcc, outState);
        Fence<HardEvent::S_V>();
        auto *qAccBase = UbPtr<int32_t>(offsetof(Stage2Area, qGlobAcc32));
        set_mask_norm();
        set_vector_mask(0, ~0ull);
        if constexpr (IS_HALF) {
            vector_dup(qAccBase, int32_t(-100000), 3, 1, 1, 8, 0);
        } else {
            vector_dup(qAccBase, int32_t(-100000), 2, 1, 1, 8, 0);
            set_vector_mask(0, 0xFFFFFFFFull);
            vector_dup(qAccBase + 128, int32_t(-100000), 1, 1, 1, 8, 0);
        }
        pipe_barrier(PIPE_V);
        zAcc = 0;
    }

    static __aicore__ inline void DrainOut(uint32_t &outState) {
        if (outState & 2u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); outState &= ~2u; }
        if (outState & 4u) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); outState &= ~4u; }
    }

    __attribute__((noinline, section(".text.radius_pull_fp16"))) static __aicore__ void ScoreBrick(
        __gm__ T *xGm, __gm__ int64_t *outGm, const RadiusTilingData &t, int nQPad) {
        if (nQPad <= 0) return;

        auto *vY16 = UbPtr<uint16_t>(offsetof(Bufs, validYBits));
        auto *vY32 = UbPtr<uint32_t>(offsetof(Bufs, validYBits));
        auto *qIdx16U = UbPtr<uint16_t>(QIDX16_S1_OFF);
        const int nQMask = MaxInt(128, nQPad);
        Fence<HardEvent::S_V>();
        set_mask_count();
        set_vector_mask(0, static_cast<uint64_t>(nQMask));
        vreducev2(UbPtr<uint16_t>(S1_SCRATCH_OFF), qIdx16U, vY16, 1, 1, 0, 8, 0);
        if constexpr (IS_HALF) {
            auto *yhU = UbPtr<uint16_t>(YH_S1_OFF);
            auto *tmpU = UbPtr<uint16_t>(S1_SCRATCH_OFF + 2048);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) vreducev2(tmpU + d * Q_CAP, yhU + d * Q_CAP, vY16, 1, 1, 0, 8, 0);
        } else {
            auto *yfU = UbPtr<uint32_t>(offsetof(Bufs, yf));
            auto *tmpU = UbPtr<uint32_t>(S1_SCRATCH_OFF + 2048);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) {
                vreducev2(tmpU + d * Q_CAP, yfU + d * Q_CAP, vY32, 1, 1, 0, 8, 0);
                pipe_barrier(PIPE_V);
            }
        }
        set_mask_norm();
        pipe_barrier(PIPE_V);
        Fence<HardEvent::V_S>();
        const int nQ = static_cast<int>(get_rsvd_cnt());
        if (nQ <= 0) return;

        const uint8_t repQF = static_cast<uint8_t>((nQ + 63) >> 6);
        auto *qTmpF = UbPtr<float>(S1_SCRATCH_OFF + 12288);
        set_vector_mask(0, ~0ull);
        vconv_s162f32(qTmpF, UbPtr<int16_t>(S1_SCRATCH_OFF), repQF, 1, 1, 8, 4);
        if constexpr (IS_HALF) {
            auto *yf = UbPtr<float>(offsetof(Bufs, yf));
            auto *tmpH = UbPtr<half>(S1_SCRATCH_OFF + 2048);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) vconv_f162f32(yf + d * Q_CAP, tmpH + d * Q_CAP, repQF, 1, 1, 8, 4);
        } else {
            const uint16_t qBlks32 = static_cast<uint16_t>((nQ + 7) >> 3);
            auto *yfU = UbPtr<uint32_t>(offsetof(Bufs, yf));
            auto *tmpU = UbPtr<uint32_t>(S1_SCRATCH_OFF + 2048);
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 3; ++d) copy_ubuf_to_ubuf(yfU + d * Q_CAP, tmpU + d * Q_CAP, 0, 1, qBlks32, 0, 0);
        }
        pipe_barrier(PIPE_V);
        vconv_f322s32a(UbPtr<int32_t>(offsetof(Bufs, qIdx32)), qTmpF, repQF, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        float bLo[3], bHi[3];
        ComputeMinMax3F(nQ, bLo, bHi);
        bool okGeom = true;
        for (int d = 0; d < 3; ++d) {
            if (!(bLo[d] <= bHi[d])) okGeom = false;
            if constexpr (IS_HALF) {
                if (AbsF(bLo[d]) + t.r > 60000.0f || AbsF(bHi[d]) + t.r > 60000.0f) okGeom = false;
            }
        }
        if (!okGeom) {
            RunBrickExactCold(xGm, outGm, t, nQ);
            return;
        }

        float xLoF[3], xHiF[3];
        bool useXLo[3], useXHi[3];
        for (int d = 0; d < 3; ++d) {
            const float pad = 0.0002f + (AbsF(bLo[d]) + AbsF(bHi[d]) + t.r) * 0.00002f;
            const float xl = (bLo[d] - t.r) - pad, xh = (bHi[d] + t.r) + pad;
            if constexpr (IS_HALF) {
                const float xlSafe = xl - (AbsF(xl) * 0.0008f + 2e-4f);
                const float xhSafe = xh + (AbsF(xh) * 0.0008f + 2e-4f);
                useXLo[d] = (xlSafe > -65000.0f);
                useXHi[d] = (xhSafe < 65000.0f);
                xLoF[d] = xlSafe;
                xHiF[d] = xhSafe;
            } else {
                useXLo[d] = true;
                useXHi[d] = true;
                xLoF[d] = xl;
                xHiF[d] = xh;
            }
        }

        const int n = static_cast<int>(t.n);
        bool bankBusy[2] = {false, false};
        IssueFetch(0, bankBusy, xGm, 0, MinInt(TILE_S, n), n);
        BuildBoxTemplates(xLoF, xHiF, useXLo, useXHi);

        int nXPad = 0;
        bool xOverflow = false;
        auto *vX16 = UbPtr<uint16_t>(offsetof(Bufs, validXBits));

        int slot = 0;
        for (int pos = 0; pos < n; pos += TILE_S, slot ^= 1) {
            const int cn = MinInt(TILE_S, n - pos), nextPos = pos + cn;
            if (nextPos < n) IssueFetch(slot ^ 1, bankBusy, xGm, nextPos, MinInt(TILE_S, n - nextPos), n);
            wait_flag(PIPE_MTE2, PIPE_V, slot ? EVENT_ID2 : EVENT_ID1);
            if (!xOverflow) {
                const int cnt = FilterBoxAoS(slot, cn, false);
                if (cnt > 0) {
                    const int nextPad = (nXPad + cnt + 15) & ~15;
                    if (nextPad > X_CAP) {
                        xOverflow = true;
                    } else {
                        AppendSurvivors(slot, pos, cnt, nXPad,
                                        offsetof(Bufs, xStore), X_CAP, offsetof(Bufs, xIdx16));
                        MarkValidBits(vX16, nXPad, cnt);
                        nXPad = nextPad;
                    }
                }
            }
            ReleaseBank(slot, bankBusy);
        }
        DrainBanks(bankBusy);

        if (xOverflow) {
            RunBrickExactCold(xGm, outGm, t, nQ);
            return;
        }
        if (nXPad == 0) {
            WriteEmptyBrickCold(outGm, t.m, nQ);
            return;
        }

        // === STAGE 2: Private UB 2-level Z-slab -> 2x3x4=24 Subcells in EXACT FP32 ===
        float mx = 0.5f * (bLo[0] + bHi[0]);
        const float ySpan = bHi[1] - bLo[1];
        float cy1 = bLo[1] + ySpan * (1.0f / 3.0f);
        float cy2 = bLo[1] + ySpan * (2.0f / 3.0f);
        const float zSpan = bHi[2] - bLo[2];
        float cz1 = bLo[2] + zSpan * 0.25f;
        float cz2 = bLo[2] + zSpan * 0.50f;
        float cz3 = bLo[2] + zSpan * 0.75f;
        const float rH = t.r * 1.0005f + 1e-4f;

        // Place validQB temporarily in zXY[0] (free until Z loop!).
        auto *validQB = UbPtr<uint16_t>(offsetof(Stage2Area, zXY));
        auto *validQB64 = reinterpret_cast<__ubuf__ uint64_t *>(validQB);
        for (int i = 0; i < 16; ++i) validQB64[i] = 0ull;
        MarkValidBits(validQB, 0, nQ);

        auto *go = UbPtr<int32_t>(offsetof(Stage2Area, gatherRowOff));
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 8; ++c) {
            go[0 * Q_STEP * 8 + c] = (c < 2) ? (c * 4) : 0;
            go[1 * Q_STEP * 8 + c] = (c < 4) ? (c * 4) : 0;
            go[2 * Q_STEP * 8 + c] = (c < 6) ? (c * 4) : 0;
        }
        auto *sf64 = UbPtr<uint64_t>(offsetof(Stage2Area, seqFlush));
        sf64[0] = 0x0003000200010000ULL; sf64[1] = 0x0007000600050004ULL;
        sf64[2] = 0x000B000A00090008ULL; sf64[3] = 0x000F000E000D000CULL;

        half hThr[12];
        if constexpr (IS_HALF) {
            auto *scF = UbPtr<float>(offsetof(Bufs, scalarF));
            auto *scH = UbPtr<half>(offsetof(Bufs, scalarH));
            const float maxCoord = MaxF(MaxF(AbsF(bLo[0]), AbsF(bHi[0])),
                                        MaxF(MaxF(AbsF(bLo[1]), AbsF(bHi[1])),
                                             MaxF(AbsF(bLo[2]), AbsF(bHi[2])))) + t.r;
            const float rHH = rH + maxCoord * 0.0006f + 2e-4f;
            scF[0] = mx + rHH;  scF[1] = mx - rHH;
            scF[2] = cy1 + rHH; scF[3] = cy1 - rHH;
            scF[4] = cy2 + rHH; scF[5] = cy2 - rHH;
            scF[6] = cz1 + rHH; scF[7] = cz1 - rHH;
            scF[8] = cz2 + rHH; scF[9] = cz2 - rHH;
            scF[10] = cz3 + rHH; scF[11] = cz3 - rHH;
            Fence<HardEvent::S_V>(); // fences validQB, go, sf64, scF, vX16
            set_mask_norm();
            set_vector_mask(0, 0xFFFull);
            vconv_f322f16r(scH, scF, 1, 1, 1, 4, 8);
        } else {
            Fence<HardEvent::S_V>(); // fences validQB, go, sf64, vX16
            set_mask_norm();
        }

        // Collapse gatherRowOff[0..2] + seqFlush + kMask8 into 5 parallel waves (down from 22 barriers!)
        auto *sf = UbPtr<int16_t>(offsetof(Stage2Area, seqFlush));
        auto *g0 = go + 0 * Q_STEP * 8;
        auto *g1 = go + 1 * Q_STEP * 8;
        auto *g2 = go + 2 * Q_STEP * 8;
        set_vector_mask(0, ~0ull);
        vector_dup(UbPtr<uint32_t>(offsetof(Stage2Area, kMask8)), 0x00FF00FFu, 2, 1, 1, 8, 0);
        set_vector_mask(0, 0xFFFFull);     vadds(sf + 16, sf, int16_t(16), 1, 1, 1, 8, 8);
        set_vector_mask(0, 0xFFull);
        vadds(g0 + 8, g0, int32_t(8),  1, 1, 1, 8, 8);
        vadds(g1 + 8, g1, int32_t(16), 1, 1, 1, 8, 8);
        vadds(g2 + 8, g2, int32_t(24), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0, 0xFFFFFFFFull); vadds(sf + 32, sf, int16_t(32), 1, 1, 1, 8, 8);
        set_vector_mask(0, 0xFFFFull);
        vadds(g0 + 16, g0, int32_t(16), 1, 1, 1, 8, 8);
        vadds(g1 + 16, g1, int32_t(32), 1, 1, 1, 8, 8);
        vadds(g2 + 16, g2, int32_t(48), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(0, ~0ull);         vadds(sf + 64, sf, int16_t(64), 1, 1, 1, 8, 8);
        set_vector_mask(0, 0xFFFFFFFFull);
        vadds(g0 + 32, g0, int32_t(32), 1, 1, 1, 8, 8);
        vadds(g1 + 32, g1, int32_t(64), 1, 1, 1, 8, 8);
        vadds(g2 + 32, g2, int32_t(96), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ull, ~0ull);     vadds(sf + 128, sf, int16_t(128), 1, 1, 1, 8, 8);
        set_vector_mask(0, ~0ull);
        vadds(g0 + 64, g0, int32_t(64),  1, 1, 1, 8, 8);
        vadds(g1 + 64, g1, int32_t(128), 1, 1, 1, 8, 8);
        vadds(g2 + 64, g2, int32_t(192), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        set_vector_mask(~0ull, ~0ull);     vadds(sf + 256, sf, int16_t(256), 2, 1, 1, 8, 8);
        set_vector_mask(0, ~0ull);
        vadds(g0 + 128, g0, int32_t(128), 2, 1, 1, 8, 8);
        vadds(g1 + 128, g1, int32_t(256), 2, 1, 1, 8, 8);
        vadds(g2 + 128, g2, int32_t(384), 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        if constexpr (IS_HALF) {
            Fence<HardEvent::V_S>(); // scH is already done from wave 1!
            auto *scH = UbPtr<half>(offsetof(Bufs, scalarH));
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 12; ++i) hThr[i] = scH[i];
        }

        auto *yf = UbPtr<float>(offsetof(Bufs, yf));
        const uint8_t repYQ = static_cast<uint8_t>((nQ + 63) >> 6);
        auto *yXY = UbPtr<uint8_t>(offsetof(Stage2Area, plane1));
        auto *yZ = UbPtr<uint8_t>(offsetof(Stage2Area, plane1) + 768);
        auto *yCellM = UbPtr<uint8_t>(offsetof(Stage2Area, yCellM));
        auto *xZ = UbPtr<uint8_t>(offsetof(Stage2Area, xZ));
        auto *zXY = UbPtr<uint8_t>(offsetof(Stage2Area, zXY));
        auto *tmpM = UbPtr<uint8_t>(offsetof(Stage2Area, plane2));
        auto *yXY16 = reinterpret_cast<__ubuf__ uint16_t *>(yXY);
        auto *yZ16 = reinterpret_cast<__ubuf__ uint16_t *>(yZ);
        auto *yCell16 = reinterpret_cast<__ubuf__ uint16_t *>(yCellM);
        auto *xZ16 = reinterpret_cast<__ubuf__ uint16_t *>(xZ);
        auto *zXY16 = reinterpret_cast<__ubuf__ uint16_t *>(zXY);
        auto *tmpM16 = reinterpret_cast<__ubuf__ uint16_t *>(tmpM);
        auto *xTmp = UbPtr<uint8_t>(offsetof(Stage2Area, plane0));
        auto *xTmp16 = reinterpret_cast<__ubuf__ uint16_t *>(xTmp);

        // Wave 1: all 6 query vcmpvs + ONLY 6 Z-axis reference vcmpvs + sf+512!
        set_vector_mask(~0ull, ~0ull);
        vadds(sf + 512, sf, int16_t(512), 4, 1, 1, 8, 8);
        set_vector_mask(0, ~0ull);
        vcmpvs_ge(tmpM + 0,   yf,             mx,  repYQ, 1, 1, 8, 8);
        vcmpvs_ge(tmpM + 256, yf + Q_CAP,     cy1, repYQ, 1, 1, 8, 8);
        vcmpvs_ge(tmpM + 384, yf + Q_CAP,     cy2, repYQ, 1, 1, 8, 8);
        vcmpvs_ge(yZ + 128,   yf + 2 * Q_CAP, cz1, repYQ, 1, 1, 8, 8);
        vcmpvs_ge(yZ + 256,   yf + 2 * Q_CAP, cz2, repYQ, 1, 1, 8, 8);
        vcmpvs_ge(yZ + 384,   yf + 2 * Q_CAP, cz3, repYQ, 1, 1, 8, 8);

        if constexpr (IS_HALF) {
            auto *xh = UbPtr<half>(offsetof(Bufs, xStore));
            const uint8_t repXH = static_cast<uint8_t>((nXPad + 127) >> 7);
            set_vector_mask(~0ull, ~0ull);
            vcmpvs_le(xZ + 0,     xh + 2 * X_CAP, hThr[6],  repXH, 1, 1, 8, 8);
            vcmpvs_ge(xZ + 256,   xh + 2 * X_CAP, hThr[7],  repXH, 1, 1, 8, 8);
            vcmpvs_le(xTmp + 0,   xh + 2 * X_CAP, hThr[8],  repXH, 1, 1, 8, 8);
            vcmpvs_ge(xZ + 512,   xh + 2 * X_CAP, hThr[9],  repXH, 1, 1, 8, 8);
            vcmpvs_le(xTmp + 256, xh + 2 * X_CAP, hThr[10], repXH, 1, 1, 8, 8);
            vcmpvs_ge(xZ + 768,   xh + 2 * X_CAP, hThr[11], repXH, 1, 1, 8, 8);
        } else {
            auto *xf = UbPtr<float>(offsetof(Bufs, xStore));
            const uint8_t repXQ = static_cast<uint8_t>((nXPad + 63) >> 6);
            vcmpvs_le(xZ + 0,     xf + 2 * X_CAP, cz1 + rH, repXQ, 1, 1, 8, 8);
            vcmpvs_ge(xZ + 256,   xf + 2 * X_CAP, cz1 - rH, repXQ, 1, 1, 8, 8);
            vcmpvs_le(xTmp + 0,   xf + 2 * X_CAP, cz2 + rH, repXQ, 1, 1, 8, 8);
            vcmpvs_ge(xZ + 512,   xf + 2 * X_CAP, cz2 - rH, repXQ, 1, 1, 8, 8);
            vcmpvs_le(xTmp + 256, xf + 2 * X_CAP, cz3 + rH, repXQ, 1, 1, 8, 8);
            vcmpvs_ge(xZ + 768,   xf + 2 * X_CAP, cz3 - rH, repXQ, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        // Wave 2: y-mask vnot + xZ middle-band vand + sf+1024!
        set_vector_mask(~0ull, ~0ull);
        vadds(sf + 1024, sf, int16_t(1024), IS_HALF ? 4 : 2, 1, 1, 8, 8);
        vand(xZ16 + 128, xZ16 + 128, xTmp16 + 0,   1, 1, 1, 1, 8, 8, 8);
        vand(xZ16 + 256, xZ16 + 256, xTmp16 + 128, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0, ~0ull);
        vnot(tmpM16 + 64,  tmpM16 + 0,   1, 1, 1, 8, 8);
        vnot(tmpM16 + 256, tmpM16 + 128, 1, 1, 1, 8, 8);
        vnot(tmpM16 + 320, tmpM16 + 192, 1, 1, 1, 8, 8);
        vnot(yZ16 + 0,     yZ16 + 64,    1, 1, 1, 8, 8);
        vnot(yCell16 + 0,  yZ16 + 128,   1, 1, 1, 8, 8);
        vnot(yCell16 + 64, yZ16 + 192,   1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 3: y1, yZ[0..3], valid-masked xZ[0..3]
        set_vector_mask(0, ~0ull);
        vand(tmpM16 + 320, tmpM16 + 128, tmpM16 + 320, 1, 1, 1, 1, 8, 8, 8);
        vand(yZ16 + 64,    yZ16 + 64,    yCell16 + 0,  1, 1, 1, 1, 8, 8, 8);
        vand(yZ16 + 128,   yZ16 + 128,   yCell16 + 64, 1, 1, 1, 1, 8, 8, 8);
        vand(yZ16 + 0,     yZ16 + 0,     validQB,      1, 1, 1, 1, 8, 8, 8);
        vand(yZ16 + 192,   yZ16 + 192,   validQB,      1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(~0ull, ~0ull);
        #pragma clang loop unroll(disable)
        for (int iz = 0; iz < 4; ++iz) {
            vand(xZ16 + iz * 128, xZ16 + iz * 128, vX16, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);

        // Wave 4: valid-mask yZ[1,2] + all 6 yXY masks
        set_vector_mask(0, ~0ull);
        vand(yZ16 + 64,   yZ16 + 64,   validQB,      1, 1, 1, 1, 8, 8, 8);
        vand(yZ16 + 128,  yZ16 + 128,  validQB,      1, 1, 1, 1, 8, 8, 8);
        vand(yXY16 + 0,   tmpM16 + 64, tmpM16 + 256, 1, 1, 1, 1, 8, 8, 8);
        vand(yXY16 + 64,  tmpM16 + 0,  tmpM16 + 256, 1, 1, 1, 1, 8, 8, 8);
        vand(yXY16 + 128, tmpM16 + 64, tmpM16 + 320, 1, 1, 1, 1, 8, 8, 8);
        vand(yXY16 + 192, tmpM16 + 0,  tmpM16 + 320, 1, 1, 1, 1, 8, 8, 8);
        vand(yXY16 + 256, tmpM16 + 64, tmpM16 + 192, 1, 1, 1, 1, 8, 8, 8);
        vand(yXY16 + 320, tmpM16 + 0,  tmpM16 + 192, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Wave 5: all 24 yCellM masks (96 B = 48 u16 each) + prefetch Z-slab 0 zCand[0..2]+zCandIdx16 in ONE burst!
        set_vector_mask(0, 0xFFFFFFFFFFFFull);
        #pragma clang loop unroll(disable)
        for (int iz = 0; iz < 4; ++iz) {
            #pragma clang loop unroll(disable)
            for (int ixy = 0; ixy < 6; ++ixy) {
                vand(yCell16 + (iz * 6 + ixy) * 48, yXY16 + ixy * 64, yZ16 + iz * 64, 1, 1, 1, 1, 8, 8, 8);
            }
        }
        // Overlap Z-slab 0 Level-1 extraction right into Wave 5's V_S fence!
        ExtractZCand(xZ16, nXPad);
        Fence<HardEvent::V_S>();
        const int nZX0 = static_cast<int>(get_rsvd_cnt());

        int cellNq[24];
        bool subOverflow = false;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 24; ++c) {
            const __ubuf__ uint64_t *m64 = reinterpret_cast<const __ubuf__ uint64_t *>(yCellM + c * 96);
            uint64_t a0 = m64[0], a1 = m64[1], a2 = m64[2], a3 = m64[3];
            uint64_t a4 = m64[4], a5 = m64[5], a6 = m64[6], a7 = m64[7];
            uint64_t a8 = m64[8], a9 = m64[9], a10 = m64[10], a11 = m64[11];
            const int cnt = static_cast<int>(bcnt1(a0) + bcnt1(a1) + bcnt1(a2) + bcnt1(a3)
                                           + bcnt1(a4) + bcnt1(a5) + bcnt1(a6) + bcnt1(a7)
                                           + bcnt1(a8) + bcnt1(a9) + bcnt1(a10) + bcnt1(a11));
            cellNq[c] = cnt;
            if (cnt > SUB_Q_CAP) subOverflow = true;
        }

        uint32_t outState = 0u;
        auto *yf32 = reinterpret_cast<__ubuf__ uint32_t *>(yf);
        auto *qIdx32U = UbPtr<uint32_t>(offsetof(Bufs, qIdx32));
        auto *xSubGlobU = UbPtr<uint16_t>(offsetof(Stage2Area, xSubGlobal16));
        auto *zCandIdx16U = UbPtr<uint16_t>(offsetof(Stage2Area, zCandIdx16));
        const int nQSafe = MaxInt(128, nQ);

        bool zPrefetched = false;
        #pragma clang loop unroll(disable)
        for (int iz = 0; iz < 4 && !subOverflow; ++iz) {
            int nZX;
            if (iz == 0) {
                nZX = nZX0;
            } else if (zPrefetched) {
                wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
                zPrefetched = false;
                nZX = static_cast<int>(get_rsvd_cnt());
            } else {
                ExtractZCand(xZ16 + iz * 128, nXPad);
                Fence<HardEvent::V_S>();
                nZX = static_cast<int>(get_rsvd_cnt());
            }
            if (nZX > Z_X_CAP) { subOverflow = true; break; }

            if (nZX > 0) {
                Fence<HardEvent::S_V>(); // fences previous FlushZOut PIPE_S reads of qGlobAcc32
                set_mask_norm();
                // Pre-fill qGlobAcc32 with -100000 (impossible for int16 j32 to match!) in parallel with zXY vcmpvs!
                auto *qAccBase = UbPtr<int32_t>(offsetof(Stage2Area, qGlobAcc32));
                set_vector_mask(0, ~0ull);
                if constexpr (IS_HALF) {
                    vector_dup(qAccBase, int32_t(-100000), 3, 1, 1, 8, 0);
                } else {
                    vector_dup(qAccBase, int32_t(-100000), 2, 1, 1, 8, 0);
                    set_vector_mask(0, 0xFFFFFFFFull);
                    vector_dup(qAccBase + 128, int32_t(-100000), 1, 1, 1, 8, 0);
                }
                if constexpr (IS_HALF) {
                    auto *zCH = UbPtr<half>(offsetof(Stage2Area, zCand));
                    const uint8_t repZH = static_cast<uint8_t>((nZX + 127) >> 7);
                    set_vector_mask(~0ull, ~0ull);
                    vcmpvs_le(xTmp + 0,   zCH,           hThr[0], repZH, 1, 1, 8, 8);
                    vcmpvs_ge(xTmp + 128, zCH,           hThr[1], repZH, 1, 1, 8, 8);
                    vcmpvs_le(xTmp + 256, zCH + Z_X_CAP, hThr[2], repZH, 1, 1, 8, 8);
                    vcmpvs_ge(xTmp + 384, zCH + Z_X_CAP, hThr[3], repZH, 1, 1, 8, 8);
                    vcmpvs_le(xTmp + 512, zCH + Z_X_CAP, hThr[4], repZH, 1, 1, 8, 8);
                    vcmpvs_ge(xTmp + 640, zCH + Z_X_CAP, hThr[5], repZH, 1, 1, 8, 8);
                } else {
                    auto *zCF = UbPtr<float>(offsetof(Stage2Area, zCand));
                    const uint8_t repZQ = static_cast<uint8_t>((nZX + 63) >> 6);
                    set_vector_mask(0, ~0ull);
                    vcmpvs_le(xTmp + 0,   zCF,           mx + rH,  repZQ, 1, 1, 8, 8);
                    vcmpvs_ge(xTmp + 128, zCF,           mx - rH,  repZQ, 1, 1, 8, 8);
                    vcmpvs_le(xTmp + 256, zCF + Z_X_CAP, cy1 + rH, repZQ, 1, 1, 8, 8);
                    vcmpvs_ge(xTmp + 384, zCF + Z_X_CAP, cy1 - rH, repZQ, 1, 1, 8, 8);
                    vcmpvs_le(xTmp + 512, zCF + Z_X_CAP, cy2 + rH, repZQ, 1, 1, 8, 8);
                    vcmpvs_ge(xTmp + 640, zCF + Z_X_CAP, cy2 - rH, repZQ, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0, ~0ull);
                vand(xTmp16 + 192, xTmp16 + 192, xTmp16 + 256, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vand(zXY16 + 0,   xTmp16 + 0,  xTmp16 + 128, 1, 1, 1, 1, 8, 8, 8);
                vand(zXY16 + 64,  xTmp16 + 64, xTmp16 + 128, 1, 1, 1, 1, 8, 8, 8);
                vand(zXY16 + 128, xTmp16 + 0,  xTmp16 + 192, 1, 1, 1, 1, 8, 8, 8);
                vand(zXY16 + 192, xTmp16 + 64, xTmp16 + 192, 1, 1, 1, 1, 8, 8, 8);
                vand(zXY16 + 256, xTmp16 + 0,  xTmp16 + 320, 1, 1, 1, 1, 8, 8, 8);
                vand(zXY16 + 320, xTmp16 + 64, xTmp16 + 320, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if constexpr (!IS_HALF) {
                    if (nZX < 128) MaskSmallZXCold(nZX);
                }
            }

            int zAcc = 0;
            const int nZXSafe = MaxInt(128, nZX);
            auto *qAccBaseU = UbPtr<uint32_t>(offsetof(Stage2Area, qGlobAcc32));
            #pragma clang loop unroll(disable)
            for (int ixy = 0; ixy < 6 && !subOverflow; ++ixy) {
                const int nSubQ = cellNq[iz * 6 + ixy];
                if (nSubQ == 0) continue;

                auto *cm32 = reinterpret_cast<__ubuf__ uint32_t *>(yCell16 + (iz * 6 + ixy) * 48);
                if (nZX == 0) {
                    WriteEmptyMaskedCold(outGm, t.m, nSubQ, nQSafe, cm32, outState);
                    continue;
                }

                const int nSubQPad = (nSubQ + 7) & ~7;
                if (zAcc + nSubQPad > Z_OUT_CAP) {
                    MidSlabFlushCold(outGm, t.m, zAcc, outState);
                }

                // Direct vreducev2 into qGlobAcc32 + zAcc (ZERO copy, ZERO tail pad!) + xSubGlobal16!
                auto *yfSub32 = UbPtr<uint32_t>(offsetof(Stage2Area, yfSub));
                auto *zXYM16 = zXY16 + ixy * 64;
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(nQSafe));
                vreducev2(qAccBaseU + zAcc,        qIdx32U,          cm32, 1, 1, 0, 8, 0);
                vreducev2(yfSub32,                 yf32,             cm32, 1, 1, 0, 8, 0);
                vreducev2(yfSub32 + SUB_Q_CAP,     yf32 + Q_CAP,     cm32, 1, 1, 0, 8, 0);
                vreducev2(yfSub32 + 2 * SUB_Q_CAP, yf32 + 2 * Q_CAP, cm32, 1, 1, 0, 8, 0);
                set_vector_mask(0, static_cast<uint64_t>(nZX));
                vreducev2(xSubGlobU, zCandIdx16U, zXYM16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                const int nSubX = static_cast<int>(get_rsvd_cnt());
                if (nSubX == 0) {
                    WriteEmptyAccCold(outGm, t.m, nSubQ, nSubQPad, zAcc, outState);
                    continue;
                }
                if (nSubX > SUB_X_CAP) { subOverflow = true; break; }

                if constexpr (IS_HALF) {
                    auto *zCU = UbPtr<uint16_t>(offsetof(Stage2Area, zCand));
                    auto *xSubU = UbPtr<uint16_t>(offsetof(Stage2Area, xSubH));
                    set_mask_count();
                    set_vector_mask(0, static_cast<uint64_t>(nZX));
                    vreducev2(xSubU,                 zCU,               zXYM16, 1, 1, 0, 8, 0);
                    vreducev2(xSubU + SUB_X_CAP,     zCU + Z_X_CAP,     zXYM16, 1, 1, 0, 8, 0);
                    vreducev2(xSubU + 2 * SUB_X_CAP, zCU + 2 * Z_X_CAP, zXYM16, 1, 1, 0, 8, 0);
                    set_mask_norm();
                    pipe_barrier(PIPE_V);
                } else {
                    auto *zC32 = UbPtr<uint32_t>(offsetof(Stage2Area, zCand));
                    auto *xSub32 = UbPtr<uint32_t>(offsetof(Stage2Area, xSubF));
                    auto *zXYM32 = reinterpret_cast<__ubuf__ uint32_t *>(zXYM16);
                    set_mask_count();
                    set_vector_mask(0, static_cast<uint64_t>(nZXSafe));
                    vreducev2(xSub32 + XSUB_OFF0, zC32,               zXYM32, 1, 1, 0, 8, 0);
                    vreducev2(xSub32 + XSUB_OFF1, zC32 + Z_X_CAP,     zXYM32, 1, 1, 0, 8, 0);
                    vreducev2(xSub32 + XSUB_OFF2, zC32 + 2 * Z_X_CAP, zXYM32, 1, 1, 0, 8, 0);
                    set_mask_norm();
                    pipe_barrier(PIPE_V);
                }

                for (int qOff = 0; qOff < nSubQ; qOff += Q_STEP) {
                    const int nOut = MinInt(Q_STEP, nSubQ - qOff);
                    ScoreSubcellExactF32(t.r2, qOff, nOut, nSubX, zAcc + qOff);
                }
                zAcc += nSubQPad;
            }
            if (zAcc > 0) {
                __ubuf__ uint16_t *nextZM = (iz < 3 && !subOverflow) ? (xZ16 + (iz + 1) * 128) : nullptr;
                FlushZOut(outGm, t.m, zAcc, outState, nextZM, nXPad);
                if (nextZM != nullptr) zPrefetched = true;
            }
        }
        if (zPrefetched) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        }
        DrainOut(outState);

        if (subOverflow) {
            RunBrickExactCold(xGm, outGm, t, nQ);
        }
    }

    __attribute__((noinline, section(".radius_pull_fp16_cold"))) static __aicore__ void RunBrickFullCold(
        __gm__ T *xGm, __gm__ T *yGm, __gm__ int64_t *outGm, const RadiusTilingData &t,
        const float qLoF[3], const float qHiF[3], const bool useQLo[3], const bool useQHi[3],
        int startTile) {
        const int m = static_cast<int>(t.m);
        const int numTiles = (m + TILE_S - 1) / TILE_S;
        const int core = GetBlockIdx();
        float qLoCut[3], qHiCut[3];
        if constexpr (IS_HALF) {
            auto *scF = UbPtr<float>(offsetof(Bufs, scalarF));
            auto *scH = UbPtr<half>(offsetof(Bufs, scalarH));
            for (int d = 0; d < 3; ++d) {
                scF[d] = useQLo[d] ? qLoF[d] : 0.0f;
                scF[3 + d] = useQHi[d] ? qHiF[d] : 0.0f;
            }
            Fence<HardEvent::S_V>();
            set_mask_norm();
            set_vector_mask(0, 0x3Full);
            vconv_f322f16r(scH, scF, 1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            vconv_f162f32(scF, scH, 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            Fence<HardEvent::V_S>();
            for (int d = 0; d < 3; ++d) { qLoCut[d] = scF[d]; qHiCut[d] = scF[3 + d]; }
        } else {
            for (int d = 0; d < 3; ++d) { qLoCut[d] = qLoF[d]; qHiCut[d] = qHiF[d]; }
        }

        auto *yf = UbPtr<float>(offsetof(Bufs, yf));
        auto *qIdx = UbPtr<int32_t>(offsetof(Bufs, qIdx32));
        constexpr int CHUNK_Y = 256;
        // Keep yRaw/yF in xStore (dead during RunBrickFullCold) so RunBrickExactCold never clobbers yF!
        const uint32_t yRawOff = static_cast<uint32_t>(offsetof(Bufs, xStore));
        auto *yF = UbPtr<float>(offsetof(Bufs, xStore) + 4096);
        int cnt = 0;
        for (int step = startTile; step < numTiles; ++step) {
            const int tid = (step == 0) ? 0 : (1 + ((step - 1 + core) % (numTiles - 1)));
            const int pos = tid * TILE_S;
            const int cn = MinInt(TILE_S, m - pos);
            for (int sub = 0; sub < cn; sub += CHUNK_Y) {
                const int sn = MinInt(CHUNK_Y, cn - sub);
                Fence<HardEvent::V_MTE2>();
                FetchRaw(yRawOff, yGm, pos + sub, sn, m);
                Fence<HardEvent::MTE2_V>();
                set_mask_norm();
                set_vector_mask(0, ~0ull);
                if constexpr (IS_HALF) {
                    vconv_f162f32(yF, UbPtr<half>(yRawOff), static_cast<uint8_t>((3 * sn + 63) >> 6), 1, 1, 8, 4);
                } else {
                    copy_ubuf_to_ubuf(yF, UbPtr<float>(yRawOff), 0, 1, static_cast<uint16_t>((3 * sn + 7) >> 3), 0, 0);
                }
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
                for (int i = 0; i < sn; ++i) {
                    const float y0 = yF[3 * i + 0], y1 = yF[3 * i + 1], y2 = yF[3 * i + 2];
                    if ((useQLo[0] && !(y0 >= qLoCut[0])) || (useQHi[0] && !(y0 < qHiCut[0])) ||
                        (useQLo[1] && !(y1 >= qLoCut[1])) || (useQHi[1] && !(y1 < qHiCut[1])) ||
                        (useQLo[2] && !(y2 >= qLoCut[2])) || (useQHi[2] && !(y2 < qHiCut[2]))) continue;
                    yf[cnt] = y0; yf[Q_CAP + cnt] = y1; yf[2 * Q_CAP + cnt] = y2;
                    qIdx[cnt] = pos + sub + i;
                    if (++cnt == Q_CAP) {
                        Fence<HardEvent::S_V>();
                        RunBrickExactCold(xGm, outGm, t, cnt);
                        cnt = 0;
                    }
                }
                Fence<HardEvent::S_V>();
            }
        }
        if (cnt > 0) {
            Fence<HardEvent::S_V>();
            RunBrickExactCold(xGm, outGm, t, cnt);
        }
    }

public:
    __attribute__((noinline, aligned(16384), section(".text.radius_pull_fp16"))) static __aicore__ void Run(
        GM_ADDR xx, GM_ADDR yy, GM_ADDR oo, const RadiusTilingData &t, GM_ADDR tilingGm) {
        (void)tilingGm;
        ICachePreLoad(7);
        set_mask_norm();

        const int core = GetBlockIdx();
        if (core >= BRICKS) return;
        const int m = static_cast<int>(t.m);
        auto *xGm = reinterpret_cast<__gm__ T *>(xx);
        auto *yGm = reinterpret_cast<__gm__ T *>(yy);
        auto *outGm = reinterpret_cast<__gm__ int64_t *>(oo);

        bool bankBusy[2] = {false, false};
        const int numYTiles = (m + TILE_S - 1) / TILE_S;
        const int yCnt0 = MinInt(TILE_S, m);
        IssueFetch(0, bankBusy, yGm, 0, yCnt0, m);

        {
            auto *rgbP = UbPtr<uint64_t>(offsetof(Bufs, rgb));
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 12; i += 3) {
                rgbP[i] = 0x9249249249249249ULL;
                rgbP[i + 1] = 0x4924924924924924ULL;
                rgbP[i + 2] = 0x2492492492492492ULL;
            }
            auto *seq = UbPtr<int16_t>(offsetof(Stage1Area, seq3x16));
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) {
                seq[3 * i + 0] = static_cast<int16_t>(i);
                seq[3 * i + 1] = static_cast<int16_t>(i);
                seq[3 * i + 2] = static_cast<int16_t>(i);
            }
            auto *off4 = UbPtr<int32_t>(offsetof(Stage1Area, offPlus4));
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 8; ++i) off4[i] = (i + 1) * 4;
            Fence<HardEvent::S_V>();

            // Parallel init of rgb + seq3x16 + off4 + validX/Y (8/9 barriers instead of 20!)
            auto *rgbU = UbPtr<uint32_t>(offsetof(Bufs, rgb));
            copy_ubuf_to_ubuf(rgbU + 24,  rgbU, 0, 1,  3, 0, 0);
            set_vector_mask(0, 0xFFFFFFFFFFFFull); vadds(seq + 48,   seq,  int16_t(16),   1, 1, 1, 8, 8);
            set_vector_mask(0, 0xFFull);           vadds(off4 + 8,   off4, int32_t(32),   1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            copy_ubuf_to_ubuf(rgbU + 48,  rgbU, 0, 1,  6, 0, 0);
            set_vector_mask(0xFFFFFFFFull, ~0ull); vadds(seq + 96,   seq,  int16_t(32),   1, 1, 1, 8, 8);
            set_vector_mask(0, 0xFFFFull);         vadds(off4 + 16,  off4, int32_t(64),   1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            copy_ubuf_to_ubuf(rgbU + 96,  rgbU, 0, 1, 12, 0, 0);
            set_vector_mask(~0ull, ~0ull);         vadds(seq + 192,  seq,  int16_t(64),   1, 1, 1, 8, 8);
            set_vector_mask(0, ~0ull);             vadds(seq + 320,  seq + 128, int16_t(64), 1, 1, 1, 8, 8);
            set_vector_mask(0, 0xFFFFFFFFull);     vadds(off4 + 32,  off4, int32_t(128),  1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            copy_ubuf_to_ubuf(rgbU + 192, rgbU, 0, 1, 24, 0, 0);
            set_vector_mask(~0ull, ~0ull);         vadds(seq + 384,  seq,  int16_t(128),  3, 1, 1, 8, 8);
            set_vector_mask(0, ~0ull);             vadds(off4 + 64,  off4, int32_t(256),  1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            if constexpr (IS_HALF) { copy_ubuf_to_ubuf(rgbU + 384, rgbU, 0, 1, 18, 0, 0); }
            set_vector_mask(~0ull, ~0ull);         vadds(seq + 768,  seq,  int16_t(256),  6, 1, 1, 8, 8);
            set_vector_mask(0, ~0ull);             vadds(off4 + 128, off4, int32_t(512),  2, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            set_vector_mask(~0ull, ~0ull);         vadds(seq + 1536, seq,  int16_t(512), 12, 1, 1, 8, 8);
            set_vector_mask(0, ~0ull);
            vadds(off4 + 256, off4, int32_t(1024), IS_HALF ? 4 : 2, 1, 1, 8, 8);
            set_vector_mask(~0ull, ~0ull);
            vector_dup(UbPtr<uint16_t>(offsetof(Bufs, validXBits)), uint16_t(0), 1, 1, 1, 8, 0);
            set_vector_mask(0, ~0ull);
            vector_dup(UbPtr<uint16_t>(offsetof(Bufs, validYBits)), uint16_t(0), 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);

            set_vector_mask(~0ull, ~0ull);
            vadds(seq + 3072, seq, int16_t(1024), 24, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            vadds(seq + 6144, seq, int16_t(2048), 48, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            if constexpr (IS_HALF) {
                vadds(seq + 12288, seq, int16_t(4096), 24, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            }
        }

        if (numYTiles > 1) {
            const int tid1 = 1 + (core % (numYTiles - 1));
            IssueFetch(1, bankBusy, yGm, tid1 * TILE_S, MinInt(TILE_S, m - tid1 * TILE_S), m);
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        {
            const int sampN = MinInt(512, yCnt0);
            if constexpr (IS_HALF) {
                auto *axes16 = UbPtr<uint16_t>(S1_SCRATCH_OFF);
                auto *raw16 = UbPtr<uint16_t>(S1_RAW0);
                auto *rgb16 = UbPtr<uint16_t>(offsetof(Bufs, rgb));
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(3 * sampN));
                vreducev2(axes16,        raw16, rgb16,      1, 1, 0, 8, 0);
                vreducev2(axes16 + 512,  raw16, rgb16 + 32, 1, 1, 0, 8, 0);
                vreducev2(axes16 + 1024, raw16, rgb16 + 16, 1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);

                auto *axesH = reinterpret_cast<__ubuf__ half *>(axes16);
                auto *red = UbPtr<half>(S1_SCRATCH_OFF + 3072);
                auto *extH = UbPtr<half>(offsetof(Bufs, scalarH));
                auto *extF = UbPtr<float>(offsetof(Bufs, scalarF));
                const uint8_t repS = static_cast<uint8_t>(sampN >> 7);
                set_vector_mask(~0ull, ~0ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    vcmin(red + d * 32,      axesH + d * 512, repS, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(red + d * 32 + 16, axesH + d * 512, repS, 1, 1, 8, Order_t::ONLY_VALUE);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0, (1ull << repS) - 1ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    vcmin(extH + d * 32,      red + d * 32,      1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(extH + d * 32 + 16, red + d * 32 + 16, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0, ~0ull);
                vconv_f162f32(extF, extH, 2, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
            } else {
                auto *axes32 = UbPtr<uint32_t>(S1_SCRATCH_OFF);
                auto *raw32 = UbPtr<uint32_t>(S1_RAW0);
                auto *rgb32 = UbPtr<uint32_t>(offsetof(Bufs, rgb));
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(3 * sampN));
                vreducev2(axes32,        raw32, rgb32,      1, 1, 0, 8, 0);
                vreducev2(axes32 + 512,  raw32, rgb32 + 16, 1, 1, 0, 8, 0);
                vreducev2(axes32 + 1024, raw32, rgb32 + 8,  1, 1, 0, 8, 0);
                set_mask_norm();
                pipe_barrier(PIPE_V);

                auto *axesF = reinterpret_cast<__ubuf__ float *>(axes32);
                auto *red = UbPtr<float>(S1_SCRATCH_OFF + 6144);
                auto *extF = UbPtr<float>(offsetof(Bufs, scalarF));
                const uint8_t repS = static_cast<uint8_t>(sampN >> 6);
                set_vector_mask(0, ~0ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    vcmin(red + d * 32,      axesF + d * 512, repS, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(red + d * 32 + 16, axesF + d * 512, repS, 1, 1, 8, Order_t::ONLY_VALUE);
                }
                pipe_barrier(PIPE_V);
                set_vector_mask(0, (1ull << repS) - 1ull);
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 3; ++d) {
                    vcmin(extF + d * 32,      red + d * 32,      1, 1, 1, 8, Order_t::ONLY_VALUE);
                    vcmax(extF + d * 32 + 16, red + d * 32 + 16, 1, 1, 1, 8, Order_t::ONLY_VALUE);
                }
                pipe_barrier(PIPE_V);
                Fence<HardEvent::V_S>();
            }
        }

        const int div[3] = {BRICK_DX, BRICK_DY, BRICK_DZ};
        const int side[3] = {core % BRICK_DX, (core / BRICK_DX) % BRICK_DY, core / (BRICK_DX * BRICK_DY)};
        auto *scF = UbPtr<float>(offsetof(Bufs, scalarF));
        float qLoF[3], qHiF[3];
        bool useQLo[3], useQHi[3];
        for (int d = 0; d < 3; ++d) {
            const float lo = scF[d * 32], hi = scF[d * 32 + 16], span = (hi > lo) ? (hi - lo) : 0.0f;
            useQLo[d] = (side[d] > 0);
            useQHi[d] = (side[d] + 1 < div[d]);
            qLoF[d] = useQLo[d] ? BrickCut(lo, span, t.r, div[d], side[d]) : 0.0f;
            qHiF[d] = useQHi[d] ? BrickCut(lo, span, t.r, div[d], side[d] + 1) : 0.0f;
        }
        BuildBoxTemplates(qLoF, qHiF, useQLo, useQHi);

        auto *vY16 = UbPtr<uint16_t>(offsetof(Bufs, validYBits));
        const uint32_t yDstOff = IS_HALF ? YH_S1_OFF : static_cast<uint32_t>(offsetof(Bufs, yf));
        int nQPad = 0, slot = 0;
        for (int step = 0; step < numYTiles; ++step, slot ^= 1) {
            const int tid = (step == 0) ? 0 : (1 + ((step - 1 + core) % (numYTiles - 1)));
            const int pos = tid * TILE_S, cn = MinInt(TILE_S, m - pos);
            if (step > 0) {
                if (step + 1 < numYTiles) {
                    const int nextTid = 1 + ((step + core) % (numYTiles - 1));
                    IssueFetch(slot ^ 1, bankBusy, yGm, nextTid * TILE_S, MinInt(TILE_S, m - nextTid * TILE_S), m);
                }
                wait_flag(PIPE_MTE2, PIPE_V, slot ? EVENT_ID2 : EVENT_ID1);
            }
            const int cnt = FilterBoxAoS(slot, cn, true);
            if (cnt > 0) {
                const int nextPad = (nQPad + cnt + 15) & ~15;
                if (nextPad > Q_CAP) {
                    ReleaseBank(slot, bankBusy);
                    if (step + 1 < numYTiles) wait_flag(PIPE_MTE2, PIPE_V, (slot ^ 1) ? EVENT_ID2 : EVENT_ID1);
                    DrainBanks(bankBusy);
                    if (nQPad > 0) { ScoreBrick(xGm, outGm, t, nQPad); nQPad = 0; }
                    RunBrickFullCold(xGm, yGm, outGm, t, qLoF, qHiF, useQLo, useQHi, step);
                    return;
                }
                AppendSurvivors(slot, pos, cnt, nQPad, yDstOff, Q_CAP, QIDX16_S1_OFF);
                MarkValidBits(vY16, nQPad, cnt);
                nQPad = nextPad;
            }
            ReleaseBank(slot, bankBusy);
        }
        DrainBanks(bankBusy);

        if (nQPad > 0) {
            ScoreBrick(xGm, outGm, t, nQPad);
        }
    }
};

} // namespace RadiusPullFP16

template <typename T>
__aicore__ inline void RunPullFP16Brick3D(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y,
                                          GM_ADDR out, const RadiusTilingData &t, GM_ADDR tilingGm) {
    (void)ptr_x; (void)ptr_y;
    RadiusPullFP16::PullBrick3D<T>::Run(x, y, out, t, tilingGm);
}
