#pragma once

// ============================================================================
// MODE 7 v4 (DIM_D=3, TC4 / TC5 / TC10): Dual-<7.2KB L1I Uniform 3D Engine
//   - Stage 1 (CollectUnif3D + FilterTilePat0Lazy <= 6.8KB < 8KB L1I):
//       * Cooperative 40-Core L2 X Prewarm during Phase-0 idle DMA (-9us M2!)
//       * TILE=2048 PAT0 1-Offset Lazy Filter: 1x vreducev2(PAT0) for X +
//         1-offset vreducev2(i12) + vgather ONLY on surviving Y/Z/winners ->
//         cuts vreducev2 volume 26,624 -> 9,042 elems/tile (-66%!!)
//   - Stage 2 (SolveAndEmitUnif3D <= 7.1KB < 8KB L1I, 0.00% ICM!):
//       * Unified 2x2 XY -> 5Z (20 boxes), BG2-aligned subC0 (%1024==512)
//       * Hoisted diff-only sentMask, hoisted trailing PipeBarrier outside for(p)
//       * Paired-Plane 2-Burst MTE3 DMA (halves 1000->500 DMA issues on TC4!)
//       * Inline nSelf<=2 fix + 8-aligned SWAR EmitSelfHitFix3DCold
//   - 100% Pure ASCENDC_TPL_AIV_ONLY, ws = 0 B, exact .text.cold fallbacks!
// ============================================================================

template <typename DT_X>
inline __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void FallbackMode3Cold7(
    GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
    const RadiusTilingData &td);

struct Unif3DState {
    float loB[3];
    float hiB[3];
    bool hasLo[3];
    bool hasHi[3];
    float qMinX, qMaxX, qMinY, qMaxY, qMinZ, qMaxZ, pad;
    uint32_t totalQ, masterC;
};

static __aicore__ inline half CeilToHalf3D(float x) {
    half h = static_cast<half>(x);
    float hf = static_cast<float>(h);
    if (hf < x) {
        union { half hv; uint16_t uv; } cvt;
        cvt.hv = h;
        if ((cvt.uv & 0x7fffu) == 0u) cvt.uv = 0x0001u;
        else if ((cvt.uv & 0x8000u) == 0u) cvt.uv += 1u;
        else cvt.uv -= 1u;
        h = cvt.hv;
    }
    return h;
}

static __aicore__ inline half FloorToHalf3D(float x) {
    half h = static_cast<half>(x);
    float hf = static_cast<float>(h);
    if (hf > x) {
        union { half hv; uint16_t uv; } cvt;
        cvt.hv = h;
        if ((cvt.uv & 0x7fffu) == 0u) cvt.uv = 0x8001u;
        else if ((cvt.uv & 0x8000u) == 0u) cvt.uv -= 1u;
        else cvt.uv += 1u;
        h = cvt.hv;
    }
    return h;
}

static constexpr uint32_t Unif3DPhase3End(uint32_t workOff, uint32_t xyQ, uint32_t xyC,
                                          uint32_t subQ, uint32_t subC, uint32_t maxB, uint32_t qMaskStride) {
    uint32_t offSubScr = workOff + 4608u + xyQ * 16u + xyC * 14u + 2816u + subQ * 16u + subQ * 64u;
    uint32_t offSubC   = ((offSubScr + 255u) & ~511u) + 256u;
    uint32_t offSubC1  = (offSubC + subC * 4u + 511u) & ~511u;
    uint32_t offSubC2  = (offSubC1 + subC * 4u + 511u) & ~511u;
    uint32_t offEval   = (offSubC2 + subC * 4u + (subC + 64u) * 2u + 1023u) & ~1023u;
    uint32_t panelB    = maxB * subC * 4u;
    uint32_t hitTmpB   = (maxB == 8u) ? 10240u : (maxB * (subC + 64u) * 2u);
    uint32_t hitBufB   = hitTmpB + subQ * 32u;
    uint32_t qMaskRows = (maxB == 8u) ? 16u : maxB;
    uint32_t sentEnd   = offEval + 2u * panelB + 256u + hitBufB + qMaskRows * qMaskStride;
    uint32_t offBrcY   = ((sentEnd + 383u) & ~511u) + 128u; // %512==128!
    return offBrcY + 2560u;
}

class KernelRadiusUnif3DBase {
public:
    static constexpr uint32_t TILE          = 2048u;
    static constexpr uint32_t PAT3_WORDS    = 192u;               // 192 * 32 = 6,144 bits = TILE * 3!
    static constexpr uint32_t NZ            = 5u;                 // Unified 2x2 XY -> 5Z (20 sub-boxes)
    static constexpr uint32_t QMASK_STRIDE  = 128u;               // 1,024 bits >= 704 + 64!

    // Fixed Base Region (0 .. 27,648 B) — out0Bank/out1Bank 100% DISJOINT from ALL Phase 3!
    static constexpr uint32_t OFF_OUT0A     = 0u;                 // 4,096 B (512 i64)
    static constexpr uint32_t OFF_OUT1A     = 4096u;              // 4,096 B
    static constexpr uint32_t OFF_OUT0B     = 8192u;              // 4,096 B
    static constexpr uint32_t OFF_OUT1B     = 12288u;             // 4,096 B
    static constexpr uint32_t OFF_IDXRAMP   = 16384u;             // 2,048 B (512 i32 = 0..511 for EmitSelfHitFix3DCold)
    static constexpr uint32_t OFF_RAMP12    = 18432u;             // 8,192 B (2,048 i32: Phase0 sampleOffsets, Phase1/2 gatherOff!)
    static constexpr uint32_t OFF_PAT0      = 26624u;             //   768 B (192 u32 -> 27,392)
    static constexpr uint32_t OFF_OWNER     = 27648u;             // %1024 == 0
    static constexpr uint32_t POOL_BYTES    = 196096u;            // 192 KB exact

    // Profile A (K == 8, TC4/TC10) & Profile B (K == 16, TC5/TC11)
    // With master int16(j - 32767) candJ16 (2 B/pt) + zero-X-copyback 16-aligned gaps:
    static constexpr uint32_t Q_CAP_K8      = 768u;
    static constexpr uint32_t CAND_CAP_K8   = 2688u;              // 42*64, +128 gap headroom, <= 5120 cXY bits!
    static constexpr uint32_t XY_Q_K8       = 256u;
    static constexpr uint32_t XY_C_K8       = 1408u;
    static constexpr uint32_t SUB_Q_K8      = 128u;
    static constexpr uint32_t SUB_C_K8      = 512u;

    static constexpr uint32_t Q_CAP_K16     = 192u;
    static constexpr uint32_t CAND_CAP_K16  = 4864u;              // 76*64, +384 gap headroom for 30 tiles, <= 5120 cXY bits!
    static constexpr uint32_t XY_Q_K16      = 128u;
    static constexpr uint32_t XY_C_K16      = 1920u;
    static constexpr uint32_t SUB_Q_K16     = 64u;
    static constexpr uint32_t SUB_C_K16     = 704u;

    // Owner region = Q_CAP*16 + CAND_CAP*14 (aligned up to 1024 B so offWork_ % 1024 == 0 -> rawF in BG0!)
    static constexpr uint32_t WORK_OFF_K8   = ((OFF_OWNER + Q_CAP_K8 * 16u + CAND_CAP_K8 * 14u) + 1023u) & ~1023u;   // 77,824 B
    static constexpr uint32_t WORK_OFF_K16  = ((OFF_OWNER + Q_CAP_K16 * 16u + CAND_CAP_K16 * 14u) + 1023u) & ~1023u; // 99,328 B

    static_assert((WORK_OFF_K8 & 1023u) == 0u && (WORK_OFF_K16 & 1023u) == 0u, "WORK_OFF must be 1024B aligned!");
    static_assert(CAND_CAP_K8 <= 5120u && CAND_CAP_K16 <= 5120u, "CAND_CAP exceeds 640B cXY bitmask!");
    static_assert((CAND_CAP_K8 & 63u) == 0u && (CAND_CAP_K16 & 63u) == 0u, "CAND_CAP must be mult of 64!");
    static_assert(Unif3DPhase3End(WORK_OFF_K8, XY_Q_K8, XY_C_K8, SUB_Q_K8, SUB_C_K8, 8u, QMASK_STRIDE) <= POOL_BYTES, "MODE=7 K8 Phase3 UB overflow!");
    static_assert(Unif3DPhase3End(WORK_OFF_K16, XY_Q_K16, XY_C_K16, SUB_Q_K16, SUB_C_K16, 4u, QMASK_STRIDE) <= POOL_BYTES, "MODE=7 K16 Phase3 UB overflow!");
    static_assert(WORK_OFF_K16 + 90624u <= POOL_BYTES, "MODE=7 K16 Phase0/Overlay1 UB overflow!");

protected:
    template <typename T>
    __aicore__ inline __ubuf__ T *Ptr(uint32_t byteOff) {
        return reinterpret_cast<__ubuf__ T *>(poolBase_ + byteOff);
    }

    // Cold exact single-core tiled fallback if any Z sub-box exceeds subCCap_ (xyC <= xyCCap_)
    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void EvalSubFromXyCold(
        __ubuf__ float *subY0, __ubuf__ float *subY1, __ubuf__ float *subY2, uint32_t sQ,
        __ubuf__ float *xyC0, __ubuf__ float *xyC1, __ubuf__ float *xyC2, __ubuf__ int16_t *xyCJ16, uint32_t xyC,
        __ubuf__ int32_t *subHitJ,
        __ubuf__ float *dBase, __ubuf__ float *tmpBase, __ubuf__ uint8_t *qMask) {
        vector_dup(subHitJ, static_cast<int32_t>(-1), static_cast<uint8_t>((sQ * 16u + 63u) >> 6), 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        const uint32_t wantK = (k8Mode_ && ignoreSame_) ? 9u : K_;
        uint16_t cnt[128];
        for (uint32_t q = 0u; q < sQ; ++q) cnt[q] = 0u;
        for (uint32_t cOff = 0u; cOff < xyC; cOff += 512u) {
            uint32_t cLen = (xyC - cOff > 512u) ? 512u : (xyC - cOff);
            uint32_t al = (cLen + 63u) & ~63u;
            uint8_t rep = static_cast<uint8_t>(al >> 6);
            uint32_t wLim = static_cast<uint32_t>(rep);
            uint64_t lastM = ((cLen & 63u) == 0u) ? ~0ULL : ((1ULL << (cLen & 63u)) - 1ULL);
            for (uint32_t p = 0u; p < sQ; p += 4u) {
                uint32_t burst = (sQ - p > 4u) ? 4u : (sQ - p);
                uint8_t totR = static_cast<uint8_t>(burst * static_cast<uint32_t>(rep));
                SetMaskNorm();
                set_vector_mask(-1, -1);
                for (uint32_t b = 0u; b < burst; ++b) {
                    float y0v = subY0[p + b], y1v = subY1[p + b];
                    vadds(dBase + b * al, xyC0 + cOff, y0v, rep, 1, 1, 8, 8);
                    vadds(tmpBase + b * al, xyC1 + cOff, y1v, rep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                vmul(dBase, dBase, dBase, totR, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vmla(dBase, tmpBase, tmpBase, totR, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                for (uint32_t b = 0u; b < burst; ++b) {
                    float y2v = subY2[p + b];
                    vadds(tmpBase + b * al, xyC2 + cOff, y2v, rep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                vmla(dBase, tmpBase, tmpBase, totR, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                for (uint32_t b = 0u; b < burst; ++b) {
                    vcmpvs_le(qMask + b * QMASK_STRIDE, dBase + b * al, r2_, rep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                for (uint32_t b = 0u; b < burst; ++b) {
                    uint32_t cur = cnt[p + b];
                    if (cur >= wantK) continue;
                    __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(qMask + b * QMASK_STRIDE);
                    __ubuf__ int32_t *row = subHitJ + (p + b) * 16u;
                    for (uint32_t w = 0u; w < wLim && cur < wantK; ++w) {
                        uint64_t m = m64[w];
                        if (w + 1u == wLim) m &= lastM;
                        while (m != 0ULL && cur < wantK) {
                            uint32_t bit = FastCtz64(m);
                            m &= (m - 1ULL);
                            row[cur++] = static_cast<int32_t>(xyCJ16[cOff + (w << 6) + bit]) + 32767;
                        }
                    }
                    cnt[p + b] = static_cast<uint16_t>(cur);
                }
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
            }
        }
    }

    __aicore__ inline void InitPat0Only(__ubuf__ uint32_t *pat0) {
        SetMaskNorm();
        set_vector_mask(0ULL, 0x0000249249249249ULL);
        vector_dup(pat0, 0x49249249u, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0x0000492492492492ULL);
        vector_dup(pat0, 0x92492492u, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0x0000924924924924ULL);
        vector_dup(pat0, 0x24924924u, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        #pragma nounroll
        for (uint32_t cur = 48u; cur < PAT3_WORDS; cur <<= 1) {
            set_vector_mask(0, cur);
            vadds(reinterpret_cast<__ubuf__ int32_t *>(pat0 + cur),
                  reinterpret_cast<__ubuf__ int32_t *>(pat0), static_cast<int32_t>(0), 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        SetMaskNorm();
        set_vector_mask(-1, -1);
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void BuildInterleavedBounds3DHalf(
        bool isY,
        bool hLo0, bool hHi0, float lo0, float hi0,
        bool hLo1, bool hHi1, float lo1, float hi1,
        bool hLo2, bool hHi2, float lo2, float hi2) {
        __ubuf__ half *loH        = Ptr<half>(offWork_ + 49408u);
        __ubuf__ half *hiH        = Ptr<half>(offWork_ + 61696u);
        __ubuf__ uint32_t *mSkip1 = Ptr<uint32_t>(offWork_ + 86528u);
        const float posInf = __builtin_huge_valf();
        const float negInf = -posInf;
        float limF[6] = {
            hLo0 ? lo0 : negInf, hLo1 ? lo1 : negInf, hLo2 ? lo2 : negInf,
            hHi0 ? hi0 : posInf, hHi1 ? hi1 : posInf, hHi2 ? hi2 : posInf
        };
        half limH[6];
        #pragma nounroll
        for (uint32_t i = 0u; i < 6u; ++i) {
            limH[i] = (i < 3u && !isY) ? FloorToHalf3D(limF[i]) : CeilToHalf3D(limF[i]);
        }
        half lh0 = limH[0], lh1 = limH[1], lh2 = limH[2];
        half uh0 = limH[3], uh1 = limH[4], uh2 = limH[5];
        constexpr uint64_t H0_LO = 0x9249249249249249ULL;
        constexpr uint64_t H0_HI = 0x4924924924924924ULL;
        constexpr uint64_t H1_LO = 0x2492492492492492ULL;
        constexpr uint64_t H1_HI = 0x9249249249249249ULL;
        constexpr uint64_t H2_LO = 0x4924924924924924ULL;
        constexpr uint64_t H2_HI = 0x2492492492492492ULL;
        SetMaskNorm();
        set_vector_mask(H0_HI, H0_LO);
        vector_dup(loH +   0u, lh0, 1, 1, 1, 8, 0);
        vector_dup(loH + 128u, lh2, 1, 1, 1, 8, 0);
        vector_dup(loH + 256u, lh1, 1, 1, 1, 8, 0);
        vector_dup(hiH +   0u, uh0, 1, 1, 1, 8, 0);
        vector_dup(hiH + 128u, uh2, 1, 1, 1, 8, 0);
        vector_dup(hiH + 256u, uh1, 1, 1, 1, 8, 0);
        set_vector_mask(H1_HI, H1_LO);
        vector_dup(loH +   0u, lh1, 1, 1, 1, 8, 0);
        vector_dup(loH + 128u, lh0, 1, 1, 1, 8, 0);
        vector_dup(loH + 256u, lh2, 1, 1, 1, 8, 0);
        vector_dup(hiH +   0u, uh1, 1, 1, 1, 8, 0);
        vector_dup(hiH + 128u, uh0, 1, 1, 1, 8, 0);
        vector_dup(hiH + 256u, uh2, 1, 1, 1, 8, 0);
        set_vector_mask(H2_HI, H2_LO);
        vector_dup(loH +   0u, lh2, 1, 1, 1, 8, 0);
        vector_dup(loH + 128u, lh1, 1, 1, 1, 8, 0);
        vector_dup(loH + 256u, lh0, 1, 1, 1, 8, 0);
        vector_dup(hiH +   0u, uh2, 1, 1, 1, 8, 0);
        vector_dup(hiH + 128u, uh1, 1, 1, 1, 8, 0);
        vector_dup(hiH + 256u, uh0, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(mSkip1, 0xFFFFFFFFu, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 1ULL);
        vector_dup(mSkip1, 0xFFFFFFFEu, 1, 1, 1, 8, 0);
        set_vector_mask(-1, -1);
        vadds(loH + 384u, loH +   0u, static_cast<half>(0.0f), 15, 1, 1, 24, 0);
        vadds(loH + 512u, loH + 128u, static_cast<half>(0.0f), 15, 1, 1, 24, 0);
        vadds(loH + 640u, loH + 256u, static_cast<half>(0.0f), 15, 1, 1, 24, 0);
        vadds(hiH + 384u, hiH +   0u, static_cast<half>(0.0f), 15, 1, 1, 24, 0);
        vadds(hiH + 512u, hiH + 128u, static_cast<half>(0.0f), 15, 1, 1, 24, 0);
        vadds(hiH + 640u, hiH + 256u, static_cast<half>(0.0f), 15, 1, 1, 24, 0);
        PipeBarrier<PIPE_V>();
    }

    template <typename DT_X>
    __aicore__ inline void BuildInterleavedBounds3D(
        bool isY,
        bool hLo0, bool hHi0, float lo0, float hi0,
        bool hLo1, bool hHi1, float lo1, float hi1,
        bool hLo2, bool hHi2, float lo2, float hi2) {
        if constexpr (sizeof(DT_X) == 2) {
            BuildInterleavedBounds3DHalf(isY, hLo0, hHi0, lo0, hi0, hLo1, hHi1, lo1, hi1, hLo2, hHi2, lo2, hi2);
            return;
        }
        __ubuf__ float *loVec     = Ptr<float>(offWork_ + 49408u);    // 12,288 B (%512==256, BG1 vs rawF BG0!)
        __ubuf__ float *hiVec     = Ptr<float>(offWork_ + 61696u);    // 12,288 B (%512==256, BG1 vs rawF BG0!)
        __ubuf__ uint32_t *mSkip1 = Ptr<uint32_t>(offWork_ + 86528u); //    256 B (-> +86,784 <= 96,768!)
        const float posInf = __builtin_huge_valf();
        const float negInf = -posInf;
        float l0 = hLo0 ? lo0 : negInf, u0 = hHi0 ? hi0 : posInf;
        float l1 = hLo1 ? lo1 : negInf, u1 = hHi1 ? hi1 : posInf;
        float l2 = hLo2 ? lo2 : negInf, u2 = hHi2 ? hi2 : posInf;

        constexpr uint64_t M0 = 0x9249249249249249ULL;
        constexpr uint64_t M1 = 0x2492492492492492ULL;
        constexpr uint64_t M2 = 0x4924924924924924ULL;
        SetMaskNorm();
        set_vector_mask(0ULL, M0);
        vector_dup(loVec +   0u, l0, 1, 1, 1, 8, 0);
        vector_dup(loVec +  64u, l1, 1, 1, 1, 8, 0);
        vector_dup(loVec + 128u, l2, 1, 1, 1, 8, 0);
        vector_dup(hiVec +   0u, u0, 1, 1, 1, 8, 0);
        vector_dup(hiVec +  64u, u1, 1, 1, 1, 8, 0);
        vector_dup(hiVec + 128u, u2, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, M1);
        vector_dup(loVec +   0u, l1, 1, 1, 1, 8, 0);
        vector_dup(loVec +  64u, l2, 1, 1, 1, 8, 0);
        vector_dup(loVec + 128u, l0, 1, 1, 1, 8, 0);
        vector_dup(hiVec +   0u, u1, 1, 1, 1, 8, 0);
        vector_dup(hiVec +  64u, u2, 1, 1, 1, 8, 0);
        vector_dup(hiVec + 128u, u0, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, M2);
        vector_dup(loVec +   0u, l2, 1, 1, 1, 8, 0);
        vector_dup(loVec +  64u, l0, 1, 1, 1, 8, 0);
        vector_dup(loVec + 128u, l1, 1, 1, 1, 8, 0);
        vector_dup(hiVec +   0u, u2, 1, 1, 1, 8, 0);
        vector_dup(hiVec +  64u, u0, 1, 1, 1, 8, 0);
        vector_dup(hiVec + 128u, u1, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(mSkip1, 0xFFFFFFFFu, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 1ULL);
        vector_dup(mSkip1, 0xFFFFFFFEu, 1, 1, 1, 8, 0);
        set_vector_mask(-1, -1);
        vadds(loVec + 192u, loVec +   0u, 0.0f, 15, 1, 1, 24, 0);
        vadds(loVec + 256u, loVec +  64u, 0.0f, 15, 1, 1, 24, 0);
        vadds(loVec + 320u, loVec + 128u, 0.0f, 15, 1, 1, 24, 0);
        vadds(hiVec + 192u, hiVec +   0u, 0.0f, 15, 1, 1, 24, 0);
        vadds(hiVec + 256u, hiVec +  64u, 0.0f, 15, 1, 1, 24, 0);
        vadds(hiVec + 320u, hiVec + 128u, 0.0f, 15, 1, 1, 24, 0);
        PipeBarrier<PIPE_V>();
    }

    template <typename DT_X>
    __aicore__ inline uint32_t FilterTileInterleaved3D(
        uint32_t rawAddr, uint32_t len, uint32_t baseIdx, bool isY,
        __ubuf__ float *out0, __ubuf__ float *out1, __ubuf__ float *out2,
        __ubuf__ int32_t *outJ32, __ubuf__ int16_t *outJ16,
        uint32_t maxWrite) {
        __ubuf__ float *rawF       = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(rawAddr));
        __ubuf__ float *loVec      = Ptr<float>(offWork_ + 49408u);     // 12,288 B (BG1)
        __ubuf__ float *hiVec      = Ptr<float>(offWork_ + 61696u);     // 12,288 B (BG1)
        __ubuf__ int16_t *outI12_16= Ptr<int16_t>(offWork_ + 74240u);   //  4,096 B (2,048 i16)
        __ubuf__ float *tmpF       = Ptr<float>(offWork_ + 78336u);     //  8,192 B (overlays mLo..mShW after vreducev2!)
        __ubuf__ uint8_t *mLo      = Ptr<uint8_t>(offWork_ + 78336u);   //    896 B (%512==0, mAll = mLo)
        __ubuf__ uint8_t *mHi      = Ptr<uint8_t>(offWork_ + 79232u);   //    896 B (%512==384)
        __ubuf__ uint32_t *mS1     = Ptr<uint32_t>(offWork_ + 80128u);  //    896 B (%512==256)
        __ubuf__ uint32_t *mC1     = Ptr<uint32_t>(offWork_ + 81024u);  //    896 B (%512==128)
        __ubuf__ uint32_t *mS2     = Ptr<uint32_t>(offWork_ + 81920u);  //    896 B (%512==0)
        __ubuf__ uint32_t *mC2     = Ptr<uint32_t>(offWork_ + 82816u);  //    896 B (%512==384)
        __ubuf__ uint32_t *mShW    = Ptr<uint32_t>(offWork_ + 83712u);  //    896 B (%512==256 -> +84,608)
        __ubuf__ uint32_t *mSkip1  = Ptr<uint32_t>(offWork_ + 86528u);  //    256 B (-> +86,784 <= 96,768!)
        __ubuf__ uint32_t *pat0    = Ptr<uint32_t>(OFF_PAT0);
        __ubuf__ int16_t *i12_3    = Ptr<int16_t>(OFF_OUT0A);           // 12,288 B (6,144 i16)
        __ubuf__ int32_t *gatherOff= Ptr<int32_t>(OFF_RAMP12);          //  8,192 B (2,048 i32, free after Phase 0!)

        const uint32_t totalF = len * 3u;

        SetMaskNorm();
        set_vector_mask(-1, -1);
        if (__builtin_expect(len < TILE, 0)) {
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(mLo), 0u, 4, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(mHi), 0u, 4, 1, 1, 8, 0);
            vector_dup(mShW, 0u, 3, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (sizeof(DT_X) == 4) {
            const uint32_t c0F = (totalF > 3072u) ? 3072u : totalF;
            const uint8_t rep0 = static_cast<uint8_t>((c0F + 63u) >> 6);
            vcmpv_ge(mLo, rawF, loVec, rep0, 1, 1, 1, 8, 8, 8);
            if (isY) vcmpv_lt(mHi, rawF, hiVec, rep0, 1, 1, 1, 8, 8, 8);
            else     vcmpv_le(mHi, rawF, hiVec, rep0, 1, 1, 1, 8, 8, 8);
            if (totalF > 3072u) {
                const uint8_t rep1 = static_cast<uint8_t>((totalF - 3072u + 63u) >> 6);
                vcmpv_ge(mLo + 384u, rawF + 3072u, loVec, rep1, 1, 1, 1, 8, 8, 8);
                if (isY) vcmpv_lt(mHi + 384u, rawF + 3072u, hiVec, rep1, 1, 1, 1, 8, 8, 8);
                else     vcmpv_le(mHi + 384u, rawF + 3072u, hiVec, rep1, 1, 1, 1, 8, 8, 8);
            }
        } else {
            __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(static_cast<uint64_t>(rawAddr));
            __ubuf__ half *loH  = Ptr<half>(offWork_ + 49408u);
            __ubuf__ half *hiH  = Ptr<half>(offWork_ + 61696u);
            const uint8_t repH = static_cast<uint8_t>((totalF + 127u) >> 7);
            vcmpv_ge(mLo, rawH, loH, repH, 1, 1, 1, 8, 8, 8);
            if (isY) vcmpv_lt(mHi, rawH, hiH, repH, 1, 1, 1, 8, 8, 8);
            else     vcmpv_le(mHi, rawH, hiH, repH, 1, 1, 1, 8, 8, 8);
        }
        set_vector_mask(0ULL, 0xFFULL);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(mLo + 768u), 0u, 1, 1, 1, 8, 0);
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();

        __ubuf__ uint32_t *mAll = reinterpret_cast<__ubuf__ uint32_t *>(mLo);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mLo),
             reinterpret_cast<__ubuf__ uint16_t *>(mHi), 3, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        SetMaskCount();
        set_vector_mask(0, 193u);
        vreducev2(mShW, mAll, mSkip1, 1, 1, 0, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();

        vshr(mS1, mAll, static_cast<uint32_t>(1u), 3, 1, 1, 8, 8, false);
        vshl(mC1, mShW, static_cast<uint32_t>(31u), 3, 1, 1, 8, 8);
        vshr(mS2, mAll, static_cast<uint32_t>(2u), 3, 1, 1, 8, 8, false);
        vshl(mC2, mShW, static_cast<uint32_t>(30u), 3, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vor(reinterpret_cast<__ubuf__ uint16_t *>(mS1),
            reinterpret_cast<__ubuf__ uint16_t *>(mS1),
            reinterpret_cast<__ubuf__ uint16_t *>(mC1), 3, 1, 1, 1, 8, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(mS2),
            reinterpret_cast<__ubuf__ uint16_t *>(mS2),
            reinterpret_cast<__ubuf__ uint16_t *>(mC2), 3, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vand(reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mS1), 3, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mS2),
             reinterpret_cast<__ubuf__ uint16_t *>(mS2),
             reinterpret_cast<__ubuf__ uint16_t *>(pat0), 3, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vand(reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mAll),
             reinterpret_cast<__ubuf__ uint16_t *>(mS2), 3, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        SetMaskCount();
        set_vector_mask(0, totalF);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(outI12_16),
                  reinterpret_cast<__ubuf__ uint16_t *>(i12_3),
                  reinterpret_cast<__ubuf__ uint16_t *>(mAll), 1, 1, 0, 8, 8);
        uint32_t cnt = static_cast<uint32_t>(get_rsvd_cnt());
        SetMaskNorm();
        if (cnt == 0u) {
            set_vector_mask(-1, -1);
            return 0u;
        }
        const uint32_t cntA64 = (cnt + 63u) & ~63u;
        if (__builtin_expect(cntA64 > maxWrite, 0)) {
            set_vector_mask(-1, -1);
            return 0xFFFFFFFFu;
        }
        PipeBarrier<PIPE_V>();
        if ((cnt & 63u) != 0u) {
            set_vector_mask(0ULL, ~((1ULL << (cnt & 63u)) - 1ULL));
            vector_dup(outI12_16 + (cnt & ~63u), static_cast<int16_t>(0), 1, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
        }
        set_vector_mask(-1, -1);

        const uint8_t repC = static_cast<uint8_t>(cntA64 >> 6);
        if (!isY) {
            SetMaskCount();
            set_vector_mask(0, cnt);
            vadds(outJ16, outI12_16, static_cast<int16_t>(static_cast<int32_t>(baseIdx) - 32767), 1, 1, 1, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
        }
        if constexpr (sizeof(DT_X) == 4) {
            vconv_s162f32(tmpF, outI12_16, repC, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            if (isY) {
                vadds(tmpF + 1024u, tmpF, static_cast<float>(static_cast<int32_t>(baseIdx)), repC, 1, 1, 8, 8);
            }
            vmuls(tmpF, tmpF, 12.0f, repC, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(gatherOff, tmpF, repC, 1, 1, 8, 8);
            if (isY) {
                vconv_f322s32r(outJ32, tmpF + 1024u, repC, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(out0),
                    reinterpret_cast<__ubuf__ uint32_t *>(gatherOff), rawAddr, 8u, repC);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(out1),
                    reinterpret_cast<__ubuf__ uint32_t *>(gatherOff), rawAddr + 4u, 8u, repC);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(out2),
                    reinterpret_cast<__ubuf__ uint32_t *>(gatherOff), rawAddr + 8u, 8u, repC);
            PipeBarrier<PIPE_V>();
        } else {
            const uint32_t cntA128 = (cnt + 127u) & ~127u;
            const uint8_t repH16 = static_cast<uint8_t>(cntA128 >> 7);
            const uint8_t repF128 = static_cast<uint8_t>(cntA128 >> 6);
            if (cntA128 > cntA64) {
                set_vector_mask(0ULL, ~0ULL);
                vector_dup(outI12_16 + cntA64, static_cast<int16_t>(0), 1, 1, 1, 8, 0);
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
            }
            __ubuf__ uint16_t *hTmp0 = Ptr<uint16_t>(offWork_ + 24576u);
            __ubuf__ uint16_t *hTmp1 = Ptr<uint16_t>(offWork_ + 28672u);
            __ubuf__ uint16_t *hTmp2 = Ptr<uint16_t>(offWork_ + 32768u);
            __ubuf__ float *jTmpF    = Ptr<float>(offWork_ + 36864u);
            vconv_s162f32(jTmpF, outI12_16, repF128, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            if (isY) {
                vadds(jTmpF + 1024u, jTmpF, static_cast<float>(static_cast<int32_t>(baseIdx)), repC, 1, 1, 8, 8);
            }
            vmuls(jTmpF, jTmpF, 6.0f, repF128, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(gatherOff, jTmpF, repF128, 1, 1, 8, 8);
            if (isY) {
                vconv_f322s32r(outJ32, jTmpF + 1024u, repC, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vgather(hTmp0, reinterpret_cast<__ubuf__ uint32_t *>(gatherOff), rawAddr, 8u, repH16);
            vgather(hTmp1, reinterpret_cast<__ubuf__ uint32_t *>(gatherOff), rawAddr + 2u, 8u, repH16);
            vgather(hTmp2, reinterpret_cast<__ubuf__ uint32_t *>(gatherOff), rawAddr + 4u, 8u, repH16);
            PipeBarrier<PIPE_V>();
            vconv_f162f32(out0, reinterpret_cast<__ubuf__ half *>(hTmp0), repC, 1, 1, 8, 4);
            vconv_f162f32(out1, reinterpret_cast<__ubuf__ half *>(hTmp1), repC, 1, 1, 8, 4);
            vconv_f162f32(out2, reinterpret_cast<__ubuf__ half *>(hTmp2), repC, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
        }
        return cnt;
    }

    __aicore__ inline void PackYSegmentsInline(
        uint32_t curPos, uint32_t nSegs, const uint16_t *segOff, const uint16_t *segLen,
        __ubuf__ float *myY0, __ubuf__ float *myY1, __ubuf__ float *myY2, __ubuf__ int32_t *myQ,
        __ubuf__ float *cand0, __ubuf__ float *cand1, __ubuf__ float *cand2, __ubuf__ int32_t *candJ32) {
        __ubuf__ uint64_t *packMask = Ptr<uint64_t>(offWork_);
        SetFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        uint32_t words = (curPos + 63u) >> 6;
        for (uint32_t w = 0u; w < words; ++w) packMask[w] = 0ULL;
        for (uint32_t s = 0u; s < nSegs; ++s) {
            uint32_t p = segOff[s];
            uint32_t end = p + segLen[s];
            while (p < end) {
                uint32_t w = p >> 6;
                uint32_t bit = p & 63u;
                uint32_t avail = 64u - bit;
                uint32_t run = (end - p < avail) ? (end - p) : avail;
                uint64_t bits = (run == 64u) ? ~0ULL : (((1ULL << run) - 1ULL) << bit);
                packMask[w] |= bits;
                p += run;
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        SetMaskCount();
        set_vector_mask(0, curPos);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(myY0), reinterpret_cast<__ubuf__ uint32_t *>(cand0),
                  reinterpret_cast<__ubuf__ uint32_t *>(packMask), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(myY1), reinterpret_cast<__ubuf__ uint32_t *>(cand1),
                  reinterpret_cast<__ubuf__ uint32_t *>(packMask), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(myY2), reinterpret_cast<__ubuf__ uint32_t *>(cand2),
                  reinterpret_cast<__ubuf__ uint32_t *>(packMask), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(myQ),  reinterpret_cast<__ubuf__ uint32_t *>(candJ32),
                  reinterpret_cast<__ubuf__ uint32_t *>(packMask), 1, 1, 0, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
    }

    // =========================================================================
    // SHARED HOT STAGE 2 (ONE non-template ELF copy for BOTH <float> & <half>!):
    //   IS_K8=true  (TC4/TC10): unaligned right after CollectUnif3D (contiguous in 32KB L1I!)
    //   IS_K8=false (TC5/TC11): aligned(8192) -> disjoint 0x66000!
    // =========================================================================
    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void FixSelfHitsK8Cold(
        __ubuf__ int32_t *jSrc, __ubuf__ int32_t *subHitJ, __ubuf__ int32_t *hitExtra,
        __ubuf__ uint8_t *eqM, __ubuf__ int64_t *o0, __ubuf__ int64_t *o1,
        __ubuf__ int32_t *I32, __ubuf__ int32_t *negMask, __ubuf__ uint32_t *maskSlot8,
        __ubuf__ int32_t *idxR, uint32_t qOff, uint32_t qB, uint32_t totalE, uint32_t nSelf) {
        if (__builtin_expect(nSelf <= 2u, 1)) {
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(eqM);
            uint32_t wLim = (totalE + 63u) >> 6;
            uint64_t lastM = ((totalE & 63u) == 0u) ? ~0ULL : ((1ULL << (totalE & 63u)) - 1ULL);
            for (uint32_t w = 0u; w < wLim; ++w) {
                uint64_t m = m64[w];
                if (w + 1u == wLim) m &= lastM;
                while (m != 0ULL) {
                    uint32_t bit = FastCtz64(m);
                    m &= (m - 1ULL);
                    uint32_t pos = (w << 6) + bit;
                    uint32_t q = pos >> 3;
                    uint32_t k = pos & 7u;
                    __ubuf__ int32_t *row = jSrc + q * 8u;
                    for (uint32_t t = k; t < 7u; ++t) row[t] = row[t + 1u];
                    row[7u] = subHitJ[(qOff + q) * 16u + 8u];
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        } else {
            uint32_t qBA8 = AlignUp32U(qB, 8u);
            set_vector_mask(0, qB * 16u);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hitExtra),
                      reinterpret_cast<__ubuf__ uint32_t *>(subHitJ + qOff * 16u),
                      maskSlot8, 1, 1, 0, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            EmitSelfHitFix3DCold(jSrc, hitExtra, eqM,
                                 reinterpret_cast<__ubuf__ int32_t *>(o0),
                                 reinterpret_cast<__ubuf__ int32_t *>(o1),
                                 I32, reinterpret_cast<__ubuf__ uint8_t *>(negMask),
                                 idxR, 0u, qBA8, K_, nSelf);
        }
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void EmitUnpairedCold(
        __ubuf__ int32_t *subQ, __ubuf__ int64_t *o0, __ubuf__ int64_t *o1,
        uint32_t qOff, uint32_t qB, uint32_t kCur, uint16_t blksPerQ) {
        for (uint32_t q = 0u; q < qB; ++q) {
            uint64_t gmSlot = static_cast<uint64_t>(subQ[qOff + q]) * kCur;
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + gmSlot),
                            static_cast<__ubuf__ void *>(o0 + q * kCur), 0, 1, blksPerQ, 0, 0);
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + static_cast<uint64_t>(E_) + gmSlot),
                            static_cast<__ubuf__ void *>(o1 + q * kCur), 0, 1, blksPerQ, 0, 0);
        }
    }

    template <bool IS_K8>
    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void InitXYMasksUnif3D(
        const Unif3DState *st, __ubuf__ uint8_t *qMask, uint32_t qMaskRows) {
        __ubuf__ float *myY0      = Ptr<float>(offMyY0_);
        __ubuf__ float *myY1      = Ptr<float>(offMyY1_);
        __ubuf__ float *cand0     = Ptr<float>(offCand0_);
        __ubuf__ float *cand1     = Ptr<float>(offCand1_);
        __ubuf__ uint32_t *maskSlot8 = Ptr<uint32_t>(offWork_ + 4352u);
        float midX = 0.5f * (st->qMinX + st->qMaxX);
        float midY = 0.5f * (st->qMinY + st->qMaxY);
        float pad = st->pad;
        const uint8_t qAllRep = static_cast<uint8_t>((st->totalQ + 63u) >> 6);
        const uint8_t cAllRep = static_cast<uint8_t>((st->masterC + 63u) >> 6);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        if constexpr (IS_K8) {
            vector_dup(maskSlot8, 0x01000100u, 1, 1, 1, 8, 0);
        }
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(qMask), 0u,
                   static_cast<uint8_t>((qMaskRows * QMASK_STRIDE) >> 8), 1, 1, 8, 0);
        vcmpvs_lt(Ptr<uint8_t>(offWork_ + 0u),   myY0, midX, qAllRep, 1, 1, 8, 8);
        vcmpvs_ge(Ptr<uint8_t>(offWork_ + 128u), myY0, midX, qAllRep, 1, 1, 8, 8);
        vcmpvs_lt(Ptr<uint8_t>(offWork_ + 256u), myY1, midY, qAllRep, 1, 1, 8, 8);
        vcmpvs_ge(Ptr<uint8_t>(offWork_ + 384u), myY1, midY, qAllRep, 1, 1, 8, 8);
        if (st->masterC > 0u) {
            vcmpvs_le(Ptr<uint8_t>(offWork_ + 512u),  cand0, midX + pad, cAllRep, 1, 1, 8, 8);
            vcmpvs_ge(Ptr<uint8_t>(offWork_ + 1152u), cand0, midX - pad, cAllRep, 1, 1, 8, 8);
            vcmpvs_le(Ptr<uint8_t>(offWork_ + 1792u), cand1, midY + pad, cAllRep, 1, 1, 8, 8);
            vcmpvs_ge(Ptr<uint8_t>(offWork_ + 2432u), cand1, midY - pad, cAllRep, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void CheckAndFixSelfHitsK8Cold(
        __ubuf__ int32_t *jPack, __ubuf__ int32_t *Ibase32Raw, __ubuf__ int32_t *subHitJ,
        __ubuf__ int32_t *hitExtra, __ubuf__ uint8_t *eqM, __ubuf__ int64_t *o0, __ubuf__ int64_t *o1,
        __ubuf__ int32_t *I32, __ubuf__ int32_t *negMask, __ubuf__ uint32_t *maskSlot8,
        __ubuf__ int32_t *idxR, uint32_t qOff, uint32_t qB, uint32_t totalE) {
        __ubuf__ int32_t *diffI = negMask;
        __ubuf__ float *diffF = reinterpret_cast<__ubuf__ float *>(I32);
        uint8_t dRep = static_cast<uint8_t>((totalE + 63u) >> 6);
        vector_dup(diffF, 1.0f, dRep, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, totalE);
        vsub(diffI, jPack, Ibase32Raw, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vconv_s322f32(diffF, diffI, 1, 1, 1, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
        vcmpvs_eq(eqM, diffF, 0.0f, dRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        set_vector_mask(0, totalE);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(o0),
                  reinterpret_cast<__ubuf__ uint32_t *>(diffI),
                  reinterpret_cast<__ubuf__ uint32_t *>(eqM), 1, 1, 0, 8, 8);
        uint32_t nSelf = static_cast<uint32_t>(get_rsvd_cnt());
        if (__builtin_expect(nSelf > 0u, 0)) {
            FixSelfHitsK8Cold(jPack, subHitJ, hitExtra, eqM, o0, o1,
                              I32, negMask, maskSlot8, idxR, qOff, qB, totalE, nSelf);
        } else {
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void EmitMultiBatchK8Cold(
        __ubuf__ int32_t *curSubQ, __ubuf__ int32_t *subHitJ, __ubuf__ int32_t *Ibase32Raw,
        __ubuf__ int32_t *I32, __ubuf__ int32_t *negMask, __ubuf__ int32_t *jPack,
        __ubuf__ int32_t *hitExtra, __ubuf__ uint8_t *eqM, __ubuf__ uint32_t *maskSlot8,
        __ubuf__ int32_t *idxR, __ubuf__ int64_t *o0, __ubuf__ int64_t *o1,
        uint32_t sQ, uint32_t pp, uint32_t bankBusy, bool usePairedDma, uint16_t sGap, uint16_t dGap) {
        event_t pev = (pp == 0u) ? EVENT_ID2 : EVENT_ID3;
        event_t qev = (pp == 0u) ? EVENT_ID5 : EVENT_ID6;
        if (bankBusy & (1u << pp)) {
            WaitFlag<HardEvent::MTE3_V>(pev);
        }
        WaitFlag<HardEvent::V_S>(qev);
        for (uint32_t qOff = 0u; qOff < sQ; qOff += 64u) {
            uint32_t qB = (sQ - qOff > 64u) ? 64u : (sQ - qOff);
            uint32_t totalE = qB * 8u;
            SetMaskNorm();
            set_vector_mask(-1, -1);
            uint8_t bRep = static_cast<uint8_t>((qB + 7u) >> 3);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32Raw),
                  reinterpret_cast<__ubuf__ uint32_t *>(curSubQ + qOff), 1u, 8u, bRep);
            set_vector_mask(0ULL, 0xFFULL);
            vadds(jPack, subHitJ + qOff * 16u, static_cast<int32_t>(0),
                  static_cast<uint8_t>(qB), 1, 1, 1, 2);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            if (ignoreSame_) {
                CheckAndFixSelfHitsK8Cold(jPack, Ibase32Raw, subHitJ, hitExtra, eqM,
                                          o0, o1, I32, negMask, maskSlot8, idxR, qOff, qB, totalE);
            }
            ConvertJ32AndIbaseToOut64(o0, o1, I32, negMask, Ibase32Raw, jPack, totalE);
            SetFlag<HardEvent::V_MTE3>(pev);
            WaitFlag<HardEvent::V_MTE3>(pev);
            if (__builtin_expect(usePairedDma, 1)) {
                for (uint32_t q = 0u; q < qB; ++q) {
                    uint64_t s0 = static_cast<uint64_t>(curSubQ[qOff + q]) * 8u;
                    copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + s0),
                                    static_cast<__ubuf__ void *>(o0 + q * 8u),
                                    0, 2, 2u, sGap, dGap);
                }
            } else {
                EmitUnpairedCold(curSubQ, o0, o1, qOff, qB, 8u, 2u);
            }
            SetFlag<HardEvent::MTE3_V>(pev);
            WaitFlag<HardEvent::MTE3_V>(pev);
        }
        SetFlag<HardEvent::S_V>(qev);
        WaitFlag<HardEvent::S_V>(qev);
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void FlushPendingEmitK8Done(
        __ubuf__ int32_t *psq, __ubuf__ int64_t *po0, __ubuf__ int64_t *po1,
        uint32_t qCnt, uint32_t prev, bool usePairedDma, uint16_t sGap, uint16_t dGap) {
        event_t pev = (prev == 0u) ? EVENT_ID2 : EVENT_ID3;
        event_t qev = (prev == 0u) ? EVENT_ID5 : EVENT_ID6;
        WaitFlag<HardEvent::V_S>(qev);
        WaitFlag<HardEvent::V_MTE3>(pev);
        if (__builtin_expect(usePairedDma, 1)) {
            for (uint32_t q = 0u; q < qCnt; ++q) {
                uint64_t s0 = static_cast<uint64_t>(psq[q]) * 8u;
                copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + s0),
                                static_cast<__ubuf__ void *>(po0 + q * 8u),
                                0, 2, 2u, sGap, dGap);
            }
        } else {
            EmitUnpairedCold(psq, po0, po1, 0u, qCnt, 8u, 2u);
        }
        SetFlag<HardEvent::MTE3_V>(pev);
        SetFlag<HardEvent::S_V>(qev);
    }

    // Shared Single-Copy Stage-2 K8 Solver (TC4 / TC10):
    //   - Ultra-slim 3-variable Deferred Cross-SubBox Ping-Pong MTE3 (pendQB, pp, bankBusy)!
    //   - Zero for(qOff) loop on hot path (sQ <= 64); rare sQ > 64 & ignoreSame_ outlined to .text.cold!
    __attribute__((noinline, hot, aligned(64), section(".text.hot.u3d"))) __aicore__ bool SolveAndEmitUnif3DK8(const Unif3DState *st) {
        static constexpr uint32_t NZ_CUR = 5u;
        static constexpr uint32_t SUB_C_CUR = SUB_C_K8;
        static constexpr uint32_t MAX_BURST_CUR = 8u;
        static constexpr uint32_t QMASK_ROWS = 16u;
        static constexpr uint32_t K_CUR = 8u;
        static constexpr uint16_t blksPerQ = 2u;

        const uint32_t totalQ = st->totalQ;
        const uint32_t masterC = st->masterC;
        const float pad = st->pad;

        __ubuf__ float *myY0      = Ptr<float>(offMyY0_);
        __ubuf__ float *myY1      = Ptr<float>(offMyY1_);
        __ubuf__ float *myY2      = Ptr<float>(offMyY2_);
        __ubuf__ int32_t *myQ     = Ptr<int32_t>(offMyQ_);
        __ubuf__ float *cand0     = Ptr<float>(offCand0_);
        __ubuf__ float *cand1     = Ptr<float>(offCand1_);
        __ubuf__ float *cand2     = Ptr<float>(offCand2_);
        __ubuf__ int16_t *candJ16 = Ptr<int16_t>(offCandJ_);
        __ubuf__ int32_t *idxR    = Ptr<int32_t>(OFF_IDXRAMP);

        __ubuf__ int64_t *out0Bank[2] = {Ptr<int64_t>(OFF_OUT0A), Ptr<int64_t>(OFF_OUT0B)};
        __ubuf__ int64_t *out1Bank[2] = {Ptr<int64_t>(OFF_OUT1A), Ptr<int64_t>(OFF_OUT1B)};

        __ubuf__ uint8_t *qXY[4];
        __ubuf__ uint8_t *cXY[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            qXY[i] = Ptr<uint8_t>(offWork_ + i * 128u);
            cXY[i] = Ptr<uint8_t>(offWork_ + 512u + i * 640u);
        }
        __ubuf__ uint8_t *mTmp0      = Ptr<uint8_t>(offWork_ + 3072u);
        __ubuf__ uint8_t *mTmp1      = Ptr<uint8_t>(offWork_ + 3712u);
        __ubuf__ uint32_t *maskSlot8 = Ptr<uint32_t>(offWork_ + 4352u);

        const uint32_t offXyY = offWork_ + 4608u;
        __ubuf__ float *xyY0     = Ptr<float>(offXyY);
        __ubuf__ float *xyY1     = xyY0 + xyQCap_;
        __ubuf__ float *xyY2     = xyY1 + xyQCap_;
        __ubuf__ int32_t *xyQ    = reinterpret_cast<__ubuf__ int32_t *>(xyY2 + xyQCap_);
        const uint32_t offXyC    = offXyY + xyQCap_ * 16u;
        __ubuf__ float *xyC0     = Ptr<float>(offXyC);
        __ubuf__ float *xyC1     = xyC0 + xyCCap_;
        __ubuf__ float *xyC2     = xyC1 + xyCCap_;
        __ubuf__ int16_t *xyCJ16 = reinterpret_cast<__ubuf__ int16_t *>(xyC2 + xyCCap_);
        const uint32_t offZMasks = offXyC + xyCCap_ * 14u;
        __ubuf__ uint8_t *zqLt[4], *zqGe[4], *zcLe[4], *zcGe[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            zqLt[i] = Ptr<uint8_t>(offZMasks + i * 32u);
            zqGe[i] = Ptr<uint8_t>(offZMasks + 128u + i * 32u);
            zcLe[i] = Ptr<uint8_t>(offZMasks + 256u + i * 256u);
            zcGe[i] = Ptr<uint8_t>(offZMasks + 1280u + i * 256u);
        }
        __ubuf__ uint8_t *zmTmp0 = Ptr<uint8_t>(offZMasks + 2304u);
        __ubuf__ uint8_t *zmTmp1 = Ptr<uint8_t>(offZMasks + 2560u);

        const uint32_t offSubY   = offZMasks + 2816u;
        __ubuf__ float *subY0    = Ptr<float>(offSubY);
        __ubuf__ float *subY1    = subY0 + subQCap_;
        __ubuf__ float *subY2    = subY1 + subQCap_;
        __ubuf__ int32_t *subQ0  = reinterpret_cast<__ubuf__ int32_t *>(subY2 + subQCap_);
        const uint32_t offSubHitJ = offSubY + subQCap_ * 16u;
        __ubuf__ int32_t *subHitJ = Ptr<int32_t>(offSubHitJ);

        const uint32_t offSubScr   = offSubHitJ + subQCap_ * 64u;
        const uint32_t offSubC     = ((offSubScr + 255u) & ~511u) + 256u;
        const uint32_t offSubC1    = (offSubC + SUB_C_CUR * 4u + 511u) & ~511u;
        const uint32_t offSubC2    = (offSubC1 + SUB_C_CUR * 4u + 511u) & ~511u;
        const uint32_t offSubCJ    = offSubC2 + SUB_C_CUR * 4u;
        __ubuf__ float *subC0      = Ptr<float>(offSubC);
        __ubuf__ float *subC1      = Ptr<float>(offSubC1);
        __ubuf__ float *subC2      = Ptr<float>(offSubC2);
        __ubuf__ int16_t *subCJ16  = Ptr<int16_t>(offSubCJ);
        const uint32_t offEvalBase = (offSubCJ + (SUB_C_CUR + 64u) * 2u + 1023u) & ~1023u;
        const uint32_t panelBytes  = MAX_BURST_CUR * SUB_C_CUR * 4u;
        constexpr uint32_t hitTmpBytes = 10240u;
        const uint32_t hitBufBytes = hitTmpBytes + subQCap_ * 32u;
        __ubuf__ float *dBase      = Ptr<float>(offEvalBase);
        __ubuf__ float *tmpBase    = Ptr<float>(offEvalBase + panelBytes + 256u);
        __ubuf__ int16_t *hitTmp16 = Ptr<int16_t>(offEvalBase + 2u * panelBytes + 256u);
        __ubuf__ int16_t *subHitJ16 = Ptr<int16_t>(offEvalBase + 2u * panelBytes + 256u + hitTmpBytes);
        __ubuf__ uint8_t *qMask    = Ptr<uint8_t>(offEvalBase + 2u * panelBytes + 256u + hitBufBytes);
        const uint32_t offSentEnd  = offEvalBase + 2u * panelBytes + 256u + hitBufBytes + QMASK_ROWS * QMASK_STRIDE;
        const uint32_t offBrcY     = ((offSentEnd + 383u) & ~511u) + 128u;
        __ubuf__ float *brcY0      = Ptr<float>(offBrcY);
        __ubuf__ float *brcY1      = Ptr<float>(offBrcY + 1024u);
        __ubuf__ float *brcY2      = Ptr<float>(offBrcY + 2048u);
        const uint32_t offSubQ1    = (offBrcY + 2560u + 511u) & ~511u;
        __ubuf__ int32_t *subQBank[2] = {subQ0, Ptr<int32_t>(offSubQ1)};

        __ubuf__ int32_t *Ibase32Raw = Ptr<int32_t>(offSubScr + 0u);
        __ubuf__ int32_t *I32        = Ptr<int32_t>(offSubScr + 3072u);
        __ubuf__ int32_t *negMask    = Ptr<int32_t>(offSubScr + 5120u);
        __ubuf__ int32_t *jPack      = Ptr<int32_t>(offSubScr + 7168u);
        __ubuf__ int32_t *hitExtra   = Ptr<int32_t>(offSubScr + 9216u);
        __ubuf__ uint8_t *eqM        = Ptr<uint8_t>(offSubScr + 9728u);

        float zSpan = st->qMaxZ - st->qMinZ;
        float zCut[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            zCut[k] = st->qMinZ + (U2F(k + 1u) * 0.20f) * zSpan;
        }

        const uint8_t qAllRep = static_cast<uint8_t>((totalQ + 63u) >> 6);
        const uint32_t qMaskU16 = static_cast<uint32_t>(qAllRep) * 4u;
        const uint8_t cAllRep = static_cast<uint8_t>((masterC + 63u) >> 6);
        const uint32_t cMaskU16 = static_cast<uint32_t>(cAllRep) * 4u;
        const bool usePairedDma = (E_ >= K_CUR) && (((E_ - K_CUR) >> 2) <= 65535u);
        const uint16_t pairSrcGap = static_cast<uint16_t>(128u - blksPerQ);
        const uint16_t pairDstGap = usePairedDma ? static_cast<uint16_t>((E_ - K_CUR) >> 2) : 0u;
        float nanVal = NanFloat();

        InitXYMasksUnif3D<true>(st, qMask, QMASK_ROWS);

        uint32_t prevSentBit = 0xFFFFFFFFu;
        uint32_t pendQB = 0u;
        uint32_t pp = 0u;
        uint32_t bankBusy = 0u;
        bool retOk = true;

        #pragma nounroll
        for (uint32_t xy = 0u; xy < 4u; ++xy) {
            uint32_t ox = xy & 1u, oy = xy >> 1;

            SetMaskCount();
            set_vector_mask(0, qMaskU16);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mTmp0),
                 reinterpret_cast<__ubuf__ uint16_t *>(qXY[ox]),
                 reinterpret_cast<__ubuf__ uint16_t *>(qXY[2u + oy]), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, totalQ);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyY0),
                      reinterpret_cast<__ubuf__ uint32_t *>(myY0),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            uint32_t nXyQ = static_cast<uint32_t>(get_rsvd_cnt());
            if (nXyQ == 0u) continue;
            if (__builtin_expect(nXyQ > xyQCap_, 0)) goto fail_exit;
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyY1),
                      reinterpret_cast<__ubuf__ uint32_t *>(myY1),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyY2),
                      reinterpret_cast<__ubuf__ uint32_t *>(myY2),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyQ),
                      reinterpret_cast<__ubuf__ uint32_t *>(myQ),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            PipeBarrier<PIPE_V>();

            uint32_t nXyC = 0u;
            if (masterC > 0u) {
                set_vector_mask(0, cMaskU16);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mTmp1),
                     reinterpret_cast<__ubuf__ uint16_t *>(cXY[ox]),
                     reinterpret_cast<__ubuf__ uint16_t *>(cXY[2u + oy]), 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                set_vector_mask(0, masterC);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyC0),
                          reinterpret_cast<__ubuf__ uint32_t *>(cand0),
                          reinterpret_cast<__ubuf__ uint32_t *>(mTmp1), 1, 1, 0, 8, 8);
                nXyC = static_cast<uint32_t>(get_rsvd_cnt());
                if (__builtin_expect(nXyC > xyCCap_, 0)) goto fail_exit;
                if (nXyC > 0u) {
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyC1),
                              reinterpret_cast<__ubuf__ uint32_t *>(cand1),
                              reinterpret_cast<__ubuf__ uint32_t *>(mTmp1), 1, 1, 0, 8, 8);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyC2),
                              reinterpret_cast<__ubuf__ uint32_t *>(cand2),
                              reinterpret_cast<__ubuf__ uint32_t *>(mTmp1), 1, 1, 0, 8, 8);
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xyCJ16),
                              reinterpret_cast<__ubuf__ uint16_t *>(candJ16),
                              reinterpret_cast<__ubuf__ uint16_t *>(mTmp1), 1, 1, 0, 8, 8);
                }
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            const uint8_t xqRep = static_cast<uint8_t>((nXyQ + 63u) >> 6);
            const uint32_t xqMaskU16 = static_cast<uint32_t>(xqRep) * 4u;
            const uint8_t xcRep = static_cast<uint8_t>((nXyC + 63u) >> 6);
            const uint32_t xcMaskU16 = static_cast<uint32_t>(xcRep) * 4u;

            #pragma nounroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                float zk = zCut[k];
                vcmpvs_lt(zqLt[k], xyY2, zk, xqRep, 1, 1, 8, 8);
                vcmpvs_ge(zqGe[k], xyY2, zk, xqRep, 1, 1, 8, 8);
                if (nXyC > 0u) {
                    vcmpvs_le(zcLe[k], xyC2, zk + pad, xcRep, 1, 1, 8, 8);
                    vcmpvs_ge(zcGe[k], xyC2, zk - pad, xcRep, 1, 1, 8, 8);
                }
            }
            PipeBarrier<PIPE_V>();
            vmuls(xyY0, xyY0, -1.0f, xqRep, 1, 1, 8, 8);
            vmuls(xyY1, xyY1, -1.0f, xqRep, 1, 1, 8, 8);
            vmuls(xyY2, xyY2, -1.0f, xqRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t sz = 0u; sz < NZ_CUR; ++sz) {
                __ubuf__ uint8_t *qZMask;
                SetMaskCount();
                if (sz == 0u) {
                    qZMask = zqLt[0];
                } else if (sz + 1u == NZ_CUR) {
                    qZMask = zqGe[3];
                } else {
                    set_vector_mask(0, xqMaskU16);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(zmTmp0),
                         reinterpret_cast<__ubuf__ uint16_t *>(zqGe[sz - 1u]),
                         reinterpret_cast<__ubuf__ uint16_t *>(zqLt[sz]), 1, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    qZMask = zmTmp0;
                }
                set_vector_mask(0, nXyQ);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subY0),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyY0),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                uint32_t sQ = static_cast<uint32_t>(get_rsvd_cnt());
                if (sQ == 0u) continue;
                if (__builtin_expect(sQ > subQCap_, 0)) goto fail_exit;

                const uint32_t ppBit = 1u << pp;
                if (bankBusy & ppBit) {
                    WaitFlag<HardEvent::S_V>(pp == 0u ? EVENT_ID5 : EVENT_ID6);
                }
                __ubuf__ int32_t *curSubQ = subQBank[pp];
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subY1),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyY1),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subY2),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyY2),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(curSubQ),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyQ),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(pp == 0u ? EVENT_ID5 : EVENT_ID6);

                uint32_t sC = 0u;
                if (nXyC > 0u) {
                    __ubuf__ uint8_t *cZMask;
                    if (sz == 0u) {
                        cZMask = zcLe[0];
                    } else if (sz + 1u == NZ_CUR) {
                        cZMask = zcGe[3];
                    } else {
                        set_vector_mask(0, xcMaskU16);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(zmTmp1),
                             reinterpret_cast<__ubuf__ uint16_t *>(zcGe[sz - 1u]),
                             reinterpret_cast<__ubuf__ uint16_t *>(zcLe[sz]), 1, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        cZMask = zmTmp1;
                    }
                    set_vector_mask(0, nXyC);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subC0),
                              reinterpret_cast<__ubuf__ uint32_t *>(xyC0),
                              reinterpret_cast<__ubuf__ uint32_t *>(cZMask), 1, 1, 0, 8, 8);
                    sC = static_cast<uint32_t>(get_rsvd_cnt());
                    if (sC > 0u && sC <= SUB_C_CUR) {
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subC1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(xyC1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(cZMask), 1, 1, 0, 8, 8);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subC2),
                                  reinterpret_cast<__ubuf__ uint32_t *>(xyC2),
                                  reinterpret_cast<__ubuf__ uint32_t *>(cZMask), 1, 1, 0, 8, 8);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(subCJ16),
                                  reinterpret_cast<__ubuf__ uint16_t *>(xyCJ16),
                                  reinterpret_cast<__ubuf__ uint16_t *>(cZMask), 1, 1, 0, 8, 8);
                    }
                }
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();

                if (sC == 0u) {
                    vector_dup(subHitJ, static_cast<int32_t>(-1), static_cast<uint8_t>((sQ * 16u + 63u) >> 6), 1, 1, 8, 0);
                    PipeBarrier<PIPE_V>();
                } else if (__builtin_expect(sC > SUB_C_CUR, 0)) {
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    EvalSubFromXyCold(subY0, subY1, subY2, sQ, xyC0, xyC1, xyC2, xyCJ16, nXyC,
                                      subHitJ, dBase, tmpBase, qMask);
                    prevSentBit = 0xFFFFFFFFu;
                } else {
                    const uint32_t aligned = (sC + 63u) & ~63u;
                    const uint8_t rep = static_cast<uint8_t>(aligned >> 6);
                    const uint8_t dstRepStr = static_cast<uint8_t>(rep << 3);
                    const uint32_t hitStride = aligned + 64u;
                    const uint8_t hitStrideBlks16 = static_cast<uint8_t>(hitStride >> 4);

                    if ((sQ & 15u) != 0u) {
                        uint32_t qTail16 = sQ & ~15u;
                        set_vector_mask(0ULL, 0xFFFFULL & ~((1ULL << (sQ & 15u)) - 1ULL));
                        __ubuf__ float *syP[3] = {subY0 + qTail16, subY1 + qTail16, subY2 + qTail16};
                        #pragma nounroll
                        for (uint32_t a = 0u; a < 3u; ++a) vector_dup(syP[a], 0.0f, 1, 1, 1, 8, 0);
                        set_vector_mask(-1, -1);
                    }
                    const uint32_t tRem = sC & 63u;
                    if (tRem > 0u) {
                        set_vector_mask(0ULL, ~((1ULL << tRem) - 1ULL));
                        vector_dup(subC0 + (sC & ~63u), nanVal, 1, 1, 1, 8, 0);
                        vector_dup(subCJ16 + (sC & ~63u), static_cast<int16_t>(0), 1, 1, 1, 8, 0);
                        set_vector_mask(-1, -1);
                    }
                    const uint32_t curSentBit = aligned >> 5;
                    if (curSentBit != prevSentBit) {
                        if (prevSentBit != 0xFFFFFFFFu) {
                            set_vector_mask(0ULL, 1ULL << prevSentBit);
                            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(qMask), 0u,
                                       static_cast<uint8_t>(QMASK_ROWS), 1, 1, 4, 0);
                        }
                        set_vector_mask(0ULL, 1ULL << curSentBit);
                        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(qMask), 0xFFFFFFFFu,
                                   static_cast<uint8_t>(QMASK_ROWS), 1, 1, 4, 0);
                        set_vector_mask(-1, -1);
                        prevSentBit = curSentBit;
                    }
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vector_dup(subCJ16 + aligned, static_cast<int16_t>(-32768), 1, 1, 1, 8, 0);
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();

                    const uint32_t qStep = (aligned <= 256u) ? 16u : 8u;
                    #pragma nounroll
                    for (uint32_t p = 0u; p < sQ; p += qStep) {
                        uint32_t burst = (sQ - p > qStep) ? qStep : (sQ - p);
                        uint8_t b8 = static_cast<uint8_t>(burst);
                        uint8_t totRep = static_cast<uint8_t>(burst * static_cast<uint32_t>(rep));
                        uint8_t brcRep = static_cast<uint8_t>((burst + 7u) >> 3);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY0),
                              reinterpret_cast<__ubuf__ uint32_t *>(subY0 + p), 1, 8, brcRep);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY1),
                              reinterpret_cast<__ubuf__ uint32_t *>(subY1 + p), 1, 8, brcRep);
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY2),
                              reinterpret_cast<__ubuf__ uint32_t *>(subY2 + p), 1, 8, brcRep);
                        PipeBarrier<PIPE_V>();
                        #pragma nounroll
                        for (uint32_t r = 0u; r < static_cast<uint32_t>(rep); ++r) {
                            vadd(dBase + r * 64u, subC0 + r * 64u, brcY0, b8, 1, 1, 0, dstRepStr, 0, 1);
                            vadd(tmpBase + r * 64u, subC1 + r * 64u, brcY1, b8, 1, 1, 0, dstRepStr, 0, 1);
                        }
                        PipeBarrier<PIPE_V>();
                        vmul(dBase, dBase, dBase, totRep, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vmla(dBase, tmpBase, tmpBase, totRep, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        #pragma nounroll
                        for (uint32_t r = 0u; r < static_cast<uint32_t>(rep); ++r) {
                            vadd(tmpBase + r * 64u, subC2 + r * 64u, brcY2, b8, 1, 1, 0, dstRepStr, 0, 1);
                        }
                        PipeBarrier<PIPE_V>();
                        vmla(dBase, tmpBase, tmpBase, totRep, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        #pragma nounroll
                        for (uint32_t b = 0u; b < burst; ++b) {
                            vcmpvs_le(qMask + b * QMASK_STRIDE, dBase + b * aligned, r2_, rep, 1, 1, 8, 8);
                        }
                        PipeBarrier<PIPE_V>();
                        SetMaskCount();
                        set_vector_mask(0, aligned + 32u);
                        #pragma nounroll
                        for (uint32_t b = 0u; b < burst; ++b) {
                            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + b * hitStride),
                                      reinterpret_cast<__ubuf__ uint16_t *>(subCJ16),
                                      reinterpret_cast<__ubuf__ uint16_t *>(qMask + b * QMASK_STRIDE),
                                      1, 1, 0, 8, 8);
                        }
                        SetMaskNorm();
                        PipeBarrier<PIPE_V>();
                        set_vector_mask(0ULL, 0xFFFFULL);
                        vadds(subHitJ16 + p * 16u, hitTmp16, static_cast<int16_t>(0),
                              b8, 1, 1, 1, hitStrideBlks16);
                        set_vector_mask(-1, -1);
                    }
                    PipeBarrier<PIPE_V>();
                    const uint8_t wRep = static_cast<uint8_t>((sQ * 16u + 63u) >> 6);
                    vconv_s162f32(dBase, subHitJ16, wRep, 1, 1, 8, 4);
                    PipeBarrier<PIPE_V>();
                    vadds(dBase, dBase, 32767.0f, wRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vconv_f322s32z(subHitJ, dBase, wRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                }

                // SINGLE inline deferred MTE3 flush for previous sub-box (prev = pp ^ 1u):
                if (pendQB != 0u) {
                    const uint32_t prev = pp ^ 1u;
                    event_t pev = (prev == 0u) ? EVENT_ID2 : EVENT_ID3;
                    event_t qev = (prev == 0u) ? EVENT_ID5 : EVENT_ID6;
                    WaitFlag<HardEvent::V_S>(qev);
                    WaitFlag<HardEvent::V_MTE3>(pev);
                    __ubuf__ int64_t *po0 = out0Bank[prev];
                    __ubuf__ int32_t *psq = subQBank[prev];
                    if (__builtin_expect(usePairedDma, 1)) {
                        for (uint32_t q = 0u; q < pendQB; ++q) {
                            uint64_t s0 = static_cast<uint64_t>(psq[q]) * 8u;
                            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + s0),
                                            static_cast<__ubuf__ void *>(po0 + q * 8u),
                                            0, 2, 2u, pairSrcGap, pairDstGap);
                        }
                    } else {
                        EmitUnpairedCold(psq, po0, out1Bank[prev], 0u, pendQB, 8u, 2u);
                    }
                    SetFlag<HardEvent::MTE3_V>(pev);
                    SetFlag<HardEvent::S_V>(qev);
                    bankBusy |= (1u << prev);
                    pendQB = 0u;
                }

                if (__builtin_expect(sQ > 64u, 0)) {
                    EmitMultiBatchK8Cold(curSubQ, subHitJ, Ibase32Raw, I32, negMask, jPack,
                                         hitExtra, eqM, maskSlot8, idxR, out0Bank[pp], out1Bank[pp],
                                         sQ, pp, bankBusy, usePairedDma, pairSrcGap, pairDstGap);
                    bankBusy &= ~ppBit;
                    continue;
                }

                uint32_t totalE = sQ * K_CUR;
                SetMaskNorm();
                set_vector_mask(-1, -1);
                uint8_t bRep = static_cast<uint8_t>((sQ + 7u) >> 3);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32Raw),
                      reinterpret_cast<__ubuf__ uint32_t *>(curSubQ), 1u, 8u, bRep);
                set_vector_mask(0ULL, 0xFFULL);
                vadds(jPack, subHitJ, static_cast<int32_t>(0), static_cast<uint8_t>(sQ), 1, 1, 1, 2);
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();

                if (bankBusy & ppBit) {
                    WaitFlag<HardEvent::MTE3_V>(pp == 0u ? EVENT_ID2 : EVENT_ID3);
                    bankBusy &= ~ppBit;
                }

                if (__builtin_expect(ignoreSame_, 0)) {
                    CheckAndFixSelfHitsK8Cold(jPack, Ibase32Raw, subHitJ, hitExtra, eqM,
                                              out0Bank[pp], out1Bank[pp], I32, negMask, maskSlot8,
                                              idxR, 0u, sQ, totalE);
                }

                ConvertJ32AndIbaseToOut64(out0Bank[pp], out1Bank[pp], I32, negMask, Ibase32Raw, jPack, totalE);
                SetFlag<HardEvent::V_MTE3>(pp == 0u ? EVENT_ID2 : EVENT_ID3);
                pendQB = sQ;
                pp ^= 1u;
            }
        }

        goto done_exit;
    fail_exit:
        SetMaskNorm();
        set_vector_mask(-1, -1);
        retOk = false;
    done_exit:
        if (pendQB != 0u) {
            const uint32_t prev = pp ^ 1u;
            FlushPendingEmitK8Done(subQBank[prev], out0Bank[prev], out1Bank[prev],
                                   pendQB, prev, usePairedDma, pairSrcGap, pairDstGap);
            bankBusy |= (1u << prev);
        }
        if (bankBusy & 1u) {
            WaitFlag<HardEvent::S_V>(EVENT_ID5);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
        if (bankBusy & 2u) {
            WaitFlag<HardEvent::S_V>(EVENT_ID6);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        }
        return retOk;
    }

    // Shared Single-Copy Stage-2 K16 Solver (TC5 / TC11):
    //   - aligned(64) -> %16KB ~= 0x1c00..0x2f54, strictly disjoint mod-16KB from BOTH Collect<float,false> (0x3c000) & Collect<half,false> (0x48000)!
    __attribute__((noinline, hot, aligned(64), section(".text.hot.u3d"))) __aicore__ bool SolveAndEmitUnif3DK16(const Unif3DState *st) {
        return SolveAndEmitUnif3DImpl<false>(st);
    }

    // Stage-2 hot solver implementation (Exp 4 FINAL: 4x5x2 outer + K8 2x2x5Z / K16 2x2x4Z + %512==128 brcY + 16KB L1I lock!)
    template <bool IS_K8>
    __aicore__ __attribute__((always_inline)) inline bool SolveAndEmitUnif3DImpl(const Unif3DState *st) {
        static constexpr uint32_t NZ_CUR = IS_K8 ? 5u : 4u;
        static constexpr uint32_t SUB_C_CUR = IS_K8 ? SUB_C_K8 : SUB_C_K16;
        static constexpr uint32_t MAX_BURST_CUR = IS_K8 ? 8u : 4u;
        static constexpr uint32_t QMASK_ROWS = IS_K8 ? 16u : 4u;
        const uint32_t totalQ = st->totalQ;
        const uint32_t masterC = st->masterC;
        const float pad = st->pad;

        __ubuf__ float *myY0      = Ptr<float>(offMyY0_);
        __ubuf__ float *myY1      = Ptr<float>(offMyY1_);
        __ubuf__ float *myY2      = Ptr<float>(offMyY2_);
        __ubuf__ int32_t *myQ     = Ptr<int32_t>(offMyQ_);
        __ubuf__ float *cand0     = Ptr<float>(offCand0_);
        __ubuf__ float *cand1     = Ptr<float>(offCand1_);
        __ubuf__ float *cand2     = Ptr<float>(offCand2_);
        __ubuf__ int16_t *candJ16 = Ptr<int16_t>(offCandJ_);
        __ubuf__ int32_t *idxR    = Ptr<int32_t>(OFF_IDXRAMP);

        __ubuf__ int64_t *out0Bank[2] = {Ptr<int64_t>(OFF_OUT0A), Ptr<int64_t>(OFF_OUT0B)};
        __ubuf__ int64_t *out1Bank[2] = {Ptr<int64_t>(OFF_OUT1A), Ptr<int64_t>(OFF_OUT1B)};

        // Persistent Phase-3 tables inside offWork_ (0 .. +4,608)
        __ubuf__ uint8_t *qXY[4];
        __ubuf__ uint8_t *cXY[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            qXY[i] = Ptr<uint8_t>(offWork_ + i * 128u);              // 512 B (1024b >= 768)
            cXY[i] = Ptr<uint8_t>(offWork_ + 512u + i * 640u);       // 2,560 B (5120b >= 4864)
        }
        __ubuf__ uint8_t *mTmp0       = Ptr<uint8_t>(offWork_ + 3072u);  //   640 B
        __ubuf__ uint8_t *mTmp1       = Ptr<uint8_t>(offWork_ + 3712u);  //   640 B
        __ubuf__ uint32_t *maskSlot8  = Ptr<uint32_t>(offWork_ + 4352u); //   256 B (-> +4,608)

        const uint32_t offXyY = offWork_ + 4608u;
        __ubuf__ float *xyY0          = Ptr<float>(offXyY);
        __ubuf__ float *xyY1          = xyY0 + xyQCap_;
        __ubuf__ float *xyY2          = xyY1 + xyQCap_;
        __ubuf__ int32_t *xyQ         = reinterpret_cast<__ubuf__ int32_t *>(xyY2 + xyQCap_);
        const uint32_t offXyC = offXyY + xyQCap_ * 16u;
        __ubuf__ float *xyC0          = Ptr<float>(offXyC);
        __ubuf__ float *xyC1          = xyC0 + xyCCap_;
        __ubuf__ float *xyC2          = xyC1 + xyCCap_;
        __ubuf__ int16_t *xyCJ16      = reinterpret_cast<__ubuf__ int16_t *>(xyC2 + xyCCap_);
        const uint32_t offZMasks = offXyC + xyCCap_ * 14u;
        __ubuf__ uint8_t *zqLt[4], *zqGe[4], *zcLe[4], *zcGe[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            zqLt[i] = Ptr<uint8_t>(offZMasks + i * 32u);
            zqGe[i] = Ptr<uint8_t>(offZMasks + 128u + i * 32u);
            zcLe[i] = Ptr<uint8_t>(offZMasks + 256u + i * 256u);
            zcGe[i] = Ptr<uint8_t>(offZMasks + 1280u + i * 256u);
        }
        __ubuf__ uint8_t *zmTmp0      = Ptr<uint8_t>(offZMasks + 2304u); //   256 B
        __ubuf__ uint8_t *zmTmp1      = Ptr<uint8_t>(offZMasks + 2560u); //   256 B (-> +2,816)

        const uint32_t offSubY = offZMasks + 2816u;
        __ubuf__ float *subY0         = Ptr<float>(offSubY);
        __ubuf__ float *subY1         = subY0 + subQCap_;
        __ubuf__ float *subY2         = subY1 + subQCap_;
        __ubuf__ int32_t *subQ        = reinterpret_cast<__ubuf__ int32_t *>(subY2 + subQCap_);
        const uint32_t offSubHitJ = offSubY + subQCap_ * 16u;
        __ubuf__ int32_t *subHitJ     = Ptr<int32_t>(offSubHitJ);

        // Overlay 2A: 3-Way Bank-Group-Separated Sub-Box Eval:
        //   dBase / subC1 / subC2 (%512==0), brcY0/1/2 (%512==128), tmpBase / subC0 (%512==256)
        const uint32_t offSubScr      = offSubHitJ + subQCap_ * 64u;
        const uint32_t offSubC        = ((offSubScr + 255u) & ~511u) + 256u; // %512 == 256
        const uint32_t offSubC1       = (offSubC + SUB_C_CUR * 4u + 511u) & ~511u; // %512 == 0
        const uint32_t offSubC2       = (offSubC1 + SUB_C_CUR * 4u + 511u) & ~511u; // %512 == 0
        const uint32_t offSubCJ       = offSubC2 + SUB_C_CUR * 4u;
        __ubuf__ float *subC0         = Ptr<float>(offSubC);
        __ubuf__ float *subC1         = Ptr<float>(offSubC1);
        __ubuf__ float *subC2         = Ptr<float>(offSubC2);
        __ubuf__ int16_t *subCJ16     = Ptr<int16_t>(offSubCJ);
        const uint32_t offEvalBase    = (offSubCJ + (SUB_C_CUR + 64u) * 2u + 1023u) & ~1023u;
        const uint32_t panelBytes     = MAX_BURST_CUR * SUB_C_CUR * 4u;
        constexpr uint32_t hitTmpBytes = IS_K8 ? 10240u : (MAX_BURST_CUR * (SUB_C_CUR + 64u) * 2u);
        const uint32_t hitBufBytes    = hitTmpBytes + subQCap_ * 32u;
        __ubuf__ float *dBase         = Ptr<float>(offEvalBase);                             // %1024==0
        __ubuf__ float *tmpBase       = Ptr<float>(offEvalBase + panelBytes + 256u);         // %1024==256
        __ubuf__ int16_t *hitTmp16    = Ptr<int16_t>(offEvalBase + 2u * panelBytes + 256u);
        __ubuf__ int16_t *subHitJ16   = Ptr<int16_t>(offEvalBase + 2u * panelBytes + 256u + hitTmpBytes);
        __ubuf__ uint8_t *qMask       = Ptr<uint8_t>(offEvalBase + 2u * panelBytes + 256u + hitBufBytes);
        const uint32_t offSentEnd     = offEvalBase + 2u * panelBytes + 256u + hitBufBytes + QMASK_ROWS * QMASK_STRIDE;
        const uint32_t offBrcY        = ((offSentEnd + 383u) & ~511u) + 128u; // %512==128!
        __ubuf__ float *brcY0         = Ptr<float>(offBrcY);          // 512 B (16 queries!)
        __ubuf__ float *brcY1         = Ptr<float>(offBrcY + 1024u);  // 512 B
        __ubuf__ float *brcY2         = Ptr<float>(offBrcY + 2048u);  // 512 B

        // Overlay 2B (Direct Sub-Box Emit: offSubScr + 0..9,984, 100% DISJOINT from subQ, subHitJ, out0/1Bank & qMask!)
        __ubuf__ int32_t *Ibase32Raw  = Ptr<int32_t>(offSubScr + 0u);    // 3,072 B
        __ubuf__ int32_t *I32         = Ptr<int32_t>(offSubScr + 3072u); // 2,048 B
        __ubuf__ int32_t *negMask     = Ptr<int32_t>(offSubScr + 5120u); // 2,048 B
        __ubuf__ int32_t *jPack       = Ptr<int32_t>(offSubScr + 7168u); // 2,048 B
        __ubuf__ int32_t *hitExtra    = Ptr<int32_t>(offSubScr + 9216u); //   512 B
        __ubuf__ uint8_t *eqM         = Ptr<uint8_t>(offSubScr + 9728u); //   256 B

        float zSpan = st->qMaxZ - st->qMinZ;
        float zCut[4];
        constexpr float zStepF = IS_K8 ? 0.20f : 0.25f;
        for (uint32_t k = 0u; k < NZ_CUR - 1u; ++k) {
            zCut[k] = st->qMinZ + (U2F(k + 1u) * zStepF) * zSpan;
        }

        const uint8_t qAllRep = static_cast<uint8_t>((totalQ + 63u) >> 6);
        const uint32_t qMaskU16 = static_cast<uint32_t>(qAllRep) * 4u;
        const uint8_t cAllRep = static_cast<uint8_t>((masterC + 63u) >> 6);
        const uint32_t cMaskU16 = static_cast<uint32_t>(cAllRep) * 4u;
        constexpr uint32_t qBatchCap = IS_K8 ? 64u : 32u;
        constexpr uint32_t K_CUR = IS_K8 ? 8u : 16u;
        constexpr uint16_t blksPerQ = static_cast<uint16_t>(K_CUR >> 2);
        constexpr uint16_t kBlks8 = static_cast<uint16_t>(K_CUR >> 3);
        const bool usePairedDma = (E_ >= K_CUR) && (((E_ - K_CUR) >> 2) <= 65535u);
        const uint16_t pairSrcGap = static_cast<uint16_t>(128u - blksPerQ);
        const uint16_t pairDstGap = usePairedDma ? static_cast<uint16_t>((E_ - K_CUR) >> 2) : 0u;
        float nanVal = NanFloat();

        InitXYMasksUnif3D<IS_K8>(st, qMask, QMASK_ROWS);

        uint32_t prevSentBit = 0xFFFFFFFFu;
        bool bankBusy[2] = {false, false};
        uint32_t pp = 0u;

        #pragma nounroll
        for (uint32_t xy = 0u; xy < 4u; ++xy) {
            uint32_t ox = xy & 1u, oy = xy >> 1;

            // 1) Extract XY column queries directly into xyY0
            SetMaskCount();
            set_vector_mask(0, qMaskU16);
            vand(reinterpret_cast<__ubuf__ uint16_t *>(mTmp0),
                 reinterpret_cast<__ubuf__ uint16_t *>(qXY[ox]),
                 reinterpret_cast<__ubuf__ uint16_t *>(qXY[2u + oy]), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, totalQ);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyY0),
                      reinterpret_cast<__ubuf__ uint32_t *>(myY0),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            uint32_t nXyQ = static_cast<uint32_t>(get_rsvd_cnt());
            if (nXyQ == 0u) continue;
            if (__builtin_expect(nXyQ > xyQCap_, 0)) goto fail_exit;
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyY1),
                      reinterpret_cast<__ubuf__ uint32_t *>(myY1),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyY2),
                      reinterpret_cast<__ubuf__ uint32_t *>(myY2),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyQ),
                      reinterpret_cast<__ubuf__ uint32_t *>(myQ),
                      reinterpret_cast<__ubuf__ uint32_t *>(mTmp0), 1, 1, 0, 8, 8);
            PipeBarrier<PIPE_V>();

            // 2) Extract XY column candidates directly into xyC0 + 16-bit xyCJ16 (half repeats!)
            uint32_t nXyC = 0u;
            if (masterC > 0u) {
                set_vector_mask(0, cMaskU16);
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mTmp1),
                     reinterpret_cast<__ubuf__ uint16_t *>(cXY[ox]),
                     reinterpret_cast<__ubuf__ uint16_t *>(cXY[2u + oy]), 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                set_vector_mask(0, masterC);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyC0),
                          reinterpret_cast<__ubuf__ uint32_t *>(cand0),
                          reinterpret_cast<__ubuf__ uint32_t *>(mTmp1), 1, 1, 0, 8, 8);
                nXyC = static_cast<uint32_t>(get_rsvd_cnt());
                if (__builtin_expect(nXyC > xyCCap_, 0)) goto fail_exit;
                if (nXyC > 0u) {
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyC1),
                              reinterpret_cast<__ubuf__ uint32_t *>(cand1),
                              reinterpret_cast<__ubuf__ uint32_t *>(mTmp1), 1, 1, 0, 8, 8);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(xyC2),
                              reinterpret_cast<__ubuf__ uint32_t *>(cand2),
                              reinterpret_cast<__ubuf__ uint32_t *>(mTmp1), 1, 1, 0, 8, 8);
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xyCJ16),
                              reinterpret_cast<__ubuf__ uint16_t *>(candJ16),
                              reinterpret_cast<__ubuf__ uint16_t *>(mTmp1), 1, 1, 0, 8, 8);
                }
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            // 3) Precompute Z threshold masks on xyY2 & xyC2, then pre-negate xyY0/1/2!
            const uint8_t xqRep = static_cast<uint8_t>((nXyQ + 63u) >> 6);
            const uint32_t xqMaskU16 = static_cast<uint32_t>(xqRep) * 4u;
            const uint8_t xcRep = static_cast<uint8_t>((nXyC + 63u) >> 6);
            const uint32_t xcMaskU16 = static_cast<uint32_t>(xcRep) * 4u;

            #pragma nounroll
            for (uint32_t k = 0u; k < NZ_CUR - 1u; ++k) {
                float zk = zCut[k];
                vcmpvs_lt(zqLt[k], xyY2, zk, xqRep, 1, 1, 8, 8);
                vcmpvs_ge(zqGe[k], xyY2, zk, xqRep, 1, 1, 8, 8);
                if (nXyC > 0u) {
                    vcmpvs_le(zcLe[k], xyC2, zk + pad, xcRep, 1, 1, 8, 8);
                    vcmpvs_ge(zcGe[k], xyC2, zk - pad, xcRep, 1, 1, 8, 8);
                }
            }
            PipeBarrier<PIPE_V>();
            vmuls(xyY0, xyY0, -1.0f, xqRep, 1, 1, 8, 8);
            vmuls(xyY1, xyY1, -1.0f, xqRep, 1, 1, 8, 8);
            vmuls(xyY2, xyY2, -1.0f, xqRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();

            // 4) Z-slice loop (K8: 5Z = 20 boxes | K16: 4Z = 16 boxes!)
            #pragma nounroll
            for (uint32_t sz = 0u; sz < NZ_CUR; ++sz) {
                __ubuf__ uint8_t *qZMask;
                SetMaskCount();
                if (sz == 0u) {
                    qZMask = zqLt[0];
                } else if (sz + 1u == NZ_CUR) {
                    qZMask = zqGe[NZ_CUR - 2u];
                } else {
                    set_vector_mask(0, xqMaskU16);
                    vand(reinterpret_cast<__ubuf__ uint16_t *>(zmTmp0),
                         reinterpret_cast<__ubuf__ uint16_t *>(zqGe[sz - 1u]),
                         reinterpret_cast<__ubuf__ uint16_t *>(zqLt[sz]), 1, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    qZMask = zmTmp0;
                }
                set_vector_mask(0, nXyQ);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subY0),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyY0),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                uint32_t sQ = static_cast<uint32_t>(get_rsvd_cnt());
                if (sQ == 0u) continue;
                if (__builtin_expect(sQ > subQCap_, 0)) goto fail_exit;
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subY1),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyY1),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subY2),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyY2),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subQ),
                          reinterpret_cast<__ubuf__ uint32_t *>(xyQ),
                          reinterpret_cast<__ubuf__ uint32_t *>(qZMask), 1, 1, 0, 8, 8);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID4);

                uint32_t sC = 0u;
                if (nXyC > 0u) {
                    __ubuf__ uint8_t *cZMask;
                    if (sz == 0u) {
                        cZMask = zcLe[0];
                    } else if (sz + 1u == NZ_CUR) {
                        cZMask = zcGe[NZ_CUR - 2u];
                    } else {
                        set_vector_mask(0, xcMaskU16);
                        vand(reinterpret_cast<__ubuf__ uint16_t *>(zmTmp1),
                             reinterpret_cast<__ubuf__ uint16_t *>(zcGe[sz - 1u]),
                             reinterpret_cast<__ubuf__ uint16_t *>(zcLe[sz]), 1, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        cZMask = zmTmp1;
                    }
                    set_vector_mask(0, nXyC);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subC0),
                              reinterpret_cast<__ubuf__ uint32_t *>(xyC0),
                              reinterpret_cast<__ubuf__ uint32_t *>(cZMask), 1, 1, 0, 8, 8);
                    sC = static_cast<uint32_t>(get_rsvd_cnt());
                    if (sC > 0u && sC <= SUB_C_CUR) {
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subC1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(xyC1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(cZMask), 1, 1, 0, 8, 8);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(subC2),
                                  reinterpret_cast<__ubuf__ uint32_t *>(xyC2),
                                  reinterpret_cast<__ubuf__ uint32_t *>(cZMask), 1, 1, 0, 8, 8);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(subCJ16),
                                  reinterpret_cast<__ubuf__ uint16_t *>(xyCJ16),
                                  reinterpret_cast<__ubuf__ uint16_t *>(cZMask), 1, 1, 0, 8, 8);
                    }
                }
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();

                if (sC == 0u) {
                    vector_dup(subHitJ, static_cast<int32_t>(-1), static_cast<uint8_t>((sQ * 16u + 63u) >> 6), 1, 1, 8, 0);
                    PipeBarrier<PIPE_V>();
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    SetFlag<HardEvent::S_V>(EVENT_ID4);
                    WaitFlag<HardEvent::S_V>(EVENT_ID4);
                } else if (__builtin_expect(sC > SUB_C_CUR, 0)) {
                    EvalSubFromXyCold(subY0, subY1, subY2, sQ, xyC0, xyC1, xyC2, xyCJ16, nXyC,
                                      subHitJ, dBase, tmpBase, qMask);
                    prevSentBit = 0xFFFFFFFFu; // EvalSubFromXyCold overwrites qMask!
                } else {
                    const uint32_t aligned = (sC + 63u) & ~63u;
                    const uint8_t rep = static_cast<uint8_t>(aligned >> 6);
                    const uint8_t dstRepStr = static_cast<uint8_t>(rep << 3);
                    const uint32_t hitStride = aligned + 64u;
                    const uint8_t hitStrideBlks16 = static_cast<uint8_t>(hitStride >> 4);

                    if constexpr (IS_K8) {
                        if ((sQ & 15u) != 0u) {
                            uint32_t qTail16 = sQ & ~15u;
                            set_vector_mask(0ULL, 0xFFFFULL & ~((1ULL << (sQ & 15u)) - 1ULL));
                            __ubuf__ float *syP[3] = {subY0 + qTail16, subY1 + qTail16, subY2 + qTail16};
                            #pragma nounroll
                            for (uint32_t a = 0u; a < 3u; ++a) vector_dup(syP[a], 0.0f, 1, 1, 1, 8, 0);
                            set_vector_mask(-1, -1);
                        }
                    }
                    const uint32_t tRem = sC & 63u;
                    if (tRem > 0u) {
                        set_vector_mask(0ULL, ~((1ULL << tRem) - 1ULL));
                        vector_dup(subC0 + (sC & ~63u), nanVal, 1, 1, 1, 8, 0);
                        vector_dup(subCJ16 + (sC & ~63u), static_cast<int16_t>(0), 1, 1, 1, 8, 0);
                        set_vector_mask(-1, -1);
                    }
                    // Stamp sentinel word directly into qMask (zero per-burst vor + PipeBarrier!)
                    const uint32_t curSentBit = aligned >> 5;
                    if (curSentBit != prevSentBit) {
                        if (prevSentBit != 0xFFFFFFFFu) {
                            set_vector_mask(0ULL, 1ULL << prevSentBit);
                            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(qMask), 0u,
                                       static_cast<uint8_t>(QMASK_ROWS), 1, 1, 4, 0);
                        }
                        set_vector_mask(0ULL, 1ULL << curSentBit);
                        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(qMask), 0xFFFFFFFFu,
                                   static_cast<uint8_t>(QMASK_ROWS), 1, 1, 4, 0);
                        set_vector_mask(-1, -1);
                        prevSentBit = curSentBit;
                    }
                    set_vector_mask(0ULL, 0xFFFFFFFFULL);
                    vector_dup(subCJ16 + aligned, static_cast<int16_t>(-32768), 1, 1, 1, 8, 0);
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();

                    if constexpr (!IS_K8) {
                        WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    }

                    const uint32_t qStep = IS_K8 ? ((aligned <= 256u) ? 16u : 8u) : MAX_BURST_CUR;
                    // 5) Single-Pass Pure-PIPE_V Eval (K8: burst=16 when aligned<=256! | K16: burst=4!)
                    #pragma nounroll
                    for (uint32_t p = 0u; p < sQ; p += qStep) {
                        uint32_t burst = (sQ - p > qStep) ? qStep : (sQ - p);
                        uint8_t b8 = static_cast<uint8_t>(burst);
                        uint8_t totRep = static_cast<uint8_t>(burst * static_cast<uint32_t>(rep));
                        if constexpr (IS_K8) {
                            uint8_t brcRep = static_cast<uint8_t>((burst + 7u) >> 3);
                            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY0),
                                  reinterpret_cast<__ubuf__ uint32_t *>(subY0 + p), 1, 8, brcRep);
                            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY1),
                                  reinterpret_cast<__ubuf__ uint32_t *>(subY1 + p), 1, 8, brcRep);
                            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(brcY2),
                                  reinterpret_cast<__ubuf__ uint32_t *>(subY2 + p), 1, 8, brcRep);
                            PipeBarrier<PIPE_V>();
                            #pragma nounroll
                            for (uint32_t r = 0u; r < static_cast<uint32_t>(rep); ++r) {
                                vadd(dBase + r * 64u, subC0 + r * 64u, brcY0, b8, 1, 1, 0, dstRepStr, 0, 1);
                            }
                            PipeBarrier<PIPE_V>();
                            vmul(dBase, dBase, dBase, totRep, 1, 1, 1, 8, 8, 8);
                            #pragma nounroll
                            for (uint32_t r = 0u; r < static_cast<uint32_t>(rep); ++r) {
                                vadd(tmpBase + r * 64u, subC1 + r * 64u, brcY1, b8, 1, 1, 0, dstRepStr, 0, 1);
                            }
                            PipeBarrier<PIPE_V>();
                            vmla(dBase, tmpBase, tmpBase, totRep, 1, 1, 1, 8, 8, 8);
                            PipeBarrier<PIPE_V>();
                            #pragma nounroll
                            for (uint32_t r = 0u; r < static_cast<uint32_t>(rep); ++r) {
                                vadd(tmpBase + r * 64u, subC2 + r * 64u, brcY2, b8, 1, 1, 0, dstRepStr, 0, 1);
                            }
                        } else {
                            #pragma nounroll
                            for (uint32_t b = 0u; b < burst; ++b) {
                                float y0v = subY0[p + b];
                                vadds(dBase + b * aligned, subC0, y0v, rep, 1, 1, 8, 8);
                            }
                            PipeBarrier<PIPE_V>();
                            vmul(dBase, dBase, dBase, totRep, 1, 1, 1, 8, 8, 8);
                            #pragma nounroll
                            for (uint32_t b = 0u; b < burst; ++b) {
                                float y1v = subY1[p + b];
                                vadds(tmpBase + b * aligned, subC1, y1v, rep, 1, 1, 8, 8);
                            }
                            PipeBarrier<PIPE_V>();
                            vmla(dBase, tmpBase, tmpBase, totRep, 1, 1, 1, 8, 8, 8);
                            PipeBarrier<PIPE_V>();
                            #pragma nounroll
                            for (uint32_t b = 0u; b < burst; ++b) {
                                float y2v = subY2[p + b];
                                vadds(tmpBase + b * aligned, subC2, y2v, rep, 1, 1, 8, 8);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        vmla(dBase, tmpBase, tmpBase, totRep, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        #pragma nounroll
                        for (uint32_t b = 0u; b < burst; ++b) {
                            vcmpvs_le(qMask + b * QMASK_STRIDE, dBase + b * aligned, r2_, rep, 1, 1, 8, 8);
                        }
                        PipeBarrier<PIPE_V>();
                        SetMaskCount();
                        set_vector_mask(0, aligned + 32u);
                        #pragma nounroll
                        for (uint32_t b = 0u; b < burst; ++b) {
                            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + b * hitStride),
                                      reinterpret_cast<__ubuf__ uint16_t *>(subCJ16),
                                      reinterpret_cast<__ubuf__ uint16_t *>(qMask + b * QMASK_STRIDE),
                                      1, 1, 0, 8, 8);
                        }
                        SetMaskNorm();
                        PipeBarrier<PIPE_V>();
                        set_vector_mask(0ULL, 0xFFFFULL);
                        vadds(subHitJ16 + p * 16u, hitTmp16, static_cast<int16_t>(0),
                              b8, 1, 1, 1, hitStrideBlks16);
                        set_vector_mask(-1, -1);
                    }
                    PipeBarrier<PIPE_V>();
                    // Decode subHitJ16 -> subHitJ ONCE per sub-box (-32768 + 32767 == -1!)
                    const uint8_t wRep = static_cast<uint8_t>((sQ * 16u + 63u) >> 6);
                    vconv_s162f32(dBase, subHitJ16, wRep, 1, 1, 8, 4);
                    PipeBarrier<PIPE_V>();
                    vadds(dBase, dBase, 32767.0f, wRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vconv_f322s32z(subHitJ, dBase, wRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    if constexpr (IS_K8) {
                        WaitFlag<HardEvent::V_S>(EVENT_ID4);
                        SetFlag<HardEvent::S_V>(EVENT_ID4);
                        WaitFlag<HardEvent::S_V>(EVENT_ID4);
                    }
                }

                // 6) Direct Sub-Box Emit into Disjoint Ping-Pong out0Bank[pp]/out1Bank[pp] + Paired-Plane 2-Burst MTE3!
                #pragma nounroll
                for (uint32_t qOff = 0u; qOff < sQ; qOff += qBatchCap) {
                    uint32_t qB = (sQ - qOff > qBatchCap) ? qBatchCap : (sQ - qOff);
                    uint32_t totalE = qB * K_CUR;

                    if (bankBusy[pp]) {
                        WaitFlag<HardEvent::MTE3_V>(pp == 0u ? EVENT_ID2 : EVENT_ID3);
                        bankBusy[pp] = false;
                    }

                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    uint8_t bRep = static_cast<uint8_t>((qB + 7u) >> 3);
                    for (uint16_t kb = 0u; kb < kBlks8; ++kb) {
                        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32Raw + static_cast<uint32_t>(kb) * 8u),
                              reinterpret_cast<__ubuf__ uint32_t *>(subQ + qOff),
                              kBlks8, static_cast<uint16_t>(kBlks8 * 8u), bRep);
                    }
                    __ubuf__ int32_t *jSrc = subHitJ + qOff * 16u;
                    if constexpr (IS_K8) {
                        set_vector_mask(0ULL, 0xFFULL);
                        vadds(jPack, subHitJ + qOff * 16u, static_cast<int32_t>(0),
                              static_cast<uint8_t>(qB), 1, 1, 1, 2);
                        set_vector_mask(-1, -1);
                        jSrc = jPack;
                        if (ignoreSame_ && (totalE & 63u) != 0u) {
                            vector_dup(reinterpret_cast<__ubuf__ float *>(I32) + (totalE & ~63u), 1.0f, 1, 1, 1, 8, 0);
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    if constexpr (IS_K8) {
                    if (ignoreSame_) {
                        __ubuf__ int32_t *diffI = negMask;
                        __ubuf__ float *diffF = reinterpret_cast<__ubuf__ float *>(I32);
                        uint8_t dRep = static_cast<uint8_t>((totalE + 63u) >> 6);
                        SetMaskCount();
                        set_vector_mask(0, totalE);
                        vsub(diffI, jSrc, Ibase32Raw, 1, 1, 1, 1, 8, 8, 8);
                        PipeBarrier<PIPE_V>();
                        vconv_s322f32(diffF, diffI, 1, 1, 1, 8, 8);
                        SetMaskNorm();
                        set_vector_mask(-1, -1);
                        PipeBarrier<PIPE_V>();
                        vcmpvs_eq(eqM, diffF, 0.0f, dRep, 1, 1, 8, 8);
                        PipeBarrier<PIPE_V>();
                        SetMaskCount();
                        set_vector_mask(0, totalE);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(out0Bank[pp]),
                                  reinterpret_cast<__ubuf__ uint32_t *>(diffI),
                                  reinterpret_cast<__ubuf__ uint32_t *>(eqM), 1, 1, 0, 8, 8);
                        uint32_t nSelf = static_cast<uint32_t>(get_rsvd_cnt());
                        if (__builtin_expect(nSelf > 0u, 0)) {
                            FixSelfHitsK8Cold(jSrc, subHitJ, hitExtra, eqM, out0Bank[pp], out1Bank[pp],
                                              I32, negMask, maskSlot8, idxR, qOff, qB, totalE, nSelf);
                        } else {
                            SetMaskNorm();
                            set_vector_mask(-1, -1);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    }

                    ConvertJ32AndIbaseToOut64(out0Bank[pp], out1Bank[pp], I32, negMask, Ibase32Raw, jSrc, totalE);
                    event_t ev = (pp == 0u) ? EVENT_ID2 : EVENT_ID3;
                    SetFlag<HardEvent::V_MTE3>(ev);
                    WaitFlag<HardEvent::V_MTE3>(ev);
                    __ubuf__ int64_t *o0 = out0Bank[pp];
                    __ubuf__ int64_t *o1 = out1Bank[pp];
                    if (__builtin_expect(usePairedDma, 1)) {
                        for (uint32_t q = 0u; q < qB; ++q) {
                            uint64_t s0 = static_cast<uint64_t>(subQ[qOff + q]) * K_CUR;
                            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + s0),
                                            static_cast<__ubuf__ void *>(o0 + q * K_CUR),
                                            0, 2, blksPerQ, pairSrcGap, pairDstGap);
                        }
                    } else {
                        EmitUnpairedCold(subQ, o0, o1, qOff, qB, K_CUR, blksPerQ);
                    }
                    SetFlag<HardEvent::MTE3_V>(ev);
                    bankBusy[pp] = true;
                    pp ^= 1u;
                }
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
            }
        }

        if (bankBusy[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (bankBusy[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        return true;
    fail_exit:
        SetMaskNorm();
        set_vector_mask(-1, -1);
        if (bankBusy[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (bankBusy[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        return false;
    }

    template <typename DT_X>
    __aicore__ inline void IssueLoad3DRawBase(__gm__ DT_X *basePtr, uint32_t offsetPts, uint32_t len, uint32_t ping) {
        uint32_t tot = len * 3u;
        __gm__ DT_X *gmPtr = basePtr + static_cast<uint64_t>(offsetPts) * 3u;
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        if constexpr (sizeof(DT_X) == 4) {
            uint32_t rawOff = offWork_ + ((ping == 0u) ? 0u : 24576u);
            copy_gm_to_ubuf_align_b32(Ptr<int32_t>(rawOff), reinterpret_cast<__gm__ int32_t *>(gmPtr),
                                      0, 1, tot * 4u, 0, 0, 0, 0);
        } else {
            uint32_t halfOff = offWork_ + ((ping == 0u) ? 0u : 12288u);
            copy_gm_to_ubuf_align_b16(Ptr<half>(halfOff), gmPtr,
                                      0, 1, tot * 2u, 0, 0, 0, 0);
        }
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    template <typename DT_X>
    __aicore__ inline uint32_t AcquireRawF32AddrBase(uint32_t len, uint32_t ping, bool &releasedEarly) {
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(ev);
        if constexpr (sizeof(DT_X) == 4) {
            releasedEarly = false;
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<float>(offWork_ + ((ping == 0u) ? 0u : 24576u))));
        } else {
            __ubuf__ float *f32Src = Ptr<float>(offWork_ + 24576u);
            SetMaskCount();
            set_vector_mask(0, len * 3u);
            vconv_f162f32(f32Src, Ptr<half>(offWork_ + ((ping == 0u) ? 0u : 12288u)), 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(ev);
            releasedEarly = true;
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(f32Src));
        }
    }

    template <typename DT_X>
    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void FlushOwnerChunkCold(
        __gm__ DT_X *xGmBase, uint32_t qNum, const int32_t *qIdsHost, const float qNeg[][3],
        __ubuf__ float *soa0, __ubuf__ float *soa1, __ubuf__ float *soa2,
        __ubuf__ int32_t *qh, __ubuf__ uint8_t *qm, __ubuf__ float *db1, __ubuf__ float *tb1,
        __ubuf__ int32_t *r12, __ubuf__ int64_t *o0, __ubuf__ int64_t *o1, uint16_t blksPerQ) {
        static constexpr uint32_t COLD_TILE = 1536u;
        uint16_t cnt[64];
        for (uint32_t q = 0u; q < qNum; ++q) {
            cnt[q] = 0u;
            for (uint32_t k = 0u; k < K_; ++k) qh[q * 16u + k] = -1;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        for (uint32_t xBase = 0u; xBase < N_; xBase += COLD_TILE) {
            uint32_t xLen = (N_ - xBase > COLD_TILE) ? COLD_TILE : (N_ - xBase);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoad3DRawBase<DT_X>(xGmBase, xBase, xLen, 0u);
            bool xrel = false;
            uint32_t xAddr = AcquireRawF32AddrBase<DT_X>(xLen, 0u, xrel);
            uint32_t al = (xLen + 63u) & ~63u;
            uint8_t rep = static_cast<uint8_t>(al >> 6);
            uint32_t wLim = static_cast<uint32_t>(rep);
            uint64_t lastM = ((xLen & 63u) == 0u) ? ~0ULL : ((1ULL << (xLen & 63u)) - 1ULL);
            SetMaskNorm(); set_vector_mask(-1, -1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa0), reinterpret_cast<__ubuf__ uint32_t *>(r12), xAddr, 8u, rep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa1), reinterpret_cast<__ubuf__ uint32_t *>(r12), xAddr + 4u, 8u, rep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa2), reinterpret_cast<__ubuf__ uint32_t *>(r12), xAddr + 8u, 8u, rep);
            PipeBarrier<PIPE_V>();
            if (!xrel) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            for (uint32_t p = 0u; p < qNum; ++p) {
                if (cnt[p] >= K_) continue;
                float y0v = qNeg[p][0], y1v = qNeg[p][1], y2v = qNeg[p][2];
                vadds(db1, soa0, y0v, rep, 1, 1, 8, 8);
                vadds(tb1, soa1, y1v, rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vmul(db1, db1, db1, rep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vmla(db1, tb1, tb1, rep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vadds(tb1, soa2, y2v, rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                vmla(db1, tb1, tb1, rep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                vcmpvs_le(qm, db1, r2_, rep, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                uint32_t cur = cnt[p];
                int32_t qi = qIdsHost[p];
                __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(qm);
                __ubuf__ int32_t *row = qh + p * 16u;
                for (uint32_t w = 0u; w < wLim && cur < K_; ++w) {
                    uint64_t m = m64[w];
                    if (w + 1u == wLim) m &= lastM;
                    while (m != 0ULL && cur < K_) {
                        uint32_t bit = FastCtz64(m);
                        m &= (m - 1ULL);
                        int32_t jv = static_cast<int32_t>(xBase + (w << 6) + bit);
                        if (ignoreSame_ && jv == qi) continue;
                        row[cur++] = jv;
                    }
                }
                cnt[p] = static_cast<uint16_t>(cur);
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
            }
        }
        for (uint32_t q = 0u; q < qNum; ++q) {
            int64_t qi = static_cast<int64_t>(qIdsHost[q]);
            for (uint32_t k = 0u; k < K_; ++k) {
                int32_t jv = qh[q * 16u + k];
                o0[q * K_ + k] = (jv >= 0) ? qi : -1LL;
                o1[q * K_ + k] = static_cast<int64_t>(jv);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
        for (uint32_t q = 0u; q < qNum; ++q) {
            uint64_t gmSlot = static_cast<uint64_t>(qIdsHost[q]) * K_;
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + gmSlot),
                            static_cast<__ubuf__ void *>(o0 + q * K_), 0, 1, blksPerQ, 0, 0);
            copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + static_cast<uint64_t>(E_) + gmSlot),
                            static_cast<__ubuf__ void *>(o1 + q * K_), 0, 1, blksPerQ, 0, 0);
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    }

    template <typename DT_X>
    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void SolveOwnerFallbackColdBase(
        __gm__ DT_X *xGmBase, __gm__ DT_X *yGmBase,
        const float loB[3], const float hiB[3], const bool hasLo[3], const bool hasHi[3]) {
        PipeBarrier<PIPE_ALL>();
        static constexpr uint32_t COLD_TILE = 1536u;
        __ubuf__ float *soa0   = Ptr<float>(offWork_ + 49152u);
        __ubuf__ float *soa1   = Ptr<float>(offWork_ + 57344u);
        __ubuf__ float *soa2   = Ptr<float>(offWork_ + 65536u);
        __ubuf__ float *yt0    = Ptr<float>(OFF_OWNER + 0u);
        __ubuf__ float *yt1    = Ptr<float>(OFF_OWNER + 6144u);
        __ubuf__ float *yt2    = Ptr<float>(OFF_OWNER + 12288u);
        __ubuf__ int32_t *ytQ  = Ptr<int32_t>(OFF_OWNER + 18432u);
        __ubuf__ int32_t *qh   = Ptr<int32_t>(OFF_OWNER + 24576u);
        __ubuf__ uint8_t *qm   = Ptr<uint8_t>(OFF_OWNER + 28672u);
        __ubuf__ float *db1    = Ptr<float>(OFF_OWNER + 29696u);
        __ubuf__ float *tb1    = Ptr<float>(OFF_OWNER + 35840u);
        __ubuf__ int32_t *r12  = Ptr<int32_t>(OFF_RAMP12);
        __ubuf__ int64_t *o0   = Ptr<int64_t>(OFF_OUT0A);
        __ubuf__ int64_t *o1   = Ptr<int64_t>(OFF_OUT1A);
        InitLinearRampI32Raw(r12, 0, 12, COLD_TILE);
        const uint16_t blksPerQ = static_cast<uint16_t>(K_ >> 2);
        const uint32_t coldQCap = (K_ > 0u) ? (512u / K_) : 1u;

        int32_t qIdsHost[64];
        float qNeg[64][3];
        uint32_t qNum = 0u;

        for (uint32_t yBase = 0u; yBase < M_; yBase += COLD_TILE) {
            uint32_t yLen = (M_ - yBase > COLD_TILE) ? COLD_TILE : (M_ - yBase);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoad3DRawBase<DT_X>(yGmBase, yBase, yLen, 0u);
            bool rel = false;
            uint32_t rawAddr = AcquireRawF32AddrBase<DT_X>(yLen, 0u, rel);
            uint8_t yRep = static_cast<uint8_t>((yLen + 63u) >> 6);
            SetMaskNorm(); set_vector_mask(-1, -1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa0), reinterpret_cast<__ubuf__ uint32_t *>(r12), rawAddr, 8u, yRep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa1), reinterpret_cast<__ubuf__ uint32_t *>(r12), rawAddr + 4u, 8u, yRep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa2), reinterpret_cast<__ubuf__ uint32_t *>(r12), rawAddr + 8u, 8u, yRep);
            PipeBarrier<PIPE_V>();
            if (!rel) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            uint32_t cntY = 0u;
            for (uint32_t i = 0u; i < yLen; ++i) {
                float x0 = soa0[i], x1 = soa1[i], x2 = soa2[i];
                if ((hasLo[0] && !(x0 >= loB[0])) || (hasHi[0] && !(x0 < hiB[0]))) continue;
                if ((hasLo[1] && !(x1 >= loB[1])) || (hasHi[1] && !(x1 < hiB[1]))) continue;
                if ((hasLo[2] && !(x2 >= loB[2])) || (hasHi[2] && !(x2 < hiB[2]))) continue;
                yt0[cntY] = x0; yt1[cntY] = x1; yt2[cntY] = x2;
                ytQ[cntY] = static_cast<int32_t>(yBase + i);
                ++cntY;
            }
            if (cntY == 0u) {
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
                continue;
            }
            for (uint32_t i = 0u; i < cntY; ++i) {
                qNeg[qNum][0] = -yt0[i];
                qNeg[qNum][1] = -yt1[i];
                qNeg[qNum][2] = -yt2[i];
                qIdsHost[qNum] = ytQ[i];
                if (++qNum == coldQCap || (yBase + COLD_TILE >= M_ && i + 1u == cntY)) {
                    FlushOwnerChunkCold<DT_X>(xGmBase, qNum, qIdsHost, qNeg, soa0, soa1, soa2, qh, qm, db1, tb1, r12, o0, o1, blksPerQ);
                    qNum = 0u;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        }
        if (qNum > 0u) {
            FlushOwnerChunkCold<DT_X>(xGmBase, qNum, qIdsHost, qNeg, soa0, soa1, soa2, qh, qm, db1, tb1, r12, o0, o1, blksPerQ);
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> poolBuf_;
    __ubuf__ uint8_t *poolBase_ = nullptr;
    GM_ADDR xRawGm_ = nullptr;
    GM_ADDR yRawGm_ = nullptr;
    __gm__ int64_t *outGmBase_ = nullptr;

    uint32_t N_ = 0, M_ = 0, K_ = 0, E_ = 0;
    uint32_t qCap_ = Q_CAP_K8, candCap_ = CAND_CAP_K8, xyQCap_ = XY_Q_K8, xyCCap_ = XY_C_K8;
    uint32_t subQCap_ = SUB_Q_K8, subCCap_ = SUB_C_K8, maxBurst_ = 8u;
    uint32_t offMyY0_ = 0, offMyY1_ = 0, offMyY2_ = 0, offMyQ_ = 0;
    uint32_t offCand0_ = 0, offCand1_ = 0, offCand2_ = 0, offCandJ_ = 0, offWork_ = 0;
    uint32_t gx_ = 1u, gy_ = 1u, gz_ = 1u;
    float r_ = 0.0f, r2_ = 0.0f;
    bool ignoreSame_ = false, k8Mode_ = true;
    uint32_t blkIdx_ = 0, blkNum_ = 1;
};

template <typename DT_X, bool IS_K8>
class KernelRadiusUnif3DBitmap : public KernelRadiusUnif3DBase {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
                                const RadiusTilingData &td) {
        xRawGm_ = x; yRawGm_ = y; ptrXGm_ = ptr_x; ptrYGm_ = ptr_y; outRawGm_ = out;
        tdCopy_ = td;
        N_ = td.N;
        M_ = td.M;
        K_ = td.maxNeighbors;
        r_ = td.r;
        r2_ = td.r2;
        ignoreSame_ = (td.flags & 1u) != 0u;
        gx_ = (td.flags >> 16) & 0xFu;
        gy_ = (td.flags >> 20) & 0xFu;
        gz_ = (td.flags >> 24) & 0xFu;
        if (gx_ == 0u) gx_ = 1u;
        if (gy_ == 0u) gy_ = 1u;
        if (gz_ == 0u) gz_ = 1u;
        E_ = td.totalOutElems;
        blkIdx_ = GetBlockIdx();
        blkNum_ = GetBlockNum();
        k8Mode_ = IS_K8;

        xGmBase_ = reinterpret_cast<__gm__ DT_X *>(x);
        yGmBase_ = reinterpret_cast<__gm__ DT_X *>(y);
        outGmBase_ = reinterpret_cast<__gm__ int64_t *>(out);

        if constexpr (IS_K8) {
            qCap_ = Q_CAP_K8; candCap_ = CAND_CAP_K8;
            xyQCap_ = XY_Q_K8; xyCCap_ = XY_C_K8;
            subQCap_ = SUB_Q_K8; subCCap_ = SUB_C_K8;
            maxBurst_ = 8u;
            offWork_ = WORK_OFF_K8;
        } else {
            qCap_ = Q_CAP_K16; candCap_ = CAND_CAP_K16;
            xyQCap_ = XY_Q_K16; xyCCap_ = XY_C_K16;
            subQCap_ = SUB_Q_K16; subCCap_ = SUB_C_K16;
            maxBurst_ = 4u;
            offWork_ = WORK_OFF_K16;
        }
        offMyY0_  = OFF_OWNER;
        offMyY1_  = offMyY0_  + qCap_ * 4u;
        offMyY2_  = offMyY1_  + qCap_ * 4u;
        offMyQ_   = offMyY2_  + qCap_ * 4u;
        offCand0_ = offMyQ_   + qCap_ * 4u;
        offCand1_ = offCand0_ + candCap_ * 4u;
        offCand2_ = offCand1_ + candCap_ * 4u;
        offCandJ_ = offCand2_ + candCap_ * 4u;

        pipe_.InitBuffer(poolBuf_, POOL_BYTES);
        poolBase_ = reinterpret_cast<__ubuf__ uint8_t *>(poolBuf_.Get<uint8_t>().GetPhyAddr());
    }

    __aicore__ inline void Process() {
        Unif3DState st;
        uint32_t rc = CollectUnif3D(&st);
        if (__builtin_expect(rc == 2u, 0)) {
            PipeBarrier<PIPE_ALL>();
            FallbackMode3Cold7<DT_X>(xRawGm_, yRawGm_, ptrXGm_, ptrYGm_, outRawGm_, tdCopy_);
            return;
        }
        if (__builtin_expect(rc == 1u, 1)) {
            bool ok;
            if constexpr (IS_K8) {
                ok = SolveAndEmitUnif3DK8(&st);
            } else {
                ok = SolveAndEmitUnif3DK16(&st);
            }
            if (__builtin_expect(!ok, 0)) {
                SolveOwnerFallbackColdBase<DT_X>(xGmBase_, yGmBase_, st.loB, st.hiB, st.hasLo, st.hasHi);
            }
            return;
        }
        if (__builtin_expect(rc == 3u, 0)) {
            SolveOwnerFallbackColdBase<DT_X>(xGmBase_, yGmBase_, st.loB, st.hiB, st.hasLo, st.hasHi);
        }
    }

private:
    __aicore__ inline void IssueLoad3DRaw(__gm__ DT_X *basePtr, uint32_t offsetPts, uint32_t len, uint32_t ping) {
        uint32_t tot = len * 3u;
        __gm__ DT_X *gmPtr = basePtr + static_cast<uint64_t>(offsetPts) * 3u;
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        if constexpr (sizeof(DT_X) == 4) {
            uint32_t rawOff = offWork_ + ((ping == 0u) ? 0u : 24576u);
            copy_gm_to_ubuf_align_b32(Ptr<int32_t>(rawOff), reinterpret_cast<__gm__ int32_t *>(gmPtr),
                                      0, 1, tot * 4u, 0, 0, 0, 0);
        } else {
            uint32_t halfOff = offWork_ + ((ping == 0u) ? 0u : 12288u);
            copy_gm_to_ubuf_align_b16(Ptr<half>(halfOff), gmPtr,
                                      0, 1, tot * 2u, 0, 0, 0, 0);
        }
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    __aicore__ inline uint32_t AcquireRawDirectAddr(uint32_t ping) {
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(ev);
        if constexpr (sizeof(DT_X) == 4) {
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<float>(offWork_ + ((ping == 0u) ? 0u : 24576u))));
        } else {
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<half>(offWork_ + ((ping == 0u) ? 0u : 12288u))));
        }
    }

    __aicore__ inline uint32_t AcquireRawF32Addr(uint32_t len, uint32_t ping, bool &releasedEarly) {
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(ev);
        if constexpr (sizeof(DT_X) == 4) {
            releasedEarly = false;
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<float>(offWork_ + ((ping == 0u) ? 0u : 24576u))));
        } else {
            __ubuf__ float *f32Src = Ptr<float>(offWork_ + 24576u);
            SetMaskCount();
            set_vector_mask(0, len * 3u);
            vconv_f162f32(f32Src, Ptr<half>(offWork_ + ((ping == 0u) ? 0u : 12288u)), 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(ev);
            releasedEarly = true;
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(f32Src));
        }
    }

    __attribute__((noinline, hot, aligned(8192), section(".text.hot.u3d"))) __aicore__ uint32_t CollectUnif3D(Unif3DState *st) {
        uint32_t tile0DirectAddr = 0u;
        if (M_ < TILE || blkNum_ <= 1u || (blkNum_ != 40u && gx_ * gy_ * gz_ != blkNum_) ||
            M_ > (qCap_ * blkNum_ * 3u) / 4u) {
            return 2u;
        }

        constexpr uint32_t sampleStride = 4u;
        constexpr uint32_t sampleLen = TILE / sampleStride;
        static_assert(TILE % (sampleStride * 64u) == 0u, "Gather needs full repeats.");
        constexpr uint8_t sRep = static_cast<uint8_t>(sampleLen / 64u);
        __ubuf__ float *soa0  = Ptr<float>(offWork_ + 49152u);       // 8,192 B
        __ubuf__ float *soa1  = Ptr<float>(offWork_ + 57344u);       // 8,192 B
        __ubuf__ float *soa2  = Ptr<float>(offWork_ + 65536u);       // 8,192 B
        __ubuf__ int32_t *sampleOffsets = Ptr<int32_t>(OFF_RAMP12);

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        IssueLoad3DRaw(yGmBase_, 0u, TILE, 0u);
        bool pwIssued = false;
        {
            uint32_t pw0 = (N_ * blkIdx_) / blkNum_;
            uint32_t pw1 = (N_ * (blkIdx_ + 1u)) / blkNum_;
            uint32_t pwLen = pw1 - pw0;
            if (pwLen > TILE) pwLen = TILE;
            if (pwLen > 0u) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                IssueLoad3DRaw(xGmBase_, pw0, pwLen, 1u);
                pwIssued = true;
            }
        }
        InitLinearRampI32Raw(Ptr<int32_t>(OFF_IDXRAMP), 0, 1, 512u);
        InitLinearRampI32Raw(sampleOffsets, 0, 12u * sampleStride, sampleLen);
        InitPat0Only(Ptr<uint32_t>(OFF_PAT0));
        {
            __ubuf__ int16_t *i12_3 = Ptr<int16_t>(OFF_OUT0A);
            for (uint32_t k = 0u; k < 48u; ++k) i12_3[k] = static_cast<int16_t>(k / 3u);
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            SetMaskCount();
            uint32_t addV = 16u;
            #pragma nounroll
            for (uint32_t cur = 48u; cur < 6144u; cur <<= 1) {
                set_vector_mask(0, cur);
                vadds(i12_3 + cur, i12_3, static_cast<int16_t>(addV), 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                addV <<= 1;
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        uint32_t tile0SampleAddr;
        if constexpr (sizeof(DT_X) == 4) {
            tile0DirectAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<float>(offWork_)));
            tile0SampleAddr = tile0DirectAddr;
        } else {
            tile0DirectAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<half>(offWork_)));
            __ubuf__ float *f32Src = Ptr<float>(offWork_ + 24576u);
            SetMaskCount();
            set_vector_mask(0, TILE * 3u);
            vconv_f162f32(f32Src, Ptr<half>(offWork_), 1, 1, 1, 8, 4);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            tile0SampleAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(f32Src));
        }
        __ubuf__ uint32_t *offsets = reinterpret_cast<__ubuf__ uint32_t *>(sampleOffsets);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa0), offsets, tile0SampleAddr, 8u, sRep);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa1), offsets, tile0SampleAddr + 4u, 8u, sRep);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(soa2), offsets, tile0SampleAddr + 8u, 8u, sRep);
        PipeBarrier<PIPE_V>();

        uint32_t bCoords[3], gDims[3], gActual[3];
        if (blkNum_ == 40u) {
            if (blkIdx_ < 12u) {
                bCoords[0] = blkIdx_ & 3u; bCoords[1] = blkIdx_ >> 2; bCoords[2] = 0u;
                gDims[0] = 4u; gDims[1] = 3u; gDims[2] = 30u;
                gActual[0] = 4u; gActual[1] = 3u; gActual[2] = 3u;
            } else if (blkIdx_ < 28u) {
                uint32_t id = blkIdx_ - 12u;
                bCoords[0] = id & 3u; bCoords[1] = id >> 2; bCoords[2] = 1u;
                gDims[0] = 4u; gDims[1] = 4u; gDims[2] = 30u;
                gActual[0] = 4u; gActual[1] = 4u; gActual[2] = 3u;
            } else {
                uint32_t id = blkIdx_ - 28u;
                bCoords[0] = id & 3u; bCoords[1] = id >> 2; bCoords[2] = 2u;
                gDims[0] = 4u; gDims[1] = 3u; gDims[2] = 30u;
                gActual[0] = 4u; gActual[1] = 3u; gActual[2] = 3u;
            }
        } else {
            bCoords[0] = blkIdx_ % gx_;
            bCoords[1] = (blkIdx_ / gx_) % gy_;
            bCoords[2] = blkIdx_ / (gx_ * gy_);
            gDims[0] = gx_; gDims[1] = gy_; gDims[2] = gz_;
            gActual[0] = gx_; gActual[1] = gy_; gActual[2] = gz_;
        }

        __ubuf__ float *soaPtrs[3] = {soa0, soa1, soa2};
        __ubuf__ float *mm         = Ptr<float>(offWork_ + 73728u);
        __ubuf__ uint32_t *scrChk  = Ptr<uint32_t>(offWork_ + 81920u);
        __ubuf__ uint8_t *mChk0    = Ptr<uint8_t>(offWork_ + 90112u);
        __ubuf__ uint8_t *mChk1    = Ptr<uint8_t>(offWork_ + 90368u);

        #pragma nounroll
        for (uint32_t ax = 0u; ax < 3u; ++ax) {
            VecMinMaxF32(mm + ax * 128u, mm + ax * 128u + 64u, soaPtrs[ax], sampleLen);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        float mnA[3] = {mm[0], mm[128], mm[256]};
        float mxA[3] = {mm[64], mm[192], mm[320]};
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);

        #pragma nounroll
        for (uint32_t ax = 0u; ax < 3u; ++ax) {
            float sp = mxA[ax] - mnA[ax];
            if (sp <= 6.0f * r_) {
                if (pwIssued) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                return 2u;
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
            vcmpvs_lt(mChk0, soaPtrs[ax], mnA[ax] + 0.25f * sp, sRep, 1, 1, 8, 8);
            vcmpvs_ge(mChk1, soaPtrs[ax], mnA[ax] + 0.75f * sp, sRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, sampleLen);
            vreducev2(scrChk, reinterpret_cast<__ubuf__ uint32_t *>(soaPtrs[ax]),
                      reinterpret_cast<__ubuf__ uint32_t *>(mChk0), 1, 1, 0, 8, 8);
            uint32_t q1 = static_cast<uint32_t>(get_rsvd_cnt());
            vreducev2(scrChk, reinterpret_cast<__ubuf__ uint32_t *>(soaPtrs[ax]),
                      reinterpret_cast<__ubuf__ uint32_t *>(mChk1), 1, 1, 0, 8, 8);
            uint32_t q3 = static_cast<uint32_t>(get_rsvd_cnt());
            SetMaskNorm();
            set_vector_mask(-1, -1);
            uint32_t mid = (sampleLen > q1 + q3) ? (sampleLen - q1 - q3) : 0u;
            if (!(q1 * 6u >= sampleLen && q1 * 3u <= sampleLen &&
                  q3 * 6u >= sampleLen && q3 * 3u <= sampleLen &&
                  mid * 10u >= sampleLen * 4u && mid * 10u <= sampleLen * 6u)) {
                if (pwIssued) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                return 2u;
            }
            st->hasLo[ax] = (bCoords[ax] > 0u);
            st->hasHi[ax] = (bCoords[ax] + 1u < gActual[ax]);
            uint32_t gCur = gDims[ax], cLo = bCoords[ax], cHi = cLo + 1u;
            float loFrac = (gCur == 30u) ? ((cLo == 1u) ? 0.300f : 0.700f)
                         : (gCur == 4u)  ? ((cLo == 1u) ? 0.254f : ((cLo == 2u) ? 0.500f : 0.746f))
                         : (gCur == 3u)  ? ((cLo == 1u) ? 0.337f : 0.663f)
                         : InteriorCompFrac3D(gCur, cLo);
            float hiFrac = (gCur == 30u) ? ((cHi == 1u) ? 0.300f : 0.700f)
                         : (gCur == 4u)  ? ((cHi == 1u) ? 0.254f : ((cHi == 2u) ? 0.500f : 0.746f))
                         : (gCur == 3u)  ? ((cHi == 1u) ? 0.337f : 0.663f)
                         : InteriorCompFrac3D(gCur, cHi);
            st->loB[ax] = st->hasLo[ax] ? (mnA[ax] + loFrac * sp) : mnA[ax];
            st->hiB[ax] = st->hasHi[ax] ? (mnA[ax] + hiFrac * sp) : mxA[ax];
        }
        if (pwIssued) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            pwIssued = false;
        }

        __ubuf__ float *myY0      = Ptr<float>(offMyY0_);
        __ubuf__ float *myY1      = Ptr<float>(offMyY1_);
        __ubuf__ float *myY2      = Ptr<float>(offMyY2_);
        __ubuf__ int32_t *myQ     = Ptr<int32_t>(offMyQ_);
        __ubuf__ float *cand0     = Ptr<float>(offCand0_);
        __ubuf__ float *cand1     = Ptr<float>(offCand1_);
        __ubuf__ float *cand2     = Ptr<float>(offCand2_);
        __ubuf__ int32_t *candJ32 = Ptr<int32_t>(offCandJ_);
        __ubuf__ int16_t *candJ16 = Ptr<int16_t>(offCandJ_);

        uint16_t segOff[128], segLen[128];
        float bxLo = 0.0f, bxHi = 0.0f, byLo = 0.0f, byHi = 0.0f, bzLo = 0.0f, bzHi = 0.0f;
        float nanVal = NanFloat();

        #pragma nounroll
        for (uint32_t scanPhase = 0u; scanPhase < 2u; ++scanPhase) {
            const bool isY = (scanPhase == 0u);
            __gm__ DT_X *scanGm = isY ? yGmBase_ : xGmBase_;
            const uint32_t totalPts = isY ? M_ : N_;
            const uint32_t maxCap = isY ? (candCap_ >> 1) : candCap_;
            const bool hLo0 = isY ? st->hasLo[0] : true, hHi0 = isY ? st->hasHi[0] : true;
            const bool hLo1 = isY ? st->hasLo[1] : true, hHi1 = isY ? st->hasHi[1] : true;
            const bool hLo2 = isY ? st->hasLo[2] : true, hHi2 = isY ? st->hasHi[2] : true;
            const float lo0 = isY ? st->loB[0] : bxLo, hi0 = isY ? st->hiB[0] : bxHi;
            const float lo1 = isY ? st->loB[1] : byLo, hi1 = isY ? st->hiB[1] : byHi;
            const float lo2 = isY ? st->loB[2] : bzLo, hi2 = isY ? st->hiB[2] : bzHi;

            uint32_t nSegs = 0u, curPos = 0u, curCnt = 0u;
            bool pfValid = false;
            uint32_t pfPing = 0u;
            bool needWaitVMte2[2] = {false, false};

            if (!isY) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueLoad3DRaw(scanGm, 0u, (totalPts > TILE) ? TILE : totalPts, 0u);
                pfValid = true; pfPing = 0u;
            }
            BuildInterleavedBounds3D<DT_X>(isY, hLo0, hHi0, lo0, hi0, hLo1, hHi1, lo1, hi1, hLo2, hHi2, lo2, hi2);

            #pragma nounroll
            for (uint32_t base = 0u; base < totalPts; base += TILE) {
                uint32_t len = (totalPts - base > TILE) ? TILE : (totalPts - base);
                uint32_t rawAddr;
                uint32_t curPing = 0u;
                if (isY && base == 0u) {
                    rawAddr = tile0DirectAddr;
                    if (TILE < totalPts) {
                        uint32_t nLen = (totalPts - TILE > TILE) ? TILE : (totalPts - TILE);
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                        IssueLoad3DRaw(scanGm, TILE, nLen, 1u);
                        pfValid = true; pfPing = 1u;
                    }
                } else {
                    curPing = pfPing;
                    pfValid = false;
                    rawAddr = AcquireRawDirectAddr(curPing);
                    uint32_t nextBase = base + TILE;
                    if (nextBase < totalPts) {
                        uint32_t nLen = (totalPts - nextBase > TILE) ? TILE : (totalPts - nextBase);
                        uint32_t nPing = curPing ^ 1u;
                        if (needWaitVMte2[nPing]) {
                            WaitFlag<HardEvent::V_MTE2>(nPing == 0u ? EVENT_ID0 : EVENT_ID1);
                            needWaitVMte2[nPing] = false;
                        }
                        IssueLoad3DRaw(scanGm, nextBase, nLen, nPing);
                        pfValid = true; pfPing = nPing;
                    }
                }

                uint32_t maxW = (curPos < maxCap) ? (maxCap - curPos) : 0u;
                uint32_t cnt = FilterTileInterleaved3D<DT_X>(rawAddr, len, base, isY,
                                                             cand0 + curPos, cand1 + curPos, cand2 + curPos,
                                                             candJ32 + curPos, candJ16 + curPos, maxW);
                SetFlag<HardEvent::V_MTE2>(curPing == 0u ? EVENT_ID0 : EVENT_ID1);
                needWaitVMte2[curPing] = true;
                bool ovf = (cnt == 0xFFFFFFFFu) ||
                           (isY ? (nSegs >= 128u || (cnt > 0u && curCnt + cnt > qCap_))
                                : (cnt > 0u && curPos + AlignUp32U(cnt, 16u) > candCap_));
                if (__builtin_expect(ovf, 0)) {
                    if (pfValid) WaitFlag<HardEvent::MTE2_V>(pfPing == 0u ? EVENT_ID0 : EVENT_ID1);
                    if (needWaitVMte2[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    if (needWaitVMte2[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    return 3u;
                }
                if (cnt == 0u) continue;
                if (isY) {
                    segOff[nSegs] = static_cast<uint16_t>(curPos);
                    segLen[nSegs] = static_cast<uint16_t>(cnt);
                    ++nSegs;
                    curPos += AlignUp32U(cnt, 8u);
                } else {
                    uint32_t rem16 = cnt & 15u;
                    if (rem16 != 0u) {
                        uint32_t tail16 = curPos + (cnt & ~15u);
                        set_vector_mask(0ULL, 0xFFFFULL & ~((1ULL << rem16) - 1ULL));
                        vector_dup(cand0 + tail16, nanVal, 1, 1, 1, 8, 0);
                        set_vector_mask(-1, -1);
                        PipeBarrier<PIPE_V>();
                    }
                    curPos += AlignUp32U(cnt, 16u);
                }
                curCnt += cnt;
            }
            if (needWaitVMte2[0]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); needWaitVMte2[0] = false; }
            if (needWaitVMte2[1]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); needWaitVMte2[1] = false; }

            if (curCnt == 0u) {
                if (isY) return 0u;
                st->masterC = 0u;
                continue;
            }
            if (isY) {
                if (curPos > curCnt) {
                    PackYSegmentsInline(curPos, nSegs, segOff, segLen, myY0, myY1, myY2, myQ, cand0, cand1, cand2, candJ32);
                } else {
                    SetMaskCount();
                    set_vector_mask(0, curCnt);
                    vadds(myY0, cand0, 0.0f, 1, 1, 1, 8, 8);
                    vadds(myY1, cand1, 0.0f, 1, 1, 1, 8, 8);
                    vadds(myY2, cand2, 0.0f, 1, 1, 1, 8, 8);
                    vadds(myQ,  candJ32, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();
                }
                if ((curCnt & 63u) != 0u) {
                    uint32_t qTail64 = curCnt & ~63u;
                    set_vector_mask(0ULL, ~((1ULL << (curCnt & 63u)) - 1ULL));
                    vector_dup(myY0 + qTail64, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(myY1 + qTail64, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(myY2 + qTail64, 0.0f, 1, 1, 1, 8, 0);
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();
                }

                __ubuf__ float *mmQ = Ptr<float>(offWork_);
                __ubuf__ float *myYPtrs[3] = {myY0, myY1, myY2};
                #pragma nounroll
                for (uint32_t ax = 0u; ax < 3u; ++ax) {
                    VecMinMaxF32(mmQ + ax * 128u, mmQ + ax * 128u + 64u, myYPtrs[ax], curCnt);
                }
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                float qMinX = mmQ[0],   qMaxX = mmQ[64];
                float qMinY = mmQ[128], qMaxY = mmQ[192];
                float qMinZ = mmQ[256], qMaxZ = mmQ[320];
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);

                ComputePaddedBox3D(r_, qMinX, qMaxX, qMinY, qMaxY, qMinZ, qMaxZ,
                                   bxLo, bxHi, byLo, byHi, bzLo, bzHi);
                float absM = (qMinX < 0.0f ? -qMinX : qMinX) + (qMaxX < 0.0f ? -qMaxX : qMaxX)
                           + (qMinY < 0.0f ? -qMinY : qMinY) + (qMaxY < 0.0f ? -qMaxY : qMaxY)
                           + (qMinZ < 0.0f ? -qMinZ : qMinZ) + (qMaxZ < 0.0f ? -qMaxZ : qMaxZ);
                st->qMinX = qMinX; st->qMaxX = qMaxX;
                st->qMinY = qMinY; st->qMaxY = qMaxY;
                st->qMinZ = qMinZ; st->qMaxZ = qMaxZ;
                st->pad = r_ + 1e-5f * absM + 1e-6f * r_;
                st->totalQ = curCnt;
            } else {
                if ((curPos & 63u) != 0u) {
                    uint32_t cTail64 = curPos & ~63u;
                    set_vector_mask(0ULL, ~((1ULL << (curPos & 63u)) - 1ULL));
                    vector_dup(cand0 + cTail64, nanVal, 1, 1, 1, 8, 0);
                    vector_dup(cand1 + cTail64, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(cand2 + cTail64, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(candJ16 + cTail64, static_cast<int16_t>(0), 1, 1, 1, 8, 0);
                    set_vector_mask(-1, -1);
                    PipeBarrier<PIPE_V>();
                }
                st->masterC = curPos;
            }
        }
        return 1u;
    }

    GM_ADDR ptrXGm_ = nullptr;
    GM_ADDR ptrYGm_ = nullptr;
    GM_ADDR outRawGm_ = nullptr;
    RadiusTilingData tdCopy_;
    __gm__ DT_X *xGmBase_ = nullptr;
    __gm__ DT_X *yGmBase_ = nullptr;
};

template <typename DT_X>
inline __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void FallbackMode3Cold7(
    GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
    const RadiusTilingData &td) {
    KernelRadiusGeneral<DT_X, 3u> op;
    op.Init(x, y, ptr_x, ptr_y, out, td);
    op.Process();
}
