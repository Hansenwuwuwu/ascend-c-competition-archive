    // =========================================================================
    // MODE=2 tc6_surg v3 (TC6 / TC12):
    //   1. ZERO local stack arrays in hot path (kills +2.5..4.0 us GM-stack scalar stall on slowest cores!)
    //   2. L1I-disjoint placement for BOTH TC6 & TC12 + inline UB-only Tier-3 (wantSlice0=1472) -> 0.000% ICM!
    //   3. FP16 + U16 InitAndBuildDir8x8T32 (2x SIMD width on ALL 8 gx strips & 64 gy vreducev2, tight 6.5e-4 pad!)
    //   4. 32-slot pair-packed dirX/dirY (HALF Init vgather: 64->32) -> frees 18.4 KB UB for pktLen=192!
    //   5. Zero-vreducev2 CheckUnif2DFast (4x vcmpvs + bcnt1 overlapped with cid calc)
    //   6. Strict BG0(%512==0)/BG1(%512==256) layout + !anyNeg fast Emit (skips vmins/vor when 0 -1s)
    //   - Note: Requires wantSlice0 = 1472u in Process() (K_==4u && !ignoreSame_)
    // =========================================================================
    static constexpr uint32_t T32_G          = 8u;
    static constexpr uint32_t T32_CELLS      = T32_G * T32_G;               // 64 cells
#ifndef T32_DIRPREF_VAL
#define T32_DIRPREF_VAL 1280u
#endif
    static constexpr uint32_t T32_DIRPREF    = T32_DIRPREF_VAL;
    static constexpr uint32_t T32_DIR_STRIDE = 9216u;                       // 32 pairs * 288 B (9 blocks/pair!)
    static constexpr uint32_t T32_ORIGY0     = 24576u;                      //  4,096 B (%512==0)
    static constexpr uint32_t T32_ORIGY1     = T32_ORIGY0 + 4096u;          //  4,096 B (%512==0, pre-negated)
    static constexpr uint32_t T32_CIDJB      = T32_ORIGY1 + 4096u;          //  4,096 B (%512==0, cid * 256 B)
    static constexpr uint32_t T32_CIDXYB     = T32_CIDJB + 4096u;           //  4,096 B (%512==0, (cid>>1)*288+(cid&1)*128)
    static constexpr uint32_t T32_DIRX       = T32_CIDXYB + 4096u + 256u;   //  9,216 B (%512==256 -> ends 50,432)
    static constexpr uint32_t T32_DIRY       = T32_DIRX + T32_DIR_STRIDE;   //  9,216 B (%512==256 -> ends 59,648)
    static constexpr uint32_t T32_DIRJ       = T32_DIRY + T32_DIR_STRIDE + 256u; // 16,384 B (%512==0 -> ends 76,288)
    static constexpr uint32_t T32_HITP0      = T32_DIRJ + 16384u;           //  4,096 B (%512==0 -> ends 80,384)
    static constexpr uint32_t T32_PAT0F      = T32_HITP0 + 4096u;           //    256 B (%512==0)
    static constexpr uint32_t T32_ZERO256    = T32_PAT0F + 512u;            //    256 B (%512==0 -> ends 81,152)

    static constexpr uint32_t T32_WORK4A     = 81408u;                      // %512==0 (114,688 B free!)
    static constexpr uint32_t T32_HIT32      = 81664u;                      //  4,096 B (%512==256 -> ends 85,760)
    static constexpr uint32_t T32_ALLJ0      = 86016u;                      // 16,384 B (%512==0 -> ends 102,400)
    static constexpr uint32_t T32_WORK       = 102400u;                     // %512==0 (93,696 B free!)

    static_assert(OFF_XRAMP + X_STREAM_TILE * 4u <= T32_ORIGY0, "T32_ORIGY0 overlaps OFF_XRAMP!");
    static_assert(T32_ZERO256 + 256u <= T32_WORK4A, "T32 persistent tables overlap T32_WORK4A!");
    static_assert((T32_WORK4A & 511u) == 0u && (T32_WORK & 511u) == 0u, "WORK must be 512B-aligned!");
    static_assert((T32_ZERO256 & 511u) == 0u && (T32_CIDJB & 511u) == 0u, "BG0 alignment!");
    static_assert(T32_WORK4A + 114176u <= POOL_BYTES, "T32_WORK4A pktLen=192 exceeds POOL_BYTES!");
    static_assert(T32_WORK + 74752u <= POOL_BYTES, "T32_WORK exceeds POOL_BYTES!");
    static_assert(T32_DIRX + 18432u <= T32_DIRJ, "Repair rHits/rAct overlap T32_DIRJ!");

    __attribute__((noinline, cold, minsize, section(".text.unlikely"))) __aicore__ void LoadYColdT32(
        uint32_t qChunk0, uint32_t yLen, __ubuf__ float *origY0, __ubuf__ float *origY1) {
        Load2DToSoa(yGm_, qChunk0, yLen, origY0, origY1, D7_WORK, D7_WORK + 8192u);
    }

    __attribute__((noinline, cold, minsize, section(".text.unlikely"))) __aicore__ void FallbackShortColdT32(uint32_t qChunk0, uint32_t yLen) {
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        if (!SolveShortK4(qChunk0, yLen)) ProcessStreaming2D(qChunk0, qChunk0 + yLen);
    }

    __attribute__((noinline, cold, minsize, section(".text.unlikely"))) __aicore__ void RepairTier3InUbCold(
        uint32_t xSlice0, uint32_t totU,
        __ubuf__ uint16_t *uList16, __ubuf__ float *origY0, __ubuf__ float *origY1,
        __ubuf__ int32_t *allJ0) {
        __ubuf__ float *cx0     = Ptr<float>(OFF_CX0);
        __ubuf__ float *cx1     = Ptr<float>(OFF_CX1);
        __ubuf__ float *rD2     = Ptr<float>(T32_WORK + 12288u);
        __ubuf__ float *rTmp    = Ptr<float>(T32_WORK + 36864u);
        __ubuf__ int32_t *rHits = Ptr<int32_t>(T32_DIRX + 0u);          // 16,384 B
        __ubuf__ uint16_t *rAct = Ptr<uint16_t>(T32_DIRX + 16384u);     //  2,048 B
        __ubuf__ uint8_t *rCnt  = Ptr<uint8_t>(T32_HITP0 + 0u);         //  1,024 B
        __ubuf__ uint8_t *rMask = Ptr<uint8_t>(T32_HITP0 + 1024u);      //  1,024 B

        for (uint32_t i = 0u; i < totU; ++i) {
            rCnt[i] = 0u;
            rAct[i] = static_cast<uint16_t>(i);
            rHits[i * 4u + 0u] = -1; rHits[i * 4u + 1u] = -1;
            rHits[i * 4u + 2u] = -1; rHits[i * 4u + 3u] = -1;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);

        uint32_t remU = totU;
        EvalRepairArrays2D(cx0, cx1, 0u, xSlice0, remU, uList16, origY0, origY1, rD2, rTmp, rMask, rHits, rCnt, rAct);

        __ubuf__ float *rX0 = Ptr<float>(T32_WORK + 0u);
        __ubuf__ float *rX1 = Ptr<float>(T32_WORK + 4096u);
        for (uint32_t xBase = xSlice0; xBase < N_ && remU > 0u; xBase += 1024u) {
            uint32_t tLen = (N_ - xBase > 1024u) ? 1024u : (N_ - xBase);
            Load2DToSoa(xGm_, xBase, tLen, rX0, rX1, T32_DIRJ + 0u, T32_DIRJ + 8192u);
            EvalRepairArrays2D(rX0, rX1, xBase, tLen, remU, uList16, origY0, origY1, rD2, rTmp, rMask, rHits, rCnt, rAct);
        }

        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        for (uint32_t i = 0u; i < totU; ++i) {
            uint32_t locQ = static_cast<uint32_t>(uList16[i]);
            allJ0[locQ]         = rHits[i * 4u + 0u];
            allJ0[locQ + 1024u] = rHits[i * 4u + 1u];
            allJ0[locQ + 2048u] = rHits[i * 4u + 2u];
            allJ0[locQ + 3072u] = rHits[i * 4u + 3u];
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
    }

    // Returns true if any query needed GM fallback (so allJ0 may contain -1).
    __attribute__((noinline, hot, aligned(512), section(".text.hot.t32"))) __aicore__ bool EvalTier2Hi32K4(
        uint32_t xSlice0, uint32_t totT2, __ubuf__ int32_t *t2Idx32) {
        __ubuf__ float *cx0         = Ptr<float>(OFF_CX0);
        __ubuf__ float *cx1         = Ptr<float>(OFF_CX1);
        __ubuf__ float *origY0      = Ptr<float>(T32_ORIGY0);
        __ubuf__ float *origY1      = Ptr<float>(T32_ORIGY1);
        __ubuf__ int32_t *cidJB     = Ptr<int32_t>(T32_CIDJB);
        __ubuf__ int32_t *dirJ      = Ptr<int32_t>(T32_DIRJ);
        __ubuf__ uint32_t *hit32    = Ptr<uint32_t>(T32_HIT32);
        __ubuf__ int32_t *allJ0     = Ptr<int32_t>(T32_ALLJ0);
        __ubuf__ int32_t *zero256   = Ptr<int32_t>(T32_ZERO256);

        __ubuf__ float *dX_in       = Ptr<float>(T32_WORK + 0u);        // %512==0   (8,192 B)
        __ubuf__ float *dY_in       = Ptr<float>(T32_WORK + 8192u);     // %512==0   (8,192 B)
        __ubuf__ float *dX_sub      = Ptr<float>(T32_WORK + 16640u);    // %512==256 (8,192 B)
        __ubuf__ float *dY_sub      = Ptr<float>(T32_WORK + 24832u);    // %512==256 (8,192 B)
        __ubuf__ float *qx8         = Ptr<float>(T32_WORK + 33024u);    // %512==256 (2,048 B)
        __ubuf__ float *qy8         = Ptr<float>(T32_WORK + 35072u);    // %512==256 (2,048 B)
        __ubuf__ int32_t *blkOff    = Ptr<int32_t>(T32_WORK + 37376u);
        __ubuf__ uint32_t *t2ByteO  = Ptr<uint32_t>(T32_WORK + 38400u);
        __ubuf__ float *t2Y0        = Ptr<float>(T32_WORK + 38656u);
        __ubuf__ float *t2Y1        = Ptr<float>(T32_WORK + 38912u);
        __ubuf__ int32_t *t2CidJB   = Ptr<int32_t>(T32_WORK + 39424u);  // %512==0
        __ubuf__ int32_t *m2Cur     = Ptr<int32_t>(T32_WORK + 39936u);  // %512==0
        __ubuf__ uint8_t *t2P0      = Ptr<uint8_t>(T32_WORK + 40448u);
        __ubuf__ half *t2H          = Ptr<half>(T32_WORK + 40704u);
        __ubuf__ uint32_t *t2U      = Ptr<uint32_t>(T32_WORK + 41216u);
        __ubuf__ int32_t *m2Neg     = Ptr<int32_t>(T32_WORK + 42240u);  // %512==256
        __ubuf__ int32_t *b2Arr     = Ptr<int32_t>(T32_WORK + 42752u);
        __ubuf__ float *f2Arr       = Ptr<float>(T32_WORK + 45056u);
        __ubuf__ float *f2Clamp     = Ptr<float>(T32_WORK + 47360u);
        __ubuf__ int32_t *off2I     = Ptr<int32_t>(T32_WORK + 49664u);
        __ubuf__ float *off2F       = Ptr<float>(T32_WORK + 51968u);
        __ubuf__ float *rF          = Ptr<float>(T32_WORK + 54272u);
        __ubuf__ float *rFc         = Ptr<float>(T32_WORK + 55552u);
        __ubuf__ int32_t *rI        = Ptr<int32_t>(T32_WORK + 56832u);
        __ubuf__ int32_t *t2J0      = Ptr<int32_t>(T32_WORK + 58112u);
        __ubuf__ float *neg1F       = Ptr<float>(T32_WORK + 59392u);
        __ubuf__ uint8_t *selM      = Ptr<uint8_t>(T32_WORK + 59648u);
        __ubuf__ uint8_t *t3M       = Ptr<uint8_t>(T32_WORK + 59904u);
        __ubuf__ uint16_t *t3List16 = Ptr<uint16_t>(T32_WORK + 68608u);

        const uint32_t cx0Addr    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cx0));
        const uint32_t cx1Addr    = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cx1));
        const uint32_t origY0Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(origY0));
        const uint32_t origY1Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(origY1));
        const uint32_t cidJAddr   = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cidJB));
        const uint32_t hit32Addr  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(hit32));
        const uint32_t dirJAddr   = static_cast<uint32_t>(reinterpret_cast<uint64_t>(dirJ));

        vector_dup(neg1F, -1.0f, 1, 1, 1, 8, 0);
        if ((totT2 & 63u) != 0u) {
            set_vector_mask(0ULL, ~((1ULL << (totT2 & 63u)) - 1ULL));
            vector_dup(t2Idx32 + (totT2 & ~63u), static_cast<int32_t>(0), 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
        }
        PipeBarrier<PIPE_V>();

        uint32_t totT3 = 0u;
        #pragma nounroll
        for (uint32_t b0 = 0u; b0 < totT2; b0 += 64u) {
            uint32_t qb = (totT2 - b0 > 64u) ? 64u : (totT2 - b0);
            uint8_t brcRep = static_cast<uint8_t>((qb + 7u) >> 3);
            uint32_t pQ = static_cast<uint32_t>(brcRep) * 8u;
            uint32_t pF = pQ * 8u;
            uint8_t totRep = static_cast<uint8_t>(brcRep * 4u);

            vshl(t2ByteO, reinterpret_cast<__ubuf__ uint32_t *>(t2Idx32 + b0), 2u, 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(t2Y0), t2ByteO, origY0Addr, 8u, 1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(t2Y1), t2ByteO, origY1Addr, 8u, 1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(t2CidJB), t2ByteO, cidJAddr, 8u, 1);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(m2Cur), t2ByteO, hit32Addr, 8u, 1);
            PipeBarrier<PIPE_V>();

            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qx8),
                  reinterpret_cast<__ubuf__ uint32_t *>(t2Y0), 1, 8, brcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qy8),
                  reinterpret_cast<__ubuf__ uint32_t *>(t2Y1), 1, 8, brcRep);
            SetMaskCount();
            set_vector_mask(0, pQ);
            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vadds(blkOff + b * pQ, t2CidJB, static_cast<int32_t>(128u + b * 32u), 1, 1, 1, 8, 8);
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(dX_sub), reinterpret_cast<__ubuf__ uint32_t *>(blkOff),
                     dirJAddr, 8, 1, totRep);
            PipeBarrier<PIPE_V>();
            vshl(reinterpret_cast<__ubuf__ uint32_t *>(dY_sub), reinterpret_cast<__ubuf__ uint32_t *>(dX_sub),
                 2u, totRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(dX_in), reinterpret_cast<__ubuf__ uint32_t *>(dY_sub),
                    cx0Addr, 8u, totRep);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(dY_in), reinterpret_cast<__ubuf__ uint32_t *>(dY_sub),
                    cx1Addr, 8u, totRep);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vadd(dX_sub + b * pF, dX_in + b * pF, qx8, brcRep, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vmul(dX_in, dX_sub, dX_sub, totRep, 1, 1, 1, 8, 8, 8);
            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vadd(dY_sub + b * pF, dY_in + b * pF, qy8, brcRep, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vmla(dX_in, dY_sub, dY_sub, totRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(t2P0), 0u, 1, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vcmpvs_le(t2P0 + b * 64u, dX_in + b * pF, r2_, brcRep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();

            vconv_u82f16(t2H, t2P0, 2, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            vconv_f162s32z(reinterpret_cast<__ubuf__ int32_t *>(t2U), t2H, 4, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            vshl(t2U + 64u,  t2U + 64u,  8u,  1, 1, 1, 8, 8);
            vshl(t2U + 128u, t2U + 128u, 16u, 1, 1, 1, 8, 8);
            vshl(t2U + 192u, t2U + 192u, 24u, 1, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vor(reinterpret_cast<__ubuf__ uint16_t *>(t2U),
                reinterpret_cast<__ubuf__ uint16_t *>(t2U),
                reinterpret_cast<__ubuf__ uint16_t *>(t2U + 64u), 1, 1, 1, 1, 8, 8, 8);
            vor(reinterpret_cast<__ubuf__ uint16_t *>(t2U + 128u),
                reinterpret_cast<__ubuf__ uint16_t *>(t2U + 128u),
                reinterpret_cast<__ubuf__ uint16_t *>(t2U + 192u), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vor(reinterpret_cast<__ubuf__ uint16_t *>(m2Cur + 64u),
                reinterpret_cast<__ubuf__ uint16_t *>(t2U),
                reinterpret_cast<__ubuf__ uint16_t *>(t2U + 128u), 1, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                vsub(m2Neg, zero256, m2Cur, 2, 1, 0, 1, 8, 0, 8);
                PipeBarrier<PIPE_V>();
                vand(reinterpret_cast<__ubuf__ uint16_t *>(b2Arr + k * 128u),
                     reinterpret_cast<__ubuf__ uint16_t *>(m2Cur),
                     reinterpret_cast<__ubuf__ uint16_t *>(m2Neg), 2, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
                if (k < 3u) {
                    vsub(m2Cur, m2Cur, b2Arr + k * 128u, 2, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
            }

            vconv_s322f32(f2Arr, b2Arr, 8, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vabs(f2Arr, f2Arr, 8, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmaxs(f2Clamp, f2Arr, 1.0f, 8, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vshr(reinterpret_cast<__ubuf__ uint32_t *>(off2I), reinterpret_cast<__ubuf__ uint32_t *>(f2Clamp),
                 21u, 8, 1, 1, 8, 8, false);
            PipeBarrier<PIPE_V>();
            vadds(off2I, off2I, static_cast<int32_t>(-508), 8, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vadds(off2I + 64u, off2I + 64u, static_cast<int32_t>(128), 4, 1, 1, 16, 16);
            PipeBarrier<PIPE_V>();
            vconv_s322f32(off2F, off2I, 8, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                vcmpvs_gt(selM, f2Arr + k * 128u + 64u, 0.0f, 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                set_cmpmask(reinterpret_cast<__ubuf__ float *>(selM));
                PipeBarrier<PIPE_V>();
                vsel(rF + k * 64u, off2F + k * 128u + 64u, neg1F, 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            }
            #pragma nounroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                vcmpvs_gt(selM, f2Arr + k * 128u, 0.0f, 1, 1, 1, 8, 8);
                PipeBarrier<PIPE_V>();
                set_cmpmask(reinterpret_cast<__ubuf__ float *>(selM));
                PipeBarrier<PIPE_V>();
                #pragma nounroll
                for (uint32_t j = 3u; j > k; --j) {
                    vsel(rF + j * 64u, rF + (j - 1u) * 64u, rF + j * 64u, 1, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                }
                vsel(rF + k * 64u, off2F + k * 128u, rF + k * 64u, 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            }

            vcmpvs_lt(t3M, rF + 192u, 0.0f, 1, 1, 1, 8, 8);
            vmaxs(rFc, rF, 0.0f, 4, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(rI, rFc, 4, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vadd(rI, rI, t2CidJB, 4, 1, 1, 1, 8, 8, 0);
            PipeBarrier<PIPE_V>();
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(t2J0),
                    reinterpret_cast<__ubuf__ uint32_t *>(rI), dirJAddr, 8u, 4);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);

            uint64_t qbMask = (qb == 64u) ? ~0ULL : ((1ULL << qb) - 1ULL);
            uint64_t t3Bits = reinterpret_cast<__ubuf__ uint64_t *>(t3M)[0] & qbMask;
            if (__builtin_expect(t3Bits == 0ULL, 1)) {
                uint32_t k = 0u;
                #pragma nounroll
                for (; k + 3u < qb; k += 4u) {
                    uint32_t q0 = static_cast<uint32_t>(t2Idx32[b0 + k + 0u]);
                    uint32_t q1 = static_cast<uint32_t>(t2Idx32[b0 + k + 1u]);
                    uint32_t q2 = static_cast<uint32_t>(t2Idx32[b0 + k + 2u]);
                    uint32_t q3 = static_cast<uint32_t>(t2Idx32[b0 + k + 3u]);
                    int32_t j00 = t2J0[k + 0u],       j10 = t2J0[k + 1u],       j20 = t2J0[k + 2u],       j30 = t2J0[k + 3u];
                    int32_t j01 = t2J0[64u + k + 0u], j11 = t2J0[64u + k + 1u], j21 = t2J0[64u + k + 2u], j31 = t2J0[64u + k + 3u];
                    int32_t j02 = t2J0[128u + k + 0u],j12 = t2J0[128u + k + 1u],j22 = t2J0[128u + k + 2u],j32 = t2J0[128u + k + 3u];
                    int32_t j03 = t2J0[192u + k + 0u],j13 = t2J0[192u + k + 1u],j23 = t2J0[192u + k + 2u],j33 = t2J0[192u + k + 3u];
                    allJ0[q0]         = j00; allJ0[q1]         = j10; allJ0[q2]         = j20; allJ0[q3]         = j30;
                    allJ0[q0 + 1024u] = j01; allJ0[q1 + 1024u] = j11; allJ0[q2 + 1024u] = j21; allJ0[q3 + 1024u] = j31;
                    allJ0[q0 + 2048u] = j02; allJ0[q1 + 2048u] = j12; allJ0[q2 + 2048u] = j22; allJ0[q3 + 2048u] = j32;
                    allJ0[q0 + 3072u] = j03; allJ0[q1 + 3072u] = j13; allJ0[q2 + 3072u] = j23; allJ0[q3 + 3072u] = j33;
                }
                #pragma nounroll
                for (; k < qb; ++k) {
                    uint32_t q0 = static_cast<uint32_t>(t2Idx32[b0 + k]);
                    allJ0[q0]         = t2J0[k];
                    allJ0[q0 + 1024u] = t2J0[64u + k];
                    allJ0[q0 + 2048u] = t2J0[128u + k];
                    allJ0[q0 + 3072u] = t2J0[192u + k];
                }
            } else {
                #pragma nounroll
                for (uint32_t k = 0u; k < qb; ++k) {
                    uint32_t locQ = static_cast<uint32_t>(t2Idx32[b0 + k]);
                    if ((t3Bits >> k) & 1ULL) {
                        t3List16[totT3++] = static_cast<uint16_t>(locQ);
                    } else {
                        allJ0[locQ]         = t2J0[k];
                        allJ0[locQ + 1024u] = t2J0[64u + k];
                        allJ0[locQ + 2048u] = t2J0[128u + k];
                        allJ0[locQ + 3072u] = t2J0[192u + k];
                    }
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        }

        if (__builtin_expect(totT3 > 0u, 0)) {
            if (__builtin_expect(totT3 <= 8u, 1)) {
                const uint8_t sRep = static_cast<uint8_t>((xSlice0 + 63u) >> 6);
                const uint32_t fullW = xSlice0 >> 6;
                const uint32_t remB = xSlice0 & 63u;
                const uint64_t tailM = remB ? ((1ULL << remB) - 1ULL) : 0ULL;
                uint32_t remT3 = 0u;
                #pragma nounroll
                for (uint32_t i = 0u; i < totT3; ++i) {
                    uint32_t locQ = static_cast<uint32_t>(t3List16[i]);
                    float nqx = origY0[locQ];
                    float nqy = origY1[locQ];
                    vadds(dX_sub, cx0, nqx, sRep, 1, 1, 8, 8);
                    vadds(dY_sub, cx1, nqy, sRep, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmul(dX_in, dX_sub, dX_sub, sRep, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmla(dX_in, dY_sub, dY_sub, sRep, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vcmpvs_le(t3M, dX_in, r2_, sRep, 1, 1, 8, 8);
                    SetFlag<HardEvent::V_S>(EVENT_ID4);
                    WaitFlag<HardEvent::V_S>(EVENT_ID4);
                    __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(t3M);
                    int32_t h0 = -1, h1 = -1, h2 = -1, h3 = -1;
                    uint32_t cnt = 0u;
                    for (uint32_t w = 0u; w < static_cast<uint32_t>(sRep) && cnt < 4u; ++w) {
                        uint64_t bits = m64[w];
                        if (w == fullW) bits &= tailM;
                        while (bits && cnt < 4u) {
                            uint64_t lsb = bits & (0ULL - bits);
                            bits ^= lsb;
                            int32_t idx = static_cast<int32_t>((w << 6) + (63u - static_cast<uint32_t>(clz(static_cast<int64_t>(lsb)))));
                            if (cnt == 0u) h0 = idx;
                            else if (cnt == 1u) h1 = idx;
                            else if (cnt == 2u) h2 = idx;
                            else h3 = idx;
                            ++cnt;
                        }
                    }
                    if (__builtin_expect(cnt == 4u, 1)) {
                        allJ0[locQ]         = h0;
                        allJ0[locQ + 1024u] = h1;
                        allJ0[locQ + 2048u] = h2;
                        allJ0[locQ + 3072u] = h3;
                    } else {
                        t3List16[remT3++] = static_cast<uint16_t>(locQ);
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
                if (__builtin_expect(remT3 == 0u, 1)) return false;
                RepairTier3InUbCold(xSlice0, remT3, t3List16, origY0, origY1, allJ0);
                return true;
            }
            RepairTier3InUbCold(xSlice0, totT3, t3List16, origY0, origY1, allJ0);
            return true;
        }
        return false;
    }

    __attribute__((always_inline)) __aicore__ inline bool InitAndBuildDir8x8T32(
        uint32_t yLen, uint32_t xSlice0, float mnX, float mxX, float mnY, float mxY) {
        __ubuf__ float *cx0       = Ptr<float>(OFF_CX0);
        __ubuf__ float *cx1       = Ptr<float>(OFF_CX1);
        __ubuf__ int32_t *xRamp   = Ptr<int32_t>(OFF_XRAMP);
        __ubuf__ float *origY0    = Ptr<float>(T32_ORIGY0);
        __ubuf__ float *origY1    = Ptr<float>(T32_ORIGY1);
        __ubuf__ int32_t *cidJB   = Ptr<int32_t>(T32_CIDJB);
        __ubuf__ int32_t *cidXYB  = Ptr<int32_t>(T32_CIDXYB);
        __ubuf__ float *dirX      = Ptr<float>(T32_DIRX);
        __ubuf__ float *dirY      = Ptr<float>(T32_DIRY);
        __ubuf__ int32_t *dirJ    = Ptr<int32_t>(T32_DIRJ);
        __ubuf__ uint32_t *pat0F  = Ptr<uint32_t>(T32_PAT0F);
        __ubuf__ int32_t *zero256 = Ptr<int32_t>(T32_ZERO256);

        const uint8_t qRep = static_cast<uint8_t>((yLen + 63u) >> 6);
        const float spX = mxX - mnX;
        const float spY = mxY - mnY;
        const float limX = (mnX < 0.0f ? -mnX : mnX) + (mxX < 0.0f ? -mxX : mxX) + r_;
        const float limY = (mnY < 0.0f ? -mnY : mnY) + (mxY < 0.0f ? -mxY : mxY) + r_;
        if (__builtin_expect(!(limX < 16384.0f && limY < 16384.0f), 0)) return false;

        // CheckUnif2DFast: 4x vcmpvs (0 vreducev2!) overlapped with cid computation!
        __ubuf__ uint8_t *mChk = Ptr<uint8_t>(T32_WORK4A + 17408u);
        if (yLen >= 64u) {
            vcmpvs_lt(mChk + 0u,   origY0, mnX + 0.25f * spX, qRep, 1, 1, 8, 8);
            vcmpvs_ge(mChk + 128u, origY0, mnX + 0.75f * spX, qRep, 1, 1, 8, 8);
            vcmpvs_lt(mChk + 256u, origY1, mnY + 0.25f * spY, qRep, 1, 1, 8, 8);
            vcmpvs_ge(mChk + 384u, origY1, mnY + 0.75f * spY, qRep, 1, 1, 8, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID5);
        }

        __ubuf__ float *gxF   = Ptr<float>(T32_WORK4A + 256u);      // BG1
        __ubuf__ float *gyF   = Ptr<float>(T32_WORK4A + 4352u);     // BG1
        __ubuf__ int32_t *gxI = Ptr<int32_t>(T32_WORK4A + 8704u);   // BG0
        __ubuf__ int32_t *gyI = Ptr<int32_t>(T32_WORK4A + 12800u);  // BG0

        vadds(gxF, origY0, -mnX, qRep, 1, 1, 8, 8);
        vadds(gyF, origY1, -mnY, qRep, 1, 1, 8, 8);
        vector_dup(pat0F, 0x0F0F0F0Fu, 1, 1, 1, 8, 0);
        vector_dup(zero256, static_cast<int32_t>(0), 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();

        vmuls(origY0, origY0, -1.0f, qRep, 1, 1, 8, 8);
        vmuls(origY1, origY1, -1.0f, qRep, 1, 1, 8, 8);
        vmuls(gxF, gxF, 8.0f / spX, qRep, 1, 1, 8, 8);
        vmuls(gyF, gyF, 8.0f / spY, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vmaxs(gxF, gxF, 0.0f, qRep, 1, 1, 8, 8);
        vmaxs(gyF, gyF, 0.0f, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vmins(gxF, gxF, 7.0f, qRep, 1, 1, 8, 8);
        vmins(gyF, gyF, 7.0f, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        vconv_f322s32z(gxI, gxF, qRep, 1, 1, 8, 8);
        vconv_f322s32z(gyI, gyF, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        __ubuf__ int32_t *gxTimes8 = reinterpret_cast<__ubuf__ int32_t *>(gxF); // BG1
        __ubuf__ int32_t *cid32    = reinterpret_cast<__ubuf__ int32_t *>(gyF); // BG1
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(gxTimes8), reinterpret_cast<__ubuf__ uint32_t *>(gxI), 3u, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(cid32, gxTimes8, gyI, qRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        if ((yLen & 63u) != 0u) {
            set_vector_mask(0ULL, ~((1ULL << (yLen & 63u)) - 1ULL));
            vector_dup(cid32 + (yLen & ~63u), static_cast<int32_t>(0), 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(cidJB),  reinterpret_cast<__ubuf__ uint32_t *>(cid32), 8u, qRep, 1, 1, 8, 8);
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(cidXYB), reinterpret_cast<__ubuf__ uint32_t *>(cid32), 7u, qRep, 1, 1, 8, 8);
        vshr(reinterpret_cast<__ubuf__ uint32_t *>(gxI),    reinterpret_cast<__ubuf__ uint32_t *>(cid32), 1u, qRep, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(gxTimes8), reinterpret_cast<__ubuf__ uint32_t *>(gxI), 5u, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(cidXYB, cidXYB, gxTimes8, qRep, 1, 1, 1, 8, 8, 8);

        if (yLen >= 64u) {
            WaitFlag<HardEvent::V_S>(EVENT_ID5);
            __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(mChk);
            uint32_t fullW = yLen >> 6;
            uint32_t remB = yLen & 63u;
            uint64_t tailM = remB ? ((1ULL << remB) - 1ULL) : 0ULL;
            uint32_t q1x = 0u, q3x = 0u, q1y = 0u, q3y = 0u;
            #pragma nounroll
            for (uint32_t w = 0u; w < fullW; ++w) {
                q1x += static_cast<uint32_t>(bcnt1(m64[0u + w]));
                q3x += static_cast<uint32_t>(bcnt1(m64[16u + w]));
                q1y += static_cast<uint32_t>(bcnt1(m64[32u + w]));
                q3y += static_cast<uint32_t>(bcnt1(m64[48u + w]));
            }
            if (remB != 0u) {
                q1x += static_cast<uint32_t>(bcnt1(m64[0u + fullW] & tailM));
                q3x += static_cast<uint32_t>(bcnt1(m64[16u + fullW] & tailM));
                q1y += static_cast<uint32_t>(bcnt1(m64[32u + fullW] & tailM));
                q3y += static_cast<uint32_t>(bcnt1(m64[48u + fullW] & tailM));
            }
            uint32_t midX = (yLen > q1x + q3x) ? (yLen - q1x - q3x) : 0u;
            uint32_t midY = (yLen > q1y + q3y) ? (yLen - q1y - q3y) : 0u;
            if (!((q1x * 6u >= yLen) && (q1x * 3u <= yLen) &&
                  (q3x * 6u >= yLen) && (q3x * 3u <= yLen) &&
                  (midX * 10u >= yLen * 4u) && (midX * 10u <= yLen * 6u) &&
                  (q1y * 6u >= yLen) && (q1y * 3u <= yLen) &&
                  (q3y * 6u >= yLen) && (q3y * 3u <= yLen) &&
                  (midY * 10u >= yLen * 4u) && (midY * 10u <= yLen * 6u))) {
                PipeBarrier<PIPE_V>();
                return false;
            }
        }
        PipeBarrier<PIPE_V>();

        // FP16 + U16 2x-SIMD Directory Build (ZERO stack arrays! Tight 6.5e-4f FP16 outward pad!)
        const uint32_t dirPref = (xSlice0 > T32_DIRPREF) ? T32_DIRPREF : xSlice0;
        const uint8_t s0Rep32  = static_cast<uint8_t>((dirPref + 63u) >> 6);
        const uint8_t s0Rep16  = static_cast<uint8_t>((dirPref + 127u) >> 7);
        const int16_t dummy16  = static_cast<int16_t>(xSlice0);

        __ubuf__ half *cx0H     = Ptr<half>(T32_WORK4A + 0u);          //  2,560 B
        __ubuf__ half *cx1H     = Ptr<half>(T32_WORK4A + 2816u);       //  2,560 B
        __ubuf__ uint16_t *xR16 = Ptr<uint16_t>(T32_WORK4A + 5632u);   //  2,560 B
        __ubuf__ half *sx1H     = Ptr<half>(T32_WORK4A + 8192u);       //  3,072 B
        __ubuf__ int16_t *sJ16  = Ptr<int16_t>(T32_WORK4A + 11520u);   //  3,072 B
        __ubuf__ uint8_t *mX0   = Ptr<uint8_t>(T32_WORK4A + 14848u);   //  2,048 B
        __ubuf__ uint8_t *mX1   = Ptr<uint8_t>(T32_WORK4A + 17152u);   //  2,048 B (OPPOSITE BG!)
        __ubuf__ uint8_t *ymLo  = Ptr<uint8_t>(T32_WORK4A + 19456u);   //  2,048 B
        __ubuf__ uint8_t *ymHi  = Ptr<uint8_t>(T32_WORK4A + 21760u);   //  2,048 B (OPPOSITE BG!)
        __ubuf__ int16_t *tmpCJ = Ptr<int16_t>(T32_WORK4A + 24064u);   // 22,528 B
        __ubuf__ int16_t *dirJ16= Ptr<int16_t>(T32_WORK4A + 46592u);   //  8,192 B
        __ubuf__ half *yLoUb    = Ptr<half>(T32_WORK4A + 54784u);      //     16 B in UB (ZERO GM stack!)
        __ubuf__ half *yHiUb    = Ptr<half>(T32_WORK4A + 54816u);      //     16 B in UB

        vconv_f322f16(cx0H, cx0, s0Rep32, 1, 1, 4, 8);
        vconv_f322f16(cx1H, cx1, s0Rep32, 1, 1, 4, 8);
        SetMaskCount();
        set_vector_mask(0, dirPref * 2u);
        vreducev2(xR16, reinterpret_cast<__ubuf__ uint16_t *>(xRamp),
                  reinterpret_cast<__ubuf__ uint16_t *>(xRamp), 1, 1, 1, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);

        // Precompute yLoH/yHiH into UB (0 GM stack!) while vconv/vreducev2 execute on V!
        const float stepX = 0.125f * spX;
        const float stepY = 0.125f * spY;
        const float basePadX = r_ + 6.5e-4f * (spX + r_) + 1.0e-4f;
        const float basePadY = r_ + 6.5e-4f * (spY + r_) + 1.0e-4f;
        #pragma nounroll
        for (uint32_t k = 0u; k < T32_G; ++k) {
            float yLo = mnY + U2F(k) * stepY;
            float yHi = (k + 1u == T32_G) ? mxY : (yLo + stepY);
            float yPad = basePadY + 6.5e-4f * ((yLo < 0.0f ? -yLo : yLo) + (yHi < 0.0f ? -yHi : yHi));
            yLoUb[k] = static_cast<half>(yLo - yPad);
            yHiUb[k] = static_cast<half>(yHi + yPad);
        }
        PipeBarrier<PIPE_V>();

        // Hoist ALL 8 gx FP16 strip comparisons (computed on-the-fly in registers, ZERO stack!)
        #pragma nounroll
        for (uint32_t gx = 0u; gx < T32_G; ++gx) {
            float xLo = mnX + U2F(gx) * stepX;
            float xHi = (gx + 1u == T32_G) ? mxX : (xLo + stepX);
            float xPad = basePadX + 6.5e-4f * ((xLo < 0.0f ? -xLo : xLo) + (xHi < 0.0f ? -xHi : xHi));
            vcmpvs_ge(mX0 + gx * 256u, cx0H, static_cast<half>(xLo - xPad), s0Rep16, 1, 1, 8, 8);
            vcmpvs_le(mX1 + gx * 256u, cx0H, static_cast<half>(xHi + xPad), s0Rep16, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        vand(reinterpret_cast<__ubuf__ uint16_t *>(mX0),
             reinterpret_cast<__ubuf__ uint16_t *>(mX0),
             reinterpret_cast<__ubuf__ uint16_t *>(mX1), T32_G, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        #pragma nounroll
        for (uint32_t gx = 0u; gx < T32_G; ++gx) {
            SetMaskCount();
            set_vector_mask(0, dirPref);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(sx1H),
                      reinterpret_cast<__ubuf__ uint16_t *>(cx1H),
                      reinterpret_cast<__ubuf__ uint16_t *>(mX0 + gx * 256u), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(sJ16),
                      xR16,
                      reinterpret_cast<__ubuf__ uint16_t *>(mX0 + gx * 256u), 1, 1, 0, 8, 8);
            uint32_t stripLen = static_cast<uint32_t>(get_rsvd_cnt());
            SetMaskNorm();
            set_vector_mask(-1, -1);
            if (__builtin_expect(stripLen == 0u, 0)) {
                set_vector_mask(0ULL, ~0ULL);
                vector_dup(dirJ16 + gx * T32_G * 64u, dummy16, T32_G, 1, 1, 4, 0);
                set_vector_mask(-1, -1);
                continue;
            }
            PipeBarrier<PIPE_V>();

            uint32_t stripA128 = (stripLen + 127u) & ~127u;
            uint8_t stripRep16 = static_cast<uint8_t>(stripA128 >> 7);
            uint32_t rem128 = stripLen & 127u;
            if (rem128 != 0u) {
                uint64_t mLo = (rem128 < 64u) ? (~((1ULL << rem128) - 1ULL)) : 0ULL;
                uint64_t mHi = (rem128 < 64u) ? ~0ULL : (~((1ULL << (rem128 - 64u)) - 1ULL));
                set_vector_mask(mHi, mLo);
                vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(sx1H + (stripLen & ~127u)), static_cast<uint16_t>(0x7E00u), 1, 1, 1, 8, 0);
            }
            set_vector_mask(0ULL, ~0ULL);
            vector_dup(sJ16 + stripA128, dummy16, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t gy = 0u; gy < T32_G; ++gy) {
                half yLoVal = yLoUb[gy];
                half yHiVal = yHiUb[gy];
                vcmpvs_ge(ymLo + gy * 256u, sx1H, yLoVal, stripRep16, 1, 1, 8, 8);
                vcmpvs_le(ymHi + gy * 256u, sx1H, yHiVal, stripRep16, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vand(reinterpret_cast<__ubuf__ uint16_t *>(ymLo),
                 reinterpret_cast<__ubuf__ uint16_t *>(ymLo),
                 reinterpret_cast<__ubuf__ uint16_t *>(ymHi), T32_G, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            uint32_t sentBase32 = (stripA128 >> 3) & ~31u;
            uint64_t sentWordMask = 0x3ULL << ((stripA128 & 255u) >> 5);
            set_vector_mask(0ULL, sentWordMask);
            vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(ymLo + sentBase32),
                       0xFFFFFFFFu, T32_G, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();

            SetMaskCount();
            set_vector_mask(0, stripA128 + 64u);
            #pragma nounroll
            for (uint32_t gy = 0u; gy < T32_G; ++gy) {
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(tmpCJ + gy * 1408u),
                          reinterpret_cast<__ubuf__ uint16_t *>(sJ16),
                          reinterpret_cast<__ubuf__ uint16_t *>(ymLo + gy * 256u), 1, 1, 0, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            set_vector_mask(0ULL, ~0ULL);
            vadds(dirJ16 + gx * T32_G * 64u, tmpCJ, static_cast<int16_t>(0), T32_G, 1, 1, 4, 88);
            set_vector_mask(-1, -1);
        }
        PipeBarrier<PIPE_V>();

        __ubuf__ float *tmpDirF      = Ptr<float>(T32_WORK4A + 0u);      // 16,384 B (BG0)
        __ubuf__ uint32_t *tmpDirOff = Ptr<uint32_t>(T32_WORK4A + 256u); //  8,192 B (BG1)
        vconv_s162f32(tmpDirF, dirJ16, T32_CELLS, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vconv_f322s32z(dirJ, tmpDirF, T32_CELLS, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        const uint32_t cx0Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cx0));
        const uint32_t cx1Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(cx1));
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vshl(tmpDirOff,       reinterpret_cast<__ubuf__ uint32_t *>(dirJ),       2u, 32, 1, 1, 8, 16);
        vshl(tmpDirOff + 32u, reinterpret_cast<__ubuf__ uint32_t *>(dirJ + 64u), 2u, 32, 1, 1, 8, 16);
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(dirX), tmpDirOff, cx0Addr, 9u, 32);
        vgather(reinterpret_cast<__ubuf__ uint32_t *>(dirY), tmpDirOff, cx1Addr, 9u, 32);
        PipeBarrier<PIPE_V>();
        return true;
    }

    __attribute__((noinline, hot, aligned(8192), section(".text.hot.t32"))) __aicore__ bool SolveChunkHotBodyT32(
        uint32_t qChunk0, uint32_t yLen, uint32_t xSlice0, bool yPrefetched, bool compareShort) {
        __ubuf__ float *cx0       = Ptr<float>(OFF_CX0);
        __ubuf__ float *cx1       = Ptr<float>(OFF_CX1);
        __ubuf__ int32_t *xRamp   = Ptr<int32_t>(OFF_XRAMP);
        __ubuf__ float *origY0    = Ptr<float>(T32_ORIGY0);
        __ubuf__ float *origY1    = Ptr<float>(T32_ORIGY1);
        __ubuf__ int32_t *cidJB   = Ptr<int32_t>(T32_CIDJB);
        __ubuf__ int32_t *cidXYB  = Ptr<int32_t>(T32_CIDXYB);
        __ubuf__ float *dirX      = Ptr<float>(T32_DIRX);
        __ubuf__ float *dirY      = Ptr<float>(T32_DIRY);
        __ubuf__ int32_t *dirJ    = Ptr<int32_t>(T32_DIRJ);
        __ubuf__ uint8_t *hitP0   = Ptr<uint8_t>(T32_HITP0);
        __ubuf__ uint32_t *hit32  = Ptr<uint32_t>(T32_HIT32);
        __ubuf__ int32_t *allJ0   = Ptr<int32_t>(T32_ALLJ0);
        __ubuf__ uint32_t *pat0F  = Ptr<uint32_t>(T32_PAT0F);
        __ubuf__ int32_t *zero256 = Ptr<int32_t>(T32_ZERO256);

        const uint8_t qRep  = static_cast<uint8_t>((yLen + 63u) >> 6);
        const uint32_t qA64 = static_cast<uint32_t>(qRep) * 64u;
        float nanVal = NanFloat();

        SetMaskNorm();
        set_vector_mask(-1, -1);
        if ((yLen & 63u) != 0u) {
            set_vector_mask(0ULL, ~((1ULL << (yLen & 63u)) - 1ULL));
            vector_dup(origY0 + (yLen & ~63u), 0.0f, 1, 1, 1, 8, 0);
            vector_dup(origY1 + (yLen & ~63u), 0.0f, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }
        if (__builtin_expect(yPrefetched, 1)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if constexpr (sizeof(DT_X) == 2) {
                SetMaskCount();
                set_vector_mask(0, yLen * 2u);
                vconv_f162f32(Ptr<float>(D7_WORK), Ptr<half>(D7_WORK + 8192u), 1, 1, 1, 8, 4);
                SetMaskNorm();
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
            }
            DeinterleaveAosToSoaPtr<2u>(origY0, origY1, origY1, Ptr<float>(D7_WORK), nullptr, yLen);
        }

        {
            uint32_t dB = xSlice0 & ~63u;
            set_vector_mask(0ULL, 1ULL << (xSlice0 & 63u));
            vector_dup(cx0 + dB, nanVal, 1, 1, 1, 8, 0);
            vector_dup(cx1 + dB, nanVal, 1, 1, 1, 8, 0);
            set_vector_mask(-1, -1);
        }
        __ubuf__ float *mm = Ptr<float>(T32_WORK4A);
        #pragma nounroll
        for (uint32_t ax = 0u; ax < 2u; ++ax) {
            VecMinMaxF32(mm + ax * 128u, mm + ax * 128u + 64u, (ax == 0u) ? origY0 : origY1, yLen);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        const float mnX = mm[0],   mxX = mm[64],  spX = mxX - mnX;
        const float mnY = mm[128], mxY = mm[192], spY = mxY - mnY;

        if (__builtin_expect(compareShort, 0)) {
            float widthX = spX > r_ ? spX : r_;
            float widthY = spY > r_ ? spY : r_;
            float occupancy = (r_ / widthX) * (r_ / widthY);
            uint32_t indexed = (xSlice0 < T32_DIRPREF) ? xSlice0 : T32_DIRPREF;
            if (occupancy * U2F(indexed) <= 1.5f || occupancy * 128.0f >= 3.0f ||
                !(spX > 2.0f * r_) || !(spY > 2.0f * r_)) {
                FallbackShortColdT32(qChunk0, yLen);
                return true;
            }
        }
        if (!(spX > 2.0f * r_) || !(spX < 3.4e38f) || !(spY > 2.0f * r_) || !(spY < 3.4e38f)) return false;

        if (!InitAndBuildDir8x8T32(yLen, xSlice0, mnX, mxX, mnY, mxY)) return false;

        // pktLen = 192 (6 packets instead of 8!) with strict BG0/BG1 alignment!
        __ubuf__ float *dX_in    = Ptr<float>(T32_WORK4A + 0u);         // 24,576 B (%512==0, BG0)
        __ubuf__ float *dY_in    = Ptr<float>(T32_WORK4A + 24576u);     // 24,576 B (%512==0, BG0)
        __ubuf__ float *dX_sub   = Ptr<float>(T32_WORK4A + 49408u);     // 24,576 B (%512==256, BG1)
        __ubuf__ float *dY_sub   = Ptr<float>(T32_WORK4A + 73984u);     // 24,576 B (%512==256, BG1)
        __ubuf__ float *qx8      = Ptr<float>(T32_WORK4A + 98560u);     //  6,144 B (%512==256, BG1)
        __ubuf__ float *qy8      = Ptr<float>(T32_WORK4A + 104704u);    //  6,144 B (%512==256, BG1)
        __ubuf__ int32_t *blkOff = Ptr<int32_t>(T32_WORK4A + 110848u);  //  3,072 B

        const uint32_t dirJAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(dirJ));
        const uint32_t dirXAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(dirX));
        const uint32_t dirYAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(dirY));

        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(hitP0), 0u, 16, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();

        #pragma nounroll
        for (uint32_t q0 = 0u; q0 < yLen; q0 += 192u) {
            uint32_t pktLen = (yLen - q0 > 192u) ? 192u : (yLen - q0);
            uint8_t pBrcRep = static_cast<uint8_t>((pktLen + 7u) >> 3);
            uint32_t pQ     = static_cast<uint32_t>(pBrcRep) * 8u;
            uint32_t pF     = pQ * 8u;
            uint8_t totRep  = static_cast<uint8_t>(pBrcRep * 4u);

            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qx8),
                  reinterpret_cast<__ubuf__ uint32_t *>(origY0 + q0), 1, 8, pBrcRep);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(qy8),
                  reinterpret_cast<__ubuf__ uint32_t *>(origY1 + q0), 1, 8, pBrcRep);
            SetMaskCount();
            set_vector_mask(0, pQ);
            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vadds(blkOff + b * pQ, cidXYB + q0, static_cast<int32_t>(b * 32u), 1, 1, 1, 8, 8);
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(dX_in), reinterpret_cast<__ubuf__ uint32_t *>(blkOff),
                     dirXAddr, 8, 1, totRep);
            vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(dY_in), reinterpret_cast<__ubuf__ uint32_t *>(blkOff),
                     dirYAddr, 8, 1, totRep);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vadd(dX_sub + b * pF, dX_in + b * pF, qx8, pBrcRep, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();

            vmul(dX_in, dX_sub, dX_sub, totRep, 1, 1, 1, 8, 8, 8);
            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vadd(dY_sub + b * pF, dY_in + b * pF, qy8, pBrcRep, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vmla(dX_in, dY_sub, dY_sub, totRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                vcmpvs_le(hitP0 + b * 1024u + q0, dX_in + b * pF, r2_, pBrcRep, 1, 1, 8, 8);
            }
        }
        PipeBarrier<PIPE_V>();

        // Strict BG0/BG1 layout for unpack + first-4 + IEEE-754 decode:
        __ubuf__ half *hTmp     = Ptr<half>(T32_WORK + 0u);          // %512==0   (8,192 B)
        __ubuf__ int32_t *uP0   = Ptr<int32_t>(T32_WORK + 8192u);    // %512==0   (4,096 B)
        __ubuf__ int32_t *uP1   = Ptr<int32_t>(T32_WORK + 12544u);   // %512==256 (4,096 B)
        __ubuf__ int32_t *uP2   = Ptr<int32_t>(T32_WORK + 16896u);   // %512==0   (4,096 B)
        __ubuf__ int32_t *uP3   = Ptr<int32_t>(T32_WORK + 21248u);   // %512==256 (4,096 B)
        __ubuf__ int32_t *bArr  = Ptr<int32_t>(T32_WORK + 25600u);   // %512==0   (16,384 B)
        __ubuf__ float *fArr    = Ptr<float>(T32_WORK + 42240u);     // %512==256 (16,384 B)
        __ubuf__ int32_t *mCur  = Ptr<int32_t>(T32_WORK + 58624u);   // %512==256 (4,096 B)
        __ubuf__ int32_t *mNeg  = Ptr<int32_t>(T32_WORK + 62976u);   // %512==0   (4,096 B)
        __ubuf__ uint8_t *uMask = Ptr<uint8_t>(T32_WORK + 67072u);   // %512==0
        __ubuf__ int32_t *t2Idx = Ptr<int32_t>(T32_WORK + 70656u);

        vconv_u82f16(hTmp, hitP0, 32, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vconv_f162s32z(uP0, hTmp + 0u,    qRep, 1, 1, 8, 4);
        vconv_f162s32z(uP1, hTmp + 1024u, qRep, 1, 1, 8, 4);
        vconv_f162s32z(uP2, hTmp + 2048u, qRep, 1, 1, 8, 4);
        vconv_f162s32z(uP3, hTmp + 3072u, qRep, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        // Out-of-place BG-staggered vshl (eliminates 48 in-place BG conflicts!)
        __ubuf__ int32_t *sP1 = bArr;              // BG0 (reads uP1 BG1)
        __ubuf__ int32_t *sP2 = reinterpret_cast<__ubuf__ int32_t *>(fArr); // BG1 (reads uP2 BG0)
        __ubuf__ int32_t *sP3 = bArr + 1024u;      // BG0 (reads uP3 BG1)
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(sP1), reinterpret_cast<__ubuf__ uint32_t *>(uP1), 8u,  qRep, 1, 1, 8, 8);
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(sP2), reinterpret_cast<__ubuf__ uint32_t *>(uP2), 16u, qRep, 1, 1, 8, 8);
        vshl(reinterpret_cast<__ubuf__ uint32_t *>(sP3), reinterpret_cast<__ubuf__ uint32_t *>(uP3), 24u, qRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vor(reinterpret_cast<__ubuf__ uint16_t *>(uP1),
            reinterpret_cast<__ubuf__ uint16_t *>(uP0),
            reinterpret_cast<__ubuf__ uint16_t *>(sP1), qRep, 1, 1, 1, 8, 8, 8); // uP0(BG0)|sP1(BG0)->uP1(BG1)
        vor(reinterpret_cast<__ubuf__ uint16_t *>(uP2),
            reinterpret_cast<__ubuf__ uint16_t *>(sP2),
            reinterpret_cast<__ubuf__ uint16_t *>(sP3), qRep, 1, 1, 1, 8, 8, 8); // sP2(BG1)|sP3(BG0)->uP2(BG0)
        PipeBarrier<PIPE_V>();
        vor(reinterpret_cast<__ubuf__ uint16_t *>(hit32),
            reinterpret_cast<__ubuf__ uint16_t *>(uP1),
            reinterpret_cast<__ubuf__ uint16_t *>(uP2), qRep, 1, 1, 1, 8, 8, 8); // uP1(BG1)|uP2(BG0)->hit32(BG1)
        PipeBarrier<PIPE_V>();

        // Zero-copy k=0 from hit32 (BG1) with zero256 (BG0), mNeg (BG0), bArr (BG0), mCur (BG1)!
        vsub(mNeg, zero256, reinterpret_cast<__ubuf__ int32_t *>(hit32), qRep, 1, 0, 1, 8, 0, 8);
        PipeBarrier<PIPE_V>();
        vand(reinterpret_cast<__ubuf__ uint16_t *>(bArr),
             reinterpret_cast<__ubuf__ uint16_t *>(hit32),
             reinterpret_cast<__ubuf__ uint16_t *>(mNeg), qRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(mCur, reinterpret_cast<__ubuf__ int32_t *>(hit32), bArr, qRep, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        #pragma nounroll
        for (uint32_t k = 1u; k < 4u; ++k) {
            vsub(mNeg, zero256, mCur, qRep, 1, 0, 1, 8, 0, 8);
            PipeBarrier<PIPE_V>();
            vand(reinterpret_cast<__ubuf__ uint16_t *>(bArr + k * qA64),
                 reinterpret_cast<__ubuf__ uint16_t *>(mCur),
                 reinterpret_cast<__ubuf__ uint16_t *>(mNeg), qRep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            if (k < 3u) {
                vsub(mCur, mCur, bArr + k * qA64, qRep, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            }
        }

        const uint8_t qRep4 = static_cast<uint8_t>(qRep * 4u);
        vconv_s322f32(fArr, bArr, qRep4, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vabs(reinterpret_cast<__ubuf__ float *>(bArr), fArr, qRep4, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vcmpvs_eq(uMask, reinterpret_cast<__ubuf__ float *>(bArr) + 3u * qA64, 0.0f, qRep, 1, 1, 8, 8);
        vmaxs(fArr, reinterpret_cast<__ubuf__ float *>(bArr), 1.0f, qRep4, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vshr(reinterpret_cast<__ubuf__ uint32_t *>(bArr), reinterpret_cast<__ubuf__ uint32_t *>(fArr),
             21u, qRep4, 1, 1, 8, 8, false);
        PipeBarrier<PIPE_V>();
        vadds(reinterpret_cast<__ubuf__ int32_t *>(fArr), bArr, static_cast<int32_t>(-508), qRep4, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        __ubuf__ int32_t *offAll = uP0;
        #pragma nounroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            vadd(offAll + k * qA64, reinterpret_cast<__ubuf__ int32_t *>(fArr) + k * qA64, cidJB, qRep, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        #pragma nounroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(allJ0 + k * 1024u),
                    reinterpret_cast<__ubuf__ uint32_t *>(offAll + k * qA64), dirJAddr, 8u, qRep);
        }
        PipeBarrier<PIPE_V>();

        SetMaskCount();
        set_vector_mask(0, yLen);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(t2Idx),
                  reinterpret_cast<__ubuf__ uint32_t *>(xRamp),
                  reinterpret_cast<__ubuf__ uint32_t *>(uMask), 1, 1, 0, 8, 8);
        uint32_t totT2 = static_cast<uint32_t>(get_rsvd_cnt());
        SetMaskNorm();
        set_vector_mask(-1, -1);
        bool anyNeg = false;
        if (__builtin_expect(totT2 > 0u, 0)) {
            PipeBarrier<PIPE_V>();
            anyNeg = EvalTier2Hi32K4(xSlice0, totT2, t2Idx);
        }

        __ubuf__ int64_t *out0_0   = Ptr<int64_t>(T32_WORK + 0u);
        __ubuf__ int64_t *out1_0   = Ptr<int64_t>(T32_WORK + 8192u);
        __ubuf__ int64_t *out0_1   = Ptr<int64_t>(T32_WORK + 16384u);
        __ubuf__ int64_t *out1_1   = Ptr<int64_t>(T32_WORK + 24576u);
        __ubuf__ int32_t *eIbase   = Ptr<int32_t>(T32_WORK + 32768u);
        __ubuf__ int32_t *eI32     = Ptr<int32_t>(T32_WORK + 36864u);
        __ubuf__ int32_t *eNegM    = Ptr<int32_t>(T32_WORK + 41216u);
        __ubuf__ int32_t *eBrc8    = Ptr<int32_t>(T32_WORK + 45568u);
        __ubuf__ int32_t *eJ32     = Ptr<int32_t>(T32_WORK + 53760u);
        __ubuf__ int32_t *interOff = Ptr<int32_t>(T32_DIRX + 0u);
        __ubuf__ uint32_t *iTmpA   = Ptr<uint32_t>(T32_DIRX + 4352u);
        __ubuf__ uint32_t *iTmpB   = Ptr<uint32_t>(T32_DIRX + 8704u);

        const uint32_t allJ0Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(allJ0));
        vshr(iTmpA, reinterpret_cast<__ubuf__ uint32_t *>(xRamp), 2u, 16, 1, 1, 8, 8, false);
        SetMaskCount();
        set_vector_mask(0, 256u);
        vadds(eI32, xRamp, static_cast<int32_t>(qChunk0), 1, 1, 1, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
        vshl(iTmpB, iTmpA, 2u, 16, 1, 1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(eBrc8),
              reinterpret_cast<__ubuf__ uint32_t *>(eI32), 1, 8, 32);
        PipeBarrier<PIPE_V>();
        vsub(reinterpret_cast<__ubuf__ int32_t *>(iTmpA), xRamp,
             reinterpret_cast<__ubuf__ int32_t *>(iTmpB), 16, 1, 1, 1, 8, 8, 8);
        SetMaskCount();
        set_vector_mask(0, 2048u);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(eIbase),
                  reinterpret_cast<__ubuf__ uint32_t *>(eBrc8), pat0F, 1, 1, 0, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
        vshl(iTmpA, iTmpA, 12u, 16, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(interOff, reinterpret_cast<__ubuf__ int32_t *>(iTmpA),
             reinterpret_cast<__ubuf__ int32_t *>(iTmpB), 16, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        bool busy0 = false, busy1 = false;
        uint32_t pp = 0u;
        #pragma nounroll
        for (uint32_t q0 = 0u; q0 < yLen; q0 += 256u) {
            uint32_t eLen = (yLen - q0 > 256u) ? 256u : (yLen - q0);
            uint32_t eE = eLen * 4u;
            uint8_t eRep = static_cast<uint8_t>((eE + 63u) >> 6);
            if (q0 > 0u) {
                vadds(eIbase, eIbase, static_cast<int32_t>(256), eRep, 1, 1, 8, 8);
            }
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(eJ32),
                    reinterpret_cast<__ubuf__ uint32_t *>(interOff),
                    allJ0Addr + q0 * 4u, 8u, eRep);
            PipeBarrier<PIPE_V>();
            __ubuf__ int64_t *o0 = (pp == 0u) ? out0_0 : out0_1;
            __ubuf__ int64_t *o1 = (pp == 0u) ? out1_0 : out1_1;
            event_t ev = (pp == 0u) ? EVENT_ID2 : EVENT_ID3;
            if (pp == 0u ? busy0 : busy1) {
                WaitFlag<HardEvent::MTE3_V>(ev);
                if (pp == 0u) busy0 = false; else busy1 = false;
            }
            if (__builtin_expect(!anyNeg, 1)) {
                SetMaskCount();
                set_vector_mask(0, eE);
                vconv_s322s64(o0, eIbase, 1, 1, 1, 8, 4);
                vconv_s322s64(o1, eJ32,   1, 1, 1, 8, 4);
                SetMaskNorm();
                set_vector_mask(-1, -1);
            } else {
                ConvertJ32AndIbaseToOut64(o0, o1, eI32, eNegM, eIbase, eJ32, eE);
            }
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            StoreOutPairRaw(outGmBase_, E_, static_cast<uint64_t>(qChunk0 + q0) * 4u, eE, o0, o1);
            SetFlag<HardEvent::MTE3_V>(ev);
            if (pp == 0u) busy0 = true; else busy1 = true;
            pp ^= 1u;
        }
        if (busy0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (busy1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        return true;
    }

    __attribute__((always_inline)) __aicore__ inline bool SolveChunkDir8x8Tier32K4(
        uint32_t qChunk0, uint32_t yLen, uint32_t xSlice0, bool yPrefetched, bool compareShort) {
        if ((yLen < 64u && !compareShort) || xSlice0 >= X_SLICE0_MAX) {
            if (yPrefetched) WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            return false;
        }
        if (__builtin_expect(!yPrefetched, 0)) {
            LoadYColdT32(qChunk0, yLen, Ptr<float>(T32_ORIGY0), Ptr<float>(T32_ORIGY1));
        }
        return SolveChunkHotBodyT32(qChunk0, yLen, xSlice0, yPrefetched, compareShort);
    }
