#pragma once

// ============================================================================
// MODE 6 v11.2 (DIM_D=3, TC3 / TC9): Zero-Sort 12+16+12 Cube Grid + X0-Prefetch + 0% ICM
//   - 40 cores: 12+16+12 (3x4, 4x4, 3x4 with Z=0.30/0.70) -> tighter cube AABBs & lower max-core work!
//   - Batched 3-axis VecMinMax + uniformity check overlapped behind X Tile-0 MTE2 prefetch!
//   - Burst-8 EvalOctetSentinel16 (aligned <= 768) + inlined compact EvalContinueCtzSmallM
//   - Entire hot loop (Filter + Eval16 + EvalContinue + EmitKMult8) packed in ONE < 7.9 KB aligned(8192) block -> 0.00% ICM!
//   - 100% Pure ASCENDC_TPL_AIV_ONLY, ws = 0 B
// ============================================================================

#ifndef SMALLM_UNIF_FLUSH
#define SMALLM_UNIF_FLUSH 640u
#endif
#ifndef SMALLM_CONT_FLUSH
#define SMALLM_CONT_FLUSH 1u
#endif
#ifndef SMALLM_PREWARM_MODE
#define SMALLM_PREWARM_MODE 5
#endif
#ifndef SMALLM_GRID_MODE
#define SMALLM_GRID_MODE 0
#endif

template <typename DT_X>
class KernelRadiusVoxel3DSmallM {
public:
    static constexpr uint32_t Q_CAP        = 128u;
    static constexpr uint32_t TILE         = 2048u;
    static constexpr uint32_t PAT3_WORDS   = 192u;               // 768 B = 6144 bits = 2048*3
    static constexpr uint32_t CAND_STRIDE  = 2816u;              // >= 768 + TILE(2048) -> frees 12 KB for persistent i12_3!
    static constexpr uint32_t EVAL_TILE    = 1792u;              // 28 reps of 64f (28*2=56<64)
    static constexpr uint32_t HIT_STRIDE   = 1856u;              // 1792 + 64 (232 blocks <= 255)
    static constexpr uint32_t QMASK_STRIDE = 256u;               // 28*8 B + 32 B sentinel = 8*32 B
    static constexpr uint32_t EMIT_CAP     = 512u;               // 4 KB per ping-pong MTE3 bank

    // Fixed persistent buffers (0 .. 86,784 B)
    static constexpr uint32_t OFF_HITJ    = 0u;                  // 16,384 B (128 * 32 * 4)
    static constexpr uint32_t OFF_MYY0    = 16384u;              // 512 B (128 f32)
    static constexpr uint32_t OFF_MYY1    = 16896u;              // 512 B
    static constexpr uint32_t OFF_MYY2    = 17408u;              // 512 B
    static constexpr uint32_t OFF_MYQ     = 17920u;              // 512 B (128 i32)
    static constexpr uint32_t OFF_IDBUF   = 18432u;              // 256 B (128 u16)
    static constexpr uint32_t OFF_HITCNT  = 18688u;              // 256 B (128 u16)
    static constexpr uint32_t OFF_PAT0    = 18944u;              // 768 B
    static constexpr uint32_t OFF_PAT1    = 19712u;              // 768 B
    static constexpr uint32_t OFF_PAT2    = 20480u;              // 768 B
    static constexpr uint32_t OFF_IDXRAMP = 21248u;              // 8,192 B (2048 i32)
    static constexpr uint32_t OFF_I12_3   = 29440u;              // 12,288 B (6,144 i16 = 0,4,8..24572, PERSISTENT!)
    static constexpr uint32_t OFF_CAND0   = 41728u;              // 11,264 B (2816 f32)
    static constexpr uint32_t OFF_CAND1   = OFF_CAND0 + CAND_STRIDE * 4u;
    static constexpr uint32_t OFF_CAND2   = OFF_CAND1 + CAND_STRIDE * 4u;
    static constexpr uint32_t OFF_CANDJ   = OFF_CAND2 + CAND_STRIDE * 4u;
    static constexpr uint32_t OFF_WORK    = OFF_CANDJ + CAND_STRIDE * 4u; // 86,784 B EXACT!

    // Overlay A: Double-buffered TILE=2048 MTE2 + Interleaved Direct-3D Filter / Y SoA (86,784 .. 173,568 B)
    static constexpr uint32_t OFF_RAW0    = OFF_WORK;            // 24,576 B (FP32 ping 0)
    static constexpr uint32_t OFF_RAW1    = OFF_WORK + 24576u;   // 24,576 B (FP32 ping 1)
    static constexpr uint32_t OFF_HALF0   = OFF_WORK;            // 12,288 B (FP16 ping 0)
    static constexpr uint32_t OFF_HALF1   = OFF_WORK + 12288u;   // 12,288 B (FP16 ping 1)
    static constexpr uint32_t OFF_F32RAW  = OFF_WORK + 24576u;   // 24,576 B (FP16->FP32 decode)
    static constexpr uint32_t OFF_SOA0    = OFF_WORK + 49152u;   // 8,192 B (Y init only)
    static constexpr uint32_t OFF_SOA1    = OFF_SOA0 + 8192u;    // 8,192 B
    static constexpr uint32_t OFF_SOA2    = OFF_SOA1 + 8192u;    // 8,192 B
    static constexpr uint32_t OFF_LOVEC   = OFF_WORK + 49408u;   // 12,288 B (BG1)
    static constexpr uint32_t OFF_HIVEC   = OFF_WORK + 61952u;   // 12,288 B (BG2)
    static constexpr uint32_t OFF_OUTI12  = OFF_WORK + 74240u;   //  4,096 B (2,048 i16)
    static constexpr uint32_t OFF_FTMP    = OFF_WORK + 78336u;   //  8,192 B (aliases mLo..mShW)
    static constexpr uint32_t OFF_MSKIP1  = OFF_WORK + 86528u;   //    256 B
    static constexpr uint32_t OFF_A_END   = OFF_WORK + 86784u;

    // Overlay C: EvalOctetSentinel burst=4 & burst=8 (aligned <= 768)
    static constexpr uint32_t OFF_SJWORK   = OFF_WORK;
    static constexpr uint32_t OFF_SJF      = OFF_SJWORK + HIT_STRIDE * 4u;
    static constexpr uint32_t OFF_DBASE    = ((OFF_SJF + EVAL_TILE * 4u) + 1023u) & ~1023u; // 102,400 (BG0)
    static constexpr uint32_t OFF_TMPBASE  = OFF_DBASE + 4u * EVAL_TILE * 4u + 256u;        // 131,328 (BG1)
    static constexpr uint32_t OFF_HITTMP   = OFF_TMPBASE + 4u * EVAL_TILE * 4u;
    static constexpr uint32_t OFF_HITJ16   = OFF_HITTMP + 16384u;                           // 176,640 (8,192 B)
    static constexpr uint32_t OFF_IGNMASK  = OFF_HITTMP + 4u * HIT_STRIDE * 4u;
    static constexpr uint32_t OFF_C_END    = OFF_IGNMASK + 1024u;

    static constexpr uint32_t OFF_DBASE8   = OFF_DBASE;                            // 102,400 (BG0, 28,672 B for aligned<=896)
    static constexpr uint32_t OFF_TMPBASE8 = OFF_DBASE8 + 28672u + 256u;           // 131,328 (BG1, 28,672 B)
    static constexpr uint32_t OFF_HITTMP8  = OFF_TMPBASE8 + 28672u + 256u;         // 160,256 (15,360 B -> 175,616 <= OFF_HITJ16!)

    // Overlay E: Ping-Pong Emit
    static constexpr uint32_t OFF_OUT0A   = OFF_WORK;
    static constexpr uint32_t OFF_OUT1A   = OFF_OUT0A + 4096u;
    static constexpr uint32_t OFF_OUT0B   = OFF_OUT1A + 4096u;
    static constexpr uint32_t OFF_OUT1B   = OFF_OUT0B + 4096u;
    static constexpr uint32_t OFF_IBASE   = OFF_OUT1B + 4096u;
    static constexpr uint32_t OFF_I32     = OFF_IBASE + 2048u;
    static constexpr uint32_t OFF_NEGM    = OFF_I32 + 2048u;
    static constexpr uint32_t OFF_JPACK   = OFF_NEGM + 2048u;
    static constexpr uint32_t OFF_E_END   = OFF_JPACK + 2048u;

    // Top Masks (192,512 .. 196,096 B == 192 KB)
    static constexpr uint32_t OFF_MASK     = 192512u;
    static constexpr uint32_t OFF_QMASK    = OFF_MASK + 1536u;
    static constexpr uint32_t OFF_SENTMASK = OFF_QMASK + 1024u;
    static constexpr uint32_t POOL_BYTES   = OFF_SENTMASK + 1024u;

    static_assert(POOL_BYTES <= 196096u, "MODE=6 POOL_BYTES exceeds 192KB UB!");
    static_assert(OFF_A_END <= OFF_MASK, "MODE=6 Overlay A exceeds OFF_MASK!");
    static_assert(OFF_C_END <= OFF_MASK, "MODE=6 Overlay C exceeds OFF_MASK!");
    static_assert(OFF_HITTMP8 + 15360u <= OFF_HITJ16, "MODE=6 Burst-8 hitTmp16 overlaps OFF_HITJ16!");
    static_assert(OFF_HITJ16 + 8192u <= OFF_IGNMASK, "MODE=6 OFF_HITJ16 overlaps OFF_IGNMASK!");
    static_assert(OFF_E_END <= OFF_MASK, "MODE=6 Overlay E exceeds OFF_MASK!");

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR ptr_x, GM_ADDR ptr_y, GM_ADDR out,
                                const RadiusTilingData &td) {
        (void)ptr_x;
        (void)ptr_y;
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
        kStride_ = AlignUp32U(K_, 8u);
        blkIdx_ = GetBlockIdx();
        blkNum_ = GetBlockNum();

        xGmBase_ = reinterpret_cast<__gm__ DT_X *>(x);
        yGmBase_ = reinterpret_cast<__gm__ DT_X *>(y);
        outGmBase_ = reinterpret_cast<__gm__ int64_t *>(out);

        pipe_.InitBuffer(poolBuf_, POOL_BYTES);
        poolBase_ = reinterpret_cast<__ubuf__ uint8_t *>(poolBuf_.Get<uint8_t>().GetPhyAddr());
    }

    __aicore__ inline void Process() {
        if (blkNum_ <= 1u || gx_ * gy_ * gz_ != blkNum_) {
            InitPat3Masks(Ptr<uint32_t>(OFF_PAT0), Ptr<uint32_t>(OFF_PAT1), Ptr<uint32_t>(OFF_PAT2), PAT3_WORDS);
            InitLinearRampI32Raw(Ptr<int32_t>(OFF_IDXRAMP), 0, 1, TILE);
            InitI12_3Table();
            ProcessContiguousSmallM();
            return;
        }

        // 40-Core Grid Selection (0 = 12+16+12 Z=0.30/0.70, 1 = 4x5x2 uniform)
        uint32_t lx = gx_, ly = gy_, lz = gz_;
        uint32_t bx, by, bz;
        if (blkNum_ == 40u && SMALLM_GRID_MODE == 0) {
            lz = 30u; // InteriorCompFrac3D(30u, 1/2) = 0.30 / 0.70!
            if (blkIdx_ < 12u) {
                bz = 0u; lx = 3u; ly = 4u;
                bx = blkIdx_ >> 2; by = blkIdx_ & 3u;
            } else if (blkIdx_ < 28u) {
                bz = 1u; lx = 4u; ly = 4u;
                uint32_t loc = blkIdx_ - 12u;
                bx = loc >> 2; by = loc & 3u;
            } else {
                bz = 2u; lx = 3u; ly = 4u;
                uint32_t loc = blkIdx_ - 28u;
                bx = loc >> 2; by = loc & 3u;
            }
        } else {
            bx = blkIdx_ % gx_;
            by = (blkIdx_ / gx_) % gy_;
            bz = blkIdx_ / (gx_ * gy_);
        }
        uint32_t lzAct = (lz == 30u) ? 3u : lz;

        __ubuf__ float *soa0 = Ptr<float>(OFF_SOA0);
        __ubuf__ float *soa1 = Ptr<float>(OFF_SOA1);
        __ubuf__ float *soa2 = Ptr<float>(OFF_SOA2);

        // Cooperative L2 Prewarm (configurable via SMALLM_PREWARM_MODE)
        bool pwIssued = false;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        IssueLoad3DRaw(yGmBase_, 0u, M_, 0u);

#if SMALLM_PREWARM_MODE == 5
        // MODE 5: Y FIRST (zero warm delay!), then compact disjoint X + Out L2 prewarm (EVENT_ID1)
        {
            uint32_t pw0 = (N_ * blkIdx_) / blkNum_;
            uint32_t pw1 = (N_ * (blkIdx_ + 1u)) / blkNum_;
            uint32_t pwLen = pw1 - pw0;
            if (pwLen > 1024u) pwLen = 1024u;
            uint32_t outTot64 = 2u * E_;
            uint32_t ow0 = ((outTot64 / blkNum_) * blkIdx_ + 3u) & ~3u;
            uint32_t ow1 = ((outTot64 / blkNum_) * (blkIdx_ + 1u)) & ~3u;
            uint32_t owBlks = (ow1 > ow0) ? ((ow1 - ow0) >> 2) : 0u;
            constexpr uint32_t maxOwBlks = (sizeof(DT_X) == 4) ? 384u : 192u;
            if (owBlks > maxOwBlks) owBlks = maxOwBlks;
            if (pwLen > 0u || owBlks > 0u) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                if (pwLen > 0u) {
                    __gm__ DT_X *gmPtr = xGmBase_ + static_cast<uint64_t>(pw0) * 3u;
                    if constexpr (sizeof(DT_X) == 4) {
                        copy_gm_to_ubuf_align_b32(Ptr<int32_t>(OFF_RAW1), reinterpret_cast<__gm__ int32_t *>(gmPtr),
                                                  0, 1, pwLen * 12u, 0, 0, 0, 0);
                    } else {
                        copy_gm_to_ubuf_align_b16(Ptr<half>(OFF_HALF1), gmPtr,
                                                  0, 1, pwLen * 6u, 0, 0, 0, 0);
                    }
                }
                if (owBlks > 0u) {
                    constexpr uint32_t outDstOff = (sizeof(DT_X) == 4) ? (OFF_RAW1 + 12288u) : (OFF_HALF1 + 6144u);
                    copy_gm_to_ubuf(static_cast<__ubuf__ void *>(Ptr<uint8_t>(outDstOff)),
                                    static_cast<__gm__ void *>(outGmBase_ + ow0),
                                    0, 1, static_cast<uint16_t>(owBlks), 0, 0);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                pwIssued = true;
            }
        }
#elif SMALLM_PREWARM_MODE == 1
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
#endif

        InitPat3Masks(Ptr<uint32_t>(OFF_PAT0), Ptr<uint32_t>(OFF_PAT1), Ptr<uint32_t>(OFF_PAT2), PAT3_WORDS);
        InitLinearRampI32Raw(Ptr<int32_t>(OFF_IDXRAMP), 0, 1, TILE);
        InitI12_3Table();
        DecodeRaw3DToSoa(M_, 0u, soa0, soa1, soa2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

#if SMALLM_PREWARM_MODE != 5
        // OVERLAP X Tile-0 MTE2 load (into OFF_RAW0/OFF_HALF0) behind ComputeAxisBounds + FilterSpatialQueries + PrepBBox!
        uint32_t xLen0 = (N_ > TILE) ? TILE : N_;
        IssueLoad3DRaw(xGmBase_, 0u, xLen0, 0u);
#endif

        // Batched 3-axis VecMinMax (1 V_S + 1 S_V instead of 3!) + batched uniformity check!
        __ubuf__ float *tmpMin = Ptr<float>(OFF_CAND0);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        vector_dup(tmpMin, 0.0f, 6, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        VecMinMaxF32(tmpMin + 0u,   tmpMin + 64u,  soa0, M_);
        VecMinMaxF32(tmpMin + 128u, tmpMin + 192u, soa1, M_);
        VecMinMaxF32(tmpMin + 256u, tmpMin + 320u, soa2, M_);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        float mnA[3] = {tmpMin[0],   tmpMin[128], tmpMin[256]};
        float mxA[3] = {tmpMin[64],  tmpMin[192], tmpMin[320]};
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);

        float spA[3] = {mxA[0] - mnA[0], mxA[1] - mnA[1], mxA[2] - mnA[2]};
        float loA[3] = {0.0f, 0.0f, 0.0f}, hiA[3] = {0.0f, 0.0f, 0.0f};
        __ubuf__ float *soaPtrs[3] = {soa0, soa1, soa2};
        uint32_t gArr[3] = {lx, ly, lz};
        uint32_t gActArr[3] = {lx, ly, lzAct};
        uint32_t bArr[3] = {bx, by, bz};

        bool unifAll = (M_ >= 64u) && (spA[0] > 0.0f) && (spA[1] > 0.0f) && (spA[2] > 0.0f);
        if (__builtin_expect(unifAll, 1)) {
            uint8_t rep = static_cast<uint8_t>((M_ + 63u) >> 6);
            __ubuf__ uint8_t *mb = Ptr<uint8_t>(OFF_MASK);
            __ubuf__ uint32_t *scratch = Ptr<uint32_t>(OFF_CAND1);
            // Batch ALL 6 uniformity compares + 3 vand(mid=[0.25,0.75]) -> ONLY 3 get_rsvd_cnt() instead of 6!
            SetMaskNorm();
            set_vector_mask(-1, -1);
            for (uint32_t ax = 0u; ax < 3u; ++ax) {
                vcmpvs_ge(mb + (ax * 2u + 0u) * 256u, soaPtrs[ax], mnA[ax] + 0.25f * spA[ax], rep, 1, 1, 8, 8);
                vcmpvs_lt(mb + (ax * 2u + 1u) * 256u, soaPtrs[ax], mnA[ax] + 0.75f * spA[ax], rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, static_cast<uint32_t>(rep) * 4u);
            for (uint32_t ax = 0u; ax < 3u; ++ax) {
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mb + (ax * 2u + 0u) * 256u),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb + (ax * 2u + 0u) * 256u),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb + (ax * 2u + 1u) * 256u), 1, 1, 1, 1, 8, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            set_vector_mask(0, M_);
            for (uint32_t ax = 0u; ax < 3u; ++ax) {
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(scratch),
                          reinterpret_cast<__ubuf__ uint16_t *>(soaPtrs[ax]),
                          reinterpret_cast<__ubuf__ uint16_t *>(mb + (ax * 2u + 0u) * 256u), 1, 1, 0, 8, 8);
                uint32_t mid = static_cast<uint32_t>(get_rsvd_cnt());
                bool u = (mid * 10u >= M_ * 4u) && (mid * 10u <= M_ * 6u);
                if (u) {
                    loA[ax] = (bArr[ax] > 0u) ? (mnA[ax] + InteriorCompFrac3D(gArr[ax], bArr[ax]) * spA[ax]) : 0.0f;
                    hiA[ax] = (bArr[ax] + 1u < gActArr[ax]) ? (mnA[ax] + InteriorCompFrac3D(gArr[ax], bArr[ax] + 1u) * spA[ax]) : 0.0f;
                } else {
                    unifAll = false;
                    SetMaskNorm();
                    set_vector_mask(-1, -1);
                    ComputeAxisBoundsSkewed3D(soaPtrs[ax], M_, gArr[ax], bArr[ax], tmpMin, Ptr<int32_t>(OFF_IDXRAMP), false, loA[ax], hiA[ax], spA[ax]);
                    SetMaskCount();
                    set_vector_mask(0, M_);
                }
            }
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t ax = 0u; ax < 3u; ++ax) {
                ComputeAxisBoundsSkewed3D(soaPtrs[ax], M_, gArr[ax], bArr[ax], tmpMin, Ptr<int32_t>(OFF_IDXRAMP), false, loA[ax], hiA[ax], spA[ax]);
            }
        }
        isUnifCloud_ = unifAll;
        if (pwIssued) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            pwIssued = false;
        }
#if SMALLM_PREWARM_MODE == 5
        // Issue X Tile-0 AFTER cooperative X+Out prewarm completes, still overlapped behind FilterSpatialQueries + PrepBBox!
        uint32_t xLen0 = (N_ > TILE) ? TILE : N_;
        IssueLoad3DRaw(xGmBase_, 0u, xLen0, 0u);
#endif

        float xLo = loA[0], xHi = hiA[0], spX = spA[0];
        float yLo = loA[1], yHi = hiA[1], spY = spA[1];
        float zLo = loA[2], zHi = hiA[2], spZ = spA[2];

        if (spX <= 2.5f * r_ || spY <= 2.5f * r_ || spZ <= 2.5f * r_) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ProcessContiguousSmallM();
            return;
        }
        bool hasXLo = (bx > 0u), hasXHi = (bx + 1u < lx);
        bool hasYLo = (by > 0u), hasYHi = (by + 1u < ly);
        bool hasZLo = (bz > 0u), hasZHi = (bz + 1u < lzAct);
        if ((hasXLo && hasXHi && xLo >= xHi) ||
            (hasYLo && hasYHi && yLo >= yHi) ||
            (hasZLo && hasZHi && zLo >= zHi)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            return;
        }

        uint32_t rsvd = FilterSpatialQueries(soa0, soa1, soa2,
                                             hasXLo, hasXHi, xLo, xHi,
                                             hasYLo, hasYHi, yLo, yHi,
                                             hasZLo, hasZHi, zLo, zHi);
        if (rsvd == 0u) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            return;
        }

        if (rsvd <= Q_CAP) {
            __ubuf__ uint8_t *m0 = Ptr<uint8_t>(OFF_MASK);
            SetMaskCount();
            set_vector_mask(0, rsvd);
            vadds(Ptr<float>(OFF_MYY0), Ptr<float>(OFF_CAND0), 0.0f, 1, 1, 1, 8, 8);
            set_vector_mask(0, M_);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ptr<float>(OFF_MYY1)),
                      reinterpret_cast<__ubuf__ uint32_t *>(soa1),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ptr<float>(OFF_MYY2)),
                      reinterpret_cast<__ubuf__ uint32_t *>(soa2),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ptr<int32_t>(OFF_MYQ)),
                      reinterpret_cast<__ubuf__ uint32_t *>(Ptr<int32_t>(OFF_IDXRAMP)),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
            PrepBBoxSmallM(rsvd);
            SolveAndEmitSmallM(rsvd, false);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ProcessOverflowCellSmallM(hasXLo, hasXHi, xLo, xHi,
                                      hasYLo, hasYHi, yLo, yHi,
                                      hasZLo, hasZHi, zLo, zHi, rsvd);
        }
    }

private:
    template <typename T>
    __aicore__ inline __ubuf__ T *Ptr(uint32_t byteOff) {
        return reinterpret_cast<__ubuf__ T *>(poolBase_ + byteOff);
    }

    __aicore__ inline void InitI12_3Table() {
        __ubuf__ int16_t *offsets = Ptr<int16_t>(OFF_I12_3);
        __ubuf__ uint16_t *bits = reinterpret_cast<__ubuf__ uint16_t *>(offsets);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        vconv_s322s16(offsets, Ptr<int32_t>(OFF_IDXRAMP), TILE / 64u, 1, 1, 4, 8);
        PipeBarrier<PIPE_V>();
        constexpr uint32_t shiftBits = (sizeof(DT_X) == 4) ? 2u : 1u;
        constexpr uint32_t stepBytes = (sizeof(DT_X) == 4) ? (4u * TILE) : (2u * TILE);
        vshl(bits, bits, shiftBits, TILE / 128u, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        vadds(offsets + TILE, offsets, static_cast<int16_t>(stepBytes), TILE / 128u, 1, 1, 8, 8);
        vadds(offsets + 2u * TILE, offsets, static_cast<int16_t>(2u * stepBytes), TILE / 128u, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void IssueLoad3DRaw(__gm__ DT_X *basePtr, uint32_t offsetPts, uint32_t len, uint32_t ping) {
        uint32_t tot = len * 3u;
        __gm__ DT_X *gmPtr = basePtr + static_cast<uint64_t>(offsetPts) * 3u;
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        if constexpr (sizeof(DT_X) == 4) {
            uint32_t rawOff = (ping == 0u) ? OFF_RAW0 : OFF_RAW1;
            copy_gm_to_ubuf_align_b32(Ptr<int32_t>(rawOff), reinterpret_cast<__gm__ int32_t *>(gmPtr),
                                      0, 1, tot * 4u, 0, 0, 0, 0);
        } else {
            uint32_t halfOff = (ping == 0u) ? OFF_HALF0 : OFF_HALF1;
            copy_gm_to_ubuf_align_b16(Ptr<half>(halfOff), gmPtr,
                                      0, 1, tot * 2u, 0, 0, 0, 0);
        }
        SetFlag<HardEvent::MTE2_V>(ev);
    }

    __aicore__ inline uint32_t AcquireRawAddr(uint32_t ping) {
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(ev);
        if constexpr (sizeof(DT_X) == 4) {
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<float>((ping == 0u) ? OFF_RAW0 : OFF_RAW1)));
        } else {
            return static_cast<uint32_t>(reinterpret_cast<uint64_t>(Ptr<half>((ping == 0u) ? OFF_HALF0 : OFF_HALF1)));
        }
    }

    __aicore__ inline void DecodeRaw3DToSoa(uint32_t len, uint32_t ping,
                                            __ubuf__ float *dst0, __ubuf__ float *dst1, __ubuf__ float *dst2) {
        event_t ev = (ping == 0u) ? EVENT_ID0 : EVENT_ID1;
        const uint8_t repeats = static_cast<uint8_t>((len + 63u) >> 6);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        vector_dup(dst0, 0.0f, repeats, 1, 1, 8, 0);
        vector_dup(dst1, 0.0f, repeats, 1, 1, 8, 0);
        vector_dup(dst2, 0.0f, repeats, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(ev);
        uint32_t tot = len * 3u;
        __ubuf__ float *f32Src;
        if constexpr (sizeof(DT_X) == 4) {
            f32Src = Ptr<float>((ping == 0u) ? OFF_RAW0 : OFF_RAW1);
        } else {
            uint32_t halfOff = (ping == 0u) ? OFF_HALF0 : OFF_HALF1;
            f32Src = Ptr<float>(OFF_F32RAW);
            SetMaskCount();
            set_vector_mask(0, tot);
            vconv_f162f32(f32Src, Ptr<half>(halfOff), 1, 1, 1, 8, 4);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
        }
        SetMaskCount();
        set_vector_mask(0, tot);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst0), reinterpret_cast<__ubuf__ uint32_t *>(f32Src),
                  Ptr<uint32_t>(OFF_PAT0), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst1), reinterpret_cast<__ubuf__ uint32_t *>(f32Src),
                  Ptr<uint32_t>(OFF_PAT1), 1, 1, 0, 8, 8);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(dst2), reinterpret_cast<__ubuf__ uint32_t *>(f32Src),
                  Ptr<uint32_t>(OFF_PAT2), 1, 1, 0, 8, 8);
        if constexpr (sizeof(DT_X) == 4) {
            SetFlag<HardEvent::V_MTE2>(ev);
        }
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BuildInterleavedBoundsSmallM(
        float lo0, float hi0, float lo1, float hi1, float lo2, float hi2) {
        __ubuf__ float *loVec     = Ptr<float>(OFF_LOVEC);
        __ubuf__ float *hiVec     = Ptr<float>(OFF_HIVEC);
        __ubuf__ uint32_t *mSkip1 = Ptr<uint32_t>(OFF_MSKIP1);
        constexpr uint64_t M0 = 0x9249249249249249ULL;
        constexpr uint64_t M1 = 0x2492492492492492ULL;
        constexpr uint64_t M2 = 0x4924924924924924ULL;
        if constexpr (sizeof(DT_X) == 2) {
            float a = (lo0 < 0.0f ? -lo0 : lo0) + (hi0 < 0.0f ? -hi0 : hi0) +
                      (lo1 < 0.0f ? -lo1 : lo1) + (hi1 < 0.0f ? -hi1 : hi1) +
                      (lo2 < 0.0f ? -lo2 : lo2) + (hi2 < 0.0f ? -hi2 : hi2);
            float pad = 1.1e-3f * a + 1.0e-3f;
            half l0 = static_cast<half>(lo0 - pad), l1 = static_cast<half>(lo1 - pad), l2 = static_cast<half>(lo2 - pad);
            half h0 = static_cast<half>(hi0 + pad), h1 = static_cast<half>(hi1 + pad), h2 = static_cast<half>(hi2 + pad);
            __ubuf__ half *loH = Ptr<half>(OFF_LOVEC);
            __ubuf__ half *hiH = Ptr<half>(OFF_HIVEC);
            constexpr uint64_t H0_LO = 0x9249249249249249ULL;
            constexpr uint64_t H0_HI = 0x4924924924924924ULL;
            constexpr uint64_t H1_LO = 0x2492492492492492ULL;
            constexpr uint64_t H1_HI = 0x9249249249249249ULL;
            constexpr uint64_t H2_LO = 0x4924924924924924ULL;
            constexpr uint64_t H2_HI = 0x2492492492492492ULL;
            SetMaskNorm();
            set_vector_mask(H0_HI, H0_LO);
            vector_dup(loH +   0u, l0, 1, 1, 1, 8, 0);
            vector_dup(loH + 128u, l2, 1, 1, 1, 8, 0);
            vector_dup(loH + 256u, l1, 1, 1, 1, 8, 0);
            vector_dup(hiH +   0u, h0, 1, 1, 1, 8, 0);
            vector_dup(hiH + 128u, h2, 1, 1, 1, 8, 0);
            vector_dup(hiH + 256u, h1, 1, 1, 1, 8, 0);
            set_vector_mask(H1_HI, H1_LO);
            vector_dup(loH +   0u, l1, 1, 1, 1, 8, 0);
            vector_dup(loH + 128u, l0, 1, 1, 1, 8, 0);
            vector_dup(loH + 256u, l2, 1, 1, 1, 8, 0);
            vector_dup(hiH +   0u, h1, 1, 1, 1, 8, 0);
            vector_dup(hiH + 128u, h0, 1, 1, 1, 8, 0);
            vector_dup(hiH + 256u, h2, 1, 1, 1, 8, 0);
            set_vector_mask(H2_HI, H2_LO);
            vector_dup(loH +   0u, l2, 1, 1, 1, 8, 0);
            vector_dup(loH + 128u, l1, 1, 1, 1, 8, 0);
            vector_dup(loH + 256u, l0, 1, 1, 1, 8, 0);
            vector_dup(hiH +   0u, h2, 1, 1, 1, 8, 0);
            vector_dup(hiH + 128u, h1, 1, 1, 1, 8, 0);
            vector_dup(hiH + 256u, h0, 1, 1, 1, 8, 0);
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
            return;
        }
        SetMaskNorm();
        set_vector_mask(0ULL, M0);
        vector_dup(loVec +   0u, lo0, 1, 1, 1, 8, 0);
        vector_dup(loVec +  64u, lo1, 1, 1, 1, 8, 0);
        vector_dup(loVec + 128u, lo2, 1, 1, 1, 8, 0);
        vector_dup(hiVec +   0u, hi0, 1, 1, 1, 8, 0);
        vector_dup(hiVec +  64u, hi1, 1, 1, 1, 8, 0);
        vector_dup(hiVec + 128u, hi2, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, M1);
        vector_dup(loVec +   0u, lo1, 1, 1, 1, 8, 0);
        vector_dup(loVec +  64u, lo2, 1, 1, 1, 8, 0);
        vector_dup(loVec + 128u, lo0, 1, 1, 1, 8, 0);
        vector_dup(hiVec +   0u, hi1, 1, 1, 1, 8, 0);
        vector_dup(hiVec +  64u, hi2, 1, 1, 1, 8, 0);
        vector_dup(hiVec + 128u, hi0, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, M2);
        vector_dup(loVec +   0u, lo2, 1, 1, 1, 8, 0);
        vector_dup(loVec +  64u, lo0, 1, 1, 1, 8, 0);
        vector_dup(loVec + 128u, lo1, 1, 1, 1, 8, 0);
        vector_dup(hiVec +   0u, hi2, 1, 1, 1, 8, 0);
        vector_dup(hiVec +  64u, hi0, 1, 1, 1, 8, 0);
        vector_dup(hiVec + 128u, hi1, 1, 1, 1, 8, 0);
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

    __aicore__ inline uint32_t FilterXTileInterleavedSmallM(
        uint32_t rawAddr, uint32_t len, uint32_t baseIdx,
        __ubuf__ float *out0, __ubuf__ float *out1, __ubuf__ float *out2, __ubuf__ int32_t *outJ) {
        __ubuf__ float *rawF       = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(rawAddr));
        __ubuf__ float *loVec      = Ptr<float>(OFF_LOVEC);
        __ubuf__ float *hiVec      = Ptr<float>(OFF_HIVEC);
        __ubuf__ int16_t *outI12_16= Ptr<int16_t>(OFF_OUTI12);
        __ubuf__ float *tmpF       = Ptr<float>(OFF_FTMP);
        __ubuf__ uint8_t *mLo      = Ptr<uint8_t>(OFF_FTMP + 0u);
        __ubuf__ uint8_t *mHi      = Ptr<uint8_t>(OFF_FTMP + 1024u);
        __ubuf__ uint32_t *mS1     = Ptr<uint32_t>(OFF_FTMP + 2048u);
        __ubuf__ uint32_t *mS2     = Ptr<uint32_t>(OFF_FTMP + 3072u);
        __ubuf__ uint32_t *mC1     = Ptr<uint32_t>(OFF_FTMP + 4096u);
        __ubuf__ uint32_t *mC2     = Ptr<uint32_t>(OFF_FTMP + 5120u);
        __ubuf__ uint32_t *mShW    = Ptr<uint32_t>(OFF_FTMP + 6144u);
        __ubuf__ uint32_t *mSkip1  = Ptr<uint32_t>(OFF_MSKIP1);
        __ubuf__ uint32_t *pat0    = Ptr<uint32_t>(OFF_PAT0);
        __ubuf__ int16_t *i12_3    = Ptr<int16_t>(OFF_I12_3);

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
            vcmpv_le(mHi, rawF, hiVec, rep0, 1, 1, 1, 8, 8, 8);
            if (totalF > 3072u) {
                const uint8_t rep1 = static_cast<uint8_t>((totalF - 3072u + 63u) >> 6);
                vcmpv_ge(mLo + 384u, rawF + 3072u, loVec, rep1, 1, 1, 1, 8, 8, 8);
                vcmpv_le(mHi + 384u, rawF + 3072u, hiVec, rep1, 1, 1, 1, 8, 8, 8);
            }
        } else {
            // Direct FP16 interleaved compare: ONLY 48 repeats for ALL 6,144 halfs (2x faster + ZERO full-tile f16->f32!)
            __ubuf__ half *rawH = reinterpret_cast<__ubuf__ half *>(static_cast<uint64_t>(rawAddr));
            __ubuf__ half *loH  = Ptr<half>(OFF_LOVEC);
            __ubuf__ half *hiH  = Ptr<half>(OFF_HIVEC);
            const uint8_t repH = static_cast<uint8_t>((totalF + 127u) >> 7);
            vcmpv_ge(mLo, rawH, loH, repH, 1, 1, 1, 8, 8, 8);
            vcmpv_le(mHi, rawH, hiH, repH, 1, 1, 1, 8, 8, 8);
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
        PipeBarrier<PIPE_V>();
        const uint32_t cntA64 = (cnt + 63u) & ~63u;
        if ((cnt & 63u) != 0u) {
            set_vector_mask(0ULL, ~((1ULL << (cnt & 63u)) - 1ULL));
            vector_dup(outI12_16 + (cnt & ~63u), static_cast<int16_t>(0), 1, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
        }
        set_vector_mask(-1, -1);

        const uint8_t repC = static_cast<uint8_t>(cntA64 >> 6);
        if constexpr (sizeof(DT_X) == 4) {
            float inv12 = 1.0f / 12.0f;
            float halfF = 0.5f;
            vconv_s162f32(tmpF, outI12_16, repC, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(outJ, tmpF, repC, 1, 1, 8, 8);
            vmuls(tmpF, tmpF, inv12, repC, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(out0),
                    reinterpret_cast<__ubuf__ uint32_t *>(outJ), rawAddr, 8u, repC);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(out1),
                    reinterpret_cast<__ubuf__ uint32_t *>(outJ), rawAddr + 4u, 8u, repC);
            vgather(reinterpret_cast<__ubuf__ uint32_t *>(out2),
                    reinterpret_cast<__ubuf__ uint32_t *>(outJ), rawAddr + 8u, 8u, repC);
            vadds(tmpF, tmpF, halfF, repC, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(outJ, tmpF, repC, 1, 1, 8, 8);
        } else {
            // Direct-FP16 sparse gather (ONLY cnt surviving candidates -> ~3 reps instead of 96!)
            // Uses OFF_F32RAW (24 KB free in FP16!) so handles up to cnt = 2048 safely!
            float inv6 = 1.0f / 6.0f;
            float halfF = 0.5f;
            const uint32_t cntA128 = (cnt + 127u) & ~127u;
            const uint8_t repH16 = static_cast<uint8_t>(cntA128 >> 7);
            const uint8_t repF128 = static_cast<uint8_t>(cntA128 >> 6);
            if (cntA128 > cntA64) {
                set_vector_mask(0ULL, ~0ULL);
                vector_dup(outI12_16 + cntA64, static_cast<int16_t>(0), 1, 1, 1, 8, 0);
                set_vector_mask(-1, -1);
                PipeBarrier<PIPE_V>();
            }
            __ubuf__ uint16_t *hTmp0 = Ptr<uint16_t>(OFF_F32RAW + 0u);
            __ubuf__ uint16_t *hTmp1 = Ptr<uint16_t>(OFF_F32RAW + 4096u);
            __ubuf__ uint16_t *hTmp2 = Ptr<uint16_t>(OFF_F32RAW + 8192u);
            __ubuf__ float *jTmpF    = Ptr<float>(OFF_F32RAW + 12288u);
            __ubuf__ int32_t *gOff   = Ptr<int32_t>(OFF_FTMP); // 8,192 B (dead after vreducev2) -> NEVER overruns outJ!
            vconv_s162f32(jTmpF, outI12_16, repF128, 1, 1, 8, 4);
            PipeBarrier<PIPE_V>();
            vconv_f322s32z(gOff, jTmpF, repF128, 1, 1, 8, 8);
            vmuls(jTmpF, jTmpF, inv6, repC, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vgather(hTmp0, reinterpret_cast<__ubuf__ uint32_t *>(gOff), rawAddr, 8u, repH16);
            vgather(hTmp1, reinterpret_cast<__ubuf__ uint32_t *>(gOff), rawAddr + 2u, 8u, repH16);
            vgather(hTmp2, reinterpret_cast<__ubuf__ uint32_t *>(gOff), rawAddr + 4u, 8u, repH16);
            vadds(jTmpF, jTmpF, halfF, repC, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vconv_f162f32(out0, reinterpret_cast<__ubuf__ half *>(hTmp0), repC, 1, 1, 8, 4);
            vconv_f162f32(out1, reinterpret_cast<__ubuf__ half *>(hTmp1), repC, 1, 1, 8, 4);
            vconv_f162f32(out2, reinterpret_cast<__ubuf__ half *>(hTmp2), repC, 1, 1, 8, 4);
            vconv_f322s32z(outJ, jTmpF, repC, 1, 1, 8, 8);
        }
        PipeBarrier<PIPE_V>();
        if (baseIdx > 0u) {
            vadds(outJ, outJ, static_cast<int32_t>(baseIdx), repC, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
        }
        return cnt;
    }

    __aicore__ inline void DrainPrefetch(bool &pfValid, uint32_t pfPing, bool needWaitVMte2[2]) {
        if (pfValid) {
            event_t ev = (pfPing == 0u) ? EVENT_ID0 : EVENT_ID1;
            WaitFlag<HardEvent::MTE2_V>(ev);
            pfValid = false;
        }
        if (needWaitVMte2[0]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); needWaitVMte2[0] = false; }
        if (needWaitVMte2[1]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); needWaitVMte2[1] = false; }
    }

    __aicore__ inline uint32_t FilterSpatialQueries(
        __ubuf__ float *soa0, __ubuf__ float *soa1, __ubuf__ float *soa2,
        bool hasXLo, bool hasXHi, float xLo, float xHi,
        bool hasYLo, bool hasYHi, float yLo, float yHi,
        bool hasZLo, bool hasZHi, float zLo, float zHi) {
        __ubuf__ uint8_t *mb[6] = {
            Ptr<uint8_t>(OFF_MASK + 0u),    Ptr<uint8_t>(OFF_MASK + 256u),
            Ptr<uint8_t>(OFF_MASK + 512u),  Ptr<uint8_t>(OFF_MASK + 768u),
            Ptr<uint8_t>(OFF_MASK + 1024u), Ptr<uint8_t>(OFF_MASK + 1280u)
        };
        uint8_t rep = static_cast<uint8_t>(((M_ + 63u) & ~63u) >> 6);
        uint32_t maskU16 = static_cast<uint32_t>(rep) * 4u;

        SetMaskNorm();
        set_vector_mask(-1, -1);
        uint32_t nM = 0u;
        if (hasXLo) vcmpvs_ge(mb[nM++], soa0, xLo, rep, 1, 1, 8, 8);
        if (hasXHi) vcmpvs_lt(mb[nM++], soa0, xHi, rep, 1, 1, 8, 8);
        if (hasYLo) vcmpvs_ge(mb[nM++], soa1, yLo, rep, 1, 1, 8, 8);
        if (hasYHi) vcmpvs_lt(mb[nM++], soa1, yHi, rep, 1, 1, 8, 8);
        if (hasZLo) vcmpvs_ge(mb[nM++], soa2, zLo, rep, 1, 1, 8, 8);
        if (hasZHi) vcmpvs_lt(mb[nM++], soa2, zHi, rep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();

        SetMaskCount();
        set_vector_mask(0, maskU16);
        if (nM == 0u) {
            vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(mb[0]), static_cast<uint16_t>(0xFFFFu), 1, 1, 1, 8, 0);
            PipeBarrier<PIPE_V>();
        } else {
            if (nM >= 2u) {
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mb[0]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[0]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[1]), 1, 1, 1, 1, 8, 8, 8);
            }
            if (nM >= 4u) {
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mb[2]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[2]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[3]), 1, 1, 1, 1, 8, 8, 8);
            }
            if (nM >= 6u) {
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mb[4]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[4]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[5]), 1, 1, 1, 1, 8, 8, 8);
            }
            if (nM >= 2u) PipeBarrier<PIPE_V>();
            if (nM >= 3u) {
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mb[0]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[0]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[2]), 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            }
            if (nM >= 5u) {
                vand(reinterpret_cast<__ubuf__ uint16_t *>(mb[0]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[0]),
                     reinterpret_cast<__ubuf__ uint16_t *>(mb[4]), 1, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            }
        }

        set_vector_mask(0, (M_ + 63u) & ~63u);
        vector_dup(Ptr<float>(OFF_CAND0), 0.0f, 1, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0, M_);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(Ptr<float>(OFF_CAND0)),
                  reinterpret_cast<__ubuf__ uint32_t *>(soa0),
                  reinterpret_cast<__ubuf__ uint32_t *>(mb[0]), 1, 1, 0, 8, 8);
        uint32_t rsvd = static_cast<uint32_t>(get_rsvd_cnt());
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();
        return rsvd;
    }

    __aicore__ inline void PrepBBoxSmallM(uint32_t totalQ) {
        __ubuf__ float *cand0 = Ptr<float>(OFF_CAND0);
        VecMinMaxF32(cand0 + 0u,   cand0 + 64u,  Ptr<float>(OFF_MYY0), totalQ);
        VecMinMaxF32(cand0 + 128u, cand0 + 192u, Ptr<float>(OFF_MYY1), totalQ);
        VecMinMaxF32(cand0 + 256u, cand0 + 320u, Ptr<float>(OFF_MYY2), totalQ);
    }

    // Entire hot solve + continue + fast emit packed strictly < 8 KB aligned(8192) -> 0.00% ICM on BOTH FP32 & FP16!
    // Caller MUST have issued IssueLoad3DRaw(xGmBase_, 0u, min(N_, TILE), 0u) on EVENT_ID0!
    __attribute__((noinline, hot, aligned(8192), section(".text.hot.sm3d"))) __aicore__ void SolveAndEmitSmallM(
        uint32_t totalQ, bool contiguousEmit) {
        __ubuf__ int32_t *hitJBase = Ptr<int32_t>(OFF_HITJ);
        __ubuf__ float *myY0       = Ptr<float>(OFF_MYY0);
        __ubuf__ float *myY1       = Ptr<float>(OFF_MYY1);
        __ubuf__ float *myY2       = Ptr<float>(OFF_MYY2);
        __ubuf__ uint16_t *idBuf   = Ptr<uint16_t>(OFF_IDBUF);
        __ubuf__ uint16_t *hitCnt  = Ptr<uint16_t>(OFF_HITCNT);

        __ubuf__ float *cand0      = Ptr<float>(OFF_CAND0);
        __ubuf__ float *cand1      = Ptr<float>(OFF_CAND1);
        __ubuf__ float *cand2      = Ptr<float>(OFF_CAND2);
        __ubuf__ int32_t *candJ    = Ptr<int32_t>(OFF_CANDJ);

        SetMaskCount();
        set_vector_mask(0, totalQ * kStride_);
        vector_dup(hitJBase, static_cast<int32_t>(-1), 1, 1, 1, 8, 0);
        set_vector_mask(0, totalQ);
        vector_dup(hitCnt, static_cast<uint16_t>(0), 1, 1, 1, 8, 0);
        vmuls(myY0, myY0, -1.0f, 1, 1, 1, 8, 8);
        vmuls(myY1, myY1, -1.0f, 1, 1, 1, 8, 8);
        vmuls(myY2, myY2, -1.0f, 1, 1, 1, 8, 8);
        SetMaskNorm();
        set_vector_mask(-1, -1);

        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        float bxLo, bxHi, byLo, byHi, bzLo, bzHi;
        ComputePaddedBox3D(r_, cand0[0], cand0[64], cand0[128], cand0[192], cand0[256], cand0[320],
                           bxLo, bxHi, byLo, byHi, bzLo, bzHi);
        const bool canSentinel = (!ignoreSame_ || N_ <= 16777216u);
        if (!canSentinel) {
            for (uint32_t i = 0u; i < totalQ; ++i) idBuf[i] = static_cast<uint16_t>(i);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);

        const uint32_t flushThresh = isUnifCloud_ ? SMALLM_UNIF_FLUSH : 1280u;

        uint32_t accPos = 0u, accCnt = 0u, lastRsvd = 0u;
        uint32_t activeCnt = totalQ;
        bool fresh = canSentinel;
        bool scalarTouchedHitJ = false;

        bool pfValid = true;
        uint32_t pfPing = 0u, pfBase = 0u, pfLen = (N_ > TILE) ? TILE : N_;
        bool needWaitVMte2[2] = {false, false};
        bool boundsDirty = true;

        for (uint32_t xBase = 0u; xBase < N_ && activeCnt > 0u; ) {
            uint32_t xLen = (N_ - xBase > TILE) ? TILE : (N_ - xBase);
            uint32_t xLenAlign = AlignUp32U(xLen, 8u);
            uint32_t curFlush = fresh ? flushThresh : ((activeCnt <= 4u) ? SMALLM_CONT_FLUSH : 128u);
            bool earlyFlush = (accCnt > 0u) && (accPos + xLenAlign + 64u > CAND_STRIDE);
            bool moreX = true;

            if (!earlyFlush) {
                uint32_t curPing = 0u;
                if (pfValid && pfBase == xBase && pfLen == xLen) {
                    curPing = pfPing;
                    pfValid = false;
                } else {
                    DrainPrefetch(pfValid, pfPing, needWaitVMte2);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    curPing = 0u;
                    IssueLoad3DRaw(xGmBase_, xBase, xLen, curPing);
                }

                if (boundsDirty) {
                    BuildInterleavedBoundsSmallM(bxLo, bxHi, byLo, byHi, bzLo, bzHi);
                    boundsDirty = false;
                }

                uint32_t rawAddr = AcquireRawAddr(curPing);

                uint32_t nextXBase = xBase + TILE;
                if (nextXBase < N_) {
                    uint32_t nextXLen = (N_ - nextXBase > TILE) ? TILE : (N_ - nextXBase);
                    uint32_t nextXLenAlign = AlignUp32U(nextXLen, 8u);
                    // Skip speculative prefetch ONLY on fresh Flush #1 (where DrainPrefetch would discard it!)
                    bool certainFlush = (accPos + nextXLenAlign + 64u > CAND_STRIDE)
                                     || (fresh && (accCnt + lastRsvd >= curFlush));
                    if (!certainFlush) {
                        uint32_t nextPing = curPing ^ 1u;
                        if (needWaitVMte2[nextPing]) {
                            WaitFlag<HardEvent::V_MTE2>(nextPing == 0u ? EVENT_ID0 : EVENT_ID1);
                            needWaitVMte2[nextPing] = false;
                        }
                        IssueLoad3DRaw(xGmBase_, nextXBase, nextXLen, nextPing);
                        pfValid = true;
                        pfPing = nextPing;
                        pfBase = nextXBase;
                        pfLen = nextXLen;
                    }
                }

                uint32_t rsvd = FilterXTileInterleavedSmallM(rawAddr, xLen, xBase,
                                                             cand0 + accPos, cand1 + accPos,
                                                             cand2 + accPos, candJ + accPos);
                SetFlag<HardEvent::V_MTE2>(curPing == 0u ? EVENT_ID0 : EVENT_ID1);
                needWaitVMte2[curPing] = true;
                lastRsvd = rsvd;
                if (rsvd > 0u) {
                    uint32_t rsvdAligned = AlignUp32U(rsvd, 8u);
                    if (rsvdAligned != rsvd) {
                        const uint32_t tail = rsvd & 7u;
                        set_vector_mask(0ULL, (0xffULL << tail) & 0xffULL);
                        vector_dup(cand0 + accPos + (rsvd & ~7u), NanFloat(), 1, 1, 1, 8, 0);
                        set_vector_mask(-1, -1);
                        PipeBarrier<PIPE_V>();
                    }
                    accPos += rsvdAligned;
                    accCnt += rsvd;
                }

                xBase = nextXBase;
                moreX = (xBase < N_);
            }

            if (earlyFlush || accCnt >= curFlush || (!moreX && accCnt > 0u)) {
                bool wasFresh = fresh;
                uint32_t prevAct = activeCnt;
                uint32_t contOff = (sizeof(DT_X) == 4)
                                       ? ((pfValid && pfPing == 0u) ? OFF_RAW1 : OFF_RAW0)
                                       : OFF_F32RAW;
                if (wasFresh) {
                    DrainPrefetch(pfValid, pfPing, needWaitVMte2);
                } else if constexpr (sizeof(DT_X) == 4) {
                    uint32_t cPing = (contOff == OFF_RAW0) ? 0u : 1u;
                    if (needWaitVMte2[cPing]) {
                        WaitFlag<HardEvent::V_MTE2>(cPing == 0u ? EVENT_ID0 : EVENT_ID1);
                        needWaitVMte2[cPing] = false;
                    }
                }
                EvalFlushSmallM(accPos, totalQ, activeCnt, fresh, moreX, scalarTouchedHitJ, contOff);
                if (!wasFresh) {
                    if constexpr (sizeof(DT_X) == 4) {
                        uint32_t cPing = (contOff == OFF_RAW0) ? 0u : 1u;
                        SetFlag<HardEvent::V_MTE2>(cPing == 0u ? EVENT_ID0 : EVENT_ID1);
                        needWaitVMte2[cPing] = true;
                    }
                }
                accPos = 0u; accCnt = 0u; lastRsvd = 0u;
                if (activeCnt == 0u) break;
                if (wasFresh) boundsDirty = true;
                if (moreX && activeCnt < prevAct) {
                    RecomputeActiveBBoxCold(activeCnt, bxLo, bxHi, byLo, byHi, bzLo, bzHi);
                    boundsDirty = true;
                }
            }
        }

        DrainPrefetch(pfValid, pfPing, needWaitVMte2);
        EmitBatchSmallM(totalQ, contiguousEmit, scalarTouchedHitJ);
    }

    __aicore__ inline void EvalFlushSmallM(
        uint32_t cCnt, uint32_t totalQ, uint32_t &activeCnt, bool &fresh,
        bool moreOuter, bool &scalarTouchedHitJ, uint32_t contOff) {
        __ubuf__ float *cand0 = Ptr<float>(OFF_CAND0);
        __ubuf__ float *cand1 = Ptr<float>(OFF_CAND1);
        __ubuf__ float *cand2 = Ptr<float>(OFF_CAND2);
        __ubuf__ int32_t *candJ = Ptr<int32_t>(OFF_CANDJ);

        for (uint32_t off = 0u; off < cCnt && activeCnt > 0u; off += EVAL_TILE) {
            uint32_t sliceLen = (cCnt - off > EVAL_TILE) ? EVAL_TILE : (cCnt - off);
            bool moreSlice = moreOuter || (off + EVAL_TILE < cCnt);
            if (fresh) {
                if (__builtin_expect(!ignoreSame_ && N_ <= 65535u && (K_ == 8u || K_ == 16u || K_ == 32u), 1)) {
                    EvalOctetSentinel16SmallM(cand0 + off, cand1 + off, cand2 + off, candJ + off,
                                              sliceLen, totalQ, activeCnt, moreSlice);
                } else {
                    EvalOctetSentinel32ColdSmallM(cand0 + off, cand1 + off, cand2 + off, candJ + off,
                                                  sliceLen, totalQ, activeCnt, moreSlice);
                }
                fresh = false;
            } else {
                EvalContinueCtzSmallM(cand0 + off, cand1 + off, cand2 + off, candJ + off,
                                      sliceLen, activeCnt, contOff);
                scalarTouchedHitJ = true;
            }
        }
    }

    __aicore__ inline void EvalOctetSentinel16SmallM(
        __ubuf__ float *cx0, __ubuf__ float *cx1, __ubuf__ float *cx2, __ubuf__ int32_t *cj,
        uint32_t cLen, uint32_t totalQ, uint32_t &activeCnt, bool moreCand) {
        __ubuf__ int32_t *hitJBase = Ptr<int32_t>(OFF_HITJ);
        __ubuf__ float *myY0       = Ptr<float>(OFF_MYY0);
        __ubuf__ float *myY1       = Ptr<float>(OFF_MYY1);
        __ubuf__ float *myY2       = Ptr<float>(OFF_MYY2);
        __ubuf__ uint16_t *idBuf   = Ptr<uint16_t>(OFF_IDBUF);
        __ubuf__ uint16_t *hitCnt  = Ptr<uint16_t>(OFF_HITCNT);

        __ubuf__ int16_t *sjWork16 = Ptr<int16_t>(OFF_SJWORK);
        __ubuf__ int16_t *hitJ16   = Ptr<int16_t>(OFF_HITJ16);
        __ubuf__ uint8_t *qMask    = Ptr<uint8_t>(OFF_QMASK);
        __ubuf__ uint8_t *sentMask = Ptr<uint8_t>(OFF_SENTMASK);

        const uint32_t aligned = (cLen + 63u) & ~63u;
        const uint32_t hStride = aligned + 64u;
        const uint8_t rep = static_cast<uint8_t>(aligned >> 6);
        const uint32_t sentEnd = aligned + K_;
        const uint32_t sentBits32 = (K_ == 32u) ? 0xFFFFFFFFu : ((1u << K_) - 1u);
        const uint64_t kBitMask = static_cast<uint64_t>(sentBits32);
        const uint32_t kStride16 = (kStride_ < 16u) ? 16u : kStride_;

        const bool useB8 = (aligned <= 896u);
        if (__builtin_expect(!useB8, 0)) {
            EvalOctetSentinel32ColdSmallM(cx0, cx1, cx2, cj, cLen, totalQ, activeCnt, moreCand);
            return;
        }
        constexpr uint32_t maxBurst = 8u;
        constexpr uint32_t mStride  = 128u;
        __ubuf__ float *dBase      = Ptr<float>(OFF_DBASE8);
        __ubuf__ float *tmpBase    = Ptr<float>(OFF_TMPBASE8);
        __ubuf__ int16_t *hitTmp16 = Ptr<int16_t>(OFF_HITTMP8);

        SetMaskNorm();
        set_vector_mask(-1, -1);
        vadds(reinterpret_cast<__ubuf__ int32_t *>(dBase), cj, static_cast<int32_t>(-32767), rep, 1, 1, 8, 8);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(qMask), 0u, 8, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();
        vconv_s322s16(sjWork16, reinterpret_cast<__ubuf__ int32_t *>(dBase), rep, 1, 1, 4, 8);
        set_vector_mask(0ULL, kBitMask);
        vector_dup(sjWork16 + aligned, static_cast<int16_t>(-32768), 1, 1, 1, 8, 0);
        if (aligned > cLen) {
            uint32_t padStart = cLen & ~63u;
            uint64_t padMask = ~((1ULL << (cLen & 63u)) - 1ULL);
            set_vector_mask(0ULL, padMask);
            vector_dup(cx0 + padStart, NanFloat(), 1, 1, 1, 8, 0);
        }
        set_vector_mask(0ULL, 1ULL << (static_cast<uint32_t>(rep) * 2u));
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(sentMask), sentBits32,
                   static_cast<uint8_t>(maxBurst), 1, 1, static_cast<uint8_t>(mStride >> 5), 0);
        const uint8_t decRep = static_cast<uint8_t>((totalQ * kStride16 + 63u) >> 6);
        SetMaskCount();
        set_vector_mask(0, static_cast<uint32_t>(decRep) * 64u);
        vector_dup(hitJ16, static_cast<int16_t>(-32768), 1, 1, 1, 8, 0);
        SetMaskNorm();
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();

        const uint8_t dstBlk16 = static_cast<uint8_t>(kStride16 >> 4);
        const uint8_t srcBlk16 = static_cast<uint8_t>(hStride >> 4);

        #pragma nounroll
        for (uint32_t p = 0u; p < totalQ; p += maxBurst) {
            uint32_t burst = (totalQ - p > maxBurst) ? maxBurst : (totalQ - p);
            uint32_t totalRep = burst * static_cast<uint32_t>(rep);

            #pragma nounroll
            for (uint32_t b = 0u; b < burst; ++b) {
                float vx = myY0[p + b], vy = myY1[p + b];
                vadds(dBase   + b * aligned, cx0, vx, rep, 1, 1, 8, 8);
                vadds(tmpBase + b * aligned, cx1, vy, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vmul(dBase, dBase, dBase, static_cast<uint8_t>(totalRep), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(dBase, tmpBase, tmpBase, static_cast<uint8_t>(totalRep), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t b = 0u; b < burst; ++b) {
                float vz = myY2[p + b];
                vadds(tmpBase + b * aligned, cx2, vz, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vmla(dBase, tmpBase, tmpBase, static_cast<uint8_t>(totalRep), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            #pragma nounroll
            for (uint32_t b = 0u; b < burst; ++b) {
                vcmpvs_le(qMask + b * mStride, dBase + b * aligned, r2_, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vor(reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                reinterpret_cast<__ubuf__ uint16_t *>(sentMask), 4, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            SetMaskCount();
            set_vector_mask(0, sentEnd);
            #pragma nounroll
            for (uint32_t b = 0u; b < burst; ++b) {
                vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(hitTmp16 + b * hStride),
                          reinterpret_cast<__ubuf__ uint16_t *>(sjWork16),
                          reinterpret_cast<__ubuf__ uint16_t *>(qMask + b * mStride), 1, 1, 0, 8, 8);
            }
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            set_vector_mask(0ULL, kBitMask);
            vadds(hitJ16 + p * kStride16, hitTmp16, static_cast<int16_t>(0),
                  static_cast<uint8_t>(burst), 1, 1, dstBlk16, srcBlk16);
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }

        vconv_s162f32(dBase, hitJ16, decRep, 1, 1, 8, 4);
        PipeBarrier<PIPE_V>();
        vadds(dBase, dBase, 32767.0f, decRep, 1, 1, 8, 8);
        PipeBarrier<PIPE_V>();
        if (kStride_ == kStride16) {
            vconv_f322s32z(hitJBase, dBase, decRep, 1, 1, 8, 8);
        } else {
            vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t *>(tmpBase), dBase, decRep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, 0xFFULL);
            vadds(hitJBase, reinterpret_cast<__ubuf__ int32_t *>(tmpBase), static_cast<int32_t>(0),
                  static_cast<uint8_t>(totalQ), 1, 1, 1, 2);
            set_vector_mask(-1, -1);
        }
        PipeBarrier<PIPE_V>();

        if (!moreCand) {
            activeCnt = 0u;
            return;
        }

        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        uint32_t newAct = 0u;
        for (uint32_t i = 0u; i < totalQ; ++i) {
            __ubuf__ int32_t *row = hitJBase + i * kStride_;
            if (row[K_ - 1u] < 0) {
                uint32_t cnt = 0u;
                while (cnt < K_ && row[cnt] >= 0) ++cnt;
                hitCnt[i] = static_cast<uint16_t>(cnt);
                idBuf[newAct++] = static_cast<uint16_t>(i);
            }
        }
        activeCnt = newAct;
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
    }

    // Inlined inside SolveAndEmitSmallM -> eliminates the 3.5 us L1I miss on TC9!
    __aicore__ inline void EvalContinueCtzSmallM(
        __ubuf__ float *cx0, __ubuf__ float *cx1, __ubuf__ float *cx2, __ubuf__ int32_t *cj,
        uint32_t cLen, uint32_t &activeCnt, uint32_t contBase) {
        __ubuf__ int32_t *hitJBase = Ptr<int32_t>(OFF_HITJ);
        __ubuf__ float *myY0       = Ptr<float>(OFF_MYY0);
        __ubuf__ float *myY1       = Ptr<float>(OFF_MYY1);
        __ubuf__ float *myY2       = Ptr<float>(OFF_MYY2);
        __ubuf__ int32_t *myQ      = Ptr<int32_t>(OFF_MYQ);
        __ubuf__ uint16_t *idBuf   = Ptr<uint16_t>(OFF_IDBUF);
        __ubuf__ uint16_t *hitCnt  = Ptr<uint16_t>(OFF_HITCNT);
        __ubuf__ float *dBase      = Ptr<float>(contBase + 0u);
        __ubuf__ float *tmpBase    = Ptr<float>(contBase + 8192u);
        __ubuf__ uint8_t *qMask    = Ptr<uint8_t>(OFF_QMASK);

        uint32_t aligned = (cLen + 63u) & ~63u;
        uint8_t rep = static_cast<uint8_t>(aligned >> 6);
        uint32_t wLim = rep;
        uint64_t lastWordMask = ((cLen & 63u) == 0u) ? ~0ULL : ((1ULL << (cLen & 63u)) - 1ULL);

        SetFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);
        SetMaskNorm();
        set_vector_mask(-1, -1);

        uint32_t newAct = 0u;
        #pragma nounroll
        for (uint32_t p = 0u; p < activeCnt; ++p) {
            uint16_t id = idBuf[p];
            float vx = myY0[id], vy = myY1[id], vz = myY2[id];
            vadds(dBase, cx0, vx, rep, 1, 1, 8, 8);
            vadds(tmpBase, cx1, vy, rep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmul(dBase, dBase, dBase, rep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(dBase, tmpBase, tmpBase, rep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vadds(tmpBase, cx2, vz, rep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(dBase, tmpBase, tmpBase, rep, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vcmpvs_le(qMask, dBase, r2_, rep, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);

            uint32_t cur = hitCnt[id];
            int32_t gi = myQ[id];
            __ubuf__ uint64_t *m64 = reinterpret_cast<__ubuf__ uint64_t *>(qMask);
            __ubuf__ int32_t *dst = hitJBase + static_cast<uint32_t>(id) * kStride_;
            for (uint32_t w = 0u; w < wLim && cur < K_; ++w) {
                uint64_t m = m64[w];
                if (w + 1u == wLim) m &= lastWordMask;
                while (m != 0ULL && cur < K_) {
                    uint64_t l0 = m & (0ULL - m);
                    m ^= l0;
                    uint32_t idx = (w << 6) + (63u - static_cast<uint32_t>(clz(static_cast<int64_t>(l0))));
                    int32_t jv = cj[idx];
                    if (!ignoreSame_ || jv != gi) dst[cur++] = jv;
                }
            }
            hitCnt[id] = static_cast<uint16_t>(cur);
            if (cur < K_) idBuf[newAct++] = id;
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
        }
        activeCnt = newAct;
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void EmitBatchColdSmallM(
        uint32_t totalQ, bool contiguousEmit, bool needSV) {
        if (needSV) {
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);
        }
        __ubuf__ int32_t *hitJBase = Ptr<int32_t>(OFF_HITJ);
        __ubuf__ int32_t *myQ      = Ptr<int32_t>(OFF_MYQ);
        __ubuf__ int64_t *out0Bank[2] = {Ptr<int64_t>(OFF_OUT0A), Ptr<int64_t>(OFF_OUT0B)};
        __ubuf__ int64_t *out1Bank[2] = {Ptr<int64_t>(OFF_OUT1A), Ptr<int64_t>(OFF_OUT1B)};
        __ubuf__ int32_t *Ibase32  = Ptr<int32_t>(OFF_IBASE);
        __ubuf__ int32_t *I32      = Ptr<int32_t>(OFF_I32);
        __ubuf__ int32_t *negMask  = Ptr<int32_t>(OFF_NEGM);
        __ubuf__ int32_t *jPackTmp = Ptr<int32_t>(OFF_JPACK);

        uint32_t qBatchCap = EMIT_CAP / K_;
        if (qBatchCap >= 4u) qBatchCap &= ~3u;
        if (qBatchCap == 0u) qBatchCap = 1u;
        const uint16_t blksPerQ = static_cast<uint16_t>(K_ >> 2);
        bool bankBusy[2] = {false, false};
        uint32_t pp = 0u;
        for (uint32_t qOff = 0u; qOff < totalQ; qOff += qBatchCap) {
            uint32_t qB = (totalQ - qOff > qBatchCap) ? qBatchCap : (totalQ - qOff);
            uint32_t totalE = qB * K_;
            if (bankBusy[pp]) {
                WaitFlag<HardEvent::MTE3_V>(pp == 0u ? EVENT_ID2 : EVENT_ID3);
                bankBusy[pp] = false;
            }
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            __ubuf__ int32_t *ib = Ibase32;
            __ubuf__ int32_t *dstP = jPackTmp;
            for (uint32_t q = 0u; q < qB; ++q) {
                int32_t gi = myQ[qOff + q];
                __ubuf__ int32_t *srcRow = hitJBase + (qOff + q) * kStride_;
                for (uint32_t k = 0u; k < K_; k += 4u) {
                    ib[0] = gi; ib[1] = gi; ib[2] = gi; ib[3] = gi; ib += 4;
                    dstP[0] = srcRow[k]; dstP[1] = srcRow[k+1u]; dstP[2] = srcRow[k+2u]; dstP[3] = srcRow[k+3u]; dstP += 4;
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            ConvertJ32AndIbaseToOut64(out0Bank[pp], out1Bank[pp], I32, negMask, Ibase32, jPackTmp, totalE);
            event_t ev = (pp == 0u) ? EVENT_ID2 : EVENT_ID3;
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            if (contiguousEmit) {
                StoreOutPairRaw(outGmBase_, E_, static_cast<uint64_t>(myQ[qOff]) * K_, totalE, out0Bank[pp], out1Bank[pp]);
            } else {
                for (uint32_t q = 0u; q < qB; ++q) {
                    uint64_t gmSlot = static_cast<uint64_t>(myQ[qOff + q]) * K_;
                    copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + gmSlot),
                                    static_cast<__ubuf__ void *>(out0Bank[pp] + q * K_), 0, 1, blksPerQ, 0, 0);
                    copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + static_cast<uint64_t>(E_) + gmSlot),
                                    static_cast<__ubuf__ void *>(out1Bank[pp] + q * K_), 0, 1, blksPerQ, 0, 0);
                }
            }
            SetFlag<HardEvent::MTE3_V>(ev);
            bankBusy[pp] = true;
            pp ^= 1u;
        }
        if (bankBusy[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (bankBusy[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
    }

    // Ultra-lean hot EmitBatchSmallM (inlined in SolveAndEmitSmallM -> ONLY 2 hot functions total -> 0.00% ICM!)
    __aicore__ inline void EmitBatchSmallM(uint32_t totalQ, bool contiguousEmit, bool needSV) {
        const uint16_t blksPerQ = static_cast<uint16_t>(K_ >> 2);
        const bool usePaired = (!contiguousEmit) && ((K_ & 7u) == 0u) && (K_ == kStride_) &&
                               (E_ >= K_) && (((E_ - K_) >> 2) <= 65535u) && (blksPerQ <= 128u);
        if (__builtin_expect(!usePaired, 0)) {
            EmitBatchColdSmallM(totalQ, contiguousEmit, needSV);
            return;
        }
        if (needSV) {
            SetFlag<HardEvent::S_V>(EVENT_ID2);
            WaitFlag<HardEvent::S_V>(EVENT_ID2);
        }

        __ubuf__ int32_t *hitJBase = Ptr<int32_t>(OFF_HITJ);
        __ubuf__ int32_t *myQ      = Ptr<int32_t>(OFF_MYQ);
        __ubuf__ int64_t *out0     = Ptr<int64_t>(OFF_OUT0A);
        __ubuf__ int64_t *out1     = Ptr<int64_t>(OFF_OUT1A);
        __ubuf__ int32_t *Ibase32  = Ptr<int32_t>(OFF_IBASE);
        __ubuf__ int32_t *I32      = Ptr<int32_t>(OFF_I32);
        __ubuf__ int32_t *negMask  = Ptr<int32_t>(OFF_NEGM);

        uint32_t qBatchCap = (EMIT_CAP / K_) & ~7u;
        if (qBatchCap == 0u) qBatchCap = 8u;
        const uint16_t kBlks8 = static_cast<uint16_t>(K_ >> 3);
        const uint16_t srcGap = static_cast<uint16_t>(128u - blksPerQ);
        const uint16_t dstGap = static_cast<uint16_t>((E_ - K_) >> 2);

        for (uint32_t qOff = 0u; qOff < totalQ; qOff += qBatchCap) {
            uint32_t qB = (totalQ - qOff > qBatchCap) ? qBatchCap : (totalQ - qOff);
            uint32_t totalE = qB * K_;

            SetMaskNorm();
            set_vector_mask(-1, -1);
            uint8_t bRep = static_cast<uint8_t>((qB + 7u) >> 3);
            for (uint16_t kb = 0u; kb < kBlks8; ++kb) {
                vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(Ibase32 + static_cast<uint32_t>(kb) * 8u),
                      reinterpret_cast<__ubuf__ uint32_t *>(myQ + qOff),
                      kBlks8, static_cast<uint16_t>(kBlks8 * 8u), bRep);
            }
            PipeBarrier<PIPE_V>();

            ConvertJ32AndIbaseToOut64(out0, out1, I32, negMask, Ibase32, hitJBase + qOff * K_, totalE);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            for (uint32_t q = 0u; q < qB; ++q) {
                uint64_t gmSlot = static_cast<uint64_t>(myQ[qOff + q]) * K_;
                copy_ubuf_to_gm(static_cast<__gm__ void *>(outGmBase_ + gmSlot),
                                static_cast<__ubuf__ void *>(out0 + q * K_),
                                0, 2, blksPerQ, srcGap, dstGap);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }

        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
    }

    // ---- COLD HELPERS (strictly in .text.cold, outside hot L1I!) ----
    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void RecomputeActiveBBoxCold(
        uint32_t activeCnt, float &bxLo, float &bxHi, float &byLo, float &byHi, float &bzLo, float &bzHi) {
        __ubuf__ float *myY0     = Ptr<float>(OFF_MYY0);
        __ubuf__ float *myY1     = Ptr<float>(OFF_MYY1);
        __ubuf__ float *myY2     = Ptr<float>(OFF_MYY2);
        __ubuf__ uint16_t *idBuf = Ptr<uint16_t>(OFF_IDBUF);
        uint16_t f0 = idBuf[0];
        float mnX = -myY0[f0], mxX = mnX, mnY = -myY1[f0], mxY = mnY, mnZ = -myY2[f0], mxZ = mnZ;
        for (uint32_t i = 1u; i < activeCnt; ++i) {
            uint16_t id = idBuf[i];
            float vx = -myY0[id], vy = -myY1[id], vz = -myY2[id];
            if (vx < mnX) mnX = vx;
            if (vx > mxX) mxX = vx;
            if (vy < mnY) mnY = vy;
            if (vy > mxY) mxY = vy;
            if (vz < mnZ) mnZ = vz;
            if (vz > mxZ) mxZ = vz;
        }
        ComputePaddedBox3D(r_, mnX, mxX, mnY, mxY, mnZ, mxZ, bxLo, bxHi, byLo, byHi, bzLo, bzHi);
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void EvalOctetSentinel32ColdSmallM(
        __ubuf__ float *cx0, __ubuf__ float *cx1, __ubuf__ float *cx2, __ubuf__ int32_t *cj,
        uint32_t cLen, uint32_t totalQ, uint32_t &activeCnt, bool moreCand) {
        __ubuf__ int32_t *hitJBase = Ptr<int32_t>(OFF_HITJ);
        __ubuf__ float *myY0       = Ptr<float>(OFF_MYY0);
        __ubuf__ float *myY1       = Ptr<float>(OFF_MYY1);
        __ubuf__ float *myY2       = Ptr<float>(OFF_MYY2);
        __ubuf__ int32_t *myQ      = Ptr<int32_t>(OFF_MYQ);
        __ubuf__ uint16_t *idBuf   = Ptr<uint16_t>(OFF_IDBUF);
        __ubuf__ uint16_t *hitCnt  = Ptr<uint16_t>(OFF_HITCNT);

        __ubuf__ int32_t *sjWork   = Ptr<int32_t>(OFF_SJWORK);
        __ubuf__ float *sjF        = Ptr<float>(OFF_SJF);
        __ubuf__ float *dBase      = Ptr<float>(OFF_DBASE);
        __ubuf__ float *tmpBase    = Ptr<float>(OFF_TMPBASE);
        __ubuf__ int32_t *hitTmp   = Ptr<int32_t>(OFF_HITTMP);
        __ubuf__ uint8_t *ignMask  = Ptr<uint8_t>(OFF_IGNMASK);
        __ubuf__ uint8_t *qMask    = Ptr<uint8_t>(OFF_QMASK);
        __ubuf__ uint8_t *sentMask = Ptr<uint8_t>(OFF_SENTMASK);

        uint32_t aligned = (cLen + 63u) & ~63u;
        uint32_t hStride = aligned + 64u;
        uint8_t rep = static_cast<uint8_t>(aligned >> 6);
        uint32_t sentEnd = aligned + K_;
        uint32_t sentBits32 = (K_ == 32u) ? 0xFFFFFFFFu : ((1u << K_) - 1u);
        uint64_t kBitMask = static_cast<uint64_t>(sentBits32);

        SetMaskCount();
        set_vector_mask(0, cLen);
        vadds(sjWork, cj, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
        if (ignoreSame_) {
            vconv_s322f32(sjF, cj, 1, 1, 1, 8, 8);
        }
        set_vector_mask(0, K_);
        vector_dup(sjWork + aligned, static_cast<int32_t>(-1), 1, 1, 1, 8, 0);

        SetMaskNorm();
        set_vector_mask(-1, -1);
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(qMask), 0u, 8, 1, 1, 8, 0);
        PipeBarrier<PIPE_V>();

        if (aligned > cLen) {
            uint32_t padStart = cLen & ~63u;
            uint64_t padMask = ~((1ULL << (cLen & 63u)) - 1ULL);
            set_vector_mask(0ULL, padMask);
            vector_dup(cx0 + padStart, NanFloat(), 1, 1, 1, 8, 0);
            if (ignoreSame_) {
                vector_dup(sjF + padStart, -1.0f, 1, 1, 1, 8, 0);
            }
        }
        set_vector_mask(0ULL, 1ULL << (static_cast<uint32_t>(rep) * 2u));
        vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(sentMask), sentBits32, 4, 1, 1, 8, 0);
        set_vector_mask(-1, -1);
        PipeBarrier<PIPE_V>();

        #pragma nounroll
        for (uint32_t p = 0u; p < totalQ; p += 4u) {
            uint32_t burst = (totalQ - p > 4u) ? 4u : (totalQ - p);
            uint32_t totalRep = burst * static_cast<uint32_t>(rep);
            for (uint32_t b = 0u; b < burst; ++b) {
                float vx = myY0[p + b], vy = myY1[p + b];
                vadds(dBase   + b * aligned, cx0, vx, rep, 1, 1, 8, 8);
                vadds(tmpBase + b * aligned, cx1, vy, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vmul(dBase, dBase, dBase, static_cast<uint8_t>(totalRep), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vmla(dBase, tmpBase, tmpBase, static_cast<uint8_t>(totalRep), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            for (uint32_t b = 0u; b < burst; ++b) {
                float vz = myY2[p + b];
                vadds(tmpBase + b * aligned, cx2, vz, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            vmla(dBase, tmpBase, tmpBase, static_cast<uint8_t>(totalRep), 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            for (uint32_t b = 0u; b < burst; ++b) {
                vcmpvs_le(qMask + b * QMASK_STRIDE, dBase + b * aligned, r2_, rep, 1, 1, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            if (__builtin_expect(ignoreSame_, 0)) {
                for (uint32_t b = 0u; b < burst; ++b) {
                    vcmpvs_ne(ignMask + b * QMASK_STRIDE, sjF, static_cast<float>(myQ[p + b]), rep, 1, 1, 8, 8);
                }
                PipeBarrier<PIPE_V>();
                vand(reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                     reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                     reinterpret_cast<__ubuf__ uint16_t *>(ignMask), 4, 1, 1, 1, 8, 8, 8);
                PipeBarrier<PIPE_V>();
            }
            vor(reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                reinterpret_cast<__ubuf__ uint16_t *>(qMask),
                reinterpret_cast<__ubuf__ uint16_t *>(sentMask), 4, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            set_vector_mask(0, sentEnd);
            for (uint32_t b = 0u; b < burst; ++b) {
                vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(hitTmp + b * hStride),
                          reinterpret_cast<__ubuf__ uint32_t *>(sjWork),
                          reinterpret_cast<__ubuf__ uint32_t *>(qMask + b * QMASK_STRIDE), 1, 1, 0, 8, 8);
            }
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            set_vector_mask(0ULL, kBitMask);
            vadds(hitJBase + p * kStride_, hitTmp, static_cast<int32_t>(0),
                  static_cast<uint8_t>(burst), 1, 1,
                  static_cast<uint8_t>(kStride_ >> 3), static_cast<uint8_t>(hStride >> 3));
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();
        }

        if (!moreCand) {
            activeCnt = 0u;
            return;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        uint32_t newAct = 0u;
        for (uint32_t i = 0u; i < totalQ; ++i) {
            __ubuf__ int32_t *row = hitJBase + i * kStride_;
            if (row[K_ - 1u] < 0) {
                uint32_t cnt = 0u;
                while (cnt < K_ && row[cnt] >= 0) ++cnt;
                hitCnt[i] = static_cast<uint16_t>(cnt);
                idBuf[newAct++] = static_cast<uint16_t>(i);
            }
        }
        activeCnt = newAct;
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void ProcessOverflowCellSmallM(
        bool hasXLo, bool hasXHi, float xLo, float xHi,
        bool hasYLo, bool hasYHi, float yLo, float yHi,
        bool hasZLo, bool hasZHi, float zLo, float zHi, uint32_t totalCellQ) {
        __ubuf__ float *soa0 = Ptr<float>(OFF_SOA0);
        __ubuf__ float *soa1 = Ptr<float>(OFF_SOA1);
        __ubuf__ float *soa2 = Ptr<float>(OFF_SOA2);
        __ubuf__ float *cand0 = Ptr<float>(OFF_CAND0);
        __ubuf__ float *cand1 = Ptr<float>(OFF_CAND1);
        __ubuf__ float *cand2 = Ptr<float>(OFF_CAND2);
        __ubuf__ int32_t *candJ = Ptr<int32_t>(OFF_CANDJ);
        __ubuf__ uint8_t *m0 = Ptr<uint8_t>(OFF_MASK);

        for (uint32_t b0 = 0u; b0 < totalCellQ; b0 += Q_CAP) {
            if (b0 > 0u) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueLoad3DRaw(yGmBase_, 0u, M_, 0u);
                DecodeRaw3DToSoa(M_, 0u, soa0, soa1, soa2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                FilterSpatialQueries(soa0, soa1, soa2,
                                     hasXLo, hasXHi, xLo, xHi,
                                     hasYLo, hasYHi, yLo, yHi,
                                     hasZLo, hasZHi, zLo, zHi);
            }
            SetMaskCount();
            set_vector_mask(0, M_);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(cand1),
                      reinterpret_cast<__ubuf__ uint32_t *>(soa1),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(cand2),
                      reinterpret_cast<__ubuf__ uint32_t *>(soa2),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(candJ),
                      reinterpret_cast<__ubuf__ uint32_t *>(Ptr<int32_t>(OFF_IDXRAMP)),
                      reinterpret_cast<__ubuf__ uint32_t *>(m0), 1, 1, 0, 8, 8);
            PipeBarrier<PIPE_V>();

            uint32_t qCnt = (totalCellQ - b0 > Q_CAP) ? Q_CAP : (totalCellQ - b0);
            set_vector_mask(0, qCnt);
            vadds(Ptr<float>(OFF_MYY0), cand0 + b0, 0.0f, 1, 1, 1, 8, 8);
            vadds(Ptr<float>(OFF_MYY1), cand1 + b0, 0.0f, 1, 1, 1, 8, 8);
            vadds(Ptr<float>(OFF_MYY2), cand2 + b0, 0.0f, 1, 1, 1, 8, 8);
            vadds(Ptr<int32_t>(OFF_MYQ), candJ + b0, static_cast<int32_t>(0), 1, 1, 1, 8, 8);
            SetMaskNorm();
            set_vector_mask(-1, -1);
            PipeBarrier<PIPE_V>();

            PrepBBoxSmallM(qCnt);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoad3DRaw(xGmBase_, 0u, (N_ > TILE) ? TILE : N_, 0u);
            SolveAndEmitSmallM(qCnt, false);
        }
    }

    __attribute__((noinline, cold, minsize, section(".text.cold"))) __aicore__ void ProcessContiguousSmallM() {
        uint32_t base = M_ / blkNum_;
        uint32_t rem = M_ % blkNum_;
        uint32_t yStart = blkIdx_ * base + (blkIdx_ < rem ? blkIdx_ : rem);
        uint32_t yEnd = yStart + base + (blkIdx_ < rem ? 1u : 0u);
        if (yStart >= yEnd) return;

        for (uint32_t qBase = yStart; qBase < yEnd; qBase += Q_CAP) {
            uint32_t qCnt = (yEnd - qBase > Q_CAP) ? Q_CAP : (yEnd - qBase);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoad3DRaw(yGmBase_, qBase, qCnt, 0u);
            DecodeRaw3DToSoa(qCnt, 0u, Ptr<float>(OFF_MYY0), Ptr<float>(OFF_MYY1), Ptr<float>(OFF_MYY2));
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            InitLinearRampI32Raw(Ptr<int32_t>(OFF_MYQ), static_cast<int32_t>(qBase), 1, AlignUp32U(qCnt, 8u));
            PrepBBoxSmallM(qCnt);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoad3DRaw(xGmBase_, 0u, (N_ > TILE) ? TILE : N_, 0u);
            SolveAndEmitSmallM(qCnt, true);
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> poolBuf_;
    __ubuf__ uint8_t *poolBase_ = nullptr;

    __gm__ DT_X *xGmBase_ = nullptr;
    __gm__ DT_X *yGmBase_ = nullptr;
    __gm__ int64_t *outGmBase_ = nullptr;

    uint32_t N_ = 0, M_ = 0, K_ = 0, E_ = 0, kStride_ = 8u;
    uint32_t gx_ = 1u, gy_ = 1u, gz_ = 1u;
    float r_ = 0.0f, r2_ = 0.0f;
    bool ignoreSame_ = false, isUnifCloud_ = false;
    uint32_t blkIdx_ = 0, blkNum_ = 1;
};
