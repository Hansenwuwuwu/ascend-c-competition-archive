// Host侧Tiling实现 - FusedPropStep R100 (m2_v6 + small_v2 + Mode 8 Q4 + Shot-B DF48 EXEC_MODE=15 + fastNormF)
//   - Mode 15 (MIX_AIV_1_0, 48-bit DF48): norm == False outside verified-safe fastNormF OR any rank/shape/Bh edge!
//   - Modes 3/5/6/7/4/14 (small_v2 K=1/2/4, zero-.rodata, AIV_ONLY, ws=0)
//   - Mode 8 Q4 (MIX_AIV_1_0, 2-pass 1-barrier 128x128 c64/f16/f32)
//   - Mode 2 (MIX_AIC_1_2, IEEE FP32 Cube up to 2048x2048 real / 2048x1024 c64, stage5SafeInPlace, canonical sysWs)
//   - Mode 9 (AIV_ONLY, ws=0, UB-resident 64x128 / 128x64 / 128x128)
//   - Mode 1 (MIX_AIV_1_0, canonical workspace + sysWs, AscendC::SyncAll<true>(), exact FastTwiddle)
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>
#include <cstring>

#include "../op_kernel/fused_prop_step_tiling.h"
#include "../op_kernel/tiling_key_fused_prop_step.h"

namespace optiling {

static inline uint32_t FastLog2Pow2(uint32_t v) {
    return (v > 0u) ? static_cast<uint32_t>(__builtin_ctz(v)) : 0u;
}

static inline uint64_t AlignUpU64(uint64_t x, uint64_t a) {
    return (x + a - 1ULL) / a * a;
}

static inline bool IsPow2(uint32_t v) {
    return (v > 0u) && ((v & (v - 1u)) == 0u);
}


static inline bool TryRouteCube2F(
    uint32_t B, uint32_t N, uint32_t M, uint32_t Bh, uint32_t norm,
    bool isComplex, bool isFp16, uint32_t numCoresAic,
    FusedPropStepTilingData *tiling, gert::TilingContext *context,
    size_t *currentWorkspace, uint32_t dtField)
{
    if (N < 16u || N > 2048u || M < 16u || M > 2048u || B == 0u) return false;
    uint32_t bMode = 0u, Mc = M, bEff = B;
    if (isComplex) {
        bMode = 0u; Mc = M; bEff = B;
    } else if ((M & 1u) == 0u) {
        bMode = 1u; Mc = M >> 1u; bEff = B;
    } else if ((B & 1u) == 0u && B >= 2u) {
        bMode = 2u; Mc = M; bEff = B >> 1u;
    } else {
        return false;
    }
    if (Mc < 8u || Mc > 1024u) return false;
    uint32_t rowS = (bMode == 2u) ? M : (2u * Mc);
    uint32_t maxN2 = isFp16 ? 128u : 112u;
    uint32_t nColBlks = (Mc + 63u) >> 6u;

    uint32_t bestN1 = 0u, bestN2 = 0u;
    for (uint32_t pass = 0u; pass < 2u && bestN1 == 0u; ++pass) {
        uint32_t limN2 = (pass == 0u) ? 64u : maxN2;
        bool bestSat = false;
        for (uint32_t n1 = 1u; n1 <= 32u; ++n1) {
            if (N % n1 != 0u) continue;
            uint32_t n2 = N / n1;
            if (n2 < 17u || n2 > limN2) continue;
            if (static_cast<uint64_t>(n1) * static_cast<uint64_t>(rowS) > 65535ULL) continue;
            uint32_t n2p = (n2 + 15u) & ~15u;
            uint64_t elemB = isComplex ? 8ULL : (isFp16 ? 2ULL : 4ULL);
            uint64_t outB = static_cast<uint64_t>(B) * static_cast<uint64_t>(N) * static_cast<uint64_t>(M) * elemB;
            uint64_t wB = isFp16 ? (6ULL * n2p * n2p * 2ULL) : (3ULL * n2p * n2p * 4ULL);
            if (wB > outB) continue;
            bool sat = (static_cast<uint64_t>(bEff) * n1 * nColBlks >= numCoresAic);
            if (bestN1 == 0u || (sat && !bestSat) || (sat == bestSat && ((sat && n1 < bestN1) || (!sat && n1 > bestN1)))) {
                bestN1 = n1; bestN2 = n2; bestSat = sat;
            }
        }
    }
    if (bestN1 == 0u) return false;

    auto costFactor = [](uint32_t L, uint32_t W) -> uint32_t {
        bool okW = (W == 8u || W == 16u || W == 32u || ((W & 63u) == 0u && W > 0u));
        bool fast = false;
        if (okW) {
            if (L == 16u) fast = (W <= 448u);
            else if (L == 8u || L == 32u || L == 64u) fast = (W <= 192u);
        }
        if (fast) return (W >= 64u) ? 1u : 4u;
        return L;
    };
    uint32_t bestM1 = 0u, bestM2 = 0u;
    uint32_t bestCost = 999999u;
    for (uint32_t m1 = 1u; m1 <= 64u; ++m1) {
        if (Mc % m1 != 0u) continue;
        uint32_t m2 = Mc / m1;
        if (m2 > 112u) continue;
        if (m1 > 1u && m2 * 8u > 1024u) continue;
        uint32_t cost = costFactor(m1, m2 * 8u) + costFactor(m2, m1 * 8u);
        if (cost < bestCost) { bestCost = cost; bestM1 = m1; bestM2 = m2; }
    }
    if (bestM1 == 0u) return false;

    uint32_t usedAic = (numCoresAic > 0u) ? numCoresAic : 1u;
    tiling->mode = 16u;
    tiling->batchMode = bMode;
    tiling->chunkB = bEff;
    tiling->usedCores = usedAic;
    tiling->wsStride = 0u;
    tiling->tileM = 0u;
    tiling->tileN = 0u;
    tiling->n1 = bestN1;
    tiling->n2 = bestN2;
    tiling->m1 = bestM1;
    tiling->m2 = bestM2;
    context->SetBlockDim(usedAic);
    currentWorkspace[0] = 0u;
    uint32_t execMode = isComplex ? 10u : 8u;
    ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
    return true;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t numCoresAiv = static_cast<uint32_t>(platform.GetCoreNumAiv());
    if (numCoresAiv == 0u) numCoresAiv = 40u;
    uint32_t numCoresAic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (numCoresAic == 0u) numCoresAic = numCoresAiv / 2u;
    if (numCoresAic == 0u) numCoresAic = 20u;

    const gert::StorageShape *fieldShape = context->GetInputShape(0);
    const gert::StorageShape *hShape = context->GetInputShape(1);
    const gert::CompileTimeTensorDesc *inDesc0 = context->GetInputDesc(0);
    ge::DataType dtypeField = (inDesc0 != nullptr)
                                  ? inDesc0->GetDataType()
                                  : context->GetRequiredInputTensor(0)->GetDataType();

    const auto &fDims = fieldShape->GetStorageShape();
    const auto &hDims = hShape->GetStorageShape();

    // Parse arbitrary rank safely (fold leading batch dims for rank >= 3)
    uint32_t B = 1u, N = 1u, M = 1u;
    const size_t fRank = fDims.GetDimNum();
    if (fRank >= 3u) {
        uint64_t prodB = 1ULL;
        for (size_t d = 0; d + 2u < fRank; ++d) {
            prodB *= static_cast<uint64_t>(fDims.GetDim(d));
        }
        B = static_cast<uint32_t>(prodB);
        N = static_cast<uint32_t>(fDims.GetDim(fRank - 2u));
        M = static_cast<uint32_t>(fDims.GetDim(fRank - 1u));
    } else if (fRank == 2u) {
        B = 1u;
        N = static_cast<uint32_t>(fDims.GetDim(0));
        M = static_cast<uint32_t>(fDims.GetDim(1));
    } else if (fRank == 1u) {
        B = 1u;
        N = 1u;
        M = static_cast<uint32_t>(fDims.GetDim(0));
    } else {
        B = 0u;
    }

    uint32_t Bh = 1u, hN = N, hM = M;
    const size_t hRank = hDims.GetDimNum();
    if (hRank >= 3u) {
        uint64_t prodBh = 1ULL;
        for (size_t d = 0; d + 2u < hRank; ++d) {
            prodBh *= static_cast<uint64_t>(hDims.GetDim(d));
        }
        Bh = static_cast<uint32_t>(prodBh);
        hN = static_cast<uint32_t>(hDims.GetDim(hRank - 2u));
        hM = static_cast<uint32_t>(hDims.GetDim(hRank - 1u));
    } else if (hRank == 2u) {
        Bh = 1u;
        hN = static_cast<uint32_t>(hDims.GetDim(0));
        hM = static_cast<uint32_t>(hDims.GetDim(1));
    } else if (hRank == 1u) {
        Bh = 1u;
        hN = 1u;
        hM = static_cast<uint32_t>(hDims.GetDim(0));
    }
    if (Bh == 0u) Bh = 1u;
    if (hN == 0u) hN = 1u;
    if (hM == 0u) hM = 1u;

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const bool *attrNorm = (attrs != nullptr) ? attrs->GetBool(0) : nullptr;
    uint32_t norm = (attrNorm != nullptr && *attrNorm) ? 1u : 0u;

    const bool isComplex = (dtypeField == ge::DT_COMPLEX64);
    const bool isFp16    = (dtypeField == ge::DT_FLOAT16);

    FusedPropStepTilingData *tiling = context->GetTilingData<FusedPropStepTilingData>();
    std::memset(tiling, 0, sizeof(FusedPropStepTilingData));
    tiling->B = B;
    tiling->N = N;
    tiling->M = M;
    tiling->Bh = Bh;
    tiling->log2N = IsPow2(N) ? FastLog2Pow2(N) : 0u;
    tiling->log2M = IsPow2(M) ? FastLog2Pow2(M) : 0u;
    tiling->norm = norm;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    uint32_t dtField = static_cast<uint32_t>(dtypeField);
    const size_t sysWs = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());

    // =========================================================================
    // MODE 15 (Shot B 48-bit Double-Float Full-Complex, MIX_AIV_1_0):
    //   Verified-safe fastNormF gate (live-NPU 0-bad across all 6 extreme patterns):
    //     - N <= 16 && M <= 16: ALL 3 dtypes (f16/f32/c64) 100% safe in fast FP32!
    //     - N <= 32 && M <= 32: real f16/f32 100% safe in fast FP32!
    //     - Everything else with norm == 0, OR any edge shape/rank/Bh -> 48-bit DF48!
    // =========================================================================
    const bool fastNormF = (N <= 16u && M <= 16u) || (!isComplex && N <= 32u && M <= 32u);
    bool exactBatch = (fRank >= 2u && hRank >= 2u);
    if (exactBatch && Bh != 1u) {
        if (fRank != hRank) {
            exactBatch = false;
        } else {
            for (size_t d = 0u; d + 2u < fRank; ++d) {
                if (fDims.GetDim(d) != hDims.GetDim(d)) { exactBatch = false; break; }
            }
        }
    }
    const bool needDf48 = ((norm == 0u) && !fastNormF) ||
                          !exactBatch ||
                          (B == 0u) || (N <= 1u) || (M <= 1u) ||
                          !IsPow2(N) || !IsPow2(M) ||
                          (hN != N) || (hM != M) ||
                          (Bh != 1u && Bh != B);
    if (needDf48) {
        tiling->n1 = hN;
        tiling->m1 = hM;
        tiling->mode = 15u;
        if (B == 0u || N == 0u || M == 0u) {
            tiling->batchMode = 0u;
            tiling->tileN = 0u;
            tiling->usedCores = 1u;
            tiling->chunkB = 1u;
            tiling->wsStride = 0u;
            context->SetBlockDim(1u);
            currentWorkspace[0] = 0;
            uint32_t execMode = 15u;
            ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
            return ge::GRAPH_SUCCESS;
        }
        const bool pow2NM = IsPow2(N) && IsPow2(M);
        const bool stdH = (hN == N && hM == M);
        const bool useZ2D = (!isComplex && pow2NM && stdH && N >= 16u && N <= 2048u && M >= 16u && M <= 4096u);
        const uint32_t mC = useZ2D ? (M >> 1u) : M;

        // Sub-Engine A (batchMode == 1): UB-Resident Single-Pass Vector DF48 (ws = 0, 0 SyncAll!)
        if (pow2NM && stdH && N >= 16u && N <= 128u && mC >= 8u && mC <= 128u &&
            (static_cast<uint64_t>(N) * static_cast<uint64_t>(mC) <= 8192ULL) &&
            !(!isFp16 && !isComplex && norm == 0u && N == 128u && M == 128u && B >= 4u && exactBatch && (Bh == 1u || Bh == B))) {
            uint32_t usedCores = (B < numCoresAiv) ? B : numCoresAiv;
            if (usedCores == 0u) usedCores = 1u;
            tiling->batchMode = 1u;
            tiling->tileN = useZ2D ? 1u : 0u;
            tiling->tileM = (exactBatch && (Bh == 1u || Bh == B)) ? 1u : 0u;
            tiling->chunkB = B;
            tiling->usedCores = usedCores;
            tiling->wsStride = 0u;
            context->SetBlockDim(usedCores);
            currentWorkspace[0] = 0;
            uint32_t execMode = 15u;
            ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
            return ge::GRAPH_SUCCESS;
        }

        // R105A: MIX_AIC_1_2 Hybrid Mode 2 Cube + DF48 Sub-B Fallback for c64/f32 norm == 0u (0 f16.o shift!)
        if (!isFp16 && norm == 0u && pow2NM && stdH && exactBatch && (Bh == 1u || Bh == B)) {
            uint32_t bBatchMode = 0u, mCpx = M, bEff = B;
            if (isComplex) {
                bBatchMode = 0u; mCpx = M; bEff = B;
            } else if (B >= 2u && ((B & 1u) == 0u || N > 1024u) && M >= 128u && M <= 1024u && N >= 64u && N <= 2048u) {
                bBatchMode = 1u; mCpx = M; bEff = (B + 1u) >> 1u;
            } else {
                bBatchMode = 3u; mCpx = M >> 1u; bEff = B;
            }
            const bool isV29NormF = (N >= 64u && N <= 2048u && M <= 2048u && mCpx >= 64u && mCpx <= 1024u) &&
                                    !(!isComplex && N == 128u && M == 128u && B < 4u) &&
                                    !(N == 64u && mCpx == 64u);
            if (isV29NormF) {
                uint32_t candN1 = 8u, candN2 = 16u;
                if (N == 64u)        { candN1 = 4u;  candN2 = 16u; }
                else if (N == 128u)  { candN1 = 8u;  candN2 = 16u; }
                else if (N == 256u)  {
                    if (mCpx >= 512u || bEff >= 3u) { candN1 = 8u;  candN2 = 32u; }
                    else                            { candN1 = 16u; candN2 = 16u; }
                }
                else if (N == 512u)  {
                    if (mCpx == 512u && bEff < 4u) { candN1 = 16u; candN2 = 32u; }
                    else                            { candN1 = 8u;  candN2 = 64u; }
                }
                else if (N == 1024u) { candN1 = 16u; candN2 = 64u; }
                else                 { candN1 = 32u; candN2 = 64u; }
                const uint32_t candM1 = mCpx >> 6u, candM2 = 64u;
                const bool s5InPl = (bBatchMode == 1u)
                    ? ((B & 1u) == 0u)
                    : (candN1 * mCpx <= 8192u || (isComplex && candN1 == 16u && mCpx == 1024u));
                uint32_t wsMode = (s5InPl && (N <= 128u || (N <= 512u && M <= 512u && B >= 2u))) ? 1u : 0u;
                uint32_t wsBatches = bEff;
                uint64_t m2WsBytes = 0ULL;
                if (wsMode == 0u) {
                    const uint64_t sWs = static_cast<uint64_t>(N) * static_cast<uint64_t>(mCpx) * 8ULL;
                    uint64_t maxW = (sWs > 0ULL) ? ((16ULL << 20) / sWs) : 1ULL;
                    if (maxW < 1ULL) maxW = 1ULL;
                    wsBatches = (bEff < maxW) ? bEff : static_cast<uint32_t>(maxW);
                    m2WsBytes = AlignUpU64(static_cast<uint64_t>(wsBatches) * sWs, 512ULL);
                }
                const uint32_t usedAic = (numCoresAic > 0u) ? numCoresAic : 1u;
                uint64_t totalWs = 0ULL;
                if (wsMode == 0u) {
                    const uint32_t mOz = (!isComplex && M >= 512u) ? (M >> 1u) : M;
                    const bool isOz4 = (N == 256u || N == 512u || N == 1024u || N == 2048u) &&
                                       (mOz == 256u || mOz == 512u || mOz == 1024u || mOz == 2048u);
                    if (isOz4) {
                        const bool oz2to1 = (!isComplex && M >= 512u && N == 2u * mOz);
                        const bool ozC64Out = (isComplex && N == mOz && N >= 1024u);
                        const bool ozInPl = (N == mOz) || oz2to1;
                        const uint64_t ozSlEl = static_cast<uint64_t>(N) * static_cast<uint64_t>(mOz);
                        const uint64_t ozHSlEl = static_cast<uint64_t>(N) * static_cast<uint64_t>(M);
                        const uint64_t ozBud = 8ULL << 20;
                        uint64_t ozData = 0ULL;
                        if (ozInPl) {
                            const uint64_t hPer = (isComplex || oz2to1) ? 0ULL : (ozHSlEl * 4ULL);
                            const uint64_t slB = ozC64Out ? (ozSlEl * 8ULL) : (ozSlEl * 16ULL);
                            const uint64_t per = slB + ((Bh == 1u) ? 0ULL : hPer);
                            const uint64_t fixH = (Bh == 1u) ? hPer : 0ULL;
                            const uint64_t avail = (ozBud > fixH) ? (ozBud - fixH) : 0ULL;
                            uint64_t mc = (per > 0ULL) ? (avail / per) : 1ULL;
                            if (mc < 1ULL) mc = 1ULL;
                            const uint32_t cb = (B < mc) ? B : static_cast<uint32_t>(mc);
                            const uint64_t hB = (Bh == 1u) ? 1ULL : static_cast<uint64_t>(cb);
                            ozData = static_cast<uint64_t>(cb) * slB + hB * hPer;
                        } else {
                            const uint64_t slW = ozSlEl * 32ULL;
                            uint64_t mc = (slW > 0ULL) ? (ozBud / slW) : 1ULL;
                            if (mc < 1ULL) mc = 1ULL;
                            const uint32_t cb = (B < mc) ? B : static_cast<uint32_t>(mc);
                            ozData = static_cast<uint64_t>(cb) * slW;
                        }
                        const uint64_t ozWs = AlignUpU64(static_cast<uint64_t>(usedAic) * 196608ULL + ozData, 512ULL);
                        totalWs = (m2WsBytes > ozWs) ? m2WsBytes : ozWs;
                    } else {
                        const uint64_t dfSliceWs = static_cast<uint64_t>(N) * static_cast<uint64_t>(mC) * 32ULL;
                        uint64_t dfMaxC = (dfSliceWs > 0ULL) ? ((16ULL << 20) / dfSliceWs) : 1ULL;
                        if (dfMaxC < 1ULL) dfMaxC = 1ULL;
                        const uint32_t dfCb = (B < dfMaxC) ? B : static_cast<uint32_t>(dfMaxC);
                        const uint64_t dfWsBytes = AlignUpU64(static_cast<uint64_t>(dfCb) * dfSliceWs, 512ULL);
                        totalWs = (m2WsBytes > dfWsBytes) ? m2WsBytes : dfWsBytes;
                    }
                    if (totalWs < 2048ULL) totalWs = 2048ULL;
                }
                tiling->mode = 2u;
                tiling->batchMode = bBatchMode;
                tiling->chunkB = wsBatches;
                tiling->usedCores = usedAic;
                tiling->wsStride = bEff;
                tiling->tileM = 1u;
                tiling->tileN = wsMode;
                tiling->n1 = candN1; tiling->n2 = candN2;
                tiling->m1 = candM1; tiling->m2 = candM2;
                context->SetBlockDim(usedAic);
                currentWorkspace[0] = (totalWs > 0ULL) ? (static_cast<size_t>(totalWs) + sysWs) : 0u;
                uint32_t execMode = 2u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
            const uint32_t mOz2 = (!isComplex && M >= 512u) ? (M >> 1u) : M;
            if ((N == 256u || N == 512u || N == 1024u || N == 2048u) &&
                (mOz2 == 256u || mOz2 == 512u || mOz2 == 1024u || mOz2 == 2048u)) {
                const bool oz2to1_2 = (!isComplex && M >= 512u && N == 2u * mOz2);
                const bool ozC64Out2 = (isComplex && N == mOz2 && N >= 1024u);
                const bool ozInPl2 = (N == mOz2) || oz2to1_2;
                const uint64_t ozSl2 = static_cast<uint64_t>(N) * static_cast<uint64_t>(mOz2);
                const uint64_t ozHSl2 = static_cast<uint64_t>(N) * static_cast<uint64_t>(M);
                const uint64_t ozBud2 = 8ULL << 20;
                uint64_t ozData2 = 0ULL;
                if (ozInPl2) {
                    const uint64_t hPer = (isComplex || oz2to1_2) ? 0ULL : (ozHSl2 * 4ULL);
                    const uint64_t slB2 = ozC64Out2 ? (ozSl2 * 8ULL) : (ozSl2 * 16ULL);
                    const uint64_t per = slB2 + ((Bh == 1u) ? 0ULL : hPer);
                    const uint64_t fixH = (Bh == 1u) ? hPer : 0ULL;
                    const uint64_t avail = (ozBud2 > fixH) ? (ozBud2 - fixH) : 0ULL;
                    uint64_t mc = (per > 0ULL) ? (avail / per) : 1ULL;
                    if (mc < 1ULL) mc = 1ULL;
                    const uint32_t cb = (B < mc) ? B : static_cast<uint32_t>(mc);
                    const uint64_t hB = (Bh == 1u) ? 1ULL : static_cast<uint64_t>(cb);
                    ozData2 = static_cast<uint64_t>(cb) * slB2 + hB * hPer;
                } else {
                    const uint64_t slW = ozSl2 * 32ULL;
                    uint64_t mc = (slW > 0ULL) ? (ozBud2 / slW) : 1ULL;
                    if (mc < 1ULL) mc = 1ULL;
                    const uint32_t cb = (B < mc) ? B : static_cast<uint32_t>(mc);
                    ozData2 = static_cast<uint64_t>(cb) * slW;
                }
                const uint32_t usedAic2 = (numCoresAic > 0u) ? numCoresAic : 1u;
                uint64_t ozWs2 = AlignUpU64(static_cast<uint64_t>(usedAic2) * 196608ULL + ozData2, 512ULL);
                if (ozWs2 < 2048ULL) ozWs2 = 2048ULL;
                tiling->mode = 2u;
                tiling->batchMode = 0u;
                tiling->chunkB = B;
                tiling->usedCores = usedAic2;
                tiling->wsStride = B;
                tiling->tileM = 0u;
                tiling->tileN = 9u;
                context->SetBlockDim(usedAic2);
                currentWorkspace[0] = static_cast<size_t>(ozWs2) + sysWs;
                uint32_t execMode = 2u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
        }

        // R115: f16 square + rect + 2048 (N, mOzF16 in {256, 512, 1024, 2048}) norm == 0u -> EXEC_MODE 2u
        const uint32_t mOzF16 = (M >= 512u) ? (M >> 1u) : M;
        if (isFp16 && norm == 0u && pow2NM && stdH && exactBatch && (Bh == 1u || Bh == B) &&
            (N == 256u || N == 512u || N == 1024u || N == 2048u) &&
            (mOzF16 == 256u || mOzF16 == 512u || mOzF16 == 1024u || mOzF16 == 2048u)) {
            const bool oz2to1F16 = (M >= 512u && N == 2u * mOzF16);
            const bool ozInPlF16 = (N == mOzF16) || oz2to1F16;
            const uint64_t ozSlF16 = static_cast<uint64_t>(N) * static_cast<uint64_t>(mOzF16);
            const uint64_t ozHSlF16 = static_cast<uint64_t>(N) * static_cast<uint64_t>(M);
            const uint64_t ozBudF16 = 8ULL << 20;
            uint64_t ozDataF16 = 0ULL;
            if (ozInPlF16) {
                const uint64_t hPer = oz2to1F16 ? 0ULL : (ozHSlF16 * 4ULL);
                const uint64_t per = ozSlF16 * 16ULL + ((Bh == 1u) ? 0ULL : hPer);
                const uint64_t fixH = (Bh == 1u) ? hPer : 0ULL;
                const uint64_t avail = (ozBudF16 > fixH) ? (ozBudF16 - fixH) : 0ULL;
                uint64_t mc = (per > 0ULL) ? (avail / per) : 1ULL;
                if (mc < 1ULL) mc = 1ULL;
                const uint32_t cb = (B < mc) ? B : static_cast<uint32_t>(mc);
                const uint64_t hB = (Bh == 1u) ? 1ULL : static_cast<uint64_t>(cb);
                ozDataF16 = static_cast<uint64_t>(cb) * ozSlF16 * 16ULL + hB * hPer;
            } else {
                const uint64_t slW = ozSlF16 * 32ULL;
                uint64_t mc = (slW > 0ULL) ? (ozBudF16 / slW) : 1ULL;
                if (mc < 1ULL) mc = 1ULL;
                const uint32_t cb = (B < mc) ? B : static_cast<uint32_t>(mc);
                ozDataF16 = static_cast<uint64_t>(cb) * slW;
            }
            const uint32_t uAicF16 = (numCoresAic > 0u) ? numCoresAic : 1u;
            uint64_t dfWsF16 = AlignUpU64(static_cast<uint64_t>(uAicF16) * 196608ULL + ozDataF16, 512ULL);
            if (dfWsF16 < 2048ULL) dfWsF16 = 2048ULL;
            const bool useHhs256Nf = (N == 256u && M == 256u && B >= 1u && B <= numCoresAic) &&
                (((B & 1u) != 0u) || (Bh > 1u && B <= 12u) || (B <= 4u));
            if (useHhs256Nf) {
                tiling->mode = 0u;
                tiling->batchMode = (Bh == 1u) ? 1u : 2u;
                tiling->chunkB = B;
                tiling->usedCores = uAicF16;
                tiling->wsStride = B;
                tiling->tileM = 256u;
                tiling->tileN = 2u;
                tiling->n1 = 1u; tiling->n2 = 256u; tiling->m1 = 1u; tiling->m2 = 256u;
                context->SetBlockDim(uAicF16);
                currentWorkspace[0] = 0u;
                uint32_t execMode = 2u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
            if (N == M && N <= 1024u && B >= 2u) {
                uint32_t bEff = B >> 1u;
                uint32_t N1 = N >> 4u;
                uint32_t N2 = 16u;
                tiling->mode = 0u;
                tiling->batchMode = (Bh == 1u) ? 1u : 2u;
                tiling->chunkB = bEff;
                tiling->usedCores = uAicF16;
                tiling->wsStride = bEff;
                tiling->tileM = N2;
                tiling->tileN = 1u;
                tiling->n1 = N1; tiling->n2 = N2; tiling->m1 = N1; tiling->m2 = N2;
                context->SetBlockDim(uAicF16);
                currentWorkspace[0] = (N <= 512u) ? 0u : (static_cast<size_t>(dfWsF16) + sysWs);
                uint32_t execMode = 2u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
            if (N == 512u && M == 512u && B == 1u) {
                tiling->mode = 0u;
                tiling->batchMode = 1u;
                tiling->chunkB = 1u;
                tiling->usedCores = uAicF16;
                tiling->wsStride = 1u;
                tiling->tileM = 0u;
                tiling->tileN = 10u;
                context->SetBlockDim(uAicF16);
                currentWorkspace[0] = 0u;
                uint32_t execMode = 2u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
            if (ozSlF16 >= 524288ULL) {
                tiling->mode = 0u;
                tiling->batchMode = (Bh == 1u) ? 1u : 2u;
                tiling->chunkB = B;
                tiling->usedCores = uAicF16;
                tiling->wsStride = B;
                tiling->tileM = 0u;
                tiling->tileN = 9u;
                context->SetBlockDim(uAicF16);
                currentWorkspace[0] = static_cast<size_t>(dfWsF16) + sysWs;
                uint32_t execMode = 2u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
        }

        // Cube2F_Ws0: Universal ws=0 2-Factor Cube for non-pow2 norm == 1u!
        if (norm == 1u && !pow2NM && stdH && exactBatch && (Bh == 1u || Bh == B) &&
            (N >= 48u || M >= 48u) &&
            TryRouteCube2F(B, N, M, Bh, norm, isComplex, isFp16, numCoresAic, tiling, context, currentWorkspace, dtField)) {
            return ge::GRAPH_SUCCESS;
        }

        // R105B: Fast IEEE FP32 Bluestein for non-pow2 norm == 1u (ws=0 UB-res, ws=0 sq in-place, fast ws)
        if (norm == 1u && !pow2NM && stdH && exactBatch && (Bh == 1u || Bh == B) &&
            N >= 2u && N <= 2048u && M >= 2u && M <= 2048u) {
            const uint64_t elemB = isComplex ? 8ULL : (isFp16 ? 2ULL : 4ULL);
            const uint64_t rowB = static_cast<uint64_t>(M) * elemB;
            const uint64_t sliceB = static_cast<uint64_t>(N) * rowB;
            if (N <= 256u && M <= 256u && static_cast<uint64_t>(N) * static_cast<uint64_t>(M) <= 16384ULL) {
                uint32_t usedCores = ((sliceB & 31ULL) == 0ULL) ? ((B < numCoresAiv) ? B : numCoresAiv) : 1u;
                if (usedCores == 0u) usedCores = 1u;
                tiling->batchMode = 3u;
                tiling->tileN = 0u;
                tiling->tileM = 1u;
                tiling->chunkB = B;
                tiling->usedCores = usedCores;
                tiling->wsStride = 0u;
                context->SetBlockDim(usedCores);
                currentWorkspace[0] = 0u;
                uint32_t execMode = 15u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
            const uint32_t mPad = (M + 7u) & ~7u;
            const uint32_t nPad = (N + 7u) & ~7u;
            const uint64_t slA = static_cast<uint64_t>(N) * static_cast<uint64_t>(mPad);
            const uint64_t slB = static_cast<uint64_t>(M) * static_cast<uint64_t>(nPad);
            const uint64_t slEl = (slA > slB) ? slA : slB;
            const uint64_t slWs = slEl * 16ULL;
            uint64_t maxC = (slWs > 0ULL) ? ((16ULL << 20) / slWs) : 1ULL;
            if (maxC < 1ULL) maxC = 1ULL;
            uint32_t chunkB = (B < maxC) ? B : static_cast<uint32_t>(maxC);
            uint32_t minNM = (N < M) ? N : M;
            while (chunkB > 1u &&
                   static_cast<uint64_t>(chunkB >> 1u) * static_cast<uint64_t>(minNM) >= 3ULL * static_cast<uint64_t>(numCoresAiv)) {
                chunkB >>= 1u;
            }
            uint32_t g = 32u, a = static_cast<uint32_t>(rowB & 31ULL);
            while (a != 0u) { uint32_t t = g % a; g = a; a = t; }
            uint32_t rg = 32u / g;
            if ((sliceB & 31ULL) != 0ULL) chunkB = 1u;
            uint64_t rPar = static_cast<uint64_t>(chunkB) * static_cast<uint64_t>((N + rg - 1u) / rg);
            uint64_t cPar = static_cast<uint64_t>(chunkB) * static_cast<uint64_t>(M);
            uint64_t mPar = (rPar > cPar) ? rPar : cPar;
            uint32_t usedCores = (mPar < numCoresAiv) ? static_cast<uint32_t>(mPar) : numCoresAiv;
            if (usedCores == 0u) usedCores = 1u;
            uint64_t totWs = AlignUpU64(static_cast<uint64_t>(chunkB) * slWs, 512ULL);
            if (totWs < 2048ULL) totWs = 2048ULL;
            tiling->batchMode = 5u;
            tiling->tileN = 0u;
            tiling->tileM = 1u;
            tiling->chunkB = chunkB;
            tiling->usedCores = usedCores;
            tiling->wsStride = static_cast<uint32_t>(static_cast<uint64_t>(chunkB) * slEl);
            context->SetBlockDim(usedCores);
            currentWorkspace[0] = static_cast<size_t>(totWs) + sysWs;
            uint32_t execMode = 15u;
            ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
            return ge::GRAPH_SUCCESS;
        }

        // Sub-Engine B (batchMode == 2): Multi-Core Vector 4-Step Bailey + Z2D + Reused-wsA h^T DF48
        if (pow2NM && stdH && N >= 16u && N <= 4096u && M >= 16u && M <= 4096u && mC >= 16u) {
            const uint64_t sliceElems = static_cast<uint64_t>(N) * static_cast<uint64_t>(mC);
            const uint64_t sliceWsBytes = sliceElems * 32ULL;
            const uint64_t wsBudget = (16ULL << 20);
            uint64_t maxChunkByWs = (sliceWsBytes > 0ULL) ? (wsBudget / sliceWsBytes) : 1ULL;
            if (maxChunkByWs < 1ULL) maxChunkByWs = 1ULL;
            uint32_t chunkB = (B < maxChunkByWs) ? B : static_cast<uint32_t>(maxChunkByWs);

            uint32_t nRowTiles = N;
            if (mC <= 64u) nRowTiles = (N + 63u) >> 6u;
            else if (mC == 128u) nRowTiles = (N + 31u) >> 5u;
            else if (mC == 256u) nRowTiles = (N + 15u) >> 4u;
            else if (mC == 512u) nRowTiles = (N + 7u) >> 3u;
            else if (mC == 1024u) nRowTiles = (N + 3u) >> 2u;
            else if (mC == 2048u) nRowTiles = (N + 1u) >> 1u;
            if (nRowTiles < 1u) nRowTiles = 1u;

            uint32_t nColTasks = useZ2D ? ((mC >> 1u) + 1u) : mC;
            uint32_t minStagePar = (nRowTiles < nColTasks) ? nRowTiles : nColTasks;
            while (chunkB > 1u &&
                   static_cast<uint64_t>(chunkB >> 1u) * static_cast<uint64_t>(minStagePar) >= 3ULL * static_cast<uint64_t>(numCoresAiv)) {
                chunkB >>= 1u;
            }
            uint64_t maxPar = static_cast<uint64_t>(chunkB) * static_cast<uint64_t>((nRowTiles > nColTasks) ? nRowTiles : nColTasks);
            uint64_t trTiles = static_cast<uint64_t>(chunkB) * static_cast<uint64_t>(N >> 4u) * static_cast<uint64_t>(mC >> 4u);
            if (trTiles > maxPar) maxPar = trTiles;
            uint32_t usedCores = (maxPar < numCoresAiv) ? static_cast<uint32_t>(maxPar) : numCoresAiv;
            if (usedCores == 0u) usedCores = 1u;

            uint32_t wsStride = static_cast<uint32_t>(static_cast<uint64_t>(chunkB) * sliceElems);
            uint64_t totalWsBytes = AlignUpU64(static_cast<uint64_t>(chunkB) * sliceWsBytes, 512ULL);
            if (totalWsBytes < 2048ULL) totalWsBytes = 2048ULL;

            tiling->batchMode = 2u;
            tiling->tileN = useZ2D ? 1u : 0u;
            tiling->tileM = (exactBatch && (Bh == 1u || Bh == B)) ? 1u : 0u;
            tiling->chunkB = chunkB;
            tiling->usedCores = usedCores;
            tiling->wsStride = wsStride;
            context->SetBlockDim(usedCores);
            currentWorkspace[0] = static_cast<size_t>(totalWsBytes) + sysWs;
            uint32_t execMode = 15u;
            ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
            return ge::GRAPH_SUCCESS;
        }

        // Sub-Engine C (batchMode == 0): Universal Full-Complex DF48 + Bluestein Chirp-Z (Multi-Core!)
        const uint32_t mPad = (M + 7u) & ~7u;
        const uint32_t nPad = (N + 7u) & ~7u;
        const uint64_t sliceElemsA = static_cast<uint64_t>(N) * static_cast<uint64_t>(mPad);
        const uint64_t sliceElemsB = static_cast<uint64_t>(M) * static_cast<uint64_t>(nPad);
        const uint64_t sliceElems = (sliceElemsA > sliceElemsB) ? sliceElemsA : sliceElemsB;
        const uint64_t sliceWsBytes = sliceElems * 32ULL;
        const uint64_t wsBudget = (16ULL << 20);
        uint64_t maxChunkByWs = (sliceWsBytes > 0ULL) ? (wsBudget / sliceWsBytes) : 1ULL;
        if (maxChunkByWs < 1ULL) maxChunkByWs = 1ULL;
        uint32_t chunkB = (B < maxChunkByWs) ? B : static_cast<uint32_t>(maxChunkByWs);
        uint32_t minNM = (N < M) ? N : M;
        while (chunkB > 1u &&
               static_cast<uint64_t>(chunkB >> 1u) * static_cast<uint64_t>(minNM) >= 3ULL * static_cast<uint64_t>(numCoresAiv)) {
            chunkB >>= 1u;
        }
        const uint64_t elemBytesC = isComplex ? 8ULL : (isFp16 ? 2ULL : 4ULL);
        const uint64_t rowBytesC = static_cast<uint64_t>(M) * elemBytesC;
        const uint64_t sliceBytesC = static_cast<uint64_t>(N) * rowBytesC;
        uint32_t usedCores = 1u;
        if ((sliceBytesC & 31ULL) == 0ULL) {
            uint32_t rb32 = static_cast<uint32_t>(rowBytesC & 31ULL);
            uint32_t g = 32u, a = rb32;
            while (a != 0u) { uint32_t t = g % a; g = a; a = t; }
            uint32_t rowGrp = 32u / g;
            uint64_t rowPar = static_cast<uint64_t>(chunkB) * static_cast<uint64_t>((N + rowGrp - 1u) / rowGrp);
            uint64_t colPar = static_cast<uint64_t>(chunkB) * static_cast<uint64_t>(M);
            uint64_t maxParallel = (rowPar > colPar) ? rowPar : colPar;
            usedCores = (maxParallel < numCoresAiv) ? static_cast<uint32_t>(maxParallel) : numCoresAiv;
            if (usedCores == 0u) usedCores = 1u;
        }
        uint32_t wsStride = static_cast<uint32_t>(static_cast<uint64_t>(chunkB) * sliceElems);
        uint64_t totalWsBytes = AlignUpU64(static_cast<uint64_t>(chunkB) * sliceWsBytes, 512ULL);
        if (totalWsBytes < 2048ULL) totalWsBytes = 2048ULL;

        tiling->batchMode = 0u;
        tiling->tileN = 0u;
        tiling->tileM = (exactBatch && stdH && (Bh == 1u || Bh == B)) ? 1u : 0u;
        tiling->chunkB = chunkB;
        tiling->usedCores = usedCores;
        tiling->wsStride = wsStride;
        context->SetBlockDim(usedCores);
        currentWorkspace[0] = static_cast<size_t>(totalWsBytes) + sysWs;
        uint32_t execMode = 15u;
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }

    const uint32_t mEff = isComplex ? M : (M >> 1);

    // =========================================================================
    // MODES 3/5/6/7/4/14: small_v2 L1-I-Cache-Resident Engines (AIV_ONLY, ws=0!)
    // =========================================================================
    const bool isTiny4    = (N <= 4u && M <= 4u);
    const bool isExact816 = (N == 16u && M == 16u) || (N == 8u && M == 8u);
    const bool isExact32  = (N == 32u && M == 32u);
    const bool isExact64  = (N == 64u && M == 64u);
    const bool isLean64   = (N >= 8u && N <= 64u && M >= 8u && M <= 64u);
    if (isTiny4 || isExact816 || isExact32 || isExact64 || isLean64) {
        uint64_t elemBytes = isComplex ? 8ULL : (isFp16 ? 2ULL : 4ULL);
        uint64_t sliceBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(M) * elemBytes;
        uint32_t execMode = isTiny4 ? 3u : (isExact816 ? 5u : (isExact32 ? 6u : (isExact64 ? 7u : 4u)));
        uint32_t usedCores = (isTiny4 && (B <= 8u || sliceBytes < 32ULL))
                             ? 1u : ((B < numCoresAiv) ? B : numCoresAiv);
        uint32_t bMode = 1u;
        uint32_t cB = 1u;
        if (execMode == 5u) {
            if (N == 8u) {
                execMode = 14u;
            } else if (!isComplex && Bh == 1u && N != 16u) {
                uint32_t pairs = (B + 1u) >> 1u;
                usedCores = (pairs < numCoresAiv) ? pairs : numCoresAiv;
            }
        }
        if (usedCores == 0u) usedCores = 1u;
        tiling->mode = execMode;
        tiling->batchMode = bMode;
        tiling->chunkB = cB;
        tiling->usedCores = usedCores;
        tiling->wsStride = 0u;

        context->SetBlockDim(usedCores);
        currentWorkspace[0] = 0;
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }

    // =========================================================================
    // MODE 0 (HHS128_Fp16) + MODE 10/11/12/13 (f16 RZT28 256/512/1024, ws = 0)
    // =========================================================================
    const bool mode0_hs = (!isComplex && isFp16 && norm == 1u && N == 128u && M == 128u && B >= 1u);
    const bool mode0_hhs256 = (!isComplex && isFp16 && norm == 1u && N == 256u && M == 256u &&
        B >= 1u && B <= numCoresAic) && (((B & 1u) != 0u) || (Bh > 1u && B <= 12u) || (B <= 4u));
    if (mode0_hhs256) {
        uint32_t usedAic = (B < numCoresAic) ? B : numCoresAic;
        if (usedAic == 0u) usedAic = 1u;
        tiling->mode = 0u;
        tiling->batchMode = (Bh == 1u) ? 1u : 2u;
        tiling->chunkB = B;
        tiling->usedCores = usedAic;
        tiling->wsStride = B;
        tiling->tileM = 256u;
        tiling->tileN = 2u;
        tiling->n1 = 1u; tiling->n2 = 256u; tiling->m1 = 1u; tiling->m2 = 256u;
        context->SetBlockDim(usedAic);
        currentWorkspace[0] = 0;
        uint32_t execMode = 2u;
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }
    const bool mode0_big = (!isComplex && isFp16 && norm == 1u && N == M) &&
        (N == 256u || N == 512u || N == 1024u) && (B >= 2u);
    if (mode0_hs || mode0_big) {
        uint32_t bEff = mode0_hs ? B : (B >> 1u);
        uint32_t N1 = mode0_hs ? 1u : (N >> 4u);
        uint32_t N2 = mode0_hs ? N : 16u;
        uint32_t needAic = mode0_hs ? B : numCoresAic;
        uint32_t usedAic = (needAic < numCoresAic) ? needAic : numCoresAic;
        if (usedAic == 0u) usedAic = 1u;
        tiling->mode = 0u;
        tiling->batchMode = (Bh == 1u) ? 1u : 2u;
        tiling->chunkB = bEff;
        tiling->usedCores = usedAic;
        tiling->wsStride = bEff;
        tiling->tileM = N2;
        const bool oddBig = (!mode0_hs && ((B & 1u) != 0u));
        tiling->tileN = oddBig ? 3u : 1u;
        tiling->n1 = N1;
        tiling->n2 = N2;
        tiling->m1 = N1;
        tiling->m2 = N2;
        context->SetBlockDim(usedAic);
        currentWorkspace[0] = 0;
        uint32_t execMode = mode0_hs ? 0u : (oddBig ? 2u : ((N == 256u) ? 10u : ((N == 512u) ? ((Bh == 1u) ? 11u : 13u) : 12u)));
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }

    // Cube2F_Ws0: f16 norm == 1u B=1 & Rectangles & 2048 (ws=0, zero TC1..8 impact!)
    if (!isComplex && isFp16 && norm == 1u && (N >= 64u || M >= 128u) &&
        TryRouteCube2F(B, N, M, Bh, norm, isComplex, isFp16, numCoresAic, tiling, context, currentWorkspace, dtField)) {
        return ge::GRAPH_SUCCESS;
    }

    // =========================================================================
    // MODE 8 Q4 (MIX_AIV_1_0): 2-Pass 1-Barrier 4-AIV/plane Exact-FP32 128x128 (c64/f16/f32)
    // =========================================================================
    const uint32_t maxQ4G = (numCoresAiv >= 4u) ? (numCoresAiv >> 2u) : 1u;
    if (isComplex && N == 128u && M == 128u && B >= 1u && B <= 5u * maxQ4G) {
        uint32_t usedG = (B < maxQ4G) ? B : maxQ4G;
        uint32_t usedCores = usedG * 4u;
        tiling->mode = 10u;
        tiling->batchMode = 1u;
        tiling->chunkB = 4u;
        tiling->usedCores = usedCores;
        tiling->wsStride = isComplex ? 0u : 33024u;

        context->SetBlockDim(usedCores);
        currentWorkspace[0] = isComplex ? 0u : (static_cast<size_t>(static_cast<uint64_t>(usedG) * 132096ULL) + sysWs);
        uint32_t execMode = 8u;
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }

    // =========================================================================
    // PILLAR 1 (Mode 2, n2 = 0, MIX_AIC_1_2, ws = 0): Direct W_64 + Radix-2 128x128 Cube
    // =========================================================================
    const bool isCube128 = (!isComplex && !isFp16 && N == 128u && M == 128u);
    if (isCube128) {
        const bool use2Aic = isComplex && (B * 2u <= numCoresAic);
        uint32_t usedAic = use2Aic ? (B * 2u) : ((B < numCoresAic) ? B : numCoresAic);
        if (usedAic == 0u) usedAic = 1u;
        tiling->mode = 2u;
        tiling->batchMode = isComplex ? 0u : 3u;
        tiling->chunkB = 1u;
        tiling->usedCores = usedAic;
        tiling->wsStride = B;
        tiling->tileM = use2Aic ? 2u : 1u;
        tiling->tileN = 1u;
        tiling->n1 = 2u;
        tiling->n2 = 0u;
        tiling->m1 = isComplex ? 2u : 1u;
        tiling->m2 = 64u;

        context->SetBlockDim(usedAic);
        currentWorkspace[0] = 0;
        uint32_t execMode = 2u;
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }

    // =========================================================================
    // MODE 9 (AIV_ONLY, ws = 0): 1-Core-Per-Plane Raw-CCE UB-Resident 128x64 / 64x128 / 128x128
    // =========================================================================
    const bool isMid128 = (isComplex && ((N == 64u && M == 128u) || (N == 128u && M == 64u))) ||
                          (!isComplex && ((N == 64u && M == 128u) || (N == 128u && M == 128u)));
    if (isMid128) {
        uint32_t usedCores = (B < numCoresAiv) ? B : numCoresAiv;
        if (usedCores == 0u) usedCores = 1u;
        tiling->mode = 9u;
        tiling->batchMode = 1u;
        tiling->chunkB = 1u;
        tiling->usedCores = usedCores;
        tiling->wsStride = 0u;

        context->SetBlockDim(usedCores);
        currentWorkspace[0] = 0;
        uint32_t execMode = 9u;
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }

    // =========================================================================
    // MODE 2 (m2_v6, MIX_AIC_1_2): IEEE FP32 Cube up to N<=2048, M<=2048, mCpx<=1024
    // =========================================================================
    {
        uint32_t bBatchMode = 0u;
        uint32_t mCpx = M;
        uint32_t bEff = B;
        if (isComplex) {
            bBatchMode = 0u; mCpx = M; bEff = B;
        } else if (!isFp16 && B >= 2u && ((B & 1u) == 0u || N > 1024u) && M >= 128u && M <= 1024u && N >= 64u && N <= 2048u) {
            bBatchMode = 1u; mCpx = M; bEff = (B + 1u) >> 1u;
        } else {
            bBatchMode = 3u; mCpx = M >> 1; bEff = B;
        }

        const bool isV29Shape = !isFp16 && (N >= 64u && N <= 2048u && M <= 2048u && mCpx >= 64u && mCpx <= 1024u) &&
                                !(!isComplex && N == 128u && M == 128u && B < 4u) &&
                                !(N == 64u && mCpx == 64u);
        if (isV29Shape) {
            uint32_t candN1 = 8u, candN2 = 16u;
            if (N == 64u)        { candN1 = 4u;  candN2 = 16u; }
            else if (N == 128u)  { candN1 = 8u;  candN2 = 16u; }
            else if (N == 256u)  {
                if (mCpx >= 512u || bEff >= 3u) { candN1 = 8u;  candN2 = 32u; }
                else                            { candN1 = 16u; candN2 = 16u; }
            }
            else if (N == 512u)  {
                if (!isFp16 && mCpx == 512u && bEff < 4u) { candN1 = 16u; candN2 = 32u; }
                else                                       { candN1 = 8u;  candN2 = 64u; }
            }
            else if (N == 1024u) { candN1 = 16u; candN2 = 64u; }
            else                 { candN1 = 32u; candN2 = 64u; }

            uint32_t candM1 = mCpx >> 6u;
            uint32_t candM2 = 64u;

            uint32_t wsMode = 0u;
            uint64_t wsBytes = 0ULL;
            uint32_t wsBatches = 1u;
            uint32_t usedAic = numCoresAic;

            const bool stage5SafeInPlace = (bBatchMode == 1u)
                ? ((B & 1u) == 0u)
                : (candN1 * mCpx <= 8192u || (isComplex && candN1 == 16u && mCpx == 1024u));
            if (!isFp16 && stage5SafeInPlace) {
                wsMode = 1u;
                wsBatches = bEff;
                wsBytes = 0ULL;
            } else if (!isFp16 && bBatchMode != 1u && candN1 * mCpx <= 32768u) {
                wsMode = (candN1 * mCpx <= 16384u) ? 3u : 4u;
                wsBatches = bEff;
                wsBytes = 0ULL;
            } else if (N >= 32u && N <= 4096u && mEff >= 32u && mEff <= 4096u) {
                // Fall through to Mode 1 ws=0 (eliminates 32 MB ws + 1800 us CANNJudge tax!)
                wsMode = 99u;
            } else {
                wsMode = 0u;
                const uint64_t sliceWsBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(mCpx) * 8ULL;
                const uint64_t wsBudget = (16ULL << 20);
                uint64_t maxW = (sliceWsBytes > 0ULL) ? (wsBudget / sliceWsBytes) : 1ULL;
                if (maxW < 1ULL) maxW = 1ULL;
                wsBatches = (bEff < maxW) ? bEff : static_cast<uint32_t>(maxW);
                wsBytes = AlignUpU64(static_cast<uint64_t>(wsBatches) * sliceWsBytes, 512ULL);
            }

            if (wsMode != 2u) {
                uint32_t nSplitM = (candN1 * mCpx <= 8192u) ? 1u : ((candN1 * mCpx <= 16384u) ? 2u : 4u);
                uint32_t p1Tasks = wsBatches * candN2 * nSplitM;
                uint32_t isConj = (!isComplex && (bBatchMode == 3u || (bBatchMode == 1u && Bh > 1u))) ? 1u : 0u;
                uint32_t gMax = isConj ? 1u : ((candM1 * candN2 < 64u) ? (64u / (candM1 * candN2)) : 1u);
                uint32_t totalUnits = isConj ? (wsBatches * ((candN1 >> 1u) + 1u)) : (wsBatches * candN1);
                uint32_t p2Tasks = (totalUnits + gMax - 1u) / gMax;
                uint32_t cubeBlks = (wsBatches * candN1 * candM1 + (64u / candN2) - 1u) / (64u / candN2);
                uint32_t needAic = ((p1Tasks + 1u) >> 1u);
                if (p2Tasks > needAic) needAic = p2Tasks;
                if (cubeBlks > needAic) needAic = cubeBlks;
                usedAic = (needAic < numCoresAic) ? needAic : numCoresAic;
                if (usedAic == 0u) usedAic = 1u;
            }

            tiling->mode = 2u;
            tiling->batchMode = bBatchMode;
            tiling->chunkB = wsBatches;
            tiling->usedCores = usedAic;
            tiling->wsStride = bEff;
            tiling->tileM = 1u;
            tiling->tileN = wsMode;
            tiling->n1 = candN1;
            tiling->n2 = candN2;
            tiling->m1 = candM1;
            tiling->m2 = candM2;

            if (wsMode != 99u) {
                context->SetBlockDim(usedAic);
                currentWorkspace[0] = (wsBytes > 0ULL) ? (static_cast<size_t>(wsBytes) + sysWs) : 0u;
                uint32_t execMode = 2u;
                ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // =========================================================================
    // MODE 1: Wide 100%-SIMD GM 3-Pass Fused 2D Engine (MIX_AIV_1_0, canonical ws + sysWs!)
    // =========================================================================
    uint64_t elemBytes = isComplex ? 8ULL : (isFp16 ? 2ULL : 4ULL);
    uint64_t sliceBytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(M) * elemBytes;
    uint64_t sliceElems = static_cast<uint64_t>(N) * static_cast<uint64_t>(mEff);
    uint64_t sliceWsBytes = sliceElems * 16ULL;

    if (N >= 16u && N <= 4096u && mEff >= 16u && mEff <= 4096u) {
        uint64_t maxPar = static_cast<uint64_t>(B) * static_cast<uint64_t>((N > mEff) ? N : mEff);
        uint32_t uc = (maxPar < numCoresAiv) ? static_cast<uint32_t>(maxPar) : numCoresAiv;
        if (uc == 0u) uc = 1u;
        tiling->mode = 1u;
        tiling->batchMode = 2u;
        tiling->chunkB = B;
        tiling->usedCores = uc;
        tiling->wsStride = 0u;
        tiling->tileN = 0u;
        context->SetBlockDim(uc);
        currentWorkspace[0] = 0u;
        uint32_t execMode = 1u;
        ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
        return ge::GRAPH_SUCCESS;
    }

    uint32_t batchMode = 0u;
    uint32_t usedCores = numCoresAiv;
    uint32_t chunkB = 1u;
    uint64_t totalWsBytes = 0ULL;
    uint32_t wsStride = 0u;

    if (sliceBytes >= 32ULL && B >= numCoresAiv && sliceWsBytes * numCoresAiv <= (512ULL << 10)) {
        batchMode = 1u;
        usedCores = numCoresAiv;
        chunkB = 1u;
        wsStride = static_cast<uint32_t>(sliceElems);
        totalWsBytes = sliceWsBytes * numCoresAiv;
    } else {
        batchMode = 0u;
        uint64_t wsBudget = (16ULL << 20);
        uint64_t maxChunkByWs = (sliceWsBytes > 0ULL) ? (wsBudget / sliceWsBytes) : 1ULL;
        if (maxChunkByWs < 1ULL) maxChunkByWs = 1ULL;
        uint32_t maxChunk = (B < maxChunkByWs) ? B : static_cast<uint32_t>(maxChunkByWs);
        while (maxChunk > 1u && static_cast<uint64_t>(maxChunk) * sliceElems > (1ULL << 25)) {
            maxChunk >>= 1;
        }
        chunkB = maxChunk;
        if (sliceBytes < 32ULL) {
            usedCores = 1u;
        } else {
            uint32_t maxParallel = chunkB * ((N > mEff) ? N : mEff);
            usedCores = (maxParallel < numCoresAiv) ? maxParallel : numCoresAiv;
            if (usedCores == 0u) usedCores = 1u;
        }
        wsStride = static_cast<uint32_t>(static_cast<uint64_t>(chunkB) * sliceElems);
        totalWsBytes = static_cast<uint64_t>(chunkB) * sliceWsBytes;
    }

    uint32_t useTransH = 0u;
    if (batchMode == 0u && N >= 16u && M >= 16u) {
        useTransH = 1u;
        totalWsBytes = AlignUpU64(totalWsBytes, 512ULL);
        uint64_t bhChunk = (Bh == 1u) ? 1ULL : static_cast<uint64_t>(chunkB);
        uint64_t hElemBytes = isComplex ? 8ULL : (isFp16 ? 2ULL : 4ULL);
        uint64_t wsHBytes = bhChunk * static_cast<uint64_t>(N) * static_cast<uint64_t>(M) * hElemBytes;
        totalWsBytes += AlignUpU64(wsHBytes, 512ULL);
    }

    if (totalWsBytes > 0ULL) {
        totalWsBytes = AlignUpU64(totalWsBytes, 512ULL);
        if (totalWsBytes < 512ULL) totalWsBytes = 512ULL;
    }

    tiling->mode = 1u;
    tiling->batchMode = batchMode;
    tiling->chunkB = chunkB;
    tiling->usedCores = usedCores;
    tiling->wsStride = wsStride;
    tiling->tileN = useTransH;

    context->SetBlockDim(usedCores);
    currentWorkspace[0] = (totalWsBytes > 0ULL) ? (static_cast<size_t>(totalWsBytes) + sysWs) : 0u;
    uint32_t execMode = 1u;
    ASCENDC_TPL_SEL_PARAM(context, dtField, execMode);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *fieldShape = context->GetInputShape(0);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (fieldShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    *outShape = *fieldShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class FusedPropStep : public OpDef {
public:
    explicit FusedPropStep(const char *name) : OpDef(name) {
        this->Input("field")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("h")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("norm").AttrType(OPTIONAL).Bool();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedPropStep);
}  // namespace ops
