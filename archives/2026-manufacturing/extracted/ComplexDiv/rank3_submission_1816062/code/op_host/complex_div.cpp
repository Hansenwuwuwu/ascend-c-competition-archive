#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"

#include "../op_kernel/complex_div_tiling.h"
#include "../op_kernel/tiling_key_complex_div.h"

namespace optiling {

static inline uint32_t GcdPow2(uint32_t val, uint32_t pow2) {
    uint32_t g = pow2;
    while ((val & 1U) == 0U && g > 1U) {
        val >>= 1U;
        g >>= 1U;
    }
    return pow2 / g;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *aShape = context->GetInputShape(0);
    const auto *bShape = context->GetInputShape(1);
    const auto *outShape = context->GetOutputShape(0);
    const auto *aTensor = context->GetRequiredInputTensor(0);
    const auto *bTensor = context->GetRequiredInputTensor(1);
    if (aShape == nullptr || bShape == nullptr || outShape == nullptr ||
        aTensor == nullptr || bTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &a = aShape->GetOriginShape();
    const auto &b = bShape->GetOriginShape();
    const size_t aDim = a.GetDimNum();
    const size_t bDim = b.GetDimNum();
    if (aDim == 0U || aDim > 2U || bDim == 0U || bDim > 2U ||
        aTensor->GetDataType() != bTensor->GetDataType()) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t aR = (aDim == 2U) ? static_cast<uint32_t>(a.GetDim(0)) : 1U;
    const uint32_t aC = static_cast<uint32_t>(a.GetDim(aDim - 1U));
    const uint32_t bR = (bDim == 2U) ? static_cast<uint32_t>(b.GetDim(0)) : 1U;
    const uint32_t bC = static_cast<uint32_t>(b.GetDim(bDim - 1U));
    if ((aR != bR && aR != 1U && bR != 1U) || (aC != bC && aC != 1U && bC != 1U)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t rows = std::max(aR, bR);
    const uint32_t cols = std::max(aC, bC);

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;

    const ge::DataType dtype = aTensor->GetDataType();

    auto *tiling = context->GetTilingData<ComplexDivTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *rawTil = context->GetRawTilingData();

    const uint64_t elements = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const uint32_t eb = (dtype == ge::DT_FLOAT16) ? 2U : ((dtype == ge::DT_FLOAT) ? 4U : 8U);

    // Exact broadcast classification (handles [N,1]/[N,1], [1,M]/[1,M], [1,1] cleanly as LINEAR!)
    const bool aSc = (aR == 1U && aC == 1U);
    const bool bSc = (bR == 1U && bC == 1U);
    const bool aFull = (aR == rows && aC == cols);
    const bool bFull = (bR == rows && bC == cols);
    const bool aLinear = aSc || aFull;
    const bool bLinear = bSc || bFull;

    uint8_t route = CD_ROUTE_LINEAR;
    if (aLinear && bLinear) {
        route = CD_ROUTE_LINEAR;
    } else if (aC == cols && bC == cols) {
        route = CD_ROUTE_ROW_BCAST;
    } else {
        route = CD_ROUTE_COL_BCAST;
    }

    const uint8_t aRowF = (aR == rows && !aSc) ? 1U : 0U;
    const uint8_t aColF = (aC == cols && !aSc) ? 1U : 0U;
    const uint8_t bRowF = (bR == rows && !bSc) ? 1U : 0U;
    const uint8_t bColF = (bC == cols && !bSc) ? 1U : 0U;

    // Genuine shape-class fast paths across ALL 3 dtypes (FP16 / FP32 / C64):
    //   All pack 1 single 64-bit word at offset +0 (SetDataSize(8U) — ZERO 32B/1280B H2D copy!),
    //   Cycle-0 MTE2 BEFORE tiling/InitSocState, ZERO device divisions, 100% LEAF!
    if (dtype == ge::DT_FLOAT16) {
        if (aSc && !bSc && elements <= 128ULL) {
            tiling->elements = elements;
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_SCALARA_FP16);
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_COL_BCAST && aFull && !bFull && bColF == 0U && rows <= 16U && elements <= 128ULL) {
            const uint32_t cnt = static_cast<uint32_t>(elements);
            tiling->elements = static_cast<uint64_t>(rows | (cols << 8U) | (cnt << 16U));
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_COL_FP16);
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && aFull && bRowF == 0U && cols == 512U && rows >= 256U && rows <= 1024U) {
            const uint64_t baseR = rows / 20ULL;
            const uint64_t remR  = rows - baseR * 20ULL;
            tiling->elements = static_cast<uint64_t>(rows) | (baseR << 16U) | (remR << 32U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_ROW512_FP16);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_COL_BCAST && !aFull && !bFull && aRowF == 0U && bColF == 0U && cols == 1024U &&
            rows >= 512U && rows <= 2048U) {
            const uint64_t remTot = rows - 500ULL;
            const uint64_t baseS  = remTot / 20ULL;
            const uint64_t remS   = remTot - baseS * 20ULL;
            tiling->elements = static_cast<uint64_t>(rows) | (baseS << 16U) | (remS << 32U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_OUTER1K_FP16);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && aFull && bRowF == 0U && cols == 2048U &&
            (rows & 3U) == 0U && rows >= 1024U && rows <= 8192U) {
            // Cycle-0 prefix [0..480) (4 groups x 4 waves x 30 rows) + suffix [480..rows) (4 groups x gRows)
            const uint64_t gRows  = (rows - 480ULL) >> 2U;
            const uint64_t sufFW  = gRows / 30ULL; // >= 4 always for rows >= 1024
            const uint64_t sufRem = gRows - sufFW * 30ULL;
            const uint64_t byp    = (rows > 4096U) ? 1ULL : 0ULL; // > 64 MiB total IO (rows=8192 -> 64MB? 8192*2048*2*2=64MB)
            tiling->elements = gRows | (sufFW << 16U) | (sufRem << 32U) | (byp << 40U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_ROW2K_FP16);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && bFull && aRowF == 0U && cols == 4096U &&
            (rows & 3U) == 0U && rows >= 2048U && rows <= 16384U) {
            // Exact multiple-of-12 steady waves: fullW_12 = 8 + steady * 12 (for rows=4096: gRows=1024, steady=5, remR=4!)
            const uint64_t gRows  = rows >> 2U;
            const uint64_t rawFW  = gRows / 15ULL;
            const uint64_t steady = (rawFW >= 8ULL) ? ((rawFW - 8ULL) / 12ULL) : 0ULL;
            const uint64_t fullW  = 8ULL + steady * 12ULL;
            const uint64_t remR   = gRows - fullW * 15ULL;
            const uint64_t byp    = (rows > 4096U) ? 1ULL : 0ULL; // > 64 MiB total IO
            tiling->elements = gRows | (fullW << 16U) | (remR << 32U) | (steady << 44U) | (byp << 60U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_INVROW4K_FP16);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
    } else if (dtype == ge::DT_FLOAT) {
        if (aSc && !bSc && elements <= 128ULL) {
            tiling->elements = elements;
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_SCALARA_FP32);
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_COL_BCAST && aFull && !bFull && bColF == 0U && rows <= 16U && elements <= 128ULL) {
            const uint32_t cnt = static_cast<uint32_t>(elements);
            tiling->elements = static_cast<uint64_t>(rows | (cols << 8U) | (cnt << 16U));
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_COL_FP32);
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && aFull && bRowF == 0U && cols == 512U && rows >= 256U && rows <= 1024U) {
            const uint64_t baseR = rows / 20ULL;
            const uint64_t remR  = rows - baseR * 20ULL;
            tiling->elements = static_cast<uint64_t>(rows) | (baseR << 16U) | (remR << 32U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_ROW512_FP32);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_COL_BCAST && !aFull && !bFull && aRowF == 0U && bColF == 0U && cols == 1024U &&
            rows >= 512U && rows <= 2048U) {
            const uint64_t remTot = rows - 500ULL;
            const uint64_t baseS  = remTot / 20ULL;
            const uint64_t remS   = remTot - baseS * 20ULL;
            tiling->elements = static_cast<uint64_t>(rows) | (baseS << 16U) | (remS << 32U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_OUTER1K_FP32);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && aFull && bRowF == 0U && cols == 2048U &&
            rows >= 1024U && rows <= 4096U) {
            const uint64_t baseR = rows / 20ULL;
            const uint64_t remR  = rows - baseR * 20ULL;
            tiling->elements = baseR | (remR << 16U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_ROW2K_FP32);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && bFull && aRowF == 0U && cols == 4096U &&
            (rows & 3U) == 0U && rows >= 2048U && rows <= 8192U) {
            const uint64_t gRows = rows >> 2U;
            const uint64_t fullW = gRows / 5ULL;  // 1 row/core/wave x 5 cores = 5 rows/grp/wave (16KB bursts!)
            const uint64_t remR  = gRows - fullW * 5ULL;
            const uint64_t byp   = (rows > 2048U) ? 1ULL : 0ULL; // 4096x4096 fp32 = 128 MiB > 64 MiB -> BYPASS_R=1!
            tiling->elements = gRows | (fullW << 16U) | (remR << 32U) | (byp << 40U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_INVROW4K_FP32);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
    } else {
        if (aSc && !bSc && elements <= 64ULL) {
            tiling->elements = elements;
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_SCALARA_C64);
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_COL_BCAST && aFull && !bFull && bColF == 0U && rows <= 16U && elements <= 64ULL) {
            const uint32_t cnt = static_cast<uint32_t>(elements);
            tiling->elements = static_cast<uint64_t>(rows | (cols << 8U) | (cnt << 16U));
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_COL_C64);
            context->SetBlockDim(1U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && aFull && bRowF == 0U && cols == 512U && rows >= 256U && rows <= 1024U) {
            const uint64_t baseR = rows / 20ULL;
            const uint64_t remR  = rows - baseR * 20ULL;
            tiling->elements = static_cast<uint64_t>(rows) | (baseR << 16U) | (remR << 32U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_ROW512_C64);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_COL_BCAST && !aFull && !bFull && aRowF == 0U && bColF == 0U && cols == 1024U &&
            rows >= 512U && rows <= 2048U) {
            const uint64_t baseR = rows / 20ULL;
            const uint64_t remR  = rows - baseR * 20ULL;
            tiling->elements = static_cast<uint64_t>(rows) | (baseR << 16U) | (remR << 32U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_OUTER1K_C64);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
        if (route == CD_ROUTE_ROW_BCAST && aFull && bRowF == 0U && cols == 2048U &&
            rows >= 1024U && rows <= 4096U) {
            const uint64_t baseR = rows / 20ULL;
            const uint64_t remR  = rows - baseR * 20ULL;
            const uint64_t byp   = (rows > 2048U) ? 1ULL : 0ULL; // > 64 MiB -> BYPASS_R=1!
            tiling->elements = baseR | (remR << 16U) | (byp << 32U);
            rawTil->SetDataSize(8U);
            ASCENDC_TPL_SEL_PARAM(context, CD_PATH_FAST_ROW2K_C64);
            context->SetBlockDim(20U);
            return ge::GRAPH_SUCCESS;
        }
    }

    const double bytesA = static_cast<double>(aR) * static_cast<double>(aC) * eb;
    const double bytesB = static_cast<double>(bR) * static_cast<double>(bC) * eb;
    const double bytesO = static_cast<double>(elements) * eb;
    const double totalIoBytes = bytesA + bytesB + bytesO;

    const uint32_t colUnit = 512U / eb; // 256 fp16, 128 fp32, 64 c64 (512B-aligned!)
    const uint64_t colGroups = (static_cast<uint64_t>(cols) + colUnit - 1ULL) / colUnit;

    bool splitCol = false;
    bool useNarrowPath = false;
    bool flatAlignedCol = false;
    bool flatAlignedRow = false;
    uint32_t wgUnit = 1U;
    uint64_t totalGroups = 1ULL;

    const uint32_t maxC = (dtype == ge::DT_COMPLEX64) ? 2048U : ((dtype == ge::DT_FLOAT) ? 8192U : 16384U);
    const uint32_t rowBytes = cols * eb;

    if (route == CD_ROUTE_LINEAR) {
        wgUnit = colUnit;
        totalGroups = (elements + wgUnit - 1ULL) / wgUnit;
    } else if ((rows < 40U && colGroups > static_cast<uint64_t>(rows) && colGroups >= 2ULL) ||
               (cols > maxC && colGroups >= 40ULL && (rows < 128U || (!aFull && !bFull && rows <= 512U)))) {
        splitCol = true;
        wgUnit = colUnit;
        totalGroups = colGroups;
    } else {
        uint32_t rowAlign = 1U;
        if (dtype == ge::DT_COMPLEX64) {
            if (cols <= 255U && (cols & 63U) != 0U) {
                rowAlign = 4U / GcdPow2(cols, 4U);
                const uint32_t minRows = (cols > 128U) ? 256U : 64U;
                if (rows >= rowAlign * 8U && rows >= minRows) {
                    useNarrowPath = true;
                }
            } else if (route == CD_ROUTE_COL_BCAST && (aFull || bFull) && (cols & 63U) != 0U && cols > 255U) {
                rowAlign = 4U / GcdPow2(cols, 4U);
                if (rows >= rowAlign * 60U) {
                    flatAlignedCol = true;
                }
            }
        } else {
            const uint32_t qElems = 32U / eb;
            const uint32_t flatMaxE = (dtype == ge::DT_FLOAT16) ? 10240U : 5120U;
            const uint32_t flatRowMaxE = (dtype == ge::DT_FLOAT16) ? 16896U : 8448U;
            const uint32_t flatRowMaxC = (dtype == ge::DT_FLOAT16) ? 4096U : 2048U;
            if ((rowBytes & 31U) != 0U) {
                rowAlign = qElems / GcdPow2(cols, qElems);
                const bool fitsSlot = (cols <= 1024U) && (rowAlign * cols <= flatMaxE) &&
                                      (route == CD_ROUTE_ROW_BCAST || qElems * cols <= flatMaxE);
                if (fitsSlot && rows >= rowAlign * 8U && rows >= 256U) {
                    useNarrowPath = true;
                } else if (route == CD_ROUTE_ROW_BCAST && cols <= flatRowMaxC &&
                           rowAlign * cols <= flatRowMaxE && rows >= rowAlign * 60U) {
                    flatAlignedRow = true;
                } else if (route == CD_ROUTE_COL_BCAST && (aFull || bFull) && cols >= 128U && rows >= rowAlign * 60U) {
                    // Require >= 60 aligned groups so core imbalance stays <= 16% (fixes f16/f32_333x777_col 2x cliff!)
                    flatAlignedCol = true;
                }
            }
        }
        if ((useNarrowPath || flatAlignedCol || flatAlignedRow) && rowAlign > 1U) {
            wgUnit = rowAlign;
            totalGroups = (static_cast<uint64_t>(rows) + wgUnit - 1ULL) / wgUnit;
        } else {
            wgUnit = 1U;
            totalGroups = static_cast<uint64_t>(rows);
        }
    }

    uint8_t flags = CD_FLAG_NONE;
    if (splitCol) {
        flags |= CD_FLAG_SPLIT_COL;
    }
    const bool safeL2BypassR = (route == CD_ROUTE_LINEAR) || useNarrowPath || flatAlignedCol || flatAlignedRow || splitCol ||
                               ((rowBytes & 63U) == 0U && rowBytes >= 256U);
    const double readFullBytes = (aFull ? bytesA : 0.0) + (bFull ? bytesB : 0.0);
    if (safeL2BypassR && totalIoBytes > 64.0 * 1024.0 * 1024.0 && readFullBytes >= 8.0 * 1024.0 * 1024.0) {
        flags |= CD_FLAG_L2_BYPASS_R;
    }

    const uint8_t mask = (aRowF ? CD_MASK_AROW : 0U) | (bRowF ? CD_MASK_BROW : 0U) |
                         (aColF ? CD_MASK_ACOL : 0U) | (bColF ? CD_MASK_BCOL : 0U) |
                         (aSc   ? CD_MASK_ASC  : 0U) | (bSc   ? CD_MASK_BSC  : 0U);

    ComplexDivTilingData base{};
    base.elements = elements;
    base.rows = rows;
    base.cols = cols;
    base.wgUnit = wgUnit;
    base.baseG = static_cast<uint32_t>(totalGroups);
    base.remG = 0U;
    base.route = route;
    base.flags = flags;
    base.mask = mask;
    base.reserved = 0U;

    // 1-core micro fast paths
    const uint32_t pad4C = (cols + 3U) & ~3U;
    if (dtype == ge::DT_COMPLEX64 && elements <= 256ULL &&
        (route == CD_ROUTE_LINEAR || rows <= 32U || (aFull && !bFull && bColF == 0U && rows * pad4C <= 512U))) {
        *tiling = base;
        rawTil->SetDataSize(32U);
        ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_C64);
        context->SetBlockDim(1U);
        return ge::GRAPH_SUCCESS;
    }
    if (dtype == ge::DT_FLOAT16 && elements <= 2048ULL &&
        (route == CD_ROUTE_LINEAR || (rows <= 32U && elements <= 1024ULL))) {
        *tiling = base;
        rawTil->SetDataSize(32U);
        ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_FP16);
        context->SetBlockDim(1U);
        return ge::GRAPH_SUCCESS;
    }
    if (dtype == ge::DT_FLOAT && elements <= 1024ULL && (route == CD_ROUTE_LINEAR || rows <= 128U)) {
        *tiling = base;
        rawTil->SetDataSize(32U);
        ASCENDC_TPL_SEL_PARAM(context, CD_PATH_MICRO_FP32);
        context->SetBlockDim(1U);
        return ge::GRAPH_SUCCESS;
    }

    // Two-step fresh-H2D Clean-L2 cost model with measured C64 PIPE_V/MTE2 overlap contention
    const double l2Cap = 64.0 * 1024.0 * 1024.0;
    const double cleanHbmBytes = bytesA + bytesB + std::max(0.0, bytesO - l2Cap);
    const double cleanDmaUs = std::max(cleanHbmBytes / 820000.0, totalIoBytes / 2400000.0);

    const bool divBcast = (bSc || bRowF == 0U || bColF == 0U);
    const bool hasColBcast = (route == CD_ROUTE_COL_BCAST && (aColF == 0U || bColF == 0U));
    const bool narrowGather = (useNarrowPath && hasColBcast);
    const bool narrowNonMul4 = (narrowGather && dtype == ge::DT_COMPLEX64 && (cols & 3U) != 0U);
    const bool isOuter = (route == CD_ROUTE_COL_BCAST && !aFull && !bFull);
    const bool unaligned2D = (route != CD_ROUTE_LINEAR && !useNarrowPath && !flatAlignedCol && (rowBytes & 31U) != 0U);
    const bool c64ColNarrow128 = (dtype == ge::DT_COMPLEX64 && route == CD_ROUTE_COL_BCAST && hasColBcast && cols <= 128U && !isOuter);
    const double costPerElem = (dtype == ge::DT_COMPLEX64)
        ? (narrowNonMul4 ? (bFull ? 0.000720 : ((cols <= 16U) ? 0.000600 : 0.000380))
           : (narrowGather ? (bFull ? 0.000500 : 0.000280)
              : (isOuter ? 0.000080
                 : (unaligned2D ? (divBcast ? 0.000130 : 0.000320)
                    : (c64ColNarrow128 ? (bFull ? 0.000220 : 0.000140)
                       : (divBcast ? 0.000110
                          : (aSc ? 0.000235
                             : ((bFull && !aFull) ? 0.000240 : 0.000235))))))))
        : ((dtype == ge::DT_FLOAT)
            ? (narrowGather ? 0.000090 : (divBcast ? 0.000018 : 0.000022))
            : (narrowGather ? 0.000070 : (divBcast ? 0.000016 : 0.000020)));

    auto CoreElems = [&](uint32_t p) -> double {
        const uint64_t gPerCore = (totalGroups + p - 1ULL) / p;
        if (route == CD_ROUTE_LINEAR) {
            return static_cast<double>(gPerCore * wgUnit);
        }
        if (splitCol) {
            return static_cast<double>(gPerCore * wgUnit) * static_cast<double>(rows);
        }
        return static_cast<double>(gPerCore * wgUnit) * static_cast<double>(cols);
    };

    uint32_t cands20[9] = {1U, 2U, 4U, 8U, 10U, 12U, 16U, 20U, 1U};
    uint32_t nCands20 = 8U;
    if (totalGroups > 1ULL && totalGroups < 20ULL) {
        cands20[nCands20++] = static_cast<uint32_t>(totalGroups);
    }

    uint32_t bestP = 1U;
    double bestUs = 1e30;
    for (uint32_t ci = 0U; ci < nCands20; ++ci) {
        const uint32_t p = cands20[ci];
        if (p > 1U && totalGroups < p) continue;
        const double launchUs = (p == 1U) ? 1.00
                              : (p <= 4U) ? (1.10 + 0.025 * p)
                                          : (1.25 + 0.015 * p);
        const double dmaUs = cleanDmaUs * (20.0 / static_cast<double>(p));
        const double workUs = std::max(CoreElems(p) * costPerElem, dmaUs);
        if (launchUs + workUs < bestUs) {
            bestUs = launchUs + workUs;
            bestP = p;
        }
    }

    bool useAiv40 = false;
    const bool hasAivPath = useNarrowPath || (route == CD_ROUTE_COL_BCAST) ||
                            (dtype == ge::DT_COMPLEX64 && (route == CD_ROUTE_ROW_BCAST ||
                                                           (route == CD_ROUTE_LINEAR && !bSc)));
    if (hasAivPath && bestP >= 16U && totalGroups > 20ULL) {
        const uint32_t p40 = (totalGroups < 40ULL) ? static_cast<uint32_t>(totalGroups) : 40U;
        const bool outerBig40 = isOuter && (bytesO >= 48.0 * 1024.0 * 1024.0);
        const double scaleP = 20.0 / static_cast<double>(bestP);
        const double vCur = CoreElems(bestP) * costPerElem;
        const double v40  = CoreElems(p40)   * costPerElem;
        const double dCur = cleanDmaUs * scaleP;
        const double d40  = cleanDmaUs;
        // Model 2-buf C64 PIPE_V/PIPE_S contention when V approaches DMA (proven on H10 c64_4k_irow & c64_scaA_4k!)
        const double workCur = (dtype == ge::DT_COMPLEX64 && vCur > 0.60 * dCur)
                             ? std::max(vCur, dCur + 0.16 * (vCur - 0.50 * dCur))
                             : std::max(vCur, dCur);
        const double work40  = (dtype == ge::DT_COMPLEX64 && v40 > 0.60 * d40)
                             ? std::max(v40, d40 + 0.16 * (v40 - 0.50 * d40))
                             : std::max(v40, d40);
        if (outerBig40 || (workCur - work40 > 10.5)) {
            bestP = p40;
            useAiv40 = true;
        }
    }

    uint32_t path = 0U;
    if (useNarrowPath) {
        if (useAiv40) {
            path = (dtype == ge::DT_FLOAT16) ? CD_PATH_NARROW_FP16_AIV
                 : ((dtype == ge::DT_FLOAT) ? CD_PATH_NARROW_FP32_AIV : CD_PATH_NARROW_C64_AIV);
        } else {
            path = (dtype == ge::DT_FLOAT16) ? CD_PATH_NARROW_FP16
                 : ((dtype == ge::DT_FLOAT) ? CD_PATH_NARROW_FP32 : CD_PATH_NARROW_C64);
        }
    } else if (dtype == ge::DT_FLOAT16) {
        path = (route == CD_ROUTE_LINEAR) ? CD_PATH_GEN_FP16_LIN
             : ((route == CD_ROUTE_ROW_BCAST) ? CD_PATH_GEN_FP16_ROW
                : (useAiv40 ? CD_PATH_GEN_FP16_COL_AIV : CD_PATH_GEN_FP16_COL));
    } else if (dtype == ge::DT_FLOAT) {
        path = (route == CD_ROUTE_LINEAR) ? CD_PATH_GEN_FP32_LIN
             : ((route == CD_ROUTE_ROW_BCAST) ? CD_PATH_GEN_FP32_ROW
                : (useAiv40 ? CD_PATH_GEN_FP32_COL_AIV : CD_PATH_GEN_FP32_COL));
    } else {
        path = (route == CD_ROUTE_LINEAR) ? (useAiv40 ? CD_PATH_GEN_C64_LIN_AIV : CD_PATH_GEN_C64_LIN)
             : ((route == CD_ROUTE_ROW_BCAST) ? (useAiv40 ? CD_PATH_GEN_C64_ROW_AIV : CD_PATH_GEN_C64_ROW)
                : (useAiv40 ? CD_PATH_GEN_C64_COL_AIV : CD_PATH_GEN_C64_COL));
    }

    // Host-precomputed division for ZERO 64-bit divisions on device!
    base.baseG = static_cast<uint32_t>(totalGroups / bestP);
    base.remG  = static_cast<uint8_t>(totalGroups - static_cast<uint64_t>(base.baseG) * bestP);

    *tiling = base;
    rawTil->SetDataSize(32U);

    ASCENDC_TPL_SEL_PARAM(context, path);
    context->SetBlockDim(bestP);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *a = context->GetInputShape(0);
    const auto *b = context->GetInputShape(1);
    auto *out = context->GetOutputShape(0);
    if (a == nullptr || b == nullptr || out == nullptr) {
        return GRAPH_FAILED;
    }
    const size_t aDim = a->GetDimNum();
    const size_t bDim = b->GetDimNum();
    if (aDim == 0U || aDim > 2U || bDim == 0U || bDim > 2U) {
        return GRAPH_FAILED;
    }
    const int64_t aR = (aDim == 2U) ? a->GetDim(0) : 1;
    const int64_t aC = a->GetDim(aDim - 1U);
    const int64_t bR = (bDim == 2U) ? b->GetDim(0) : 1;
    const int64_t bC = b->GetDim(bDim - 1U);
    if ((aR != bR && aR != 1 && bR != 1) || (aC != bC && aC != 1 && bC != 1)) {
        return GRAPH_FAILED;
    }
    const size_t outDim = std::max(aDim, bDim);
    out->SetDimNum(outDim);
    if (outDim == 2U) {
        out->SetDim(0, std::max(aR, bR));
        out->SetDim(1, std::max(aC, bC));
    } else {
        out->SetDim(0, std::max(aC, bC));
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    if (context->GetInputDataType(0) != context->GetInputDataType(1)) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}
}  // namespace ge

namespace ops {
class ComplexDiv : public OpDef {
public:
    explicit ComplexDiv(const char *name) : OpDef(name) {
        this->Input("dividend")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("divisor")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(ComplexDiv);
}  // namespace ops
