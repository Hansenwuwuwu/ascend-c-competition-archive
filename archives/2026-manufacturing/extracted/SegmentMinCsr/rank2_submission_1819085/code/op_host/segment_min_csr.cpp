#include <algorithm>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/segment_min_csr_tiling.h"
#include "../op_kernel/tiling_key_segment_min_csr.h"

namespace optiling {
using namespace segment_min_csr_tiling;

static uint32_t CeilDiv(uint32_t n, uint32_t d) {
    return (n + d - 1) / d;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *src = context->GetRequiredInputTensor(0);
    const auto *indptr = context->GetRequiredInputTensor(1);
    if (src == nullptr || indptr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &srcShape = src->GetStorageShape();
    const auto &ptrShape = indptr->GetStorageShape();
    if (srcShape.GetDimNum() != 2 || ptrShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t srcRows = srcShape.GetDim(0);
    const int64_t cols = srcShape.GetDim(1);
    const int64_t pointers = ptrShape.GetDim(0);
    if (srcRows < 0 || srcRows > 5000000 || cols < 1 || cols > 4096 || pointers < 2 || pointers > 1000001) {
        return ge::GRAPH_FAILED;
    }

    const auto dtype = src->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }
    const auto elemBytes = static_cast<uint32_t>(ge::GetSizeByDataType(dtype));
    const auto segments = static_cast<uint32_t>(pointers - 1);
    const auto width = static_cast<uint32_t>(cols);
    const uint32_t alignedCols = CeilDiv(width, kCompareCols) * kCompareCols;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t availableCores = platform.GetCoreNumAiv();
    auto *tiling = context->GetTilingData<SegmentMinCsrTilingData>();
    // Single-segment 1-column fast path matching one 256-byte FP32 vector register (64 elements).
    constexpr uint32_t kVecFloatElems = 64U;
    if (dtype == ge::DT_FLOAT && width == 1U && segments == 1U && srcRows == kVecFloatElems) {
        *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0, 0, 0};
        ASCENDC_TPL_SEL_PARAM(context, 0U);
        context->SetBlockDim(1U);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    // Single-row small-tile fast path (FP16: 32/64-wide up to 128 elems; FP32/BF16: 8x8 tile).
    constexpr uint32_t kSingleRowTileDim = 8U;
    const bool singleRowF16 = (dtype == ge::DT_FLOAT16 && (width == 32U || width == 64U) &&
                               segments >= 1U && segments <= kSingleRowTileDim &&
                               width * segments <= 128U);
    const bool singleRowTile = (dtype != ge::DT_FLOAT16 &&
                                width == kSingleRowTileDim && segments == kSingleRowTileDim);
    if (srcRows == 1 && (singleRowF16 || singleRowTile)) {
        *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0, 0, 0};
        ASCENDC_TPL_SEL_PARAM(context, 6U);
        context->SetBlockDim(1U);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    if (dtype == ge::DT_FLOAT16 && width == 1U && srcRows >= 2 && srcRows <= 8192 &&
        segments >= 1 && segments <= 2048) {
        const uint32_t target = (segments >= 200U) ? 20U : ((segments >= 64U) ? 10U : std::min(6U, segments));
        const uint32_t blk = std::max(1U, std::min(target, availableCores));
        *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0U, 0U, 0U};
        ASCENDC_TPL_SEL_PARAM(context, 0U);
        context->SetBlockDim(blk);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    if (dtype == ge::DT_FLOAT16 && width == 64U && segments >= 2U && segments <= 16U &&
        srcRows >= 32 && srcRows <= 32767) {
        const uint32_t maxCap = (5U * segments) / 2U;
        const uint32_t targetBlk = std::min(maxCap, (segments <= 3U) ? 6U : ((segments <= 7U) ? 10U : 20U));
        *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0U, 0U, 0U};
        ASCENDC_TPL_SEL_PARAM(context, 7U);
        context->SetBlockDim(std::max(1U, std::min(targetBlk, availableCores)));
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    if (dtype == ge::DT_FLOAT16 && (width == 8 || width == 16) && srcRows <= 512 && segments <= 256) {
        const uint32_t align = std::max(1U, 32U / (width * elemBytes));
        const uint32_t units = segments / align;
        const bool fastHalf = (segments % align == 0) &&
                              ((width == 8 && (srcRows % 2 == 0)) ||
                               (width == 16 && srcRows <= 256));
        if (fastHalf && units > 0U) {
            const uint32_t blk = std::max(1U, std::min({10U, availableCores, units}));
            const uint32_t maxUnitsPerCore = CeilDiv(units, blk);
            const uint32_t maxSegsPerCore = maxUnitsPerCore * align;
            if (maxSegsPerCore * width <= 128U) {
                *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0U, 0U, 0U};
                ASCENDC_TPL_SEL_PARAM(context, 1U);
                context->SetBlockDim(blk);
                context->GetWorkspaceSizes(1)[0] = 0;
                return ge::GRAPH_SUCCESS;
            }
            const uint32_t blk20 = std::max(1U, std::min({20U, availableCores, units}));
            const uint32_t maxSegs20 = CeilDiv(units, blk20) * align;
            if (maxSegs20 * width <= 128U) {
                *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0U, 0U, 0U};
                ASCENDC_TPL_SEL_PARAM(context, 1U);
                context->SetBlockDim(blk20);
                context->GetWorkspaceSizes(1)[0] = 0;
                return ge::GRAPH_SUCCESS;
            }
        }
    }
    if (dtype == ge::DT_FLOAT16 &&
        (((width == 64 || width == 32 || width == 16) && srcRows <= 65534) || width == 8) &&
        srcRows >= 512 && srcRows <= 262144 && segments >= 64 && segments <= 32768 && segments % 16 == 0) {
        const bool useIdx16      = (width != 8);
        const uint32_t shiftAtom = (width == 64) ? 4U : (width == 32 ? 2U : (width == 16 ? 5U : 7U));
        const uint32_t shiftSt   = (width == 64 || width == 16) ? 5U : (width == 32 ? 2U : 7U);
        const uint32_t tileRows  = (width == 64 || width == 32) ? 256U : (width == 16 ? 512U : 2048U);
        const uint32_t atomsPerTile = tileRows >> shiftAtom;
        const uint32_t atomGroups = CeilDiv(static_cast<uint32_t>(srcRows), 1U << shiftAtom);
        const uint32_t pitchAlign = std::max(16U, atomsPerTile);
        const uint32_t atomPitch  = CeilDiv(atomGroups, pitchAlign) * pitchAlign;
        const uint32_t stGroups   = CeilDiv(static_cast<uint32_t>(srcRows), 1U << shiftSt);
        const uint32_t stStride   = CeilDiv(stGroups, 128U) * 128U;
        const uint32_t stLevels   = (31U - static_cast<uint32_t>(__builtin_clz(stGroups))) + 1U;
        const uint32_t emptySlot  = stLevels * stStride;
        const uint32_t qPad       = useIdx16 ? (CeilDiv(segments, 512U) * 512U) : (CeilDiv(segments, 128U) * 128U);
        const uint32_t maxStGroups = (width == 32) ? 2048U : ((width == 64 || width == 8) ? 1600U : 1024U);
        const uint32_t targetBlk  = (width == 64U) ? 40U : ((width == 16U && segments < 4096U) ? 20U : 24U);
        const uint32_t blocks     = std::max(1U, std::min(targetBlk, availableCores));
        const uint64_t sumBytes   = useIdx16 ? (static_cast<uint64_t>(width) * atomPitch * 4U)
                                             : (static_cast<uint64_t>(width) * atomPitch * 6U);
        const uint32_t metaBPerQ  = (width == 64U) ? 16U : (useIdx16 ? 8U : 12U);
        const uint64_t metaBytes  = static_cast<uint64_t>(qPad) * metaBPerQ;
        const uint64_t outBytes   = static_cast<uint64_t>(width) * segments * 2U;
        const uint32_t stUbBytes  = CeilDiv((emptySlot + 16U) * 2U, 512U) * 512U + CeilDiv((emptySlot + 16U) * (useIdx16 ? 2U : 4U), 512U) * 512U;
        if (stGroups <= maxStGroups && emptySlot <= 32767U && stUbBytes + 55296U <= 196608U && sumBytes + metaBytes <= outBytes) {
            *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0U, 0U, 0U};
            ASCENDC_TPL_SEL_PARAM(context, 7U);
            context->SetBlockDim(blocks);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
    }
    if (dtype == ge::DT_FLOAT &&
        (((width == 64 || width == 32 || width == 16) && srcRows <= 65534) || width == 8) &&
        srcRows >= 512 && srcRows <= 262144 && segments >= 64 && segments <= 32768 && segments % 8 == 0) {
        const bool useIdx16      = (width != 8);
        const uint32_t shiftAtom = (width == 64) ? 4U : (width == 32 ? 2U : (width == 16 ? 5U : 6U));
        const uint32_t shiftSt   = (width == 64 || width == 16) ? 5U : (width == 32 ? 2U : 8U);
        const uint32_t tileRows   = (width == 64 || width == 32) ? 256U : (width == 16 ? 512U : 1024U);
        const uint32_t atomsPerTile = tileRows >> shiftAtom;
        const uint32_t atomGroups = CeilDiv(static_cast<uint32_t>(srcRows), 1U << shiftAtom);
        const uint32_t pitchAlign = std::max(16U, atomsPerTile);
        const uint32_t atomPitch  = CeilDiv(atomGroups, pitchAlign) * pitchAlign;
        const uint32_t stGroups   = CeilDiv(static_cast<uint32_t>(srcRows), 1U << shiftSt);
        const uint32_t stStride   = useIdx16 ? (CeilDiv(stGroups, 128U) * 128U) : (CeilDiv(stGroups, 64U) * 64U);
        const uint32_t stLevels   = (31U - static_cast<uint32_t>(__builtin_clz(stGroups))) + 1U;
        const uint32_t emptySlot  = stLevels * stStride;
        const uint32_t qPad       = CeilDiv(segments, 512U) * 512U;
        const uint32_t maxStGroups = (width == 32) ? 2048U : ((width == 64) ? 1600U : 1024U);
        const uint32_t targetBlk  = (width == 64U) ? 40U : ((width == 16U && segments < 4096U) ? 20U : 24U);
        const uint32_t blocks     = std::max(1U, std::min(targetBlk, availableCores));
        const uint64_t sumFloats  = useIdx16 ? (static_cast<uint64_t>(width) * atomPitch * 3U / 2U)
                                             : (static_cast<uint64_t>(width) * atomPitch * 2U);
        const uint64_t metaFloats = static_cast<uint64_t>(qPad) * 4U;
        const uint64_t outFloats  = static_cast<uint64_t>(width) * segments;
        const uint32_t stUbBytes  = CeilDiv((emptySlot + 16U) * 4U, 512U) * 512U + CeilDiv((emptySlot + 16U) * (useIdx16 ? 2U : 4U), 512U) * 512U;
        const uint32_t fineUbB    = (shiftSt > shiftAtom) ? (2U * CeilDiv(stGroups * (1U << (shiftSt - shiftAtom)) * 4U, 512U) * 512U) : 0U;
        if (stGroups <= maxStGroups && (!useIdx16 || emptySlot <= 32767U) && stUbBytes + fineUbB + 49152U <= 196608U && sumFloats + metaFloats <= outFloats) {
            *tiling = {segments, static_cast<uint32_t>(srcRows), width, 0U, 0U, 0U};
            ASCENDC_TPL_SEL_PARAM(context, 7U);
            context->SetBlockDim(blocks);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
    }
    const uint32_t cores = std::max(1U, std::min(24U, availableCores));
    // Keep core boundaries 32-byte aligned in both output tensors.
    const uint32_t elemsPerBlock = kBlockBytes / elemBytes;
    uint32_t segmentAlign = 1;
    while (segmentAlign * width % elemsPerBlock != 0) {
        segmentAlign *= 2;
    }
    const uint32_t segmentsPerCore = CeilDiv(CeilDiv(segments, segmentAlign), cores) * segmentAlign;

    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    uint32_t vecRows = 1U;
    while ((vecRows << 1) * alignedCols <= 4096U) {
        vecRows <<= 1;
    }
    const uint32_t vecFloatElems = std::max(alignedCols, vecRows * alignedCols);
    const uint32_t maskBytes = 3U * 512U;
    const uint32_t floatRows = (dtype == ge::DT_FLOAT) ? 3 : 4;
    const uint32_t scratchBytes = vecFloatElems * floatRows * sizeof(float) + alignedCols * sizeof(int64_t) + maskBytes;
    constexpr uint32_t kSelectReserveBytes = 32 * 1024;
    const uint32_t fixedBytes = kPointerBufferBytes + scratchBytes + kSelectReserveBytes;
    const uint32_t inputRowBytes = alignedCols * elemBytes;
    if (ubBytes < fixedBytes + inputRowBytes) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t rawTileRows = std::min(512U,
                                          std::min(static_cast<uint32_t>((ubBytes - fixedBytes) / inputRowBytes),
                                                   std::max(1U, static_cast<uint32_t>(srcRows))));
    const uint32_t tileRows = (rawTileRows >= vecRows) ? ((rawTileRows / vecRows) * vecRows) : rawTileRows;

    *tiling = {segments, static_cast<uint32_t>(srcRows), width, alignedCols, segmentsPerCore, tileRows};
    ASCENDC_TPL_SEL_PARAM(context, 3U);
    context->SetBlockDim(CeilDiv(segments, segmentsPerCore));
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *src = context->GetInputShape(0);
    const auto *indptr = context->GetInputShape(1);
    if (src == nullptr || indptr == nullptr || src->GetDimNum() != 2 || indptr->GetDimNum() != 1) {
        return GRAPH_FAILED;
    }
    const int64_t pointers = indptr->GetDim(0);
    auto *out = context->GetOutputShape(0);
    out->SetDimNum(2);
    out->SetDim(0, pointers < 0 ? -1 : pointers - 1);
    out->SetDim(1, src->GetDim(1));
    *context->GetOutputShape(1) = *out;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, DT_INT64);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class SegmentMinCsr : public OpDef {
public:
    explicit SegmentMinCsr(const char *name) : OpDef(name) {
        this->Input("src")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("indptr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("arg_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(SegmentMinCsr);
}  // namespace ops
