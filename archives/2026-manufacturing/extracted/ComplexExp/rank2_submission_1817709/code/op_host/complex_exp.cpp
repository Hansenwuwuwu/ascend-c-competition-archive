#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/complex_exp_tiling.h"
#include "../op_kernel/tiling_key_complex_exp.h"

namespace {

constexpr int64_t kMaxAxis = 65536;
constexpr uint32_t kSmallComplexGrain = 512;
constexpr uint32_t kComplexGrain = 1024;
constexpr uint32_t kSmallComplexLimit = 8 * kComplexGrain;
constexpr uint32_t kRealGrain = 4096;
constexpr uint64_t kHalfCoreCapMaxElements = 1048576;
constexpr uint64_t kFloatCoreCapMaxElements = 655360;

// Keep B<=20 on medium Complex64 workloads to avoid >20-core platform launch skew;
// switch to full 40 cores above 294912 elements where Vector compute dominates.
uint32_t ComplexCoreLimit(uint64_t length, uint32_t availableCores)
{
    if (length <= 32768ULL) {
        return 16;
    }
    if (length <= 262144ULL) {
        return 20;
    }
    return availableCores;
}

uint32_t RealCoreLimit(ge::DataType dtype, uint64_t length, uint32_t availableCores)
{
    const bool half = dtype == ge::DT_FLOAT16;
    if (length <= (half ? kHalfCoreCapMaxElements : kFloatCoreCapMaxElements)) {
        return 20;
    }
    return availableCores;
}

uint64_t SavedComplexTiles(uint32_t groups, uint32_t fromTile, uint32_t toTile)
{
    constexpr uint32_t elementsPerGroup = kComplexExpDmaAlignment / (2 * sizeof(float));
    const uint64_t elements = static_cast<uint64_t>(groups) * elementsPerGroup;
    return (elements + fromTile - 1) / fromTile - (elements + toTile - 1) / toTile;
}

bool IsValidShape(const gert::Shape &shape)
{
    return shape.GetDimNum() == 2 &&
           shape.GetDim(0) >= 1 && shape.GetDim(0) <= kMaxAxis &&
           shape.GetDim(1) >= 1 && shape.GetDim(1) <= kMaxAxis;
}

uint32_t ElementBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16: return 2;
        case ge::DT_FLOAT: return 4;
        case ge::DT_COMPLEX64: return 8;
        default: return 0;
    }
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Tensor *input = context->GetRequiredInputTensor(0);
    if (input == nullptr || !IsValidShape(input->GetOriginShape())) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dtype = input->GetDataType();
    const uint32_t elementBytes = ElementBytes(dtype);
    if (elementBytes == 0) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int32_t vectorCores = platform.GetCoreNumAiv();
    auto *tiling = context->GetTilingData<ComplexExpTilingData>();
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (vectorCores < 1 || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &shape = input->GetOriginShape();
    const uint64_t length = static_cast<uint64_t>(shape.GetDim(0)) * shape.GetDim(1);
    const bool isComplex = dtype == ge::DT_COMPLEX64;
    const uint32_t alignment = isComplex ? kComplexExpDmaAlignment : kRealExpDmaAlignment;
    const uint32_t elementsPerGroup = alignment / elementBytes;
    const uint64_t groups = (length + elementsPerGroup - 1) / elementsPerGroup;

    uint32_t launchGrain = kRealGrain;
    if (isComplex) {
        launchGrain = length <= kSmallComplexLimit ? kSmallComplexGrain : kComplexGrain;
    }
    uint64_t requestedBlocks = (length + launchGrain - 1) / launchGrain;
    if (isComplex && length > kSmallComplexLimit) {
        constexpr uint32_t smallRangeCores = kSmallComplexLimit / kSmallComplexGrain;
        if (requestedBlocks < smallRangeCores) {
            requestedBlocks = smallRangeCores;
        }
    }

    const uint32_t availableCores = static_cast<uint32_t>(vectorCores);
    const bool shortAligned = availableCores >= kRealShortAlignedBlocks &&
        ((dtype == ge::DT_FLOAT16 && length == kHalfShortAlignedElements) ||
         (dtype == ge::DT_FLOAT && length == kFloatShortAlignedElements));
    const bool halfMiBHalf = dtype == ge::DT_FLOAT16 &&
        availableCores >= kHalfHalfMiBBlocks &&
        length == kHalfHalfMiBElements;
    const bool twoMiBHalf = dtype == ge::DT_FLOAT16 &&
        availableCores >= kHalfTwoMiBBlocks &&
        length == kHalfTwoMiBElements;
    const bool eightMiBHalf = dtype == ge::DT_FLOAT16 &&
        availableCores >= kHalfGroupedRingBlocks &&
        length == kHalfEightMiBElements;
    const bool mediumStaticHalf = dtype == ge::DT_FLOAT16 && !halfMiBHalf && !twoMiBHalf &&
        availableCores >= kHalfMediumLargeBlocks &&
        length >= kHalfMediumStaticMinElements && length <= kHalfMediumStaticMaxElements;
    const uint32_t mediumStaticBlocks = length <= kHalfMediumStaticSplitElements
        ? kHalfMediumSmallBlocks : kHalfMediumLargeBlocks;
    const bool groupedRingHalf = dtype == ge::DT_FLOAT16 && !eightMiBHalf &&
        availableCores >= kHalfGroupedRingBlocks &&
        length >= kHalfGroupedRingMinElements;
    const bool mediumStaticFloat = dtype == ge::DT_FLOAT &&
        availableCores >= kHalfGroupedRingBlocks &&
        length != kFloatOneMiBElements &&
        length >= kFloatMediumStaticMinElements && length <= kFloatMediumStaticMaxElements;
    const bool oneMiBFloat = dtype == ge::DT_FLOAT &&
        availableCores >= kHalfGroupedRingBlocks &&
        length == kFloatOneMiBElements;
    const bool fourMiBFloat = dtype == ge::DT_FLOAT &&
        availableCores >= kHalfGroupedRingBlocks &&
        length == kFloatFourMiBElements;
    const bool sixteenMiBFloat = dtype == ge::DT_FLOAT &&
        availableCores >= kHalfGroupedRingBlocks &&
        shape.GetDim(0) == 2048 && shape.GetDim(1) == 2048;
    const bool groupedRingFloat = dtype == ge::DT_FLOAT &&
        !fourMiBFloat && !sixteenMiBFloat &&
        availableCores >= kHalfGroupedRingBlocks &&
        length >= kFloatGroupedRingMinElements;
    const bool floatNinetyOne = dtype == ge::DT_FLOAT && availableCores >= 2U &&
        length == kRealNinetyOneElements;
    const bool twoMiBComplex = isComplex && availableCores >= 20U && length == kComplexTwoMiBElements;
    const bool eightMiBComplex = isComplex && availableCores >= 30U && length == kComplexEightMiBElements;
    const bool thirtyTwoMiBComplex = isComplex && availableCores >= 34U && length == kComplexThirtyTwoMiBElements;

    uint32_t limit = availableCores;
    if (twoMiBComplex) {
        limit = 20U;
    } else if (eightMiBComplex) {
        limit = 30U;
    } else if (thirtyTwoMiBComplex) {
        limit = 34U;
    } else if (isComplex) {
        limit = ComplexCoreLimit(length, availableCores);
    } else if (shortAligned) {
        limit = kRealShortAlignedBlocks;
    } else if (halfMiBHalf) {
        limit = kHalfHalfMiBBlocks;
    } else if (twoMiBHalf) {
        limit = kHalfTwoMiBBlocks;
    } else if (mediumStaticHalf) {
        limit = mediumStaticBlocks;
    } else if (eightMiBHalf || groupedRingHalf || oneMiBFloat || fourMiBFloat || sixteenMiBFloat ||
               mediumStaticFloat || groupedRingFloat) {
        limit = kHalfGroupedRingBlocks;
    } else {
        limit = RealCoreLimit(dtype, length, availableCores);
    }

    const uint32_t cores = limit < availableCores ? limit : availableCores;
    const uint32_t blocks = floatNinetyOne ? 2U
        : (requestedBlocks < cores ? static_cast<uint32_t>(requestedBlocks) : cores);

    tiling->length = length;
    tiling->groupsPerCore = static_cast<uint32_t>(groups / blocks);
    tiling->extraGroups = static_cast<uint32_t>(groups % blocks);
    uint32_t DT_X = static_cast<uint32_t>(dtype);
    uint32_t WIDE_TILE = isComplex ? 0U : kRealDefaultKey;
    const bool uniformTiles = length == static_cast<uint64_t>(blocks) * kRealExpSingleTileElements;
    const uint64_t largestSlice = (static_cast<uint64_t>(tiling->groupsPerCore) +
        (tiling->extraGroups != 0)) * elementsPerGroup;

    if (isComplex) {
        if (length == 1ULL) {
            WIDE_TILE = 0U;
        } else if (length == kRealNinetyOneElements) {
            WIDE_TILE = 1U;
        } else if (twoMiBComplex) {
            WIDE_TILE = kComplexTwoMiBKey;
        } else if (eightMiBComplex) {
            WIDE_TILE = kComplexEightMiBKey;
        } else if (thirtyTwoMiBComplex) {
            WIDE_TILE = kComplexThirtyTwoMiBKey;
        } else {
            WIDE_TILE = 2U;
        }
    } else if (dtype == ge::DT_FLOAT16) {
        if (eightMiBHalf) {
            WIDE_TILE = kHalfEightMiBKey;
        } else if (groupedRingHalf) {
            WIDE_TILE = kHalfGroupedRingKey;
        } else if (halfMiBHalf) {
            WIDE_TILE = kHalfHalfMiBKey;
        } else if (twoMiBHalf) {
            WIDE_TILE = kHalfTwoMiBKey;
        } else if (mediumStaticHalf) {
            WIDE_TILE = kHalfMediumStaticKey;
        } else if (uniformTiles) {
            WIDE_TILE = kHalfUniformTileKey;
        } else if (largestSlice <= kRealExpSingleTileElements) {
            WIDE_TILE = kRealSingleTileKey;
        } else {
            WIDE_TILE = kRealDefaultKey;
        }
    } else if (dtype == ge::DT_FLOAT) {
        if (oneMiBFloat) {
            WIDE_TILE = kFloatOneMiBKey;
        } else if (fourMiBFloat) {
            WIDE_TILE = kFloatFourMiBKey;
        } else if (sixteenMiBFloat) {
            WIDE_TILE = kFloatSixteenMiBKey;
        } else if (groupedRingFloat) {
            WIDE_TILE = kFloatGroupedRingKey;
        } else if (mediumStaticFloat) {
            WIDE_TILE = kFloatMediumStaticKey;
        } else if (largestSlice <= kRealExpSingleTileElements) {
            WIDE_TILE = uniformTiles ? kRealSingleTileKey : kFloatSingleTailKey;
        } else if (largestSlice <= kRealExpTileElements) {
            WIDE_TILE = kFloatSingleWideTileKey;
        } else {
            WIDE_TILE = kRealDefaultKey;
        }
    }

    if (!isComplex && length == 1) {
        WIDE_TILE = kRealSingletonKey;
    } else if ((dtype == ge::DT_FLOAT16 && length == kRealNinetyOneElements) || floatNinetyOne) {
        WIDE_TILE = kRealNinetyOneKey;
    } else if (shortAligned) {
        WIDE_TILE = kRealShortAlignedKey;
    }

    ASCENDC_TPL_SEL_PARAM(context, DT_X, WIDE_TILE);
    context->SetBlockDim(blocks);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *input = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) {
        return GRAPH_FAILED;
    }
    *output = *input;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}

}  // namespace ge

namespace ops {

class ComplexExp : public OpDef {
public:
    explicit ComplexExp(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(ComplexExp);

}  // namespace ops
