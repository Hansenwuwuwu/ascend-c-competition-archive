#pragma GCC optimize("O3")
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/complex_abs_tiling.h"
#include "../op_kernel/tiling_key_complex_abs.h"

namespace optiling {
namespace {
constexpr uint64_t kSmall1CoreMaxElems = 2048ULL;
constexpr uint64_t kMinElemsPerCore = 2048ULL;
constexpr uint64_t kShotMaxCoreElems = 8064ULL;
constexpr uint64_t kSrcL2DisableBytes = 1536ULL * 1024ULL;

constexpr uint64_t kKeyMicro1 = 0ULL;
constexpr uint64_t kKeySmallShot = 1ULL;
constexpr uint64_t kKeyStreamFast = 4ULL;
} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const uint64_t total = static_cast<uint64_t>(context->GetInputShape(0)->GetStorageShape().GetShapeSize());
    context->GetWorkspaceSizes(1)[0] = 0;

    gert::TilingData *rawTiling = context->GetRawTilingData();
    if (total == 1ULL) {
        context->SetScheduleMode(1U);
        rawTiling->SetDataSize(0);
        context->SetTilingKey(kKeyMicro1);
        context->SetBlockDim(1u);
        return ge::GRAPH_SUCCESS;
    }

    rawTiling->SetDataSize(sizeof(ComplexAbsTilingData));
    auto *tiling = reinterpret_cast<ComplexAbsTilingData *>(rawTiling->GetData());

    if (total == 0ULL) {
        tiling->packed = 0ULL;
        context->SetTilingKey(kKeyStreamFast);
        context->SetBlockDim(1u);
        return ge::GRAPH_SUCCESS;
    }

    if (total <= kSmall1CoreMaxElems) {
        context->SetScheduleMode(1U);
        tiling->packed = total << 16u;
        context->SetTilingKey(kKeySmallShot);
        context->SetBlockDim(1u);
        return ge::GRAPH_SUCCESS;
    }

    static const uint32_t hwCores = [context]() -> uint32_t {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t aivNum = static_cast<uint32_t>(platform.GetCoreNumAiv());
        return (aivNum > 20u) ? 20u : ((aivNum > 0u) ? aivNum : 1u);
    }();

    if (total <= static_cast<uint64_t>(hwCores) * kMinElemsPerCore) {
        const uint64_t wantCores = total >> 10u;
        uint32_t activeCores = (wantCores == 0ULL)
            ? 1u
            : ((wantCores < static_cast<uint64_t>(hwCores)) ? static_cast<uint32_t>(wantCores) : hwCores);
        const uint64_t totalBlocks = (total + 127ULL) >> 7u;
        if (totalBlocks < static_cast<uint64_t>(activeCores)) {
            activeCores = (totalBlocks > 0ULL) ? static_cast<uint32_t>(totalBlocks) : 1u;
        }
        if (activeCores > 1u) {
            context->SetScheduleMode(1U);
        }
        const uint32_t baseBlocks = static_cast<uint32_t>(totalBlocks / activeCores);
        const uint32_t extraCores = static_cast<uint32_t>(totalBlocks % activeCores);
        const uint32_t baseElems = baseBlocks << 7u;
        const uint32_t lastElems = baseElems - static_cast<uint32_t>((totalBlocks << 7u) - total);
        const uint32_t lastCore = activeCores - 1u;
        tiling->packed = static_cast<uint64_t>(baseElems) |
                         (static_cast<uint64_t>(lastElems) << 16u) |
                         (static_cast<uint64_t>(extraCores) << 32u) |
                         (static_cast<uint64_t>(lastCore) << 48u);
        context->SetTilingKey(kKeySmallShot);
        context->SetBlockDim(activeCores);
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t totalBlocks = (total + 127ULL) >> 7u;
    if (total <= static_cast<uint64_t>(hwCores) * kShotMaxCoreElems) {
        uint32_t activeCores = hwCores;
        if (totalBlocks < static_cast<uint64_t>(activeCores)) {
            activeCores = (totalBlocks > 0ULL) ? static_cast<uint32_t>(totalBlocks) : 1u;
        }
        const uint32_t baseBlocks = static_cast<uint32_t>(totalBlocks / activeCores);
        const uint32_t extraCores = static_cast<uint32_t>(totalBlocks % activeCores);
        const uint32_t baseElems = baseBlocks << 7u;
        const uint32_t lastElems = baseElems - static_cast<uint32_t>((totalBlocks << 7u) - total);
        const uint32_t lastCore = activeCores - 1u;
        tiling->packed = static_cast<uint64_t>(baseElems) |
                         (static_cast<uint64_t>(lastElems) << 16u) |
                         (static_cast<uint64_t>(extraCores) << 32u) |
                         (static_cast<uint64_t>(lastCore) << 48u);
        context->SetScheduleMode(1U);
        context->SetTilingKey(kKeySmallShot);
        context->SetBlockDim(activeCores);
        return ge::GRAPH_SUCCESS;
    }

    context->SetScheduleMode(0U);
    const uint64_t maxSafeCores = total / 11648ULL;
    const uint32_t activeCores = (static_cast<uint64_t>(hwCores) <= maxSafeCores)
        ? hwCores
        : ((maxSafeCores > 0ULL) ? static_cast<uint32_t>(maxSafeCores) : 1u);

    const uint64_t baseBlocks = totalBlocks / activeCores;
    const uint32_t extraCores = static_cast<uint32_t>(totalBlocks % activeCores);
    const uint32_t lastCore = activeCores - 1u;
    const uint32_t tailTrim = static_cast<uint32_t>((totalBlocks << 7u) - total);

    tiling->packed = (baseBlocks & 0xFFFFFFFFULL) |
                     (static_cast<uint64_t>(extraCores) << 32u) |
                     (static_cast<uint64_t>(lastCore) << 40u) |
                     (static_cast<uint64_t>(tailTrim) << 48u);
    context->SetTilingKey(kKeyStreamFast);
    context->SetBlockDim(activeCores);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class ComplexAbs : public OpDef {
public:
    explicit ComplexAbs(const char *name) : OpDef(name) {
        this->Input("src").ParamType(REQUIRED).DataType({ge::DT_COMPLEX64}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(ComplexAbs);
} // namespace ops
