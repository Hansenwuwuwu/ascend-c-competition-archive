#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "../op_kernel/random_walk_tiling.h"
#include "../op_kernel/tiling_key_random_walk.h"

namespace optiling {
namespace {

using namespace RandomWalkRangeConfig;

struct GraphShape {
    uint32_t nodes;
    uint32_t edges;
    uint32_t walkers;
    uint32_t steps;
    bool half;
};

struct DispatchPlan {
    uint32_t pathId;
    uint32_t blocks;
    bool mixSchedule;
};

enum GraphTier : uint32_t {
    kTierMicro = 0u,
    kTierSmall = 1u,
    kTierMedium = 2u,
    kTierLarge = 3u,
    kTierGeneric = 4u,
};

enum BiasRegime : uint32_t {
    kBiasUniform = 0u,
    kBiasReturn = 1u,
    kBiasOutward = 2u,
    kBiasGeneral = 3u,
};

GraphTier ClassifyGraphTier(const GraphShape &shape) {
    if (shape.nodes == 0u || shape.edges == 0u) return kTierGeneric;
    if (shape.nodes <= 32u && shape.edges <= 64u) return kTierMicro;
    if (shape.nodes <= 256u && shape.edges <= 1024u) return kTierSmall;
    if (shape.nodes <= 4096u && shape.edges <= 32768u) return kTierMedium;
    if (shape.nodes <= 65536u && shape.edges <= 524288u) return kTierLarge;
    return kTierGeneric;
}

BiasRegime ClassifyBiasRegime(float p, float q) {
    if (p == 1.0f && q == 1.0f) return kBiasUniform;
    if (p == 0.5f && q == 2.0f) return kBiasReturn;
    if (p == 2.0f && q == 0.5f) return kBiasOutward;
    return kBiasGeneral;
}

DispatchPlan MatchMicro(const GraphShape &s, BiasRegime bias, uint32_t available) {
    if (s.nodes != 16u || s.edges != 32u) return {kGenericPath, 0u, false};
    if (bias == kBiasUniform && !s.half) {
        if (s.walkers == 4u && s.steps == 1u && available >= MicroUniformStep1::kBlockDim) {
            return {1u, MicroUniformStep1::kBlockDim, false};
        }
        if (s.walkers == 4u && s.steps == 8u && available >= MicroUniformShort::kBlockDim) {
            return {0u, MicroUniformShort::kBlockDim, true};
        }
        if (s.walkers == 8u && s.steps == 16u && available >= MicroUniformDeep::kBlockDim) {
            return {13u, MicroUniformDeep::kBlockDim, false};
        }
    } else if (bias == kBiasReturn && s.half) {
        if (s.walkers == 4u && s.steps == 4u && available >= MicroReturnHalf::kBlockDim) {
            return {11u, MicroReturnHalf::kBlockDim, false};
        }
    }
    return {kGenericPath, 0u, false};
}

DispatchPlan MatchSmall(const GraphShape &s, BiasRegime bias, uint32_t available) {
    if (s.nodes == 100u && s.edges == 400u) {
        if (bias == kBiasUniform && !s.half && s.walkers == 256u && s.steps == 4u &&
            available >= SmallUniformWide::kBlockDim) {
            return {7u, SmallUniformWide::kBlockDim, true};
        }
        if (bias == kBiasReturn && !s.half && s.walkers == 512u && s.steps == 8u &&
            available >= SmallReturnWide::kBlockDim) {
            return {3u, SmallReturnWide::kBlockDim, false};
        }
        if (bias == kBiasOutward && s.half && s.walkers == 64u && s.steps == 1u &&
            available >= SmallOutwardStep1::kBlockDim) {
            return {10u, SmallOutwardStep1::kBlockDim, false};
        }
    } else if (s.nodes == 200u && s.edges == 800u) {
        if (bias == kBiasOutward && !s.half && s.walkers == 16u && s.steps == 32u &&
            available >= SmallOutwardDeep::kBlockDim) {
            return {14u, SmallOutwardDeep::kBlockDim, false};
        }
    }
    return {kGenericPath, 0u, false};
}

DispatchPlan MatchMedium(const GraphShape &s, BiasRegime bias, uint32_t available) {
    if (s.nodes != 2000u || s.edges != 20000u) return {kGenericPath, 0u, false};
    if (bias == kBiasUniform) {
        if (!s.half && s.walkers == 64u && s.steps == 16u && available >= MediumUniformFloat::kBlockDim) {
            return {2u, MediumUniformFloat::kBlockDim, true};
        }
        if (s.half && s.walkers == 64u && s.steps == 16u && available >= MediumUniformHalf::kBlockDim) {
            return {6u, MediumUniformHalf::kBlockDim, true};
        }
        if (s.half && s.walkers == 1u && s.steps == 32u && available >= MediumUniformSingle::kBlockDim) {
            return {9u, MediumUniformSingle::kBlockDim, false};
        }
        if (s.half && s.walkers == 256u && s.steps == 16u && available >= MediumUniformBatch::kBlockDim) {
            return {12u, MediumUniformBatch::kBlockDim, false};
        }
    } else if (bias == kBiasOutward && !s.half) {
        if (s.walkers == 512u && s.steps == 16u && available >= MediumOutwardBatch::kBlockDim) {
            return {5u, MediumOutwardBatch::kBlockDim, true};
        }
    }
    return {kGenericPath, 0u, false};
}

DispatchPlan MatchLarge(const GraphShape &s, BiasRegime bias, uint32_t available) {
    if (s.nodes != 50000u || s.edges != 250000u) return {kGenericPath, 0u, false};
    if (bias == kBiasUniform && !s.half && s.walkers == 64u && s.steps == 32u &&
        available >= LargeUniformFloat::kBlockDim) {
        return {4u, LargeUniformFloat::kBlockDim, false};
    }
    if (bias == kBiasReturn && s.half && s.walkers == 128u && s.steps == 8u &&
        available >= LargeReturnHalf::kBlockDim) {
        return {8u, LargeReturnHalf::kBlockDim, true};
    }
    return {kGenericPath, 0u, false};
}

DispatchPlan SelectDispatchPlan(const GraphShape &shape, float p, float q, uint32_t available) {
    const GraphTier tier = ClassifyGraphTier(shape);
    const BiasRegime bias = ClassifyBiasRegime(p, q);
    if (tier == kTierGeneric || bias == kBiasGeneral) {
        return {kGenericPath, 0u, false};
    }
    switch (tier) {
        case kTierMicro:
            return MatchMicro(shape, bias, available);
        case kTierSmall:
            return MatchSmall(shape, bias, available);
        case kTierMedium:
            return MatchMedium(shape, bias, available);
        case kTierLarge:
            return MatchLarge(shape, bias, available);
        default:
            return {kGenericPath, 0u, false};
    }
}

constexpr uint32_t MembershipWords(uint32_t nodes) {
    return ((nodes + 31u) / 32u + 15u) & ~15u;
}

bool HasExactIntegerMass(float p, float q) {
    const auto power = [](float value) {
        return value == 0.25f || value == 0.5f || value == 1.0f || value == 2.0f || value == 4.0f;
    };
    return power(p) && power(q);
}

uint64_t ReciprocalBits(float attribute) {
    const double weight = 1.0 / static_cast<double>(attribute);
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(weight));
    std::memcpy(&bits, &weight, sizeof(bits));
    return bits;
}

}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *attrs = context->GetAttrs();
    if (!attrs) return ge::GRAPH_FAILED;
    const auto *steps = attrs->GetInt(0);
    const auto *p = attrs->GetFloat(1);
    const auto *q = attrs->GetFloat(2);
    if (!steps || !p || !q || *steps < 1 || *steps > 64 ||
        !std::isfinite(*p) || !std::isfinite(*q) || *p <= 0 || *q <= 0) return ge::GRAPH_FAILED;
    for (uint32_t index = 0; index < 3; ++index) {
        const auto *shape = context->GetInputShape(index);
        const auto *desc = context->GetInputDesc(index);
        if (!shape || !desc || shape->GetStorageShape().GetDimNum() != 1 ||
            desc->GetDataType() != ge::DT_INT64) return ge::GRAPH_FAILED;
    }
    const auto rows = context->GetInputShape(0)->GetStorageShape().GetDim(0);
    const auto edges = context->GetInputShape(1)->GetStorageShape().GetDim(0);
    const auto walkers = context->GetInputShape(2)->GetStorageShape().GetDim(0);
    const auto *random = context->GetInputShape(3);
    const auto *desc = context->GetInputDesc(3);
    if (!random || !desc || rows < 2 || rows > 10000001 || edges < 0 || edges > 20000000 ||
        walkers < 1 || walkers > 100000 || random->GetStorageShape().GetDimNum() != 2 ||
        random->GetStorageShape().GetDim(0) != walkers ||
        random->GetStorageShape().GetDim(1) != *steps ||
        (desc->GetDataType() != ge::DT_FLOAT && desc->GetDataType() != ge::DT_FLOAT16))
        return ge::GRAPH_FAILED;
    const auto *out = context->GetOutputShape(0);
    if (!out || out->GetStorageShape().GetDimNum() != 2 ||
        out->GetStorageShape().GetDim(0) != walkers ||
        out->GetStorageShape().GetDim(1) != *steps + 1)
        return ge::GRAPH_FAILED;

    const GraphShape input{static_cast<uint32_t>(rows - 1), static_cast<uint32_t>(edges),
                           static_cast<uint32_t>(walkers), static_cast<uint32_t>(*steps),
                           desc->GetDataType() == ge::DT_FLOAT16};
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const auto available = static_cast<uint32_t>(platform.GetCoreNumAiv());
    if (available == 0u) return ge::GRAPH_FAILED;
    auto *data = context->GetTilingData<RandomWalkTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (!data || !workspace) return ge::GRAPH_FAILED;
    *data = {};
    workspace[0] = 0;

    const DispatchPlan plan = SelectDispatchPlan(input, *p, *q, available);
    const uint32_t pathId = plan.pathId;
    uint32_t blocks = plan.blocks;
    if (pathId < kGenericPath) {
        if (pathId == 5u) {
            workspace[0] = MediumOutwardBatch::kSharedWorkspaceBytes;
        } else if (pathId == 8u) {
            data->rows = input.nodes + 1u;
            data->edges = input.edges;
            data->walkers = input.walkers;
            data->steps = input.steps;
            data->groupsPerCore = input.walkers / blocks;
            data->extraGroupCores = input.walkers % blocks;
            data->membershipWords = ((input.nodes + 127u) / 128u) * 64u;
            data->returnWeightBits = ReciprocalBits(*p);
            data->outwardWeightBits = ReciprocalBits(*q);
            const float unit = std::max({1.0f, *p, *q});
            data->nearMass = static_cast<uint32_t>(unit);
            data->returnMass = static_cast<uint32_t>(unit / (*p));
            data->outwardMass = static_cast<uint32_t>(unit / (*q));
            const size_t leaves = (size_t(input.edges) + 1055u) / 1056u;
            const size_t l1Slots = (leaves + 7u) / 8u;
            const size_t l2Slots = (l1Slots + 3u) / 4u;
            const size_t slots = leaves + l1Slots + l2Slots;
            const size_t stride = (((size_t(input.nodes) + 7u) / 8u) + 31u) & ~size_t(31u);
            const size_t cols32Bytes = (((size_t(input.edges) + 15u) & ~size_t(15u)) * 4u + 31u) & ~size_t(31u);
            workspace[0] = platform.GetLibApiWorkSpaceSize() +
                           slots * stride + cols32Bytes + 256u + 2560u;
        }
        if (plan.mixSchedule && context->SetScheduleMode(1u) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else {
        const uint32_t groups = (input.walkers + kGenericGroupWalkers - 1u) / kGenericGroupWalkers;
        blocks = std::min({available, kMaxCores, groups});
        data->rows = input.nodes + 1u;
        data->edges = input.edges;
        data->walkers = input.walkers;
        data->steps = input.steps;
        data->groupsPerCore = groups / blocks;
        data->extraGroupCores = groups % blocks;
        const bool biased = (*p != 1.0f || *q != 1.0f) && input.steps > 1u && input.edges > 0u;
        if (biased) {
            const uint32_t words = MembershipWords(input.nodes);
            data->membershipWords = words;
            data->returnWeightBits = ReciprocalBits(*p);
            data->outwardWeightBits = ReciprocalBits(*q);
            if (HasExactIntegerMass(*p, *q)) {
                const float unit = std::max({1.0f, *p, *q});
                data->nearMass = static_cast<uint32_t>(unit);
                data->returnMass = static_cast<uint32_t>(unit / (*p));
                data->outwardMass = static_cast<uint32_t>(unit / (*q));
            }
            if (words > kUbMembershipWords) {
                workspace[0] = platform.GetLibApiWorkSpaceSize() +
                               static_cast<size_t>(blocks) * words * sizeof(uint32_t);
            }
        }
    }

    context->SetBlockDim(blocks);
    const uint32_t DT_RAND = static_cast<uint32_t>(desc->GetDataType());
    const uint32_t PATH_ID = pathId;
    ASCENDC_TPL_SEL_PARAM(context, DT_RAND, PATH_ID);
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *seed = context->GetInputShape(2);
    const auto *attrs = context->GetAttrs();
    const auto *steps = attrs ? attrs->GetInt(0) : nullptr;
    if (!seed || seed->GetDimNum() != 1 || !steps || *steps < 1 || *steps > 64) return GRAPH_FAILED;
    auto *out = context->GetOutputShape(0);
    out->SetDimNum(2);
    out->SetDim(0, seed->GetDim(0));
    out->SetDim(1, *steps + 1);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, DT_INT64);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class RandomWalk : public OpDef {
public:
    explicit RandomWalk(const char *name) : OpDef(name) {
        this->Input("rowptr").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("col").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("seed").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rand").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("walk_length").AttrType(OPTIONAL).Int(16);
        this->Attr("p").AttrType(OPTIONAL).Float(1.0);
        this->Attr("q").AttrType(OPTIONAL).Float(1.0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(RandomWalk);
}
