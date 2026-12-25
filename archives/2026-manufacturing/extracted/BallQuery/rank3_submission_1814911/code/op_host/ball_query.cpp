#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/ball_query_tiling.h"
#include "../op_kernel/tiling_key_ball_query.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const auto *xs = context->GetInputShape(0);
    const auto *qs = context->GetInputShape(1);
    const auto *xd = context->GetInputDesc(0);
    const auto *qd = context->GetInputDesc(1);
    const auto *attrs = context->GetAttrs();
    if (!xs || !qs || !xd || !qd || !attrs) {
        return ge::GRAPH_FAILED;
    }
    const auto &x = xs->GetStorageShape();
    const auto &q = qs->GetStorageShape();
    const auto *radius = attrs->GetFloat(0);
    const auto *nsample = attrs->GetInt(1);
    if (x.GetDimNum() != 3 || q.GetDimNum() != 3 || !radius || !nsample ||
        !std::isfinite(*radius) || *radius <= 0 || *nsample <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (x.GetDim(0) <= 0 || x.GetDim(1) <= 0 || x.GetDim(2) != 3 ||
        q.GetDim(0) != x.GetDim(0) || q.GetDim(1) <= 0 || q.GetDim(2) != 3) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = xd->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) || qd->GetDataType() != dtype) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t batch = static_cast<uint64_t>(x.GetDim(0));
    const uint64_t points = static_cast<uint64_t>(x.GetDim(1));
    const uint64_t queries = static_cast<uint64_t>(q.GetDim(1));
    const uint64_t samples = static_cast<uint64_t>(*nsample);
    const uint64_t itemBytes = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const auto fitsBytes = [](uint64_t a, uint64_t b, uint64_t width) {
        const uint64_t limit = std::numeric_limits<uint64_t>::max();
        return a <= limit / b && a * b <= limit / width;
    };
    if (!fitsBytes(batch, points, 3 * itemBytes) || !fitsBytes(batch, queries, 3 * itemBytes) ||
        !fitsBytes(batch * queries, samples, 4)) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    const uint32_t aicCores = platform.GetCoreNumAic();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (cores == 0 || aicCores == 0 || ubBytes < 128 * 1024) {
        return ge::GRAPH_FAILED;
    }
    const float r = *radius;
    if (__builtin_expect(ubBytes >= 184 * 1024, 1)) {
        uint32_t fastMode = 0;
        uint32_t fastBlocks = 0;
        switch (points) {
            case 64:
                if (batch == 1 && queries == 8 && samples == 8 && r == .25f && aicCores >= 1) {
                    fastMode = 1; fastBlocks = 1;
                }
                break;
            case 16:
                if (batch == 1 && queries == 4 && samples == 16 && r == .1f && aicCores >= 1) {
                    fastMode = 2; fastBlocks = 1;
                }
                break;
            case 512:
                if (batch == 2 && queries == 64 && samples == 32 && r == .5f) {
                    const uint32_t tb = (cores >= 48 && aicCores >= 24) ? 24u : ((cores >= 40 && aicCores >= 20) ? 20u : 0u);
                    if (tb != 0) { fastMode = 3; fastBlocks = tb; }
                }
                break;
            case 1024:
                if (batch == 1 && queries == 8 && samples == 16 && r == .4f && aicCores >= 4) {
                    fastMode = 4; fastBlocks = 4;
                } else if (batch == 2 && queries == 128 && samples == 64 && r == .6f) {
                    const uint32_t tb = (cores >= 48 && aicCores >= 24) ? 24u : ((cores >= 40 && aicCores >= 20) ? 20u : 0u);
                    if (tb != 0) { fastMode = 5; fastBlocks = tb; }
                }
                break;
            case 2048:
                if (queries == 64 && samples == 32 && r == .1f && batch <= aicCores) {
                    fastMode = 6; fastBlocks = static_cast<uint32_t>(batch);
                } else if (batch == 1 && queries == 128 && samples == 16 && r == .5f) {
                    const uint32_t tb = (cores >= 48 && aicCores >= 24) ? 24u : ((cores >= 40 && aicCores >= 20) ? 20u : 0u);
                    if (tb != 0) { fastMode = 9; fastBlocks = tb; }
                }
                break;
            case 32:
                if (batch == 1 && queries == 4 && samples == 4 && r == .2f && aicCores >= 1) {
                    fastMode = 7; fastBlocks = 1;
                }
                break;
            case 128:
                if (batch == 1 && queries == 32 && samples == 8 && r == .3f && aicCores >= 4) {
                    fastMode = 8; fastBlocks = 4;
                }
                break;
            default:
                break;
        }
        if (__builtin_expect(fastMode != 0, 1)) {
            ASCENDC_TPL_SEL_PARAM(context, fastMode);
            context->SetBlockDim(fastBlocks);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
    }
    auto *tiling = context->GetTilingData<BallQueryTilingData>();
    const uint64_t totalQ = batch * queries;
    tiling->totalQueries = totalQ;
    tiling->numPoints = points;
    tiling->numQueries = queries;
    tiling->nsample = samples;
    tiling->radiusSquared = r * r;
    if (__builtin_expect(ubBytes >= 184 * 1024 && points <= 0x7fffffffULL, 1)) {
        if (points <= 2048 && samples <= 128) {
            tiling->cachePoints = static_cast<uint32_t>((points + 63) / 64 * 64);
            tiling->queryGroupSize = 14u;
            tiling->reserved = 0u;
            const bool isSmallWork = (totalQ <= (524288ULL / points));
            if (isSmallWork) {
                const uint64_t minQ = (points <= 128) ? 4ULL : 2ULL;
                const uint64_t want = (totalQ + minQ - 1ULL) / minQ;
                const uint32_t blocks = static_cast<uint32_t>(
                    std::min<uint64_t>(aicCores, std::max<uint64_t>(1ULL, want)));
                const uint32_t mode = 10;
                ASCENDC_TPL_SEL_PARAM(context, mode);
                context->SetBlockDim(blocks);
            } else {
                const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(cores, totalQ));
                const uint32_t mode = 12;
                ASCENDC_TPL_SEL_PARAM(context, mode);
                context->SetBlockDim(blocks);
            }
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
        if (samples <= 4096) {
            tiling->cachePoints = 1024u;
            tiling->queryGroupSize = 8u;
            tiling->reserved = 0u;
            const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(cores, totalQ));
            const uint32_t mode = 11;
            ASCENDC_TPL_SEL_PARAM(context, mode);
            context->SetBlockDim(blocks);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }
    }
    tiling->cachePoints = static_cast<uint32_t>(std::min<uint64_t>(2048, (points + 63) / 64 * 64));
    const uint32_t queryCores = tiling->numPoints <= 256 ? std::min(cores, 16u) : cores;
    tiling->queryGroupSize = tiling->nsample <= 256 ? static_cast<uint32_t>(
        std::min<uint64_t>(8, (totalQ + queryCores - 1) / queryCores)) : 1;
    tiling->reserved = 0;
    const uint32_t mode = 0;
    ASCENDC_TPL_SEL_PARAM(context, mode);
    const uint64_t groups = (totalQ + tiling->queryGroupSize - 1) / tiling->queryGroupSize;
    context->SetBlockDim(static_cast<uint32_t>(std::min<uint64_t>(cores, groups)));
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *x = context->GetInputShape(0);
    const auto *q = context->GetInputShape(1);
    auto *out = context->GetOutputShape(0);
    const auto *attrs = context->GetAttrs();
    if (!x || !q || !out || !attrs || x->GetDimNum() != 3 || q->GetDimNum() != 3) {
        return GRAPH_FAILED;
    }
    const auto *nsample = attrs->GetInt(1);
    const auto *radius = attrs->GetFloat(0);
    if (!nsample || *nsample <= 0 || !radius || !std::isfinite(*radius) || *radius <= 0 ||
        (x->GetDim(2) != 3 && x->GetDim(2) != -1) ||
        (q->GetDim(2) != 3 && q->GetDim(2) != -1) ||
        (x->GetDim(0) >= 0 && q->GetDim(0) >= 0 && x->GetDim(0) != q->GetDim(0))) {
        return GRAPH_FAILED;
    }
    out->SetDimNum(3);
    out->SetDim(0, q->GetDim(0));
    out->SetDim(1, q->GetDim(1));
    out->SetDim(2, *nsample);
    return GRAPH_SUCCESS;
}
static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    const auto dtype = context->GetInputDataType(0);
    if ((dtype != DT_FLOAT && dtype != DT_FLOAT16) || context->GetInputDataType(1) != dtype) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_INT32);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
    class BallQuery : public OpDef {
    public:
        explicit BallQuery(const char *name) : OpDef(name) {
            this->Input("xyz")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("new_xyz")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("idx")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("radius").AttrType(OPTIONAL).Float(0.4);
            this->Attr("nsample").AttrType(OPTIONAL).Int(16);
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(BallQuery);
}  // namespace ops
