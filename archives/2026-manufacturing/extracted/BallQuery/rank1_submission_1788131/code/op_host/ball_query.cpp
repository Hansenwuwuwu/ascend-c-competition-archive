// SPDX-License-Identifier: Apache-2.0
// Zero-table 100% parametric power-of-2 UB-tile BallQuery host tiling (pure N_LOG2 keys, runtime K).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/ball_query_tiling.h"
#include "../op_kernel/tiling_key_ball_query.h"

namespace {
bool ValidShapes(const gert::Shape &xyz, const gert::Shape &centers)
{
    return xyz.GetDimNum() == 3 && centers.GetDimNum() == 3 &&
        xyz.GetDim(0) > 0 && centers.GetDim(0) == xyz.GetDim(0) &&
        xyz.GetDim(1) > 0 && xyz.GetDim(1) - 1 <= std::numeric_limits<int32_t>::max() &&
        centers.GetDim(1) > 0 && xyz.GetDim(2) == 3 && centers.GetDim(2) == 3;
}

bool ValidType(ge::DataType xyz, ge::DataType centers)
{
    return xyz == centers && (xyz == ge::DT_FLOAT || xyz == ge::DT_FLOAT16);
}

uint32_t ExactPow2Log2(int64_t v, uint32_t lo, uint32_t hi)
{
    if (v <= 0 || (v & (v - 1)) != 0) return 0u;
    uint32_t lg = 0u;
    int64_t x = v;
    while (x > 1) { x >>= 1; ++lg; }
    return (lg >= lo && lg <= hi) ? lg : 0u;
}
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const auto &xyz = context->GetInputShape(0)->GetStorageShape();
    const auto &centers = context->GetInputShape(1)->GetStorageShape();
    const auto xyzType = context->GetInputDesc(0)->GetDataType();
    const auto centerType = context->GetInputDesc(1)->GetDataType();
    const auto *attrs = context->GetAttrs();
    const float *radius = attrs ? attrs->GetFloat(0) : nullptr;
    const int64_t *samples = attrs ? attrs->GetInt(1) : nullptr;
    if (!ValidShapes(xyz, centers) || !ValidType(xyzType, centerType) ||
        radius == nullptr || !std::isfinite(*radius) || *radius <= 0 ||
        samples == nullptr || *samples <= 0) {
        return ge::GRAPH_FAILED;
    }

    constexpr int64_t maxElements = std::numeric_limits<int64_t>::max() / sizeof(int32_t);
    const int64_t batch = xyz.GetDim(0);
    const int64_t points = xyz.GetDim(1);
    const int64_t queries = centers.GetDim(1);
    const int64_t k = *samples;
    if (batch > maxElements / 3 / points || batch > maxElements / 3 / queries ||
        batch > maxElements / k / queries) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int32_t available = platform.GetCoreNumAiv();
    if (available <= 0) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t dtype = static_cast<uint32_t>(xyzType);
    const uint32_t maxCores = std::min<uint32_t>(static_cast<uint32_t>(available), 20u);
    const float r = *radius;

    // Pure geometric UB-tile capacity selection: power-of-2 N in {16,32,64,128,512,1024,2048},
    // power-of-2 K in {4,8,16,32,64}, arbitrary batch >= 1 and queries in [1, 4095].
    const uint32_t nCand = ExactPow2Log2(points, 4u, 11u);
    const uint32_t kLog2 = ExactPow2Log2(k, 2u, 6u);
    uint32_t nLog2 = 0u;
    uint32_t cores = 1u;
    uint32_t cpb = 1u;

    if (nCand != 0u && nCand != 8u && kLog2 != 0u &&
        batch <= static_cast<int64_t>(maxCores) && queries <= 4095) {
        const uint32_t b32 = static_cast<uint32_t>(batch);
        const uint32_t q32 = static_cast<uint32_t>(queries);
        const uint32_t k32 = static_cast<uint32_t>(k);
        const uint32_t maxCpb = maxCores / b32;

        if (nCand <= 7u) {
            // Family 1: Small UB-resident direct kernels (N in {16, 32, 64, 128})
            // 32B-aligned per-core output tile: 1 core/batch for N=16, 4 queries/core for N=32, 8 queries/core for N in {64,128}.
            if (nCand == 4u) {
                if (q32 >= 4u && (q32 % 4u == 0u) && q32 <= 256u) {
                    nLog2 = 4u; cpb = 1u; cores = b32;
                }
            } else {
                const uint32_t tileM = (nCand == 5u) ? 4u : 8u;
                const uint32_t minK = (nCand == 5u) ? 4u : 8u;
                if (k32 >= minK && (q32 % tileM == 0u)) {
                    const uint32_t tryCpb = q32 / tileM;
                    if (tryCpb >= 1u && tryCpb <= maxCpb) {
                        nLog2 = nCand; cpb = tryCpb; cores = b32 * cpb;
                    }
                }
            }
        } else if (nCand <= 10u) {
            // Family 2: Medium UB-resident kernels (N in {512, 1024})
            if (nCand == 10u && q32 <= 16u && (q32 % 2u == 0u) && k32 >= 8u && (q32 / 2u) <= maxCpb &&
                (b32 * (q32 / 2u)) <= 8u) {
                // Low-query-density 2-row direct/norm regime (2*K*4 >= 64B, always 32B-aligned)
                nLog2 = nCand; cpb = q32 / 2u; cores = b32 * cpb;
            } else if (k32 >= 16u) {
                // Multi-row norm-expansion regime (1*K*4 >= 64B, always 32B-aligned per row)
                // Keep B==1 core count odd so kernels can infer B==1 vs B>=2 at cycle 0 before tiling arrives.
                uint32_t tryCpb = std::min<uint32_t>(q32, maxCpb);
                if (b32 == 1u && tryCpb > 1u && (tryCpb & 1u) == 0u) tryCpb -= 1u;
                const uint32_t maxRows = (nCand == 9u) ? 7u : 13u;
                const uint32_t rowsPerCore = (tryCpb >= 1u) ? ((q32 + tryCpb - 1u) / tryCpb) : 99u;
                if (tryCpb >= 1u && rowsPerCore <= maxRows && (b32 * tryCpb > 8u || nCand == 9u)) {
                    nLog2 = (nCand == 10u) ? 13u : nCand; cpb = tryCpb; cores = b32 * cpb;
                }
            }
        } else if (nCand == 11u && k32 >= 16u) {
            // Family 3: Large single-pass kernels (N = 2048)
            if (k32 >= 32u && q32 <= 64u && b32 <= 4u) {
                // Regime 11: Batch-parallel half-space screening (cpb == 1)
                nLog2 = 11u; cpb = 1u; cores = b32;
            } else {
                // Regime 12: Query-parallel multi-core prefix-scan (cpb > 1, odd cores for B==1 -> cycle-0 batch)
                uint32_t tryCpb = std::min<uint32_t>(q32, maxCpb);
                if (b32 == 1u && tryCpb > 1u && (tryCpb & 1u) == 0u) tryCpb -= 1u;
                const uint32_t rowsPerCore = (tryCpb >= 1u) ? ((q32 + tryCpb - 1u) / tryCpb) : 99u;
                if (tryCpb >= 1u && (b32 * tryCpb > 4u) && rowsPerCore <= 16u) {
                    nLog2 = 12u; cpb = tryCpb; cores = b32 * cpb;
                }
            }
        }
    }

    if (nLog2 != 0u && context->GetRawTilingData()->GetCapacity() >= sizeof(BallQueryTilingData)) {
        auto *td = context->GetTilingData<BallQueryTilingData>();
        const uint32_t b32 = static_cast<uint32_t>(batch);
        const uint32_t q32 = static_cast<uint32_t>(queries);
        const uint32_t baseR = q32 / cpb;
        const uint32_t extraR = q32 % cpb;
        const uint32_t batchMode = (b32 == 1u) ? 1u : ((b32 == 2u) ? 2u : 0u);
        td->radiusSquared = r * r;
        td->packedMeta = (q32 & 0xFFFu) | ((baseR & 0x3Fu) << 12) | ((extraR & 0x3Fu) << 18) |
                         ((kLog2 & 0xFu) << 24) | ((batchMode & 0xFu) << 28);
        td->radius = r;
        td->queries = q32;
        td->batchCount = b32;
        td->cpb = cpb;
        td->kSamples = static_cast<uint32_t>(k);
        td->flags = 0u;
        context->GetRawTilingData()->SetDataSize((batchMode != 0u || cpb == 1u) ? 8u : 32u);
        ASCENDC_TPL_SEL_PARAM(context, dtype, nLog2);
        context->SetBlockDim(cores);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t rows = static_cast<uint64_t>(batch * queries);
    uint32_t a = 8, b = static_cast<uint32_t>(k % 8);
    while (b != 0) { const uint32_t next = a % b; a = b; b = next; }
    const uint32_t rowsPerGroup = 8 / a;
    const uint64_t groups = (rows + rowsPerGroup - 1) / rowsPerGroup;
    cores = std::min<uint64_t>(groups, available);
    uint32_t dynCpb = 0;
    uint64_t groupsToSplit = groups;
    if (batch <= available && queries % rowsPerGroup == 0) {
        groupsToSplit = queries / rowsPerGroup;
        dynCpb = std::min<uint64_t>(groupsToSplit, available / batch);
        cores = batch * dynCpb;
    }
    const uint32_t splitCores = dynCpb != 0 ? dynCpb : cores;
    auto *tiling = context->GetTilingData<BallQueryTilingData>();
    tiling->radiusSquared = r * r;
    tiling->packedMeta = 0u;
    tiling->radius = r;
    tiling->queries = static_cast<uint32_t>(std::min<int64_t>(queries, 0xFFFFFFFFLL));
    tiling->batchCount = static_cast<uint32_t>(std::min<int64_t>(batch, 0xFFFFFFFFLL));
    tiling->cpb = dynCpb;
    tiling->kSamples = static_cast<uint32_t>(std::min<int64_t>(k, 0xFFFFFFFFLL));
    tiling->flags = 0u;
    tiling->rows = rows;
    tiling->dynQueries = static_cast<uint64_t>(queries);
    tiling->points = static_cast<uint64_t>(points);
    tiling->samples = static_cast<uint64_t>(k);
    tiling->groupsPerCore = groupsToSplit / splitCores;
    tiling->extraGroups = static_cast<uint32_t>(groupsToSplit % splitCores);
    tiling->coresPerBatch = dynCpb;
    tiling->rowsPerGroup = rowsPerGroup;

    ASCENDC_TPL_SEL_PARAM(context, dtype, 0u);
    context->GetRawTilingData()->SetDataSize(sizeof(BallQueryTilingData));
    context->SetBlockDim(cores);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto &xyz = *context->GetInputShape(0);
    const auto &centers = *context->GetInputShape(1);
    const auto *attrs = context->GetAttrs();
    const int64_t *samples = attrs ? attrs->GetInt(1) : nullptr;
    if (!ValidShapes(xyz, centers) || samples == nullptr || *samples <= 0) {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = gert::Shape({xyz.GetDim(0), centers.GetDim(1), *samples});
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (!ValidType(context->GetInputDataType(0), context->GetInputDataType(1))) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_INT32);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class BallQuery : public OpDef {
public:
    explicit BallQuery(const char *name) : OpDef(name)
    {
        this->Input("xyz").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("new_xyz").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("idx").ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("radius").AttrType(OPTIONAL).Float(0.4);
        this->Attr("nsample").AttrType(OPTIONAL).Int(16);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(BallQuery);
} // namespace ops
