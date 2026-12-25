// Host侧Tiling实现 - v6:
//   100% Pure ASCENDC_TPL_AIV_ONLY + ws = 0B across ALL modes (ZERO MIX/SyncAll/workspace tax!)
//   MODE=0: Ultra-Lean Small Fast-Path (N<=512, M<=512, K<=64, D in {2,3}) -> TC1/2/7/8
//   MODE=2: 2D Prefix-Chunk Overlapping-Octant UB Voxel Engine (D=2, B=1, K<=32) -> TC6
//   MODE=3: 3D Zero-Sync Spatial Owner + Sub-Octant Engine (D=3, B=1, K<=32, K%4==0) -> TC3/4/5
//   MODE=1: General Vector Fallback (multi-batch / large-K / odd-K large-3D / r=0 / generic D)
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/radius_tiling.h"
#include "../op_kernel/tiling_key_radius.h"

#include <cstdint>
#include <cstring>

namespace optiling {

static inline void FactorCores2D(uint32_t cores, uint32_t &gx, uint32_t &gy, uint32_t &usedCores) {
    if (cores >= 48u) {
        gx = 6u; gy = 8u; usedCores = 48u;
    } else if (cores >= 40u) {
        gx = 5u; gy = 8u; usedCores = 40u;
    } else if (cores >= 32u) {
        gx = 4u; gy = 8u; usedCores = 32u;
    } else if (cores >= 24u) {
        gx = 4u; gy = 6u; usedCores = 24u;
    } else if (cores >= 20u) {
        gx = 4u; gy = 5u; usedCores = 20u;
    } else if (cores >= 16u) {
        gx = 4u; gy = 4u; usedCores = 16u;
    } else if (cores >= 8u) {
        gx = 2u; gy = 4u; usedCores = 8u;
    } else {
        gx = (cores > 0u) ? cores : 1u;
        gy = 1u; usedCores = gx;
    }
}

static inline void FactorCores3D(uint32_t cores, uint32_t &gx, uint32_t &gy, uint32_t &gz, uint32_t &usedCores) {
    if (cores >= 48u) {
        gx = 4u; gy = 4u; gz = 3u; usedCores = 48u;
    } else if (cores >= 40u) {
        gx = 4u; gy = 5u; gz = 2u; usedCores = 40u;
    } else if (cores >= 32u) {
        gx = 4u; gy = 4u; gz = 2u; usedCores = 32u;
    } else if (cores >= 24u) {
        gx = 4u; gy = 3u; gz = 2u; usedCores = 24u;
    } else if (cores >= 16u) {
        gx = 4u; gy = 2u; gz = 2u; usedCores = 16u;
    } else if (cores >= 8u) {
        gx = 2u; gy = 2u; gz = 2u; usedCores = 8u;
    } else {
        gx = (cores > 0u) ? cores : 1u;
        gy = 1u; gz = 1u; usedCores = gx;
    }
}

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    const gert::StorageShape *ptrXShape = context->GetInputShape(2);
    const gert::StorageShape *ptrYShape = context->GetInputShape(3);
    const gert::CompileTimeTensorDesc *xDesc = context->GetInputDesc(0);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();

    const uint32_t N = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(0));
    const uint32_t D = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(1));
    const uint32_t M = static_cast<uint32_t>(yShape->GetStorageShape().GetDim(0));
    const uint32_t Rx = static_cast<uint32_t>(ptrXShape->GetStorageShape().GetShapeSize());
    const uint32_t Ry = static_cast<uint32_t>(ptrYShape->GetStorageShape().GetShapeSize());
    const uint32_t minR = (Rx < Ry) ? Rx : Ry;
    const uint32_t numBatches = (minR > 0u) ? (minR - 1u) : 0u;

    const float *attr_r = attrs->GetFloat(0);
    const int64_t *attr_k = attrs->GetInt(1);
    const bool *attr_ignore = attrs->GetBool(2);

    const float r = attr_r ? *attr_r : 1.0f;
    const int64_t kRaw = attr_k ? *attr_k : 32;
    const uint32_t K = (kRaw > 0) ? static_cast<uint32_t>(kRaw) : 0u;
    const uint32_t ignoreSame = (attr_ignore && *attr_ignore) ? 1u : 0u;
    const float r2 = r * r;
    uint32_t rBits, r2Bits;
    std::memcpy(&rBits, &r, sizeof(rBits));
    std::memcpy(&r2Bits, &r2, sizeof(r2Bits));
    const bool positiveRadius = rBits > 0u && rBits <= 0x7f800000u;
    const uint32_t rZero = rBits == 0u || (rBits >= 0x80000000u && rBits <= 0xff800000u);
    // An expanded coordinate box can omit a hit when the FP32 square underflows or overflows.
    const bool scanRange = positiveRadius && (r2Bits < 0x00800000u || r2Bits == 0x7f800000u);

    const ge::DataType dtype_x = xDesc->GetDataType();
    const uint32_t tplD = (D == 2u || D == 3u) ? D : 0u;
    const uint32_t fastD = scanRange ? 0u : tplD;
    const uint32_t E = M * K;

    // Fast-return MODE=4/5 BEFORE GetPlatformInfo() (minimal instructions on TC1/2/7/8/13!)
    if (__builtin_expect(fastD != 0u && !rZero && K > 0u && K <= 64u && N > 0u && N <= 512u &&
                         M > 0u && M <= 512u, 1)) {
        if (tplD == 2u && K == 1u && Rx == 3u && Ry == 3u && !ignoreSame && N <= 128u && M <= 124u && (M & 3u) == 0u) {
            uint32_t maxC = M >> 2;
            uint32_t blockDim = (maxC < 5u) ? maxC : 5u;
            ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dtype_x), 2u, 4u);
            RadiusTilingData *tiling = context->GetTilingData<RadiusTilingData>();
            tiling->N = N;
            tiling->M = M;
            tiling->numBatches = 2u;
            tiling->maxNeighbors = 1u;
            tiling->r = positiveRadius ? r : 0.0f;
            tiling->r2 = r2;
            tiling->flags = (2u << 8) | (1u << 16) | (1u << 20) | (1u << 24);
            tiling->totalOutElems = E;
            context->SetBlockDim(blockDim);
            context->GetWorkspaceSizes(1)[0] = 0u;
            return ge::GRAPH_SUCCESS;
        }
        if (tplD == 3u && Rx == 2u && Ry == 2u && (K == 8u || K == 16u || K == 32u || K == 64u)) {
            const uint32_t alignedN = (N + 63u) & ~63u;
            const uint32_t planeRows = 8192u / alignedN;
            uint32_t blockDim = 1u;
            if (K <= 16u) {
                const uint32_t panelRows = (planeRows < 32u) ? planeRows : 32u;
                const uint32_t panelCores = (M + panelRows - 1u) / panelRows;
                const uint32_t shortCores = (M + 14u) / 15u;
                blockDim = (shortCores < 10u) ? shortCores : 10u;
                if (blockDim < panelCores) blockDim = panelCores;
                if (blockDim > M) blockDim = M;
            } else {
                const uint32_t outRows = 1024u / K;
                const uint32_t panelRows = (planeRows < outRows) ? planeRows : outRows;
                const uint32_t panelCores = (M + panelRows - 1u) / panelRows;
                uint32_t wantCores = (M + 15u) / 16u; // M=512 -> blockDim=32 (empirical optimum!)
                if (wantCores > 32u) wantCores = 32u;
                blockDim = (panelCores > wantCores) ? panelCores : wantCores;
                if (blockDim > 32u) blockDim = 32u;
                if (blockDim > M) blockDim = M;
            }
            if (blockDim == 0u) blockDim = 1u;
            ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dtype_x), 3u, 5u);
            RadiusTilingData *tiling = context->GetTilingData<RadiusTilingData>();
            tiling->N = N;
            tiling->M = M;
            tiling->numBatches = 1u;
            tiling->maxNeighbors = K;
            tiling->r = positiveRadius ? r : 0.0f;
            tiling->r2 = r2;
            tiling->flags = ignoreSame | (3u << 8) | (1u << 16) | (1u << 20) | (1u << 24);
            tiling->totalOutElems = E;
            context->SetBlockDim(blockDim);
            context->GetWorkspaceSizes(1)[0] = 0u;
            return ge::GRAPH_SUCCESS;
        }
    }

    static uint32_t g_cachedAivCores = 0u;
    if (__builtin_expect(g_cachedAivCores == 0u, 0)) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t aiv = platform.GetCoreNumAiv();
        if (aiv <= 0) aiv = 40;
        g_cachedAivCores = static_cast<uint32_t>(aiv);
    }
    const uint32_t aivCores = g_cachedAivCores;

    uint32_t mode = 1u;
    uint32_t gx = 1u, gy = 1u, gz = 1u;
    uint32_t blockDim = 1u;
    uint32_t ownLines = 0u;

    if (K == 0u || M == 0u) {
        mode = 1u;
        blockDim = 1u;
    } else if (rZero || N == 0u || numBatches == 0u) {
        mode = 1u;
        uint32_t chunks = (2u * E + 4095u) / 4096u;
        blockDim = (chunks < aivCores) ? (chunks > 0u ? chunks : 1u) : aivCores;
    } else if (fastD == 2u && Rx == 2u && Ry == 2u && K == 4u && ignoreSame == 0u && N >= 512u && M >= 512u && ((E & 3u) == 0u)) {
        // MODE=2 (TC6/TC12): 100% Pure AIV_ONLY Local 8x8 Tier32 K=4 + Full In-UB X (ws=0B, ZERO SyncAll!)
        mode = 2u;
        uint32_t maxC = (M + 3u) >> 2;
        if (maxC == 0u) maxC = 1u;
        blockDim = (maxC < aivCores) ? maxC : aivCores;
    } else if (fastD == 3u && Rx == 2u && Ry == 2u && ignoreSame == 0u && N >= 1024u && M >= 256u && M <= 2048u && K <= 32u && ((K & 3u) == 0u)) {
        // MODE=6 (TC3 / TC9): Dedicated <7.5KB Leaf 3D Small-M Engine (numSub=1, TILE=2048, AIV_ONLY, ws=0B!)
        mode = 6u;
        FactorCores3D(aivCores, gx, gy, gz, blockDim);
    } else if (fastD == 3u && Rx == 2u && Ry == 2u && N >= 4096u && N <= 65535u && M > 2048u &&
               ((K == 8u && M <= 24000u) || (K == 16u && ignoreSame == 0u && M <= 6000u))) {
        // MODE=7 (TC4 / TC10, K=8) & MODE=8 (TC5 / TC11, K=16): Single-Solve <16KB L1I Uniform 3D Engine (AIV_ONLY, ws=0B!)
        mode = (K == 8u) ? 7u : 8u;
        FactorCores3D(aivCores, gx, gy, gz, blockDim);
    } else {
        mode = 1u;
        if ((E & 3u) != 0u) {
            if (tplD != 0u && K <= 32u && M >= 64u && N <= 3584u) {
                uint32_t bursts = (M + 3u) >> 2;
                blockDim = (bursts < aivCores) ? bursts : aivCores;
                if (blockDim > 1u) ownLines = 1u;
            } else {
                blockDim = 1u;
            }
        } else {
            uint64_t work = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
            if (work <= 32768ULL) {
                uint32_t cap = (aivCores < 8u) ? aivCores : 8u;
                uint32_t maxC = ((K & 3u) == 0u) ? M : ((M + 3u) >> 2);
                if (maxC == 0u) maxC = 1u;
                blockDim = (maxC < cap) ? maxC : cap;
            } else {
                uint32_t maxCores = ((K & 3u) == 0u) ? M : ((M + 3u) >> 2);
                if (maxCores == 0u) maxCores = 1u;
                blockDim = (maxCores < aivCores) ? maxCores : aivCores;
            }
        }
    }

    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dtype_x), tplD, mode);

    RadiusTilingData *tiling = context->GetTilingData<RadiusTilingData>();
    tiling->N = N;
    tiling->M = M;
    tiling->numBatches = numBatches;
    tiling->maxNeighbors = K;
    tiling->r = positiveRadius ? r : 0.0f;
    tiling->r2 = r2;
    tiling->flags = ignoreSame | (rZero << 1) | (ownLines << 2) | ((D & 0xFFu) << 8)
                  | ((gx & 0xFu) << 16) | ((gy & 0xFu) << 20) | ((gz & 0xFu) << 24);
    tiling->totalOutElems = M * K;

    context->SetBlockDim(blockDim);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    // ALL MODES (0, 1, 2, 3): STRICTLY 0 B workspace!!
    currentWorkspace[0] = 0u;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (!yShape || !outShape || !attrs) {
        return GRAPH_FAILED;
    }
    const int64_t *attr_k = attrs->GetInt(1);
    int64_t K = attr_k ? *attr_k : 32;
    if (K < 0) K = 0;
    int64_t M = yShape->GetDim(0);
    outShape->SetDimNum(2);
    outShape->SetDim(0, 2);
    outShape->SetDim(1, M * K);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Radius : public OpDef {
public:
    explicit Radius(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("ptr_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("ptr_y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("r").AttrType(OPTIONAL).Float(1.0);
        this->Attr("max_num_neighbors").AttrType(OPTIONAL).Int(32);
        this->Attr("ignore_same_index").AttrType(OPTIONAL).Bool();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(Radius);
}  // namespace ops
