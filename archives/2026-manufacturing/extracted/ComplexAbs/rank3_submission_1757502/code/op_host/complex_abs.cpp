// Generic range-based host tiling for ComplexAbs on Ascend 910B.
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/complex_abs_tiling.h"
#include "../op_kernel/tiling_key_complex_abs.h"

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const gert::Tensor *tensor_src = context->GetRequiredInputTensor(0);
        ge::DataType dtype_src = tensor_src->GetDataType();
        uint64_t length_src = tensor_src->GetShapeSize();
        uint32_t DT_SRC = static_cast<uint32_t>(dtype_src);

        const uint32_t aicCores = platform.GetCoreNumAic() > 0 ? uint32_t(platform.GetCoreNumAic()) : 1U;
        const uint32_t aivCores = platform.GetCoreNumAiv() > 0 ? uint32_t(platform.GetCoreNumAiv()) : aicCores;
        const uint32_t coreLimit20 = aicCores < 20U ? aicCores : 20U;
        const uint32_t coreLimit40 = aivCores <= 40U ? aivCores : 40U;

        // Regime 4: Large tensors (>= 2.5M complex64 = >= 20 MiB input) saturate all AIVs
        // using 2-in 2-out full-UB streaming (TILE = 7680).
        if (length_src >= 2500000ULL) {
            uint32_t cores = coreLimit40;
            uint64_t per_core = ((length_src + cores - 1ULL) / cores + 63ULL) / 64ULL * 64ULL;
            if ((per_core & 255ULL) == 0ULL) per_core += 64ULL;
            if (cores > 1U && length_src <= per_core * (cores - 1ULL)) {
                cores = uint32_t((length_src + per_core - 1ULL) / per_core);
            }
            auto raw = context->GetRawTilingData();
            auto *dst = reinterpret_cast<uint64_t *>(raw->GetData());
            dst[0] = length_src;
            dst[1] = per_core;
            raw->SetDataSize(16);
            ASCENDC_TPL_SEL_PARAM(context, DT_SRC, 4U);
            context->SetBlockDim(cores);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }

        // Regime 0: Small tensors (<= 2048 elements, <= 16 KiB input) run on 1 core to avoid
        // multi-core launch overhead; compact 4B dynamic tiling payload.
        if (length_src <= 2048ULL) {
            auto raw = context->GetRawTilingData();
            *reinterpret_cast<uint32_t *>(raw->GetData()) = static_cast<uint32_t>(length_src);
            raw->SetDataSize(4);
            ASCENDC_TPL_SEL_PARAM(context, DT_SRC, 0U);
            context->SetBlockDim(1U);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }

        // Medium tensors: 4 cores for <= 16384 elements, single-wave 20 cores (1 AIV/AIC) above.
        uint32_t cores = (length_src <= 16384ULL) ? (coreLimit20 >= 4U ? 4U : coreLimit20) : coreLimit20;
        uint64_t per_core = ((length_src + cores - 1ULL) / cores + 63ULL) / 64ULL * 64ULL;
        // Avoid 2 KiB stride bank conflicts across 16+ concurrent cores.
        if (cores >= 16U && (per_core & 255ULL) == 0ULL) {
            per_core += 64ULL;
        }
        if (cores > 1U && length_src <= per_core * (cores - 1ULL)) {
            cores = uint32_t((length_src + per_core - 1ULL) / per_core);
        }

        // Range-based mode selection driven purely by per-core UB capacity and burst geometry:
        //   Mode 1: per_core <= 8192  (<= 96 KiB total UB; single-tile or 2-chunk burst)
        //   Mode 2: per_core <= 15680 (<= 184 KiB total UB; 5-tile dedicated-UB zero-reuse pipeline)
        //   Mode 3: per_core <= 65536 (4-in 4-out 180 KiB UB streaming ring, 1536 + 3840*k)
        //   Mode 4: per_core >  65536 (2-in 2-out 180 KiB UB streaming ring, TILE = 7680)
        uint32_t kernelMode = 4U;
        if (per_core <= 8192ULL) {
            kernelMode = 1U;
        } else if (per_core <= 15680ULL) {
            kernelMode = 2U;
        } else if (per_core <= 65536ULL) {
            kernelMode = 3U;
        }

        auto raw = context->GetRawTilingData();
        if (kernelMode == 4U) {
            auto *dst = reinterpret_cast<uint64_t *>(raw->GetData());
            dst[0] = length_src;
            dst[1] = per_core;
            raw->SetDataSize(16);
        } else {
            auto *dst = reinterpret_cast<uint32_t *>(raw->GetData());
            dst[0] = static_cast<uint32_t>(length_src);
            dst[1] = static_cast<uint32_t>(per_core);
            raw->SetDataSize(8);
        }
        ASCENDC_TPL_SEL_PARAM(context, DT_SRC, kernelMode);
        context->SetBlockDim(cores);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) { return GRAPH_SUCCESS; }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) { return GRAPH_SUCCESS; }
}  // namespace ge

namespace ops {
    class ComplexAbs : public OpDef {
    public:
        explicit ComplexAbs(const char *name) : OpDef(name) {
            this->Input("src").ParamType(REQUIRED).DataType({ge::DT_COMPLEX64}).Format({ge::FORMAT_ND});
            this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            ops::OpAICoreConfig cfg;
            cfg.DynamicCompileStaticFlag(false)
               .DynamicFormatFlag(false)
               .DynamicRankSupportFlag(false)
               .DynamicShapeSupportFlag(true)
               .NeedCheckSupportFlag(false)
               .PrecisionReduceFlag(false);
            this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b", cfg);
        }
    };
    OP_ADD(ComplexAbs);
}  // namespace ops
