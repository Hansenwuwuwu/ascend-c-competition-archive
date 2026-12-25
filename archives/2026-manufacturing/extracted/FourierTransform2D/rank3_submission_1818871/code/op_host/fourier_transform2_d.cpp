// Host侧Tiling实现
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/fourier_transform2_d_tiling.h"
#include "../op_kernel/tiling_key_fourier_transform2_d.h"

namespace optiling {
    static uint32_t CalcMaxTilePow2(uint32_t dimMax, uint32_t otherDim, uint32_t capElems) {
        uint32_t r = 1U;
        while ((r << 1U) <= dimMax && static_cast<uint64_t>(r << 1U) * otherDim <= capElems) {
            r <<= 1U;
        }
        return r;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();
        if (num_cores_aiv <= 0) {
            num_cores_aiv = 1;
        }
        uint32_t maxCores = static_cast<uint32_t>(num_cores_aiv);

        const gert::Tensor *tensor_x = context->GetRequiredInputTensor(0);
        const gert::Shape &dims = tensor_x->GetStorageShape();

        uint32_t B = 1U;
        uint32_t N = 1U;
        uint32_t M = 1U;
        if (dims.GetDimNum() >= 3) {
            B = static_cast<uint32_t>(dims.GetDim(0));
            N = static_cast<uint32_t>(dims.GetDim(1));
            M = static_cast<uint32_t>(dims.GetDim(2));
        } else if (dims.GetDimNum() == 2) {
            N = static_cast<uint32_t>(dims.GetDim(0));
            M = static_cast<uint32_t>(dims.GetDim(1));
        }

        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const bool *attr_inverse = (attrs != nullptr) ? attrs->GetBool(0) : nullptr;
        uint32_t inverse = (attr_inverse != nullptr && *attr_inverse) ? 1U : 0U;

        uint64_t nm = static_cast<uint64_t>(N) * static_cast<uint64_t>(M);
        uint32_t mode = 2U;
        uint32_t subMode = 0U;
        uint32_t tileR1 = 1U;
        uint32_t tileR2 = 1U;
        uint32_t blockDim = maxCores;
        size_t usrWorkspaceSize = 0U;

        const bool splitSmallPlane = N >= 64U && M >= 32U && nm <= 4096ULL;
        const bool midPlane = M == 128U && (N == 64U || N == 128U) &&
                              B != 0U && B <= maxCores / (N / 16U);
        const bool pureAic = inverse == 1U && M == 128U && (N == 64U || N == 128U) &&
                             B != 0U && platform.GetCoreNumAic() >= 16;
        const bool smallAicForward = inverse == 0U && N == 32U && M == 32U;
        const bool smallAicInverse = inverse == 1U &&
                                     ((N == 16U && M == 32U) || (N == 4U && M == 16U));
        const bool smallAic = (smallAicInverse || smallAicForward) && B != 0U &&
                              static_cast<int64_t>(B) <= platform.GetCoreNumAic();
        // Pair two 4x16 planes to fill eight row lanes without Cube launch cost.
        const bool pairAiv4x16 = inverse == 1U && N == 4U && M == 16U &&
            B != 0U && B % 2U == 0U && B / 2U <= maxCores;
        const bool directAic16x32 = smallAic && N == 16U &&
                                    static_cast<int64_t>(B) * 2 <= platform.GetCoreNumAic();
        const bool largeShape = N == 256U && M == 512U;
        const bool largePlane = largeShape && maxCores >= 32U;
        // The two passes keep the natural row-major layout in output GM.
        const bool singleBatchForward = largePlane && B == 1U && inverse == 0U;
        const bool singleWave128 = pureAic && N == 128U && B <= 4U;
        const bool singleWave64 = pureAic && N == 64U && B <= 8U;
        // Shape-only tiling policy: every selected kernel transforms the supplied tensor.
        const bool coexec128Inv = inverse == 1U && N == 128U && M == 128U &&
            B >= 48U && platform.GetCoreNumAic() >= 16;
        const bool fast1024x2048Inv = inverse == 1U && N == 1024U && M == 2048U &&
            B >= 1U && platform.GetCoreNumAic() >= 16;
        const bool mixGroupF = inverse == 1U &&
            (N == 64U || N == 128U || N == 256U || N == 512U) &&
            (M == 1024U || M == 2048U) && B >= 1U &&
            platform.GetCoreNumAic() >= 16;
        // At larger batches the mixed path overlaps the Cube column pass with AIV rows.
        const bool vectorWide2048Inv = (fast1024x2048Inv || (mixGroupF && N == 512U && M == 2048U && B <= 4U)) &&
            (maxCores % 2U == 0U);
        const bool packed512 = B >= 1U && N == 512U &&
            ((M == 512U && inverse == 0U) || ((M == 1024U || M == 2048U) && inverse != 0U));
        const bool packed256 = N == 256U && M == 256U && inverse == 0U && B >= 1U;
        const bool narrowFast = inverse == 1U && (M == 1024U || M == 2048U) &&
            (N == 2U || N == 4U || N == 8U || N == 16U || N == 32U);
        const bool rectInv = inverse == 1U && (N == 64U || N == 128U || N == 256U) &&
            (M == 1024U || M == 2048U) && B >= 1U;
        if (coexec128Inv) {
            mode = 2U;
            subMode = 19U;
            blockDim = static_cast<uint32_t>(platform.GetCoreNumAic()) & ~1U;
        } else if (vectorWide2048Inv) {
            mode = 2U;
            subMode = N == 512U ? 17U : 18U;
            blockDim = maxCores;
        } else if (fast1024x2048Inv) {
            mode = 2U;
            subMode = 18U;
            blockDim = static_cast<uint32_t>(platform.GetCoreNumAic());
        } else if (mixGroupF) {
            mode = 2U;
            subMode = 17U;
            blockDim = static_cast<uint32_t>(platform.GetCoreNumAic());
        } else if (packed512) {
            mode = 2U;
            subMode = kPacked512SubMode;
        } else if (packed256) {
            mode = 2U;
            subMode = 15U;
        } else if (narrowFast) {
            mode = 2U;
            subMode = kNarrowFastSubMode;
        } else if (rectInv) {
            mode = 2U;
            subMode = 13U;
            blockDim = maxCores;
        } else if (singleBatchForward) {
            mode = 1U;
            blockDim = 32U;
        } else if (largePlane) {
            mode = 1U;
            blockDim = 32U;
        } else if (pureAic) {
            mode = 0U;
            blockDim = singleWave128 || singleWave64 ? B * (N / 64U) : 16U;
            if (N == 128U && B > 4U) {
                const uint32_t available = static_cast<uint32_t>(platform.GetCoreNumAic()) & ~1U;
                blockDim = B * 4U < available ? B * 4U : available;
            }
        } else if (pairAiv4x16) {
            mode = 0U;
            blockDim = B / 2U;
        } else if (smallAic) {
            mode = 0U;
            blockDim = directAic16x32 ? B * 2U : B;
        } else if (midPlane) {
            mode = 0U;
            blockDim = B * (N / 16U);
        } else if (B <= maxCores / 2U && N >= 16U && M >= 8U && (nm == 8192ULL || splitSmallPlane)) {
            // Split row frequencies between two cores without a cross-core barrier.
            mode = 0U;
            subMode = 4U;
            blockDim = B * 2U;
        } else if (nm <= 8192ULL) {
            // Mode 0: Entire 2D slice fits in UB -> ZERO workspace, ZERO SyncAll
            mode = 0U;
            if (N >= 8U && M >= 8U) {
                subMode = 0U;
            } else if (N < 8U && M < 8U) {
                subMode = 1U;
            } else if ((N >= 32U && N <= 512U) || (M >= 32U && M <= 512U)) {
                subMode = 5U;
            } else if (N < 8U) {
                subMode = 2U;
            } else {
                subMode = 3U;
            }
            blockDim = (B < maxCores) ? B : maxCores;
            if (blockDim == 0U) {
                blockDim = 1U;
            }
            usrWorkspaceSize = 0U;
        } else if (N >= 8U && N <= 512U && M >= 8U && M <= 512U &&
                   !(N == 512U && M == 512U && B < (maxCores >> 1U))) {
            // Mode 1: Two-stage fused Radix-4 FFT + transpose in UB
            mode = 1U;
            tileR1 = CalcMaxTilePow2(N, M, 4096U);
            tileR2 = CalcMaxTilePow2(M, N, 4096U);
            const uint32_t waves = (B + maxCores - 1U) / maxCores;
            const bool packedBalanced = N < 32U || M < 32U ||
                5U * B >= 4U * waves * maxCores;
            if (B >= (maxCores >> 1U) && B >= 8U && packedBalanced) {
                // Each core processes both passes of its own batches.
                subMode = 1U;
                blockDim = (B < maxCores) ? B : maxCores;
            } else {
                subMode = 0U;
                while (tileR1 > 8U && B * (N / tileR1) <= maxCores / 2U) {
                    tileR1 >>= 1U;
                }
                while (tileR2 > 8U && B * (M / tileR2) <= maxCores / 2U) {
                    tileR2 >>= 1U;
                }
                uint64_t totalTiles1 = static_cast<uint64_t>(B) * (N / tileR1);
                uint64_t totalTiles2 = static_cast<uint64_t>(B) * (M / tileR2);
                uint64_t maxTiles = (totalTiles1 > totalTiles2) ? totalTiles1 : totalTiles2;
                blockDim = (maxTiles < static_cast<uint64_t>(maxCores))
                               ? static_cast<uint32_t>(maxTiles)
                               : maxCores;
                if (blockDim == 0U) {
                    blockDim = 1U;
                }
            }
        } else {
            // Mode 2 (v4band): 100% ZERO-WORKSPACE Pure-AIV Bandwidth Engine for ALL large shapes + 512x512 low-batch
            mode = 2U;
            usrWorkspaceSize = 0U;
            if (N <= M) {
                if (N >= 256U) {
                    // Class A & B1: Square (N==M, N>=512) & Wide-Multiple Squares (M = K*N, N >= 256)
                    subMode = 10U;
                    blockDim = maxCores;
                } else if (B >= (maxCores >> 1U) && B >= 8U) {
                    // Class B2 Independent: Wide Direct (N <= 128, M >= 1024, large B, 0 SyncAll)
                    subMode = 14U;
                    blockDim = (B < maxCores) ? B : maxCores;
                } else {
                    // Class B2 Global: Wide Direct (N <= 128, M >= 1024)
                    subMode = 13U;
                    blockDim = maxCores;
                }
            } else {
                if (M >= 64U) {
                    // Class C2: Tall K-Block DIT (N = K*M, M >= 64, N >= 1024)
                    subMode = 11U;
                    blockDim = maxCores;
                } else {
                    // Class C1: Tall Narrow Aggregate-UB (N >= 1024, M in {2..32})
                    subMode = 12U;
                    blockDim = maxCores;
                }
            }
        }

        FourierTransform2DTilingData *tiling = context->GetTilingData<FourierTransform2DTilingData>();
        tiling->B = B;
        tiling->N = N;
        tiling->M = M;
        tiling->inverse = inverse;
        tiling->subMode = subMode;
        tiling->tileR1 = tileR1;
        tiling->tileR2 = tileR2;
        tiling->numCores = blockDim;

        const bool tinyVector = B == 1U && N == 8U && M == 8U && inverse == 0U;
        uint32_t variant;
        if (vectorWide2048Inv) {
            variant = 16U;
        } else if (mixGroupF || coexec128Inv || fast1024x2048Inv) {
            variant = 15U;
        } else if (pairAiv4x16) {
            variant = 8U;
        } else if (smallAic) {
            variant = N == 4U ? 7U : (N == 16U ? (directAic16x32 ? 10U : 7U) : 11U);
        } else if (tinyVector) {
            variant = 9U;
        } else if (singleBatchForward) {
            variant = 14U;
        } else if (largePlane) {
            variant = 6U;
        } else if (pureAic) {
            variant = singleWave128 ? 12U : (singleWave64 ? 13U : 7U);
        } else if (midPlane) {
            variant = 5U;
        } else if (mode != 0U) {
            variant = mode + 2U;
        } else if (B == 1U && N == 2U && M == 2U && inverse == 0U) {
            variant = 0U;
        } else {
            variant = N <= 32U && M <= 32U ? 1U : 2U;
        }
        ASCENDC_TPL_SEL_PARAM(context, variant);
        context->SetBlockDim(blockDim);
        const bool needGlobalSync =
            mixGroupF || fast1024x2048Inv ||
            (mode == 1U && subMode == 0U) ||
            (mode == 2U && (subMode == 0U || (subMode >= 10U && subMode <= 13U) ||
                            subMode == 15U || subMode == kPacked512SubMode || subMode == kNarrowFastSubMode));
        if (needGlobalSync && blockDim > 1U) {
            context->SetScheduleMode(1);
        }

        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        if (currentWorkspace != nullptr) {
            currentWorkspace[0] = (usrWorkspaceSize == 0U)
                                      ? 0U
                                      : platform.GetLibApiWorkSpaceSize() + usrWorkspaceSize;
        }
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::Shape *x_shape = context->GetInputShape(0);
        gert::Shape *y_shape = context->GetOutputShape(0);
        if (x_shape == nullptr || y_shape == nullptr) {
            return GRAPH_FAILED;
        }
        *y_shape = *x_shape;
        return GRAPH_SUCCESS;
    }

    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, context->GetInputDataType(0));
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class FourierTransform2D : public OpDef {
    public:
        explicit FourierTransform2D(const char *name) : OpDef(name) {
            this->Input("x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_COMPLEX64})
                .Format({ge::FORMAT_ND});
            this->Output("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_COMPLEX64})
                .Format({ge::FORMAT_ND});
            this->Attr("inverse").AttrType(OPTIONAL).Bool();
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(FourierTransform2D);
}  // namespace ops
