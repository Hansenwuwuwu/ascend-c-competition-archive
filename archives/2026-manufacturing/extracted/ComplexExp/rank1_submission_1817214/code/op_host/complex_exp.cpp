#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/complex_exp_tiling.h"
#include "../op_kernel/tiling_key_complex_exp.h"

static_assert(ge::DT_COMPLEX64 == 16, "GE dtype ABI changed");
static_assert(ge::DT_FLOAT16 == 1, "GE dtype ABI changed");
static_assert(ge::DT_FLOAT == 0, "GE dtype ABI changed");

namespace optiling {
    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        const auto dtype = context->GetInputDesc(0)->GetDataType();
        const auto &shape = context->GetInputShape(0)->GetStorageShape();
        const uint64_t length = static_cast<uint64_t>(shape.GetShapeSize());
        const uint32_t DT_X = static_cast<uint32_t>(dtype);

        if (__builtin_expect(length == 1ULL, 0)) {
            uint32_t KERNEL_PATH = kFb0;
            if (dtype == ge::DT_FLOAT16) KERNEL_PATH = kHalfSingletonNoTiling;
            else if (dtype == ge::DT_FLOAT) KERNEL_PATH = kFloatSingletonNoTiling;
            else if (dtype == ge::DT_COMPLEX64) KERNEL_PATH = kComplex64SingletonNoTiling;
            if (KERNEL_PATH != kFb0) {
                auto *tiling = context->GetRawTilingData();
                if (tiling == nullptr) return ge::GRAPH_FAILED;
                tiling->SetDataSize(0);
                ASCENDC_TPL_SEL_PARAM(context, DT_X, KERNEL_PATH);
                context->SetBlockDim(1U);
                context->GetWorkspaceSizes(1)[0] = 0;
                return ge::GRAPH_SUCCESS;
            }
        }

        const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t groupSize = 32 / ge::GetSizeByDataType(dtype);
        const uint64_t groups = (length + groupSize - 1) / groupSize;
        const uint32_t minGroups = dtype == ge::DT_COMPLEX64 ? 8 : 32;
        const uint32_t coreNum = platform.GetCoreNumAiv();
        const uint32_t blocks = std::max<uint64_t>(1, std::min<uint64_t>(coreNum,
            (groups + minGroups - 1) / minGroups));
        uint32_t KERNEL_PATH = kFb0;
        uint32_t launchBlocks = blocks;
        bool needsShortLengthTiling = false;

        if (dtype == ge::DT_FLOAT16) {
            if (length == 1ULL) {
                KERNEL_PATH = kHalfSingletonNoTiling;
                launchBlocks = 1U;
            } else if (length >= 2ULL && length <= 128ULL) {
                KERNEL_PATH = kHalfShortNoTiling;
                launchBlocks = (length >= 65ULL && length <= 127ULL && (length & 31ULL) != 0ULL && coreNum >= 2U) ? 2U : 1U;
                needsShortLengthTiling = true;
            } else if ((length & 127ULL) == 0ULL) {
                uint64_t ubBytes = 0;
                platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
                if (length >= 65536ULL && length <= 262144ULL && coreNum >= kHalfMed64kWorkers && ubBytes >= 96512ULL) {
                    KERNEL_PATH = kHalfWhole512RotatingOutput;
                    launchBlocks = kHalfMed64kWorkers;
                } else if (length > 262144ULL && length <= 1048576ULL && coreNum >= kHalfMed256kWorkers && ubBytes >= 191000ULL) {
                    KERNEL_PATH = kHalfMatrixRotatingOutput;
                    launchBlocks = kHalfMed256kWorkers;
                } else if (length > 1048576ULL && length <= 16777216ULL && coreNum >= kHalfLargeWorkers && ubBytes >= 192768ULL) {
                    KERNEL_PATH = kHalfLargeDualVectorRelease;
                    launchBlocks = kHalfLargeWorkers;
                }
            }
        } else if (dtype == ge::DT_FLOAT) {
            if (length == 1ULL) {
                KERNEL_PATH = kFloatSingletonNoTiling;
                launchBlocks = 1U;
            } else if (length >= 2ULL && length <= 128ULL) {
                KERNEL_PATH = kFloatShortNoTiling;
                launchBlocks = (length > 64ULL && (length & 7ULL) != 0ULL && coreNum >= 2U) ? 2U : 1U;
                needsShortLengthTiling = true;
            } else if ((length & 63ULL) == 0ULL) {
                uint64_t ubBytes = 0;
                platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
                if (length >= 16384ULL && length <= 1048576ULL && ubBytes >= 195584ULL) {
                    if (length <= 262144ULL && coreNum >= kFloatMed64kWorkers) {
                        KERNEL_PATH = kFloatMed64kTo256k;
                        launchBlocks = (length <= 32768ULL) ? 10U : kFloatMed64kWorkers;
                    } else if (length > 262144ULL && coreNum >= kFloatMed256kWorkers) {
                        KERNEL_PATH = kFloatMed256kTo1M;
                        launchBlocks = kFloatMed256kWorkers;
                    }
                } else if (length > kFloatLargeMinElements && length <= kFloatLargeMaxElements &&
                           coreNum >= kFloatLargeWorkers && ubBytes >= kFloatLargeRequiredUb) {
                    KERNEL_PATH = kFloatLargeDualVectorRelease;
                    launchBlocks = kFloatLargeWorkers;
                }
            }
        } else if (dtype == ge::DT_COMPLEX64) {
            if (length == 1ULL) {
                KERNEL_PATH = kComplex64SingletonNoTiling;
                launchBlocks = 1U;
            } else if (length >= 2ULL && length <= 128ULL) {
                KERNEL_PATH = kComplex64ShortNoTiling;
                launchBlocks = (length > 16ULL && (length & 3ULL) != 0ULL && coreNum >= 2U) ? 2U : 1U;
                needsShortLengthTiling = true;
            } else if ((length & 63ULL) == 0ULL) {
                uint64_t ubBytes = 0;
                platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
                if (length >= 65536ULL && length <= kC64LargeMaxLength &&
                    coreNum >= 20U && ubBytes >= kC64LargeRequiredUb) {
                    KERNEL_PATH = kC64LargeDualVectorRelease;
                    if (length <= 262144ULL) {
                        launchBlocks = coreNum >= 24U ? 24U : coreNum;
                    } else if (length <= 1048576ULL) {
                        launchBlocks = coreNum >= 28U ? 28U : coreNum;
                    } else {
                        launchBlocks = coreNum >= kC64LargeWorkers ? kC64LargeWorkers : coreNum;
                    }
                }
            }
        }

        if (KERNEL_PATH == kFb0) {
            auto *tiling = context->GetTilingData<ComplexExpTilingData>();
            if (tiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            tiling->readBypassOffset = 0ULL;
            tiling->length = length;
        } else if (KERNEL_PATH == kC64MedB28 || KERNEL_PATH == kC64MedB29 ||
                   KERNEL_PATH == kC64LargeDualVectorRelease) {
            auto *tiling = context->GetRawTilingData();
            if (tiling == nullptr || tiling->GetCapacity() < sizeof(uint64_t)) {
                return ge::GRAPH_FAILED;
            }
            const uint32_t totalGroups = static_cast<uint32_t>(length >> 6);
            const uint32_t baseGroups = totalGroups / launchBlocks;
            const uint32_t extraCores = totalGroups % launchBlocks;
            *static_cast<uint64_t *>(tiling->GetData()) =
                static_cast<uint64_t>(baseGroups) | (static_cast<uint64_t>(extraCores) << 20);
            tiling->SetDataSize(sizeof(uint64_t));
        } else if (KERNEL_PATH == kHalfWhole512RotatingOutput ||
                   KERNEL_PATH == kHalfMatrixRotatingOutput) {
            auto *tiling = context->GetRawTilingData();
            if (tiling == nullptr || tiling->GetCapacity() < sizeof(uint64_t)) {
                return ge::GRAPH_FAILED;
            }
            const uint64_t groups512 = length >> 8;
            const uint32_t totalWaves = (KERNEL_PATH == kHalfWhole512RotatingOutput) ? 3U : 6U;
            const uint32_t gWave = static_cast<uint32_t>(groups512 / (totalWaves * launchBlocks));
            const uint32_t remTail = static_cast<uint32_t>(groups512 - (totalWaves - 1U) * launchBlocks * gWave);
            const uint32_t tBase = remTail / launchBlocks;
            const uint32_t tExtra = remTail % launchBlocks;
            const uint32_t odd128 = static_cast<uint32_t>((length >> 7) & 1ULL);
            const uint64_t meta = static_cast<uint64_t>(gWave | (tBase << 6) | (tExtra << 12) | (odd128 << 17));
            *static_cast<uint64_t *>(tiling->GetData()) = meta;
            tiling->SetDataSize(sizeof(uint64_t));
        } else if (KERNEL_PATH == kHalfLargeDualVectorRelease) {
            auto *tiling = context->GetRawTilingData();
            if (tiling == nullptr || tiling->GetCapacity() < sizeof(uint64_t)) {
                return ge::GRAPH_FAILED;
            }
            const uint32_t grainShift = ((length & 2047ULL) == 0ULL) ? 11U : 7U;
            const uint32_t totalGroups = static_cast<uint32_t>(length >> grainShift);
            const uint32_t baseGroups = totalGroups / 20U;
            const uint32_t extraCores = totalGroups % 20U;
            const uint64_t meta = static_cast<uint64_t>(baseGroups | (extraCores << 20) | (grainShift << 26));
            *static_cast<uint64_t *>(tiling->GetData()) = meta;
            tiling->SetDataSize(sizeof(uint64_t));
        } else if (KERNEL_PATH == kFloatLargeDualVectorRelease || KERNEL_PATH == kFloatMed256kTo1M) {
            auto *tiling = context->GetRawTilingData();
            if (tiling == nullptr || tiling->GetCapacity() < sizeof(uint64_t)) {
                return ge::GRAPH_FAILED;
            }
            const uint32_t stepLines = (KERNEL_PATH == kFloatLargeDualVectorRelease) ? 620U : 420U;
            const uint32_t totalLines = static_cast<uint32_t>(length >> 7);
            const uint32_t fullTiles = totalLines / stepLines;
            const uint32_t remLines = totalLines - fullTiles * stepLines;
            const uint32_t rBase = remLines / 20U;
            const uint32_t rExtra = remLines % 20U;
            const uint32_t odd64 = static_cast<uint32_t>((length >> 6) & 1ULL);
            const uint64_t meta = static_cast<uint64_t>(fullTiles | (rBase << 8) | (rExtra << 15) | (odd64 << 20));
            *static_cast<uint64_t *>(tiling->GetData()) = meta;
            tiling->SetDataSize(sizeof(uint64_t));
        } else if (KERNEL_PATH == kFloatMed64kTo256k) {
            auto *tiling = context->GetRawTilingData();
            if (tiling == nullptr || tiling->GetCapacity() < sizeof(uint64_t)) {
                return ge::GRAPH_FAILED;
            }
            const uint64_t lines = length >> 7;
            const uint32_t baseLines = static_cast<uint32_t>(lines / launchBlocks);
            const uint32_t extraLines = static_cast<uint32_t>(lines % launchBlocks);
            const uint32_t odd64 = static_cast<uint32_t>((length >> 6) & 1ULL);
            const uint64_t meta = static_cast<uint64_t>(baseLines | (extraLines << 12) | (odd64 << 18));
            *static_cast<uint64_t *>(tiling->GetData()) = meta;
            tiling->SetDataSize(sizeof(uint64_t));
        } else if (needsShortLengthTiling) {
            auto *tiling = context->GetRawTilingData();
            if (tiling == nullptr || tiling->GetCapacity() < sizeof(uint64_t)) {
                return ge::GRAPH_FAILED;
            }
            *static_cast<uint64_t *>(tiling->GetData()) = length;
            tiling->SetDataSize(sizeof(uint64_t));
        } else {
            auto *tiling = context->GetRawTilingData();
            if (tiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            tiling->SetDataSize(0);
        }

        ASCENDC_TPL_SEL_PARAM(context, DT_X, KERNEL_PATH);
        context->SetBlockDim(launchBlocks);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        *context->GetOutputShape(0) = *context->GetInputShape(0);
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, context->GetInputDataType(0));
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class ComplexExp : public OpDef {
    public:
        explicit ComplexExp(const char *name) : OpDef(name) {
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
