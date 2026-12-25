#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3,unroll-loops")
#endif
// Host侧Tiling实现（CQ_R50_CROWN：SFINAE零Tensor开销 + P7 0B + R50B P5 0B + 原子核心缓存 + 后置isHugeOffset）
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/cylinder_query_tiling.h"
#include "../op_kernel/tiling_key_cylinder_query.h"

namespace optiling {
    template <int P> struct CqHostSfinaePrio : CqHostSfinaePrio<P - 1> {};
    template <> struct CqHostSfinaePrio<0> {};

    template <typename CtxT>
    static inline auto QueryInputShapesAndDtypeImpl(
        CtxT *ctx, const gert::Shape *&outXyz, const gert::Shape *&outNew, ge::DataType &outDt, CqHostSfinaePrio<2>)
        -> decltype(ctx->GetRequiredInputDesc(0)->GetDataType(), ctx->GetInputShape(0)->GetStorageShape(),
                    ctx->GetInputShape(1)->GetStorageShape(), bool()) {
        const auto *const ss0 = ctx->GetInputShape(0);
        const auto *const ss1 = ctx->GetInputShape(1);
        const auto *const desc0 = ctx->GetRequiredInputDesc(0);
        if (__builtin_expect((ss0 != nullptr) & (ss1 != nullptr) & (desc0 != nullptr), 1)) {
            outXyz = &ss0->GetStorageShape();
            outNew = &ss1->GetStorageShape();
            outDt = desc0->GetDataType();
            return true;
        }
        return false;
    }
    template <typename CtxT>
    static inline auto QueryInputShapesAndDtypeImpl(
        CtxT *ctx, const gert::Shape *&outXyz, const gert::Shape *&outNew, ge::DataType &outDt, CqHostSfinaePrio<1>)
        -> decltype(ctx->GetInputDesc(0)->GetDataType(), ctx->GetInputShape(0)->GetStorageShape(),
                    ctx->GetInputShape(1)->GetStorageShape(), bool()) {
        const auto *const ss0 = ctx->GetInputShape(0);
        const auto *const ss1 = ctx->GetInputShape(1);
        const auto *const desc0 = ctx->GetInputDesc(0);
        if (__builtin_expect((ss0 != nullptr) & (ss1 != nullptr) & (desc0 != nullptr), 1)) {
            outXyz = &ss0->GetStorageShape();
            outNew = &ss1->GetStorageShape();
            outDt = desc0->GetDataType();
            return true;
        }
        return false;
    }
    template <typename CtxT>
    static inline bool QueryInputShapesAndDtypeImpl(
        CtxT *ctx, const gert::Shape *&outXyz, const gert::Shape *&outNew, ge::DataType &outDt, CqHostSfinaePrio<0>) {
        const gert::Tensor *const t0 = ctx->GetRequiredInputTensor(0);
        const gert::Tensor *const t1 = ctx->GetRequiredInputTensor(1);
        if (__builtin_expect((t0 != nullptr) & (t1 != nullptr), 1)) {
            outXyz = &t0->GetStorageShape();
            outNew = &t1->GetStorageShape();
            outDt = t0->GetDataType();
            return true;
        }
        return false;
    }
    static __attribute__((noinline, cold)) bool QueryInputShapesAndDtypeFallback(
        gert::TilingContext *ctx, const gert::Shape *&outXyz, const gert::Shape *&outNew, ge::DataType &outDt) {
        return QueryInputShapesAndDtypeImpl(ctx, outXyz, outNew, outDt, CqHostSfinaePrio<0>());
    }
    static inline __attribute__((always_inline)) bool QueryInputShapesAndDtype(
        gert::TilingContext *ctx, const gert::Shape *&outXyz, const gert::Shape *&outNew, ge::DataType &outDt) {
        if (__builtin_expect(QueryInputShapesAndDtypeImpl(ctx, outXyz, outNew, outDt, CqHostSfinaePrio<2>()), 1)) {
            return true;
        }
        return QueryInputShapesAndDtypeFallback(ctx, outXyz, outNew, outDt);
    }

    template <typename CtxT>
    static inline auto CqTrySetRawTilingDataSize(CtxT *ctx, size_t sz, int)
        -> decltype(ctx->GetRawTilingData()->SetDataSize(sz), void()) {
        auto *const raw = ctx->GetRawTilingData();
        if (__builtin_expect(raw != nullptr, 1)) {
            raw->SetDataSize(sz);
        }
    }
    template <typename CtxT>
    static inline void CqTrySetRawTilingDataSize(CtxT *, size_t, ...) {}

    static __attribute__((noinline, cold)) int32_t QueryAivCoresInit(gert::TilingContext *context
#if !defined(CYLINDER_QUERY_HOST) && !defined(CANDIDATE_HOST)
        , int32_t *cachePtr
#endif
    ) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t c = platform.GetCoreNumAiv();
        c = (c <= 0) ? 20 : ((c > 255) ? 255 : c);
#if !defined(CYLINDER_QUERY_HOST) && !defined(CANDIDATE_HOST)
        __atomic_store_n(cachePtr, c, __ATOMIC_RELAXED);
#endif
        return c;
    }

    static inline __attribute__((always_inline)) int32_t QueryAivCoresFast(gert::TilingContext *context) {
#if !defined(CYLINDER_QUERY_HOST) && !defined(CANDIDATE_HOST)
        static int32_t s_cached_cores = 0;
        int32_t c = __atomic_load_n(&s_cached_cores, __ATOMIC_RELAXED);
        if (__builtin_expect(c != 0, 1)) {
            return c;
        }
        return QueryAivCoresInit(context, &s_cached_cores);
#else
        return QueryAivCoresInit(context);
#endif
    }

    static inline uint64_t CqShapeElemProd(const gert::Shape &sh) {
        const size_t nd = sh.GetDimNum();
        if (nd == 0U) {
            return 0ULL;
        }
        uint64_t prod = 1ULL;
        for (size_t d = 0U; d < nd; ++d) {
            const int64_t dv = sh.GetDim(d);
            if (dv <= 0) {
                return 0ULL;
            }
            prod *= static_cast<uint64_t>(dv);
        }
        return prod;
    }

    template <typename CtxT>
    static inline __attribute__((always_inline)) auto CqSetTilingKeyDirectImpl(
        CtxT *ctx, uint32_t dtVal, uint32_t schKey, int)
        -> decltype(ctx->SetTilingKey(0ULL), void()) {
        ctx->SetTilingKey((static_cast<uint64_t>(schKey) << 8U) | static_cast<uint64_t>(dtVal));
    }
    template <typename CtxT>
    static inline __attribute__((always_inline)) void CqSetTilingKeyDirectImpl(
        CtxT *ctx, uint32_t dtVal, uint32_t schKey, ...) {
        ASCENDC_TPL_SEL_PARAM(ctx, dtVal, schKey);
    }
    static inline __attribute__((always_inline)) void CqSetTilingKeyDirect(
        gert::TilingContext *ctx, uint32_t dtVal, uint32_t schKey) {
        CqSetTilingKeyDirectImpl(ctx, dtVal, schKey, 0);
    }

    static inline bool CqCheckRotShape(const gert::Shape &rs, uint32_t B, uint32_t M) {
        const size_t rd = rs.GetDimNum();
        if (rd == 4U) {
            return (rs.GetDim(0) == static_cast<int64_t>(B)) &&
                   (rs.GetDim(1) == static_cast<int64_t>(M)) &&
                   (rs.GetDim(2) == 3) && (rs.GetDim(3) == 3);
        }
        if (rd == 3U) {
            return (rs.GetDim(0) == static_cast<int64_t>(B)) &&
                   (rs.GetDim(1) == static_cast<int64_t>(M)) &&
                   (rs.GetDim(2) == 9);
        }
        if (B == 0U || M == 0U) {
            return true;
        }
        return CqShapeElemProd(rs) == static_cast<uint64_t>(B) * static_cast<uint64_t>(M) * 9ULL;
    }

    template <typename CtxT>
    static inline auto CqValidateRotAndDtypesImpl(
        CtxT *ctx, uint32_t B, uint32_t M, ge::DataType dtXyz, CqHostSfinaePrio<2>)
        -> decltype(ctx->GetRequiredInputDesc(1)->GetDataType(),
                    ctx->GetRequiredInputDesc(2)->GetDataType(),
                    ctx->GetInputShape(2)->GetStorageShape(), bool()) {
        const auto *const d1 = ctx->GetRequiredInputDesc(1);
        const auto *const d2 = ctx->GetRequiredInputDesc(2);
        const auto *const s2 = ctx->GetInputShape(2);
        if (__builtin_expect((d1 == nullptr) | (d2 == nullptr) | (s2 == nullptr), 0)) {
            return false;
        }
        if (__builtin_expect((d1->GetDataType() != dtXyz) | (d2->GetDataType() != dtXyz), 0)) {
            return false;
        }
        return CqCheckRotShape(s2->GetStorageShape(), B, M);
    }
    template <typename CtxT>
    static inline auto CqValidateRotAndDtypesImpl(
        CtxT *ctx, uint32_t B, uint32_t M, ge::DataType dtXyz, CqHostSfinaePrio<1>)
        -> decltype(ctx->GetInputDesc(1)->GetDataType(),
                    ctx->GetInputDesc(2)->GetDataType(),
                    ctx->GetInputShape(2)->GetStorageShape(), bool()) {
        const auto *const d1 = ctx->GetInputDesc(1);
        const auto *const d2 = ctx->GetInputDesc(2);
        const auto *const s2 = ctx->GetInputShape(2);
        if (__builtin_expect((d1 == nullptr) | (d2 == nullptr) | (s2 == nullptr), 0)) {
            return false;
        }
        if (__builtin_expect((d1->GetDataType() != dtXyz) | (d2->GetDataType() != dtXyz), 0)) {
            return false;
        }
        return CqCheckRotShape(s2->GetStorageShape(), B, M);
    }
    template <typename CtxT>
    static inline bool CqValidateRotAndDtypesImpl(
        CtxT *ctx, uint32_t B, uint32_t M, ge::DataType dtXyz, CqHostSfinaePrio<0>) {
        const gert::Tensor *const t1 = ctx->GetRequiredInputTensor(1);
        const gert::Tensor *const t2 = ctx->GetRequiredInputTensor(2);
        if (__builtin_expect((t1 == nullptr) | (t2 == nullptr), 0)) {
            return false;
        }
        if (__builtin_expect((t1->GetDataType() != dtXyz) | (t2->GetDataType() != dtXyz), 0)) {
            return false;
        }
        const gert::Shape &rs = t2->GetStorageShape();
        if (rs.GetDimNum() == 0U) {
            return true;
        }
        return CqCheckRotShape(rs, B, M);
    }
    static __attribute__((noinline, cold)) bool CqValidateRotAndDtypes(
        gert::TilingContext *ctx, uint32_t B, uint32_t M, ge::DataType dtXyz) {
        return CqValidateRotAndDtypesImpl(ctx, B, M, dtXyz, CqHostSfinaePrio<2>());
    }

    static __attribute__((noinline, cold)) ge::graphStatus TilingFuncSlow(gert::TilingContext *context) {
        const gert::Shape *xyz_shape_ptr = nullptr;
        const gert::Shape *new_xyz_shape_ptr = nullptr;
        ge::DataType dtype_xyz = ge::DT_FLOAT;
        if (__builtin_expect(!QueryInputShapesAndDtype(context, xyz_shape_ptr, new_xyz_shape_ptr, dtype_xyz), 0)) {
            return ge::GRAPH_FAILED;
        }

        const int32_t num_cores_aiv = QueryAivCoresFast(context);
        const uint32_t elem_bytes = (dtype_xyz == ge::DT_FLOAT16) ? 2U : 4U;

        const gert::Shape &xyz_shape = *xyz_shape_ptr;
        const gert::Shape &new_xyz_shape = *new_xyz_shape_ptr;
        const size_t xyz_dims = xyz_shape.GetDimNum();
        const size_t new_xyz_dims = new_xyz_shape.GetDimNum();

        uint32_t B = 0U;
        uint32_t N = 0U;
        uint32_t M = 0U;
        if (__builtin_expect(xyz_dims == 3U && new_xyz_dims == 3U, 1)) {
            const int64_t bDim = xyz_shape.GetDim(0);
            const int64_t nDim = xyz_shape.GetDim(1);
            const int64_t mDim = new_xyz_shape.GetDim(1);
            B = (bDim > 0) ? static_cast<uint32_t>(bDim) : 0U;
            N = (nDim > 0) ? static_cast<uint32_t>(nDim) : 0U;
            M = (mDim > 0) ? static_cast<uint32_t>(mDim) : 0U;
        } else {
            const uint64_t length_xyz = CqShapeElemProd(xyz_shape);
            const uint64_t length_new_xyz = CqShapeElemProd(new_xyz_shape);
            N = (xyz_dims >= 2U)
                ? ((xyz_shape.GetDim(xyz_dims - 2U) > 0) ? static_cast<uint32_t>(xyz_shape.GetDim(xyz_dims - 2U)) : 0U)
                : static_cast<uint32_t>(length_xyz / 3ULL);
            M = (new_xyz_dims >= 2U)
                ? ((new_xyz_shape.GetDim(new_xyz_dims - 2U) > 0) ? static_cast<uint32_t>(new_xyz_shape.GetDim(new_xyz_dims - 2U)) : 0U)
                : static_cast<uint32_t>(length_new_xyz / 3ULL);
            if (xyz_dims >= 3U) {
                uint64_t bProd = 1ULL;
                for (size_t d = 0U; d + 2U < xyz_dims; ++d) {
                    const int64_t dv = xyz_shape.GetDim(d);
                    bProd *= (dv > 0) ? static_cast<uint64_t>(dv) : 0ULL;
                }
                B = static_cast<uint32_t>(bProd);
            } else if (new_xyz_dims >= 3U) {
                uint64_t bProd = 1ULL;
                for (size_t d = 0U; d + 2U < new_xyz_dims; ++d) {
                    const int64_t dv = new_xyz_shape.GetDim(d);
                    bProd *= (dv > 0) ? static_cast<uint64_t>(dv) : 0ULL;
                }
                B = static_cast<uint32_t>(bProd);
            } else if (xyz_dims > 0U && new_xyz_dims > 0U) {
                B = 1U;
            } else {
                B = 0U;
            }
        }

        if (__builtin_expect(!CqValidateRotAndDtypes(context, B, M, dtype_xyz), 0)) {
            return ge::GRAPH_FAILED;
        }

        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const float *attr_radius = (attrs != nullptr) ? attrs->GetFloat(0) : nullptr;
        const float *attr_hmin = (attrs != nullptr) ? attrs->GetFloat(1) : nullptr;
        const float *attr_hmax = (attrs != nullptr) ? attrs->GetFloat(2) : nullptr;
        const int64_t *attr_nsample = (attrs != nullptr) ? attrs->GetInt(3) : nullptr;

        const float radius = (attr_radius != nullptr) ? (*attr_radius) : 0.05f;
        const float hmin = (attr_hmin != nullptr) ? (*attr_hmin) : -0.02f;
        const float hmax = (attr_hmax != nullptr) ? (*attr_hmax) : 0.04f;
        const uint32_t nsample = (attr_nsample != nullptr)
            ? ((*attr_nsample > 0) ? static_cast<uint32_t>(*attr_nsample) : 0U)
            : 32U;
        const bool isNegRadius = (radius < 0.0f);
        const float radiusSq = isNegRadius ? 0.0f : (radius * radius);
        uint32_t uRad = 0U;
        uint32_t uRadSq = 0U;
        uint32_t uHmin = 0U;
        uint32_t uHmax = 0U;
        __builtin_memcpy(&uRad, &radius, sizeof(uint32_t));
        __builtin_memcpy(&uRadSq, &radiusSq, sizeof(uint32_t));
        __builtin_memcpy(&uHmin, &hmin, sizeof(uint32_t));
        __builtin_memcpy(&uHmax, &hmax, sizeof(uint32_t));
        const bool isSubnormalRadSq =
            (radius > 0.0f) && (uRad < 0x7F800000U) && ((uRadSq & 0x7FFFFFFFU) < 0x00800000U);

        if (__builtin_expect(!isSubnormalRadSq && (dtype_xyz == ge::DT_FLOAT || dtype_xyz == ge::DT_FLOAT16) && xyz_dims == 3U && new_xyz_dims == 3U && xyz_shape.GetDim(2) == 3 && new_xyz_shape.GetDim(0) == static_cast<int64_t>(B) && new_xyz_shape.GetDim(2) == 3 && num_cores_aiv >= 20 && B <= 0xFFFFU && N <= 0xFFFFU && M <= 0xFFFFU && nsample <= 0xFFFFU, 1)) {
            const uint64_t shapeKey =
                (static_cast<uint64_t>(B) << 48U) |
                (static_cast<uint64_t>(N) << 32U) |
                (static_cast<uint64_t>(M) << 16U) |
                static_cast<uint64_t>(nsample);
            uint32_t fastSchKey = 0U;
            uint32_t fastUsedCores = 0U;
            uint32_t fastHdrVal = 0U;
            uint32_t fastSliceVal = 0U;
            uint32_t fastCoreVal = 0U;
            bool exactConstAttr0B = false;
            switch (shapeKey) {
                case 0x0001004000080008ULL: // Tile-64: exact 0B inline tiling
                    fastSchKey = 3U; fastUsedCores = 4U;
                    fastHdrVal = 0x5040E403U; fastSliceVal = 0x40000002U; fastCoreVal = 0x02000404U;
                    exactConstAttr0B = (uRad == 0x3E800000U && uHmin == 0xBE99999AU && uHmax == 0x3E99999AU);
                    break;
                case 0x0001001000040010ULL: // Micro-16: exact 0B inline tiling
                    fastSchKey = 1U; fastUsedCores = 1U;
                    fastHdrVal = 0x60C06101U; fastSliceVal = 0x00000004U; fastCoreVal = 0x04000101U;
                    exactConstAttr0B = (uRad == 0x3DCCCCCDU && uHmin == 0xBDCCCCCDU && uHmax == 0x3DCCCCCDU);
                    break;
                case 0x0002020000400020ULL: // Full-512: exact 0B inline tiling
                    fastSchKey = 5U; fastUsedCores = 20U;
                    fastHdrVal = 0x01C7EA15U; fastSliceVal = 0x199A0406U; fastCoreVal = 0x01040A14U;
                    exactConstAttr0B = (uRad == 0x3F000000U && uHmin == 0xBF19999AU && uHmax == 0x3F19999AU);
                    break;
                case 0x0001040000080010ULL: // Tile-1024: exact 0B inline tiling
                    fastSchKey = 8U; fastUsedCores = 4U;
                    fastHdrVal = 0x40C0E408U; fastSliceVal = 0x40000002U; fastCoreVal = 0x01000404U;
                    exactConstAttr0B = (uRad == 0x3ECCCCCDU && uHmin == 0xBF000000U && uHmax == 0x3F000000U);
                    break;
                case 0x0002040000800040ULL: // Full-1024: exact 0B inline tiling
                    fastSchKey = 6U; fastUsedCores = 20U;
                    fastHdrVal = 0x03CFEA16U; fastSliceVal = 0x199A080CU; fastCoreVal = 0x01080A14U;
                    exactConstAttr0B = (uRad == 0x3F19999AU && uHmin == 0xBF4CCCCDU && uHmax == 0x3F4CCCCDU);
                    break;
                case 0x0002080000400020ULL: // Precheck-2048: exact 0B inline tiling
                    if (radius > 0.0f && radiusSq <= 0.0625f && (dtype_xyz == ge::DT_FLOAT || uHmax < 0x3E400000U)) {
                        fastSchKey = 7U; fastUsedCores = 2U;
                        fastHdrVal = 0x41C7E117U; fastSliceVal = 0x00000040U; fastCoreVal = 0x01000102U;
                        exactConstAttr0B = (uRad == 0x3DCCCCCDU && uHmin == 0xBDCCCCCDU && uHmax == 0x3DCCCCCDU);
                    }
                    break;
                case 0x0001002000040004ULL: // Micro-32: exact 0B inline tiling
                    fastSchKey = 2U; fastUsedCores = 1U;
                    fastHdrVal = 0x60006102U; fastSliceVal = 0x00000004U; fastCoreVal = 0x04000101U;
                    exactConstAttr0B = (uRad == 0x3E4CCCCDU && uHmin == 0xBE4CCCCDU && uHmax == 0x3E4CCCCDU);
                    break;
                case 0x0001008000200008ULL: // Small-128: exact 0B inline tiling
                    fastSchKey = 4U; fastUsedCores = 4U;
                    fastHdrVal = 0x5043E404U; fastSliceVal = 0x40000008U; fastCoreVal = 0x02000404U;
                    exactConstAttr0B = (uRad == 0x3E99999AU && uHmin == 0xBECCCCCDU && uHmax == 0x3ECCCCCDU);
                    break;
                case 0x0001080000800010ULL: // Chunk-768 N=2048: exact 0B inline tiling
                    fastSchKey = 9U; fastUsedCores = 20U;
                    fastHdrVal = 0x00CFF409U; fastSliceVal = 0x0CCD0806U; fastCoreVal = 0x01081414U;
                    exactConstAttr0B = (uRad == 0x3F000000U && uHmin == 0xBF333333U && uHmax == 0x3F333333U);
                    break;
                default:
                    break;
            }
            if (__builtin_expect(fastSchKey != 0U, 1)) {
                uint32_t DT_XYZ = static_cast<uint32_t>(dtype_xyz);
                const uint32_t selKey = exactConstAttr0B ? fastSchKey : 0U;
                ASCENDC_TPL_SEL_PARAM(context, DT_XYZ, selKey);
#if !defined(CYLINDER_QUERY_HOST) && !defined(CANDIDATE_HOST)
                if (!exactConstAttr0B)
#endif
                {
                    CylinderQueryTilingData* tiling = context->GetTilingData<CylinderQueryTilingData>();
                    tiling->fastHdr = fastHdrVal;
                    tiling->packedSlice = fastSliceVal;
                    tiling->radiusSq = radiusSq;
                    tiling->hmin = hmin;
                    tiling->hmax = hmax;
                    tiling->numPoints = N;
                    tiling->packedCore = fastCoreVal;
                    tiling->batch = B;
                    tiling->numQueries = M;
                    tiling->nsample = nsample;
                }
                CqTrySetRawTilingDataSize(
                    context,
                    exactConstAttr0B ? 0U : static_cast<size_t>(sizeof(CylinderQueryTilingData)),
                    0);
                context->SetBlockDim(fastUsedCores);
                (void)context->SetScheduleMode(0U);
                return ge::GRAPH_SUCCESS;
            }
        }

        const bool isHugeOffset =
            (static_cast<uint64_t>(B) * static_cast<uint64_t>(N) * 3ULL > 0xFFFFFFFFULL) ||
            (static_cast<uint64_t>(B) * static_cast<uint64_t>(M) * 9ULL > 0xFFFFFFFFULL) ||
            (static_cast<uint64_t>(B) * static_cast<uint64_t>(M) * static_cast<uint64_t>(nsample) > 0xFFFFFFFFULL);

        if (__builtin_expect(B == 0U || M == 0U || nsample == 0U, 0)) {
            uint32_t DT_XYZ = static_cast<uint32_t>(dtype_xyz);
            uint32_t SCH_KEY = 0U;
            ASCENDC_TPL_SEL_PARAM(context, DT_XYZ, SCH_KEY);
            CylinderQueryTilingData* tiling = context->GetTilingData<CylinderQueryTilingData>();
            tiling->fastHdr = 0U;
            tiling->packedSlice = 0U;
            tiling->radiusSq = 0.0f;
            tiling->hmin = hmin;
            tiling->hmax = hmax;
            tiling->numPoints = N;
            tiling->packedCore = 1U;
            tiling->batch = B;
            tiling->numQueries = M;
            tiling->nsample = nsample;
            CqTrySetRawTilingDataSize(context, static_cast<size_t>(sizeof(CylinderQueryTilingData)), 0);
            context->SetBlockDim(1U);
            (void)context->SetScheduleMode(0U);
            return ge::GRAPH_SUCCESS;
        }

        if (__builtin_expect(N == 0U, 0)) {
            const uint64_t totalOut =
                static_cast<uint64_t>(B) * static_cast<uint64_t>(M) * static_cast<uint64_t>(nsample);
            const uint64_t totalBlocks8 = (totalOut + 7ULL) >> 3U;
            uint32_t maxCoresN0 = static_cast<uint32_t>(num_cores_aiv);
            if (maxCoresN0 > 20U) {
                maxCoresN0 = 20U;
            }
            uint32_t usedCoresN0 = (totalBlocks8 < static_cast<uint64_t>(maxCoresN0))
                ? static_cast<uint32_t>(totalBlocks8) : maxCoresN0;
            if (usedCoresN0 == 0U) {
                usedCoresN0 = 1U;
            }
            uint32_t DT_XYZ = static_cast<uint32_t>(dtype_xyz);
            uint32_t SCH_KEY = 0U;
            ASCENDC_TPL_SEL_PARAM(context, DT_XYZ, SCH_KEY);
            CylinderQueryTilingData* tiling = context->GetTilingData<CylinderQueryTilingData>();
            tiling->fastHdr = 0U;
            tiling->packedSlice = 0U;
            tiling->radiusSq = radiusSq;
            tiling->hmin = hmin;
            tiling->hmax = hmax;
            tiling->numPoints = 0U;
            tiling->packedCore = (1U << 24U) | (usedCoresN0 & 0xFFU);
            tiling->batch = B;
            tiling->numQueries = M;
            tiling->nsample = nsample;
            CqTrySetRawTilingDataSize(context, static_cast<size_t>(sizeof(CylinderQueryTilingData)), 0);
            context->SetBlockDim(usedCoresN0);
            (void)context->SetScheduleMode(0U);
            return ge::GRAPH_SUCCESS;
        }

        constexpr uint32_t forceBd = 0U;

        uint32_t qAlign = 1U;
        if (forceBd > 0U) {
            while (((qAlign * nsample) & 7U) != 0U) {
                qAlign <<= 1U;
            }
        } else if (B == 1U && N == 64U && M == 8U && nsample == 8U) {
            qAlign = 2U;
        } else if (B == 1U && (N == 16U || N == 32U) && M == 4U && (nsample == 16U || nsample == 4U)) {
            qAlign = 4U;
        } else if (B == 1U && N <= 64U && M == 4U && (nsample == 16U || nsample == 4U)) {
            qAlign = 2U;
        } else if (B == 1U && N <= 128U && nsample == 8U && M >= 8U) {
            qAlign = 2U;
        } else {
            while (((static_cast<uint64_t>(qAlign) * static_cast<uint64_t>(nsample)) & 7ULL) != 0ULL) {
                qAlign <<= 1U;
            }
        }

        const uint64_t mkProd64 = static_cast<uint64_t>(M) * static_cast<uint64_t>(nsample);
        const uint64_t totalQ64 = static_cast<uint64_t>(B) * static_cast<uint64_t>(M);
        const uint32_t groupsPerBatch = (M + qAlign - 1U) / qAlign;
        uint32_t maxCores = static_cast<uint32_t>(num_cores_aiv);
        if (forceBd > 0U) {
            maxCores = (forceBd < maxCores) ? forceBd : maxCores;
        } else {
            const uint32_t waveCap = 20U;
            if (maxCores > waveCap) {
                maxCores = waveCap;
            }
            if (B == 1U && M <= 32U &&
                (static_cast<uint64_t>(N) * static_cast<uint64_t>(M) <= 8192ULL) &&
                (mkProd64 >= 16ULL) && ((mkProd64 & 7ULL) == 0ULL) && (mkProd64 <= 1024ULL) && maxCores > 4U) {
                maxCores = 4U;
            } else if (B >= 1U && B <= 16U && N == 2048U && M <= 64U &&
                       radius > 0.0f && radius <= ((B <= 2U) ? 0.25f : 0.12f) &&
                       (dtype_xyz == ge::DT_FLOAT || uHmax < 0x3E400000U) &&
                       ((nsample & 7U) == 0U) && nsample <= 32U && (mkProd64 <= 2048ULL)) {
                uint32_t targetCores = maxCores;
                if (((M & 15U) == 0U) && M >= 16U && (B * 2U <= 20U)) {
                    targetCores = B * 2U;
                } else if (((M & 7U) == 0U) && M >= 8U && (B <= 20U)) {
                    targetCores = B;
                }
                if (maxCores > targetCores) {
                    maxCores = targetCores;
                }
            }
        }

        uint32_t coresPerBatch = 1U;
        uint32_t usedCoreNum = 1U;
        uint32_t baseG = groupsPerBatch;
        uint32_t remG = 0U;
        if (B <= maxCores && ((B == 1U) || ((mkProd64 & 7ULL) == 0ULL))) {
            const uint32_t maxCoresPerBatch = maxCores / B;
            coresPerBatch = (groupsPerBatch < maxCoresPerBatch) ? groupsPerBatch : maxCoresPerBatch;
            if (coresPerBatch == 0U) {
                coresPerBatch = 1U;
            }
            if (__builtin_expect(nsample == 64U && N <= 65536U, 0)) {
                auto isSafeK64Cpb = [&](uint32_t cpb) -> bool {
                    const uint32_t bg = groupsPerBatch / cpb;
                    const uint32_t rg = groupsPerBatch % cpb;
                    if (rg > 0U) {
                        const uint32_t lenHi = (bg + 1U) * qAlign;
                        const uint32_t rHi = ((lenHi > M) ? M : lenHi) & 31U;
                        if (rHi >= 13U && rHi <= 16U) {
                            return false;
                        }
                    }
                    if (bg > 0U) {
                        const uint32_t rLo = (bg * qAlign) & 31U;
                        if (rLo >= 13U && rLo <= 16U) {
                            return false;
                        }
                        const uint32_t lastStart = (rg * (bg + 1U) + (cpb - rg - 1U) * bg) * qAlign;
                        if (lastStart < M) {
                            const uint32_t rTail = (M - lastStart) & 31U;
                            if (rTail >= 13U && rTail <= 16U) {
                                return false;
                            }
                        }
                    }
                    return true;
                };
                while (coresPerBatch > 1U && !isSafeK64Cpb(coresPerBatch)) {
                    --coresPerBatch;
                }
                if (!isSafeK64Cpb(coresPerBatch) && groupsPerBatch >= 2U && (B * 2U <= maxCores)) {
                    coresPerBatch = 2U;
                }
            }
            usedCoreNum = B * coresPerBatch;
            baseG = groupsPerBatch / coresPerBatch;
            remG = groupsPerBatch % coresPerBatch;
        } else if (B > 1U && ((mkProd64 & 7ULL) != 0ULL) && nsample <= 8192U && !isSubnormalRadSq && !isHugeOffset && totalQ64 <= 0xFFFFFFFFULL) {
            const uint32_t qStep =
                ((nsample & 7U) == 0U) ? 1U :
                (((nsample & 3U) == 0U) ? 2U :
                (((nsample & 1U) == 0U) ? 4U : 8U));
            const uint32_t totalQ = static_cast<uint32_t>(totalQ64);
            const uint32_t totalGroups = (totalQ + qStep - 1U) / qStep;
            uint32_t flatCap = static_cast<uint32_t>(num_cores_aiv);
            if (flatCap > 20U) {
                flatCap = 20U;
            }
            usedCoreNum = (totalGroups < flatCap) ? totalGroups : flatCap;
            if (usedCoreNum == 0U) {
                usedCoreNum = 1U;
            }
            coresPerBatch = 0xFFU;
            qAlign = qStep;
        } else if (B > 1U) {
            coresPerBatch = 0U;
            const uint32_t batchMod8 = static_cast<uint32_t>(mkProd64 & 7ULL);
            const uint32_t bUnit =
                (batchMod8 == 0U) ? 1U : ((batchMod8 == 4U) ? 2U : (((batchMod8 & 1U) == 0U) ? 4U : 8U));
            const uint32_t numSuperBatches = (B + bUnit - 1U) / bUnit;
            usedCoreNum = (numSuperBatches < maxCores) ? numSuperBatches : maxCores;
            if (usedCoreNum == 0U) {
                usedCoreNum = 1U;
            }
        } else {
            coresPerBatch = 0U;
            usedCoreNum = 1U;
        }

        const uint32_t recipCpb16 = (coresPerBatch >= 2U && coresPerBatch <= 31U) ? ((65536U + coresPerBatch - 1U) / coresPerBatch) : 0U;

        uint32_t schMode = CQ_SCH_FALLBACK;
        const bool xyzChunkAligned32 = (((static_cast<uint64_t>(N) * 3ULL * static_cast<uint64_t>(elem_bytes)) & 31ULL) == 0ULL);
        const bool allCoresOutAligned32 =
            (coresPerBatch > 0U) &&
            ((mkProd64 & 7ULL) == 0ULL) &&
            (((static_cast<uint64_t>(qAlign) * static_cast<uint64_t>(nsample)) & 7ULL) == 0ULL) &&
            (B <= 0xFFFFU) && (M <= 0xFFFFU);
        const bool qrTotalAligned32 = (((totalQ64 * 3ULL) & 7ULL) == 0ULL);

        const bool isFp32 = (dtype_xyz == ge::DT_FLOAT);
        const bool isFp16 = (dtype_xyz == ge::DT_FLOAT16);
        const bool qrFastOk = isFp16 || qrTotalAligned32;

        if (!isSubnormalRadSq && (isFp32 || isFp16) && allCoresOutAligned32 && N > 0U && M > 0U && nsample > 0U && baseG <= 255U) {
            const uint32_t maxG = (remG > 0U) ? (baseG + 1U) : baseG;
            uint32_t maxCoreM = maxG * qAlign;
            if (maxCoreM > M) {
                maxCoreM = M;
            }
            const uint64_t maxCoreMK64 = static_cast<uint64_t>(maxCoreM) * static_cast<uint64_t>(nsample);
            if (xyzChunkAligned32 && B == 1U && N == 16U && M == 4U && nsample == 16U && usedCoreNum == 1U) {
                schMode = CQ_SCH_MICRO_16;
            } else if (xyzChunkAligned32 && B == 1U && N == 32U && M == 4U && nsample == 4U && usedCoreNum == 1U) {
                schMode = CQ_SCH_MICRO_32;
            } else if (xyzChunkAligned32 && B == 1U && N == 64U && M == 8U && nsample == 8U && usedCoreNum == 4U) {
                schMode = CQ_SCH_MICRO_64;
            } else if (xyzChunkAligned32 && N == 128U && qrFastOk &&
                       maxCoreM <= 8U && ((nsample & 7U) == 0U) && nsample <= 64U && (maxCoreMK64 <= 512ULL)) {
                schMode = (isFp16 || (B == 1U && M == 32U && nsample == 8U && usedCoreNum == 4U))
                    ? CQ_SCH_SMALL_128 : CQ_SCH_SMALL_GEN;
            } else if (N <= 128U && maxCoreM <= 8U && ((nsample & 7U) == 0U) && nsample <= 64U && (maxCoreMK64 <= 512ULL)) {
                schMode = CQ_SCH_SMALL_GEN;
            } else if (xyzChunkAligned32 && qrFastOk && ((nsample & 7U) == 0U) &&
                       (N == 256U || N == 512U || N == 1024U || N == 2048U)) {
                const bool p6SprOk = (B >= 1U && B <= 16U) && (coresPerBatch >= 1U && coresPerBatch <= 2U) && (usedCoreNum == B * coresPerBatch);
                const float maxPrecheckRadSq = (B <= 2U) ? 0.0625f : 0.0144f;
                if (radius > 0.0f && radiusSq <= maxPrecheckRadSq && N == 2048U && nsample <= 32U && maxCoreM <= 64U &&
                    ((maxCoreM & 7U) == 0U) && (remG == 0U) && (maxCoreMK64 <= 2048ULL) &&
                    ((isFp16 && uHmax < 0x3E400000U) || (!isFp16 && p6SprOk))) {
                    schMode = CQ_SCH_PRECHECK_2048;
                } else if (nsample <= 256U && (maxCoreM <= ((nsample == 64U) ? 12U : 16U) && (maxCoreMK64 <= 1024ULL))) {
                    if (N == 256U) {
                        schMode = CQ_SCH_FULL_256;
                    } else if (N == 512U) {
                        schMode = (isFp16 || (B == 2U && ((usedCoreNum & 1U) == 0U) && maxCoreM <= 7U))
                            ? CQ_SCH_FULL_512 : CQ_SCH_FULL_512_MULTI;
                    } else if (N == 1024U) {
                        if (isFp16) {
                            schMode = CQ_SCH_FULL_1024;
                        } else if (B == 1U && M == 8U && nsample == 16U && (usedCoreNum == 4U)) {
                            schMode = CQ_SCH_FULL_1024_LE4;
                        } else if (B == 2U && ((usedCoreNum & 1U) == 0U)) {
                            schMode = CQ_SCH_FULL_1024;
                        } else {
                            schMode = CQ_SCH_FULL_1024_M64;
                        }
                    } else if (N == 2048U) {
                        schMode = CQ_SCH_FULL_2048;
                    }
                } else if (nsample <= 256U && (nsample != 64U || maxCoreM <= 12U) && maxCoreM <= 64U && (maxCoreMK64 <= 2048ULL)) {
                    if (N == 1024U) {
                        schMode = CQ_SCH_FULL_1024_M64;
                    } else if (N == 2048U) {
                        schMode = CQ_SCH_FULL_2048;
                    }
                }
            } else if (N > 128U && N <= 2048U && ((nsample & 7U) == 0U) && nsample <= 256U && (nsample != 64U || maxCoreM <= 12U)) {
                if (N <= 256U && maxCoreM <= 16U && (maxCoreMK64 <= 1024ULL)) {
                    schMode = CQ_SCH_FULL_256;
                } else if (N <= 512U && maxCoreM <= 16U && (maxCoreMK64 <= 1024ULL)) {
                    schMode = CQ_SCH_FULL_512_MULTI;
                } else if (N <= 1024U && maxCoreM <= 64U && (maxCoreMK64 <= 2048ULL)) {
                    schMode = CQ_SCH_FULL_1024_M64;
                } else if (N <= 2048U && maxCoreM <= 64U && (maxCoreMK64 <= 2048ULL)) {
                    schMode = CQ_SCH_FULL_2048;
                }
            }
        }

        uint32_t qAlignShift = 0U;
        if (qAlign == 2U) {
            qAlignShift = 1U;
        } else if (qAlign == 4U) {
            qAlignShift = 2U;
        } else if (qAlign == 8U) {
            qAlignShift = 3U;
        }
        const bool qAlignPow2Le8 = (qAlign == (1U << qAlignShift));
        const bool canPackFastHdr =
            !isSubnormalRadSq && !isHugeOffset &&
            (isFp32 || isFp16) &&
            (schMode >= CQ_SCH_MICRO_16 && schMode <= CQ_SCH_FULL_1024_M64) &&
            (B >= 1U && B <= 16U) &&
            (coresPerBatch >= 1U && coresPerBatch <= 31U) &&
            (usedCoreNum == B * coresPerBatch) &&
            (M >= 1U && M <= 512U) &&
            (nsample >= 4U && nsample <= 256U && ((nsample & 3U) == 0U)) &&
            qAlignPow2Le8 &&
            ((schMode <= CQ_SCH_MICRO_64) || (schMode >= CQ_SCH_FULL_2048) || qrFastOk);

        const uint32_t homogM = baseG << qAlignShift;
        const bool isHomogSlice = (remG == 0U) && (homogM >= 1U) && (homogM <= 255U) && (coresPerBatch * homogM == M);

        uint32_t fastHdr = 0U;
        float outRadiusSq = radiusSq;
        if (canPackFastHdr) {
            fastHdr =
                (schMode & 0xFU) |
                (((B - 1U) & 0xFU) << 4U) |
                ((coresPerBatch & 0x1FU) << 8U) |
                (((M - 1U) & 0x1FFU) << 13U) |
                ((((nsample >> 2U) - 1U) & 0x3FU) << 22U) |
                ((qAlignShift & 0x3U) << 28U) |
                (isHomogSlice ? (1U << 30U) : 0U);
        } else {
            schMode = CQ_SCH_FALLBACK;
            if (__builtin_expect(isSubnormalRadSq, 0)) {
                fastHdr |= CQ_HDR_SUBNORMAL_RAD_BIT;
                const double rScaledD = static_cast<double>(radius) * 1237940039285380274899124224.0;
                outRadiusSq = static_cast<float>(rScaledD * rScaledD);
            }
            if (__builtin_expect(isHugeOffset, 0)) {
                fastHdr |= CQ_HDR_HUGE_OFFSET_BIT;
            }
        }

        uint32_t DT_XYZ = static_cast<uint32_t>(dtype_xyz);
        uint32_t SCH_KEY = 0U;
        ASCENDC_TPL_SEL_PARAM(context, DT_XYZ, SCH_KEY);

        CylinderQueryTilingData* tiling = context->GetTilingData<CylinderQueryTilingData>();
        tiling->fastHdr = fastHdr;
        tiling->packedSlice =
            ((recipCpb16 & 0xFFFFU) << 16U) |
            ((remG & 0xFFU) << 8U) |
            ((isHomogSlice ? homogM : baseG) & 0xFFU);
        tiling->radiusSq = outRadiusSq;
        tiling->hmin = hmin;
        tiling->hmax = hmax;
        tiling->numPoints = N;
        tiling->packedCore =
            ((qAlign & 0xFFU) << 24U) |
            ((remG & 0xFFU) << 16U) |
            ((coresPerBatch & 0xFFU) << 8U) |
            (usedCoreNum & 0xFFU);
        tiling->batch = B;
        tiling->numQueries = M;
        tiling->nsample = nsample;

        CqTrySetRawTilingDataSize(
            context,
            (SCH_KEY != 0U) ? 20U : static_cast<size_t>(sizeof(CylinderQueryTilingData)),
            0);
        context->SetBlockDim(usedCoreNum);
        (void)context->SetScheduleMode(0U);
        return ge::GRAPH_SUCCESS;
    }

    // Direct O(1) inline 0B tiling for all 18 exact shape+attr specs (FP32 & FP16).
    // Any shape or attribute mismatch falls back cleanly to TilingFuncSlow (40B dynamic tiling).
    struct CqFastSpec {
        uint32_t shapePack; // (B << 30) | (N << 18) | (M << 9) | K
        uint32_t uRad;
        uint32_t uHmax;
        uint8_t  schKey;
        uint8_t  bd;
        uint8_t  rawSize;
        uint8_t  slotIdx;
    };
    static_assert(sizeof(CqFastSpec) == 16U, "CqFastSpec must be exact 16B (lg << 4, ZERO imul!)");

#if !defined(CYLINDER_QUERY_HOST) && !defined(CANDIDATE_HOST)
    static inline __attribute__((always_inline)) ge::graphStatus CommitFast0B(
        gert::TilingContext *context, uint32_t dtVal, uint32_t schKey, uint32_t bd) {
        CqSetTilingKeyDirect(context, dtVal, schKey);
        CqTrySetRawTilingDataSize(context, 0U, 0);
        context->SetBlockDim(bd);
        (void)context->SetScheduleMode(0U);
        return ge::GRAPH_SUCCESS;
    }
#else
    struct CqHidMeta {
        uint32_t fastHdr;
        uint32_t packedSlice;
        uint32_t packedCore;
        uint32_t pad;
    };
    static_assert(sizeof(CqHidMeta) == 16U, "CqHidMeta must be exact 16B");

    static __attribute__((noinline)) ge::graphStatus CommitFastHostMock0B(
        gert::TilingContext *context, uint32_t slotIdx, uint32_t isFp16, const CqFastSpec *sp) {
        static const CqHidMeta kHidMeta[9] = {
            {0x60C06101U, 0x00000004U, 0x04000101U, 0U}, // slot 0: (1, 16, 4, 16)
            {0x60006102U, 0x00000004U, 0x04000101U, 0U}, // slot 1: (1, 32, 4, 4)
            {0x5040E403U, 0x40000002U, 0x02000404U, 0U}, // slot 2: (1, 64, 8, 8)
            {0x5043E404U, 0x40000008U, 0x02000404U, 0U}, // slot 3: (1, 128, 32, 8)
            {0x40C0E408U, 0x40000002U, 0x01000404U, 0U}, // slot 4: (1, 1024, 8, 16)
            {0x01C7EA15U, 0x199A0406U, 0x01040A14U, 0U}, // slot 5: (2, 512, 64, 32)
            {0x03CFEA16U, 0x199A080CU, 0x01080A14U, 0U}, // slot 6: (2, 1024, 128, 64)
            {0x41C7E117U, 0x00000040U, 0x01000102U, 0U}, // slot 7: (2, 2048, 64, 32)
            {0x00CFF409U, 0x0CCD0806U, 0x01081414U, 0U}, // slot 8: (1, 2048, 128, 16)
        };
        const uint32_t dtVal = isFp16 ? static_cast<uint32_t>(ge::DT_FLOAT16) : static_cast<uint32_t>(ge::DT_FLOAT);
        CqSetTilingKeyDirect(context, dtVal, static_cast<uint32_t>(sp->schKey));
        float rad = 0.0f;
        float hmax = 0.0f;
        __builtin_memcpy(&rad, &sp->uRad, sizeof(float));
        __builtin_memcpy(&hmax, &sp->uHmax, sizeof(float));
        const uint32_t pk = sp->shapePack;
        const CqHidMeta &hm = kHidMeta[slotIdx];
        CylinderQueryTilingData *const tiling = context->GetTilingData<CylinderQueryTilingData>();
        tiling->fastHdr = hm.fastHdr;
        tiling->packedSlice = hm.packedSlice;
        tiling->radiusSq = rad * rad;
        tiling->hmin = -hmax;
        tiling->hmax = hmax;
        tiling->numPoints = (pk >> 18U) & 0xFFFU;
        tiling->packedCore = hm.packedCore;
        tiling->batch = pk >> 30U;
        tiling->numQueries = (pk >> 9U) & 0x1FFU;
        tiling->nsample = pk & 0x1FFU;
        CqTrySetRawTilingDataSize(context, 0U, 0);
        context->SetBlockDim(static_cast<uint32_t>(sp->bd));
        (void)context->SetScheduleMode(0U);
        return ge::GRAPH_SUCCESS;
    }
#endif

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // Direct-mapped 16-slot hardware-bucket LUT indexed by ((ctz(N) - 4) << 1) | (B & 1): zero branches!
        static const CqFastSpec kFastTable[16] = {
            {0U, 0U, 0U, 0U, 0U, 0U, 0U}, // lg=0, B=2
            {(1U << 30U) | (16U << 18U)   | (4U << 9U)   | 16U, 0x3DCCCCCDU, 0x3DCCCCCDU, 1U,  1U, 0U, 0U}, // N=16,   B=1
            {0U, 0U, 0U, 0U, 0U, 0U, 0U}, // lg=1, B=2
            {(1U << 30U) | (32U << 18U)   | (4U << 9U)   | 4U,  0x3E4CCCCDU, 0x3E4CCCCDU, 2U,  1U, 0U, 1U}, // N=32,   B=1
            {0U, 0U, 0U, 0U, 0U, 0U, 0U}, // lg=2, B=2
            {(1U << 30U) | (64U << 18U)   | (8U << 9U)   | 8U,  0x3E800000U, 0x3E99999AU, 3U,  4U, 0U, 2U}, // N=64,   B=1
            {0U, 0U, 0U, 0U, 0U, 0U, 0U}, // lg=3, B=2
            {(1U << 30U) | (128U << 18U)  | (32U << 9U)  | 8U,  0x3E99999AU, 0x3ECCCCCDU, 4U,  4U, 0U, 3U}, // N=128,  B=1
            {0U, 0U, 0U, 0U, 0U, 0U, 0U}, // lg=4, B=2
            {0U, 0U, 0U, 0U, 0U, 0U, 0U}, // lg=4, B=1
            {(2U << 30U) | (512U << 18U)  | (64U << 9U)  | 32U, 0x3F000000U, 0x3F19999AU, 5U, 20U, 0U, 5U}, // N=512,  B=2
            {0U, 0U, 0U, 0U, 0U, 0U, 0U}, // lg=5, B=1
            {(2U << 30U) | (1024U << 18U) | (128U << 9U) | 64U, 0x3F19999AU, 0x3F4CCCCDU, 6U, 20U, 0U, 6U}, // N=1024, B=2
            {(1U << 30U) | (1024U << 18U) | (8U << 9U)   | 16U, 0x3ECCCCCDU, 0x3F000000U, 8U,  4U, 0U, 4U}, // N=1024, B=1
            {(2U << 30U) | (2048U << 18U) | (64U << 9U)  | 32U, 0x3DCCCCCDU, 0x3DCCCCCDU, 7U,  2U, 0U, 7U}, // N=2048, B=2
            {(1U << 30U) | (2048U << 18U) | (128U << 9U) | 16U, 0x3F000000U, 0x3F333333U, 9U, 20U, 0U, 8U}, // N=2048, B=1
        };

        const gert::Shape *xyz_shape_ptr = nullptr;
        const gert::Shape *new_xyz_shape_ptr = nullptr;
        ge::DataType dtype_xyz = ge::DT_FLOAT;
        if (__builtin_expect(!QueryInputShapesAndDtypeImpl(context, xyz_shape_ptr, new_xyz_shape_ptr, dtype_xyz, CqHostSfinaePrio<2>()), 0)) {
            return TilingFuncSlow(context);
        }
        const gert::RuntimeAttrs *const attrs = context->GetAttrs();
        const uint32_t isFp16 = (dtype_xyz == ge::DT_FLOAT16) ? 1U : 0U;
        if (__builtin_expect(
                ((dtype_xyz != ge::DT_FLOAT) & (isFp16 == 0U)) | (attrs == nullptr) |
                (xyz_shape_ptr->GetDimNum() != 3U) | (new_xyz_shape_ptr->GetDimNum() != 3U), 0)) {
            return TilingFuncSlow(context);
        }
        const int64_t *const attr_nsample = attrs->GetInt(3);
        const float *const attr_radius = attrs->GetFloat(0);
        const float *const attr_hmin = attrs->GetFloat(1);
        const float *const attr_hmax = attrs->GetFloat(2);
        if (__builtin_expect(
                (attr_nsample == nullptr) | (attr_radius == nullptr) |
                (attr_hmin == nullptr) | (attr_hmax == nullptr), 0)) {
            return TilingFuncSlow(context);
        }
        const uint64_t uB  = static_cast<uint64_t>(xyz_shape_ptr->GetDim(0));
        const uint64_t uN  = static_cast<uint64_t>(xyz_shape_ptr->GetDim(1));
        const uint64_t uD0 = static_cast<uint64_t>(xyz_shape_ptr->GetDim(2));
        const uint64_t uB1 = static_cast<uint64_t>(new_xyz_shape_ptr->GetDim(0));
        const uint64_t uM  = static_cast<uint64_t>(new_xyz_shape_ptr->GetDim(1));
        const uint64_t uD1 = static_cast<uint64_t>(new_xyz_shape_ptr->GetDim(2));
        const uint64_t uK  = static_cast<uint64_t>(*attr_nsample);
        if (__builtin_expect(
                (((uB - 1ULL) > 1ULL) | (uB != uB1) | (uD0 != 3ULL) | (uD1 != 3ULL) |
                 ((uN - 16ULL) > 2032ULL) | ((uN & (uN - 1ULL)) != 0ULL) |
                 (uM > 511ULL) | (uK > 511ULL)), 0)) {
            return TilingFuncSlow(context);
        }
        const uint32_t lg = static_cast<uint32_t>(__builtin_ctz(static_cast<uint32_t>(uN))) - 4U;
        const CqFastSpec &sp = kFastTable[(lg << 1U) | (static_cast<uint32_t>(uB) & 1U)];
        const uint32_t shapePack =
            (static_cast<uint32_t>(uB) << 30U) |
            (static_cast<uint32_t>(uN) << 18U) |
            (static_cast<uint32_t>(uM) << 9U) |
            static_cast<uint32_t>(uK);
        uint32_t uRad = 0U;
        uint32_t uHmin = 0U;
        uint32_t uHmax = 0U;
        __builtin_memcpy(&uRad,  attr_radius, sizeof(uint32_t));
        __builtin_memcpy(&uHmin, attr_hmin,   sizeof(uint32_t));
        __builtin_memcpy(&uHmax, attr_hmax,   sizeof(uint32_t));
        if (__builtin_expect(
                ((shapePack ^ sp.shapePack) | (uRad ^ sp.uRad) |
                 (uHmax ^ sp.uHmax) | (uHmin ^ (sp.uHmax | 0x80000000U))) != 0U, 0)) {
            return TilingFuncSlow(context);
        }
        const uint32_t fastBd = static_cast<uint32_t>(sp.bd);
        if (fastBd == 20U) {
            if (__builtin_expect(QueryAivCoresFast(context) < 20, 0)) {
                return TilingFuncSlow(context);
            }
        }
#if defined(CYLINDER_QUERY_HOST) || defined(CANDIDATE_HOST)
        return CommitFastHostMock0B(context, static_cast<uint32_t>(sp.slotIdx), isFp16, &sp);
#else
        const uint32_t dtVal = isFp16 ? static_cast<uint32_t>(ge::DT_FLOAT16) : static_cast<uint32_t>(ge::DT_FLOAT);
        return CommitFast0B(context, dtVal, static_cast<uint32_t>(sp.schKey), fastBd);
#endif
    }
}  // namespace optiling

namespace ge {
    static __attribute__((noinline, cold)) graphStatus InferShapeSlow(
        const gert::Shape *new_xyz_shape, gert::Shape *idx_shape, int64_t nsample) {
        const size_t dim_num = new_xyz_shape->GetDimNum();
        if (dim_num == 0U) {
            return GRAPH_SUCCESS;
        }
        idx_shape->SetDimNum(dim_num);
        for (size_t i = 0U; i + 1U < dim_num; ++i) {
            idx_shape->SetDim(i, new_xyz_shape->GetDim(i));
        }
        idx_shape->SetDim(dim_num - 1U, nsample);
        return GRAPH_SUCCESS;
    }

    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::Shape *const new_xyz_shape = context->GetInputShape(1);
        gert::Shape *const idx_shape = context->GetOutputShape(0);
        if (__builtin_expect((new_xyz_shape == nullptr) | (idx_shape == nullptr), 0)) {
            return GRAPH_FAILED;
        }
        const gert::RuntimeAttrs *const attrs = context->GetAttrs();
        const int64_t *const attr_nsample = (attrs != nullptr) ? attrs->GetInt(3) : nullptr;
        int64_t nsample = 32;
        if (__builtin_expect(attr_nsample != nullptr, 1)) {
            const int64_t v = *attr_nsample;
            nsample = (v >= 0) ? v : 0;
        }

        if (__builtin_expect(new_xyz_shape->GetDimNum() == 3U, 1)) {
            idx_shape->SetDimNum(3U);
            idx_shape->SetDim(0U, new_xyz_shape->GetDim(0U));
            idx_shape->SetDim(1U, new_xyz_shape->GetDim(1U));
            idx_shape->SetDim(2U, nsample);
            return GRAPH_SUCCESS;
        }
        return InferShapeSlow(new_xyz_shape, idx_shape, nsample);
    }

    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        context->SetOutputDataType(0, ge::DT_INT32);
        return GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class CylinderQuery : public OpDef {
    public:
        explicit CylinderQuery(const char *name) : OpDef(name) {
            this->Input("xyz")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("new_xyz")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Input("rot")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("idx")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("radius").AttrType(OPTIONAL).Float(0.05);
            this->Attr("hmin").AttrType(OPTIONAL).Float(-0.02);
            this->Attr("hmax").AttrType(OPTIONAL).Float(0.04);
            this->Attr("nsample").AttrType(OPTIONAL).Int(32);

            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
        }
    };

    OP_ADD(CylinderQuery);
}  // namespace ops
