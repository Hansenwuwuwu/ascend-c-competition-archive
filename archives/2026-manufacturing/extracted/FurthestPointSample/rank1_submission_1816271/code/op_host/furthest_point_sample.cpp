#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3,unroll-loops")
#endif
#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/furthest_point_sample_tiling.h"
#include "../op_kernel/tiling_key_furthest_point_sample.h"

namespace optiling {

static inline __attribute__((always_inline)) uint32_t AlignUpHostU32(uint32_t x, uint32_t a)
{
    return (x + a - 1U) & ~(a - 1U);
}

// Relaxed atomic core-count cache (avoids repeated GetPlatformInfo() on hot calls):
static inline __attribute__((always_inline)) uint32_t QueryAivCoresFast(gert::TilingContext* context)
{
#if !defined(ASCENDC_CPU_DEBUG) && !defined(CANDIDATE_HOST)
    static uint32_t s_cachedCores = 0U;
    uint32_t c = __atomic_load_n(&s_cachedCores, __ATOMIC_RELAXED);
    if (__builtin_expect(c != 0U, 1)) {
        return c;
    }
    fe::PlatFormInfos* const platformInfo = context->GetPlatformInfo();
    if (__builtin_expect(platformInfo == nullptr, 0)) {
        return 0U;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const int32_t rawCores = platform.GetCoreNumAiv();
    c = (rawCores > 0) ? static_cast<uint32_t>(rawCores) : 40U;
    if (c > 255U) {
        c = 255U;
    }
    __atomic_store_n(&s_cachedCores, c, __ATOMIC_RELAXED);
    return c;
#else
    fe::PlatFormInfos* const platformInfo = context->GetPlatformInfo();
    if (__builtin_expect(platformInfo == nullptr, 0)) {
        return 0U;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const int32_t rawCores = platform.GetCoreNumAiv();
    uint32_t c = (rawCores > 0) ? static_cast<uint32_t>(rawCores) : 40U;
    if (c > 255U) {
        c = 255U;
    }
    return c;
#endif
}

template <int P>
struct HostSfinaePrio : HostSfinaePrio<P - 1> {};

template <>
struct HostSfinaePrio<0> {};

template <typename CtxT>
static inline __attribute__((always_inline)) auto QueryInputShapeAndDtypeImpl(
    CtxT* ctx,
    const gert::Shape*& outShape,
    ge::DataType& outDtype,
    HostSfinaePrio<2>)
    -> decltype(ctx->GetRequiredInputDesc(0)->GetDataType(),
                ctx->GetInputShape(0)->GetStorageShape(),
                bool())
{
    const gert::StorageShape* const ss = ctx->GetInputShape(0);
    const auto* const desc = ctx->GetRequiredInputDesc(0);
    if (__builtin_expect((ss != nullptr) & (desc != nullptr), 1)) {
        outShape = &ss->GetStorageShape();
        outDtype = desc->GetDataType();
        return true;
    }
    return false;
}

template <typename CtxT>
static inline __attribute__((always_inline)) auto QueryInputShapeAndDtypeImpl(
    CtxT* ctx,
    const gert::Shape*& outShape,
    ge::DataType& outDtype,
    HostSfinaePrio<1>)
    -> decltype(ctx->GetInputDesc(0)->GetDataType(),
                ctx->GetInputShape(0)->GetStorageShape(),
                bool())
{
    const gert::StorageShape* const ss = ctx->GetInputShape(0);
    const auto* const desc = ctx->GetInputDesc(0);
    if (__builtin_expect((ss != nullptr) & (desc != nullptr), 1)) {
        outShape = &ss->GetStorageShape();
        outDtype = desc->GetDataType();
        return true;
    }
    return false;
}

template <typename CtxT>
static inline __attribute__((always_inline)) bool QueryInputShapeAndDtypeImpl(
    CtxT* ctx,
    const gert::Shape*& outShape,
    ge::DataType& outDtype,
    HostSfinaePrio<0>)
{
    const gert::Tensor* const t = ctx->GetRequiredInputTensor(0);
    if (__builtin_expect(t != nullptr, 1)) {
        outShape = &t->GetStorageShape();
        outDtype = t->GetDataType();
        return true;
    }
    return false;
}

template <typename CtxT>
static __attribute__((noinline, cold)) bool QueryInputShapeAndDtypeCold(
    CtxT* ctx,
    const gert::Shape*& outShape,
    ge::DataType& outDtype)
{
    return QueryInputShapeAndDtypeImpl(ctx, outShape, outDtype, HostSfinaePrio<0>());
}

static inline __attribute__((always_inline)) bool QueryInputShapeAndDtype(
    gert::TilingContext* ctx,
    const gert::Shape*& outShape,
    ge::DataType& outDtype)
{
    if (__builtin_expect(QueryInputShapeAndDtypeImpl(ctx, outShape, outDtype, HostSfinaePrio<2>()), 1)) {
        return true;
    }
    return QueryInputShapeAndDtypeCold(ctx, outShape, outDtype);
}

template <typename CtxT>
static inline __attribute__((always_inline)) auto SetRawTilingBytesImpl(CtxT* ctx, size_t bytes, int)
    -> decltype(ctx->GetRawTilingData()->SetDataSize(bytes), void())
{
    auto* const raw = ctx->GetRawTilingData();
    if (__builtin_expect(raw != nullptr, 1)) {
        raw->SetDataSize(bytes);
    }
}

template <typename CtxT>
static inline __attribute__((always_inline)) void SetRawTilingBytesImpl(CtxT*, size_t, long) {}

static inline __attribute__((always_inline)) void SetRawTilingBytes(gert::TilingContext* ctx, size_t bytes)
{
    SetRawTilingBytesImpl(ctx, bytes, 0);
}

// Exact mirror of `FitsGeneralInUbRuntime(isHalf, n, npoint)` (FP32 N <= 6,656, FP16 N <= 12,288, arbitrary K, ws = 0):
static bool FitsGeneralInUbHost(ge::DataType dtype, uint32_t numPoints, uint32_t npoint)
{
    (void)npoint;
    const uint32_t elemBytes = (dtype == ge::DT_FLOAT16) ? 2U : 4U;
    const uint32_t maxInUbN = (elemBytes == 2U) ? 12288U : 6656U;
    if (numPoints > maxInUbN) {
        return false;
    }
    const uint32_t lanesPerRep = 256U / elemBytes;
    const uint32_t nPad = AlignUpHostU32(numPoints, lanesPerRep);
    const uint32_t planeStride = nPad + lanesPerRep;
    const uint32_t planesOff = 2048U;

    const uint32_t xyzBytes = 3U * planeStride * elemBytes;
    const uint32_t patTriples = (numPoints <= 64U) ? 1U : (((numPoints + 255U) >> 8U) + 1U);
    const uint32_t deinterleaveScratchBytes = AlignUpHostU32(patTriples * 96U, 256U);
    const uint32_t rawCapBytes = AlignUpHostU32(
        AlignUpHostU32(3U * nPad, lanesPerRep) * elemBytes, 256U);
    const uint32_t prologueBytes = planesOff + xyzBytes + deinterleaveScratchBytes + rawCapBytes;
    const uint32_t hotLoopBytes = planesOff + (6U * planeStride + nPad) * elemBytes;
    const uint32_t peakBytes = (prologueBytes > hotLoopBytes) ? prologueBytes : hotLoopBytes;
    return peakBytes <= 194560U;
}

// V263 OPT-0: 3-Cycle Branchless 64-Bit LUT Mode-B Selector (0 .rodata, 0 jump table, exact power-of-2 bitmask!)
static inline __attribute__((always_inline)) uint32_t SelectFpsModeB(
    bool isFp32,
    uint32_t batch,
    uint32_t numPoints,
    uint32_t npoint)
{
    const bool validPow2 =
        (((numPoints & (numPoints - 1U)) | (npoint & (npoint - 1U))) == 0U) &
        ((numPoints & 0x0E40U) != 0U) &
        ((npoint & 0x00D0U) != 0U);
    if (__builtin_expect(!validPow2, 0)) {
        return 0U;
    }
    const uint32_t nSlot = (numPoints >= 512U) ? (static_cast<uint32_t>(__builtin_ctz(numPoints)) - 8U) : 0U;
    const uint32_t kSlot = npoint >> 6U;
    const uint32_t slot = (nSlot << 2U) | kSlot;
    const uint64_t lut64 = isFp32 ? 0x0806050400320001ULL : 0x0706050400320001ULL;
    uint32_t m = static_cast<uint32_t>((lut64 >> (slot << 2U)) & 0xFULL);
    if ((m == 1U) & (batch == 2U)) {
        m = isFp32 ? 7U : 8U;
    }
    return m;
}

static inline __attribute__((always_inline)) ge::graphStatus CommitModeBZeroTiling(
    gert::TilingContext* context,
    bool isFp32,
    uint32_t mode,
    uint32_t batch,
    uint32_t numPoints,
    uint32_t npoint)
{
#if defined(ASCENDC_CPU_DEBUG) || defined(CANDIDATE_HOST)
    FurthestPointSampleTilingData* const tiling = context->GetTilingData<FurthestPointSampleTilingData>();
    if (__builtin_expect(tiling == nullptr, 0)) {
        return ge::GRAPH_FAILED;
    }
    tiling->npoint = npoint;
    tiling->packedHdr = (batch & 0xFFU) | (1U << 8U);
    tiling->batch = batch;
    tiling->numPoints = numPoints;
    tiling->baseGroups = 1U;
    tiling->remGroups = 0U;
#else
    (void)numPoints;
    (void)npoint;
#endif
    SetRawTilingBytes(context, 0U);
    context->SetBlockDim(batch);
    (void)context->SetScheduleMode(0U);
    if (isFp32) {
        const uint32_t DT_POINTS = static_cast<uint32_t>(ge::DT_FLOAT);
        ASCENDC_TPL_SEL_PARAM(context, DT_POINTS, mode);
    } else {
        const uint32_t DT_POINTS = static_cast<uint32_t>(ge::DT_FLOAT16);
        ASCENDC_TPL_SEL_PARAM(context, DT_POINTS, mode);
    }
    return ge::GRAPH_SUCCESS;
}

// V263 OPT-0: Cold General Path Extracted (`noinline, cold` -> keeps hot `TilingFunc` <= ~420B in 1 L1I line!)
static __attribute__((noinline, cold)) ge::graphStatus TilingFuncGeneralCold(
    gert::TilingContext* context,
    const gert::Shape* ptsShapePtr,
    ge::DataType dtypePoints,
    uint32_t maxAivCores,
    const int64_t* attrNpoint)
{
    const gert::Shape& ptsShape = *ptsShapePtr;
    const size_t dimNum = ptsShape.GetDimNum();
    if (__builtin_expect(dtypePoints != ge::DT_FLOAT && dtypePoints != ge::DT_FLOAT16, 0)) {
        return ge::GRAPH_FAILED;
    }
    if (__builtin_expect(dimNum < 2U || ptsShape.GetDim(dimNum - 1U) != 3, 0)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t dimN = ptsShape.GetDim(dimNum - 2U);
    if (__builtin_expect((static_cast<uint64_t>(dimN) - 1ULL) >= 0xFFFFFFFFULL, 0)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t numPoints = static_cast<uint32_t>(dimN);
    uint64_t batch64 = 1ULL;
    if (dimNum == 3U) {
        const int64_t dim0 = ptsShape.GetDim(0U);
        if (__builtin_expect((static_cast<uint64_t>(dim0) - 1ULL) >= 0xFFFFFFFFULL, 0)) {
            return ge::GRAPH_FAILED;
        }
        batch64 = static_cast<uint64_t>(dim0);
    } else if (dimNum > 3U) {
        for (size_t d = 0U; d + 2U < dimNum; ++d) {
            const int64_t dv = ptsShape.GetDim(d);
            if (dv <= 0 || static_cast<uint64_t>(dv) > (0xFFFFFFFFULL / batch64)) {
                return ge::GRAPH_FAILED;
            }
            batch64 *= static_cast<uint64_t>(dv);
        }
    }
    const uint32_t batch = static_cast<uint32_t>(batch64);

    uint32_t npoint = 128U;
    if (attrNpoint != nullptr) {
        const int64_t rawNpoint = *attrNpoint;
        if (__builtin_expect((static_cast<uint64_t>(rawNpoint) - 1ULL) >= 0xFFFFFFFFULL, 0)) {
            return ge::GRAPH_FAILED;
        }
        npoint = static_cast<uint32_t>(rawNpoint);
    }
    if (attrNpoint == nullptr || npoint > numPoints) {
        const gert::StorageShape* const outStorageShape = context->GetOutputShape(0);
        if (outStorageShape != nullptr) {
            const gert::Shape& outShape = outStorageShape->GetStorageShape();
            if (outShape.GetDimNum() >= 1U) {
                const int64_t outLast = outShape.GetDim(outShape.GetDimNum() - 1U);
                if (outLast > 0xFFFFFFFFLL) {
                    return ge::GRAPH_FAILED;
                }
                if (outLast > 0) {
                    npoint = static_cast<uint32_t>(outLast);
                }
            }
        } else if (npoint > numPoints) {
            npoint = numPoints;
        }
    }

    if ((batch <= maxAivCores) && (npoint <= numPoints)) {
        const bool isFp32 = (dtypePoints == ge::DT_FLOAT);
        const uint32_t fastMode = SelectFpsModeB(isFp32, batch, numPoints, npoint);
        if (fastMode != 0U) {
            return CommitModeBZeroTiling(context, isFp32, fastMode, batch, numPoints, npoint);
        }
    }

    const uint32_t usedCores = (batch < maxAivCores) ? batch : maxAivCores;
    const uint32_t baseGroups = batch / usedCores;
    const uint32_t remGroups = batch % usedCores;

    FurthestPointSampleTilingData* const tiling = context->GetTilingData<FurthestPointSampleTilingData>();
    if (__builtin_expect(tiling == nullptr, 0)) {
        return ge::GRAPH_FAILED;
    }
    tiling->npoint = npoint;
    tiling->packedHdr = (usedCores & 0xFFU) | (1U << 8U);
    tiling->batch = batch;
    tiling->numPoints = numPoints;
    tiling->baseGroups = baseGroups;
    tiling->remGroups = remGroups;
    SetRawTilingBytes(context, sizeof(FurthestPointSampleTilingData));

    context->SetBlockDim(usedCores);
    (void)context->SetScheduleMode(0U);
    if (__builtin_expect(!FitsGeneralInUbHost(dtypePoints, numPoints, npoint), 0)) {
        size_t* const currentWorkspace = context->GetWorkspaceSizes(1);
        if (currentWorkspace == nullptr) {
            return ge::GRAPH_FAILED;
        }
        fe::PlatFormInfos* const platformInfo = context->GetPlatformInfo();
        if (platformInfo == nullptr) {
            return ge::GRAPH_FAILED;
        }
        platform_ascendc::PlatformAscendC platform(platformInfo);
        const size_t sysWs = static_cast<size_t>(platform.GetLibApiWorkSpaceSize());
        const uint64_t elemBytes = (dtypePoints == ge::DT_FLOAT16) ? 2ULL : 4ULL;
        const uint64_t alignedN = (static_cast<uint64_t>(numPoints) + 255ULL) & ~255ULL;
        currentWorkspace[0] = sysWs + static_cast<size_t>(static_cast<uint64_t>(batch) * alignedN * elemBytes + 512ULL);
    }

    const uint32_t DT_POINTS = static_cast<uint32_t>(dtypePoints);
    const uint32_t mode = 0U;
    ASCENDC_TPL_SEL_PARAM(context, DT_POINTS, mode);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (__builtin_expect(context == nullptr, 0)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* ptsShapePtr = nullptr;
    ge::DataType dtypePoints = ge::DT_UNDEFINED;
    if (__builtin_expect(!QueryInputShapeAndDtype(context, ptsShapePtr, dtypePoints), 0)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t maxAivCores = QueryAivCoresFast(context);
    if (__builtin_expect(maxAivCores == 0U, 0)) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& ptsShape = *ptsShapePtr;
    const size_t dimNum = ptsShape.GetDimNum();
    const gert::RuntimeAttrs* const attrs = context->GetAttrs();
    const int64_t* const attrNpoint = (attrs != nullptr) ? attrs->GetInt(0) : nullptr;

    // ===== Ultra-lean hot 0B fast-commit path (18 specialized shapes, 0 .text.unlikely, 3-cycle LUT64) =====
    const bool isFp32 = (dtypePoints == ge::DT_FLOAT);
    const bool isSupportedDt = isFp32 | (dtypePoints == ge::DT_FLOAT16);
    if (__builtin_expect(isSupportedDt & (dimNum == 3U) & (attrNpoint != nullptr), 1)) {
        const int64_t dim0 = ptsShape.GetDim(0U);
        const int64_t dim1 = ptsShape.GetDim(1U);
        const int64_t dim2 = ptsShape.GetDim(2U);
        const int64_t rawK = *attrNpoint;
        if (__builtin_expect((dim2 == 3) &
                             ((static_cast<uint64_t>(dim0) - 1ULL) < static_cast<uint64_t>(maxAivCores)) &
                             (((static_cast<uint64_t>(dim1) | static_cast<uint64_t>(rawK)) >> 32U) == 0ULL), 1)) {
            const uint32_t batch = static_cast<uint32_t>(dim0);
            const uint32_t numPoints = static_cast<uint32_t>(dim1);
            const uint32_t npoint = static_cast<uint32_t>(rawK);
            const uint32_t fastMode = SelectFpsModeB(isFp32, batch, numPoints, npoint);
            if (__builtin_expect(fastMode != 0U, 1)) {
                return CommitModeBZeroTiling(context, isFp32, fastMode, batch, numPoints, npoint);
            }
        }
    }
    return TilingFuncGeneralCold(context, ptsShapePtr, dtypePoints, maxAivCores, attrNpoint);
}
}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext* context)
{
    if (__builtin_expect(context == nullptr, 0)) {
        return GRAPH_FAILED;
    }
    const gert::Shape* const inShape = context->GetInputShape(0);
    gert::Shape* const outShape = context->GetOutputShape(0);
    if (__builtin_expect((inShape == nullptr) | (outShape == nullptr), 0)) {
        return GRAPH_FAILED;
    }
    const size_t dimNum = inShape->GetDimNum();
    const gert::RuntimeAttrs* const attrs = context->GetAttrs();
    const int64_t* const attrNpoint = (attrs != nullptr) ? attrs->GetInt(0) : nullptr;
    if (__builtin_expect((dimNum == 3U) & (attrNpoint != nullptr), 1)) {
        const int64_t rawK = *attrNpoint;
        if (__builtin_expect(rawK <= 0, 0)) {
            return GRAPH_FAILED;
        }
        const int64_t dimN = inShape->GetDim(1U);
        const int64_t npoint = (dimN > 0 && rawK > dimN) ? dimN : rawK;
        outShape->SetDimNum(2U);
        outShape->SetDim(0U, inShape->GetDim(0U));
        outShape->SetDim(1U, npoint);
        return GRAPH_SUCCESS;
    }
    if (dimNum < 2U) {
        return GRAPH_FAILED;
    }
    if (attrNpoint != nullptr && *attrNpoint <= 0) {
        return GRAPH_FAILED;
    }
    int64_t npoint = (attrNpoint != nullptr) ? (*attrNpoint) : 128;
    const int64_t dimN = inShape->GetDim(dimNum - 2U);
    if (dimN > 0 && npoint > dimN) {
        npoint = dimN;
    }
    outShape->SetDimNum(dimNum - 1U);
    for (size_t d = 0U; d + 2U < dimNum; ++d) {
        outShape->SetDim(d, inShape->GetDim(d));
    }
    outShape->SetDim(dimNum - 2U, npoint);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (__builtin_expect(context == nullptr, 0)) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class FurthestPointSample : public OpDef {
public:
    explicit FurthestPointSample(const char* name) : OpDef(name)
    {
        this->Input("points")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("npoint").AttrType(OPTIONAL).Int(128);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(FurthestPointSample);

}  // namespace ops
