#include "kernel_operator.h"
#include "furthest_point_sample_tiling.h"
#include "tiling_key_furthest_point_sample.h"

namespace Fp32BlockOpt {
template <typename T>
__aicore__ inline uint64_t ScanWinningBlock(
    __ubuf__ T *mdUb, uint64_t winBlk, uint32_t winVal) {

    const __ubuf__ uint64_t *blkPtr = reinterpret_cast<const __ubuf__ uint64_t *>(mdUb) + (winBlk << 2);
    uint64_t w0 = blkPtr[0];
    uint64_t w1 = blkPtr[1];
    uint64_t w2 = blkPtr[2];
    uint64_t w3 = blkPtr[3];

    const uint64_t m = ((static_cast<uint32_t>(w0) == winVal) ? 1ULL : 0ULL)
                     | ((static_cast<uint32_t>(w0 >> 32) == winVal) ? 2ULL : 0ULL)
                     | ((static_cast<uint32_t>(w1) == winVal) ? 4ULL : 0ULL)
                     | ((static_cast<uint32_t>(w1 >> 32) == winVal) ? 8ULL : 0ULL)
                     | ((static_cast<uint32_t>(w2) == winVal) ? 16ULL : 0ULL)
                     | ((static_cast<uint32_t>(w2 >> 32) == winVal) ? 32ULL : 0ULL)
                     | ((static_cast<uint32_t>(w3) == winVal) ? 64ULL : 0ULL)
                     | 128ULL;
    const uint64_t off = static_cast<uint64_t>(AscendC::GetSFFValue<1>(m));
    return (winBlk << 3) | off;
}

template <uint32_t kWords>
__aicore__ inline void InitFp32GatherMask(__ubuf__ uint64_t *mask) {
    constexpr uint64_t m0 = 0x9249249249249249ULL;
    constexpr uint64_t m1 = 0x4924924924924924ULL;
    constexpr uint64_t m2 = 0x2492492492492492ULL;
    static_assert(kWords % 3U != 1U);
    for (uint32_t w = 0U; w < kWords - kWords % 3U; w += 3U) {
        mask[w] = m0;
        mask[w + 1U] = m1;
        mask[w + 2U] = m2;
    }
    if constexpr (kWords % 3U == 2U) {
        mask[kWords - 2U] = m0;
        mask[kWords - 1U] = m1;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
}

struct alignas(32) Fp32BatchState {
    uint64_t points;
    uint64_t idx;
    uint32_t blockDim;
    uint32_t remaining;
    uint32_t npoint;
};

static_assert(sizeof(Fp32BatchState) == 32U);

namespace N1024Fp32 {
constexpr uint32_t kCount = 1024U;
constexpr uint32_t kVecBytes = kCount * sizeof(float);
constexpr uint32_t kRawBytes = 3U * kVecBytes;
constexpr uint32_t kMaskWords = 3U * kCount / 64U + 8U;
constexpr uint32_t kStride = kVecBytes + 1024U;
constexpr uint32_t kOutBytes = 1024U * sizeof(int32_t);

constexpr uint32_t offR2 = 512U;
constexpr uint32_t offX  = offR2 + kStride;
constexpr uint32_t offY  = offX + kStride;
constexpr uint32_t offZ  = offY + kStride;
constexpr uint32_t offMinDist = offZ + kStride;
constexpr uint32_t kMdStride  = 7168U;
constexpr uint32_t offDistB   = offMinDist + kMdStride;
constexpr uint32_t offDist    = offDistB + kStride + 256U;
constexpr uint32_t offDistA   = offDist + kStride;
constexpr uint32_t offReduceWork = (offDistA + kStride + 511U) & ~511U;
constexpr uint32_t offTrimReduce = offReduceWork + 256U;
constexpr uint32_t offRaw = offReduceWork + 512U;
constexpr uint32_t offMask = offRaw + kRawBytes;
constexpr uint32_t offOutIdx = (offMask + 576U + 31U) & ~31U;
constexpr uint32_t offBatchState = offOutIdx + kOutBytes;

constexpr int32_t kQueryY  = static_cast<int32_t>((offY - offX) / sizeof(float));
constexpr int32_t kQueryZ  = static_cast<int32_t>((offZ - offX) / sizeof(float));
constexpr int32_t kQueryR2 = -static_cast<int32_t>((offX - offR2) / sizeof(float));

constexpr uint32_t kTrimStride = 2560U;
constexpr uint32_t kTrimY   = kTrimStride;
constexpr uint32_t kTrimIdx = 2U * kTrimStride;
constexpr uint32_t kTrimX   = 3U * kTrimStride + 256U;
constexpr uint32_t kTrimZ   = kTrimX + kTrimStride;
constexpr uint32_t kTrimMd  = kTrimZ + kTrimStride + 256U;
constexpr uint32_t kTrimBankBytes = (kTrimMd + kVecBytes + 511U) & ~511U;
constexpr uint32_t offTrimBanks = 65536U;
constexpr uint32_t offSelMask = offTrimBanks + 2U * kTrimBankBytes;
constexpr uint32_t kMaxKept = 640U;

constexpr uint32_t kMatrixMax = 128U;
constexpr uint32_t kMatrixRowBytes = kMatrixMax * sizeof(float);
constexpr uint32_t kMatrixRowBlocks = kMatrixRowBytes / 32U;
constexpr uint32_t kMatrixBytes = kMatrixMax * kMatrixRowBytes;
constexpr uint32_t kPassRows = 32U;
constexpr uint32_t kMinPassRows = 8U;
constexpr uint32_t kScratchBytes = kPassRows * kMatrixRowBytes;
constexpr uint32_t kBcastBytes = kMatrixMax * 2U * 32U;

constexpr uint32_t offMatrixX   = offDistB + 32U;
constexpr uint32_t offMatrixY   = offDistB + 2U * kMatrixRowBytes;
constexpr uint32_t offMatrixZ   = offMatrixY + 2U * kMatrixRowBytes + 32U;
constexpr uint32_t offMatrixZb  = (offMatrixZ + 2U * kMatrixRowBytes + 511U) & ~511U;
constexpr uint32_t offMatrixMd  = offMatrixZb + kBcastBytes + 256U;
constexpr uint32_t offMatrixXb  = offRaw;
constexpr uint32_t offMatrixYb  = offMatrixXb + 32U;

constexpr uint32_t offDistS0    = offTrimBanks + 256U;
constexpr uint32_t offMatrixD   = offTrimBanks;

constexpr uint32_t offMdB       = 131072U;
constexpr uint32_t offTrimMdB   = offMdB + kMdStride;
constexpr uint32_t offTrimDist  = offTrimMdB + kStride + 256U;
constexpr uint32_t offMatrixDx  = offMdB + kMdStride;
constexpr uint32_t offMatrixDy  = offMatrixDx + kScratchBytes + 256U;
constexpr uint32_t offMatrixDz  = offMatrixDy + kScratchBytes;
constexpr uint32_t offMatrixIdx = offMatrixDz + kScratchBytes;
constexpr uint32_t offInitIdx   = 196608U - kVecBytes;
static_assert(offDistS0 % 512U == 256U && offDistS0 + kStride <= offSelMask);
static_assert(offTrimDist % 512U == 256U && offTrimDist + kStride <= offInitIdx);

static_assert(offBatchState + sizeof(Fp32BatchState) <= offTrimBanks);
static_assert(offMatrixX + 2U * kMatrixRowBytes - 32U <= offMatrixY &&
              offMatrixY + 2U * kMatrixRowBytes <= offMatrixZ && offMatrixZ + 2U * kMatrixRowBytes <= offMatrixZb);
static_assert(offMatrixMd + kMatrixRowBytes <= offReduceWork && offMatrixXb + kBcastBytes <= offMask);
static_assert(offSelMask + 512U <= offMdB && offMatrixD + kMatrixBytes == offMdB);
static_assert(offMdB + kVecBytes <= offMatrixDx && offMatrixIdx + kMatrixRowBytes <= offInitIdx);
static_assert(offInitIdx % 512U == 0U && offInitIdx + kVecBytes <= 196608U);
static_assert(offR2 % 512U == 0U && offX % 512U == 0U && offY % 512U == 0U && offZ % 512U == 0U &&
              offMinDist % 512U == 0U && offMdB % 512U == 0U && offReduceWork % 512U == 0U &&
              offDist % 512U == 256U && offDistA % 512U == 256U && offTrimReduce % 512U == 256U &&
              kTrimMd % 512U == 0U && offTrimMdB % 512U == 0U);
static_assert(offMatrixD % 512U == 0U && offMatrixDx % 512U == 0U && offMatrixMd % 512U == 256U &&
              offMatrixDy % 512U == 256U && offMatrixDz % 512U == 256U);
static_assert(offMatrixX % 64U == 32U && offMatrixY % 64U == 0U && offMatrixZ % 64U == 32U &&
              offMatrixXb % 512U == 0U && offMatrixYb % 512U == 32U && offMatrixZb % 512U == 0U);
static_assert(kTrimIdx + kMaxKept * sizeof(uint32_t) <= kTrimX);
static_assert(kTrimIdx + kVecBytes <= kTrimZ);

template <typename T = float>
__aicore__ inline __ubuf__ T *Ub(uint32_t offset) {
    return reinterpret_cast<__ubuf__ T *>(offset);
}

__aicore__ inline void LoadBatchPoints(GM_ADDR points) {
    constexpr uint32_t kC = kRawBytes / 2U;
    copy_gm_to_ubuf(Ub<void>(offRaw),      reinterpret_cast<__gm__ void *>(points),      0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<void>(offRaw + kC), reinterpret_cast<__gm__ void *>(points + kC), 0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
}

__aicore__ inline void InitGatherMaskVec() {
    auto *mask32 = Ub<uint32_t>(offMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(mask32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(mask32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(mask32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void InitIndices() {
    auto *seed = Ub<uint64_t>(offInitIdx);
    seed[0] = (1ULL << 32) | 0ULL;
    seed[1] = (3ULL << 32) | 2ULL;
    seed[2] = (5ULL << 32) | 4ULL;
    seed[3] = (7ULL << 32) | 6ULL;
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    auto *indices = Ub<int32_t>(offInitIdx);
    set_mask_count();
    for (uint32_t count = 8U; count < kCount; count *= 2U) {
        int32_t add = static_cast<int32_t>(count);
        set_vector_mask(0ULL, count);
        vadds(indices + count, indices, add, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

constexpr uint8_t kFullReps = 16U;
constexpr uint8_t kPadReps  = 19U;
constexpr uint8_t kVcgReps  = 28U;

constexpr uint32_t kLongSamples = 128U;
constexpr uint32_t kStage1EarlyStep = 47U;
constexpr uint32_t kStage1Step = 55U;
constexpr uint32_t kMatrixStep = 96U;
constexpr float kStage1EarlyScale = 0.379f;
constexpr float kStage1Scale = 0.40f;
constexpr float kMatrixScale = 0.695f;
constexpr uint32_t kStage1Max = 512U;
constexpr uint8_t kStage1MinReps = 13U;
constexpr uint32_t kFp32Lanes = 64U;
constexpr uint32_t kRepeatBytes = kFp32Lanes * sizeof(float);

constexpr uint32_t offTrimA = offTrimBanks;
constexpr uint32_t offStage1X = offTrimA + kStride;
constexpr uint32_t offStage1Y = offStage1X + kStride;
constexpr uint32_t offStage1Z = offStage1Y + kStride;
constexpr uint32_t offStage1Idx = offStage1Z + kStride;
constexpr uint32_t offStage1Md = offStage1Idx + kStride;
constexpr uint32_t offStage1MdB = (offMatrixIdx + kMatrixRowBytes + 511U) & ~511U;
constexpr uint32_t offStage2 = offSelMask + 512U;
constexpr uint32_t offMatrixCert = offReduceWork + 128U;
constexpr uint8_t kStage1ZeroReps = 5U * (kStride / kRepeatBytes);

static_assert(kStage1EarlyStep < kStage1Step && kStage1Step < kMatrixStep &&
              kMatrixStep < kLongSamples - 1U && (kMatrixStep - kStage1EarlyStep) % 2U == 1U &&
              (kMatrixStep - kStage1Step) % 2U == 1U);
static_assert(kStage1Max == 8U * kFp32Lanes && kStage1Max / kFp32Lanes + 1U < kStage1MinReps);
static_assert(kStage1MinReps <= kPadReps && kPadReps * kRepeatBytes <= kStride &&
              kVecBytes <= kStride && kStride % 512U == 0U);
static_assert(offTrimA % 512U == 0U && offStage1MdB % 512U == 0U &&
              offDist % 512U == 256U && offTrimReduce % 512U == 256U);
static_assert(offStage1Md + kStride <= offSelMask && offStage2 + kTrimBankBytes <= offMdB);
static_assert(kStage1Max * sizeof(float) <= kTrimStride &&
              kTrimMd + kStage1Max * sizeof(float) <= kTrimBankBytes);
static_assert(offMatrixIdx + kMatrixRowBytes <= offStage1MdB &&
              offStage1MdB + kStage1MinReps * kRepeatBytes <= offInitIdx);
static_assert(offDist + kPadReps * kRepeatBytes <= offDistA &&
              offReduceWork + 32U <= offMatrixCert && offMatrixCert + 32U <= offTrimReduce);

__aicore__ inline __ubuf__ uint32_t *BuildTrimMask(uint32_t offset, uint32_t count, float cut,
                                                   AscendC::CMPMODE mode) {
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::CompareScalarCompute(Ub<uint8_t>(offSelMask), Ub(offset), cut, mode, (count + 63U) & ~63U);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, count);
    return Ub<uint32_t>(offSelMask);
}

__aicore__ inline void GatherPointsAndNorms(bool mayTrim) {
    constexpr uint32_t kCP = 512U;
    set_mask_count();
    set_vector_mask(0ULL, 3U * kCP);
    auto *raw = Ub<uint32_t>(offRaw);
    auto *mX = Ub<uint32_t>(offMask);
    auto *mY = Ub<uint32_t>(offMask + 64U);
    auto *mZ = Ub<uint32_t>(offMask + 32U);
    auto *uX = Ub<uint32_t>(offX);
    auto *uY = Ub<uint32_t>(offY);
    auto *uZ = Ub<uint32_t>(offZ);
    vreducev2(uX,       raw,            mX, 1, 1, 0, 8, 0);
    vreducev2(uY,       raw,            mY, 1, 1, 0, 8, 0);
    vreducev2(uZ,       raw,            mZ, 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vreducev2(uX + kCP, raw + 3U * kCP, mX, 1, 1, 0, 8, 0);
    vreducev2(uY + kCP, raw + 3U * kCP, mY, 1, 1, 0, 8, 0);
    vreducev2(uZ + kCP, raw + 3U * kCP, mZ, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    {
        float zf = 0.0f;
        vector_dup(Ub(offX) + kCount, zf, 4, 1, 1, 8, 0);
        vector_dup(Ub(offY) + kCount, zf, 4, 1, 1, 8, 0);
        vector_dup(Ub(offZ) + kCount, zf, 4, 1, 1, 8, 0);
        vector_dup(Ub(offR2) + kCount, zf, 4, 1, 1, 8, 0);
        vector_dup(Ub(offMinDist) + kCount, zf, 12, 1, 1, 8, 0);
        vector_dup(Ub(offMdB) + kCount, zf, 12, 1, 1, 8, 0);
    }
    auto *dist = Ub(offDistS0);
    vmul(dist, Ub(offX), Ub(offX), kPadReps, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offY), Ub(offY), kPadReps, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offZ), Ub(offZ), kPadReps, 1, 1, 1, 8, 8, 8);
    float half = 0.5f;
    vmuls(Ub(offR2), dist, half, kPadReps, 1, 1, 8, 8);
}

__aicore__ inline void SeedMinima() {
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *raw = Ub(offRaw);
    float x0 = raw[0];
    float y0 = raw[1];
    float z0 = raw[2];
    float q2 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    auto *dist = Ub(offDistS0);
    float nx = -x0;
    vadds(dist, Ub(offR2), q2, 16, 1, 1, 8, 8);
    float ny = -y0;
    vaxpy(dist, Ub(offX), nx, kPadReps, 1, 1, 8, 8);
    float nz = -z0;
    vaxpy(dist, Ub(offY), ny, kPadReps, 1, 1, 8, 8);
    vaxpy(dist, Ub(offZ), nz, kPadReps, 1, 1, 8, 8);
    auto *d16 = Ub<uint16_t>(offDistS0);
    set_vector_mask(~0ULL, ~0ULL);
    vor(Ub<uint16_t>(offMinDist), d16, d16, kFullReps, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, ~0ULL);
}

__aicore__ inline void UpdateFullMinima(uint32_t curIdx, uint32_t &mdOff) {
    const auto *query = Ub(offX) + curIdx;
    auto *dist = Ub(offDistS0);
    float q2 = query[kQueryR2];
    float nx = -query[0];
    vadds(dist, Ub(offR2), q2, 16, 1, 1, 8, 8);
    float ny = -query[kQueryY];
    vaxpy(dist, Ub(offX), nx, kPadReps, 1, 1, 8, 8);
    float nz = -query[kQueryZ];
    vaxpy(dist, Ub(offY), ny, kPadReps, 1, 1, 8, 8);
    vaxpy(dist, Ub(offZ), nz, kPadReps, 1, 1, 8, 8);
    const uint32_t nextMd = mdOff ^ offMinDist ^ offMdB;
    vmin(Ub(nextMd), Ub(mdOff), dist, kFullReps, 1, 1, 1, 8, 8, 8);
    mdOff = nextMd;
}

__aicore__ inline void ReduceFullMinima(uint32_t mdOff) {
    vcgmax(Ub(offDistS0), Ub(mdOff), kVcgReps, 1, 1, 8);
    vcmax(Ub(offReduceWork), Ub(offDistS0), 2, 1, 1, 8, Order_t::ONLY_INDEX);
}

__aicore__ inline uint64_t FetchMax() {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}

__aicore__ inline uint64_t StoreAndFetchMax(__ubuf__ volatile int32_t *outSlot, uint32_t value) {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    *outSlot = static_cast<int32_t>(value);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}

__aicore__ inline bool IsNonPositiveMax(uint32_t bits) {
    return bits == 0U || bits >= 0x80000000U;
}

__aicore__ inline uint32_t FullWinner(uint64_t mmc, uint32_t mdOff) {
    const uint32_t blockStart = static_cast<uint32_t>(mmc >> 32U) * 8U;
    const uint32_t winVal = static_cast<uint32_t>(mmc);
    const auto *lanes = Ub<uint32_t>(mdOff) + blockStart;
    const uint64_t matches = ((lanes[0] == winVal) ? 1ULL : 0ULL)
                           | ((lanes[1] == winVal) ? 2ULL : 0ULL)
                           | ((lanes[2] == winVal) ? 4ULL : 0ULL)
                           | ((lanes[3] == winVal) ? 8ULL : 0ULL)
                           | ((lanes[4] == winVal) ? 16ULL : 0ULL)
                           | ((lanes[5] == winVal) ? 32ULL : 0ULL)
                           | ((lanes[6] == winVal) ? 64ULL : 0ULL)
                           | 128ULL;
    return blockStart + static_cast<uint32_t>(AscendC::GetSFFValue<1>(matches));
}

__aicore__ inline uint32_t FetchKeptCount() {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint32_t>(get_rsvd_cnt());
}

__aicore__ inline uint32_t CompactTrimSet(uint32_t srcBase, uint32_t srcMdOff, uint32_t dstBase,
                                         uint32_t srcN, float cut, bool canUseMatrix) {
    const bool fromFull = srcBase == 0U;
    auto *mask = BuildTrimMask(srcMdOff, srcN, cut, AscendC::CMPMODE::GE);
    if (!fromFull) {
        vreducev2(Ub<uint32_t>(dstBase + kTrimX), Ub<uint32_t>(srcBase + kTrimX), mask, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(dstBase + kTrimY), Ub<uint32_t>(srcBase + kTrimY), mask, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(dstBase + kTrimZ), Ub<uint32_t>(srcBase + kTrimZ), mask, 1, 1, 0, 8, 0);
    }

    const uint32_t srcIdx = fromFull ? offInitIdx : srcBase + kTrimIdx;
    vreducev2(Ub<uint32_t>(dstBase + kTrimIdx), Ub<uint32_t>(srcIdx),   mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(dstBase + kTrimMd),  Ub<uint32_t>(srcMdOff), mask, 1, 1, 0, 8, 0);
    const uint32_t kept = FetchKeptCount();
    if (kept == 0U || kept > kMaxKept) return kept;
    if (fromFull) {
        vreducev2(Ub<uint32_t>(dstBase + kTrimX), Ub<uint32_t>(offX), mask, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(dstBase + kTrimY), Ub<uint32_t>(offY), mask, 1, 1, 0, 8, 0);
        vreducev2(Ub<uint32_t>(dstBase + kTrimZ), Ub<uint32_t>(offZ), mask, 1, 1, 0, 8, 0);
    }
    const bool needR2 = !canUseMatrix || kept > kMatrixMax;
    if (needR2) {
        vreducev2(Ub<uint32_t>(dstBase), Ub<uint32_t>(fromFull ? offR2 : srcBase), mask, 1, 1, 0, 8, 0);
    }
    if (fromFull || needR2) {
        pipe_barrier(PIPE_V);
    }
    return kept;
}

__aicore__ inline void StageMatrixAxis(uint32_t src, uint32_t coords, uint32_t broadcast,
                                       uint8_t colReps, uint32_t repeats) {
    auto *bits = Ub<uint16_t>(src);
    vor(Ub<uint16_t>(coords), bits, bits, colReps, 2, 1, 1, kMatrixRowBlocks, 8, 8);
    vbrcb(Ub<uint32_t>(broadcast), Ub<uint32_t>(src), 2, kMatrixRowBlocks, repeats);
}

template <uint32_t kColReps>
__aicore__ inline void SubtractMatrixRows(uint32_t dst, uint32_t broadcast, uint32_t coords, uint32_t rows) {
    vsub(Ub(dst), Ub(broadcast), Ub(coords), rows, 1, 0, 2, kMatrixRowBlocks, 2, 0);
    if constexpr (kColReps == 2U) {
        vsub(Ub(dst + kMatrixRowBytes / 2U), Ub(broadcast), Ub(coords + kMatrixRowBytes),
             rows, 1, 0, 2, kMatrixRowBlocks, 2, 0);
    }
}

template <uint32_t kColReps, bool kShortPass = false>
__aicore__ inline void BuildMatrixRows(uint32_t first, uint32_t rows) {
    constexpr uint32_t kRepStride = kMatrixRowBlocks / kColReps;
    const uint32_t start = first * 2U * 32U;
    SubtractMatrixRows<kColReps>(offMatrixDx, offMatrixXb + start, offMatrixX, rows);
    SubtractMatrixRows<kColReps>(offMatrixDy, offMatrixYb + start, offMatrixY, rows);
    SubtractMatrixRows<kColReps>(offMatrixDz, offMatrixZb + start, offMatrixZ, rows);
    auto *d = Ub(offMatrixD + first * kMatrixRowBytes);
    auto *dx = Ub(offMatrixDx);
    auto *dy = Ub(offMatrixDy);
    auto *dz = Ub(offMatrixDz);
    const uint32_t tiles = kColReps * rows;
    if constexpr (kShortPass) pipe_barrier(PIPE_V);
    vmul(d, dx, dx, tiles, 1, 1, 1, kRepStride, kRepStride, kRepStride);
    if constexpr (kShortPass) pipe_barrier(PIPE_V);
    vmla(d, dy, dy, tiles, 1, 1, 1, kRepStride, kRepStride, kRepStride);
    if constexpr (kShortPass) pipe_barrier(PIPE_V);
    vmla(d, dz, dz, tiles, 1, 1, 1, kRepStride, kRepStride, kRepStride);
}

template <uint32_t kColReps>
__aicore__ inline void BuildMatrixPasses(uint32_t count) {

    constexpr uint32_t kMinRows = 2U * kMinPassRows / kColReps;
    if (count < kMinRows) {
        BuildMatrixRows<kColReps, true>(0U, count);
        return;
    }
    #pragma unroll 1
    for (uint32_t first = 0U; first < count;) {
        const uint32_t left = count - first;
        const uint32_t rows = left <= kPassRows ? left :
            (left < kPassRows + kMinRows ? left - kMinRows : kPassRows);
        BuildMatrixRows<kColReps>(first, rows);
        first += rows;
    }
}

__aicore__ inline uint32_t BuildDistanceMatrix(uint32_t base, uint32_t count, uint32_t curIdx) {
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    const bool wide = count > 64U;
    const uint8_t colReps = wide ? 2U : 1U;
    auto *srcMd = Ub(base + kTrimMd);
    vadd(Ub(offMatrixMd), srcMd, srcMd, colReps, 1, 1, 1, 8, 8, 8);
    auto *srcIdx = Ub<uint16_t>(base + kTrimIdx);
    vor(Ub<uint16_t>(offMatrixIdx), srcIdx, srcIdx, colReps, 1, 1, 1, 8, 8, 8);
    const uint32_t repeats = (count + 7U) / 8U;
    StageMatrixAxis(base + kTrimX, offMatrixX, offMatrixXb, colReps, repeats);
    StageMatrixAxis(base + kTrimY, offMatrixY, offMatrixYb, colReps, repeats);
    StageMatrixAxis(base + kTrimZ, offMatrixZ, offMatrixZb, colReps, repeats);

    const auto *compactIndices = Ub<uint32_t>(base + kTrimIdx);
    uint32_t row = 0U;
    uint32_t upper = count;
    while (row < upper) {
        const uint32_t mid = (row + upper) >> 1U;
        if (compactIndices[mid] < curIdx) {
            row = mid + 1U;
        } else {
            upper = mid;
        }
    }
    pipe_barrier(PIPE_V);
    if (row == count || compactIndices[row] != curIdx) {
        return count;
    }

    if (wide) {
        BuildMatrixPasses<2U>(count);
    } else {
        BuildMatrixPasses<1U>(count);
    }

    auto *md16 = Ub<uint16_t>(offMatrixMd);
    vor(Ub<uint16_t>(offDistA), md16, md16, colReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if ((count & 63U) != 0U) {
        set_vector_mask(0ULL, ~0ULL << (count & 63U));
        float zf = 0.0f;
        vector_dup(Ub(offDistA) + (count & ~63U), zf, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, ~0ULL);
    return row;
}

__aicore__ inline bool MatrixHasUniqueWinner(uint8_t reps) {
    const auto *mask = Ub<uint64_t>(offMatrixCert);
    const uint64_t low = mask[0];
    const uint64_t high = reps == 2U ? mask[1] : 0ULL;
    return ((low & (low - 1ULL)) | (high & (high - 1ULL))) == 0ULL &&
           ((low == 0ULL) != (high == 0ULL));
}

template <bool kCertify = false>
__aicore__ inline void RunMatrix(uint32_t base, uint32_t count, uint32_t cutBits, uint32_t end,
                                 uint32_t &step, uint32_t &curIdx, float gap = 0.0f) {
    uint32_t row = BuildDistanceMatrix(base, count, curIdx);
    if (row == count) {
        return;
    }
    const auto *indices = Ub<uint32_t>(offMatrixIdx);
    constexpr uint32_t offMatMdA = offDistA;
    constexpr uint32_t offMatMdB = offMatrixDy;
    uint32_t matMdOff = offMatMdA;
    uint32_t selectedIdx = curIdx;
    auto *out = Ub<volatile int32_t>(offOutIdx) + step;
    const auto *outEnd = Ub<volatile int32_t>(offOutIdx) + end;
    const uint8_t colReps = count > kFp32Lanes ? 2U : 1U;
    const float minWin = __builtin_bit_cast(float, cutBits + 4U) + gap;
    bool pendingCheck = false;
    if constexpr (kCertify) {
        set_vector_mask(~0ULL, ~0ULL);
    }
    uint64_t mmc = 0ULL;
    if constexpr (!kCertify) {
        auto *matMdA = Ub(offMatMdA);
        auto *matMdB = Ub(offMatMdB);
        #pragma unroll 1
        while (out + 1 < outEnd) {
            vmin(matMdB, matMdA, Ub(offMatrixD + row * kMatrixRowBytes), kStage1MinReps, 1, 1, 1, 8, 8, 8);
            vcmax(Ub(offReduceWork), matMdB, colReps, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            *out++ = static_cast<int32_t>(selectedIdx);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            row = static_cast<uint32_t>(mmc >> 32U);
            selectedIdx = indices[row];

            vmin(matMdA, matMdB, Ub(offMatrixD + row * kMatrixRowBytes), kStage1MinReps, 1, 1, 1, 8, 8, 8);
            vcmax(Ub(offReduceWork), matMdA, colReps, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            *out++ = static_cast<int32_t>(selectedIdx);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            row = static_cast<uint32_t>(mmc >> 32U);
            if (out != outEnd) selectedIdx = indices[row];
        }
        if (out != outEnd) {
            vmin(matMdB, matMdA, Ub(offMatrixD + row * kMatrixRowBytes), kStage1MinReps, 1, 1, 1, 8, 8, 8);
            vcmax(Ub(offReduceWork), matMdB, colReps, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            *out++ = static_cast<int32_t>(selectedIdx);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            row = static_cast<uint32_t>(mmc >> 32U);
        }
    } else {
        #pragma unroll 1
        for (;;) {
            const uint32_t nextMd = matMdOff ^ offMatMdA ^ offMatMdB;
            vmin(Ub(nextMd), Ub(matMdOff), Ub(offMatrixD + row * kMatrixRowBytes), kStage1MinReps, 1, 1, 1, 8, 8, 8);
            matMdOff = nextMd;
            vcmax(Ub(offReduceWork), Ub(matMdOff), colReps, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            *out++ = static_cast<int32_t>(selectedIdx);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            row = static_cast<uint32_t>(mmc >> 32U);
            const uint32_t winBits = static_cast<uint32_t>(mmc);
            const float win = __builtin_bit_cast(float, winBits);
            if ((pendingCheck && !MatrixHasUniqueWinner(colReps)) ||
                row >= count || winBits >= 0x7F800000U || win < minWin) {
                return;
            }
            AscendC::CompareScalarCompute(Ub<uint8_t>(offMatrixCert), Ub(matMdOff), win - gap,
                                          AscendC::CMPMODE::GE, colReps * kFp32Lanes);
            pendingCheck = true;
            if (out == outEnd) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                if (!MatrixHasUniqueWinner(colReps)) return;
                break;
            }
            selectedIdx = indices[row];
        }
    }
    const uint32_t winVal = static_cast<uint32_t>(mmc);
    if (winVal < cutBits + 0x00800004U || winVal >= 0x7F800000U) {
        return;
    }
    step = end;
    curIdx = indices[row];
}

template <bool kRestore = false>
__aicore__ inline uint32_t CompactStage1(uint32_t fullMdOff, float cut) {
    auto *mask = BuildTrimMask(fullMdOff, kCount, cut, AscendC::CMPMODE::GE);
    uint32_t kept = 0U;
    if constexpr (!kRestore) {

        vreducev2(Ub<uint32_t>(offStage1Md), Ub<uint32_t>(fullMdOff), mask, 1, 1, 0, 8, 0);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vcgmax(Ub(offDistS0), Ub(offR2), kFullReps, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcmax(Ub(offReduceWork), Ub(offDistS0), 2, 1, 1, 8, Order_t::ONLY_INDEX);
        kept = FetchKeptCount();
        const uint32_t maxR2Bits = static_cast<uint32_t>(get_max_min_cnt());
        if (maxR2Bits >= 0x7C000000U) return 0U;
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    if constexpr (!kRestore) {
        if (kept == 0U || kept > kStage1Max) return kept;
    }

    float zero = 0.0f;
    vector_dup(Ub(offTrimA), zero, kStage1ZeroReps, 1, 1, 8, 0);
    if constexpr (!kRestore) {

        const uint32_t tailStart = kept & ~(kFp32Lanes - 1U);
        const uint8_t tailReps = kStage1MinReps - 1U - tailStart / kFp32Lanes;
        auto *mdTail = Ub(offStage1Md) + tailStart;
        vector_dup(mdTail + kFp32Lanes, zero, tailReps, 1, 1, 8, 0);
        set_vector_mask(0ULL, ~0ULL << (kept % kFp32Lanes));
        vector_dup(mdTail, zero, 1, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);

    set_mask_count();
    set_vector_mask(0ULL, kCount);
    vreducev2(Ub<uint32_t>(offTrimA), Ub<uint32_t>(offR2), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage1X), Ub<uint32_t>(offX), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage1Y), Ub<uint32_t>(offY), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage1Z), Ub<uint32_t>(offZ), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage1Idx), Ub<uint32_t>(offInitIdx), mask, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    return kept;
}

__aicore__ inline uint64_t RunStage1(uint32_t kept, uint32_t curIdx, uint32_t &mdOff,
                                    uint32_t step, uint32_t limit) {
    const uint8_t reps = (kept + kFp32Lanes - 1U) / kFp32Lanes;
    auto *r2 = Ub(offTrimA);
    auto *x = Ub(offStage1X);
    auto *y = Ub(offStage1Y);
    auto *z = Ub(offStage1Z);
    const auto *indices = Ub<uint32_t>(offStage1Idx);
    auto *dist = Ub(offDist);
    auto *reduce = Ub(offTrimReduce);
    const auto *query = Ub<volatile float>(offX) + curIdx;
    auto *out = Ub<volatile int32_t>(offOutIdx) + step;
    const auto *outEnd = Ub<volatile int32_t>(offOutIdx) + limit;
    uint64_t mmc;
    #pragma unroll 1
    do {
        float q2 = query[kQueryR2];
        float nx = -query[0];
        vadds(dist, r2, q2, 15, 1, 1, 8, 8);
        float ny = -query[kQueryY];
        vaxpy(dist, x, nx, kPadReps, 1, 1, 8, 8);
        float nz = -query[kQueryZ];
        vaxpy(dist, y, ny, kPadReps, 1, 1, 8, 8);
        vaxpy(dist, z, nz, kPadReps, 1, 1, 8, 8);
        const uint32_t nextMd = mdOff ^ offStage1Md ^ offStage1MdB;
        vmin(Ub(nextMd), Ub(mdOff), dist, kStage1MinReps, 1, 1, 1, 8, 8, 8);
        mdOff = nextMd;
        vcmax(reduce, Ub(mdOff), reps, 1, 1, 8, Order_t::ONLY_INDEX);
        mmc = StoreAndFetchMax(out++, curIdx);
        const uint32_t lane = static_cast<uint32_t>(mmc >> 32U);
        query = x + lane;
        curIdx = indices[lane];
    } while (out != outEnd);
    return mmc;
}

__aicore__ inline bool TryLongMatrix(uint32_t kept, uint32_t mdOff, uint32_t stage1CutBits,
                                  uint32_t winVal, uint32_t end, uint32_t &step, uint32_t &curIdx) {
    float cut = __builtin_bit_cast(float, winVal) * kMatrixScale;
    uint32_t cutBits = __builtin_bit_cast(uint32_t, cut);
    if (cutBits < stage1CutBits) {
        cutBits = stage1CutBits;
        cut = __builtin_bit_cast(float, cutBits);
    }

    float zero = 0.0f;
    vector_dup(Ub(offStage2 + kTrimX), zero, 2, 1, 1, 8, 0);
    vector_dup(Ub(offStage2 + kTrimY), zero, 2, 1, 1, 8, 0);
    vector_dup(Ub(offStage2 + kTrimZ), zero, 2, 1, 1, 8, 0);
    vector_dup(Ub(offStage2 + kTrimMd), zero, 2, 1, 1, 8, 0);
    auto *mask = BuildTrimMask(mdOff, kept, cut, AscendC::CMPMODE::GE);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimX), Ub<uint32_t>(offStage1X), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimY), Ub<uint32_t>(offStage1Y), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimZ), Ub<uint32_t>(offStage1Z), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimIdx), Ub<uint32_t>(offStage1Idx), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimMd), Ub<uint32_t>(mdOff), mask, 1, 1, 0, 8, 0);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint32_t matrixCount = FetchKeptCount();
    if (matrixCount == 0U || matrixCount > kMatrixMax) return false;
    RunMatrix<false>(offStage2, matrixCount, cutBits, end, step, curIdx, 0.0f);
    return true;
}

__aicore__ inline uint32_t CompactStage15(uint32_t kept, uint32_t mdOff, float cut15) {
    auto *mask = BuildTrimMask(mdOff, kept, cut15, AscendC::CMPMODE::GE);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimMd), Ub<uint32_t>(mdOff), mask, 1, 1, 0, 8, 0);
    const uint32_t kept15 = FetchKeptCount();
    if (kept15 == 0U || kept15 > 320U || kept15 + 64U > kept) {
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        return 0U;
    }
    vreducev2(Ub<uint32_t>(offStage2),            Ub<uint32_t>(offTrimA),     mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimX),   Ub<uint32_t>(offStage1X),   mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimY),   Ub<uint32_t>(offStage1Y),   mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimZ),   Ub<uint32_t>(offStage1Z),   mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offStage2 + kTrimIdx), Ub<uint32_t>(offStage1Idx), mask, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const uint8_t cpReps = static_cast<uint8_t>((kept15 + kFp32Lanes - 1U) / kFp32Lanes);
    {
        float zero = 0.0f;
        const uint32_t tailStart = kept15 & ~(kFp32Lanes - 1U);
        const uint8_t tailReps = static_cast<uint8_t>(kStage1MinReps - 1U - tailStart / kFp32Lanes);
        auto *mdTail = Ub(offStage1Md) + tailStart;
        if (tailReps > 0U) vector_dup(mdTail + kFp32Lanes, zero, tailReps, 1, 1, 8, 0);
        vector_dup(Ub(offStage1MdB), zero, kStage1MinReps, 1, 1, 8, 0);
    }
    set_vector_mask(~0ULL, ~0ULL);
    vor(Ub<uint16_t>(offTrimA),     Ub<uint16_t>(offStage2),            Ub<uint16_t>(offStage2),            cpReps, 1, 1, 1, 8, 8, 8);
    vor(Ub<uint16_t>(offStage1X),   Ub<uint16_t>(offStage2 + kTrimX),   Ub<uint16_t>(offStage2 + kTrimX),   cpReps, 1, 1, 1, 8, 8, 8);
    vor(Ub<uint16_t>(offStage1Y),   Ub<uint16_t>(offStage2 + kTrimY),   Ub<uint16_t>(offStage2 + kTrimY),   cpReps, 1, 1, 1, 8, 8, 8);
    vor(Ub<uint16_t>(offStage1Z),   Ub<uint16_t>(offStage2 + kTrimZ),   Ub<uint16_t>(offStage2 + kTrimZ),   cpReps, 1, 1, 1, 8, 8, 8);
    vor(Ub<uint16_t>(offStage1Idx), Ub<uint16_t>(offStage2 + kTrimIdx), Ub<uint16_t>(offStage2 + kTrimIdx), cpReps, 1, 1, 1, 8, 8, 8);
    vor(Ub<uint16_t>(offStage1Md),  Ub<uint16_t>(offStage2 + kTrimMd),  Ub<uint16_t>(offStage2 + kTrimMd),  cpReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if ((kept15 & (kFp32Lanes - 1U)) != 0U) {
        set_vector_mask(0ULL, ~0ULL << (kept15 & (kFp32Lanes - 1U)));
        float zero = 0.0f;
        vector_dup(Ub(offStage1Md) + (kept15 & ~(kFp32Lanes - 1U)), zero, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, ~0ULL);
    return kept15;
}

__aicore__ inline void RunLongTail(uint32_t end, uint32_t &step, uint32_t &curIdx,
                                uint32_t &winVal, uint32_t &fullMdOff, float scale) {
    constexpr uint32_t kStage15Step = 77U;
    constexpr float kStage15Scale = 0.56f;
    const uint32_t stage1Step = step;
    const float cut = __builtin_bit_cast(float, winVal) * scale;
    uint32_t cutBits = __builtin_bit_cast(uint32_t, cut);
    if (cutBits < 0x00800000U || cutBits >= 0x7F800000U) return;
    uint32_t kept = CompactStage1(fullMdOff, cut);
    if (kept == 0U || kept > kStage1Max) return;

    uint32_t mdOff = offStage1Md;

    const uint64_t mmc15 = RunStage1(kept, curIdx, mdOff, stage1Step, kStage15Step);
    const uint32_t win15 = static_cast<uint32_t>(mmc15);
    const uint32_t lane15 = static_cast<uint32_t>(mmc15 >> 32U);
    if (win15 < cutBits + 4U || win15 >= 0x7F800000U || lane15 >= kept) return;
    uint32_t curIdx15 = Ub<uint32_t>(offStage1Idx)[lane15];

    bool did15 = false;
    uint32_t activeCutBits = cutBits;
    {
        float cut15 = __builtin_bit_cast(float, win15) * kStage15Scale;
        uint32_t cut15Bits = __builtin_bit_cast(uint32_t, cut15);
        if (cut15Bits < activeCutBits) {
            cut15Bits = activeCutBits;
            cut15 = __builtin_bit_cast(float, cut15Bits);
        }
        if (cut15Bits >= 0x00800000U && cut15Bits < 0x7F800000U) {
            const uint32_t kept15 = CompactStage15(kept, mdOff, cut15);
            if (kept15 > 0U) {
                kept = kept15;
                mdOff = offStage1Md;
                activeCutBits = cut15Bits;
                did15 = true;
            }
        }
    }

    const uint64_t mmc = RunStage1(kept, curIdx15, mdOff, kStage15Step, kMatrixStep);
    const uint32_t compactWin = static_cast<uint32_t>(mmc);
    const uint32_t lane = static_cast<uint32_t>(mmc >> 32U);
    if (compactWin < activeCutBits + 4U || compactWin >= 0x7F800000U || lane >= kept) {
        if (!did15) return;

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        const auto *out = Ub<int32_t>(offOutIdx);
        #pragma unroll 1
        for (uint32_t i = stage1Step; i < kStage15Step; ++i) {
            UpdateFullMinima(static_cast<uint32_t>(out[i]), fullMdOff);
        }
        winVal = win15;
        curIdx = curIdx15;
        step = kStage15Step;
        return;
    }
    winVal = compactWin;
    curIdx = Ub<uint32_t>(offStage1Idx)[lane];
    step = kMatrixStep;
    const bool matrixStarted = TryLongMatrix(kept, mdOff, activeCutBits, winVal, end, step, curIdx);
    if (step == end) return;

    if (!did15) {
        if (matrixStarted) {
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            CompactStage1<true>(fullMdOff, cut);
        }
        const uint64_t tail = RunStage1(kept, curIdx, mdOff, kMatrixStep, end);
        const uint32_t tailWin = static_cast<uint32_t>(tail);
        const uint32_t tailLane = static_cast<uint32_t>(tail >> 32U);
        if (tailWin >= activeCutBits + 4U && tailWin < 0x7F800000U && tailLane < kept) {
            step = end;
            curIdx = Ub<uint32_t>(offStage1Idx)[tailLane];
            return;
        }
    }

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    const auto *out = Ub<int32_t>(offOutIdx);
    #pragma unroll 1
    for (uint32_t i = stage1Step; i < kMatrixStep; ++i) {
        UpdateFullMinima(static_cast<uint32_t>(out[i]), fullMdOff);
    }
}

__aicore__ inline void RunTrim(uint32_t npoint, uint32_t &step, uint32_t &limit, uint32_t &curIdx,
                               uint32_t &winVal, uint32_t &fullMdOff) {
    const uint32_t end = npoint - 1U;
    const uint32_t secondCheckpoint = (18U * npoint) / 32U;
    const uint32_t thirdCheckpoint = (24U * npoint) / 32U;
    const uint32_t firstCompactStep = step;
    uint32_t activeBase = 0U;
    uint32_t activeMdOff = fullMdOff;
    uint32_t activeN = kCount;
    uint32_t activeCutBits = 0U;

    for (; step < end;) {
        float scale;
        if (step < secondCheckpoint) {
            scale = 0.345f;
            limit = secondCheckpoint;
        } else if (step < thirdCheckpoint) {
            scale = 0.525f;
            limit = thirdCheckpoint;
        } else {
            scale = 0.695f;
            limit = end;
        }

        float cut = *reinterpret_cast<const float *>(&winVal) * scale;
        uint32_t cutBits = *reinterpret_cast<const uint32_t *>(&cut);
        if (cutBits < activeCutBits) {
            cutBits = activeCutBits;
            cut = *reinterpret_cast<const float *>(&cutBits);
        }
        bool useMatrix = false;
        if (cutBits >= 0x00800000U && cutBits < 0x7F800000U) {
            const uint32_t dstBase = activeBase == offTrimBanks ? offTrimBanks + kTrimBankBytes : offTrimBanks;
            const bool canUseMatrix = end - step >= 24U;
            const uint32_t keptN = CompactTrimSet(activeBase, activeMdOff, dstBase, activeN, cut, canUseMatrix);
            useMatrix = canUseMatrix && keptN > 0U && keptN <= kMatrixMax;
            if (keptN > 0U && keptN <= kMaxKept && (keptN + 64U <= activeN || useMatrix)) {
                activeBase = dstBase;
                activeMdOff = dstBase + kTrimMd;
                activeN = keptN;
                activeCutBits = cutBits;
            }
        }
        if (activeBase == 0U) {
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            limit = end;
            return;
        }

        if (useMatrix) {
            limit = end;
            RunMatrix(activeBase, activeN, activeCutBits, end, step, curIdx);
        } else {
            set_vector_mask(0ULL, activeN);
            const bool needInitBar = activeN <= 448U;
            auto *tR2 = Ub(activeBase);
            auto *tX = Ub(activeBase + kTrimX);
            auto *tY = Ub(activeBase + kTrimY);
            auto *tZ = Ub(activeBase + kTrimZ);
            const uint32_t tMdXor = (activeBase + kTrimMd) ^ offTrimMdB;
            uint32_t curTrimMd = activeMdOff;
            const auto *tIdx = Ub<uint32_t>(activeBase + kTrimIdx);
            auto *outBase = Ub<volatile int32_t>(offOutIdx);
            auto *outPtr = outBase + step;
            const auto *outEnd = outBase + limit;

            {
                const auto *query = Ub(offX) + curIdx;
                float q2 = query[kQueryR2];
                float n2x = -query[0];
                vadds(Ub(offDistA), tR2, q2, 1, 1, 1, 8, 8);
                float n2y = -query[kQueryY];
                vmuls(Ub(offDistB), tX, n2x, 1, 1, 1, 8, 8);
                float n2z = -query[kQueryZ];
                if (needInitBar) pipe_barrier(PIPE_V);
                vaxpy(Ub(offDistA), tY, n2y, 1, 1, 1, 8, 8);
                vaxpy(Ub(offDistB), tZ, n2z, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(Ub(offTrimDist), Ub(offDistA), Ub(offDistB), 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                const uint32_t nextTrimMd = curTrimMd ^ tMdXor;
                vmin(Ub(nextTrimMd), Ub(curTrimMd), Ub(offTrimDist), 1, 1, 1, 1, 8, 8, 8);
                curTrimMd = nextTrimMd;
                pipe_barrier(PIPE_V);
                vcmax(Ub(offTrimReduce), Ub(curTrimMd), 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                *outPtr = static_cast<int32_t>(curIdx);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            }
            uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
            winVal = static_cast<uint32_t>(mmc);
            if (static_cast<int32_t>(winVal) < static_cast<int32_t>(activeCutBits) || winVal >= 0x7F800000U) {
                step = static_cast<uint32_t>(outPtr - outBase);
            } else {
                uint32_t lane = static_cast<uint32_t>(mmc >> 32U);
                if (++outPtr == outEnd) {
                    step = limit;
                    curIdx = tIdx[lane];
                } else {
                    #pragma unroll 1
                    for (;;) {
                        float q2 = tR2[lane];
                        float n2x = -tX[lane];
                        vadds(Ub(offDistA), tR2, q2, 1, 1, 1, 8, 8);
                        float n2y = -tY[lane];
                        vmuls(Ub(offDistB), tX, n2x, 1, 1, 1, 8, 8);
                        float n2z = -tZ[lane];
                        if (needInitBar) pipe_barrier(PIPE_V);
                        vaxpy(Ub(offDistA), tY, n2y, 1, 1, 1, 8, 8);
                        vaxpy(Ub(offDistB), tZ, n2z, 1, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vadd(Ub(offTrimDist), Ub(offDistA), Ub(offDistB), 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        const uint32_t nextTrimMd = curTrimMd ^ tMdXor;
                        vmin(Ub(nextTrimMd), Ub(curTrimMd), Ub(offTrimDist), 1, 1, 1, 1, 8, 8, 8);
                        curTrimMd = nextTrimMd;
                        pipe_barrier(PIPE_V);
                        vcmax(Ub(offTrimReduce), Ub(curTrimMd), 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        const uint32_t wIdx = tIdx[lane];
                        *outPtr = static_cast<int32_t>(wIdx);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        mmc = static_cast<uint64_t>(get_max_min_cnt());
                        winVal = static_cast<uint32_t>(mmc);
                        if (static_cast<int32_t>(winVal) < static_cast<int32_t>(activeCutBits) || winVal >= 0x7F800000U) {
                            step = static_cast<uint32_t>(outPtr - outBase);
                            curIdx = wIdx;
                            break;
                        }
                        lane = static_cast<uint32_t>(mmc >> 32U);
                        if (++outPtr == outEnd) {
                            step = limit;
                            curIdx = tIdx[lane];
                            break;
                        }
                    }
                }
            }
            activeMdOff = curTrimMd;
        }
        if (step < limit) {
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            for (uint32_t i = firstCompactStep; i <= step; ++i) {
                UpdateFullMinima(static_cast<uint32_t>(Ub<int32_t>(offOutIdx)[i]), fullMdOff);
            }
            ReduceFullMinima(fullMdOff);
            const uint64_t mmc = FetchMax();
            winVal = static_cast<uint32_t>(mmc);
            curIdx = IsNonPositiveMax(winVal) ? 0U : FullWinner(mmc, fullMdOff);
            ++step;
            limit = end;
            return;
        }
    }
    limit = end;
}

__aicore__ inline void RunSamples(uint32_t npoint) {
    const bool mayTrim = npoint >= 128U;
    GatherPointsAndNorms(mayTrim);
    SeedMinima();
    uint32_t fullMdOff = offMinDist;
    ReduceFullMinima(fullMdOff);
    const uint64_t seed = FetchMax();
    uint32_t winVal = static_cast<uint32_t>(seed);
    uint32_t curIdx = IsNonPositiveMax(winVal) ? 0U : FullWinner(seed, fullMdOff);
    uint32_t step = 1U;
    const uint32_t end = npoint - 1U;
    const bool useLongPath = npoint == kLongSamples;
    const uint32_t firstCheckpoint = useLongPath ? kStage1EarlyStep : (24U * npoint) / 32U;
    uint32_t limit = mayTrim ? firstCheckpoint : end;
    auto *out = Ub<volatile int32_t>(offOutIdx);
    for (; step < end && !IsNonPositiveMax(winVal);) {
        #pragma unroll 1
        for (; step < limit;) {
            UpdateFullMinima(curIdx, fullMdOff);
            ReduceFullMinima(fullMdOff);
            const uint64_t mmc = StoreAndFetchMax(out + step++, curIdx);
            winVal = static_cast<uint32_t>(mmc);
            if (IsNonPositiveMax(winVal)) {
                curIdx = 0U;
                break;
            }
            curIdx = FullWinner(mmc, fullMdOff);
        }
        if (step == end || IsNonPositiveMax(winVal)) {
            break;
        }
        if (winVal >= 0x7F800000U) {
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            limit = end;
        } else if (useLongPath) {
            const bool early = step == kStage1EarlyStep;
            RunLongTail(end, step, curIdx, winVal, fullMdOff, early ? kStage1EarlyScale : kStage1Scale);

            limit = step == kStage1EarlyStep ? kStage1Step : end;
        } else {
            RunTrim(npoint, step, limit, curIdx, winVal, fullMdOff);
        }
    }
    out[step++] = static_cast<int32_t>(curIdx);
    for (; step < npoint; ++step) {
        out[step] = 0;
    }
}
}

static __aicore__ inline void RunN1024K16(GM_ADDR points, GM_ADDR idx) {
    using namespace N1024Fp32;
    const uint32_t b = AscendC::GetBlockIdx();
    const auto batchPoints = points + static_cast<uint64_t>(b) * kRawBytes;
    const auto batchIdx = idx + static_cast<uint64_t>(b) * 16U * sizeof(int32_t);
    LoadBatchPoints(batchPoints);

    {
        auto *seed = Ub<uint64_t>(offReduceWork);
        #pragma unroll
        for (uint32_t w = 0U; w < 12U; w += 3U) {
            seed[w] = 0x9249249249249249ULL;
            seed[w + 1U] = 0x4924924924924924ULL;
            seed[w + 2U] = 0x2492492492492492ULL;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        set_mask_norm();
        set_vector_mask(0ULL, (1ULL << 48U) - 1ULL);
        auto *seedBits = Ub<uint16_t>(offReduceWork);
        vor(Ub<uint16_t>(offMask), seedBits, seedBits, 5, 1, 1, 1, 3, 0, 0);
        pipe_barrier(PIPE_V);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 3U * kCount);
    auto *raw32 = Ub<uint32_t>(offRaw);
    vreducev2(Ub<uint32_t>(offX), raw32, Ub<uint32_t>(offMask), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offDistA), raw32, Ub<uint32_t>(offMask + 64U), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offZ), raw32, Ub<uint32_t>(offMask + 32U), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    auto *r2 = Ub(offR2);
    vmul(r2, Ub(offX), Ub(offX), 16, 1, 1, 1, 8, 8, 8);
    vmla(r2, Ub(offDistA), Ub(offDistA), 16, 1, 1, 1, 8, 8, 8);
    auto *yBits = Ub<uint16_t>(offDistA);
    vor(Ub<uint16_t>(offY), yBits, yBits, 16, 1, 1, 1, 8, 8, 8);
    vmla(r2, Ub(offZ), Ub(offZ), 16, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
    float half = 0.5f;
    vmuls(r2, r2, half, 16, 1, 1, 8, 8);

    constexpr uint32_t offMdA = offMinDist;
    constexpr uint32_t offMdB = offTrimBanks + kTrimBankBytes + kTrimX;
    constexpr uint32_t offOut_1024k16 = offMask + 512U;

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *rawF = Ub(offRaw);
    const float x0 = rawF[0];
    const float y0 = rawF[1];
    const float z0 = rawF[2];
    float q2_0 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    float nx0 = -x0;
    float ny0 = -y0;
    float nz0 = -z0;
    vadds(Ub(offDistA), r2, q2_0, 16, 1, 1, 8, 8);
    vmuls(Ub(offDistB), Ub(offX), nx0, 16, 1, 1, 8, 8);
    vaxpy(Ub(offDistA), Ub(offY), ny0, 16, 1, 1, 8, 8);
    vaxpy(Ub(offDistB), Ub(offZ), nz0, 16, 1, 1, 8, 8);
    vadd(Ub(offMdA), Ub(offDistA), Ub(offDistB), 16, 1, 1, 1, 8, 8, 8);
    vcgmax(Ub(offDist), Ub(offMdA), 16, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcmax(Ub(offReduceWork), Ub(offDist), 2, 1, 1, 8, Order_t::ONLY_INDEX);

    auto *out = Ub<volatile int32_t>(offOut_1024k16);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    out[0] = 0;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
    uint32_t mdOffset = offMdA;
    uint32_t s = 1U;
    #pragma unroll 1
    for (; s < 15U && static_cast<int32_t>(mmc) > 0; ++s) {
        auto *md = Ub(mdOffset);
        const uint32_t curIdx = static_cast<uint32_t>(
            ScanWinningBlock(md, mmc >> 32U, static_cast<uint32_t>(mmc)));
        const auto *query = Ub<volatile float>(offX) + curIdx;
        float qq = query[kQueryR2];
        float nx = -query[0];
        vadds(Ub(offDistA), r2, qq, 16, 1, 1, 8, 8);
        float ny = -query[kQueryY];
        vmuls(Ub(offDistB), Ub(offX), nx, 16, 1, 1, 8, 8);
        float nz = -query[kQueryZ];
        vaxpy(Ub(offDistA), Ub(offY), ny, 16, 1, 1, 8, 8);
        vaxpy(Ub(offDistB), Ub(offZ), nz, 16, 1, 1, 8, 8);
        vadd(Ub(offDist), Ub(offDistA), Ub(offDistB), 16, 1, 1, 1, 8, 8, 8);

        mdOffset ^= offMdA ^ offMdB;
        auto *mdNext = Ub(mdOffset);
        vmin(mdNext, md, Ub(offDist), 16, 1, 1, 1, 8, 8, 8);
        vcgmax(Ub(offDist), mdNext, 16, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vcmax(Ub(offReduceWork), Ub(offDist), 2, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        out[s] = static_cast<int32_t>(curIdx);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
    }
    if (static_cast<int32_t>(mmc) > 0) {
        out[s++] = static_cast<int32_t>(
            ScanWinningBlock(Ub(mdOffset), mmc >> 32U, static_cast<uint32_t>(mmc)));
    }
    for (; s < 16U; ++s) {
        out[s] = 0;
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(batchIdx), Ub<void>(offOut_1024k16), 0, 1, 2, 0, 0);
}

template <uint32_t kFixedK = 0U>
static __aicore__ inline void RunN1024Fp32(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    using namespace N1024Fp32;
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const auto batchPoints = points + static_cast<uint64_t>(blockIdx) * kRawBytes;
    LoadBatchPoints(batchPoints);
    InitGatherMaskVec();
    if constexpr (kFixedK > 0U) {
        if constexpr (kFixedK >= 128U) {
            InitIndices();
        }
        Ub<int32_t>(offOutIdx)[0] = 0;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        RunSamples(kFixedK);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        constexpr uint32_t outB = kFixedK * sizeof(int32_t);
        auto *dst = reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(blockIdx) * outB);
        if constexpr ((outB & 31U) == 0U) {
            copy_ubuf_to_gm(dst, Ub<void>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(dst, Ub<void>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        return;
    }
    const auto *tilingPtr = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
    const uint32_t batchSize = tilingPtr->batch;
    const uint32_t npoint = tilingPtr->k;
    const uint32_t blockDim = AscendC::GetBlockNum();
    if (npoint >= 128U) {
        InitIndices();
    }
    if (__builtin_expect(batchSize <= blockDim, true)) {
        Ub<int32_t>(offOutIdx)[0] = 0;
        if (npoint > 1U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            RunSamples(npoint);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint32_t outB = npoint * sizeof(int32_t);
        auto *dst = reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(blockIdx) * outB);
        if ((outB & 31U) == 0U && ((static_cast<uint64_t>(blockIdx) * outB) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(dst, Ub<void>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(dst, Ub<void>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        return;
    }
    auto *state = Ub<volatile Fp32BatchState>(offBatchState);
    state->points = reinterpret_cast<uint64_t>(batchPoints);
    state->idx = reinterpret_cast<uint64_t>(idx) + static_cast<uint64_t>(blockIdx) * npoint * sizeof(int32_t);
    state->blockDim = blockDim;
    state->remaining = batchSize - blockIdx;
    state->npoint = npoint;

    for (;;) {
        Ub<int32_t>(offOutIdx)[0] = 0;
        if (const uint32_t npoint = state->npoint; npoint > 1U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            RunSamples(npoint);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint32_t npoint = state->npoint;
        const uint64_t batchIdx = state->idx;
        auto *dst = reinterpret_cast<__gm__ void *>(batchIdx);
        if ((npoint & 7U) == 0U) {
            copy_ubuf_to_gm(dst, Ub<void>(offOutIdx), 0, 1, npoint / 8U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(dst, Ub<void>(offOutIdx), 0, 1, npoint * sizeof(int32_t), 0, 0, 0, 0);
        }

        const uint32_t remaining = state->remaining;
        const uint32_t blockDim = state->blockDim;
        if (remaining <= blockDim) {
            break;
        }
        state->remaining = remaining - blockDim;
        state->idx = batchIdx + static_cast<uint64_t>(blockDim) * npoint * sizeof(int32_t);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        if (npoint > 1U) {
            const uint64_t nextPoints = state->points + static_cast<uint64_t>(blockDim) * kRawBytes;
            LoadBatchPoints(reinterpret_cast<GM_ADDR>(nextPoints));
            state->points = nextPoints;
        }
    }
}
namespace N2048Fp32 {
constexpr uint32_t kCount = 2048U;
constexpr uint32_t kVecBytes = kCount * sizeof(float);
constexpr uint32_t kRawBytes = 3U * kVecBytes;
constexpr uint32_t kMaskWords = 3U * kCount / 64U + 8U;
constexpr uint32_t kStride = kVecBytes + 512U;

constexpr uint32_t offR2  = 512U;
constexpr uint32_t offX   = offR2 + kStride;
constexpr uint32_t offY   = offX + kStride;
constexpr uint32_t offZ   = offY + kStride;
constexpr uint32_t offMdA = offZ + kStride;
constexpr uint32_t offT1  = offMdA + kStride;
constexpr uint32_t offT3  = offT1 + kStride;
constexpr uint32_t offS0  = 65536U;
constexpr uint32_t offT0  = offS0 + kStride + 256U;
constexpr uint32_t offT2  = offT0 + kStride;
constexpr uint32_t offS1  = offT2 + kStride;
constexpr uint32_t offDist = offS1 + kStride;
constexpr uint32_t offReduceWork = (offDist + kStride + 511U) & ~511U;

constexpr uint32_t offOutIdx = offReduceWork + 512U;
constexpr uint32_t offBatchState = offOutIdx + 2048U * sizeof(int32_t);
constexpr uint32_t offSelMask2048 = (offBatchState + 32U + 511U) & ~511U;
constexpr uint32_t offRaw = 131072U;
constexpr uint32_t offMask = offRaw + kRawBytes;

constexpr int32_t kQueryY = static_cast<int32_t>((offY - offX) / sizeof(float));
constexpr int32_t kQueryZ = static_cast<int32_t>((offZ - offX) / sizeof(float));
constexpr int32_t kQueryR2 = -static_cast<int32_t>((offX - offR2) / sizeof(float));

struct BatchState {
    uint64_t points;
    uint64_t idx;
    uint32_t blockDim;
};

static_assert(kStride >= kVecBytes && kStride % 512U == 0U);
static_assert(offX % 512U == 0U && offY % 512U == 0U && offR2 % 512U == 0U && offT0 % 512U == 256U && offDist % 512U == 256U && offReduceWork % 512U == 0U);
static_assert(sizeof(BatchState) <= 32U && offBatchState % alignof(BatchState) == 0U);
static_assert(offSelMask2048 + 512U <= offRaw && offMask + 1024U <= 196608U);

template <typename T = float>
__aicore__ inline __ubuf__ T *Ub(uint32_t offset) {
    return reinterpret_cast<__ubuf__ T *>(offset);
}

__aicore__ inline void CopyBatchPoints(GM_ADDR points) {
    constexpr uint32_t kC = kRawBytes / 4U;
    copy_gm_to_ubuf(Ub<void>(offRaw),            reinterpret_cast<__gm__ void *>(points),            0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<void>(offRaw + kC),       reinterpret_cast<__gm__ void *>(points + kC),       0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    copy_gm_to_ubuf(Ub<void>(offRaw + 2U * kC),  reinterpret_cast<__gm__ void *>(points + 2U * kC),  0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    copy_gm_to_ubuf(Ub<void>(offRaw + 3U * kC),  reinterpret_cast<__gm__ void *>(points + 3U * kC),  0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
}

__aicore__ inline void InitIndices2048At(uint32_t dstOff) {
    auto *seed = Ub<uint64_t>(dstOff);
    #pragma unroll 4
    for (uint32_t i = 0U; i < 32U; ++i) {
        seed[i] = (static_cast<uint64_t>(2U * i + 1U) << 32) | static_cast<uint64_t>(2U * i);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    auto *indices = Ub<int32_t>(dstOff);
    set_mask_count();
    for (uint32_t count = 64U; count < kCount; count *= 2U) {
        int32_t add = static_cast<int32_t>(count);
        set_vector_mask(0ULL, count);
        vadds(indices + count, indices, add, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void StartFirstBatch(GM_ADDR points) {
    CopyBatchPoints(points);
    auto *mask32 = Ub<uint32_t>(offMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(mask32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(mask32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(mask32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    InitIndices2048At(offS1);
}

__aicore__ inline void GatherPointsAndNorms() {
    constexpr uint32_t kCP = 512U;
    set_mask_count();
    set_vector_mask(0ULL, 3U * kCP);
    auto *raw = Ub<uint32_t>(offRaw);
    auto *mX = Ub<uint32_t>(offMask);
    auto *mY = Ub<uint32_t>(offMask + 64U);
    auto *mZ = Ub<uint32_t>(offMask + 32U);
    auto *uX = Ub<uint32_t>(offX);
    auto *uY = Ub<uint32_t>(offY);
    auto *uZ = Ub<uint32_t>(offZ);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vreducev2(uX,           raw,            mX, 1, 1, 0, 8, 0);
    vreducev2(uY,           raw,            mY, 1, 1, 0, 8, 0);
    vreducev2(uZ,           raw,            mZ, 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vreducev2(uX + kCP,     raw + 3U * kCP, mX, 1, 1, 0, 8, 0);
    vreducev2(uY + kCP,     raw + 3U * kCP, mY, 1, 1, 0, 8, 0);
    vreducev2(uZ + kCP,     raw + 3U * kCP, mZ, 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    vreducev2(uX + 2U * kCP,raw + 6U * kCP, mX, 1, 1, 0, 8, 0);
    vreducev2(uY + 2U * kCP,raw + 6U * kCP, mY, 1, 1, 0, 8, 0);
    vreducev2(uZ + 2U * kCP,raw + 6U * kCP, mZ, 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
    vreducev2(uX + 3U * kCP,raw + 9U * kCP, mX, 1, 1, 0, 8, 0);
    vreducev2(uY + 3U * kCP,raw + 9U * kCP, mY, 1, 1, 0, 8, 0);
    vreducev2(uZ + 3U * kCP,raw + 9U * kCP, mZ, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    auto *dist = Ub(offDist);
    vmul(dist, Ub(offX), Ub(offX), 32, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offY), Ub(offY), 32, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offZ), Ub(offZ), 32, 1, 1, 1, 8, 8, 8);
    float half = 0.5f;
    vmuls(Ub(offR2), dist, half, 32, 1, 1, 8, 8);
}

constexpr uint32_t offMdBS2 = 131072U;

__aicore__ inline void SeedMinima(uint32_t mdOff) {
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *raw = Ub(offRaw);
    float x0 = raw[0];
    float y0 = raw[1];
    float z0 = raw[2];
    float q2 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    float n2x = -x0, n2y = -y0, n2z = -z0;
    auto *dst = Ub(mdOff);
    vadds(dst, Ub(offR2), q2, 32, 1, 1, 8, 8);
    vaxpy(dst, Ub(offX), n2x, 32, 1, 1, 8, 8);
    vaxpy(dst, Ub(offY), n2y, 32, 1, 1, 8, 8);
    vaxpy(dst, Ub(offZ), n2z, 32, 1, 1, 8, 8);
}

__aicore__ inline void ComputeDistance(uint32_t curIdx) {
    const auto *query = Ub(offX) + curIdx;
    auto *dist = Ub(offDist);
    float q2 = query[kQueryR2];
    float n2x = -query[0];
    vadds(dist, Ub(offR2), q2, 32, 1, 1, 8, 8);
    float n2y = -query[kQueryY];
    vaxpy(dist, Ub(offX), n2x, 32, 1, 1, 8, 8);
    float n2z = -query[kQueryZ];
    vaxpy(dist, Ub(offY), n2y, 32, 1, 1, 8, 8);
    vaxpy(dist, Ub(offZ), n2z, 32, 1, 1, 8, 8);
}

__aicore__ inline void ReduceMinima(__ubuf__ float *md) {
    vcgmax(Ub(offDist), md, 32, 1, 1, 8);
    vcmax(Ub(offReduceWork), Ub(offDist), 4, 1, 1, 8, Order_t::ONLY_INDEX);
}

__aicore__ inline uint64_t FetchMax() {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}

__aicore__ inline void InitIndices2048() {
    auto *seed = Ub<uint64_t>(offRaw);
    #pragma unroll 4
    for (uint32_t i = 0U; i < 32U; ++i) {
        seed[i] = (static_cast<uint64_t>(2U * i + 1U) << 32) | static_cast<uint64_t>(2U * i);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    auto *indices = Ub<int32_t>(offRaw);
    set_mask_count();
    for (uint32_t count = 64U; count < kCount; count *= 2U) {
        int32_t add = static_cast<int32_t>(count);
        set_vector_mask(0ULL, count);
        vadds(indices + count, indices, add, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

constexpr uint32_t kMatMax2048 = 128U;
constexpr uint32_t kMatRowBytes = kMatMax2048 * sizeof(float);
constexpr uint32_t kMatRowBlocks = kMatRowBytes / 32U;
constexpr uint32_t kMatPassRows = 8U;
constexpr uint32_t kMatScratchBytes = kMatPassRows * kMatRowBytes;
constexpr uint32_t offMatD2048  = 128000U;

constexpr uint32_t offCX = offT2;
constexpr uint32_t offCY = offCX + kMatRowBytes;
constexpr uint32_t offCZ = offCY + kMatRowBytes;
constexpr uint32_t offCMd = offCZ + kMatRowBytes;
constexpr uint32_t offCIdx = offCMd + kMatRowBytes;

constexpr uint32_t offMatX  = (offDist + 511U) & ~511U;
constexpr uint32_t offMatX1 = offMatX + 32U;
constexpr uint32_t offMatY1 = offMatX1 + 2U * kMatRowBytes + 32U;
constexpr uint32_t offMatZ1 = offMatY1 + 2U * kMatRowBytes + 32U;
constexpr uint32_t offMatMd = offDist + 4096U;

constexpr uint32_t offMatXb = offT3;
constexpr uint32_t offMatYb = offMatXb + 32U;
constexpr uint32_t offMatZb = offS0;

constexpr uint32_t offMatDx = offT1;
constexpr uint32_t offMatDy = offT0;
constexpr uint32_t offMatDz = offT0 + kMatScratchBytes;

static_assert(offMatZ1 + 2U * kMatRowBytes <= offMatMd && offMatMd + kMatRowBytes <= offDist + kStride);
static_assert(offMatDz + kMatScratchBytes <= offT0 + kStride);
static_assert(offMatD2048 % 512U == 0U && offMatDx % 512U == 0U &&
              offMatDy % 512U == 256U && offMatDz % 512U == 256U &&
              offMatMd % 512U == 256U && offMatXb % 512U == 0U && offMatZb % 512U == 0U);

__aicore__ inline void StageMatAxis2048(uint32_t src, uint32_t coords, uint32_t broadcast, uint32_t repeats) {
    auto *bits = Ub<uint16_t>(src);
    vor(Ub<uint16_t>(coords), bits, bits, 2, 2, 1, 1, kMatRowBlocks, 8, 8);
    vbrcb(Ub<uint32_t>(broadcast), Ub<uint32_t>(src), 2, kMatRowBlocks, repeats);
}

template <bool kShort = false>
__aicore__ inline void BuildMatRows2048(uint32_t first, uint32_t rows) {
    constexpr uint32_t kHalf = kMatRowBlocks / 2U;
    const uint32_t start = first * 2U * 32U;
    vsub(Ub(offMatDx), Ub(offMatXb + start), Ub(offMatX1), rows, 1, 0, 2, kMatRowBlocks, 2, 0);
    vsub(Ub(offMatDx + kMatRowBytes / 2U), Ub(offMatXb + start), Ub(offMatX1 + kMatRowBytes), rows, 1, 0, 2, kMatRowBlocks, 2, 0);
    vsub(Ub(offMatDy), Ub(offMatYb + start), Ub(offMatY1), rows, 1, 0, 2, kMatRowBlocks, 2, 0);
    vsub(Ub(offMatDy + kMatRowBytes / 2U), Ub(offMatYb + start), Ub(offMatY1 + kMatRowBytes), rows, 1, 0, 2, kMatRowBlocks, 2, 0);
    vsub(Ub(offMatDz), Ub(offMatZb + start), Ub(offMatZ1), rows, 1, 0, 2, kMatRowBlocks, 2, 0);
    vsub(Ub(offMatDz + kMatRowBytes / 2U), Ub(offMatZb + start), Ub(offMatZ1 + kMatRowBytes), rows, 1, 0, 2, kMatRowBlocks, 2, 0);
    auto *d = Ub(offMatD2048 + first * kMatRowBytes);
    const uint32_t tiles = 2U * rows;
    if constexpr (kShort) pipe_barrier(PIPE_V);
    vmul(d, Ub(offMatDx), Ub(offMatDx), tiles, 1, 1, 1, kHalf, kHalf, kHalf);
    if constexpr (kShort) pipe_barrier(PIPE_V);
    vmla(d, Ub(offMatDy), Ub(offMatDy), tiles, 1, 1, 1, kHalf, kHalf, kHalf);
    if constexpr (kShort) pipe_barrier(PIPE_V);
    vmla(d, Ub(offMatDz), Ub(offMatDz), tiles, 1, 1, 1, kHalf, kHalf, kHalf);
}

__aicore__ inline bool RunMatrix2048(uint32_t count, uint32_t curIdx, uint32_t cutBits, uint32_t end,
                                     uint32_t &s, __ubuf__ volatile int32_t *out) {
    const auto *indices = Ub<uint32_t>(offCIdx);
    uint32_t row = 0U, hi = count;
    while (row < hi) {
        const uint32_t mid = (row + hi) >> 1U;
        if (indices[mid] < curIdx) row = mid + 1U;
        else hi = mid;
    }
    if (row >= count || indices[row] != curIdx) {
        return false;
    }

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vadd(Ub(offMatMd), Ub(offCMd), Ub(offCMd), 2, 1, 1, 1, 8, 8, 8);
    set_vector_mask(~0ULL, ~0ULL);
    const uint32_t repeats = (count + 7U) / 8U;
    StageMatAxis2048(offCX, offMatX1, offMatXb, repeats);
    StageMatAxis2048(offCY, offMatY1, offMatYb, repeats);
    StageMatAxis2048(offCZ, offMatZ1, offMatZb, repeats);
    pipe_barrier(PIPE_V);

    const uint8_t colReps = (count > 64U) ? 2U : 1U;
    if ((count & 63U) != 0U) {
        set_vector_mask(0ULL, ~0ULL << (count & 63U));
        float zf = 0.0f;
        vector_dup(Ub(offMatMd) + (count & ~63U), zf, 1, 1, 1, 8, 0);
        set_vector_mask(~0ULL, ~0ULL);
    }
    if (count < kMatPassRows) {
        BuildMatRows2048<true>(0U, count);
    } else {
        #pragma unroll 1
        for (uint32_t first = 0U; first < count;) {
            const uint32_t left = count - first;
            const uint32_t rows = left <= kMatPassRows ? left :
                (left < 2U * kMatPassRows ? left - kMatPassRows : kMatPassRows);
            if (rows < kMatPassRows) BuildMatRows2048<true>(first, rows);
            else BuildMatRows2048<false>(first, rows);
            first += rows;
        }
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, ~0ULL);
    constexpr uint32_t offMatMdA = offMatMd;
    constexpr uint32_t offMatMdB = offMatDy;
    uint32_t curMatMd = offMatMdA;
    auto *outPtr = out + s;
    const auto *outEnd = out + end;
    uint64_t mmc = 0ULL;
    #pragma unroll 1
    do {
        const uint32_t nextMatMd = curMatMd ^ offMatMdA ^ offMatMdB;
        vmin(Ub(nextMatMd), Ub(curMatMd), Ub(offMatD2048 + row * kMatRowBytes), 13, 1, 1, 1, 8, 8, 8);
        curMatMd = nextMatMd;
        vcmax(Ub(offReduceWork), Ub(curMatMd), colReps, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        *outPtr++ = static_cast<int32_t>(indices[row]);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        row = static_cast<uint32_t>(mmc >> 32U);
    } while (outPtr != outEnd);
    const uint32_t finalVal = static_cast<uint32_t>(mmc);
    if (finalVal < cutBits + 0x00800000U + 4U || finalVal >= 0x7F800000U) {
        return false;
    }
    *outPtr = static_cast<int32_t>(indices[row]);
    s = end + 1U;
    return true;
}

__aicore__ inline bool RunTrim2048(uint32_t npoint, uint32_t mdOffset, uint32_t &s, uint64_t &mmc,
                                   __ubuf__ volatile int32_t *out, float trim1Scale, bool &tooMany) {
    tooMany = false;

    constexpr uint32_t offInitIdx2048 = offS1;
    constexpr uint32_t kS1Stride = 5120U;
    constexpr uint32_t offS1R2   = 139264U;
    constexpr uint32_t offS1X    = offS1R2 + kS1Stride;
    constexpr uint32_t offS1Y    = offS1X + kS1Stride;
    constexpr uint32_t offS1Z    = offS1Y + kS1Stride;
    constexpr uint32_t kS1MdStride = 7168U;
    constexpr uint32_t offS1MdA  = offS1Z + kS1Stride;
    constexpr uint32_t offS1Idx  = offS1MdA + kS1MdStride;
    constexpr uint32_t offS1MdB  = offT1;

    constexpr uint32_t offTmpR2  = offT2;
    constexpr uint32_t offTmpX   = offT2 + 2048U;
    constexpr uint32_t offTmpY   = offT2 + 4096U;
    constexpr uint32_t offTmpZ   = offT2 + 6144U;
    constexpr uint32_t offTmpMd  = offT3;
    constexpr uint32_t offTmpIdx = offT3 + 2048U;
    static_assert(offS1Idx + 4096U <= 196608U && offS1MdB + kS1MdStride <= offT3);
    static_assert(offS1R2 % 512U == 0U && offS1MdA % 512U == 0U && offS1MdB % 512U == 0U);

    const uint32_t end = npoint - 1U;
    const uint32_t ck2 = (17U * npoint) / 32U;
    const uint32_t ck3 = (25U * npoint) / 32U;
    uint32_t winVal = static_cast<uint32_t>(mmc);
    if (winVal == 0U || winVal >= 0x7F800000U) {
        return false;
    }
    float cut1 = __builtin_bit_cast(float, winVal) * trim1Scale;
    uint32_t cutBits = __builtin_bit_cast(uint32_t, cut1);
    if (cutBits < 0x00800000U || cutBits >= 0x7F800000U) {
        return false;
    }

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::CompareScalarCompute(Ub<uint8_t>(offSelMask2048), Ub(mdOffset), cut1, AscendC::CMPMODE::GE, kCount);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, kCount);
    auto *cmask = Ub<uint32_t>(offSelMask2048);
    vreducev2(Ub<uint32_t>(offS1MdA), Ub<uint32_t>(mdOffset), cmask, 1, 1, 0, 8, 0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint32_t curIdx = static_cast<uint32_t>(
        ScanWinningBlock(Ub(mdOffset), mmc >> 32U, winVal));
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint32_t activeN = static_cast<uint32_t>(get_rsvd_cnt());
    if (activeN == 0U || activeN > 1024U) {
        tooMany = (activeN > 1024U);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        return false;
    }

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    {
        float zf = 0.0f;
        vector_dup(Ub(offS1R2), zf, 80, 1, 1, 8, 0);
        const uint32_t tailStart = activeN & ~63U;
        const uint8_t tailReps = static_cast<uint8_t>(28U - 1U - (tailStart >> 6U));
        auto *mdTail = Ub(offS1MdA) + tailStart;
        if (tailReps > 0U) {
            vector_dup(mdTail + 64U, zf, tailReps, 1, 1, 8, 0);
        }
        if ((activeN & 63U) != 0U) {
            set_vector_mask(0ULL, ~0ULL << (activeN & 63U));
            vector_dup(mdTail, zf, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, ~0ULL);
        }
        vector_dup(Ub(offS1MdB), zf, 28, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, kCount);
    vreducev2(Ub<uint32_t>(offS1R2),  Ub<uint32_t>(offR2),          cmask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offS1X),   Ub<uint32_t>(offX),           cmask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offS1Y),   Ub<uint32_t>(offY),           cmask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offS1Z),   Ub<uint32_t>(offZ),           cmask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offS1Idx), Ub<uint32_t>(offInitIdx2048), cmask, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    auto *tR2 = Ub(offS1R2);
    auto *tX  = Ub(offS1X);
    auto *tY  = Ub(offS1Y);
    auto *tZ  = Ub(offS1Z);
    auto *dist = Ub(offDist);
    const auto *tIdx = Ub<uint32_t>(offS1Idx);
    uint32_t curMdOff = offS1MdA;

    const uint32_t firstCompactStep = s;
    const auto *q0 = Ub(offX) + curIdx;
    float n2x = -q0[0];
    float n2y = -q0[kQueryY];
    float n2z = -q0[kQueryZ];
    float qq  = q0[kQueryR2];

    for (uint32_t stage = 0U; stage < 3U; ++stage) {
        const uint32_t limit = (stage == 0U && ck2 > s && ck2 < end) ? ck2
                             : (stage == 1U && ck3 > s && ck3 < end) ? ck3
                             : end;
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        auto *outPtr = out + s;
        const auto *outEnd = out + limit;
        bool ok = true;
        if (activeN <= 512U) {

            const uint8_t reps = static_cast<uint8_t>((activeN + 63U) >> 6U);
            #pragma unroll 1
            for (;;) {
                vadds(dist, tR2, qq, 15, 1, 1, 8, 8);
                vaxpy(dist, tX, n2x, 19, 1, 1, 8, 8);
                vaxpy(dist, tY, n2y, 19, 1, 1, 8, 8);
                vaxpy(dist, tZ, n2z, 19, 1, 1, 8, 8);
                const uint32_t nextMd = curMdOff ^ offS1MdA ^ offS1MdB;
                vmin(Ub(nextMd), Ub(curMdOff), dist, 13, 1, 1, 1, 8, 8, 8);
                curMdOff = nextMd;
                vcmax(Ub(offReduceWork), Ub(curMdOff), reps, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                *outPtr = static_cast<int32_t>(curIdx);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                const uint64_t nextMmc = static_cast<uint64_t>(get_max_min_cnt());
                winVal = static_cast<uint32_t>(nextMmc);
                if (static_cast<int32_t>(winVal) < static_cast<int32_t>(cutBits) || winVal >= 0x7F800000U) {
                    s = static_cast<uint32_t>(outPtr - out);
                    ok = false;
                    break;
                }
                const uint32_t lane = static_cast<uint32_t>(nextMmc >> 32U);
                curIdx = tIdx[lane];
                if (++outPtr == outEnd) {
                    s = limit;
                    if (limit == end) {
                        out[end] = static_cast<int32_t>(curIdx);
                        s = npoint;
                        return true;
                    }
                    n2x = -tX[lane];
                    n2y = -tY[lane];
                    n2z = -tZ[lane];
                    qq  = tR2[lane];
                    break;
                }
                n2x = -tX[lane];
                n2y = -tY[lane];
                n2z = -tZ[lane];
                qq  = tR2[lane];
            }
        } else {

            #pragma unroll 1
            for (;;) {
                vadds(dist, tR2, qq, 16, 1, 1, 8, 8);
                vaxpy(dist, tX, n2x, 19, 1, 1, 8, 8);
                vaxpy(dist, tY, n2y, 19, 1, 1, 8, 8);
                vaxpy(dist, tZ, n2z, 19, 1, 1, 8, 8);
                const uint32_t nextMd = curMdOff ^ offS1MdA ^ offS1MdB;
                vmin(Ub(nextMd), Ub(curMdOff), dist, 16, 1, 1, 1, 8, 8, 8);
                curMdOff = nextMd;
                vcgmax(dist, Ub(curMdOff), 28, 1, 1, 8);
                vcmax(Ub(offReduceWork), dist, 2, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                *outPtr = static_cast<int32_t>(curIdx);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                const uint64_t nextMmc = static_cast<uint64_t>(get_max_min_cnt());
                winVal = static_cast<uint32_t>(nextMmc);
                if (static_cast<int32_t>(winVal) < static_cast<int32_t>(cutBits) || winVal >= 0x7F800000U) {
                    s = static_cast<uint32_t>(outPtr - out);
                    ok = false;
                    break;
                }
                const uint32_t lane = static_cast<uint32_t>(
                    ScanWinningBlock(Ub(curMdOff), nextMmc >> 32U, winVal));
                curIdx = tIdx[lane];
                if (++outPtr == outEnd) {
                    s = limit;
                    if (limit == end) {
                        out[end] = static_cast<int32_t>(curIdx);
                        s = npoint;
                        return true;
                    }
                    n2x = -tX[lane];
                    n2y = -tY[lane];
                    n2z = -tZ[lane];
                    qq  = tR2[lane];
                    break;
                }
                n2x = -tX[lane];
                n2y = -tY[lane];
                n2z = -tZ[lane];
                qq  = tR2[lane];
            }
        }
        if (!ok) {
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            auto *md = Ub(mdOffset);
            for (uint32_t i = firstCompactStep; i <= s; ++i) {
                ComputeDistance(static_cast<uint32_t>(out[i]));
                vmin(md, md, Ub(offDist), 32, 1, 1, 1, 8, 8, 8);
            }
            ReduceMinima(md);
            mmc = FetchMax();
            ++s;
            return false;
        }
        if (stage == 0U) {

            float cut2 = __builtin_bit_cast(float, winVal) * 0.54f;
            uint32_t cut2Bits = __builtin_bit_cast(uint32_t, cut2);
            if (cut2Bits < cutBits) { cut2Bits = cutBits; cut2 = __builtin_bit_cast(float, cutBits); }
            if (cut2Bits >= 0x00800000U && cut2Bits < 0x7F800000U) {
                const uint32_t cmpCount = (activeN + 63U) & ~63U;
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                AscendC::CompareScalarCompute(Ub<uint8_t>(offSelMask2048), Ub(curMdOff), cut2, AscendC::CMPMODE::GE, cmpCount);
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0ULL, activeN);
                vreducev2(Ub<uint32_t>(offTmpMd), Ub<uint32_t>(curMdOff), cmask, 1, 1, 0, 8, 0);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                const uint32_t kept2 = static_cast<uint32_t>(get_rsvd_cnt());
                if (kept2 > 0U && kept2 <= 512U && kept2 + 64U <= activeN) {
                    vreducev2(Ub<uint32_t>(offTmpR2),  Ub<uint32_t>(offS1R2),  cmask, 1, 1, 0, 8, 0);
                    vreducev2(Ub<uint32_t>(offTmpX),   Ub<uint32_t>(offS1X),   cmask, 1, 1, 0, 8, 0);
                    vreducev2(Ub<uint32_t>(offTmpY),   Ub<uint32_t>(offS1Y),   cmask, 1, 1, 0, 8, 0);
                    vreducev2(Ub<uint32_t>(offTmpZ),   Ub<uint32_t>(offS1Z),   cmask, 1, 1, 0, 8, 0);
                    vreducev2(Ub<uint32_t>(offTmpIdx), Ub<uint32_t>(offS1Idx), cmask, 1, 1, 0, 8, 0);
                    pipe_barrier(PIPE_V);
                    set_mask_norm();
                    set_vector_mask(0ULL, ~0ULL);
                    {
                        float zf = 0.0f;
                        const uint32_t tailStart = kept2 & ~63U;
                        const uint8_t tailReps = static_cast<uint8_t>(13U - 1U - (tailStart >> 6U));
                        auto *mdTail = Ub(offS1MdA) + tailStart;
                        if (tailReps > 0U) vector_dup(mdTail + 64U, zf, tailReps, 1, 1, 8, 0);
                        vector_dup(Ub(offS1MdB), zf, 13, 1, 1, 8, 0);
                    }
                    const uint8_t cpReps = static_cast<uint8_t>((kept2 + 63U) >> 6U);
                    set_vector_mask(~0ULL, ~0ULL);
                    vor(Ub<uint16_t>(offS1R2),  Ub<uint16_t>(offTmpR2),  Ub<uint16_t>(offTmpR2),  cpReps, 1, 1, 1, 8, 8, 8);
                    vor(Ub<uint16_t>(offS1X),   Ub<uint16_t>(offTmpX),   Ub<uint16_t>(offTmpX),   cpReps, 1, 1, 1, 8, 8, 8);
                    vor(Ub<uint16_t>(offS1Y),   Ub<uint16_t>(offTmpY),   Ub<uint16_t>(offTmpY),   cpReps, 1, 1, 1, 8, 8, 8);
                    vor(Ub<uint16_t>(offS1Z),   Ub<uint16_t>(offTmpZ),   Ub<uint16_t>(offTmpZ),   cpReps, 1, 1, 1, 8, 8, 8);
                    vor(Ub<uint16_t>(offS1MdA), Ub<uint16_t>(offTmpMd),  Ub<uint16_t>(offTmpMd),  cpReps, 1, 1, 1, 8, 8, 8);
                    vor(Ub<uint16_t>(offS1Idx), Ub<uint16_t>(offTmpIdx), Ub<uint16_t>(offTmpIdx), cpReps, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    if ((kept2 & 63U) != 0U) {
                        set_vector_mask(0ULL, ~0ULL << (kept2 & 63U));
                        float zf = 0.0f;
                        vector_dup(Ub(offS1MdA) + (kept2 & ~63U), zf, 1, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                    }
                    curMdOff = offS1MdA;
                    activeN = kept2;
                    cutBits = cut2Bits;
                }
            }
        } else if (stage == 1U && end - s >= 20U) {

            float cut3 = __builtin_bit_cast(float, winVal) * 0.76f;
            uint32_t cut3Bits = __builtin_bit_cast(uint32_t, cut3);
            if (cut3Bits < cutBits) { cut3Bits = cutBits; cut3 = __builtin_bit_cast(float, cutBits); }
            if (cut3Bits >= 0x00800000U && cut3Bits < 0x7F000000U) {
                const uint32_t cmpCount = (activeN + 63U) & ~63U;
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                AscendC::CompareScalarCompute(Ub<uint8_t>(offSelMask2048), Ub(curMdOff), cut3, AscendC::CMPMODE::GE, cmpCount);
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0ULL, activeN);
                vreducev2(Ub<uint32_t>(offCIdx), Ub<uint32_t>(offS1Idx), cmask, 1, 1, 0, 8, 0);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                const uint32_t kept3 = static_cast<uint32_t>(get_rsvd_cnt());
                if (kept3 > 0U && kept3 <= kMatMax2048) {
                    vreducev2(Ub<uint32_t>(offCX),   Ub<uint32_t>(offS1X),   cmask, 1, 1, 0, 8, 0);
                    vreducev2(Ub<uint32_t>(offCY),   Ub<uint32_t>(offS1Y),   cmask, 1, 1, 0, 8, 0);
                    vreducev2(Ub<uint32_t>(offCZ),   Ub<uint32_t>(offS1Z),   cmask, 1, 1, 0, 8, 0);
                    vreducev2(Ub<uint32_t>(offCMd),  Ub<uint32_t>(curMdOff), cmask, 1, 1, 0, 8, 0);
                    pipe_barrier(PIPE_V);
                    if (RunMatrix2048(kept3, curIdx, cut3Bits, end, s, out)) {
                        return true;
                    }

                    set_mask_norm();
                    set_vector_mask(0ULL, ~0ULL);
                    auto *md = Ub(mdOffset);
                    for (uint32_t i = firstCompactStep; i < s; ++i) {
                        ComputeDistance(static_cast<uint32_t>(out[i]));
                        vmin(md, md, Ub(offDist), 32, 1, 1, 1, 8, 8, 8);
                    }
                    ReduceMinima(md);
                    mmc = FetchMax();
                    return false;
                }
            }
        }
    }
    return false;
}

__aicore__ inline void RunSamples(uint32_t npoint) {
    Ub<int32_t>(offOutIdx)[0] = 0;
    GatherPointsAndNorms();
    const uint32_t ck1Early = (npoint >= 64U) ? ((11U * npoint) / 32U) : (npoint - 1U);
    const uint32_t ck1Fb = (npoint >= 64U) ? ((27U * npoint) / 64U) : (npoint - 1U);
    uint32_t mdOffset = ((ck1Early & 1U) == 0U) ? offMdBS2 : offMdA;
    SeedMinima(mdOffset);
    ReduceMinima(Ub(mdOffset));

    auto *out = Ub<volatile int32_t>(offOutIdx);
    uint32_t s = 1U;
    uint64_t mmc = FetchMax();
    uint32_t limit = ck1Early;
    for (;;) {
        #pragma unroll 1
        while (s < limit && static_cast<int32_t>(mmc) > 0) {
            auto *md = Ub(mdOffset);
            const uint32_t curIdx = static_cast<uint32_t>(
                ScanWinningBlock(md, mmc >> 32U, static_cast<uint32_t>(mmc)));
            const auto *query = Ub(offX) + curIdx;
            auto *dist = Ub(offDist);
            float qq = query[kQueryR2];
            float n2x = -query[0];
            vadds(dist, Ub(offR2), qq, 32, 1, 1, 8, 8);
            float n2y = -query[kQueryY];
            vaxpy(dist, Ub(offX), n2x, 32, 1, 1, 8, 8);
            float n2z = -query[kQueryZ];
            vaxpy(dist, Ub(offY), n2y, 32, 1, 1, 8, 8);
            vaxpy(dist, Ub(offZ), n2z, 32, 1, 1, 8, 8);
            mdOffset ^= offMdA ^ offMdBS2;
            auto *mdNext = Ub(mdOffset);
            vmin(mdNext, md, Ub(offDist), 32, 1, 1, 1, 8, 8, 8);
            ReduceMinima(mdNext);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[s++] = static_cast<int32_t>(curIdx);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
        }
        if (limit < npoint - 1U && static_cast<int32_t>(mmc) > 0) {
            if (mdOffset == offMdBS2) {
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                vor(Ub<uint16_t>(offMdA), Ub<uint16_t>(offMdBS2), Ub<uint16_t>(offMdBS2), 32, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                set_mask_count();
                set_vector_mask(0ULL, kCount);
                mdOffset = offMdA;
            }
            bool tooMany = false;
            const float sc1 = (limit == ck1Early) ? 0.365f : 0.405f;
            if (RunTrim2048(npoint, mdOffset, s, mmc, out, sc1, tooMany)) {
                return;
            }
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            limit = (limit == ck1Early && tooMany && ck1Fb > ck1Early) ? ck1Fb : (npoint - 1U);
            continue;
        }
        break;
    }
    if (static_cast<int32_t>(mmc) > 0) {
        out[s++] = static_cast<int32_t>(
            ScanWinningBlock(Ub(mdOffset), mmc >> 32U, static_cast<uint32_t>(mmc)));
        if (s == npoint) {
            return;
        }
    }
    for (; s < npoint; ++s) {
        Ub<int32_t>(offOutIdx)[s] = 0;
    }
}

__aicore__ inline void CopyBatchIndices(GM_ADDR idx, uint32_t npoint) {
    auto *dst = reinterpret_cast<__gm__ void *>(idx);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    if ((npoint & 7U) == 0U) {
        copy_ubuf_to_gm(dst, Ub<void>(offOutIdx), 0, 1, npoint / 8U, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, Ub<void>(offOutIdx), 0, 1, npoint * sizeof(int32_t), 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((noinline)) void RunMultipleBatches(
    GM_ADDR points, GM_ADDR idx, uint32_t npoint, uint32_t batchesLeft, uint32_t blockDim) {
    auto *state = Ub<volatile BatchState>(offBatchState);
    state->idx = reinterpret_cast<uint64_t>(idx);
    state->blockDim = blockDim;
    if (npoint > 1U) {
        StartFirstBatch(points);
        state->points = reinterpret_cast<uint64_t>(points);
    }

    for (;;) {
        if (npoint > 1U) {
            RunSamples(npoint);
        } else {
            Ub<int32_t>(offOutIdx)[0] = 0;
        }
        const uint64_t batchIdx = state->idx;
        CopyBatchIndices(reinterpret_cast<GM_ADDR>(batchIdx), npoint);
        const uint32_t step = state->blockDim;
        if (batchesLeft <= step) {
            return;
        }

        batchesLeft -= step;
        if (npoint > 1U) {
            const uint64_t nextPoints = state->points + static_cast<uint64_t>(step) * kRawBytes;
            CopyBatchPoints(reinterpret_cast<GM_ADDR>(nextPoints));
            InitIndices2048At(offS1);
            state->points = nextPoints;
        }
        state->idx = batchIdx + static_cast<uint64_t>(step) * npoint * sizeof(int32_t);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}
}

template <uint32_t kFixedK = 0U>
static __aicore__ inline void RunN2048Short(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    using namespace N2048Fp32;
    const uint32_t blockIdx = AscendC::GetBlockIdx();

    constexpr uint32_t kS = 8704U;
    constexpr uint32_t offK16R2   = 512U;
    constexpr uint32_t offK16X    = offK16R2 + kS;
    constexpr uint32_t offK16Y    = offK16X + kS;
    constexpr uint32_t offK16Z    = offK16Y + kS;
    constexpr uint32_t offK16MdA  = offK16Z + kS;
    constexpr uint32_t offK16Red  = 44032U;
    constexpr uint32_t offK16Out  = 44544U;
    constexpr uint32_t offK16Dist = 65536U + 256U;
    constexpr uint32_t offK16Md0  = offK16Dist + kS;
    constexpr uint32_t offK16Mask = (offK16Md0 + kS + 511U) & ~511U;
    constexpr uint32_t offK16Raw  = 131072U;
    constexpr uint32_t offK16MdB  = 131072U;
    constexpr int32_t kQY  = static_cast<int32_t>((offK16Y  - offK16X) / sizeof(float));
    constexpr int32_t kQZ  = static_cast<int32_t>((offK16Z  - offK16X) / sizeof(float));
    constexpr int32_t kQR2 = -static_cast<int32_t>((offK16X - offK16R2) / sizeof(float));
    static_assert(offK16MdA + 8192U <= offK16Red && offK16Out + 64U <= 65536U);
    static_assert(offK16Dist % 512U == 256U && offK16Md0 % 512U == 256U && offK16Mask % 512U == 0U && offK16Mask + 1024U <= 131072U);

    constexpr uint32_t kChunkPts   = 1024U;
    constexpr uint32_t kChunkBytes = kChunkPts * 3U * sizeof(float);

    const auto bp0 = points + static_cast<uint64_t>(blockIdx) * kRawBytes;
    copy_gm_to_ubuf(Ub<void>(offK16Raw),               reinterpret_cast<__gm__ void *>(bp0),               0, 1, kChunkBytes / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<void>(offK16Raw + kChunkBytes), reinterpret_cast<__gm__ void *>(bp0 + kChunkBytes), 0, 1, kChunkBytes / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    {
        auto *mask32 = Ub<uint32_t>(offK16Mask);
        set_mask_norm();
        set_vector_mask(0ULL, 0x9249249249249249ULL);
        vector_dup(mask32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x2492492492492492ULL);
        vector_dup(mask32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x4924924924924924ULL);
        vector_dup(mask32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0x00000000FFFFFFFFULL, ~0ULL);
        auto *m16 = Ub<uint16_t>(offK16Mask);
        vor(m16 + 96U, m16, m16, 2, 1, 1, 1, 6, 0, 0);
        pipe_barrier(PIPE_V);
    }
    uint32_t batchSize, npoint, blockDim;
    if constexpr (kFixedK > 0U) {
        batchSize = blockIdx + 1U;
        npoint = kFixedK;
        blockDim = 1U;
    } else {
        const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
        batchSize = tp->batch;
        npoint = tp->k;
        blockDim = AscendC::GetBlockNum();
    }

    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
    const auto batchPoints = points + static_cast<uint64_t>(b) * kRawBytes;
    const auto batchIdx = idx + static_cast<uint64_t>(b) * static_cast<uint64_t>(npoint) * sizeof(int32_t);
    if constexpr (kFixedK == 0U) {
        if (b != blockIdx) {
            copy_gm_to_ubuf(Ub<void>(offK16Raw),               reinterpret_cast<__gm__ void *>(batchPoints),               0, 1, kChunkBytes / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(Ub<void>(offK16Raw + kChunkBytes), reinterpret_cast<__gm__ void *>(batchPoints + kChunkBytes), 0, 1, kChunkBytes / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (__builtin_expect(npoint == 1U, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            Ub<volatile int32_t>(offK16Out)[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(batchIdx), Ub<void>(offK16Out), 0, 1, 4U, 0, 0, 0, 0);
            if (b + blockDim < batchSize) { AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
            continue;
        }
    }

    set_mask_count();
    set_vector_mask(0ULL, 3U * kChunkPts);
    auto *raw = Ub<uint32_t>(offK16Raw);
    auto *mX = Ub<uint32_t>(offK16Mask);
    auto *mY = Ub<uint32_t>(offK16Mask + 64U);
    auto *mZ = Ub<uint32_t>(offK16Mask + 32U);
    auto *uX = Ub<uint32_t>(offK16X);
    auto *uY = Ub<uint32_t>(offK16Y);
    auto *uZ = Ub<uint32_t>(offK16Z);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vreducev2(uX,             raw,                  mX, 1, 1, 0, 8, 0);
    vreducev2(uY,             raw,                  mY, 1, 1, 0, 8, 0);
    vreducev2(uZ,             raw,                  mZ, 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *rawF = Ub(offK16Raw);
    const float x0 = rawF[0];
    const float y0 = rawF[1];
    const float z0 = rawF[2];

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vreducev2(uX + kChunkPts, raw + 3U * kChunkPts, mX, 1, 1, 0, 8, 0);
    vreducev2(uY + kChunkPts, raw + 3U * kChunkPts, mY, 1, 1, 0, 8, 0);
    vreducev2(uZ + kChunkPts, raw + 3U * kChunkPts, mZ, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    auto *r2   = Ub(offK16R2);
    auto *x    = Ub(offK16X);
    auto *y    = Ub(offK16Y);
    auto *z    = Ub(offK16Z);
    auto *dist = Ub(offK16Dist);

    vmul(dist, x, x, 32, 1, 1, 1, 8, 8, 8);
    vmla(dist, y, y, 32, 1, 1, 1, 8, 8, 8);
    vmla(dist, z, z, 32, 1, 1, 1, 8, 8, 8);
    float half = 0.5f;
    vmuls(r2, dist, half, 32, 1, 1, 8, 8);

    float q2_0 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    float nx0 = -x0, ny0 = -y0, nz0 = -z0;
    auto *md0 = Ub(offK16Md0);
    vadds(md0, r2, q2_0, 32, 1, 1, 8, 8);
    vaxpy(md0, x, nx0, 32, 1, 1, 8, 8);
    vaxpy(md0, y, ny0, 32, 1, 1, 8, 8);
    vaxpy(md0, z, nz0, 32, 1, 1, 8, 8);
    vcgmax(Ub(offK16MdA), md0, 32, 1, 1, 8);
    vcmax(dist, Ub(offK16MdA), 4, 1, 1, 8, Order_t::ONLY_INDEX);

    auto *out = Ub<volatile int32_t>(offK16Out);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    out[0] = 0;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
    uint32_t mdOffset = offK16Md0;
    uint32_t s = 1U;
    #pragma unroll 1
    for (; s < npoint - 1U && static_cast<int32_t>(mmc) > 0; ++s) {
        auto *md = Ub(mdOffset);
        const uint32_t curIdx = static_cast<uint32_t>(
            ScanWinningBlock(md, mmc >> 32U, static_cast<uint32_t>(mmc)));
        const auto *query = x + curIdx;
        float qq = query[kQR2];
        float nx = -query[0];
        vadds(dist, r2, qq, 32, 1, 1, 8, 8);
        float ny = -query[kQY];
        vaxpy(dist, x, nx, 32, 1, 1, 8, 8);
        float nz = -query[kQZ];
        vaxpy(dist, y, ny, 32, 1, 1, 8, 8);
        vaxpy(dist, z, nz, 32, 1, 1, 8, 8);

        mdOffset = (s & 1U) ? offK16MdA : offK16MdB;
        auto *mdNext = Ub(mdOffset);
        vmin(mdNext, md, dist, 32, 1, 1, 1, 8, 8, 8);
        vcgmax(dist, mdNext, 32, 1, 1, 8);
        vcmax(Ub(offK16Red), dist, 4, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        out[s] = static_cast<int32_t>(curIdx);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
    }
    if (static_cast<int32_t>(mmc) > 0) {
        out[s++] = static_cast<int32_t>(
            ScanWinningBlock(Ub(mdOffset), mmc >> 32U, static_cast<uint32_t>(mmc)));
    }
    for (; s < npoint; ++s) {
        out[s] = 0;
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    if constexpr (kFixedK > 0U && ((kFixedK * sizeof(int32_t)) & 31U) == 0U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(batchIdx), Ub<void>(offK16Out), 0, 1, (kFixedK * sizeof(int32_t)) >> 5U, 0, 0);
        break;
    } else {
        const uint32_t outB = npoint * sizeof(int32_t);
        if ((outB & 31U) == 0U && ((static_cast<uint64_t>(b) * outB) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(batchIdx), Ub<void>(offK16Out), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(batchIdx), Ub<void>(offK16Out), 0, 1, outB, 0, 0, 0, 0);
        }
        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
    }
}

template <uint32_t kFixedK = 0U>
static __aicore__ inline void RunN2048Fp32(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    using namespace N2048Fp32;
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const auto batchPoints = points + static_cast<uint64_t>(blockIdx) * kRawBytes;
    StartFirstBatch(batchPoints);
    if constexpr (kFixedK > 0U) {
        const auto batchIdx = idx + static_cast<uint64_t>(blockIdx) * kFixedK * sizeof(int32_t);
        RunSamples(kFixedK);
        CopyBatchIndices(batchIdx, kFixedK);
        return;
    }
    const auto *tilingPtr = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
    const uint32_t batchSize = tilingPtr->batch;
    const uint32_t npoint = tilingPtr->k;
    const uint32_t blockDim = AscendC::GetBlockNum();
    const uint32_t batchesLeft = batchSize - blockIdx;
    const auto batchIdx = idx + static_cast<uint64_t>(blockIdx) * npoint * sizeof(int32_t);
    if (__builtin_expect(batchesLeft > blockDim, false)) {
        RunSamples(npoint);
        CopyBatchIndices(batchIdx, npoint);
        const uint64_t ptsStride = static_cast<uint64_t>(blockDim) * kRawBytes;
        const uint64_t idxStride = static_cast<uint64_t>(blockDim) * npoint * sizeof(int32_t);
        RunMultipleBatches(batchPoints + ptsStride, batchIdx + idxStride, npoint, batchesLeft - blockDim, blockDim);
        return;
    }
    if (npoint > 1U) {
        RunSamples(npoint);
    } else {
        Ub<int32_t>(offOutIdx)[0] = 0;
    }
    CopyBatchIndices(batchIdx, npoint);
}

}

namespace Fp32VecFast {
__aicore__ inline uint64_t StoreAndFetchMax(__ubuf__ volatile int32_t *out, uint32_t curIdx) {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    *out = static_cast<int32_t>(curIdx);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}

template <uint32_t kWords, bool kSync = true>
__aicore__ inline void InitFp32GatherMask(__ubuf__ uint64_t *mask) {
    constexpr uint64_t m0 = 0x9249249249249249ULL;
    constexpr uint64_t m1 = 0x4924924924924924ULL;
    constexpr uint64_t m2 = 0x2492492492492492ULL;
    static_assert(kWords % 3U != 1U);
    for (uint32_t w = 0U; w < kWords - kWords % 3U; w += 3U) {
        mask[w] = m0;
        mask[w + 1U] = m1;
        mask[w + 2U] = m2;
    }
    if constexpr (kWords % 3U == 2U) {
        mask[kWords - 2U] = m0;
        mask[kWords - 1U] = m1;
    }
    if constexpr (kSync) {
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }
}

constexpr uint32_t kFp32GatherMaskTileBytes = 3U * 32U;

template <uint32_t kWords>
constexpr uint32_t kFp32GatherMaskRepeats =
    (kWords * sizeof(uint64_t) + kFp32GatherMaskTileBytes - 1U) / kFp32GatherMaskTileBytes;

template <uint32_t kWords>
__aicore__ inline void BroadcastFp32GatherMask(__ubuf__ uint16_t *mask, __ubuf__ uint64_t *seed) {

#pragma unroll
    for (uint32_t w = 0U; w < kFp32GatherMaskTileBytes / sizeof(uint64_t); w += 3U) {
        seed[w] = 0x9249249249249249ULL;
        seed[w + 1U] = 0x4924924924924924ULL;
        seed[w + 2U] = 0x2492492492492492ULL;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, (1ULL << (kFp32GatherMaskTileBytes / sizeof(uint16_t))) - 1ULL);
    auto *seedBits = reinterpret_cast<__ubuf__ uint16_t *>(seed);
    vor(mask, seedBits, seedBits, kFp32GatherMaskRepeats<kWords>, 1, 1, 1, kFp32GatherMaskTileBytes / 32U, 0, 0);
    pipe_barrier(PIPE_V);
}

template <uint32_t kCount>
__aicore__ inline void InitIndices(__ubuf__ int32_t *indices) {
    auto *seed = reinterpret_cast<__ubuf__ uint64_t *>(indices);
    seed[0] = 1ULL << 32U;
    seed[1] = (3ULL << 32U) | 2ULL;
    seed[2] = (5ULL << 32U) | 4ULL;
    seed[3] = (7ULL << 32U) | 6ULL;
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    set_mask_count();
    for (uint32_t count = 8U; count < kCount; count *= 2U) {
        int32_t add = static_cast<int32_t>(count);
        set_vector_mask(0ULL, count);
        vadds(indices + count, indices, add, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

namespace N512Fp32 {
constexpr uint32_t kCount = 512U;
constexpr uint32_t kRawBytes = 3U * kCount * sizeof(float);
constexpr uint32_t kMaskWords = 3U * kCount / 64U + 8U;
constexpr uint32_t kStride = kCount * sizeof(float) + 512U;
constexpr uint32_t kOutBytes = 4096U * sizeof(int32_t);

constexpr uint32_t offR2 = 512U;
constexpr uint32_t offY = offR2 + kStride;
constexpr uint32_t offDistB = offR2 + 2U * kStride;
constexpr uint32_t offDist = offR2 + 3U * kStride;
constexpr uint32_t offX = offR2 + 4U * kStride + 256U;
constexpr uint32_t offZ = offX + kStride;
constexpr uint32_t offDistA = offX + 2U * kStride;
constexpr uint32_t offMinDist = offX + 3U * kStride;
constexpr uint32_t offRaw = (offMinDist + kStride + 511U) & ~511U;
constexpr uint32_t offMask = offRaw + kRawBytes;
constexpr uint32_t offBatchState = offMask + kMaskWords * sizeof(uint64_t);
constexpr uint32_t offOutIdx = offBatchState + 32U;

struct BatchState {
    uint64_t points;
    uint64_t idx;
    uint32_t blockDim;
    uint32_t batchSize;
};

struct QueryTerms {
    float q2;
    float nx;
    float ny;
    float nz;
};

static_assert(kStride % 512U == 0U && offR2 % 512U == 0U && offX % 512U == 256U);
static_assert(sizeof(BatchState) <= 32U && offBatchState % 32U == 0U);
static_assert(offOutIdx % 32U == 0U && offRaw % 512U == 0U);
static_assert(offOutIdx + kOutBytes <= 192U * 1024U);

template <typename T = float>
__aicore__ inline __ubuf__ T *Ub(uint32_t offset) {
    return reinterpret_cast<__ubuf__ T *>(offset);
}

template <uint32_t Base>
__aicore__ inline void LoadBatchPoints(GM_ADDR points) {
    copy_gm_to_ubuf(Ub<void>(Base + offRaw), reinterpret_cast<__gm__ void *>(points),
                    0, 1, kRawBytes / 32U, 0, 0);
}

__aicore__ inline void SignalBatchPoints() {
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
}

template <uint32_t Base, uint32_t Mask>
__aicore__ inline void GatherBatch() {
    auto *raw = Ub<uint32_t>(Base + offRaw);
    vreducev2(Ub<uint32_t>(Base + offX), raw, Ub<uint32_t>(Mask), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(Base + offY), raw, Ub<uint32_t>(Mask + 64U), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(Base + offZ), raw, Ub<uint32_t>(Mask + 32U), 1, 1, 0, 8, 0);
}

template <uint32_t Base>
__aicore__ inline QueryTerms SampleQuery(uint32_t curIdx) {
    constexpr int32_t kQueryY = -static_cast<int32_t>((offX - offY) / sizeof(float));
    constexpr int32_t kQueryZ = static_cast<int32_t>((offZ - offX) / sizeof(float));
    constexpr int32_t kQueryR2 = -static_cast<int32_t>((offX - offR2) / sizeof(float));
    const auto *query = Ub(Base + offX) + curIdx;
    float nx = -query[0];
    float ny = -query[kQueryY];
    float nz = -query[kQueryZ];
    float q2 = query[kQueryR2];
    return {q2, nx, ny, nz};
}

template <uint32_t Base>
__aicore__ inline void StartDistance(float q2, float nx) {
    vadds(Ub(Base + offDistA), Ub(Base + offR2), q2, 1, 1, 1, 8, 8);
    vmuls(Ub(Base + offDistB), Ub(Base + offX), nx, 1, 1, 1, 8, 8);
}

template <uint32_t Base>
__aicore__ inline void AccumulateDistance(float ny, float nz) {
    vaxpy(Ub(Base + offDistA), Ub(Base + offY), ny, 1, 1, 1, 8, 8);
    vaxpy(Ub(Base + offDistB), Ub(Base + offZ), nz, 1, 1, 1, 8, 8);
}

template <uint32_t Base>
__aicore__ inline void UpdateMinima() {
    auto *md = Ub(Base + offMinDist);
    vmin(md, md, Ub(Base + offDist), 1, 1, 1, 1, 8, 8, 8);
}

template <uint32_t Base>
__aicore__ inline void ReduceMinima() {
    vcmax(Ub(Base + offDist), Ub(Base + offMinDist), 1, 1, 1, 8, Order_t::ONLY_INDEX);
}

__aicore__ inline uint64_t FetchMax() {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}

template <uint32_t Base>
__aicore__ inline void FinishBatch(uint32_t s, uint32_t npoint, uint64_t mmc) {
    auto *out = Ub<int32_t>(Base + offOutIdx);
    if (static_cast<int32_t>(mmc) > 0) {
        uint32_t curIdx = static_cast<uint32_t>(mmc >> 32U);
        for (; s < npoint - 1U; ++s) {
            QueryTerms query = SampleQuery<Base>(curIdx);
            StartDistance<Base>(query.q2, query.nx);
            AccumulateDistance<Base>(query.ny, query.nz);
            pipe_barrier(PIPE_V);
            vadd(Ub(Base + offDist), Ub(Base + offDistA), Ub(Base + offDistB), 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            UpdateMinima<Base>();
            pipe_barrier(PIPE_V);
            ReduceMinima<Base>();
            out[s] = static_cast<int32_t>(curIdx);
            const uint64_t nextMax = FetchMax();
            if (static_cast<int32_t>(nextMax) <= 0) {
                curIdx = 0U;
                ++s;
                break;
            }
            curIdx = static_cast<uint32_t>(nextMax >> 32U);
        }
        out[s++] = static_cast<int32_t>(curIdx);
    }
    for (; s < npoint; ++s) {
        out[s] = 0;
    }
}

template <uint32_t Base>
__aicore__ inline void SquareCoordinates() {
    vmul(Ub(Base + offR2), Ub(Base + offX), Ub(Base + offX), 1, 1, 1, 1, 8, 8, 8);
    vmul(Ub(Base + offDistA), Ub(Base + offY), Ub(Base + offY), 1, 1, 1, 1, 8, 8, 8);
    vmul(Ub(Base + offDist), Ub(Base + offZ), Ub(Base + offZ), 1, 1, 1, 1, 8, 8, 8);
}

__aicore__ inline void RunSingleBatch(uint32_t npoint) {
#pragma clang fp contract(off) reassociate(off)
    Ub<int32_t>(offOutIdx)[0] = 0;
    if (npoint == 1U) {
        return;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 3U * kCount);
    GatherBatch<0U, offMask>();

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *raw = Ub(offRaw);
    const float x0 = raw[0];
    const float y0 = raw[1];
    const float z0 = raw[2];
    float q2 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    float nx = -x0;
    float ny = -y0;
    float nz = -z0;
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, kCount);

    SquareCoordinates<0U>();
    pipe_barrier(PIPE_V);

    vadd(Ub(offDistA), Ub(offR2), Ub(offDistA), 1, 1, 1, 1, 8, 8, 8);
    vmuls(Ub(offDistB), Ub(offX), nx, 1, 1, 1, 8, 8);
    vadd(Ub(offR2), Ub(offDistA), Ub(offDist), 1, 1, 1, 1, 8, 8, 8);
    vaxpy(Ub(offDistB), Ub(offZ), nz, 1, 1, 1, 8, 8);
    float half = 0.5f;
    vmuls(Ub(offR2), Ub(offR2), half, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(Ub(offDistA), Ub(offR2), q2, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vaxpy(Ub(offDistA), Ub(offY), ny, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(Ub(offMinDist), Ub(offDistA), Ub(offDistB), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    ReduceMinima<0U>();
    FinishBatch<0U>(1U, npoint, FetchMax());
}

template <uint32_t Base>
__aicore__ inline void CopyBatchIndices(uint64_t batchIdx, uint32_t npoint) {
    if ((npoint & 7U) == 0U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(batchIdx), Ub<void>(Base + offOutIdx),
                        0, 1, npoint / 8U, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(batchIdx), Ub<void>(Base + offOutIdx),
                                  0, 1, npoint * sizeof(int32_t), 0, 0, 0, 0);
    }
}
}

namespace N512K16Fp32 {
using N512Fp32::kCount;
using N512Fp32::kMaskWords;
using N512Fp32::kRawBytes;
using N512Fp32::Ub;

constexpr uint32_t kSamples = 16U;
constexpr uint32_t kBlockBytes = 32U;
constexpr uint32_t kOutBytes = kSamples * sizeof(int32_t);
constexpr uint32_t kVecBytes = kCount * sizeof(float);
constexpr uint32_t kPadCount = 20U * 64U;
constexpr uint32_t kPadBytes = 20U * 256U;
constexpr uint32_t kMaskBytes = kMaskWords * sizeof(uint64_t);
constexpr uint32_t kBankSpan = 64U * 1024U;
constexpr uint32_t kBankCycle = 512U;
constexpr uint32_t kBankPhase = kBankCycle / 2U;

constexpr uint32_t offR2   = kBankCycle;
constexpr uint32_t offX    = offR2 + kPadBytes;
constexpr uint32_t offY    = offX + kPadBytes;
constexpr uint32_t offZ    = offY + kPadBytes;
constexpr uint32_t offMinDist = offZ + kPadBytes;
constexpr uint32_t offDist = kBankSpan + kBankPhase;
constexpr uint32_t offMask = offDist + kPadBytes;
constexpr uint32_t offRaw  = 2U * kBankSpan;
constexpr uint32_t offMdB  = offMinDist + 2U * kBankSpan;
constexpr uint32_t offMd0  = offMdB + kPadBytes + kBankPhase;
constexpr uint32_t offOutIdx = 2U * kBankSpan + 8192U + kBankPhase;

constexpr int32_t kQueryY  = static_cast<int32_t>((offY - offX) / sizeof(float));
constexpr int32_t kQueryZ  = static_cast<int32_t>((offZ - offX) / sizeof(float));
constexpr int32_t kQueryR2 = -static_cast<int32_t>((offX - offR2) / sizeof(float));

static_assert(kMaskBytes == 64U * sizeof(uint32_t) && offMask + kMaskBytes <= 2U * kBankSpan);
static_assert(offR2 % kBankCycle == 0U && offX % kBankCycle == 0U && offY % kBankCycle == 0U &&
              offZ % kBankCycle == 0U && offMinDist % kBankCycle == 0U && offMdB % kBankCycle == 0U);
static_assert(offDist % kBankCycle == kBankPhase);
static_assert(offRaw + kRawBytes <= offOutIdx && offMd0 + kPadBytes <= 196608U);

__aicore__ inline void InitGatherMask() {
    auto *mask = Ub<uint32_t>(offMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(mask, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(mask, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(mask, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, ~0ULL);
    {
        float zf = 0.0f;
        vector_dup(Ub(offX) + kCount, zf, 11, 1, 1, 8, 0);
        vector_dup(Ub(offY) + kCount, zf, 11, 1, 1, 8, 0);
        vector_dup(Ub(offZ) + kCount, zf, 11, 1, 1, 8, 0);
        vector_dup(Ub(offMdB) + kCount, zf, 5, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, 3U * (kCount / 2U));
}

__aicore__ inline void GatherPointsAndNorms() {
    auto *raw = Ub<uint32_t>(offRaw);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vreducev2(Ub<uint32_t>(offX), raw, Ub<uint32_t>(offMask), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offY), raw, Ub<uint32_t>(offMask + 64U), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offZ), raw, Ub<uint32_t>(offMask + 32U), 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vreducev2(Ub<uint32_t>(offX) + (kCount / 2U), raw + 3U * (kCount / 2U), Ub<uint32_t>(offMask), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offY) + (kCount / 2U), raw + 3U * (kCount / 2U), Ub<uint32_t>(offMask + 64U), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offZ) + (kCount / 2U), raw + 3U * (kCount / 2U), Ub<uint32_t>(offMask + 32U), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    auto *dist = Ub(offDist);
    vmul(dist, Ub(offX), Ub(offX), 16, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offY), Ub(offY), 19, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offZ), Ub(offZ), 19, 1, 1, 1, 8, 8, 8);
    float half = 0.5f;
    vmuls(Ub(offR2), dist, half, 15, 1, 1, 8, 8);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *seed = Ub(offRaw);
    const float x0 = seed[0];
    const float y0 = seed[1];
    const float z0 = seed[2];
    float q2 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    float nx = -x0, ny = -y0, nz = -z0;
    auto *md0 = Ub(offMd0);
    vadds(md0, Ub(offR2), q2, 15, 1, 1, 8, 8);
    vaxpy(md0, Ub(offX), nx, 19, 1, 1, 8, 8);
    vaxpy(md0, Ub(offY), ny, 19, 1, 1, 8, 8);
    vaxpy(md0, Ub(offZ), nz, 19, 1, 1, 8, 8);
}

__aicore__ inline uint64_t ReduceAndStoreIndex(uint32_t mdOffset, __ubuf__ volatile int32_t *out, int32_t curIdx) {
    vcmax(Ub(offDist), Ub(mdOffset), 8, 1, 1, 8, Order_t::ONLY_INDEX);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    *out = curIdx;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}

template <uint32_t kFixedK = 0U>
__aicore__ inline void Run(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    constexpr uint32_t kHalfRawBytes = kRawBytes / 2U;
    copy_gm_to_ubuf(Ub<void>(offRaw), reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(blockIdx) * kRawBytes),
                    0, 1, kHalfRawBytes / kBlockBytes, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<void>(offRaw + kHalfRawBytes), reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(blockIdx) * kRawBytes + kHalfRawBytes),
                    0, 1, kHalfRawBytes / kBlockBytes, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    InitGatherMask();
    uint32_t batchSize, npoint, blockDim;
    if constexpr (kFixedK > 0U) {
        batchSize = blockIdx + 1U;
        npoint = kFixedK;
        blockDim = 1U;
    } else {
        const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
        batchSize = tp->batch;
        npoint = tp->k;
        blockDim = AscendC::GetBlockNum();
    }
    for (uint32_t batch = blockIdx; batch < batchSize; batch += blockDim) {
    auto *idxGm = reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(batch) * npoint * sizeof(int32_t));
    if constexpr (kFixedK == 0U) {
        if (batch != blockIdx) {
            copy_gm_to_ubuf(Ub<void>(offRaw), reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(batch) * kRawBytes),
                            0, 1, kHalfRawBytes / kBlockBytes, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(Ub<void>(offRaw + kHalfRawBytes), reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(batch) * kRawBytes + kHalfRawBytes),
                            0, 1, kHalfRawBytes / kBlockBytes, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (__builtin_expect(npoint == 1U, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            Ub<volatile int32_t>(offOutIdx)[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(idxGm, Ub<void>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
            if (batch + blockDim < batchSize) { AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
            continue;
        }
    }
    GatherPointsAndNorms();

    auto *out  = Ub<volatile int32_t>(offOutIdx);
    auto *r2   = Ub(offR2);
    auto *x    = Ub(offX);
    auto *y    = Ub(offY);
    auto *z    = Ub(offZ);
    auto *dist = Ub(offDist);
    uint32_t mdOffset = offMinDist;
    uint64_t mmc = ReduceAndStoreIndex(offMd0, out, 0);
    uint32_t s = 1U;
    if (static_cast<int32_t>(mmc) > 0) {
        const uint32_t curIdx = static_cast<uint32_t>(mmc >> 32U);
        const auto *query = x + curIdx;
        float q2 = query[kQueryR2];
        float nx = -query[0];
        vadds(dist, r2, q2, 15, 1, 1, 8, 8);
        float ny = -query[kQueryY];
        vaxpy(dist, x, nx, 19, 1, 1, 8, 8);
        float nz = -query[kQueryZ];
        vaxpy(dist, y, ny, 19, 1, 1, 8, 8);
        vaxpy(dist, z, nz, 19, 1, 1, 8, 8);
        vmin(Ub(offMinDist), Ub(offMd0), dist, 13, 1, 1, 1, 8, 8, 8);
        mmc = ReduceAndStoreIndex(offMinDist, out + 1U, static_cast<int32_t>(curIdx));
        s = 2U;
    }
#pragma unroll 1
    while (s < npoint - 1U && static_cast<int32_t>(mmc) > 0) {
        const uint32_t curIdx = static_cast<uint32_t>(mmc >> 32U);
        const auto *query = x + curIdx;
        float q2 = query[kQueryR2];
        float nx = -query[0];
        vadds(dist, r2, q2, 15, 1, 1, 8, 8);
        float ny = -query[kQueryY];
        vaxpy(dist, x, nx, 19, 1, 1, 8, 8);
        float nz = -query[kQueryZ];
        vaxpy(dist, y, ny, 19, 1, 1, 8, 8);
        vaxpy(dist, z, nz, 19, 1, 1, 8, 8);
        const uint32_t nextMd = mdOffset ^ offMinDist ^ offMdB;
        vmin(Ub(nextMd), Ub(mdOffset), dist, 13, 1, 1, 1, 8, 8, 8);
        mdOffset = nextMd;
        mmc = ReduceAndStoreIndex(mdOffset, out + s++, static_cast<int32_t>(curIdx));
    }
    if (s < npoint) {
        out[s] = static_cast<int32_t>(mmc) > 0 ? static_cast<int32_t>(mmc >> 32U) : 0;
        for (++s; s < npoint; ++s) {
            out[s] = 0;
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    if constexpr (kFixedK > 0U && ((kFixedK * sizeof(int32_t)) & 31U) == 0U) {
        copy_ubuf_to_gm(idxGm, Ub<void>(offOutIdx), 0, 1, (kFixedK * sizeof(int32_t)) >> 5U, 0, 0);
        break;
    } else {
        const uint32_t outB = npoint * sizeof(int32_t);
        if ((outB & 31U) == 0U && ((static_cast<uint64_t>(batch) * outB) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(idxGm, Ub<void>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(idxGm, Ub<void>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        if (batch + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
    }
}
}

namespace N512K64Fp32 {
using N512Fp32::kCount;
using N512Fp32::kMaskWords;
using N512Fp32::kRawBytes;
using N512Fp32::Ub;
using N512Fp32::FetchMax;
using N512Fp32::SignalBatchPoints;

constexpr uint32_t kSamples = 64U;
constexpr uint32_t kLast = kSamples - 1U;
constexpr uint32_t kCheckpoint = 39U;
constexpr uint32_t kCheckpoint2 = 43U;
constexpr float kTrimScale = 0.565f;
constexpr float kTrimScale2 = 0.605f;
constexpr uint32_t kMinNormalBits = 0x00800000U;
constexpr uint32_t kInfinityBits = 0x7F800000U;
constexpr uint32_t kNormBitsLimit = 0x7C000000U;
constexpr uint32_t kBlockBytes = 32U;
constexpr uint32_t kBankCycle = 512U;
constexpr uint32_t kBankPhase = kBankCycle / 2U;
constexpr uint32_t kUbBankSpan = 64U * 1024U;
constexpr uint32_t kRepeatBytes = 256U;
constexpr uint32_t kVecBytes = kCount * sizeof(float);
constexpr uint8_t kDataReps = kVecBytes / kRepeatBytes;
constexpr uint8_t kMinReps = 13U;
constexpr uint8_t kPadReps = 19U;
constexpr uint32_t kPadBytes = 20U * kRepeatBytes;
constexpr uint32_t kMatrixMax = 128U;
constexpr uint32_t kColsPerRepeat = kRepeatBytes / sizeof(float);
constexpr uint32_t kCompactMax = 256U;
constexpr uint32_t kPassRows = 42U;
constexpr uint32_t kMinMatrixReps = 20U;
constexpr uint32_t kRowBytes = kMatrixMax * sizeof(float);
constexpr uint32_t kRowBlocks = kRowBytes / kBlockBytes;
constexpr uint32_t kBroadcastBytes = kMatrixMax * 2U * kBlockBytes;
constexpr uint32_t kScratchBytes = kPassRows * kRowBytes;

constexpr uint32_t offR2      = kBankCycle;
constexpr uint32_t offX       = offR2 + kPadBytes;
constexpr uint32_t offY       = offX + kPadBytes;
constexpr uint32_t offZ       = offY + kPadBytes;
constexpr uint32_t offMinDist = offZ + kPadBytes;
constexpr uint32_t offOutIdx  = offMinDist + kPadBytes;
constexpr uint32_t offCompactIdx = offOutIdx + 512U * sizeof(int32_t);
constexpr uint32_t offMatrixMd = ((offCompactIdx + kVecBytes + kBankCycle - 1U) & ~(kBankCycle - 1U)) + kBankPhase;
constexpr uint32_t offMatrixX  = ((offMatrixMd + kRowBytes + kBankCycle - 1U) & ~(kBankCycle - 1U)) + kBlockBytes;
constexpr uint32_t offMatrixY  = (offMatrixX + 2U * kRowBytes + kBankCycle - 1U) & ~(kBankCycle - 1U);
constexpr uint32_t offMatrixZ  = offMatrixY + 2U * kRowBytes + kBlockBytes;
constexpr uint32_t offXb       = (offMatrixZ + 2U * kRowBytes + kBankCycle - 1U) & ~(kBankCycle - 1U);
constexpr uint32_t offYb       = offXb + kBlockBytes;
constexpr uint32_t offZb       = offXb + kBroadcastBytes;
constexpr uint32_t offMatWork  = offZb + kBroadcastBytes;

constexpr int32_t kQueryY  = static_cast<int32_t>((offY - offX) / sizeof(float));
constexpr int32_t kQueryZ  = static_cast<int32_t>((offZ - offX) / sizeof(float));
constexpr int32_t kQueryR2 = -static_cast<int32_t>((offX - offR2) / sizeof(float));

constexpr uint32_t offMatrixD    = kUbBankSpan;
constexpr uint32_t offGatherMask = kUbBankSpan + kBankPhase;
constexpr uint32_t offDist       = kUbBankSpan + kBankCycle + kBankPhase;

constexpr uint32_t offCompactR2  = kUbBankSpan + kBankCycle;
constexpr uint32_t offCompactY   = offCompactR2 + kVecBytes;
constexpr uint32_t offCompactX   = offCompactY + kVecBytes + kBankPhase;
constexpr uint32_t offCompactZ   = offCompactX + kVecBytes;
constexpr uint32_t offCompactMd  = offCompactZ + kVecBytes;
constexpr uint32_t offInitIdx    = 2U * kUbBankSpan - kVecBytes;

constexpr uint32_t offSeedRaw    = 2U * kUbBankSpan;
constexpr uint32_t offMdB512     = offSeedRaw + kRawBytes;
constexpr uint32_t offMd0        = offMdB512 + kPadBytes + kBankPhase;
constexpr uint32_t offSelectMask = offSeedRaw;
constexpr uint32_t offCompactDistA = offSeedRaw + kBankCycle + kBankPhase;
constexpr uint32_t offCompactDistB = offCompactDistA + kVecBytes + kBankPhase;
constexpr uint32_t offCompactStepD = offCompactDistB + kVecBytes;
constexpr uint32_t offMatrixDx   = offSeedRaw;
constexpr uint32_t offMatrixDy   = offMatrixDx + kScratchBytes + kBankPhase;
constexpr uint32_t offMatrixDz   = offMatrixDy + kScratchBytes;
constexpr uint32_t kUbPeakBytes  = offMatrixDz + kScratchBytes;

static_assert(kCheckpoint > 1U && kCheckpoint < kLast && (kCheckpoint - 1U) % 2U == 0U);
static_assert(kVecBytes % kRepeatBytes == 0U && kPadBytes % kBankCycle == 0U &&
              kDataReps < kMinReps && kMinReps <= kPadReps);
static_assert(kMatrixMax == 2U * kColsPerRepeat && kColsPerRepeat * kRepeatBytes <= kScratchBytes);
static_assert(kMinMatrixReps % 2U == 0U && kMinMatrixReps <= kPassRows);
static_assert(offR2 % kBankCycle == 0U && offX % kBankCycle == 0U && offY % kBankCycle == 0U &&
              offZ % kBankCycle == 0U && offMinDist % kBankCycle == 0U && offMdB512 % kBankCycle == 0U &&
              offMatWork % kBankCycle == 0U);
static_assert(offDist % kBankCycle == kBankPhase && offMatrixMd % kBankCycle == kBankPhase);
static_assert(offMatWork + 512U <= kUbBankSpan);
static_assert(offCompactMd + kVecBytes <= offInitIdx && offDist + kPadBytes <= offInitIdx);
static_assert(offMdB512 + kPadBytes <= kUbPeakBytes);
static_assert(offMatrixD + kMatrixMax * kRowBytes == offMatrixDx && kUbPeakBytes <= 196608U);
static_assert(offMatrixD % kBankCycle == 0U && offMatrixDx % kBankCycle == 0U &&
              offMatrixDy % kBankCycle == kBankPhase && offMatrixDz % kBankCycle == kBankPhase);

__aicore__ inline void InitGatherMask() {
    auto *mask = Ub<uint32_t>(offGatherMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(mask, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(mask, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(mask, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, ~0ULL);
    {
        float zf = 0.0f;
        vector_dup(Ub(offX) + kCount, zf, kPadReps - kDataReps, 1, 1, 8, 0);
        vector_dup(Ub(offY) + kCount, zf, kPadReps - kDataReps, 1, 1, 8, 0);
        vector_dup(Ub(offZ) + kCount, zf, kPadReps - kDataReps, 1, 1, 8, 0);
        vector_dup(Ub(offMdB512) + kCount, zf, kMinReps - kDataReps, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void InitIndices512() {
    auto *seed = Ub<uint64_t>(offInitIdx);
    #pragma unroll 4
    for (uint32_t i = 0U; i < 32U; ++i) {
        seed[i] = (static_cast<uint64_t>(2U * i + 1U) << 32) | static_cast<uint64_t>(2U * i);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    auto *indices = Ub<int32_t>(offInitIdx);
    set_mask_count();
    for (uint32_t count = 64U; count < kCount; count *= 2U) {
        set_vector_mask(0ULL, count);
        vadds(indices + count, indices, static_cast<int32_t>(count), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void SeedMinima() {
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 3U * kCount);
    auto *raw = Ub<uint32_t>(offSeedRaw);
    vreducev2(Ub<uint32_t>(offX), raw, Ub<uint32_t>(offGatherMask), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offY), raw, Ub<uint32_t>(offGatherMask + 64U), 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offZ), raw, Ub<uint32_t>(offGatherMask + 32U), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    auto *dist = Ub(offDist);
    vmul(dist, Ub(offX), Ub(offX), 16, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offY), Ub(offY), kPadReps, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offZ), Ub(offZ), kPadReps, 1, 1, 1, 8, 8, 8);
    float half = 0.5f;
    vmuls(Ub(offR2), dist, half, 15, 1, 1, 8, 8);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *seed = Ub(offSeedRaw);
    const float x0 = seed[0];
    const float y0 = seed[1];
    const float z0 = seed[2];
    float q2 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    float nx = -x0, ny = -y0, nz = -z0;

    auto *md0 = Ub(offMd0);
    vadds(md0, Ub(offR2), q2, 15, 1, 1, 8, 8);
    vaxpy(md0, Ub(offX), nx, kPadReps, 1, 1, 8, 8);
    vaxpy(md0, Ub(offY), ny, kPadReps, 1, 1, 8, 8);
    vaxpy(md0, Ub(offZ), nz, kPadReps, 1, 1, 8, 8);
    vcmax(dist, md0, kDataReps, 1, 1, 8, Order_t::ONLY_INDEX);
}

__aicore__ inline uint32_t CompactTrimSet(float cut, uint32_t mdOff) {
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::CompareScalarCompute(Ub<uint8_t>(offSelectMask), Ub(mdOff), cut, AscendC::CMPMODE::GE, kCount);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, kCount);
    auto *mask = Ub<uint32_t>(offSelectMask);

    vreducev2(Ub<uint32_t>(offCompactIdx), Ub<uint32_t>(offInitIdx), mask, 1, 1, 0, 8, 0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vcmax(Ub(offDist), Ub(offR2), kDataReps, 1, 1, 8, Order_t::ONLY_INDEX);
    const uint32_t kept = Fp32BlockOpt::N1024Fp32::FetchKeptCount();
    const uint32_t maxNormBits = static_cast<uint32_t>(get_max_min_cnt());
    if (maxNormBits >= kNormBitsLimit) {
        return 0U;
    }
    if (kept == 0U || kept > kMatrixMax) {
        return kept;
    }
    set_mask_count();
    set_vector_mask(0ULL, kCount);

    vreducev2(Ub<uint32_t>(offCompactMd), Ub<uint32_t>(mdOff), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offCompactX), Ub<uint32_t>(offX), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offCompactY), Ub<uint32_t>(offY), mask, 1, 1, 0, 8, 0);
    vreducev2(Ub<uint32_t>(offCompactZ), Ub<uint32_t>(offZ), mask, 1, 1, 0, 8, 0);
    return kept;
}

__aicore__ inline void StageMatrixAxis(uint32_t src, uint32_t coords, uint32_t broadcast,
                                      uint8_t colReps, uint32_t repeats) {
    auto *bits = Ub<uint16_t>(src);
    vor(Ub<uint16_t>(coords), bits, bits, colReps, 2, 1, 1, kRowBlocks, 8, 8);
    vbrcb(Ub<uint32_t>(broadcast), Ub<uint32_t>(src), 2, kRowBlocks, repeats);
}

template <uint32_t kColReps>
__aicore__ inline void SubtractMatrixRows(uint32_t dst, uint32_t broadcast, uint32_t coords, uint32_t rows) {
    constexpr uint32_t kScratchRowBlocks = kColReps * kRowBlocks / 2U;
    vsub(Ub(dst), Ub(broadcast), Ub(coords), rows, 1, 0, 2, kScratchRowBlocks, 2, 0);
    if constexpr (kColReps == 2U) {
        vsub(Ub(dst + kRepeatBytes), Ub(broadcast), Ub(coords + kRowBytes), rows, 1, 0, 2,
             kScratchRowBlocks, 2, 0);
    }
}

template <uint32_t kColReps, bool kShortPass = false>
__aicore__ inline void BuildMatrixRows(uint32_t first, uint32_t rows) {

    constexpr uint32_t kSrcRepStride = kRepeatBytes / kBlockBytes;
    constexpr uint32_t kDstRepStride = kRowBlocks / kColReps;
    const uint32_t start = first * 2U * kBlockBytes;
    SubtractMatrixRows<kColReps>(offMatrixDx, offXb + start, offMatrixX, rows);
    SubtractMatrixRows<kColReps>(offMatrixDy, offYb + start, offMatrixY, rows);
    SubtractMatrixRows<kColReps>(offMatrixDz, offZb + start, offMatrixZ, rows);
    auto *d = Ub(offMatrixD + first * kRowBytes);
    auto *dx = Ub(offMatrixDx);
    auto *dy = Ub(offMatrixDy);
    auto *dz = Ub(offMatrixDz);
    const uint32_t tiles = kColReps * rows;
    if constexpr (kShortPass) {
        pipe_barrier(PIPE_V);
    }
    vmul(d, dx, dx, tiles, 1, 1, 1, kDstRepStride, kSrcRepStride, kSrcRepStride);
    if constexpr (kShortPass) {
        pipe_barrier(PIPE_V);
    }
    vmla(d, dy, dy, tiles, 1, 1, 1, kDstRepStride, kSrcRepStride, kSrcRepStride);
    if constexpr (kShortPass) {
        pipe_barrier(PIPE_V);
    }
    vmla(d, dz, dz, tiles, 1, 1, 1, kDstRepStride, kSrcRepStride, kSrcRepStride);
}

__aicore__ inline void BuildDistanceMatrix(uint32_t count) {
    auto *md = Ub(offCompactMd);
    set_vector_mask(0ULL, count);
    vadd(Ub(offMatrixMd), md, md, 1, 1, 1, 1, 8, 8, 8);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    const bool wide = count > kColsPerRepeat;
    const uint8_t colReps = wide ? 2U : 1U;
    const uint32_t repeats = (count + 7U) / 8U;
    StageMatrixAxis(offCompactX, offMatrixX, offXb, colReps, repeats);
    StageMatrixAxis(offCompactY, offMatrixY, offYb, colReps, repeats);
    StageMatrixAxis(offCompactZ, offMatrixZ, offZb, colReps, repeats);
    pipe_barrier(PIPE_V);

    if (!wide) {
        if (count < kMinMatrixReps) {
            BuildMatrixRows<1U, true>(0U, count);
        } else {
            BuildMatrixRows<1U>(0U, count);
        }
    } else {

        constexpr uint32_t kMinRows = kMinMatrixReps / 2U;
#pragma unroll 1
        for (uint32_t first = 0U; first < count;) {
            const uint32_t left = count - first;
            const uint32_t rows = left <= kPassRows ? left :
                (left < kPassRows + kMinRows ? left - kMinRows : kPassRows);
            BuildMatrixRows<2U>(first, rows);
            first += rows;
        }
    }

    if ((count & 63U) != 0U) {
        set_vector_mask(0ULL, ~0ULL << (count & 63U));
        float zf = 0.0f;
        vector_dup(Ub(offMatrixMd) + (count & ~63U), zf, 1, 1, 1, 8, 0);
    }
    set_vector_mask(0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

__aicore__ inline bool TryMatrix(uint32_t keptN, uint32_t curIdx, uint32_t cutBits, uint32_t startStep, uint32_t lastStep) {
    const auto *indices = Ub<uint32_t>(offCompactIdx);
    uint32_t row = 0U;
    uint32_t upper = keptN;
    while (row < upper) {
        const uint32_t mid = (row + upper) / 2U;
        if (indices[mid] < curIdx) {
            row = mid + 1U;
        } else {
            upper = mid;
        }
    }

    pipe_barrier(PIPE_V);
    if (row == keptN || indices[row] != curIdx) {
        return false;
    }

    BuildDistanceMatrix(keptN);
    const uint8_t colReps = keptN > kColsPerRepeat ? 2U : 1U;
    constexpr uint32_t offMatMdB = offMatrixDx + kBankPhase;
    auto *matMdA = Ub(offMatrixMd);
    auto *matMdB = Ub(offMatMdB);
    auto *out = Ub<volatile int32_t>(offOutIdx) + startStep;
    const auto *outEnd = Ub<int32_t>(offOutIdx) + lastStep;
    uint64_t mmc = 0ULL;
#pragma unroll 1
    while (out + 1 < outEnd) {
        vmin(matMdB, matMdA, Ub(offMatrixD + row * kRowBytes), kMinReps, 1, 1, 1, 8, 8, 8);
        vcmax(Ub(offMatWork), matMdB, colReps, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        *out++ = static_cast<int32_t>(indices[row]);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        row = static_cast<uint32_t>(mmc >> 32U);

        vmin(matMdA, matMdB, Ub(offMatrixD + row * kRowBytes), kMinReps, 1, 1, 1, 8, 8, 8);
        vcmax(Ub(offMatWork), matMdA, colReps, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        *out++ = static_cast<int32_t>(indices[row]);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        row = static_cast<uint32_t>(mmc >> 32U);
    }
    if (out != outEnd) {
        vmin(matMdB, matMdA, Ub(offMatrixD + row * kRowBytes), kMinReps, 1, 1, 1, 8, 8, 8);
        vcmax(Ub(offMatWork), matMdB, colReps, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        *out++ = static_cast<int32_t>(indices[row]);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        row = static_cast<uint32_t>(mmc >> 32U);
    }
    const uint32_t matrixCutBits = cutBits + kMinNormalBits;
    const uint32_t winVal = static_cast<uint32_t>(mmc);
    if (winVal < matrixCutBits || winVal >= kInfinityBits) {
        return false;
    }
    *out = static_cast<int32_t>(indices[row]);
    return true;
}

__aicore__ inline bool TryTrimTail(uint64_t checkpointMax, uint32_t mdOff, uint32_t startStep, uint32_t lastStep, float scale, bool &tooMany) {
    tooMany = false;
    const float cut = __builtin_bit_cast(float, static_cast<uint32_t>(checkpointMax)) * scale;
    const uint32_t cutBits = __builtin_bit_cast(uint32_t, cut);
    if (cutBits < kMinNormalBits || cutBits >= 0x7F000000U) {
        return false;
    }
    const uint32_t keptN = CompactTrimSet(cut, mdOff);
    if (keptN > kMatrixMax) {
        tooMany = true;
        return false;
    }
    if (keptN == 0U) {
        return false;
    }
    const uint32_t curIdx = static_cast<uint32_t>(checkpointMax >> 32U);
    return TryMatrix(keptN, curIdx, cutBits, startStep, lastStep);
}

__aicore__ inline void RunSamples(uint32_t npoint) {
    const uint32_t lastStep = npoint - 1U;
    uint32_t ck1 = (39U * npoint) / 64U;
    if ((ck1 & 1U) == 0U) ++ck1;
    if (ck1 < 3U || ck1 >= lastStep) ck1 = lastStep;
    const uint32_t ck2 = (ck1 + 4U < lastStep) ? (ck1 + 4U) : lastStep;
    auto *out = Ub<volatile int32_t>(offOutIdx);
    SeedMinima();
    auto *r2   = Ub(offR2);
    auto *x    = Ub(offX);
    auto *y    = Ub(offY);
    auto *z    = Ub(offZ);
    auto *dist = Ub(offDist);
    uint64_t mmc = StoreAndFetchMax(out, 0U);
    uint32_t step = 1U;
    uint32_t fullMdOff = offMdB512;
    if (static_cast<int32_t>(mmc) > 0) {
        const uint32_t curIdx = static_cast<uint32_t>(mmc >> 32U);
        const auto *query = x + curIdx;
        float q2 = query[kQueryR2];
        float nx = -query[0];
        vadds(dist, r2, q2, 15, 1, 1, 8, 8);
        float ny = -query[kQueryY];
        vaxpy(dist, x, nx, kPadReps, 1, 1, 8, 8);
        float nz = -query[kQueryZ];
        vaxpy(dist, y, ny, kPadReps, 1, 1, 8, 8);
        vaxpy(dist, z, nz, kPadReps, 1, 1, 8, 8);
        vmin(Ub(offMdB512), Ub(offMd0), dist, kMinReps, 1, 1, 1, 8, 8, 8);
        vcmax(dist, Ub(offMdB512), kDataReps, 1, 1, 8, Order_t::ONLY_INDEX);
        mmc = StoreAndFetchMax(out + 1U, curIdx);
        step = 2U;
    }
    for (uint32_t limit = ck1;;) {
#pragma unroll 1
        for (; step < limit && static_cast<int32_t>(mmc) > 0; ++step) {
            const uint32_t curIdx = static_cast<uint32_t>(mmc >> 32U);
            const auto *query = x + curIdx;
            float q2 = query[kQueryR2];
            float nx = -query[0];
            vadds(dist, r2, q2, 15, 1, 1, 8, 8);
            float ny = -query[kQueryY];
            vaxpy(dist, x, nx, kPadReps, 1, 1, 8, 8);
            float nz = -query[kQueryZ];
            vaxpy(dist, y, ny, kPadReps, 1, 1, 8, 8);
            vaxpy(dist, z, nz, kPadReps, 1, 1, 8, 8);
            const uint32_t nextMd = fullMdOff ^ offMinDist ^ offMdB512;
            vmin(Ub(nextMd), Ub(fullMdOff), dist, kMinReps, 1, 1, 1, 8, 8, 8);
            fullMdOff = nextMd;
            vcmax(dist, Ub(fullMdOff), kDataReps, 1, 1, 8, Order_t::ONLY_INDEX);
            mmc = StoreAndFetchMax(out + step, curIdx);
        }
        if (limit == lastStep || static_cast<int32_t>(mmc) <= 0) {
            break;
        }
        bool tooMany = false;
        const float sc = (limit == ck1) ? kTrimScale : kTrimScale2;
        if (TryTrimTail(mmc, fullMdOff, limit, lastStep, sc, tooMany)) {
            return;
        }
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        limit = (limit == ck1 && tooMany) ? ck2 : lastStep;
    }
    if (step < npoint && static_cast<int32_t>(mmc) > 0) {
        out[step++] = static_cast<int32_t>(mmc >> 32U);
    }
    for (; step < npoint; ++step) {
        out[step] = 0;
    }
}

template <uint32_t kFixedK = 0U>
__aicore__ inline void Run(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    copy_gm_to_ubuf(Ub<void>(offSeedRaw), reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(blockIdx) * kRawBytes),
                    0, 1, kRawBytes / kBlockBytes, 0, 0);
    SignalBatchPoints();
    InitGatherMask();
    InitIndices512();
    if constexpr (kFixedK > 0U) {
        RunSamples(kFixedK);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        constexpr uint32_t outB = kFixedK * sizeof(int32_t);
        auto *idxGm = reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(blockIdx) * outB);
        if constexpr ((outB & 31U) == 0U) {
            copy_ubuf_to_gm(idxGm, Ub<void>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(idxGm, Ub<void>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        return;
    }
    const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
    const uint32_t batchSize = tp->batch;
    const uint32_t npoint = tp->k;
    const uint32_t blockDim = AscendC::GetBlockNum();
    if (blockIdx >= batchSize || npoint == 0U) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        return;
    }
    for (uint32_t batch = blockIdx; batch < batchSize; batch += blockDim) {
        if (batch != blockIdx) {
            copy_gm_to_ubuf(Ub<void>(offSeedRaw), reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(batch) * kRawBytes),
                            0, 1, kRawBytes / kBlockBytes, 0, 0);
            SignalBatchPoints();
            InitGatherMask();
            InitIndices512();
        }
        if (__builtin_expect(npoint == 1U, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            Ub<volatile int32_t>(offOutIdx)[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(batch) * sizeof(int32_t)),
                                      Ub<void>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
            if (batch + blockDim < batchSize) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            continue;
        }
        RunSamples(npoint);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint32_t outB = npoint * sizeof(int32_t);
        auto *idxGm = reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(batch) * outB);
        if ((outB & 31U) == 0U && ((static_cast<uint64_t>(batch) * outB) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(idxGm, Ub<void>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(idxGm, Ub<void>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        if (batch + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}
}

namespace N1024K16Fp32 {
template <typename T = float>
__aicore__ inline __ubuf__ T *Ub(uint32_t offset) {
    return reinterpret_cast<__ubuf__ T *>(offset);
}
__aicore__ inline bool IsNonPositiveMax(uint32_t bits) {
    return bits == 0U || bits >= 0x80000000U;
}
__aicore__ inline void SetFullFp32Mask() {
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
}
__aicore__ inline uint64_t StoreAndFetchMax(__ubuf__ volatile int32_t *out, uint32_t value) {
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    *out = static_cast<int32_t>(value);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<uint64_t>(get_max_min_cnt());
}
__aicore__ inline uint64_t ScanWinningBlock(__ubuf__ const float *md, uint64_t bestGroup, uint32_t bestValBits) {
    const auto *win = reinterpret_cast<__ubuf__ const uint64_t *>(md + bestGroup * 8ULL);
    const uint64_t v0 = win[0];
    const uint64_t v1 = win[1];
    const uint64_t v2 = win[2];
    const uint64_t v3 = win[3];
    const uint64_t hit =
        (static_cast<uint64_t>(static_cast<uint32_t>(v0) == bestValBits) << 0U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(v0 >> 32U) == bestValBits) << 1U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(v1) == bestValBits) << 2U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(v1 >> 32U) == bestValBits) << 3U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(v2) == bestValBits) << 4U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(v2 >> 32U) == bestValBits) << 5U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(v3) == bestValBits) << 6U) |
        (static_cast<uint64_t>(static_cast<uint32_t>(v3 >> 32U) == bestValBits) << 7U);
    return bestGroup * 8ULL + static_cast<uint64_t>(AscendC::ScalarGetSFFValue<1>(hit));
}

constexpr uint32_t kCount = 1024U;
constexpr uint32_t kBlockBytes = 32U;
constexpr uint8_t kFullRepeats = kCount / 64U;
constexpr uint8_t kGroupRepeats = kFullRepeats / 8U;
constexpr uint32_t kSamples = 16U;
constexpr uint32_t kVecBytes = kCount * sizeof(float);
constexpr uint32_t kRawBytes = 3U * kVecBytes;
constexpr uint32_t kMaskTileBytes = 3U * kBlockBytes;
constexpr uint32_t kGatherMaskBytes = 3U * kCount / 8U + 2U * kBlockBytes;
constexpr uint32_t kMaskRepeats = (kGatherMaskBytes + kMaskTileBytes - 1U) / kMaskTileBytes;
constexpr uint32_t kMaskBytes = kMaskRepeats * kMaskTileBytes;
constexpr uint32_t kOutBytes = kSamples * sizeof(int32_t);
constexpr uint32_t kBankCycle = 512U;
constexpr uint32_t kBankPhase = kBankCycle / 2U;
constexpr uint32_t kUbBankSpan = 64U * 1024U;

constexpr uint8_t kPadReps = 19U;
constexpr uint32_t kPadBytes = 28U * 256U;
constexpr uint32_t offR2 = kBankCycle;
constexpr uint32_t offX  = offR2 + kPadBytes;
constexpr uint32_t offY  = offX + kPadBytes;
constexpr uint32_t offZ  = offY + kPadBytes;
constexpr uint32_t offMdA = offZ + kPadBytes;
constexpr uint32_t offReduceWork = offMdA + kPadBytes;
constexpr uint32_t offOutIdx = offReduceWork + kBankPhase;

constexpr uint32_t offDist = kUbBankSpan + kBankPhase;
constexpr uint32_t offRaw  = offDist + kPadBytes + kBankPhase;
constexpr uint32_t offMask = offRaw + kRawBytes + kBankPhase;

constexpr uint32_t offMdB = offMdA + 2U * kUbBankSpan;

constexpr int32_t kQueryY  = static_cast<int32_t>((offY - offX) / sizeof(float));
constexpr int32_t kQueryZ  = static_cast<int32_t>((offZ - offX) / sizeof(float));
constexpr int32_t kQueryR2 = -static_cast<int32_t>((offX - offR2) / sizeof(float));

static_assert(offR2 % kBankCycle == 0U && offX % kBankCycle == 0U && offY % kBankCycle == 0U &&
              offZ % kBankCycle == 0U && offMdA % kBankCycle == 0U && offMdB % kBankCycle == 0U &&
              offReduceWork % kBankCycle == 0U && offRaw % kBankCycle == 0U);
static_assert(offDist % kBankCycle == kBankPhase && offMask % kBankCycle == kBankPhase);
static_assert(offOutIdx % kBlockBytes == 0U && offOutIdx + kOutBytes <= kUbBankSpan &&
              offMask + kMaskBytes <= 2U * kUbBankSpan && offMdB + kPadBytes <= 192U * 1024U);

__aicore__ inline void InitGatherMask() {
    auto *mask32 = Ub<uint32_t>(offMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(mask32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(mask32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(mask32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, ~0ULL);
    {
        float zf = 0.0f;
        vector_dup(Ub(offX) + kCount, zf, 3, 1, 1, 8, 0);
        vector_dup(Ub(offY) + kCount, zf, 3, 1, 1, 8, 0);
        vector_dup(Ub(offZ) + kCount, zf, 3, 1, 1, 8, 0);
        vector_dup(Ub(offMdA) + kCount, zf, 12, 1, 1, 8, 0);
        vector_dup(Ub(offMdB) + kCount, zf, 12, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ inline void GatherPointsAndNorms() {
    constexpr uint32_t kCP = 512U;
    set_mask_count();
    set_vector_mask(0ULL, 3U * kCP);
    auto *raw = Ub<uint32_t>(offRaw);
    auto *mX = Ub<uint32_t>(offMask);
    auto *mY = Ub<uint32_t>(offMask + 64U);
    auto *mZ = Ub<uint32_t>(offMask + 32U);
    auto *uX = Ub<uint32_t>(offX);
    auto *uY = Ub<uint32_t>(offY);
    auto *uZ = Ub<uint32_t>(offZ);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vreducev2(uX,       raw,            mX, 1, 1, 0, 8, 0);
    vreducev2(uY,       raw,            mY, 1, 1, 0, 8, 0);
    vreducev2(uZ,       raw,            mZ, 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vreducev2(uX + kCP, raw + 3U * kCP, mX, 1, 1, 0, 8, 0);
    vreducev2(uY + kCP, raw + 3U * kCP, mY, 1, 1, 0, 8, 0);
    vreducev2(uZ + kCP, raw + 3U * kCP, mZ, 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    SetFullFp32Mask();

    auto *dist = Ub(offDist);
    vmul(dist, Ub(offX), Ub(offX), kPadReps, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offY), Ub(offY), kPadReps, 1, 1, 1, 8, 8, 8);
    vmla(dist, Ub(offZ), Ub(offZ), kPadReps, 1, 1, 1, 8, 8, 8);
    float half = 0.5f;
    vmuls(Ub(offR2), dist, half, kPadReps, 1, 1, 8, 8);
}

__aicore__ inline void ReduceMinima(__ubuf__ float *md) {
    vcgmax(Ub(offDist), md, 28, 1, 1, 8);
    vcmax(Ub(offReduceWork), Ub(offDist), kGroupRepeats, 1, 1, 8, Order_t::ONLY_INDEX);
}

template <uint32_t kFixedK = 0U>
__aicore__ inline void Run(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    constexpr uint32_t kC = kRawBytes / 2U;
    const auto bp0 = points + static_cast<uint64_t>(blockIdx) * kRawBytes;
    copy_gm_to_ubuf(Ub<void>(offRaw),      reinterpret_cast<__gm__ void *>(bp0),      0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    copy_gm_to_ubuf(Ub<void>(offRaw + kC), reinterpret_cast<__gm__ void *>(bp0 + kC), 0, 1, kC / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    InitGatherMask();
    uint32_t batchSize, npoint, blockDim;
    if constexpr (kFixedK > 0U) {
        batchSize = blockIdx + 1U;
        npoint = kFixedK;
        blockDim = 1U;
    } else {
        const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
        batchSize = tp->batch;
        npoint = tp->k;
        blockDim = AscendC::GetBlockNum();
    }
    for (uint32_t batch = blockIdx; batch < batchSize; batch += blockDim) {
    if constexpr (kFixedK == 0U) {
        if (batch != blockIdx) {
            const auto bp = points + static_cast<uint64_t>(batch) * kRawBytes;
            copy_gm_to_ubuf(Ub<void>(offRaw),      reinterpret_cast<__gm__ void *>(bp),      0, 1, kC / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(Ub<void>(offRaw + kC), reinterpret_cast<__gm__ void *>(bp + kC), 0, 1, kC / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (__builtin_expect(npoint == 1U, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            Ub<volatile int32_t>(offOutIdx)[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(batch) * 4ULL), Ub<void>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
            if (batch + blockDim < batchSize) { AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
            continue;
        }
    }
    GatherPointsAndNorms();

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    const auto *raw = Ub(offRaw);
    const float x0 = raw[0];
    const float y0 = raw[1];
    const float z0 = raw[2];
    uint32_t mdOffset = offMdB;
    auto *r2   = Ub(offR2);
    auto *x    = Ub(offX);
    auto *y    = Ub(offY);
    auto *z    = Ub(offZ);
    auto *dist = Ub(offDist);
    auto *md0  = Ub(offMdB);
    float q2 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
    float nx0 = -x0, ny0 = -y0, nz0 = -z0;
    vadds(md0, r2, q2, 16, 1, 1, 8, 8);
    vaxpy(md0, x, nx0, kPadReps, 1, 1, 8, 8);
    vaxpy(md0, y, ny0, kPadReps, 1, 1, 8, 8);
    vaxpy(md0, z, nz0, kPadReps, 1, 1, 8, 8);
    ReduceMinima(md0);

    auto *out = Ub<volatile int32_t>(offOutIdx);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    out[0] = 0;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
    uint32_t s = 1U;
    if constexpr (kFixedK == 16U) {
        auto *mdA = Ub(offMdA);
        auto *mdB = Ub(offMdB);
#pragma unroll 1
        while (s < 15U && static_cast<int32_t>(mmc) > 0) {
            const uint32_t c0 = static_cast<uint32_t>(
                Fp32BlockOpt::ScanWinningBlock(mdB, mmc >> 32U, static_cast<uint32_t>(mmc)));
            const auto *q0 = x + c0;
            float qq0 = q0[kQueryR2];
            float nx0 = -q0[0];
            vadds(dist, r2, qq0, 16, 1, 1, 8, 8);
            float ny0 = -q0[kQueryY];
            vaxpy(dist, x, nx0, kPadReps, 1, 1, 8, 8);
            float nz0 = -q0[kQueryZ];
            vaxpy(dist, y, ny0, kPadReps, 1, 1, 8, 8);
            vaxpy(dist, z, nz0, kPadReps, 1, 1, 8, 8);
            vmin(mdA, mdB, dist, kFullRepeats, 1, 1, 1, 8, 8, 8);
            ReduceMinima(mdA);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[s++] = static_cast<int32_t>(c0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            if (static_cast<int32_t>(mmc) <= 0) break;
            const uint32_t c1 = static_cast<uint32_t>(
                Fp32BlockOpt::ScanWinningBlock(mdA, mmc >> 32U, static_cast<uint32_t>(mmc)));
            const auto *q1 = x + c1;
            float qq1 = q1[kQueryR2];
            float nx1 = -q1[0];
            vadds(dist, r2, qq1, 16, 1, 1, 8, 8);
            float ny1 = -q1[kQueryY];
            vaxpy(dist, x, nx1, kPadReps, 1, 1, 8, 8);
            float nz1 = -q1[kQueryZ];
            vaxpy(dist, y, ny1, kPadReps, 1, 1, 8, 8);
            vaxpy(dist, z, nz1, kPadReps, 1, 1, 8, 8);
            vmin(mdB, mdA, dist, kFullRepeats, 1, 1, 1, 8, 8, 8);
            ReduceMinima(mdB);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[s++] = static_cast<int32_t>(c1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
        }
    } else {
#pragma unroll 1
        for (; s < npoint - 1U && static_cast<int32_t>(mmc) > 0; ++s) {
            auto *md = Ub(mdOffset);
            const uint32_t curIdx = static_cast<uint32_t>(
                Fp32BlockOpt::ScanWinningBlock(md, mmc >> 32U, static_cast<uint32_t>(mmc)));
            const auto *query = x + curIdx;
            float qq = query[kQueryR2];
            float nx = -query[0];
            vadds(dist, r2, qq, 16, 1, 1, 8, 8);
            float ny = -query[kQueryY];
            vaxpy(dist, x, nx, kPadReps, 1, 1, 8, 8);
            float nz = -query[kQueryZ];
            vaxpy(dist, y, ny, kPadReps, 1, 1, 8, 8);
            vaxpy(dist, z, nz, kPadReps, 1, 1, 8, 8);

            mdOffset ^= offMdA ^ offMdB;
            auto *mdNext = Ub(mdOffset);
            vmin(mdNext, md, dist, kFullRepeats, 1, 1, 1, 8, 8, 8);
            ReduceMinima(mdNext);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[s] = static_cast<int32_t>(curIdx);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
        }
    }
    if (static_cast<int32_t>(mmc) > 0) {
        out[s++] = static_cast<int32_t>(
            Fp32BlockOpt::ScanWinningBlock(Ub(mdOffset), mmc >> 32U, static_cast<uint32_t>(mmc)));
    }
    for (; s < npoint; ++s) {
        out[s] = 0;
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    if constexpr (kFixedK > 0U && ((kFixedK * sizeof(int32_t)) & 31U) == 0U) {
        constexpr uint32_t outB = kFixedK * sizeof(int32_t);
        auto *idxGm = reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(batch) * outB);
        copy_ubuf_to_gm(idxGm, Ub<void>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        break;
    } else {
        const uint32_t outB = npoint * sizeof(int32_t);
        auto *idxGm = reinterpret_cast<__gm__ void *>(idx + static_cast<uint64_t>(batch) * outB);
        if ((outB & 31U) == 0U && ((static_cast<uint64_t>(batch) * outB) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(idxGm, Ub<void>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(idxGm, Ub<void>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        if (batch + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
    }
}
}

}

namespace FastFp16 {

template <uint32_t kCount, uint32_t kFixedK = 0U>
__aicore__ inline void Run(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t blockDim = (kFixedK > 0U) ? 1U : AscendC::GetBlockNum();

    constexpr uint32_t kRepMode = (kCount <= 128U) ? 1U : (kCount / 128U);
    constexpr uint32_t kVecBytes = kCount * sizeof(half);
    constexpr uint32_t kRawBytes = 3U * kVecBytes;
    constexpr uint32_t kMaskU64Words = 3U * kCount / 64U;
    constexpr uint32_t kMaskBytes = (kCount == 64U ? 12U : (kMaskU64Words + 16U)) * sizeof(uint64_t);

    constexpr uint32_t kAligned512 = (kVecBytes + 511U) / 512U * 512U;
    constexpr uint32_t kStride = (kCount == 512U) ? 4096U : (kAligned512 + (kRepMode == 16U ? 1024U : 0U));
    constexpr uint32_t offBg0 = 512U;
    constexpr uint32_t offBg1 = offBg0 + 4U * kStride + 256U;
    constexpr uint32_t offX = offBg0;
    constexpr uint32_t offY = offBg0 + kStride;
    constexpr uint32_t offZ = offBg0 + 2U * kStride;
    constexpr uint32_t offDist = offBg0 + 3U * kStride;
    constexpr uint32_t offDx = offBg1;
    constexpr uint32_t offDy = offBg1 + kStride;
    constexpr uint32_t offDz = offBg1 + 2U * kStride;
    constexpr uint32_t offMinDist = offBg1 + 3U * kStride;
    constexpr uint32_t offVectorEnd = offBg1 + 4U * kStride;
    constexpr uint32_t offReduceWork = (offVectorEnd + 511U) & ~511U;
    constexpr uint32_t offRaw = offReduceWork + 512U;
    constexpr uint32_t offMask = offRaw + kRawBytes;
    constexpr uint32_t offOutIdx = (offMask + kMaskBytes + 31U) & ~31U;
    static_assert(offOutIdx + 2048U * sizeof(int32_t) <= 192U * 1024U);

    __ubuf__ half *xUb = reinterpret_cast<__ubuf__ half *>(offX);
    __ubuf__ half *yUb = reinterpret_cast<__ubuf__ half *>(offY);
    __ubuf__ half *zUb = reinterpret_cast<__ubuf__ half *>(offZ);
    __ubuf__ half *distUb = reinterpret_cast<__ubuf__ half *>(offDist);
    __ubuf__ half *dxUb = reinterpret_cast<__ubuf__ half *>(offDx);
    __ubuf__ half *dyUb = reinterpret_cast<__ubuf__ half *>(offDy);
    __ubuf__ half *dzUb = reinterpret_cast<__ubuf__ half *>(offDz);
    __ubuf__ half *mdUb = reinterpret_cast<__ubuf__ half *>(offMinDist);
    __ubuf__ half *rwUb = reinterpret_cast<__ubuf__ half *>(offReduceWork);
    __ubuf__ half *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    __ubuf__ int32_t *outIdxPtr = reinterpret_cast<__ubuf__ int32_t *>(offOutIdx);
    __ubuf__ uint64_t *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);
    __ubuf__ uint64_t *maskXPtr = maskBuf;
    __ubuf__ uint64_t *maskZPtr = maskBuf + 4U;
    __ubuf__ uint64_t *maskYPtr = maskBuf + 8U;

    constexpr uint32_t offInitIdx16 = (offOutIdx + 2048U * sizeof(int32_t) + 511U) & ~511U;
    constexpr uint32_t offSelMask16 = (offInitIdx16 + kVecBytes + 511U) & ~511U;
    constexpr uint32_t offTrimA = offSelMask16 + 512U;
    constexpr uint32_t kTrimSlot = (kVecBytes + 511U) & ~511U;
    constexpr uint32_t kTrimOffX = 0U;
    constexpr uint32_t kTrimOffY = kTrimSlot;
    constexpr uint32_t kTrimOffZ = 2U * kTrimSlot;
    constexpr uint32_t kTrimOffMd = 3U * kTrimSlot + 256U;
    constexpr uint32_t kTrimOffIdx = 4U * kTrimSlot + 256U;
    constexpr uint32_t kTrimBankSize = (5U * kTrimSlot + 512U) & ~511U;
    constexpr uint32_t offTrimB = offTrimA + kTrimBankSize;
    constexpr uint32_t offMatFp16 = ((offTrimB + kTrimBankSize + 511U) & ~511U) + 256U;
    constexpr uint32_t offMatDx   = (offMatFp16 + 128U * 256U + 511U) & ~511U;
    constexpr uint32_t offMatDy   = offMatDx + 32U * 256U;
    constexpr uint32_t offMatDz   = offMatDy + 32U * 256U;
    constexpr uint32_t offBcastX  = offMatDz + 32U * 256U + ((kCount == 512U) ? 0U : 256U);
    constexpr uint32_t offBcastY  = offBcastX + 4096U;
    constexpr uint32_t offBcastZ  = offBcastY + 4096U;
    static_assert(offBcastZ + 4096U <= 192U * 1024U);
    constexpr uint32_t offMdBRun = (kCount == 512U) ? (131072U + 1024U + 4096U + 256U) : offMatFp16;
    if constexpr (kCount == 512U) {
        dyUb = reinterpret_cast<__ubuf__ half *>(offMatDx + 512U);
        dzUb = reinterpret_cast<__ubuf__ half *>(131072U + 1024U);
    } else if constexpr (kCount == 2048U) {
        dyUb = reinterpret_cast<__ubuf__ half *>(offMatDx + 512U);
        dzUb = reinterpret_cast<__ubuf__ half *>(offMatDy + 1024U);
    }

    __gm__ half *ptsGmPtr = reinterpret_cast<__gm__ half *>(points);
    __gm__ int32_t *idxGmPtr = reinterpret_cast<__gm__ int32_t *>(idx);

    {
        const uint64_t pts0 = static_cast<uint64_t>(blockIdx) * kCount * 3ULL;
        if constexpr (kCount == 2048U) {
            constexpr uint32_t kHalfRawB = kRawBytes / 2U;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                            reinterpret_cast<__gm__ void *>(ptsGmPtr + pts0),
                            0, 1, kHalfRawB / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + 3072U),
                            reinterpret_cast<__gm__ void *>(ptsGmPtr + pts0 + 3072ULL),
                            0, 1, kHalfRawB / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        } else {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                            reinterpret_cast<__gm__ void *>(ptsGmPtr + pts0),
                            0, 1, kRawBytes / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
    }
    uint32_t batchSize, npoint;
    if constexpr (kFixedK > 0U) {
        batchSize = blockIdx + 1U;
        npoint = kFixedK;
    } else {
        const auto *tilingPtr = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
        batchSize = tilingPtr->batch;
        npoint = tilingPtr->k;
    }
    bool initIdxDone = false;

    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
        if (b != blockIdx && npoint != 1U) {
            const uint64_t ptsOffset = static_cast<uint64_t>(b) * kCount * 3ULL;
            if constexpr (kCount == 2048U) {
                constexpr uint32_t kHalfRawB = kRawBytes / 2U;
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                                reinterpret_cast<__gm__ void *>(ptsGmPtr + ptsOffset),
                                0, 1, kHalfRawB / 32U, 0, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + 3072U),
                                reinterpret_cast<__gm__ void *>(ptsGmPtr + ptsOffset + 3072ULL),
                                0, 1, kHalfRawB / 32U, 0, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            } else {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                                reinterpret_cast<__gm__ void *>(ptsGmPtr + ptsOffset),
                                0, 1, kRawBytes / 32U, 0, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
        }
        if (__builtin_expect(npoint == 1U, false)) {
            if (b == blockIdx) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                if constexpr (kCount == 2048U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            outIdxPtr[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            const uint64_t idxOffset = static_cast<uint64_t>(b);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idxGmPtr + idxOffset),
                                      reinterpret_cast<__ubuf__ void *>(outIdxPtr),
                                      0, 1, 4U, 0, 0, 0, 0);
            if (b + blockDim < batchSize) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            continue;
        }

        if (b == blockIdx) {
            auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskBuf);
            set_mask_norm();
            if constexpr (kCount == 512U) {
                set_vector_mask(0ULL, 0x9249249249249249ULL);
                vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
                set_vector_mask(0ULL, 0x2492492492492492ULL);
                vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
                set_vector_mask(0ULL, 0x4924924924924924ULL);
                vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
                set_vector_mask(~0ULL, ~0ULL);
                half zh = static_cast<half>(0.0f);
                vector_dup(xUb + kCount, zh, 4, 1, 1, 8, 0);
                vector_dup(yUb + kCount, zh, 4, 1, 1, 8, 0);
                vector_dup(zUb + kCount, zh, 4, 1, 1, 8, 0);
                vector_dup(dxUb + kCount, zh, 12, 1, 1, 8, 0);
                vector_dup(dyUb + kCount, zh, 12, 1, 1, 8, 0);
                vector_dup(dzUb + kCount, zh, 12, 1, 1, 8, 0);
                vector_dup(mdUb + kCount, zh, 12, 1, 1, 8, 0);
                vector_dup(reinterpret_cast<__ubuf__ half *>(offMdBRun) + kCount, zh, 12, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
            } else {
                auto *seed32 = reinterpret_cast<__ubuf__ uint32_t *>(rwUb);
                set_vector_mask(0ULL, 0x0000000000249249ULL);
                vector_dup(seed32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
                set_vector_mask(0ULL, 0x0000000000492492ULL);
                vector_dup(seed32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
                set_vector_mask(0ULL, 0x0000000000924924ULL);
                vector_dup(seed32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                constexpr uint32_t kMaskReps = 5U;
                set_vector_mask(0ULL, (1ULL << 48U) - 1ULL);
                auto *seed16 = reinterpret_cast<__ubuf__ uint16_t *>(rwUb);
                vor(reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), seed16, seed16, kMaskReps, 1, 1, 1, 3, 0, 0);
                pipe_barrier(PIPE_V);
            }
            if constexpr (kCount >= 512U) {
                if (npoint >= 64U) {

                    auto *idx64 = reinterpret_cast<__ubuf__ uint64_t *>(offInitIdx16);
                    idx64[0] = 0x0003000200010000ULL;
                    idx64[1] = 0x0007000600050004ULL;
                    idx64[2] = 0x000B000A00090008ULL;
                    idx64[3] = 0x000F000E000D000CULL;
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    auto *idx16 = reinterpret_cast<__ubuf__ int16_t *>(offInitIdx16);
                    set_mask_count();
                    for (uint32_t cnt = 16U; cnt < kCount; cnt *= 2U) {
                        int16_t add = static_cast<int16_t>(cnt);
                        set_vector_mask(0ULL, cnt);
                        vadds(idx16 + cnt, idx16, add, 1, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    initIdxDone = true;
                }
            }
        }

        set_mask_count();
        if constexpr (kCount == 2048U) {
            set_vector_mask(0ULL, 3072U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskXPtr), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskYPtr), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskZPtr), 1, 1, 0, 8, 0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb + 1024U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 3072U),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskXPtr), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb + 1024U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 3072U),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskYPtr), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb + 1024U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 3072U),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskZPtr), 1, 1, 0, 8, 0);
            set_vector_mask(0ULL, kCount * 3U);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            set_vector_mask(0ULL, kCount * 3U);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskXPtr), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskYPtr), 1, 1, 0, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                      reinterpret_cast<__ubuf__ uint16_t *>(maskZPtr), 1, 1, 0, 8, 0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        half negPx0 = static_cast<half>(-static_cast<float>(rawPtr[0]));
        half negPy0 = static_cast<half>(-static_cast<float>(rawPtr[1]));
        half negPz0 = static_cast<half>(-static_cast<float>(rawPtr[2]));
        pipe_barrier(PIPE_V);
        half negOne = static_cast<half>(-1.0f);
        vmuls(rawPtr, rawPtr, negOne, 1, 1, 1, 8, 8);
        if constexpr (kCount == 512U || kCount == 2048U) {
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
        } else {
            set_vector_mask(0ULL, kCount);
        }

        uint32_t curIdx = 0U;
        uint32_t s = 0U;
        const uint32_t end = npoint - 1U;
        const uint32_t ck1 = (kCount == 2048U && npoint >= 64U) ? ((13U * npoint) / 32U)
                           : (kCount == 1024U && npoint >= 64U) ? ((24U * npoint) / 32U)
                           : (kCount == 512U  && npoint >= 64U) ? ((39U * npoint) / 64U)
                           : end;
        uint32_t limit = ck1;
        uint32_t lastWinVal = 0U;
        uint32_t mdCurOff = ((kCount >= 512U) && ((limit & 1U) == 0U)) ? offMdBRun : offMinDist;
        if constexpr (kCount == 512U || kCount == 2048U) {
            __ubuf__ half *md0 = reinterpret_cast<__ubuf__ half *>(mdCurOff);
            if constexpr (kCount == 512U) {
                vadds(dxUb, xUb, negPx0, 6, 1, 1, 8, 8);
                vadds(dyUb, yUb, negPy0, 5, 1, 1, 8, 8);
                vadds(dzUb, zUb, negPz0, 5, 1, 1, 8, 8);
                vmul(dxUb, dxUb, dxUb, 6, 1, 1, 1, 8, 8, 8);
                vmul(dyUb, dyUb, dyUb, 6, 1, 1, 1, 8, 8, 8);
                vmul(dzUb, dzUb, dzUb, 10, 1, 1, 1, 8, 8, 8);
                vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
                vadd(md0, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
                vcmax(rwUb, md0, 4, 1, 1, 8, Order_t::ONLY_INDEX);
            } else {
                vadds(dxUb, xUb, negPx0, 16, 1, 1, 8, 8);
                vadds(dyUb, yUb, negPy0, 16, 1, 1, 8, 8);
                vadds(dzUb, zUb, negPz0, 16, 1, 1, 8, 8);
                vmul(dxUb, dxUb, dxUb, 16, 1, 1, 1, 8, 8, 8);
                vmul(dyUb, dyUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
                vmul(dzUb, dzUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
                vadd(dxUb, dxUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
                vadd(md0, dxUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
                vcmax(rwUb, md0, 16, 1, 1, 8, Order_t::ONLY_INDEX);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outIdxPtr[0] = 0;
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const uint64_t mmc0 = static_cast<uint64_t>(get_max_min_cnt());
            lastWinVal = static_cast<uint32_t>(mmc0) & 0xFFFFU;
            s = 1U;
            if ((lastWinVal & 0x7FFFU) == 0U) {
                curIdx = 0U;
                limit = end;
            } else {
                curIdx = static_cast<uint32_t>(mmc0 >> 32U);
            }
        }
        for (;;) {
            if constexpr (kCount == 512U || kCount == 2048U) {
                if ((lastWinVal & 0x7FFFU) == 0U) {
                    break;
                }
            }
            #pragma unroll 1
            for (; s < limit; ++s) {
                __ubuf__ half *mdCurPtr = reinterpret_cast<__ubuf__ half *>(mdCurOff);
                const uint32_t base3 = curIdx * 3U;

                if constexpr (kCount == 512U) {
                    half negPx = rawPtr[base3];
                    half negPy = rawPtr[base3 + 1U];
                    half negPz = rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, 6, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, 5, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, 5, 1, 1, 8, 8);
                    vmul(dxUb, dxUb, dxUb, 6, 1, 1, 1, 8, 8, 8);
                    vmul(dyUb, dyUb, dyUb, 6, 1, 1, 1, 8, 8, 8);
                    vmul(dzUb, dzUb, dzUb, 10, 1, 1, 1, 8, 8, 8);
                    vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
                    vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
                    const uint32_t nextOff = mdCurOff ^ offMinDist ^ offMdBRun;
                    __ubuf__ half *mdNextPtr = reinterpret_cast<__ubuf__ half *>(nextOff);
                    vmin(mdNextPtr, mdCurPtr, distUb, 13, 1, 1, 1, 8, 8, 8);
                    mdCurOff = nextOff;
                    vcmax(rwUb, mdNextPtr, 4, 1, 1, 8, Order_t::ONLY_INDEX);
                } else if constexpr (kCount == 2048U) {
                    half negPx = rawPtr[base3];
                    half negPy = rawPtr[base3 + 1U];
                    half negPz = rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, 16, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, 16, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, 16, 1, 1, 8, 8);
                    vmul(dxUb, dxUb, dxUb, 16, 1, 1, 1, 8, 8, 8);
                    vmul(dyUb, dyUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
                    vmul(dzUb, dzUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
                    vadd(dxUb, dxUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
                    vadd(distUb, dxUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
                    const uint32_t nextOff = mdCurOff ^ offMinDist ^ offMdBRun;
                    __ubuf__ half *mdNextPtr = reinterpret_cast<__ubuf__ half *>(nextOff);
                    vmin(mdNextPtr, mdCurPtr, distUb, 16, 1, 1, 1, 8, 8, 8);
                    mdCurOff = nextOff;
                    vcmax(rwUb, mdNextPtr, 16, 1, 1, 8, Order_t::ONLY_INDEX);
                } else {
                    __ubuf__ half *distDst = (s == 0U) ? mdCurPtr : distUb;
                    half negPx = (s == 0U) ? negPx0 : rawPtr[base3];
                    half negPy = (s == 0U) ? negPy0 : rawPtr[base3 + 1U];
                    half negPz = (s == 0U) ? negPz0 : rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, 1, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, 1, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, 1, 1, 1, 8, 8);
                    if constexpr (kRepMode < 8U) {
                        pipe_barrier(PIPE_V);
                    }
                    if constexpr (kRepMode == 8U) {
                        vmul(dxUb, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                        vmul(dyUb, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                        vmul(dzUb, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                        vadd(dxUb, dxUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vadd(distDst, dxUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    } else {
                        vmul(distDst, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                        if constexpr (kRepMode < 8U) { pipe_barrier(PIPE_V); }
                        vmla(distDst, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                        if constexpr (kRepMode < 8U) { pipe_barrier(PIPE_V); }
                        vmla(distDst, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                        if constexpr (kRepMode < 8U) { pipe_barrier(PIPE_V); }
                    }
                    if (s > 0U) {
                        vmin(mdCurPtr, mdCurPtr, distUb, 1, 1, 1, 1, 8, 8, 8);
                        if constexpr (kRepMode <= 8U) { pipe_barrier(PIPE_V); }
                    }
                    vcmax(rwUb, mdCurPtr, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                outIdxPtr[s] = static_cast<int32_t>(curIdx);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                if ((lastWinVal & 0x7FFFU) == 0U) {
                    curIdx = 0U;
                    ++s;
                    limit = end;
                    break;
                }
                curIdx = static_cast<uint32_t>(mmc >> 32U);
            }
            if constexpr (kCount < 512U) {
                break;
            } else {
            if (s < limit || limit == end || (lastWinVal & 0x7FFFU) == 0U || lastWinVal >= 0x7C00U) {
                break;
            }
            if constexpr (kCount == 512U || kCount == 2048U) {
                set_mask_count();
                set_vector_mask(0ULL, kCount);
            }
            if (mdCurOff != offMinDist) {
                auto *src16 = reinterpret_cast<__ubuf__ uint16_t *>(mdCurOff);
                vor(reinterpret_cast<__ubuf__ uint16_t *>(offMinDist), src16, src16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                mdCurOff = offMinDist;
            }

            if (!initIdxDone) {
                auto *idx16 = reinterpret_cast<__ubuf__ int16_t *>(offInitIdx16);
                for (uint32_t i = 0U; i < 16U; ++i) {
                    idx16[i] = static_cast<int16_t>(i);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                set_mask_count();
                for (uint32_t cnt = 16U; cnt < kCount; cnt *= 2U) {
                    int16_t add = static_cast<int16_t>(cnt);
                    set_vector_mask(0ULL, cnt);
                    vadds(idx16 + cnt, idx16, add, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                initIdxDone = true;
            }
            const uint32_t ck2 = (19U * npoint) / 32U;
            const uint32_t ck3 = (25U * npoint) / 32U;
            const uint32_t firstCompactStep = s;
            uint32_t activeBase = 0U;
            uint32_t activeN = kCount;
            uint32_t cutBits = 0U;
            bool trimFinished = false;
            bool needReplay = false;
            constexpr uint32_t kNumStages = (kCount == 2048U) ? 3U : 1U;
            for (uint32_t stage = 0U; stage < kNumStages; ++stage) {
                const float scale = (kCount == 2048U) ? ((stage == 0U) ? 0.39f : (stage == 1U) ? 0.54f : 0.76f)
                                  : (kCount == 1024U) ? 0.70f : 0.565f;
                const uint32_t stageLimit = (kCount == 2048U && stage == 0U && ck2 > s && ck2 < end) ? ck2
                                          : (kCount == 2048U && stage == 1U && ck3 > s && ck3 < end) ? ck3
                                          : end;
                const uint16_t w16 = static_cast<uint16_t>(lastWinVal);
                const float wf = static_cast<float>(__builtin_bit_cast(half, w16));
                const half cutH = static_cast<half>(wf * scale);
                const uint32_t newCutBits = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, cutH));
                if (newCutBits > cutBits && newCutBits >= 0x0400U && newCutBits < 0x7C00U) {
                    const uint32_t dstBase = (activeBase == offTrimA) ? offTrimB : offTrimA;
                    const uint32_t cmpCount = (activeN + 127U) & ~127U;
                    auto *srcMd = (activeBase == 0U) ? mdUb : reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffMd);
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    AscendC::CompareScalarCompute(reinterpret_cast<__ubuf__ uint8_t *>(offSelMask16),
                                                  srcMd, cutH, AscendC::CMPMODE::GE, cmpCount);
                    pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0ULL, activeN);
                    auto *cmask16 = reinterpret_cast<__ubuf__ uint16_t *>(offSelMask16);
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffMd),
                              reinterpret_cast<__ubuf__ uint16_t *>(srcMd), cmask16, 1, 1, 0, 8, 0);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    const uint32_t kept = static_cast<uint32_t>(get_rsvd_cnt());
                    const bool wantMat = (kept > 0U && kept <= 128U && (end - s) >= 16U);
                    if (kept > 0U && ((kCount == 2048U && kept + 64U <= activeN) || wantMat)) {
                        auto *srcX = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(xUb) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffX);
                        auto *srcY = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(yUb) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffY);
                        auto *srcZ = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(zUb) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffZ);
                        auto *srcI = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(offInitIdx16) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffIdx);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffX), srcX, cmask16, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffY), srcY, cmask16, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffZ), srcZ, cmask16, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffIdx), srcI, cmask16, 1, 1, 0, 8, 0);
                        pipe_barrier(PIPE_V);
                        activeBase = dstBase;
                        activeN = kept;
                        cutBits = newCutBits;
                    }
                }
                if (activeBase == 0U) {
                    set_vector_mask(0ULL, kCount);
                    break;
                }
                set_vector_mask(0ULL, activeN);
                auto *tX = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffX);
                auto *tY = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffY);
                auto *tZ = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffZ);
                auto *tMd = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffMd);
                auto *tIdx = reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffIdx);

                if (activeN <= 128U && (end - s) >= 16U) {

                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    auto *xb = reinterpret_cast<__ubuf__ half *>(offBcastX);
                    auto *yb = reinterpret_cast<__ubuf__ half *>(offBcastY);
                    auto *zb = reinterpret_cast<__ubuf__ half *>(offBcastZ);
                    if (activeN < 128U) {
                        const uint64_t loM = (activeN < 64U) ? (~0ULL << activeN) : 0ULL;
                        const uint64_t hiM = (activeN < 64U) ? ~0ULL : (~0ULL << (activeN - 64U));
                        set_vector_mask(hiM, loM);
                        half zh = static_cast<half>(0.0f);
                        vector_dup(tX, zh, 1, 1, 1, 8, 0);
                        vector_dup(tY, zh, 1, 1, 1, 8, 0);
                        vector_dup(tZ, zh, 1, 1, 1, 8, 0);
                        set_vector_mask(~0ULL, ~0ULL);
                        pipe_barrier(PIPE_V);
                    }
                    const uint32_t bRep = (activeN + 7U) / 8U;
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(xb), reinterpret_cast<__ubuf__ uint16_t *>(tX), 1, 8, bRep);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb), reinterpret_cast<__ubuf__ uint16_t *>(tY), 1, 8, bRep);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(zb), reinterpret_cast<__ubuf__ uint16_t *>(tZ), 1, 8, bRep);
                    pipe_barrier(PIPE_V);

                    auto *matBase = reinterpret_cast<__ubuf__ half *>(offMatFp16);
                    auto *matDx = reinterpret_cast<__ubuf__ half *>(offMatDx);
                    auto *matDy = reinterpret_cast<__ubuf__ half *>(offMatDy);
                    auto *matDz = reinterpret_cast<__ubuf__ half *>(offMatDz);
                    for (uint32_t first = 0U; first < activeN; first += 32U) {
                        const uint32_t rows = (first + 32U <= activeN) ? 32U : (activeN - first);
                        const uint32_t bStart = first * 16U;
                        auto *d = matBase + first * 128U;
                        vsub(matDx, tX, xb + bStart, rows, 1, 1, 0, 8, 0, 1);
                        vsub(matDy, tY, yb + bStart, rows, 1, 1, 0, 8, 0, 1);
                        vsub(matDz, tZ, zb + bStart, rows, 1, 1, 0, 8, 0, 1);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                        vmul(d, matDx, matDx, rows, 1, 1, 1, 8, 8, 8);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                        vmla(d, matDy, matDy, rows, 1, 1, 1, 8, 8, 8);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                        vmla(d, matDz, matDz, rows, 1, 1, 1, 8, 8, 8);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                    }
                    pipe_barrier(PIPE_V);

                    auto *tMd16 = reinterpret_cast<__ubuf__ uint16_t *>(tMd);
                    vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatDx), tMd16, tMd16, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (activeN < 128U) {
                        const uint64_t loM = (activeN < 64U) ? (~0ULL << activeN) : 0ULL;
                        const uint64_t hiM = (activeN < 64U) ? ~0ULL : (~0ULL << (activeN - 64U));
                        set_vector_mask(hiM, loM);
                        half zh = static_cast<half>(0.0f);
                        vector_dup(reinterpret_cast<__ubuf__ half *>(offMatDx), zh, 1, 1, 1, 8, 0);
                        set_vector_mask(~0ULL, ~0ULL);
                        pipe_barrier(PIPE_V);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    uint32_t row = 0U, hi = activeN;
                    while (row < hi) {
                        uint32_t mid = (row + hi) >> 1U;
                        if (static_cast<uint32_t>(tIdx[mid]) < curIdx) row = mid + 1U;
                        else hi = mid;
                    }

                    auto *matMdA = reinterpret_cast<__ubuf__ half *>(offMatDx);
                    auto *matMdB = reinterpret_cast<__ubuf__ half *>(offMatDy);
                    auto *matOut = outIdxPtr + s;
                    const auto *matOutEnd = outIdxPtr + end;
                    uint64_t matMmc = 0ULL;
                    #pragma unroll 1
                    while (matOut + 1 < matOutEnd) {
                        vmin(matMdB, matMdA, matBase + row * 128U, 13, 1, 1, 1, 8, 8, 8);
                        vcmax(rwUb, matMdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        *matOut++ = static_cast<int32_t>(tIdx[row]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        matMmc = static_cast<uint64_t>(get_max_min_cnt());
                        row = static_cast<uint32_t>(matMmc >> 32U);

                        vmin(matMdA, matMdB, matBase + row * 128U, 13, 1, 1, 1, 8, 8, 8);
                        vcmax(rwUb, matMdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        *matOut++ = static_cast<int32_t>(tIdx[row]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        matMmc = static_cast<uint64_t>(get_max_min_cnt());
                        row = static_cast<uint32_t>(matMmc >> 32U);
                    }
                    if (matOut != matOutEnd) {
                        vmin(matMdB, matMdA, matBase + row * 128U, 13, 1, 1, 1, 8, 8, 8);
                        vcmax(rwUb, matMdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        *matOut++ = static_cast<int32_t>(tIdx[row]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        matMmc = static_cast<uint64_t>(get_max_min_cnt());
                        row = static_cast<uint32_t>(matMmc >> 32U);
                    }
                    set_mask_count();
                    set_vector_mask(0ULL, activeN);
                    lastWinVal = static_cast<uint32_t>(matMmc) & 0xFFFFU;
                    if (lastWinVal < cutBits || lastWinVal >= 0x7C00U) {
                        s = firstCompactStep;

                        needReplay = true;

                    } else {
                        s = end;
                        curIdx = static_cast<uint32_t>(tIdx[row]);
                        trimFinished = true;
                    }
                    break;
                }
                if constexpr (kCount == 2048U) {
                    if (activeN <= 1024U) {

                        set_mask_norm();
                        set_vector_mask(~0ULL, ~0ULL);
                        const uint8_t trimReps = static_cast<uint8_t>((activeN + 127U) >> 7U);
                        const uint32_t tMdOffA = activeBase + kTrimOffMd;
                        const uint32_t tMdOffB = offMatFp16;
                        auto *dyUb1 = reinterpret_cast<__ubuf__ half *>(offMatDx);
                        auto *dzUb1 = reinterpret_cast<__ubuf__ half *>(offMatDy + 512U);
                        {
                            half zh = static_cast<half>(0.0f);
                            const uint32_t tailStart = activeN & ~127U;
                            const uint8_t tailReps = static_cast<uint8_t>(13U - 1U - (tailStart >> 7U));
                            if (tailReps > 0U) vector_dup(tMd + tailStart + 128U, zh, tailReps, 1, 1, 8, 0);
                            vector_dup(reinterpret_cast<__ubuf__ half *>(tMdOffB), zh, 13, 1, 1, 8, 0);
                            vector_dup(dxUb + 1024U, zh, 7, 1, 1, 8, 0);
                            vector_dup(dyUb1 + 1024U, zh, 7, 1, 1, 8, 0);
                            vector_dup(dzUb1 + 1024U, zh, 7, 1, 1, 8, 0);
                            const uint32_t rem = activeN & 127U;
                            if (rem != 0U) {
                                const uint64_t loM = (rem < 64U) ? (~0ULL << rem) : 0ULL;
                                const uint64_t hiM = (rem < 64U) ? ~0ULL : (~0ULL << (rem - 64U));
                                set_vector_mask(hiM, loM);
                                vector_dup(tMd + tailStart, zh, 1, 1, 1, 8, 0);
                                vector_dup(tX + tailStart, zh, 1, 1, 1, 8, 0);
                                vector_dup(tY + tailStart, zh, 1, 1, 1, 8, 0);
                                vector_dup(tZ + tailStart, zh, 1, 1, 1, 8, 0);
                                set_vector_mask(~0ULL, ~0ULL);
                            }
                            if (trimReps < 8U) {
                                const uint8_t zCoordReps = static_cast<uint8_t>(8U - trimReps);
                                vector_dup(tX + trimReps * 128U, zh, zCoordReps, 1, 1, 8, 0);
                                vector_dup(tY + trimReps * 128U, zh, zCoordReps, 1, 1, 8, 0);
                                vector_dup(tZ + trimReps * 128U, zh, zCoordReps, 1, 1, 8, 0);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        const uint8_t rA = (trimReps <= 6U) ? 6U : 8U;
                        const uint8_t rB = (trimReps <= 4U) ? 5U : rA;
                        const uint8_t rZ = (trimReps <= 6U) ? 10U : 8U;
                        uint32_t curTMd = tMdOffA;
                        #pragma unroll 1
                        for (; s < stageLimit; ++s) {
                            const uint32_t base3 = curIdx * 3U;
                            half negPx = rawPtr[base3];
                            half negPy = rawPtr[base3 + 1U];
                            half negPz = rawPtr[base3 + 2U];
                            vadds(dxUb, tX, negPx, rA, 1, 1, 8, 8);
                            vadds(dyUb1, tY, negPy, rB, 1, 1, 8, 8);
                            vadds(dzUb1, tZ, negPz, rB, 1, 1, 8, 8);
                            vmul(dxUb, dxUb, dxUb, rA, 1, 1, 1, 8, 8, 8);
                            vmul(dyUb1, dyUb1, dyUb1, rA, 1, 1, 1, 8, 8, 8);
                            vmul(dzUb1, dzUb1, dzUb1, rZ, 1, 1, 1, 8, 8, 8);
                            vadd(dxUb, dxUb, dyUb1, 15, 1, 1, 1, 8, 8, 8);
                            vadd(distUb, dxUb, dzUb1, 15, 1, 1, 1, 8, 8, 8);
                            const uint32_t nextTMd = curTMd ^ tMdOffA ^ tMdOffB;
                            vmin(reinterpret_cast<__ubuf__ half *>(nextTMd), reinterpret_cast<__ubuf__ half *>(curTMd),
                                 distUb, 13, 1, 1, 1, 8, 8, 8);
                            curTMd = nextTMd;
                            vcmax(rwUb, reinterpret_cast<__ubuf__ half *>(curTMd), trimReps, 1, 1, 8, Order_t::ONLY_INDEX);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            outIdxPtr[s] = static_cast<int32_t>(curIdx);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                            lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                            if (lastWinVal < cutBits || lastWinVal >= 0x7C00U) {
                                needReplay = true;
                                break;
                            }
                            curIdx = static_cast<uint32_t>(tIdx[static_cast<uint32_t>(mmc >> 32U)]);
                        }
                        if (!needReplay && curTMd != tMdOffA) {
                            auto *srcM16 = reinterpret_cast<__ubuf__ uint16_t *>(curTMd);
                            vor(reinterpret_cast<__ubuf__ uint16_t *>(tMdOffA), srcM16, srcM16, trimReps, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                        set_mask_count();
                        set_vector_mask(0ULL, activeN);
                    } else {
                        for (; s < stageLimit; ++s) {
                            const uint32_t base3 = curIdx * 3U;
                            half negPx = rawPtr[base3];
                            half negPy = rawPtr[base3 + 1U];
                            half negPz = rawPtr[base3 + 2U];
                            vadds(dxUb, tX, negPx, 1, 1, 1, 8, 8);
                            vadds(dyUb, tY, negPy, 1, 1, 1, 8, 8);
                            vadds(dzUb, tZ, negPz, 1, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                            vmul(distUb, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            vmla(distUb, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            vmla(distUb, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            vmin(tMd, tMd, distUb, 1, 1, 1, 1, 8, 8, 8);
                            pipe_barrier(PIPE_V);
                            vcmax(rwUb, tMd, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            outIdxPtr[s] = static_cast<int32_t>(curIdx);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                            lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                            if (lastWinVal < cutBits || lastWinVal >= 0x7C00U) {
                                needReplay = true;
                                break;
                            }
                            curIdx = static_cast<uint32_t>(tIdx[static_cast<uint32_t>(mmc >> 32U)]);
                        }
                    }
                } else {
                    for (; s < stageLimit; ++s) {
                        const uint32_t base3 = curIdx * 3U;
                        half negPx = rawPtr[base3];
                        half negPy = rawPtr[base3 + 1U];
                        half negPz = rawPtr[base3 + 2U];
                        vadds(dxUb, tX, negPx, 1, 1, 1, 8, 8);
                        vadds(dyUb, tY, negPy, 1, 1, 1, 8, 8);
                        vadds(dzUb, tZ, negPz, 1, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                        vmul(distUb, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vmla(distUb, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vmla(distUb, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vmin(tMd, tMd, distUb, 1, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                        vcmax(rwUb, tMd, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        outIdxPtr[s] = static_cast<int32_t>(curIdx);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                        lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                        if (lastWinVal < cutBits || lastWinVal >= 0x7C00U) {
                            needReplay = true;
                            break;
                        }
                        curIdx = static_cast<uint32_t>(tIdx[static_cast<uint32_t>(mmc >> 32U)]);
                    }
                }
                if (needReplay) {
                    break;
                }
                if (stageLimit == end) {
                    trimFinished = true;
                    break;
                }
            }
            if (trimFinished) {
                break;
            }
            set_vector_mask(0ULL, kCount);
            if (needReplay) {
                for (uint32_t i = firstCompactStep; i <= s; ++i) {
                    const uint32_t ridx = static_cast<uint32_t>(outIdxPtr[i]);
                    const uint32_t base3 = ridx * 3U;
                    half negPx = rawPtr[base3];
                    half negPy = rawPtr[base3 + 1U];
                    half negPz = rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, 1, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, 1, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmul(distUb, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmla(distUb, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmla(distUb, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmin(mdUb, mdUb, distUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                vcmax(rwUb, mdUb, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                ++s;
                if ((lastWinVal & 0x7FFFU) == 0U) {
                    curIdx = 0U;
                    break;
                }
                curIdx = static_cast<uint32_t>(mmc >> 32U);
            }
            if constexpr (kCount == 512U || kCount == 2048U) {
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
            }
            limit = end;
            }
        }
        outIdxPtr[s++] = static_cast<int32_t>(curIdx);
        for (; s < npoint; ++s) {
            outIdxPtr[s] = 0;
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint64_t idxOffset = static_cast<uint64_t>(b) * npoint;
        const uint32_t idxBytes = npoint * sizeof(int32_t);
        if (((idxOffset * sizeof(int32_t)) & 31ULL) == 0ULL && (idxBytes & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idxGmPtr + idxOffset),
                            reinterpret_cast<__ubuf__ void *>(outIdxPtr),
                            0, 1, idxBytes / 32U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idxGmPtr + idxOffset),
                                      reinterpret_cast<__ubuf__ void *>(outIdxPtr),
                                      0, 1, idxBytes, 0, 0, 0, 0);
        }

        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }
    }
}

template <uint32_t kCount, uint32_t kFixedK = 0U>
__aicore__ inline void RunK16(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t blockDim = (kFixedK > 0U) ? 1U : AscendC::GetBlockNum();
    constexpr uint32_t kRepMode = kCount / 128U;
    constexpr uint32_t kVecBytes = kCount * sizeof(half);
    constexpr uint32_t kRawBytes = 3U * kVecBytes;
    constexpr uint32_t kMaskU64Words = 3U * kCount / 64U;
    constexpr uint32_t kMaskBytes = (kMaskU64Words + 16U) * sizeof(uint64_t);

    constexpr uint32_t kAligned512 = (kVecBytes + 511U) / 512U * 512U;
    constexpr uint32_t kStride = (kCount == 512U) ? 4096U : (kAligned512 + (kRepMode == 16U ? 1024U : 0U));
    constexpr uint32_t offBg0 = 512U;
    constexpr uint32_t offBg1 = offBg0 + 4U * kStride + 256U;
    constexpr uint32_t offX = offBg0;
    constexpr uint32_t offY = offBg0 + kStride;
    constexpr uint32_t offZ = offBg0 + 2U * kStride;
    constexpr uint32_t offDist = offBg0 + 3U * kStride;
    constexpr uint32_t offDx = offBg1;
    constexpr uint32_t offDy = (kCount == 2048U) ? (65536U + 512U) : 65536U;
    constexpr uint32_t offDz = (kCount == 2048U) ? (131072U + 512U) : (131072U + 1024U);
    constexpr uint32_t offMinDist = offBg1 + 3U * kStride;
    constexpr uint32_t offMdB512 = 65536U + 4096U + 256U;
    constexpr uint32_t offReduceWork = (offBg1 + 4U * kStride + 511U) & ~511U;
    constexpr uint32_t offRaw = offReduceWork + 512U;
    constexpr uint32_t offMask = offRaw + kRawBytes;
    constexpr uint32_t offOutIdx = (offMask + kMaskBytes + 31U) & ~31U;

    auto *xUb = reinterpret_cast<__ubuf__ half *>(offX);
    auto *yUb = reinterpret_cast<__ubuf__ half *>(offY);
    auto *zUb = reinterpret_cast<__ubuf__ half *>(offZ);
    auto *distUb = reinterpret_cast<__ubuf__ half *>(offDist);
    auto *dxUb = reinterpret_cast<__ubuf__ half *>(offDx);
    auto *dyUb = reinterpret_cast<__ubuf__ half *>(offDy);
    auto *dzUb = reinterpret_cast<__ubuf__ half *>(offDz);
    auto *mdUb = reinterpret_cast<__ubuf__ half *>(offMinDist);
    auto *rwUb = reinterpret_cast<__ubuf__ half *>(offReduceWork);
    auto *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    auto *outIdxPtr = reinterpret_cast<__ubuf__ volatile int32_t *>(offOutIdx);
    auto *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);

    if constexpr (kCount == 2048U) {
        constexpr uint32_t kHalfRawB = kRawBytes / 2U;
        const auto *pts0 = reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(blockIdx) * kCount * 3ULL;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr), reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(pts0)), 0, 1, kHalfRawB / 32U, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + 3072U), reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(pts0 + 3072ULL)), 0, 1, kHalfRawB / 32U, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    } else {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                        reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(blockIdx) * kCount * 3ULL),
                        0, 1, kRawBytes / 32U, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    }

    {
        auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskBuf);
        set_mask_norm();
        if constexpr (kCount == 512U) {
            set_vector_mask(0ULL, 0x9249249249249249ULL);
            vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0x2492492492492492ULL);
            vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0x4924924924924924ULL);
            vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
            set_vector_mask(~0ULL, ~0ULL);
            half zh = static_cast<half>(0.0f);
            vector_dup(xUb + kCount, zh, 4, 1, 1, 8, 0);
            vector_dup(yUb + kCount, zh, 4, 1, 1, 8, 0);
            vector_dup(zUb + kCount, zh, 4, 1, 1, 8, 0);
            vector_dup(dxUb + kCount, zh, 12, 1, 1, 8, 0);
            vector_dup(dyUb + kCount, zh, 12, 1, 1, 8, 0);
            vector_dup(dzUb + kCount, zh, 12, 1, 1, 8, 0);
            vector_dup(mdUb + kCount, zh, 12, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ half *>(offMdB512) + kCount, zh, 12, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        } else {
            auto *seed32 = reinterpret_cast<__ubuf__ uint32_t *>(rwUb);
            set_vector_mask(0ULL, 0x0000000000249249ULL);
            vector_dup(seed32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0x0000000000492492ULL);
            vector_dup(seed32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0x0000000000924924ULL);
            vector_dup(seed32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
            constexpr uint32_t kMaskReps = 5U;
            set_vector_mask(0ULL, (1ULL << 48U) - 1ULL);
            auto *seed16 = reinterpret_cast<__ubuf__ uint16_t *>(rwUb);
            vor(reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), seed16, seed16, kMaskReps, 1, 1, 1, 3, 0, 0);
            pipe_barrier(PIPE_V);
        }
    }
    uint32_t batchSize, npoint;
    if constexpr (kFixedK > 0U) {
        batchSize = blockIdx + 1U;
        npoint = kFixedK;
    } else {
        const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
        batchSize = tp->batch;
        npoint = tp->k;
    }

    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
    if (b != blockIdx && npoint != 1U) {
        if constexpr (kCount == 2048U) {
            constexpr uint32_t kHalfRawB = kRawBytes / 2U;
            const auto *ptsB = reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(b) * kCount * 3ULL;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr), reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(ptsB)), 0, 1, kHalfRawB / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + 3072U), reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(ptsB + 3072ULL)), 0, 1, kHalfRawB / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        } else {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(b) * kCount * 3ULL),
                            0, 1, kRawBytes / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
    }
    if (__builtin_expect(npoint == 1U, false)) {
        if (b == blockIdx) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (kCount == 2048U) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        outIdxPtr[0] = 0;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b)),
                                  reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
        if (b + blockDim < batchSize) { AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
        continue;
    }

    set_mask_count();
    if constexpr (kCount == 2048U) {
        set_vector_mask(0ULL, 3072U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb + 1024U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 3072U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb + 1024U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 3072U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb + 1024U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 3072U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
        set_vector_mask(0ULL, kCount * 3U);
    } else {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        set_vector_mask(0ULL, kCount * 3U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    half negPx0 = static_cast<half>(-static_cast<float>(rawPtr[0]));
    half negPy0 = static_cast<half>(-static_cast<float>(rawPtr[1]));
    half negPz0 = static_cast<half>(-static_cast<float>(rawPtr[2]));
    pipe_barrier(PIPE_V);
    half negOne = static_cast<half>(-1.0f);
    vmuls(rawPtr, rawPtr, negOne, 1, 1, 1, 8, 8);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);

    if constexpr (kCount == 512U) {
        vadds(dxUb, xUb, negPx0, 6, 1, 1, 8, 8);
        vadds(dyUb, yUb, negPy0, 5, 1, 1, 8, 8);
        vadds(dzUb, zUb, negPz0, 5, 1, 1, 8, 8);
        vmul(dxUb, dxUb, dxUb, 6, 1, 1, 1, 8, 8, 8);
        vmul(dyUb, dyUb, dyUb, 6, 1, 1, 1, 8, 8, 8);
        vmul(dzUb, dzUb, dzUb, 10, 1, 1, 1, 8, 8, 8);
        vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
        vadd(mdUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
        vcmax(rwUb, mdUb, 4, 1, 1, 8, Order_t::ONLY_INDEX);
    } else {
        vadds(dxUb, xUb, negPx0, 16, 1, 1, 8, 8);
        vadds(dyUb, yUb, negPy0, 16, 1, 1, 8, 8);
        vadds(dzUb, zUb, negPz0, 16, 1, 1, 8, 8);
        vmul(dxUb, dxUb, dxUb, 16, 1, 1, 1, 8, 8, 8);
        vmul(dyUb, dyUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
        vmul(dzUb, dzUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
        vadd(dxUb, dxUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
        vadd(mdUb, dxUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
        vcmax(rwUb, mdUb, 16, 1, 1, 8, Order_t::ONLY_INDEX);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    outIdxPtr[0] = 0;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
    uint32_t s = 1U;
    #pragma unroll 1
    for (; s < npoint - 1U && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U; ++s) {
        const uint32_t curIdx = static_cast<uint32_t>(mmc >> 32U);
        const uint32_t base3 = curIdx * 3U;
        half negPx = rawPtr[base3];
        half negPy = rawPtr[base3 + 1U];
        half negPz = rawPtr[base3 + 2U];
        if constexpr (kCount == 512U) {
            auto *mdNext = (s & 1U) ? reinterpret_cast<__ubuf__ half *>(offMdB512) : mdUb;
            auto *mdCur  = (s & 1U) ? mdUb : reinterpret_cast<__ubuf__ half *>(offMdB512);
            vadds(dxUb, xUb, negPx, 6, 1, 1, 8, 8);
            vadds(dyUb, yUb, negPy, 5, 1, 1, 8, 8);
            vadds(dzUb, zUb, negPz, 5, 1, 1, 8, 8);
            vmul(dxUb, dxUb, dxUb, 6, 1, 1, 1, 8, 8, 8);
            vmul(dyUb, dyUb, dyUb, 6, 1, 1, 1, 8, 8, 8);
            vmul(dzUb, dzUb, dzUb, 10, 1, 1, 1, 8, 8, 8);
            vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
            vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
            vmin(mdNext, mdCur, distUb, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdNext, 4, 1, 1, 8, Order_t::ONLY_INDEX);
        } else {
            constexpr uint32_t offMdB16 = 131072U + 1024U + kStride + 256U;
            auto *mdNext = (s & 1U) ? reinterpret_cast<__ubuf__ half *>(offMdB16) : mdUb;
            auto *mdCur  = (s & 1U) ? mdUb : reinterpret_cast<__ubuf__ half *>(offMdB16);
            vadds(dxUb, xUb, negPx, 16, 1, 1, 8, 8);
            vadds(dyUb, yUb, negPy, 16, 1, 1, 8, 8);
            vadds(dzUb, zUb, negPz, 16, 1, 1, 8, 8);
            vmul(dxUb, dxUb, dxUb, 16, 1, 1, 1, 8, 8, 8);
            vmul(dyUb, dyUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
            vmul(dzUb, dzUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
            vadd(dxUb, dxUb, dyUb, 16, 1, 1, 1, 8, 8, 8);
            vadd(distUb, dxUb, dzUb, 16, 1, 1, 1, 8, 8, 8);
            vmin(mdNext, mdCur, distUb, 16, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdNext, 16, 1, 1, 8, Order_t::ONLY_INDEX);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        outIdxPtr[s] = static_cast<int32_t>(curIdx);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
    }
    if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
        outIdxPtr[s++] = static_cast<int32_t>(mmc >> 32U);
    }
    for (; s < npoint; ++s) {
        outIdxPtr[s] = 0;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    if constexpr (kFixedK > 0U && ((kFixedK * sizeof(int32_t)) & 31U) == 0U) {
        auto *idxGm = reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b) * kFixedK);
        copy_ubuf_to_gm(idxGm, reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, (kFixedK * sizeof(int32_t)) >> 5U, 0, 0);
        break;
    } else {
        const uint32_t outB = npoint * sizeof(int32_t);
        auto *idxGm = reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b) * npoint);
        if ((outB & 31U) == 0U && ((static_cast<uint64_t>(b) * outB) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(idxGm, reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(idxGm, reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
    }
}

template <uint32_t kCount, uint32_t kFixedK = 0U>
__aicore__ inline void Run1024Fast(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t blockDim = (kFixedK > 0U) ? 1U : AscendC::GetBlockNum();

    constexpr uint32_t kRepMode = (kCount <= 128U) ? 1U : (kCount / 128U);
    constexpr uint32_t kVecBytes = kCount * sizeof(half);
    constexpr uint32_t kRawBytes = 3U * kVecBytes;
    constexpr uint32_t kMaskU64Words = 3U * kCount / 64U;
    constexpr uint32_t kMaskBytes = (kCount == 64U ? 12U : (kMaskU64Words + 16U)) * sizeof(uint64_t);

    constexpr uint32_t kAligned512 = (kVecBytes + 511U) / 512U * 512U;
    constexpr uint32_t kStride = (kRepMode == 8U) ? 4096U : (kAligned512 + (kRepMode == 16U ? 1024U : 0U));
    constexpr uint32_t offBg0 = 512U;
    constexpr uint32_t offBg1 = offBg0 + 4U * kStride + 256U;
    constexpr uint32_t offX = offBg0;
    constexpr uint32_t offY = offBg0 + kStride;
    constexpr uint32_t offZ = offBg0 + 2U * kStride;
    constexpr uint32_t offDist = offBg0 + 3U * kStride;
    constexpr uint32_t offDx = offBg1;
    constexpr uint32_t offDyBase = offBg1 + kStride;
    constexpr uint32_t offDzBase = offBg1 + 2U * kStride;
    constexpr uint32_t offMinDist = offBg1 + 3U * kStride;
    constexpr uint32_t offVectorEnd = offBg1 + 4U * kStride;
    constexpr uint32_t offReduceWork = (offVectorEnd + 511U) & ~511U;
    constexpr uint32_t offRaw = offReduceWork + 512U;
    constexpr uint32_t offMask = offRaw + kRawBytes;
    constexpr uint32_t offOutIdx = (offMask + kMaskBytes + 31U) & ~31U;

    constexpr uint32_t offInitIdx16 = (offOutIdx + 2048U * sizeof(int32_t) + 511U) & ~511U;
    constexpr uint32_t offSelMask16 = (offInitIdx16 + kVecBytes + 511U) & ~511U;
    constexpr uint32_t offTrimA = offSelMask16 + 512U;
    constexpr uint32_t kTrimSlot = (kVecBytes + 511U) & ~511U;
    constexpr uint32_t kTrimOffX = 0U;
    constexpr uint32_t kTrimOffY = kTrimSlot;
    constexpr uint32_t kTrimOffZ = 2U * kTrimSlot;
    constexpr uint32_t kTrimOffMd = 3U * kTrimSlot + 256U;
    constexpr uint32_t kTrimOffIdx = 4U * kTrimSlot + 256U;
    constexpr uint32_t kTrimBankSize = (5U * kTrimSlot + 512U) & ~511U;
    constexpr uint32_t offTrimB = offTrimA + kTrimBankSize;
    constexpr uint32_t offMatFp16 = ((offTrimB + kTrimBankSize + 511U) & ~511U) + 256U;
    constexpr uint32_t offMatDx   = (offMatFp16 + 128U * 256U + 511U) & ~511U;
    constexpr uint32_t offMatDy   = offMatDx + 32U * 256U;
    constexpr uint32_t offMatDz   = offMatDy + 32U * 256U + 256U;
    constexpr uint32_t offBcastX  = ((offMatDz + 32U * 256U + 511U) & ~511U) + 256U;
    constexpr uint32_t offBcastY  = offBcastX + 4096U;
    constexpr uint32_t offBcastZ  = offBcastY + 4096U;

    constexpr uint32_t offDy      = (kRepMode == 8U) ? 65536U : offDyBase;
    constexpr uint32_t offMdB     = (kRepMode == 8U) ? (65536U + kStride + 256U) : offMatFp16;
    constexpr uint32_t offDz      = (kRepMode == 8U) ? (131072U + 1024U) : offDzBase;
    static_assert(offBcastZ + 4096U <= 192U * 1024U);
    static_assert(offInitIdx16 + kVecBytes <= 65536U);
    static_assert(((kRepMode == 8U) ? (offDz + kStride) : (offMdB + kStride)) <= 192U * 1024U);

    __ubuf__ half *xUb = reinterpret_cast<__ubuf__ half *>(offX);
    __ubuf__ half *yUb = reinterpret_cast<__ubuf__ half *>(offY);
    __ubuf__ half *zUb = reinterpret_cast<__ubuf__ half *>(offZ);
    __ubuf__ half *distUb = reinterpret_cast<__ubuf__ half *>(offDist);
    __ubuf__ half *dxUb = reinterpret_cast<__ubuf__ half *>(offDx);
    __ubuf__ half *dyUb = reinterpret_cast<__ubuf__ half *>(offDy);
    __ubuf__ half *dzUb = reinterpret_cast<__ubuf__ half *>(offDz);
    __ubuf__ half *rwUb = reinterpret_cast<__ubuf__ half *>(offReduceWork);
    __ubuf__ half *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    __ubuf__ int32_t *outIdxPtr = reinterpret_cast<__ubuf__ int32_t *>(offOutIdx);
    __ubuf__ uint64_t *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);
    __ubuf__ uint64_t *maskXPtr = maskBuf;
    __ubuf__ uint64_t *maskZPtr = maskBuf + 4U;
    __ubuf__ uint64_t *maskYPtr = maskBuf + 8U;

    __gm__ half *ptsGmPtr = reinterpret_cast<__gm__ half *>(points);
    __gm__ int32_t *idxGmPtr = reinterpret_cast<__gm__ int32_t *>(idx);

    constexpr uint32_t kHalfRawB = kRawBytes / 2U;
    const auto *pts0 = ptsGmPtr + static_cast<uint64_t>(blockIdx) * kCount * 3ULL;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                    reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(pts0)),
                    0, 1, kHalfRawB / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + (kCount / 2U) * 3U),
                    reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(pts0 + (kCount / 2U) * 3ULL)),
                    0, 1, kHalfRawB / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    uint32_t batchSize, npoint;
    if constexpr (kFixedK > 0U) {
        batchSize = blockIdx + 1U;
        npoint = kFixedK;
    } else {
        const auto *tilingPtr = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
        batchSize = tilingPtr->batch;
        npoint = tilingPtr->k;
    }

    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
        if constexpr (kFixedK == 0U) {
            if (b != blockIdx && npoint != 1U) {
                const uint64_t ptsOffset = static_cast<uint64_t>(b) * kCount * 3ULL;
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                                reinterpret_cast<__gm__ void *>(ptsGmPtr + ptsOffset),
                                0, 1, kHalfRawB / 32U, 0, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + (kCount / 2U) * 3U),
                                reinterpret_cast<__gm__ void *>(ptsGmPtr + ptsOffset + (kCount / 2U) * 3ULL),
                                0, 1, kHalfRawB / 32U, 0, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (__builtin_expect(npoint == 1U, false)) {
                if (b == blockIdx) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                }
                outIdxPtr[0] = 0;
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                const uint64_t idxOffset = static_cast<uint64_t>(b);
                copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idxGmPtr + idxOffset),
                                          reinterpret_cast<__ubuf__ void *>(outIdxPtr),
                                          0, 1, 4U, 0, 0, 0, 0);
                if (b + blockDim < batchSize) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                }
                continue;
            }
        }

        if (b == blockIdx) {
            auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskBuf);
            set_mask_norm();
            set_vector_mask(0ULL, 0x9249249249249249ULL);
            vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0x2492492492492492ULL);
            vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 0x4924924924924924ULL);
            vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
            if constexpr (kRepMode == 8U) {
                set_vector_mask(~0ULL, ~0ULL);
                half zh = static_cast<half>(0.0f);
                vector_dup(dxUb + kCount, zh, 8, 1, 1, 8, 0);
                vector_dup(dyUb + kCount, zh, 8, 1, 1, 8, 0);
                vector_dup(dzUb + kCount, zh, 8, 1, 1, 8, 0);
                vector_dup(reinterpret_cast<__ubuf__ half *>(offMinDist) + kCount, zh, 8, 1, 1, 8, 0);
                vector_dup(reinterpret_cast<__ubuf__ half *>(offMdB) + kCount, zh, 8, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);
            if constexpr (kCount >= 512U) {
                if (npoint >= 64U) {

                    auto *idx64 = reinterpret_cast<__ubuf__ uint64_t *>(offInitIdx16);
                    idx64[0]  = 0x0003000200010000ULL;
                    idx64[1]  = 0x0007000600050004ULL;
                    idx64[2]  = 0x000B000A00090008ULL;
                    idx64[3]  = 0x000F000E000D000CULL;
                    idx64[4]  = 0x0013001200110010ULL;
                    idx64[5]  = 0x0017001600150014ULL;
                    idx64[6]  = 0x001B001A00190018ULL;
                    idx64[7]  = 0x001F001E001D001CULL;
                    idx64[8]  = 0x0023002200210020ULL;
                    idx64[9]  = 0x0027002600250024ULL;
                    idx64[10] = 0x002B002A00290028ULL;
                    idx64[11] = 0x002F002E002D002CULL;
                    idx64[12] = 0x0033003200310030ULL;
                    idx64[13] = 0x0037003600350034ULL;
                    idx64[14] = 0x003B003A00390038ULL;
                    idx64[15] = 0x003F003E003D003CULL;
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    auto *idx16 = reinterpret_cast<__ubuf__ int16_t *>(offInitIdx16);
                    set_mask_count();
                    for (uint32_t cnt = 64U; cnt < kCount; cnt *= 2U) {
                        int16_t add = static_cast<int16_t>(cnt);
                        set_vector_mask(0ULL, cnt);
                        vadds(idx16 + cnt, idx16, add, 1, 1, 1, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                }
            }
        }

        set_mask_count();
        set_vector_mask(0ULL, (kCount / 2U) * 3U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskXPtr), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskYPtr), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskZPtr), 1, 1, 0, 8, 0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb + (kCount / 2U)), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + (kCount / 2U) * 3U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskXPtr), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb + (kCount / 2U)), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + (kCount / 2U) * 3U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskYPtr), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb + (kCount / 2U)), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + (kCount / 2U) * 3U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskZPtr), 1, 1, 0, 8, 0);
        set_vector_mask(0ULL, kCount * 3U);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        half negPx0 = static_cast<half>(-static_cast<float>(rawPtr[0]));
        half negPy0 = static_cast<half>(-static_cast<float>(rawPtr[1]));
        half negPz0 = static_cast<half>(-static_cast<float>(rawPtr[2]));
        pipe_barrier(PIPE_V);
        half negOne = static_cast<half>(-1.0f);
        vmuls(rawPtr, rawPtr, negOne, 1, 1, 1, 8, 8);
        if constexpr (kRepMode == 8U) {
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
        } else {
            set_vector_mask(0ULL, kCount);
        }

        uint32_t curIdx = 0U;
        uint32_t s = 0U;
        const uint32_t end = npoint - 1U;
        const uint32_t ck1 = (kCount == 2048U && npoint >= 64U) ? ((9U * npoint) / 16U)
                           : (kCount == 1024U && npoint >= 64U) ? ((15U * npoint) / 32U)
                           : (kCount == 512U  && npoint >= 64U) ? ((21U * npoint) / 32U)
                           : end;
        uint32_t limit = ck1;
        uint32_t mdOffset = ((limit & 1U) == 0U) ? offMdB : offMinDist;
        uint32_t lastWinVal = 0U;
        if constexpr (kRepMode == 8U) {

            __ubuf__ half *md0 = reinterpret_cast<__ubuf__ half *>(mdOffset);
            vadds(dxUb, xUb, negPx0, 8, 1, 1, 8, 8);
            vadds(dyUb, yUb, negPy0, 8, 1, 1, 8, 8);
            vadds(dzUb, zUb, negPz0, 8, 1, 1, 8, 8);
            vmul(dxUb, dxUb, dxUb, 8, 1, 1, 1, 8, 8, 8);
            vmul(dyUb, dyUb, dyUb, 8, 1, 1, 1, 8, 8, 8);
            vmul(dzUb, dzUb, dzUb, 8, 1, 1, 1, 8, 8, 8);
            vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
            vadd(md0, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, md0, 8, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outIdxPtr[0] = 0;
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const uint64_t mmc0 = static_cast<uint64_t>(get_max_min_cnt());
            lastWinVal = static_cast<uint32_t>(mmc0) & 0xFFFFU;
            s = 1U;
            if ((lastWinVal & 0x7FFFU) == 0U) {
                curIdx = 0U;
                limit = end;
            } else {
                curIdx = static_cast<uint32_t>(mmc0 >> 32U);
            }
        }
        for (;;) {
            if constexpr (kRepMode == 8U) {
                if ((lastWinVal & 0x7FFFU) == 0U) {
                    break;
                }
            }
            #pragma unroll 1
            for (; s < limit; ++s) {
                __ubuf__ half *mdCur = reinterpret_cast<__ubuf__ half *>(mdOffset);
                const uint32_t base3 = curIdx * 3U;

                if constexpr (kRepMode == 8U) {
                    half negPx = rawPtr[base3];
                    half negPy = rawPtr[base3 + 1U];
                    half negPz = rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, 8, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, 8, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, 8, 1, 1, 8, 8);
                    vmul(dxUb, dxUb, dxUb, 8, 1, 1, 1, 8, 8, 8);
                    vmul(dyUb, dyUb, dyUb, 8, 1, 1, 1, 8, 8, 8);
                    vmul(dzUb, dzUb, dzUb, 8, 1, 1, 1, 8, 8, 8);
                    vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
                    vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
                    mdOffset ^= (offMinDist ^ offMdB);
                    __ubuf__ half *mdNext = reinterpret_cast<__ubuf__ half *>(mdOffset);
                    vmin(mdNext, mdCur, distUb, 13, 1, 1, 1, 8, 8, 8);
                    vcmax(rwUb, mdNext, 8, 1, 1, 8, Order_t::ONLY_INDEX);
                } else {
                    __ubuf__ half *distDst = (s == 0U) ? mdCur : distUb;
                    half negPx = (s == 0U) ? negPx0 : rawPtr[base3];
                    half negPy = (s == 0U) ? negPy0 : rawPtr[base3 + 1U];
                    half negPz = (s == 0U) ? negPz0 : rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, 1, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, 1, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, 1, 1, 1, 8, 8);
                    if constexpr (kRepMode < 8U) {
                        pipe_barrier(PIPE_V);
                    }
                    vmul(distDst, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                    if constexpr (kRepMode < 8U) {
                        pipe_barrier(PIPE_V);
                    }
                    vmla(distDst, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                    if constexpr (kRepMode < 8U) {
                        pipe_barrier(PIPE_V);
                    }
                    vmla(distDst, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                    if constexpr (kRepMode < 8U) {
                        pipe_barrier(PIPE_V);
                    }
                    if (s > 0U) {
                        mdOffset ^= (offMinDist ^ offMdB);
                        __ubuf__ half *mdNext = reinterpret_cast<__ubuf__ half *>(mdOffset);
                        vmin(mdNext, mdCur, distUb, 1, 1, 1, 1, 8, 8, 8);
                        if constexpr (kRepMode <= 8U) {
                            pipe_barrier(PIPE_V);
                        }
                        mdCur = mdNext;
                    }
                    vcmax(rwUb, mdCur, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                outIdxPtr[s] = static_cast<int32_t>(curIdx);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                if ((lastWinVal & 0x7FFFU) == 0U) {
                    curIdx = 0U;
                    ++s;
                    limit = end;
                    break;
                }
                curIdx = static_cast<uint32_t>(mmc >> 32U);
            }
            if constexpr (kCount < 512U) {
                break;
            } else {
            if (s < limit || limit == end || (lastWinVal & 0x7FFFU) == 0U || lastWinVal >= 0x7C00U) {
                break;
            }
            if (mdOffset != offMinDist) {
                set_mask_count();
                set_vector_mask(0ULL, kCount);
                auto *src16 = reinterpret_cast<__ubuf__ uint16_t *>(mdOffset);
                vor(reinterpret_cast<__ubuf__ uint16_t *>(offMinDist), src16, src16, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                mdOffset = offMinDist;
            }
            if constexpr (kRepMode == 8U) { set_mask_count(); set_vector_mask(0ULL, kCount); }
            __ubuf__ half *mdUb = reinterpret_cast<__ubuf__ half *>(mdOffset);
            const uint32_t ck2 = (kCount == 2048U) ? ((49U * npoint) / 64U) : ((24U * npoint) / 32U);
            const uint32_t firstCompactStep = s;
            uint32_t activeBase = 0U;
            uint32_t activeN = kCount;
            uint32_t cutBits = 0U;
            bool trimFinished = false;
            bool needReplay = false;
            constexpr uint32_t kNumStages = (kCount >= 1024U) ? 2U : 1U;
            for (uint32_t stage = 0U; stage < kNumStages; ++stage) {
                const float scale = (kCount == 2048U) ? ((stage == 0U) ? 0.48f : 0.75f)
                                  : (kCount == 1024U) ? ((stage == 0U) ? 0.43f : 0.72f)
                                  : 0.57f;
                const uint32_t stageLimit = (kCount >= 1024U && stage == 0U && ck2 > s && ck2 < end) ? ck2 : end;
                const uint16_t w16 = static_cast<uint16_t>(lastWinVal);
                const float wf = static_cast<float>(__builtin_bit_cast(half, w16));
                const half cutH = static_cast<half>(wf * scale);
                const uint32_t newCutBits = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, cutH));
                if (newCutBits > cutBits && newCutBits >= 0x0400U && newCutBits < 0x7C00U) {
                    const uint32_t dstBase = (activeBase == offTrimA) ? offTrimB : offTrimA;
                    const uint32_t cmpCount = (activeN + 127U) & ~127U;
                    auto *srcMd = (activeBase == 0U) ? mdUb : reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffMd);
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    AscendC::CompareScalarCompute(reinterpret_cast<__ubuf__ uint8_t *>(offSelMask16),
                                                  srcMd, cutH, AscendC::CMPMODE::GE, cmpCount);
                    pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0ULL, activeN);
                    auto *cmask16 = reinterpret_cast<__ubuf__ uint16_t *>(offSelMask16);
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffMd),
                              reinterpret_cast<__ubuf__ uint16_t *>(srcMd), cmask16, 1, 1, 0, 8, 0);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    const uint32_t kept = static_cast<uint32_t>(get_rsvd_cnt());
                    const bool wantMat = (kept > 0U && kept <= 128U && (end - s) >= 16U);
                    if (kept > 0U && ((kCount == 2048U && kept + 64U <= activeN) || (kCount == 1024U && stage == 0U && kept <= 512U) || wantMat)) {
                        auto *srcX = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(xUb) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffX);
                        auto *srcY = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(yUb) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffY);
                        auto *srcZ = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(zUb) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffZ);
                        auto *srcI = (activeBase == 0U) ? reinterpret_cast<__ubuf__ uint16_t *>(offInitIdx16) : reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffIdx);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffX), srcX, cmask16, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffY), srcY, cmask16, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffZ), srcZ, cmask16, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(dstBase + kTrimOffIdx), srcI, cmask16, 1, 1, 0, 8, 0);
                        pipe_barrier(PIPE_V);
                        activeBase = dstBase;
                        activeN = kept;
                        cutBits = newCutBits;
                    }
                }
                if (activeBase == 0U) {
                    set_vector_mask(0ULL, kCount);
                    break;
                }
                set_vector_mask(0ULL, activeN);
                auto *tX = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffX);
                auto *tY = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffY);
                auto *tZ = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffZ);
                auto *tMd = reinterpret_cast<__ubuf__ half *>(activeBase + kTrimOffMd);
                auto *tIdx = reinterpret_cast<__ubuf__ uint16_t *>(activeBase + kTrimOffIdx);

                if (activeN <= 128U && (end - s) >= 16U) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    auto *xb = reinterpret_cast<__ubuf__ half *>(offBcastX);
                    auto *yb = reinterpret_cast<__ubuf__ half *>(offBcastY);
                    auto *zb = reinterpret_cast<__ubuf__ half *>(offBcastZ);
                    if (activeN < 128U) {
                        const uint64_t loM = (activeN < 64U) ? (~0ULL << activeN) : 0ULL;
                        const uint64_t hiM = (activeN < 64U) ? ~0ULL : (~0ULL << (activeN - 64U));
                        set_vector_mask(hiM, loM);
                        half zh = static_cast<half>(0.0f);
                        vector_dup(tX, zh, 1, 1, 1, 8, 0);
                        vector_dup(tY, zh, 1, 1, 1, 8, 0);
                        vector_dup(tZ, zh, 1, 1, 1, 8, 0);
                        set_vector_mask(~0ULL, ~0ULL);
                        pipe_barrier(PIPE_V);
                    }
                    const uint32_t bRep = (activeN + 7U) / 8U;
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(xb), reinterpret_cast<__ubuf__ uint16_t *>(tX), 1, 8, bRep);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb), reinterpret_cast<__ubuf__ uint16_t *>(tY), 1, 8, bRep);
                    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(zb), reinterpret_cast<__ubuf__ uint16_t *>(tZ), 1, 8, bRep);
                    pipe_barrier(PIPE_V);

                    auto *matBase = reinterpret_cast<__ubuf__ half *>(offMatFp16);
                    auto *matDx = reinterpret_cast<__ubuf__ half *>(offMatDx);
                    auto *matDy = reinterpret_cast<__ubuf__ half *>(offMatDy);
                    auto *matDz = reinterpret_cast<__ubuf__ half *>(offMatDz);

                    for (uint32_t first = 0U; first < activeN;) {
                        const uint32_t left = activeN - first;
                        const uint32_t rows = (left <= 32U) ? left : ((left < 48U) ? (left - 16U) : 32U);
                        const uint32_t bStart = first * 16U;
                        auto *d = matBase + first * 128U;
                        vsub(matDx, tX, xb + bStart, rows, 1, 1, 0, 8, 0, 1);
                        vsub(matDy, tY, yb + bStart, rows, 1, 1, 0, 8, 0, 1);
                        vsub(matDz, tZ, zb + bStart, rows, 1, 1, 0, 8, 0, 1);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                        vmul(matDx, matDx, matDx, rows, 1, 1, 1, 8, 8, 8);
                        vmul(matDy, matDy, matDy, rows, 1, 1, 1, 8, 8, 8);
                        vmul(matDz, matDz, matDz, rows, 1, 1, 1, 8, 8, 8);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                        vadd(matDz, matDz, matDx, rows, 1, 1, 1, 8, 8, 8);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                        vadd(d, matDz, matDy, rows, 1, 1, 1, 8, 8, 8);
                        if (rows < 16U) pipe_barrier(PIPE_V);
                        first += rows;
                    }
                    pipe_barrier(PIPE_V);
                    auto *tMd16 = reinterpret_cast<__ubuf__ uint16_t *>(tMd);
                    vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatDx), tMd16, tMd16, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    if (activeN < 128U) {
                        const uint64_t loM = (activeN < 64U) ? (~0ULL << activeN) : 0ULL;
                        const uint64_t hiM = (activeN < 64U) ? ~0ULL : (~0ULL << (activeN - 64U));
                        set_vector_mask(hiM, loM);
                        half zh = static_cast<half>(0.0f);
                        vector_dup(reinterpret_cast<__ubuf__ half *>(offMatDx), zh, 1, 1, 1, 8, 0);
                        set_vector_mask(~0ULL, ~0ULL);
                        pipe_barrier(PIPE_V);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    uint32_t row = 0U, hi = activeN;
                    while (row < hi) {
                        uint32_t mid = (row + hi) >> 1U;
                        if (static_cast<uint32_t>(tIdx[mid]) < curIdx) row = mid + 1U;
                        else hi = mid;
                    }
                    auto *matMdA = reinterpret_cast<__ubuf__ half *>(offMatDx);
                    auto *matMdB = reinterpret_cast<__ubuf__ half *>(offMatDy);
                    auto *matOut = outIdxPtr + s;
                    const auto *matOutEnd = outIdxPtr + end;
                    uint64_t matMmc = 0ULL;
                    #pragma unroll 1
                    while (matOut + 1 < matOutEnd) {
                        vmin(matMdB, matMdA, matBase + row * 128U, 13, 1, 1, 1, 8, 8, 8);
                        vcmax(rwUb, matMdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        *matOut++ = static_cast<int32_t>(tIdx[row]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        matMmc = static_cast<uint64_t>(get_max_min_cnt());
                        row = static_cast<uint32_t>(matMmc >> 32U);

                        vmin(matMdA, matMdB, matBase + row * 128U, 13, 1, 1, 1, 8, 8, 8);
                        vcmax(rwUb, matMdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        *matOut++ = static_cast<int32_t>(tIdx[row]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        matMmc = static_cast<uint64_t>(get_max_min_cnt());
                        row = static_cast<uint32_t>(matMmc >> 32U);
                    }
                    if (matOut != matOutEnd) {
                        vmin(matMdB, matMdA, matBase + row * 128U, 13, 1, 1, 1, 8, 8, 8);
                        vcmax(rwUb, matMdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        *matOut++ = static_cast<int32_t>(tIdx[row]);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        matMmc = static_cast<uint64_t>(get_max_min_cnt());
                        row = static_cast<uint32_t>(matMmc >> 32U);
                    }
                    set_mask_count();
                    set_vector_mask(0ULL, activeN);
                    lastWinVal = static_cast<uint32_t>(matMmc) & 0xFFFFU;
                    if (lastWinVal < cutBits || lastWinVal >= 0x7C00U) {
                        s = firstCompactStep;
                        needReplay = true;
                    } else {
                        s = end;
                        curIdx = static_cast<uint32_t>(tIdx[row]);
                        trimFinished = true;
                    }
                    break;
                }
                if constexpr (kCount == 1024U) {

                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    const uint8_t trimReps = static_cast<uint8_t>((activeN + 127U) >> 7U);
                    const uint32_t tMdOffA = offMatFp16;
                    const uint32_t tMdOffB = offMdB;
                    auto *tMdA = reinterpret_cast<__ubuf__ half *>(tMdOffA);
                    {
                        half zh = static_cast<half>(0.0f);
                        auto *srcM16 = reinterpret_cast<__ubuf__ uint16_t *>(tMd);
                        vor(reinterpret_cast<__ubuf__ uint16_t *>(tMdOffA), srcM16, srcM16, trimReps, 1, 1, 1, 8, 8, 8);
                        const uint32_t tailStart = activeN & ~127U;
                        const uint8_t tailReps = static_cast<uint8_t>(13U - 1U - (tailStart >> 7U));
                        if (tailReps > 0U) vector_dup(tMdA + tailStart + 128U, zh, tailReps, 1, 1, 8, 0);
                        vector_dup(reinterpret_cast<__ubuf__ half *>(tMdOffB), zh, 13, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                        const uint32_t rem = activeN & 127U;
                        if (rem != 0U) {
                            const uint64_t loM = (rem < 64U) ? (~0ULL << rem) : 0ULL;
                            const uint64_t hiM = (rem < 64U) ? ~0ULL : (~0ULL << (rem - 64U));
                            set_vector_mask(hiM, loM);
                            vector_dup(tMdA + tailStart, zh, 1, 1, 1, 8, 0);
                            vector_dup(tX + tailStart, zh, 1, 1, 1, 8, 0);
                            vector_dup(tY + tailStart, zh, 1, 1, 1, 8, 0);
                            vector_dup(tZ + tailStart, zh, 1, 1, 1, 8, 0);
                            set_vector_mask(~0ULL, ~0ULL);
                        }
                        if (trimReps < 6U) {
                            const uint8_t zCoordReps = static_cast<uint8_t>(6U - trimReps);
                            vector_dup(tX + trimReps * 128U, zh, zCoordReps, 1, 1, 8, 0);
                            vector_dup(tY + trimReps * 128U, zh, zCoordReps, 1, 1, 8, 0);
                            vector_dup(tZ + trimReps * 128U, zh, zCoordReps, 1, 1, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                    }
                    uint32_t curTMd = tMdOffA;
                    #pragma unroll 1
                    for (; s < stageLimit; ++s) {
                        const uint32_t base3 = curIdx * 3U;
                        half negPx = rawPtr[base3];
                        half negPy = rawPtr[base3 + 1U];
                        half negPz = rawPtr[base3 + 2U];
                        vadds(dxUb, tX, negPx, 6, 1, 1, 8, 8);
                        vadds(dyUb, tY, negPy, 5, 1, 1, 8, 8);
                        vadds(dzUb, tZ, negPz, 5, 1, 1, 8, 8);
                        vmul(dxUb, dxUb, dxUb, 6, 1, 1, 1, 8, 8, 8);
                        vmul(dyUb, dyUb, dyUb, 6, 1, 1, 1, 8, 8, 8);
                        vmul(dzUb, dzUb, dzUb, 10, 1, 1, 1, 8, 8, 8);
                        vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
                        vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
                        const uint32_t nextTMd = curTMd ^ tMdOffA ^ tMdOffB;
                        vmin(reinterpret_cast<__ubuf__ half *>(nextTMd), reinterpret_cast<__ubuf__ half *>(curTMd),
                             distUb, 13, 1, 1, 1, 8, 8, 8);
                        curTMd = nextTMd;
                        vcmax(rwUb, reinterpret_cast<__ubuf__ half *>(curTMd), trimReps, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        outIdxPtr[s] = static_cast<int32_t>(curIdx);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                        lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                        if (lastWinVal < cutBits || lastWinVal >= 0x7C00U) {
                            needReplay = true;
                            break;
                        }
                        curIdx = static_cast<uint32_t>(tIdx[static_cast<uint32_t>(mmc >> 32U)]);
                    }
                    if (!needReplay) {
                        auto *srcM16 = reinterpret_cast<__ubuf__ uint16_t *>(curTMd);
                        vor(reinterpret_cast<__ubuf__ uint16_t *>(tMd), srcM16, srcM16, trimReps, 1, 1, 1, 8, 8, 8);
                        pipe_barrier(PIPE_V);
                    }
                    set_mask_count();
                    set_vector_mask(0ULL, activeN);
                }
                if (needReplay) {
                    break;
                }
                if (stageLimit == end) {
                    trimFinished = true;
                    break;
                }
            }
            if (trimFinished) {
                break;
            }
            set_vector_mask(0ULL, kCount);
            if (needReplay) {
                __ubuf__ half *mdUbRep = reinterpret_cast<__ubuf__ half *>(mdOffset);
                for (uint32_t i = firstCompactStep; i <= s; ++i) {
                    const uint32_t ridx = static_cast<uint32_t>(outIdxPtr[i]);
                    const uint32_t base3 = ridx * 3U;
                    half negPx = rawPtr[base3];
                    half negPy = rawPtr[base3 + 1U];
                    half negPz = rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, 1, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, 1, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmul(distUb, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmla(distUb, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmla(distUb, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                    vmin(mdUbRep, mdUbRep, distUb, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                vcmax(rwUb, mdUbRep, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                ++s;
                if ((lastWinVal & 0x7FFFU) == 0U) {
                    curIdx = 0U;
                    break;
                }
                curIdx = static_cast<uint32_t>(mmc >> 32U);
            }
            if constexpr (kRepMode == 8U) {
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
            }
            limit = end;
            }
        }
        outIdxPtr[s++] = static_cast<int32_t>(curIdx);
        for (; s < npoint; ++s) {
            outIdxPtr[s] = 0;
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint64_t idxOffset = static_cast<uint64_t>(b) * npoint;
        if constexpr (kFixedK > 0U && ((kFixedK * sizeof(int32_t)) & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idxGmPtr + idxOffset),
                            reinterpret_cast<__ubuf__ void *>(outIdxPtr),
                            0, 1, (kFixedK * sizeof(int32_t)) / 32U, 0, 0);
            break;
        }
        const uint32_t idxBytes = npoint * sizeof(int32_t);
        if (((idxOffset * sizeof(int32_t)) & 31ULL) == 0ULL && (idxBytes & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idxGmPtr + idxOffset),
                            reinterpret_cast<__ubuf__ void *>(outIdxPtr),
                            0, 1, idxBytes / 32U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idxGmPtr + idxOffset),
                                      reinterpret_cast<__ubuf__ void *>(outIdxPtr),
                                      0, 1, idxBytes, 0, 0, 0, 0);
        }

        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }
    }
}

template <uint32_t kCount, uint32_t kFixedK = 0U>
__aicore__ inline void RunK16_1024Fast(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t blockDim = (kFixedK > 0U) ? 1U : AscendC::GetBlockNum();
    constexpr uint32_t kRepMode = kCount / 128U;
    constexpr uint32_t kVecBytes = kCount * sizeof(half);
    constexpr uint32_t kRawBytes = 3U * kVecBytes;
    constexpr uint32_t kMaskU64Words = 3U * kCount / 64U;
    constexpr uint32_t kMaskBytes = (kMaskU64Words + 16U) * sizeof(uint64_t);

    constexpr uint32_t kAligned512 = (kVecBytes + 511U) / 512U * 512U;
    constexpr uint32_t kStride = (kRepMode == 8U) ? 4096U : (kAligned512 + (kRepMode == 16U ? 1024U : 0U));

    constexpr uint32_t offX       = 512U;
    constexpr uint32_t offY       = offX + kStride;
    constexpr uint32_t offZ       = offY + kStride;
    constexpr uint32_t offDist    = offZ + kStride;
    constexpr uint32_t offDx      = offDist + kStride + 256U;
    constexpr uint32_t offMdA     = offDx + kStride;
    constexpr uint32_t offReduceWork = (offMdA + kStride + 511U) & ~511U;
    constexpr uint32_t offRaw     = offReduceWork + 512U;
    constexpr uint32_t offMask    = offRaw + kRawBytes;
    constexpr uint32_t offOutIdx  = (offMask + kMaskBytes + 31U) & ~31U;
    constexpr uint32_t offDy      = 65536U;
    constexpr uint32_t offMdB     = 65536U + kStride + 256U;
    constexpr uint32_t offDz      = 131072U + 1024U;
    static_assert(offOutIdx + 64U <= 65536U && offMdB + kVecBytes <= 131072U && offDz + kVecBytes <= 196608U);

    auto *xUb = reinterpret_cast<__ubuf__ half *>(offX);
    auto *yUb = reinterpret_cast<__ubuf__ half *>(offY);
    auto *zUb = reinterpret_cast<__ubuf__ half *>(offZ);
    auto *distUb = reinterpret_cast<__ubuf__ half *>(offDist);
    auto *dxUb = reinterpret_cast<__ubuf__ half *>(offDx);
    auto *dyUb = reinterpret_cast<__ubuf__ half *>(offDy);
    auto *dzUb = reinterpret_cast<__ubuf__ half *>(offDz);
    auto *rwUb = reinterpret_cast<__ubuf__ half *>(offReduceWork);
    auto *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    auto *outIdxPtr = reinterpret_cast<__ubuf__ volatile int32_t *>(offOutIdx);
    auto *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);

    constexpr uint32_t kHalfRawB = kRawBytes / 2U;
    const auto *pts0 = reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(blockIdx) * kCount * 3ULL;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                    reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(pts0)),
                    0, 1, kHalfRawB / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + (kCount / 2U) * 3U),
                    reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(pts0 + (kCount / 2U) * 3ULL)),
                    0, 1, kHalfRawB / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    {
        auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskBuf);
        set_mask_norm();
        set_vector_mask(0ULL, 0x9249249249249249ULL);
        vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x2492492492492492ULL);
        vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x4924924924924924ULL);
        vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
        if constexpr (kRepMode == 8U) {
            set_vector_mask(~0ULL, ~0ULL);
            half zh = static_cast<half>(0.0f);
            vector_dup(dxUb + kCount, zh, 8, 1, 1, 8, 0);
            vector_dup(dyUb + kCount, zh, 8, 1, 1, 8, 0);
            vector_dup(dzUb + kCount, zh, 8, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ half *>(offMdA) + kCount, zh, 8, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ half *>(offMdB) + kCount, zh, 8, 1, 1, 8, 0);
        }
        pipe_barrier(PIPE_V);
    }
    uint32_t batchSize, npoint;
    if constexpr (kFixedK > 0U) {
        batchSize = blockIdx + 1U;
        npoint = kFixedK;
    } else {
        const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
        batchSize = tp->batch;
        npoint = tp->k;
    }

    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
    if constexpr (kFixedK == 0U) {
        if (b != blockIdx && npoint != 1U) {
            const auto *ptsB = reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(b) * kCount * 3ULL;
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                            reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(ptsB)),
                            0, 1, kHalfRawB / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + (kCount / 2U) * 3U),
                            reinterpret_cast<__gm__ void *>(const_cast<__gm__ half *>(ptsB + (kCount / 2U) * 3ULL)),
                            0, 1, kHalfRawB / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (__builtin_expect(npoint == 1U, false)) {
            if (b == blockIdx) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            outIdxPtr[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b)),
                                      reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
            if (b + blockDim < batchSize) { AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0); }
            continue;
        }
    }

    set_mask_count();
    set_vector_mask(0ULL, (kCount / 2U) * 3U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb + (kCount / 2U)), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + (kCount / 2U) * 3U),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb + (kCount / 2U)), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + (kCount / 2U) * 3U),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb + (kCount / 2U)), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + (kCount / 2U) * 3U),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
    set_vector_mask(0ULL, kCount * 3U);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    half negPx0 = static_cast<half>(-static_cast<float>(rawPtr[0]));
    half negPy0 = static_cast<half>(-static_cast<float>(rawPtr[1]));
    half negPz0 = static_cast<half>(-static_cast<float>(rawPtr[2]));
    pipe_barrier(PIPE_V);
    half negOne = static_cast<half>(-1.0f);
    vmuls(rawPtr, rawPtr, negOne, 1, 1, 1, 8, 8);
    auto *mdA = reinterpret_cast<__ubuf__ half *>(offMdA);
    if constexpr (kRepMode == 8U) {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vadds(dxUb, xUb, negPx0, 8, 1, 1, 8, 8);
        vadds(dyUb, yUb, negPy0, 8, 1, 1, 8, 8);
        vadds(dzUb, zUb, negPz0, 8, 1, 1, 8, 8);
        vmul(dxUb, dxUb, dxUb, 8, 1, 1, 1, 8, 8, 8);
        vmul(dyUb, dyUb, dyUb, 8, 1, 1, 1, 8, 8, 8);
        vmul(dzUb, dzUb, dzUb, 8, 1, 1, 1, 8, 8, 8);
        vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
        vadd(mdA, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
        vcmax(rwUb, mdA, 8, 1, 1, 8, Order_t::ONLY_INDEX);
    } else {
        set_vector_mask(0ULL, kCount);
        vadds(dxUb, xUb, negPx0, 1, 1, 1, 8, 8);
        vadds(dyUb, yUb, negPy0, 1, 1, 1, 8, 8);
        vadds(dzUb, zUb, negPz0, 1, 1, 1, 8, 8);
        if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
        vmul(mdA, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
        if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
        vmla(mdA, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
        if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
        vmla(mdA, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
        if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
        vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    outIdxPtr[0] = 0;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
    uint32_t mdOffset = offMdA;
    uint32_t s = 1U;
    if constexpr (kFixedK == 16U && kRepMode == 8U) {
        auto *mdA = reinterpret_cast<__ubuf__ half *>(offMdA);
        auto *mdB = reinterpret_cast<__ubuf__ half *>(offMdB);
        #pragma unroll 1
        while (s < 15U && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
            const uint32_t c0 = static_cast<uint32_t>(mmc >> 32U);
            const uint32_t b0 = c0 * 3U;
            half negPx0 = rawPtr[b0];
            half negPy0 = rawPtr[b0 + 1U];
            half negPz0 = rawPtr[b0 + 2U];
            vadds(dxUb, xUb, negPx0, 8, 1, 1, 8, 8);
            vadds(dyUb, yUb, negPy0, 8, 1, 1, 8, 8);
            vadds(dzUb, zUb, negPz0, 8, 1, 1, 8, 8);
            vmul(dxUb, dxUb, dxUb, 8, 1, 1, 1, 8, 8, 8);
            vmul(dyUb, dyUb, dyUb, 8, 1, 1, 1, 8, 8, 8);
            vmul(dzUb, dzUb, dzUb, 8, 1, 1, 1, 8, 8, 8);
            vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
            vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
            vmin(mdB, mdA, distUb, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdB, 8, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outIdxPtr[s++] = static_cast<int32_t>(c0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            if ((static_cast<uint32_t>(mmc) & 0x7FFFU) == 0U) break;
            const uint32_t c1 = static_cast<uint32_t>(mmc >> 32U);
            const uint32_t b1 = c1 * 3U;
            half negPx1 = rawPtr[b1];
            half negPy1 = rawPtr[b1 + 1U];
            half negPz1 = rawPtr[b1 + 2U];
            vadds(dxUb, xUb, negPx1, 8, 1, 1, 8, 8);
            vadds(dyUb, yUb, negPy1, 8, 1, 1, 8, 8);
            vadds(dzUb, zUb, negPz1, 8, 1, 1, 8, 8);
            vmul(dxUb, dxUb, dxUb, 8, 1, 1, 1, 8, 8, 8);
            vmul(dyUb, dyUb, dyUb, 8, 1, 1, 1, 8, 8, 8);
            vmul(dzUb, dzUb, dzUb, 8, 1, 1, 1, 8, 8, 8);
            vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
            vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
            vmin(mdA, mdB, distUb, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdA, 8, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outIdxPtr[s++] = static_cast<int32_t>(c1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
        }
    } else {
        #pragma unroll 1
        for (; s < npoint - 1U && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U; ++s) {
            const uint32_t curIdx = static_cast<uint32_t>(mmc >> 32U);
            const uint32_t base3 = curIdx * 3U;
            auto *mdCur = reinterpret_cast<__ubuf__ half *>(mdOffset);
            mdOffset ^= (offMdA ^ offMdB);
            auto *mdNext = reinterpret_cast<__ubuf__ half *>(mdOffset);
            if constexpr (kRepMode == 8U) {
                half negPx = rawPtr[base3];
                half negPy = rawPtr[base3 + 1U];
                half negPz = rawPtr[base3 + 2U];
                vadds(dxUb, xUb, negPx, 8, 1, 1, 8, 8);
                vadds(dyUb, yUb, negPy, 8, 1, 1, 8, 8);
                vadds(dzUb, zUb, negPz, 8, 1, 1, 8, 8);
                vmul(dxUb, dxUb, dxUb, 8, 1, 1, 1, 8, 8, 8);
                vmul(dyUb, dyUb, dyUb, 8, 1, 1, 1, 8, 8, 8);
                vmul(dzUb, dzUb, dzUb, 8, 1, 1, 1, 8, 8, 8);
                vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
                vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
                vmin(mdNext, mdCur, distUb, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rwUb, mdNext, 8, 1, 1, 8, Order_t::ONLY_INDEX);
            } else {
                half negPx = rawPtr[base3];
                vadds(dxUb, xUb, negPx, 1, 1, 1, 8, 8);
                half negPy = rawPtr[base3 + 1U];
                vadds(dyUb, yUb, negPy, 1, 1, 1, 8, 8);
                half negPz = rawPtr[base3 + 2U];
                vadds(dzUb, zUb, negPz, 1, 1, 1, 8, 8);
                if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
                vmul(distUb, dxUb, dxUb, 1, 1, 1, 1, 8, 8, 8);
                if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
                vmla(distUb, dyUb, dyUb, 1, 1, 1, 1, 8, 8, 8);
                if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
                vmla(distUb, dzUb, dzUb, 1, 1, 1, 1, 8, 8, 8);
                if constexpr (kRepMode < 8U) pipe_barrier(PIPE_V);
                vmin(mdNext, mdCur, distUb, 1, 1, 1, 1, 8, 8, 8);
                if constexpr (kRepMode <= 8U) pipe_barrier(PIPE_V);
                vcmax(rwUb, mdNext, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outIdxPtr[s] = static_cast<int32_t>(curIdx);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
        }
    }
    if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
        outIdxPtr[s++] = static_cast<int32_t>(mmc >> 32U);
    }
    for (; s < npoint; ++s) {
        outIdxPtr[s] = 0;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    if constexpr (kFixedK > 0U && ((kFixedK * sizeof(int32_t)) & 31U) == 0U) {
        auto *idxGm = reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b) * kFixedK);
        copy_ubuf_to_gm(idxGm, reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, (kFixedK * sizeof(int32_t)) >> 5U, 0, 0);
        break;
    } else {
        const uint32_t outB = npoint * sizeof(int32_t);
        auto *idxGm = reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b) * npoint);
        if ((outB & 31U) == 0U && ((static_cast<uint64_t>(b) * outB) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(idxGm, reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, outB >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(idxGm, reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, outB, 0, 0, 0, 0);
        }
        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
    }
}

}

using namespace AscendC;

namespace FastGeneric {

__aicore__ inline uint32_t ScanBlockFp32(const __ubuf__ float *md, uint32_t blk, uint32_t winVal) {
    const auto *b = reinterpret_cast<const __ubuf__ uint32_t *>(md + blk * 8U);
    if (b[0] == winVal) return blk * 8U;
    if (b[1] == winVal) return blk * 8U + 1U;
    if (b[2] == winVal) return blk * 8U + 2U;
    if (b[3] == winVal) return blk * 8U + 3U;
    if (b[4] == winVal) return blk * 8U + 4U;
    if (b[5] == winVal) return blk * 8U + 5U;
    if (b[6] == winVal) return blk * 8U + 6U;
    return blk * 8U + 7U;
}

__aicore__ inline void RunFp32(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
    const uint32_t batchSize = tp->batch;
    const uint32_t n = tp->n;
    const uint32_t npoint = tp->k;
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t blockDim = AscendC::GetBlockNum();
    if (blockIdx >= batchSize || npoint == 0U || n == 0U) {
        return;
    }

    constexpr uint32_t kStride = 8192U;
    constexpr uint32_t offR2      = 512U;
    constexpr uint32_t offX       = offR2 + kStride;
    constexpr uint32_t offY       = offX + kStride;
    constexpr uint32_t offZ       = offY + kStride;
    constexpr uint32_t offMdA     = offZ + kStride;
    constexpr uint32_t offOutIdx  = offMdA + kStride;
    constexpr uint32_t offMask    = offOutIdx + 8192U;
    constexpr uint32_t offRw      = offMask + 1024U;
    constexpr uint32_t offSelMask = offRw + 1536U;
    constexpr uint32_t offInitIdx = offSelMask + 512U;

    constexpr uint32_t offDist    = 65536U + 256U;
    constexpr uint32_t offRaw     = 74240U;
    constexpr uint32_t offS1Idx   = 98816U;

    constexpr uint32_t offMdB     = 131072U;
    constexpr uint32_t kS1Stride  = 5120U;
    constexpr uint32_t offS1R2    = offMdB + kStride;
    constexpr uint32_t offS1X     = offS1R2 + kS1Stride;
    constexpr uint32_t offS1Y     = offS1X + kS1Stride;
    constexpr uint32_t offS1Z     = offS1Y + kS1Stride;
    constexpr uint32_t offS1MdA   = offS1Z + kS1Stride;
    constexpr uint32_t offS1MdB   = offS1MdA + kS1Stride;

    auto *r2Ub   = reinterpret_cast<__ubuf__ float *>(offR2);
    auto *xUb    = reinterpret_cast<__ubuf__ float *>(offX);
    auto *yUb    = reinterpret_cast<__ubuf__ float *>(offY);
    auto *zUb    = reinterpret_cast<__ubuf__ float *>(offZ);
    auto *distUb = reinterpret_cast<__ubuf__ float *>(offDist);
    auto *vcgUb  = reinterpret_cast<__ubuf__ float *>(offRw);
    auto *rwUb   = reinterpret_cast<__ubuf__ float *>(offRw + 1024U);
    auto *rawUb  = reinterpret_cast<__ubuf__ float *>(offRaw);
    auto *outUb  = reinterpret_cast<__ubuf__ volatile int32_t *>(offOutIdx);

    const uint8_t dataReps = static_cast<uint8_t>((n + 63U) >> 6U);
    const uint8_t rVadds = (dataReps > 15U) ? dataReps : 15U;
    const uint8_t rVaxpy = (dataReps > 19U) ? dataReps : 19U;
    const uint8_t rVmin  = (dataReps > 13U) ? dataReps : 13U;
    const uint8_t rVmul  = (dataReps > 16U) ? dataReps : 16U;
    const bool useVcgmax = (dataReps > 8U);
    const uint8_t blkReps = static_cast<uint8_t>((dataReps + 7U) >> 3U);

    {
        auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(offMask);
        set_mask_norm();
        set_vector_mask(0ULL, 0x9249249249249249ULL);
        vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x2492492492492492ULL);
        vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x4924924924924924ULL);
        vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        if (n > 512U) {
            set_vector_mask(0x00000000FFFFFFFFULL, ~0ULL);
            auto *m16 = reinterpret_cast<__ubuf__ uint16_t *>(offMask);
            vor(m16 + 96U, m16, m16, 4, 1, 1, 1, 6, 0, 0);
            pipe_barrier(PIPE_V);
        }
    }
    bool initIdxDone = false;

    const uint32_t rawBytes = 3U * n * sizeof(float);
    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
        if (npoint == 1U) {
            outUb[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b)),
                reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
            if (b + blockDim < batchSize) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            continue;
        }

        const uint64_t ptsOff = static_cast<uint64_t>(b) * n * 3ULL;
        if ((rawBytes & 31U) == 0U && ((ptsOff * 4ULL) & 31ULL) == 0ULL) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRaw),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ float *>(points) + ptsOff),
                            0, 1, rawBytes >> 5U, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void *>(offRaw),
                                      reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ float *>(points) + ptsOff),
                                      0, 1, rawBytes, 0, 0, 0, 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        {
            float zf = 0.0f;
            vector_dup(xUb, zf, rVaxpy, 1, 1, 8, 0);
            vector_dup(yUb, zf, rVaxpy, 1, 1, 8, 0);
            vector_dup(zUb, zf, rVaxpy, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ float *>(offMdA), zf, rVmin, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ float *>(offMdB), zf, rVmin, 1, 1, 8, 0);
            vector_dup(vcgUb, zf, 4, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0ULL, 3U * n);
        auto *rawU32 = reinterpret_cast<__ubuf__ uint32_t *>(offRaw);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offX), rawU32, reinterpret_cast<__ubuf__ uint32_t *>(offMask), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offY), rawU32, reinterpret_cast<__ubuf__ uint32_t *>(offMask + 64U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offZ), rawU32, reinterpret_cast<__ubuf__ uint32_t *>(offMask + 32U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vmul(distUb, xUb, xUb, rVmul, 1, 1, 1, 8, 8, 8);
        vmla(distUb, yUb, yUb, rVaxpy, 1, 1, 1, 8, 8, 8);
        vmla(distUb, zUb, zUb, rVaxpy, 1, 1, 1, 8, 8, 8);
        float halfF = 0.5f;
        vmuls(r2Ub, distUb, halfF, rVadds, 1, 1, 8, 8);
        vcmax(rwUb, r2Ub, dataReps, 1, 1, 8, Order_t::ONLY_VALUE);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const float x0 = rawUb[0];
        const float y0 = rawUb[1];
        const float z0 = rawUb[2];
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const uint32_t maxR2Bits = static_cast<uint32_t>(get_max_min_cnt());

        const uint32_t end = npoint - 1U;
        uint32_t s = 0U;

        if (__builtin_expect(maxR2Bits >= 0x7C000000U || maxR2Bits == 0U, false)) {

            set_mask_count();
            set_vector_mask(0ULL, n);
            auto *md = reinterpret_cast<__ubuf__ float *>(offMdA);
            auto *dx = distUb;
            auto *dy = reinterpret_cast<__ubuf__ float *>(offMdB);
            auto *dz = reinterpret_cast<__ubuf__ float *>(offS1R2);
            float qx = x0, qy = y0, qz = z0;
            uint32_t curIdx = 0U;
            for (; s < end; ++s) {
                outUb[s] = static_cast<int32_t>(curIdx);
                vadds(dx, xUb, -qx, 1, 1, 1, 8, 8);
                vadds(dy, yUb, -qy, 1, 1, 1, 8, 8);
                vadds(dz, zUb, -qz, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vmul(dx, dx, dx, 1, 1, 1, 1, 8, 8, 8);
                vmul(dy, dy, dy, 1, 1, 1, 1, 8, 8, 8);
                vmul(dz, dz, dz, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dx, dx, dy, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(dx, dx, dz, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if (s == 0U) {
                    float zf = 0.0f;
                    vadds(md, dx, zf, 1, 1, 1, 8, 8);
                } else {
                    vmin(md, md, dx, 1, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vcmax(rwUb, md, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                const uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                if (static_cast<int32_t>(mmc) <= 0) {
                    ++s;
                    curIdx = 0U;
                    break;
                }
                curIdx = static_cast<uint32_t>(mmc >> 32U);
                qx = xUb[curIdx]; qy = yUb[curIdx]; qz = zUb[curIdx];
            }
            if (s < npoint) outUb[s++] = static_cast<int32_t>(curIdx);
            for (; s < npoint; ++s) outUb[s] = 0;
        } else {

            float q2 = 0.5f * (x0 * x0 + y0 * y0 + z0 * z0);
            float nx = -x0, ny = -y0, nz = -z0;
            vadds(distUb, r2Ub, q2, rVadds, 1, 1, 8, 8);
            vaxpy(distUb, xUb, nx, rVaxpy, 1, 1, 8, 8);
            vaxpy(distUb, yUb, ny, rVaxpy, 1, 1, 8, 8);
            vaxpy(distUb, zUb, nz, rVaxpy, 1, 1, 8, 8);

            auto *mdA = reinterpret_cast<__ubuf__ float *>(offMdA);
            set_vector_mask(~0ULL, ~0ULL);
            vor(reinterpret_cast<__ubuf__ uint16_t *>(offMdA), reinterpret_cast<__ubuf__ uint16_t *>(offDist),
                reinterpret_cast<__ubuf__ uint16_t *>(offDist), rVmin, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, ~0ULL);
            if ((n & 63U) != 0U) {
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, ~0ULL << (n & 63U));
                float zf = 0.0f;
                vector_dup(mdA + (n & ~63U), zf, 1, 1, 1, 8, 0);
                set_vector_mask(0ULL, ~0ULL);
                pipe_barrier(PIPE_V);
            } else {
                pipe_barrier(PIPE_V);
            }
            if (useVcgmax) {
                vcgmax(vcgUb, mdA, dataReps, 1, 1, 8);
                pipe_barrier(PIPE_V);
                vcmax(rwUb, vcgUb, blkReps, 1, 1, 8, Order_t::ONLY_INDEX);
            } else {
                vcmax(rwUb, mdA, dataReps, 1, 1, 8, Order_t::ONLY_INDEX);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outUb[0] = 0;
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
            uint32_t mdOff = offMdA;
            s = 1U;

            const uint32_t ck1 = (n > 512U && npoint >= 64U) ? ((n > 1024U) ? ((15U * npoint) / 32U) : ((15U * npoint) / 32U)) : end;
            uint32_t limit = ck1;

            for (;;) {
                #pragma unroll 1
                for (; s < limit && static_cast<int32_t>(mmc) > 0; ++s) {
                    const uint32_t curIdx = useVcgmax
                        ? ScanBlockFp32(reinterpret_cast<const __ubuf__ float *>(mdOff), static_cast<uint32_t>(mmc >> 32U), static_cast<uint32_t>(mmc))
                        : static_cast<uint32_t>(mmc >> 32U);
                    q2 = r2Ub[curIdx];
                    nx = -xUb[curIdx];
                    vadds(distUb, r2Ub, q2, rVadds, 1, 1, 8, 8);
                    ny = -yUb[curIdx];
                    vaxpy(distUb, xUb, nx, rVaxpy, 1, 1, 8, 8);
                    nz = -zUb[curIdx];
                    vaxpy(distUb, yUb, ny, rVaxpy, 1, 1, 8, 8);
                    vaxpy(distUb, zUb, nz, rVaxpy, 1, 1, 8, 8);
                    const uint32_t nextMd = mdOff ^ offMdA ^ offMdB;
                    vmin(reinterpret_cast<__ubuf__ float *>(nextMd), reinterpret_cast<__ubuf__ float *>(mdOff),
                         distUb, rVmin, 1, 1, 1, 8, 8, 8);
                    mdOff = nextMd;
                    if (useVcgmax) {
                        vcgmax(vcgUb, reinterpret_cast<__ubuf__ float *>(mdOff), dataReps, 1, 1, 8);
                        pipe_barrier(PIPE_V);
                        vcmax(rwUb, vcgUb, blkReps, 1, 1, 8, Order_t::ONLY_INDEX);
                    } else {
                        vcmax(rwUb, reinterpret_cast<__ubuf__ float *>(mdOff), dataReps, 1, 1, 8, Order_t::ONLY_INDEX);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    outUb[s] = static_cast<int32_t>(curIdx);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    mmc = static_cast<uint64_t>(get_max_min_cnt());
                }
                if (s < limit || limit == end || static_cast<int32_t>(mmc) <= 0) {
                    break;
                }

                const uint32_t winVal0 = static_cast<uint32_t>(mmc);
                const float cut = __builtin_bit_cast(float, winVal0) * ((n > 1024U) ? 0.42f : 0.43f);
                const uint32_t cutBits = __builtin_bit_cast(uint32_t, cut);
                bool compactDone = false;
                if (cutBits >= 0x00800000U && cutBits < 0x7F000000U) {
                    if (!initIdxDone) {
                        auto *i64 = reinterpret_cast<__ubuf__ uint64_t *>(offInitIdx);
                        i64[0] = (1ULL << 32) | 0ULL; i64[1] = (3ULL << 32) | 2ULL;
                        i64[2] = (5ULL << 32) | 4ULL; i64[3] = (7ULL << 32) | 6ULL;
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        auto *i32 = reinterpret_cast<__ubuf__ int32_t *>(offInitIdx);
                        set_mask_count();
                        for (uint32_t cnt = 8U; cnt < n; cnt <<= 1U) {
                            int32_t add = static_cast<int32_t>(cnt);
                            set_vector_mask(0ULL, cnt);
                            vadds(i32 + cnt, i32, add, 1, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                        initIdxDone = true;
                    }
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    AscendC::CompareScalarCompute(reinterpret_cast<__ubuf__ uint8_t *>(offSelMask),
                                                  reinterpret_cast<__ubuf__ float *>(mdOff), cut,
                                                  AscendC::CMPMODE::GE, static_cast<uint32_t>(dataReps) * 64U);
                    pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0ULL, n);
                    auto *cmask = reinterpret_cast<__ubuf__ uint32_t *>(offSelMask);
                    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offS1MdA), reinterpret_cast<__ubuf__ uint32_t *>(mdOff), cmask, 1, 1, 0, 8, 0);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    uint32_t curIdx = ScanBlockFp32(reinterpret_cast<const __ubuf__ float *>(mdOff), static_cast<uint32_t>(mmc >> 32U), winVal0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    const uint32_t kept = static_cast<uint32_t>(get_rsvd_cnt());
                    if (kept > 0U && kept <= 512U) {
                        set_mask_norm();
                        set_vector_mask(0ULL, ~0ULL);
                        {
                            float zf = 0.0f;
                            vector_dup(reinterpret_cast<__ubuf__ float *>(offS1R2), zf, 80, 1, 1, 8, 0);
                            const uint32_t tailS = kept & ~63U;
                            const uint8_t tReps = static_cast<uint8_t>(13U - 1U - (tailS >> 6U));
                            if (tReps > 0U) vector_dup(reinterpret_cast<__ubuf__ float *>(offS1MdA) + tailS + 64U, zf, tReps, 1, 1, 8, 0);
                            if ((kept & 63U) != 0U) {
                                set_vector_mask(0ULL, ~0ULL << (kept & 63U));
                                vector_dup(reinterpret_cast<__ubuf__ float *>(offS1MdA) + tailS, zf, 1, 1, 1, 8, 0);
                                set_vector_mask(0ULL, ~0ULL);
                            }
                            vector_dup(reinterpret_cast<__ubuf__ float *>(offS1MdB), zf, 13, 1, 1, 8, 0);
                        }
                        pipe_barrier(PIPE_V);
                        set_mask_count();
                        set_vector_mask(0ULL, n);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offS1R2),  reinterpret_cast<__ubuf__ uint32_t *>(offR2), cmask, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offS1X),   reinterpret_cast<__ubuf__ uint32_t *>(offX),  cmask, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offS1Y),   reinterpret_cast<__ubuf__ uint32_t *>(offY),  cmask, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offS1Z),   reinterpret_cast<__ubuf__ uint32_t *>(offZ),  cmask, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offS1Idx), reinterpret_cast<__ubuf__ uint32_t *>(offInitIdx), cmask, 1, 1, 0, 8, 0);
                        pipe_barrier(PIPE_V);

                        set_mask_norm();
                        set_vector_mask(0ULL, ~0ULL);
                        const uint8_t s1Reps = static_cast<uint8_t>((kept + 63U) >> 6U);
                        auto *tR2 = reinterpret_cast<__ubuf__ float *>(offS1R2);
                        auto *tX  = reinterpret_cast<__ubuf__ float *>(offS1X);
                        auto *tY  = reinterpret_cast<__ubuf__ float *>(offS1Y);
                        auto *tZ  = reinterpret_cast<__ubuf__ float *>(offS1Z);
                        const auto *tIdx = reinterpret_cast<const __ubuf__ uint32_t *>(offS1Idx);
                        uint32_t s1MdOff = offS1MdA;
                        const uint32_t firstStep = s;
                        q2 = r2Ub[curIdx]; nx = -xUb[curIdx]; ny = -yUb[curIdx]; nz = -zUb[curIdx];
                        bool ok = true;
                        #pragma unroll 1
                        for (; s < end; ++s) {
                            vadds(distUb, tR2, q2, 15, 1, 1, 8, 8);
                            vaxpy(distUb, tX, nx, 19, 1, 1, 8, 8);
                            vaxpy(distUb, tY, ny, 19, 1, 1, 8, 8);
                            vaxpy(distUb, tZ, nz, 19, 1, 1, 8, 8);
                            const uint32_t nextS1 = s1MdOff ^ offS1MdA ^ offS1MdB;
                            vmin(reinterpret_cast<__ubuf__ float *>(nextS1), reinterpret_cast<__ubuf__ float *>(s1MdOff),
                                 distUb, 13, 1, 1, 1, 8, 8, 8);
                            s1MdOff = nextS1;
                            vcmax(rwUb, reinterpret_cast<__ubuf__ float *>(s1MdOff), s1Reps, 1, 1, 8, Order_t::ONLY_INDEX);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            outUb[s] = static_cast<int32_t>(curIdx);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            const uint64_t smmc = static_cast<uint64_t>(get_max_min_cnt());
                            const uint32_t wv = static_cast<uint32_t>(smmc);
                            if (static_cast<int32_t>(wv) < static_cast<int32_t>(cutBits) || wv >= 0x7F800000U) {
                                ok = false;
                                break;
                            }
                            const uint32_t lane = static_cast<uint32_t>(smmc >> 32U);
                            curIdx = tIdx[lane];
                            q2 = tR2[lane]; nx = -tX[lane]; ny = -tY[lane]; nz = -tZ[lane];
                        }
                        if (ok) {
                            outUb[end] = static_cast<int32_t>(curIdx);
                            s = npoint;
                            compactDone = true;
                        } else {

                            auto *mdFull = reinterpret_cast<__ubuf__ float *>(mdOff);
                            for (uint32_t i = firstStep; i <= s; ++i) {
                                const uint32_t ri = static_cast<uint32_t>(outUb[i]);
                                float rq2 = r2Ub[ri];
                                float rnx = -xUb[ri];
                                float rny = -yUb[ri];
                                float rnz = -zUb[ri];
                                vadds(distUb, r2Ub, rq2, rVadds, 1, 1, 8, 8);
                                vaxpy(distUb, xUb, rnx, rVaxpy, 1, 1, 8, 8);
                                vaxpy(distUb, yUb, rny, rVaxpy, 1, 1, 8, 8);
                                vaxpy(distUb, zUb, rnz, rVaxpy, 1, 1, 8, 8);
                                vmin(mdFull, mdFull, distUb, rVmin, 1, 1, 1, 8, 8, 8);
                                pipe_barrier(PIPE_V);
                            }
                            vcgmax(vcgUb, mdFull, dataReps, 1, 1, 8);
                            pipe_barrier(PIPE_V);
                            vcmax(rwUb, vcgUb, blkReps, 1, 1, 8, Order_t::ONLY_INDEX);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            mmc = static_cast<uint64_t>(get_max_min_cnt());
                            ++s;
                        }
                    }
                }
                if (compactDone) {
                    break;
                }
                set_mask_norm();
                set_vector_mask(0ULL, ~0ULL);
                limit = end;
            }
            if (s < npoint) {
                if (static_cast<int32_t>(mmc) > 0) {
                    const uint32_t lastIdx = useVcgmax
                        ? ScanBlockFp32(reinterpret_cast<const __ubuf__ float *>(mdOff), static_cast<uint32_t>(mmc >> 32U), static_cast<uint32_t>(mmc))
                        : static_cast<uint32_t>(mmc >> 32U);
                    outUb[s++] = static_cast<int32_t>(lastIdx);
                }
                for (; s < npoint; ++s) {
                    outUb[s] = 0;
                }
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint64_t idxOff = static_cast<uint64_t>(b) * npoint;
        const uint32_t idxBytes = npoint * sizeof(int32_t);
        if (((idxOff * 4ULL) & 31ULL) == 0ULL && (idxBytes & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                            reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, idxBytes >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                                      reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, idxBytes, 0, 0, 0, 0);
        }
        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunFp16(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
    const uint32_t batchSize = tp->batch;
    const uint32_t n = tp->n;
    const uint32_t npoint = tp->k;
    const uint32_t blockIdx = AscendC::GetBlockIdx();
    const uint32_t blockDim = AscendC::GetBlockNum();
    if (blockIdx >= batchSize || npoint == 0U || n == 0U) {
        return;
    }

    constexpr uint32_t kStride = 5120U;
    constexpr uint32_t offX       = 512U;
    constexpr uint32_t offY       = offX + kStride;
    constexpr uint32_t offZ       = offY + kStride;
    constexpr uint32_t offDist    = offZ + kStride;
    constexpr uint32_t offDx      = offDist + kStride + 256U;
    constexpr uint32_t offMdA     = offDx + kStride;
    constexpr uint32_t offRw      = (offMdA + kStride + 511U) & ~511U;
    constexpr uint32_t offSelMask = offRw + 512U;
    constexpr uint32_t offRaw     = offSelMask + 512U;
    constexpr uint32_t offMask    = offRaw + 12288U;
    constexpr uint32_t offOutIdx  = offMask + 1024U;
    constexpr uint32_t offInitIdx = offOutIdx + 8192U;

    constexpr uint32_t offDy      = 65536U;
    constexpr uint32_t offMdB     = 65536U + kStride + 256U;
    constexpr uint32_t offS1X     = 76800U;
    constexpr uint32_t offS1Y     = offS1X + 2048U;
    constexpr uint32_t offS1Z     = offS1Y + 2048U;
    constexpr uint32_t offS1MdA   = offS1Z + 2048U + 256U;
    constexpr uint32_t offS1Idx   = offS1MdA + 4096U;

    constexpr uint32_t offDz      = 131072U;
    constexpr uint32_t offS1MdB   = 131072U + kStride + 256U;

    auto *xUb    = reinterpret_cast<__ubuf__ half *>(offX);
    auto *yUb    = reinterpret_cast<__ubuf__ half *>(offY);
    auto *zUb    = reinterpret_cast<__ubuf__ half *>(offZ);
    auto *distUb = reinterpret_cast<__ubuf__ half *>(offDist);
    auto *dxUb   = reinterpret_cast<__ubuf__ half *>(offDx);
    auto *dyUb   = reinterpret_cast<__ubuf__ half *>(offDy);
    auto *dzUb   = reinterpret_cast<__ubuf__ half *>(offDz);
    auto *rwUb   = reinterpret_cast<__ubuf__ half *>(offRw);
    auto *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    auto *outUb  = reinterpret_cast<__ubuf__ volatile int32_t *>(offOutIdx);
    auto *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);

    const uint8_t dataReps = static_cast<uint8_t>((n + 127U) >> 7U);
    const uint8_t rA = (dataReps <= 4U) ? 6U : (dataReps <= 8U) ? 8U : dataReps;
    const uint8_t rB = (dataReps <= 4U) ? 5U : rA;
    const uint8_t rZ = (dataReps <= 4U) ? 10U : rA;
    const uint8_t rAdd = (dataReps > 15U) ? dataReps : 15U;
    const uint8_t rMin = (dataReps > 13U) ? dataReps : 13U;
    const uint8_t padReps = (rAdd > rZ) ? rAdd : rZ;

    {
        auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(offMask);
        set_mask_norm();
        set_vector_mask(0ULL, 0x9249249249249249ULL);
        vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x2492492492492492ULL);
        vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 0x4924924924924924ULL);
        vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        if (n > 512U) {
            set_vector_mask(0x00000000FFFFFFFFULL, ~0ULL);
            auto *m16 = reinterpret_cast<__ubuf__ uint16_t *>(offMask);
            vor(m16 + 96U, m16, m16, 4, 1, 1, 1, 6, 0, 0);
            pipe_barrier(PIPE_V);
        }
    }
    bool initIdxDone = false;

    const uint32_t rawBytes = 3U * n * sizeof(half);
    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
        if (npoint == 1U) {
            outUb[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(
                reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b)),
                reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
            if (b + blockDim < batchSize) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            continue;
        }

        const uint64_t ptsOff = static_cast<uint64_t>(b) * n * 3ULL;
        if ((rawBytes & 31U) == 0U && ((ptsOff * 2ULL) & 31ULL) == 0ULL) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRaw),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + ptsOff),
                            0, 1, rawBytes >> 5U, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b16(reinterpret_cast<__ubuf__ void *>(offRaw),
                                      reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + ptsOff),
                                      0, 1, rawBytes, 0, 0, 0, 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        {
            half zh = static_cast<half>(0.0f);
            vector_dup(xUb, zh, rA, 1, 1, 8, 0);
            vector_dup(yUb, zh, rA, 1, 1, 8, 0);
            vector_dup(zUb, zh, rA, 1, 1, 8, 0);
            vector_dup(dxUb, zh, padReps, 1, 1, 8, 0);
            vector_dup(dyUb, zh, padReps, 1, 1, 8, 0);
            vector_dup(dzUb, zh, padReps, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ half *>(offMdA), zh, rMin, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ half *>(offMdB), zh, rMin, 1, 1, 8, 0);
            pipe_barrier(PIPE_V);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0ULL, 3U * n);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offX), reinterpret_cast<__ubuf__ uint16_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offY), reinterpret_cast<__ubuf__ uint16_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offZ), reinterpret_cast<__ubuf__ uint16_t *>(offRaw),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        half negPx0 = static_cast<half>(-static_cast<float>(rawPtr[0]));
        half negPy0 = static_cast<half>(-static_cast<float>(rawPtr[1]));
        half negPz0 = static_cast<half>(-static_cast<float>(rawPtr[2]));
        pipe_barrier(PIPE_V);
        half negOne = static_cast<half>(-1.0f);
        vmuls(rawPtr, rawPtr, negOne, 1, 1, 1, 8, 8);

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        auto *mdA = reinterpret_cast<__ubuf__ half *>(offMdA);
        vadds(dxUb, xUb, negPx0, rA, 1, 1, 8, 8);
        vadds(dyUb, yUb, negPy0, rB, 1, 1, 8, 8);
        vadds(dzUb, zUb, negPz0, rB, 1, 1, 8, 8);
        vmul(dxUb, dxUb, dxUb, rA, 1, 1, 1, 8, 8, 8);
        vmul(dyUb, dyUb, dyUb, rA, 1, 1, 1, 8, 8, 8);
        vmul(dzUb, dzUb, dzUb, rZ, 1, 1, 1, 8, 8, 8);
        vadd(dxUb, dxUb, dyUb, rAdd, 1, 1, 1, 8, 8, 8);
        vadd(mdA, dxUb, dzUb, rAdd, 1, 1, 1, 8, 8, 8);
        if ((n & 127U) != 0U) {
            pipe_barrier(PIPE_V);
            const uint32_t rem = n & 127U;
            const uint64_t loM = (rem < 64U) ? (~0ULL << rem) : 0ULL;
            const uint64_t hiM = (rem < 64U) ? ~0ULL : (~0ULL << (rem - 64U));
            set_vector_mask(hiM, loM);
            half zh = static_cast<half>(0.0f);
            vector_dup(mdA + (n & ~127U), zh, 1, 1, 1, 8, 0);
            set_vector_mask(~0ULL, ~0ULL);
            pipe_barrier(PIPE_V);
        }
        vcmax(rwUb, mdA, dataReps, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        outUb[0] = 0;
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
        uint32_t lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
        uint32_t curIdx = ((lastWinVal & 0x7FFFU) == 0U) ? 0U : static_cast<uint32_t>(mmc >> 32U);
        uint32_t mdOff = offMdA;
        uint32_t s = 1U;
        const uint32_t end = npoint - 1U;
        const uint32_t ck1 = (n > 512U && npoint >= 64U) ? ((15U * npoint) / 32U) : end;
        uint32_t limit = ck1;

        if ((lastWinVal & 0x7FFFU) != 0U) {
            for (;;) {
                #pragma unroll 1
                for (; s < limit; ++s) {
                    const uint32_t base3 = curIdx * 3U;
                    half negPx = rawPtr[base3];
                    half negPy = rawPtr[base3 + 1U];
                    half negPz = rawPtr[base3 + 2U];
                    vadds(dxUb, xUb, negPx, rA, 1, 1, 8, 8);
                    vadds(dyUb, yUb, negPy, rB, 1, 1, 8, 8);
                    vadds(dzUb, zUb, negPz, rB, 1, 1, 8, 8);
                    vmul(dxUb, dxUb, dxUb, rA, 1, 1, 1, 8, 8, 8);
                    vmul(dyUb, dyUb, dyUb, rA, 1, 1, 1, 8, 8, 8);
                    vmul(dzUb, dzUb, dzUb, rZ, 1, 1, 1, 8, 8, 8);
                    vadd(dxUb, dxUb, dyUb, rAdd, 1, 1, 1, 8, 8, 8);
                    vadd(distUb, dxUb, dzUb, rAdd, 1, 1, 1, 8, 8, 8);
                    const uint32_t nextMd = mdOff ^ offMdA ^ offMdB;
                    vmin(reinterpret_cast<__ubuf__ half *>(nextMd), reinterpret_cast<__ubuf__ half *>(mdOff),
                         distUb, rMin, 1, 1, 1, 8, 8, 8);
                    mdOff = nextMd;
                    vcmax(rwUb, reinterpret_cast<__ubuf__ half *>(mdOff), dataReps, 1, 1, 8, Order_t::ONLY_INDEX);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    outUb[s] = static_cast<int32_t>(curIdx);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    mmc = static_cast<uint64_t>(get_max_min_cnt());
                    lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                    if ((lastWinVal & 0x7FFFU) == 0U) {
                        curIdx = 0U;
                        ++s;
                        limit = end;
                        break;
                    }
                    curIdx = static_cast<uint32_t>(mmc >> 32U);
                }
                if (s < limit || limit == end || (lastWinVal & 0x7FFFU) == 0U || lastWinVal >= 0x7C00U) {
                    break;
                }

                const float wf = static_cast<float>(__builtin_bit_cast(half, static_cast<uint16_t>(lastWinVal)));
                const half cutH = static_cast<half>(wf * 0.43f);
                const uint32_t cutBits = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, cutH));
                bool compactDone = false;
                if (cutBits >= 0x0400U && cutBits < 0x7C00U) {
                    if (!initIdxDone) {
                        auto *i64 = reinterpret_cast<__ubuf__ uint64_t *>(offInitIdx);
                        i64[0] = 0x0003000200010000ULL; i64[1] = 0x0007000600050004ULL;
                        i64[2] = 0x000B000A00090008ULL; i64[3] = 0x000F000E000D000CULL;
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                        auto *i16 = reinterpret_cast<__ubuf__ int16_t *>(offInitIdx);
                        set_mask_count();
                        for (uint32_t cnt = 16U; cnt < n; cnt <<= 1U) {
                            int16_t add = static_cast<int16_t>(cnt);
                            set_vector_mask(0ULL, cnt);
                            vadds(i16 + cnt, i16, add, 1, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                        initIdxDone = true;
                    }
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    AscendC::CompareScalarCompute(reinterpret_cast<__ubuf__ uint8_t *>(offSelMask),
                                                  reinterpret_cast<__ubuf__ half *>(mdOff), cutH,
                                                  AscendC::CMPMODE::GE, static_cast<uint32_t>(dataReps) * 128U);
                    pipe_barrier(PIPE_V);
                    set_mask_count();
                    set_vector_mask(0ULL, n);
                    auto *cmask = reinterpret_cast<__ubuf__ uint16_t *>(offSelMask);
                    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offS1MdA), reinterpret_cast<__ubuf__ uint16_t *>(mdOff), cmask, 1, 1, 0, 8, 0);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    const uint32_t kept = static_cast<uint32_t>(get_rsvd_cnt());
                    if (kept > 0U && kept <= 512U) {
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offS1X),   reinterpret_cast<__ubuf__ uint16_t *>(offX), cmask, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offS1Y),   reinterpret_cast<__ubuf__ uint16_t *>(offY), cmask, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offS1Z),   reinterpret_cast<__ubuf__ uint16_t *>(offZ), cmask, 1, 1, 0, 8, 0);
                        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(offS1Idx), reinterpret_cast<__ubuf__ uint16_t *>(offInitIdx), cmask, 1, 1, 0, 8, 0);
                        pipe_barrier(PIPE_V);

                        set_mask_norm();
                        set_vector_mask(~0ULL, ~0ULL);
                        const uint8_t s1Reps = static_cast<uint8_t>((kept + 127U) >> 7U);
                        auto *tX = reinterpret_cast<__ubuf__ half *>(offS1X);
                        auto *tY = reinterpret_cast<__ubuf__ half *>(offS1Y);
                        auto *tZ = reinterpret_cast<__ubuf__ half *>(offS1Z);
                        auto *tMdA = reinterpret_cast<__ubuf__ half *>(offS1MdA);
                        const auto *tIdx = reinterpret_cast<const __ubuf__ uint16_t *>(offS1Idx);
                        {
                            half zh = static_cast<half>(0.0f);
                            const uint32_t tailS = kept & ~127U;
                            const uint8_t tReps = static_cast<uint8_t>(13U - 1U - (tailS >> 7U));
                            if (tReps > 0U) vector_dup(tMdA + tailS + 128U, zh, tReps, 1, 1, 8, 0);
                            vector_dup(reinterpret_cast<__ubuf__ half *>(offS1MdB), zh, 13, 1, 1, 8, 0);
                            const uint32_t rem = kept & 127U;
                            if (rem != 0U) {
                                const uint64_t loM = (rem < 64U) ? (~0ULL << rem) : 0ULL;
                                const uint64_t hiM = (rem < 64U) ? ~0ULL : (~0ULL << (rem - 64U));
                                set_vector_mask(hiM, loM);
                                vector_dup(tMdA + tailS, zh, 1, 1, 1, 8, 0);
                                vector_dup(tX + tailS, zh, 1, 1, 1, 8, 0);
                                vector_dup(tY + tailS, zh, 1, 1, 1, 8, 0);
                                vector_dup(tZ + tailS, zh, 1, 1, 1, 8, 0);
                                set_vector_mask(~0ULL, ~0ULL);
                            }
                            if (s1Reps < 6U) {
                                const uint8_t zc = static_cast<uint8_t>(6U - s1Reps);
                                vector_dup(tX + s1Reps * 128U, zh, zc, 1, 1, 8, 0);
                                vector_dup(tY + s1Reps * 128U, zh, zc, 1, 1, 8, 0);
                                vector_dup(tZ + s1Reps * 128U, zh, zc, 1, 1, 8, 0);
                            }
                            pipe_barrier(PIPE_V);
                        }
                        uint32_t s1MdOff = offS1MdA;
                        const uint32_t firstStep = s;
                        bool ok = true;
                        #pragma unroll 1
                        for (; s < end; ++s) {
                            const uint32_t base3 = curIdx * 3U;
                            half negPx = rawPtr[base3];
                            half negPy = rawPtr[base3 + 1U];
                            half negPz = rawPtr[base3 + 2U];
                            vadds(dxUb, tX, negPx, 6, 1, 1, 8, 8);
                            vadds(dyUb, tY, negPy, 5, 1, 1, 8, 8);
                            vadds(dzUb, tZ, negPz, 5, 1, 1, 8, 8);
                            vmul(dxUb, dxUb, dxUb, 6, 1, 1, 1, 8, 8, 8);
                            vmul(dyUb, dyUb, dyUb, 6, 1, 1, 1, 8, 8, 8);
                            vmul(dzUb, dzUb, dzUb, 10, 1, 1, 1, 8, 8, 8);
                            vadd(dxUb, dxUb, dyUb, 15, 1, 1, 1, 8, 8, 8);
                            vadd(distUb, dxUb, dzUb, 15, 1, 1, 1, 8, 8, 8);
                            const uint32_t nextS1 = s1MdOff ^ offS1MdA ^ offS1MdB;
                            vmin(reinterpret_cast<__ubuf__ half *>(nextS1), reinterpret_cast<__ubuf__ half *>(s1MdOff),
                                 distUb, 13, 1, 1, 1, 8, 8, 8);
                            s1MdOff = nextS1;
                            vcmax(rwUb, reinterpret_cast<__ubuf__ half *>(s1MdOff), s1Reps, 1, 1, 8, Order_t::ONLY_INDEX);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            outUb[s] = static_cast<int32_t>(curIdx);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            const uint64_t smmc = static_cast<uint64_t>(get_max_min_cnt());
                            lastWinVal = static_cast<uint32_t>(smmc) & 0xFFFFU;
                            if (lastWinVal < cutBits || lastWinVal >= 0x7C00U) {
                                ok = false;
                                break;
                            }
                            curIdx = static_cast<uint32_t>(tIdx[static_cast<uint32_t>(smmc >> 32U)]);
                        }
                        if (ok) {
                            outUb[end] = static_cast<int32_t>(curIdx);
                            s = npoint;
                            compactDone = true;
                        } else {
                            auto *mdFull = reinterpret_cast<__ubuf__ half *>(mdOff);
                            for (uint32_t i = firstStep; i <= s; ++i) {
                                const uint32_t b3 = static_cast<uint32_t>(outUb[i]) * 3U;
                                half rpx = rawPtr[b3];
                                half rpy = rawPtr[b3 + 1U];
                                half rpz = rawPtr[b3 + 2U];
                                vadds(dxUb, xUb, rpx, rA, 1, 1, 8, 8);
                                vadds(dyUb, yUb, rpy, rB, 1, 1, 8, 8);
                                vadds(dzUb, zUb, rpz, rB, 1, 1, 8, 8);
                                vmul(dxUb, dxUb, dxUb, rA, 1, 1, 1, 8, 8, 8);
                                vmul(dyUb, dyUb, dyUb, rA, 1, 1, 1, 8, 8, 8);
                                vmul(dzUb, dzUb, dzUb, rZ, 1, 1, 1, 8, 8, 8);
                                vadd(dxUb, dxUb, dyUb, rAdd, 1, 1, 1, 8, 8, 8);
                                vadd(distUb, dxUb, dzUb, rAdd, 1, 1, 1, 8, 8, 8);
                                vmin(mdFull, mdFull, distUb, rMin, 1, 1, 1, 8, 8, 8);
                                pipe_barrier(PIPE_V);
                            }
                            vcmax(rwUb, mdFull, dataReps, 1, 1, 8, Order_t::ONLY_INDEX);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            mmc = static_cast<uint64_t>(get_max_min_cnt());
                            lastWinVal = static_cast<uint32_t>(mmc) & 0xFFFFU;
                            ++s;
                            if ((lastWinVal & 0x7FFFU) == 0U) {
                                curIdx = 0U;
                                break;
                            }
                            curIdx = static_cast<uint32_t>(mmc >> 32U);
                        }
                    }
                }
                if (compactDone) {
                    break;
                }
                set_mask_norm();
                set_vector_mask(~0ULL, ~0ULL);
                limit = end;
            }
        }
        if (s < npoint) {
            outUb[s++] = static_cast<int32_t>(curIdx);
            for (; s < npoint; ++s) {
                outUb[s] = 0;
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint64_t idxOff = static_cast<uint64_t>(b) * npoint;
        const uint32_t idxBytes = npoint * sizeof(int32_t);
        if (((idxOff * 4ULL) & 31ULL) == 0ULL && (idxBytes & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                            reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, idxBytes >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                                      reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, idxBytes, 0, 0, 0, 0);
        }
        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunN64Fp32Generic(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    constexpr uint32_t kCount = 64U;
    constexpr uint32_t kBlockBytes = 32U;
    constexpr uint32_t kVecBytes = kCount * sizeof(float);
    constexpr uint32_t kRawBytes = 3U * kVecBytes;
    constexpr uint32_t kBankCycle = 512U;
    constexpr uint32_t kUbBankSpan = 65536U;
    constexpr uint32_t kRowBytes = kBankCycle;
    constexpr uint32_t kRowStride = kRowBytes / kBlockBytes;
    constexpr uint32_t kRowFloats = kRowBytes / sizeof(float);
    constexpr uint32_t kMatrixBlockStride = 2U;
    constexpr uint32_t kBroadcastBytes = kCount * kMatrixBlockStride * kBlockBytes;
    constexpr uint32_t kMatrixBytes = kCount * kRowBytes;

    constexpr uint32_t offX       = 512U + 256U;
    constexpr uint32_t offY       = offX + kVecBytes;
    constexpr uint32_t offZ       = offY + kVecBytes;
    constexpr uint32_t offRaw     = 1536U;
    constexpr uint32_t offRw      = 3072U + 256U;
    constexpr uint32_t offMask    = 3584U;
    constexpr uint32_t offOut     = 3840U;
    constexpr uint32_t offDx      = 4096U;
    constexpr uint32_t offDy      = offDx + kMatrixBytes;
    constexpr uint32_t offDz      = offDy + kMatrixBytes;
    constexpr uint32_t offMdA     = offDx;
    constexpr uint32_t offMdB     = offDy;
    constexpr uint32_t offD       = 2U * kUbBankSpan + kVecBytes;
    constexpr uint32_t offXb      = offD + kMatrixBytes + kVecBytes;
    constexpr uint32_t offYb      = offXb + kBroadcastBytes;
    constexpr uint32_t offZb      = offYb + kBroadcastBytes;
    constexpr uint32_t offMatrixX = offZb + kBroadcastBytes + kBlockBytes;
    auto Ub = [](uint32_t o) { return reinterpret_cast<__ubuf__ float *>(o); };

    const uint32_t blockIdx = AscendC::GetBlockIdx();
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRaw),
                    reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(blockIdx) * kRawBytes),
                    0, 1, kRawBytes / kBlockBytes, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    const uint32_t blockDim = AscendC::GetBlockNum();
    const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
    const uint32_t batchSize = tp->batch;
    const uint32_t npoint = tp->k;

    auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(offMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x0000000000249249ULL);
    vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000000492492ULL);
    vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000000924924ULL);
    vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    bool batch0AlreadyWaited = false;

    if (__builtin_expect(blockDim == 1U && batchSize == 2U && npoint <= 32U, false)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRaw + kRawBytes),
                        reinterpret_cast<__gm__ void *>(points + kRawBytes),
                        0, 1, kRawBytes / kBlockBytes, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOut);
        for (uint32_t q = 0U; q < npoint; ++q) out64[q] = 0ULL;

        if (__builtin_expect(npoint == 1U, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idx),
                                      reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, 8U, 0, 0, 0, 0);
            return;
        }

        constexpr uint32_t offX1 = offDx + 16384U;
        constexpr uint32_t offY1 = offX1 + kVecBytes;
        constexpr uint32_t offZ1 = offY1 + kVecBytes;
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        const auto *rawF0 = Ub(offRaw);
        float nx0 = -rawF0[0], ny0 = -rawF0[1], nz0 = -rawF0[2];
        set_mask_count();
        set_vector_mask(0ULL, 3U * kCount);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offX), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offY), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 64U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offZ), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 32U), 1, 1, 0, 8, 0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        const auto *rawF1 = Ub(offRaw + kRawBytes);
        float nx1 = -rawF1[0], ny1 = -rawF1[1], nz1 = -rawF1[2];
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offX1), reinterpret_cast<__ubuf__ uint32_t *>(offRaw + kRawBytes), reinterpret_cast<__ubuf__ uint32_t *>(offMask), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offY1), reinterpret_cast<__ubuf__ uint32_t *>(offRaw + kRawBytes), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 64U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offZ1), reinterpret_cast<__ubuf__ uint32_t *>(offRaw + kRawBytes), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 32U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);

        auto *d = Ub(offD);
        auto *rw = Ub(offRw);
        auto *r0Dx = Ub(offDx);
        auto *r0Dy = Ub(offDy + kVecBytes);
        auto *r0Dz = Ub(offDz + kVecBytes);
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vadds(r0Dx, Ub(offX), nx0, 1, 1, 1, 8, 8);
        vadds(r0Dx + kCount, Ub(offX1), nx1, 5, 1, 1, 8, 0);
        vadds(r0Dy, Ub(offY), ny0, 1, 1, 1, 8, 8);
        vadds(r0Dy + kCount, Ub(offY1), ny1, 4, 1, 1, 8, 0);
        vadds(r0Dz, Ub(offZ), nz0, 1, 1, 1, 8, 8);
        vadds(r0Dz + kCount, Ub(offZ1), nz1, 4, 1, 1, 8, 0);
        vmul(r0Dx, r0Dx, r0Dx, 6, 1, 1, 1, 8, 8, 8);
        vmul(r0Dy, r0Dy, r0Dy, 6, 1, 1, 1, 8, 8, 8);
        vmul(r0Dz, r0Dz, r0Dz, 10, 1, 1, 1, 8, 8, 8);
        vadd(r0Dx, r0Dx, r0Dy, 15, 1, 1, 1, 8, 8, 8);
        vadd(d, r0Dx, r0Dz, 15, 1, 1, 1, 8, 8, 8);
        vcmax(rw, d, 2, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const uint64_t mmcBoth = static_cast<uint64_t>(get_max_min_cnt());
        if (__builtin_expect(static_cast<int32_t>(mmcBoth) <= 0, true)) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            const uint32_t totalBytes = 2U * npoint * sizeof(int32_t);
            if ((totalBytes & 31U) == 0U) {
                copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx),
                                reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, totalBytes >> 5U, 0, 0);
            } else {
                copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idx),
                                          reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, totalBytes, 0, 0, 0, 0);
            }
            return;
        }
        batch0AlreadyWaited = true;
    }

    if (__builtin_expect(!batch0AlreadyWaited && batchSize <= blockDim && npoint == 16U, true)) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0ULL, 3U * kCount);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offX), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offY), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 64U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offZ), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 32U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        auto *coords16 = reinterpret_cast<__ubuf__ uint16_t *>(offX);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatrixX), coords16, coords16, 3,
            kMatrixBlockStride, 1, 1, kRowStride, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offXb), reinterpret_cast<__ubuf__ uint32_t *>(offX),
              kMatrixBlockStride, kRowStride, 24);
        set_vector_mask(0ULL, ~0ULL);
        auto *dx = Ub(offDx);
        auto *dy = Ub(offDy);
        auto *dz = Ub(offDz);
        auto *d = Ub(offD);
        auto *rw = Ub(offRw);
        auto *out = reinterpret_cast<__ubuf__ volatile int32_t *>(offOut);
        vsub(dx, Ub(offXb), Ub(offMatrixX), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
        vsub(dy, Ub(offYb), Ub(offMatrixX + kBankCycle), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
        vsub(dz, Ub(offZb), Ub(offMatrixX + 2U * kBankCycle), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
        vmul(d, dx, dx, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
        vmla(d, dy, dy, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
        vmla(d, dz, dz, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);

        vcmax(rw, d, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        out[0] = 0;
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
        if (static_cast<int32_t>(mmc) > 0) {
            uint32_t cur = static_cast<uint32_t>(mmc >> 32U);

            auto *mdA = Ub(offMdA);
            auto *mdB = Ub(offMdB);
            vmin(mdA, d, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rw, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[1] = static_cast<int32_t>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            cur = static_cast<int32_t>(mmc) > 0 ? static_cast<uint32_t>(mmc >> 32U) : 0U;

            #pragma unroll 6
            for (uint32_t s = 2U; s < 14U; s += 2U) {
                vmin(mdB, mdA, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rw, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                out[s] = static_cast<int32_t>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
                cur = static_cast<int32_t>(mmc) > 0 ? static_cast<uint32_t>(mmc >> 32U) : 0U;

                vmin(mdA, mdB, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rw, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                out[s + 1U] = static_cast<int32_t>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
                cur = static_cast<int32_t>(mmc) > 0 ? static_cast<uint32_t>(mmc >> 32U) : 0U;
            }
            vmin(mdB, mdA, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rw, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[14] = static_cast<int32_t>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            out[15] = static_cast<int32_t>(mmc) > 0 ? static_cast<int32_t>(mmc >> 32U) : 0;
        } else {
            auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOut);
            #pragma unroll 8
            for (uint32_t i = 0U; i < 8U; ++i) out64[i] = 0ULL;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(blockIdx) * 16ULL),
                        reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, 2, 0, 0);
        return;
    }

    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
        const uint32_t rawOff = batch0AlreadyWaited ? (offRaw + b * kRawBytes) : offRaw;
        if (!batch0AlreadyWaited) {
            if (b != blockIdx) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRaw),
                                reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(b) * kRawBytes),
                                0, 1, kRawBytes / kBlockBytes, 0, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
        if (__builtin_expect(npoint == 1U, false)) {
            reinterpret_cast<__ubuf__ volatile int32_t *>(offOut)[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b)),
                                      reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, 4U, 0, 0, 0, 0);
            if (b + blockDim < batchSize) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            continue;
        }
        const auto *rawF = Ub(rawOff);
        float nx0 = -rawF[0], ny0 = -rawF[1], nz0 = -rawF[2];
        set_mask_count();
        set_vector_mask(0ULL, 3U * kCount);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offX), reinterpret_cast<__ubuf__ uint32_t *>(rawOff), reinterpret_cast<__ubuf__ uint32_t *>(offMask), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offY), reinterpret_cast<__ubuf__ uint32_t *>(rawOff), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 64U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offZ), reinterpret_cast<__ubuf__ uint32_t *>(rawOff), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 32U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        auto *d = Ub(offD);
        auto *rw = Ub(offRw);
        auto *out = reinterpret_cast<__ubuf__ volatile int32_t *>(offOut);
        auto *r0Dx = Ub(offDx);
        auto *r0Dy = Ub(offDy + kVecBytes);
        auto *r0Dz = Ub(offDz + kVecBytes);
        vadds(r0Dx, Ub(offX), nx0, 6, 1, 1, 8, 0);
        vadds(r0Dy, Ub(offY), ny0, 5, 1, 1, 8, 0);
        vadds(r0Dz, Ub(offZ), nz0, 5, 1, 1, 8, 0);
        vmul(r0Dx, r0Dx, r0Dx, 6, 1, 1, 1, 8, 8, 8);
        vmul(r0Dy, r0Dy, r0Dy, 6, 1, 1, 1, 8, 8, 8);
        vmul(r0Dz, r0Dz, r0Dz, 10, 1, 1, 1, 8, 8, 8);
        vadd(r0Dx, r0Dx, r0Dy, 15, 1, 1, 1, 8, 8, 8);
        vadd(d, r0Dx, r0Dz, 15, 1, 1, 1, 8, 8, 8);
        vcmax(rw, d, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        out[0] = 0;
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
        uint32_t s = 1U;
        if (static_cast<int32_t>(mmc) > 0) {
            uint32_t cur = static_cast<uint32_t>(mmc >> 32U);
            set_vector_mask(~0ULL, ~0ULL);
            auto *coords16 = reinterpret_cast<__ubuf__ uint16_t *>(offX);
            vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatrixX), coords16, coords16, 3,
                kMatrixBlockStride, 1, 1, kRowStride, 8, 8);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offXb), reinterpret_cast<__ubuf__ uint32_t *>(offX),
                  kMatrixBlockStride, kRowStride, 24);
            set_vector_mask(0ULL, ~0ULL);
            auto *dx = Ub(offDx);
            auto *dy = Ub(offDy);
            auto *dz = Ub(offDz);
            vsub(dx, Ub(offXb + 64U), Ub(offMatrixX), kCount - 1U, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
            vsub(dy, Ub(offYb + 64U), Ub(offMatrixX + kBankCycle), kCount - 1U, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
            vsub(dz, Ub(offZb + 64U), Ub(offMatrixX + 2U * kBankCycle), kCount - 1U, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
            vmul(d + kRowFloats, dx, dx, kCount - 1U, 1, 1, 1, kRowStride, kRowStride, kRowStride);
            vmla(d + kRowFloats, dy, dy, kCount - 1U, 1, 1, 1, kRowStride, kRowStride, kRowStride);
            vmla(d + kRowFloats, dz, dz, kCount - 1U, 1, 1, 1, kRowStride, kRowStride, kRowStride);
            if (cur > 44U) {
                pipe_barrier(PIPE_V);
            }

            auto *mdA = Ub(offMdA);
            auto *mdB = Ub(offMdB);
            vmin(mdA, d, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rw, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[1] = static_cast<int32_t>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            s = 2U;
            #pragma unroll 1
            for (; s + 1U < npoint - 1U && static_cast<int32_t>(mmc) > 0; s += 2U) {
                cur = static_cast<uint32_t>(mmc >> 32U);
                vmin(mdB, mdA, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rw, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                out[s] = static_cast<int32_t>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
                if (static_cast<int32_t>(mmc) <= 0) { ++s; break; }
                cur = static_cast<uint32_t>(mmc >> 32U);
                vmin(mdA, mdB, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rw, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                out[s + 1U] = static_cast<int32_t>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
            }
            if (s < npoint - 1U && static_cast<int32_t>(mmc) > 0) {
                cur = static_cast<uint32_t>(mmc >> 32U);
                vmin(mdB, mdA, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rw, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                out[s++] = static_cast<int32_t>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
            }
            if (s < npoint && static_cast<int32_t>(mmc) > 0) {
                out[s++] = static_cast<int32_t>(mmc >> 32U);
            }
        }
        if (s == 1U && (npoint & 1U) == 0U) {
            auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOut);
            const uint32_t pairs = npoint >> 1U;
            for (uint32_t i = 0U; i < pairs; ++i) out64[i] = 0ULL;
        } else {
            for (; s < npoint; ++s) out[s] = 0;
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint64_t idxOff = static_cast<uint64_t>(b) * npoint;
        const uint32_t idxBytes = npoint * sizeof(int32_t);
        if (((idxOff * 4ULL) & 31ULL) == 0ULL && (idxBytes & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                            reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, idxBytes >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                                      reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, idxBytes, 0, 0, 0, 0);
        }
        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunN64Fp16Generic(GM_ADDR points, GM_ADDR idx, GM_ADDR tiling) {
    constexpr uint32_t kCount = 64U;
    constexpr uint32_t kRawBytes = 3U * kCount * sizeof(half);
    constexpr uint32_t offRaw = 256U;
    constexpr uint32_t offMask = 1024U;
    constexpr uint32_t offX = 1536U + 256U;
    constexpr uint32_t offY = 2048U + 256U;
    constexpr uint32_t offZ = 2560U + 256U;
    constexpr uint32_t offRw = 3584U;
    constexpr uint32_t offOutIdx = 4096U;
    constexpr uint32_t offXb = 4608U;
    constexpr uint32_t offYb = offXb + 2048U;
    constexpr uint32_t offZb = offYb + 2048U;
    constexpr uint32_t offMatDx = 12288U;
    constexpr uint32_t offMatDy = offMatDx + 16384U + 256U;
    constexpr uint32_t offMatDz = offMatDy + 16384U;
    constexpr uint32_t offMdA   = offMatDx;
    constexpr uint32_t offMat   = 65536U;
    constexpr uint32_t offMdB   = 131072U;

    auto *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    auto *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);
    auto *xUb = reinterpret_cast<__ubuf__ half *>(offX);
    auto *yUb = reinterpret_cast<__ubuf__ half *>(offY);
    auto *zUb = reinterpret_cast<__ubuf__ half *>(offZ);
    auto *mdA = reinterpret_cast<__ubuf__ half *>(offMdA);
    auto *mdB = reinterpret_cast<__ubuf__ half *>(offMdB);
    auto *rwUb = reinterpret_cast<__ubuf__ half *>(offRw);
    auto *outPtr = reinterpret_cast<__ubuf__ volatile int32_t *>(offOutIdx);
    auto *xb = reinterpret_cast<__ubuf__ half *>(offXb);
    auto *yb = reinterpret_cast<__ubuf__ half *>(offYb);
    auto *zb = reinterpret_cast<__ubuf__ half *>(offZb);
    auto *matDx = reinterpret_cast<__ubuf__ half *>(offMatDx);
    auto *matDy = reinterpret_cast<__ubuf__ half *>(offMatDy);
    auto *matDz = reinterpret_cast<__ubuf__ half *>(offMatDz);
    auto *matBase = reinterpret_cast<__ubuf__ half *>(offMat);

    const uint32_t blockIdx = AscendC::GetBlockIdx();
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                    reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(blockIdx) * 192ULL),
                    0, 1, kRawBytes / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskBuf);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    const uint32_t blockDim = AscendC::GetBlockNum();
    const auto *tp = reinterpret_cast<__gm__ const FurthestPointSampleTilingData *>(tiling);
    const uint32_t batchSize = tp->batch;
    const uint32_t npoint = tp->k;

    if (__builtin_expect(blockDim == 1U && batchSize == 2U && npoint <= 32U, false)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr + 192U),
                        reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + 192ULL),
                        0, 1, kRawBytes / 32U, 0, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

        if (__builtin_expect(npoint == 1U, false)) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            reinterpret_cast<__ubuf__ volatile uint64_t *>(offOutIdx)[0] = 0ULL;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idx),
                                      reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 8U, 0, 0, 0, 0);
            return;
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        half nx0 = static_cast<half>(-static_cast<float>(rawPtr[0]));
        half ny0 = static_cast<half>(-static_cast<float>(rawPtr[1]));
        half nz0 = static_cast<half>(-static_cast<float>(rawPtr[2]));
        set_mask_count();
        set_vector_mask(0ULL, 192U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        half nx1 = static_cast<half>(-static_cast<float>(rawPtr[192]));
        half ny1 = static_cast<half>(-static_cast<float>(rawPtr[193]));
        half nz1 = static_cast<half>(-static_cast<float>(rawPtr[194]));
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb + 64U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 192U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb + 64U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 192U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb + 64U), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr + 192U),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vadds(matDx, xUb, nx0, 1, 1, 1, 8, 8);
        vadds(matDy, yUb, ny0, 1, 1, 1, 8, 8);
        vadds(matDz, zUb, nz0, 1, 1, 1, 8, 8);
        set_vector_mask(~0ULL, 0ULL);
        vadds(matDx, xUb, nx1, 6, 1, 1, 8, 0);
        vadds(matDy, yUb, ny1, 5, 1, 1, 8, 0);
        vadds(matDz, zUb, nz1, 5, 1, 1, 8, 0);
        set_vector_mask(~0ULL, ~0ULL);
        vmul(matDx, matDx, matDx, 6, 1, 1, 1, 8, 8, 8);
        vmul(matDy, matDy, matDy, 6, 1, 1, 1, 8, 8, 8);
        vmul(matDz, matDz, matDz, 10, 1, 1, 1, 8, 8, 8);
        vadd(matDx, matDx, matDy, 15, 1, 1, 1, 8, 8, 8);
        vadd(matBase, matDx, matDz, 15, 1, 1, 1, 8, 8, 8);
        vcmax(rwUb, matBase, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOutIdx);
        for (uint32_t q = 0U; q < npoint; ++q) out64[q] = 0ULL;
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const uint64_t mmcBoth = static_cast<uint64_t>(get_max_min_cnt());
        if ((static_cast<uint32_t>(mmcBoth) & 0x7FFFU) != 0U) {
            for (uint32_t b = 0U; b < 2U; ++b) {
                auto *outB = outPtr + b * npoint;
                auto *xCur = xUb + b * 64U;
                auto *yCur = yUb + b * 64U;
                auto *zCur = zUb + b * 64U;
                set_mask_norm();
                set_vector_mask(0ULL, ~0ULL);
                vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(xb), reinterpret_cast<__ubuf__ uint16_t *>(xCur), 1, 8, 8);
                vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb), reinterpret_cast<__ubuf__ uint16_t *>(yCur), 1, 8, 8);
                vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(zb), reinterpret_cast<__ubuf__ uint16_t *>(zCur), 1, 8, 8);
                vsub(matDx, xCur, xb, 64, 1, 1, 0, 4, 0, 1);
                vsub(matDy, yCur, yb, 64, 1, 1, 0, 4, 0, 1);
                vsub(matDz, zCur, zb, 64, 1, 1, 0, 4, 0, 1);
                set_vector_mask(~0ULL, ~0ULL);
                vmul(matBase, matDx, matDx, 32, 1, 1, 1, 8, 8, 8);
                vmla(matBase, matDy, matDy, 32, 1, 1, 1, 8, 8, 8);
                vmla(matBase, matDz, matDz, 32, 1, 1, 1, 8, 8, 8);
                set_vector_mask(0ULL, ~0ULL);
                vcmax(rwUb, matBase, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                outB[0] = 0;
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
                if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
                    uint32_t row = static_cast<uint32_t>(mmc >> 32U);
                    uint32_t mdOff = offMdA;
                    vmin(mdA, matBase, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
                    vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    outB[1] = static_cast<int32_t>(row);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    mmc = static_cast<uint64_t>(get_max_min_cnt());
                    uint32_t s = 2U;
                    #pragma unroll 1
                    for (; s < npoint - 1U && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U; ++s) {
                        row = static_cast<uint32_t>(mmc >> 32U);
                        const uint32_t nextOff = mdOff ^ offMdA ^ offMdB;
                        vmin(reinterpret_cast<__ubuf__ half *>(nextOff), reinterpret_cast<__ubuf__ half *>(mdOff),
                             matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
                        mdOff = nextOff;
                        vcmax(rwUb, reinterpret_cast<__ubuf__ half *>(mdOff), 1, 1, 1, 8, Order_t::ONLY_INDEX);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        outB[s] = static_cast<int32_t>(row);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                        mmc = static_cast<uint64_t>(get_max_min_cnt());
                    }
                    if (s < npoint && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
                        outB[s++] = static_cast<int32_t>(mmc >> 32U);
                    }
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint32_t totalBytes = 2U * npoint * sizeof(int32_t);
        if ((totalBytes & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx),
                            reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, totalBytes >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(idx),
                                      reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, totalBytes, 0, 0, 0, 0);
        }
        return;
    }

    if (__builtin_expect(batchSize <= blockDim && npoint == 16U, true)) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        set_mask_count();
        set_vector_mask(0ULL, 192U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(xb), reinterpret_cast<__ubuf__ uint16_t *>(xUb), 1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb), reinterpret_cast<__ubuf__ uint16_t *>(yUb), 1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(zb), reinterpret_cast<__ubuf__ uint16_t *>(zUb), 1, 8, 8);
        vsub(matDx, xUb, xb, 64, 1, 1, 0, 4, 0, 1);
        vsub(matDy, yUb, yb, 64, 1, 1, 0, 4, 0, 1);
        vsub(matDz, zUb, zb, 64, 1, 1, 0, 4, 0, 1);
        set_vector_mask(~0ULL, ~0ULL);
        vmul(matBase, matDx, matDx, 32, 1, 1, 1, 8, 8, 8);
        vmla(matBase, matDy, matDy, 32, 1, 1, 1, 8, 8, 8);
        vmla(matBase, matDz, matDz, 32, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, ~0ULL);
        vcmax(rwUb, matBase, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        outPtr[0] = 0;
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
        if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
            uint32_t row = static_cast<uint32_t>(mmc >> 32U);
            vmin(mdA, matBase, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outPtr[1] = static_cast<int32_t>(row);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            row = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<uint32_t>(mmc >> 32U) : 0U;

            #pragma unroll 6
            for (uint32_t s = 2U; s < 14U; s += 2U) {
                vmin(mdB, mdA, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rwUb, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                outPtr[s] = static_cast<int32_t>(row);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
                row = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<uint32_t>(mmc >> 32U) : 0U;

                vmin(mdA, mdB, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
                vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                outPtr[s + 1U] = static_cast<int32_t>(row);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
                row = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<uint32_t>(mmc >> 32U) : 0U;
            }
            vmin(mdB, mdA, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outPtr[14] = static_cast<int32_t>(row);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            outPtr[15] = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<int32_t>(mmc >> 32U) : 0;
        } else {
            auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOutIdx);
            #pragma unroll 8
            for (uint32_t i = 0U; i < 8U; ++i) out64[i] = 0ULL;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(blockIdx) * 16ULL),
                        reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 2, 0, 0);
        return;
    }

    for (uint32_t b = blockIdx; b < batchSize; b += blockDim) {
        if (b != blockIdx) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                            reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(b) * 192ULL),
                            0, 1, kRawBytes / 32U, 0, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        if (__builtin_expect(npoint == 1U, false)) {
            outPtr[0] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(b)),
                                      reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 4U, 0, 0, 0, 0);
            if (b + blockDim < batchSize) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            }
            continue;
        }
        half nx0 = static_cast<half>(-static_cast<float>(rawPtr[0]));
        half ny0 = static_cast<half>(-static_cast<float>(rawPtr[1]));
        half nz0 = static_cast<half>(-static_cast<float>(rawPtr[2]));
        set_mask_count();
        set_vector_mask(0ULL, 192U);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
                  reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vadds(matDx, xUb, nx0, 6, 1, 1, 8, 0);
        vadds(matDy, yUb, ny0, 5, 1, 1, 8, 0);
        vadds(matDz, zUb, nz0, 5, 1, 1, 8, 0);
        vmul(matDx, matDx, matDx, 6, 1, 1, 1, 8, 8, 8);
        vmul(matDy, matDy, matDy, 6, 1, 1, 1, 8, 8, 8);
        vmul(matDz, matDz, matDz, 10, 1, 1, 1, 8, 8, 8);
        vadd(matDx, matDx, matDy, 15, 1, 1, 1, 8, 8, 8);
        vadd(matBase, matDx, matDz, 15, 1, 1, 1, 8, 8, 8);
        vcmax(rwUb, matBase, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        outPtr[0] = 0;
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
        uint32_t s = 1U;
        if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
            uint32_t row = static_cast<uint32_t>(mmc >> 32U);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(xb), reinterpret_cast<__ubuf__ uint16_t *>(xUb), 1, 8, 8);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb), reinterpret_cast<__ubuf__ uint16_t *>(yUb), 1, 8, 8);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(zb), reinterpret_cast<__ubuf__ uint16_t *>(zUb), 1, 8, 8);
            vsub(matDx, xUb, xb, 64, 1, 1, 0, 4, 0, 1);
            vsub(matDy, yUb, yb, 64, 1, 1, 0, 4, 0, 1);
            vsub(matDz, zUb, zb, 64, 1, 1, 0, 4, 0, 1);
            set_vector_mask(~0ULL, ~0ULL);
            vmul(matBase, matDx, matDx, 32, 1, 1, 1, 8, 8, 8);
            vmla(matBase, matDy, matDy, 32, 1, 1, 1, 8, 8, 8);
            vmla(matBase, matDz, matDz, 32, 1, 1, 1, 8, 8, 8);
            set_vector_mask(0ULL, ~0ULL);
            if (row > 24U) {
                pipe_barrier(PIPE_V);
            }
            uint32_t mdOff = offMdA;
            vmin(mdA, matBase, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outPtr[1] = static_cast<int32_t>(row);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            s = 2U;
            #pragma unroll 1
            for (; s < npoint - 1U && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U; ++s) {
                row = static_cast<uint32_t>(mmc >> 32U);
                const uint32_t nextOff = mdOff ^ offMdA ^ offMdB;
                vmin(reinterpret_cast<__ubuf__ half *>(nextOff), reinterpret_cast<__ubuf__ half *>(mdOff),
                     matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
                mdOff = nextOff;
                vcmax(rwUb, reinterpret_cast<__ubuf__ half *>(mdOff), 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                outPtr[s] = static_cast<int32_t>(row);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
            }
            if (s < npoint && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
                outPtr[s++] = static_cast<int32_t>(mmc >> 32U);
            }
        }
        if (s == 1U && (npoint & 1U) == 0U) {
            auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOutIdx);
            const uint32_t pairs = npoint >> 1U;
            for (uint32_t i = 0U; i < pairs; ++i) out64[i] = 0ULL;
        } else {
            for (; s < npoint; ++s) outPtr[s] = 0;
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        const uint64_t idxOff = static_cast<uint64_t>(b) * npoint;
        const uint32_t idxBytes = npoint * sizeof(int32_t);
        if (((idxOff * 4ULL) & 31ULL) == 0ULL && (idxBytes & 31U) == 0U) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                            reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, idxBytes >> 5U, 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + idxOff),
                                      reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, idxBytes, 0, 0, 0, 0);
        }
        if (b + blockDim < batchSize) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
}

__aicore__ inline void RunN64K16SingleBatchFp32(GM_ADDR points, GM_ADDR idx) {
    constexpr uint32_t kCount = 64U;
    constexpr uint32_t kBlockBytes = 32U;
    constexpr uint32_t kVecBytes = kCount * sizeof(float);
    constexpr uint32_t kRawBytes = 3U * kVecBytes;
    constexpr uint32_t kBankCycle = 512U;
    constexpr uint32_t kUbBankSpan = 65536U;
    constexpr uint32_t kRowBytes = kBankCycle;
    constexpr uint32_t kRowStride = kRowBytes / kBlockBytes;
    constexpr uint32_t kRowFloats = kRowBytes / sizeof(float);
    constexpr uint32_t kMatrixBlockStride = 2U;
    constexpr uint32_t kBroadcastBytes = kCount * kMatrixBlockStride * kBlockBytes;
    constexpr uint32_t kMatrixBytes = kCount * kRowBytes;

    constexpr uint32_t offX       = 512U + 256U;
    constexpr uint32_t offY       = offX + kVecBytes;
    constexpr uint32_t offZ       = offY + kVecBytes;
    constexpr uint32_t offRaw     = 1536U;
    constexpr uint32_t offRw      = 3072U + 256U;
    constexpr uint32_t offMask    = 3584U;
    constexpr uint32_t offOut     = 3840U;
    constexpr uint32_t offDx      = 4096U;
    constexpr uint32_t offDy      = offDx + kMatrixBytes;
    constexpr uint32_t offDz      = offDy + kMatrixBytes;
    constexpr uint32_t offMdA     = offDx;
    constexpr uint32_t offMdB     = offDy;
    constexpr uint32_t offD       = 2U * kUbBankSpan + kVecBytes;
    constexpr uint32_t offXb      = offD + kMatrixBytes + kVecBytes;
    constexpr uint32_t offYb      = offXb + kBroadcastBytes;
    constexpr uint32_t offZb      = offYb + kBroadcastBytes;
    constexpr uint32_t offMatrixX = offZb + kBroadcastBytes + kBlockBytes;
    auto Ub = [](uint32_t o) { return reinterpret_cast<__ubuf__ float *>(o); };

    const uint32_t blockIdx = AscendC::GetBlockIdx();
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRaw),
                    reinterpret_cast<__gm__ void *>(points + static_cast<uint64_t>(blockIdx) * kRawBytes),
                    0, 1, kRawBytes / kBlockBytes, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(offMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x0000000000249249ULL);
    vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000000492492ULL);
    vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x0000000000924924ULL);
    vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 3U * kCount);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offX), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offY), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 64U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offZ), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), reinterpret_cast<__ubuf__ uint32_t *>(offMask + 32U), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    auto *coords16 = reinterpret_cast<__ubuf__ uint16_t *>(offX);
    vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatrixX), coords16, coords16, 3,
        kMatrixBlockStride, 1, 1, kRowStride, 8, 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offXb), reinterpret_cast<__ubuf__ uint32_t *>(offX),
          kMatrixBlockStride, kRowStride, 24);
    set_vector_mask(0ULL, ~0ULL);
    auto *dx = Ub(offDx);
    auto *dy = Ub(offDy);
    auto *dz = Ub(offDz);
    auto *d = Ub(offD);
    auto *rw = Ub(offRw);
    auto *out = reinterpret_cast<__ubuf__ volatile int32_t *>(offOut);
    vsub(dx, Ub(offXb), Ub(offMatrixX), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
    vsub(dy, Ub(offYb), Ub(offMatrixX + kBankCycle), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
    vsub(dz, Ub(offZb), Ub(offMatrixX + 2U * kBankCycle), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
    vmul(d, dx, dx, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
    vmla(d, dy, dy, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
    vmla(d, dz, dz, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
    vcmax(rw, d, 1, 1, 1, 8, Order_t::ONLY_INDEX);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    out[0] = 0;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
    if (static_cast<int32_t>(mmc) > 0) {
        uint32_t cur = static_cast<uint32_t>(mmc >> 32U);
        auto *mdA = Ub(offMdA);
        auto *mdB = Ub(offMdB);
        vmin(mdA, d, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
        vcmax(rw, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        out[1] = static_cast<int32_t>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        cur = static_cast<int32_t>(mmc) > 0 ? static_cast<uint32_t>(mmc >> 32U) : 0U;

        #pragma unroll 6
        for (uint32_t s = 2U; s < 14U; s += 2U) {
            vmin(mdB, mdA, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rw, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[s] = static_cast<int32_t>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            cur = static_cast<int32_t>(mmc) > 0 ? static_cast<uint32_t>(mmc >> 32U) : 0U;

            vmin(mdA, mdB, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rw, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[s + 1U] = static_cast<int32_t>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            cur = static_cast<int32_t>(mmc) > 0 ? static_cast<uint32_t>(mmc >> 32U) : 0U;
        }
        vmin(mdB, mdA, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
        vcmax(rw, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        out[14] = static_cast<int32_t>(cur);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        out[15] = static_cast<int32_t>(mmc) > 0 ? static_cast<int32_t>(mmc >> 32U) : 0;
    } else {
        auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOut);
        #pragma unroll 8
        for (uint32_t i = 0U; i < 8U; ++i) out64[i] = 0ULL;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(blockIdx) * 16ULL),
                    reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, 2, 0, 0);
}

__aicore__ inline void RunN64K16SingleBatchFp16(GM_ADDR points, GM_ADDR idx) {
    constexpr uint32_t kCount = 64U;
    constexpr uint32_t kRawBytes = 3U * kCount * sizeof(half);
    constexpr uint32_t offRaw = 256U;
    constexpr uint32_t offMask = 1024U;
    constexpr uint32_t offX = 1536U + 256U;
    constexpr uint32_t offY = 2048U + 256U;
    constexpr uint32_t offZ = 2560U + 256U;
    constexpr uint32_t offRw = 3584U;
    constexpr uint32_t offOutIdx = 4096U;
    constexpr uint32_t offXb = 4608U;
    constexpr uint32_t offYb = offXb + 2048U;
    constexpr uint32_t offZb = offYb + 2048U;
    constexpr uint32_t offMatDx = 12288U;
    constexpr uint32_t offMatDy = offMatDx + 16384U + 256U;
    constexpr uint32_t offMatDz = offMatDy + 16384U;
    constexpr uint32_t offMdA   = offMatDx;
    constexpr uint32_t offMat   = 65536U;
    constexpr uint32_t offMdB   = 131072U;

    auto *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    auto *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);
    auto *xUb = reinterpret_cast<__ubuf__ half *>(offX);
    auto *yUb = reinterpret_cast<__ubuf__ half *>(offY);
    auto *zUb = reinterpret_cast<__ubuf__ half *>(offZ);
    auto *mdA = reinterpret_cast<__ubuf__ half *>(offMdA);
    auto *mdB = reinterpret_cast<__ubuf__ half *>(offMdB);
    auto *rwUb = reinterpret_cast<__ubuf__ half *>(offRw);
    auto *outPtr = reinterpret_cast<__ubuf__ volatile int32_t *>(offOutIdx);
    auto *xb = reinterpret_cast<__ubuf__ half *>(offXb);
    auto *yb = reinterpret_cast<__ubuf__ half *>(offYb);
    auto *zb = reinterpret_cast<__ubuf__ half *>(offZb);
    auto *matDx = reinterpret_cast<__ubuf__ half *>(offMatDx);
    auto *matDy = reinterpret_cast<__ubuf__ half *>(offMatDy);
    auto *matDz = reinterpret_cast<__ubuf__ half *>(offMatDz);
    auto *matBase = reinterpret_cast<__ubuf__ half *>(offMat);

    const uint32_t blockIdx = AscendC::GetBlockIdx();
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr),
                    reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ half *>(points) + static_cast<uint64_t>(blockIdx) * 192ULL),
                    0, 1, kRawBytes / 32U, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(maskBuf);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, 192U);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), reinterpret_cast<__ubuf__ uint16_t *>(rawPtr),
              reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(xb), reinterpret_cast<__ubuf__ uint16_t *>(xUb), 1, 8, 8);
    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb), reinterpret_cast<__ubuf__ uint16_t *>(yUb), 1, 8, 8);
    vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(zb), reinterpret_cast<__ubuf__ uint16_t *>(zUb), 1, 8, 8);
    vsub(matDx, xUb, xb, 64, 1, 1, 0, 4, 0, 1);
    vsub(matDy, yUb, yb, 64, 1, 1, 0, 4, 0, 1);
    vsub(matDz, zUb, zb, 64, 1, 1, 0, 4, 0, 1);
    set_vector_mask(~0ULL, ~0ULL);
    vmul(matBase, matDx, matDx, 32, 1, 1, 1, 8, 8, 8);
    vmla(matBase, matDy, matDy, 32, 1, 1, 1, 8, 8, 8);
    vmla(matBase, matDz, matDz, 32, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, ~0ULL);
    vcmax(rwUb, matBase, 1, 1, 1, 8, Order_t::ONLY_INDEX);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    outPtr[0] = 0;
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
    if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
        uint32_t row = static_cast<uint32_t>(mmc >> 32U);
        vmin(mdA, matBase, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
        vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        outPtr[1] = static_cast<int32_t>(row);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        row = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<uint32_t>(mmc >> 32U) : 0U;

        #pragma unroll 6
        for (uint32_t s = 2U; s < 14U; s += 2U) {
            vmin(mdB, mdA, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outPtr[s] = static_cast<int32_t>(row);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            row = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<uint32_t>(mmc >> 32U) : 0U;

            vmin(mdA, mdB, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outPtr[s + 1U] = static_cast<int32_t>(row);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            row = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<uint32_t>(mmc >> 32U) : 0U;
        }
        vmin(mdB, mdA, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
        vcmax(rwUb, mdB, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        outPtr[14] = static_cast<int32_t>(row);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        mmc = static_cast<uint64_t>(get_max_min_cnt());
        outPtr[15] = ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) ? static_cast<int32_t>(mmc >> 32U) : 0;
    } else {
        auto *out64 = reinterpret_cast<__ubuf__ volatile uint64_t *>(offOutIdx);
        #pragma unroll 8
        for (uint32_t i = 0U; i < 8U; ++i) out64[i] = 0ULL;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(reinterpret_cast<__gm__ int32_t *>(idx) + static_cast<uint64_t>(blockIdx) * 16ULL),
                    reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 2, 0, 0);
}

static __aicore__ __attribute__((noinline)) void SolveN64B2K16FallbackFp32(GM_ADDR idx) {
    constexpr uint32_t kCount = 64U;
    constexpr uint32_t kBlockBytes = 32U;
    constexpr uint32_t kVecBytes = kCount * sizeof(float);
    constexpr uint32_t kBankCycle = 512U;
    constexpr uint32_t kUbBankSpan = 65536U;
    constexpr uint32_t kRowBytes = kBankCycle;
    constexpr uint32_t kRowStride = kRowBytes / kBlockBytes;
    constexpr uint32_t kRowFloats = kRowBytes / sizeof(float);
    constexpr uint32_t kMatrixBlockStride = 2U;
    constexpr uint32_t kBroadcastBytes = kCount * kMatrixBlockStride * kBlockBytes;
    constexpr uint32_t kMatrixBytes = kCount * kRowBytes;

    constexpr uint32_t offX       = 512U;
    constexpr uint32_t offY       = 1024U;
    constexpr uint32_t offZ       = 1536U;
    constexpr uint32_t offRaw     = 2048U;
    constexpr uint32_t offOut     = 3584U;
    constexpr uint32_t offRw      = 3840U;
    constexpr uint32_t offMask    = 4096U;
    constexpr uint32_t offDx      = 4096U;
    constexpr uint32_t offDy      = offDx + kMatrixBytes;
    constexpr uint32_t offDz      = offDy + kMatrixBytes;
    constexpr uint32_t offMdA     = offDx;
    constexpr uint32_t offMdB     = offDy;
    constexpr uint32_t offD       = 2U * kUbBankSpan + kVecBytes;
    constexpr uint32_t offXb      = offD + kMatrixBytes + kVecBytes;
    constexpr uint32_t offYb      = offXb + kBroadcastBytes;
    constexpr uint32_t offZb      = offYb + kBroadcastBytes;
    constexpr uint32_t offMatrixX = offZb + kBroadcastBytes + kBlockBytes;
    auto Ub = [](uint32_t o) { return reinterpret_cast<__ubuf__ float *>(o); };

    auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(offMask);
    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, 6U * kCount);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offX), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), m32,        1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offY), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), m32 + 16U,  1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(offZ), reinterpret_cast<__ubuf__ uint32_t *>(offRaw), m32 + 8U,   1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    auto *dx = Ub(offDx);
    auto *dy = Ub(offDy);
    auto *dz = Ub(offDz);
    auto *d = Ub(offD);
    auto *rw = Ub(offRw);
    auto *mdA = Ub(offMdA);
    auto *mdB = Ub(offMdB);

    #pragma unroll 1
    for (uint32_t b = 0U; b < 2U; ++b) {
        const uint32_t bOff = b * kVecBytes;
        auto *out = reinterpret_cast<__ubuf__ volatile int32_t *>(offOut) + b * 16U;
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatrixX),                  reinterpret_cast<__ubuf__ uint16_t *>(offX + bOff), reinterpret_cast<__ubuf__ uint16_t *>(offX + bOff), 1, kMatrixBlockStride, 1, 1, kRowStride, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatrixX + kBankCycle),     reinterpret_cast<__ubuf__ uint16_t *>(offY + bOff), reinterpret_cast<__ubuf__ uint16_t *>(offY + bOff), 1, kMatrixBlockStride, 1, 1, kRowStride, 8, 8);
        vor(reinterpret_cast<__ubuf__ uint16_t *>(offMatrixX + 2U * kBankCycle),reinterpret_cast<__ubuf__ uint16_t *>(offZ + bOff), reinterpret_cast<__ubuf__ uint16_t *>(offZ + bOff), 1, kMatrixBlockStride, 1, 1, kRowStride, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offXb), reinterpret_cast<__ubuf__ uint32_t *>(offX + bOff), kMatrixBlockStride, kRowStride, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offYb), reinterpret_cast<__ubuf__ uint32_t *>(offY + bOff), kMatrixBlockStride, kRowStride, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(offZb), reinterpret_cast<__ubuf__ uint32_t *>(offZ + bOff), kMatrixBlockStride, kRowStride, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vsub(dx, Ub(offXb), Ub(offMatrixX), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
        vsub(dy, Ub(offYb), Ub(offMatrixX + kBankCycle), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
        vsub(dz, Ub(offZb), Ub(offMatrixX + 2U * kBankCycle), kCount, 1, 0, kMatrixBlockStride, kRowStride, kMatrixBlockStride, 0);
        vmul(d, dx, dx, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
        vmla(d, dy, dy, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
        vmla(d, dz, dz, kCount, 1, 1, 1, kRowStride, kRowStride, kRowStride);
        vcmax(rw, d, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
        if (static_cast<int32_t>(mmc) > 0) {
            uint32_t cur = static_cast<uint32_t>(mmc >> 32U);
            vmin(mdA, d, d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rw, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            out[1] = static_cast<int32_t>(cur);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            uint32_t mdOff = offMdA;
            #pragma unroll 1
            for (uint32_t s = 2U; s < 15U && static_cast<int32_t>(mmc) > 0; ++s) {
                cur = static_cast<uint32_t>(mmc >> 32U);
                const uint32_t nextOff = mdOff ^ offMdA ^ offMdB;
                vmin(Ub(nextOff), Ub(mdOff), d + cur * kRowFloats, 13, 1, 1, 1, 8, 8, 8);
                mdOff = nextOff;
                vcmax(rw, Ub(mdOff), 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                out[s] = static_cast<int32_t>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
            }
            if (static_cast<int32_t>(mmc) > 0) {
                out[15] = static_cast<int32_t>(mmc >> 32U);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, 4, 0, 0);
}

__aicore__ inline void RunN64B2K16ExactFp32(GM_ADDR points, GM_ADDR idx) {
    constexpr uint32_t offRaw = 2048U;
    constexpr uint32_t offOut = 3584U;
    constexpr uint32_t offRw  = 3840U;
    constexpr uint32_t offAbs = 65536U + 256U;
    auto Ub = [](uint32_t o) { return reinterpret_cast<__ubuf__ float *>(o); };

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(offRaw), reinterpret_cast<__gm__ void *>(points), 0, 1, 48, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(Ub(offOut), 0.0f, 1, 1, 1, 8, 0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vabs(Ub(offAbs), Ub(offRaw), 6, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmax(Ub(offRw), Ub(offAbs), 6, 1, 1, 8, Order_t::ONLY_INDEX);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint32_t maxAbsBits = static_cast<uint32_t>(get_max_min_cnt());
    if (__builtin_expect(maxAbsBits >= 0x19800000U, false)) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        SolveN64B2K16FallbackFp32(idx);
        return;
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), reinterpret_cast<__ubuf__ void *>(offOut), 0, 1, 4, 0, 0);
}

static __aicore__ __attribute__((noinline)) void SolveN64B2K16FallbackFp16(GM_ADDR idx) {
    constexpr uint32_t offRaw = 256U;
    constexpr uint32_t offMask = 1024U;
    constexpr uint32_t offX = 1536U + 256U;
    constexpr uint32_t offY = 2048U + 256U;
    constexpr uint32_t offZ = 2560U + 256U;
    constexpr uint32_t offRw = 3584U;
    constexpr uint32_t offOutIdx = 4096U;
    constexpr uint32_t offXb = 4608U;
    constexpr uint32_t offYb = offXb + 2048U;
    constexpr uint32_t offZb = offYb + 2048U;
    constexpr uint32_t offMatDx = 12288U;
    constexpr uint32_t offMatDy = offMatDx + 16384U + 256U;
    constexpr uint32_t offMatDz = offMatDy + 16384U;
    constexpr uint32_t offMdA   = offMatDx;
    constexpr uint32_t offMat   = 65536U;
    constexpr uint32_t offMdB   = 131072U;

    auto *rawPtr = reinterpret_cast<__ubuf__ uint16_t *>(offRaw);
    auto *maskBuf = reinterpret_cast<__ubuf__ uint64_t *>(offMask);
    auto *m32 = reinterpret_cast<__ubuf__ uint32_t *>(offMask);
    auto *xUb = reinterpret_cast<__ubuf__ half *>(offX);
    auto *yUb = reinterpret_cast<__ubuf__ half *>(offY);
    auto *zUb = reinterpret_cast<__ubuf__ half *>(offZ);

    set_mask_norm();
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(m32, uint32_t{0x49249249U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(m32, uint32_t{0x92492492U}, 1, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(m32, uint32_t{0x24924924U}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, 384U);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(xUb), rawPtr, reinterpret_cast<__ubuf__ uint16_t *>(maskBuf),      1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(yUb), rawPtr, reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 8U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint16_t *>(zUb), rawPtr, reinterpret_cast<__ubuf__ uint16_t *>(maskBuf + 4U), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);

    auto *mdA = reinterpret_cast<__ubuf__ half *>(offMdA);
    auto *rwUb = reinterpret_cast<__ubuf__ half *>(offRw);
    auto *outPtr = reinterpret_cast<__ubuf__ volatile int32_t *>(offOutIdx);
    auto *xb = reinterpret_cast<__ubuf__ half *>(offXb);
    auto *yb = reinterpret_cast<__ubuf__ half *>(offYb);
    auto *zb = reinterpret_cast<__ubuf__ half *>(offZb);
    auto *matDx = reinterpret_cast<__ubuf__ half *>(offMatDx);
    auto *matDy = reinterpret_cast<__ubuf__ half *>(offMatDy);
    auto *matDz = reinterpret_cast<__ubuf__ half *>(offMatDz);
    auto *matBase = reinterpret_cast<__ubuf__ half *>(offMat);

    #pragma unroll 1
    for (uint32_t b = 0U; b < 2U; ++b) {
        auto *outB = outPtr + b * 16U;
        auto *xCur = xUb + b * 64U;
        auto *yCur = yUb + b * 64U;
        auto *zCur = zUb + b * 64U;
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(xb), reinterpret_cast<__ubuf__ uint16_t *>(xCur), 1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(yb), reinterpret_cast<__ubuf__ uint16_t *>(yCur), 1, 8, 8);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(zb), reinterpret_cast<__ubuf__ uint16_t *>(zCur), 1, 8, 8);
        vsub(matDx, xCur, xb, 64, 1, 1, 0, 4, 0, 1);
        vsub(matDy, yCur, yb, 64, 1, 1, 0, 4, 0, 1);
        vsub(matDz, zCur, zb, 64, 1, 1, 0, 4, 0, 1);
        set_vector_mask(~0ULL, ~0ULL);
        vmul(matBase, matDx, matDx, 32, 1, 1, 1, 8, 8, 8);
        vmla(matBase, matDy, matDy, 32, 1, 1, 1, 8, 8, 8);
        vmla(matBase, matDz, matDz, 32, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, ~0ULL);
        vcmax(rwUb, matBase, 1, 1, 1, 8, Order_t::ONLY_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        uint64_t mmc = static_cast<uint64_t>(get_max_min_cnt());
        if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
            uint32_t row = static_cast<uint32_t>(mmc >> 32U);
            uint32_t mdOff = offMdA;
            vmin(mdA, matBase, matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
            vcmax(rwUb, mdA, 1, 1, 1, 8, Order_t::ONLY_INDEX);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            outB[1] = static_cast<int32_t>(row);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            mmc = static_cast<uint64_t>(get_max_min_cnt());
            #pragma unroll 1
            for (uint32_t s = 2U; s < 15U && (static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U; ++s) {
                row = static_cast<uint32_t>(mmc >> 32U);
                const uint32_t nextOff = mdOff ^ offMdA ^ offMdB;
                vmin(reinterpret_cast<__ubuf__ half *>(nextOff), reinterpret_cast<__ubuf__ half *>(mdOff),
                     matBase + row * 64U, 13, 1, 1, 1, 8, 8, 8);
                mdOff = nextOff;
                vcmax(rwUb, reinterpret_cast<__ubuf__ half *>(mdOff), 1, 1, 1, 8, Order_t::ONLY_INDEX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                outB[s] = static_cast<int32_t>(row);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                mmc = static_cast<uint64_t>(get_max_min_cnt());
            }
            if ((static_cast<uint32_t>(mmc) & 0x7FFFU) != 0U) {
                outB[15] = static_cast<int32_t>(mmc >> 32U);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 4, 0, 0);
}

__aicore__ inline void RunN64B2K16ExactFp16(GM_ADDR points, GM_ADDR idx) {
    constexpr uint32_t offRaw = 256U;
    constexpr uint32_t offRw = 3584U;
    constexpr uint32_t offOutIdx = 4096U;
    constexpr uint32_t offAbs = 131072U;

    auto *rawPtr = reinterpret_cast<__ubuf__ half *>(offRaw);
    auto *rwUb = reinterpret_cast<__ubuf__ half *>(offRw);
    auto *absBuf = reinterpret_cast<__ubuf__ half *>(offAbs);

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(rawPtr), reinterpret_cast<__gm__ void *>(points), 0, 1, 24, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t *>(offOutIdx), uint16_t{0}, 1, 1, 1, 8, 0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vabs(absBuf, rawPtr, 3, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmax(rwUb, absBuf, 3, 1, 1, 8, Order_t::ONLY_INDEX);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint32_t maxAbsBits = static_cast<uint32_t>(get_max_min_cnt()) & 0x7FFFU;
    if (__builtin_expect(maxAbsBits >= 0x0400U, false)) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        SolveN64B2K16FallbackFp16(idx);
        return;
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(idx), reinterpret_cast<__ubuf__ void *>(offOutIdx), 0, 1, 4, 0, 0);
}

}

template<typename DT_POINTS, uint32_t KIND>
__global__ __aicore__ void furthest_point_sample(GM_ADDR points, GM_ADDR idx, GM_ADDR workspace, GM_ADDR tiling) {
    (void)workspace;
    REGISTER_TILING_DEFAULT(FurthestPointSampleTilingData);
    if constexpr (KIND == 0) {
        ICachePreLoad(4);
        if constexpr (sizeof(DT_POINTS) == 4) {
            FastGeneric::RunFp32(points, idx, tiling);
        } else {
            FastGeneric::RunFp16(points, idx, tiling);
        }
    } else if constexpr (KIND == 1) {
        ICachePreLoad(2);
        if constexpr (sizeof(DT_POINTS) == 4) {
            FastGeneric::RunN64Fp32Generic(points, idx, tiling);
        } else {
            FastGeneric::RunN64Fp16Generic(points, idx, tiling);
        }
    } else if constexpr (KIND == 2) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(2);
            Fp32VecFast::N512K16Fp32::Run(points, idx, tiling);
        } else {
            ICachePreLoad(1);
            FastFp16::RunK16<512U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 3) {
        ICachePreLoad(3);
        if constexpr (sizeof(DT_POINTS) == 4) {
            Fp32VecFast::N512K64Fp32::Run(points, idx, tiling);
        } else {
            FastFp16::Run<512U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 4) {
        ICachePreLoad(2);
        if constexpr (sizeof(DT_POINTS) == 4) {
            Fp32VecFast::N1024K16Fp32::Run(points, idx, tiling);
        } else {
            FastFp16::RunK16_1024Fast<1024U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 5) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(5);
            Fp32BlockOpt::RunN1024Fp32(points, idx, tiling);
        } else {
            ICachePreLoad(4);
            FastFp16::Run1024Fast<1024U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 6) {
        ICachePreLoad(1);
        if constexpr (sizeof(DT_POINTS) == 4) {
            Fp32BlockOpt::RunN2048Short(points, idx, tiling);
        } else {
            FastFp16::RunK16<2048U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 7) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(5);
            Fp32BlockOpt::RunN2048Fp32(points, idx, tiling);
        } else {
            ICachePreLoad(4);
            FastFp16::Run<2048U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 8) {
        ICachePreLoad(2);
        if constexpr (sizeof(DT_POINTS) == 4) {
            FastGeneric::RunN64K16SingleBatchFp32(points, idx);
        } else {
            FastGeneric::RunN64K16SingleBatchFp16(points, idx);
        }
    } else if constexpr (KIND == 9) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(2);
            FastGeneric::RunN64B2K16ExactFp32(points, idx);
        } else {
            ICachePreLoad(3);
            FastGeneric::RunN64B2K16ExactFp16(points, idx);
        }
    } else if constexpr (KIND == 10) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(2);
            Fp32VecFast::N512K16Fp32::Run<16U>(points, idx, tiling);
        } else {
            ICachePreLoad(1);
            FastFp16::RunK16<512U, 16U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 11) {
        ICachePreLoad(3);
        if constexpr (sizeof(DT_POINTS) == 4) {
            Fp32VecFast::N512K64Fp32::Run<64U>(points, idx, tiling);
        } else {
            FastFp16::Run<512U, 64U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 12) {
        ICachePreLoad(2);
        if constexpr (sizeof(DT_POINTS) == 4) {
            Fp32VecFast::N1024K16Fp32::Run<16U>(points, idx, tiling);
        } else {
            FastFp16::RunK16_1024Fast<1024U, 16U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 13) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(2);
            Fp32BlockOpt::RunN2048Short<16U>(points, idx, tiling);
        } else {
            ICachePreLoad(2);
            FastFp16::RunK16<2048U, 16U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 14) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(5);
            Fp32BlockOpt::RunN1024Fp32<128U>(points, idx, tiling);
        } else {
            ICachePreLoad(4);
            FastFp16::Run1024Fast<1024U, 128U>(points, idx, tiling);
        }
    } else if constexpr (KIND == 15) {
        if constexpr (sizeof(DT_POINTS) == 4) {
            ICachePreLoad(5);
            Fp32BlockOpt::RunN2048Fp32<128U>(points, idx, tiling);
        } else {
            ICachePreLoad(4);
            FastFp16::Run<2048U, 128U>(points, idx, tiling);
        }
    }
}
