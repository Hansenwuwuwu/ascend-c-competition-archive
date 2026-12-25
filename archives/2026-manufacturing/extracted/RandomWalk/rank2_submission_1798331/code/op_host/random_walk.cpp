// Host侧Tiling实现
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/random_walk_tiling.h"
#include "../op_kernel/tiling_key_random_walk.h"

namespace optiling {

namespace {

constexpr int64_t kUbResMaxNodes = 4096;
constexpr int64_t kUbResMaxEdges = 22528;
constexpr int64_t kUbResMaxOutCols = 128;

inline uint16_t IntToF16BitsHost(uint32_t v) {
    if (v == 0u) return 0u;
    int32_t msb = 0;
    for (uint32_t tmp = v; tmp > 1u; tmp >>= 1u) ++msb;
    const uint32_t exp = static_cast<uint32_t>(msb + 15);
    const uint32_t mant = (msb <= 10) ? ((v << (10 - msb)) & 0x3FFu) : ((v >> (msb - 10)) & 0x3FFu);
    return static_cast<uint16_t>((exp << 10u) | mant);
}

inline uint64_t DoubleToBitsHost(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline void DecomposePosDouble(double v, uint64_t &oddMant, int32_t &expShift, bool &valid) {
    uint64_t bits = DoubleToBitsHost(v);
    uint64_t rawExp = (bits >> 52) & 0x7FFULL;
    if ((bits >> 63) != 0ULL || rawExp == 0ULL || rawExp == 0x7FFULL) {
        oddMant = 0ULL;
        expShift = 0;
        valid = false;
        return;
    }
    uint64_t mant53 = (1ULL << 52) | (bits & 0xFFFFFFFFFFFFFULL);
    int32_t tz = __builtin_ctzll(mant53);
    oddMant = mant53 >> tz;
    expShift = static_cast<int32_t>(rawExp) - 1023 - 52 + tz;
    valid = true;
}

inline void ComputeScaledWeights(
    double invP, double invQ, int64_t numEdges,
    uint64_t &w0Scaled, uint64_t &w1Scaled, uint64_t &w2Scaled, uint8_t &exactIntSum) {
    uint64_t m0 = 0, m1 = 0, m2 = 0;
    int32_t s0 = 0, s1 = 0, s2 = 0;
    bool ok0 = false, ok1 = false, ok2 = false;
    DecomposePosDouble(invP, m0, s0, ok0);
    DecomposePosDouble(1.0, m1, s1, ok1);
    DecomposePosDouble(invQ, m2, s2, ok2);

    const uint64_t degBound = static_cast<uint64_t>(std::max<int64_t>(1, numEdges));
    if (ok0 && ok1 && ok2) {
        const int32_t sMin = std::min({s0, s1, s2});
        const int32_t d0 = s0 - sMin;
        const int32_t d1 = s1 - sMin;
        const int32_t d2 = s2 - sMin;
        if (sMin >= -500 && sMin <= 500 && d0 <= 52 && d1 <= 52 && d2 <= 52) {
            const unsigned __int128 i0 = static_cast<unsigned __int128>(m0) << d0;
            const unsigned __int128 i1 = static_cast<unsigned __int128>(m1) << d1;
            const unsigned __int128 i2 = static_cast<unsigned __int128>(m2) << d2;
            unsigned __int128 iMax = i0 > i1 ? i0 : i1;
            if (i2 > iMax) iMax = i2;
            if (iMax * static_cast<unsigned __int128>(degBound) < (static_cast<unsigned __int128>(1ULL) << 53)) {
                w0Scaled = static_cast<uint64_t>(i0);
                w1Scaled = static_cast<uint64_t>(i1);
                w2Scaled = static_cast<uint64_t>(i2);
                exactIntSum = 1u;
                return;
            }
        }
    }
    double wMax = std::max({invP, 1.0, invQ});
    int expMax = 0;
    std::frexp(wMax > 0.0 ? wMax : 1.0, &expMax);
    int32_t shift = 38 - expMax;
    auto scaleFn = [shift](double x) -> uint64_t {
        double sv = std::ldexp(x, shift);
        return (sv < 1.0) ? 1ULL : static_cast<uint64_t>(std::llround(sv));
    };
    w0Scaled = scaleFn(invP);
    w1Scaled = scaleFn(1.0);
    w2Scaled = scaleFn(invQ);
    exactIntSum = 0u;
}

inline int64_t GetInputElemCount(const gert::TilingContext *context, size_t idx) {
    const gert::StorageShape *st = context->GetInputShape(idx);
    if (st != nullptr) return st->GetStorageShape().GetShapeSize();
    const gert::Tensor *t = context->GetInputTensor(idx);
    return (t != nullptr) ? static_cast<int64_t>(t->GetShapeSize()) : 0;
}

inline ge::DataType GetInputDTypeSafe(const gert::TilingContext *context, size_t idx) {
    const auto *desc = context->GetInputDesc(idx);
    if (desc != nullptr) return desc->GetDataType();
    const gert::Tensor *t = context->GetInputTensor(idx);
    return (t != nullptr) ? t->GetDataType() : ge::DT_FLOAT;
}

inline uint16_t ComputeModeChunkWalkers(
    uint32_t mode, int64_t maxMyW, int64_t outCols, int64_t walkLength, bool anySeam) {
    const int64_t wNeed = maxMyW + (anySeam ? 1LL : 0LL);
    int64_t maxWCap = 512LL, outCap = 2048LL, randCap = 2176LL;
    if (mode == 1u) {
        maxWCap = 56LL;
        outCap = 576LL;
        randCap = 640LL;
    } else if (mode == 2u) {
        maxWCap = 56LL;
        outCap = 272LL;
        randCap = 624LL;
    } else if (mode == 3u) {
        if (!anySeam && outCols * 4LL > 1024LL) return 1u;
        maxWCap = 65534LL;
        outCap = 1024LL;
        randCap = 65534LL;
    } else if (!anySeam && outCols * 4LL > 2048LL) {
        return 4u;
    }
    if (anySeam || (maxMyW <= maxWCap && maxMyW * outCols <= outCap && maxMyW * walkLength + 64LL <= randCap)) {
        const int64_t singleChunk = std::max<int64_t>(4LL, wNeed);
        return static_cast<uint16_t>(std::min<int64_t>(65534LL, singleChunk));
    }
    int64_t cw = (outCap / std::max<int64_t>(1LL, outCols)) & ~3LL;
    if (cw > maxWCap) cw = maxWCap;
    if (walkLength > 0LL && cw * walkLength + 64LL > randCap) cw = ((randCap - 64LL) / walkLength) & ~3LL;
    return static_cast<uint16_t>(std::max<int64_t>(4LL, cw));
}

// 910B4 harmonic divisor rule: multi-core branches lock to >= physCores (20c/40c on 40-AIV)
// to prevent 2w+3t cold sub-core rotation penalties.
static int64_t SnapHarmonicCores(int64_t used, int64_t phys, int64_t aiv, bool allowTinyDiv) {
    if (used <= 1LL) return 1LL;
    if (allowTinyDiv) {
        constexpr int64_t kDivs[8] = {1, 2, 4, 5, 8, 10, 20, 40};
        for (int i = 0; i < 8; ++i) {
            if (kDivs[i] >= used && kDivs[i] <= aiv && (aiv % kDivs[i]) == 0LL) return kDivs[i];
        }
    }
    if (used <= phys) return phys;
    return (used < aiv) ? aiv : used;
}

}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    if (context == nullptr) return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t numCoresAiv = static_cast<int32_t>(platform.GetCoreNumAiv());
    if (numCoresAiv <= 0) numCoresAiv = 1;
    const int64_t physCores = std::max<int64_t>(1LL, static_cast<int64_t>(platform.GetCoreNumAic()));

    const int64_t rowptrLen = GetInputElemCount(context, 0);
    const int64_t numNodes = (rowptrLen > 0) ? (rowptrLen - 1) : 0;
    const int64_t numEdges = GetInputElemCount(context, 1);
    const int64_t batchSize = GetInputElemCount(context, 2);
    const int64_t randLen = GetInputElemCount(context, 3);
    const ge::DataType dtypeRand = GetInputDTypeSafe(context, 3);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const int64_t *attrWalkLength = (attrs != nullptr) ? attrs->GetInt(0) : nullptr;
    const float *attrP = (attrs != nullptr) ? attrs->GetFloat(1) : nullptr;
    const float *attrQ = (attrs != nullptr) ? attrs->GetFloat(2) : nullptr;

    int64_t walkLength = (attrWalkLength != nullptr) ? *attrWalkLength : 16;
    if (batchSize > 0 && randLen > 0 && randLen != batchSize * walkLength) {
        const gert::StorageShape *randShape = context->GetInputShape(3);
        if (randShape != nullptr && randShape->GetStorageShape().GetDimNum() >= 2) {
            walkLength = randShape->GetStorageShape().GetDim(1);
        } else {
            walkLength = randLen / batchSize;
        }
    }
    if (walkLength < 0) walkLength = 0;
    const float p = (attrP != nullptr) ? *attrP : 1.0f;
    const float q = (attrQ != nullptr) ? *attrQ : 1.0f;

    const int64_t outCols = walkLength + 1;
    const bool isUniform = (p == 1.0f && q == 1.0f) || (walkLength <= 1) || (numEdges <= 0);
    const int64_t outBytes = batchSize * outCols * static_cast<int64_t>(sizeof(int64_t));
    const uint8_t seamAlign = (outCols >= 4LL) ? 1u : ((outCols >= 2LL) ? 2u : 4u);
    const uint8_t safeAlign = ((outCols & 3LL) == 0LL) ? 1u : (((outCols & 1LL) == 0LL) ? 2u : 4u);
    uint8_t alignWalkers = 4u;
    int64_t usedCores = 1;
    int64_t launchCores = 1;
    uint32_t mode = 0u;

    const double invP = 1.0 / static_cast<double>(p);
    const double invQ = 1.0 / static_cast<double>(q);
    uint64_t w0Scaled = 1ULL, w1Scaled = 1ULL, w2Scaled = 1ULL;
    uint8_t exactIntSum = 1u;
    uint8_t fastDirectWt = 0u;
    uint8_t coopPrebuild = 0u;
    uint8_t tinyFlag = 0u;

    if (isUniform) {
        const int64_t totalSteps = batchSize * walkLength;
        const bool tinyLeaf = (batchSize <= 0LL) ||
                              (numEdges <= 0LL && outBytes <= 4096LL) ||
                              (walkLength <= 1LL && batchSize <= 16LL && outBytes <= 4096LL) ||
                              (totalSteps <= 64LL && batchSize <= 8LL && batchSize * outCols <= 512LL);
        if (tinyLeaf) {
            mode = 4u;
            tinyFlag = 1u;
            const bool multiTiny = (numEdges > 0LL && walkLength >= 4LL && batchSize >= 2LL &&
                                    batchSize <= physCores && outCols >= 4LL);
            alignWalkers = 1u;
            usedCores = multiTiny ? batchSize : 1LL;
            launchCores = SnapHarmonicCores(usedCores, physCores, static_cast<int64_t>(numCoresAiv), true);
        } else {
            mode = 0u;
            int64_t m6Chunk = (2048LL / outCols) & ~3LL;
            if (m6Chunk > 64LL) m6Chunk = 64LL;
            if (m6Chunk < 4LL) m6Chunk = 4LL;
            const bool ubCsrHost = (numNodes > 0LL && numEdges > 0LL && walkLength > 0LL && walkLength <= 64LL &&
                                    numNodes <= 1024LL && numEdges <= 2048LL &&
                                    batchSize <= static_cast<int64_t>(numCoresAiv) * m6Chunk);
            const int64_t coreCap = (totalSteps >= 16384LL && !ubCsrHost) ? static_cast<int64_t>(numCoresAiv) : physCores;
            const int64_t nG4 = (batchSize + 3LL) / 4LL;
            const int64_t maxBySteps4 = std::max<int64_t>(1LL, (totalSteps + 31LL) / 32LL);
            const int64_t rawUc4 = std::min<int64_t>({coreCap, nG4, maxBySteps4});
            const int64_t maxG4 = (nG4 + rawUc4 - 1LL) / rawUc4;
            const int64_t uc4 = (rawUc4 > 1LL) ? ((nG4 + maxG4 - 1LL) / maxG4) : 1LL;
            if (ubCsrHost) {
                alignWalkers = 4u;
                usedCores = std::min<int64_t>(static_cast<int64_t>(numCoresAiv), std::max<int64_t>(1LL, (batchSize + m6Chunk - 1LL) / m6Chunk));
                mode = 6u;
            } else if (batchSize >= coreCap * 4LL || outCols <= 256LL) {
                alignWalkers = 4u;
                usedCores = uc4;
            } else {
                alignWalkers = safeAlign;
                const int64_t nG = (batchSize + safeAlign - 1LL) / safeAlign;
                const int64_t maxBySteps = std::max<int64_t>(1LL, (totalSteps + 31LL) / 32LL);
                const int64_t rawUc = std::min<int64_t>({coreCap, nG, maxBySteps});
                const int64_t maxG = (nG + rawUc - 1LL) / rawUc;
                usedCores = (rawUc > 1LL) ? ((nG + maxG - 1LL) / maxG) : 1LL;
            }
            launchCores = SnapHarmonicCores(usedCores, physCores, static_cast<int64_t>(numCoresAiv), ubCsrHost);
        }
    } else {
        ComputeScaledWeights(invP, invQ, numEdges, w0Scaled, w1Scaled, w2Scaled, exactIntSum);
        if (exactIntSum != 0u) {
            const uint64_t wMax = std::max({w0Scaled, w1Scaled, w2Scaled});
            const uint64_t degBound = static_cast<uint64_t>(std::max<int64_t>(1, numEdges));
            if (wMax <= 16777216ULL && wMax * degBound <= 16777216ULL) fastDirectWt = 1u;
        }
        const bool fitsUbBiased = (numNodes <= kUbResMaxNodes && numEdges <= kUbResMaxEdges && outCols <= kUbResMaxOutCols);
        const int64_t coreCap = std::min<int64_t>(fitsUbBiased ? 48LL : 240LL, static_cast<int64_t>(numCoresAiv));
        const int64_t nG4 = (batchSize > 0LL) ? ((batchSize + 3LL) / 4LL) : 1LL;
        const int64_t uc4 = (batchSize * std::max<int64_t>(1LL, numEdges) > 1024LL) ? std::min<int64_t>(coreCap, nG4) : 1LL;
        const int64_t maxW4 = ((nG4 + uc4 - 1LL) / uc4) * 4LL;
        const int64_t nGSeam = (batchSize > 0LL) ? ((batchSize + seamAlign - 1LL) / seamAlign) : 1LL;
        const int64_t rawUc = (batchSize * std::max<int64_t>(1LL, numEdges) > 1024LL) ? std::min<int64_t>(coreCap, nGSeam) : 1LL;
        const int64_t maxG = (nGSeam + rawUc - 1LL) / rawUc;
        const int64_t ucSeam = (rawUc > 1LL) ? ((nGSeam + maxG - 1LL) / maxG) : 1LL;
        const int64_t maxWSeam = maxG * seamAlign;
        const int64_t maxWSeamEff = maxWSeam + (((seamAlign * outCols) & 3LL) != 0LL ? 1LL : 0LL);

        const bool useSeamBiased = (batchSize > 0LL && maxWSeamEff < maxW4 &&
                                    (!fitsUbBiased || ((maxWSeam + 1LL) * outCols + 8LL <= 272LL &&
                                                       (maxWSeam + 1LL) * walkLength + 64LL <= 640LL &&
                                                       (maxWSeam + 1LL) <= 56LL)));
        alignWalkers = useSeamBiased ? seamAlign : 4u;
        usedCores = useSeamBiased ? ucSeam : uc4;

        mode = 3u;
        if (fitsUbBiased) {
            const uint64_t wMaxHost = std::max({w0Scaled, w1Scaled, w2Scaled});
            bool isCompact256 = (numNodes > 0LL && numNodes <= 256LL && numEdges > 0LL && numEdges <= 1024LL &&
                                 batchSize > 0LL && exactIntSum != 0u && fastDirectWt != 0u && wMaxHost <= 16ULL);
            if (isCompact256) {
                const uint8_t aShTmp = (alignWalkers >= 4u) ? 2u : ((alignWalkers >= 2u) ? 1u : 0u);
                const int64_t nGTmp = (batchSize + (1LL << aShTmp) - 1LL) >> aShTmp;
                const int64_t maxWTmp = std::min<int64_t>(batchSize, ((nGTmp + usedCores - 1LL) / usedCores) << aShTmp);
                const bool seamTmp = (usedCores > 1LL) && (((static_cast<int64_t>(alignWalkers) * outCols) & 3LL) != 0LL);
                const int64_t cw1 = static_cast<int64_t>(ComputeModeChunkWalkers(1u, maxWTmp, outCols, walkLength, seamTmp));
                if (seamTmp && (maxWTmp > cw1 || (maxWTmp + 1LL) > 57LL)) isCompact256 = false;
            }
            bool useMode2Fast = false;
            if (!isCompact256 &&
                numNodes > 0LL && numNodes <= 2048LL && numEdges >= 512LL &&
                (numEdges >= 8192LL || batchSize >= 512LL) && numEdges <= 20096LL &&
                batchSize >= 16LL && batchSize * walkLength >= 512LL &&
                walkLength >= 2LL && walkLength <= 64LL && usedCores >= 4LL && usedCores <= 48LL) {
                const uint8_t aShTmp = (alignWalkers >= 4u) ? 2u : ((alignWalkers >= 2u) ? 1u : 0u);
                const int64_t nGTmp = (batchSize + (1LL << aShTmp) - 1LL) >> aShTmp;
                const int64_t maxWTmp = std::min<int64_t>(batchSize, ((nGTmp + usedCores - 1LL) / usedCores) << aShTmp);
                const bool seamTmp = (usedCores > 1LL) && (((static_cast<int64_t>(alignWalkers) * outCols) & 3LL) != 0LL);
                const int64_t cw2 = static_cast<int64_t>(ComputeModeChunkWalkers(2u, maxWTmp, outCols, walkLength, seamTmp));
                const bool seamOk = (!seamTmp) || (maxWTmp <= cw2 && (maxWTmp + 1LL) <= 56LL &&
                                                   (maxWTmp + 1LL) * outCols + 8LL <= 272LL &&
                                                   (maxWTmp + 1LL) * walkLength + 64LL <= 640LL);
                if (seamOk) {
                    const int64_t alignedN = (numNodes + 127LL) & ~127LL;
                    const int64_t bmVecBytes = ((alignedN >> 3LL) + 31LL) & ~31LL;
                    const bool directF16Wt = (exactIntSum != 0u && fastDirectWt != 0u && wMaxHost <= 16ULL);
                    const int32_t minSh = (numEdges < 4096LL) ? 6 : 7;
                    for (int32_t shTry = minSh; shTry <= 10; ++shTry) {
                        const int64_t nC = numEdges >> shTry;
                        if (nC >= 4LL && nC <= 157LL && nC * bmVecBytes <= 40192LL && nC * bmVecBytes <= outBytes) {
                            coopPrebuild = static_cast<uint8_t>(1u | (static_cast<uint32_t>(shTry) << 2u) | (directF16Wt ? 64u : 0u));
                            useMode2Fast = true;
                            break;
                        }
                    }
                }
            }
            mode = isCompact256 ? 1u : (useMode2Fast ? 2u : 3u);
            if (mode == 3u) coopPrebuild = 0u;
        }
        launchCores = SnapHarmonicCores(usedCores, physCores, static_cast<int64_t>(numCoresAiv), false);
    }

    if (usedCores < 1) usedCores = 1;
    if (launchCores < usedCores) launchCores = usedCores;

    const uint8_t alignShift = (alignWalkers >= 4u) ? 2u : ((alignWalkers >= 2u) ? 1u : 0u);
    const int64_t numGroups = (batchSize > 0LL) ? ((batchSize + (1LL << alignShift) - 1LL) >> alignShift) : 0LL;
    const int64_t bg = numGroups / usedCores;
    const int64_t rg = numGroups % usedCores;
    const int64_t maxMyW = (batchSize > 0LL) ? std::min<int64_t>(batchSize, (bg + ((rg > 0LL) ? 1LL : 0LL)) << alignShift) : 0LL;
    const bool anySeam = (usedCores > 1LL) && (((static_cast<int64_t>(alignWalkers) * outCols) & 3LL) != 0LL);
    const bool mode0Fast = (mode == 0u) && (!anySeam) && (numEdges > 0LL) && (walkLength > 0LL) &&
                           (walkLength <= 255LL);
    uint8_t uniformFallback = 0u;
    if (mode == 0u) {
        if (!mode0Fast) {
            mode = 3u;
            uniformFallback = 1u;
        } else if (numNodes > 8192LL) {
            mode = 5u;
        }
    }
    const uint16_t chunkWalkers = ComputeModeChunkWalkers(mode, maxMyW, outCols, walkLength, anySeam);
    const uint8_t packedFlags = static_cast<uint8_t>(
        (alignShift & 3u) |
        ((exactIntSum != 0u) ? 4u : 0u) |
        ((fastDirectWt != 0u) ? 8u : 0u) |
        ((tinyFlag == 1u) ? 16u : 0u) |
        ((uniformFallback != 0u) ? 32u : 0u));

    uint32_t DT_RAND = static_cast<uint32_t>(dtypeRand);
    ASCENDC_TPL_SEL_PARAM(context, DT_RAND, mode);

    RandomWalkTilingData *tiling = context->GetTilingData<RandomWalkTilingData>();
    tiling->numNodes = static_cast<int32_t>(numNodes);
    tiling->numEdges = static_cast<int32_t>(numEdges);
    tiling->batchSize = static_cast<int32_t>(batchSize);
    tiling->walkLength = static_cast<int32_t>(walkLength);
    if (fastDirectWt != 0u && (mode == 1u || (mode == 2u && (coopPrebuild & 64u) != 0u))) {
        const uint64_t h0 = static_cast<uint64_t>(IntToF16BitsHost(static_cast<uint32_t>(w0Scaled)));
        const uint64_t h1 = static_cast<uint64_t>(IntToF16BitsHost(static_cast<uint32_t>(w1Scaled)));
        const uint64_t h2 = static_cast<uint64_t>(IntToF16BitsHost(static_cast<uint32_t>(w2Scaled)));
        const uint64_t r1 = (w1Scaled <= 1ULL) ? 0ULL : (((1ULL << 32u) + w1Scaled - 1ULL) / w1Scaled);
        const uint64_t r2 = (w2Scaled <= 1ULL) ? 0ULL : (((1ULL << 32u) + w2Scaled - 1ULL) / w2Scaled);
        tiling->invPBits = h0 | (h1 << 16u) | (h2 << 32u);
        tiling->invQBits = (r1 & 0xFFFFFFFFULL) | (r2 << 32u);
    } else {
        tiling->invPBits = DoubleToBitsHost(invP);
        tiling->invQBits = DoubleToBitsHost(invQ);
    }
    tiling->w0Scaled = w0Scaled;
    tiling->w1Scaled = w1Scaled;
    tiling->w2Scaled = w2Scaled;
    tiling->baseGroups = (bg < 65535LL) ? static_cast<uint16_t>(bg) : 0xFFFFu;
    tiling->chunkWalkers = chunkWalkers;
    tiling->usedCores = static_cast<uint8_t>(usedCores);
    tiling->remGroups = static_cast<uint8_t>(rg);
    tiling->packedFlags = packedFlags;
    tiling->coopPrebuild = coopPrebuild;

    context->SetBlockDim(static_cast<uint32_t>(launchCores));
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) currentWorkspace[0] = 0ULL;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context) {
    if (context == nullptr) return ge::GRAPH_FAILED;
    const gert::Shape *seedShape = context->GetInputShape(2);
    const gert::Shape *randShape = context->GetInputShape(3);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (seedShape == nullptr || outShape == nullptr) return ge::GRAPH_FAILED;
    const int64_t batchSize = (seedShape->GetDimNum() >= 1) ? seedShape->GetDim(0) : seedShape->GetShapeSize();
    int64_t walkLength = 16;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t *attrWl = attrs->GetInt(0);
        if (attrWl != nullptr) walkLength = *attrWl;
    }
    if (randShape != nullptr && randShape->GetDimNum() >= 2 && randShape->GetDim(1) >= 0) {
        walkLength = randShape->GetDim(1);
    }
    outShape->SetDimNum(2);
    outShape->SetDim(0, batchSize);
    outShape->SetDim(1, walkLength + 1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    if (context == nullptr) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class RandomWalk : public OpDef {
public:
    explicit RandomWalk(const char *name) : OpDef(name) {
        this->Input("rowptr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("col")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("seed")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rand")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("walk_length").AttrType(OPTIONAL).Int(16);
        this->Attr("p").AttrType(OPTIONAL).Float(1.0);
        this->Attr("q").AttrType(OPTIONAL).Float(1.0);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(RandomWalk);

}  // namespace ops
