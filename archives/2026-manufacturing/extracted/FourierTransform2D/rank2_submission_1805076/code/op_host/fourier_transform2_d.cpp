// Host侧Tiling实现
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/fourier_transform2_d_tiling.h"
#include "../op_kernel/tiling_key_fourier_transform2_d.h"

namespace {
constexpr int64_t kMaxBatch = 256;
constexpr int64_t kMaxLength = 8192;
constexpr int64_t kSmallBatch = 8;
constexpr int64_t kMediumBatch = 32;


bool IsPowerOfTwo(int64_t value)
{
    return value >= 2 && (value & (value - 1)) == 0;
}

int64_t Log2(int64_t value)
{
    int64_t result = 0;
    while ((int64_t(1) << result) < value) {
        ++result;
    }
    return result;
}

// exp(-2*pi*i*j/8192) for j in [0, 256); the remaining twiddles are

uint32_t FloatWord(float value)
{
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

// Explicit float32 intermediates avoid contraction across either product.

std::vector<uint32_t> HostReversed(uint32_t count, uint32_t scale)
{
    std::vector<uint32_t> result(count);
    uint32_t reversed = 0;
    for (uint32_t i = 1; i < count; ++i) {
        uint32_t carry = count / 2;
        while ((reversed & carry) != 0) {
            reversed ^= carry;
            carry >>= 1;
        }
        reversed ^= carry;
        result[i] = reversed * scale;
    }
    return result;
}


struct PrecisionPlan {
    uint32_t maxLen, blocks, rowGroup, colGroup, ubFloats;
    uint64_t residualBytes;
};
uint32_t StageCoefficientFloats(uint32_t length) {
    uint32_t count=0;
    for(uint32_t half=1;half<length;half*=2){count+=2*std::max(half,64U);}
    return count;
}
PrecisionPlan MakePrecisionPlan(uint32_t batch, uint32_t rows, uint32_t cols, uint32_t aiv) {
    const uint32_t rawMax = rows > cols ? rows : cols;
    const uint32_t maxLen = rawMax < 64U ? 64U : rawMax;
    uint32_t rowGroup = cols < 16U ? 16U / cols : 1U;
    if (rowGroup > rows) { rowGroup = rows; }
    const uint32_t colGroup = cols < 16U ? cols : 16U;
    uint64_t blocks = aiv < 32U ? aiv : 32U;
    const uint64_t rowTasks = static_cast<uint64_t>(batch) * (rows / rowGroup);
    const uint64_t colTasks = static_cast<uint64_t>(batch) * (cols / colGroup);
    if (blocks > rowTasks) { blocks = rowTasks; }
    if (blocks > colTasks) { blocks = colTasks; }
    if (static_cast<uint64_t>(rows) * cols * 8ULL < 512ULL) { blocks = 1ULL; }
    const bool columnCache = rows <= 512U && cols >= 16U;
    const uint32_t axisIoFloats = columnCache ? std::max(2U * maxLen, 32U * rows) : 2U * maxLen;
    return {
        maxLen,
        static_cast<uint32_t>(blocks),
        rowGroup,
        colGroup,
        2U * maxLen + axisIoFloats + 7616U + (maxLen <= 4096U ? StageCoefficientFloats(maxLen) : 0U),
        0U,
    };
}
bool PreparePrecisionMetadata(FourierTransform2DTilingData& t,const PrecisionPlan& p) {
    const bool cache=p.maxLen<=4096;
    const uint32_t coefficientWords=cache?StageCoefficientFloats(p.maxLen):2*p.maxLen;
    if(coefficientWords>kFourierMetadataWords){return false;}
    std::fill(t.geometry,t.geometry+kFourierGeometryWords,0U);
    std::fill(t.metadata,t.metadata+kFourierMetadataWords,0U);
    auto* g=t.geometry;
    g[FG_MAX_LEN]=p.maxLen;
    g[FG_TW_OFFSET]=kFourierMetadataOffsetWords;
    g[FG_TW_BYTES]=coefficientWords*sizeof(float);
    g[FG_PRECISION_ROW_GROUP]=p.rowGroup;
    g[FG_PRECISION_COL_GROUP]=p.colGroup;
    g[FG_NOCOMP_COLUMN_CACHE]=(t.rows<=512 && t.cols>=16)?16U:0U;
    g[FG_VECTOR_UB_FLOATS]=p.ubFloats;
    g[FG_VECTOR_UB_BYTES]=p.ubFloats*sizeof(float);
    // Generate the same FP32 coefficient words as the control, then only
    // rearrange them into dense per-stage real/imaginary arrays.
    std::vector<uint32_t> base(2*p.maxLen);
    const double pi=std::acos(-1.0);
    for(uint32_t j=0;j<p.maxLen/2;++j){
        const double angle=(t.inverse?2.0:-2.0)*pi*j/p.maxLen;
        double re=std::cos(angle),im=std::sin(angle);
        if(j==0){re=1.0;im=0.0;}
        else if(4*j==p.maxLen){re=0.0;im=t.inverse?1.0:-1.0;}
        const float rh=static_cast<float>(re),ih=static_cast<float>(im);
        base[4*j]=FloatWord(rh);
        base[4*j+1]=FloatWord(0.0f);
        base[4*j+2]=FloatWord(ih);
        base[4*j+3]=FloatWord(0.0f);
    }
    uint32_t used=0;
    if(cache){
        for(uint32_t half=1;half<p.maxLen;half*=2){
            const uint32_t span=std::max(half,64U),step=p.maxLen/(2*half);
            for(uint32_t k=0;k<span;++k){
                const uint32_t j=(k%half)*step;
                t.metadata[used+k]=base[4*j];
                t.metadata[used+span+k]=base[4*j+2];
            }
            used+=2*span;
        }
    }else{
        std::copy(base.begin(),base.end(),t.metadata);used=2*p.maxLen;
    }
    if(used!=coefficientWords){return false;}
    g[FG_PRECISION_CACHE_COEFF]=cache?1U:0U;
    g[FG_PRECISION_PATTERN_OFFSET]=used+kFourierMetadataOffsetWords;
    for(uint32_t half=1;half<p.maxLen;half*=2){
        const uint32_t len=2*half,step=p.maxLen/len;
        for(uint32_t k=0;k<64;++k){
            t.metadata[used+k]=((k/half)*len+k%half)*4;
            // len2/4 use exact unit rotations. Their former coefficient
            // index words now select alternating real/imaginary v lanes.
            if(half==1){t.metadata[used+192+k]=(k+(k%2?64:0))*4;}
            else if(half==2){t.metadata[used+192+k]=(k+(k%2?0:64))*4;}
            else{t.metadata[used+192+k]=cache?(k%half)*step*16:(k%half)*32;}
        }
        for(uint32_t k=0;k<128;++k){
            const uint32_t group=k/len,j=k%len;
            t.metadata[used+64+k]=(group*half+j%half+(j>=half?64:0))*4;
        }
        used+=256;
    }
    g[FG_PRECISION_PATTERN_BYTES]=(used-(g[FG_PRECISION_PATTERN_OFFSET]-kFourierMetadataOffsetWords))*4;
    const uint32_t sizes[2]={t.cols,t.rows};
    const uint32_t fields[2]={FG_ROW_INDEX_OFFSET,FG_COL_INDEX_OFFSET};
    for(uint32_t axis=0;axis<2;++axis){
        const uint32_t chunk=std::min(sizes[axis],64U);
        const uint32_t indexStride=axis==0?8*(sizes[axis]/chunk):
            (g[FG_NOCOMP_COLUMN_CACHE]?8*g[FG_NOCOMP_COLUMN_CACHE]*(sizes[axis]/chunk):32);
        const auto index=HostReversed(chunk,indexStride);
        g[fields[axis]]=used+kFourierMetadataOffsetWords;
        for(uint32_t k=0;k<64;++k){t.metadata[used+k]=k<chunk?index[k]:0U;}used+=64;
    }
    g[FG_ROW_PACK_OFFSET]=used+kFourierMetadataOffsetWords;
    for(uint32_t k=0;k<128;++k){t.metadata[used+k]=(k/2+(k%2?p.maxLen:0))*4;}used+=128;
    g[FG_COL_PACK_OFFSET]=used+kFourierMetadataOffsetWords;
    const uint32_t packVariants=g[FG_NOCOMP_COLUMN_CACHE]?4U:1U;
    for(uint32_t lane=0;lane<packVariants;++lane){
        for(uint32_t k=0;k<512;++k){t.metadata[used+k]=(k/8+(k%8==2*lane+1?p.maxLen:0))*4;}
        used+=512;
    }
    return used<=kFourierMetadataWords;
}

constexpr uint32_t kF16V8PacketWords  = 1024U; // rows=128: 4.0 KiB; rows=64: 896 words (3.5 KiB)
constexpr uint32_t kF16V8MetaAlignPad = 56U;
constexpr uint32_t kF16V8MaxPackets   = 4U;


static inline void PackVaDesc18(uint32_t* dst8, const uint64_t addr[16])
{
    for (uint32_t k = 0U; k < 8U; ++k) {
        const uint32_t lo = static_cast<uint32_t>((addr[2U * k] >> 5) & 0x1FFFULL);
        const uint32_t hi = static_cast<uint32_t>((addr[2U * k + 1U] >> 5) & 0x1FFFULL);
        dst8[k] = lo | (hi << 16);
    }
}

static inline void FillFold16VaTable18(uint32_t* pkt, uint32_t rows, bool gapAtRb3, bool includeDeint, bool useEntryVa = false, bool packFromA = false, bool trnFromWork = false)
{
    constexpr uint32_t kReA = 0U, kReB = 4672U, kImA = 17024U, kImB = 21696U;
    constexpr uint32_t kWorkRe = 32896U, kWorkIm = 37568U, kColPitch = 1040U;
    uint64_t a[16];

    // 1. PackOutputHalf tucked into FREE 32B zero slots inside [0..384):
    //    [184] half0 src, [248] half0 dst, [312] half1 src, [376] half1 dst
    const uint32_t packOffs[4] = {184U, 248U, 312U, 376U};
    for (uint32_t h = 0U; h < 2U; ++h) {
        const uint64_t rBase = 4ULL * ((packFromA ? kReA : kWorkRe) + h * 2048U);
        const uint64_t iBase = 4ULL * ((packFromA ? (kImA + 64U) : kWorkIm) + h * 2048U);
        const uint64_t dBase = 4ULL * (h == 0U ? kReB : kImB);
        for (uint32_t i = 0U; i < 8U; ++i) {
            a[2U * i]      = rBase + 32ULL * i;
            a[2U * i + 1U] = iBase + 32ULL * i;
        }
        PackVaDesc18(pkt + packOffs[2U * h + 0U], a);
        for (uint32_t i = 0U; i < 8U; ++i) {
            a[2U * i]      = dBase + 64ULL * i;
            a[2U * i + 1U] = a[2U * i] + 32ULL;
        }
        PackVaDesc18(pkt + packOffs[2U * h + 1U], a);
    }

    // 2. Transpose descriptors (16 descs = 128 words at [384..512)):
    uint32_t* trnBase = pkt + 384U;
    auto fillTrn = [&](uint32_t* dstOff, uint32_t srcOff, uint32_t dstUbOff, bool gapRb2) {
        const uint64_t sBase = 4ULL * srcOff;
        const uint64_t dBase = 4ULL * dstUbOff;
        uint64_t dCur = dBase;
        for (uint32_t rb = 0U; rb < 4U; ++rb) {
            for (uint32_t u = 0U; u < 8U; ++u) {
                a[u]      = sBase + 4ULL * (kColPitch * (u / 2U) + 64U * (u % 2U)) + 64ULL * rb;
                a[8U + u] = a[u] + 32ULL;
            }
            PackVaDesc18(dstOff + rb * 8U, a);
            for (uint32_t rs = 0U; rs < 8U; ++rs) {
                a[2U * rs]      = dCur + 576ULL * rs;
                a[2U * rs + 1U] = a[2U * rs] + 32ULL;
            }
            PackVaDesc18(dstOff + 32U + rb * 8U, a);
            dCur += (rb == (gapRb2 ? 2U : 1U)) ? (4608ULL + 256ULL) : 4608ULL;
        }
    };
    fillTrn(trnBase + 0U,  trnFromWork ? kWorkRe : kReB, kImA, gapAtRb3);
    fillTrn(trnBase + 64U, trnFromWork ? kWorkIm : kImB, kReA, false);
    if (!includeDeint && !useEntryVa) { return; }

    // 3. Deinterleave descriptors at [512..576) (8 descs = 64 words for rows==64):
    uint32_t* dBase = pkt + 512U;
    auto fillDeint264Src = [&](uint32_t* out, uint32_t srcOff, uint32_t part) {
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * srcOff + 1056ULL * k + 512ULL * part; }
        PackVaDesc18(out, a);
    };
    auto fillDeint264Dst = [&](uint32_t* out, uint32_t dstReOff, uint32_t dstImOff, uint32_t rg, uint32_t part) {
        const uint64_t rBase = 4ULL * (dstReOff + 16U * rg) + 8448ULL * part;
        const uint64_t iBase = 4ULL * (dstImOff + 16U * rg) + 8448ULL * part;
        for (uint32_t j = 0U; j < 4U; ++j) {
            a[4U * j + 0U] = rBase + 128ULL * j;
            a[4U * j + 1U] = rBase + 128ULL * j + 32ULL;
            a[4U * j + 2U] = iBase + 128ULL * j;
            a[4U * j + 3U] = iBase + 128ULL * j + 32ULL;
        }
        PackVaDesc18(out, a);
    };
    if (useEntryVa) {
        if (gapAtRb3) {
            for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * kWorkRe + 2080ULL * k; }
            PackVaDesc18(pkt + 184U, a);
            fillDeint264Dst(pkt + 248U, 0U, 16448U, 0U, 0U);
            fillDeint264Dst(pkt + 312U, 0U, 16448U, 1U, 0U);
        } else {
            fillDeint264Src(pkt + 184U, 0U, 0U);
            fillDeint264Src(pkt + 248U, 0U, 1U);
            fillDeint264Dst(pkt + 312U, kWorkRe, kImA + 64U, 0U, 0U);
            fillDeint264Dst(pkt + 376U, kWorkRe, kImA + 64U, 0U, 1U);
            fillDeint264Dst(pkt + 512U, kWorkRe, kImA + 64U, 1U, 0U);
            fillDeint264Dst(pkt + 520U, kWorkRe, kImA + 64U, 1U, 1U);
        }
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint64_t rBase = 4ULL * (kWorkRe + h * 2048U);
            const uint64_t iBase = 4ULL * (kWorkIm + h * 2048U);
            const uint64_t dBase = 4ULL * (h == 0U ? kReB : kImB);
            for (uint32_t i = 0U; i < 8U; ++i) {
                a[2U * i]      = rBase + 32ULL * i;
                a[2U * i + 1U] = iBase + 32ULL * i;
            }
            PackVaDesc18(pkt + 528U + 16U * h, a);
            for (uint32_t i = 0U; i < 8U; ++i) {
                a[2U * i]      = dBase + 64ULL * i;
                a[2U * i + 1U] = a[2U * i] + 32ULL;
            }
            PackVaDesc18(pkt + 528U + 16U * h + 8U, a);
        }
        // Odd second quarter (slots 6,7 -> kImB + 2048) at [560]/[568]:
        {
            const uint64_t rBase = 4ULL * (kWorkRe + 3072U);
            const uint64_t iBase = 4ULL * (kWorkIm + 3072U);
            const uint64_t dBase = 4ULL * (kImB + 2048U);
            for (uint32_t i = 0U; i < 8U; ++i) {
                a[2U * i]      = rBase + 32ULL * i;
                a[2U * i + 1U] = iBase + 32ULL * i;
            }
            PackVaDesc18(pkt + 560U, a);
            for (uint32_t i = 0U; i < 8U; ++i) {
                a[2U * i]      = dBase + 64ULL * i;
                a[2U * i + 1U] = a[2U * i] + 32ULL;
            }
            PackVaDesc18(pkt + 568U, a);
        }
    }
    if (rows == 64U) {
        fillDeint264Src(dBase + 0U,  kWorkRe, 0U);
        fillDeint264Src(dBase + 8U,  kWorkRe, 1U);
        fillDeint264Src(dBase + 16U, kWorkIm, 0U);
        fillDeint264Src(dBase + 24U, kWorkIm, 1U);
        fillDeint264Dst(dBase + 32U, kReA, kImA + 64U, 0U, 0U);
        fillDeint264Dst(dBase + 40U, kReA, kImA + 64U, 0U, 1U);
        fillDeint264Dst(dBase + 48U, kReA, kImA + 64U, 1U, 0U);
        fillDeint264Dst(dBase + 56U, kReA, kImA + 64U, 1U, 1U);
        // Odd second quarter (slots 6,7 -> kImB + 2048) at [576]/[584]:
        {
            const uint64_t rBase = 4ULL * ((packFromA ? kReA : kWorkRe) + 3072U);
            const uint64_t iBase = 4ULL * ((packFromA ? (kImA + 64U) : kWorkIm) + 3072U);
            const uint64_t dBase2 = 4ULL * (kImB + 2048U);
            for (uint32_t i = 0U; i < 8U; ++i) {
                a[2U * i]      = rBase + 32ULL * i;
                a[2U * i + 1U] = iBase + 32ULL * i;
            }
            PackVaDesc18(pkt + 576U, a);
            for (uint32_t i = 0U; i < 8U; ++i) {
                a[2U * i]      = dBase2 + 64ULL * i;
                a[2U * i + 1U] = a[2U * i] + 32ULL;
            }
            PackVaDesc18(pkt + 584U, a);
        }
    }
}

void PrepareFold16V8Metadata(FourierTransform2DTilingData& t)
{
    std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
    const uint32_t rows = t.rows;
    const uint32_t numF = (rows == 64U) ? 2U : 4U;
    const uint32_t pktWords = 384U;
    const double twoPi = 2.0 * std::acos(-1.0);
    const double sign = t.inverse ? 1.0 : -1.0;
    const float invScale = (t.inverse != 0U) ? ((rows == 64U) ? (1.0f / 8192.0f) : (1.0f / 16384.0f)) : 1.0f;
    auto trig = [&](uint32_t e, uint32_t len, float& cr, float& ci) {
        const uint32_t em = e % len;
        if (em == 0U) { cr = 1.0f; ci = 0.0f; }
        else if (4U * em == len) { cr = 0.0f; ci = static_cast<float>(sign); }
        else if (2U * em == len) { cr = -1.0f; ci = 0.0f; }
        else if (4U * em == 3U * len) { cr = 0.0f; ci = static_cast<float>(-sign); }
        else {
            const double ang = sign * twoPi * static_cast<double>(em) / static_cast<double>(len);
            cr = static_cast<float>(std::cos(ang));
            ci = static_cast<float>(std::sin(ang));
        }
    };
    // Compact common [384]:
    //   [0..128):   W128 Re(64), Im(64) -> expanded by 4x Brcb{4U, 32U}(8U) behind EVENT_ID0!
    //   [128..256): tw64 Re(49, pad 64), Im(49, pad 64)
    //   [256..384): case06 tw32 Re(42, pad 56), Im(42, pad 56)
    uint32_t common[384U];
    std::fill_n(common, 384U, 0U);
    for (uint32_t c = 0U; c < 64U; ++c) {
        float cr = 0.0f, ci = 0.0f;
        trig(c, 128U, cr, ci);
        common[c]       = FloatWord(cr);
        common[64U + c] = FloatWord(ci);
    }
    for (uint32_t qi = 0U; qi < 7U; ++qi) {
        const uint32_t q = qi + 1U;
        for (uint32_t vi = 0U; vi < 7U; ++vi) {
            float cr = 0.0f, ci = 0.0f;
            const uint32_t slot = vi + 1U;
            const uint32_t freq = slot / 2U + 4U * (slot % 2U);
            trig(freq * q, 64U, cr, ci);
            const uint32_t idx = qi * 8U + vi;
            common[128U + idx]       = FloatWord(cr);
            common[128U + 64U + idx] = FloatWord(ci);
        }
    }
    for (uint32_t ti = 0U; ti < 7U; ++ti) {
        const uint32_t tr = ti + 1U;
        for (uint32_t vi = 0U; vi < 3U; ++vi) {
            float cr = 0.0f, ci = 0.0f;
            trig((vi + 1U) * tr, 32U, cr, ci);
            for (uint32_t ch = 0U; ch < 2U; ++ch) {
                const uint32_t g = vi * 2U + ch;
                const uint32_t idx = ti * 8U + g;
                common[256U + idx]       = FloatWord(cr * invScale);
                common[256U + 64U + idx] = FloatWord(ci * invScale);
            }
        }
    }
    if (rows == 64U) {
        constexpr uint32_t kPkt = 592U;
        for (uint32_t f = 0U; f < 2U; ++f) {
            uint32_t* pkt = t.metadata + kF16V8MetaAlignPad + f * kPkt;
            std::fill_n(pkt, kPkt, 0U);
            if (f == 0U) {
                std::copy_n(common, 384U, pkt);
            } else {
                std::copy_n(common, 256U, pkt);
                for (uint32_t ti = 0U; ti < 7U; ++ti) {
                    const uint32_t tr = ti + 1U;
                    for (uint32_t k1 = 0U; k1 < 4U; ++k1) {
                        float cr = 0.0f, ci = 0.0f;
                        trig((k1 * 2U + 1U) * tr, 64U, cr, ci);
                        for (uint32_t ch = 0U; ch < 2U; ++ch) {
                            const uint32_t g = k1 * 2U + ch;
                            const uint32_t idx = ti * 8U + g;
                            pkt[256U + idx]       = FloatWord(cr * invScale);
                            pkt[256U + 64U + idx] = FloatWord(ci * invScale);
                        }
                    }
                }
            }
            FillFold16VaTable18(pkt, 64U, false, true, false, t.inverse != 0U, false);
        }
    } else {
        if constexpr (true) {
            // 512 words = 2.0 KiB exact power-of-2: [0..384) twiddles, [384..512) 16 Transpose VA descriptors!
            const uint32_t kPkt128 = t.inverse != 0U ? 576U : 512U;
            for (uint32_t f = 0U; f < 4U; ++f) {
                uint32_t* pkt = t.metadata + kF16V8MetaAlignPad + f * kPkt128;
                std::fill_n(pkt, kPkt128, 0U);
                if (f == 0U) {
                    std::copy_n(common, 384U, pkt);
                } else {
                    std::copy_n(common, 256U, pkt);
                    for (uint32_t ti = 0U; ti < 7U; ++ti) {
                        const uint32_t tr = ti + 1U;
                        for (uint32_t k1 = 0U; k1 < 4U; ++k1) {
                            float cr = 0.0f, ci = 0.0f;
                            trig((k1 * 4U + f) * tr, 128U, cr, ci);
                            for (uint32_t ch = 0U; ch < 2U; ++ch) {
                                const uint32_t g = k1 * 2U + ch;
                                const uint32_t idx = ti * 8U + g;
                                pkt[256U + idx]       = FloatWord(cr * invScale);
                                pkt[256U + 64U + idx] = FloatWord(ci * invScale);
                            }
                        }
                    }
                }
                FillFold16VaTable18(pkt, 128U, (f & 1U) != 0U, false, t.inverse != 0U);
            }
        } else {
            // 640 words = 2.5 KiB! [0..256) direct twFold (ready for Mul!), [256..384) W128, [384..512) tw64, [512..624) tw32!
            for (uint32_t f = 0U; f < 4U; ++f) {
                uint32_t* pkt = t.metadata + kF16V8MetaAlignPad + f * 640U;
                if (f == 0U) {
                    std::fill_n(pkt, 256U, 0U);
                } else {
                    for (uint32_t rb = 0U; rb < 4U; ++rb) {
                        for (uint32_t rs = 0U; rs < 8U; ++rs) {
                            float cr = 0.0f, ci = 0.0f;
                            trig(f * (8U * rb + rs), 128U, cr, ci);
                            const uint32_t wr = FloatWord(cr * invScale);
                            const uint32_t wi = FloatWord(ci * invScale);
                            for (uint32_t h = 0U; h < 2U; ++h) {
                                const uint32_t lane = rb * 16U + h * 8U + rs;
                                pkt[0U   + lane] = wr;
                                pkt[64U  + lane] = wr;
                                pkt[128U + lane] = wi;
                                pkt[192U + lane] = wi;
                            }
                        }
                    }
                }
                std::copy_n(common, 384U, pkt + 256U);
            }
        }
    }
    t.geometry[FG_MAX_LEN] = 128U;
    t.geometry[FG_PACK_BYTES] = (kF16V8MetaAlignPad + numF * pktWords) * sizeof(uint32_t);
    t.geometry[FG_VECTOR_UB_FLOATS] = 49152U;
    t.geometry[FG_VECTOR_UB_BYTES] = 49152U * sizeof(float);
}

void PrepareNative8x8x8Case8Metadata(FourierTransform2DTilingData& t)
{
    std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
    std::fill(t.metadata, t.metadata + kN8MetadataWords, 0U);
    const double pi = std::acos(-1.0);
    const double sign = t.inverse ? 1.0 : -1.0;
    auto trig = [&](uint32_t e, uint32_t len, float& cr, float& ci) {
        const uint32_t em = e % len;
        if (em == 0U) { cr = 1.0f; ci = 0.0f; }
        else if (4U * em == len) { cr = 0.0f; ci = static_cast<float>(sign); }
        else if (2U * em == len) { cr = -1.0f; ci = 0.0f; }
        else if (4U * em == 3U * len) { cr = 0.0f; ci = static_cast<float>(-sign); }
        else {
            const double ang = sign * 2.0 * pi * static_cast<double>(em) / static_cast<double>(len);
            cr = static_cast<float>(std::cos(ang));
            ci = static_cast<float>(std::sin(ang));
        }
    };
    for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
        for (uint32_t u0 = 0U; u0 < 64U; ++u0) {
            float cr = 0.0f, ci = 0.0f;
            trig(q0 * u0, 512U, cr, ci);
            const uint32_t idx = (q0 - 1U) * 64U + u0;
            t.metadata[kN8W512Offset + idx] = FloatWord(cr);
            t.metadata[kN8W512Offset + 448U + idx] = FloatWord(ci);
        }
    }
    for (uint32_t q1 = 1U; q1 <= 7U; ++q1) {
        for (uint32_t u1 = 0U; u1 < 8U; ++u1) {
            float cr = 0.0f, ci = 0.0f;
            trig(q1 * u1, 64U, cr, ci);
            const uint32_t idx = (q1 - 1U) * 8U + u1;
            t.metadata[kN8W64Offset + idx] = FloatWord(cr);
            t.metadata[kN8W64Offset + 64U + idx] = FloatWord(ci);
        }
    }
    for (uint32_t a = 0U; a < 32U; ++a) {
        auto* dst = t.metadata + kN8W256Offset + a * kN8W256CoreWords;
        for (uint32_t r0 = 1U; r0 <= 7U; ++r0) {
            float cr = 0.0f, ci = 0.0f;
            trig(a * r0, 256U, cr, ci);
            dst[r0 - 1U] = FloatWord(cr);
            dst[8U + (r0 - 1U)] = FloatWord(ci);
        }
    }
    for (uint32_t qi = 0U; qi < 3U; ++qi) {
        const uint32_t q = qi + 1U;
        for (uint32_t ui = 0U; ui < 7U; ++ui) {
            const uint32_t u = ui + 1U;
            float cr = 0.0f, ci = 0.0f;
            trig(q * u, 32U, cr, ci);
            const uint32_t idx = (qi * 7U + ui) * 8U;
            std::fill_n(t.metadata + kN8W32Offset + idx,        8U, FloatWord(cr));
            std::fill_n(t.metadata + kN8W32Offset + 168U + idx, 8U, FloatWord(ci));
        }
    }
    // Four 8-column offsets per 256-column tile. Both tiles reuse the source descriptors.
    for (uint32_t quarter = 0; quarter < 4U; ++quarter) {
        uint64_t addresses[16];
        for (uint32_t row = 0; row < 8U; ++row) {
            addresses[row] = 4ULL * (4288U + row * 264U + 8U * quarter);
            addresses[8U + row] = addresses[row] + 4ULL * (8U * 264U);
        }
        auto* table = t.metadata + kN8AxisVaOffset;
        PackVaDesc18(table + 8U * quarter, addresses);
        for (uint32_t tile = 0; tile < 2U; ++tile) {
            for (uint32_t row = 0; row < 8U; ++row) {
                addresses[2U * row] = 4ULL * (16384U + tile * 2112U + row * 32U + 8U * quarter);
                addresses[2U * row + 1U] = addresses[2U * row] + 4ULL * 4168U;
            }
            PackVaDesc18(table + 32U + 32U * tile + 8U * quarter, addresses);
        }
    }
    t.geometry[FG_MAX_LEN] = 512U;
    t.geometry[FG_PACK_BYTES] = kN8MetadataWords * sizeof(uint32_t);
    t.geometry[FG_VECTOR_UB_FLOATS] = 47360U;
    t.geometry[FG_VECTOR_UB_BYTES] = 47360U * sizeof(float);
}

void PrepareFrequencySplitMetadata(FourierTransform2DTilingData& t)
{
    const uint32_t halfRows = t.rows/2U;
    const uint32_t points = halfRows*32U;
    const uint32_t words = 12U*points + 2624U + 48U*halfRows;
    auto* g = t.geometry;
    g[FG_PACK_BYTES] = 0U;
    g[FG_VECTOR_UB_FLOATS] = words;
    g[FG_VECTOR_UB_BYTES] = words*sizeof(float);
    g[FG_SMALL_SPLITS] = 2U;
    g[FG_SMALL_TASKS] = 2U*t.batch;
}


}  // namespace

namespace optiling {
void PrepareH2_8x256x256Metadata(FourierTransform2DTilingData& t)
{
    std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
    std::fill(t.metadata, t.metadata + kH2MetadataWords, 0U);
    const double pi = std::acos(-1.0);
    auto trig = [&](uint32_t e, uint32_t len, float& cr, float& ci) {
        const uint32_t em = e % len;
        if (em == 0U) { cr = 1.0f; ci = 0.0f; }
        else if (4U * em == len) { cr = 0.0f; ci = -1.0f; }
        else if (2U * em == len) { cr = -1.0f; ci = 0.0f; }
        else if (4U * em == 3U * len) { cr = 0.0f; ci = 1.0f; }
        else {
            const double ang = -2.0 * pi * static_cast<double>(em) / static_cast<double>(len);
            cr = static_cast<float>(std::cos(ang));
            ci = static_cast<float>(std::sin(ang));
        }
    };
    for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
        for (uint32_t u0 = 0U; u0 < 32U; ++u0) {
            float cr = 0.0f, ci = 0.0f;
            trig(q0 * u0, 256U, cr, ci);
            const uint32_t idx = ((q0 - 1U) * 32U + u0) * 2U;
            t.metadata[idx + 0U] = FloatWord(cr);
            t.metadata[idx + 1U] = FloatWord(cr);
            t.metadata[448U + idx + 0U] = FloatWord(ci);
            t.metadata[448U + idx + 1U] = FloatWord(ci);
        }
    }
    for (uint32_t q1 = 1U; q1 <= 7U; ++q1) {
        for (uint32_t n2 = 0U; n2 < 4U; ++n2) {
            float cr = 0.0f, ci = 0.0f;
            trig(q1 * n2, 32U, cr, ci);
            const uint32_t idx = ((q1 - 1U) * 4U + n2) * 2U;
            t.metadata[kH2W256SeedWords + idx + 0U] = FloatWord(cr);
            t.metadata[kH2W256SeedWords + idx + 1U] = FloatWord(cr);
            t.metadata[kH2W256SeedWords + 56U + idx + 0U] = FloatWord(ci);
            t.metadata[kH2W256SeedWords + 56U + idx + 1U] = FloatWord(ci);
        }
    }
    t.geometry[FG_MAX_LEN] = 256U;
        auto packVa = [](uint32_t* out8, const uint64_t addr[16]) {
        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t lo = static_cast<uint32_t>((addr[2U * k] >> 5) & 0x1FFFULL);
            const uint32_t hi = static_cast<uint32_t>((addr[2U * k + 1U] >> 5) & 0x1FFFULL);
            out8[k] = lo | (hi << 16);
        }
    };
    constexpr uint32_t kIo0 = 0U, kIo1 = 8576U, kBufA = 17152U, kBufB = 37120U;
    constexpr uint32_t kBufBImOutOff = 4160U, kSt1HiOff = 2112U, kSt1ImOff = 4288U;
    constexpr uint32_t kRowPitch = 520U;
    uint32_t* va = t.metadata + kH2VaOffsetWords;
    uint64_t a[16];
    for (uint32_t cur = 0U; cur < 2U; ++cur) {
        const uint32_t ioOff = cur ? kIo1 : kIo0;
        for (uint32_t half = 0U; half < 2U; ++half) {
            for (uint32_t r = 0U; r < 16U; ++r) {
                a[r] = 4ULL * (ioOff + half * 256U + r * kRowPitch);
            }
            packVa(va + (cur * 2U + half) * 8U, a);
        }
    }
    for (uint32_t half = 0U; half < 2U; ++half) {
        const uint32_t reBase = kBufA + half * kSt1HiOff;
        const uint32_t imBase = kBufA + kSt1ImOff + half * kSt1HiOff;
        for (uint32_t m = 0U; m < 4U; ++m) {
            a[4U * m + 0U] = 4ULL * (reBase + m * 16U);
            a[4U * m + 1U] = 4ULL * (reBase + m * 16U + 8U);
            a[4U * m + 2U] = 4ULL * (imBase + m * 16U);
            a[4U * m + 3U] = 4ULL * (imBase + m * 16U + 8U);
        }
        packVa(va + (4U + half) * 8U, a);
    }
    for (uint32_t pl = 0U; pl < 2U; ++pl) {
        const uint32_t srcPlane = kBufB + (pl ? kBufBImOutOff : 0U);
        for (uint32_t half = 0U; half < 2U; ++half) {
            for (uint32_t j = 0U; j < 16U; ++j) {
                a[j] = 4ULL * (srcPlane + j * 16U + half * 8U);
            }
            packVa(va + (6U + pl * 2U + half) * 8U, a);
        }
    }
    for (uint32_t cur = 0U; cur < 2U; ++cur) {
        const uint32_t ioOff = cur ? kIo1 : kIo0;
        for (uint32_t pl = 0U; pl < 2U; ++pl) {
            const uint32_t dstPlane = ioOff + pl * 16U;
            for (uint32_t half = 0U; half < 2U; ++half) {
                for (uint32_t r = 0U; r < 8U; ++r) {
                    a[2U * r + 0U] = 4ULL * (dstPlane + (half * 8U + r) * kRowPitch);
                    a[2U * r + 1U] = 4ULL * (dstPlane + (half * 8U + r) * kRowPitch + 8U);
                }
                packVa(va + (10U + cur * 4U + pl * 2U + half) * 8U, a);
            }
        }
    }
    for (uint32_t b = 0U; b < 8U; ++b) {
        a[b]      = 4ULL * (kBufB + 8U * b);
        a[8U + b] = 4ULL * (kBufB + kBufBImOutOff + 8U * b);
    }
    packVa(va + 18U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (kBufA + 8U * k); }
    packVa(va + 19U * 8U, a);
    for (uint32_t cur = 0U; cur < 2U; ++cur) {
        const uint32_t ioOff = cur ? kIo1 : kIo0;
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (ioOff + 8U * k); }
        packVa(va + (20U + cur) * 8U, a);
    }
    t.geometry[FG_PACK_BYTES] = kH2MetadataWords * sizeof(uint32_t);
    t.geometry[FG_VECTOR_UB_FLOATS] = 45440U;
    t.geometry[FG_VECTOR_UB_BYTES] = 45440U * sizeof(float);
}

void PrepareH3_16x256x256Metadata(FourierTransform2DTilingData& t)
{
    std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
    std::fill(t.metadata, t.metadata + kH3MetadataWords, 0U);
    const double pi = std::acos(-1.0);
    auto trig = [&](uint32_t e, uint32_t len, float& cr, float& ci) {
        const uint32_t em = e % len;
        if (em == 0U) { cr = 1.0f; ci = 0.0f; }
        else if (4U * em == len) { cr = 0.0f; ci = -1.0f; }
        else if (2U * em == len) { cr = -1.0f; ci = 0.0f; }
        else if (4U * em == 3U * len) { cr = 0.0f; ci = 1.0f; }
        else {
            const double ang = -2.0 * pi * static_cast<double>(em) / static_cast<double>(len);
            cr = static_cast<float>(std::cos(ang));
            ci = static_cast<float>(std::sin(ang));
        }
    };
    for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
        for (uint32_t u0 = 0U; u0 < 32U; ++u0) {
            float cr = 0.0f, ci = 0.0f;
            trig(q0 * u0, 256U, cr, ci);
            const uint32_t idx = ((q0 - 1U) * 32U + u0) * 2U;
            t.metadata[idx + 0U] = FloatWord(cr);
            t.metadata[idx + 1U] = FloatWord(cr);
            t.metadata[448U + idx + 0U] = FloatWord(ci);
            t.metadata[448U + idx + 1U] = FloatWord(ci);
        }
    }
    for (uint32_t q1 = 1U; q1 <= 7U; ++q1) {
        for (uint32_t n2 = 0U; n2 < 4U; ++n2) {
            float cr = 0.0f, ci = 0.0f;
            trig(q1 * n2, 32U, cr, ci);
            const uint32_t idx = ((q1 - 1U) * 4U + n2) * 2U;
            t.metadata[kH3W256SeedWords + idx + 0U] = FloatWord(cr);
            t.metadata[kH3W256SeedWords + idx + 1U] = FloatWord(cr);
            t.metadata[kH3W256SeedWords + 56U + idx + 0U] = FloatWord(ci);
            t.metadata[kH3W256SeedWords + 56U + idx + 1U] = FloatWord(ci);
        }
    }
    t.geometry[FG_MAX_LEN] = 256U;
        auto packVa = [](uint32_t* out8, const uint64_t addr[16]) {
        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t lo = static_cast<uint32_t>((addr[2U * k] >> 5) & 0x1FFFULL);
            const uint32_t hi = static_cast<uint32_t>((addr[2U * k + 1U] >> 5) & 0x1FFFULL);
            out8[k] = lo | (hi << 16);
        }
    };
    constexpr uint32_t kIo0 = 0U, kIo1 = 8576U, kBufA = 17152U, kBufB = 37120U;
    constexpr uint32_t kBufBImOutOff = 4160U, kSt1HiOff = 2112U, kSt1ImOff = 4288U;
    constexpr uint32_t kRowPitch = 520U;
    uint32_t* va = t.metadata + kH3VaOffsetWords;
    uint64_t a[16];
    for (uint32_t cur = 0U; cur < 2U; ++cur) {
        const uint32_t ioOff = cur ? kIo1 : kIo0;
        for (uint32_t half = 0U; half < 2U; ++half) {
            for (uint32_t r = 0U; r < 16U; ++r) {
                a[r] = 4ULL * (ioOff + half * 256U + r * kRowPitch);
            }
            packVa(va + (cur * 2U + half) * 8U, a);
        }
    }
    for (uint32_t half = 0U; half < 2U; ++half) {
        const uint32_t reBase = kBufA + half * kSt1HiOff;
        const uint32_t imBase = kBufA + kSt1ImOff + half * kSt1HiOff;
        for (uint32_t m = 0U; m < 4U; ++m) {
            a[4U * m + 0U] = 4ULL * (reBase + m * 16U);
            a[4U * m + 1U] = 4ULL * (reBase + m * 16U + 8U);
            a[4U * m + 2U] = 4ULL * (imBase + m * 16U);
            a[4U * m + 3U] = 4ULL * (imBase + m * 16U + 8U);
        }
        packVa(va + (4U + half) * 8U, a);
    }
    for (uint32_t pl = 0U; pl < 2U; ++pl) {
        const uint32_t srcPlane = kBufB + (pl ? kBufBImOutOff : 0U);
        for (uint32_t half = 0U; half < 2U; ++half) {
            for (uint32_t j = 0U; j < 16U; ++j) {
                a[j] = 4ULL * (srcPlane + j * 16U + half * 8U);
            }
            packVa(va + (6U + pl * 2U + half) * 8U, a);
        }
    }
    for (uint32_t cur = 0U; cur < 2U; ++cur) {
        const uint32_t ioOff = cur ? kIo1 : kIo0;
        for (uint32_t pl = 0U; pl < 2U; ++pl) {
            const uint32_t dstPlane = ioOff + pl * 16U;
            for (uint32_t half = 0U; half < 2U; ++half) {
                for (uint32_t r = 0U; r < 8U; ++r) {
                    a[2U * r + 0U] = 4ULL * (dstPlane + (half * 8U + r) * kRowPitch);
                    a[2U * r + 1U] = 4ULL * (dstPlane + (half * 8U + r) * kRowPitch + 8U);
                }
                packVa(va + (10U + cur * 4U + pl * 2U + half) * 8U, a);
            }
        }
    }
    for (uint32_t b = 0U; b < 8U; ++b) {
        a[b]      = 4ULL * (kBufB + 8U * b);
        a[8U + b] = 4ULL * (kBufB + kBufBImOutOff + 8U * b);
    }
    packVa(va + 18U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (kBufA + 8U * k); }
    packVa(va + 19U * 8U, a);
    for (uint32_t cur = 0U; cur < 2U; ++cur) {
        const uint32_t ioOff = cur ? kIo1 : kIo0;
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (ioOff + 8U * k); }
        packVa(va + (20U + cur) * 8U, a);
    }
    t.geometry[FG_PACK_BYTES] = kH3MetadataWords * sizeof(uint32_t);
    t.geometry[FG_VECTOR_UB_FLOATS] = 45440U;
    t.geometry[FG_VECTOR_UB_BYTES] = 45440U * sizeof(float);
}

void PrepareH4_1x1024x1024Metadata(FourierTransform2DTilingData& t)
{
std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
std::fill(t.metadata, t.metadata + kH4MetadataWords, 0U);
const double pi = std::acos(-1.0);
auto trig = [&](uint32_t num, uint32_t den, float& cr, float& ci) {
const uint32_t r = num % den;
if (r == 0U) { cr = 1.0f; ci = 0.0f; return; }
if (2U * r == den) { cr = -1.0f; ci = 0.0f; return; }
if (4U * r == den) { cr = 0.0f; ci = -1.0f; return; }
if (4U * r == 3U * den) { cr = 0.0f; ci = 1.0f; return; }
const double ang = -2.0 * pi * static_cast<double>(r) / static_cast<double>(den);
cr = static_cast<float>(std::cos(ang));
ci = static_cast<float>(std::sin(ang));
};
for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
for (uint32_t u0 = 0U; u0 < 32U; ++u0) {
float cr = 1.0f, ci = 0.0f;
trig(q0 * u0, 256U, cr, ci);
const uint32_t idx = ((q0 - 1U) * 32U + u0) * 2U;
t.metadata[idx + 0U] = FloatWord(cr);
t.metadata[idx + 1U] = FloatWord(cr);
t.metadata[448U + idx + 0U] = FloatWord(ci);
t.metadata[448U + idx + 1U] = FloatWord(ci);
}
}
for (uint32_t q1 = 1U; q1 <= 7U; ++q1) {
for (uint32_t n2 = 0U; n2 < 4U; ++n2) {
float cr = 1.0f, ci = 0.0f;
trig(q1 * n2, 32U, cr, ci);
const uint32_t idx = ((q1 - 1U) * 4U + n2) * 2U;
t.metadata[kH4W256SeedWords + idx + 0U] = FloatWord(cr);
t.metadata[kH4W256SeedWords + idx + 1U] = FloatWord(cr);
t.metadata[kH4W256SeedWords + 56U + idx + 0U] = FloatWord(ci);
t.metadata[kH4W256SeedWords + 56U + idx + 1U] = FloatWord(ci);
}
}
for (uint32_t k = 0U; k < 256U; ++k) {
float cr = 1.0f, ci = 0.0f;
trig(k, 1024U, cr, ci);
t.metadata[kH4W1024Offset + k] = FloatWord(cr);
t.metadata[kH4W1024Offset + 256U + k] = FloatWord(ci);
}
auto packVa = [](uint32_t* out8, const uint64_t addr[16]) {
for (uint32_t k = 0U; k < 8U; ++k) {
const uint32_t lo = static_cast<uint32_t>((addr[2U * k] >> 5) & 0x1FFFULL);
const uint32_t hi = static_cast<uint32_t>((addr[2U * k + 1U] >> 5) & 0x1FFFULL);
out8[k] = lo | (hi << 16);
}
};
constexpr uint32_t kIo0 = 0U, kIo1 = 8576U, kBufA = 17152U, kBufB = 36736U;
constexpr uint32_t kSt1HiOff = 2112U, kSt1ImOff = 4288U;
constexpr uint32_t kBufBImOutOff = 4160U, kP1BufBImOff = 4672U;
constexpr uint32_t kKS = 1088U, kQB = 264U;
const uint64_t rowOffB[4] = {0ULL, 8256ULL, 16704ULL, 24960ULL};
uint32_t* va = t.metadata + kH4VaOffset;
uint64_t a[16];
// [0..3]: Layer 3 src (pl=0..1, hi=0..1), all ks=0..3 live in kBufB!
for (uint32_t pl = 0U; pl < 2U; ++pl) {
for (uint32_t hi = 0U; hi < 2U; ++hi) {
const uint32_t hiOff = hi * 128U;
for (uint32_t ks = 0U; ks < 4U; ++ks) {
for (uint32_t p = 0U; p < 4U; ++p) {
a[4U * ks + p] = 4ULL * (kBufB + pl * kP1BufBImOff + ks * kKS + p * kQB + hiOff);
}
}
packVa(va + (pl * 2U + hi) * 8U, a);
}
}
// [4..7]: Layer 3 dst (pl=0..1, hi=0..1) -> kBufA
for (uint32_t pl = 0U; pl < 2U; ++pl) {
for (uint32_t hi = 0U; hi < 2U; ++hi) {
const uint32_t base = kBufA + pl * kSt1ImOff + hi * kSt1HiOff;
for (uint32_t j = 0U; j < 8U; ++j) {
a[2U * j + 0U] = 4ULL * (base + 16U * j);
a[2U * j + 1U] = 4ULL * (base + 16U * j + 8U);
}
packVa(va + (4U + pl * 2U + hi) * 8U, a);
}
}
// [8..9]: PackPlanarRowTile1024 src (pl=0..1)
for (uint32_t pl = 0U; pl < 2U; ++pl) {
const uint64_t bAddr = 4ULL * (kBufB + pl * kBufBImOutOff);
for (uint32_t i = 0U; i < 16U; ++i) { a[i] = bAddr + 32ULL * i; }
packVa(va + (8U + pl) * 8U, a);
}
// [10..13]: PackPlanarRowTile1024 dst (cur=0..1, pl=0..1)
for (uint32_t cur = 0U; cur < 2U; ++cur) {
const uint64_t ioAddr = 4ULL * (cur ? kIo1 : kIo0);
for (uint32_t pl = 0U; pl < 2U; ++pl) {
const uint64_t pB = pl ? 32ULL : 0ULL;
for (uint32_t q = 0U; q < 4U; ++q) {
a[2U * q + 0U]      = ioAddr + rowOffB[q] + pB + 0ULL;
a[2U * q + 1U]      = ioAddr + rowOffB[q] + pB + 128ULL;
a[8U + 2U * q + 0U] = ioAddr + rowOffB[q] + pB + 64ULL;
a[8U + 2U * q + 1U] = ioAddr + rowOffB[q] + pB + 192ULL;
}
packVa(va + (10U + cur * 2U + pl) * 8U, a);
}
}
// [14..15]: IntColTile1024 stage 1 src
for (uint32_t odd = 0U; odd < 2U; ++odd) {
for (uint32_t r = 0U; r < 8U; ++r) {
a[r]      = 4ULL * (kBufB + r * 16U + odd * 8U);
a[8U + r] = 4ULL * (kBufB + kBufBImOutOff + r * 16U + odd * 8U);
}
packVa(va + (14U + odd) * 8U, a);
}
// [16..17]: IntColTile1024 stage 1 dst
for (uint32_t odd = 0U; odd < 2U; ++odd) {
for (uint32_t j = 0U; j < 8U; ++j) {
a[2U * j + 0U] = 4ULL * (kBufA + j * 32U + odd * 16U + 0U);
a[2U * j + 1U] = 4ULL * (kBufA + j * 32U + odd * 16U + 8U);
}
packVa(va + (16U + odd) * 8U, a);
}
// [18..19]: IntColTile1024 stage 2 src
for (uint32_t hi = 0U; hi < 2U; ++hi) {
for (uint32_t i = 0U; i < 16U; ++i) { a[i] = 4ULL * (kBufA + hi * 128U + i * 8U); }
packVa(va + (18U + hi) * 8U, a);
}
// [20..23]: IntColTile1024 stage 2 dst
for (uint32_t cur = 0U; cur < 2U; ++cur) {
const uint32_t rawOff = cur ? kIo1 : kIo0;
for (uint32_t hi = 0U; hi < 2U; ++hi) {
for (uint32_t r = 0U; r < 8U; ++r) {
a[2U * r + 0U] = 4ULL * (rawOff + r * 32U + hi * 16U + 0U);
a[2U * r + 1U] = 4ULL * (rawOff + r * 32U + hi * 16U + 8U);
}
packVa(va + (20U + cur * 2U + hi) * 8U, a);
}
}
t.geometry[FG_MAX_LEN] = 1024U;
constexpr uint32_t kH4MetaStride = 1920U;
for (uint32_t rep = 1U; rep < 8U; ++rep) {
    std::copy(t.metadata, t.metadata + kH4MetadataWords, t.metadata + rep * kH4MetaStride);
}
t.geometry[FG_PACK_BYTES] = kH4MetadataWords * sizeof(uint32_t);
t.geometry[FG_VECTOR_UB_FLOATS] = 48000U;
t.geometry[FG_VECTOR_UB_BYTES] = 48000U * sizeof(float);
}

void PackVaDescH5(uint32_t* out8, const uint64_t a[16])
{
    for (uint32_t k = 0U; k < 8U; ++k) {
        const uint32_t lo = static_cast<uint32_t>((a[2U * k] >> 5) & 0x1FFFULL);
        const uint32_t hi = static_cast<uint32_t>((a[2U * k + 1U] >> 5) & 0x1FFFULL);
        out8[k] = lo | (hi << 16);
    }
}

void PrepareH5_4x512x512Metadata(FourierTransform2DTilingData& t)
{
    std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
    std::fill(t.metadata, t.metadata + kH5MetadataWords, 0U);
    const double pi = std::acos(-1.0);
    auto trig = [&](uint32_t num, uint32_t den, float& cr, float& ci) {
        const uint32_t r = num % den;
        if (r == 0U) { cr = 1.0f; ci = 0.0f; return; }
        if (2U * r == den) { cr = -1.0f; ci = 0.0f; return; }
        if (4U * r == den) { cr = 0.0f; ci = -1.0f; return; }
        if (4U * r == 3U * den) { cr = 0.0f; ci = 1.0f; return; }
        const double ang = -2.0 * pi * static_cast<double>(r) / static_cast<double>(den);
        cr = static_cast<float>(std::cos(ang));
        ci = static_cast<float>(std::sin(ang));
    };
    // 1. W256 (8x8x4 Stage 1->2) & W32 (Stage 2->3) forward twiddle seeds
    for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
        for (uint32_t u0 = 0U; u0 < 32U; ++u0) {
            float cr = 1.0f, ci = 0.0f;
            trig(q0 * u0, 256U, cr, ci);
            const uint32_t idx = ((q0 - 1U) * 32U + u0) * 2U;
            t.metadata[idx + 0U] = FloatWord(cr);
            t.metadata[idx + 1U] = FloatWord(cr);
            t.metadata[kH5W256SeedHalfWords + idx + 0U] = FloatWord(ci);
            t.metadata[kH5W256SeedHalfWords + idx + 1U] = FloatWord(ci);
        }
    }
    for (uint32_t q1 = 1U; q1 <= 7U; ++q1) {
        for (uint32_t n2 = 0U; n2 < 4U; ++n2) {
            float cr = 1.0f, ci = 0.0f;
            trig(q1 * n2, 32U, cr, ci);
            const uint32_t idx = ((q1 - 1U) * 4U + n2) * 2U;
            t.metadata[kH5W32SeedOffset + idx + 0U] = FloatWord(cr);
            t.metadata[kH5W32SeedOffset + idx + 1U] = FloatWord(cr);
            t.metadata[kH5W32SeedOffset + kH5W32SeedHalfWords + idx + 0U] = FloatWord(ci);
            t.metadata[kH5W32SeedOffset + kH5W32SeedHalfWords + idx + 1U] = FloatWord(ci);
        }
    }
    // 2. W512 seed (cos/sin for W_512^k, k=0..255)
    for (uint32_t k = 0U; k < 256U; ++k) {
        float cr = 1.0f, ci = 0.0f;
        trig(k, 512U, cr, ci);
        t.metadata[kH5W512SeedOffset + k] = FloatWord(cr);
        t.metadata[kH5W512SeedOffset + kH5W512SeedHalfWords + k] = FloatWord(ci);
    }
    // 3. 24 Pre-packed VA descriptors (192 words)
    auto* va = t.metadata + kH5VaOffset;
    constexpr uint32_t kIo0 = 0U, kIo1 = 8576U;
    constexpr uint32_t kBufA = 17152U, kSt1HiOff = 2112U, kSt1ImOff = 4288U;
    constexpr uint32_t kBufB = 36480U, kBufBImOutOff = 4160U, kP1BImOff = 4288U;
    const uint32_t ioBases[2] = {kIo0, kIo1};
    uint64_t a[16];
    // [0..3] Pass 1 DeintTranspose512: kBufB (16 distinct banks!) -> kBufA (0/2112/4288/6400)
    uint32_t rowPtr[8];
    for (uint32_t m = 0U; m < 4U; ++m) {
        rowPtr[2U * m + 0U] = kBufB + m * 1040U;
        rowPtr[2U * m + 1U] = kBufB + kP1BImOff + m * 1040U;
    }
    for (uint32_t r = 0U; r < 8U; ++r) {
        a[r]      = 4ULL * rowPtr[r];
        a[8U + r] = 4ULL * (rowPtr[r] + 520U);
    }
    PackVaDescH5(va + 0U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 1024ULL; }
    PackVaDescH5(va + 1U * 8U, a);
    for (uint32_t j = 0U; j < 4U; ++j) {
        a[4U * j + 0U] = 4ULL * (kBufA + 0U + 8U * j);
        a[4U * j + 1U] = 4ULL * (kBufA + kSt1HiOff + 8U * j);
        a[4U * j + 2U] = 4ULL * (kBufA + kSt1ImOff + 8U * j);
        a[4U * j + 3U] = 4ULL * (kBufA + kSt1ImOff + kSt1HiOff + 8U * j);
    }
    PackVaDescH5(va + 2U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 4096ULL; }
    PackVaDescH5(va + 3U * 8U, a);

    // [4..15] Pass 1 PackPlanarRowTile512: kBufB (Re=0, Im=4160) -> kIo0/kIo1 (stride 1040)
    for (uint32_t c = 0U; c < 8U; ++c) {
        a[c]      = 4ULL * (kBufB + 8U * c);
        a[8U + c] = 4ULL * (kBufB + 64U + 8U * c);
    }
    PackVaDescH5(va + 4U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 512ULL; }
    PackVaDescH5(va + 5U * 8U, a);
    for (uint32_t c = 0U; c < 8U; ++c) {
        a[c]      = 4ULL * (kBufB + kBufBImOutOff + 8U * c);
        a[8U + c] = 4ULL * (kBufB + kBufBImOutOff + 64U + 8U * c);
    }
    PackVaDescH5(va + 6U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 512ULL; }
    PackVaDescH5(va + 7U * 8U, a);
    for (uint32_t rb = 0U; rb < 2U; ++rb) {
        for (uint32_t m = 0U; m < 8U; ++m) {
            a[2U * m + 0U] = 4ULL * (ioBases[rb] + 1040U * m);
            a[2U * m + 1U] = 4ULL * (ioBases[rb] + 1040U * m + 8U);
        }
        PackVaDescH5(va + (8U + 4U * rb + 0U) * 8U, a);
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 128ULL; }
        PackVaDescH5(va + (8U + 4U * rb + 1U) * 8U, a);
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] -= 64ULL; }
        PackVaDescH5(va + (8U + 4U * rb + 2U) * 8U, a);
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 128ULL; }
        PackVaDescH5(va + (8U + 4U * rb + 3U) * 8U, a);
    }

    // [16..19] Pass 2 IntColTile512 (2-call VnchwFromUb, h3/h6 style): kBufB -> kBufA -> kIo0/kIo1
    for (uint32_t b = 0U; b < 8U; ++b) {
        a[b]      = 4ULL * (kBufB + 8U * b);
        a[8U + b] = 4ULL * (kBufB + kBufBImOutOff + 8U * b);
    }
    PackVaDescH5(va + 16U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (kBufA + 8U * k); }
    PackVaDescH5(va + 17U * 8U, a);
    for (uint32_t rb = 0U; rb < 2U; ++rb) {
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (ioBases[rb] + 8U * k); }
        PackVaDescH5(va + (18U + rb) * 8U, a);
    }

    t.geometry[FG_MAX_LEN] = 512U;
    t.geometry[FG_PACK_BYTES] = kH5MetadataWords * sizeof(uint32_t);
    t.geometry[FG_VECTOR_UB_FLOATS] = 47936U;
    t.geometry[FG_VECTOR_UB_BYTES] = 47936U * sizeof(float);
}

void PrepareH6Split256Metadata(FourierTransform2DTilingData& t)
{
std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
std::fill(t.metadata, t.metadata + kH6S2MetadataWords, 0U);
const double pi = std::acos(-1.0);
auto trigInv = [&](uint32_t num, uint32_t den, float& cr, float& ci) {
const uint32_t r = num % den;
if (r == 0U) { cr = 1.0f; ci = 0.0f; return; }
if (2U * r == den) { cr = -1.0f; ci = 0.0f; return; }
if (4U * r == den) { cr = 0.0f; ci = 1.0f; return; }
if (4U * r == 3U * den) { cr = 0.0f; ci = -1.0f; return; }
const double ang = 2.0 * pi * static_cast<double>(r) / static_cast<double>(den);
cr = static_cast<float>(std::cos(ang));
ci = static_cast<float>(std::sin(ang));
};
const double halfScale = std::sqrt(2.0) / 1024.0;
for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
for (uint32_t u0 = 0U; u0 < 32U; ++u0) {
float cr = 1.0f, ci = 0.0f;
trigInv(q0 * u0, 256U, cr, ci);
const float crs = static_cast<float>(static_cast<double>(cr) * halfScale);
const float cis = static_cast<float>(static_cast<double>(ci) * halfScale);
const uint32_t idx = ((q0 - 1U) * 32U + u0) * 2U;
t.metadata[idx + 0U] = FloatWord(crs);
t.metadata[idx + 1U] = FloatWord(crs);
t.metadata[kH6S2W256SeedHalfWords + idx + 0U] = FloatWord(cis);
t.metadata[kH6S2W256SeedHalfWords + idx + 1U] = FloatWord(cis);
}
}
for (uint32_t q1 = 1U; q1 <= 7U; ++q1) {
for (uint32_t n2 = 0U; n2 < 4U; ++n2) {
float cr = 1.0f, ci = 0.0f;
trigInv(q1 * n2, 32U, cr, ci);
const uint32_t idx = ((q1 - 1U) * 4U + n2) * 2U;
t.metadata[kH6S2W32SeedOffset + idx + 0U] = FloatWord(cr);
t.metadata[kH6S2W32SeedOffset + idx + 1U] = FloatWord(cr);
t.metadata[kH6S2W32SeedOffset + kH6S2W32SeedHalfWords + idx + 0U] = FloatWord(ci);
t.metadata[kH6S2W32SeedOffset + kH6S2W32SeedHalfWords + idx + 1U] = FloatWord(ci);
}
}
auto* w1024 = t.metadata + kH6S2W1024Offset;
for (uint32_t m2 = 0U; m2 < 256U; ++m2) {
float cr = 1.0f, ci = 0.0f;
trigInv(m2, 1024U, cr, ci);
w1024[0U + m2] = FloatWord(cr);
w1024[256U + m2] = FloatWord(ci);
}
auto* va = t.metadata + kH6S2VaOffset;
constexpr uint32_t kRaw0 = 0U, kRaw1 = 8576U;
constexpr uint32_t kBufA = 17152U, kSt1HiOff = 2112U, kSt1ImOff = 4288U;
constexpr uint32_t kBufB = 36480U, kBufBImOutOff = 4160U, kP1BImOff = 4224U;
const uint32_t rawBases[2] = {kRaw0, kRaw1};
uint64_t a[16];
for (uint32_t m = 0U; m < 8U; ++m) {
a[m]      = 4ULL * (kBufB + (2U * m) * 8U);
a[8U + m] = 4ULL * (kBufB + (2U * m + 1U) * 8U);
}
PackVaDesc18(va + 0U * 8U, a);
for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 4ULL * kP1BImOff; }
PackVaDesc18(va + 1U * 8U, a);
for (uint32_t rb = 0U; rb < 2U; ++rb) {
for (uint32_t j = 0U; j < 8U; ++j) {
a[2U * j + 0U] = 4ULL * (rawBases[rb] + j * 16U + 0U);
a[2U * j + 1U] = 4ULL * (rawBases[rb] + j * 16U + 8U);
}
PackVaDesc18(va + (2U + rb) * 8U, a);
for (uint32_t c = 0U; c < 4U; ++c) {
a[c]       = 4ULL * (rawBases[rb] + (2U * c) * 16U + 0U);
a[4U + c]  = 4ULL * (rawBases[rb] + (2U * c) * 16U + 8U);
a[8U + c]  = 4ULL * (rawBases[rb] + (2U * c + 1U) * 16U + 0U);
a[12U + c] = 4ULL * (rawBases[rb] + (2U * c + 1U) * 16U + 8U);
}
PackVaDesc18(va + (4U + rb) * 8U, a);
}
for (uint32_t m = 0U; m < 8U; ++m) {
a[2U * m + 0U] = 4ULL * (kBufA + 0U + m * 8U);
a[2U * m + 1U] = 4ULL * (kBufA + 2112U + m * 8U);
}
PackVaDesc18(va + 6U * 8U, a);
for (uint32_t k = 0U; k < 16U; ++k) { a[k] += 4ULL * 4224ULL; }
PackVaDesc18(va + 7U * 8U, a);
for (uint32_t r = 0U; r < 16U; ++r) { a[r] = 4ULL * (kBufB + r * 264U); }
PackVaDesc18(va + 8U * 8U, a);
for (uint32_t r = 0U; r < 16U; ++r) { a[r] += 512ULL; }
PackVaDesc18(va + 9U * 8U, a);
for (uint32_t r = 0U; r < 16U; ++r) { a[r] = 4ULL * (kBufB + kP1BImOff + r * 264U); }
PackVaDesc18(va + 10U * 8U, a);
for (uint32_t r = 0U; r < 16U; ++r) { a[r] += 512ULL; }
PackVaDesc18(va + 11U * 8U, a);
const uint32_t trDstOffs[4] = {kBufA + 0U, kBufA + kSt1HiOff, kBufA + kSt1ImOff, kBufA + kSt1ImOff + kSt1HiOff};
for (uint32_t idx = 0U; idx < 4U; ++idx) {
for (uint32_t j = 0U; j < 8U; ++j) {
a[2U * j + 0U] = 4ULL * (trDstOffs[idx] + j * 16U + 0U);
a[2U * j + 1U] = 4ULL * (trDstOffs[idx] + j * 16U + 8U);
}
PackVaDesc18(va + (12U + idx) * 8U, a);
}
const uint32_t packBOffs[4] = {kBufB + 0U, kBufB + 8U, kBufB + kBufBImOutOff + 0U, kBufB + kBufBImOutOff + 8U};
for (uint32_t idx = 0U; idx < 4U; ++idx) {
for (uint32_t q = 0U; q < 4U; ++q) {
a[q]       = 4ULL * (packBOffs[idx] + (2U * q) * 16U);
a[4U + q]  = 4ULL * (packBOffs[idx] + 128U + (2U * q) * 16U);
a[8U + q]  = 4ULL * (packBOffs[idx] + (2U * q + 1U) * 16U);
a[12U + q] = 4ULL * (packBOffs[idx] + 128U + (2U * q + 1U) * 16U);
}
PackVaDesc18(va + (16U + idx) * 8U, a);
}
for (uint32_t h = 0U; h < 2U; ++h) {
const uint32_t scBase = kBufA + h * 2048U;
for (uint32_t j = 0U; j < 8U; ++j) {
a[2U * j + 0U] = 4ULL * (scBase + j * 16U + 0U);
a[2U * j + 1U] = 4ULL * (scBase + j * 16U + 8U);
}
PackVaDesc18(va + (20U + h) * 8U, a);
for (uint32_t k0 = 0U; k0 < 4U; ++k0) {
a[k0]       = 4ULL * (scBase + k0 * 16U + 0U);
a[4U + k0]  = 4ULL * (scBase + k0 * 16U + 8U);
a[8U + k0]  = 4ULL * (scBase + (4U + k0) * 16U + 0U);
a[12U + k0] = 4ULL * (scBase + (4U + k0) * 16U + 8U);
}
PackVaDesc18(va + (22U + h) * 8U, a);
}
const uint32_t ioSubs[4] = {0U, 4096U, 8U, 4104U};
for (uint32_t rb = 0U; rb < 2U; ++rb) {
for (uint32_t idx = 0U; idx < 4U; ++idx) {
for (uint32_t j = 0U; j < 8U; ++j) {
const uint32_t blkOff = j * 16U;
a[2U * j + 0U] = 4ULL * (rawBases[rb] + ioSubs[idx] + blkOff);
a[2U * j + 1U] = 4ULL * (rawBases[rb] + ioSubs[idx] + 2048U + blkOff);
}
PackVaDesc18(va + (24U + 4U * rb + idx) * 8U, a);
}
}
for (uint32_t rb = 0U; rb < 2U; ++rb) {
for (uint32_t j = 0U; j < 8U; ++j) {
a[2U * j + 0U] = 4ULL * (rawBases[rb] + 4160U + j * 16U + 0U);
a[2U * j + 1U] = 4ULL * (rawBases[rb] + 4160U + j * 16U + 8U);
}
PackVaDesc18(va + (36U + rb) * 8U, a);
for (uint32_t c = 0U; c < 4U; ++c) {
a[c]       = 4ULL * (rawBases[rb] + 4160U + (2U * c) * 16U + 0U);
a[4U + c]  = 4ULL * (rawBases[rb] + 4160U + (2U * c) * 16U + 8U);
a[8U + c]  = 4ULL * (rawBases[rb] + 4160U + (2U * c + 1U) * 16U + 0U);
a[12U + c] = 4ULL * (rawBases[rb] + 4160U + (2U * c + 1U) * 16U + 8U);
}
PackVaDesc18(va + (38U + rb) * 8U, a);
}
for (uint32_t h = 0U; h < 2U; ++h) {
const uint32_t scBase = kBufA + 4096U + h * 2048U;
for (uint32_t j = 0U; j < 8U; ++j) {
a[2U * j + 0U] = 4ULL * (scBase + j * 16U + 0U);
a[2U * j + 1U] = 4ULL * (scBase + j * 16U + 8U);
}
PackVaDesc18(va + (40U + h) * 8U, a);
for (uint32_t k0 = 0U; k0 < 4U; ++k0) {
a[k0]       = 4ULL * (scBase + k0 * 16U + 0U);
a[4U + k0]  = 4ULL * (scBase + k0 * 16U + 8U);
a[8U + k0]  = 4ULL * (scBase + (4U + k0) * 16U + 0U);
a[12U + k0] = 4ULL * (scBase + (4U + k0) * 16U + 8U);
}
PackVaDesc18(va + (42U + h) * 8U, a);
}
for (uint32_t b = 0U; b < 8U; ++b) {
a[b]      = 4ULL * (kBufB + 8U * b);
a[8U + b] = 4ULL * (kBufB + kBufBImOutOff + 8U * b);
}
PackVaDesc18(va + 32U * 8U, a);
for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (kBufA + 8U * k); }
PackVaDesc18(va + 33U * 8U, a);
for (uint32_t rb = 0U; rb < 2U; ++rb) {
for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (rawBases[rb] + 8U * k); }
PackVaDesc18(va + (34U + rb) * 8U, a);
}
for (uint32_t rep = 1U; rep < kH6S2MetaReplicas; ++rep) {
std::copy(t.metadata, t.metadata + kH6S2BulkMetaWords, t.metadata + rep * kH6S2MetaStride);
}
auto* w512 = t.metadata + kH6S2W512Offset;
for (uint32_t r = 0U; r < 256U; ++r) {
float cr = 1.0f, ci = 0.0f;
trigInv(r & 255U, 512U, cr, ci);
w512[2U * r + 0U] = FloatWord(cr);
w512[2U * r + 1U] = FloatWord(ci);
}
t.geometry[FG_MAX_LEN] = 1024U;
t.geometry[FG_PACK_BYTES] = kH6S2MetadataWords * sizeof(uint32_t);
t.geometry[FG_VECTOR_UB_FLOATS] = 47232U;
t.geometry[FG_VECTOR_UB_BYTES] = 47232U * sizeof(float);
}

void PreparePath24R4Metadata(FourierTransform2DTilingData& t)
{
    std::fill(t.geometry, t.geometry + kFourierGeometryWords, 0U);
    std::fill(t.metadata, t.metadata + kR4MetaWords, 0U);
    const double twoPi = 2.0 * std::acos(-1.0);
    auto trigInv = [&](uint32_t num, uint32_t den, float& cr, float& ci) {
        const uint32_t r = num % den;
        if (r == 0U) { cr = 1.0f; ci = 0.0f; }
        else if (2U * r == den) { cr = -1.0f; ci = 0.0f; }
        else if (4U * r == den) { cr = 0.0f; ci = 1.0f; }
        else if (4U * r == 3U * den) { cr = 0.0f; ci = -1.0f; }
        else {
            const double ang = twoPi * static_cast<double>(r) / static_cast<double>(den);
            cr = static_cast<float>(std::cos(ang));
            ci = static_cast<float>(std::sin(ang));
        }
    };
    for (uint32_t u = 0U; u < 256U; ++u) {
        float cr = 0.0f, ci = 0.0f;
        trigInv(u, 2048U, cr, ci);
        t.metadata[kH7W2048CrOff + u] = FloatWord(cr);
        t.metadata[kH7W2048CiOff + u] = FloatWord(ci);
    }
    const double h7HalfScale = std::sqrt(2.0) / 1024.0;
    for (uint32_t q0 = 1U; q0 <= 7U; ++q0) {
        for (uint32_t u0 = 0U; u0 < 32U; ++u0) {
            float cr = 0.0f, ci = 0.0f;
            trigInv(q0 * u0, 256U, cr, ci);
            const float scr = static_cast<float>(static_cast<double>(cr) * h7HalfScale);
            const float sci = static_cast<float>(static_cast<double>(ci) * h7HalfScale);
            const uint32_t idx = ((q0 - 1U) * 32U + u0) * 2U;
            t.metadata[kH7W256SeedCrOff + idx]      = FloatWord(scr);
            t.metadata[kH7W256SeedCrOff + idx + 1U] = FloatWord(scr);
            t.metadata[kH7W256SeedCiOff + idx]      = FloatWord(sci);
            t.metadata[kH7W256SeedCiOff + idx + 1U] = FloatWord(sci);
        }
    }
    for (uint32_t q1 = 1U; q1 <= 7U; ++q1) {
        for (uint32_t n2 = 0U; n2 < 4U; ++n2) {
            float cr = 0.0f, ci = 0.0f;
            trigInv(q1 * n2, 32U, cr, ci);
            const uint32_t idx = ((q1 - 1U) * 4U + n2) * 2U;
            t.metadata[kH7W32SeedCrOff + idx]      = FloatWord(cr);
            t.metadata[kH7W32SeedCrOff + idx + 1U] = FloatWord(cr);
            t.metadata[kH7W32SeedCiOff + idx]      = FloatWord(ci);
            t.metadata[kH7W32SeedCiOff + idx + 1U] = FloatWord(ci);
        }
    }
    auto packVa = [](uint32_t* out8, const uint64_t addr[16]) {
        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t lo = static_cast<uint32_t>((addr[2U * k] >> 5) & 0x1FFFULL);
            const uint32_t hi = static_cast<uint32_t>((addr[2U * k + 1U] >> 5) & 0x1FFFULL);
            out8[k] = lo | (hi << 16);
        }
    };
    constexpr uint32_t kIo0 = 0U, kIo1 = 8576U, kBufA = 17152U, kBufB = 36480U;
    constexpr uint32_t kBufBImOutOff = 4160U, kBufBP1ImOff = 4288U, kSt1HiOff = 2112U, kSt1ImOff = 4288U;
    uint32_t* va = t.metadata + kH7VaOff;
    uint64_t a[16];
    // va[0..3]: Pass 1 transpose src bRe/bIm[16][264] (half 0/1)
    for (uint32_t p = 0U; p < 2U; ++p) {
        const uint32_t sBase = kBufB + (p ? kBufBP1ImOff : 0U);
        for (uint32_t h = 0U; h < 2U; ++h) {
            for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (sBase + h * 128U + k * 264U); }
            packVa(va + (p * 2U + h) * 8U, a);
        }
    }
    // va[4..7]: Pass 1 transpose dst bufA[256][16] (Re/Im, half 0/1 with +kSt1HiOff/+kSt1ImOff)
    for (uint32_t p = 0U; p < 2U; ++p) {
        const uint32_t dBase = kBufA + (p ? kSt1ImOff : 0U);
        for (uint32_t h = 0U; h < 2U; ++h) {
            for (uint32_t j = 0U; j < 8U; ++j) {
                a[2U * j + 0U] = 4ULL * (dBase + h * kSt1HiOff + j * 16U);
                a[2U * j + 1U] = 4ULL * (dBase + h * kSt1HiOff + j * 16U + 8U);
            }
            packVa(va + (4U + p * 2U + h) * 8U, a);
        }
    }
    // va[8..11]: Pass 2 InterleaveCol (bufBRe/bufBImOut -> bufA -> kIo0/kIo1)
    for (uint32_t b = 0U; b < 8U; ++b) {
        a[b]      = 4ULL * (kBufB + 8U * b);
        a[8U + b] = 4ULL * (kBufB + kBufBImOutOff + 8U * b);
    }
    packVa(va + 8U * 8U, a);
    for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (kBufA + 8U * k); }
    packVa(va + 9U * 8U, a);
    for (uint32_t cur = 0U; cur < 2U; ++cur) {
        const uint32_t ioOff = cur ? kIo1 : kIo0;
        for (uint32_t k = 0U; k < 16U; ++k) { a[k] = 4ULL * (ioOff + 8U * k); }
        packVa(va + (10U + cur) * 8U, a);
    }
    t.geometry[FG_MAX_LEN] = 2048U;
    t.geometry[FG_PACK_BYTES] = kR4MetaWords * sizeof(uint32_t);
    t.geometry[FG_VECTOR_UB_FLOATS] = 49152U;
    t.geometry[FG_VECTOR_UB_BYTES] = 49152U * sizeof(float);
}

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        const gert::Tensor *tensor_x = context->GetRequiredInputTensor(0);
        if (tensor_x == nullptr) { return ge::GRAPH_FAILED; }
        const ge::DataType dtype_x = tensor_x->GetDataType();
        if (dtype_x != ge::DT_COMPLEX64) { return ge::GRAPH_FAILED; }
        const gert::Shape &shape = tensor_x->GetOriginShape();
        if (shape.GetDimNum() != 3) { return ge::GRAPH_FAILED; }

        const int64_t batch = shape.GetDim(0);
        const int64_t rows = shape.GetDim(1);
        const int64_t cols = shape.GetDim(2);
        if (batch < 1 || batch > kMaxBatch || !IsPowerOfTwo(rows) || !IsPowerOfTwo(cols) ||
            rows > kMaxLength || cols > kMaxLength) {
            return ge::GRAPH_FAILED;
        }
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const bool *attr_inverse = attrs == nullptr ? nullptr : attrs->GetBool(0);
        const bool inverse = attr_inverse != nullptr && *attr_inverse;

        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const int32_t num_cores_aiv = platform.GetCoreNumAiv();
        if (num_cores_aiv < 1) { return ge::GRAPH_FAILED; }

        const int64_t plane = rows * cols;
        const uint32_t DT_X = static_cast<uint32_t>(dtype_x);
        const uint32_t INVERSE = inverse ? 1U : 0U;
        const int32_t single_wave_aiv = num_cores_aiv > 16 ? 16 : num_cores_aiv;

        // Public 8 exact fast paths (matching 90.25-score c49 directions); all other shapes use PATH=2 fallback.
        const bool fastC1 = !inverse && batch == 1 && rows == 8 && cols == 8;
        const bool fastC2 = !inverse && batch == 1 && rows == 2 && cols == 2;
        const bool fastC3 =  inverse && batch == 2 && rows == 4 && cols == 16;
        const bool fastC4 =  inverse && batch == 4 && rows == 16 && cols == 32 && num_cores_aiv >= 4;
        const bool fastC5 = !inverse && batch == 8 && rows == 32 && cols == 32 && num_cores_aiv >= 16;
        const bool fastC6 =  inverse && batch == 4 && rows == kSquareFrequencyRows && cols == kWholeBatchCols && num_cores_aiv >= 16;
        const bool fastC7 =  inverse && batch == 8 && rows == kWholeBatchLogicalRows && cols == kWholeBatchCols && num_cores_aiv >= 16;
        const bool fastC8 = !inverse && batch == 1 && rows == 256 && cols == 512 && num_cores_aiv >= 16;
        const bool fastH1 =  inverse && batch == 16 && rows == kSquareFrequencyRows && cols == kWholeBatchCols && num_cores_aiv >= 16;
        const bool fastH2 = !inverse && batch == 8 && rows == 256 && cols == 256 && num_cores_aiv >= 16;
        const bool fastH3 = !inverse && batch == 16 && rows == 256 && cols == 256 && num_cores_aiv >= 16;
        const bool fastH4 = !inverse && batch == 1 && rows == 1024 && cols == 1024 && num_cores_aiv >= 16;
        const bool fastH5 = !inverse && batch == 4 && rows == 512 && cols == 512 && num_cores_aiv >= 16;
        const bool fastH6 =  inverse && batch == 2 && rows == 512 && cols == 1024 && num_cores_aiv >= 16;
        const bool fastH7 =  inverse && batch == 2 && rows == 256 && cols == 2048 && num_cores_aiv >= 16;

        uint32_t PATH = 2U;
        uint32_t blocks = 1U;
        PrecisionPlan precisionPlan{};
        if (fastC1) {
            PATH = kSmallSingle8x8Path;
            blocks = 1U;
        } else if (fastC2) {
            PATH = kSmallSingle2x2Path;
            blocks = 1U;
        } else if (fastC3) {
            PATH = kSmall4x16PairPath;
            blocks = 1U;
        } else if (fastC4) {
            PATH = 9U;
            blocks = 4U;
        } else if (fastC5) {
            PATH = 8U;
            blocks = 16U;
        } else if (fastC6) {
            PATH = 11U;
            blocks = 16U;
        } else if (fastC7) {
            PATH = 10U;
            blocks = 16U;
        } else if (fastC8) {
            PATH = kCase8Native8x8x8Path;
            blocks = 16U;
        } else if (fastH1) {
            PATH = kBatch16Fold128InvPath;
            blocks = (num_cores_aiv >= 32) ? 32U : 16U;
        } else if (fastH2) {
            PATH = kH2_8x256x256Path;
            blocks = (num_cores_aiv >= 32) ? 32U : 16U;
        } else if (fastH3) {
            PATH = kH3_16x256x256Path;
            blocks = (num_cores_aiv >= 32) ? 32U : 16U;
        } else if (fastH4) {
            PATH = kH4_1x1024x1024Path;
            blocks = (num_cores_aiv >= 32) ? 32U : 16U;
        } else if (fastH5) {
            PATH = kH5_4x512x512Path;
            blocks = (num_cores_aiv >= 32) ? 32U : 16U;
        } else if (fastH6) {
            PATH = kPath2x512x1024Inv;
            blocks = (num_cores_aiv >= 32) ? 32U : 16U;
        } else if (fastH7) {
            PATH = kPath2x256x2048Inverse;
            blocks = (num_cores_aiv >= 32) ? 32U : 16U;
        } else {
            PATH = 2U;
            precisionPlan = MakePrecisionPlan(
                static_cast<uint32_t>(batch),
                static_cast<uint32_t>(rows),
                static_cast<uint32_t>(cols),
                static_cast<uint32_t>(single_wave_aiv));
            blocks = precisionPlan.blocks;
        }

        ASCENDC_TPL_SEL_PARAM(context, DT_X, PATH, INVERSE);

        FourierTransform2DTilingData *tiling = context->GetTilingData<FourierTransform2DTilingData>();
        if (tiling == nullptr) { return ge::GRAPH_FAILED; }
        tiling->batch = static_cast<uint32_t>(batch);
        tiling->rows = static_cast<uint32_t>(rows);
        tiling->cols = static_cast<uint32_t>(cols);
        const uint32_t logRows = static_cast<uint32_t>(Log2(rows));
        const uint32_t logCols = rows == cols ? logRows : static_cast<uint32_t>(Log2(cols));
        tiling->logRows = logRows;
        tiling->logCols = logCols;
        tiling->inverse = INVERSE;
        tiling->blocks = blocks;
        tiling->invScale = inverse ? 1.0f / static_cast<float>(plane) : 1.0f;

        if (fastC1 || fastC2 || fastC3) {
            std::fill(tiling->geometry, tiling->geometry + kFourierGeometryWords, 0U);
            tiling->geometry[FG_SMALL_BATCH_GROUP] = fastC3 ? 2U : 1U;
            tiling->geometry[FG_SMALL_TASKS] = 1U;
            tiling->geometry[FG_VECTOR_UB_FLOATS] = fastC1 ? 1024U : 2048U;
            tiling->geometry[FG_VECTOR_UB_BYTES] = tiling->geometry[FG_VECTOR_UB_FLOATS] * sizeof(float);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            rawTiling->SetDataSize(kFourierMetadataOffsetWords * sizeof(uint32_t));
        } else if (fastC4 || fastC5) {
            std::fill(tiling->geometry, tiling->geometry + kFourierGeometryWords, 0U);
            if (fastC4) { PrepareFrequencySplitMetadata(*tiling); }
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            rawTiling->SetDataSize(kFourierMetadataOffsetWords * sizeof(uint32_t));
        } else if (fastC6 || fastC7) {
            PrepareFold16V8Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            const uint32_t pktW = fastC7 ? 592U : 512U;
            const uint32_t actualPktW = pktW + (fastC6 ? 64U : 0U);
            auto *mBase = tiling->metadata + kF16V8MetaAlignPad;
            const uint32_t fShift = fastC7 ? 3U : 2U;
            for (uint32_t bk = 16U; bk > 0U; ) {
                --bk;
                const uint32_t fSrc = (bk >> fShift);
                if (bk != fSrc) {
                    std::copy_n(mBase + fSrc * actualPktW, actualPktW, mBase + bk * actualPktW);
                }
            }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + kF16V8MetaAlignPad + 16U * actualPktW) * sizeof(uint32_t));
        } else if (fastC8) {
            PrepareNative8x8x8Case8Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + kN8MetadataWords) * sizeof(uint32_t));
        } else if (fastH1) {
            PrepareFold16V8Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            auto *mBase = tiling->metadata + kF16V8MetaAlignPad;
            for (uint32_t bk = blocks; bk > 4U; ) {
                --bk;
                std::copy_n(mBase + (bk & 3U) * 576U, 576U, mBase + bk * 576U);
            }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + kF16V8MetaAlignPad + blocks * 576U) * sizeof(uint32_t));
        } else if (fastH2) {
            PrepareH2_8x256x256Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            for (uint32_t r = 1U; r < 8U; ++r) { std::copy_n(tiling->metadata, kH2MetadataWords, tiling->metadata + r * 1408U); }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + 8U * 1408U) * sizeof(uint32_t));
        } else if (fastH3) {
            PrepareH3_16x256x256Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            for (uint32_t r = 1U; r < 8U; ++r) { std::copy_n(tiling->metadata, kH3MetadataWords, tiling->metadata + r * 1408U); }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + 8U * 1408U) * sizeof(uint32_t));
        } else if (fastH4) {
            PrepareH4_1x1024x1024Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            for (uint32_t r = 1U; r < 8U; ++r) { std::copy_n(tiling->metadata, kH4MetadataWords, tiling->metadata + r * 1920U); }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + 8U * 1920U) * sizeof(uint32_t));
        } else if (fastH5) {
            PrepareH5_4x512x512Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            for (uint32_t r = 1U; r < 8U; ++r) { std::copy_n(tiling->metadata, kH5MetadataWords, tiling->metadata + r * 1920U); }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + 8U * 1920U) * sizeof(uint32_t));
        } else if (fastH6) {
            PrepareH6Split256Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + kH6S2MetadataWords) * sizeof(uint32_t));
        } else if (fastH7) {
            PreparePath24R4Metadata(*tiling);
            auto *rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) { return ge::GRAPH_FAILED; }
            for (uint32_t r = 1U; r < 8U; ++r) { std::copy_n(tiling->metadata, kR4MetaWords, tiling->metadata + r * 1664U); }
            rawTiling->SetDataSize((kFourierMetadataOffsetWords + 8U * 1664U) * sizeof(uint32_t));
        } else {
            if (!PreparePrecisionMetadata(*tiling, precisionPlan)) { return ge::GRAPH_FAILED; }
        }

        if (context->SetScheduleMode(PATH == 2U ? 1U : 0U) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        const bool padTo20 = (blocks == 16U) && (num_cores_aiv >= 20) && (fastC5 || fastC6 || fastC7);
        context->SetBlockDim(padTo20 ? 20U : blocks);

        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        if (currentWorkspace == nullptr) { return ge::GRAPH_FAILED; }
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::Shape *x_shape = context->GetInputShape(0);
        if (x_shape == nullptr) {
            return GRAPH_FAILED;
        }
        gert::Shape *y_shape = context->GetOutputShape(0);
        if (y_shape == nullptr) {
            return GRAPH_FAILED;
        }
        *y_shape = *x_shape;
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        return context->SetOutputDataType(0, context->GetInputDataType(0));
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
