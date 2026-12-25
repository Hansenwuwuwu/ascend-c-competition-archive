// Host Tiling for ComplexDiv (3-dtype generalized broadcast templates)
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>

#include "../op_kernel/complex_div_tiling.h"

namespace optiling {
namespace {
constexpr uint32_t KIND_FP16 = 0u;
constexpr uint32_t KIND_FP32 = 1u;
constexpr uint32_t KIND_CPLX = 2u;

constexpr uint64_t KEY_TINY_SC_DIV = 0ull;
constexpr uint64_t KEY_TINY_COL    = 1ull;
constexpr uint64_t KEY_TINY_COL_W  = 2ull;
constexpr uint64_t KEY_BCAST_OUTER = 3ull;
constexpr uint64_t KEY_BCAST_ROW_PRE = 4ull;
constexpr uint64_t KEY_BCAST_ROW   = 5ull;
constexpr uint64_t KEY_GEN_STREAM  = 6ull;
constexpr uint64_t KEY_BCAST_GEN   = 7ull;

constexpr uint64_t KEY_C64_TINY_SC     = 0ull;
constexpr uint64_t KEY_C64_TINY_COL    = 1ull;
constexpr uint64_t KEY_C64_OUTER       = 2ull;
constexpr uint64_t KEY_C64_ROW_PRELOAD = 3ull;
constexpr uint64_t KEY_C64_ROW_DSR_BIG = 4ull;
constexpr uint64_t KEY_C64_ROW_DVD_BIG = 5ull;
constexpr uint64_t KEY_C64_ROW_GEN     = 6ull;
constexpr uint64_t KEY_C64_CONTIG      = 7ull;
constexpr uint64_t KEY_C64_GEN         = 8ull;

constexpr uint32_t TINY_SAME            = 0u;
constexpr uint32_t TINY_SCALAR_DIVISOR  = 1u;
constexpr uint32_t TINY_COL_BLK         = 2u;
constexpr uint32_t TINY_GENERAL         = 3u;
constexpr uint32_t TINY_SCALAR_DIVIDEND = 4u;

constexpr uint32_t SIDE_DIVISOR  = 0u;
constexpr uint32_t SIDE_DIVIDEND = 1u;

constexpr uint32_t GEN_FALLBACK        = 0u;
constexpr uint32_t GEN_CONTIG_SAME     = 5u;
constexpr uint32_t GEN_SCALAR_DIVISOR  = 6u;
constexpr uint32_t GEN_SCALAR_DIVIDEND = 7u;
constexpr uint32_t GEN_BCAST_OUTER     = 8u;
constexpr uint32_t GEN_TINY            = 9u;

// Tunable block and schedule targets for multi-core broadcast dispatch
#ifndef BLK_ROW_MED
#define BLK_ROW_MED 20u
#endif
#ifndef BLK_OUTER_MED
#define BLK_OUTER_MED 20u
#endif
#ifndef BLK_CONTIG_BIG
#define BLK_CONTIG_BIG 20u
#endif
#ifndef BLK_C64_BIG
#define BLK_C64_BIG 64u
#endif
#ifndef BLK_REAL_GEN
#define BLK_REAL_GEN 20u
#endif
#ifndef SCHED_MODE
#define SCHED_MODE 1u
#endif
#ifndef SCHED_C64_CONTIG
#define SCHED_C64_CONTIG 1u
#endif
#ifndef C64_USHIFT11
#define C64_USHIFT11 0
#endif
#ifndef BLK_F32_ROW_MED
#define BLK_F32_ROW_MED 20u
#endif
#ifndef BLK_F32_OUTER
#define BLK_F32_OUTER 20u
#endif
#ifndef BLK_F32_ROW_DSR_BIG
#define BLK_F32_ROW_DSR_BIG 20u
#endif
#ifndef BLK_F32_ROW_DVD_BIG
#define BLK_F32_ROW_DVD_BIG 20u
#endif
#ifndef SCHED_F32_ROW_MED
#define SCHED_F32_ROW_MED 1u
#endif
#ifndef SCHED_F32_OUTER
#define SCHED_F32_OUTER 1u
#endif
#ifndef SCHED_F32_ROW_DSR_BIG
#define SCHED_F32_ROW_DSR_BIG 0u
#endif
#ifndef SCHED_F32_ROW_DVD_BIG
#define SCHED_F32_ROW_DVD_BIG 1u
#endif
#ifndef BLK_C64_ROW_MED
#define BLK_C64_ROW_MED 20u
#endif
#ifndef BLK_C64_OUTER
#define BLK_C64_OUTER 20u
#endif
#ifndef BLK_C64_ROW_DSR_BIG
#define BLK_C64_ROW_DSR_BIG 20u
#endif
#ifndef BLK_C64_ROW_DVD_BIG
#define BLK_C64_ROW_DVD_BIG 20u
#endif
#ifndef SCHED_C64_ROW_MED
#define SCHED_C64_ROW_MED 1u
#endif
#ifndef SCHED_C64_OUTER
#define SCHED_C64_OUTER 1u
#endif
#ifndef SCHED_C64_ROW_DSR_BIG
#define SCHED_C64_ROW_DSR_BIG 0u
#endif
#ifndef SCHED_C64_ROW_DVD_BIG
#define SCHED_C64_ROW_DVD_BIG 0u
#endif

inline uint32_t GetAvailAiv(gert::TilingContext *context) {
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t c = platform.GetCoreNumAiv();
    return (c > 0) ? static_cast<uint32_t>(c) : 1u;
}

inline uint32_t ClampCores(uint32_t want, uint32_t maxCores) {
    return (want < maxCores) ? want : maxCores;
}

inline void Get2DShape(const gert::StorageShape &ss, uint32_t &n, uint32_t &m) {
    const auto &s = ss.GetStorageShape();
    const size_t nd = s.GetDimNum();
    if (nd == 0u) {
        n = 1u; m = 1u;
    } else if (nd == 1u) {
        n = 1u; m = static_cast<uint32_t>(s.GetDim(0));
    } else {
        uint64_t lead = 1ull;
        for (size_t i = 0u; i + 1u < nd; ++i) lead *= static_cast<uint64_t>(s.GetDim(i));
        n = static_cast<uint32_t>(lead);
        m = static_cast<uint32_t>(s.GetDim(nd - 1u));
    }
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    const gert::Tensor *t0 = context->GetRequiredInputTensor(0);
    const gert::Tensor *t1 = context->GetRequiredInputTensor(1);
    if (t0 == nullptr || t1 == nullptr) return ge::GRAPH_FAILED;

    const ge::DataType dtype = t0->GetDataType();
    uint32_t kind = KIND_FP32;
    if (dtype == ge::DT_FLOAT16) kind = KIND_FP16;
    else if (dtype == ge::DT_FLOAT) kind = KIND_FP32;
    else if (dtype == ge::DT_COMPLEX64) kind = KIND_CPLX;
    else return ge::GRAPH_FAILED;

    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0u;

    uint32_t n0 = 1u, m0 = 1u, n1 = 1u, m1 = 1u;
    Get2DShape(t0->GetShape(), n0, m0);
    Get2DShape(t1->GetShape(), n1, m1);

    const uint32_t outN = (n0 > n1) ? n0 : n1;
    const uint32_t outM = (m0 > m1) ? m0 : m1;
    const uint64_t totalOut = static_cast<uint64_t>(outN) * static_cast<uint64_t>(outM);
    const bool sameShape = (n0 == n1) && (m0 == m1);

    auto *td = context->GetTilingData<ComplexDivTilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;

    const uint64_t tinyMax = (kind == KIND_CPLX) ? 1024ull : 4096ull;
    if (totalOut <= tinyMax) {
        context->SetBlockDim(1u);
        context->SetScheduleMode(0u);
        if (kind == KIND_CPLX) {
            if (totalOut == 0ull) {
                td->p0 = 0u; td->p1 = 0u; td->p2 = 0u; td->p3 = 0u;
                td->p4 = 0u; td->p5 = 0u; td->p6 = TINY_GENERAL; td->p7 = GEN_TINY;
                context->SetTilingKey(KEY_C64_GEN);
                context->GetRawTilingData()->SetDataSize(32u);
                return ge::GRAPH_SUCCESS;
            }
            const uint32_t cnt = static_cast<uint32_t>(totalOut);
            if (n0 == 1u && m0 == 1u && n1 == outN && m1 == outM) {
                const uint32_t bytes = cnt << 3u;
                const uint32_t blks  = (bytes + 31u) >> 5u;
                const uint32_t reps  = (cnt + 63u) >> 6u;
                td->p0 = (bytes & 0x3fffu) | ((blks & 0x3ffu) << 14u) | ((reps & 0x3fu) << 24u);
                context->SetTilingKey(KEY_C64_TINY_SC);
                context->GetRawTilingData()->SetDataSize(4u);
                return ge::GRAPH_SUCCESS;
            }
            if (totalOut > 1ull && n0 == outN && m0 == outM && n1 == outN && m1 == 1u &&
                outN <= 8u && outM <= 16u && cnt <= 128u) {
                const uint32_t outBytes = cnt << 3u;
                const uint32_t xBlks    = (outBytes + 31u) >> 5u;
                const uint32_t divBlks  = (outN > 4u) ? 2u : 1u;
                const uint32_t reps     = (cnt + 63u) >> 6u;
                const bool isWide       = (outM > 8u);
                uint32_t vmask = 0u;
                if (isWide) {
                    vmask = (outM == 16u) ? 0u : ((1u << outM) - 1u);
                } else {
                    vmask = (outM == 8u) ? 0u : (((1u << outM) - 1u) * 0x01010101u);
                }
                td->p0 = (outBytes & 0x7ffu) | ((xBlks & 0x3fu) << 11u) | ((divBlks & 3u) << 17u) |
                         ((reps & 3u) << 19u) | ((isWide ? 1u : 0u) << 21u);
                td->p1 = vmask;
                context->SetTilingKey(KEY_C64_TINY_COL);
                context->GetRawTilingData()->SetDataSize(8u);
                return ge::GRAPH_SUCCESS;
            }
            uint32_t sub = TINY_GENERAL;
            if (sameShape) sub = TINY_SAME;
            else if (n1 == 1u && m1 == 1u && n0 == outN && m0 == outM) sub = TINY_SCALAR_DIVISOR;
            td->p0 = outN; td->p1 = outM; td->p2 = n0; td->p3 = m0;
            td->p4 = n1;   td->p5 = m1;   td->p6 = sub; td->p7 = GEN_TINY;
            context->SetTilingKey(KEY_C64_GEN);
            context->GetRawTilingData()->SetDataSize(32u);
            return ge::GRAPH_SUCCESS;
        }
        if (totalOut == 0ull) {
            td->p0 = 0u; td->p1 = 0u; td->p6 = 0u; td->p7 = 0u;
            context->SetTilingKey(KEY_BCAST_GEN);
            context->GetRawTilingData()->SetDataSize(32u);
            return ge::GRAPH_SUCCESS;
        }
        const uint32_t cnt = static_cast<uint32_t>(totalOut);
        const uint32_t esz = (kind == KIND_FP16) ? 2u : 4u;
        const uint32_t laneShift = (kind == KIND_FP16) ? 7u : 6u;
        if (n0 == 1u && m0 == 1u && n1 == outN && m1 == outM) {
            const uint32_t bytes = cnt * esz;
            const uint32_t blks = (bytes + 31u) >> 5u;
            const uint32_t reps = (cnt + (1u << laneShift) - 1u) >> laneShift;
            const uint32_t tailB = bytes & 31u;
            const uint32_t maskTail = (tailB != 0u && reps == 1u) ? 1u : 0u;
            const uint32_t useAln = (tailB == 0u || maskTail != 0u) ? 1u : 0u;
            td->p0 = (blks & 0xffffu) | (((reps - 1u) & 0xffu) << 16u) | (maskTail << 24u) | (useAln << 25u);
            td->p1 = maskTail ? ((blks - 1u) << 5u) : bytes;
            if (maskTail) {
                const uint64_t mLo = (cnt >= 64u) ? ~0ull : ((1ull << cnt) - 1ull);
                const uint64_t mHi = (kind == KIND_FP16 && cnt > 64u) ? ((cnt >= 128u) ? ~0ull : ((1ull << (cnt - 64u)) - 1ull)) : 0ull;
                td->p2 = static_cast<uint32_t>(mLo);
                td->p3 = static_cast<uint32_t>(mLo >> 32u);
                td->p4 = static_cast<uint32_t>(mHi);
                td->p5 = static_cast<uint32_t>(mHi >> 32u);
                context->GetRawTilingData()->SetDataSize(24u);
            } else {
                context->GetRawTilingData()->SetDataSize(8u);
            }
            context->SetTilingKey(KEY_TINY_SC_DIV);
            return ge::GRAPH_SUCCESS;
        }
        const uint32_t blkElems = (kind == KIND_FP16) ? 16u : 8u;
        const uint32_t maxColCnt = (kind == KIND_FP16) ? 256u : 128u;
        if (totalOut > 1ull && n0 == outN && m0 == outM && n1 == outN && m1 == 1u &&
            outN <= 8u && cnt <= maxColCnt && outM <= (blkElems << 1u)) {
            const uint32_t outBytes = cnt * esz;
            const uint32_t xBlks = (outBytes + 31u) >> 5u;
            const uint32_t reps = (cnt + (1u << laneShift) - 1u) >> laneShift;
            const bool isNarrow = (outM <= blkElems);
            uint32_t vmask = 0u;
            if (isNarrow) {
                vmask = (outM == blkElems) ? 0u : ((kind == KIND_FP16) ? ((1u << outM) - 1u) : (((1u << outM) - 1u) * 0x01010101u));
            } else {
                vmask = (outM == (blkElems << 1u)) ? 0u : ((1u << outM) - 1u);
            }
            td->p0 = ((reps & 3u) << 29u) | ((outBytes & 0x3ffu) << 19u) |
                     ((xBlks & 0x1fu) << 14u) | ((outM & 0x3fu) << 8u) | (outN & 0xffu);
            td->p1 = vmask;
            context->SetTilingKey(isNarrow ? KEY_TINY_COL : KEY_TINY_COL_W);
            context->GetRawTilingData()->SetDataSize(8u);
            return ge::GRAPH_SUCCESS;
        }
        if (kind == KIND_FP16 && ((outM & ((1u << laneShift) - 1u)) == 0u) &&
            ((n0 == outN && m0 == outM && n1 == 1u && m1 == outM) ||
             (n0 == 1u && m0 == outM && n1 == outN && m1 == outM))) {
            const uint32_t side = (n1 == 1u) ? SIDE_DIVISOR : SIDE_DIVIDEND;
            td->p0 = (1u << 31u) | (side << 30u) | (outN << 14u) | (outM - 1u);
            context->SetTilingKey(KEY_BCAST_ROW);
            context->GetRawTilingData()->SetDataSize(4u);
            return ge::GRAPH_SUCCESS;
        }
        uint32_t tinySub = 0xffffffffu;
        if (sameShape) {
            tinySub = TINY_SAME;
        } else if (n1 == 1u && m1 == 1u && n0 == outN && m0 == outM) {
            tinySub = TINY_SCALAR_DIVISOR;
        } else if (outN <= 64u && outM == blkElems &&
                   ((n0 == outN && m0 == outM && n1 == outN && m1 == 1u) ||
                    (n0 == outN && m0 == 1u && n1 == outN && m1 == outM))) {
            tinySub = TINY_COL_BLK;
        } else if (totalOut <= 128ull) {
            tinySub = TINY_GENERAL;
        }
        if (tinySub != 0xffffffffu) {
            td->p0 = outN; td->p1 = outM; td->p2 = n0; td->p3 = m0;
            td->p4 = n1;   td->p5 = m1;   td->p6 = outN; td->p7 = tinySub + 1u;
            context->SetTilingKey(KEY_BCAST_GEN);
            context->GetRawTilingData()->SetDataSize(32u);
            return ge::GRAPH_SUCCESS;
        }
    }

    const uint32_t maxCores = GetAvailAiv(context);
    const uint64_t elemBytes = (kind == KIND_FP16) ? 2ull : ((kind == KIND_FP32) ? 4ull : 8ull);
    const uint32_t maxRowUb = (kind == KIND_FP16) ? 16384u : ((kind == KIND_FP32) ? 8192u : 4096u);

    if (sameShape && kind == KIND_CPLX) {
        uint32_t want = (totalOut <= 65536ull) ? 16u : ((totalOut <= 262144ull) ? 20u : BLK_C64_BIG);
        uint32_t blk = ClampCores(want, maxCores);
        const bool useU11 = (C64_USHIFT11 != 0) && (totalOut >= 262144ull);
        const uint32_t unitShift = useU11 ? 11u : 6u;
        const uint64_t unit = 1ull << unitShift;
        const uint64_t totalUnitsCeil = (totalOut + unit - 1ull) / unit;
        if (static_cast<uint64_t>(blk) > totalUnitsCeil) blk = static_cast<uint32_t>(totalUnitsCeil);
        if (blk == 0u) blk = 1u;
        const uint64_t totalUnits = totalOut >> unitShift;
        const uint32_t q = static_cast<uint32_t>(totalUnits / blk);
        const uint32_t r = static_cast<uint32_t>(totalUnits - static_cast<uint64_t>(q) * blk);
        const uint32_t finalTail = static_cast<uint32_t>(totalOut - (totalUnits << unitShift));
        td->p0 = q | (useU11 ? (1u << 31u) : 0u);
        td->p1 = (r & 0xffu) | (((blk - 1u) & 0xffu) << 8u) | ((finalTail & 0xffffu) << 16u);
        context->SetTilingKey(KEY_C64_CONTIG);
        context->SetBlockDim(blk);
        context->SetScheduleMode(SCHED_C64_CONTIG);
        context->GetRawTilingData()->SetDataSize(8u);
        return ge::GRAPH_SUCCESS;
    }

    if (kind == KIND_CPLX && outN > 1u && outM > 1u && outM <= maxRowUb &&
        ((n0 == outN && m0 == outM && n1 == 1u && m1 == outM) ||
         (n0 == 1u && m0 == outM && n1 == outN && m1 == outM))) {
        const uint32_t side = (n1 == 1u) ? SIDE_DIVISOR : SIDE_DIVIDEND;
        uint32_t want = (totalOut <= 65536ull) ? 16u
                      : ((totalOut <= 262144ull) ? BLK_C64_ROW_MED
                      : ((side == SIDE_DIVISOR) ? BLK_C64_ROW_DSR_BIG : BLK_C64_ROW_DVD_BIG));
        uint32_t blk = ClampCores(want, maxCores);
        if (blk > outN) blk = outN;
        if (blk == 0u) blk = 1u;
        const uint32_t q = outN / blk;
        const uint32_t r = outN - q * blk;
        const uint32_t nRowsMax = q + ((r > 0u) ? 1u : 0u);
        const bool mVecAln = ((outM & 63u) == 0u);
        uint64_t rowKey = KEY_C64_ROW_GEN;
        if (side == SIDE_DIVISOR && mVecAln && outM <= 512u && q >= 4u && nRowsMax <= 26u) {
            rowKey = KEY_C64_ROW_PRELOAD;
        } else if (side == SIDE_DIVISOR && mVecAln && outM > 1024u && outM <= 2048u && q >= 3u) {
            rowKey = KEY_C64_ROW_DSR_BIG;
        } else if (side == SIDE_DIVIDEND && mVecAln && outM > 2048u && outM <= 4096u && q >= 3u) {
            rowKey = KEY_C64_ROW_DVD_BIG;
        }
        const uint32_t sched = (totalOut > 262144ull)
                             ? ((side == SIDE_DIVISOR) ? SCHED_C64_ROW_DSR_BIG : SCHED_C64_ROW_DVD_BIG)
                             : ((totalOut > 65536ull) ? SCHED_C64_ROW_MED : SCHED_MODE);
        context->SetTilingKey(rowKey);
        context->SetBlockDim(blk);
        context->SetScheduleMode(sched);
        if (outM >= 1u && outM <= 16384u && q <= 1023u && r <= 63u) {
            td->p0 = (1u << 31u) | (side << 30u) | (r << 24u) | (q << 14u) | (outM - 1u);
            context->GetRawTilingData()->SetDataSize(4u);
        } else {
            td->p0 = outM;
            td->p1 = q;
            td->p2 = (r & 0xffffu) | (side << 16u);
            context->GetRawTilingData()->SetDataSize(12u);
        }
        return ge::GRAPH_SUCCESS;
    }

    if (kind == KIND_CPLX && outN > 1u && outM > 1u && outM <= maxRowUb &&
        ((n0 == outN && m0 == 1u && n1 == 1u && m1 == outM) ||
         (n0 == 1u && m0 == outM && n1 == outN && m1 == 1u))) {
        const uint32_t side = (n0 == 1u) ? SIDE_DIVIDEND : SIDE_DIVISOR;
        uint32_t want = (totalOut <= 65536ull) ? 16u : BLK_C64_OUTER;
        uint32_t blk = ClampCores(want, maxCores);
        if (blk > outN) blk = outN;
        if (blk == 0u) blk = 1u;
        const uint32_t q = outN / blk;
        const uint32_t r = outN - q * blk;
        context->SetTilingKey(KEY_C64_OUTER);
        context->SetBlockDim(blk);
        context->SetScheduleMode((totalOut > 65536ull) ? SCHED_C64_OUTER : SCHED_MODE);
        if (outM >= 1u && outM <= 16384u && q <= 1023u && r <= 63u) {
            td->p0 = (1u << 31u) | (side << 30u) | (r << 24u) | (q << 14u) | (outM - 1u);
            context->GetRawTilingData()->SetDataSize(4u);
        } else {
            td->p0 = outM;
            td->p1 = q;
            td->p2 = (r & 0xffffu) | (side << 16u);
            context->GetRawTilingData()->SetDataSize(12u);
        }
        return ge::GRAPH_SUCCESS;
    }

    if (kind != KIND_CPLX && outN > 1u && outM > 1u && outM <= maxRowUb &&
        ((n0 == outN && m0 == outM && n1 == 1u && m1 == outM) ||
         (n0 == 1u && m0 == outM && n1 == outN && m1 == outM))) {
        const uint32_t side = (n1 == 1u) ? SIDE_DIVISOR : SIDE_DIVIDEND;
        #ifndef ROW_BLK_BIG
#define ROW_BLK_BIG 20u
#endif
        const uint32_t bigWant = (kind == KIND_FP32 && totalOut >= 2097152ull)
                               ? ((side == SIDE_DIVISOR) ? BLK_F32_ROW_DSR_BIG : BLK_F32_ROW_DVD_BIG)
                               : ((side == SIDE_DIVISOR) ? 20u : ROW_BLK_BIG);
        const uint32_t medWant = (kind == KIND_FP32) ? BLK_F32_ROW_MED : BLK_ROW_MED;
        uint32_t want = (totalOut <= 524288ull) ? medWant : bigWant;
        uint32_t blk = ClampCores(want, maxCores);
        if (blk > outN) blk = outN;
        if (blk == 0u) blk = 1u;
        const uint32_t q = outN / blk;
        const uint32_t r = outN - q * blk;
        uint32_t sched = (totalOut > 524288ull) ? ((side == SIDE_DIVIDEND) ? 1u : 0u) : SCHED_MODE;
        if (kind == KIND_FP32) {
            if (totalOut >= 2097152ull) {
                sched = (side == SIDE_DIVISOR) ? SCHED_F32_ROW_DSR_BIG : SCHED_F32_ROW_DVD_BIG;
            } else if (totalOut <= 524288ull) {
                sched = SCHED_F32_ROW_MED;
            }
        }
        const uint32_t laneMask = (kind == KIND_FP16) ? 127u : 63u;
        const uint32_t rowB = outM * static_cast<uint32_t>(elemBytes);
        const uint32_t nRowsMax = q + ((r > 0u) ? 1u : 0u);
        const bool isRowPre = ((outM & laneMask) == 0u) && (rowB <= 2048u) && (q >= 4u) && (nRowsMax <= 30u) &&
                              (nRowsMax * rowB + 12u * rowB <= 188u * 1024u);
        context->SetTilingKey(isRowPre ? KEY_BCAST_ROW_PRE : KEY_BCAST_ROW);
        context->SetBlockDim(blk);
        context->SetScheduleMode(sched);
        if (outM >= 1u && outM <= 16384u && q <= 1023u && r <= 63u) {
            td->p0 = (1u << 31u) | (side << 30u) | (r << 24u) | (q << 14u) | (outM - 1u);
            context->GetRawTilingData()->SetDataSize(4u);
        } else {
            td->p0 = outM;
            td->p1 = q;
            td->p2 = (r & 0xffffu) | (side << 16u);
            context->GetRawTilingData()->SetDataSize(12u);
        }
        return ge::GRAPH_SUCCESS;
    }

    if (kind != KIND_CPLX && outN > 1u && outM > 1u && outM <= maxRowUb &&
        ((n0 == outN && m0 == 1u && n1 == 1u && m1 == outM) ||
         (n0 == 1u && m0 == outM && n1 == outN && m1 == 1u))) {
        const uint32_t side = (n0 == 1u) ? SIDE_DIVIDEND : SIDE_DIVISOR;
        uint32_t want = (kind == KIND_FP32 && totalOut * elemBytes >= 4ull * 1024ull * 1024ull)
                      ? BLK_F32_OUTER
                      : ((totalOut * elemBytes >= 8ull * 1024ull * 1024ull) ? maxCores : BLK_OUTER_MED);
        uint32_t blk = ClampCores(want, maxCores);
        if (blk > outN) blk = outN;
        if (blk == 0u) blk = 1u;
        const uint32_t q = outN / blk;
        const uint32_t r = outN - q * blk;
        const uint32_t nRowsMax = q + ((r > 0u) ? 1u : 0u);
        const bool useF16OuterFast = (kind == KIND_FP16) && (side == SIDE_DIVIDEND) &&
                                     ((outM & 127u) == 0u) && ((outM >> 4u) <= 255u) &&
                                     (nRowsMax <= 112u) &&
                                     (static_cast<uint64_t>(nRowsMax) * outM * 2ull + 2ull * outM * 2ull + 5632ull <= 188ull * 1024ull);
        const bool useF32OuterFast = (kind == KIND_FP32) && (side == SIDE_DIVIDEND) &&
                                     ((outM & 63u) == 0u) && ((outM >> 3u) <= 255u) &&
                                     (nRowsMax <= 56u) &&
                                     (static_cast<uint64_t>(outM) * 4ull <= 16384ull);
        context->SetBlockDim(blk);
        context->SetScheduleMode((kind == KIND_FP32 && totalOut * elemBytes >= 4ull * 1024ull * 1024ull) ? SCHED_F32_OUTER : SCHED_MODE);
        if (useF16OuterFast || useF32OuterFast) {
            context->SetTilingKey(KEY_BCAST_OUTER);
            if (outM >= 1u && outM <= 16384u && q <= 1023u && r <= 63u) {
                td->p0 = (1u << 31u) | (side << 30u) | (r << 24u) | (q << 14u) | (outM - 1u);
                context->GetRawTilingData()->SetDataSize(4u);
            } else {
                td->p0 = outM;
                td->p1 = q;
                td->p2 = (r & 0xffffu) | (side << 16u);
                context->GetRawTilingData()->SetDataSize(12u);
            }
        } else {
            td->p0 = outM; td->p1 = q; td->p2 = r; td->p3 = side;
            td->p4 = 0u;   td->p5 = 0u; td->p6 = 0u; td->p7 = GEN_BCAST_OUTER;
            context->SetTilingKey(KEY_GEN_STREAM);
            context->GetRawTilingData()->SetDataSize(32u);
        }
        return ge::GRAPH_SUCCESS;
    }

    // Generalized 1D streaming for large/medium SAME_SHAPE (real) and SCALAR broadcasts (real & c64)
    const bool isScDivisor  = (n1 == 1u && m1 == 1u && n0 == outN && m0 == outM);
    const bool isScDividend = (n0 == 1u && m0 == 1u && n1 == outN && m1 == outM);
    if ((kind != KIND_CPLX && (sameShape || isScDivisor || isScDividend)) ||
        (kind == KIND_CPLX && (isScDivisor || isScDividend))) {
        const uint32_t genMode = sameShape ? GEN_CONTIG_SAME : (isScDivisor ? GEN_SCALAR_DIVISOR : GEN_SCALAR_DIVIDEND);
        const uint32_t unitShift = (kind == KIND_FP16) ? 7u : 6u; // 256B real / 512B c64 per unit
        const uint64_t unit = 1ull << unitShift;
        uint32_t want = (totalOut <= 65536ull) ? 16u
                      : ((totalOut * elemBytes >= 8ull * 1024ull * 1024ull) ? maxCores : 20u);
        if (kind == KIND_CPLX && totalOut > 262144ull) want = BLK_C64_BIG;
        uint32_t blk = ClampCores(want, maxCores);
        const uint64_t totalUnitsCeil = (totalOut + unit - 1ull) / unit;
        if (static_cast<uint64_t>(blk) > totalUnitsCeil) blk = static_cast<uint32_t>(totalUnitsCeil);
        if (blk == 0u) blk = 1u;
        const uint64_t totalUnits = totalOut >> unitShift;
        const uint32_t q = static_cast<uint32_t>(totalUnits / blk);
        const uint32_t r = static_cast<uint32_t>(totalUnits - static_cast<uint64_t>(q) * blk);
        const uint32_t finalTail = static_cast<uint32_t>(totalOut - (totalUnits << unitShift));
        td->p0 = q; td->p1 = r; td->p2 = blk - 1u; td->p3 = finalTail;
        td->p4 = 0u; td->p5 = 0u; td->p6 = 0u; td->p7 = genMode;
        context->SetTilingKey((kind == KIND_CPLX) ? KEY_C64_GEN : KEY_GEN_STREAM);
        context->SetBlockDim(blk);
        context->SetScheduleMode(SCHED_MODE);
        context->GetRawTilingData()->SetDataSize(32u);
        return ge::GRAPH_SUCCESS;
    }

    // General 2D broadcast fallback (handles BCAST_COL, non-contig C64, huge M)
    const uint64_t totalBytes = totalOut * elemBytes * 2ull;
    uint32_t want = (totalBytes <= 2ull * 1024ull * 1024ull) ? 20u : maxCores;
    uint32_t blk = ClampCores(want, maxCores);
    if (blk > outN) blk = outN;
    if (blk == 0u) blk = 1u;
    const uint32_t q = outN / blk;
    const uint32_t r = outN - q * blk;
    td->p0 = outN; td->p1 = outM; td->p2 = n0; td->p3 = m0;
    td->p4 = n1;   td->p5 = m1;   td->p6 = q;  td->p7 = (r << 4u) | GEN_FALLBACK;
    context->SetTilingKey((kind == KIND_CPLX) ? KEY_C64_GEN : KEY_GEN_STREAM);
    context->SetBlockDim(blk);
    context->SetScheduleMode(SCHED_MODE);
    context->GetRawTilingData()->SetDataSize(32u);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *s0 = context->GetInputShape(0);
    const gert::Shape *s1 = context->GetInputShape(1);
    gert::Shape *out = context->GetOutputShape(0);
    if (s0 == nullptr || s1 == nullptr || out == nullptr) return GRAPH_FAILED;
    const size_t nd0 = s0->GetDimNum();
    const size_t nd1 = s1->GetDimNum();
    const size_t nd = (nd0 > nd1) ? nd0 : nd1;
    out->SetDimNum(nd);
    for (size_t i = 0u; i < nd; ++i) {
        const int64_t d0 = (i + nd0 >= nd) ? s0->GetDim(i + nd0 - nd) : 1;
        const int64_t d1 = (i + nd1 >= nd) ? s1->GetDim(i + nd1 - nd) : 1;
        out->SetDim(i, (d0 > d1) ? d0 : d1);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class ComplexDiv : public OpDef {
public:
    explicit ComplexDiv(const char *name) : OpDef(name) {
        this->Input("dividend")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("divisor")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_COMPLEX64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(ComplexDiv);
}  // namespace ops
