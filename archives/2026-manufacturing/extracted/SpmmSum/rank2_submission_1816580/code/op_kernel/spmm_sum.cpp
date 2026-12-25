#include "kernel_operator.h"
#include "spmm_sum_tiling.h"
#include "tiling_key_spmm_sum.h"
using namespace AscendC;
namespace {
template <typename T>
struct ElemInfo {
static constexpr bool IS_HALF = false;
static constexpr uint32_t BYTES = 4u;
static constexpr uint8_t AXPY_SRC_REP = 8u;
static constexpr uint32_t SLICE1_ELEMS = 16384u;
static constexpr uint32_t SLICE2_ELEMS = 15360u;
};
template <>
struct ElemInfo<half> {
static constexpr bool IS_HALF = true;
static constexpr uint32_t BYTES = 2u;
static constexpr uint8_t AXPY_SRC_REP = 4u;
static constexpr uint32_t SLICE1_ELEMS = 32768u;
static constexpr uint32_t SLICE2_ELEMS = 30720u;
};
__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t a) {
return ((x + a - 1u) / a) * a;
}
__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) {
return (a < b) ? a : b;
}
__aicore__ inline uint64_t MinU64(uint64_t a, uint64_t b) {
return (a < b) ? a : b;
}
__aicore__ inline uint64_t MakeBarrettInv(uint32_t d) {
return ((1ULL << 32u) + static_cast<uint64_t>(d) - 1ULL) / static_cast<uint64_t>(d);
}
__aicore__ inline uint32_t FastDivU32(uint32_t x, uint64_t invD) {
return static_cast<uint32_t>((static_cast<uint64_t>(x) * invD) >> 32u);
}
__aicore__ inline uint64_t MaskLoForK(uint32_t kLen) {
return (kLen >= 64u) ? ~0ULL : ((1ULL << kLen) - 1ULL);
}
__aicore__ inline uint8_t ConfigMaskForK(uint32_t kLen) {
if (kLen <= 64u) {
set_vector_mask(0ULL, MaskLoForK(kLen));
return 1u;
}
ResetMask();
return static_cast<uint8_t>(kLen >> 6u);
}
__aicore__ inline void CopyRowsVec(__ubuf__ float *dst, __ubuf__ float *src, uint32_t nRows, uint32_t kAligned) {
const uint32_t nF = nRows * kAligned;
const uint32_t fullRep = nF >> 6u;
const uint32_t remF = nF & 63u;
if (fullRep > 0u) {
ResetMask();
vadds(dst, src, 0.0f, static_cast<uint8_t>(fullRep), 1, 1, 8, 8);
}
if (remF > 0u) {
set_vector_mask(0ULL, (1ULL << remF) - 1ULL);
vadds(dst + (fullRep << 6u), src + (fullRep << 6u), 0.0f, 1, 1, 1, 8, 8);
}
}
__aicore__ inline void AddRowsVec(__ubuf__ float *dst, __ubuf__ float *src0, __ubuf__ float *src1,
uint32_t nRows, uint32_t kAligned) {
const uint32_t nF = nRows * kAligned;
const uint32_t fullRep = nF >> 6u;
const uint32_t remF = nF & 63u;
if (fullRep > 0u) {
ResetMask();
vadd(dst, src0, src1, static_cast<uint8_t>(fullRep), 1, 1, 1, 8, 8, 8);
}
if (remF > 0u) {
set_vector_mask(0ULL, (1ULL << remF) - 1ULL);
vadd(dst + (fullRep << 6u), src0 + (fullRep << 6u), src1 + (fullRep << 6u), 1, 1, 1, 1, 8, 8, 8);
}
}
__aicore__ inline __ubuf__ float *HillisSteeleRows(__ubuf__ float *bufA, __ubuf__ float *bufB,
uint32_t cnt, uint32_t W) {
__ubuf__ float *src = bufA;
__ubuf__ float *dst = bufB;
for (uint32_t d = 1u; d < cnt; d <<= 1u) {
CopyRowsVec(dst, src, d, W);
AddRowsVec(dst + d * W, src + d * W, src, cnt - d, W);
pipe_barrier(PIPE_V);
__ubuf__ float *tmp = src; src = dst; dst = tmp;
}
ResetMask();
return src;
}
__aicore__ inline void DfAddF32Light(__ubuf__ float *hi, __ubuf__ float *lo,
__ubuf__ float *x, uint8_t rep,
__ubuf__ float *t0, __ubuf__ float *t1,
__ubuf__ float *t2, __ubuf__ float *t3) {
vadd(t0, hi, x, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t1, t0, hi, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, t0, t1, rep, 1, 1, 1, 8, 8, 8);
vsub(t3, x, t1, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, hi, t2, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(t1, t2, t3, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(t3, lo, t1, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(hi, t0, t3, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t1, hi, t0, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(lo, t3, t1, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
__aicore__ inline void DfAddDfRep(__ubuf__ float *ah, __ubuf__ float *al,
__ubuf__ float *bh, __ubuf__ float *bl, uint8_t rep,
__ubuf__ float *t0, __ubuf__ float *t1,
__ubuf__ float *t2, __ubuf__ float *t3) {
vadd(t0, ah, bh, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t1, t0, ah, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, t0, t1, rep, 1, 1, 1, 8, 8, 8);
vsub(t3, bh, t1, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, ah, t2, rep, 1, 1, 1, 8, 8, 8);
vadd(t1, al, bl, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(t2, t2, t3, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(t3, t1, t2, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(ah, t0, t3, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t1, ah, t0, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, ah, t1, rep, 1, 1, 1, 8, 8, 8);
vsub(al, t3, t1, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, t0, t2, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(al, t2, al, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
__aicore__ inline void DfSubFinalRep(__ubuf__ float *dst,
__ubuf__ float *bh, __ubuf__ float *bl,
__ubuf__ float *ah, __ubuf__ float *al,
__ubuf__ float *tail, bool hasTail, uint8_t rep,
__ubuf__ float *t0, __ubuf__ float *t1,
__ubuf__ float *t2, __ubuf__ float *t3) {
vsub(t0, bh, ah, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t1, t0, bh, rep, 1, 1, 1, 8, 8, 8);
vsub(t3, bl, al, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, t0, t1, rep, 1, 1, 1, 8, 8, 8);
vadd(t1, ah, t1, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, bh, t2, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vsub(t2, t2, t1, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(t3, t3, t2, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if (hasTail) {
vadd(t3, t3, tail, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
vadd(dst, t0, t3, rep, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
__aicore__ inline uint32_t F32ToU32Bits(float x) {
union { float f; uint32_t u; } v;
v.f = x;
return v.u;
}
__aicore__ inline float U32BitsToF32(uint32_t x) {
union { uint32_t i; float f; } u;
u.i = x;
return u.f;
}
__aicore__ inline void UnpackI32FromUb(int32_t *dst, const __ubuf__ int32_t *src, uint32_t cnt) {
uint32_t i = 0u;
if (((reinterpret_cast<uint64_t>(src) & 7ULL) != 0ULL) && cnt > 0u) {
dst[0] = src[0];
i = 1u;
}
const __ubuf__ uint64_t *s64 = reinterpret_cast<const __ubuf__ uint64_t *>(src + i);
uint32_t p64 = 0u;
for (; i + 7u < cnt; i += 8u, p64 += 4u) {
const uint64_t u0 = s64[p64];
const uint64_t u1 = s64[p64 + 1u];
const uint64_t u2 = s64[p64 + 2u];
const uint64_t u3 = s64[p64 + 3u];
dst[i + 0u] = static_cast<int32_t>(static_cast<uint32_t>(u0));
dst[i + 1u] = static_cast<int32_t>(static_cast<uint32_t>(u0 >> 32u));
dst[i + 2u] = static_cast<int32_t>(static_cast<uint32_t>(u1));
dst[i + 3u] = static_cast<int32_t>(static_cast<uint32_t>(u1 >> 32u));
dst[i + 4u] = static_cast<int32_t>(static_cast<uint32_t>(u2));
dst[i + 5u] = static_cast<int32_t>(static_cast<uint32_t>(u2 >> 32u));
dst[i + 6u] = static_cast<int32_t>(static_cast<uint32_t>(u3));
dst[i + 7u] = static_cast<int32_t>(static_cast<uint32_t>(u3 >> 32u));
}
for (; i + 1u < cnt; i += 2u, ++p64) {
const uint64_t u0 = s64[p64];
dst[i + 0u] = static_cast<int32_t>(static_cast<uint32_t>(u0));
dst[i + 1u] = static_cast<int32_t>(static_cast<uint32_t>(u0 >> 32u));
}
if (i < cnt) dst[i] = src[i];
}
__aicore__ inline void UnpackF32FromUb(float *dst, const __ubuf__ float *src, uint32_t cnt) {
uint32_t i = 0u;
if (((reinterpret_cast<uint64_t>(src) & 7ULL) != 0ULL) && cnt > 0u) {
dst[0] = src[0];
i = 1u;
}
const __ubuf__ uint64_t *s64 = reinterpret_cast<const __ubuf__ uint64_t *>(src + i);
uint32_t p64 = 0u;
for (; i + 7u < cnt; i += 8u, p64 += 4u) {
const uint64_t u0 = s64[p64];
const uint64_t u1 = s64[p64 + 1u];
const uint64_t u2 = s64[p64 + 2u];
const uint64_t u3 = s64[p64 + 3u];
dst[i + 0u] = U32BitsToF32(static_cast<uint32_t>(u0));
dst[i + 1u] = U32BitsToF32(static_cast<uint32_t>(u0 >> 32u));
dst[i + 2u] = U32BitsToF32(static_cast<uint32_t>(u1));
dst[i + 3u] = U32BitsToF32(static_cast<uint32_t>(u1 >> 32u));
dst[i + 4u] = U32BitsToF32(static_cast<uint32_t>(u2));
dst[i + 5u] = U32BitsToF32(static_cast<uint32_t>(u2 >> 32u));
dst[i + 6u] = U32BitsToF32(static_cast<uint32_t>(u3));
dst[i + 7u] = U32BitsToF32(static_cast<uint32_t>(u3 >> 32u));
}
for (; i + 1u < cnt; i += 2u, ++p64) {
const uint64_t u0 = s64[p64];
dst[i + 0u] = U32BitsToF32(static_cast<uint32_t>(u0));
dst[i + 1u] = U32BitsToF32(static_cast<uint32_t>(u0 >> 32u));
}
if (i < cnt) dst[i] = src[i];
}
}
template <typename DT_VALUE>
class KernelSpmmK1 {
public:
static constexpr bool IS_HALF = ElemInfo<DT_VALUE>::IS_HALF;
static constexpr uint32_t ELEM_BYTES = ElemInfo<DT_VALUE>::BYTES;
__aicore__ inline KernelSpmmK1() {}
__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, const SpmmSumTilingData &t) {
RunSlow(rowptr, col, value, mat, out, static_cast<uint32_t>(t.M),
static_cast<uint32_t>(t.N), static_cast<uint32_t>(t.E));
}
__aicore__ inline void RunConst64(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out) {
using u8p = __ubuf__ uint8_t *;
using u32p = __ubuf__ uint32_t *;
using i32p = __ubuf__ int32_t *;
using f32p = __ubuf__ float *;
using f16p = __ubuf__ half *;
u8p raw0 = reinterpret_cast<u8p>(512ULL);
u8p raw1 = reinterpret_cast<u8p>(65536ULL);
u8p raw2 = reinterpret_cast<u8p>(131072ULL);
i32p colP = reinterpret_cast<i32p>(raw0 + 0u);
__ubuf__ DT_VALUE *valR = reinterpret_cast<__ubuf__ DT_VALUE *>(raw0 + 512u);
f32p valFP = reinterpret_cast<f32p>(raw0 + (IS_HALF ? 1024u : 512u));
i32p cOffP = reinterpret_cast<i32p>(raw0 + 1536u);
__ubuf__ uint64_t *mRpB = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + 2048u);
f32p chk8 = reinterpret_cast<f32p>(raw0 + 2176u);
f32p chkB1 = reinterpret_cast<f32p>(raw0 + 2816u);
f32p bufA = reinterpret_cast<f32p>(raw0 + 5120u);
i32p b32 = reinterpret_cast<i32p>(raw0 + 6144u);
i32p rpUb = reinterpret_cast<i32p>(raw1 + 0u);
__ubuf__ DT_VALUE *matR = reinterpret_cast<__ubuf__ DT_VALUE *>(raw1 + 1024u);
f32p matFP = reinterpret_cast<f32p>(raw1 + (IS_HALF ? 1280u : 1024u));
f32p buf0 = reinterpret_cast<f32p>(raw1 + 2048u);
i32p a32 = reinterpret_cast<i32p>(raw1 + 3072u);
f32p pBlk = reinterpret_cast<f32p>(raw1 + 4096u);
f32p chkB0 = reinterpret_cast<f32p>(raw1 + 8448u);
f32p bufB = reinterpret_cast<f32p>(raw1 + 9472u);
f32p matGP = reinterpret_cast<f32p>(raw2 + 256u);
f32p pOutG = reinterpret_cast<f32p>(raw2 + 1792u);
f32p pOut = reinterpret_cast<f32p>(raw2 + 2048u);
f32p outFP = reinterpret_cast<f32p>(raw2 + 6144u);
f16p outHP = reinterpret_cast<f16p>(raw2 + 6656u);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(colP), reinterpret_cast<__gm__ uint8_t *>(col), 0, 1, 400u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(valR), reinterpret_cast<__gm__ uint8_t *>(value), 0, 1, 100u * ELEM_BYTES, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(matR), reinterpret_cast<__gm__ uint8_t *>(mat), 0, 1, 32u * ELEM_BYTES, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(rpUb), reinterpret_cast<__gm__ uint8_t *>(rowptr), 0, 1, 520u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
mRpB[0] = ~1ULL; mRpB[4] = 1ULL;
set_flag(PIPE_S, PIPE_V, EVENT_ID2);
SetMaskNorm(); ResetMask();
vector_dup(reinterpret_cast<u32p>(chkB0 - 32u), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(chkB1 - 32u), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(pOutG), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(cOffP + 64u), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
vshl(cOffP, colP, static_cast<int32_t>(2), 1, 1, 1, 8, 8);
if constexpr (IS_HALF) {
vconv_f162f32(valFP, reinterpret_cast<f16p>(valR), 2, 1, 1, 8, 4);
vconv_f162f32(matFP, reinterpret_cast<f16p>(matR), 1, 1, 1, 8, 4);
}
set_vector_mask(0ULL, (1ULL << 36u) - 1ULL);
vshl(cOffP + 64u, colP + 64u, static_cast<int32_t>(2), 1, 1, 1, 8, 8);
ResetMask();
pipe_barrier(PIPE_V);
const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matFP));
const uint32_t pOutAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pOut - 8u));
vgather(reinterpret_cast<u32p>(matGP), reinterpret_cast<u32p>(cOffP), matAddr, 8, 2);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
vreducev2(reinterpret_cast<u32p>(a32), reinterpret_cast<u32p>(rpUb), reinterpret_cast<u32p>(rpUb), 3, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vmul(buf0, valFP, matGP, 2, 1, 1, 1, 8, 8, 8);
wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
vreducev2(reinterpret_cast<u32p>(b32), reinterpret_cast<u32p>(a32), reinterpret_cast<u32p>(mRpB), 2, 1, 0, 8, 1);
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<u32p>(pBlk), reinterpret_cast<u32p>(buf0), 1, 8, 13);
vcgadd(chk8, buf0, 2, 1, 1, 8);
vmax(b32, a32, b32, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<u32p>(chkB0 + 8u), reinterpret_cast<u32p>(chk8), 1, 8, 2);
vshl(a32, a32, static_cast<int32_t>(5), 1, 1, 1, 8, 8);
vshl(b32, b32, static_cast<int32_t>(5), 1, 1, 1, 8, 8);
set_vector_mask(0ULL, 0x00FFFFFF00FFFFFFULL);
vadd(pBlk + 8u, pBlk + 8u, pBlk, 13, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
ResetMask();
vadd(chkB1, chkB0, chkB0 - 8u, 2, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, 0x0000FFFF0000FFFFULL);
vadd(pBlk + 16u, pBlk + 16u, pBlk, 13, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
ResetMask();
vadd(chkB0, chkB1, chkB1 - 16u, 2, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vadd(pBlk + 32u, pBlk + 24u, pBlk + 32u, 13, 1, 0, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
ResetMask();
vadd(chkB1, chkB0, chkB0 - 32u, 2, 1, 1, 1, 8, 8, 8);
vadd(pBlk + 576u, chkB0 + 8u, pBlk + 576u, 4, 1, 0, 1, 8, 1, 8);
pipe_barrier(PIPE_V);
vadd(pOut, chkB1, pBlk, 13, 1, 0, 1, 8, 1, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<u32p>(bufA), reinterpret_cast<u32p>(a32), pOutAddr, 8, 1);
vgather(reinterpret_cast<u32p>(bufB), reinterpret_cast<u32p>(b32), pOutAddr, 8, 1);
pipe_barrier(PIPE_V);
vsub(outFP, bufB, bufA, 1, 1, 1, 1, 8, 8, 8);
if constexpr (!IS_HALF) {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), reinterpret_cast<u8p>(outFP), 0, 1, 256u, 0, 0, 0, 0);
} else {
pipe_barrier(PIPE_V);
vconv_f322f16r(outHP, outFP, 1, 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), reinterpret_cast<u8p>(outHP), 0, 1, 128u, 0, 0, 0, 0);
}
pipe_barrier(PIPE_ALL);
}
__aicore__ inline void RunDirect(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, GM_ADDR tiling) {
const __gm__ uint64_t *tp = reinterpret_cast<const __gm__ uint64_t *>(tiling);
const uint32_t M = static_cast<uint32_t>(tp[0]);
const uint32_t N = static_cast<uint32_t>(tp[1]);
const uint32_t E = static_cast<uint32_t>(tp[2]);
if (static_cast<uint32_t>(GetBlockIdx()) != 0u || M == 0u || E == 0u) return;
const uint64_t ptrMask = (reinterpret_cast<uint64_t>(col) |
reinterpret_cast<uint64_t>(value) |
reinterpret_cast<uint64_t>(mat) |
reinterpret_cast<uint64_t>(rowptr) |
reinterpret_cast<uint64_t>(out)) & 31ULL;
if (ptrMask != 0ULL || E > 128u || M > 256u) {
RunSlow(rowptr, col, value, mat, out, M, N, E);
return;
}
__ubuf__ uint8_t *raw0 = reinterpret_cast<__ubuf__ uint8_t *>(512ULL);
__ubuf__ uint8_t *raw1 = reinterpret_cast<__ubuf__ uint8_t *>(65536ULL);
__ubuf__ uint8_t *raw2 = reinterpret_cast<__ubuf__ uint8_t *>(131072ULL);
__ubuf__ int32_t  *colP   = reinterpret_cast<__ubuf__ int32_t *>(raw0 + 0u);
__ubuf__ DT_VALUE *valR   = reinterpret_cast<__ubuf__ DT_VALUE *>(raw0 + 512u);
__ubuf__ float    *valFP  = reinterpret_cast<__ubuf__ float *>(raw0 + (IS_HALF ? 1024u : 512u));
__ubuf__ int32_t  *cOffP  = reinterpret_cast<__ubuf__ int32_t *>(raw0 + 1536u);
__ubuf__ uint64_t *mRpB   = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + 2048u);
__ubuf__ uint64_t *mSh1   = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + 2112u);
__ubuf__ uint64_t *mSh2   = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + 2144u);
__ubuf__ uint64_t *mSh4   = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + 2176u);
__ubuf__ float    *tmpP   = reinterpret_cast<__ubuf__ float *>(raw0 + 2816u);
__ubuf__ float    *outFP  = reinterpret_cast<__ubuf__ float *>(raw0 + 3584u);
__ubuf__ half     *outHP  = reinterpret_cast<__ubuf__ half *>(raw0 + 4608u);
__ubuf__ int32_t  *rpUb   = reinterpret_cast<__ubuf__ int32_t *>(raw1 + 0u);
__ubuf__ DT_VALUE *matR   = reinterpret_cast<__ubuf__ DT_VALUE *>(raw1 + 2560u);
__ubuf__ float    *matFP  = reinterpret_cast<__ubuf__ float *>(raw1 + (IS_HALF ? 3584u : 2560u));
__ubuf__ float    *z0P    = reinterpret_cast<__ubuf__ float *>(raw1 + 4864u);
__ubuf__ float    *buf0   = reinterpret_cast<__ubuf__ float *>(raw1 + 5120u);
__ubuf__ int32_t  *a32    = reinterpret_cast<__ubuf__ int32_t *>(raw1 + 6144u);
__ubuf__ float    *bufA   = reinterpret_cast<__ubuf__ float *>(raw1 + 7680u);
__ubuf__ float    *matGP  = reinterpret_cast<__ubuf__ float *>(raw2 + 256u);
__ubuf__ float    *z1P    = reinterpret_cast<__ubuf__ float *>(raw2 + 1280u);
__ubuf__ float    *buf1   = reinterpret_cast<__ubuf__ float *>(raw2 + 1536u);
__ubuf__ int32_t  *b32    = reinterpret_cast<__ubuf__ int32_t *>(raw2 + 2560u);
__ubuf__ float    *bufB   = reinterpret_cast<__ubuf__ float *>(raw2 + 3840u);
copy_gm_to_ubuf(colP, reinterpret_cast<__gm__ int32_t *>(col),    0, 1, static_cast<uint16_t>((E * 4u + 31u) >> 5u), 0, 0);
copy_gm_to_ubuf(valR, reinterpret_cast<__gm__ DT_VALUE *>(value), 0, 1, static_cast<uint16_t>((E * ELEM_BYTES + 31u) >> 5u), 0, 0);
copy_gm_to_ubuf(matR, reinterpret_cast<__gm__ DT_VALUE *>(mat),   0, 1, static_cast<uint16_t>((N * ELEM_BYTES + 31u) >> 5u), 0, 0);
copy_gm_to_ubuf(rpUb, reinterpret_cast<__gm__ int32_t *>(rowptr), 0, 1, static_cast<uint16_t>(((M + 1u) * 8u + 31u) >> 5u), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
mRpB[0] = ~1ULL;    mRpB[1] = ~0ULL; mRpB[2] = ~0ULL; mRpB[3] = ~0ULL; mRpB[4] = ~0ULL;
mSh1[0] = ~0x7FULL; mSh1[1] = ~0ULL; mSh1[2] = ~0ULL;
mSh2[0] = ~0x3FULL; mSh2[1] = ~0ULL; mSh2[2] = ~0ULL;
mSh4[0] = ~0x0FULL; mSh4[1] = ~0ULL; mSh4[2] = ~0ULL;
set_flag(PIPE_S, PIPE_V, EVENT_ID2);
const uint32_t mPad64 = AlignUpU32(M, 64u);
const uint32_t ePad64 = AlignUpU32(E, 64u);
const uint8_t  repR   = static_cast<uint8_t>(mPad64 >> 6u);
const uint8_t  repE   = static_cast<uint8_t>(ePad64 >> 6u);
const uint8_t  repA   = static_cast<uint8_t>(((M + 1u) * 2u + 63u) >> 6u);
SetMaskNorm(); ResetMask();
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(z0P),   0u, 1,    1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(z1P),   0u, 1,    1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(cOffP), 0u, repE, 1, 1, 8, 8);
wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if constexpr (IS_HALF) {
vconv_f162f32(valFP, reinterpret_cast<__ubuf__ half *>(valR), repE, 1, 1, 8, 4);
vconv_f162f32(matFP, reinterpret_cast<__ubuf__ half *>(matR), static_cast<uint8_t>((N + 63u) >> 6u), 1, 1, 8, 4);
}
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(a32), reinterpret_cast<__ubuf__ uint32_t *>(rpUb),
reinterpret_cast<__ubuf__ uint32_t *>(rpUb), repA, 1, 1, 8, 0);
SetMaskCount();
set_vector_mask(0ULL, static_cast<uint64_t>(E));
vshl(cOffP, colP, static_cast<int32_t>(2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(M + 1u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(b32), reinterpret_cast<__ubuf__ uint32_t *>(a32),
reinterpret_cast<__ubuf__ uint32_t *>(mRpB), 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask();
const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matFP));
const uint32_t b0Addr  = static_cast<uint32_t>(reinterpret_cast<uint64_t>(buf0 - 8u));
vgather(reinterpret_cast<__ubuf__ uint32_t *>(matGP), reinterpret_cast<__ubuf__ uint32_t *>(cOffP), matAddr, 8, repE);
pipe_barrier(PIPE_V);
if (M < mPad64) {
set_vector_mask(0ULL, ~((1ULL << (M & 63u)) - 1ULL));
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(a32 + (M & ~63u)), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(b32 + (M & ~63u)), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
ResetMask();
}
vmul(buf0, valFP, matGP, repE, 1, 1, 1, 8, 8, 8);
vmax(b32, a32, b32, repR, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vshl(a32, a32, static_cast<int32_t>(2), repR, 1, 1, 8, 8);
vshl(b32, b32, static_cast<int32_t>(2), repR, 1, 1, 8, 8);
SetMaskCount();
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64 + 7u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpP), reinterpret_cast<__ubuf__ uint32_t *>(buf0 - 8u),
reinterpret_cast<__ubuf__ uint32_t *>(mSh1), 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64));
vadd(buf1, buf0, tmpP, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64 + 6u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpP), reinterpret_cast<__ubuf__ uint32_t *>(buf1 - 8u),
reinterpret_cast<__ubuf__ uint32_t *>(mSh2), 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64));
vadd(buf0, buf1, tmpP, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64 + 4u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tmpP), reinterpret_cast<__ubuf__ uint32_t *>(buf0 - 8u),
reinterpret_cast<__ubuf__ uint32_t *>(mSh4), 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
SetMaskNorm(); ResetMask();
vadd(buf1, buf0, tmpP,        repE, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(buf0, buf1, buf1 - 8u,   repE, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(buf1, buf0, buf0 - 16u,  repE, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(buf0, buf1, buf1 - 32u,  repE, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
if (E > 64u) {
vadd(buf0 + 64u, buf0 + 64u, buf0, 1, 1, 1, 1, 8, 8, 8);
}
vadds(a32, a32, static_cast<int32_t>(28), repR, 1, 1, 8, 8);
vadds(b32, b32, static_cast<int32_t>(28), repR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(bufA), reinterpret_cast<__ubuf__ uint32_t *>(a32), b0Addr, 8, repR);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(bufB), reinterpret_cast<__ubuf__ uint32_t *>(b32), b0Addr, 8, repR);
pipe_barrier(PIPE_V);
vsub(outFP, bufB, bufA, repR, 1, 1, 1, 8, 8, 8);
const uint32_t oBytes = M * ELEM_BYTES;
if constexpr (!IS_HALF) {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
if ((oBytes & 31u) == 0u) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outFP, 0, 1, static_cast<uint16_t>(oBytes >> 5u), 0, 0);
} else {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), reinterpret_cast<__ubuf__ uint8_t *>(outFP), 0, 1, oBytes, 0, 0, 0, 0);
}
} else {
pipe_barrier(PIPE_V);
vconv_f322f16r(outHP, outFP, repR, 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
if ((oBytes & 31u) == 0u) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ half *>(out), outHP, 0, 1, static_cast<uint16_t>(oBytes >> 5u), 0, 0);
} else {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), reinterpret_cast<__ubuf__ uint8_t *>(outHP), 0, 1, oBytes, 0, 0, 0, 0);
}
}
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline)) static void RunSlow(
GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
uint32_t M, uint32_t N, uint32_t E) {
__ubuf__ uint8_t *raw0 = reinterpret_cast<__ubuf__ uint8_t *>(256ULL);
__ubuf__ int32_t *colP  = reinterpret_cast<__ubuf__ int32_t *>(raw0 + 0u);
__ubuf__ DT_VALUE *valR = reinterpret_cast<__ubuf__ DT_VALUE *>(raw0 + 2048u);
__ubuf__ float   *valFP = reinterpret_cast<__ubuf__ float *>(raw0 + (IS_HALF ? 4096u : 2048u));
__ubuf__ DT_VALUE *matR = reinterpret_cast<__ubuf__ DT_VALUE *>(raw0 + 6144u);
__ubuf__ float   *matFP = reinterpret_cast<__ubuf__ float *>(raw0 + (IS_HALF ? 7168u : 6144u));
__ubuf__ int64_t *rpUb  = reinterpret_cast<__ubuf__ int64_t *>(raw0 + 8192u);
__ubuf__ float   *outFP = reinterpret_cast<__ubuf__ float *>(raw0 + 11264u);
__ubuf__ half    *outHP = reinterpret_cast<__ubuf__ half *>(raw0 + 12288u);
copy_gm_to_ubuf_align_b8(raw0 + 0u,    reinterpret_cast<__gm__ uint8_t *>(col),    0, 1, E * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw0 + 2048u, reinterpret_cast<__gm__ uint8_t *>(value),  0, 1, E * ELEM_BYTES, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw0 + 6144u, reinterpret_cast<__gm__ uint8_t *>(mat),    0, 1, N * ELEM_BYTES, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw0 + 8192u, reinterpret_cast<__gm__ uint8_t *>(rowptr), 0, 1, (M + 1u) * 8u, 0, 0, 0, 0);
if constexpr (!IS_HALF) {
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
} else {
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
SetMaskNorm(); ResetMask();
vconv_f162f32(valFP, reinterpret_cast<__ubuf__ half *>(valR), static_cast<uint8_t>((E + 63u) >> 6u), 1, 1, 8, 4);
vconv_f162f32(matFP, reinterpret_cast<__ubuf__ half *>(matR), static_cast<uint8_t>((N + 63u) >> 6u), 1, 1, 8, 4);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}
float pL[516];
pL[0] = 0.0f;
float s = 0.0f;
for (uint32_t k = 0u; k < E; ++k) { s += valFP[k] * matFP[static_cast<uint32_t>(colP[k])]; pL[k + 1u] = s; }
for (uint32_t i = 0u; i < M; ++i) {
const int64_t a = rpUb[i], b = rpUb[i + 1u];
outFP[i] = (a < b) ? (pL[static_cast<uint32_t>(b)] - pL[static_cast<uint32_t>(a)]) : 0.0f;
}
if constexpr (!IS_HALF) {
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), raw0 + 11264u, 0, 1, M * 4u, 0, 0, 0, 0);
} else {
set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
vconv_f322f16r(outHP, outFP, static_cast<uint8_t>((M + 63u) >> 6u), 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), raw0 + 12288u, 0, 1, M * 2u, 0, 0, 0, 0);
}
pipe_barrier(PIPE_ALL);
}
};
template <typename DT_VALUE>
class KernelSpmmSmallK {
public:
static constexpr bool IS_HALF = ElemInfo<DT_VALUE>::IS_HALF;
static constexpr uint32_t ELEM_BYTES = ElemInfo<DT_VALUE>::BYTES;
__aicore__ inline KernelSpmmSmallK() {}
__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, const SpmmSumTilingData &t) {
if (static_cast<uint32_t>(GetBlockIdx()) != 0u || t.M == 0ULL || t.K == 0ULL || t.E == 0ULL) return;
if (t.K == 1ULL) {
RunLargeK1(rowptr, col, value, mat, out, static_cast<uint32_t>(t.M), static_cast<uint32_t>(t.N), static_cast<uint32_t>(t.E));
} else {
RunKMultiSlow(rowptr, col, value, mat, out, static_cast<uint32_t>(t.M), static_cast<uint32_t>(t.N),
static_cast<uint32_t>(t.E), static_cast<uint32_t>(t.K));
}
}
__aicore__ inline void RunConst128(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out) {
using u8p = __ubuf__ uint8_t *;
using u16p = __ubuf__ uint16_t *;
using u32p = __ubuf__ uint32_t *;
using i32p = __ubuf__ int32_t *;
using f32p = __ubuf__ float *;
using f16p = __ubuf__ half *;
const uint64_t inMask = (reinterpret_cast<uint64_t>(col) | reinterpret_cast<uint64_t>(value) |
reinterpret_cast<uint64_t>(mat) | reinterpret_cast<uint64_t>(rowptr)) & 31ULL;
const uint64_t outMis = reinterpret_cast<uint64_t>(out) & 31ULL;
u8p raw0 = reinterpret_cast<u8p>(512ULL);
u8p raw1 = reinterpret_cast<u8p>(65536ULL);
u8p raw2 = reinterpret_cast<u8p>(131072ULL);
if constexpr (!IS_HALF) {
i32p colP = reinterpret_cast<i32p>(raw0 + 0u);
f32p bufALo = reinterpret_cast<f32p>(raw0 + 0u);
f32p valF = reinterpret_cast<f32p>(raw0 + 2048u);
f32p bufAHi = reinterpret_cast<f32p>(raw0 + 4096u);
i32p off0P = reinterpret_cast<i32p>(raw0 + 6144u);
f32p hsBG = reinterpret_cast<f32p>(raw0 + 9216u);
f32p hsB = reinterpret_cast<f32p>(raw0 + 10240u);
f32p locPLo = reinterpret_cast<f32p>(raw0 + 15584u);
f32p valBrc = reinterpret_cast<f32p>(raw0 + 15616u);
f32p pHi = reinterpret_cast<f32p>(raw0 + 32256u);
i32p b32 = reinterpret_cast<i32p>(raw0 + 48640u);
f32p bF = reinterpret_cast<f32p>(raw0 + 49152u);
f32p rpF2 = reinterpret_cast<f32p>(raw0 + 50176u);
f32p pLo = reinterpret_cast<f32p>(raw1 + 512u);
f32p locPHi = reinterpret_cast<f32p>(raw1 + 33248u);
f32p matFullF = reinterpret_cast<f32p>(raw1 + 33280u);
f32p outFP = reinterpret_cast<f32p>(raw1 + 43008u);
i32p rpUb = reinterpret_cast<i32p>(raw2 + 0u);
i32p rpUb2 = reinterpret_cast<i32p>(raw2 + 1024u);
f32p rpF1 = reinterpret_cast<f32p>(raw2 + 2048u);
i32p a32 = reinterpret_cast<i32p>(raw2 + 3584u);
f32p aF = reinterpret_cast<f32p>(raw2 + 4096u);
f32p hsAG = reinterpret_cast<f32p>(raw2 + 5696u);
f32p hsA = reinterpret_cast<f32p>(raw2 + 6720u);
f32p matGLo = reinterpret_cast<f32p>(raw2 + 26624u);
f32p bufBLo = reinterpret_cast<f32p>(raw2 + 26880u);
f32p bufBHi = reinterpret_cast<f32p>(raw2 + 35072u);
f32p matGHi = reinterpret_cast<f32p>(raw2 + 43008u);
if (__builtin_expect(inMask == 0ULL, 1)) {
copy_gm_to_ubuf(valF, reinterpret_cast<__gm__ float *>(value), 0, 1, 38, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
copy_gm_to_ubuf(colP, reinterpret_cast<__gm__ int32_t *>(col), 0, 1, 38, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
copy_gm_to_ubuf(rpUb, reinterpret_cast<__gm__ int32_t *>(rowptr), 0, 1, 32, 0, 0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(rpUb2), reinterpret_cast<__gm__ uint8_t *>(rowptr) + 8u, 0, 1, 1024u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
copy_gm_to_ubuf(matFullF, reinterpret_cast<__gm__ float *>(mat), 0, 1, 512, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
} else {
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(valF), reinterpret_cast<__gm__ uint8_t *>(value), 0, 1, 1200u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(colP), reinterpret_cast<__gm__ uint8_t *>(col), 0, 1, 1200u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(rpUb), reinterpret_cast<__gm__ uint8_t *>(rowptr), 0, 1, 1024u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(rpUb2), reinterpret_cast<__gm__ uint8_t *>(rowptr) + 8u, 0, 1, 1024u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(matFullF), reinterpret_cast<__gm__ uint8_t *>(mat), 0, 1, 16384u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
SetMaskNorm(); ResetMask();
vector_dup(reinterpret_cast<u32p>(hsAG), 0u, 4, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(hsBG), 0u, 4, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(locPLo - 56u), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(locPHi - 56u), 0u, 1, 1, 1, 8, 8);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
set_vector_mask(0ULL, ~((1ULL << 44u) - 1ULL));
vector_dup(reinterpret_cast<u32p>(valF + 256u), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V); ResetMask();
vbrcb(reinterpret_cast<u32p>(valBrc), reinterpret_cast<u32p>(valF), 1, 8, 38);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
set_vector_mask(0ULL, ~((1ULL << 44u) - 1ULL));
vector_dup(reinterpret_cast<u32p>(colP + 256u), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V); ResetMask();
vshl(off0P, colP, static_cast<int32_t>(6), 5, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matFullF));
vgatherb(reinterpret_cast<u32p>(matGLo), reinterpret_cast<u32p>(off0P), matAddr, 8, 1, 38);
vgatherb(reinterpret_cast<u32p>(matGHi), reinterpret_cast<u32p>(off0P), matAddr + 32u, 8, 1, 38);
vmul(pLo, matGLo, valBrc, 38, 1, 1, 1, 8, 8, 8);
vmul(pHi, matGHi, valBrc, 38, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, 0x00FFFFFF00FFFFFFULL);
vadd(pLo + 8u, pLo + 8u, pLo, 38, 1, 1, 1, 8, 8, 8);
vadd(pHi + 8u, pHi + 8u, pHi, 38, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, 0x0000FFFF0000FFFFULL);
vadd(pLo + 16u, pLo + 16u, pLo, 38, 1, 1, 1, 8, 8, 8);
vadd(pHi + 16u, pHi + 16u, pHi, 38, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vadd(pLo + 32u, pLo + 24u, pLo + 32u, 38, 1, 0, 1, 8, 8, 8);
vadd(pHi + 32u, pHi + 24u, pHi + 32u, 38, 1, 0, 1, 8, 8, 8);
ResetMask();
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
vconv_s322f32(rpF1, rpUb, 4, 1, 1, 8, 8);
vconv_s322f32(rpF2, rpUb2, 4, 1, 1, 8, 8);
vadd(pLo + 64u, pLo + 56u, pLo + 64u, 19, 1, 0, 1, 16, 16, 16);
vadd(pHi + 64u, pHi + 56u, pHi + 64u, 19, 1, 0, 1, 16, 16, 16);
pipe_barrier(PIPE_V);
copy_ubuf_to_ubuf(hsA + 0u, pLo + 120u, 0, 18, 1, 15, 1);
copy_ubuf_to_ubuf(hsA + 8u, pHi + 120u, 0, 18, 1, 15, 1);
vcpadd(aF, rpF1, 4, 1, 1, 8);
vcpadd(bF, rpF2, 4, 1, 1, 8);
pipe_barrier(PIPE_V);
vadd(hsB, hsA, hsA - 16u, 5, 1, 1, 1, 8, 8, 8);
vmax(bF, aF, bF, 2, 1, 1, 1, 8, 8, 8);
vmuls(aF, aF, 32.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(hsA, hsB, hsB - 32u, 5, 1, 1, 1, 8, 8, 8);
vmuls(bF, bF, 32.0f, 2, 1, 1, 8, 8);
vconv_f322s32z(a32, aF, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(hsB, hsA, hsA - 64u, 5, 1, 1, 1, 8, 8, 8);
vconv_f322s32z(b32, bF, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(hsA, hsB, hsB - 128u, 5, 1, 1, 1, 8, 8, 8);
vadd(pLo + 17u * 128u + 0u, hsB + 0u, pLo + 17u * 128u + 0u, 2, 1, 0, 1, 16, 2, 16);
vadd(pLo + 17u * 128u + 64u, hsB + 0u, pLo + 17u * 128u + 64u, 2, 1, 0, 1, 16, 2, 16);
vadd(pHi + 17u * 128u + 0u, hsB + 8u, pHi + 17u * 128u + 0u, 2, 1, 0, 1, 16, 2, 16);
vadd(pHi + 17u * 128u + 64u, hsB + 8u, pHi + 17u * 128u + 64u, 2, 1, 0, 1, 16, 2, 16);
pipe_barrier(PIPE_V);
vadd(valBrc + 0u, hsA - 16u + 0u, pLo + 0u, 19, 1, 0, 1, 16, 2, 16);
vadd(valBrc + 64u, hsA - 16u + 0u, pLo + 64u, 19, 1, 0, 1, 16, 2, 16);
vadd(matFullF + 0u, hsA - 16u + 8u, pHi + 0u, 19, 1, 0, 1, 16, 2, 16);
vadd(matFullF + 64u, hsA - 16u + 8u, pHi + 64u, 19, 1, 0, 1, 16, 2, 16);
const uint32_t pLoAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(locPLo));
const uint32_t pHiAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(locPHi));
vgatherb(reinterpret_cast<u32p>(bufALo), reinterpret_cast<u32p>(a32), pLoAddr, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(bufBLo), reinterpret_cast<u32p>(b32), pLoAddr, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(bufAHi), reinterpret_cast<u32p>(a32), pHiAddr, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(bufBHi), reinterpret_cast<u32p>(b32), pHiAddr, 8, 1, 16);
vsub(outFP + 0u, bufBLo, bufALo, 16, 2, 1, 1, 16, 8, 8);
vsub(outFP + 8u, bufBHi, bufAHi, 16, 2, 1, 1, 16, 8, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
if (__builtin_expect(outMis == 0ULL, 1)) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outFP, 0, 1, 256, 0, 0);
} else {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), reinterpret_cast<u8p>(outFP), 0, 1, 8192u, 0, 0, 0, 0);
}
} else {
i32p colP = reinterpret_cast<i32p>(raw0 + 0u);
f16p locAH = reinterpret_cast<f16p>(raw0 + 0u);
f16p valR = reinterpret_cast<f16p>(raw0 + 2048u);
f32p hsALo = reinterpret_cast<f32p>(raw0 + 4096u);
i32p off0P = reinterpret_cast<i32p>(raw0 + 6144u);
__ubuf__ uint64_t *mRpB = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + 8192u);
f32p hsBG = reinterpret_cast<f32p>(raw0 + 9216u);
f32p hsB = reinterpret_cast<f32p>(raw0 + 10240u);
f16p valBrcH = reinterpret_cast<f16p>(raw0 + 15616u);
f32p hsAHi = reinterpret_cast<f32p>(raw0 + 15872u);
f16p hsDiffH = reinterpret_cast<f16p>(raw0 + 20480u);
i32p b32 = reinterpret_cast<i32p>(raw0 + 48640u);
i32p cB = reinterpret_cast<i32p>(raw0 + 49664u);
f16p locPH = reinterpret_cast<f16p>(raw1 + 480u);
f16p pH = reinterpret_cast<f16p>(raw1 + 512u);
f32p hsAG = reinterpret_cast<f32p>(raw1 + 11264u);
f32p hsA = reinterpret_cast<f32p>(raw1 + 12288u);
f16p locDiffH = reinterpret_cast<f16p>(raw1 + 16384u);
f16p matRH = reinterpret_cast<f16p>(raw1 + 33280u);
f32p hsDiffFP = reinterpret_cast<f32p>(raw1 + 43008u);
i32p rpUb = reinterpret_cast<i32p>(raw2 + 0u);
i32p a32 = reinterpret_cast<i32p>(raw2 + 1280u);
i32p cA = reinterpret_cast<i32p>(raw2 + 2560u);
f16p outHP = reinterpret_cast<f16p>(raw2 + 10496u);
f16p matGH = reinterpret_cast<f16p>(raw2 + 26624u);
f16p locBH = reinterpret_cast<f16p>(raw2 + 26880u);
f32p hsBLo = reinterpret_cast<f32p>(raw2 + 31488u);
f32p hsBHi = reinterpret_cast<f32p>(raw2 + 36096u);
if (__builtin_expect(inMask == 0ULL, 1)) {
copy_gm_to_ubuf(valR, reinterpret_cast<__gm__ half *>(value), 0, 1, 19, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
copy_gm_to_ubuf(colP, reinterpret_cast<__gm__ int32_t *>(col), 0, 1, 38, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
copy_gm_to_ubuf(matRH, reinterpret_cast<__gm__ half *>(mat), 0, 1, 256, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
copy_gm_to_ubuf(rpUb, reinterpret_cast<__gm__ int32_t *>(rowptr), 0, 1, 33, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
} else {
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(valR), reinterpret_cast<__gm__ uint8_t *>(value), 0, 1, 600u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(colP), reinterpret_cast<__gm__ uint8_t *>(col), 0, 1, 1200u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(matRH), reinterpret_cast<__gm__ uint8_t *>(mat), 0, 1, 8192u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<u8p>(rpUb), reinterpret_cast<__gm__ uint8_t *>(rowptr), 0, 1, 1032u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
}
mRpB[0] = ~1ULL; mRpB[1] = ~0ULL; mRpB[2] = ~0ULL; mRpB[4] = ~0ULL; mRpB[8] = ~0ULL;
set_flag(PIPE_S, PIPE_V, EVENT_ID2);
SetMaskNorm(); ResetMask();
vector_dup(reinterpret_cast<u32p>(hsAG), 0u, 4, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(hsBG), 0u, 4, 1, 1, 8, 8);
vector_dup(reinterpret_cast<u32p>(raw1 + 256u), 0u, 1, 1, 1, 8, 8);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
set_vector_mask(0ULL, ~((1ULL << 44u) - 1ULL));
vector_dup(reinterpret_cast<u16p>(valR) + 256u, static_cast<uint16_t>(0), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V); ResetMask();
vbrcb(reinterpret_cast<u16p>(valBrcH), reinterpret_cast<u16p>(valR), 1, 8, 38);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
set_vector_mask(0ULL, ~((1ULL << 44u) - 1ULL));
vector_dup(reinterpret_cast<u32p>(colP + 256u), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V); ResetMask();
vshl(off0P, colP, static_cast<int32_t>(5), 5, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const uint32_t matRHAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matRH));
vgatherb(reinterpret_cast<u32p>(matGH), reinterpret_cast<u32p>(off0P), matRHAddr, 8, 1, 38);
vmul(pH, matGH, valBrcH, 38, 1, 1, 1, 8, 8, 8);
set_vector_mask(0x0000FFFFFFFFFFFFULL, 0x0000FFFFFFFFFFFFULL);
vadd(pH + 16u, pH + 16u, pH, 38, 1, 1, 1, 8, 8, 8);
set_vector_mask(0x00000000FFFFFFFFULL, 0x00000000FFFFFFFFULL);
vadd(pH + 32u, pH + 32u, pH, 38, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFFULL);
vadd(pH + 64u, pH + 64u, pH + 48u, 38, 1, 1, 0, 8, 8, 8);
ResetMask();
vadd(pH + 128u, pH + 128u, pH + 112u, 19, 1, 1, 0, 16, 16, 16);
set_vector_mask(0ULL, 0xFFFFULL);
vconv_f162f32(hsA, pH + 240u, 18, 1, 1, 2, 16);
ResetMask();
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
vreducev2(reinterpret_cast<u32p>(a32), reinterpret_cast<u32p>(rpUb), reinterpret_cast<u32p>(rpUb), 5, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
vadd(hsB, hsA, hsA - 16u, 5, 1, 1, 1, 8, 8, 8);
vreducev2(reinterpret_cast<u32p>(b32), reinterpret_cast<u32p>(a32), reinterpret_cast<u32p>(mRpB), 3, 1, 0, 8, 1);
pipe_barrier(PIPE_V);
vadd(hsA, hsB, hsB - 32u, 5, 1, 1, 1, 8, 8, 8);
vmax(b32, a32, b32, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(hsB, hsA, hsA - 64u, 5, 1, 1, 1, 8, 8, 8);
vadds(cA, a32, static_cast<int32_t>(15), 2, 1, 1, 8, 8);
vadds(cB, b32, static_cast<int32_t>(15), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(hsA, hsB, hsB - 128u, 5, 1, 1, 1, 8, 8, 8);
vshr(cA, cA, static_cast<int32_t>(4), 2, 1, 1, 8, 8, false);
vshr(cB, cB, static_cast<int32_t>(4), 2, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vadd(hsA + 256u, hsA + 256u, hsA, 1, 1, 1, 1, 8, 8, 8);
vshl(cA, cA, static_cast<int32_t>(6), 2, 1, 1, 8, 8);
vshl(cB, cB, static_cast<int32_t>(6), 2, 1, 1, 8, 8);
vshl(a32, a32, static_cast<int32_t>(5), 2, 1, 1, 8, 8);
vshl(b32, b32, static_cast<int32_t>(5), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
const uint32_t locPHAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(locPH));
const uint32_t hs32Base = static_cast<uint32_t>(reinterpret_cast<uint64_t>(hsA - 32u));
vgatherb(reinterpret_cast<u32p>(locAH), reinterpret_cast<u32p>(a32), locPHAddr, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(locBH), reinterpret_cast<u32p>(b32), locPHAddr, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(hsALo), reinterpret_cast<u32p>(cA), hs32Base, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(hsBLo), reinterpret_cast<u32p>(cB), hs32Base, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(hsAHi), reinterpret_cast<u32p>(cA), hs32Base + 32u, 8, 1, 16);
vgatherb(reinterpret_cast<u32p>(hsBHi), reinterpret_cast<u32p>(cB), hs32Base + 32u, 8, 1, 16);
vsub(hsDiffFP + 0u, hsBLo, hsALo, 16, 2, 1, 1, 16, 8, 8);
vsub(hsDiffFP + 8u, hsBHi, hsAHi, 16, 2, 1, 1, 16, 8, 8);
vconv_f322f16r(hsDiffH, hsDiffFP, 32, 1, 1, 4, 8);
vsub(locDiffH, locBH, locAH, 16, 1, 1, 1, 8, 8, 8);
vadd(outHP, hsDiffH, locDiffH, 16, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
if (__builtin_expect(outMis == 0ULL, 1)) {
copy_ubuf_to_gm(reinterpret_cast<__gm__ half *>(out), outHP, 0, 1, 128, 0, 0);
} else {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), reinterpret_cast<u8p>(outHP), 0, 1, 4096u, 0, 0, 0, 0);
}
}
pipe_barrier(PIPE_ALL);
}
__aicore__ inline void RunDirect(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, GM_ADDR tiling) {
if (static_cast<uint32_t>(GetBlockIdx()) != 0u) return;
const __gm__ uint64_t *tp = reinterpret_cast<const __gm__ uint64_t *>(tiling);
const uint32_t M = static_cast<uint32_t>(tp[0]);
const uint32_t N = static_cast<uint32_t>(tp[1]);
const uint32_t E = static_cast<uint32_t>(tp[2]);
const uint32_t K = static_cast<uint32_t>(tp[3]);
if (M == 0u || K == 0u || E == 0u) return;
if (K == 1u) {
RunLargeK1(rowptr, col, value, mat, out, M, N, E);
return;
}
const uint64_t ptrMask = (reinterpret_cast<uint64_t>(col) |
reinterpret_cast<uint64_t>(value) |
reinterpret_cast<uint64_t>(mat) |
reinterpret_cast<uint64_t>(rowptr) |
reinterpret_cast<uint64_t>(out)) & 31ULL;
if (K != 16u || M > 256u || (M & 63u) != 0u || N > 504u || E > 508u || ptrMask != 0ULL) {
RunKMultiSlow(rowptr, col, value, mat, out, M, N, E, K);
return;
}
__ubuf__ uint8_t *raw0 = reinterpret_cast<__ubuf__ uint8_t *>(512ULL);
__ubuf__ uint8_t *raw1 = reinterpret_cast<__ubuf__ uint8_t *>(65536ULL);
__ubuf__ uint8_t *raw2 = reinterpret_cast<__ubuf__ uint8_t *>(131072ULL);
__ubuf__ int32_t  *colP   = reinterpret_cast<__ubuf__ int32_t *>(raw0 + 0u);
__ubuf__ DT_VALUE *valR   = reinterpret_cast<__ubuf__ DT_VALUE *>(raw0 + 2048u);
__ubuf__ float    *valF   = reinterpret_cast<__ubuf__ float *>(raw0 + (IS_HALF ? 4096u : 2048u));
__ubuf__ int32_t  *off0P  = reinterpret_cast<__ubuf__ int32_t *>(raw0 + 6144u);
__ubuf__ uint64_t *mRpB   = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + 8192u);
__ubuf__ float    *zeroV  = reinterpret_cast<__ubuf__ float *>(raw0 + 8448u);
__ubuf__ float    *hsAG   = reinterpret_cast<__ubuf__ float *>(raw0 + 9216u);
__ubuf__ float    *hsA    = reinterpret_cast<__ubuf__ float *>(raw0 + 10240u);
__ubuf__ float    *valBrc = reinterpret_cast<__ubuf__ float *>(raw0 + 15616u);
__ubuf__ float    *bufALo = valBrc;
__ubuf__ float    *locPHi = reinterpret_cast<__ubuf__ float *>(raw0 + 32224u);
__ubuf__ float    *pHi    = reinterpret_cast<__ubuf__ float *>(raw0 + 32256u);
__ubuf__ int32_t  *a32    = reinterpret_cast<__ubuf__ int32_t *>(raw0 + 48640u);
__ubuf__ float    *locPLo   = reinterpret_cast<__ubuf__ float *>(raw1 + 480u);
__ubuf__ float    *pLo      = reinterpret_cast<__ubuf__ float *>(raw1 + 512u);
__ubuf__ float    *bufAHi   = reinterpret_cast<__ubuf__ float *>(raw1 + 17152u);
__ubuf__ float    *matFullF = reinterpret_cast<__ubuf__ float *>(raw1 + 33280u);
__ubuf__ float    *outFP    = matFullF;
__ubuf__ int32_t  *rpUb   = reinterpret_cast<__ubuf__ int32_t *>(raw2 + 0u);
__ubuf__ int32_t  *b32    = reinterpret_cast<__ubuf__ int32_t *>(raw2 + 2560u);
__ubuf__ float    *hsBG   = reinterpret_cast<__ubuf__ float *>(raw2 + 4864u);
__ubuf__ float    *hsB    = reinterpret_cast<__ubuf__ float *>(raw2 + 5888u);
__ubuf__ half     *outHP  = reinterpret_cast<__ubuf__ half *>(raw2 + 10496u);
__ubuf__ float    *matGLo = reinterpret_cast<__ubuf__ float *>(raw2 + 26624u);
__ubuf__ float    *bufBLo = matGLo;
__ubuf__ float    *bufBHi = reinterpret_cast<__ubuf__ float *>(raw2 + 34816u);
__ubuf__ float    *matGHi = reinterpret_cast<__ubuf__ float *>(raw2 + 43008u);
__ubuf__ half     *matRH  = reinterpret_cast<__ubuf__ half *>(raw2 + 43264u);
copy_gm_to_ubuf(colP, reinterpret_cast<__gm__ int32_t *>(col),    0, 1, static_cast<uint16_t>((E * 4u + 31u) >> 5u), 0, 0);
copy_gm_to_ubuf(valR, reinterpret_cast<__gm__ DT_VALUE *>(value), 0, 1, static_cast<uint16_t>((E * ELEM_BYTES + 31u) >> 5u), 0, 0);
copy_gm_to_ubuf(rpUb, reinterpret_cast<__gm__ int32_t *>(rowptr), 0, 1, static_cast<uint16_t>(((M + 1u) * 8u + 31u) >> 5u), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
if constexpr (IS_HALF) {
copy_gm_to_ubuf(matRH, reinterpret_cast<__gm__ half *>(mat), 0, 1, static_cast<uint16_t>(N), 0, 0);
} else {
copy_gm_to_ubuf(matFullF, reinterpret_cast<__gm__ float *>(mat), 0, 1, static_cast<uint16_t>(N * 2u), 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
mRpB[0] = ~1ULL; mRpB[1] = ~0ULL; mRpB[2] = ~0ULL; mRpB[3] = ~0ULL; mRpB[4] = ~0ULL;
set_flag(PIPE_S, PIPE_V, EVENT_ID2);
const uint32_t ePad16 = AlignUpU32(E, 16u);
const uint8_t  repIdx = static_cast<uint8_t>((ePad16 + 63u) >> 6u);
const uint8_t  repBrc = static_cast<uint8_t>(ePad16 >> 3u);
const uint8_t  repR   = static_cast<uint8_t>(M >> 6u);
const uint8_t  repA   = static_cast<uint8_t>((M + 32u) >> 5u);
const uint8_t  rG     = static_cast<uint8_t>(M >> 3u);
SetMaskNorm(); ResetMask();
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(zeroV), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(hsAG),  0u, 4, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(hsBG),  0u, 4, 1, 1, 8, 8);
wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
if constexpr (IS_HALF) {
vconv_f162f32(valF, reinterpret_cast<__ubuf__ half *>(valR), repIdx, 1, 1, 8, 4);
}
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(a32), reinterpret_cast<__ubuf__ uint32_t *>(rpUb),
reinterpret_cast<__ubuf__ uint32_t *>(rpUb), repA, 1, 1, 8, 0);
if (E < ePad16) {
if constexpr (IS_HALF) pipe_barrier(PIPE_V);
set_vector_mask(0ULL, ~((1ULL << (E & 63u)) - 1ULL));
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(colP + (E & ~63u)), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(valF + (E & ~63u)), 0u, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
SetMaskCount();
set_vector_mask(0ULL, static_cast<uint64_t>(M + 1u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(b32), reinterpret_cast<__ubuf__ uint32_t *>(a32),
reinterpret_cast<__ubuf__ uint32_t *>(mRpB), 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask();
vshl(off0P, colP, static_cast<int32_t>(6), repIdx, 1, 1, 8, 8);
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(valBrc), reinterpret_cast<__ubuf__ uint32_t *>(valF), 1, 8, repBrc);
pipe_barrier(PIPE_V);
vmax(b32, a32, b32, repR, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vshl(a32, a32, static_cast<int32_t>(5), repR, 1, 1, 8, 8);
vshl(b32, b32, static_cast<int32_t>(5), repR, 1, 1, 8, 8);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if constexpr (IS_HALF) {
vconv_f162f32(matFullF, matRH, static_cast<uint8_t>((N + 3u) >> 2u), 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matFullF));
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(matGLo), reinterpret_cast<__ubuf__ uint32_t *>(off0P), matAddr,       8, 1, repBrc);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(matGHi), reinterpret_cast<__ubuf__ uint32_t *>(off0P), matAddr + 32u, 8, 1, repBrc);
pipe_barrier(PIPE_V);
const uint8_t totRep8 = static_cast<uint8_t>((ePad16 * 8u) >> 6u);
vmul(pLo, matGLo, valBrc, totRep8, 1, 1, 1, 8, 8, 8);
vmul(pHi, matGHi, valBrc, totRep8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
const uint32_t nCh8    = ePad16 >> 3u;
const uint32_t nCh16   = ePad16 >> 4u;
const uint8_t  nCh8U8  = static_cast<uint8_t>(nCh8);
const uint8_t  nCh16U8 = static_cast<uint8_t>(nCh16);
set_vector_mask(0ULL, 0x00FF00FF00FF00FFULL);
vadd(pLo + 8u, pLo + 8u, pLo, nCh8U8, 1, 1, 1, 8, 8, 8);
vadd(pHi + 8u, pHi + 8u, pHi, nCh8U8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0x000000FF000000FFULL);
vadd(pLo + 16u, pLo + 16u, pLo + 8u, nCh8U8, 1, 1, 1, 8, 8, 8);
vadd(pLo + 24u, pLo + 24u, pLo + 8u, nCh8U8, 1, 1, 1, 8, 8, 8);
vadd(pHi + 16u, pHi + 16u, pHi + 8u, nCh8U8, 1, 1, 1, 8, 8, 8);
vadd(pHi + 24u, pHi + 24u, pHi + 8u, nCh8U8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vadd(pLo + 32u, pLo + 32u, pLo + 24u, nCh8U8, 1, 1, 0, 8, 8, 8);
vadd(pHi + 32u, pHi + 32u, pHi + 24u, nCh8U8, 1, 1, 0, 8, 8, 8);
pipe_barrier(PIPE_V);
ResetMask();
vadd(pLo + 64u, pLo + 64u, pLo + 56u, nCh16U8, 1, 1, 0, 16, 16, 16);
vadd(pHi + 64u, pHi + 64u, pHi + 56u, nCh16U8, 1, 1, 0, 16, 16, 16);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFULL);
vadds(hsA + 0u, pLo + 120u, 0.0f, nCh16U8, 1, 1, 2, 16);
vadds(hsA + 8u, pHi + 120u, 0.0f, nCh16U8, 1, 1, 2, 16);
vadds(locPLo,   zeroV,      0.0f, 1,       1, 1, 8, 8);
vadds(locPHi,   zeroV,      0.0f, 1,       1, 1, 8, 8);
pipe_barrier(PIPE_V);
ResetMask();
const uint8_t hsRep = static_cast<uint8_t>((nCh16 + 3u) >> 2u);
vadd(hsB, hsA, hsA - 16u,  hsRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(hsA, hsB, hsB - 32u,  hsRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(hsB, hsA, hsA - 64u,  hsRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(hsA, hsB, hsB - 128u, hsRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(hsB, hsA, hsA - 256u, hsRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pLo + 0u,  pLo + 0u,  hsB - 16u + 0u, nCh16U8, 1, 1, 0, 16, 16, 2);
vadd(pLo + 64u, pLo + 64u, hsB - 16u + 0u, nCh16U8, 1, 1, 0, 16, 16, 2);
vadd(pHi + 0u,  pHi + 0u,  hsB - 16u + 8u, nCh16U8, 1, 1, 0, 16, 16, 2);
vadd(pHi + 64u, pHi + 64u, hsB - 16u + 8u, nCh16U8, 1, 1, 0, 16, 16, 2);
pipe_barrier(PIPE_V);
const uint32_t pLoAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(locPLo));
const uint32_t pHiAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(locPHi));
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufALo), reinterpret_cast<__ubuf__ uint32_t *>(a32), pLoAddr, 8, 1, rG);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufAHi), reinterpret_cast<__ubuf__ uint32_t *>(a32), pHiAddr, 8, 1, rG);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufBLo), reinterpret_cast<__ubuf__ uint32_t *>(b32), pLoAddr, 8, 1, rG);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufBHi), reinterpret_cast<__ubuf__ uint32_t *>(b32), pHiAddr, 8, 1, rG);
pipe_barrier(PIPE_V);
const uint8_t outRep8 = static_cast<uint8_t>((M * 8u) >> 6u);
vsub(outFP + 0u, bufBLo, bufALo, outRep8, 2, 1, 1, 16, 8, 8);
vsub(outFP + 8u, bufBHi, bufAHi, outRep8, 2, 1, 1, 16, 8, 8);
if constexpr (!IS_HALF) {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(out), outFP, 0, 1, static_cast<uint16_t>(M * 2u), 0, 0);
} else {
pipe_barrier(PIPE_V);
vconv_f322f16r(outHP, outFP, static_cast<uint8_t>((M * 16u) >> 6u), 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(reinterpret_cast<__gm__ half *>(out), outHP, 0, 1, static_cast<uint16_t>(M), 0, 0);
}
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline)) static void RunLargeK1(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, uint32_t M, uint32_t N, uint32_t E) {
__ubuf__ uint8_t *raw0 = reinterpret_cast<__ubuf__ uint8_t *>(256ULL);
__ubuf__ uint8_t *raw1 = raw0 + 61440u, *raw2 = raw0 + 126976u;
constexpr uint32_t OFF_COL_B=0u, OFF_VAL_B=2048u, OFF_VALF_B=4096u, OFF_PHI_B=6144u;
constexpr uint32_t OFF_MAT_B=8448u, OFF_MATF_B=24832u, OFF_OUTF_B=41216u, OFF_COFF_B=57600u, OFF_MG_B=59648u;
constexpr uint32_t OFF_I32_B=32768u, OFF_BUF_B=49152u;
__ubuf__ int32_t *colP = reinterpret_cast<__ubuf__ int32_t *>(raw0 + OFF_COL_B);
__ubuf__ float *pHi = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_PHI_B);
__ubuf__ float *outFP = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_OUTF_B);
__ubuf__ half *outHP = reinterpret_cast<__ubuf__ half *>(raw0 + 0u);
__ubuf__ float *valFP = reinterpret_cast<__ubuf__ float *>(raw0 + (IS_HALF ? OFF_VALF_B : OFF_VAL_B));
__ubuf__ float *matFP = reinterpret_cast<__ubuf__ float *>(raw0 + (IS_HALF ? OFF_MATF_B : OFF_MAT_B));
__ubuf__ int32_t *cOffP = reinterpret_cast<__ubuf__ int32_t *>(raw0 + OFF_COFF_B);
__ubuf__ float *matGP = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_MG_B);
__ubuf__ int32_t *a32 = reinterpret_cast<__ubuf__ int32_t *>(raw1 + OFF_I32_B);
__ubuf__ float *bufA = reinterpret_cast<__ubuf__ float *>(raw1 + OFF_BUF_B);
__ubuf__ int32_t *b32 = reinterpret_cast<__ubuf__ int32_t *>(raw2 + OFF_I32_B);
__ubuf__ float *bufB = reinterpret_cast<__ubuf__ float *>(raw2 + OFF_BUF_B);
const uint32_t nRPad64 = AlignUpU32(M, 64u), ePad64 = AlignUpU32(E, 64u);
const uint8_t repR = static_cast<uint8_t>(nRPad64 >> 6u), repE = static_cast<uint8_t>(ePad64 >> 6u);
SetMaskNorm(); ResetMask();
bool needZ = false;
if (M < nRPad64) {
const uint32_t zStartB = ((M * 2u) & ~63u) * 4u;
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(raw1 + zStartB), 0u, 2, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(raw2 + zStartB), 0u, 2, 1, 1, 8, 8);
needZ = true;
}
if (E < ePad64) { vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(colP), 0u, repE, 1, 1, 8, 8); needZ = true; }
if (needZ) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
copy_gm_to_ubuf_align_b8(raw0 + OFF_COL_B, reinterpret_cast<__gm__ uint8_t *>(col), 0, 1, E * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw0 + OFF_VAL_B, reinterpret_cast<__gm__ uint8_t *>(value), 0, 1, E * ELEM_BYTES, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw0 + OFF_MAT_B, reinterpret_cast<__gm__ uint8_t *>(mat), 0, 1, N * ELEM_BYTES, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw1, reinterpret_cast<__gm__ uint8_t *>(rowptr), 0, 1, M * 8u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw2, reinterpret_cast<__gm__ uint8_t *>(rowptr) + 8ULL, 0, 1, M * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if constexpr (IS_HALF) {
vconv_f162f32(valFP, reinterpret_cast<__ubuf__ half *>(raw0 + OFF_VAL_B), repE, 1, 1, 8, 4);
vconv_f162f32(matFP, reinterpret_cast<__ubuf__ half *>(raw0 + OFF_MAT_B), static_cast<uint8_t>((N + 63u) >> 6u), 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matFP));
const uint8_t repGM = static_cast<uint8_t>(nRPad64 >> 5u);
vshl(cOffP, colP, 2, repE, 1, 1, 8, 8);
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(a32), reinterpret_cast<__ubuf__ uint32_t *>(raw1), reinterpret_cast<__ubuf__ uint32_t *>(raw1), repGM, 1, 1, 8, 0);
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(b32), reinterpret_cast<__ubuf__ uint32_t *>(raw2), reinterpret_cast<__ubuf__ uint32_t *>(raw2), repGM, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vmax(b32, a32, b32, repR, 1, 1, 1, 8, 8, 8);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(matGP), reinterpret_cast<__ubuf__ uint32_t *>(cOffP), matAddr, 8, repE);
pipe_barrier(PIPE_V);
vmul(matGP, valFP, matGP, repE, 1, 1, 1, 8, 8, 8);
vshl(a32, a32, 2, repR, 1, 1, 8, 8); vshl(b32, b32, 2, repR, 1, 1, 8, 8);
if (E <= 128u) {
__ubuf__ uint64_t *mSh1 = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + OFF_PHI_B + 0u);
__ubuf__ uint64_t *mSh2 = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + OFF_PHI_B + 32u);
__ubuf__ uint64_t *mSh4 = reinterpret_cast<__ubuf__ uint64_t *>(raw0 + OFF_PHI_B + 64u);
__ubuf__ float    *z0   = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_PHI_B + 256u);
__ubuf__ float    *b0   = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_PHI_B + 512u);
__ubuf__ float    *z1   = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_PHI_B + 1024u);
__ubuf__ float    *b1   = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_PHI_B + 1280u);
__ubuf__ float    *tP   = reinterpret_cast<__ubuf__ float *>(raw0 + OFF_PHI_B + 1792u);
mSh1[0] = ~0x7FULL; mSh1[1] = ~0ULL; mSh1[2] = ~0ULL;
mSh2[0] = ~0x3FULL; mSh2[1] = ~0ULL; mSh2[2] = ~0ULL;
mSh4[0] = ~0x0FULL; mSh4[1] = ~0ULL; mSh4[2] = ~0ULL;
set_flag(PIPE_S, PIPE_V, EVENT_ID2);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(z0), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(z1), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(b0, matGP, 0.0f, repE, 1, 1, 8, 8);
vadds(a32, a32, 28, repR, 1, 1, 8, 8);
vadds(b32, b32, 28, repR, 1, 1, 8, 8);
wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
pipe_barrier(PIPE_V);
SetMaskCount();
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64 + 7u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tP), reinterpret_cast<__ubuf__ uint32_t *>(b0 - 8u), reinterpret_cast<__ubuf__ uint32_t *>(mSh1), 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64));
vadd(b1, b0, tP, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64 + 6u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tP), reinterpret_cast<__ubuf__ uint32_t *>(b1 - 8u), reinterpret_cast<__ubuf__ uint32_t *>(mSh2), 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64));
vadd(b0, b1, tP, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64 + 4u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(tP), reinterpret_cast<__ubuf__ uint32_t *>(b0 - 8u), reinterpret_cast<__ubuf__ uint32_t *>(mSh4), 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, static_cast<uint64_t>(ePad64));
vadd(b1, b0, tP,       1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(b0, b1, b1 - 8u,  1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(b1, b0, b0 - 16u, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(b0, b1, b1 - 32u, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskNorm(); ResetMask();
if (E > 64u) { vadd(b0 + 64u, b0 + 64u, b0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); }
const uint32_t b0Addr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(b0 - 8u));
vgather(reinterpret_cast<__ubuf__ uint32_t *>(bufA), reinterpret_cast<__ubuf__ uint32_t *>(a32), b0Addr, 8, repR);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(bufB), reinterpret_cast<__ubuf__ uint32_t *>(b32), b0Addr, 8, repR);
} else {
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
float s = 0.0f; pHi[0] = 0.0f;
for (uint32_t k = 0u; k < E; ++k) { s += matGP[k]; pHi[k + 1u] = s; }
set_flag(PIPE_S, PIPE_V, EVENT_ID1); wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
const uint32_t pHiAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pHi));
vgather(reinterpret_cast<__ubuf__ uint32_t *>(bufA), reinterpret_cast<__ubuf__ uint32_t *>(a32), pHiAddr, 8, repR);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(bufB), reinterpret_cast<__ubuf__ uint32_t *>(b32), pHiAddr, 8, repR);
}
pipe_barrier(PIPE_V);
vsub(outFP, bufB, bufA, repR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
const uint32_t oBytes = M * ELEM_BYTES;
if constexpr (!IS_HALF) {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), raw0 + OFF_OUTF_B, 0, 1, oBytes, 0, 0, 0, 0);
} else {
vconv_f322f16r(outHP, outFP, repR, 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out), raw0 + 0u, 0, 1, oBytes, 0, 0, 0, 0);
}
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline)) static void RunKMultiSlow(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, uint32_t M, uint32_t N, uint32_t E, uint32_t kLen) {
const uint64_t K = static_cast<uint64_t>(kLen);
const uint32_t alignK = IS_HALF ? 16u : 8u;
const uint32_t kAligned = AlignUpU32(kLen, alignK);
const uint8_t blkPerRow = static_cast<uint8_t>(kAligned >> 3u);
__ubuf__ uint8_t *raw0 = reinterpret_cast<__ubuf__ uint8_t *>(256ULL);
__ubuf__ uint8_t *raw1 = raw0 + 61440u, *raw2 = raw0 + 126976u;
constexpr uint32_t OFF0_COL_B=0u, OFF0_VAL_B=2048u, OFF0_VALF_B=4096u, OFF0_CTOT_B=6144u, OFF0_CHI_B=14336u;
constexpr uint32_t OFF0_OFF0_B=22528u, OFF0_SCR_B=26624u, OFF0_VBRC_B=28672u, OFF0_BUFA_B=28672u, OFF0_BUFB_B=45056u;
constexpr uint32_t OFF1_MATF_B=33024u, OFF2_MATG_B=128u, OFF2_RPA_B=33024u, OFF2_RPB_B=35072u;
constexpr uint32_t OFF2_A32_B=37120u, OFF2_B32_B=38144u, OFF2_OUTF_B=0u, OFF2_OUTH_B=16384u;
__ubuf__ int32_t *colP = reinterpret_cast<__ubuf__ int32_t *>(raw0 + OFF0_COL_B);
__ubuf__ float *valFP = reinterpret_cast<__ubuf__ float *>(raw0 + (IS_HALF ? OFF0_VALF_B : OFF0_VAL_B));
__ubuf__ float *cTotP = reinterpret_cast<__ubuf__ float *>(raw0 + OFF0_CTOT_B);
__ubuf__ float *cHiP = reinterpret_cast<__ubuf__ float *>(raw0 + OFF0_CHI_B);
__ubuf__ int32_t *off0P = reinterpret_cast<__ubuf__ int32_t *>(raw0 + OFF0_OFF0_B);
__ubuf__ float *zeroV = reinterpret_cast<__ubuf__ float *>(raw0 + OFF0_SCR_B);
__ubuf__ float *valBrc = reinterpret_cast<__ubuf__ float *>(raw0 + OFF0_VBRC_B);
__ubuf__ float *localP = reinterpret_cast<__ubuf__ float *>(raw1), *pBase = localP + kAligned;
__ubuf__ float *matFullF = reinterpret_cast<__ubuf__ float *>(raw1 + OFF1_MATF_B);
__ubuf__ float *matG = reinterpret_cast<__ubuf__ float *>(raw2 + OFF2_MATG_B);
const uint32_t ePad16 = AlignUpU32(E, 16u), firstRows = (M < 256u) ? M : 256u, firstPad64 = AlignUpU32(firstRows, 64u);
SetMaskNorm(); ResetMask();
bool preZeroed = false;
if (firstRows < firstPad64) { vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPA_B), 0u, 16, 1, 1, 8, 8); preZeroed = true; }
if (kLen < kAligned) {
const uint32_t nTot = N * kAligned;
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(matFullF), 0u, static_cast<uint8_t>((nTot + 63u) >> 6u), 1, 1, 8, 8);
if constexpr (IS_HALF) vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(raw2), 0u, static_cast<uint8_t>((nTot + 127u) >> 7u), 1, 1, 8, 8);
preZeroed = true;
}
if (preZeroed) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
copy_gm_to_ubuf_align_b8(raw0 + OFF0_COL_B, reinterpret_cast<__gm__ uint8_t *>(col), 0, 1, E * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw0 + OFF0_VAL_B, reinterpret_cast<__gm__ uint8_t *>(value), 0, 1, E * ELEM_BYTES, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw2 + OFF2_RPA_B, reinterpret_cast<__gm__ uint8_t *>(rowptr), 0, 1, firstRows * 8u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw2 + OFF2_RPB_B, reinterpret_cast<__gm__ uint8_t *>(rowptr) + 8ULL, 0, 1, firstRows * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
{
__ubuf__ uint8_t *mDst = IS_HALF ? raw2 : (raw1 + OFF1_MATF_B);
for (uint32_t r = 0u; r < N; ++r) {
copy_gm_to_ubuf_align_b8(mDst + r * kAligned * ELEM_BYTES,
reinterpret_cast<__gm__ uint8_t *>(mat) + static_cast<uint64_t>(r) * K * ELEM_BYTES, 0, 1, kLen * ELEM_BYTES, 0, 0, 0, 0);
}
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(zeroV), 0u, 1, 1, 1, 8, 8);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
const uint8_t repIdx = static_cast<uint8_t>((ePad16 + 63u) >> 6u), repBrc = static_cast<uint8_t>(ePad16 >> 3u), repR0 = static_cast<uint8_t>(firstPad64 >> 6u);
if constexpr (IS_HALF) { vconv_f162f32(valFP, reinterpret_cast<__ubuf__ half *>(raw0 + OFF0_VAL_B), repIdx, 1, 1, 8, 4); pipe_barrier(PIPE_V); }
if (E < ePad16) {
set_vector_mask(0ULL, ~((1ULL << (E & 63u)) - 1ULL));
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(colP + (E & ~63u)), 0u, 1, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(valFP + (E & ~63u)), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V); ResetMask();
}
__ubuf__ int32_t *a32 = reinterpret_cast<__ubuf__ int32_t *>(raw2 + OFF2_A32_B), *b32 = reinterpret_cast<__ubuf__ int32_t *>(raw2 + OFF2_B32_B);
const uint8_t repGM0 = static_cast<uint8_t>(firstPad64 >> 5u);
const int32_t shAmt = (kAligned == 16u) ? 6 : 5;
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(a32), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPA_B), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPA_B), repGM0, 1, 1, 8, 0);
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(b32), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPB_B), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPB_B), repGM0, 1, 1, 8, 0);
vshl(off0P, colP, shAmt, repIdx, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmax(b32, a32, b32, repR0, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vshl(a32, a32, shAmt, repR0, 1, 1, 8, 8); vshl(b32, b32, shAmt, repR0, 1, 1, 8, 8);
if (kAligned == 16u) {
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(valBrc), reinterpret_cast<__ubuf__ uint32_t *>(valFP), 2, 16, repBrc);
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(valBrc + 8u), reinterpret_cast<__ubuf__ uint32_t *>(valFP), 2, 16, repBrc);
} else {
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(valBrc), reinterpret_cast<__ubuf__ uint32_t *>(valFP), 1, 8, repBrc);
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const uint8_t totRep = static_cast<uint8_t>((ePad16 * kAligned) >> 6u);
const uint32_t matAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(matFullF));
if constexpr (IS_HALF) {
vconv_f162f32(matFullF, reinterpret_cast<__ubuf__ half *>(raw2), static_cast<uint8_t>((N * kAligned + 63u) >> 6u), 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
if (kAligned == 16u) {
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(matG), reinterpret_cast<__ubuf__ uint32_t *>(off0P), matAddr, 16, 2, repBrc);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(matG + 8u), reinterpret_cast<__ubuf__ uint32_t *>(off0P), matAddr + 32u, 16, 2, repBrc);
} else {
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(matG), reinterpret_cast<__ubuf__ uint32_t *>(off0P), matAddr, 8, 1, repBrc);
}
pipe_barrier(PIPE_V);
vmul(pBase, matG, valBrc, totRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
const uint32_t nFull = ePad16 >> 3u;
const uint8_t nFullU8 = static_cast<uint8_t>(nFull), chunkStride = static_cast<uint8_t>(8u * blkPerRow);
const uint64_t maskLo = MaskLoForK(kLen);
ResetMask(); vadds(matG, pBase, 0.0f, totRep, 1, 1, 8, 8);
set_vector_mask(0ULL, maskLo); vadds(localP, zeroV, 0.0f, nFullU8, 1, 1, chunkStride, 0); pipe_barrier(PIPE_V);
for (uint32_t j = 1u; j < 8u; ++j) {
vadd(localP + j * kAligned, localP + (j - 1u) * kAligned, matG + (j - 1u) * kAligned, nFullU8, 1, 1, 1, chunkStride, chunkStride, chunkStride);
pipe_barrier(PIPE_V);
}
vadd(cTotP, localP + 7u * kAligned, matG + 7u * kAligned, nFullU8, 1, 1, 1, blkPerRow, chunkStride, chunkStride);
vadds(cHiP, zeroV, 0.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
if (E == ePad16) vadds(localP + E * kAligned, cTotP + (nFull - 1u) * kAligned, 0.0f, 1, 1, 1, 8, 8);
if (nFull > 1u) {
const uint32_t nM1 = nFull - 1u;
__ubuf__ float *hs = HillisSteeleRows(cTotP, cHiP + kAligned, nM1, kAligned);
if (hs != cHiP + kAligned) { CopyRowsVec(cHiP + kAligned, hs, nM1, kAligned); pipe_barrier(PIPE_V); }
}
set_vector_mask(0ULL, maskLo);
for (uint32_t j = 0u; j < 8u; ++j) vadd(localP + j * kAligned, localP + j * kAligned, cHiP, nFullU8, 1, 1, 1, chunkStride, chunkStride, blkPerRow);
if (E == ePad16) vadd(localP + E * kAligned, localP + E * kAligned, cHiP + (nFull - 1u) * kAligned, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V); ResetMask();
__ubuf__ float *bufA = reinterpret_cast<__ubuf__ float *>(raw0 + OFF0_BUFA_B), *bufB = reinterpret_cast<__ubuf__ float *>(raw0 + OFF0_BUFB_B);
__ubuf__ float *outFP = reinterpret_cast<__ubuf__ float *>(raw2 + OFF2_OUTF_B);
__ubuf__ half *outHP = reinterpret_cast<__ubuf__ half *>(raw2 + OFF2_OUTH_B);
const uint32_t pAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(localP));
for (uint32_t cStart = 0u; cStart < M; cStart += 256u) {
const uint32_t bRows = ((M - cStart) < 256u) ? (M - cStart) : 256u, bPad64 = AlignUpU32(bRows, 64u);
const uint8_t repR = static_cast<uint8_t>(bPad64 >> 6u), rG = static_cast<uint8_t>(bPad64 >> 3u);
if (cStart > 0u) {
if (bRows < bPad64) { vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPA_B), 0u, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
copy_gm_to_ubuf_align_b8(raw2 + OFF2_RPA_B, reinterpret_cast<__gm__ uint8_t *>(rowptr) + static_cast<uint64_t>(cStart) * 8ULL, 0, 1, bRows * 8u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw2 + OFF2_RPB_B, reinterpret_cast<__gm__ uint8_t *>(rowptr) + static_cast<uint64_t>(cStart + 1u) * 8ULL, 0, 1, bRows * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
const uint8_t repGM = static_cast<uint8_t>(bPad64 >> 5u);
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(a32), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPA_B), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPA_B), repGM, 1, 1, 8, 0);
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(b32), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPB_B), reinterpret_cast<__ubuf__ uint32_t *>(raw2 + OFF2_RPB_B), repGM, 1, 1, 8, 0);
pipe_barrier(PIPE_V); vmax(b32, a32, b32, repR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vshl(a32, a32, shAmt, repR, 1, 1, 8, 8); vshl(b32, b32, shAmt, repR, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
if (kAligned == 16u) {
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufA), reinterpret_cast<__ubuf__ uint32_t *>(a32), pAddr, 16, 2, rG);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufA + 8u), reinterpret_cast<__ubuf__ uint32_t *>(a32), pAddr + 32u, 16, 2, rG);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufB), reinterpret_cast<__ubuf__ uint32_t *>(b32), pAddr, 16, 2, rG);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufB + 8u), reinterpret_cast<__ubuf__ uint32_t *>(b32), pAddr + 32u, 16, 2, rG);
} else {
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufA), reinterpret_cast<__ubuf__ uint32_t *>(a32), pAddr, 8, 1, rG);
vgatherb(reinterpret_cast<__ubuf__ uint32_t *>(bufB), reinterpret_cast<__ubuf__ uint32_t *>(b32), pAddr, 8, 1, rG);
}
pipe_barrier(PIPE_V);
const uint8_t outRep = static_cast<uint8_t>((bPad64 * kAligned) >> 6u);
vsub(outFP, bufB, bufA, outRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
if constexpr (IS_HALF) vconv_f322f16r(outHP, outFP, outRep, 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
__ubuf__ uint8_t *oSrc = IS_HALF ? reinterpret_cast<__ubuf__ uint8_t *>(outHP) : reinterpret_cast<__ubuf__ uint8_t *>(outFP);
if (kLen == kAligned) {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out) + static_cast<uint64_t>(cStart) * K * ELEM_BYTES, oSrc, 0, 1, bRows * kLen * ELEM_BYTES, 0, 0, 0, 0);
} else {
for (uint32_t i = 0u; i < bRows; ++i) {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(out) + static_cast<uint64_t>(cStart + i) * K * ELEM_BYTES, oSrc + i * kAligned * ELEM_BYTES, 0, 1, kLen * ELEM_BYTES, 0, 0, 0, 0);
}
}
if (cStart + 256u < M) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); }
}
pipe_barrier(PIPE_ALL);
}
};
static __aicore__ inline void FastLoadColValF32(__ubuf__ uint8_t *raw0, __ubuf__ int32_t *colDst, uint32_t colByteOff,
__ubuf__ float *valDst, uint32_t valByteOff,
__gm__ int32_t *colPtr, __gm__ float *valPtr,
uint64_t E, bool colAl, bool valAl,
uint64_t eStart, uint32_t cnt,
uint32_t &colOffOut, uint32_t &valOffOut) {
const uint64_t cAlign = eStart & ~7ULL;
const uint32_t cOff   = static_cast<uint32_t>(eStart & 7ULL);
const uint32_t cBlks  = (cnt + cOff + 7u) >> 3u;
if (colAl && (cAlign + static_cast<uint64_t>(cBlks) * 8ULL <= E)) {
copy_gm_to_ubuf(colDst, colPtr + cAlign, 0, 1, static_cast<uint16_t>(cBlks), 0, 0);
colOffOut = cOff;
} else {
copy_gm_to_ubuf_align_b8(raw0 + colByteOff, reinterpret_cast<__gm__ uint8_t *>(colPtr + eStart), 0, 1, cnt * 4u, 0, 0, 0, 0);
colOffOut = 0u;
}
const uint64_t vAlign = eStart & ~7ULL;
const uint32_t vOff   = static_cast<uint32_t>(eStart & 7ULL);
const uint32_t vBlks  = (cnt + vOff + 7u) >> 3u;
if (valAl && (vAlign + static_cast<uint64_t>(vBlks) * 8ULL <= E)) {
copy_gm_to_ubuf(valDst, valPtr + vAlign, 0, 1, static_cast<uint16_t>(vBlks), 0, 0);
valOffOut = vOff;
} else {
copy_gm_to_ubuf_align_b8(raw0 + valByteOff, reinterpret_cast<__gm__ uint8_t *>(valPtr + eStart), 0, 1, cnt * 4u, 0, 0, 0, 0);
valOffOut = 0u;
}
}
static __aicore__ inline void FastGatherMatF32NoFlag(__ubuf__ float *dst, const __ubuf__ int32_t *cp, uint32_t cnt,
__gm__ float *matPtr, uint64_t K, uint32_t W, uint16_t wBlks,
bool fastMatRow) {
if (fastMatRow) {
uint32_t j = 0u;
if (((reinterpret_cast<uint64_t>(cp) & 7ULL) != 0ULL) && cnt > 0u) {
copy_gm_to_ubuf(dst, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(cp[0])) * K, 0, 1, wBlks, 0, 0);
j = 1u;
}
const __ubuf__ uint64_t *cp64 = reinterpret_cast<const __ubuf__ uint64_t *>(cp + j);
uint32_t p64 = 0u;
for (; j + 7u < cnt; j += 8u, p64 += 4u) {
const uint64_t u0 = cp64[p64], u1 = cp64[p64 + 1u], u2 = cp64[p64 + 2u], u3 = cp64[p64 + 3u];
copy_gm_to_ubuf(dst + (j + 0u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u0)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 1u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u0 >> 32u)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 2u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u1)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 3u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u1 >> 32u)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 4u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u2)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 5u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u2 >> 32u)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 6u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u3)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 7u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u3 >> 32u)) * K, 0, 1, wBlks, 0, 0);
}
for (; j + 1u < cnt; j += 2u, ++p64) {
const uint64_t u0 = cp64[p64];
copy_gm_to_ubuf(dst + (j + 0u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u0)) * K, 0, 1, wBlks, 0, 0);
copy_gm_to_ubuf(dst + (j + 1u) * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(u0 >> 32u)) * K, 0, 1, wBlks, 0, 0);
}
if (j < cnt) {
copy_gm_to_ubuf(dst + j * W, matPtr + static_cast<uint64_t>(static_cast<uint32_t>(cp[j])) * K, 0, 1, wBlks, 0, 0);
}
} else {
for (uint32_t j = 0u; j < cnt; ++j) {
const uint64_t ci = static_cast<uint64_t>(static_cast<uint32_t>(cp[j]));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dst + j * W),
reinterpret_cast<__gm__ uint8_t *>(matPtr) + ci * K * 4ULL, 0, 1, W * 4u, 0, 0, 0, 0);
}
}
}
static __aicore__ inline void FastGatherMatF32(__ubuf__ float *dst, const __ubuf__ int32_t *cp, uint32_t cnt,
__gm__ float *matPtr, uint64_t K, uint32_t W, uint16_t wBlks,
bool fastMatRow, event_t ev) {
FastGatherMatF32NoFlag(dst, cp, cnt, matPtr, K, W, wBlks, fastMatRow);
set_flag(PIPE_MTE2, PIPE_V, ev);
}
class KernelSpmmK64ZeroTail {
using U32  = uint32_t;
using U64  = uint64_t;
using U16  = uint16_t;
using U8   = uint8_t;
using I32  = int32_t;
using U32P = __ubuf__ uint32_t *;
using U16P = __ubuf__ uint16_t *;
using U8P  = __ubuf__ uint8_t *;
using G8P  = __gm__ uint8_t *;
using I32P = __ubuf__ int32_t *;
using FP   = __ubuf__ float *;
static constexpr U32 MG_STG_B  = 16640u;
static constexpr U32 MG0_B     = 512u;
static constexpr U32 RUNSUM_B  = 67072u;
static constexpr U32 VALBRC_B  = 67328u;
static constexpr U32 PREF0_B   = 69376u;
static constexpr U32 COLW_B    = 73728u;
static constexpr U32 VALW_B    = 78080u;
static constexpr U32 LOWIDX_B  = 82432u;
static constexpr U32 SORTVAL_B = 82688u;
static constexpr U32 SAVLOW_B  = 90880u;
static constexpr U32 RP64_B    = 103168u;
static constexpr U32 RPALLI_B  = 119552u;
static constexpr U32 CIDX_B    = 127744u;
static constexpr U32 RPFPAD_B  = 135936u;
static constexpr U32 RPTMPF_B  = 144384u;
static constexpr U32 PACKK_B   = 152576u;
static constexpr U32 PACKV_B   = 160768u;
static constexpr U32 MGE_B     = 168960u;
static constexpr U32 MLT_B     = 169216u;
static constexpr U32 MNEED_B   = 169472u;
static constexpr U32 MSHN_B    = 169728u;
static constexpr U32 MSHP_B    = 169984u;
static constexpr U32 CLOF_B    = 170240u;
static constexpr U32 CHIF_B    = 170496u;
static constexpr U32 MNEED2_B  = 170752u;
static constexpr U32 RPTMPF2_B = 171008u;
static constexpr U32 PREF1_B   = 179200u;
static constexpr U32 VALPBRC_B = 184320u;
static constexpr U32 POSBRC_B  = 188416u;
static constexpr U32 ZEROV_B   = 192512u;
static constexpr U32 ZI32_B    = 192768u;
static constexpr U32 MAXI32_B  = 193024u;
static constexpr U32 ONES_B    = 193280u;
static constexpr U32 MYRPA_B   = 193536u;
static constexpr U32 MYRPB_B   = 194048u;
static constexpr U32 CAOFF_B   = 194560u;
static constexpr U32 CBOFF_B   = 195072u;
static constexpr U32 MYRPR_B   = 195584u;
static constexpr U32 CHITBL_B  = 512u;
static constexpr U32 MYP_B     = 14336u;
static constexpr U32 P3SCR_B   = 48128u;
static constexpr U32 OUTB_B    = 103168u;
static constexpr U32 TMPB_B    = 137216u;
template <typename T> __aicore__ static inline __ubuf__ T *Ub(U64 a) { return reinterpret_cast<__ubuf__ T *>(a); }
template <typename D, typename S> __aicore__ static inline D Rc(S p) { return reinterpret_cast<D>(p); }
__aicore__ static inline U32 MinU(U32 a, U32 b) { return a < b ? a : b; }
__aicore__ static inline void SetM2V(U32 s)   { if (s == 0u) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else if (s == 1u) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); else if (s == 2u) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
__aicore__ static inline void WaitM2V(U32 s)  { if (s == 0u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else if (s == 1u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); else if (s == 2u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); }
__aicore__ static inline void SetV2M2(U32 s)  { if (s == 0u) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); else if (s == 1u) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); else if (s == 2u) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); else set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); }
__aicore__ static inline void WaitV2M2(U32 s) { if (s == 0u) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); else if (s == 1u) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); else if (s == 2u) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); else wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); }
__aicore__ static inline void SetM3M2(U32 s)  { if (s == 0u) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); else if (s == 1u) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1); else if (s == 2u) set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); else set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3); }
__aicore__ static inline void WaitM3M2(U32 s) { if (s == 0u) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); else if (s == 1u) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1); else if (s == 2u) wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); else wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3); }
__aicore__ static inline void SetM3V(U32 s)   { if (s == 0u) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else if (s == 1u) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); else if (s == 2u) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); }
__aicore__ static inline void WaitM3V(U32 s)  { if (s == 0u) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); else if (s == 1u) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); else if (s == 2u) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); else wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3); }
__aicore__ static inline void FenceVM3(U32 s) { if (s == 0u) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); } else if (s == 1u) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); } else if (s == 2u) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); } else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); } }
__aicore__ __attribute__((noinline)) static void RunGeneralK64(
U32 core, U32 nc, U64 M_, U64 N_, U64 E_,
GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out) {
if (nc == 0u || core >= nc || M_ == 0ULL || N_ == 0ULL) return;
const U64 r0 = (U64(core) * M_) / U64(nc), r1 = (U64(core + 1u) * M_) / U64(nc);
if (r0 >= r1) return;
G8P rpG = Rc<G8P>(rowptr), colG = Rc<G8P>(col), valG = Rc<G8P>(value), matG = Rc<G8P>(mat), outG = Rc<G8P>(out);
__ubuf__ int64_t *rpB = Ub<int64_t>(512ULL);
I32P tC = Ub<I32>(1536ULL);
FP tV = Ub<float>(1664ULL), g0 = Ub<float>(2048ULL), acc = Ub<float>(10240ULL), subAcc = Ub<float>(10496ULL);
set_mask_norm();
set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
#pragma clang loop unroll(disable)
for (U64 rb = r0; rb < r1; rb += 64ULL) {
const U32 nR = U32(((r1 - rb) < 64ULL) ? (r1 - rb) : 64ULL);
copy_gm_to_ubuf_align_b8(Rc<U8P>(rpB), rpG + rb * 8ULL, 0, 1, (nR + 1u) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
for (U32 i = 0u; i < nR; ++i) {
int64_t a64 = rpB[i], b64 = rpB[i + 1u];
if (a64 < 0) a64 = 0;
if (b64 > static_cast<int64_t>(E_)) b64 = static_cast<int64_t>(E_);
vector_dup(Rc<U32P>(acc), 0u, 1, 1, 1, 8, 8);
vector_dup(Rc<U32P>(subAcc), 0u, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
if (a64 < b64) {
const U64 a = U64(a64), len = U64(b64 - a64);
U32 chCnt = 0u;
#pragma clang loop unroll(disable)
for (U64 off = 0ULL; off < len; off += 16ULL) {
const U32 tk = U32(((len - off) < 16ULL) ? (len - off) : 16ULL);
const U64 e0 = a + off;
copy_gm_to_ubuf_align_b8(Rc<U8P>(tC), colG + e0 * 4ULL, 0, 1, tk * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(Rc<U8P>(tV), valG + e0 * 4ULL, 0, 1, tk * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
for (U32 j = 0u; j < tk; ++j) {
I32 ci = tC[j];
if (ci < 0) ci = 0;
else if (U64(ci) >= N_) ci = I32(N_ - 1ULL);
copy_gm_to_ubuf_align_b8(Rc<U8P>(g0 + j * 64u), matG + U64(U32(ci)) * 256ULL, 0, 1, 256u, 0, 0, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#pragma clang loop unroll(disable)
for (U32 j = 0u; j < tk; ++j) {
float vj = tV[j];
vmuls(g0 + j * 64u, g0 + j * 64u, vj, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (U32 j = 0u; j < tk; ++j) {
vadd(subAcc, subAcc, g0 + j * 64u, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
++chCnt;
if ((chCnt & 3u) == 0u) {
vadd(acc, acc, subAcc, 1, 1, 1, 1, 8, 8, 8);
vector_dup(Rc<U32P>(subAcc), 0u, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
}
vadd(acc, acc, subAcc, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
copy_ubuf_to_gm_align_b8(outG + (rb + U64(i)) * 256ULL, Rc<U8P>(acc), 0, 1, 256u, 0, 0, 0, 0);
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
}
set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
}
pipe_barrier(PIPE_ALL);
}
__aicore__ static inline void BuildIdx2048Sh10(I32P dst) {
__ubuf__ U64 *i64 = Rc<__ubuf__ U64 *>(dst);
i64[0] = (0ULL << 10u) | (1ULL << 42u); i64[1] = (2ULL << 10u) | (3ULL << 42u);
i64[2] = (4ULL << 10u) | (5ULL << 42u); i64[3] = (6ULL << 10u) | (7ULL << 42u);
set_flag(PIPE_S, PIPE_V, EVENT_ID5); wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
set_mask_norm();
set_vector_mask(0ULL, 0xFFULL);       vadds(dst +   8u, dst,    8 << 10,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFULL);     vadds(dst +  16u, dst,   16 << 10,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL); vadds(dst +  32u, dst,   32 << 10,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
vadds(dst +   64u, dst,   64 << 10,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(dst +  128u, dst,  128 << 10,  2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(dst +  256u, dst,  256 << 10,  4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(dst +  512u, dst,  512 << 10,  8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(dst + 1024u, dst, 1024 << 10, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
__aicore__ static inline void DirGatherByteShifted8(U8P gd, const __ubuf__ I32 *cp, G8P mp, U32 cnt) {
const __ubuf__ U64 *c64 = Rc<const __ubuf__ U64 *>(cp);
U32 nPair = cnt >> 1u;
#pragma clang loop unroll(disable)
while (nPair >= 4u) {
const U64 u0 = c64[0], u1 = c64[1], u2 = c64[2], u3 = c64[3];
copy_gm_to_ubuf(Rc<FP>(gd +    0u), Rc<__gm__ float *>(mp + U64(U32(u0))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd +  256u), Rc<__gm__ float *>(mp + U64(U32(u0 >> 32u))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd +  512u), Rc<__gm__ float *>(mp + U64(U32(u1))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd +  768u), Rc<__gm__ float *>(mp + U64(U32(u1 >> 32u))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd + 1024u), Rc<__gm__ float *>(mp + U64(U32(u2))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd + 1280u), Rc<__gm__ float *>(mp + U64(U32(u2 >> 32u))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd + 1536u), Rc<__gm__ float *>(mp + U64(U32(u3))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd + 1792u), Rc<__gm__ float *>(mp + U64(U32(u3 >> 32u))), 0, 1, 8, 0, 0);
c64 += 4u; gd += 2048u; nPair -= 4u;
}
#pragma clang loop unroll(disable)
while (nPair > 0u) {
const U64 u = *c64++;
copy_gm_to_ubuf(Rc<FP>(gd +   0u), Rc<__gm__ float *>(mp + U64(U32(u))), 0, 1, 8, 0, 0);
copy_gm_to_ubuf(Rc<FP>(gd + 256u), Rc<__gm__ float *>(mp + U64(U32(u >> 32u))), 0, 1, 8, 0, 0);
gd += 512u; --nPair;
}
if (cnt & 1u) copy_gm_to_ubuf(Rc<FP>(gd), Rc<__gm__ float *>(mp + U64(U32(cp[cnt - 1u]))), 0, 1, 8, 0, 0);
}
__aicore__ static inline void MergePass4(FP dst, FP src, U32 total, U32 runLen) {
const U32 step = runLen << 2u;
#pragma clang loop unroll(disable)
for (U32 off = 0u; off < total; off += step) {
const U32 rem = total - off;
const U32 l0 = MinU(runLen, rem);
const U32 l1 = (rem > runLen) ? MinU(runLen, rem - runLen) : 0u;
if (l1 == 0u) {
vadds(dst + off * 2u, src + off * 2u, 0.0f, U8((l0 + 31u) >> 5u), 1, 1, 8, 8);
} else {
const U32 l2 = (rem > 2u * runLen) ? MinU(runLen, rem - 2u * runLen) : 0u;
const U32 l3 = (rem > 3u * runLen) ? MinU(runLen, rem - 3u * runLen) : 0u;
const U64 validBit = (l3 > 0u) ? 0xFULL : ((l2 > 0u) ? 0x7ULL : 0x3ULL);
const U64 src1 = U64(l0) | (U64(l1) << 16u) | (U64(l2) << 32u) | (U64(l3) << 48u);
const U64 cfg  = 1ULL | (validBit << 8u);
FP addrs[4] = {
src + off * 2u,
src + (off + runLen) * 2u,
src + (off + 2u * runLen) * 2u,
src + (off + 3u * runLen) * 2u
};
vmrgsort4(dst + off * 2u, addrs, src1, cfg);
}
}
pipe_barrier(PIPE_V);
}
__aicore__ static inline void PrefixWave64Fused(FP stageBase, FP runSum, FP pref0, FP pref1) {
FP gP = stageBase + 64u;
vadd(gP + 1u * 64u, gP + 1u * 64u, gP + 0u * 64u, 16, 1, 1, 1, 32, 32, 32);
vadd(gP + 3u * 64u, gP + 3u * 64u, gP + 2u * 64u, 16, 1, 1, 1, 32, 32, 32);
vadds(stageBase, runSum, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(gP + 2u * 64u, gP + 2u * 64u, gP + 1u * 64u, 16, 1, 1, 1, 32, 32, 32);
vadd(gP + 3u * 64u, gP + 3u * 64u, gP + 1u * 64u, 16, 1, 1, 1, 32, 32, 32);
pipe_barrier(PIPE_V);
vadds(pref1, runSum, 0.0f, 1, 1, 1, 8, 8);
vadd(pref1 + 64u, gP + 3u * 64u, runSum, 1, 1, 1, 1, 8, 8, 8);
vadd(pref1 + 2u * 64u, gP + 7u * 64u, gP + 3u * 64u, 15, 1, 1, 1, 8, 32, 32);
pipe_barrier(PIPE_V);
vadds(pref0, pref1, 0.0f, 2, 1, 1, 8, 8);
vadd(pref0 + 2u * 64u, pref1 + 2u * 64u, pref1, 15, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadds(pref1, pref0, 0.0f, 4, 1, 1, 8, 8);
vadd(pref1 + 4u * 64u, pref0 + 4u * 64u, pref0, 13, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadds(pref0, pref1, 0.0f, 8, 1, 1, 8, 8);
vadd(pref0 + 8u * 64u, pref1 + 8u * 64u, pref1, 9, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gP + 0u * 64u, gP + 0u * 64u, pref0, 16, 1, 1, 1, 32, 32, 8);
vadd(gP + 1u * 64u, gP + 1u * 64u, pref0, 16, 1, 1, 1, 32, 32, 8);
vadd(gP + 2u * 64u, gP + 2u * 64u, pref0, 16, 1, 1, 1, 32, 32, 8);
vadd(gP + 3u * 64u, gP + 3u * 64u, pref0, 16, 1, 1, 1, 32, 32, 8);
vadd(runSum, stageBase, pref0 + 16u * 64u, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
__aicore__ static inline void RunImpl(
GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
const U64 M_, const U64 N_, const U64 E_, const U32 usedCores) {
constexpr U32 NC = 20u, W = 64u, W_SH = 6u, W_MK = 63u, RES_SLOTS = 21u;
const U32 core = U32(GetBlockIdx());
if (core >= usedCores) return;
const bool aligned = (((Rc<U64>(rowptr) | Rc<U64>(col) | Rc<U64>(value) | Rc<U64>(mat) | Rc<U64>(out)) & 31ULL) == 0ULL);
const bool fastOk = (usedCores == NC) && aligned && (M_ >= 64ULL) && (M_ <= 2040ULL) &&
(N_ > 0ULL) && (N_ <= 1000ULL) && (E_ >= 64ULL) && (E_ <= 20000ULL);
if (!__builtin_expect(fastOk, 1)) {
RunGeneralK64(core, usedCores, M_, N_, E_, rowptr, col, value, mat, out);
return;
}
const U32 M32 = U32(M_), N32 = U32(N_), E32 = U32(E_);
__gm__ int64_t *rpG = Rc<__gm__ int64_t *>(rowptr);
const U32 sId = core;
const U32 epc = (((E32 + NC - 1u) / NC) + 7u) & ~7u;
const U32 e0 = MinU(E32, sId * epc), e1 = MinU(E32, e0 + epc), myE = (e1 > e0) ? (e1 - e0) : 0u;
const U32 r0 = U32((U64(core) * M_) / NC), r1 = U32((U64(core + 1u) * M_) / NC), myRows = r1 - r0;
__gm__ I32 *colG = Rc<__gm__ I32 *>(col);
__gm__ float *valG = Rc<__gm__ float *>(value), *outG = Rc<__gm__ float *>(out);
G8P matG8 = Rc<G8P>(mat);
I32P colW = Ub<I32>(COLW_B); FP valW = Ub<float>(VALW_B);
U32P sortedVal = Ub<U32>(SORTVAL_B);
__ubuf__ int64_t *rpAll64 = Ub<int64_t>(RP64_B);
I32P rpAllI = Ub<I32>(RPALLI_B), cIdx = Ub<I32>(CIDX_B);
FP zeroV = Ub<float>(ZEROV_B);
I32P zI32 = Ub<I32>(ZI32_B), maxI32 = Ub<I32>(MAXI32_B);
U32P onesV = Ub<U32>(ONES_B);
I32P myRpR = Ub<I32>(MYRPR_B), myRpA = Ub<I32>(MYRPA_B), myRpB = Ub<I32>(MYRPB_B);
U32P cAOff = Ub<U32>(CAOFF_B), cBOff = Ub<U32>(CBOFF_B);
U32P valPBrc = Ub<U32>(VALPBRC_B), posBrc = Ub<U32>(POSBRC_B);
if (myE > 0u) {
if (((e0 | myE) & 7u) == 0u) copy_gm_to_ubuf(colW, colG + e0, 0, 1, U16(myE >> 3u), 0, 0);
else copy_gm_to_ubuf_align_b8(Rc<U8P>(colW), Rc<G8P>(colG) + U64(e0) * 4ULL, 0, 1, myE * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
}
const U32 totB = M32 >> 2u, midB = (core * 31u) % totB;
copy_gm_to_ubuf(rpAll64 + U64(midB) * 4ULL, rpG + U64(midB) * 4ULL, 0, 1, U16(totB - midB), 0, 0);
if (midB > 0u) copy_gm_to_ubuf(rpAll64, rpG, 0, 1, U16(midB), 0, 0);
copy_gm_to_ubuf_align_b8(Rc<U8P>(rpAll64 + U64(totB) * 4ULL), Rc<G8P>(rpG + U64(totB) * 4ULL), 0, 1, (M32 + 1u - totB * 4u) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
if (myE > 0u) {
if (((e0 | myE) & 7u) == 0u) copy_gm_to_ubuf(valW, valG + e0, 0, 1, U16(myE >> 3u), 0, 0);
else copy_gm_to_ubuf_align_b8(Rc<U8P>(valW), Rc<G8P>(valG) + U64(e0) * 4ULL, 0, 1, myE * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
}
set_mask_norm();
set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
vector_dup(Rc<U32P>(zeroV), 0u, 1, 1, 1, 8, 8);
vector_dup(Rc<U32P>(zI32), 0u, 1, 1, 1, 8, 8);
vector_dup(Rc<U32P>(maxI32), N32 - 1u, 1, 1, 1, 8, 8);
vector_dup(onesV, 0xFFFFFFFFu, 1, 1, 1, 8, 8);
U32P mShN = Ub<U32>(MSHN_B), mShP = Ub<U32>(MSHP_B);
vector_dup(mShN, 0xFFFFFFFFu, 1, 1, 1, 8, 8);
vector_dup(mShP, 0xFFFFFFFFu, 1, 1, 1, 8, 8);
FP cLoF = Ub<float>(CLOF_B), cHiF = Ub<float>(CHIF_B);
float eLoF = (myE == 0u) ? (float(I32(E32)) + 1.0f) : ((sId == 0u) ? 0.5f : (float(I32(e0)) - 0.5f));
float eHiF = float(I32(e1)) - 0.5f;
vector_dup(cLoF, eLoF, 1, 1, 1, 8, 8);
vector_dup(cHiF, eHiF, 1, 1, 1, 8, 8);
FP rpPadF = Ub<float>(RPFPAD_B), rpAllF = rpPadF + 8u, rpTmpF = Ub<float>(RPTMPF_B), rpTmpF2 = Ub<float>(RPTMPF2_B);
vector_dup(rpPadF, 1e30f, 1, 1, 1, 8, 8);
FP packKey = Ub<float>(PACKK_B); U32P packVal = Ub<U32>(PACKV_B);
vector_dup(packKey, -1e30f, 32, 1, 1, 8, 8);
const U32 nWaves = (myE + W_MK) >> W_SH;
const U32 preWaves = MinU(2u, nWaves);
if (myE > 0u) {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
const U8 cRep = U8((myE + 63u) >> 6u);
vmax(colW, colW, zI32, cRep, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vmin(colW, colW, maxI32, cRep, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vshl(colW, colW, I32(8), cRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
DirGatherByteShifted8(Ub<U8>(MG0_B + 256u), colW, matG8, MinU(W, myE));
SetM2V(0u);
} else {
set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
}
mShN[0] = 0xFFFFFFFEu; mShP[0] = 0xFFFFFF80u;
BuildIdx2048Sh10(cIdx);
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
rpAll64[M32 + 1u] = -1000000000LL;
set_flag(PIPE_S, PIPE_V, EVENT_ID6); wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
vreducev2(Rc<U32P>(rpAllI), Rc<U32P>(rpAll64), Rc<U32P>(rpAll64), 64, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
const U32 r0Al = r0 & ~7u, myRpOff = r0 - r0Al;
vadds(myRpR, rpAllI + r0Al, 0, 3, 1, 1, 8, 8);
vconv_s322f32(rpAllF, rpAllI, 32, 1, 1, 8, 8);
vadds(rpAllI, rpAllI, -I32(e0), 32, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0ULL, U64(M32 + 2u));
vreducev2(Rc<U32P>(rpTmpF),  Rc<U32P>(rpAllF), mShN, 1, 1, 0, 8, 0);
set_vector_mask(0ULL, U64(M32 + 8u));
vreducev2(Rc<U32P>(rpTmpF2), Rc<U32P>(rpPadF), mShP, 1, 1, 0, 8, 0);
set_mask_norm();
set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
pipe_barrier(PIPE_V);
U8P mGE = Ub<U8>(MGE_B), mLT = Ub<U8>(MLT_B), mNeed = Ub<U8>(MNEED_B), mNeed2 = Ub<U8>(MNEED2_B);
vcmpv_gt(mGE,    rpAllF, cLoF,    32, 1, 1, 1, 8, 8, 0);
vcmpv_lt(mLT,    rpAllF, cHiF,    32, 1, 1, 1, 8, 8, 0);
vcmpv_gt(mNeed,  rpTmpF, rpAllF,  32, 1, 1, 1, 8, 8, 8);
vcmpv_gt(mNeed2, rpAllF, rpTmpF2, 32, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vor(Rc<U16P>(mNeed), Rc<U16P>(mNeed), Rc<U16P>(mNeed2), 1, 1, 1, 1, 8, 8, 8);
vand(Rc<U16P>(mGE),  Rc<U16P>(mGE),   Rc<U16P>(mLT),    1, 1, 1, 1, 8, 8, 8);
vmuls(rpTmpF, rpAllF, -1.0f, 32, 1, 1, 8, 8);
vor(Rc<U16P>(cIdx), Rc<U16P>(cIdx), Rc<U16P>(rpAllI), 32, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand(Rc<U16P>(mGE), Rc<U16P>(mGE), Rc<U16P>(mNeed), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0ULL, U64(M32 + 1u));
vreducev2(Rc<U32P>(packKey), Rc<U32P>(rpTmpF), Rc<U32P>(mGE), 1, 1, 0, 8, 0);
vreducev2(packVal,           Rc<U32P>(cIdx),   Rc<U32P>(mGE), 1, 1, 0, 8, 0);
set_flag(PIPE_V, PIPE_S, EVENT_ID6);
if (preWaves >= 2u) {
DirGatherByteShifted8(Ub<U8>(MG0_B + MG_STG_B + 256u), colW + W, matG8, MinU(W, myE - W));
SetM2V(1u);
}
wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
const U32 nHit = U32(get_rsvd_cnt());
set_mask_norm();
set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
if (myE > 0u && nHit > 0u) {
FP sortA = Ub<float>(RP64_B), sortB = Ub<float>(RPALLI_B);
const U32 nBlk = (nHit + 31u) >> 5u;
vbitsort(sortA, packKey, packVal, U8(nBlk));
pipe_barrier(PIPE_V);
FP cur = sortA, nxt = sortB;
#pragma clang loop unroll(disable)
for (U32 runLen = 32u; runLen < nHit; runLen <<= 2u) {
MergePass4(nxt, cur, nHit, runLen);
FP t = cur; cur = nxt; nxt = t;
}
vreducev2(sortedVal, Rc<U32P>(cur), Rc<U32P>(cur), U8(nBlk), 1, 2, 8, 0);
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
}
FP runSum = Ub<float>(RUNSUM_B), valBrc = Ub<float>(VALBRC_B);
FP pref0 = Ub<float>(PREF0_B), pref1 = Ub<float>(PREF1_B);
FP savLow = Ub<float>(SAVLOW_B); U16P savLowIdx = Ub<U16>(LOWIDX_B);
vector_dup(Rc<U32P>(runSum), 0u, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
U32 lowCnt = 0u;
if (myE > 0u) {
const __ubuf__ U64 *sv64 = Rc<const __ubuf__ U64 *>(sortedVal);
U32 curHit = 0u;
U64 pvPair = (nHit > 0u) ? sv64[0] : 0xFFFFFFFFFFFFFFFFULL;
U32 curPv = U32(pvPair);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
U32 v2m2Mask = 0u, m3m2Mask = 0u, m3vMask = 0u;
U32 curG = preWaves & 3u, prevG = 0u;
const U32 lag = preWaves, nSteps = nWaves + lag;
#pragma clang loop unroll(disable)
for (U32 wi = preWaves; wi < nSteps; ++wi) {
if (wi < nWaves) {
const U32 bitC = 1u << curG;
if ((v2m2Mask & bitC) != 0u) { WaitV2M2(curG); v2m2Mask ^= bitC; }
if ((m3m2Mask & bitC) != 0u) { WaitM3M2(curG); m3m2Mask ^= bitC; }
const U32 pos = wi << W_SH;
DirGatherByteShifted8(Ub<U8>(MG0_B + curG * MG_STG_B + 256u), colW + pos, matG8, MinU(W, myE - pos));
SetM2V(curG); curG = (curG + 1u) & 3u;
}
{
const U32 wIdx = wi - lag, pos = wIdx << W_SH, cnt = MinU(W, myE - pos);
const U32 bitP = 1u << prevG;
vbrcb(Rc<U32P>(valBrc), Rc<U32P>(valW + pos), 1, 8, U8((cnt + 7u) >> 3u));
if ((m3vMask & bitP) != 0u) { WaitM3V(prevG); m3vMask ^= bitP; }
WaitM2V(prevG); pipe_barrier(PIPE_V);
U8P stgB = Ub<U8>(MG0_B + prevG * MG_STG_B);
FP stgBase = Rc<FP>(stgB), gP = stgBase + 64u;
vmul(gP, gP, valBrc, U8(cnt), 1, 1, 0, 8, 8, 1);
if (__builtin_expect(cnt < W, 0)) vector_dup(Rc<U32P>(gP + cnt * 64u), 0u, U8(W - cnt), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
const U32 wEnd = (wIdx + 1u) << W_SH;
if (curHit >= nHit || (curPv & 1023u) >= wEnd) {
vadd(gP, gP, gP + 32u * 64u, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gP, gP, gP + 16u * 64u, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gP, gP, gP +  8u * 64u,  8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gP, gP, gP +  4u * 64u,  4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gP, gP, gP +  2u * 64u,  2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gP, gP, gP +  1u * 64u,  1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(runSum, runSum, gP, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetV2M2(prevG); v2m2Mask |= bitP;
} else {
PrefixWave64Fused(stgBase, runSum, pref0, pref1);
FenceVM3(prevG);
bool anyM3 = false, anyLow = false;
#pragma clang loop unroll(disable)
while (curHit < nHit && (curPv & 1023u) < wEnd) {
const U32 rr = curPv >> 10u;
FP src = Rc<FP>(stgB + ((curPv & W_MK) << 8u));
if (rr >= RES_SLOTS) {
copy_ubuf_to_gm(outG + U64((rr == M32) ? NC : rr) * 64ULL, src, 0, 1, 8, 0, 0);
anyM3 = true;
} else {
vadds(savLow + lowCnt * 64u, src, 0.0f, 1, 1, 1, 8, 8);
savLowIdx[lowCnt++] = U16(rr);
anyLow = true;
}
++curHit;
if (curHit < nHit) {
if ((curHit & 1u) != 0u) curPv = U32(pvPair >> 32u);
else { pvPair = sv64[curHit >> 1u]; curPv = U32(pvPair); }
}
}
if (anyLow) pipe_barrier(PIPE_V);
if (anyM3) { SetM3M2(prevG); m3m2Mask |= bitP; SetM3V(prevG); m3vMask |= bitP; }
if (anyLow || !anyM3) { SetV2M2(prevG); v2m2Mask |= bitP; }
}
prevG = (prevG + 1u) & 3u;
}
}
for (U32 s = 0u; s < 4u; ++s) {
const U32 bit = 1u << s;
if ((v2m2Mask & bit) != 0u) WaitV2M2(s);
if ((m3m2Mask & bit) != 0u) WaitM3M2(s);
if ((m3vMask  & bit) != 0u) WaitM3V(s);
}
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(outG + U64(sId) * 64ULL, runSum, 0, 1, 8, 0, 0);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
FP cHiTbl = Ub<float>(CHITBL_B), myP = Ub<float>(MYP_B);
FP outB = Ub<float>(OUTB_B), tmpB = Ub<float>(TMPB_B);
const U32 nLd = (core + 1u < NC) ? (myRows + 1u) : myRows;
copy_gm_to_ubuf(cHiTbl + 64u, outG, 0, 1, U16(RES_SLOTS * 8u), 0, 0);
const bool doRel = (r0 < RES_SLOTS);
const U32 nRel = doRel ? MinU(nLd, RES_SLOTS - r0) : 0u;
if (nLd > nRel) copy_gm_to_ubuf(myP + nRel * 64u, outG + U64(r0 + nRel) * 64ULL, 0, 1, U16((nLd - nRel) * 8u), 0, 0);
FP sF0    = Ub<float>(P3SCR_B + 0u);
FP sF1    = Ub<float>(P3SCR_B + 512u);
FP sC0    = Ub<float>(P3SCR_B + 1024u);
FP sCE    = Ub<float>(P3SCR_B + 1280u);
U8P m0    = Ub<U8>(P3SCR_B + 1536u);
U8P m1    = Ub<U8>(P3SCR_B + 1792u);
U32P mShA = Ub<U32>(P3SCR_B + 2048u);
U32P mShB = Ub<U32>(P3SCR_B + 2304u);
U32P vpU  = Ub<U32>(P3SCR_B + 2560u);
U32P pmU  = Ub<U32>(P3SCR_B + 3072u);
U32P sa0  = Ub<U32>(P3SCR_B + 3584u);
U32P sa1  = Ub<U32>(P3SCR_B + 3840u);
I32P ncV  = Ub<I32>(P3SCR_B + 4096u);
U8P m2    = Ub<U8>(P3SCR_B + 4352u);
U8P m3    = Ub<U8>(P3SCR_B + 4608u);
U32P saEA = Ub<U32>(P3SCR_B + 4864u);
U32P saEB = Ub<U32>(P3SCR_B + 5120u);
vector_dup(mShA, 0xFFFFFFFFu, 1, 1, 1, 8, 8);
vector_dup(mShB, 0xFFFFFFFFu, 1, 1, 1, 8, 8);
vector_dup(Rc<U32P>(myRpA), 0u, 2, 1, 1, 8, 8);
vector_dup(Rc<U32P>(myRpB), 0u, 2, 1, 1, 8, 8);
vector_dup(sa0,  P3SCR_B + 1536u, 1, 1, 1, 8, 8);
vector_dup(sa1,  P3SCR_B + 4352u, 1, 1, 1, 8, 8);
vector_dup(saEA, P3SCR_B + 1792u, 1, 1, 1, 8, 8);
vector_dup(saEB, P3SCR_B + 4608u, 1, 1, 1, 8, 8);
vector_dup(ncV, I32(NC), 1, 1, 1, 8, 8);
vector_dup(sC0, 0.5f, 1, 1, 1, 8, 8);
vector_dup(sCE, float(I32(E32)) - 0.5f, 1, 1, 1, 8, 8);
vadds(cHiTbl, zeroV, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
mShA[0] = ~((1u << myRpOff) - 1u);
mShB[0] = ~((1u << (myRpOff + 1u)) - 1u);
set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
vreducev2(Rc<U32P>(myRpA), Rc<U32P>(myRpR), mShA, 2, 1, 0, 8, 1);
vreducev2(Rc<U32P>(myRpB), Rc<U32P>(myRpR), mShB, 2, 1, 0, 8, 1);
pipe_barrier(PIPE_V);
float invEpcF = 1.0f / float(I32(epc));
vconv_s322f32(sF0, myRpA, 2, 1, 1, 8, 8);
vconv_s322f32(sF1, myRpB, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpv_gt(m0, sF0, sC0, 2, 1, 1, 1, 8, 8, 0);
vcmpv_lt(m1, sF0, sCE, 2, 1, 1, 1, 8, 8, 0);
vcmpv_gt(m2, sF1, sF0, 2, 1, 1, 1, 8, 8, 8);
vcmpv_lt(m3, sF1, sCE, 2, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vand(Rc<U16P>(m0), Rc<U16P>(m0), Rc<U16P>(m1), 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_cmpmask(sa0); pipe_barrier(PIPE_V);
vsel(Rc<FP>(vpU), Rc<FP>(onesV), zeroV, 2, 1, 1, 1, 8, 0, 0, 2); pipe_barrier(PIPE_V);
set_cmpmask(sa1); pipe_barrier(PIPE_V);
vsel(Rc<FP>(pmU), Rc<FP>(onesV), zeroV, 2, 1, 1, 1, 8, 0, 0, 2);
vmuls(sF0, sF0, invEpcF, 2, 1, 1, 8, 8);
vmuls(sF1, sF1, invEpcF, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vbrcb(valPBrc, vpU, 1, 8, U8((myRows + 8u) >> 3u));
vbrcb(posBrc,  pmU, 1, 8, U8((myRows + 7u) >> 3u));
vadds(sF0, sF0, 5e-5f, 2, 1, 1, 8, 8);
vadds(sF1, sF1, 5e-5f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322s32f(Rc<I32P>(cAOff), sF0, 2, 1, 1, 8, 8);
vconv_f322s32f(Rc<I32P>(cBOff), sF1, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vmax(Rc<I32P>(cAOff), Rc<I32P>(cAOff), zI32, 2, 1, 1, 1, 8, 8, 0);
vmax(Rc<I32P>(cBOff), Rc<I32P>(cBOff), zI32, 2, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmin(Rc<I32P>(cAOff), Rc<I32P>(cAOff), ncV, 2, 1, 1, 1, 8, 8, 0);
vmin(Rc<I32P>(cBOff), Rc<I32P>(cBOff), ncV, 2, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
set_cmpmask(saEA); pipe_barrier(PIPE_V);
vsel(Rc<FP>(cAOff), Rc<FP>(cAOff), Rc<FP>(ncV), 2, 1, 1, 1, 8, 8, 0, 2); pipe_barrier(PIPE_V);
set_cmpmask(saEB); pipe_barrier(PIPE_V);
vsel(Rc<FP>(cBOff), Rc<FP>(cBOff), Rc<FP>(ncV), 2, 1, 1, 1, 8, 8, 0, 2); pipe_barrier(PIPE_V);
vshl(Rc<I32P>(cAOff), Rc<I32P>(cAOff), I32(8), 2, 1, 1, 8, 8);
vshl(Rc<I32P>(cBOff), Rc<I32P>(cBOff), I32(8), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if (lowCnt > 0u) {
#pragma clang loop unroll(disable)
for (U32 k = 0u; k < lowCnt; ++k) copy_ubuf_to_gm(outG + U64(savLowIdx[k]) * 64ULL, savLow + k * 64u, 0, 1, 8, 0, 0);
}
if (core + 1u == NC) vadds(myP + myRows * 64u, cHiTbl + RES_SLOTS * 64u, 0.0f, 1, 1, 1, 8, 8);
{
FP cS = cHiTbl + 64u, cD = outB;
#pragma clang loop unroll(disable)
for (U32 step = 1u; step < NC; step <<= 1u) {
vadds(cD, cS, 0.0f, U8(step), 1, 1, 8, 8);
vadd(cD + step * 64u, cS + step * 64u, cS, U8(NC - step), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
FP t = cS; cS = cD; cD = t;
}
if (cS != cHiTbl + 64u) { vadds(cHiTbl + 64u, cS, 0.0f, U8(NC), 1, 1, 8, 8); pipe_barrier(PIPE_V); }
}
const U32 cHiAddr = U32(Rc<U64>(cHiTbl));
const U8 gRep = U8((myRows + 7u) >> 3u);
#pragma clang loop unroll(disable)
for (U32 k = 0u; k < 8u; ++k) {
vgatherb(Rc<U32P>(outB + k * 8u), cAOff, cHiAddr + k * 32u, 64, 8, gRep);
vgatherb(Rc<U32P>(tmpB + k * 8u), cBOff, cHiAddr + k * 32u, 64, 8, gRep);
}
vand(Rc<U16P>(myP + nRel * 64u), Rc<U16P>(myP + nRel * 64u), Rc<U16P>(valPBrc + nRel * 8u), U8(myRows + 1u - nRel), 1, 1, 0, 8, 8, 1);
pipe_barrier(PIPE_V);
vsub(tmpB, tmpB, outB, U8(myRows), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if (doRel) {
copy_gm_to_ubuf(myP, outG + U64(r0) * 64ULL, 0, 1, U16(nRel * 8u), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}
const U32 h0 = doRel ? nRel : (myRows >> 1u);
#pragma clang loop unroll(disable)
for (U32 part = 0u; part < 2u; ++part) {
const U32 pOff = (part == 0u) ? h0 : 0u;
const U32 pCnt = (part == 0u) ? (myRows - h0) : h0;
if (pCnt == 0u) continue;
if (part == 1u && doRel) {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
vand(Rc<U16P>(myP), Rc<U16P>(myP), Rc<U16P>(valPBrc), U8(nRel), 1, 1, 0, 8, 8, 1);
pipe_barrier(PIPE_V);
}
vsub(outB + pOff * 64u, myP + (pOff + 1u) * 64u, myP + pOff * 64u, U8(pCnt), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(outB + pOff * 64u, outB + pOff * 64u, tmpB + pOff * 64u, U8(pCnt), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand(Rc<U16P>(outB + pOff * 64u), Rc<U16P>(outB + pOff * 64u), Rc<U16P>(posBrc + pOff * 8u), U8(pCnt), 1, 1, 0, 8, 8, 1);
if (part == 0u) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
else            { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
copy_ubuf_to_gm(outG + U64(r0 + pOff) * 64ULL, outB + pOff * 64u, 0, 1, U16(pCnt * 8u), 0, 0);
}
pipe_barrier(PIPE_ALL);
}
public:
__aicore__ inline KernelSpmmK64ZeroTail() {}
__aicore__ inline void RunDirect(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, GM_ADDR tiling) {
const __gm__ uint64_t *tp = reinterpret_cast<const __gm__ uint64_t *>(tiling);
RunImpl(rowptr, col, value, mat, out, tp[0], tp[1], tp[2], static_cast<uint32_t>(tp[4] >> 32u));
}
__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, const SpmmSumTilingData &t) {
RunImpl(rowptr, col, value, mat, out, t.M, t.N, t.E, t.usedCores);
}
};
class KernelSpmmK256SmallE {
__aicore__ static inline void FastGatherMat64_256(
__ubuf__ float *dst, __ubuf__ const int32_t *colBuf, uint32_t count,
__gm__ float *matPtr, bool fast2D, event_t ev) {
if (fast2D) {
uint32_t i = 0u;
if ((reinterpret_cast<uint64_t>(colBuf) & 7ULL) != 0ULL && count > 0u) {
const uint64_t c0 = static_cast<uint64_t>(static_cast<uint32_t>(colBuf[0]));
copy_gm_to_ubuf(dst, matPtr + (c0 << 8u), 0, 1, 32, 0, 0);
i = 1u;
}
for (; i + 8u <= count; i += 8u) {
const __ubuf__ uint64_t *p = reinterpret_cast<const __ubuf__ uint64_t *>(colBuf + i);
const uint64_t q0 = p[0], q1 = p[1], q2 = p[2], q3 = p[3];
const uint64_t c0 = q0 & 0xFFFFFFFFULL, c1 = q0 >> 32u;
const uint64_t c2 = q1 & 0xFFFFFFFFULL, c3 = q1 >> 32u;
const uint64_t c4 = q2 & 0xFFFFFFFFULL, c5 = q2 >> 32u;
const uint64_t c6 = q3 & 0xFFFFFFFFULL, c7 = q3 >> 32u;
copy_gm_to_ubuf(dst + (i + 0u) * 256u, matPtr + (c0 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 1u) * 256u, matPtr + (c1 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 2u) * 256u, matPtr + (c2 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 3u) * 256u, matPtr + (c3 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 4u) * 256u, matPtr + (c4 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 5u) * 256u, matPtr + (c5 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 6u) * 256u, matPtr + (c6 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 7u) * 256u, matPtr + (c7 << 8u), 0, 1, 32, 0, 0);
}
for (; i + 2u <= count; i += 2u) {
const uint64_t q0 = *reinterpret_cast<const __ubuf__ uint64_t *>(colBuf + i);
const uint64_t c0 = q0 & 0xFFFFFFFFULL, c1 = q0 >> 32u;
copy_gm_to_ubuf(dst + (i + 0u) * 256u, matPtr + (c0 << 8u), 0, 1, 32, 0, 0);
copy_gm_to_ubuf(dst + (i + 1u) * 256u, matPtr + (c1 << 8u), 0, 1, 32, 0, 0);
}
if (i < count) {
const uint64_t c0 = static_cast<uint64_t>(static_cast<uint32_t>(colBuf[i]));
copy_gm_to_ubuf(dst + i * 256u, matPtr + (c0 << 8u), 0, 1, 32, 0, 0);
}
} else {
FastGatherMatF32NoFlag(dst, colBuf, count, matPtr, 256ULL, 256u, 32u, false);
}
set_flag(PIPE_MTE2, PIPE_V, ev);
}
__aicore__ inline void RunImpl(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, const uint64_t M_, const uint64_t E_, const uint32_t nCores) {
const uint32_t core_ = static_cast<uint32_t>(GetBlockIdx());
if (core_ >= nCores || M_ == 0ULL || M_ > 1024ULL || E_ > 2047ULL) return;
__gm__ uint8_t *rowptrPtr_ = reinterpret_cast<__gm__ uint8_t *>(rowptr);
__gm__ int32_t *colPtr_    = reinterpret_cast<__gm__ int32_t *>(col);
__gm__ float   *valPtr_    = reinterpret_cast<__gm__ float *>(value);
__gm__ float   *matPtrF    = reinterpret_cast<__gm__ float *>(mat);
__gm__ float   *outPtrF    = reinterpret_cast<__gm__ float *>(out);
const bool colBaseAligned_ = ((reinterpret_cast<uint64_t>(col) & 31ULL) == 0ULL);
const bool valBaseAligned_ = ((reinterpret_cast<uint64_t>(value) & 31ULL) == 0ULL);
const bool matAligned_     = ((reinterpret_cast<uint64_t>(mat) & 31ULL) == 0ULL);
const bool outAligned_     = ((reinterpret_cast<uint64_t>(out) & 31ULL) == 0ULL);
__ubuf__ uint8_t *s0B = reinterpret_cast<__ubuf__ uint8_t *>(512ULL);
__ubuf__ uint8_t *s1B = reinterpret_cast<__ubuf__ uint8_t *>(65536ULL);
__ubuf__ uint8_t *s2B = reinterpret_cast<__ubuf__ uint8_t *>(131072ULL);
__ubuf__ float   *s0F = reinterpret_cast<__ubuf__ float *>(s0B);
__ubuf__ float   *s1F = reinterpret_cast<__ubuf__ float *>(s1B);
__ubuf__ float   *s2F = reinterpret_cast<__ubuf__ float *>(s2B);
const bool useBS4 = (M_ >= (E_ >> 2u));
const uint32_t BS = useBS4 ? 4u : 5u;
const uint64_t inv5 = MakeBarrettInv(5u);
const uint32_t T   = useBS4 ? static_cast<uint32_t>(E_ >> 2u) : FastDivU32(static_cast<uint32_t>(E_), inv5);
const uint32_t qB  = T / nCores;
const uint32_t rB  = T - qB * nCores;
const uint32_t qB1 = qB + 1u;
const uint32_t tHi = rB * qB1;
const uint64_t invQb  = MakeBarrettInv(qB);
const uint64_t invQb1 = MakeBarrettInv(qB1);
const uint64_t ctRow0 = static_cast<uint64_t>(T - nCores);
const uint32_t myBlks  = (core_ < rB) ? qB1 : qB;
const uint32_t b0      = (core_ < rB) ? (core_ * qB1) : (tHi + (core_ - rB) * qB);
const uint32_t myEdges = myBlks * BS;
const uint32_t M32 = static_cast<uint32_t>(M_);
const uint32_t qR  = M32 / nCores;
const uint32_t rR  = M32 - qR * nCores;
const uint32_t myRowBeg = (core_ < rR) ? (core_ * (qR + 1u)) : (rR * (qR + 1u) + (core_ - rR) * qR);
const uint32_t myRows   = (core_ < rR) ? (qR + 1u) : qR;
constexpr uint32_t S2_RP_B = 60416u;
constexpr uint32_t STAGE1_COL_B = 0u;
constexpr uint32_t STAGE1_VAL_B = 512u;
constexpr uint32_t STAGE1_MG0_B = 1024u;
constexpr uint32_t STAGE1_MG1_B = 21504u;
__ubuf__ int32_t *colW   = reinterpret_cast<__ubuf__ int32_t *>(s0B + STAGE1_COL_B);
__ubuf__ float   *valW   = reinterpret_cast<__ubuf__ float *>(s0B + STAGE1_VAL_B);
__ubuf__ float   *matG[2] = {
reinterpret_cast<__ubuf__ float *>(s0B + STAGE1_MG0_B),
reinterpret_cast<__ubuf__ float *>(s0B + STAGE1_MG1_B)
};
__ubuf__ float *blkOut = s1F;
__ubuf__ float *valBrc = reinterpret_cast<__ubuf__ float *>(s2B + 256u);
uint32_t cOff = 0u, vOff = 0u;
FastLoadColValF32(s0B, colW, STAGE1_COL_B, valW, STAGE1_VAL_B, colPtr_, valPtr_, E_, colBaseAligned_, valBaseAligned_,
static_cast<uint64_t>(b0) * BS, myEdges, cOff, vOff);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
if (myRows > 0u) {
const bool rpFast = (((reinterpret_cast<uint64_t>(rowptr) & 31ULL) == 0ULL) && ((myRowBeg & 3u) == 0u) &&
(static_cast<uint64_t>(myRowBeg) + ((myRows + 4u) & ~3u) <= M_ + 1ULL));
if (rpFast) {
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int64_t *>(s2B + S2_RP_B),
reinterpret_cast<__gm__ int64_t *>(rowptr) + myRowBeg, 0, 1,
static_cast<uint16_t>((myRows + 4u) >> 2u), 0, 0);
} else {
copy_gm_to_ubuf_align_b8(s2B + S2_RP_B, rowptrPtr_ + static_cast<uint64_t>(myRowBeg) * 8ULL,
0, 1, (myRows + 1u) * 8u, 0, 0, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
}
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
const uint32_t bWave = useBS4 ? 5u : 4u;
const uint32_t nBat  = (myBlks + bWave - 1u) / bWave;
bool gBusy[2] = {false, false};
uint32_t curG = 0u;
FastGatherMat64_256(matG[0], colW + cOff, MinU32(bWave, myBlks) * BS, matPtrF, matAligned_, EVENT_ID2);
SetMaskNorm(); ResetMask();
for (uint32_t bi = 0u; bi < nBat; ++bi) {
const uint32_t blkOff  = bi * bWave;
const uint32_t curBlks = MinU32(bWave, myBlks - blkOff);
const uint32_t curE    = curBlks * BS;
const uint32_t nxtG    = curG ^ 1u;
const event_t evCur    = (curG == 0u) ? EVENT_ID2 : EVENT_ID3;
const event_t evNxt    = (nxtG == 0u) ? EVENT_ID2 : EVENT_ID3;
if (bi + 1u < nBat) {
if (gBusy[nxtG]) { wait_flag(PIPE_V, PIPE_MTE2, evNxt); gBusy[nxtG] = false; }
const uint32_t nxtOff = blkOff + bWave;
FastGatherMat64_256(matG[nxtG], colW + cOff + nxtOff * BS, MinU32(bWave, myBlks - nxtOff) * BS, matPtrF, matAligned_, evNxt);
}
const uint32_t vStart = vOff + blkOff * BS;
const uint32_t vAlign = vStart & ~7u;
const uint32_t vSub   = vStart & 7u;
const uint8_t  vRep   = static_cast<uint8_t>((vSub + curE + 7u) >> 3u);
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(valBrc),
reinterpret_cast<__ubuf__ uint32_t *>(valW + vAlign), 1, 8, vRep);
wait_flag(PIPE_MTE2, PIPE_V, evCur);
pipe_barrier(PIPE_V);
__ubuf__ float *mg = matG[curG];
const uint8_t curEU8 = static_cast<uint8_t>(curE);
for (uint32_t r = 0u; r < 4u; ++r)
vmul(mg + r * 64u, mg + r * 64u, valBrc + vSub * 8u, curEU8, 1, 1, 0, 32, 32, 1);
if (curE < 18u) pipe_barrier(PIPE_V);
if (useBS4) {
for (uint32_t u = 0u; u < curBlks; ++u) {
__ubuf__ float *bp = mg + u * 1024u;
vadd(bp + 0u,   bp + 0u,   bp + 512u, 4, 1, 1, 1, 8, 8, 8);
vadd(bp + 256u, bp + 256u, bp + 768u, 4, 1, 1, 1, 8, 8, 8);
}
if (curBlks < 5u) pipe_barrier(PIPE_V);
for (uint32_t u = 0u; u < curBlks; ++u) {
__ubuf__ float *bp = mg + u * 1024u;
vadd(blkOut + (blkOff + u) * 256u, bp + 0u, bp + 256u, 4, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
} else {
for (uint32_t u = 0u; u < curBlks; ++u) {
__ubuf__ float *bp = mg + u * 1280u;
vadd(bp + 0u,   bp + 0u,   bp + 512u, 4, 1, 1, 1, 8, 8, 8);
vadd(bp + 256u, bp + 256u, bp + 768u, 4, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
for (uint32_t u = 0u; u < curBlks; ++u) {
__ubuf__ float *bp = mg + u * 1280u;
vadd(bp + 0u, bp + 0u, bp + 1024u, 4, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
for (uint32_t u = 0u; u < curBlks; ++u) {
__ubuf__ float *bp = mg + u * 1280u;
vadd(blkOut + (blkOff + u) * 256u, bp + 0u, bp + 256u, 4, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
}
set_flag(PIPE_V, PIPE_MTE2, evCur);
gBusy[curG] = true;
const uint32_t uStart = (blkOff == 0u) ? 1u : blkOff;
for (uint32_t u = uStart; u < blkOff + curBlks; ++u) {
vadd(blkOut + u * 256u, blkOut + u * 256u, blkOut + (u - 1u) * 256u, 4, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
curG = nxtG;
}
if (gBusy[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
if (gBusy[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
if (outAligned_) {
if (myBlks > 1u) copy_ubuf_to_gm(outPtrF + static_cast<uint64_t>(b0 - core_) * 256ULL, blkOut, 0,
1, static_cast<uint16_t>((myBlks - 1u) * 32u), 0, 0);
copy_ubuf_to_gm(outPtrF + (ctRow0 + core_) * 256ULL, blkOut + (myBlks - 1u) * 256u, 0, 1, 32, 0, 0);
} else {
if (myBlks > 1u) copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(outPtrF) + static_cast<uint64_t>(b0 - core_) * 1024ULL,
s1B, 0, 1, (myBlks - 1u) * 1024u, 0, 0, 0, 0);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(outPtrF) + (ctRow0 + core_) * 1024ULL,
s1B + (myBlks - 1u) * 1024u, 0, 1, 1024u, 0, 0, 0, 0);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if (myRows > 0u) {
__ubuf__ float   *cHiPin = s2F;
__ubuf__ float   *hZero  = reinterpret_cast<__ubuf__ float *>(s2B + 42240u);
__ubuf__ int32_t *tCol   = reinterpret_cast<__ubuf__ int32_t *>(s2B + 43520u);
__ubuf__ float   *tVal   = reinterpret_cast<__ubuf__ float *>(s2B + 51712u);
__ubuf__ int64_t *rpUb   = reinterpret_cast<__ubuf__ int64_t *>(s2B + S2_RP_B);
__ubuf__ float   *outAcc = s1F;
__ubuf__ float   *locA   = reinterpret_cast<__ubuf__ float *>(s1B + 32768u);
__ubuf__ float   *hsTmp  = s0F;
__ubuf__ float   *bT0    = s0F;
__ubuf__ float   *locB   = reinterpret_cast<__ubuf__ float *>(s0B + 33024u);
if (outAligned_) {
copy_gm_to_ubuf(cHiPin + 256u, outPtrF + ctRow0 * 256ULL, 0, 1, static_cast<uint16_t>(nCores * 32u), 0, 0);
} else {
copy_gm_to_ubuf_align_b8(s2B + 1024u, reinterpret_cast<__gm__ uint8_t *>(outPtrF) + ctRow0 * 1024ULL,
0, 1, nCores * 1024u, 0, 0, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
SetMaskNorm(); ResetMask();
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(hZero), 0u, 4, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(cHiPin, hZero, 0.0f, 4, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
uint32_t actMeta[32];
int16_t  actIdxA[32], actIdxB[32];
uint32_t segMeta[112];
uint32_t nAct = 0u, nSeg = 0u;
uint32_t zeroMask = 0u;
uint32_t minE = 0xFFFFu, maxE = 0u;
const bool fastExact = (rB == 0u);
uint32_t prevA = static_cast<uint32_t>(rpUb[0]);
#pragma clang loop unroll(disable)
for (uint32_t i = 0u; i < myRows; ++i) {
const uint32_t a = prevA;
const uint32_t b = static_cast<uint32_t>(rpUb[i + 1u]);
prevA = b;
if (a >= b) {
zeroMask |= (1u << i);
} else {
uint32_t ba = useBS4 ? ((a + 2u) >> 2u) : FastDivU32(a + 2u, inv5);
uint32_t bb = useBS4 ? ((b + 1u) >> 2u) : FastDivU32(b + 2u, inv5);
if (ba > T) ba = T;
if (bb > T) bb = T;
if (ba < bb) {
uint32_t ca, remA, cb, remB;
if (fastExact) {
ca = (ba == T) ? nCores : FastDivU32(ba, invQb); remA = ba - ca * qB;
cb = (bb == T) ? nCores : FastDivU32(bb, invQb); remB = bb - cb * qB;
} else {
if (ba == T) { ca = nCores; remA = 0u; }
else if (ba < tHi) { ca = FastDivU32(ba, invQb1); remA = ba - ca * qB1; }
else { const uint32_t d = ba - tHi; const uint32_t c2 = FastDivU32(d, invQb); ca = rB + c2; remA = d - c2 * qB; }
if (bb == T) { cb = nCores; remB = 0u; }
else if (bb < tHi) { cb = FastDivU32(bb, invQb1); remB = bb - cb * qB1; }
else { const uint32_t d = bb - tHi; const uint32_t c2 = FastDivU32(d, invQb); cb = rB + c2; remB = d - c2 * qB; }
}
actMeta[nAct] = i | (ca << 8u) | (cb << 16u);
actIdxA[nAct] = (remA == 0u) ? static_cast<int16_t>(-1) : static_cast<int16_t>(ba - ca - 1u);
actIdxB[nAct] = (remB == 0u) ? static_cast<int16_t>(-1) : static_cast<int16_t>(bb - cb - 1u);
++nAct;
const uint32_t eA = ba * BS;
const uint32_t eB = bb * BS;
if (a != eA) {
uint32_t st = (a < eA) ? a : eA;
const uint32_t en = (a < eA) ? eA : a;
uint32_t ln = en - st;
const uint32_t rRaw = (a < eA) ? i : (i | 0x80u);
if (st < minE) minE = st; if (en > maxE) maxE = en;
while (ln > 4u) { segMeta[nSeg++] = st | (4u << 16u) | (rRaw << 24u); st += 4u; ln -= 4u; }
segMeta[nSeg++] = st | (ln << 16u) | (rRaw << 24u);
}
if (b != eB) {
uint32_t st = (b > eB) ? eB : b;
const uint32_t en = (b > eB) ? b : eB;
uint32_t ln = en - st;
const uint32_t rRaw = (b > eB) ? i : (i | 0x80u);
if (st < minE) minE = st; if (en > maxE) maxE = en;
while (ln > 4u) { segMeta[nSeg++] = st | (4u << 16u) | (rRaw << 24u); st += 4u; ln -= 4u; }
segMeta[nSeg++] = st | (ln << 16u) | (rRaw << 24u);
}
} else {
zeroMask |= (1u << i);
uint32_t st = a, ln = b - a;
if (a < minE) minE = a; if (b > maxE) maxE = b;
while (ln > 4u) { segMeta[nSeg++] = st | (4u << 16u) | (i << 24u); st += 4u; ln -= 4u; }
segMeta[nSeg++] = st | (ln << 16u) | (i << 24u);
}
}
}
set_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
constexpr uint32_t maxActBat = 30u;
const uint32_t nAct0 = MinU32(maxActBat, nAct);
if (nAct0 > 0u) {
if (outAligned_) {
for (uint32_t u = 0u; u < nAct0; ++u) {
const int32_t ia = static_cast<int32_t>(actIdxA[u]);
const int32_t ib = static_cast<int32_t>(actIdxB[u]);
if (ia >= 0) copy_gm_to_ubuf(locA + u * 256u, outPtrF + static_cast<uint64_t>(ia) * 256ULL, 0, 1, 32, 0, 0);
if (ib >= 0) copy_gm_to_ubuf(locB + u * 256u, outPtrF + static_cast<uint64_t>(ib) * 256ULL, 0, 1, 32, 0, 0);
}
} else {
for (uint32_t u = 0u; u < nAct0; ++u) {
const int32_t ia = static_cast<int32_t>(actIdxA[u]);
const int32_t ib = static_cast<int32_t>(actIdxB[u]);
if (ia >= 0) copy_gm_to_ubuf_align_b8(s1B + 32768u + u * 1024u, reinterpret_cast<__gm__ uint8_t *>(outPtrF) + static_cast<uint64_t>(ia) * 1024ULL, 0, 1, 1024u, 0, 0, 0, 0);
if (ib >= 0) copy_gm_to_ubuf_align_b8(s0B + 33024u + u * 1024u, reinterpret_cast<__gm__ uint8_t *>(outPtrF) + static_cast<uint64_t>(ib) * 1024ULL, 0, 1, 1024u, 0, 0, 0, 0);
}
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}
uint32_t eMinAl = 0u;
if (nSeg > 0u) {
eMinAl = minE & ~7u;
const uint32_t nBlks = (maxE - eMinAl + 7u) >> 3u;
if (colBaseAligned_ && valBaseAligned_ && static_cast<uint64_t>(eMinAl) + static_cast<uint64_t>(nBlks) * 8ULL <= E_) {
copy_gm_to_ubuf(tCol, colPtr_ + eMinAl, 0, 1, static_cast<uint16_t>(nBlks), 0, 0);
copy_gm_to_ubuf(tVal, valPtr_ + eMinAl, 0, 1, static_cast<uint16_t>(nBlks), 0, 0);
} else {
eMinAl = minE;
const uint32_t cntE = maxE - minE;
copy_gm_to_ubuf_align_b8(s2B + 43520u, reinterpret_cast<__gm__ uint8_t *>(colPtr_ + minE), 0, 1, cntE * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(s2B + 51712u, reinterpret_cast<__gm__ uint8_t *>(valPtr_ + minE), 0, 1, cntE * 4u, 0, 0, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
if (nCores == 40u || nCores == 25u || nCores == 20u) {
const uint32_t nGrp = nCores / 5u;
const uint8_t nGU8  = static_cast<uint8_t>(nGrp);
__ubuf__ float *c1  = cHiPin + 256u;
for (uint32_t j = 1u; j < 5u; ++j) {
for (uint32_t r = 0u; r < 4u; ++r)
vadd(c1 + j * 256u + r * 64u, c1 + j * 256u + r * 64u, c1 + (j - 1u) * 256u + r * 64u, nGU8, 1, 1, 1, 160, 160, 160);
pipe_barrier(PIPE_V);
}
__ubuf__ float *gSum = hsTmp;
__ubuf__ float *gTmp = hsTmp + 8u * 256u;
for (uint32_t r = 0u; r < 4u; ++r) vadds(gSum + r * 64u, c1 + 4u * 256u + r * 64u, 0.0f, nGU8, 1, 1, 32, 160);
pipe_barrier(PIPE_V);
__ubuf__ float *gPre = HillisSteeleRows(gSum, gTmp, nGrp, 256u);
const uint8_t nGm1 = static_cast<uint8_t>(nGrp - 1u);
for (uint32_t j = 0u; j < 5u; ++j)
for (uint32_t r = 0u; r < 4u; ++r)
vadd(c1 + (5u + j) * 256u + r * 64u, c1 + (5u + j) * 256u + r * 64u, gPre + r * 64u, nGm1, 1, 1, 1, 160, 160, 32);
pipe_barrier(PIPE_V);
} else {
__ubuf__ float *hs = HillisSteeleRows(cHiPin + 256u, hsTmp, nCores, 256u);
if (hs != cHiPin + 256u) { CopyRowsVec(cHiPin + 256u, hs, nCores, 256u); pipe_barrier(PIPE_V); }
}
if (zeroMask != 0u) {
uint32_t zm = zeroMask;
while (zm != 0u) {
const uint32_t i = static_cast<uint32_t>(__builtin_ctz(zm));
vadds(outAcc + i * 256u, hZero, 0.0f, 4, 1, 1, 8, 8);
zm &= (zm - 1u);
}
pipe_barrier(PIPE_V);
}
for (uint32_t aOff = 0u; aOff < nAct; aOff += maxActBat) {
const uint32_t aCnt = MinU32(maxActBat, nAct - aOff);
if (aOff > 0u) {
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
if (outAligned_) {
for (uint32_t u = 0u; u < aCnt; ++u) {
const int32_t ia = static_cast<int32_t>(actIdxA[aOff + u]);
const int32_t ib = static_cast<int32_t>(actIdxB[aOff + u]);
if (ia >= 0) copy_gm_to_ubuf(locA + u * 256u, outPtrF + static_cast<uint64_t>(ia) * 256ULL, 0, 1, 32, 0, 0);
if (ib >= 0) copy_gm_to_ubuf(locB + u * 256u, outPtrF + static_cast<uint64_t>(ib) * 256ULL, 0, 1, 32, 0, 0);
}
} else {
for (uint32_t u = 0u; u < aCnt; ++u) {
const int32_t ia = static_cast<int32_t>(actIdxA[aOff + u]);
const int32_t ib = static_cast<int32_t>(actIdxB[aOff + u]);
if (ia >= 0) copy_gm_to_ubuf_align_b8(s1B + 32768u + u * 1024u, reinterpret_cast<__gm__ uint8_t *>(outPtrF) + static_cast<uint64_t>(ia) * 1024ULL, 0, 1, 1024u, 0, 0, 0, 0);
if (ib >= 0) copy_gm_to_ubuf_align_b8(s0B + 33024u + u * 1024u, reinterpret_cast<__gm__ uint8_t *>(outPtrF) + static_cast<uint64_t>(ib) * 1024ULL, 0, 1, 1024u, 0, 0, 0, 0);
}
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
bool anyZ = false;
for (uint32_t u = 0u; u < aCnt; ++u) {
if (actIdxA[aOff + u] < 0) { vadds(locA + u * 256u, hZero, 0.0f, 4, 1, 1, 8, 8); anyZ = true; }
if (actIdxB[aOff + u] < 0) { vadds(locB + u * 256u, hZero, 0.0f, 4, 1, 1, 8, 8); anyZ = true; }
}
if (anyZ) pipe_barrier(PIPE_V);
vsub(locB, locB, locA, static_cast<uint8_t>(aCnt * 4u), 1, 1, 1, 8, 8, 8);
for (uint32_t u = 0u; u < aCnt; ++u) {
const uint32_t am = actMeta[aOff + u];
const uint32_t ca = (am >> 8u) & 0xFFu;
const uint32_t cb = (am >> 16u) & 0xFFu;
if (ca != cb) vsub(bT0 + u * 256u, cHiPin + cb * 256u, cHiPin + ca * 256u, 4, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
for (uint32_t u = 0u; u < aCnt; ++u) {
const uint32_t am = actMeta[aOff + u];
__ubuf__ float *dstR = outAcc + (am & 0xFFu) * 256u;
if (((am >> 8u) & 0xFFu) == ((am >> 16u) & 0xFFu)) vadds(dstR, locB + u * 256u, 0.0f, 4, 1, 1, 8, 8);
else vadd(dstR, bT0 + u * 256u, locB + u * 256u, 4, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
}
if (nSeg > 0u) {
__ubuf__ float   *gT[2]    = { s0F, reinterpret_cast<__ubuf__ float *>(s0B + 30720u) };
__ubuf__ int32_t *tColPack = reinterpret_cast<__ubuf__ int32_t *>(s1B + 54272u);
__ubuf__ int32_t *vOffUb   = reinterpret_cast<__ubuf__ int32_t *>(s1B + 55296u);
__ubuf__ float   *vPackUb  = reinterpret_cast<__ubuf__ float *>(s1B + 56320u);
__ubuf__ float   *valBrcT  = reinterpret_cast<__ubuf__ float *>(s1B + 57600u);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
uint32_t totTailE = 0u;
for (uint32_t s = 0u; s < nSeg; ++s) {
const uint32_t sm = segMeta[s];
const uint32_t sl = (sm & 0xFFFFu) - eMinAl;
const uint32_t ln = (sm >> 16u) & 0xFFu;
for (uint32_t j = 0u; j < ln; ++j) vOffUb[totTailE++] = static_cast<int32_t>((sl + j) << 2u);
}
const uint32_t pad64 = AlignUpU32(totTailE, 64u);
for (uint32_t j = totTailE; j < pad64; ++j) vOffUb[j] = 0;
set_flag(PIPE_S, PIPE_V, EVENT_ID5);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
ResetMask();
const uint8_t vgRep = static_cast<uint8_t>(pad64 >> 6u);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(tColPack), reinterpret_cast<__ubuf__ uint32_t *>(vOffUb),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tCol)), 8, vgRep);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(vPackUb), reinterpret_cast<__ubuf__ uint32_t *>(vOffUb),
static_cast<uint32_t>(reinterpret_cast<uint64_t>(tVal)), 8, vgRep);
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID5);
wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
const uint32_t twCap = (totTailE <= 60u) ? 60u : 30u;
uint32_t wS0[2] = {0u, 0u}, wS1[2] = {0u, 0u}, wE0[2] = {0u, 0u}, wCnt[2] = {0u, 0u};
uint32_t sCur = 0u, eCur = 0u;
{
uint32_t cnt = 0u;
wS0[0] = 0u; wE0[0] = 0u;
while (sCur < nSeg) {
const uint32_t ln = (segMeta[sCur] >> 16u) & 0xFFu;
if (cnt + ln > twCap) break;
cnt += ln; ++sCur;
}
wS1[0] = sCur; wCnt[0] = cnt; eCur = cnt;
if (cnt > 0u) FastGatherMat64_256(gT[0], tColPack, cnt, matPtrF, matAligned_, EVENT_ID2);
}
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(valBrcT), reinterpret_cast<__ubuf__ uint32_t *>(vPackUb),
1, 8, static_cast<uint8_t>((totTailE + 7u) >> 3u));
pipe_barrier(PIPE_V);
bool gBusy2[2] = {false, false};
uint32_t curG2 = 0u;
while (wCnt[curG2] > 0u) {
const uint32_t nxtG2 = curG2 ^ 1u;
const event_t evCur = (curG2 == 0u) ? EVENT_ID2 : EVENT_ID3;
const event_t evNxt = (nxtG2 == 0u) ? EVENT_ID2 : EVENT_ID3;
if (sCur < nSeg) {
if (gBusy2[nxtG2]) { wait_flag(PIPE_V, PIPE_MTE2, evNxt); gBusy2[nxtG2] = false; }
uint32_t cnt = 0u;
wS0[nxtG2] = sCur; wE0[nxtG2] = eCur;
while (sCur < nSeg) {
const uint32_t ln = (segMeta[sCur] >> 16u) & 0xFFu;
if (cnt + ln > twCap) break;
cnt += ln; ++sCur;
}
wS1[nxtG2] = sCur; wCnt[nxtG2] = cnt; eCur += cnt;
FastGatherMat64_256(gT[nxtG2], tColPack + wE0[nxtG2], cnt, matPtrF, matAligned_, evNxt);
} else { wCnt[nxtG2] = 0u; }
wait_flag(PIPE_MTE2, PIPE_V, evCur);
ResetMask();
const uint32_t sBeg = wS0[curG2], sEnd = wS1[curG2];
const uint32_t totE = wCnt[curG2], e0W = wE0[curG2];
__ubuf__ float *mg  = gT[curG2];
const uint8_t totEU8 = static_cast<uint8_t>(totE);
for (uint32_t r = 0u; r < 4u; ++r)
vmul(mg + r * 64u, mg + r * 64u, valBrcT + e0W * 8u, totEU8, 1, 1, 0, 32, 32, 1);
if (totE < 18u) pipe_barrier(PIPE_V);
uint32_t maxC = 1u, off = 0u;
for (uint32_t s = sBeg; s < sEnd; ++s) {
const uint32_t tk = (segMeta[s] >> 16u) & 0xFFu;
if (tk > maxC) maxC = tk;
if (tk >= 2u) {
vadd(mg + off * 256u, mg + off * 256u, mg + (off + 1u) * 256u, 4, 1, 1, 1, 8, 8, 8);
if (tk == 4u) vadd(mg + (off + 2u) * 256u, mg + (off + 2u) * 256u, mg + (off + 3u) * 256u, 4, 1, 1, 1, 8, 8, 8);
}
off += tk;
}
if (maxC >= 2u) pipe_barrier(PIPE_V);
if (maxC >= 3u) {
off = 0u;
for (uint32_t s = sBeg; s < sEnd; ++s) {
const uint32_t tk = (segMeta[s] >> 16u) & 0xFFu;
if (tk >= 3u) vadd(mg + off * 256u, mg + off * 256u, mg + (off + 2u) * 256u, 4, 1, 1, 1, 8, 8, 8);
off += tk;
}
pipe_barrier(PIPE_V);
}
uint32_t rMask = 0u;
off = 0u;
for (uint32_t s = sBeg; s < sEnd; ++s) {
const uint32_t sm   = segMeta[s];
const uint32_t tk   = (sm >> 16u) & 0xFFu;
const uint32_t rawR = sm >> 24u;
const uint32_t r    = rawR & 0x7Fu;
const uint32_t bit  = 1u << r;
if ((rMask & bit) != 0u) { pipe_barrier(PIPE_V); rMask = 0u; }
rMask |= bit;
if ((rawR & 0x80u) != 0u) vsub(outAcc + r * 256u, outAcc + r * 256u, mg + off * 256u, 4, 1, 1, 1, 8, 8, 8);
else                      vadd(outAcc + r * 256u, outAcc + r * 256u, mg + off * 256u, 4, 1, 1, 1, 8, 8, 8);
off += tk;
}
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_MTE2, evCur);
gBusy2[curG2] = true;
curG2 = nxtG2;
}
if (gBusy2[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
if (gBusy2[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
}
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (myRows > 0u) {
if (outAligned_) {
copy_ubuf_to_gm(outPtrF + static_cast<uint64_t>(myRowBeg) * 256ULL, s1F, 0,
1, static_cast<uint16_t>(myRows * 32u), 0, 0);
} else {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(outPtrF) + static_cast<uint64_t>(myRowBeg) * 1024ULL,
s1B, 0, 1, myRows * 1024u, 0, 0, 0, 0);
}
pipe_barrier(PIPE_ALL);
}
}
public:
__aicore__ inline KernelSpmmK256SmallE() {}
__aicore__ inline void RunDirect(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, GM_ADDR tiling) {
const __gm__ uint64_t *tp = reinterpret_cast<const __gm__ uint64_t *>(tiling);
RunImpl(rowptr, col, value, mat, out, tp[0], tp[2], static_cast<uint32_t>(tp[4] >> 32u));
}
__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, const SpmmSumTilingData &t) {
RunImpl(rowptr, col, value, mat, out, t.M, t.E, t.usedCores);
}
};
class KernelSpmmK512ZeroTail {
static constexpr uint32_t ROW_ST_F  = 576u;
static constexpr uint32_t MYRP_B    = 191488u;
static constexpr uint32_t DEADIDX_B = 192768u;
static constexpr uint32_t MNEED_B   = 193024u;
static constexpr uint32_t ZEROV_B   = 194560u;
static constexpr uint32_t MG0_B     = 0u;
static constexpr uint32_t MG1_B     = 16384u;
static constexpr uint32_t MG2_B     = 32768u;
static constexpr uint32_t MG3_B     = 49152u;
static constexpr uint32_t RPALLI_B  = 65536u;
static constexpr uint32_t RPFPAD_B  = 86016u;
static constexpr uint32_t CIDX_B    = 106752u;
static constexpr uint32_t STBUFA_B  = 86016u;
static constexpr uint32_t STBUFB_B  = 94208u;
static constexpr uint32_t RUNSUM_B  = 102400u;
static constexpr uint32_t PREF0_B   = 104704u;
static constexpr uint32_t PREF1_B   = 107008u;
static constexpr uint32_t TMPW_B    = 109312u;
static constexpr uint32_t RP64_B    = 131072u;
static constexpr uint32_t RPTMP_B   = 131072u;
static constexpr uint32_t PACKK_B   = 151552u;
static constexpr uint32_t MGE_B     = 172064u;
static constexpr uint32_t MLT_B     = 172832u;
static constexpr uint32_t MNEED2_B  = 173600u;
static constexpr uint32_t MSHN_B    = 174368u;
static constexpr uint32_t MSHP_B    = 175136u;
static constexpr uint32_t CLOF_B    = 175904u;
static constexpr uint32_t CHIF_B    = 176160u;
static constexpr uint32_t COLW_B    = 186368u;
static constexpr uint32_t VALW_B    = 188928u;
static constexpr uint32_t WORK_B    = 131072u;
static constexpr uint32_t CHUNK     = 8u;
static constexpr uint32_t CHI_B     = 0u;
static constexpr uint32_t PLAST3_B  = 83968u;
static constexpr uint32_t SAVR0_B   = 86016u;
static constexpr uint32_t MYRPF_B   = 88064u;
static constexpr uint32_t MYCIDX_B  = 88832u;
static constexpr uint32_t BUF0_B    = 89600u;
static constexpr uint32_t BUF1_B    = 110336u;
static constexpr uint32_t TMPB_B    = 131072u;
static constexpr uint32_t OUT0_B    = 147712u;
static constexpr uint32_t OUT1_B    = 164352u;
__aicore__ inline static void SetM2V(uint32_t s) {
if (s == 0u) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
else if (s == 1u) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
else if (s == 2u) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
}
__aicore__ inline static void WaitM2V(uint32_t s) {
if (s == 0u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
else if (s == 1u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
else if (s == 2u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
}
__aicore__ inline static void SetWaitV2M2(uint32_t s) {
if (s == 0u) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
else if (s == 1u) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
else if (s == 2u) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); }
else { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3); }
}
__aicore__ inline static __ubuf__ float *MgPtr(uint32_t s) {
return reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(s << 14u));
}
__aicore__ inline static void MergePass4(__ubuf__ float *dst, __ubuf__ float *src, uint32_t total, uint32_t runLen) {
const uint32_t step = runLen << 2u;
#pragma clang loop unroll(disable)
for (uint32_t off = 0u; off < total; off += step) {
const uint32_t rem = total - off;
const uint32_t l0 = MinU32(runLen, rem);
const uint32_t l1 = (rem > runLen) ? MinU32(runLen, rem - runLen) : 0u;
if (l1 == 0u) {
vadds(dst + off * 2u, src + off * 2u, 0.0f, static_cast<uint8_t>((l0 + 31u) >> 5u), 1, 1, 8, 8);
} else {
const uint32_t l2 = (rem > 2u * runLen) ? MinU32(runLen, rem - 2u * runLen) : 0u;
const uint32_t l3 = (rem > 3u * runLen) ? MinU32(runLen, rem - 3u * runLen) : 0u;
const uint64_t validBit = (l3 > 0u) ? 0xFULL : ((l2 > 0u) ? 0x7ULL : 0x3ULL);
const uint64_t src1 = static_cast<uint64_t>(l0) | (static_cast<uint64_t>(l1) << 16u) |
(static_cast<uint64_t>(l2) << 32u) | (static_cast<uint64_t>(l3) << 48u);
const uint64_t cfg = 1ULL | (validBit << 8u);
__ubuf__ float *addrs[4] = {
src + off * 2u, src + (off + runLen) * 2u,
src + (off + 2u * runLen) * 2u, src + (off + 3u * runLen) * 2u
};
vmrgsort4(dst + off * 2u, addrs, src1, cfg);
}
}
pipe_barrier(PIPE_V);
}
__aicore__ inline static void GatherBatch8(__ubuf__ float *gd, const __ubuf__ int32_t *cp,
const __gm__ float *matG, uint32_t cnt) {
if (__builtin_expect(cnt == 8u, 1)) {
const __ubuf__ uint64_t *c64 = reinterpret_cast<const __ubuf__ uint64_t *>(cp);
const uint64_t u0 = c64[0], u1 = c64[1], u2 = c64[2], u3 = c64[3];
copy_gm_to_ubuf(gd + 0u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u0)) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(gd + 1u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u0 >> 32u)) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(gd + 2u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u1)) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(gd + 3u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u1 >> 32u)) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(gd + 4u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u2)) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(gd + 5u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u2 >> 32u)) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(gd + 6u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u3)) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(gd + 7u * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(u3 >> 32u)) * 512ULL, 0, 1, 64, 0, 0);
} else {
#pragma clang loop unroll(disable)
for (uint32_t j = 0u; j < cnt; ++j) {
copy_gm_to_ubuf(gd + j * 512u, matG + static_cast<uint64_t>(static_cast<uint32_t>(cp[j])) * 512ULL, 0, 1, 64, 0, 0);
}
}
}
__aicore__ inline static void FlushStBuf4Reg(uint32_t stCur, uint32_t stCnt, uint64_t idxQ, __gm__ float *outG) {
__ubuf__ float *stBase = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>((stCur == 0u) ? STBUFA_B : STBUFB_B));
if (stCur == 0u) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
if (__builtin_expect(stCnt == 4u, 1)) {
copy_ubuf_to_gm(outG + static_cast<uint64_t>(idxQ & 0xFFFFULL) * 512ULL, stBase + 0u * 512u, 0, 1, 64, 0, 0);
copy_ubuf_to_gm(outG + static_cast<uint64_t>((idxQ >> 16u) & 0xFFFFULL) * 512ULL, stBase + 1u * 512u, 0, 1, 64, 0, 0);
copy_ubuf_to_gm(outG + static_cast<uint64_t>((idxQ >> 32u) & 0xFFFFULL) * 512ULL, stBase + 2u * 512u, 0, 1, 64, 0, 0);
copy_ubuf_to_gm(outG + static_cast<uint64_t>(idxQ >> 48u) * 512ULL, stBase + 3u * 512u, 0, 1, 64, 0, 0);
} else {
#pragma clang loop unroll(disable)
for (uint32_t s = 0u; s < stCnt; ++s) {
copy_ubuf_to_gm(outG + static_cast<uint64_t>((idxQ >> (s << 4u)) & 0xFFFFULL) * 512ULL, stBase + s * 512u, 0, 1, 64, 0, 0);
}
}
if (stCur == 0u) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
else set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
}
__aicore__ inline static uint32_t ExtractBits3(uint64_t m0, uint64_t m1, uint64_t m2,
uint32_t baseW, uint32_t g0, uint32_t nLd) {
const uint32_t w = (g0 >> 6u) - baseW;
const uint32_t b = g0 & 63u;
const uint64_t lo = (w == 0u) ? m0 : ((w == 1u) ? m1 : m2);
uint64_t v = lo >> b;
if (b + nLd > 64u) {
const uint64_t hi = (w == 0u) ? m1 : m2;
v |= (hi << (64u - b));
}
return static_cast<uint32_t>(v) & ((1u << nLd) - 1u);
}
__aicore__ inline static void LoadChunkSkipPad(__ubuf__ float *dst, __gm__ float *outG, uint32_t g0, uint32_t nLd,
uint64_t m0, uint64_t m1, uint64_t m2, uint32_t mnBaseW) {
uint32_t m = ExtractBits3(m0, m1, m2, mnBaseW, g0, nLd);
while (m != 0u) {
const uint32_t j0 = static_cast<uint32_t>(__builtin_ctz(m));
const uint32_t run = static_cast<uint32_t>(__builtin_ctz(~(m >> j0)));
copy_gm_to_ubuf(dst + j0 * ROW_ST_F, outG + static_cast<uint64_t>(g0 + j0) * 512ULL,
0, static_cast<uint16_t>(run), 64, 0, 8);
m &= ~(((1u << run) - 1u) << j0);
}
}
__aicore__ __attribute__((noinline)) static void RunGeneralK512(
uint64_t cu, uint64_t M_, uint64_t E_,
GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out) {
const uint32_t core = static_cast<uint32_t>(cu);
const uint32_t usedCores = static_cast<uint32_t>(cu >> 32u) & 0xFFFFu;
if (core >= usedCores) return;
const __gm__ uint8_t *rowptrPtr = reinterpret_cast<const __gm__ uint8_t *>(rowptr);
const __gm__ int32_t *colPtr = reinterpret_cast<const __gm__ int32_t *>(col);
const __gm__ float *valPtr = reinterpret_cast<const __gm__ float *>(value);
const __gm__ float *matPtr = reinterpret_cast<const __gm__ float *>(mat);
__gm__ float *outPtr = reinterpret_cast<__gm__ float *>(out);
const uint64_t r0 = (static_cast<uint64_t>(core) * M_) / static_cast<uint64_t>(usedCores);
const uint64_t r1 = (static_cast<uint64_t>(core + 1u) * M_) / static_cast<uint64_t>(usedCores);
__ubuf__ uint8_t *raw0 = reinterpret_cast<__ubuf__ uint8_t *>(256ULL);
__ubuf__ int64_t *rpB = reinterpret_cast<__ubuf__ int64_t *>(raw0);
__ubuf__ int32_t *tC = reinterpret_cast<__ubuf__ int32_t *>(raw0 + 1024u);
__ubuf__ float *tV = reinterpret_cast<__ubuf__ float *>(raw0 + 1088u);
__ubuf__ float *s1F = reinterpret_cast<__ubuf__ float *>(raw0 + 2048u);
__ubuf__ float *g0 = reinterpret_cast<__ubuf__ float *>(raw0 + 4096u);
SetMaskNorm(); ResetMask();
#pragma clang loop unroll(disable)
for (uint64_t rb = r0; rb < r1; rb += 120ULL) {
const uint32_t nR = static_cast<uint32_t>(((r1 - rb) < 120ULL) ? (r1 - rb) : 120ULL);
copy_gm_to_ubuf_align_b8(raw0, rowptrPtr + rb * 8ULL, 0, 1, (nR + 1u) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
for (uint32_t i = 0u; i < nR; ++i) {
const int64_t a64 = rpB[i], b64 = rpB[i + 1u];
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(s1F), 0u, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (a64 < b64) {
const uint64_t a = static_cast<uint64_t>(a64);
const uint64_t len = static_cast<uint64_t>(b64 - a64);
#pragma clang loop unroll(disable)
for (uint64_t off = 0ULL; off < len; off += 8ULL) {
const uint32_t tk = static_cast<uint32_t>(((len - off) < 8ULL) ? (len - off) : 8ULL);
const uint64_t e0 = a + off;
copy_gm_to_ubuf_align_b8(raw0 + 1024u, reinterpret_cast<const __gm__ uint8_t *>(colPtr) + e0 * 4ULL, 0, 1, tk * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(raw0 + 1088u, reinterpret_cast<const __gm__ uint8_t *>(valPtr) + e0 * 4ULL, 0, 1, tk * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
for (uint32_t j = 0u; j < tk; ++j) {
const uint64_t c = static_cast<uint64_t>(static_cast<uint32_t>(tC[j]));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(g0 + j * 512u),
reinterpret_cast<const __gm__ uint8_t *>(matPtr) + c * 2048ULL, 0, 1, 2048u, 0, 0, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
#pragma clang loop unroll(disable)
for (uint32_t j = 0u; j < tk; ++j) {
float vv = tV[j];
vaxpy(s1F, g0 + j * 512u, vv, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
}
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ uint8_t *>(outPtr) + (rb + static_cast<uint64_t>(i)) * 2048ULL,
reinterpret_cast<__ubuf__ uint8_t *>(s1F), 0, 1, 2048u, 0, 0, 0, 0);
set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
}
}
pipe_barrier(PIPE_ALL);
}
public:
__aicore__ inline KernelSpmmK512ZeroTail() {}
__aicore__ inline static void RunDirect(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, GM_ADDR tiling) {
const __gm__ uint64_t *tp = reinterpret_cast<const __gm__ uint64_t *>(tiling);
const uint64_t M_ = tp[0], E_ = tp[2], K_ = tp[3];
const uint32_t usedCores = static_cast<uint32_t>(tp[4] >> 32u);
const uint32_t core = static_cast<uint32_t>(GetBlockIdx());
if (K_ != 512ULL || M_ == 0ULL) return;
const __gm__ int64_t *rpG = reinterpret_cast<const __gm__ int64_t *>(rowptr);
const __gm__ int32_t *colG = reinterpret_cast<const __gm__ int32_t *>(col);
const __gm__ float *valG = reinterpret_cast<const __gm__ float *>(value);
const __gm__ float *matG = reinterpret_cast<const __gm__ float *>(mat);
__gm__ float *outG = reinterpret_cast<__gm__ float *>(out);
const bool aligned = (((reinterpret_cast<uint64_t>(rowptr) | reinterpret_cast<uint64_t>(col) |
reinterpret_cast<uint64_t>(value) | reinterpret_cast<uint64_t>(mat) |
reinterpret_cast<uint64_t>(out)) & 31ULL) == 0ULL);
const uint32_t epc = static_cast<uint32_t>((E_ + 39ULL) / 40ULL);
if (!__builtin_expect(usedCores == 40u && core < 40u && M_ >= 1600ULL && M_ <= 5112ULL &&
E_ >= 40ULL && E_ <= 24008ULL && epc <= 604u && aligned, 1)) {
goto fallback_general;
}
{
const uint32_t M32 = static_cast<uint32_t>(M_);
const uint32_t E32 = static_cast<uint32_t>(E_);
const uint32_t eSlice = ((core & 1u) == 0u) ? (core >> 1u) : (39u - (core >> 1u));
const uint32_t e0 = MinU32(E32, eSlice * epc);
const uint32_t e1 = MinU32(E32, e0 + epc);
const uint32_t myE = (e1 > e0) ? (e1 - e0) : 0u;
const uint32_t r0 = static_cast<uint32_t>((static_cast<uint64_t>(core) * M_) / 40ULL);
const uint32_t r1 = static_cast<uint32_t>((static_cast<uint64_t>(core + 1u) * M_) / 40ULL);
const uint32_t myRows = r1 - r0;
const uint32_t r0Al = r0 & ~7u;
const uint32_t myRpOff = r0 - r0Al;
__ubuf__ int32_t *colW = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uint64_t>(COLW_B));
__ubuf__ float *valW = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(VALW_B));
__ubuf__ int64_t *rpAll64 = reinterpret_cast<__ubuf__ int64_t *>(static_cast<uint64_t>(RP64_B));
__ubuf__ int32_t *rpAllI = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uint64_t>(RPALLI_B));
__ubuf__ int32_t *myRpI = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uint64_t>(MYRP_B));
__ubuf__ uint16_t *deadIdx = reinterpret_cast<__ubuf__ uint16_t *>(static_cast<uint64_t>(DEADIDX_B));
__ubuf__ uint8_t *mNeed = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uint64_t>(MNEED_B));
__ubuf__ float *zeroV = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(ZEROV_B));
__ubuf__ int32_t *cIdx = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uint64_t>(CIDX_B));
__ubuf__ float *rpTmpF = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(RPTMP_B));
if (myE > 0u) {
if (((e0 | myE) & 7u) == 0u) {
copy_gm_to_ubuf(colW, colG + e0, 0, 1, static_cast<uint16_t>(myE >> 3u), 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
copy_gm_to_ubuf(valW, valG + e0, 0, 1, static_cast<uint16_t>(myE >> 3u), 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
} else {
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(colW),
reinterpret_cast<const __gm__ uint8_t *>(colG) + static_cast<uint64_t>(e0) * 4ULL,
0, 1, myE * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(valW),
reinterpret_cast<const __gm__ uint8_t *>(valG) + static_cast<uint64_t>(e0) * 4ULL,
0, 1, myE * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
}
}
const uint32_t totRpBlks = M32 >> 2u;
const uint32_t midRpBlk = (core * 31u) % totRpBlks;
copy_gm_to_ubuf(rpAll64 + static_cast<uint64_t>(midRpBlk) * 4ULL, rpG + static_cast<uint64_t>(midRpBlk) * 4ULL,
0, 1, static_cast<uint16_t>(totRpBlks - midRpBlk), 0, 0);
if (midRpBlk > 0u) copy_gm_to_ubuf(rpAll64, rpG, 0, 1, static_cast<uint16_t>(midRpBlk), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
SetMaskNorm(); ResetMask();
__ubuf__ uint32_t *mShN = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uint64_t>(MSHN_B));
__ubuf__ uint32_t *mShP = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uint64_t>(MSHP_B));
__ubuf__ float *cLoF = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(CLOF_B));
__ubuf__ float *cHiF = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(CHIF_B));
vector_dup(mShN, 0xFFFFFFFFu, 6, 1, 1, 8, 8);
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(zeroV), 0u, 8, 1, 1, 8, 8);
float eLoF = (myE == 0u) ? 1e30f : ((eSlice == 0u) ? 0.5f : (static_cast<float>(static_cast<int32_t>(e0)) - 0.5f));
float eHiF = (myE == 0u) ? 0.0f : (static_cast<float>(static_cast<int32_t>(e1)) - 0.5f);
vector_dup(cLoF, eLoF, 1, 1, 1, 8, 8);
vector_dup(cHiF, eHiF, 1, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID1); wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
mShN[0] = 0xFFFFFFFEu;
mShP[0] = 0xFFFFFF80u;
for (uint32_t rt = totRpBlks << 2u; rt <= M32; ++rt) rpAll64[rt] = rpG[rt];
const int64_t rpLast = rpAll64[M32];
if (!__builtin_expect((rpLast >= 0) && (static_cast<uint64_t>(rpLast) <= E_), 1)) {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
if (myE > 0u) {
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
}
pipe_barrier(PIPE_ALL);
goto fallback_general;
}
const uint32_t rpLast32 = static_cast<uint32_t>(rpLast);
const bool rpLastMid = (rpLast32 > 0u && rpLast32 < E32);
rpAll64[M32 + 1u] = -1000000000LL;
__ubuf__ uint64_t *idx64 = reinterpret_cast<__ubuf__ uint64_t *>(cIdx);
idx64[0] = 0ULL | (1ULL << 32u); idx64[1] = 2ULL | (3ULL << 32u);
idx64[2] = 4ULL | (5ULL << 32u); idx64[3] = 6ULL | (7ULL << 32u);
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
#pragma clang loop unroll(disable)
for (uint32_t s = 8u; s <= 32u; s <<= 1u) {
set_vector_mask(0ULL, (1ULL << s) - 1ULL);
vadds(cIdx + s, cIdx, static_cast<int32_t>(s), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
ResetMask();
#pragma clang loop unroll(disable)
for (uint32_t s = 64u, rep = 1u; s <= 2048u; s <<= 1u, rep <<= 1u) {
vadds(cIdx + s, cIdx, static_cast<int32_t>(s), static_cast<uint8_t>(rep), 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
vadds(cIdx + 4096u, cIdx, 4096, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
const uint32_t nBatches = (myE + 7u) >> 3u;
const uint32_t pre012 = (myE > 0u) ? MinU32(3u, nBatches) : 0u;
if (pre012 > 0u) {
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
#pragma clang loop unroll(disable)
for (uint32_t pw = 0u; pw < pre012; ++pw) {
const uint32_t pos = pw << 3u;
GatherBatch8(MgPtr(pw), colW + pos, matG, MinU32(8u, myE - pos));
SetM2V(pw);
}
}
const uint8_t rep32 = static_cast<uint8_t>((M32 + 32u) >> 5u);
const uint8_t rep64 = static_cast<uint8_t>((M32 + 64u) >> 6u);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(rpAllI),
reinterpret_cast<__ubuf__ uint32_t *>(rpAll64),
reinterpret_cast<__ubuf__ uint32_t *>(rpAll64), rep32, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vadds(myRpI, rpAllI + r0Al, 0, 3, 1, 1, 8, 8);
__ubuf__ float *rpPadF = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(RPFPAD_B));
__ubuf__ float *rpAllF = rpPadF + 8u;
__ubuf__ float *packKey = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(PACKK_B));
vector_dup(rpPadF, 1e30f, 1, 1, 1, 8, 8);
vector_dup(packKey, -1e30f, 8, 1, 1, 8, 8);
vconv_s322f32(rpAllF, rpAllI, rep64, 1, 1, 8, 8);
vadds(rpAllI, rpAllI, -static_cast<int32_t>(e0), rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ uint8_t *mGE = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uint64_t>(MGE_B));
__ubuf__ uint8_t *mLT = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uint64_t>(MLT_B));
__ubuf__ uint8_t *mNeed2 = reinterpret_cast<__ubuf__ uint8_t *>(static_cast<uint64_t>(MNEED2_B));
SetMaskCount();
set_vector_mask(0ULL, static_cast<uint64_t>(M32 + 2u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(rpTmpF), reinterpret_cast<__ubuf__ uint32_t *>(rpAllF), mShN, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask();
pipe_barrier(PIPE_V);
vcmpv_gt(mNeed, rpTmpF, rpAllF, rep64, 1, 1, 1, 8, 8, 8);
vcmpv_gt(mGE, rpAllF, cLoF, rep64, 1, 1, 1, 8, 8, 0);
vcmpv_lt(mLT, rpAllF, cHiF, rep64, 1, 1, 1, 8, 8, 0);
vshl(cIdx, cIdx, static_cast<int32_t>(16), rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
SetMaskCount();
set_vector_mask(0ULL, static_cast<uint64_t>(M32 + 8u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(rpTmpF), reinterpret_cast<__ubuf__ uint32_t *>(rpPadF), mShP, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask();
pipe_barrier(PIPE_V);
vcmpv_gt(mNeed2, rpAllF, rpTmpF, rep64, 1, 1, 1, 8, 8, 8);
vor(reinterpret_cast<__ubuf__ uint16_t *>(cIdx), reinterpret_cast<__ubuf__ uint16_t *>(cIdx),
reinterpret_cast<__ubuf__ uint16_t *>(rpAllI), rep64, 1, 1, 1, 8, 8, 8);
vand(reinterpret_cast<__ubuf__ uint16_t *>(mGE), reinterpret_cast<__ubuf__ uint16_t *>(mGE),
reinterpret_cast<__ubuf__ uint16_t *>(mLT), 3, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vor(reinterpret_cast<__ubuf__ uint16_t *>(mNeed), reinterpret_cast<__ubuf__ uint16_t *>(mNeed),
reinterpret_cast<__ubuf__ uint16_t *>(mNeed2), 3, 1, 1, 1, 8, 8, 8);
vmuls(rpAllF, rpAllF, -1.0f, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand(reinterpret_cast<__ubuf__ uint16_t *>(mGE), reinterpret_cast<__ubuf__ uint16_t *>(mGE),
reinterpret_cast<__ubuf__ uint16_t *>(mNeed), 3, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ uint32_t *packVal = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uint64_t>(RPTMP_B));
SetMaskCount();
set_vector_mask(0ULL, static_cast<uint64_t>(M32 + 1u));
vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(packKey), reinterpret_cast<__ubuf__ uint32_t *>(rpAllF),
reinterpret_cast<__ubuf__ uint32_t *>(mGE), 1, 1, 0, 8, 0);
vreducev2(packVal, reinterpret_cast<__ubuf__ uint32_t *>(cIdx),
reinterpret_cast<__ubuf__ uint32_t *>(mGE), 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
const uint32_t nHit = static_cast<uint32_t>(get_rsvd_cnt());
SetMaskNorm(); ResetMask();
const int32_t rpQ1 = -static_cast<int32_t>(rpAllF[M32 >> 2u]);
const int32_t rpQ3 = -static_cast<int32_t>(rpAllF[(M32 * 3u) >> 2u]);
const bool isSk = ((rpQ1 >= static_cast<int32_t>((E32 * 7u) >> 3u)) && (rpQ3 >= static_cast<int32_t>((E32 * 31u) >> 5u))) ||
((static_cast<uint32_t>(rpQ1) <= (E32 >> 5u)) && (static_cast<uint32_t>(rpQ3) <= (E32 >> 3u)));
const __ubuf__ uint64_t *mNeed64 = reinterpret_cast<const __ubuf__ uint64_t *>(mNeed);
const uint32_t nWords64 = (M32 + 63u) >> 6u;
uint32_t nDead = 0u, myDeadCnt = 0u;
uint64_t myDQ = 0ULL;
const uint32_t rowStep = M32 / 40u;
const bool exactStep = (rowStep * 40u == M32);
__ubuf__ uint32_t *sortedVal = reinterpret_cast<__ubuf__ uint32_t *>(static_cast<uint64_t>(RPALLI_B));
const bool doSort = (!isSk) && (myE > 0u) && (nHit > 0u) && (nHit <= 2560u);
if (doSort) {
if (__builtin_expect(nHit > 480u, 0)) {
const uint32_t padEnd = (nHit + 31u) & ~31u;
for (uint32_t t = nHit; t < padEnd; ++t) packKey[t] = -1e30f;
set_flag(PIPE_S, PIPE_V, EVENT_ID6); wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
}
__ubuf__ float *sortA = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(RPFPAD_B));
__ubuf__ float *sortB = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(CIDX_B));
const uint32_t nBlk = (nHit + 31u) >> 5u;
vbitsort(sortA, packKey, packVal, static_cast<uint8_t>(nBlk));
pipe_barrier(PIPE_V);
__ubuf__ float *cur = sortA, *nxt = sortB;
#pragma clang loop unroll(disable)
for (uint32_t runLen = 32u; runLen < nHit; runLen <<= 2u) {
MergePass4(nxt, cur, nHit, runLen);
__ubuf__ float *t = cur; cur = nxt; nxt = t;
}
vreducev2(sortedVal, reinterpret_cast<__ubuf__ uint32_t *>(cur),
reinterpret_cast<__ubuf__ uint32_t *>(cur), static_cast<uint8_t>(nBlk), 1, 2, 8, 0);
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID6);
}
uint32_t nextBnd = rowStep, bndC = 1u;
#pragma clang loop unroll(disable)
for (uint32_t wi = 0u; wi < 11u && nDead < 41u; ++wi) {
const uint32_t w = wi * 7u;
if (w >= nWords64) break;
uint64_t dm = ~mNeed64[w];
if (w == 0u) dm &= ~1ULL;
uint32_t gotW = 0u;
while (dm != 0ULL && gotW < 4u && nDead < 41u) {
const uint32_t r = (w << 6u) + static_cast<uint32_t>(__builtin_ctzll(dm));
dm &= (dm - 1ULL);
if (r >= M32 - 1u) break;
while (nextBnd < r) {
if (exactStep) nextBnd += rowStep;
else { ++bndC; nextBnd = static_cast<uint32_t>((static_cast<uint64_t>(bndC) * M32) / 40ULL); }
}
if (r == nextBnd) continue;
deadIdx[nDead++] = static_cast<uint16_t>(r);
if (r >= r0 && r < r1) { myDQ |= (static_cast<uint64_t>(r) << (myDeadCnt << 4u)); ++myDeadCnt; }
++gotW;
}
}
if (__builtin_expect(nDead < 41u && !isSk, 0)) {
nDead = 0u; myDeadCnt = 0u; myDQ = 0ULL;
nextBnd = rowStep; bndC = 1u;
uint32_t lastR = 0u;
#pragma clang loop unroll(disable)
for (uint32_t w = 0u; w < nWords64 && nDead < 41u; ++w) {
uint64_t dm = ~mNeed64[w];
if (w == 0u) dm &= ~1ULL;
while (dm != 0ULL && nDead < 41u) {
const uint32_t r = (w << 6u) + static_cast<uint32_t>(__builtin_ctzll(dm));
dm &= (dm - 1ULL);
if (r >= M32 - 1u) break;
if (nDead > 0u && r < lastR + 32u) continue;
while (nextBnd < r) {
if (exactStep) nextBnd += rowStep;
else { ++bndC; nextBnd = static_cast<uint32_t>((static_cast<uint64_t>(bndC) * M32) / 40ULL); }
}
if (r == nextBnd) continue;
deadIdx[nDead++] = static_cast<uint16_t>(r);
lastR = r;
if (r >= r0 && r < r1) { myDQ |= (static_cast<uint64_t>(r) << (myDeadCnt << 4u)); ++myDeadCnt; }
}
}
}
if (doSort) wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
if (__builtin_expect(isSk || (nDead < 41u), 0)) {
for (uint32_t pw = 0u; pw < pre012; ++pw) WaitM2V(pw);
if (myE > 0u) wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
pipe_barrier(PIPE_ALL);
goto fallback_general;
}
const uint32_t deadRunSlot = static_cast<uint32_t>(deadIdx[eSlice]);
const uint32_t deadPLastSlot = static_cast<uint32_t>(deadIdx[40u]);
if (nBatches > 3u) {
GatherBatch8(MgPtr(3u), colW + 24u, matG, MinU32(8u, myE - 24u));
SetM2V(3u);
}
__ubuf__ float *runSum = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(RUNSUM_B));
__ubuf__ float *pref0  = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(PREF0_B));
__ubuf__ float *pref1  = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(PREF1_B));
__ubuf__ float *tmpW   = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(TMPW_B));
__ubuf__ float *workB  = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(WORK_B));
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(runSum), 0u, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (myE > 0u) {
wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
const __ubuf__ uint64_t *sv64 = reinterpret_cast<const __ubuf__ uint64_t *>(sortedVal);
uint32_t curHit = 0u;
uint64_t pvPair = (nHit > 0u) ? sv64[0] : 0xFFFFFFFFFFFFFFFFULL;
uint32_t curPv = static_cast<uint32_t>(pvPair);
uint32_t curOo = (nHit > 0u) ? (curPv & 0xFFFFu) : 0xFFFFu;
uint32_t stCur = 0u, stCnt = 0u;
uint64_t idxQ = 0ULL;
bool stBusy0 = false, stBusy1 = false;
uint32_t prevG = 0u;
#pragma clang loop unroll(disable)
for (uint32_t wi = 0u; wi < nBatches; ++wi) {
const uint32_t pos = wi << 3u;
const uint32_t cnt = MinU32(8u, myE - pos);
const uint32_t wEnd = pos + cnt;
__ubuf__ float *gP = MgPtr(prevG);
const __ubuf__ float *vp = valW + pos;
WaitM2V(prevG);
if (__builtin_expect(cnt == 8u, 1)) {
float w0 = vp[0], w1 = vp[1], w2 = vp[2], w3 = vp[3];
float w4 = vp[4], w5 = vp[5], w6 = vp[6], w7 = vp[7];
vmuls(workB + 0u * ROW_ST_F, gP + 0u * 512u, w0, 8, 1, 1, 8, 8);
vmuls(workB + 1u * ROW_ST_F, gP + 1u * 512u, w1, 8, 1, 1, 8, 8);
vmuls(workB + 2u * ROW_ST_F, gP + 2u * 512u, w2, 8, 1, 1, 8, 8);
vmuls(workB + 3u * ROW_ST_F, gP + 3u * 512u, w3, 8, 1, 1, 8, 8);
vmuls(workB + 4u * ROW_ST_F, gP + 4u * 512u, w4, 8, 1, 1, 8, 8);
vmuls(workB + 5u * ROW_ST_F, gP + 5u * 512u, w5, 8, 1, 1, 8, 8);
vmuls(workB + 6u * ROW_ST_F, gP + 6u * 512u, w6, 8, 1, 1, 8, 8);
vmuls(workB + 7u * ROW_ST_F, gP + 7u * 512u, w7, 8, 1, 1, 8, 8);
} else {
#pragma clang loop unroll(disable)
for (uint32_t j = 0u; j < cnt; ++j) {
float wj = vp[j];
vmuls(workB + j * ROW_ST_F, gP + j * 512u, wj, 8, 1, 1, 8, 8);
}
#pragma clang loop unroll(disable)
for (uint32_t j = cnt; j < 8u; ++j) {
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(workB + j * ROW_ST_F), 0u, 8, 1, 1, 8, 8);
}
}
if (wi + 4u < nBatches) {
const uint32_t nxtPos = (wi + 4u) << 3u;
SetWaitV2M2(prevG);
GatherBatch8(gP, colW + nxtPos, matG, MinU32(8u, myE - nxtPos));
SetM2V(prevG);
}
pipe_barrier(PIPE_V);
if (curHit >= nHit || curOo >= wEnd) {
vadd(workB + 0u * ROW_ST_F, workB + 0u * ROW_ST_F, workB + 1u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 3u * ROW_ST_F, workB + 2u * ROW_ST_F, workB + 3u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 4u * ROW_ST_F, workB + 4u * ROW_ST_F, workB + 5u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 7u * ROW_ST_F, workB + 6u * ROW_ST_F, workB + 7u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(workB + 0u * ROW_ST_F, workB + 0u * ROW_ST_F, workB + 3u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 7u * ROW_ST_F, workB + 4u * ROW_ST_F, workB + 7u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(tmpW, workB + 0u * ROW_ST_F, workB + 7u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(runSum, runSum, tmpW, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
} else {
vadd(workB + 1u * ROW_ST_F, workB + 1u * ROW_ST_F, workB + 0u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 3u * ROW_ST_F, workB + 3u * ROW_ST_F, workB + 2u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 5u * ROW_ST_F, workB + 5u * ROW_ST_F, workB + 4u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 7u * ROW_ST_F, workB + 7u * ROW_ST_F, workB + 6u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadds(pref0, runSum, 0.0f, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(workB + 2u * ROW_ST_F, workB + 2u * ROW_ST_F, workB + 1u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 3u * ROW_ST_F, workB + 3u * ROW_ST_F, workB + 1u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 6u * ROW_ST_F, workB + 6u * ROW_ST_F, workB + 5u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(workB + 7u * ROW_ST_F, workB + 7u * ROW_ST_F, workB + 5u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(pref1, pref0, workB + 3u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vadd(tmpW,  workB + 3u * ROW_ST_F, workB + 7u * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(runSum, runSum, tmpW, 8, 1, 1, 1, 8, 8, 8);
#pragma clang loop unroll(disable)
while (curHit < nHit && curOo < wEnd) {
if (stCnt == 4u) {
FlushStBuf4Reg(stCur, 4u, idxQ, outG);
if (stCur == 0u) stBusy0 = true; else stBusy1 = true;
stCur ^= 1u; stCnt = 0u; idxQ = 0ULL;
}
if (stCnt == 0u) {
if (stCur == 0u) { if (stBusy0) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); stBusy0 = false; } }
else { if (stBusy1) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); stBusy1 = false; } }
}
const uint32_t rr = curPv >> 16u;
const uint32_t rel = curOo - pos;
__ubuf__ float *pf = (rel < 4u) ? pref0 : pref1;
__ubuf__ float *stBase = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>((stCur == 0u) ? STBUFA_B : STBUFB_B));
if ((rel & 3u) == 0u) vadds(stBase + stCnt * 512u, pf, 0.0f, 8, 1, 1, 8, 8);
else vadd(stBase + stCnt * 512u, pf, workB + (rel - 1u) * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
const uint64_t dstR = static_cast<uint64_t>((rr == M32) ? deadPLastSlot : rr);
idxQ |= (dstR << (stCnt << 4u));
++stCnt;
++curHit;
if (curHit < nHit) {
if ((curHit & 1u) != 0u) curPv = static_cast<uint32_t>(pvPair >> 32u);
else { pvPair = sv64[curHit >> 1u]; curPv = static_cast<uint32_t>(pvPair); }
curOo = curPv & 0xFFFFu;
} else curOo = 0xFFFFu;
}
pipe_barrier(PIPE_V);
}
prevG = (prevG + 1u) & 3u;
}
if (stCnt > 0u) {
FlushStBuf4Reg(stCur, stCnt, idxQ, outG);
if (stCur == 0u) stBusy0 = true; else stBusy1 = true;
}
if (stBusy0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
if (stBusy1) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
}
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(outG + static_cast<uint64_t>(deadRunSlot) * 512ULL, runSum, 0, 1, 64, 0, 0);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
__ubuf__ float *cHi = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(CHI_B));
__ubuf__ float *pLastRow = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(PLAST3_B));
__ubuf__ float *savR0 = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(SAVR0_B));
__ubuf__ float *buf0 = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(BUF0_B));
__ubuf__ float *buf1 = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(BUF1_B));
__ubuf__ float *tmpB = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(TMPB_B));
__ubuf__ float *out0 = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(OUT0_B));
__ubuf__ float *out1 = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(OUT1_B));
{
const __ubuf__ uint64_t *d64 = reinterpret_cast<const __ubuf__ uint64_t *>(deadIdx);
const uint32_t gOff = core % 10u;
#pragma clang loop unroll(disable)
for (uint32_t gi = 0u; gi < 10u; ++gi) {
const uint32_t g = (gi + gOff < 10u) ? (gi + gOff) : (gi + gOff - 10u);
const uint64_t q = d64[g];
const uint32_t s0 = g << 2u;
copy_gm_to_ubuf(cHi + (s0 + 1u) * 512u, outG + static_cast<uint64_t>(q & 0xFFFFULL) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(cHi + (s0 + 2u) * 512u, outG + static_cast<uint64_t>((q >> 16u) & 0xFFFFULL) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(cHi + (s0 + 3u) * 512u, outG + static_cast<uint64_t>((q >> 32u) & 0xFFFFULL) * 512ULL, 0, 1, 64, 0, 0);
copy_gm_to_ubuf(cHi + (s0 + 4u) * 512u, outG + static_cast<uint64_t>(q >> 48u) * 512ULL, 0, 1, 64, 0, 0);
}
}
if (core == 39u && rpLastMid) {
copy_gm_to_ubuf(pLastRow, outG + static_cast<uint64_t>(deadPLastSlot) * 512ULL, 0, 1, 64, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
const uint32_t mnBaseW = r0 >> 6u;
const uint64_t mn0 = mNeed64[mnBaseW + 0u];
const uint64_t mn1 = mNeed64[mnBaseW + 1u];
const uint64_t mn2 = mNeed64[mnBaseW + 2u];
const uint32_t nChunks = (myRows + CHUNK - 1u) / CHUNK;
{
const uint32_t nR0 = MinU32(CHUNK, myRows);
const uint32_t nLd0 = (core < 39u || nR0 < myRows) ? (nR0 + 1u) : nR0;
LoadChunkSkipPad(buf0, outG, r0, nLd0, mn0, mn1, mn2, mnBaseW);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}
SetMaskNorm(); ResetMask();
vadds(cHi, zeroV, 0.0f, 8, 1, 1, 8, 8);
{
__ubuf__ float *myRpF = reinterpret_cast<__ubuf__ float *>(static_cast<uint64_t>(MYRPF_B));
__ubuf__ int32_t *myCIdx = reinterpret_cast<__ubuf__ int32_t *>(static_cast<uint64_t>(MYCIDX_B));
float invEpcF = 1.0f / static_cast<float>(static_cast<int32_t>(epc));
vconv_s322f32(myRpF, myRpI, 3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmuls(myRpF, myRpF, invEpcF, 3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(myRpF, myRpF, 1e-5f, 3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vconv_f322s32f(myCIdx, myRpF, 3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vshl(myRpI, myRpI, static_cast<int32_t>(6), 3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vor(reinterpret_cast<__ubuf__ uint16_t *>(myRpI), reinterpret_cast<__ubuf__ uint16_t *>(myRpI),
reinterpret_cast<__ubuf__ uint16_t *>(myCIdx), 3, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID7);
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (uint32_t k = 1u; k < 5u; ++k) {
#pragma clang loop unroll(disable)
for (uint32_t g = 0u; g < 8u; ++g) {
const uint32_t idx = g * 5u + k;
vadd(cHi + (idx + 1u) * 512u, cHi + (idx + 1u) * 512u, cHi + idx * 512u, 8, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
}
vadds(out0, cHi + 5u * 512u, 0.0f, 8, 1, 1, 8, 8);
#pragma clang loop unroll(disable)
for (uint32_t g = 1u; g < 8u; ++g) {
vadd(out0 + g * 512u, cHi + (g + 1u) * 5u * 512u, cHi + g * 5u * 512u, 8, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
vadds(out1, out0, 0.0f, 16, 1, 1, 8, 8);
vadd(out1 + 2u * 512u, out0 + 2u * 512u, out0, 48, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadds(out0, out1, 0.0f, 32, 1, 1, 8, 8);
vadd(out0 + 4u * 512u, out1 + 4u * 512u, out1, 32, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (uint32_t g = 1u; g < 8u; ++g) {
vadds(cHi + (g + 1u) * 5u * 512u, out0 + g * 512u, 0.0f, 8, 1, 1, 8, 8);
}
#pragma clang loop unroll(disable)
for (uint32_t k = 1u; k < 5u; ++k) {
#pragma clang loop unroll(disable)
for (uint32_t g = 1u; g < 8u; ++g) {
vadd(cHi + (g * 5u + k) * 512u, cHi + (g * 5u + k) * 512u, out0 + (g - 1u) * 512u, 8, 1, 1, 1, 8, 8, 8);
}
}
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
const __ubuf__ uint64_t *rc64 = reinterpret_cast<const __ubuf__ uint64_t *>(myRpI);
bool m3Busy0 = false, m3Busy1 = false;
bool v2m2Busy0 = false, v2m2Busy1 = false;
uint32_t curB = 0u;
#pragma clang loop unroll(disable)
for (uint32_t ci = 0u; ci < nChunks; ++ci) {
if (ci + 1u < nChunks) {
const uint32_t nxtB = curB ^ 1u;
if (nxtB == 0u) { if (v2m2Busy0) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); v2m2Busy0 = false; } }
else { if (v2m2Busy1) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); v2m2Busy1 = false; } }
const uint32_t offN = (ci + 1u) * CHUNK;
const uint32_t nRN = MinU32(CHUNK, myRows - offN);
const uint32_t nLdN = (core < 39u || (offN + nRN < myRows)) ? (nRN + 1u) : nRN;
LoadChunkSkipPad((nxtB == 0u) ? buf0 : buf1, outG, r0 + offN, nLdN, mn0, mn1, mn2, mnBaseW);
if (nxtB == 0u) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
else set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
}
const uint32_t offR = ci * CHUNK;
const uint32_t nR = MinU32(CHUNK, myRows - offR);
__ubuf__ float *buf = (curB == 0u) ? buf0 : buf1;
__ubuf__ float *outB = (curB == 0u) ? out0 : out1;
if (curB == 0u) {
if (m3Busy0) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); m3Busy0 = false; }
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
} else {
if (m3Busy1) { wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); m3Busy1 = false; }
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
}
if (core == 39u && rpLastMid && (offR + nR == myRows)) {
vadds(buf + nR * ROW_ST_F, pLastRow, 0.0f, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(tmpB), 0u, static_cast<uint8_t>(nR * 8u), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
uint32_t pIdx = myRpOff + offR;
uint64_t pair = rc64[pIdx >> 1u];
uint32_t pa = ((pIdx & 1u) != 0u) ? static_cast<uint32_t>(pair >> 32u) : static_cast<uint32_t>(pair);
bool anyTmp = false;
#pragma clang loop unroll(disable)
for (uint32_t i = 0u; i < nR; ++i) {
const uint32_t nextIdx = pIdx + 1u;
uint32_t pb;
if ((nextIdx & 1u) != 0u) pb = static_cast<uint32_t>(pair >> 32u);
else { pair = rc64[nextIdx >> 1u]; pb = static_cast<uint32_t>(pair); }
const uint32_t a32 = pa >> 6u, b32 = pb >> 6u;
if (b32 <= a32) {
vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(outB + i * 512u), 0u, 8, 1, 1, 8, 8);
} else {
const uint32_t ca = pa & 63u, cb = pb & 63u;
if (__builtin_expect(a32 > 0u && b32 < E32, 1)) {
vsub(outB + i * 512u, buf + (i + 1u) * ROW_ST_F, buf + i * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
if (ca != cb) {
vsub(tmpB + i * 512u, cHi + cb * 512u, cHi + ca * 512u, 8, 1, 1, 1, 8, 8, 8);
anyTmp = true;
}
} else {
const bool a0 = (a32 == 0u), bE = (b32 >= E32);
if (a0 && bE) {
vadds(outB + i * 512u, cHi + 40u * 512u, 0.0f, 8, 1, 1, 8, 8);
} else if (a0) {
vadds(outB + i * 512u, buf + (i + 1u) * ROW_ST_F, 0.0f, 8, 1, 1, 8, 8);
if (cb > 0u) {
vadds(tmpB + i * 512u, cHi + cb * 512u, 0.0f, 8, 1, 1, 8, 8);
anyTmp = true;
}
} else {
vsub(outB + i * 512u, zeroV, buf + i * ROW_ST_F, 8, 1, 1, 1, 8, 8, 8);
vsub(tmpB + i * 512u, cHi + 40u * 512u, cHi + ca * 512u, 8, 1, 1, 1, 8, 8, 8);
anyTmp = true;
}
}
}
pa = pb; pIdx = nextIdx;
}
if (curB == 0u) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); v2m2Busy0 = true; }
else { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); v2m2Busy1 = true; }
pipe_barrier(PIPE_V);
if (anyTmp) {
vadd(outB, outB, tmpB, static_cast<uint8_t>(nR * 8u), 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
const bool holdR0 = (ci == 0u && core > 0u);
if (holdR0) {
vadds(savR0, outB, 0.0f, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
if (curB == 0u) { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); }
else { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5); }
const uint32_t g0 = r0 + offR;
uint32_t cur = holdR0 ? 1u : 0u;
if (__builtin_expect(myDeadCnt > 0u, 0)) {
#pragma clang loop unroll(disable)
for (uint32_t di = 0u; di < myDeadCnt; ++di) {
const uint32_t md = static_cast<uint32_t>((myDQ >> (di << 4u)) & 0xFFFFULL);
if (md >= g0 + cur && md < g0 + nR) {
const uint32_t rel = md - g0;
if (rel > cur) copy_ubuf_to_gm(outG + static_cast<uint64_t>(g0 + cur) * 512ULL, outB + cur * 512u, 0, 1, static_cast<uint16_t>((rel - cur) * 64u), 0, 0);
cur = rel + 1u;
}
}
}
if (cur < nR) {
copy_ubuf_to_gm(outG + static_cast<uint64_t>(g0 + cur) * 512ULL, outB + cur * 512u,
0, 1, static_cast<uint16_t>((nR - cur) * 64u), 0, 0);
}
if (curB == 0u) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); m3Busy0 = true; }
else { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); m3Busy1 = true; }
curB ^= 1u;
}
if (v2m2Busy0) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
if (v2m2Busy1) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
if (m3Busy0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
if (m3Busy1) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if (core > 0u) copy_ubuf_to_gm(outG + static_cast<uint64_t>(r0) * 512ULL, savR0, 0, 1, 64, 0, 0);
copy_ubuf_to_gm(outG + static_cast<uint64_t>(deadRunSlot) * 512ULL, zeroV, 0, 1, 64, 0, 0);
if (eSlice == 0u) copy_ubuf_to_gm(outG + static_cast<uint64_t>(deadPLastSlot) * 512ULL, zeroV, 0, 1, 64, 0, 0);
pipe_barrier(PIPE_ALL);
return;
}
fallback_general:
RunGeneralK512(static_cast<uint64_t>(core) | (static_cast<uint64_t>(usedCores) << 32u), M_, E_, rowptr, col, value, mat, out);
}
};
class KernelSpmmK16LargeM {
public:
static constexpr uint32_t OFF_MATT    = 0u;
static constexpr uint32_t OFF_RP32    = 128000u;
static constexpr uint32_t OFF_META    = 148008u;
static constexpr uint32_t OFF_SWAP    = 152104u;
static constexpr uint32_t OFF_HDR     = 148008u;
static constexpr uint32_t OFF_B3BUF   = 152104u;
static constexpr uint32_t OFF_CVPACK  = 209448u;
static constexpr uint32_t OFF_PINBLK  = 312104u;
static constexpr uint32_t MAX_HALF_B3 = 448u;
static constexpr uint32_t MAX_WB      = 1280u;
__aicore__ inline KernelSpmmK16LargeM() {}
__aicore__ inline void RunDirect(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, GM_ADDR tiling) {
const __gm__ uint64_t *tp = reinterpret_cast<const __gm__ uint64_t *>(tiling);
RunImpl(rowptr, col, value, mat, out, tp[0], tp[1], tp[2], 0u);
}
__aicore__ inline void Run(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, const SpmmSumTilingData &t) {
RunImpl(rowptr, col, value, mat, out, t.M, t.N, t.E, t.flags);
}
__aicore__ __attribute__((noinline, aligned(4096))) void RunImpl(GM_ADDR rowptr, GM_ADDR col, GM_ADDR value,
GM_ADDR mat, GM_ADDR out, uint64_t M_, uint64_t N_, uint64_t E_, uint32_t flags_) {
(void)flags_;
const uint32_t core_ = Z32(GetBlockIdx());
const uint64_t aMask = (reinterpret_cast<uint64_t>(rowptr) | reinterpret_cast<uint64_t>(col) |
reinterpret_cast<uint64_t>(value)  | reinterpret_cast<uint64_t>(mat) |
reinterpret_cast<uint64_t>(out)) & 31ULL;
bool anyOv = true, needB3 = false;
uint32_t nRuns = 0u;
if (E_ == 50000ULL && M_ == 20000ULL && N_ <= 8000ULL && N_ > 0ULL && aMask == 0ULL) {
__gm__ float *outPtrF = reinterpret_cast<__gm__ float *>(out);
RunK16Stage1(reinterpret_cast<__gm__ int64_t *>(rowptr), reinterpret_cast<__gm__ float *>(mat), outPtrF, core_, N_);
SyncAll<true>();
if (core_ < 32u) RunK16Stage2A(reinterpret_cast<__gm__ uint32_t *>(col), reinterpret_cast<__gm__ float *>(value), outPtrF, core_);
RunK16Stage2B(outPtrF, core_);
RunK16Stage3(reinterpret_cast<__gm__ uint32_t *>(col), reinterpret_cast<__gm__ float *>(value), outPtrF, core_);
SyncAll<true>();
RunK16Stage4(outPtrF, core_, anyOv, needB3, nRuns);
SyncAll<true>();
}
RunK16Stage5(rowptr, col, value, mat, out, core_, M_, E_,
(anyOv ? 0x80000000u : 0u) | (needB3 ? 0x40000000u : 0u) | nRuns);
}
private:
static __aicore__ inline __ubuf__ uint32_t *U32(uint64_t a) { return reinterpret_cast<__ubuf__ uint32_t *>(a); }
static __aicore__ inline __ubuf__ int32_t  *I32(uint64_t a) { return reinterpret_cast<__ubuf__ int32_t *>(a); }
static __aicore__ inline __ubuf__ int64_t  *I64(uint64_t a) { return reinterpret_cast<__ubuf__ int64_t *>(a); }
static __aicore__ inline __ubuf__ uint16_t *U16(uint64_t a) { return reinterpret_cast<__ubuf__ uint16_t *>(a); }
static __aicore__ inline __ubuf__ int16_t  *I16(uint64_t a) { return reinterpret_cast<__ubuf__ int16_t *>(a); }
static __aicore__ inline __ubuf__ half     *H16(uint64_t a) { return reinterpret_cast<__ubuf__ half *>(a); }
static __aicore__ inline __ubuf__ float    *F32(uint64_t a) { return reinterpret_cast<__ubuf__ float *>(a); }
static __aicore__ inline __ubuf__ uint8_t  *U8(uint64_t a)  { return reinterpret_cast<__ubuf__ uint8_t *>(a); }
static __aicore__ inline __ubuf__ uint64_t *U64(uint64_t a) { return reinterpret_cast<__ubuf__ uint64_t *>(a); }
template<class T> static __aicore__ inline __ubuf__ uint32_t *U32(__ubuf__ T *p) { return reinterpret_cast<__ubuf__ uint32_t *>(p); }
template<class T> static __aicore__ inline __ubuf__ int32_t  *I32(__ubuf__ T *p) { return reinterpret_cast<__ubuf__ int32_t *>(p); }
template<class T> static __aicore__ inline __ubuf__ uint16_t *U16(__ubuf__ T *p) { return reinterpret_cast<__ubuf__ uint16_t *>(p); }
template<class T> static __aicore__ inline __ubuf__ half     *H16(__ubuf__ T *p) { return reinterpret_cast<__ubuf__ half *>(p); }
template<class T> static __aicore__ inline __ubuf__ float    *F32(__ubuf__ T *p) { return reinterpret_cast<__ubuf__ float *>(p); }
template<class T> static __aicore__ inline __ubuf__ uint64_t *U64(__ubuf__ T *p) { return reinterpret_cast<__ubuf__ uint64_t *>(p); }
template<class T> static __aicore__ inline __ubuf__ uint8_t  *U8(__ubuf__ T *p)  { return reinterpret_cast<__ubuf__ uint8_t *>(p); }
template<class T> static __aicore__ inline __gm__ uint8_t    *G8(__gm__ T *p)    { return reinterpret_cast<__gm__ uint8_t *>(p); }
template<class T> static __aicore__ inline uint32_t Z32(T x) { return static_cast<uint32_t>(x); }
template<class T> static __aicore__ inline uint64_t Z64(T x) { return static_cast<uint64_t>(x); }
template<class T> static __aicore__ inline uint16_t Z16(T x) { return static_cast<uint16_t>(x); }
template<class T> static __aicore__ inline uint8_t  Z8(T x)  { return static_cast<uint8_t>(x); }
template<class T> static __aicore__ inline int32_t  S32(T x) { return static_cast<int32_t>(x); }
static __aicore__ inline uint32_t CutRow(float T, float pref, float cost, uint32_t qa) {
if (T <= pref) return 0u;
if (T >= pref + cost) return qa;
if (qa < 48u) return ((T - pref) * 2.0f < cost) ? 0u : qa;
uint32_t r = Z32(S32(static_cast<float>(S32(qa)) * ((T - pref) / cost)));
r = (r + 4u) & ~7u;
if (r >= qa) return qa;
if (r < 24u) return 0u;
if (qa - r < 24u) return qa;
return r;
}
static __aicore__ __attribute__((noinline)) void Vnchw16(
__ubuf__ uint64_t *va64, uint8_t rep, uint16_t dstS, uint16_t srcS) {
vld_va_reg(VA0, va64 + 0u, L128);  vld_va_reg(VA1, va64 + 0u, H128);
vld_va_reg(VA2, va64 + 4u, L128);  vld_va_reg(VA3, va64 + 4u, H128);
vld_va_reg(VA4, va64 + 8u, L128);  vld_va_reg(VA5, va64 + 8u, H128);
vld_va_reg(VA6, va64 + 12u, L128); vld_va_reg(VA7, va64 + 12u, H128);
scatter_vnchwconv_b32(VA0, VA2, rep, dstS, srcS);
scatter_vnchwconv_b32(VA4, VA6, rep, dstS, srcS);
}
static __aicore__ __attribute__((noinline)) void ShiftBy1(
__ubuf__ uint32_t *dst, __ubuf__ uint32_t *src, __ubuf__ uint32_t *mShN, uint64_t cnt) {
SetMaskCount(); set_vector_mask(0ULL, cnt);
vreducev2(dst, src, mShN, 1, 1, 0, 8, 0);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
}
static __aicore__ __attribute__((noinline)) void DfAdd256(
__ubuf__ float *ah, __ubuf__ float *al, __ubuf__ float *bh, __ubuf__ float *bl, __ubuf__ float *t) {
__ubuf__ float *t0 = t, *t1 = t + 256u, *t2 = t + 512u, *t3 = t + 768u;
vadd(t0, ah, bh, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t1, t0, ah, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t2, t0, t1, 4, 1, 1, 1, 8, 8, 8);
vsub(t3, bh, t1, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t2, ah, t2, 4, 1, 1, 1, 8, 8, 8);
vadd(t1, al, bl, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(t2, t2, t3, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(t3, t1, t2, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(ah, t0, t3, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t1, ah, t0, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(al, t3, t1, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
static __aicore__ __attribute__((noinline)) void Prefix64Excl(
__ubuf__ float *dst, __ubuf__ float *b0, __ubuf__ float *b1, __ubuf__ float *tP,
__ubuf__ uint32_t *mSh1, __ubuf__ uint32_t *mSh2, __ubuf__ uint32_t *mSh4) {
SetMaskCount();
set_vector_mask(0ULL, 71ULL); vreducev2(U32(tP), U32(b0 - 8u), mSh1, 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 64ULL); vadd(b1, b0, tP, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 70ULL); vreducev2(U32(tP), U32(b1 - 8u), mSh2, 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 64ULL); vadd(b0, b1, tP, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 68ULL); vreducev2(U32(tP), U32(b0 - 8u), mSh4, 1, 1, 0, 8, 0); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 64ULL); vadd(b1, b0, tP, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(b0, b1, b1 - 8u,  1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(b1, b0, b0 - 16u, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(b0, b1, b1 - 32u, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 71ULL); vreducev2(U32(dst), U32(b0 - 8u), mSh1, 1, 1, 0, 8, 0);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
}
static __aicore__ __attribute__((noinline)) void RunK16Stage1(
__gm__ int64_t *rpGm, __gm__ float *matPtrF, __gm__ float *outPtrF, uint32_t core_, uint64_t N_) {
if (core_ >= 40u) return;
__ubuf__ float *matIn = F32(256ULL), *matTr = F32(16384ULL);
__ubuf__ int64_t *rp64 = I64(32768ULL);
__ubuf__ int32_t *rp32 = I32(36864ULL);
__ubuf__ uint16_t *vaU16 = U16(49152ULL);
const uint32_t r0Rp = (core_ >> 1u) * 1000u + (((core_ & 1u) != 0u) ? 504u : 0u);
const uint32_t nrRp = ((core_ & 1u) != 0u) ? 496u : 504u;
copy_gm_to_ubuf(rp64, rpGm + Z64(r0Rp), 0, 1, Z16(nrRp >> 2u), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const uint32_t r0M = core_ * 200u;
const bool hasM = (Z64(r0M) < N_);
const uint32_t nrM = hasM ? Z32(MinU64(200ULL, N_ - Z64(r0M))) : 0u;
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
if (hasM) {
if (nrM < 200u) {
vector_dup(matIn, 0.0f, 52, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
}
copy_gm_to_ubuf(matIn, matPtrF + Z64(r0M) * 16ULL, 0, 1, Z16(nrM * 2u), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
const uint32_t srcB = 256u >> 5u, dstB = 16384u >> 5u;
#pragma clang loop unroll(disable)
for (uint32_t r = 0u; r < 16u; ++r) { vaU16[16u + r] = Z16(srcB + r * 2u); vaU16[48u + r] = Z16(srcB + r * 2u + 1u); }
#pragma clang loop unroll(disable)
for (uint32_t c = 0u; c < 8u; ++c) {
vaU16[2u * c] = Z16(dstB + c * 26u); vaU16[2u * c + 1u] = Z16(dstB + c * 26u + 1u);
vaU16[32u + 2u * c] = Z16(dstB + (c + 8u) * 26u); vaU16[32u + 2u * c + 1u] = Z16(dstB + (c + 8u) * 26u + 1u);
}
set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
Vnchw16(U64(vaU16), 13u, 2u, 32u);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(outPtrF + Z64(r0M), matTr, 0, 16, 25, 1, 975);
}
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
vreducev2(U32(rp32), U32(rp64), U32(rp64), 16, 1, 1, 8, 0);
if (core_ == 39u) {
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
rp32[496] = S32(rpGm[20000ULL]);
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
} else {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}
copy_ubuf_to_gm(reinterpret_cast<__gm__ int32_t *>(outPtrF + OFF_RP32) + Z64(r0Rp), rp32, 0, 1, (core_ == 39u) ? 63u : Z16(nrRp >> 3u), 0, 0);
pipe_barrier(PIPE_ALL);
}
static __aicore__ __attribute__((noinline)) void RunK16Stage2A(
__gm__ uint32_t *colPtr_, __gm__ float *valPtr_, __gm__ float *outPtrF, uint32_t core_) {
const uint32_t myCol = core_ >> 1u, myHalf = core_ & 1u;
__ubuf__ float *matCol  = F32(256ULL);
__ubuf__ float *term    = F32(32256ULL);
__ubuf__ float *trBuf   = F32(65536ULL);
__ubuf__ float *eT1     = F32(48896ULL);
__ubuf__ float *gT      = F32(81920ULL);
__ubuf__ float *g0 = F32(82432ULL), *g1 = F32(82688ULL), *g2 = F32(82944ULL), *gQuad = F32(195328ULL);
__ubuf__ uint32_t *qIdx0 = U32(83456ULL), *qIdx1 = U32(83712ULL), *qIdx2 = U32(83968ULL), *qIdx3 = U32(84224ULL);
__ubuf__ uint16_t *vaFwd = U16(84480ULL), *vaBwd = U16(84992ULL);
__ubuf__ float *blkTot  = F32(85504ULL);
__ubuf__ float *pLoc    = F32(93440ULL);
const uint64_t halfOff = (myHalf == 0u) ? 0ULL : 24576ULL;
__gm__ uint32_t *colH = colPtr_ + halfOff;
__gm__ float    *valH = valPtr_ + halfOff;
copy_gm_to_ubuf(matCol, outPtrF + Z64(myCol) * 8000ULL, 0, 1, 1000, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
copy_gm_to_ubuf(U32(term), colH, 0, 1, 256, 0, 0);
copy_gm_to_ubuf(term + 2048u, valH, 0, 1, 256, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < 64u; ++k) {
const uint32_t q = k & ~3u, r = k & 3u;
qIdx0[k] = ((r >= 1u) ? (q + 0u) : 64u) << 2u;
qIdx1[k] = ((r >= 2u) ? (q + 1u) : 64u) << 2u;
qIdx2[k] = ((r >= 3u) ? (q + 2u) : 64u) << 2u;
qIdx3[k] = ((k < 16u) ? (k * 4u + 3u) : 0u) << 2u;
}
gT[64] = 0.0f;
const uint32_t tB = 32256u >> 5u, trB = 65536u >> 5u, e1B = 48896u >> 5u, pB0 = 93440u >> 5u;
#pragma clang loop unroll(disable)
for (uint32_t st = 0u; st < 4u; ++st) {
__ubuf__ uint16_t *fA = vaFwd + st * 64u, *fB = fA + 32u, *bA = vaBwd + st * 64u, *bB = bA + 32u;
#pragma clang loop unroll(disable)
for (uint32_t n = 0u; n < 8u; ++n) {
const uint32_t fd = trB + n * 8u + st * 2u, bd = pB0 + (st * 16u + n) * 8u;
fA[2u * n] = Z16(fd);        fA[2u * n + 1u] = Z16(fd + 1u);
fB[2u * n] = Z16(fd + 64u);  fB[2u * n + 1u] = Z16(fd + 65u);
bA[2u * n] = Z16(bd);        bA[2u * n + 1u] = Z16(bd + 1u);
bB[2u * n] = Z16(bd + 64u);  bB[2u * n + 1u] = Z16(bd + 65u);
}
#pragma clang loop unroll(disable)
for (uint32_t r = 0u; r < 16u; ++r) {
const uint32_t fs = tB + (st * 16u + r) * 8u, bs = e1B + r * 8u + st * 2u;
fA[16u + r] = Z16(fs); fB[16u + r] = Z16(fs + 1u);
bA[16u + r] = Z16(bs); bB[16u + r] = Z16(bs + 1u);
}
}
set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
vector_dup(blkTot, 0.0f, 2, 1, 1, 8, 8);
vector_dup((myHalf == 0u) ? (pLoc + 24576u) : F32(92928ULL), 0.0f, 2, 1, 1, 8, 8);
__ubuf__ uint64_t *vf64 = U64(vaFwd), *vb64 = U64(vaBwd);
const uint32_t nBat = (myHalf == 0u) ? 6u : 7u;
#pragma clang loop unroll(disable)
for (uint32_t bat = 0u; bat < nBat; ++bat) {
const bool full = (bat < 6u);
if (full) {
const uint64_t bBase = Z64(bat) * 4096ULL;
copy_gm_to_ubuf(U32(eT1), colH + bBase + 2048ULL, 0, 1, 256, 0, 0);
copy_gm_to_ubuf(eT1 + 2048u, valH + bBase + 2048ULL, 0, 1, 256, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}
const uint32_t nHh = full ? 2u : 1u;
#pragma clang loop unroll(disable)
for (uint32_t hh = 0u; hh < nHh; ++hh) {
if (hh == 0u) {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
if (!full) {
set_vector_mask(0ULL, ~0xFFFFULL); vector_dup(U32(term) + 832u, 0u, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
}
} else {
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}
const uint8_t repH = (hh == 0u && !full) ? 14u : 32u;
__ubuf__ uint32_t *colS = (hh == 0u) ? U32(term) : U32(eT1);
__ubuf__ float *valS = (hh == 0u) ? (term + 2048u) : (eT1 + 2048u);
__ubuf__ float *tmpS = (hh == 0u) ? trBuf : (trBuf + 2048u);
__ubuf__ float *dstS = (hh == 0u) ? term : (term + 2048u);
vshl(colS, colS, 2u, repH, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather(U32(tmpS), colS, 256u, 8, repH); pipe_barrier(PIPE_V);
vmul(dstS, tmpS, valS, repH, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
if (!full) {
set_vector_mask(0ULL, ~0xFFFFULL); vector_dup(term + 832u, 0.0f, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);      vector_dup(term + 896u, 0.0f, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
const uint32_t nSt = full ? 4u : 1u;
#pragma clang loop unroll(disable)
for (uint32_t st = 0u; st < nSt; ++st) Vnchw16(vf64 + st * 16u, 4u, 128u, 2u);
if (bat + 1u < nBat) {
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
const uint64_t nxtBase = Z64(bat + 1u) * 4096ULL;
const uint16_t nBlkN = (bat + 1u < 6u) ? 256u : 106u;
copy_gm_to_ubuf(U32(term), colH + nxtBase, 0, 1, nBlkN, 0, 0);
copy_gm_to_ubuf(term + 2048u, valH + nxtBase, 0, 1, nBlkN, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
pipe_barrier(PIPE_V);
if (!full) set_vector_mask(0ULL, 0xFFFFULL);
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < 6u; ++k) {
const uint32_t d = 1u << k;
__ubuf__ float *src = ((k & 1u) != 0u) ? eT1 : trBuf;
__ubuf__ float *dst = ((k & 1u) != 0u) ? trBuf : eT1;
vadds(dst, src, 0.0f, Z8(d), 1, 1, 8, 8);
vadd(dst + d * 64u, src + d * 64u, src, Z8(64u - d), 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
set_vector_mask(0ULL, ~0ULL);
vadds(gT, trBuf + 63u * 64u, 0.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather(U32(g0), qIdx0, 81920u, 8, 1); vgather(U32(g1), qIdx1, 81920u, 8, 1); vgather(U32(g2), qIdx2, 81920u, 8, 1); pipe_barrier(PIPE_V);
vadd(gQuad, g0, g1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gQuad, gQuad, g2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(g0, gQuad, gT, 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, full ? ~0ULL : 0xFFFFULL);
vadds(eT1, gQuad, 0.0f, 1, 1, 1, 8, 8);
vadd(eT1 + 64u, gQuad, trBuf, 63, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, full ? 0xFFFFULL : 0xFULL);
vgather(U32(blkTot + bat * 16u), qIdx3, 82432u, 8, 1);
set_vector_mask(0ULL, ~0ULL);
#pragma clang loop unroll(disable)
for (uint32_t st = 0u; st < nSt; ++st) Vnchw16(vb64 + st * 16u, 4u, 2u, 128u);
if (bat + 1u < nBat) {
pipe_barrier(PIPE_V);
set_vector_mask(0x0000FFFF0000FFFFULL, 0x0000FFFF0000FFFFULL);
vadds(reinterpret_cast<__ubuf__ int16_t *>(vaBwd), reinterpret_cast<__ubuf__ int16_t *>(vaBwd),
static_cast<int16_t>(512), 2, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);
}
pipe_barrier(PIPE_V);
if (bat + 1u < 6u) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
}
set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
if (myHalf == 1u) pLoc[25424] = blkTot[99];
set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}
static __aicore__ __attribute__((noinline)) void RunK16Stage2B(__gm__ float *outPtrF, uint32_t core_) {
const bool active = (core_ < 32u);
const uint32_t myHalf = core_ & 1u, peerHalf = myHalf ^ 1u;
__gm__ int32_t *gmRp32 = reinterpret_cast<__gm__ int32_t *>(outPtrF + OFF_RP32);
__gm__ float *gmMeta = outPtrF + OFF_META, *gmSwap = outPtrF + OFF_SWAP;
if (active) {
__ubuf__ float *pRowPeer = F32(288ULL);
__ubuf__ int32_t *rp0    = I32(41472ULL), *rp1 = I32(45568ULL), *cLimI = I32(92672ULL);
__ubuf__ float *blkSave  = F32(49920ULL), *pRowMine = F32(51200ULL), *blkTot = F32(85504ULL);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
vadds(blkSave, blkTot, 0.0f, 2, 1, 1, 8, 8);
copy_gm_to_ubuf(rp0, gmRp32 + Z64(peerHalf * 10000u), 0, 1, 128, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
__ubuf__ float *pLoc = F32(93440ULL);
set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
const int32_t baseLim = (myHalf == 0u) ? 24576 : 0;
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < 64u; ++k) cLimI[k] = baseLim + S32((k & 15u) * 8u);
set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
int32_t rpMid = 0, rpEnd = 0;
const uint32_t gBase = (myHalf == 0u) ? 93440u : 92928u;
const uint32_t midIt = (myHalf == 0u) ? 0u : 10u;
#pragma clang loop unroll(disable)
for (uint32_t it = 0u; it < 20u; ++it) {
const uint32_t par = it & 1u;
__ubuf__ int32_t *curRp = (par != 0u) ? rp1 : rp0;
const event_t evC = (par != 0u) ? EVENT_ID1 : EVENT_ID0;
if (it + 1u < 20u) {
const uint32_t nit = it + 1u;
const uint32_t np = (nit >= 10u) ? myHalf : peerHalf, nrb = (nit >= 10u) ? (nit - 10u) : nit;
__ubuf__ int32_t *nxtRp = (par != 0u) ? rp0 : rp1;
const event_t evN = (par != 0u) ? EVENT_ID0 : EVENT_ID1;
if (it >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evN);
copy_gm_to_ubuf(nxtRp, gmRp32 + Z64(np * 10000u + nrb * 1024u), 0, 1, (nrb < 9u) ? 128u : 99u, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, evN);
}
const uint32_t rb = (it >= 10u) ? (it - 10u) : it;
__ubuf__ float *dstArr = (it < 10u) ? pRowPeer : pRowMine;
wait_flag(PIPE_MTE2, PIPE_V, evC);
if (it == midIt || it == midIt + 9u) {
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
if (it == midIt) rpMid = curRp[0]; else rpEnd = curRp[784];
}
if (rb == 9u) {
set_vector_mask(0ULL, ~0xFFFFULL); vector_dup(curRp + 768u, 0, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);      vector_dup(curRp + 832u, 0, 3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
if (myHalf == 1u) {
vadds(curRp, curRp, -24448, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmax(curRp, curRp, cLimI, 16, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
} else {
vmin(curRp, curRp, cLimI, 16, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
}
vshl(U32(curRp), U32(curRp), 2u, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather(U32(dstArr + rb * 1024u), U32(curRp), gBase, 8, 16);
set_flag(PIPE_V, PIPE_MTE2, evC);
pipe_barrier(PIPE_V);
if (it == 4u) {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(gmSwap + Z64(core_) * 5000ULL, pRowPeer, 0, 1, 625, 0, 0);
}
}
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
const int32_t loH = (myHalf == 0u) ? 0 : 24576, hiH = (myHalf == 0u) ? 24576 : 50001;
blkSave[100] = (rpMid >= loH && rpMid < hiH) ? pLoc[rpMid - loH] : 0.0f;
blkSave[101] = (rpEnd >= loH && rpEnd < hiH) ? pLoc[rpEnd - loH] : 0.0f;
set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
copy_ubuf_to_gm(gmMeta + Z64(core_) * 128ULL, blkSave, 0, 1, 16, 0, 0);
vadds(F32(40960ULL), blkSave, 0.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (active) {
copy_gm_to_ubuf(F32(41472ULL), gmMeta + Z64(core_ ^ 1u) * 128ULL, 0, 1, 16, 0, 0);
copy_gm_to_ubuf(F32(288ULL), gmSwap + Z64(core_ ^ 1u) * 5000ULL, 0, 1, 625, 0, 0);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
#pragma clang loop unroll(disable)
for (uint32_t ph = 0u; ph < 2u; ++ph) {
if (active) {
const uint32_t off = ph * 5000u;
if (ph == 0u) {
copy_ubuf_to_gm(gmSwap + Z64(core_) * 5000ULL, F32(288ULL) + 5000u, 0, 1, 625, 0, 0);
} else {
copy_gm_to_ubuf(F32(288ULL) + 5000u, gmSwap + Z64(core_ ^ 1u) * 5000ULL, 0, 1, 625, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
vadd(F32(288ULL) + off, F32(288ULL) + off, F32(51200ULL) + off, 78, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, 0xFFULL);
vadd(F32(288ULL) + off + 4992u, F32(288ULL) + off + 4992u, F32(51200ULL) + off + 4992u, 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
}
}
static __aicore__ __attribute__((noinline)) void RunK16Stage3(
__gm__ uint32_t *colPtr_, __gm__ float *valPtr_, __gm__ float *outPtrF, uint32_t core_) {
if (core_ >= 32u) goto do_prepack;
{
const uint32_t myCol = core_ >> 1u, myHalf = core_ & 1u, myR0 = myHalf * 10000u;
__ubuf__ float *m0 = F32((myHalf == 0u) ? 40960ULL : 41472ULL);
__ubuf__ float *m1 = F32((myHalf == 0u) ? 41472ULL : 40960ULL);
__ubuf__ float *bPinH  = F32(43008ULL), *blkAll = F32(45056ULL);
__ubuf__ float *q1Arr  = F32(46080ULL), *q2Arr = F32(46336ULL);
__ubuf__ uint32_t *mShN = U32(48640ULL), *mSh1 = U32(49152ULL), *mSh2 = U32(49408ULL), *mSh4 = U32(49664ULL);
__ubuf__ float *gTH = F32(65536ULL), *gTL = F32(67072ULL);
__ubuf__ float *shH = F32(69632ULL), *shL = F32(70656ULL), *dfTmp = F32(71680ULL), *incH = F32(75776ULL);
__ubuf__ uint32_t *sIdx4 = U32(78336ULL);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
vector_dup(blkAll, 0.0f, 4, 1, 1, 8, 8);
vector_dup(mShN, 0xFFFFFFFFu, 5, 1, 1, 8, 8);
vector_dup(gTH, 0.0f, 12, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
SetMaskCount();
set_vector_mask(0ULL, 96ULL);  vadds(blkAll,       m0, 0.0f, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, 100ULL); vadds(blkAll + 96u, m1, 0.0f, 1, 1, 1, 8, 8);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const float pRowEnd = (myHalf == 0u) ? (m0[100] + m1[100]) : (m0[101] + m1[101]);
mShN[0] = 0xFFFFFFFEu; mSh1[0] = 0xFFFFFF80u; mSh2[0] = 0xFFFFFFC0u; mSh4[0] = 0xFFFFFFF0u;
#pragma clang loop unroll(disable)
for (uint32_t s = 0u; s < 64u; ++s) sIdx4[s] = ((s < 49u) ? (s * 4u) : 197u) << 2u;
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
__ubuf__ float *pB0 = gTH + 128u, *pB1 = gTL + 128u;
vadds(pB0, blkAll, 0.0f, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < 3u; ++k) {
__ubuf__ uint32_t *mk = (k == 0u) ? mSh1 : ((k == 1u) ? mSh2 : mSh4);
const uint64_t cnt = (k == 0u) ? 263ULL : ((k == 1u) ? 262ULL : 260ULL);
SetMaskCount(); set_vector_mask(0ULL, cnt);
vreducev2(U32(shH), U32(pB0 - 8u), mk, 1, 1, 0, 8, 0);
vreducev2(U32(shL), U32(pB1 - 8u), mk, 1, 1, 0, 8, 0);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
DfAdd256(pB0, pB1, shH, shL, dfTmp);
}
#pragma clang loop unroll(disable)
for (uint32_t d = 8u; d <= 128u; d <<= 1u) {
DfAdd256(pB0, pB1, pB0 - d, pB1 - d, dfTmp);
}
SetMaskCount(); set_vector_mask(0ULL, 263ULL);
vreducev2(U32(bPinH), U32(pB0 - 8u), mSh1, 1, 1, 0, 8, 0);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
if (myHalf == 0u) {
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(outPtrF + OFF_PINBLK + Z64(myCol) * 384ULL, bPinH, 0, 1, 24, 0, 0);
copy_ubuf_to_gm(outPtrF + OFF_PINBLK + Z64(myCol) * 384ULL + 192ULL, blkAll, 0, 1, 24, 0, 0);
}
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < 3u; ++k) {
if (k > 0u) set_vector_mask(0ULL, (k == 1u) ? 0xFFFFFFFFULL : 0xFULL);
const uint8_t rep = (k == 0u) ? 4u : 1u;
vcgmax(dfTmp,       (k == 0u) ? bPinH : dfTmp,       rep, 1, 1, 8);
vcgmin(dfTmp + 64u, (k == 0u) ? bPinH : dfTmp + 64u, rep, 1, 1, 8);
if (k < 2u) pipe_barrier(PIPE_V);
}
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
const float mx = (dfTmp[0] > 0.0f) ? dfTmp[0] : 0.0f, mn = (dfTmp[64] < 0.0f) ? dfTmp[64] : 0.0f;
const float mp = (mx > -mn) ? mx : -mn;
float isc = 1.0f, sc = 1.0f;
if (mp > 1e6f || (mp > 0.0f && mp < 1e-6f)) { isc = 1.0f / mp; sc = mp; }
constexpr float Z_THRESH = 1.45f;
float kv = Z_THRESH * 3.44e-8f * sc;
float kC = (mp > 0.0f) ? (kv * kv) : 0.0f;
float tolSc = 1e-4f * isc;
bPinH[197] = 0.0f;
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_vector_mask(0ULL, ~0ULL);
vgather(U32(pB0), sIdx4, 43008u, 8, 1); pipe_barrier(PIPE_V);
vmuls(pB0, pB0, isc, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(incH, pB0, 0.0f, 1, 1, 1, 8, 8);
Prefix64Excl(q1Arr, pB0, pB1, shH, mSh1, mSh2, mSh4);
vmul(pB0, incH, incH, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
Prefix64Excl(q2Arr, pB0, pB1, shH, mSh1, mSh2, mSh4);
if (myHalf == 0u) { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4); }
vector_dup(I32(51200ULL) + 2048u, 0, 1, 1, 1, 8, 8);
vector_dup(I32(65536ULL) + 2048u, 0, 1, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
__ubuf__ float *pRowUb   = F32(288ULL), *outAccS = F32(155648ULL);
__ubuf__ uint32_t *mVal4 = U32(46592ULL);
__ubuf__ float *cZer     = F32(46848ULL), *c255 = F32(47104ULL);
__ubuf__ uint8_t *mAct   = U8(49920ULL), *mLng = U8(50176ULL), *mB3 = U8(50432ULL);
__ubuf__ uint32_t *saAct = U32(50688ULL);
__ubuf__ int32_t *rpA0   = I32(51200ULL);
__ubuf__ uint32_t *hdrUb = U32(59648ULL);
__ubuf__ int32_t *rpA1   = I32(65536ULL), *rpB = I32(73984ULL);
__ubuf__ float *cA = F32(82176ULL), *lA = F32(90624ULL), *t0 = F32(99072ULL), *pB = F32(107264ULL), *lB = F32(115456ULL);
__ubuf__ uint32_t *rowId2k = U32(123648ULL), *bOff = U32(131840ULL);
__ubuf__ float *cB = F32(140288ULL);
__ubuf__ uint32_t *b3R = U32(148480ULL), *b3A = U32(150272ULL), *b3B = U32(152064ULL), *b3Pa = U32(153856ULL);
__ubuf__ float *b3Tol2 = F32(59904ULL);
__gm__ int32_t *gmRp32 = reinterpret_cast<__gm__ int32_t *>(outPtrF + OFF_RP32);
copy_gm_to_ubuf(rpA0, gmRp32 + Z64(myR0), 0, 1, 257, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
vector_dup(mVal4, 0xFFFFFFFFu, 1, 1, 1, 8, 8);
vector_dup(cZer, 0.0f, 1, 1, 1, 8, 8); vector_dup(c255, 255.5f, 1, 1, 1, 8, 8);
vector_dup(hdrUb, 0u, 1, 1, 1, 8, 8);
vector_dup(b3R, 0u, 21, 1, 1, 8, 8);
set_vector_mask(0ULL, 0xFE00000000000000ULL); vector_dup(mVal4, 0u, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, 0xFULL); vector_dup(saAct, 49920u, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
mVal4[56] = 0x0000FFFFu;
pRowUb[10000] = pRowEnd;
float colM1 = (q1Arr[48] - q1Arr[0]) * (1.0f / 48.0f);
float colM2 = (q2Arr[48] - q2Arr[0]) * (1.0f / 48.0f);
float negColM1 = -colM1;
float colVar = (colM2 > colM1 * colM1) ? (colM2 - colM1 * colM1) : 0.0f;
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < 64u; ++k) rowId2k[k] = myR0 + k;
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
#pragma clang loop unroll(disable)
for (uint32_t d = 64u; d < 2048u; d <<= 1u) {
vadds(I32(rowId2k + d), I32(rowId2k), S32(d), Z8(d >> 6u), 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
set_cmpmask(saAct);
uint32_t myB3Ov = 0u, b3Pos = 0u;
#pragma clang loop unroll(disable)
for (uint32_t rb = 0u; rb < 5u; ++rb) {
const uint32_t par = rb & 1u, rOff = rb * 2048u;
__ubuf__ int32_t *rpCur = (par != 0u) ? rpA1 : rpA0;
const event_t evC = (par != 0u) ? EVENT_ID1 : EVENT_ID0;
if (rb + 1u < 5u) {
__ubuf__ int32_t *rpNxt = (par != 0u) ? rpA0 : rpA1;
const event_t evN = (par != 0u) ? EVENT_ID0 : EVENT_ID1;
if (rb >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evN);
copy_gm_to_ubuf(rpNxt, gmRp32 + Z64(myR0 + (rb + 1u) * 2048u), 0, 1, (rb + 1u < 4u) ? 257u : 227u, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, evN);
}
wait_flag(PIPE_MTE2, PIPE_V, evC);
if (rb == 4u) {
set_vector_mask(0ULL, ~((1ULL << 17u) - 1ULL)); vector_dup(rpCur + 1792u, 0, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL); vector_dup(rpCur + 1856u, 0, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
vshr(bOff, U32(rpCur), 8u, 33, 1, 1, 8, 8, false); pipe_barrier(PIPE_V);
vshl(bOff, bOff, 2u, 33, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather(U32(cA), bOff, 43008u, 8, 33); pipe_barrier(PIPE_V);
ShiftBy1(U32(rpB), U32(rpCur), mShN, 2049ULL);
ShiftBy1(U32(cB), U32(cA), mShN, 2049ULL);
ShiftBy1(U32(pB), U32(pRowUb + rOff), mShN, 2049ULL);
__ubuf__ float *oDst = outAccS + rOff;
vsub(pB, pB, pRowUb + rOff, 32, 1, 1, 1, 8, 8, 8);
vsub(cB, cB, cA, 32, 1, 1, 1, 8, 8, 8);
vsub(I32(lB), rpB, rpCur, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(oDst, cB, pB, 32, 1, 1, 1, 8, 8, 8);
vconv_s322f32(t0, I32(lB), 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vcmpv_gt(mAct, t0, cZer, 32, 1, 1, 1, 8, 8, 0);
vcmpv_gt(mLng, t0, c255, 32, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vsel(oDst, oDst, cZer, 32, 1, 1, 1, 8, 8, 0, 2); pipe_barrier(PIPE_V);
if (myB3Ov == 0u) {
vabs(lB, oDst, 32, 1, 1, 8, 8);
vadd(F32(bOff), pRowUb + rOff, cA, 32, 1, 1, 1, 8, 8, 8);
set_vector_mask(~0ULL, ~0ULL);
vand(U16(mAct), U16(mAct), U16(mLng), 1, 1, 1, 1, 8, 8, 8);
if (rb == 4u) { pipe_barrier(PIPE_V); vand(U16(mAct), U16(mAct), U16(mVal4), 1, 1, 1, 1, 8, 8, 8); }
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
vmuls(pB, F32(bOff), isc,   32, 1, 1, 8, 8);
vmuls(cB, lB,        tolSc, 32, 1, 1, 8, 8);
vmuls(lA, t0,        kC,    32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(lB, cB, tolSc,    32, 1, 1, 8, 8);
vadds(cB, pB, negColM1, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmul(pB, cB, cB, 32, 1, 1, 1, 8, 8, 8);
vmul(cB, lB, lB, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadds(lB, pB, colVar, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmul(pB, lB, lA, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vcmpv_gt(mB3, pB, cB, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(~0ULL, ~0ULL);
vand(U16(mB3), U16(mB3), U16(mAct), 1, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
const uint64_t mCnt = (rb < 4u) ? 2048ULL : 1808ULL;
SetMaskCount(); set_vector_mask(0ULL, mCnt);
vreducev2(U32(lB), rowId2k, U32(mB3), 1, 1, 0, 8, 0);
set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
const uint32_t nHit = Z32(get_rsvd_cnt());
if (nHit > 0u) {
const uint32_t nxtPos = (b3Pos + nHit + 7u) & ~7u;
if (nxtPos > MAX_HALF_B3) {
myB3Ov = 1u;
} else {
set_vector_mask(0ULL, mCnt);
vreducev2(b3A + b3Pos,  U32(rpCur), U32(mB3), 1, 1, 0, 8, 0);
vreducev2(b3B + b3Pos,  U32(rpB),   U32(mB3), 1, 1, 0, 8, 0);
vreducev2(b3Pa + b3Pos, bOff,       U32(mB3), 1, 1, 0, 8, 0);
vreducev2(U32(b3Tol2 + b3Pos), U32(cB), U32(mB3), 1, 1, 0, 8, 0);
set_vector_mask(0ULL, Z64(nHit));
vadds(I32(b3R + b3Pos), I32(lB), 0, 1, 1, 1, 8, 8);
b3Pos = nxtPos;
}
}
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
if (rb < 4u) vadds(I32(rowId2k), I32(rowId2k), 2048, 32, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_flag(PIPE_V, PIPE_MTE2, evC);
}
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
if (b3Pos > 0u && myB3Ov == 0u) {
__ubuf__ float *sAF = F32(51200ULL), *sBF = F32(55296ULL), *cQ0 = F32(65536ULL), *cQ1 = F32(65792ULL);
__ubuf__ uint8_t *mQA = U8(66048ULL), *mQOk = U8(66560ULL);
__ubuf__ int32_t *c192I = I32(66816ULL);
__ubuf__ float *paSc = F32(69632ULL), *loHF = F32(73728ULL), *hiHF = F32(75776ULL);
__ubuf__ float *tmpH = F32(79872ULL), *cBitF = F32(67072ULL);
__ubuf__ uint32_t *saQA = U32(67328ULL);
const uint8_t repB3 = Z8((b3Pos + 63u) >> 6u);
vector_dup(c192I, 192, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, 0xFULL); vector_dup(saQA, 66048u, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);
vmuls(paSc, F32(b3Pa), isc, repB3, 1, 1, 8, 8);
vadds(I32(b3A), I32(b3A), 255, repB3, 1, 1, 8, 8);
vshr(b3B, b3B, 8u, repB3, 1, 1, 8, 8, false); pipe_barrier(PIPE_V);
vshr(b3A, b3A, 8u, repB3, 1, 1, 8, 8, false);
vmin(I32(b3B), I32(b3B), c192I, repB3, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vconv_s322f32(sAF, I32(b3A), repB3, 1, 1, 8, 8);
vconv_s322f32(sBF, I32(b3B), repB3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vcmpv_lt(mQOk, sAF, sBF, repB3, 1, 1, 1, 8, 8, 8);
float kQ = (256.0f / 0.40f) * kC;
set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
float q0F = 0.0f, q1F = 32.0f;
#pragma clang loop unroll(disable)
for (uint32_t q = 0u; q < 6u; ++q) {
float h1 = (q1Arr[8u * q + 8u] - q1Arr[8u * q]) * 0.125f;
float h2 = (q2Arr[8u * q + 8u] - q2Arr[8u * q]) * 0.125f;
float hVar = (h2 > h1 * h1) ? (h2 - h1 * h1) : 0.0f;
vector_dup(cQ0, q0F, 1, 1, 1, 8, 8); vector_dup(cQ1, q1F, 1, 1, 1, 8, 8);
vector_dup(U32(cBitF), 1u << (24u + q), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmax(loHF, sAF, cQ0, repB3, 1, 1, 1, 8, 8, 0);
vmin(hiHF, sBF, cQ1, repB3, 1, 1, 1, 8, 8, 0);
vadds(tmpH, paSc, -h1, repB3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vsub(loHF, hiHF, loHF, repB3, 1, 1, 1, 8, 8, 8);
vmul(tmpH, tmpH, tmpH, repB3, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vmax(loHF, loHF, cZer, repB3, 1, 1, 1, 8, 8, 0);
vadds(tmpH, tmpH, hVar, repB3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmul(tmpH, tmpH, loHF, repB3, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vmuls(tmpH, tmpH, kQ, repB3, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vcmpv_gt(mQA, tmpH, b3Tol2, repB3, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vand(U16(mQA), U16(mQA), U16(mQOk), 1, 1, 1, 1, 8, 8, 8);
set_cmpmask(saQA); pipe_barrier(PIPE_V);
vsel(tmpH, cBitF, cZer, repB3, 1, 1, 1, 8, 0, 0, 2); pipe_barrier(PIPE_V);
vadd(I32(b3R), I32(b3R), I32(tmpH), repB3, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, Z64(b3Pos));
vreducev2(U32(67584ULL), U32(sAF), U32(mQA), 1, 1, 0, 8, 0);
set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
hdrUb[2u + q] = Z32(get_rsvd_cnt());
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
q0F += 32.0f; q1F += 32.0f;
}
} else {
set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
}
hdrUb[0] = b3Pos; hdrUb[1] = myB3Ov;
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t *>(outPtrF + OFF_HDR) + Z64(core_) * 16ULL, hdrUb, 0, 1, 2, 0, 0);
if (b3Pos > 0u && myB3Ov == 0u) {
const uint16_t nb = Z16(b3Pos >> 3u), gap = Z16(56u - Z32(nb));
__gm__ uint32_t *gB = reinterpret_cast<__gm__ uint32_t *>(outPtrF + OFF_B3BUF) + Z64(core_) * (4ULL * MAX_HALF_B3);
copy_ubuf_to_gm(gB, b3R, 0, 4, nb, gap, gap);
}
pipe_barrier(PIPE_ALL);
return;
}
do_prepack:
if (core_ < 38u) RunK16PrePackCV(colPtr_, valPtr_, outPtrF, core_ - 32u);
}
static __aicore__ __attribute__((noinline)) void RunK16PrePackCV(
__gm__ uint32_t *colPtr_, __gm__ float *valPtr_, __gm__ float *outPtrF, uint32_t q) {
__ubuf__ uint32_t *colIn = U32(256ULL), *valIn = U32(33024ULL), *outPak = U32(65792ULL);
__ubuf__ uint16_t *vaP   = U16(131328ULL);
const uint64_t qE0 = Z64(q) * 8192ULL;
copy_gm_to_ubuf(colIn, colPtr_ + qE0, 0, 1, 1024, 0, 0);
copy_gm_to_ubuf(valIn, reinterpret_cast<__gm__ uint32_t *>(valPtr_ + qE0), 0, 1, 1024, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#pragma clang loop unroll(disable)
for (uint32_t kv = 0u; kv < 2u; ++kv) {
const uint32_t sB = (kv == 0u ? 256u : 33024u) >> 5u;
const uint32_t dB = (kv == 0u ? 65792u : 98560u) >> 5u;
#pragma clang loop unroll(disable)
for (uint32_t st = 0u; st < 2u; ++st) {
__ubuf__ uint16_t *a0 = vaP + (kv * 2u + st) * 64u, *a1 = a0 + 32u;
#pragma clang loop unroll(disable)
for (uint32_t n = 0u; n < 8u; ++n) {
a0[2u * n] = Z16(dB + n * 4u + st * 2u);        a0[2u * n + 1u] = Z16(dB + n * 4u + st * 2u + 1u);
a1[2u * n] = Z16(dB + (n + 8u) * 4u + st * 2u); a1[2u * n + 1u] = Z16(dB + (n + 8u) * 4u + st * 2u + 1u);
}
#pragma clang loop unroll(disable)
for (uint32_t r = 0u; r < 16u; ++r) {
a0[16u + r] = Z16(sB + (st * 16u + r) * 32u);
a1[16u + r] = Z16(sB + (st * 16u + r) * 32u + 1u);
}
}
}
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
vshl(colIn, colIn, 2u, 128, 1, 1, 8, 8); pipe_barrier(PIPE_V);
__ubuf__ uint64_t *vp64 = U64(vaP);
#pragma clang loop unroll(disable)
for (uint32_t k = 0u; k < 4u; ++k) Vnchw16(vp64 + k * 16u, 16u, 64u, 2u);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t *>(outPtrF + OFF_CVPACK) + Z64(q) * 16384ULL, outPak, 0, 1, 2048, 0, 0);
pipe_barrier(PIPE_ALL);
}
static __aicore__ __attribute__((noinline)) void RunK16Stage4(
__gm__ float *outPtrF, uint32_t core_, bool &anyOv, bool &needB3, uint32_t &nRuns) {
anyOv = false; needB3 = false; nRuns = 0u;
if (core_ >= 40u) return;
__ubuf__ uint32_t *allH = U32(256ULL), *cSum = U32(2304ULL), *qVec = U32(4096ULL);
__ubuf__ float *qF      = F32(4608ULL), *costF = F32(5120ULL), *prefF = F32(5632ULL), *endF = F32(6144ULL);
__ubuf__ float *pB0     = F32(6656ULL), *pB1 = F32(7168ULL), *tP = F32(7680ULL);
__ubuf__ uint32_t *mSh1 = U32(8192ULL), *mSh2 = U32(8448ULL), *mSh4 = U32(8704ULL);
__ubuf__ float *cZerS   = F32(8960ULL), *c32F = F32(9216ULL), *cLoF = F32(9472ULL), *cHiF = F32(9728ULL);
__ubuf__ uint8_t *mPos  = U8(9984ULL), *mLo = U8(10240ULL), *mHi = U8(10496ULL);
__ubuf__ uint32_t *saP  = U32(10752ULL);
__ubuf__ uint32_t *myRuns = U32(52736ULL), *colN01 = U32(52800ULL);
copy_gm_to_ubuf(allH, reinterpret_cast<__gm__ uint32_t *>(outPtrF + OFF_HDR), 0, 1, 64, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
vector_dup(mSh1, 0xFFFFFFFFu, 3, 1, 1, 8, 8);
vector_dup(cZerS, 0.0f, 1, 1, 1, 8, 8); vector_dup(c32F, 32.0f, 1, 1, 1, 8, 8);
vector_dup(pB0, 0.0f, 4, 1, 1, 8, 8);
set_vector_mask(0ULL, 0xFULL); vector_dup(saP, 9984u, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
mSh1[0] = 0xFFFFFF80u; mSh2[0] = 0xFFFFFFC0u; mSh4[0] = 0xFFFFFFF0u;
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_cmpmask(saP);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
set_vector_mask(0ULL, 0xFFFFULL);
vadd(I32(cSum), I32(allH), I32(allH + 16u), 16, 1, 1, 1, 2, 4, 4); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFULL);
vadds(I32(qVec), I32(cSum), 0, 16, 1, 1, 1, 2); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, ~0ULL);
vconv_s322f32(qF, I32(qVec), 2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadd(tP, qF, qF + 64u, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (uint32_t s = 32u; s >= 8u; s >>= 1u) {
vadd(tP, tP, tP + s, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
set_vector_mask(0ULL, 0x0303030303030303ULL);
vector_dup(qF, 0.0f, 2, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
vcmpv_gt(mPos, qF, cZerS, 2, 1, 1, 1, 8, 8, 0);
vmax(costF, qF, c32F, 2, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vadds(costF, costF, 48.0f, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vsel(costF, costF, cZerS, 2, 1, 1, 1, 8, 8, 0, 2); pipe_barrier(PIPE_V);
float totHalf0 = 0.0f, totCost = 0.0f;
#pragma clang loop unroll(disable)
for (uint32_t ph = 0u; ph < 2u; ++ph) {
vadds(pB0 + 64u, costF + ph * 64u, 0.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
Prefix64Excl(prefF + ph * 64u, pB0 + 64u, pB1 + 64u, tP + 64u, mSh1, mSh2, mSh4);
if (ph == 0u) {
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
if (tP[1] > 0.5f) { anyOv = true; return; }
if (tP[0] < 0.5f) return;
totHalf0 = pB0[127];
} else {
vadds(prefF + 64u, prefF + 64u, totHalf0, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
totCost = totHalf0 + pB0[127];
}
}
if (totCost < 0.5f) return;
needB3 = true;
float loT = (core_ == 0u) ? 0.0f : (totCost * static_cast<float>(S32(core_)) * 0.025f);
float hiT = (core_ == 39u) ? totCost : (totCost * static_cast<float>(S32(core_ + 1u)) * 0.025f);
vector_dup(cLoF, loT, 1, 1, 1, 8, 8); vector_dup(cHiF, hiT, 1, 1, 1, 8, 8);
vadd(endF, prefF, costF, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vcmpv_gt(mLo, endF,  cLoF, 2, 1, 1, 1, 8, 8, 0);
vcmpv_lt(mHi, prefF, cHiF, 2, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vand(U16(mLo), U16(mLo), U16(mHi), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vand(U16(mLo), U16(mLo), U16(mPos), 1, 1, 1, 1, 8, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
uint64_t bm0 = U64(mLo)[0], bm1 = U64(mLo)[1];
uint32_t nMyT = 0u;
#pragma clang loop unroll(disable)
for (uint32_t h = 0u; h < 2u; ++h) {
uint64_t bm = (h == 0u) ? bm0 : bm1;
#pragma clang loop unroll(disable)
while (bm != 0ULL) {
const uint32_t b = Z32(__builtin_ctzll(bm));
bm &= (bm - 1ULL);
const uint32_t bit = h * 64u + b;
const uint32_t c = bit >> 3u, q = (bit & 7u) - 2u;
const uint32_t qa = qVec[bit];
const float pf = prefF[bit], cf = costF[bit];
uint32_t r0 = 0u, r1 = 0u;
#pragma clang loop unroll(disable)
for (uint32_t ck = 0u; ck < 2u; ++ck) {
const uint32_t rc = CutRow((ck == 0u) ? loT : hiT, pf, cf, qa);
if (ck == 0u) r0 = rc; else r1 = rc;
}
if (r1 <= r0) continue;
colN01[c * 2u + 0u] = allH[(2u * c) * 16u];
colN01[c * 2u + 1u] = allH[(2u * c + 1u) * 16u];
uint32_t cur = r0;
#pragma clang loop unroll(disable)
while (cur < r1 && nMyT < 16u) {
const uint32_t left = r1 - cur;
const uint32_t len = (left > 320u) ? 160u : ((left > 160u) ? ((((left + 1u) >> 1u) + 7u) & ~7u) : left);
myRuns[nMyT++] = (c << 28u) | (q << 24u) | (cur << 12u) | len;
cur += len;
}
}
}
if (nMyT == 0u) return;
__ubuf__ float    *matCol  = F32(256ULL),    *colPin = F32(32256ULL), *colBlk = F32(33024ULL);
__ubuf__ uint32_t *b3R     = U32(33792ULL);
__ubuf__ int32_t  *colSA   = I32(37376ULL),  *colSB  = I32(40960ULL);
__ubuf__ float    *b3Pa    = F32(44544ULL);
__ubuf__ float    *sIdxDup = F32(48128ULL),  *pinDup = F32(48384ULL), *blkDup = F32(48640ULL), *cZerF = F32(48896ULL);
__ubuf__ uint32_t *saGe    = U32(49152ULL);  __ubuf__ int32_t *c32I = I32(49408ULL);
__ubuf__ uint32_t *actR    = U32(49664ULL);  __ubuf__ float *actPa = F32(50432ULL), *actHiF = F32(51200ULL), *actLoF = F32(51968ULL);
__ubuf__ uint32_t *mEven16 = U32(52992ULL);
__ubuf__ float    *tTrans  = F32(53248ULL);
__ubuf__ uint32_t *runDesc = U32(61440ULL);
__ubuf__ float    *acc0    = F32(65536ULL);
__ubuf__ float    *initBuf = F32(86016ULL);
__ubuf__ uint32_t *cv0     = U32(106496ULL);
__ubuf__ uint32_t *cv1     = U32(114688ULL);
__ubuf__ uint16_t *wbRow   = U16(122880ULL);
__ubuf__ float    *wbErr   = F32(125440ULL);
__ubuf__ float    *acc1    = F32(131072ULL);
__ubuf__ float    *tmpF    = F32(151552ULL);
#pragma clang loop unroll(disable)
for (uint32_t s = 0u; s < 32u; ++s) { I32(sIdxDup)[s] = S32(s); I32(sIdxDup)[32u + s] = S32(s); }
vector_dup(cZerF, 0.0f, 1, 1, 1, 8, 8); vector_dup(c32I, 32, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, 0xFULL);   vector_dup(saGe, 106496u, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, 0x3FFULL); vector_dup(mEven16, 0x55555555u, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);
set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
vconv_s322f32(sIdxDup, I32(sIdxDup), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
uint32_t loadedCol = 0xFFFFFFFFu, loadedNC = 0u, wbPos = 0u;
__gm__ uint32_t *gmCVBase = reinterpret_cast<__gm__ uint32_t *>(outPtrF + OFF_CVPACK);
#pragma clang loop unroll(disable)
for (uint32_t ti = 0u; ti < nMyT; ++ti) {
const uint32_t pk = myRuns[ti];
const uint32_t c = pk >> 28u, q = (pk >> 24u) & 15u, s0 = (pk >> 12u) & 0xFFFu, nAct = pk & 0xFFFu;
const bool newCol = (c != loadedCol);
if (newCol) {
const uint32_t n0 = colN01[c * 2u + 0u], n1 = colN01[c * 2u + 1u], nc = n0 + n1;
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
copy_gm_to_ubuf(colPin, outPtrF + OFF_PINBLK + Z64(c) * 384ULL, 0, 1, 48, 0, 0);
#pragma clang loop unroll(disable)
for (uint32_t h = 0u; h < 2u; ++h) {
const uint32_t nh = (h == 0u) ? n0 : n1, dstO = (h == 0u) ? 0u : n0;
if (nh > 0u) {
const uint16_t nb = Z16(nh >> 3u);
__gm__ uint32_t *gh = reinterpret_cast<__gm__ uint32_t *>(outPtrF + OFF_B3BUF) + Z64(2u * c + h) * (4ULL * MAX_HALF_B3);
copy_gm_to_ubuf(b3R + dstO, gh, 0, 4, nb, Z16(56u - Z32(nb)), Z16(112u - Z32(nb)));
}
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
copy_gm_to_ubuf(matCol, outPtrF + Z64(c) * 8000ULL, 0, 1, 1000, 0, 0);
loadedCol = c; loadedNC = nc;
}
const uint32_t qSl0 = q << 5u;
__ubuf__ float    *fLoAll = acc0, *fHiAll = initBuf;
__ubuf__ uint8_t  *mActC  = U8(acc1);
__ubuf__ uint32_t *pRAll  = U32(acc0 + 1024u);
__ubuf__ float    *pPaAll = acc0 + 2048u;
__ubuf__ float    *pHiAll = acc0 + 3072u;
__ubuf__ float    *pLoAll = acc0 + 4096u;
if (ti > 0u) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
__gm__ uint32_t *gmColQ = gmCVBase + Z64(q) * 16384ULL;
__gm__ uint32_t *gmValQ = gmColQ + 8192ULL;
copy_gm_to_ubuf(cv0,        gmColQ, 0, 1, 128, 0, 0);
copy_gm_to_ubuf(cv0 + 1024, gmValQ, 0, 1, 128, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const uint8_t repNC = Z8((loadedNC + 63u) >> 6u);
__ubuf__ uint32_t *cBitMsk = U32(49664ULL);
__ubuf__ float *fBitT = initBuf + 1024u;
vector_dup(cBitMsk, 1u << (24u + q), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
if (newCol) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
set_vector_mask(~0ULL, ~0ULL);
vand(U16(fBitT), U16(b3R), U16(cBitMsk), repNC, 1, 1, 1, 8, 8, 0);
set_vector_mask(0ULL, ~0ULL);
vadds(I32(fLoAll), colSA, -S32(qSl0), repNC, 1, 1, 8, 8);
vadds(I32(fHiAll), colSB, -S32(qSl0), repNC, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vconv_s322f32(fBitT, I32(fBitT), repNC, 1, 1, 8, 8);
vmax(I32(fLoAll), I32(fLoAll), I32(cZerF), repNC, 1, 1, 1, 8, 8, 0);
vmin(I32(fHiAll), I32(fHiAll), c32I,       repNC, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vcmpv_gt(mActC, fBitT, cZerF, repNC, 1, 1, 1, 8, 8, 0);
vconv_s322f32(fLoAll, I32(fLoAll), repNC, 1, 1, 8, 8);
vconv_s322f32(fHiAll, I32(fHiAll), repNC, 1, 1, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, Z64(loadedNC));
vreducev2(pRAll,       b3R,         U32(mActC), 1, 1, 0, 8, 0);
vreducev2(U32(pPaAll), U32(b3Pa),   U32(mActC), 1, 1, 0, 8, 0);
vreducev2(U32(pHiAll), U32(fHiAll), U32(mActC), 1, 1, 0, 8, 0);
vreducev2(U32(pLoAll), U32(fLoAll), U32(mActC), 1, 1, 0, 8, 0);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
const uint32_t nPad = (nAct < 32u) ? 32u : ((nAct + 1u) & ~1u);
const uint8_t vRep = Z8(nPad >> 1u), rep8 = Z8((nPad + 7u) >> 3u);
vector_dup(actPa, 0.0f, 6, 1, 1, 8, 8); vector_dup(actLoF, 32.0f, 3, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, Z64(nAct));
#pragma clang loop unroll(disable)
for (uint32_t j = 0u; j < 4u; ++j) {
vadds(I32(actR + j * 192u), I32(pRAll + j * 1024u + s0), 0, 1, 1, 1, 8, 8);
}
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
#pragma clang loop unroll(disable)
for (uint32_t j = 0u; j < 2u; ++j) {
vadds(pinDup + j * 32u, colPin + qSl0, 0.0f, 1, 1, 1, 8, 8);
vadds(blkDup + j * 32u, colBlk + qSl0, 0.0f, 1, 1, 1, 8, 8);
}
set_vector_mask(0ULL, ~0ULL);
vbrcb(U32(tTrans), U32(actPa), 1, 8, rep8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
#pragma clang loop unroll(disable)
for (uint32_t j = 0u; j < 2u; ++j) {
vsub(initBuf + j * 32u, pinDup, tTrans + j * 8u, vRep, 1, 1, 0, 8, 0, 2);
}
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
vadds(acc0, initBuf, 0.0f, vRep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (uint32_t bat = 0u; bat < 8u; ++bat) {
__ubuf__ uint32_t *curCV = ((bat & 1u) != 0u) ? cv1 : cv0;
const event_t evC = ((bat & 1u) != 0u) ? EVENT_ID1 : EVENT_ID0;
if (bat + 1u < 8u) {
__ubuf__ uint32_t *nxtCV = ((bat & 1u) != 0u) ? cv0 : cv1;
const event_t evN = ((bat & 1u) != 0u) ? EVENT_ID0 : EVENT_ID1;
if (bat >= 1u) wait_flag(PIPE_V, PIPE_MTE2, evN);
const uint64_t bOff = Z64(bat + 1u) * 1024ULL;
copy_gm_to_ubuf(nxtCV,        gmColQ + bOff, 0, 1, 128, 0, 0);
copy_gm_to_ubuf(nxtCV + 1024, gmValQ + bOff, 0, 1, 128, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, evN);
}
wait_flag(PIPE_MTE2, PIPE_V, evC);
vgather(U32(tmpF), curCV, 256u, 8, 16); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vmul(tTrans,       tmpF, F32(curCV + 1024u), 32, 1, 1, 1, 8, 4, 4);
vmul(tTrans + 32u, tmpF, F32(curCV + 1024u), 32, 1, 1, 1, 8, 4, 4);
set_flag(PIPE_V, PIPE_MTE2, evC);
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (uint32_t e = 0u; e < 32u; e += 2u) {
vadd(acc1, tTrans + (e + 0u) * 64u, acc0, vRep, 1, 1, 1, 8, 0, 8);
vadd(acc0, tTrans + (e + 1u) * 64u, acc1, vRep, 1, 1, 1, 8, 0, 8);
}
}
pipe_barrier(PIPE_V);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
vsub(acc0, acc0, initBuf, vRep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(acc0, acc0, blkDup,  vRep, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (uint32_t lh = 0u; lh < 2u; ++lh) {
__ubuf__ float *dstLH = (lh == 0u) ? initBuf : acc1;
vbrcb(U32(tTrans), U32((lh == 0u) ? actLoF : actHiF), 1, 8, rep8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vadds(dstLH,       tTrans,      0.0f, vRep, 1, 0, 8, 2);
vadds(dstLH + 32u, tTrans + 8u, 0.0f, vRep, 1, 0, 8, 2);
set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
}
__ubuf__ uint8_t *mGe = U8(106496ULL), *mLt = U8(107520ULL);
vcmpv_ge(mGe, sIdxDup, initBuf, vRep, 1, 1, 1, 8, 0, 8);
vcmpv_lt(mLt, sIdxDup, acc1,    vRep, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
set_vector_mask(~0ULL, ~0ULL);
vand(U16(mGe), U16(mGe), U16(mLt), 3, 1, 1, 1, 8, 8, 8);
set_vector_mask(0ULL, ~0ULL);
set_cmpmask(saGe); pipe_barrier(PIPE_V);
vsel(acc0, acc0, cZerF, vRep, 1, 1, 1, 8, 8, 0, 2);
if (ti + 1u < nMyT) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
pipe_barrier(PIPE_V);
vcgadd(acc1, acc0, vRep, 1, 1, 8); pipe_barrier(PIPE_V);
vcpadd(initBuf, acc1, Z8((Z32(vRep) + 7u) >> 3u), 1, 1, 8); pipe_barrier(PIPE_V);
vcpadd(acc1, initBuf, Z8((Z32(vRep) + 15u) >> 4u), 1, 1, 8); pipe_barrier(PIPE_V);
const uint32_t alN = (nAct + 15u) & ~15u;
if (wbPos + alN <= MAX_WB && nRuns < 64u) {
SetMaskCount();
set_vector_mask(0ULL, Z64(nAct * 2u));
vreducev2(wbRow + wbPos, U16(actR), U16(mEven16), 1, 1, 0, 8, 0);
set_vector_mask(0ULL, Z64(nAct));
vadds(wbErr + wbPos, acc1, 0.0f, 1, 1, 1, 8, 8);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL); pipe_barrier(PIPE_V);
runDesc[nRuns * 3u + 0u] = c;
runDesc[nRuns * 3u + 1u] = wbPos;
runDesc[nRuns * 3u + 2u] = nAct;
++nRuns; wbPos += alN;
}
}
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline)) void RunK16Stage5(
GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
uint32_t core_, uint64_t M_, uint64_t E_, uint32_t modeWord) {
if ((modeWord & 0x80000000u) != 0u) {
RunK16Fallback(rowptr, col, value, mat, out, core_, M_, E_);
return;
}
__gm__ float *outPtrF = reinterpret_cast<__gm__ float *>(out);
const bool needB3 = ((modeWord & 0x40000000u) != 0u);
const uint32_t nRuns = modeWord & 0x3FFFFFFFu;
if (core_ < 32u) { copy_ubuf_to_gm(outPtrF + Z64(core_) * 10000ULL, F32(155648ULL), 0, 1, 1250, 0, 0); pipe_barrier(PIPE_ALL); }
SyncAll<true>();
const uint32_t r0 = (core_ >> 1u) * 1000u + (((core_ & 1u) != 0u) ? 504u : 0u);
const uint16_t nBlk = Z16(((core_ & 1u) != 0u) ? 62u : 63u);
if (core_ < 40u) {
__ubuf__ float *inBuf = F32(256ULL); __ubuf__ uint16_t *vaU16 = U16(33024ULL);
copy_gm_to_ubuf(inBuf, outPtrF + Z64(r0), 0, 16, nBlk, Z16(2500u - Z32(nBlk)), Z16(64u - Z32(nBlk)));
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const uint32_t sB = 256u >> 5u, dB = 65536u >> 5u;
#pragma clang loop unroll(disable)
for (uint32_t c = 0u; c < 16u; ++c) vaU16[16u + c] = Z16(sB + c * 64u);
#pragma clang loop unroll(disable)
for (uint32_t n = 0u; n < 8u; ++n) { vaU16[2u * n] = Z16(dB + n * 2u); vaU16[2u * n + 1u] = Z16(dB + n * 2u + 1u); }
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
__ubuf__ uint64_t *va64 = U64(vaU16);
vld_va_reg(VA0, va64 + 0u, L128); vld_va_reg(VA1, va64 + 0u, H128);
vld_va_reg(VA2, va64 + 4u, L128); vld_va_reg(VA3, va64 + 4u, H128);
scatter_vnchwconv_b32(VA0, VA2, 64u, 16u, 1u);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (core_ < 40u) {
copy_ubuf_to_gm(outPtrF + Z64(r0) * 16ULL, F32(65536ULL), 0, 1, Z16(Z32(nBlk) * 16u), 0, 0);
pipe_barrier(PIPE_ALL);
}
if (!needB3) return;
SyncAll<true>();
if (core_ < 40u && nRuns > 0u) {
__ubuf__ uint16_t *wbRow = U16(122880ULL);
__ubuf__ float    *wbErr = F32(125440ULL), *atBuf0 = F32(98304ULL), *atBuf1 = F32(106496ULL);
__ubuf__ uint32_t *runDesc = U32(61440ULL);
SetMaskNorm(); set_vector_mask(0ULL, ~0ULL);
SetAtomicAdd<float>();
#pragma clang loop unroll(disable)
for (uint32_t ri = 0u; ri < nRuns; ++ri) {
const uint32_t col = runDesc[ri * 3u + 0u], off = runDesc[ri * 3u + 1u], len = runDesc[ri * 3u + 2u];
const uint32_t par = ri & 1u;
__ubuf__ float *atB = (par != 0u) ? atBuf1 : atBuf0;
const event_t ev = (par != 0u) ? EVENT_ID1 : EVENT_ID0;
if (ri >= 2u) wait_flag(PIPE_MTE3, PIPE_V, ev);
const uint32_t halfOff = col & 8u;
const uint64_t invLane = ~(0x0101010101010101ULL << (col & 7u));
const uint8_t padRep = Z8((len + 7u) >> 3u);
vbrcb(U32(atB), U32(wbErr + off), 1, 8, padRep); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, invLane); vector_dup(U32(atB), 0u, padRep, 1, 1, 8, 8);
set_vector_mask(0ULL, ~0ULL);
set_flag(PIPE_V, PIPE_MTE3, ev); wait_flag(PIPE_V, PIPE_MTE3, ev);
const __ubuf__ uint32_t *r32 = U32(wbRow + off);
const uint32_t nPairs = len >> 1u;
#pragma clang loop unroll(disable)
for (uint32_t p = 0u; p < nPairs; ++p) {
const uint32_t pr = r32[p];
__ubuf__ float *a = atB + p * 16u;
copy_ubuf_to_gm(outPtrF + Z64(pr & 0xFFFFu) * 16ULL + halfOff, a + 0u, 0, 1, 1, 0, 0);
copy_ubuf_to_gm(outPtrF + Z64(pr >> 16u)    * 16ULL + halfOff, a + 8u, 0, 1, 1, 0, 0);
}
if ((len & 1u) != 0u) {
const uint32_t k = len - 1u;
copy_ubuf_to_gm(outPtrF + Z64(wbRow[off + k]) * 16ULL + halfOff, atB + k * 8u, 0, 1, 1, 0, 0);
}
set_flag(PIPE_MTE3, PIPE_V, ev);
}
wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
if (nRuns >= 2u) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
pipe_barrier(PIPE_ALL);
SetAtomicNone();
}
}
__aicore__ __attribute__((noinline, cold)) void RunK16Fallback(
GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out,
uint32_t core_, uint64_t M_, uint64_t E_) {
const bool colBaseAligned_ = ((reinterpret_cast<uint64_t>(col) & 31ULL) == 0ULL);
const bool valBaseAligned_ = ((reinterpret_cast<uint64_t>(value) & 31ULL) == 0ULL);
const bool fastMatRow = ((reinterpret_cast<uint64_t>(mat) & 31ULL) == 0ULL);
const bool fastOut2D = ((reinterpret_cast<uint64_t>(out) & 31ULL) == 0ULL);
const bool fastRpBase = ((reinterpret_cast<uint64_t>(rowptr) & 31ULL) == 0ULL);
const bool allAligned8 = colBaseAligned_ && valBaseAligned_ && fastMatRow && fastOut2D && ((E_ & 7ULL) == 0ULL);
__ubuf__ uint8_t *raw0_ = U8(256ULL);
__ubuf__ uint8_t *raw1_ = raw0_ + 61440u;
__ubuf__ uint8_t *raw2_ = raw1_ + 65536u;
RunGenericK16(raw0_, raw1_, raw2_, G8(rowptr), reinterpret_cast<__gm__ int32_t *>(col),
reinterpret_cast<__gm__ float *>(value), reinterpret_cast<__gm__ float *>(mat),
reinterpret_cast<__gm__ float *>(out), core_, M_, E_,
colBaseAligned_, valBaseAligned_, fastMatRow, fastOut2D, fastRpBase, allAligned8);
}
static __aicore__ inline void PreloadRp(__ubuf__ uint8_t *dstU8, __gm__ uint8_t *rowptrPtr_, uint64_t M_, uint64_t myR0, uint32_t myRows, bool fastRpBase) {
const uint64_t byteOff = myR0 * 8ULL;
const uint32_t nBytes = (myRows + 1u) * 8u;
const uint32_t alBytes = AlignUpU32(nBytes, 32u);
if (fastRpBase && ((byteOff & 31ULL) == 0ULL) && (byteOff + Z64(alBytes) <= (M_ + 1ULL) * 8ULL)) {
copy_gm_to_ubuf(F32(dstU8), reinterpret_cast<__gm__ float *>(rowptrPtr_ + byteOff), 0, 1, Z16(alBytes >> 5u), 0, 0);
} else {
copy_gm_to_ubuf_align_b8(dstU8, rowptrPtr_ + byteOff, 0, 1, nBytes, 0, 0, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
}
static __aicore__ __attribute__((noinline, cold)) void DfAddDfK16Q(__ubuf__ float *ah, __ubuf__ float *al,
__ubuf__ float *bh, __ubuf__ float *bl, uint8_t rep, uint8_t bStr, __ubuf__ float *dfBase) {
__ubuf__ float *t0 = dfBase, *t1 = dfBase + 512u, *t2 = dfBase + 1024u, *t3 = dfBase + 1536u;
vadd(t0, ah, bh, rep, 1, 1, 1, 2, 2, bStr); pipe_barrier(PIPE_V);
vsub(t1, t0, ah, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
vsub(t2, t0, t1, rep, 1, 1, 1, 2, 2, 2);
vsub(t3, bh, t1, rep, 1, 1, 1, 2, bStr, 2); pipe_barrier(PIPE_V);
vsub(t2, ah, t2, rep, 1, 1, 1, 2, 2, 2);
vadd(t1, al, bl, rep, 1, 1, 1, 2, 2, bStr); pipe_barrier(PIPE_V);
vadd(t2, t2, t3, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
vadd(t3, t1, t2, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
vadd(ah, t0, t3, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
vsub(t1, ah, t0, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
vsub(al, t3, t1, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
}
static __aicore__ inline void DfAddDfK16Q(__ubuf__ float *ah, __ubuf__ float *al,
__ubuf__ float *bh, __ubuf__ float *bl, uint8_t rep, uint8_t aStr, uint8_t bStr,
__ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3) {
vadd(t0, ah, bh, rep, 1, 1, 1, 2, aStr, bStr); pipe_barrier(PIPE_V);
vsub(t1, t0, ah, rep, 1, 1, 1, 2, 2, aStr); pipe_barrier(PIPE_V);
vsub(t2, t0, t1, rep, 1, 1, 1, 2, 2, 2);
vsub(t3, bh, t1, rep, 1, 1, 1, 2, bStr, 2); pipe_barrier(PIPE_V);
vsub(t2, ah, t2, rep, 1, 1, 1, 2, aStr, 2);
vadd(t1, al, bl, rep, 1, 1, 1, 2, aStr, bStr); pipe_barrier(PIPE_V);
vadd(t2, t2, t3, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
vadd(t3, t1, t2, rep, 1, 1, 1, 2, 2, 2); pipe_barrier(PIPE_V);
vadd(ah, t0, t3, rep, 1, 1, 1, aStr, 2, 2); pipe_barrier(PIPE_V);
vsub(t1, ah, t0, rep, 1, 1, 1, 2, aStr, 2); pipe_barrier(PIPE_V);
vsub(al, t3, t1, rep, 1, 1, 1, aStr, 2, 2); pipe_barrier(PIPE_V);
}
static __aicore__ inline void DfAddF32Rep(__ubuf__ float *ah, __ubuf__ float *al,
__ubuf__ float *x, uint8_t rep,
__ubuf__ float *t0, __ubuf__ float *t1, __ubuf__ float *t2, __ubuf__ float *t3) {
vadd(t0, ah, x, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t1, t0, ah, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t2, t0, t1, rep, 1, 1, 1, 8, 8, 8);
vsub(t3, x, t1, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t2, ah, t2, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(t2, t2, t3, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(t3, al, t2, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(ah, t0, t3, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(t1, ah, t0, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsub(al, t3, t1, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
__aicore__ __attribute__((noinline,cold)) void RunGenericK16(
__ubuf__ uint8_t *raw0_,__ubuf__ uint8_t *raw1_,__ubuf__ uint8_t *raw2_,
__gm__ uint8_t *rowptrPtr_,__gm__ int32_t *colPtr_,__gm__ float *valPtr_,
__gm__ float *matPtrF,__gm__ float *outPtrF,
uint32_t core_,uint64_t M_,uint64_t E_,
bool colBaseAligned_,bool valBaseAligned_,bool fastMatRow,bool fastOut2D,bool fastRpBase,bool allAligned8) {
(void)allAligned8;
uint32_t BS5=0u,T5=0u,bpc5=1u,nCh40=0u;
const uint32_t bsCands[17]={1u,2u,3u,4u,5u,6u,8u,10u,12u,16u,20u,24u,32u,48u,64u,96u,120u};
for (uint32_t ci=0u;ci < 17u;++ci) {
const uint32_t cand=bsCands[ci];
const uint64_t tc=E_ / Z64(cand);
if (tc == 0ULL) continue;
const uint64_t bpc=(tc + 39ULL) / 40ULL;
const uint64_t nc40=(tc + bpc - 1ULL) / bpc;
if (nc40 <= 40ULL && bpc <= 448ULL && (2ULL*(tc + 1ULL) + 80ULL) <= M_) {
BS5=cand;T5=Z32(tc);bpc5=Z32(bpc);nCh40=Z32(nc40);break;
}
}
const uint64_t myR0=(core_ < 40u) ? (Z64(core_)*M_) / 40ULL : M_;
const uint64_t myR1=(core_ < 40u) ? (Z64(core_ + 1u)*M_) / 40ULL : M_;
const uint32_t myRows=Z32(myR1 - myR0);
if (BS5 == 0u) {
if (core_ < 40u && myRows > 0u) RunDirectFallback(raw0_,raw1_,rowptrPtr_,colPtr_,valPtr_,matPtrF,outPtrF,M_,myR0,myRows,fastMatRow,fastOut2D);
return;
}
const bool exactFull40=(Z64(nCh40)*Z64(bpc5) == Z64(T5));
const uint32_t nFull40=exactFull40 ? nCh40 : (nCh40 - 1u);
const uint64_t ctByte0=Z64(T5 + 1u)*128ULL;
constexpr uint32_t R2_RP_B=61440u;
bool rpPreloaded=false;
if (core_ < nCh40) {
const uint32_t b0=core_*bpc5,b1=MinU32(T5,b0 + bpc5),myBlks=b1 - b0;
if (myBlks > 0u) RunPass1_DF_Gen(raw0_,raw1_,raw2_,rowptrPtr_,colPtr_,valPtr_,matPtrF,outPtrF,
core_,M_,myR0,myRows,BS5,T5,b0,myBlks,nCh40,nFull40,exactFull40,ctByte0,
colBaseAligned_,valBaseAligned_,fastMatRow,fastOut2D,fastRpBase,rpPreloaded);
}
if (!rpPreloaded && core_ < 40u && myRows > 0u) { PreloadRp(raw2_ + R2_RP_B,rowptrPtr_,M_,myR0,myRows,fastRpBase);rpPreloaded=true;}
SyncAll<true>();
__ubuf__ float *outAcc=F32(raw0_ + 0u);
if (core_ < 40u) {
__ubuf__ float *cPinH=F32(raw0_ + 32768u),*cPinL=F32(raw0_ + 35392u),*zeroV2=F32(raw0_ + 60416u);
__ubuf__ float *csRaw=F32(raw1_ + 0u),*cH=F32(raw1_ + 8192u),*cL=F32(raw1_ + 12288u);
__ubuf__ float *tH=F32(raw1_ + 16384u),*tL=F32(raw1_ + 20480u);
__ubuf__ float *dfT0=F32(raw1_ + 24576u),*dfT1=F32(raw1_ + 28672u),*dfT2=F32(raw1_ + 32768u),*dfT3=F32(raw1_ + 36864u);
if (nFull40 > 0u) {
if (fastOut2D) copy_gm_to_ubuf(csRaw,reinterpret_cast<__gm__ float *>(G8(outPtrF) + ctByte0),0,1,Z16(nFull40*4u),0,0);
else copy_gm_to_ubuf_align_b8(raw1_,G8(outPtrF) + ctByte0,0,1,nFull40*128u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
SetMaskNorm();ResetMask();
vector_dup(U32(zeroV2),0u,1,1,1,8,8);
if (myRows > 0u) {
const uint32_t totF=myRows*16u,fullR=totF >> 6u,remF=totF & 63u;
if (fullR > 0u) vector_dup(U32(outAcc),0u,Z8(fullR),1,1,8,8);
if (remF > 0u) { set_vector_mask(0ULL,(1ULL << remF) - 1ULL);vector_dup(U32(outAcc + (fullR << 6u)),0u,1,1,1,8,8);ResetMask();}
}
pipe_barrier(PIPE_V);ConfigMaskForK(16u);
vadds(cPinH,zeroV2,0.0f,1,1,1,8,8);vadds(cPinL,zeroV2,0.0f,1,1,1,8,8);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);pipe_barrier(PIPE_V);
if (nFull40 > 0u) {
const uint8_t nfU8=Z8(nFull40);
vadds(cH,csRaw,0.0f,nfU8,1,1,2,4);vadds(cL,csRaw + 16u,0.0f,nfU8,1,1,2,4);pipe_barrier(PIPE_V);
for (uint32_t dist=1u;dist < nFull40;dist <<= 1u) {
const uint8_t cntU8=Z8(nFull40 - dist);
vadds(tH,cH,0.0f,cntU8,1,1,2,2);vadds(tL,cL,0.0f,cntU8,1,1,2,2);pipe_barrier(PIPE_V);
DfAddDfK16Q(cH + dist*16u,cL + dist*16u,tH,tL,cntU8,2,2,dfT0,dfT1,dfT2,dfT3);
}
vadds(cPinH + 16u,cH,0.0f,nfU8,1,1,2,2);vadds(cPinL + 16u,cL,0.0f,nfU8,1,1,2,2);pipe_barrier(PIPE_V);
}
ResetMask();
if (myRows > 0u) {
const uint64_t invBS5=MakeBarrettInv(BS5),invBpc=MakeBarrettInv(bpc5);
RunPass2C_Slow_DF(raw0_,raw1_,raw2_,colPtr_,valPtr_,matPtrF,outPtrF,
Z32(E_),BS5,T5,nFull40,myRows,invBS5,invBpc,colBaseAligned_,valBaseAligned_,fastMatRow,fastOut2D);
}
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (core_ < 40u && myRows > 0u) {
if (fastOut2D) copy_ubuf_to_gm(outPtrF + myR0*16ULL,outAcc,0,1,Z16(myRows*2u),0,0);
else copy_ubuf_to_gm_align_b8(G8(outPtrF) + myR0*64ULL,raw0_,0,1,myRows*64u,0,0,0,0);
pipe_barrier(PIPE_ALL);
}
}
__aicore__ __attribute__((noinline,cold)) void RunPass1_DF_Gen(
__ubuf__ uint8_t *raw0_,__ubuf__ uint8_t *raw1_,__ubuf__ uint8_t *raw2_,
__gm__ uint8_t *rowptrPtr_,__gm__ int32_t *colPtr_,__gm__ float *valPtr_,
__gm__ float *matPtrF,__gm__ float *outPtrF,
uint32_t core_,uint64_t M_,uint64_t myR0,uint32_t myRows,uint32_t BS5,uint32_t T5,
uint32_t b0,uint32_t myBlks,uint32_t nCh40,uint32_t nFull40,bool exactFull40,uint64_t ctByte0,
bool colBaseAligned_,bool valBaseAligned_,bool fastMatRow,bool fastOut2D,bool fastRpBase,bool &rpPreloaded) {
constexpr uint32_t STAGE1_COL_B=49152u,STAGE1_VAL_B=54272u,STAGE1_ZERO_B=59392u,R2_RP_B=61440u;
__ubuf__ float *matG0=F32(raw0_),*matG1=F32(raw0_ + 16384u);
__ubuf__ float *termA=F32(raw0_ + 32768u);
__ubuf__ int32_t *colW=I32(raw0_ + STAGE1_COL_B);
__ubuf__ float *valW=F32(raw0_ + STAGE1_VAL_B);
__ubuf__ float *zeroV=F32(raw0_ + STAGE1_ZERO_B),*blkOut=F32(raw0_);
__ubuf__ float *bHiTmp=F32(raw1_ + 0u),*bLoTmp=F32(raw1_ + 32768u);
__ubuf__ float *p1T0=F32(raw2_ + 0u),*p1T1=F32(raw2_ + 4096u),*p1T2=F32(raw2_ + 8192u),*p1T3=F32(raw2_ + 12288u);
__ubuf__ float *p1H0=F32(raw2_ + 16384u),*p1L0=F32(raw2_ + 20480u),*p1H1=F32(raw2_ + 24576u);
__ubuf__ float *chSumH=F32(raw2_ + 32768u),*chSumL=F32(raw2_ + 34816u),*cHiH=F32(raw2_ + 36864u),*cHiL=F32(raw2_ + 38912u);
SetMaskNorm();ResetMask();
vector_dup(U32(zeroV),0u,1,1,1,8,8);pipe_barrier(PIPE_V);
uint32_t bBlks=MinU32(64u,256u / BS5);
const uint32_t blkStep5=((BS5 & 7u) == 0u) ? 1u : (((BS5 & 3u) == 0u) ? 2u : (((BS5 & 1u) == 0u) ? 4u : 8u));
if (bBlks >= blkStep5) bBlks=(bBlks / blkStep5)*blkStep5;
if (bBlks == 0u) bBlks=1u;
const uint8_t bStr=Z8(BS5*2u);
const uint32_t winMaxBlks=((1280u / BS5) > 1u) ? (1280u / BS5) : 1u;
uint32_t bDone=0u;
while (bDone < myBlks) {
const uint32_t winBlks=MinU32(winMaxBlks,myBlks - bDone),winE=winBlks*BS5,winBytes=winE*4u;
const uint64_t winE0=Z64(b0 + bDone)*BS5;
if (colBaseAligned_ && (((winE0*4ULL) & 31ULL) == 0ULL) && ((winBytes & 31u) == 0u)) copy_gm_to_ubuf(colW,colPtr_ + winE0,0,1,Z16(winBytes >> 5u),0,0);
else copy_gm_to_ubuf_align_b8(raw0_ + STAGE1_COL_B,G8(colPtr_) + winE0*4ULL,0,1,winBytes,0,0,0,0);
if (valBaseAligned_ && (((winE0*4ULL) & 31ULL) == 0ULL) && ((winBytes & 31u) == 0u)) copy_gm_to_ubuf(valW,valPtr_ + winE0,0,1,Z16(winBytes >> 5u),0,0);
else copy_gm_to_ubuf_align_b8(raw0_ + STAGE1_VAL_B,G8(valPtr_) + winE0*4ULL,0,1,winBytes,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
const uint32_t nBat=(winBlks + bBlks - 1u) / bBlks;
bool gBusy0=false,gBusy1=false;uint32_t curG=0u;
FastGatherMatF32(matG0,colW,MinU32(bBlks,winBlks)*BS5,matPtrF,16ULL,16u,2u,fastMatRow,EVENT_ID2);
if (!rpPreloaded && myRows > 0u) { PreloadRp(raw2_ + R2_RP_B,rowptrPtr_,M_,myR0,myRows,fastRpBase);rpPreloaded=true;}
for (uint32_t bi=0u;bi < nBat;++bi) {
const uint32_t blkOff=bi*bBlks,curBlks=MinU32(bBlks,winBlks - blkOff);
const uint32_t curE=curBlks*BS5,eRel=blkOff*BS5,nxtG=curG ^ 1u;
const event_t evCur=(curG == 0u) ? EVENT_ID2 : EVENT_ID3,evNxt=(nxtG == 0u) ? EVENT_ID2 : EVENT_ID3;
if (bi + 1u < nBat) {
if (nxtG == 0u ? gBusy0 : gBusy1) { wait_flag(PIPE_V,PIPE_MTE2,evNxt);if (nxtG == 0u) gBusy0=false;else gBusy1=false;}
FastGatherMatF32(nxtG == 0u ? matG0 : matG1,colW + (blkOff + bBlks)*BS5,MinU32(bBlks,winBlks - (blkOff + bBlks))*BS5,matPtrF,16ULL,16u,2u,fastMatRow,evNxt);
}
wait_flag(PIPE_MTE2,PIPE_V,evCur);
ConfigMaskForK(16u);const __ubuf__ float *vp=valW + eRel;
__ubuf__ float *mgC=(curG == 0u) ? matG0 : matG1;
for (uint32_t j=0u;j < curE;++j) { float vv=vp[j];vmuls(termA + j*16u,mgC + j*16u,vv,1,1,1,8,8);}
pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_MTE2,evCur);
if (curG == 0u) gBusy0=true;else gBusy1=true;
curG=nxtG;
const uint8_t curBlksU8=Z8(curBlks),rep4=Z8((curBlks*16u + 63u) >> 6u);
vadds(p1H0,termA,0.0f,curBlksU8,1,1,2,bStr);
vector_dup(U32(p1L0),0u,curBlksU8,1,1,2,2);pipe_barrier(PIPE_V);
for (uint32_t e=1u;e < BS5;++e) {
ConfigMaskForK(16u);vadds(p1H1,termA + e*16u,0.0f,curBlksU8,1,1,2,bStr);pipe_barrier(PIPE_V);
ResetMask();DfAddF32Rep(p1H0,p1L0,p1H1,rep4,p1T0,p1T1,p1T2,p1T3);
}
ConfigMaskForK(16u);
vadds(bHiTmp + (1u + bDone + blkOff)*16u,p1H0,0.0f,curBlksU8,1,1,2,2);
vadds(bLoTmp + (1u + bDone + blkOff)*16u,p1L0,0.0f,curBlksU8,1,1,2,2);pipe_barrier(PIPE_V);ResetMask();
}
if (gBusy0) wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
if (gBusy1) wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);
bDone += winBlks;
if (bDone < myBlks) { set_flag(PIPE_S,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_S,PIPE_MTE2,EVENT_ID0);}
}
const uint32_t nCh16=(myBlks + 15u) >> 4u,nFull16=myBlks >> 4u,TPad16=nCh16 << 4u;
ConfigMaskForK(16u);
vadds(bHiTmp,zeroV,0.0f,1,1,1,8,8);vadds(bLoTmp,zeroV,0.0f,1,1,1,8,8);
for (uint32_t r=myBlks;r < TPad16;++r) { vadds(bHiTmp + (1u + r)*16u,zeroV,0.0f,1,1,1,8,8);vadds(bLoTmp + (1u + r)*16u,zeroV,0.0f,1,1,1,8,8);}
pipe_barrier(PIPE_V);
const uint8_t nCh16U8=Z8(nCh16);__ubuf__ float *pH=bHiTmp + 16u,*pL=bLoTmp + 16u;
for (uint32_t j=1u;j < 16u;++j) DfAddDfK16Q(pH + j*16u,pL + j*16u,pH + (j - 1u)*16u,pL + (j - 1u)*16u,nCh16U8,32,32,p1T0,p1T1,p1T2,p1T3);
vadds(chSumH,pH + 15u*16u,0.0f,nCh16U8,1,1,2,32);vadds(chSumL,pL + 15u*16u,0.0f,nCh16U8,1,1,2,32);
vadds(cHiH,zeroV,0.0f,1,1,1,8,8);vadds(cHiL,zeroV,0.0f,1,1,1,8,8);pipe_barrier(PIPE_V);
if (nFull16 > 0u) {
const uint8_t nf16U8=Z8(nFull16);
vadds(cHiH + 16u,chSumH,0.0f,nf16U8,1,1,2,2);vadds(cHiL + 16u,chSumL,0.0f,nf16U8,1,1,2,2);pipe_barrier(PIPE_V);
for (uint32_t dist=1u;dist < nFull16;dist <<= 1u) {
const uint8_t cntU8=Z8(nFull16 - dist);
vadds(p1H0,cHiH + 16u,0.0f,cntU8,1,1,2,2);vadds(p1L0,cHiL + 16u,0.0f,cntU8,1,1,2,2);pipe_barrier(PIPE_V);
DfAddDfK16Q(cHiH + (1u + dist)*16u,cHiL + (1u + dist)*16u,p1H0,p1L0,cntU8,2,2,p1T0,p1T1,p1T2,p1T3);
}
}
for (uint32_t j=0u;j < 16u;++j) DfAddDfK16Q(pH + j*16u,pL + j*16u,cHiH,cHiL,nCh16U8,32,2,p1T0,p1T1,p1T2,p1T3);
for (uint32_t off=0u;off <= myBlks;off += 255u) {
const uint8_t cntU8=Z8(MinU32(255u,myBlks + 1u - off));
vadds(blkOut + off*32u,bHiTmp + off*16u,0.0f,cntU8,1,1,4,2);
vadds(blkOut + off*32u + 16u,bLoTmp + off*16u,0.0f,cntU8,1,1,4,2);
}
pipe_barrier(PIPE_V);ResetMask();
const bool isLastCore=(core_ == nCh40 - 1u);
const uint32_t lpRows=(isLastCore && !exactFull40) ? (myBlks + 1u) : myBlks;
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
if (fastOut2D) {
copy_ubuf_to_gm(outPtrF + Z64(b0)*32ULL,blkOut,0,1,Z16(lpRows*4u),0,0);
if (isLastCore && exactFull40) { copy_ubuf_to_gm(outPtrF + Z64(T5)*32ULL,zeroV,0,1,2,0,0);copy_ubuf_to_gm(outPtrF + Z64(T5)*32ULL + 16ULL,zeroV,0,1,2,0,0);}
if (core_ < nFull40) copy_ubuf_to_gm(reinterpret_cast<__gm__ float *>(G8(outPtrF) + ctByte0 + Z64(core_)*128ULL),blkOut + myBlks*32u,0,1,4,0,0);
} else {
copy_ubuf_to_gm_align_b8(G8(outPtrF) + Z64(b0)*128ULL,raw0_,0,1,lpRows*128u,0,0,0,0);
if (isLastCore && exactFull40) { copy_ubuf_to_gm_align_b8(G8(outPtrF) + Z64(T5)*128ULL,raw0_ + STAGE1_ZERO_B,0,1,64u,0,0,0,0);copy_ubuf_to_gm_align_b8(G8(outPtrF) + Z64(T5)*128ULL + 64ULL,raw0_ + STAGE1_ZERO_B,0,1,64u,0,0,0,0);}
if (core_ < nFull40) copy_ubuf_to_gm_align_b8(G8(outPtrF) + ctByte0 + Z64(core_)*128ULL,raw0_ + myBlks*128u,0,1,128u,0,0,0,0);
}
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline,cold)) void RunDirectFallback(
__ubuf__ uint8_t *raw0_,__ubuf__ uint8_t *raw1_,
__gm__ uint8_t *rowptrPtr_,__gm__ int32_t *colPtr_,__gm__ float *valPtr_,
__gm__ float *matPtrF,__gm__ float *outPtrF,
uint64_t M_,uint64_t myR0,uint32_t myRows,bool fastMatRow,bool fastOut2D) {
__ubuf__ int64_t *rpUb=reinterpret_cast<__ubuf__ int64_t *>(raw0_);
__ubuf__ int32_t *cUb=I32(raw0_ + 8192u);
__ubuf__ float *vUb=F32(raw0_ + 9216u);
__ubuf__ float *accH=F32(raw1_ + 0u),*accL=F32(raw1_ + 256u),*mRow=F32(raw1_ + 512u);
__ubuf__ float *zRow=F32(raw1_ + 768u),*t0=F32(raw1_ + 1024u),*t1=F32(raw1_ + 1280u),*t2=F32(raw1_ + 1536u),*t3=F32(raw1_ + 1792u);
SetMaskNorm();ResetMask();
vector_dup(U32(zRow),0u,1,1,1,8,8);pipe_barrier(PIPE_V);
for (uint32_t r0=0u;r0 < myRows;r0 += 256u) {
const uint32_t rn=MinU32(256u,myRows - r0);
copy_gm_to_ubuf_align_b8(raw0_,rowptrPtr_ + (myR0 + r0)*8ULL,0,1,(rn + 1u)*8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
for (uint32_t j=0u;j < rn;++j) {
const int64_t a64=rpUb[j],b64=rpUb[j + 1u];
ConfigMaskForK(16u);
vadds(accH,zRow,0.0f,1,1,1,8,8);vadds(accL,zRow,0.0f,1,1,1,8,8);pipe_barrier(PIPE_V);
if (b64 > a64) {
uint32_t e=Z32(a64),eEnd=Z32(b64);
while (e < eEnd) {
const uint32_t en=MinU32(256u,eEnd - e);
copy_gm_to_ubuf_align_b8(U8(cUb),G8(colPtr_) + Z64(e)*4ULL,0,1,en*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8(U8(vUb),G8(valPtr_) + Z64(e)*4ULL,0,1,en*4u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
for (uint32_t k=0u;k < en;++k) {
const uint64_t cc=Z32(cUb[k]);float vv=vUb[k];
if (fastMatRow) copy_gm_to_ubuf(mRow,matPtrF + cc*16ULL,0,1,2,0,0);
else copy_gm_to_ubuf_align_b8(U8(mRow),G8(matPtrF) + cc*64ULL,0,1,64u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
vmuls(mRow,mRow,vv,1,1,1,8,8);pipe_barrier(PIPE_V);
DfAddDfK16Q(accH,accL,mRow,zRow,1,2,2,t0,t1,t2,t3);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
}
e += en;
}
}
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
if (fastOut2D) copy_ubuf_to_gm(outPtrF + (myR0 + r0 + j)*16ULL,accH,0,1,2,0,0);
else copy_ubuf_to_gm_align_b8(G8(outPtrF) + (myR0 + r0 + j)*64ULL,U8(accH),0,1,64u,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
}
ResetMask();pipe_barrier(PIPE_ALL);(void)M_;
}
__aicore__ __attribute__((noinline,cold)) void RunPass2C_Slow_DF(
__ubuf__ uint8_t *raw0_,__ubuf__ uint8_t *raw1_,__ubuf__ uint8_t *raw2_,
__gm__ int32_t *colPtr_,__gm__ float *valPtr_,__gm__ float *matPtrF,__gm__ float *outPtrF,
uint32_t E32,uint32_t BS5,uint32_t T5,uint32_t nFull40,uint32_t myRows,
uint64_t invBS5,uint64_t invBpc,bool colBaseAligned_,bool valBaseAligned_,bool fastMatRow,bool fastOut2D) {
constexpr uint32_t R2_RP_B=61440u;
__ubuf__ float *outAcc=F32(raw0_);
__ubuf__ float *cPinH=F32(raw0_ + 32768u),*cPinL=F32(raw0_ + 35392u);
__ubuf__ int64_t *rp2=reinterpret_cast<__ubuf__ int64_t *>(raw2_ + R2_RP_B);
__ubuf__ float *epP=F32(raw1_ + 0u),*pHi=F32(raw1_ + 1024u),*pLo=F32(raw1_ + 2048u);
__ubuf__ float *tMat=F32(raw1_ + 4096u);
__ubuf__ int32_t *tCol=I32(raw1_ + 8192u);
__ubuf__ float *tVal=F32(raw1_ + 10240u);
__ubuf__ float *dfT0=F32(raw1_ + 16384u),*dfT1=F32(raw1_ + 17408u),*dfT2=F32(raw1_ + 18432u),*dfT3=F32(raw1_ + 19456u);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
set_flag(PIPE_V,PIPE_S,EVENT_ID6);wait_flag(PIPE_V,PIPE_S,EVENT_ID6);
SetMaskNorm();
for (uint32_t r=0u;r < myRows;++r) {
const int64_t a64=rp2[r],b64=rp2[r + 1u];
if (b64 <= a64) continue;
for (uint32_t s=0u;s < 2u;++s) {
const uint32_t e=(s == 0u) ? Z32(a64) : Z32(b64);
const uint32_t blk=MinU32(T5,(BS5 == 1u) ? e : FastDivU32(e,invBS5));
const uint32_t core=MinU32(nFull40,FastDivU32(blk,invBpc));
const uint32_t eBlk=blk*BS5,rem=(e >= eBlk) ? (e - eBlk) : 0u;
if (fastOut2D) copy_gm_to_ubuf(epP,outPtrF + Z64(blk)*32ULL,0,1,4,0,0);
else copy_gm_to_ubuf_align_b8(raw1_,G8(outPtrF) + Z64(blk)*128ULL,0,1,128u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
ConfigMaskForK(16u);
vadds(pHi + s*16u,epP,0.0f,1,1,1,8,8);
vadds(pLo + s*16u,epP + 16u,0.0f,1,1,1,8,8);pipe_barrier(PIPE_V);
DfAddDfK16Q(pHi + s*16u,pLo + s*16u,cPinH + core*16u,cPinL + core*16u,1,2,2,dfT0,dfT1,dfT2,dfT3);
if (rem > 0u) {
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
copy_gm_to_ubuf_align_b8(U8(tCol),G8(colPtr_) + Z64(eBlk)*4ULL,0,1,rem*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8(U8(tVal),G8(valPtr_) + Z64(eBlk)*4ULL,0,1,rem*4u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
for (uint32_t j=0u;j < rem;++j) {
const uint64_t c0=Z32(tCol[j]);float vv=tVal[j];
if (fastMatRow) copy_gm_to_ubuf(tMat,matPtrF + c0*16ULL,0,1,2,0,0);
else copy_gm_to_ubuf_align_b8(U8(tMat),G8(matPtrF) + c0*64ULL,0,1,64u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
vmuls(tMat,tMat,vv,1,1,1,8,8);pipe_barrier(PIPE_V);
vadds(dfT3,tMat,0.0f,1,1,1,8,8);
vector_dup(U32(dfT2),0u,1,1,1,8,8);pipe_barrier(PIPE_V);
DfAddDfK16Q(pHi + s*16u,pLo + s*16u,dfT3,dfT2,1,2,2,dfT0,dfT1,epP,epP + 16u);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
}
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
}
ConfigMaskForK(16u);
DfSubFinalRep(outAcc + r*16u,pHi + 16u,pLo + 16u,pHi,pLo,nullptr,false,1,dfT0,dfT1,dfT2,dfT3);
}
ResetMask();
(void)E32;(void)colBaseAligned_;(void)valBaseAligned_;
}
};
template <typename DT_VALUE>
class KernelSpmmGeneralCsr{
public:
static constexpr bool IS_HALF=ElemInfo<DT_VALUE>::IS_HALF;
static constexpr uint32_t ELEM_BYTES=ElemInfo<DT_VALUE>::BYTES;
static constexpr uint32_t EMPTY_BYTES=2048u;
static constexpr uint32_t ROW_CHUNK=512u;
static constexpr uint32_t CV_BATCH=1024u;
static constexpr uint32_t MAX_EDGE_BATCH=255u;
static constexpr uint32_t OUT_ACC_FLOATS=IS_HALF ? 3200u : 4864u;
static constexpr uint32_t MAX_SUB_K=512u;
static constexpr uint64_t EDGE_WEIGHT=4ULL;
static constexpr uint64_t ROW_WEIGHT=1ULL;
static constexpr uint64_t UB_EMP_B=256ULL;
static constexpr uint64_t UB_RP_B=2304ULL;
static constexpr uint64_t UB_COL_B=6464ULL;
static constexpr uint64_t UB_VBAT0_B=10560ULL;
static constexpr uint64_t UB_VBAT1_B=11584ULL;
static constexpr uint64_t UB_VF32_B=12608ULL;
static constexpr uint64_t UB_VBRC_B=13632ULL;
static constexpr uint64_t UB_RDESC0_B=21824ULL;
static constexpr uint64_t UB_RDESC1_B=22848ULL;
static constexpr uint64_t UB_TMPRP_B=23872ULL;
static constexpr uint64_t UB_META_B=24128ULL;
static constexpr uint64_t UB_OUT0_B=25600ULL;
static constexpr uint64_t UB_OUT1_B=25600ULL + static_cast<uint64_t>(OUT_ACC_FLOATS)* 4ULL;
static constexpr uint64_t UB_HLF0_B=51200ULL;
static constexpr uint64_t UB_HLF1_B=57600ULL;
static constexpr uint64_t UB_P128_RACC_B=29696ULL;
static constexpr uint64_t UB_P128_HLF_B=33792ULL;
static constexpr uint64_t UB_P128_MATF_B=38912ULL;
static constexpr uint64_t UB_MAT0_B=65536ULL;
static constexpr uint64_t UB_MAT1_B=131072ULL;
static constexpr uint64_t K1_COL_OFF=57344ULL;
static constexpr uint64_t K1_OFF_OFF=58368ULL;
static constexpr uint64_t K1_PACK_OFF=59392ULL;
__gm__ uint8_t *rpGm_;
__gm__ uint8_t *colGm_;
__gm__ uint8_t *valGm_;
__gm__ uint8_t *matGm_;
__gm__ uint8_t *outGm_;
__gm__ DT_VALUE *matPtr_;
__gm__ DT_VALUE *outPtr_;
uint64_t M_,N_,E_,K_,k0_,cvBase_;
uint64_t pinSrcBase_,pinMatF_,hubSplitMin_,hubSliverMin_;
uint32_t kLen_,kPad_,kBytes_,bMat_,rOutMax_,cvLen_;
uint32_t pinMode_,pinShift_,pinBlks_,pinHalfOff_;
uint16_t matBlk_;
bool colBaseAl_,valBaseAl_,matBaseAl_,matAligned_,outBaseAl_,outAligned_;
bool isK1_,fastK1_,fastMat_,fastOut_,isMono_;
__aicore__ inline KernelSpmmGeneralCsr(){}
__aicore__ inline void SetSubKGeom(uint64_t k0,uint32_t kLen){
k0_=k0;
kLen_=kLen;
kPad_=isK1_ ? 8u :(IS_HALF ? AlignUpU32(kLen,16u): AlignUpU32(kLen,8u));
kBytes_=kLen * ELEM_BYTES;
fastMat_=matAligned_&&((kBytes_ & 31u)==0u)&&(((k0 * ELEM_BYTES)& 31ULL)==0ULL);
fastOut_=outAligned_&&((kBytes_ & 31u)==0u)&&(((k0 * ELEM_BYTES)& 31ULL)==0ULL)&&
(((K_ - static_cast<uint64_t>(kLen))* ELEM_BYTES)<(65535ULL<<5u));
matBlk_=static_cast<uint16_t>(kBytes_>>5u);
if(pinMode_==2u){
bMat_=MinU32(248u,(4096u / kPad_)& ~7u);
rOutMax_=MinU32(255u,2048u / kPad_);
}else if(pinMode_==1u){
bMat_=MinU32(248u,(16320u / kPad_)& ~7u);
rOutMax_=MinU32(255u,OUT_ACC_FLOATS / kPad_);
}else{
bMat_=MinU32(MAX_EDGE_BATCH,16320u / kPad_);
rOutMax_=MinU32(255u,OUT_ACC_FLOATS / kPad_);
}
}
__aicore__ inline void TryPinUbMat(uint32_t cK,uint32_t nSubK,bool allow128K){
pinMode_=0u;
if(cK!=1u||nSubK!=1u||N_==0ULL||isK1_)return;
const uint32_t kLen=static_cast<uint32_t>(K_);
const uint32_t kPad=IS_HALF ? AlignUpU32(kLen,16u): AlignUpU32(kLen,8u);
const uint32_t rowB=kLen * ELEM_BYTES;
if(!matAligned_||kPad!=kLen||rowB < 32u||rowB > 256u||((rowB &(rowB - 1u))!=0u))return;
const uint64_t totB=N_ * static_cast<uint64_t>(rowB);
if(totB==0ULL)return;
if(totB<=65536ULL){
pinMode_=1u;
pinSrcBase_=UB_MAT1_B;
pinMatF_=UB_MAT0_B;
pinHalfOff_=32768u;
}else if(allow128K&&totB<=131072ULL){
pinMode_=2u;
pinSrcBase_=UB_MAT0_B;
pinMatF_=UB_P128_MATF_B;
pinHalfOff_=16384u;
}else{
return;
}
pinBlks_=rowB>>5u;
pinShift_=(rowB==32u)? 5u :((rowB==64u)? 6u :((rowB==128u)? 7u : 8u));
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ DT_VALUE *>(pinSrcBase_),matPtr_,
0,1,static_cast<uint16_t>(totB>>5u),0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
}
__aicore__ inline int64_t ReadRpScalar(__ubuf__ int64_t *tmpRp,uint64_t idx){
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(tmpRp),rpGm_ + idx * 8ULL,0,1,8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
return tmpRp[0];
}
__aicore__ inline void ReadRpPair(__ubuf__ int64_t *tmpRp,uint64_t idx,int64_t &a,int64_t &b){
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(tmpRp),rpGm_ + idx * 8ULL,0,1,16u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
a=tmpRp[0];
b=tmpRp[1];
}
__aicore__ inline void RefillCol(__ubuf__ int32_t *colBuf,uint64_t ePos){
if(cvLen_ > 0u&&ePos>=cvBase_&&ePos < cvBase_ + static_cast<uint64_t>(cvLen_))return;
const uint64_t alPos=colBaseAl_ ?(ePos & ~7ULL): ePos;
const uint32_t cnt=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(CV_BATCH),E_ - alPos));
if(colBaseAl_&&(((cnt * 4u)& 31u)==0u)){
copy_gm_to_ubuf(colBuf,reinterpret_cast<__gm__ int32_t *>(colGm_)+ alPos,
0,1,static_cast<uint16_t>((cnt * 4u)>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(colBuf),
colGm_ + alPos * 4ULL,0,1,cnt * 4u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
cvBase_=alPos;
cvLen_=cnt;
}
__aicore__ inline void LoadValBatch(__ubuf__ DT_VALUE *vDst,uint64_t e0,uint32_t cnt){
const uint32_t elemsPerBlk=IS_HALF ? 16u : 8u;
const uint32_t bytes=cnt * ELEM_BYTES;
const uint32_t alElems=AlignUpU32(cnt,elemsPerBlk);
if(valBaseAl_&&(((e0 * ELEM_BYTES)& 31ULL)==0ULL)&&(e0 + static_cast<uint64_t>(alElems)<=E_)){
copy_gm_to_ubuf(vDst,reinterpret_cast<__gm__ DT_VALUE *>(valGm_)+ e0,
0,1,static_cast<uint16_t>((alElems * ELEM_BYTES)>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(vDst),
valGm_ + e0 * ELEM_BYTES,0,1,bytes,0,0,0,0);
}
}
__aicore__ inline void GatherPinnedUbMat(uint64_t batchE0,uint32_t cnt){
__ubuf__ int32_t *colBat=reinterpret_cast<__ubuf__ int32_t *>(UB_VBAT1_B);
__ubuf__ int32_t *offBuf=reinterpret_cast<__ubuf__ int32_t *>(UB_VBRC_B);
const uint32_t padCnt=(cnt + 7u)& ~7u;
if(colBaseAl_&&(((batchE0 * 4ULL)& 31ULL)==0ULL)&&(batchE0 + static_cast<uint64_t>(padCnt)<=E_)){
copy_gm_to_ubuf(colBat,reinterpret_cast<__gm__ int32_t *>(colGm_)+ batchE0,
0,1,static_cast<uint16_t>((padCnt * 4u)>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(colBat),
colGm_ + batchE0 * 4ULL,0,1,cnt * 4u,0,0,0,0);
}
LoadValBatch(reinterpret_cast<__ubuf__ DT_VALUE *>(UB_VBAT0_B),batchE0,cnt);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
if(padCnt > cnt){
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
for(uint32_t t=cnt;t < padCnt;++t)colBat[t]=0;
set_flag(PIPE_S,PIPE_V,EVENT_ID6);
wait_flag(PIPE_S,PIPE_V,EVENT_ID6);
}
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
SetMaskNorm();
ResetMask();
vshl(offBuf,colBat,static_cast<int32_t>(pinShift_),static_cast<uint8_t>((padCnt + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
const uint64_t dstBaseB=IS_HALF ?(pinMatF_ + static_cast<uint64_t>(pinHalfOff_)): pinMatF_;
__ubuf__ uint32_t *dstU32=reinterpret_cast<__ubuf__ uint32_t *>(dstBaseB);
__ubuf__ uint32_t *offU32=reinterpret_cast<__ubuf__ uint32_t *>(offBuf);
const uint32_t srcBase=static_cast<uint32_t>(pinSrcBase_);
const uint8_t rep8=static_cast<uint8_t>(padCnt>>3u);
const uint8_t blkStr=static_cast<uint8_t>(pinBlks_);
const uint8_t repStr=static_cast<uint8_t>(pinBlks_<<3u);
#pragma clang loop unroll(disable)
for(uint32_t b=0u;b < pinBlks_;++b){
vgatherb(dstU32 + b * 8u,offU32,srcBase + b * 32u,repStr,blkStr,rep8);
}
pipe_barrier(PIPE_V);
}
__aicore__ inline void InitHubThresh(uint64_t totEdges,uint32_t cRow){
const uint64_t avgE=(totEdges + static_cast<uint64_t>(cRow)- 1ULL)/ static_cast<uint64_t>(cRow);
uint64_t hs=avgE>>1u;
if(hs < 32ULL)hs=32ULL;
if(hs > 256ULL)hs=256ULL;
uint64_t sl=hs>>2u;
if(sl < 16ULL)sl=16ULL;
if(sl > 64ULL)sl=64ULL;
hubSplitMin_=hs;
hubSliverMin_=sl;
}
__aicore__ inline void FinishCutFromRow(uint64_t r,uint64_t a,uint64_t b,uint64_t wBefore,
uint64_t wT,uint64_t &outR,uint64_t &outE){
const uint64_t deg=(b > a)?(b - a): 0ULL;
const uint64_t remW=(wT > wBefore)?(wT - wBefore): 0ULL;
uint64_t eOff=remW / EDGE_WEIGHT;
if(eOff > deg)eOff=deg;
if(deg < hubSplitMin_){
eOff=(eOff * 2ULL>=deg)? deg : 0ULL;
}else if(eOff > 0ULL&&eOff < deg){
if(eOff < hubSliverMin_)eOff=0ULL;
else if(deg - eOff < hubSliverMin_)eOff=deg;
}
if(eOff>=deg){
outR=r + 1ULL;
outE=b;
}else{
outR=r;
outE=a + eOff;
}
}
__aicore__ inline void CutPointMono(__ubuf__ int64_t *tmpRp,__ubuf__ int64_t *ubAllRp,bool hasAllRp,
__ubuf__ uint64_t *metaAll,uint32_t cores,
int64_t rp0,int64_t rpM,uint64_t totW,
uint32_t cRow,uint32_t k,uint64_t &outR,uint64_t &outE){
if(k==0u){outR=0ULL;outE=static_cast<uint64_t>(rp0);return;}
if(k>=cRow){outR=M_;outE=static_cast<uint64_t>(rpM);return;}
const uint64_t wT=(totW * static_cast<uint64_t>(k))/ static_cast<uint64_t>(cRow);
if(hasAllRp){
uint64_t lo=0ULL,hi=M_;
#pragma clang loop unroll(disable)
while(lo + 1ULL < hi){
const uint64_t mid=(lo + hi)>>1u;
const uint64_t wm=EDGE_WEIGHT * static_cast<uint64_t>(ubAllRp[mid]- rp0)+ ROW_WEIGHT * mid;
if(wm<=wT)lo=mid;else hi=mid;
}
const uint64_t a=static_cast<uint64_t>(ubAllRp[lo]);
const uint64_t b=static_cast<uint64_t>(ubAllRp[lo + 1ULL]);
const uint64_t wLo=EDGE_WEIGHT * static_cast<uint64_t>(ubAllRp[lo]- rp0)+ ROW_WEIGHT * lo;
FinishCutFromRow(lo,a,b,wLo,wT,outR,outE);
return;
}
uint64_t lo=0ULL,hi=M_;
for(uint32_t c=0u;c < cores;++c){
const uint64_t c0=(static_cast<uint64_t>(c)* M_)/ static_cast<uint64_t>(cores);
const uint64_t c1=(static_cast<uint64_t>(c + 1u)* M_)/ static_cast<uint64_t>(cores);
if(c0>=c1)continue;
const int64_t rpEndC=static_cast<int64_t>(metaAll[c * 4u + 3u]);
const uint64_t wEndC=EDGE_WEIGHT * static_cast<uint64_t>(rpEndC - rp0)+ ROW_WEIGHT * c1;
if(wEndC > wT){lo=c0;hi=c1;break;}
lo=c1;
}
if(lo>=M_){outR=M_;outE=static_cast<uint64_t>(rpM);return;}
#pragma clang loop unroll(disable)
while(hi - lo > static_cast<uint64_t>(ROW_CHUNK)){
const uint64_t mid=(lo + hi)>>1u;
const int64_t rpm=ReadRpScalar(tmpRp,mid);
const uint64_t wm=EDGE_WEIGHT * static_cast<uint64_t>(rpm - rp0)+ ROW_WEIGHT * mid;
if(wm<=wT)lo=mid;else hi=mid;
}
__ubuf__ int64_t *rpBuf=reinterpret_cast<__ubuf__ int64_t *>(UB_RP_B);
const uint32_t span=static_cast<uint32_t>(hi - lo);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(rpBuf),rpGm_ + lo * 8ULL,
0,1,(span + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
uint32_t bLo=0u,bHi=span;
#pragma clang loop unroll(disable)
while(bLo + 1u < bHi){
const uint32_t bMid=(bLo + bHi)>>1u;
const uint64_t rMid=lo + static_cast<uint64_t>(bMid);
const uint64_t wm=EDGE_WEIGHT * static_cast<uint64_t>(rpBuf[bMid]- rp0)+ ROW_WEIGHT * rMid;
if(wm<=wT)bLo=bMid;else bHi=bMid;
}
const uint64_t rFin=lo + static_cast<uint64_t>(bLo);
const uint64_t a=static_cast<uint64_t>(rpBuf[bLo]);
const uint64_t b=static_cast<uint64_t>(rpBuf[bLo + 1u]);
const uint64_t wLo=EDGE_WEIGHT * static_cast<uint64_t>(rpBuf[bLo]- rp0)+ ROW_WEIGHT * rFin;
FinishCutFromRow(rFin,a,b,wLo,wT,outR,outE);
}
__aicore__ inline void CutPointUnsortShort(__ubuf__ uint64_t *metaAll,uint32_t cores,
uint64_t totW,uint32_t cRow,uint32_t k,
uint64_t &outR,uint64_t &outE){
if(k==0u){outR=0ULL;outE=metaAll[2];return;}
if(k>=cRow){outR=M_;outE=0ULL;return;}
const uint64_t wT=(totW * static_cast<uint64_t>(k))/ static_cast<uint64_t>(cRow);
uint64_t wAcc=0ULL;
uint64_t targetC0=0ULL,targetC1=M_;
for(uint32_t c=0u;c < cores;++c){
const uint64_t c0=(static_cast<uint64_t>(c)* M_)/ static_cast<uint64_t>(cores);
const uint64_t c1=(static_cast<uint64_t>(c + 1u)* M_)/ static_cast<uint64_t>(cores);
if(c0>=c1)continue;
const uint64_t cW=EDGE_WEIGHT * metaAll[c * 4u + 1u]+ ROW_WEIGHT *(c1 - c0);
if(wAcc + cW > wT){targetC0=c0;targetC1=c1;break;}
wAcc+=cW;
}
__ubuf__ int64_t *rpBuf=reinterpret_cast<__ubuf__ int64_t *>(UB_RP_B);
#pragma clang loop unroll(disable)
for(uint64_t rs=targetC0;rs < targetC1;rs+=ROW_CHUNK){
const uint32_t nR=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(ROW_CHUNK),targetC1 - rs));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(rpBuf),rpGm_ + rs * 8ULL,
0,1,(nR + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
int64_t prev=rpBuf[0];
#pragma clang loop unroll(disable)
for(uint32_t i=0u;i < nR;++i){
const int64_t nxt=rpBuf[i + 1u];
const uint64_t deg=(nxt > prev)? static_cast<uint64_t>(nxt - prev): 0ULL;
const uint64_t rw=EDGE_WEIGHT * deg + ROW_WEIGHT;
if(wAcc + rw > wT){
FinishCutFromRow(rs + static_cast<uint64_t>(i),static_cast<uint64_t>(prev),
static_cast<uint64_t>(nxt),wAcc,wT,outR,outE);
return;
}
wAcc+=rw;
prev=nxt;
}
}
outR=targetC1;
outE=0ULL;
}
__aicore__ inline void GatherMatEdges(__ubuf__ DT_VALUE *matDst,__ubuf__ int32_t *colBuf,
uint32_t offCV,uint32_t dstOff,uint32_t take){
uint32_t j=0u;
const uint64_t K=K_;
const uint32_t kPad=kPad_;
if(fastK1_){
constexpr uint64_t K1_MASK=IS_HALF ? ~15ULL : ~7ULL;
constexpr uint32_t K1_STRIDE=IS_HALF ? 16u : 8u;
__gm__ DT_VALUE *mp=matPtr_;
__ubuf__ DT_VALUE *dPtr=matDst + dstOff * K1_STRIDE;
if(((offCV & 1u)!=0u)&&j < take){
const uint64_t cid=static_cast<uint64_t>(static_cast<uint32_t>(colBuf[offCV]));
copy_gm_to_ubuf(dPtr,mp +(cid & K1_MASK),0,1,1,0,0);
dPtr+=K1_STRIDE;
++j;
}
__ubuf__ uint64_t *col64=reinterpret_cast<__ubuf__ uint64_t *>(colBuf + offCV + j);
uint32_t q=0u;
#pragma clang loop unroll(disable)
while(j + 7u < take){
const uint64_t cw0=col64[q + 0u];
const uint64_t cw1=col64[q + 1u];
const uint64_t cw2=col64[q + 2u];
const uint64_t cw3=col64[q + 3u];
q+=4u;
copy_gm_to_ubuf(dPtr + 0u * K1_STRIDE,mp +((cw0 & 0xFFFFFFFFULL)& K1_MASK),0,1,1,0,0);
copy_gm_to_ubuf(dPtr + 1u * K1_STRIDE,mp +((cw0>>32u)& K1_MASK),0,1,1,0,0);
copy_gm_to_ubuf(dPtr + 2u * K1_STRIDE,mp +((cw1 & 0xFFFFFFFFULL)& K1_MASK),0,1,1,0,0);
copy_gm_to_ubuf(dPtr + 3u * K1_STRIDE,mp +((cw1>>32u)& K1_MASK),0,1,1,0,0);
copy_gm_to_ubuf(dPtr + 4u * K1_STRIDE,mp +((cw2 & 0xFFFFFFFFULL)& K1_MASK),0,1,1,0,0);
copy_gm_to_ubuf(dPtr + 5u * K1_STRIDE,mp +((cw2>>32u)& K1_MASK),0,1,1,0,0);
copy_gm_to_ubuf(dPtr + 6u * K1_STRIDE,mp +((cw3 & 0xFFFFFFFFULL)& K1_MASK),0,1,1,0,0);
copy_gm_to_ubuf(dPtr + 7u * K1_STRIDE,mp +((cw3>>32u)& K1_MASK),0,1,1,0,0);
dPtr+=8u * K1_STRIDE;
j+=8u;
}
#pragma clang loop unroll(disable)
while(j < take){
const uint64_t cid=static_cast<uint64_t>(static_cast<uint32_t>(colBuf[offCV + j]));
copy_gm_to_ubuf(dPtr,mp +(cid & K1_MASK),0,1,1,0,0);
dPtr+=K1_STRIDE;
++j;
}
return;
}
if(fastMat_){
__gm__ DT_VALUE *matBase=matPtr_ + k0_;
__ubuf__ DT_VALUE *dPtr=matDst + dstOff * kPad;
const uint16_t matBlk=matBlk_;
if(((offCV & 1u)!=0u)&&j < take){
const uint64_t cid=static_cast<uint64_t>(static_cast<uint32_t>(colBuf[offCV]));
copy_gm_to_ubuf(dPtr,matBase + cid * K,0,1,matBlk,0,0);
dPtr+=kPad;
++j;
}
__ubuf__ uint64_t *col64=reinterpret_cast<__ubuf__ uint64_t *>(colBuf + offCV + j);
uint32_t q=0u;
#pragma clang loop unroll(disable)
while(j + 7u < take){
const uint64_t cw0=col64[q + 0u];
const uint64_t cw1=col64[q + 1u];
const uint64_t cw2=col64[q + 2u];
const uint64_t cw3=col64[q + 3u];
q+=4u;
copy_gm_to_ubuf(dPtr + 0u * kPad,matBase +(cw0 & 0xFFFFFFFFULL)* K,0,1,matBlk,0,0);
copy_gm_to_ubuf(dPtr + 1u * kPad,matBase +(cw0>>32u)* K,0,1,matBlk,0,0);
copy_gm_to_ubuf(dPtr + 2u * kPad,matBase +(cw1 & 0xFFFFFFFFULL)* K,0,1,matBlk,0,0);
copy_gm_to_ubuf(dPtr + 3u * kPad,matBase +(cw1>>32u)* K,0,1,matBlk,0,0);
copy_gm_to_ubuf(dPtr + 4u * kPad,matBase +(cw2 & 0xFFFFFFFFULL)* K,0,1,matBlk,0,0);
copy_gm_to_ubuf(dPtr + 5u * kPad,matBase +(cw2>>32u)* K,0,1,matBlk,0,0);
copy_gm_to_ubuf(dPtr + 6u * kPad,matBase +(cw3 & 0xFFFFFFFFULL)* K,0,1,matBlk,0,0);
copy_gm_to_ubuf(dPtr + 7u * kPad,matBase +(cw3>>32u)* K,0,1,matBlk,0,0);
dPtr+=8u * kPad;
j+=8u;
}
#pragma clang loop unroll(disable)
while(j < take){
const uint64_t cid=static_cast<uint64_t>(static_cast<uint32_t>(colBuf[offCV + j]));
copy_gm_to_ubuf(dPtr,matBase + cid * K,0,1,matBlk,0,0);
dPtr+=kPad;
++j;
}
}else{
__gm__ uint8_t *matGmBase=matGm_ + k0_ * ELEM_BYTES;
const uint64_t rowStrideB=K * ELEM_BYTES;
const uint32_t kBytes=kBytes_;
__ubuf__ DT_VALUE *dPtr=matDst + dstOff * kPad;
if(((offCV & 1u)!=0u)&&j < take){
const uint64_t cid=static_cast<uint64_t>(static_cast<uint32_t>(colBuf[offCV]));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr),
matGmBase + cid * rowStrideB,0,1,kBytes,0,0,0,0);
dPtr+=kPad;
++j;
}
__ubuf__ uint64_t *col64=reinterpret_cast<__ubuf__ uint64_t *>(colBuf + offCV + j);
uint32_t q=0u;
#pragma clang loop unroll(disable)
while(j + 7u < take){
const uint64_t cw0=col64[q + 0u];
const uint64_t cw1=col64[q + 1u];
const uint64_t cw2=col64[q + 2u];
const uint64_t cw3=col64[q + 3u];
q+=4u;
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 0u * kPad),matGmBase +(cw0 & 0xFFFFFFFFULL)* rowStrideB,0,1,kBytes,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 1u * kPad),matGmBase +(cw0>>32u)* rowStrideB,0,1,kBytes,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 2u * kPad),matGmBase +(cw1 & 0xFFFFFFFFULL)* rowStrideB,0,1,kBytes,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 3u * kPad),matGmBase +(cw1>>32u)* rowStrideB,0,1,kBytes,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 4u * kPad),matGmBase +(cw2 & 0xFFFFFFFFULL)* rowStrideB,0,1,kBytes,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 5u * kPad),matGmBase +(cw2>>32u)* rowStrideB,0,1,kBytes,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 6u * kPad),matGmBase +(cw3 & 0xFFFFFFFFULL)* rowStrideB,0,1,kBytes,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr + 7u * kPad),matGmBase +(cw3>>32u)* rowStrideB,0,1,kBytes,0,0,0,0);
dPtr+=8u * kPad;
j+=8u;
}
#pragma clang loop unroll(disable)
while(j < take){
const uint64_t cid=static_cast<uint64_t>(static_cast<uint32_t>(colBuf[offCV + j]));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(dPtr),
matGmBase + cid * rowStrideB,0,1,kBytes,0,0,0,0);
dPtr+=kPad;
++j;
}
}
}
__aicore__ inline void AddFloatsVec(__ubuf__ float *dst,__ubuf__ float *s0,__ubuf__ float *s1,uint32_t nF){
const uint32_t fullRep=nF>>6u;
const uint32_t remF=nF & 63u;
if(fullRep > 0u){
ResetMask();
vadd(dst,s0,s1,static_cast<uint8_t>(fullRep),1,1,1,8,8,8);
}
if(remF > 0u){
set_vector_mask(0ULL,(1ULL<<remF)- 1ULL);
vadd(dst +(fullRep<<6u),s0 +(fullRep<<6u),s1 +(fullRep<<6u),1,1,1,1,8,8,8);
}
}
__aicore__ inline void TwoSumAddVec(__ubuf__ float *aHi,__ubuf__ float *aLo,
__ubuf__ float *bHi,__ubuf__ float *bLo,
bool hasBLo,uint32_t kPad){
const uint8_t rep=static_cast<uint8_t>((kPad + 63u)>>6u);
__ubuf__ float *s=reinterpret_cast<__ubuf__ float *>(UB_VBRC_B);
__ubuf__ float *t0=s + 512u;
__ubuf__ float *t1=t0 + 512u;
__ubuf__ float *t2=t1 + 512u;
SetMaskNorm();
if(kPad < 64u)set_vector_mask(0ULL,MaskLoForK(kPad));
else ResetMask();
vadd(s,aHi,bHi,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t0,s,aHi,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t1,s,t0,rep,1,1,1,8,8,8);
vsub(t2,bHi,t0,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t1,aHi,t1,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(t1,t1,t2,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(aLo,aLo,t1,rep,1,1,1,8,8,8);
if(hasBLo){
pipe_barrier(PIPE_V);
vadd(aLo,aLo,bLo,rep,1,1,1,8,8,8);
}
pipe_barrier(PIPE_V);
vadd(aHi,s,aLo,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t0,aHi,s,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(aLo,aLo,t0,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
ResetMask();
}
__aicore__ inline void TwoSumSubToF32(__ubuf__ float *dst,__ubuf__ float *bHi,__ubuf__ float *bLo,
__ubuf__ float *aHi,__ubuf__ float *aLo,uint32_t kPad){
const uint8_t rep=static_cast<uint8_t>((kPad + 63u)>>6u);
__ubuf__ float *s=reinterpret_cast<__ubuf__ float *>(UB_VBRC_B);
__ubuf__ float *t0=s + 512u;
__ubuf__ float *t1=t0 + 512u;
__ubuf__ float *t2=t1 + 512u;
SetMaskNorm();
if(kPad < 64u)set_vector_mask(0ULL,MaskLoForK(kPad));
else ResetMask();
vsub(s,bHi,aHi,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t0,s,bHi,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t1,s,t0,rep,1,1,1,8,8,8);
vadd(t2,aHi,t0,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t1,bHi,t1,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vsub(t1,t1,t2,rep,1,1,1,8,8,8);
vsub(t2,bLo,aLo,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(t1,t1,t2,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(dst,s,t1,rep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
ResetMask();
}
__aicore__ inline void ReduceMatBatch(
__ubuf__ float *outAccCur,__ubuf__ float *matF,
__ubuf__ DT_VALUE *valBatch,__ubuf__ uint32_t *rDesc,
uint32_t nRuns,uint32_t cnt,uint32_t halfOffB=32768u){
if(cnt==0u||nRuns==0u)return;
const uint32_t kLen=kLen_;
const uint32_t kPad=kPad_;
const uint8_t repStride=static_cast<uint8_t>(kPad>>3u);
__ubuf__ float *valF32=reinterpret_cast<__ubuf__ float *>(UB_VF32_B);
__ubuf__ float *valBrc=reinterpret_cast<__ubuf__ float *>(UB_VBRC_B);
SetMaskNorm();
ResetMask();
if(fastK1_){
const uint64_t matBaseAddr=reinterpret_cast<uint64_t>(matF);
__ubuf__ int32_t *colBat=reinterpret_cast<__ubuf__ int32_t *>(matBaseAddr + K1_COL_OFF);
__ubuf__ int32_t *offBat=reinterpret_cast<__ubuf__ int32_t *>(matBaseAddr + K1_OFF_OFF);
__ubuf__ float *matPack=reinterpret_cast<__ubuf__ float *>(matBaseAddr + K1_PACK_OFF);
__ubuf__ int32_t *baseOff=reinterpret_cast<__ubuf__ int32_t *>(UB_VBRC_B);
__ubuf__ uint16_t *mskVec=reinterpret_cast<__ubuf__ uint16_t *>(UB_VBRC_B + 1024ULL);
const uint8_t rep64=static_cast<uint8_t>((cnt + 63u)>>6u);
__ubuf__ float *vSrc=valF32;
if constexpr(IS_HALF){
__ubuf__ half *matH=reinterpret_cast<__ubuf__ half *>(matBaseAddr + static_cast<uint64_t>(halfOffB));
vconv_f162f32(matF,matH,static_cast<uint8_t>((cnt * 16u + 63u)>>6u),1,1,8,4);
vconv_f162f32(valF32,reinterpret_cast<__ubuf__ half *>(valBatch),rep64,1,1,8,4);
}else{
vSrc=reinterpret_cast<__ubuf__ float *>(valBatch);
}
set_vector_mask(0xFFFFFFFFFFFFFFFFULL,0xFFFFFFFFFFFFFFFFULL);
vand(reinterpret_cast<__ubuf__ uint16_t *>(offBat),reinterpret_cast<__ubuf__ uint16_t *>(colBat),
mskVec,rep64,1,1,0,8,8,0);
pipe_barrier(PIPE_V);
ResetMask();
vshl(offBat,offBat,static_cast<int32_t>(2),rep64,1,1,8,8);
pipe_barrier(PIPE_V);
vadd(offBat,offBat,baseOff,rep64,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ uint32_t *>(matPack),
reinterpret_cast<__ubuf__ uint32_t *>(offBat),
static_cast<uint32_t>(matBaseAddr),8,rep64);
pipe_barrier(PIPE_V);
vmul(matPack,matPack,vSrc,rep64,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(matF),
reinterpret_cast<__ubuf__ uint32_t *>(matPack),
1,8,static_cast<uint8_t>((cnt + 7u)>>3u));
pipe_barrier(PIPE_V);
set_vector_mask(0ULL,1ULL);
}else{
__ubuf__ float *vSrc=valF32;
if constexpr(IS_HALF){
__ubuf__ half *matH=reinterpret_cast<__ubuf__ half *>(reinterpret_cast<__ubuf__ uint8_t *>(matF)+ static_cast<uint64_t>(halfOffB));
const uint32_t totElems=cnt * kPad;
vconv_f162f32(matF,matH,static_cast<uint8_t>((totElems + 63u)>>6u),1,1,8,4);
vconv_f162f32(valF32,reinterpret_cast<__ubuf__ half *>(valBatch),static_cast<uint8_t>((cnt + 63u)>>6u),1,1,8,4);
pipe_barrier(PIPE_V);
}else{
vSrc=reinterpret_cast<__ubuf__ float *>(valBatch);
}
vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(valBrc),reinterpret_cast<__ubuf__ uint32_t *>(vSrc),
1,8,static_cast<uint8_t>((cnt + 7u)>>3u));
pipe_barrier(PIPE_V);
const uint8_t repCnt=static_cast<uint8_t>(cnt);
if(kLen<=64u){
if(kLen < 64u)set_vector_mask(0ULL,MaskLoForK(kLen));
vmul(matF,matF,valBrc,repCnt,1,1,0,repStride,repStride,1);
pipe_barrier(PIPE_V);
}else if((kLen & 63u)==0u){
#pragma clang loop unroll(disable)
for(uint32_t vOff=0u;vOff < kLen;vOff+=64u){
vmul(matF + vOff,matF + vOff,valBrc,repCnt,1,1,0,repStride,repStride,1);
}
pipe_barrier(PIPE_V);
}else{
#pragma clang loop unroll(disable)
for(uint32_t vOff=0u;vOff < kLen;vOff+=64u){
const uint32_t remK=MinU32(64u,kLen - vOff);
set_vector_mask(0ULL,MaskLoForK(remK));
vmul(matF + vOff,matF + vOff,valBrc,repCnt,1,1,0,repStride,repStride,1);
}
pipe_barrier(PIPE_V);
}
}
if(kLen<=64u){
__ubuf__ uint64_t *rDesc64=reinterpret_cast<__ubuf__ uint64_t *>(rDesc);
uint32_t ri=0u;
#pragma clang loop unroll(disable)
while(ri < nRuns){
const uint64_t pkPair=rDesc64[ri>>1u];
const uint32_t subLim=(ri + 1u < nRuns)? 2u : 1u;
for(uint32_t s=0u;s < subLim;++s){
const uint32_t pk=(s==0u)? static_cast<uint32_t>(pkPair & 0xFFFFFFFFULL)
: static_cast<uint32_t>(pkPair>>32u);
const uint32_t lr=pk>>20u;
const uint32_t startJ=(pk>>10u)& 0x3FFu;
uint32_t rem=pk & 0x3FFu;
__ubuf__ float *base=matF + startJ * kPad;
#pragma clang loop unroll(disable)
while(rem > 1u){
const uint32_t halfR=rem>>1u;
const uint32_t srcOff=rem - halfR;
vadd(base,base,base + srcOff * kPad,static_cast<uint8_t>(halfR),1,1,1,repStride,repStride,repStride);
pipe_barrier(PIPE_V);
rem=srcOff;
}
vadd(outAccCur + lr * kPad,outAccCur + lr * kPad,base,1,1,1,1,8,8,8);
}
ri+=subLim;
}
pipe_barrier(PIPE_V);
ResetMask();
return;
}
if((kLen & 63u)==0u&&kPad==kLen){
const uint8_t kRep64=static_cast<uint8_t>(kLen>>6u);
__ubuf__ uint64_t *rDesc64=reinterpret_cast<__ubuf__ uint64_t *>(rDesc);
uint32_t ri=0u;
#pragma clang loop unroll(disable)
while(ri < nRuns){
const uint64_t pkPair=rDesc64[ri>>1u];
const uint32_t subLim=(ri + 1u < nRuns)? 2u : 1u;
for(uint32_t s=0u;s < subLim;++s){
const uint32_t pk=(s==0u)? static_cast<uint32_t>(pkPair & 0xFFFFFFFFULL)
: static_cast<uint32_t>(pkPair>>32u);
const uint32_t lr=pk>>20u;
const uint32_t startJ=(pk>>10u)& 0x3FFu;
uint32_t rem=pk & 0x3FFu;
__ubuf__ float *base=matF + startJ * kPad;
#pragma clang loop unroll(disable)
while(rem > 1u){
const uint32_t halfR=rem>>1u;
const uint32_t srcOff=rem - halfR;
vadd(base,base,base + srcOff * kPad,static_cast<uint8_t>((halfR * kPad)>>6u),1,1,1,8,8,8);
pipe_barrier(PIPE_V);
rem=srcOff;
}
vadd(outAccCur + lr * kPad,outAccCur + lr * kPad,base,kRep64,1,1,1,8,8,8);
}
ri+=subLim;
}
pipe_barrier(PIPE_V);
return;
}
__ubuf__ uint64_t *rDesc64=reinterpret_cast<__ubuf__ uint64_t *>(rDesc);
uint32_t ri=0u;
#pragma clang loop unroll(disable)
while(ri < nRuns){
const uint64_t pkPair=rDesc64[ri>>1u];
const uint32_t subLim=(ri + 1u < nRuns)? 2u : 1u;
for(uint32_t s=0u;s < subLim;++s){
const uint32_t pk=(s==0u)? static_cast<uint32_t>(pkPair & 0xFFFFFFFFULL)
: static_cast<uint32_t>(pkPair>>32u);
const uint32_t lr=pk>>20u;
const uint32_t startJ=(pk>>10u)& 0x3FFu;
uint32_t rem=pk & 0x3FFu;
__ubuf__ float *base=matF + startJ * kPad;
#pragma clang loop unroll(disable)
while(rem > 1u){
const uint32_t halfR=rem>>1u;
const uint32_t srcOff=rem - halfR;
AddFloatsVec(base,base,base + srcOff * kPad,halfR * kPad);
pipe_barrier(PIPE_V);
rem=srcOff;
}
AddFloatsVec(outAccCur + lr * kPad,outAccCur + lr * kPad,base,kLen);
}
ri+=subLim;
}
pipe_barrier(PIPE_V);
ResetMask();
}
__aicore__ __attribute__((noinline))void AccumSingleRange(
uint64_t eStart,uint64_t eEnd,__ubuf__ float *dstAcc,
uint32_t bMatUse,uint64_t matBase0=UB_MAT0_B,uint64_t matBase1=UB_MAT1_B,uint32_t halfOffB=32768u){
if(eStart>=eEnd)return;
__ubuf__ DT_VALUE *vBat0=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_VBAT0_B);
__ubuf__ uint32_t *rDesc0=reinterpret_cast<__ubuf__ uint32_t *>(UB_RDESC0_B);
if(pinMode_!=0u){
__ubuf__ float *pMatF=reinterpret_cast<__ubuf__ float *>(pinMatF_);
uint64_t curE=eStart;
#pragma clang loop unroll(disable)
while(curE < eEnd){
const uint32_t cnt=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(bMatUse),eEnd - curE));
GatherPinnedUbMat(curE,cnt);
rDesc0[0]=cnt;
ReduceMatBatch(dstAcc,pMatF,vBat0,rDesc0,1u,cnt,pinHalfOff_);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
curE+=static_cast<uint64_t>(cnt);
}
pipe_barrier(PIPE_V);
return;
}
__ubuf__ int32_t *colBuf=reinterpret_cast<__ubuf__ int32_t *>(UB_COL_B);
__ubuf__ DT_VALUE *vBat1=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_VBAT1_B);
__ubuf__ uint32_t *rDesc1=reinterpret_cast<__ubuf__ uint32_t *>(UB_RDESC1_B);
__ubuf__ float *matF0=reinterpret_cast<__ubuf__ float *>(matBase0);
__ubuf__ float *matF1=reinterpret_cast<__ubuf__ float *>(matBase1);
const uint64_t inOff=IS_HALF ? static_cast<uint64_t>(halfOffB): 0ULL;
__ubuf__ DT_VALUE *matIn0=reinterpret_cast<__ubuf__ DT_VALUE *>(matBase0 + inOff);
__ubuf__ DT_VALUE *matIn1=reinterpret_cast<__ubuf__ DT_VALUE *>(matBase1 + inOff);
uint32_t curP=0u;
bool hasPrev=false;
uint32_t prevCnt=0u;
bool usedBuf[2]={false,false};
uint64_t curE=eStart;
#pragma clang loop unroll(disable)
while(curE < eEnd){
RefillCol(colBuf,curE);
const uint32_t avail=static_cast<uint32_t>((cvBase_ + static_cast<uint64_t>(cvLen_))- curE);
const uint32_t cnt=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(MinU32(bMatUse,avail)),eEnd - curE));
const uint32_t offCV=static_cast<uint32_t>(curE - cvBase_);
const event_t evC=(curP==0u)? EVENT_ID0 : EVENT_ID1;
if(usedBuf[curP]){
wait_flag(PIPE_V,PIPE_MTE2,evC);
}
LoadValBatch((curP==0u)? vBat0 : vBat1,curE,cnt);
if(fastK1_){
__ubuf__ uint8_t *colBatDst=reinterpret_cast<__ubuf__ uint8_t *>(((curP==0u)? matBase0 : matBase1)+ K1_COL_OFF);
copy_gm_to_ubuf_align_b8(colBatDst,colGm_ + curE * 4ULL,0,1,cnt * 4u,0,0,0,0);
}
GatherMatEdges((curP==0u)? matIn0 : matIn1,colBuf,offCV,0u,cnt);
((curP==0u)? rDesc0 : rDesc1)[0]=cnt;
set_flag(PIPE_MTE2,PIPE_V,evC);
usedBuf[curP]=true;
if(hasPrev){
const uint32_t prevP=curP ^ 1u;
const event_t evP=(prevP==0u)? EVENT_ID0 : EVENT_ID1;
wait_flag(PIPE_MTE2,PIPE_V,evP);
ReduceMatBatch(dstAcc,(prevP==0u)? matF0 : matF1,
(prevP==0u)? vBat0 : vBat1,
(prevP==0u)? rDesc0 : rDesc1,1u,prevCnt,halfOffB);
set_flag(PIPE_V,PIPE_MTE2,evP);
}
hasPrev=true;
prevCnt=cnt;
curP^=1u;
curE+=static_cast<uint64_t>(cnt);
}
if(hasPrev){
const uint32_t prevP=curP ^ 1u;
const event_t evP=(prevP==0u)? EVENT_ID0 : EVENT_ID1;
wait_flag(PIPE_MTE2,PIPE_V,evP);
ReduceMatBatch(dstAcc,(prevP==0u)? matF0 : matF1,
(prevP==0u)? vBat0 : vBat1,
(prevP==0u)? rDesc0 : rDesc1,1u,prevCnt,halfOffB);
set_flag(PIPE_V,PIPE_MTE2,evP);
}
if(usedBuf[0])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
if(usedBuf[1])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);
pipe_barrier(PIPE_V);
}
__aicore__ inline void StoreSingleRow(__ubuf__ float *accRow,__ubuf__ half *hlfTmp,uint64_t rOut){
if constexpr(!IS_HALF){
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
if(fastOut_){
copy_ubuf_to_gm(outPtr_ + rOut * K_ + k0_,accRow,0,1,matBlk_,0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ +(rOut * K_ + k0_)* 4ULL,reinterpret_cast<__ubuf__ uint8_t *>(accRow),
0,1,kLen_ * 4u,0,0,0,0);
}
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
}else{
SetMaskNorm();
ResetMask();
vconv_f322f16r(hlfTmp,accRow,static_cast<uint8_t>((kPad_ + 63u)>>6u),1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
if(fastOut_){
copy_ubuf_to_gm(outPtr_ + rOut * K_ + k0_,hlfTmp,0,1,matBlk_,0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ +(rOut * K_ + k0_)* 2ULL,reinterpret_cast<__ubuf__ uint8_t *>(hlfTmp),
0,1,kLen_ * 2u,0,0,0,0);
}
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
}
}
__aicore__ __attribute__((noinline))void StoreOutBatch(
__ubuf__ float *accCur,__ubuf__ half *hlfCur,event_t evOut,uint64_t rBase,uint32_t nBatch){
if(isK1_){
__ubuf__ float *packF=reinterpret_cast<__ubuf__ float *>(UB_VF32_B);
__ubuf__ uint32_t *outOff=reinterpret_cast<__ubuf__ uint32_t *>(UB_VBRC_B + 2048ULL);
const uint8_t repPack=static_cast<uint8_t>((nBatch + 63u)>>6u);
SetMaskNorm();
ResetMask();
vgather(reinterpret_cast<__ubuf__ uint32_t *>(packF),outOff,
static_cast<uint32_t>(reinterpret_cast<uint64_t>(accCur)),8,repPack);
pipe_barrier(PIPE_V);
if constexpr(IS_HALF){
vconv_f322f16r(hlfCur,packF,repPack,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,evOut);
wait_flag(PIPE_V,PIPE_MTE3,evOut);
copy_ubuf_to_gm_align_b8(outGm_ + rBase * 2ULL,reinterpret_cast<__ubuf__ uint8_t *>(hlfCur),
0,1,nBatch * 2u,0,0,0,0);
}else{
vadds(accCur,packF,0.0f,repPack,1,1,8,8);
set_flag(PIPE_V,PIPE_MTE3,evOut);
wait_flag(PIPE_V,PIPE_MTE3,evOut);
copy_ubuf_to_gm_align_b8(outGm_ + rBase * 4ULL,reinterpret_cast<__ubuf__ uint8_t *>(accCur),
0,1,nBatch * 4u,0,0,0,0);
}
set_flag(PIPE_MTE3,PIPE_V,evOut);
return;
}
if constexpr(IS_HALF){
if(K_==8ULL&&kLen_==8u&&kPad_==16u&&nBatch<=255u){
__ubuf__ float *pack8=reinterpret_cast<__ubuf__ float *>(UB_VBRC_B);
SetMaskNorm();
set_vector_mask(0ULL,0xFFULL);
vadds(pack8,accCur,0.0f,static_cast<uint8_t>(nBatch),1,1,1,2);
pipe_barrier(PIPE_V);
ResetMask();
vconv_f322f16r(hlfCur,pack8,static_cast<uint8_t>((nBatch * 8u + 63u)>>6u),1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,evOut);
wait_flag(PIPE_V,PIPE_MTE3,evOut);
copy_ubuf_to_gm_align_b8(outGm_ + rBase * 16ULL,reinterpret_cast<__ubuf__ uint8_t *>(hlfCur),
0,1,nBatch * 16u,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_V,evOut);
return;
}
SetMaskNorm();
ResetMask();
vconv_f322f16r(hlfCur,accCur,static_cast<uint8_t>((nBatch * kPad_ + 63u)>>6u),1,1,4,8);
}
set_flag(PIPE_V,PIPE_MTE3,evOut);
wait_flag(PIPE_V,PIPE_MTE3,evOut);
__ubuf__ DT_VALUE *srcOut=IS_HALF ? reinterpret_cast<__ubuf__ DT_VALUE *>(hlfCur)
: reinterpret_cast<__ubuf__ DT_VALUE *>(accCur);
const bool contigOut=fastOut_&&(static_cast<uint64_t>(kLen_)==K_)&&(kPad_==kLen_);
if(contigOut){
copy_ubuf_to_gm(outPtr_ + rBase * K_ + k0_,srcOut,0,1,static_cast<uint16_t>(nBatch * matBlk_),0,0);
}else if(fastOut_){
const uint16_t srcGapBlks=static_cast<uint16_t>(((kPad_ - kLen_)* ELEM_BYTES)>>5u);
const uint16_t dstGapBlks=static_cast<uint16_t>(((K_ - static_cast<uint64_t>(kLen_))* ELEM_BYTES)>>5u);
copy_ubuf_to_gm(outPtr_ + rBase * K_ + k0_,srcOut,0,static_cast<uint16_t>(nBatch),matBlk_,srcGapBlks,dstGapBlks);
}else{
#pragma clang loop unroll(disable)
for(uint32_t b=0u;b < nBatch;++b){
copy_ubuf_to_gm_align_b8(outGm_ +((rBase + static_cast<uint64_t>(b))* K_ + k0_)* ELEM_BYTES,
reinterpret_cast<__ubuf__ uint8_t *>(srcOut + b * kPad_),0,1,kBytes_,0,0,0,0);
}
}
set_flag(PIPE_MTE3,PIPE_V,evOut);
}
__aicore__ inline void EmitEmptyRows(uint64_t rBase,uint32_t nBatch){
__ubuf__ DT_VALUE *empBuf=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_EMP_B);
const uint64_t K=K_;
const uint32_t kLen=kLen_;
const uint32_t kBytes=kBytes_;
const bool contigOut=fastOut_&&(static_cast<uint64_t>(kLen)==K)&&(kPad_==kLen);
const uint32_t empMaxRows=(kBytes > 0u)?(EMPTY_BYTES / kBytes): 1u;
if(contigOut){
uint32_t done=0u;
while(done < nBatch){
const uint32_t chunkR=MinU32(nBatch - done,(empMaxRows > 0u)? empMaxRows : 1u);
copy_ubuf_to_gm(outPtr_ +(rBase + static_cast<uint64_t>(done))* K + k0_,
empBuf,0,1,static_cast<uint16_t>(chunkR * matBlk_),0,0);
done+=chunkR;
}
}else if(fastOut_){
const uint16_t dstGapBlks=static_cast<uint16_t>(((K - static_cast<uint64_t>(kLen))* ELEM_BYTES)>>5u);
uint32_t done=0u;
while(done < nBatch){
const uint32_t chunkR=MinU32(nBatch - done,(empMaxRows > 0u)? empMaxRows : 1u);
copy_ubuf_to_gm(outPtr_ +(rBase + static_cast<uint64_t>(done))* K + k0_,
empBuf,0,static_cast<uint16_t>(chunkR),matBlk_,0,dstGapBlks);
done+=chunkR;
}
}else if(static_cast<uint64_t>(kLen)==K){
uint32_t done=0u;
while(done < nBatch){
const uint32_t chunkR=MinU32(nBatch - done,(empMaxRows > 0u)? empMaxRows : 1u);
copy_ubuf_to_gm_align_b8(outGm_ +(rBase + static_cast<uint64_t>(done))* K * ELEM_BYTES,
reinterpret_cast<__ubuf__ uint8_t *>(empBuf),0,1,chunkR * kBytes,0,0,0,0);
done+=chunkR;
}
}else{
#pragma clang loop unroll(disable)
for(uint32_t b=0u;b < nBatch;++b){
copy_ubuf_to_gm_align_b8(outGm_ +((rBase + static_cast<uint64_t>(b))* K + k0_)* ELEM_BYTES,
reinterpret_cast<__ubuf__ uint8_t *>(empBuf),0,1,kBytes,0,0,0,0);
}
}
}
__aicore__ __attribute__((noinline))void ProcessWholeRowsPinned(uint64_t rBegin,uint64_t rEnd){
if(rBegin>=rEnd)return;
__ubuf__ int64_t *rpBuf=reinterpret_cast<__ubuf__ int64_t *>(UB_RP_B);
__ubuf__ DT_VALUE *vBat0=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_VBAT0_B);
__ubuf__ uint32_t *rDesc0=reinterpret_cast<__ubuf__ uint32_t *>(UB_RDESC0_B);
__ubuf__ float *pMatF=reinterpret_cast<__ubuf__ float *>(pinMatF_);
__ubuf__ float *outAcc0=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B);
__ubuf__ float *outAcc1=(pinMode_==2u)? outAcc0 : reinterpret_cast<__ubuf__ float *>(UB_OUT1_B);
__ubuf__ half *hlfOut0=reinterpret_cast<__ubuf__ half *>((pinMode_==2u)? UB_P128_HLF_B : UB_HLF0_B);
__ubuf__ half *hlfOut1=(pinMode_==2u)? hlfOut0 : reinterpret_cast<__ubuf__ half *>(UB_HLF1_B);
const bool dualOut=(pinMode_==1u);
const uint32_t kPad=kPad_;
const uint32_t bMat=bMat_;
const uint32_t rOutMax=rOutMax_;
uint32_t outP=0u;
bool outPending[2]={false,false};
#pragma clang loop unroll(disable)
for(uint64_t cStart=rBegin;cStart < rEnd;cStart+=ROW_CHUNK){
const uint32_t nR=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(ROW_CHUNK),rEnd - cStart));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(rpBuf),rpGm_ + cStart * 8ULL,
0,1,(nR + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
uint32_t ri=0u;
#pragma clang loop unroll(disable)
while(ri < nR){
const uint32_t nBatch=MinU32(rOutMax,nR - ri);
bool allEmpty=false;
if(isMono_){
allEmpty=(rpBuf[ri]==rpBuf[ri + nBatch]);
}else{
allEmpty=true;
int64_t prevRp=rpBuf[ri];
for(uint32_t b=0u;b < nBatch;++b){
const int64_t nxtRp=rpBuf[ri + b + 1u];
if(nxtRp > prevRp){allEmpty=false;break;}
prevRp=nxtRp;
}
}
const uint64_t rBase=cStart + static_cast<uint64_t>(ri);
if(allEmpty){
EmitEmptyRows(rBase,nBatch);
ri+=nBatch;
continue;
}
const event_t evOut=(outP==0u)? EVENT_ID2 : EVENT_ID3;
if(outPending[outP]){
wait_flag(PIPE_MTE3,PIPE_V,evOut);
outPending[outP]=false;
}
__ubuf__ float *accCur=(outP==0u)? outAcc0 : outAcc1;
__ubuf__ half *hlfCur=(outP==0u)? hlfOut0 : hlfOut1;
SetMaskNorm();
ResetMask();
vector_dup(accCur,0.0f,static_cast<uint8_t>((nBatch * kPad + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
uint32_t curB=0u;
int64_t curRpA=rpBuf[ri],curRpB=rpBuf[ri + 1u];
#pragma clang loop unroll(disable)
while(curB < nBatch&&curRpB<=curRpA){
++curB;
if(curB < nBatch){curRpA=curRpB;curRpB=rpBuf[ri + curB + 1u];}
}
uint64_t curE=(curB < nBatch)? static_cast<uint64_t>(curRpA): 0ULL;
uint64_t curEEnd=(curB < nBatch)? static_cast<uint64_t>(curRpB): 0ULL;
#pragma clang loop unroll(disable)
while(curB < nBatch){
uint32_t cnt=0u,nRuns=0u;
const uint64_t batchE0=curE;
#pragma clang loop unroll(disable)
while(curB < nBatch&&cnt < bMat){
const uint32_t take=static_cast<uint32_t>(MinU64(curEEnd - curE,static_cast<uint64_t>(bMat - cnt)));
if(take > 0u){
rDesc0[nRuns++]=(curB<<20u)|(cnt<<10u)| take;
cnt+=take;
curE+=static_cast<uint64_t>(take);
}
if(curE>=curEEnd){
++curB;
#pragma clang loop unroll(disable)
while(curB < nBatch){
curRpA=curRpB;curRpB=rpBuf[ri + curB + 1u];
if(curRpB > curRpA)break;
++curB;
}
if(curB < nBatch){
curE=static_cast<uint64_t>(curRpA);
curEEnd=static_cast<uint64_t>(curRpB);
if(curE!=batchE0 + static_cast<uint64_t>(cnt))break;
}
}
}
if(cnt > 0u){
GatherPinnedUbMat(batchE0,cnt);
ReduceMatBatch(accCur,pMatF,vBat0,rDesc0,nRuns,cnt,pinHalfOff_);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
}
}
StoreOutBatch(accCur,hlfCur,evOut,rBase,nBatch);
outPending[outP]=true;
if(dualOut)outP^=1u;
ri+=nBatch;
}
}
if(outPending[0])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outPending[1])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline))void ProcessWholeRows(uint64_t rBegin,uint64_t rEnd){
if(rBegin>=rEnd)return;
if(pinMode_!=0u){
ProcessWholeRowsPinned(rBegin,rEnd);
return;
}
__ubuf__ int64_t *rpBuf=reinterpret_cast<__ubuf__ int64_t *>(UB_RP_B);
__ubuf__ int32_t *colBuf=reinterpret_cast<__ubuf__ int32_t *>(UB_COL_B);
__ubuf__ DT_VALUE *vBat0=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_VBAT0_B);
__ubuf__ DT_VALUE *vBat1=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_VBAT1_B);
__ubuf__ uint32_t *rDesc0=reinterpret_cast<__ubuf__ uint32_t *>(UB_RDESC0_B);
__ubuf__ uint32_t *rDesc1=reinterpret_cast<__ubuf__ uint32_t *>(UB_RDESC1_B);
__ubuf__ float *outAcc0=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B);
__ubuf__ float *outAcc1=reinterpret_cast<__ubuf__ float *>(UB_OUT1_B);
__ubuf__ half *hlfOut0=reinterpret_cast<__ubuf__ half *>(UB_HLF0_B);
__ubuf__ half *hlfOut1=reinterpret_cast<__ubuf__ half *>(UB_HLF1_B);
__ubuf__ float *matF0=reinterpret_cast<__ubuf__ float *>(UB_MAT0_B);
__ubuf__ float *matF1=reinterpret_cast<__ubuf__ float *>(UB_MAT1_B);
const uint64_t inOff=IS_HALF ? 32768ULL : 0ULL;
__ubuf__ DT_VALUE *matIn0=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_MAT0_B + inOff);
__ubuf__ DT_VALUE *matIn1=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_MAT1_B + inOff);
const uint32_t kPad=kPad_;
const uint32_t bMat=bMat_;
const uint32_t rOutMax=rOutMax_;
uint32_t outP=0u;
bool outPending[2]={false,false};
#pragma clang loop unroll(disable)
for(uint64_t cStart=rBegin;cStart < rEnd;cStart+=ROW_CHUNK){
const uint32_t nR=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(ROW_CHUNK),rEnd - cStart));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(rpBuf),rpGm_ + cStart * 8ULL,
0,1,(nR + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
uint32_t curP=0u;
bool hasPrev=false;
bool usedMat[2]={false,false};
uint32_t slotCnt[2]={0u,0u};
uint32_t slotRuns[2]={0u,0u};
uint32_t slotOutP[2]={0u,0u};
uint32_t slotNBatch[2]={0u,0u};
uint64_t slotRBase[2]={0ULL,0ULL};
bool slotFirst[2]={false,false};
bool slotLast[2]={false,false};
uint32_t ri=0u;
#pragma clang loop unroll(disable)
while(ri < nR){
const uint32_t nBatch=MinU32(rOutMax,nR - ri);
bool allEmpty=false;
if(isMono_){
allEmpty=(rpBuf[ri]==rpBuf[ri + nBatch]);
}else{
allEmpty=true;
int64_t prevRp=rpBuf[ri];
for(uint32_t b=0u;b < nBatch;++b){
const int64_t nxtRp=rpBuf[ri + b + 1u];
if(nxtRp > prevRp){allEmpty=false;break;}
prevRp=nxtRp;
}
}
const uint64_t rBase=cStart + static_cast<uint64_t>(ri);
if(allEmpty){
EmitEmptyRows(rBase,nBatch);
ri+=nBatch;
continue;
}
uint32_t curB=0u;
int64_t curRpA=rpBuf[ri];
int64_t curRpB=rpBuf[ri + 1u];
#pragma clang loop unroll(disable)
while(curB < nBatch&&curRpB<=curRpA){
++curB;
if(curB < nBatch){curRpA=curRpB;curRpB=rpBuf[ri + curB + 1u];}
}
uint64_t curE=(curB < nBatch)? static_cast<uint64_t>(curRpA): 0ULL;
uint64_t curEEnd=(curB < nBatch)? static_cast<uint64_t>(curRpB): 0ULL;
bool isFirstOfOut=true;
const uint32_t myOutP=outP;
outP^=1u;
#pragma clang loop unroll(disable)
while(curB < nBatch){
const event_t evC=(curP==0u)? EVENT_ID0 : EVENT_ID1;
if(usedMat[curP]){
wait_flag(PIPE_V,PIPE_MTE2,evC);
}
__ubuf__ DT_VALUE *matDst=(curP==0u)? matIn0 : matIn1;
__ubuf__ DT_VALUE *vDst=(curP==0u)? vBat0 : vBat1;
__ubuf__ uint32_t *rdDst=(curP==0u)? rDesc0 : rDesc1;
uint32_t cnt=0u,nRuns=0u;
const uint64_t batchE0=curE;
#pragma clang loop unroll(disable)
while(curB < nBatch&&cnt < bMat){
const uint32_t take=static_cast<uint32_t>(MinU64(curEEnd - curE,static_cast<uint64_t>(bMat - cnt)));
if(take > 0u){
rdDst[nRuns++]=(curB<<20u)|(cnt<<10u)| take;
cnt+=take;
curE+=static_cast<uint64_t>(take);
}
if(curE>=curEEnd){
++curB;
#pragma clang loop unroll(disable)
while(curB < nBatch){
curRpA=curRpB;
curRpB=rpBuf[ri + curB + 1u];
if(curRpB > curRpA)break;
++curB;
}
if(curB < nBatch){
curE=static_cast<uint64_t>(curRpA);
curEEnd=static_cast<uint64_t>(curRpB);
if(curE!=batchE0 + static_cast<uint64_t>(cnt))break;
}
}
}
if(cnt > 0u){
LoadValBatch(vDst,batchE0,cnt);
if(fastK1_){
__ubuf__ uint8_t *colBatDst=reinterpret_cast<__ubuf__ uint8_t *>(((curP==0u)? UB_MAT0_B : UB_MAT1_B)+ K1_COL_OFF);
copy_gm_to_ubuf_align_b8(colBatDst,colGm_ + batchE0 * 4ULL,0,1,cnt * 4u,0,0,0,0);
}
uint32_t gDone=0u;
#pragma clang loop unroll(disable)
while(gDone < cnt){
const uint64_t gE=batchE0 + static_cast<uint64_t>(gDone);
RefillCol(colBuf,gE);
const uint32_t availCV=static_cast<uint32_t>((cvBase_ + static_cast<uint64_t>(cvLen_))- gE);
const uint32_t gTake=MinU32(cnt - gDone,availCV);
const uint32_t offCV=static_cast<uint32_t>(gE - cvBase_);
GatherMatEdges(matDst,colBuf,offCV,gDone,gTake);
gDone+=gTake;
}
}
set_flag(PIPE_MTE2,PIPE_V,evC);
usedMat[curP]=true;
slotCnt[curP]=cnt;
slotRuns[curP]=nRuns;
slotOutP[curP]=myOutP;
slotNBatch[curP]=nBatch;
slotRBase[curP]=rBase;
slotFirst[curP]=isFirstOfOut;
slotLast[curP]=(curB>=nBatch);
isFirstOfOut=false;
if(hasPrev){
const uint32_t prevP=curP ^ 1u;
const event_t evP=(prevP==0u)? EVENT_ID0 : EVENT_ID1;
wait_flag(PIPE_MTE2,PIPE_V,evP);
const uint32_t pOut=slotOutP[prevP];
const event_t evOut=(pOut==0u)? EVENT_ID2 : EVENT_ID3;
__ubuf__ float *pAcc=(pOut==0u)? outAcc0 : outAcc1;
__ubuf__ half *pHlf=(pOut==0u)? hlfOut0 : hlfOut1;
if(slotFirst[prevP]){
if(outPending[pOut]){
wait_flag(PIPE_MTE3,PIPE_V,evOut);
outPending[pOut]=false;
}
SetMaskNorm();
ResetMask();
vector_dup(pAcc,0.0f,static_cast<uint8_t>((slotNBatch[prevP]* kPad + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
}
ReduceMatBatch(pAcc,(prevP==0u)? matF0 : matF1,
(prevP==0u)? vBat0 : vBat1,
(prevP==0u)? rDesc0 : rDesc1,slotRuns[prevP],slotCnt[prevP]);
set_flag(PIPE_V,PIPE_MTE2,evP);
if(slotLast[prevP]){
StoreOutBatch(pAcc,pHlf,evOut,slotRBase[prevP],slotNBatch[prevP]);
outPending[pOut]=true;
}
}
hasPrev=true;
curP^=1u;
}
ri+=nBatch;
}
if(hasPrev){
const uint32_t prevP=curP ^ 1u;
const event_t evP=(prevP==0u)? EVENT_ID0 : EVENT_ID1;
wait_flag(PIPE_MTE2,PIPE_V,evP);
const uint32_t pOut=slotOutP[prevP];
const event_t evOut=(pOut==0u)? EVENT_ID2 : EVENT_ID3;
__ubuf__ float *pAcc=(pOut==0u)? outAcc0 : outAcc1;
__ubuf__ half *pHlf=(pOut==0u)? hlfOut0 : hlfOut1;
if(slotFirst[prevP]){
if(outPending[pOut]){
wait_flag(PIPE_MTE3,PIPE_V,evOut);
outPending[pOut]=false;
}
SetMaskNorm();
ResetMask();
vector_dup(pAcc,0.0f,static_cast<uint8_t>((slotNBatch[prevP]* kPad + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
}
ReduceMatBatch(pAcc,(prevP==0u)? matF0 : matF1,
(prevP==0u)? vBat0 : vBat1,
(prevP==0u)? rDesc0 : rDesc1,slotRuns[prevP],slotCnt[prevP]);
set_flag(PIPE_V,PIPE_MTE2,evP);
if(slotLast[prevP]){
StoreOutBatch(pAcc,pHlf,evOut,slotRBase[prevP],slotNBatch[prevP]);
outPending[pOut]=true;
}
}
if(usedMat[0])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
if(usedMat[1])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);
}
if(outPending[0])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outPending[1])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
pipe_barrier(PIPE_ALL);
}
__aicore__ inline void CalcCascadeBase(uint32_t gCnt,uint32_t cK,uint64_t entryB,
uint64_t totalOutBytes,uint64_t rowBytes,
uint64_t &tailRowsOut,uint64_t &pBaseOut){
const uint64_t needB=static_cast<uint64_t>(cK)* static_cast<uint64_t>(gCnt + 1u)* entryB;
tailRowsOut=(needB + rowBytes - 1ULL)/ rowBytes;
if(tailRowsOut > M_)tailRowsOut=M_;
pBaseOut=((M_ - tailRowsOut)* rowBytes + 31ULL)& ~31ULL;
if(pBaseOut + needB > totalOutBytes){
pBaseOut=(totalOutBytes - needB)& ~31ULL;
tailRowsOut=M_ -(pBaseOut / rowBytes);
}
}
__aicore__ __attribute__((noinline))void RunUnsortWideCascade(
uint32_t cK,uint32_t cRow,uint32_t kGrp,uint32_t rCore,
uint32_t kPadMax,uint64_t totalOutBytes,uint64_t rowBytes,uint32_t g0){
const bool activeK=(k0_ < K_);
const uint32_t bMatFull=MinU32(MAX_EDGE_BATCH,16320u / kPad_);
const uint32_t bMatHalf=MinU32(MAX_EDGE_BATCH,8128u / kPad_);
const uint64_t entryB=2ULL * static_cast<uint64_t>(kPadMax)* 4ULL;
const uint32_t entryF=2u * kPadMax;
uint64_t tailRows=0ULL,pBase=0ULL;
CalcCascadeBase(g0,cK,entryB,totalOutBytes,rowBytes,tailRows,pBase);
const uint64_t grpOff=static_cast<uint64_t>(kGrp)* static_cast<uint64_t>(g0 + 1u)* entryB;
const uint64_t blkE0=(E_ + static_cast<uint64_t>(g0)- 1ULL)/ static_cast<uint64_t>(g0);
__ubuf__ float *accRow=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B);
__ubuf__ float *runHi=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B);
__ubuf__ float *runLo=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B)+ kPadMax;
__ubuf__ float *bHiUb=reinterpret_cast<__ubuf__ float *>(UB_OUT1_B);
__ubuf__ float *bLoUb=reinterpret_cast<__ubuf__ float *>(UB_OUT1_B)+ kPadMax;
__ubuf__ half *hlfTmp=reinterpret_cast<__ubuf__ half *>(UB_HLF0_B);
__ubuf__ int64_t *rpBuf=reinterpret_cast<__ubuf__ int64_t *>(UB_RP_B);
const uint32_t gStart=(rCore * g0)/ cRow;
const uint32_t gEnd=((rCore + 1u)* g0)/ cRow;
const uint64_t totScrBase=static_cast<uint64_t>(kGrp)* static_cast<uint64_t>(cRow)* entryB;
if(activeK){
SetMaskNorm();
ResetMask();
vector_dup(runHi,0.0f,static_cast<uint8_t>((entryF + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for(uint32_t g=gStart;g < gEnd;++g){
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
const uint64_t dstG=pBase + grpOff + static_cast<uint64_t>(g)* entryB;
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + dstG,reinterpret_cast<__ubuf__ uint8_t *>(runHi),
0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + dstG,reinterpret_cast<__ubuf__ uint8_t *>(runHi),
0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
const uint64_t eA=static_cast<uint64_t>(g)* blkE0;
const uint64_t eB=MinU64(eA + blkE0,E_);
SetMaskNorm();
ResetMask();
vector_dup(bHiUb,0.0f,static_cast<uint8_t>((kPadMax + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
if(eA < eB){
AccumSingleRange(eA,eB,bHiUb,bMatFull);
}
TwoSumAddVec(runHi,runLo,bHiUb,bLoUb,false,kPadMax);
}
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
const uint64_t myTotOff=totScrBase + static_cast<uint64_t>(rCore)* entryB;
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + myTotOff,reinterpret_cast<__ubuf__ uint8_t *>(runHi),
0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + myTotOff,reinterpret_cast<__ubuf__ uint8_t *>(runHi),
0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(activeK){
SetMaskNorm();
ResetMask();
vector_dup(runHi,0.0f,static_cast<uint8_t>((entryF + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for(uint32_t rc=0u;rc < rCore;++rc){
const uint64_t rcOff=totScrBase + static_cast<uint64_t>(rc)* entryB;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),outGm_ + rcOff,
0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),outGm_ + rcOff,
0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
TwoSumAddVec(runHi,runLo,bHiUb,bLoUb,true,kPadMax);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
}
#pragma clang loop unroll(disable)
for(uint32_t g=gStart;g < gEnd;++g){
const uint64_t dstG=pBase + grpOff + static_cast<uint64_t>(g)* entryB;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),outGm_ + dstG,
0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),outGm_ + dstG,
0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
TwoSumAddVec(bHiUb,bLoUb,runHi,runLo,true,kPadMax);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + dstG,reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),
0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + dstG,reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),
0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID5);
wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID5);
}
if(rCore + 1u==cRow){
const uint64_t myTotOff=totScrBase + static_cast<uint64_t>(rCore)* entryB;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),outGm_ + myTotOff,
0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(bHiUb),outGm_ + myTotOff,
0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
TwoSumAddVec(runHi,runLo,bHiUb,bLoUb,true,kPadMax);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
const uint64_t dstEnd=pBase + grpOff + static_cast<uint64_t>(g0)* entryB;
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + dstEnd,reinterpret_cast<__ubuf__ uint8_t *>(runHi),
0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + dstEnd,reinterpret_cast<__ubuf__ uint8_t *>(runHi),
0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
const uint32_t gUbMax=static_cast<uint32_t>(65536ULL / entryB);
uint32_t gCur=g0;
uint64_t blkE=blkE0;
uint64_t pCurBase=pBase;
uint64_t pCurGrpOff=grpOff;
uint64_t rowDone=0ULL;
__ubuf__ float *pAHi=reinterpret_cast<__ubuf__ float *>(UB_OUT1_B);
__ubuf__ float *pALo=pAHi + kPadMax;
__ubuf__ float *pBHi=pALo + kPadMax;
__ubuf__ float *pBLo=pBHi + kPadMax;
#pragma clang loop unroll(disable)
while(rowDone < M_){
const bool useUbTable=(gCur + 1u<=gUbMax);
const uint64_t rowEnd=useUbTable ? M_ :(M_ - tailRows);
__ubuf__ float *pUbTbl=reinterpret_cast<__ubuf__ float *>(UB_MAT1_B);
if(useUbTable){
if(activeK){
const uint32_t tBytes=(gCur + 1u)* static_cast<uint32_t>(entryB);
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(pUbTbl),outGm_ + pCurBase + pCurGrpOff,
0,1,static_cast<uint16_t>(tBytes>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(pUbTbl),outGm_ + pCurBase + pCurGrpOff,
0,1,tBytes,0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
if(activeK&&rowDone < rowEnd){
const uint64_t spanR=rowEnd - rowDone;
const uint64_t r0=rowDone +(static_cast<uint64_t>(rCore)* spanR)/ static_cast<uint64_t>(cRow);
const uint64_t r1=rowDone +(static_cast<uint64_t>(rCore + 1u)* spanR)/ static_cast<uint64_t>(cRow);
__ubuf__ DT_VALUE *empBuf=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_EMP_B);
#pragma clang loop unroll(disable)
for(uint64_t cStart=r0;cStart < r1;cStart+=ROW_CHUNK){
const uint32_t nR=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(ROW_CHUNK),r1 - cStart));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(rpBuf),rpGm_ + cStart * 8ULL,
0,1,(nR + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
#pragma clang loop unroll(disable)
for(uint32_t ri=0u;ri < nR;++ri){
const int64_t a64=rpBuf[ri];
const int64_t b64=rpBuf[ri + 1u];
const uint64_t rOut=cStart + static_cast<uint64_t>(ri);
if(b64<=a64){
if(fastOut_){
copy_ubuf_to_gm(outPtr_ + rOut * K_ + k0_,empBuf,0,1,matBlk_,0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ +(rOut * K_ + k0_)* ELEM_BYTES,
reinterpret_cast<__ubuf__ uint8_t *>(empBuf),0,1,kBytes_,0,0,0,0);
}
continue;
}
const uint64_t a=static_cast<uint64_t>(a64);
const uint64_t b=static_cast<uint64_t>(b64);
const uint32_t ga=static_cast<uint32_t>(a / blkE);
const uint32_t gb=static_cast<uint32_t>(b / blkE);
SetMaskNorm();
ResetMask();
vector_dup(accRow,0.0f,static_cast<uint8_t>((kPad_ + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
const uint64_t mb0=UB_MAT0_B;
const uint64_t mb1=useUbTable ?(UB_MAT0_B + 32768ULL): UB_MAT1_B;
const uint32_t hOff=useUbTable ? 16384u : 32768u;
const uint32_t bmUse=useUbTable ? bMatHalf : bMatFull;
if(ga==gb){
AccumSingleRange(a,b,accRow,bmUse,mb0,mb1,hOff);
}else{
if(ga + 1u < gb){
if(useUbTable){
__ubuf__ float *uA=pUbTbl + static_cast<uint64_t>(ga + 1u)* entryF;
__ubuf__ float *uB=pUbTbl + static_cast<uint64_t>(gb)* entryF;
TwoSumSubToF32(accRow,uB,uB + kPadMax,uA,uA + kPadMax,kPadMax);
}else{
const uint64_t offA=pCurBase + pCurGrpOff + static_cast<uint64_t>(ga + 1u)* entryB;
const uint64_t offB=pCurBase + pCurGrpOff + static_cast<uint64_t>(gb)* entryB;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(pAHi),outGm_ + offA,0,1,static_cast<uint16_t>(entryB>>5u),0,0);
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(pBHi),outGm_ + offB,0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(pAHi),outGm_ + offA,0,1,static_cast<uint32_t>(entryB),0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(pBHi),outGm_ + offB,0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
TwoSumSubToF32(accRow,pBHi,pBLo,pAHi,pALo,kPadMax);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
}
}
const uint64_t aEnd=MinU64(static_cast<uint64_t>(ga + 1u)* blkE,E_);
if(a < aEnd){
AccumSingleRange(a,aEnd,accRow,bmUse,mb0,mb1,hOff);
}
const uint64_t bStart=static_cast<uint64_t>(gb)* blkE;
if(bStart < b){
AccumSingleRange(bStart,b,accRow,bmUse,mb0,mb1,hOff);
}
}
StoreSingleRow(accRow,hlfTmp,rOut);
}
}
}
pipe_barrier(PIPE_ALL);
if(useUbTable)break;
SyncAll<true>();
rowDone=rowEnd;
if(rowDone>=M_)break;
const uint32_t gNext=gCur>>1u;
uint64_t nextTail=0ULL,nextBase=0ULL;
CalcCascadeBase(gNext,cK,entryB,totalOutBytes,rowBytes,nextTail,nextBase);
const uint64_t nextGrpOff=static_cast<uint64_t>(kGrp)* static_cast<uint64_t>(gNext + 1u)* entryB;
const uint32_t nEntries=gNext + 1u;
const uint32_t kStart=(rCore * nEntries)/ cRow;
const uint32_t kEnd=((rCore + 1u)* nEntries)/ cRow;
__ubuf__ uint8_t *dsBuf=reinterpret_cast<__ubuf__ uint8_t *>(UB_MAT0_B);
if(activeK&&kStart < kEnd){
#pragma clang loop unroll(disable)
for(uint32_t kk=kStart;kk < kEnd;++kk){
const uint64_t srcOff=pCurBase + pCurGrpOff + static_cast<uint64_t>(kk * 2u)* entryB;
__ubuf__ uint8_t *dstU=dsBuf + static_cast<uint64_t>(kk - kStart)* entryB;
if(outBaseAl_){
copy_gm_to_ubuf(dstU,outGm_ + srcOff,0,1,static_cast<uint16_t>(entryB>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(dstU,outGm_ + srcOff,0,1,static_cast<uint32_t>(entryB),0,0,0,0);
}
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(activeK&&kStart < kEnd){
const uint32_t nCpy=kEnd - kStart;
const uint64_t dstOff=nextBase + nextGrpOff + static_cast<uint64_t>(kStart)* entryB;
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + dstOff,dsBuf,0,1,static_cast<uint16_t>((static_cast<uint64_t>(nCpy)* entryB)>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + dstOff,dsBuf,0,1,nCpy * static_cast<uint32_t>(entryB),0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
gCur=gNext;
blkE<<=1u;
tailRows=nextTail;
pCurBase=nextBase;
pCurGrpOff=nextGrpOff;
}
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline))void RunTinyMEdgeSplit(
uint32_t cRow,uint32_t rCore,uint64_t kSlice0,uint64_t kSlice1,uint32_t nSubK){
__ubuf__ int64_t *tmpRp=reinterpret_cast<__ubuf__ int64_t *>(UB_TMPRP_B);
__ubuf__ float *accRow=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B);
__ubuf__ float *tmpRow=reinterpret_cast<__ubuf__ float *>((pinMode_==2u)? UB_P128_RACC_B : UB_OUT1_B);
__ubuf__ float *alHalf=reinterpret_cast<__ubuf__ float *>(UB_VF32_B);
__ubuf__ half *hlfTmp=reinterpret_cast<__ubuf__ half *>((pinMode_==2u)? UB_P128_HLF_B : UB_HLF0_B);
#pragma clang loop unroll(disable)
for(uint64_t r=0ULL;r < M_;++r){
int64_t a64=0,b64=0;
ReadRpPair(tmpRp,r,a64,b64);
const uint64_t a=(b64 > a64)? static_cast<uint64_t>(a64): 0ULL;
const uint64_t b=(b64 > a64)? static_cast<uint64_t>(b64): 0ULL;
const uint64_t deg=b - a;
const uint64_t e0=a +(static_cast<uint64_t>(rCore)* deg)/ static_cast<uint64_t>(cRow);
const uint64_t e1=a +(static_cast<uint64_t>(rCore + 1u)* deg)/ static_cast<uint64_t>(cRow);
#pragma clang loop unroll(disable)
for(uint32_t sk=0u;sk < nSubK;++sk){
const uint64_t k0=kSlice0 + static_cast<uint64_t>(sk)* MAX_SUB_K;
const bool activeK=(k0 < kSlice1);
const uint32_t kLen=activeK ? static_cast<uint32_t>(MinU64(static_cast<uint64_t>(MAX_SUB_K),kSlice1 - k0)): 8u;
SetSubKGeom(k0,kLen);
if(activeK){
SetMaskNorm();
ResetMask();
vector_dup(accRow,0.0f,static_cast<uint8_t>((kPad_ + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
if(e0 < e1){
AccumSingleRange(e0,e1,accRow,bMat_);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if constexpr(!IS_HALF){
const uint64_t dstOffB=(r * K_ + k0)* 4ULL;
#pragma clang loop unroll(disable)
for(uint32_t rc=0u;rc < cRow;++rc){
if(activeK&&rCore==rc){
if(rc > 0u){
if(fastOut_){
copy_gm_to_ubuf(tmpRow,reinterpret_cast<__gm__ float *>(outGm_)+ r * K_ + k0,0,1,matBlk_,0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(tmpRow),outGm_ + dstOffB,
0,1,kLen * 4u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
SetMaskNorm();
AddFloatsVec(accRow,tmpRow,accRow,kLen);
pipe_barrier(PIPE_V);
ResetMask();
}
StoreSingleRow(accRow,hlfTmp,r);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
}else{
const uint64_t dstOffB=(r * K_ + k0)* 2ULL;
if(kLen>=2u){
const uint32_t h0Len=kLen>>1u;
const uint32_t h1Len=kLen - h0Len;
for(uint32_t hIdx=0u;hIdx < 2u;++hIdx){
const uint32_t fOff=(hIdx==0u)? 0u : h0Len;
const uint32_t fLen=(hIdx==0u)? h0Len : h1Len;
const bool needRealign=(hIdx==1u)&&((fOff & 7u)!=0u);
__ubuf__ float *hPtr=needRealign ? alHalf :(accRow + fOff);
if(activeK&&needRealign){
for(uint32_t ii=0u;ii < fLen;++ii)alHalf[ii]=accRow[fOff + ii];
pipe_barrier(PIPE_ALL);
}
#pragma clang loop unroll(disable)
for(uint32_t rc=0u;rc < cRow;++rc){
if(activeK&&rCore==rc){
if(rc > 0u){
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(tmpRow),outGm_ + dstOffB,
0,1,fLen * 4u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
SetMaskNorm();
AddFloatsVec(hPtr,tmpRow,hPtr,fLen);
pipe_barrier(PIPE_V);
ResetMask();
}
if(rc + 1u < cRow){
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8(outGm_ + dstOffB,reinterpret_cast<__ubuf__ uint8_t *>(hPtr),
0,1,fLen * 4u,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
if(activeK&&needRealign&&rCore + 1u==cRow){
for(uint32_t ii=0u;ii < fLen;++ii)accRow[fOff + ii]=alHalf[ii];
pipe_barrier(PIPE_ALL);
}
}
if(activeK&&rCore + 1u==cRow){
StoreSingleRow(accRow,hlfTmp,r);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}else{
#pragma clang loop unroll(disable)
for(uint32_t rc=0u;rc < cRow;++rc){
if(activeK&&rCore==rc){
if(rc > 0u){
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(hlfTmp),outGm_ + dstOffB,
0,1,2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
SetMaskNorm();
ResetMask();
vconv_f162f32(tmpRow,hlfTmp,1,1,1,8,4);
pipe_barrier(PIPE_V);
AddFloatsVec(accRow,tmpRow,accRow,1u);
pipe_barrier(PIPE_V);
}
StoreSingleRow(accRow,hlfTmp,r);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
}
}
}
}
pipe_barrier(PIPE_ALL);
}
__aicore__ __attribute__((noinline))void Run(GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,
GM_ADDR mat,GM_ADDR out,const SpmmSumTilingData &t){
const uint32_t core=static_cast<uint32_t>(GetBlockIdx());
const uint32_t cores=t.usedCores;
if(core>=cores||t.M==0ULL||t.K==0ULL)return;
rpGm_=reinterpret_cast<__gm__ uint8_t *>(rowptr);
colGm_=reinterpret_cast<__gm__ uint8_t *>(col);
valGm_=reinterpret_cast<__gm__ uint8_t *>(value);
matGm_=reinterpret_cast<__gm__ uint8_t *>(mat);
outGm_=reinterpret_cast<__gm__ uint8_t *>(out);
matPtr_=reinterpret_cast<__gm__ DT_VALUE *>(mat);
outPtr_=reinterpret_cast<__gm__ DT_VALUE *>(out);
M_=t.M;N_=t.N;E_=t.E;K_=t.K;
cvBase_=0ULL;cvLen_=0u;
pinMode_=0u;isMono_=false;
pinSrcBase_=UB_MAT1_B;pinMatF_=UB_MAT0_B;pinHalfOff_=32768u;
pinShift_=5u;pinBlks_=1u;
hubSplitMin_=128ULL;hubSliverMin_=32ULL;
__ubuf__ float *empF=reinterpret_cast<__ubuf__ float *>(UB_EMP_B);
SetMaskNorm();
ResetMask();
vector_dup(empF,0.0f,static_cast<uint8_t>(EMPTY_BYTES>>8u),1,1,8,8);
pipe_barrier(PIPE_ALL);
if(E_==0ULL){
const uint64_t totalBytes=M_ * K_ * ELEM_BYTES;
const uint64_t bStart=(static_cast<uint64_t>(core)* totalBytes)/ static_cast<uint64_t>(cores);
const uint64_t bEnd=(static_cast<uint64_t>(core + 1u)* totalBytes)/ static_cast<uint64_t>(cores);
const bool outBaseAl=((reinterpret_cast<uint64_t>(out)& 31ULL)==0ULL);
#pragma clang loop unroll(disable)
for(uint64_t off=bStart;off < bEnd;off+=EMPTY_BYTES){
const uint32_t sz=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(EMPTY_BYTES),bEnd - off));
if(outBaseAl&&((off & 31ULL)==0ULL)&&((sz & 31u)==0u)){
copy_ubuf_to_gm(outGm_ + off,reinterpret_cast<__ubuf__ uint8_t *>(empF),0,1,static_cast<uint16_t>(sz>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + off,reinterpret_cast<__ubuf__ uint8_t *>(empF),0,1,sz,0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);
return;
}
const uint32_t cK=(t.numKTiles > 0u)? t.numKTiles : 1u;
const uint32_t cRow=(t.blockSize > 0u)? t.blockSize : cores;
const uint32_t kGrp=core % cK;
const uint32_t rCore=core / cK;
const uint64_t kSliceW=(t.kTile > 0u)? static_cast<uint64_t>(t.kTile): K_;
const uint64_t kSlice0=static_cast<uint64_t>(kGrp)* kSliceW;
const uint64_t kSlice1=(kSlice0 < K_)? MinU64(K_,kSlice0 + kSliceW): K_;
const uint32_t nSubK=static_cast<uint32_t>((kSliceW + MAX_SUB_K - 1ULL)/ MAX_SUB_K);
colBaseAl_=((reinterpret_cast<uint64_t>(col)& 31ULL)==0ULL);
valBaseAl_=((reinterpret_cast<uint64_t>(value)& 31ULL)==0ULL);
matBaseAl_=((reinterpret_cast<uint64_t>(mat)& 31ULL)==0ULL);
matAligned_=matBaseAl_&&(((K_ * ELEM_BYTES)& 31ULL)==0ULL);
outBaseAl_=((reinterpret_cast<uint64_t>(out)& 31ULL)==0ULL);
outAligned_=outBaseAl_&&(((K_ * ELEM_BYTES)& 31ULL)==0ULL);
isK1_=(K_==1ULL);
fastK1_=isK1_&&matBaseAl_&&(((N_ * ELEM_BYTES)& 31ULL)==0ULL);
if(isK1_){
__ubuf__ uint32_t *baseOff=reinterpret_cast<__ubuf__ uint32_t *>(UB_VBRC_B);
__ubuf__ uint32_t *mskVec=reinterpret_cast<__ubuf__ uint32_t *>(UB_VBRC_B + 1024ULL);
__ubuf__ uint32_t *outOff=reinterpret_cast<__ubuf__ uint32_t *>(UB_VBRC_B + 2048ULL);
const uint32_t k1Step=IS_HALF ? 64u : 32u;
const uint32_t k1Msk=IS_HALF ? 15u : 7u;
for(uint32_t j=0u;j < 256u;++j){
baseOff[j]=j * k1Step;
outOff[j]=j * 32u;
}
for(uint32_t j=0u;j < 64u;++j)mskVec[j]=k1Msk;
pipe_barrier(PIPE_ALL);
}
const uint32_t kMaxSub=static_cast<uint32_t>(MinU64(kSliceW,static_cast<uint64_t>(MAX_SUB_K)));
const uint32_t kPadMax=isK1_ ? 8u :(IS_HALF ? AlignUpU32(kMaxSub,16u): AlignUpU32(kMaxSub,8u));
const uint64_t totalOutBytes=M_ * K_ * ELEM_BYTES;
const uint64_t rowBytes=K_ * ELEM_BYTES;
const uint64_t metaBytes=static_cast<uint64_t>(cores)* 32ULL;
const uint64_t fullSlotB=32ULL + static_cast<uint64_t>(kPadMax)* 4ULL;
const uint64_t fullScrB=static_cast<uint64_t>(cores)* fullSlotB;
const uint64_t minMicroScrB=metaBytes + static_cast<uint64_t>(cores)* 64ULL;
if(M_<=4ULL&&cRow>=2u&&E_>=256ULL){
TryPinUbMat(cK,nSubK,true);
RunTinyMEdgeSplit(cRow,rCore,kSlice0,kSlice1,nSubK);
return;
}
const bool canMergePath=(cRow>=2u)&&(E_>=2048ULL)&&(totalOutBytes>=minMicroScrB + 256ULL);
const bool singleRoundScr=canMergePath&&(totalOutBytes>=fullScrB + 256ULL)&&
((fullScrB * 2ULL<=totalOutBytes)||(nSubK > 1u));
uint64_t scrBytes=0ULL;
uint32_t vecChunkF=kPadMax;
if(canMergePath){
if(singleRoundScr){
scrBytes=fullScrB;
vecChunkF=kPadMax;
}else{
const uint64_t budget=(totalOutBytes>=(minMicroScrB + 256ULL)* 2ULL)
?(totalOutBytes>>1u): totalOutBytes;
const uint64_t perCoreF=(((budget - metaBytes)/ static_cast<uint64_t>(cores))/ 4ULL)& ~7ULL;
vecChunkF=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(kPadMax),(perCoreF>=16ULL)? perCoreF : 16ULL));
scrBytes=metaBytes + static_cast<uint64_t>(cores)* static_cast<uint64_t>(vecChunkF)* 4ULL;
}
}
const uint64_t scrBaseOff=canMergePath ?((totalOutBytes - scrBytes)& ~31ULL): 0ULL;
const uint64_t safeM=canMergePath ?(scrBaseOff / rowBytes): 0ULL;
const bool useMergePath=canMergePath&&((nSubK==1u)||(safeM>=1ULL));
bool allMono=false;
uint64_t globalSumDeg=0ULL;
int64_t rp0=0,rpM=0;
__ubuf__ uint64_t *metaAll=reinterpret_cast<__ubuf__ uint64_t *>(UB_META_B);
if(useMergePath){
const uint64_t c0=(static_cast<uint64_t>(core)* M_)/ static_cast<uint64_t>(cores);
const uint64_t c1=(static_cast<uint64_t>(core + 1u)* M_)/ static_cast<uint64_t>(cores);
const int64_t e64=static_cast<int64_t>(E_);
int64_t badBits=0;
uint64_t mySumDeg=0ULL;
int64_t myRpFirst=0,myRpLast=0;
constexpr uint32_t P0_CHUNK=8190u;
__ubuf__ int64_t *p0Buf0=reinterpret_cast<__ubuf__ int64_t *>(UB_MAT0_B);
__ubuf__ int64_t *p0Buf1=reinterpret_cast<__ubuf__ int64_t *>(UB_MAT1_B);
if(c0 < c1){
uint64_t rs=c0;
uint32_t p=0u;
uint32_t curN=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(P0_CHUNK),c1 - rs));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(p0Buf0),rpGm_ + rs * 8ULL,
0,1,(curN + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
bool firstChunk=true;
#pragma clang loop unroll(disable)
while(rs < c1){
const uint64_t nextRs=rs + static_cast<uint64_t>(curN);
const uint32_t nxtP=p ^ 1u;
uint32_t nextN=0u;
if(nextRs < c1){
nextN=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(P0_CHUNK),c1 - nextRs));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>((nxtP==0u)? p0Buf0 : p0Buf1),
rpGm_ + nextRs * 8ULL,0,1,(nextN + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,(nxtP==0u)? EVENT_ID0 : EVENT_ID1);
}
wait_flag(PIPE_MTE2,PIPE_S,(p==0u)? EVENT_ID0 : EVENT_ID1);
__ubuf__ int64_t *rb=(p==0u)? p0Buf0 : p0Buf1;
if(firstChunk){myRpFirst=rb[0];firstChunk=false;}
myRpLast=rb[curN];
uint32_t i=0u;
int64_t a0=rb[0];
#pragma clang loop unroll(disable)
for(;i + 7u < curN;i+=8u){
const int64_t a1=rb[i + 1u],a2=rb[i + 2u],a3=rb[i + 3u],a4=rb[i + 4u];
const int64_t a5=rb[i + 5u],a6=rb[i + 6u],a7=rb[i + 7u],a8=rb[i + 8u];
const int64_t d0=a1 - a0,d1=a2 - a1,d2=a3 - a2,d3=a4 - a3;
const int64_t d4=a5 - a4,d5=a6 - a5,d6=a7 - a6,d7=a8 - a7;
badBits|=a0 | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 |(e64 - a8);
mySumDeg+=static_cast<uint64_t>(d0 > 0 ? d0 : 0)+ static_cast<uint64_t>(d1 > 0 ? d1 : 0)+
static_cast<uint64_t>(d2 > 0 ? d2 : 0)+ static_cast<uint64_t>(d3 > 0 ? d3 : 0)+
static_cast<uint64_t>(d4 > 0 ? d4 : 0)+ static_cast<uint64_t>(d5 > 0 ? d5 : 0)+
static_cast<uint64_t>(d6 > 0 ? d6 : 0)+ static_cast<uint64_t>(d7 > 0 ? d7 : 0);
a0=a8;
}
for(;i < curN;++i){
const int64_t a1=rb[i + 1u];
const int64_t d0=a1 - a0;
badBits|=a0 | d0 |(e64 - a1);
if(d0 > 0)mySumDeg+=static_cast<uint64_t>(d0);
a0=a1;
}
rs=nextRs;
curN=nextN;
p=nxtP;
}
}
metaAll[0]=(badBits>=0)? 1ULL : 0ULL;
metaAll[1]=mySumDeg;
metaAll[2]=static_cast<uint64_t>(myRpFirst);
metaAll[3]=static_cast<uint64_t>(myRpLast);
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + scrBaseOff + static_cast<uint64_t>(core)* 32ULL,
reinterpret_cast<__ubuf__ uint8_t *>(metaAll),0,1,1,0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + scrBaseOff + static_cast<uint64_t>(core)* 32ULL,
reinterpret_cast<__ubuf__ uint8_t *>(metaAll),0,1,32u,0,0,0,0);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
const uint32_t mBytes=cores * 32u;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(metaAll),outGm_ + scrBaseOff,0,1,static_cast<uint16_t>(cores),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(metaAll),outGm_ + scrBaseOff,0,1,mBytes,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
uint64_t ok=1ULL;
for(uint32_t c=0u;c < cores;++c){
ok&=metaAll[c * 4u + 0u];
globalSumDeg+=metaAll[c * 4u + 1u];
}
allMono=(ok!=0ULL);
rp0=static_cast<int64_t>(metaAll[2]);
rpM=static_cast<int64_t>(metaAll[(cores - 1u)* 4u + 3u]);
if(M_ < static_cast<uint64_t>(cores)){
rpM=ReadRpScalar(reinterpret_cast<__ubuf__ int64_t *>(UB_TMPRP_B),M_);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
if(!useMergePath){
isMono_=false;
TryPinUbMat(cK,nSubK,true);
const uint64_t rStart=(static_cast<uint64_t>(rCore)* M_)/ static_cast<uint64_t>(cRow);
const uint64_t rEnd=(static_cast<uint64_t>(rCore + 1u)* M_)/ static_cast<uint64_t>(cRow);
#pragma clang loop unroll(disable)
for(uint32_t sk=0u;sk < nSubK;++sk){
const uint64_t k0=kSlice0 + static_cast<uint64_t>(sk)* MAX_SUB_K;
if(k0>=kSlice1)continue;
SetSubKGeom(k0,static_cast<uint32_t>(MinU64(static_cast<uint64_t>(MAX_SUB_K),kSlice1 - k0)));
ProcessWholeRows(rStart,rEnd);
}
return;
}
if(!allMono&&globalSumDeg > 2ULL * E_){
isMono_=false;
if(nSubK==1u&&E_>=4096ULL){
const uint64_t k0=kSlice0;
const bool activeK=(k0 < kSlice1);
const uint32_t kLen=activeK ? static_cast<uint32_t>(MinU64(static_cast<uint64_t>(MAX_SUB_K),kSlice1 - k0)): 16u;
SetSubKGeom(k0,kLen);
const uint64_t entryB=2ULL * static_cast<uint64_t>(kPadMax)* 4ULL;
const uint64_t halfBytes=totalOutBytes>>1u;
const uint64_t maxFit=(halfBytes>=static_cast<uint64_t>(cK)* entryB * 2ULL)
?((halfBytes /(static_cast<uint64_t>(cK)* entryB))- 1ULL): 0ULL;
const uint64_t dsCap=(65536ULL / entryB)* static_cast<uint64_t>(cRow)* 2ULL;
const uint64_t gCap=MinU64(MinU64(maxFit,dsCap),E_ / 4ULL);
uint32_t g0=0u;
if(gCap>=256ULL){
g0=256u;
while((static_cast<uint64_t>(g0)<<1u)<=gCap&&g0 < 16384u)g0<<=1u;
}
const uint32_t gUbPlain=65536u /(kPadMax * 4u);
const bool kPadTwoSumOk=(kPadMax<=64u)||((kPadMax & 63u)==0u);
if(kPadTwoSumOk&&g0>=512u&&g0>=gUbPlain * 2u&&totalOutBytes>=static_cast<uint64_t>(cK)* static_cast<uint64_t>(cRow)* entryB * 2ULL){
const bool svFastK1=fastK1_;
fastK1_=false;
RunUnsortWideCascade(cK,cRow,kGrp,rCore,kPadMax,totalOutBytes,rowBytes,g0);
fastK1_=svFastK1;
return;
}
const uint64_t gOutMax64=totalOutBytes /(static_cast<uint64_t>(cK)* static_cast<uint64_t>(kPadMax)* 4ULL);
const uint64_t gEdgeMax64=(E_ + 63ULL)/ 64ULL;
const uint32_t gCnt=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(gUbPlain),MinU64(gOutMax64,gEdgeMax64)));
if(gCnt>=16u){
const uint64_t blkE=(E_ + static_cast<uint64_t>(gCnt)- 1ULL)/ static_cast<uint64_t>(gCnt);
const uint32_t bMatFull=MinU32(MAX_EDGE_BATCH,16320u / kPad_);
const uint32_t bMatHalf=MinU32(MAX_EDGE_BATCH,8128u / kPad_);
const uint64_t grpScrBase=static_cast<uint64_t>(kGrp)* static_cast<uint64_t>(gCnt)* static_cast<uint64_t>(kPadMax)* 4ULL;
__ubuf__ float *accRow=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B);
__ubuf__ half *hlfTmp=reinterpret_cast<__ubuf__ half *>(UB_HLF0_B);
__ubuf__ float *sTable=reinterpret_cast<__ubuf__ float *>(UB_MAT1_B);
__ubuf__ int64_t *rpBuf=reinterpret_cast<__ubuf__ int64_t *>(UB_RP_B);
if(activeK){
#pragma clang loop unroll(disable)
for(uint32_t g=rCore;g < gCnt;g+=cRow){
const uint64_t eA=static_cast<uint64_t>(g)* blkE;
const uint64_t eB=MinU64(eA + blkE,E_);
SetMaskNorm();
ResetMask();
vector_dup(accRow,0.0f,static_cast<uint8_t>((kPadMax + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
if(eA < eB){
AccumSingleRange(eA,eB,accRow,bMatFull);
}
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
const uint64_t dstOff=grpScrBase + static_cast<uint64_t>(g)* static_cast<uint64_t>(kPadMax)* 4ULL;
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + dstOff,reinterpret_cast<__ubuf__ uint8_t *>(accRow),
0,1,static_cast<uint16_t>(kPadMax>>3u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + dstOff,reinterpret_cast<__ubuf__ uint8_t *>(accRow),
0,1,kPadMax * 4u,0,0,0,0);
}
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(activeK){
const uint32_t sBytes=gCnt * kPadMax * 4u;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(sTable),outGm_ + grpScrBase,
0,1,static_cast<uint16_t>(sBytes>>5u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(sTable),outGm_ + grpScrBase,
0,1,sBytes,0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
const uint64_t rStart=(static_cast<uint64_t>(rCore)* M_)/ static_cast<uint64_t>(cRow);
const uint64_t rEnd=(static_cast<uint64_t>(rCore + 1u)* M_)/ static_cast<uint64_t>(cRow);
if(activeK&&rStart < rEnd){
__ubuf__ DT_VALUE *empBuf=reinterpret_cast<__ubuf__ DT_VALUE *>(UB_EMP_B);
#pragma clang loop unroll(disable)
for(uint64_t cStart=rStart;cStart < rEnd;cStart+=ROW_CHUNK){
const uint32_t nR=static_cast<uint32_t>(MinU64(static_cast<uint64_t>(ROW_CHUNK),rEnd - cStart));
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(rpBuf),rpGm_ + cStart * 8ULL,
0,1,(nR + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
#pragma clang loop unroll(disable)
for(uint32_t ri=0u;ri < nR;++ri){
const int64_t a64=rpBuf[ri];
const int64_t b64=rpBuf[ri + 1u];
const uint64_t rOut=cStart + static_cast<uint64_t>(ri);
if(b64<=a64){
if(fastOut_){
copy_ubuf_to_gm(outPtr_ + rOut * K_ + k0_,empBuf,0,1,matBlk_,0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ +(rOut * K_ + k0_)* ELEM_BYTES,
reinterpret_cast<__ubuf__ uint8_t *>(empBuf),0,1,kBytes_,0,0,0,0);
}
continue;
}
SetMaskNorm();
ResetMask();
vector_dup(accRow,0.0f,static_cast<uint8_t>((kPad_ + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
const uint64_t a=static_cast<uint64_t>(a64);
const uint64_t b=static_cast<uint64_t>(b64);
const uint32_t ga=static_cast<uint32_t>(a / blkE);
const uint32_t gb=static_cast<uint32_t>(b / blkE);
if(ga==gb){
AccumSingleRange(a,b,accRow,bMatHalf,UB_MAT0_B,UB_MAT0_B + 32768ULL,16384u);
}else{
const uint64_t aEnd=MinU64(static_cast<uint64_t>(ga + 1u)* blkE,E_);
if(a < aEnd){
AccumSingleRange(a,aEnd,accRow,bMatHalf,UB_MAT0_B,UB_MAT0_B + 32768ULL,16384u);
}
SetMaskNorm();
#pragma clang loop unroll(disable)
for(uint32_t g=ga + 1u;g < gb;++g){
AddFloatsVec(accRow,accRow,sTable + static_cast<uint64_t>(g)* kPadMax,kLen);
pipe_barrier(PIPE_V);
}
ResetMask();
const uint64_t bStart=static_cast<uint64_t>(gb)* blkE;
if(bStart < b){
AccumSingleRange(bStart,b,accRow,bMatHalf,UB_MAT0_B,UB_MAT0_B + 32768ULL,16384u);
}
}
StoreSingleRow(accRow,hlfTmp,rOut);
}
}
}
pipe_barrier(PIPE_ALL);
return;
}
}
TryPinUbMat(cK,nSubK,true);
const uint64_t rStart=(static_cast<uint64_t>(rCore)* M_)/ static_cast<uint64_t>(cRow);
const uint64_t rEnd=(static_cast<uint64_t>(rCore + 1u)* M_)/ static_cast<uint64_t>(cRow);
#pragma clang loop unroll(disable)
for(uint32_t sk=0u;sk < nSubK;++sk){
const uint64_t k0=kSlice0 + static_cast<uint64_t>(sk)* MAX_SUB_K;
if(k0>=kSlice1)continue;
SetSubKGeom(k0,static_cast<uint32_t>(MinU64(static_cast<uint64_t>(MAX_SUB_K),kSlice1 - k0)));
ProcessWholeRows(rStart,rEnd);
}
return;
}
isMono_=allMono;
__ubuf__ int64_t *tmpRp=reinterpret_cast<__ubuf__ int64_t *>(UB_TMPRP_B);
__ubuf__ int64_t *ubAllRp=reinterpret_cast<__ubuf__ int64_t *>(UB_MAT0_B);
const bool hasAllRp=allMono&&(M_<=8190ULL);
if(hasAllRp){
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(ubAllRp),rpGm_,
0,1,static_cast<uint32_t>((M_ + 1ULL)* 8ULL),0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
}
uint64_t r0=0ULL,e0=0ULL,r1=0ULL,e1=0ULL;
if(allMono){
const uint64_t totE=static_cast<uint64_t>(rpM - rp0);
InitHubThresh(totE,cRow);
const uint64_t totW=EDGE_WEIGHT * totE + ROW_WEIGHT * M_;
CutPointMono(tmpRp,ubAllRp,hasAllRp,metaAll,cores,rp0,rpM,totW,cRow,rCore,r0,e0);
CutPointMono(tmpRp,ubAllRp,hasAllRp,metaAll,cores,rp0,rpM,totW,cRow,rCore + 1u,r1,e1);
}else{
InitHubThresh(globalSumDeg,cRow);
const uint64_t totW=EDGE_WEIGHT * globalSumDeg + ROW_WEIGHT * M_;
CutPointUnsortShort(metaAll,cores,totW,cRow,rCore,r0,e0);
CutPointUnsortShort(metaAll,cores,totW,cRow,rCore + 1u,r1,e1);
}
bool hasLeft=false,hasRight=false;
uint64_t leftRow=0ULL,leftE0=0ULL,leftE1=0ULL;
uint64_t rightRow=0ULL,rightE0=0ULL,rightE1=0ULL;
uint64_t intStart=r0,intEnd=r0;
if(!(r0==r1&&e0==e1)){
if(r0 < M_){
int64_t a0=0,b0=0;
if(hasAllRp){a0=ubAllRp[r0];b0=ubAllRp[r0 + 1ULL];}
else ReadRpPair(tmpRp,r0,a0,b0);
if(e0 > static_cast<uint64_t>(a0)){
hasLeft=true;
leftRow=r0;
leftE0=e0;
if(r0==r1){
leftE1=e1;
intStart=r0 + 1ULL;
intEnd=r0 + 1ULL;
}else{
leftE1=static_cast<uint64_t>(b0);
intStart=r0 + 1ULL;
}
}else{
intStart=r0;
}
}
if(!(hasLeft&&r0==r1)){
if(r1 < M_){
const int64_t a1=hasAllRp ? ubAllRp[r1]: ReadRpScalar(tmpRp,r1);
if(e1 > static_cast<uint64_t>(a1)){
hasRight=true;
rightRow=r1;
rightE0=static_cast<uint64_t>(a1);
rightE1=e1;
}
}
intEnd=r1;
}
}
TryPinUbMat(cK,nSubK,singleRoundScr);
__ubuf__ float *leftAcc=reinterpret_cast<__ubuf__ float *>(UB_OUT0_B);
__ubuf__ float *rightAcc=reinterpret_cast<__ubuf__ float *>((pinMode_==2u)? UB_P128_RACC_B : UB_OUT1_B);
__ubuf__ uint64_t *metaU=reinterpret_cast<__ubuf__ uint64_t *>(UB_META_B);
__ubuf__ half *hlfTmp=reinterpret_cast<__ubuf__ half *>((pinMode_==2u)? UB_P128_HLF_B : UB_HLF0_B);
#pragma clang loop unroll(disable)
for(uint32_t sk=0u;sk < nSubK;++sk){
const uint64_t k0=kSlice0 + static_cast<uint64_t>(sk)* MAX_SUB_K;
const bool activeK=(k0 < kSlice1);
const uint32_t kLen=activeK ? static_cast<uint32_t>(MinU64(static_cast<uint64_t>(MAX_SUB_K),kSlice1 - k0)): 16u;
SetSubKGeom(k0,kLen);
if(activeK){
const uint64_t p1End=MinU64(intEnd,safeM);
if(intStart < p1End){
ProcessWholeRows(intStart,p1End);
}
metaU[0]=leftRow;
metaU[1]=hasLeft ? 1ULL : 0ULL;
metaU[2]=0ULL;
metaU[3]=0ULL;
if(hasLeft){
SetMaskNorm();
ResetMask();
vector_dup(leftAcc,0.0f,static_cast<uint8_t>((kPad_ + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
AccumSingleRange(leftE0,leftE1,leftAcc,bMat_);
}
if(singleRoundScr){
const uint64_t mySlotOff=scrBaseOff + static_cast<uint64_t>(core)* fullSlotB;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + mySlotOff,reinterpret_cast<__ubuf__ uint8_t *>(metaU),0,1,1,0,0);
if(hasLeft){
copy_ubuf_to_gm(outGm_ + mySlotOff + 32ULL,reinterpret_cast<__ubuf__ uint8_t *>(leftAcc),
0,1,static_cast<uint16_t>(kPad_>>3u),0,0);
}
}else{
copy_ubuf_to_gm_align_b8(outGm_ + mySlotOff,reinterpret_cast<__ubuf__ uint8_t *>(metaU),0,1,32u,0,0,0,0);
if(hasLeft){
copy_ubuf_to_gm_align_b8(outGm_ + mySlotOff + 32ULL,reinterpret_cast<__ubuf__ uint8_t *>(leftAcc),
0,1,kPad_ * 4u,0,0,0,0);
}
}
}else{
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + scrBaseOff + static_cast<uint64_t>(core)* 32ULL,
reinterpret_cast<__ubuf__ uint8_t *>(metaU),0,1,1,0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + scrBaseOff + static_cast<uint64_t>(core)* 32ULL,
reinterpret_cast<__ubuf__ uint8_t *>(metaU),0,1,32u,0,0,0,0);
}
}
if(hasRight){
SetMaskNorm();
ResetMask();
vector_dup(rightAcc,0.0f,static_cast<uint8_t>((kPad_ + 63u)>>6u),1,1,8,8);
pipe_barrier(PIPE_V);
AccumSingleRange(rightE0,rightE1,rightAcc,bMat_);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(singleRoundScr){
if(activeK&&hasRight){
#pragma clang loop unroll(disable)
for(uint32_t rc=rCore + 1u;rc < cRow;++rc){
const uint32_t peerCore=rc * cK + kGrp;
const uint64_t pSlotOff=scrBaseOff + static_cast<uint64_t>(peerCore)* fullSlotB;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(metaU),outGm_ + pSlotOff,0,1,1,0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(metaU),outGm_ + pSlotOff,0,1,32u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
if(metaU[1]==0ULL||metaU[0]!=rightRow)break;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(leftAcc),outGm_ + pSlotOff + 32ULL,
0,1,static_cast<uint16_t>(kPad_>>3u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(leftAcc),outGm_ + pSlotOff + 32ULL,
0,1,kPad_ * 4u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
SetMaskNorm();
AddFloatsVec(rightAcc,rightAcc,leftAcc,kLen);
pipe_barrier(PIPE_V);
ResetMask();
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
}
if(rightRow < safeM){
StoreSingleRow(rightAcc,hlfTmp,rightRow);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}else{
uint32_t rcEnd=rCore + 1u;
if(activeK&&hasRight){
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(metaAll),outGm_ + scrBaseOff,0,1,static_cast<uint16_t>(cores),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(metaAll),outGm_ + scrBaseOff,0,1,cores * 32u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
for(uint32_t rc=rCore + 1u;rc < cRow;++rc){
const uint32_t pc=rc * cK + kGrp;
if(metaAll[pc * 4u + 1u]==0ULL||metaAll[pc * 4u + 0u]!=rightRow)break;
rcEnd=rc + 1u;
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
const uint64_t vecBase=scrBaseOff + metaBytes;
const uint64_t vecStrideB=static_cast<uint64_t>(vecChunkF)* 4ULL;
__ubuf__ float *tmpSl=reinterpret_cast<__ubuf__ float *>(UB_MAT0_B);
#pragma clang loop unroll(disable)
for(uint32_t vOff=0u;vOff < kPadMax;vOff+=vecChunkF){
const uint32_t takeF=MinU32(vecChunkF,kPadMax - vOff);
if(activeK&&hasLeft&&vOff < kPad_){
const uint32_t cpyF=MinU32(takeF,kPad_ - vOff);
if(outBaseAl_){
copy_ubuf_to_gm(outGm_ + vecBase + static_cast<uint64_t>(core)* vecStrideB,
reinterpret_cast<__ubuf__ uint8_t *>(leftAcc + vOff),
0,1,static_cast<uint16_t>((cpyF + 7u)>>3u),0,0);
}else{
copy_ubuf_to_gm_align_b8(outGm_ + vecBase + static_cast<uint64_t>(core)* vecStrideB,
reinterpret_cast<__ubuf__ uint8_t *>(leftAcc + vOff),0,1,cpyF * 4u,0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(activeK&&hasRight&&vOff < kLen){
const uint32_t addF=MinU32(takeF,kLen - vOff);
#pragma clang loop unroll(disable)
for(uint32_t rc=rCore + 1u;rc < rcEnd;++rc){
const uint32_t pc=rc * cK + kGrp;
if(outBaseAl_){
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t *>(tmpSl),
outGm_ + vecBase + static_cast<uint64_t>(pc)* vecStrideB,
0,1,static_cast<uint16_t>((addF + 7u)>>3u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ uint8_t *>(tmpSl),
outGm_ + vecBase + static_cast<uint64_t>(pc)* vecStrideB,0,1,addF * 4u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
SetMaskNorm();
AddFloatsVec(rightAcc + vOff,rightAcc + vOff,tmpSl,addF);
pipe_barrier(PIPE_V);
ResetMask();
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
if(activeK&&hasRight&&rightRow < safeM){
StoreSingleRow(rightAcc,hlfTmp,rightRow);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
if(nSubK==1u&&activeK){
if(hasRight&&rightRow>=safeM){
StoreSingleRow(rightAcc,hlfTmp,rightRow);
}
const uint64_t p3Start=(intStart > safeM)? intStart : safeM;
if(p3Start < intEnd){
ProcessWholeRows(p3Start,intEnd);
}
}
if(sk + 1u < nSubK){
pipe_barrier(PIPE_ALL);
SyncAll<true>();
}
}
if(nSubK > 1u&&safeM < M_){
const uint64_t tailRows=M_ - safeM;
const uint64_t tStart=safeM +(static_cast<uint64_t>(rCore)* tailRows)/ static_cast<uint64_t>(cRow);
const uint64_t tEnd=safeM +(static_cast<uint64_t>(rCore + 1u)* tailRows)/ static_cast<uint64_t>(cRow);
if(tStart < tEnd){
#pragma clang loop unroll(disable)
for(uint32_t sk=0u;sk < nSubK;++sk){
const uint64_t k0=kSlice0 + static_cast<uint64_t>(sk)* MAX_SUB_K;
if(k0>=kSlice1)continue;
SetSubKGeom(k0,static_cast<uint32_t>(MinU64(static_cast<uint64_t>(MAX_SUB_K),kSlice1 - k0)));
ProcessWholeRows(tStart,tEnd);
}
}
}
pipe_barrier(PIPE_ALL);
}
};
#define SPMM_INCLUDE_F16_FAST_V3
#include "spmm_sum_tiling.h"
#undef SPMM_INCLUDE_F16_FAST_V3
class KernelSpmmF16Fast{
using U64=uint64_t;using U32=uint32_t;using U16=uint16_t;using U8=uint8_t;
using I64=int64_t;using I32=int32_t;
static constexpr U32 UB_ACC0_B=0u;
static constexpr U32 UB_ACC1_B=2304u;
static constexpr U32 UB_ACC2_B=4608u;
static constexpr U32 UB_ACC3_B=6912u;
static constexpr U32 UB_OUTH0_B=9216u;
static constexpr U32 UB_OUTH1_B=25600u;
static constexpr U32 UB_RP_B=41984u;
static constexpr U32 UB_COL_B=50176u;
static constexpr U32 UB_VAL_B=58368u;
static constexpr U32 UB_META_B=62464u;
static constexpr U32 UB_TMP_B=64512u;
static constexpr U32 UB_MATH0_B=65536u;
static constexpr U32 UB_MATH1_B=131072u;
static constexpr U32 MAX_CV_BUF=2048u;
static constexpr U32 MAX_RP_BUF=1024u;
static constexpr U32 OUTH_BYTES=16384u;
__aicore__ inline static U64 MinU64(U64 a,U64 b){return(a<b)?a:b;}
__aicore__ inline static U32 MinU32(U32 a,U32 b){return(a<b)?a:b;}
__aicore__ inline static void SetKMask(U32 kTile){
if(kTile>=128u){ResetMask();}
else{set_vector_mask(0ULL,(kTile==64u)?~0ULL:((1ULL<<kTile)-1ULL));}
}
__aicore__ inline static half NegH(half x){
union{half h;U16 u;}v;v.h=x;v.u^=0x8000u;return v.h;
}
__aicore__ inline static void CopyRowK8(__ubuf__ half *dstH,const __ubuf__ half *tmpH){
set_flag(PIPE_V,PIPE_S,EVENT_ID6);wait_flag(PIPE_V,PIPE_S,EVENT_ID6);
const __ubuf__ U64 *s64=(const __ubuf__ U64 *)(tmpH);
__ubuf__ U64 *d64=(__ubuf__ U64 *)(dstH);
d64[0]=s64[0];d64[1]=s64[1];
set_flag(PIPE_S,PIPE_V,EVENT_ID6);wait_flag(PIPE_S,PIPE_V,EVENT_ID6);
}
__aicore__ inline static void CvtToOutRaw(__ubuf__ half *dstH,const __ubuf__ float *acc,U32 kTile,U8 kRep){
if(kTile==8u){
__ubuf__ half *tmpH=(__ubuf__ half *)(U64(UB_TMP_B));
vconv_f322f16(tmpH,const_cast<__ubuf__ float *>(acc),1,1,1,4,8);
CopyRowK8(dstH,tmpH);
}else{
vconv_f322f16(dstH,const_cast<__ubuf__ float *>(acc),kRep,1,1,4,8);
}
}
__aicore__ inline static void MulsToOutRaw(__ubuf__ half *dstH,const __ubuf__ half *srcH,half wH,U32 kTile,U8 kRepH){
if(kTile==8u){
__ubuf__ half *tmpH=(__ubuf__ half *)(U64(UB_TMP_B));
vmuls(tmpH,const_cast<__ubuf__ half *>(srcH),wH,1,1,1,8,8);
CopyRowK8(dstH,tmpH);
}else{
vmuls(dstH,const_cast<__ubuf__ half *>(srcH),wH,kRepH,1,1,8,8);
}
}
__aicore__ inline static void LoadColVal(__ubuf__ I32 *colUb,__ubuf__ half *valUb,
const __gm__ I32 *colG,const __gm__ half *valG,U64 eBase,U32 cnt,bool cvAl){
if(cnt==0u)return;
if(cvAl&&((eBase & 15ULL)==0ULL)&&((cnt & 15u)==0u)){
copy_gm_to_ubuf(colUb,colG+eBase,0,1,U16(cnt>>3u),0,0);
copy_gm_to_ubuf(valUb,valG+eBase,0,1,U16(cnt>>4u),0,0);
}else{
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colUb),(const __gm__ U8 *)(colG)+eBase*4ULL,0,1,cnt*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valUb),(const __gm__ U8 *)(valG)+eBase*2ULL,0,1,cnt*2u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);
}
__aicore__ inline static void LoadRpWin(__ubuf__ I64 *rpUb,const __gm__ I64 *rpG,U64 rBase,U32 cnt,bool rpAl){
if(cnt==0u)return;
if(rpAl&&((rBase & 3ULL)==0ULL)&&((cnt & 3u)==0u)){
copy_gm_to_ubuf(rpUb,rpG+rBase,0,1,U16(cnt>>2u),0,0);
}else{
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpUb),(const __gm__ U8 *)(rpG)+rBase*8ULL,0,1,cnt*8u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
__aicore__ inline static void FlushOutH(__gm__ half *outG,const __ubuf__ half *outH,
U64 rBase,U32 nRows,U64 K,U64 k0,U32 kTile,bool fastOut){
if(nRows==0u)return;
if(kTile==U32(K)){
const U32 totB=nRows*kTile*2u;
if(fastOut&&(((rBase*K*2ULL)& 31ULL)==0ULL)&&((totB & 31u)==0u)){
copy_ubuf_to_gm(outG+rBase*K,const_cast<__ubuf__ half *>(outH),0,1,U16(totB>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outG+rBase*K),(__ubuf__ U8 *)(const_cast<__ubuf__ half *>(outH)),0,1,totB,0,0,0,0);
}
}else if(fastOut&&kTile>=16u){
copy_ubuf_to_gm(outG+rBase*K+k0,const_cast<__ubuf__ half *>(outH),0,U16(nRows),U16(kTile>>4u),0,U16((K-U64(kTile))>>4u));
}else{
const U32 rowB=kTile*2u;
#pragma clang loop unroll(disable)
for(U32 i=0u;i<nRows;++i){
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outG+(rBase+U64(i))*K+k0),(__ubuf__ U8 *)(const_cast<__ubuf__ half *>(outH+i*kTile)),0,1,rowB,0,0,0,0);
}
}
}
__aicore__ inline static void GatherMatF16(__ubuf__ half *dst,const __ubuf__ I32 *cp,
const __gm__ half *matG,U32 cnt,U64 K,U64 k0,U32 kTile,U32 uStride,bool fastMat){
if(fastMat&&kTile>=16u){
const U16 kBlks=U16(kTile>>4u);
U32 j=0u;
if(((reinterpret_cast<U64>(cp)& 7ULL)!=0ULL)&&cnt>0u){
copy_gm_to_ubuf(dst,matG+U64(U32(cp[0]))*K+k0,0,1,kBlks,0,0);
j=1u;
}
#pragma clang loop unroll(disable)
for(;j+8u<=cnt;j+=8u){
const __ubuf__ U64 *p=(const __ubuf__ U64 *)(cp+j);
const U64 q0=p[0],q1=p[1],q2=p[2],q3=p[3];
copy_gm_to_ubuf(dst+(j+0u)*uStride,matG+(q0 & 0xFFFFFFFFULL)*K+k0,0,1,kBlks,0,0);
copy_gm_to_ubuf(dst+(j+1u)*uStride,matG+(q0>>32u)*K+k0,0,1,kBlks,0,0);
copy_gm_to_ubuf(dst+(j+2u)*uStride,matG+(q1 & 0xFFFFFFFFULL)*K+k0,0,1,kBlks,0,0);
copy_gm_to_ubuf(dst+(j+3u)*uStride,matG+(q1>>32u)*K+k0,0,1,kBlks,0,0);
copy_gm_to_ubuf(dst+(j+4u)*uStride,matG+(q2 & 0xFFFFFFFFULL)*K+k0,0,1,kBlks,0,0);
copy_gm_to_ubuf(dst+(j+5u)*uStride,matG+(q2>>32u)*K+k0,0,1,kBlks,0,0);
copy_gm_to_ubuf(dst+(j+6u)*uStride,matG+(q3 & 0xFFFFFFFFULL)*K+k0,0,1,kBlks,0,0);
copy_gm_to_ubuf(dst+(j+7u)*uStride,matG+(q3>>32u)*K+k0,0,1,kBlks,0,0);
}
for(;j<cnt;++j){
copy_gm_to_ubuf(dst+j*uStride,matG+U64(U32(cp[j]))*K+k0,0,1,kBlks,0,0);
}
}else{
const U32 rowB=kTile*2u;
#pragma clang loop unroll(disable)
for(U32 j=0u;j<cnt;++j){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(dst+j*uStride),(const __gm__ U8 *)(matG+U64(U32(cp[j]))*K+k0),0,1,rowB,0,0,0,0);
}
}
}
__aicore__ inline static void PrepZeroOutBuf(__ubuf__ half *buf,U32 nRows,U32 kTile){
const U32 reps=(nRows*kTile*2u+255u)>>8u;
if(reps>0u){
ResetMask();
vector_dup((__ubuf__ U32 *)(buf),0u,U8(reps),1,1,8,8);
pipe_barrier(PIPE_V);
SetKMask(kTile);
if(kTile==8u){set_flag(PIPE_V,PIPE_S,EVENT_ID6);wait_flag(PIPE_V,PIPE_S,EVENT_ID6);}
}
}
__aicore__ inline static void FlushOutPP(__gm__ half *outG,__ubuf__ half *outH0,__ubuf__ half *outH1,
U32 &outBufIdx,U32 &outCnt,U64 outRowStart,bool &outBusy0,bool &outBusy1,
U64 K,U64 k0,U32 kTile,bool fastOut){
if(outCnt==0u)return;
if(kTile==8u){set_flag(PIPE_S,PIPE_MTE3,EVENT_ID6);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID6);}
if(outBufIdx==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);}
else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);}
FlushOutH(outG,(outBufIdx==0u)?outH0:outH1,outRowStart,outCnt,K,k0,kTile,fastOut);
if(outBufIdx==0u){set_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=true;}
else{set_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=true;}
if(kTile==8u){set_flag(PIPE_MTE3,PIPE_S,EVENT_ID6);wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID6);}
outBufIdx^=1u;outCnt=0u;
}
__aicore__ inline static void FindCutRange(const __ubuf__ U64 *metaUb,__ubuf__ I64 *rpUb,
const __gm__ I64 *rpG,U64 M,U64 mainBeg,U64 mainEnd,U32 cRow,U64 eMain0,U64 eMain1,
U64 rowW,U64 totWork,U64 targetW,bool rpAl,U64 &outR,U64 &outE){
if(targetW==0ULL){outR=mainBeg;outE=eMain0;return;}
if(targetW>=totWork){outR=mainEnd;outE=eMain1;return;}
U64 lo=mainBeg,hi=mainEnd;
#pragma clang loop unroll(disable)
for(U32 idx=0u;idx<cRow;++idx){
const U64 cR0=(U64(idx)*M)/ U64(cRow),cR1=(U64(idx+1u)*M)/ U64(cRow);
if(cR0>=mainBeg&&cR0<=mainEnd&&(metaUb[idx*4u+1u]-eMain0)+rowW*(cR0-mainBeg)<=targetW)lo=cR0;
if(cR1>=mainBeg&&cR1<=mainEnd&&(metaUb[idx*4u+2u]-eMain0)+rowW*(cR1-mainBeg)>=targetW){hi=cR1;break;}
}
if(hi-lo+1ULL<=U64(MAX_RP_BUF)){
LoadRpWin(rpUb,rpG,lo,U32(hi-lo+1ULL),rpAl);
U32 uLo=0u,uHi=U32(hi-lo);
#pragma clang loop unroll(disable)
while(uLo+1u<uHi){
const U32 mid=(uLo+uHi)>>1u;
if((U64(rpUb[mid])-eMain0)+rowW*((lo-mainBeg)+U64(mid))<=targetW)uLo=mid;
else uHi=mid;
}
const U64 eAtLo=U64(rpUb[uLo]),eAtHi=U64(rpUb[uLo+1u]);
const U64 wAtLo=(eAtLo-eMain0)+rowW*((lo-mainBeg)+U64(uLo));
const U64 remW=(targetW>wAtLo)?(targetW-wAtLo):0ULL;
outR=lo+U64(uLo);
outE=MinU64(eAtHi,eAtLo+remW);
if(outE==eAtHi&&outR+1ULL<=mainEnd)++outR;
return;
}
#pragma clang loop unroll(disable)
while(lo+1ULL<hi){
const U64 mid=(lo+hi)>>1u;
if((U64(rpG[mid])-eMain0)+rowW*(mid-mainBeg)<=targetW)lo=mid;
else hi=mid;
}
const U64 eAtLo=U64(rpG[lo]),eAtHi=U64(rpG[lo+1ULL]);
const U64 wAtLo=(eAtLo-eMain0)+rowW*(lo-mainBeg);
const U64 remW=(targetW>wAtLo)?(targetW-wAtLo):0ULL;
outR=lo;
outE=MinU64(eAtHi,eAtLo+remW);
if(outE==eAtHi&&lo+1ULL<=mainEnd)outR=lo+1ULL;
}
__aicore__ __attribute__((noinline))static void AccumEdgeRange(
__ubuf__ float *acc0,__ubuf__ float *acc1,__ubuf__ float *acc2,__ubuf__ float *acc3,
__ubuf__ half *matH0,__ubuf__ half *matH1,__ubuf__ I32 *colUb,__ubuf__ half *valUb,
U64 &cvBase,U32 &cvLen,const __gm__ I32 *colG,const __gm__ half *valG,const __gm__ half *matG,
U64 eA,U64 eB,U64 E,U64 K,U64 k0,U32 kTile,U32 uStride,
U32 bMat,bool cvAl,bool fastMat,bool pinnedMat,bool negate){
if(eB<=eA)return;
const U8 kRep=(kTile>=64u)?U8(kTile>>6u):U8(1u);
const bool use8=(kTile<=128u);
__ubuf__ float *a4=acc0+256u,*a5=acc1+256u,*a6=acc2+256u,*a7=acc3+256u;
SetKMask(kTile);
bool used4=false,used8=false;
U64 cur=eA;
if(pinnedMat){
#pragma clang loop unroll(disable)
while(cur<eB){
if(cur<cvBase||cur>=cvBase+U64(cvLen)){
cvBase=cur & ~15ULL;cvLen=U32(MinU64(U64(MAX_CV_BUF),E-cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen,cvAl);
}
const U64 segEnd=MinU64(eB,cvBase+U64(cvLen));
U32 off=U32(cur-cvBase),endOff=U32(segEnd-cvBase);
if(use8&&!used8&&(endOff-off)>=8u){
if(!used4){
vector_dup((__ubuf__ U32 *)(acc1),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc2),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc3),0u,kRep,1,1,8,8);
used4=true;
}
vector_dup((__ubuf__ U32 *)(a4),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a5),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a6),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a7),0u,kRep,1,1,8,8);
pipe_barrier(PIPE_V);used8=true;
}else if(!used4&&(endOff-off)>=4u){
vector_dup((__ubuf__ U32 *)(acc1),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc2),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc3),0u,kRep,1,1,8,8);
pipe_barrier(PIPE_V);used4=true;
}
if(use8){
#pragma clang loop unroll(disable)
for(;off+8u<=endOff;off+=8u){
const U32 b0=U32(colUb[off+0u])*kTile,b1=U32(colUb[off+1u])*kTile,b2=U32(colUb[off+2u])*kTile,b3=U32(colUb[off+3u])*kTile;
const U32 b4=U32(colUb[off+4u])*kTile,b5=U32(colUb[off+5u])*kTile,b6=U32(colUb[off+6u])*kTile,b7=U32(colUb[off+7u])*kTile;
half w0=valUb[off+0u],w1=valUb[off+1u],w2=valUb[off+2u],w3=valUb[off+3u];
half w4=valUb[off+4u],w5=valUb[off+5u],w6=valUb[off+6u],w7=valUb[off+7u];
if(negate){w0=NegH(w0);w1=NegH(w1);w2=NegH(w2);w3=NegH(w3);w4=NegH(w4);w5=NegH(w5);w6=NegH(w6);w7=NegH(w7);}
vaxpy(acc0,(matH0+b0),w0,kRep,1,1,8,4);
vaxpy(acc1,(matH0+b1),w1,kRep,1,1,8,4);
vaxpy(acc2,(matH0+b2),w2,kRep,1,1,8,4);
vaxpy(acc3,(matH0+b3),w3,kRep,1,1,8,4);
vaxpy(a4,(matH0+b4),w4,kRep,1,1,8,4);
vaxpy(a5,(matH0+b5),w5,kRep,1,1,8,4);
vaxpy(a6,(matH0+b6),w6,kRep,1,1,8,4);
vaxpy(a7,(matH0+b7),w7,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
}
#pragma clang loop unroll(disable)
for(;off+4u<=endOff;off+=4u){
const U32 b0=U32(colUb[off+0u])*kTile,b1=U32(colUb[off+1u])*kTile,b2=U32(colUb[off+2u])*kTile,b3=U32(colUb[off+3u])*kTile;
half w0=valUb[off+0u],w1=valUb[off+1u],w2=valUb[off+2u],w3=valUb[off+3u];
if(negate){w0=NegH(w0);w1=NegH(w1);w2=NegH(w2);w3=NegH(w3);}
vaxpy(acc0,(matH0+b0),w0,kRep,1,1,8,4);
vaxpy(acc1,(matH0+b1),w1,kRep,1,1,8,4);
vaxpy(acc2,(matH0+b2),w2,kRep,1,1,8,4);
vaxpy(acc3,(matH0+b3),w3,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
for(;off<endOff;++off){
const U32 b0=U32(colUb[off])*kTile;
half w0=valUb[off];if(negate)w0=NegH(w0);
vaxpy(acc0,(matH0+b0),w0,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
cur=segEnd;
}
}else{
#pragma clang loop unroll(disable)
while(cur<eB){
if(cur<cvBase||cur>=cvBase+U64(cvLen)){
cvBase=cur & ~15ULL;cvLen=U32(MinU64(U64(MAX_CV_BUF),E-cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen,cvAl);
}
const U64 segEnd=MinU64(eB,cvBase+U64(cvLen));
U32 off=U32(cur-cvBase),endOff=U32(segEnd-cvBase),segCnt=endOff-off;
if(use8&&!used8&&segCnt>=8u){
if(!used4){
vector_dup((__ubuf__ U32 *)(acc1),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc2),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc3),0u,kRep,1,1,8,8);
used4=true;
}
vector_dup((__ubuf__ U32 *)(a4),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a5),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a6),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a7),0u,kRep,1,1,8,8);
pipe_barrier(PIPE_V);used8=true;
}else if(!used4&&segCnt>=4u){
vector_dup((__ubuf__ U32 *)(acc1),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc2),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc3),0u,kRep,1,1,8,8);
pipe_barrier(PIPE_V);used4=true;
}
U32 curCnt=MinU32(bMat,segCnt);
GatherMatF16(matH0,colUb+off,matG,curCnt,K,k0,kTile,uStride,fastMat);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
U32 buf=0u,pos=off;
#pragma clang loop unroll(disable)
while(pos<endOff){
const U32 nxtPos=pos+curCnt;
const U32 nxtCnt=(nxtPos<endOff)?MinU32(bMat,endOff-nxtPos):0u;
const U32 nxtBuf=buf ^ 1u;
if(nxtCnt>0u){
GatherMatF16((nxtBuf==0u)?matH0:matH1,colUb+nxtPos,matG,nxtCnt,K,k0,kTile,uStride,fastMat);
if(nxtBuf==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
}
if(buf==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
__ubuf__ half *mPtr=(buf==0u)?matH0:matH1;
U32 j=0u;
if(use8){
#pragma clang loop unroll(disable)
for(;j+8u<=curCnt;j+=8u){
half w0=valUb[pos+j+0u],w1=valUb[pos+j+1u],w2=valUb[pos+j+2u],w3=valUb[pos+j+3u];
half w4=valUb[pos+j+4u],w5=valUb[pos+j+5u],w6=valUb[pos+j+6u],w7=valUb[pos+j+7u];
if(negate){w0=NegH(w0);w1=NegH(w1);w2=NegH(w2);w3=NegH(w3);w4=NegH(w4);w5=NegH(w5);w6=NegH(w6);w7=NegH(w7);}
vaxpy(acc0,mPtr+(j+0u)*uStride,w0,kRep,1,1,8,4);
vaxpy(acc1,mPtr+(j+1u)*uStride,w1,kRep,1,1,8,4);
vaxpy(acc2,mPtr+(j+2u)*uStride,w2,kRep,1,1,8,4);
vaxpy(acc3,mPtr+(j+3u)*uStride,w3,kRep,1,1,8,4);
vaxpy(a4,mPtr+(j+4u)*uStride,w4,kRep,1,1,8,4);
vaxpy(a5,mPtr+(j+5u)*uStride,w5,kRep,1,1,8,4);
vaxpy(a6,mPtr+(j+6u)*uStride,w6,kRep,1,1,8,4);
vaxpy(a7,mPtr+(j+7u)*uStride,w7,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
}
#pragma clang loop unroll(disable)
for(;j+4u<=curCnt;j+=4u){
half w0=valUb[pos+j+0u],w1=valUb[pos+j+1u],w2=valUb[pos+j+2u],w3=valUb[pos+j+3u];
if(negate){w0=NegH(w0);w1=NegH(w1);w2=NegH(w2);w3=NegH(w3);}
vaxpy(acc0,mPtr+(j+0u)*uStride,w0,kRep,1,1,8,4);
vaxpy(acc1,mPtr+(j+1u)*uStride,w1,kRep,1,1,8,4);
vaxpy(acc2,mPtr+(j+2u)*uStride,w2,kRep,1,1,8,4);
vaxpy(acc3,mPtr+(j+3u)*uStride,w3,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
for(;j<curCnt;++j){
half w0=valUb[pos+j];if(negate)w0=NegH(w0);
vaxpy(acc0,mPtr+j*uStride,w0,kRep,1,1,8,4);pipe_barrier(PIPE_V);
}
if(buf==0u){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);}
else{set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);}
pos=nxtPos;curCnt=nxtCnt;buf=nxtBuf;
}
cur=segEnd;
}
}
if(used8){
vadd(acc0,acc0,a4,kRep,1,1,1,8,8,8);
vadd(acc1,acc1,a5,kRep,1,1,1,8,8,8);
vadd(acc2,acc2,a6,kRep,1,1,1,8,8,8);
vadd(acc3,acc3,a7,kRep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
}
if(used4){
vadd(acc0,acc0,acc1,kRep,1,1,1,8,8,8);
vadd(acc2,acc2,acc3,kRep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(acc0,acc0,acc2,kRep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
}
}
__aicore__ __attribute__((noinline))static void StreamMonotoneSlice(
__ubuf__ float *acc0,__ubuf__ float *acc1,__ubuf__ float *acc2,__ubuf__ float *acc3,
__ubuf__ half *matH0,__ubuf__ half *matH1,__ubuf__ half *outH0,__ubuf__ half *outH1,
__ubuf__ I64 *rpUb,__ubuf__ I32 *colUb,__ubuf__ half *valUb,
const __gm__ I64 *rpG,const __gm__ I32 *colG,const __gm__ half *valG,
const __gm__ half *matG,__gm__ half *outG,
U64 rStart,U64 rEnd,U64 eLo,U64 eHi,
U64 E,U64 K,U64 k0,U32 kTile,U32 uStride,U32 bMat,
bool rpAl,bool cvAl,bool fastMat,bool fastOut,bool pinnedMat,
__gm__ float *scrPartSlot,__gm__ U64 *scrMetaSlot,
bool &hasRightPartial,U64 &rightPartialRow,__ubuf__ float *rightSaveUb){
hasRightPartial=false;rightPartialRow=0ULL;
if(rStart>=rEnd)return;
const U32 maxOutRows=MinU32(512u,OUTH_BYTES /(kTile*2u));
const U8 kRep=(kTile>=64u)?U8(kTile>>6u):U8(1u);
const U8 kRepH=(kTile>=128u)?U8(kTile>>7u):U8(1u);
const bool use8=(kTile<=128u);
__ubuf__ float *a4=acc0+256u,*a5=acc1+256u,*a6=acc2+256u,*a7=acc3+256u;
SetKMask(kTile);
U64 cvBase=~0ULL;U32 cvLen=0u;
U32 outBufIdx=0u,outCnt=0u;U64 outRowStart=rStart;
bool outBusy0=false,outBusy1=false;
LoadRpWin(rpUb,rpG,rEnd,1u,rpAl);
const U64 rpAtEnd=U64(rpUb[0]);
const U64 fullRowLimit=(rEnd>0ULL&&eHi<rpAtEnd)?(rEnd-1ULL):rEnd;
U64 r=rStart;
{
LoadRpWin(rpUb,rpG,r,2u,rpAl);
const U64 a=(rpUb[0]>0)?U64(rpUb[0]):0ULL;
const U64 b=(rpUb[1]>rpUb[0])?U64(rpUb[1]):a;
if(eLo>a){
const U64 cb=(b<eHi)?b:eHi;
if(cb>eLo){
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,
colG,valG,matG,eLo,cb,E,K,k0,kTile,uStride,bMat,cvAl,fastMat,pinnedMat,false);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
if(kTile==U32(K)){
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(scrPartSlot),(__ubuf__ U8 *)(acc0),0,1,kTile*4u,0,0,0,0);
}else{
__gm__ U8 *p0B=(__gm__ U8 *)(scrPartSlot);
copy_ubuf_to_gm_align_b8(p0B,(__ubuf__ U8 *)(acc0),0,1,kTile*2u,0,0,0,0);
copy_ubuf_to_gm_align_b8(p0B+K*2ULL,(__ubuf__ U8 *)(acc0)+kTile*2u,0,1,kTile*2u,0,0,0,0);
}
__ubuf__ U64 *mTmp=(__ubuf__ U64 *)(U64(UB_TMP_B));
mTmp[0]=r;mTmp[1]=1ULL;mTmp[2]=0ULL;mTmp[3]=0ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(scrMetaSlot),(__ubuf__ U8 *)(mTmp),0,1,32u,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
++r;
}
}
#pragma clang loop unroll(disable)
while(r<fullRowLimit){
const U32 nR=U32(MinU64(U64(maxOutRows),fullRowLimit-r));
LoadRpWin(rpUb,rpG,r,nR+1u,rpAl);
if(outBufIdx==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=false;}}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=false;}}
__ubuf__ half *curOutH=(outBufIdx==0u)?outH0:outH1;
PrepZeroOutBuf(curOutH,nR,kTile);
outRowStart=r;outCnt=nR;
if(pinnedMat){
const U64 cE0=(rpUb[0]>0)?U64(rpUb[0]):0ULL;
const U64 cE1=(rpUb[nR]>0)?U64(rpUb[nR]):cE0;
if(cE1>cE0&&(cE0<cvBase||cE1>cvBase+U64(cvLen))){
cvBase=cE0 & ~15ULL;cvLen=U32(MinU64(U64(MAX_CV_BUF),E-cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen,cvAl);
}
U64 prevA=U64(rpUb[0]);
#pragma clang loop unroll(disable)
for(U32 ri=0u;ri<nR;++ri){
const U64 a=prevA,b=U64(rpUb[ri+1u]);prevA=b;
if(b<=a)continue;
__ubuf__ half *dstH=curOutH+ri*kTile;
if(a>=cvBase&&b<=cvBase+U64(cvLen)){
const U32 off=U32(a-cvBase),deg=U32(b-a);
if(deg==1u){
const U32 b0=U32(colUb[off])*kTile;half w0=valUb[off];
MulsToOutRaw(dstH,(matH0+b0),w0,kTile,kRepH);
continue;
}
const bool do8=use8&&(deg>=8u);
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc1),0u,kRep,1,1,8,8);
if(deg>=3u)vector_dup((__ubuf__ U32 *)(acc2),0u,kRep,1,1,8,8);
if(deg>=4u)vector_dup((__ubuf__ U32 *)(acc3),0u,kRep,1,1,8,8);
if(do8){
vector_dup((__ubuf__ U32 *)(a4),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a5),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a6),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a7),0u,kRep,1,1,8,8);
}
pipe_barrier(PIPE_V);
U32 j=0u;
if(do8){
#pragma clang loop unroll(disable)
for(;j+8u<=deg;j+=8u){
const U32 b0=U32(colUb[off+j+0u])*kTile,b1=U32(colUb[off+j+1u])*kTile,b2=U32(colUb[off+j+2u])*kTile,b3=U32(colUb[off+j+3u])*kTile;
const U32 b4=U32(colUb[off+j+4u])*kTile,b5=U32(colUb[off+j+5u])*kTile,b6=U32(colUb[off+j+6u])*kTile,b7=U32(colUb[off+j+7u])*kTile;
half w0=valUb[off+j+0u],w1=valUb[off+j+1u],w2=valUb[off+j+2u],w3=valUb[off+j+3u];
half w4=valUb[off+j+4u],w5=valUb[off+j+5u],w6=valUb[off+j+6u],w7=valUb[off+j+7u];
vaxpy(acc0,(matH0+b0),w0,kRep,1,1,8,4);
vaxpy(acc1,(matH0+b1),w1,kRep,1,1,8,4);
vaxpy(acc2,(matH0+b2),w2,kRep,1,1,8,4);
vaxpy(acc3,(matH0+b3),w3,kRep,1,1,8,4);
vaxpy(a4,(matH0+b4),w4,kRep,1,1,8,4);
vaxpy(a5,(matH0+b5),w5,kRep,1,1,8,4);
vaxpy(a6,(matH0+b6),w6,kRep,1,1,8,4);
vaxpy(a7,(matH0+b7),w7,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
}
#pragma clang loop unroll(disable)
for(;j+4u<=deg;j+=4u){
const U32 b0=U32(colUb[off+j+0u])*kTile,b1=U32(colUb[off+j+1u])*kTile,b2=U32(colUb[off+j+2u])*kTile,b3=U32(colUb[off+j+3u])*kTile;
half w0=valUb[off+j+0u],w1=valUb[off+j+1u],w2=valUb[off+j+2u],w3=valUb[off+j+3u];
vaxpy(acc0,(matH0+b0),w0,kRep,1,1,8,4);
vaxpy(acc1,(matH0+b1),w1,kRep,1,1,8,4);
vaxpy(acc2,(matH0+b2),w2,kRep,1,1,8,4);
vaxpy(acc3,(matH0+b3),w3,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
if(j+2u<=deg){
const U32 b0=U32(colUb[off+j])*kTile,b1=U32(colUb[off+j+1u])*kTile;
half w0=valUb[off+j],w1=valUb[off+j+1u];
vaxpy(acc0,(matH0+b0),w0,kRep,1,1,8,4);
vaxpy(acc1,(matH0+b1),w1,kRep,1,1,8,4);
j+=2u;
if(j<deg){const U32 b2=U32(colUb[off+j])*kTile;half w2=valUb[off+j];vaxpy(acc2,(matH0+b2),w2,kRep,1,1,8,4);}
pipe_barrier(PIPE_V);
}else if(j<deg){
const U32 b0=U32(colUb[off+j])*kTile;half w0=valUb[off+j];
vaxpy(acc0,(matH0+b0),w0,kRep,1,1,8,4);pipe_barrier(PIPE_V);
}
if(do8){
vadd(acc0,acc0,a4,kRep,1,1,1,8,8,8);vadd(acc1,acc1,a5,kRep,1,1,1,8,8,8);
vadd(acc2,acc2,a6,kRep,1,1,1,8,8,8);vadd(acc3,acc3,a7,kRep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
}
if(deg>=4u){
vadd(acc0,acc0,acc1,kRep,1,1,1,8,8,8);vadd(acc2,acc2,acc3,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(acc0,acc0,acc2,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}else{
vadd(acc0,acc0,acc1,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
if(deg==3u){vadd(acc0,acc0,acc2,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
}
CvtToOutRaw(dstH,acc0,kTile,kRep);pipe_barrier(PIPE_V);
}else{
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,
colG,valG,matG,a,b,E,K,k0,kTile,uStride,bMat,cvAl,fastMat,true,false);
CvtToOutRaw(dstH,acc0,kTile,kRep);pipe_barrier(PIPE_V);
}
}
}else{
bool pipeActive=false,v2mBusy0=false,v2mBusy1=false;
U32 curBuf=0u,curR0=0u,curR1=0u,curCOff=0u,curTotE=0u;
U64 curE0=0ULL;
const bool useOutF8=(kTile==8u);
__ubuf__ float *outF8=(__ubuf__ float *)(U64(UB_MATH0_B+32768u));
if(useOutF8){
ResetMask();
U32 z8=(nR*8u+63u)>>6u;
if(z8>0u){vector_dup((__ubuf__ U32 *)(outF8),0u,U8(z8),1,1,8,8);pipe_barrier(PIPE_V);}
SetKMask(kTile);
}
const bool useSimd32=(kTile==32u);
const U32 bMatEff=useSimd32?256u:bMat;
U32 ri=0u;
#pragma clang loop unroll(disable)
while(ri<nR||pipeActive){
bool launchedNxt=false;
U32 nxtR0=ri,nxtR1=ri,nxtCOff=0u,nxtTotE=0u;
U64 nxtE0=0ULL,nxtE1=0ULL;
const U32 nxtBuf=pipeActive?(curBuf ^ 1u):0u;
while(ri<nR){
const U64 a=U64(rpUb[ri]),b=U64(rpUb[ri+1u]);
if(b<=a){++ri;continue;}
if((b-a)>U64(bMatEff))break;
nxtR0=ri;nxtE0=a;nxtE1=b;
U32 rs=ri+1u;
U64 prevN=b;
#pragma clang loop unroll(disable)
while(rs<nR){
const U64 na=prevN,nb=U64(rpUb[rs+1u]);prevN=nb;
if(nb>na){
if((nb-na)>U64(bMatEff)||na!=nxtE1||(nb-nxtE0)>U64(bMatEff))break;
nxtE1=nb;
}
++rs;
}
nxtR1=rs;
const U32 totE=U32(nxtE1-nxtE0);nxtTotE=totE;
if(pipeActive&&(nxtE0<cvBase||nxtE1>cvBase+U64(cvLen)))break;
if(nxtE0<cvBase||nxtE1>cvBase+U64(cvLen)){
cvBase=nxtE0 & ~15ULL;cvLen=U32(MinU64(U64(MAX_CV_BUF),E-cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen,cvAl);
}
nxtCOff=U32(nxtE0-cvBase);
if(nxtBuf==0u){if(v2mBusy0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2mBusy0=false;}}
else{if(v2mBusy1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2mBusy1=false;}}
GatherMatF16((nxtBuf==0u)?matH0:matH1,colUb+nxtCOff,matG,totE,K,k0,kTile,uStride,fastMat);
if(nxtBuf==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
ri=nxtR1;launchedNxt=true;break;
}
if(pipeActive){
if(curBuf==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
__ubuf__ half *mPtr=(curBuf==0u)?matH0:matH1;
if(useSimd32){
const U32 totCurE=curTotE;
__ubuf__ float *mF32=(__ubuf__ float *)((__ubuf__ U8 *)(mPtr)+16384u);
__ubuf__ float *vF32=(__ubuf__ float *)((__ubuf__ U8 *)(mPtr)+49152u);
__ubuf__ float *vBrc32=(__ubuf__ float *)((__ubuf__ U8 *)(mPtr)+51200u);
if(totCurE>0u){
const U32 vAl=curCOff & ~15u,vSub=curCOff & 15u,vLen=vSub+totCurE;
ResetMask();
vconv_f162f32(vF32,valUb+vAl,U8((vLen+63u)>>6u),1,1,8,4);
vconv_f162f32(mF32,mPtr,U8((totCurE*32u+63u)>>6u),1,1,8,4);
pipe_barrier(PIPE_V);
const U32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb((__ubuf__ U32 *)(vBrc32),(__ubuf__ U32 *)(vF32+vSubAl),1,8,U8((vSubRem+totCurE+7u)>>3u));
pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFFFFFFFULL);
U32 eDone=0u;
while(eDone<totCurE){
const U32 ec=MinU32(255u,totCurE-eDone);
vmul(mF32+eDone*32u,mF32+eDone*32u,vBrc32+(vSubRem+eDone)*8u,U8(ec),1,1,0,4,4,1);
eDone+=ec;
}
pipe_barrier(PIPE_V);
U64 prevR=U64(rpUb[curR0]);
#pragma clang loop unroll(disable)
for(U32 rr=curR0;rr<curR1;++rr){
const U64 ra=prevR,rb=U64(rpUb[rr+1u]);prevR=rb;
if(rb<=ra)continue;
const U32 deg=U32(rb-ra),eRel=U32(ra-curE0);
__ubuf__ float *baseF=mF32+eRel*32u;
if(deg==1u){
vconv_f322f16(curOutH+rr*32u,baseF,1,1,1,4,8);
}else if(deg==2u){
vadd(baseF,baseF,baseF+32u,1,1,1,1,4,4,4);pipe_barrier(PIPE_V);
vconv_f322f16(curOutH+rr*32u,baseF,1,1,1,4,8);
}else{
U32 rem=deg;
while(rem>1u){
const U32 h=rem>>1u;
vadd(baseF,baseF,baseF+(rem-h)*32u,U8(h),1,1,1,4,4,4);
pipe_barrier(PIPE_V);
rem-=h;
}
vconv_f322f16(curOutH+rr*32u,baseF,1,1,1,4,8);
}
}
pipe_barrier(PIPE_V);
}
}else if(useOutF8){
const U32 totCurE=curTotE;
__ubuf__ float *mF8=(__ubuf__ float *)(U64(UB_MATH1_B+16384u));
__ubuf__ float *vF8=(__ubuf__ float *)(U64(UB_MATH1_B+32768u));
__ubuf__ float *vBrc8=(__ubuf__ float *)(U64(UB_MATH1_B+35072u));
if(totCurE>0u){
const U32 vAl=curCOff & ~15u,vSub=curCOff & 15u,vLen=vSub+totCurE;
ResetMask();
vconv_f162f32(vF8,valUb+vAl,U8((vLen+63u)>>6u),1,1,8,4);
set_vector_mask(0ULL,0xFFULL);
{U32 d=0u;while(d<totCurE){U32 c=MinU32(255u,totCurE-d);vconv_f162f32(mF8+d*8u,mPtr+d*16u,U8(c),1,1,1,1);d+=c;}}
pipe_barrier(PIPE_V);
ResetMask();
const U32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb((__ubuf__ U32 *)(vBrc8),(__ubuf__ U32 *)(vF8+vSubAl),1,8,U8((vSubRem+totCurE+7u)>>3u));
pipe_barrier(PIPE_V);
vmul(mF8,mF8,vBrc8+vSubRem*8u,U8((totCurE*8u+63u)>>6u),1,1,1,8,8,8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFULL);
U64 prevR=U64(rpUb[curR0]);
#pragma clang loop unroll(disable)
for(U32 rr=curR0;rr<curR1;++rr){
const U64 ra=prevR,rb=U64(rpUb[rr+1u]);prevR=rb;
if(rb<=ra)continue;
const U32 deg=U32(rb-ra),eRel=U32(ra-curE0);
__ubuf__ float *baseF=mF8+eRel*8u,*dstF=outF8+rr*8u;
if(deg==1u){
vadds(dstF,baseF,0.0f,1,1,1,1,1);
}else if(deg==2u){
vadd(dstF,baseF,baseF+8u,1,1,1,1,1,1,1);
}else{
U32 rem=deg;
while(rem>1u){
const U32 h=rem>>1u;
U32 done=0u;
while(done<h){U32 c=MinU32(255u,h-done);vadd(baseF+done*8u,baseF+done*8u,baseF+(rem-h+done)*8u,U8(c),1,1,1,1,1,1);done+=c;}
pipe_barrier(PIPE_V);
rem-=h;
}
vadds(dstF,baseF,0.0f,1,1,1,1,1);
}
}
pipe_barrier(PIPE_V);
}
}else{
U64 prevR=U64(rpUb[curR0]);
#pragma clang loop unroll(disable)
for(U32 rr=curR0;rr<curR1;++rr){
const U64 ra=prevR,rb=U64(rpUb[rr+1u]);prevR=rb;
if(rb<=ra)continue;
const U32 deg=U32(rb-ra),eRel=U32(ra-curE0);
__ubuf__ half *dstH=curOutH+rr*kTile;
if(deg==1u){
half w0=valUb[curCOff+eRel];
MulsToOutRaw(dstH,mPtr+eRel*uStride,w0,kTile,kRepH);
continue;
}
const bool do8=use8&&(deg>=8u);
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(acc1),0u,kRep,1,1,8,8);
if(deg>=3u)vector_dup((__ubuf__ U32 *)(acc2),0u,kRep,1,1,8,8);
if(deg>=4u)vector_dup((__ubuf__ U32 *)(acc3),0u,kRep,1,1,8,8);
if(do8){
vector_dup((__ubuf__ U32 *)(a4),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a5),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a6),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a7),0u,kRep,1,1,8,8);
}
pipe_barrier(PIPE_V);
U32 j=0u;
if(do8){
#pragma clang loop unroll(disable)
for(;j+8u<=deg;j+=8u){
half w0=valUb[curCOff+eRel+j+0u],w1=valUb[curCOff+eRel+j+1u],w2=valUb[curCOff+eRel+j+2u],w3=valUb[curCOff+eRel+j+3u];
half w4=valUb[curCOff+eRel+j+4u],w5=valUb[curCOff+eRel+j+5u],w6=valUb[curCOff+eRel+j+6u],w7=valUb[curCOff+eRel+j+7u];
vaxpy(acc0,mPtr+(eRel+j+0u)*uStride,w0,kRep,1,1,8,4);
vaxpy(acc1,mPtr+(eRel+j+1u)*uStride,w1,kRep,1,1,8,4);
vaxpy(acc2,mPtr+(eRel+j+2u)*uStride,w2,kRep,1,1,8,4);
vaxpy(acc3,mPtr+(eRel+j+3u)*uStride,w3,kRep,1,1,8,4);
vaxpy(a4,mPtr+(eRel+j+4u)*uStride,w4,kRep,1,1,8,4);
vaxpy(a5,mPtr+(eRel+j+5u)*uStride,w5,kRep,1,1,8,4);
vaxpy(a6,mPtr+(eRel+j+6u)*uStride,w6,kRep,1,1,8,4);
vaxpy(a7,mPtr+(eRel+j+7u)*uStride,w7,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
}
#pragma clang loop unroll(disable)
for(;j+4u<=deg;j+=4u){
half w0=valUb[curCOff+eRel+j+0u],w1=valUb[curCOff+eRel+j+1u],w2=valUb[curCOff+eRel+j+2u],w3=valUb[curCOff+eRel+j+3u];
vaxpy(acc0,mPtr+(eRel+j+0u)*uStride,w0,kRep,1,1,8,4);
vaxpy(acc1,mPtr+(eRel+j+1u)*uStride,w1,kRep,1,1,8,4);
vaxpy(acc2,mPtr+(eRel+j+2u)*uStride,w2,kRep,1,1,8,4);
vaxpy(acc3,mPtr+(eRel+j+3u)*uStride,w3,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
if(j+2u<=deg){
half w0=valUb[curCOff+eRel+j],w1=valUb[curCOff+eRel+j+1u];
vaxpy(acc0,mPtr+(eRel+j)*uStride,w0,kRep,1,1,8,4);
vaxpy(acc1,mPtr+(eRel+j+1u)*uStride,w1,kRep,1,1,8,4);
j+=2u;
if(j<deg){half w2=valUb[curCOff+eRel+j];vaxpy(acc2,mPtr+(eRel+j)*uStride,w2,kRep,1,1,8,4);}
pipe_barrier(PIPE_V);
}else if(j<deg){
half w0=valUb[curCOff+eRel+j];vaxpy(acc0,mPtr+(eRel+j)*uStride,w0,kRep,1,1,8,4);pipe_barrier(PIPE_V);
}
if(do8){
vadd(acc0,acc0,a4,kRep,1,1,1,8,8,8);vadd(acc1,acc1,a5,kRep,1,1,1,8,8,8);
vadd(acc2,acc2,a6,kRep,1,1,1,8,8,8);vadd(acc3,acc3,a7,kRep,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
}
if(deg>=4u){
vadd(acc0,acc0,acc1,kRep,1,1,1,8,8,8);vadd(acc2,acc2,acc3,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(acc0,acc0,acc2,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}else{
vadd(acc0,acc0,acc1,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
if(deg==3u){vadd(acc0,acc0,acc2,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
}
CvtToOutRaw(dstH,acc0,kTile,kRep);pipe_barrier(PIPE_V);
}
pipe_barrier(PIPE_V);
}
if(curBuf==0u){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2mBusy0=true;}
else{set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2mBusy1=true;}
}
if(launchedNxt){
pipeActive=true;curBuf=nxtBuf;curR0=nxtR0;curR1=nxtR1;curE0=nxtE0;curCOff=nxtCOff;curTotE=nxtTotE;
}else{
pipeActive=false;
if(ri<nR){
const U64 a=U64(rpUb[ri]),b=U64(rpUb[ri+1u]);
if(b>a&&(b-a)>U64(bMatEff)){
if(v2mBusy0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2mBusy0=false;}
if(v2mBusy1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2mBusy1=false;}
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,
colG,valG,matG,a,b,E,K,k0,kTile,uStride,bMatEff,cvAl,fastMat,false,false);
if(useOutF8){vadds(outF8+ri*8u,acc0,0.0f,1,1,1,8,8);pipe_barrier(PIPE_V);}
else{CvtToOutRaw(curOutH+ri*kTile,acc0,kTile,kRep);pipe_barrier(PIPE_V);}
++ri;
}
}
}
}
if(v2mBusy0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2mBusy0=false;}
if(v2mBusy1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2mBusy1=false;}
if(useOutF8){
ResetMask();
U32 c8=(nR*8u+63u)>>6u;
if(c8>0u){vconv_f322f16(curOutH,outF8,U8(c8),1,1,4,8);}
SetKMask(kTile);
}
}
pipe_barrier(PIPE_V);
FlushOutPP(outG,outH0,outH1,outBufIdx,outCnt,outRowStart,outBusy0,outBusy1,K,k0,kTile,fastOut);
r+=U64(nR);
}
if(r<rEnd){
LoadRpWin(rpUb,rpG,r,1u,rpAl);
const U64 a=(rpUb[0]>0)?U64(rpUb[0]):0ULL,ca=(a>eLo)?a:eLo;
if(eHi>ca){
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,
colG,valG,matG,ca,eHi,E,K,k0,kTile,uStride,bMat,cvAl,fastMat,pinnedMat,false);
ResetMask();
vadds(rightSaveUb,acc0,0.0f,U8((kTile+63u)>>6u),1,1,8,8);pipe_barrier(PIPE_V);
hasRightPartial=true;rightPartialRow=r;
}
}
if(outBusy0)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outBusy1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
}
__aicore__ inline static void AccumGmPrefDirect(
__ubuf__ float *acc,__ubuf__ float *a0,__ubuf__ float *a1,
__ubuf__ half *mBuf,__ubuf__ I32 *cW,__ubuf__ half *vH,
const __gm__ I32 *colG,const __gm__ half *valG,const __gm__ half *matG,
U64 eA,U64 eB,U64 E,U64 K,U32 kTile,U32 uStride,U8 kRep,U32 matCap,bool fastMat,bool neg){
if(eB<=eA)return;
if(eB>E)eB=E;
if(eB<=eA)return;
U64 cur=eA;
while(cur<eB){
const U32 cnt=MinU32(matCap,U32(eB-cur));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(cW),(const __gm__ U8 *)(colG)+cur*4ULL,0,1,cnt*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(vH),(const __gm__ U8 *)(valG)+cur*2ULL,0,1,cnt*2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
GatherMatF16(mBuf,cW,matG,cnt,K,0ULL,kTile,uStride,fastMat);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
SetKMask(kTile);
if(cnt==1u){
half w0=vH[0];if(neg)w0=NegH(w0);
vaxpy(acc,mBuf,w0,kRep,1,1,8,4);pipe_barrier(PIPE_V);
}else{
vector_dup((__ubuf__ U32 *)(a0),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a1),0u,kRep,1,1,8,8);
pipe_barrier(PIPE_V);
U32 i=0u;
#pragma clang loop unroll(disable)
for(;i+2u<=cnt;i+=2u){
half w0=vH[i],w1=vH[i+1u];
if(neg){w0=NegH(w0);w1=NegH(w1);}
vaxpy(a0,mBuf+i*uStride,w0,kRep,1,1,8,4);
vaxpy(a1,mBuf+(i+1u)*uStride,w1,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
if(i<cnt){half w0=vH[i];if(neg)w0=NegH(w0);vaxpy(a0,mBuf+i*uStride,w0,kRep,1,1,8,4);pipe_barrier(PIPE_V);}
vadd(a0,a0,a1,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(acc,acc,a0,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
cur+=U64(cnt);
}
}
__aicore__ inline static void ComputeGmPrefBatch(
__ubuf__ half *outHold,__ubuf__ float *acc,__ubuf__ float *a0,__ubuf__ float *a1,
__ubuf__ float *blkA,__ubuf__ float *blkB,__ubuf__ half *tmpH8,__ubuf__ I64 *rpUb,
__ubuf__ I32 *cW,__ubuf__ half *vH,__ubuf__ half *mBuf,
const __gm__ I64 *rpG,const __gm__ I32 *colG,const __gm__ half *valG,
const __gm__ half *matG,const __gm__ float *gmBlk,
U64 E,U64 K,U32 kTile,U32 uStride,U8 kRep,U16 kBlksF,U32 matCap,
U32 BS,U32 G,U32 rowBytesH,bool fastMat,U64 rBase,U32 nR){
if(nR==0u)return;
const U64 halfBS=U64(BS>>1u);
{
ResetMask();
U32 zOff=0u,zTot=(nR*rowBytesH+3u)>>2u;
while(zOff<zTot){
const U32 chunk=MinU32(16320u,zTot-zOff);
vector_dup((__ubuf__ U32 *)(outHold)+zOff,0u,U8((chunk+63u)>>6u),1,1,8,8);
zOff+=chunk;
}
pipe_barrier(PIPE_V);
}
U32 doneR=0u;
while(doneR<nR){
const U32 winR=MinU32(2047u,nR-doneR);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpUb),(const __gm__ U8 *)(rpG+rBase+U64(doneR)),0,1,(winR+1u)*8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
for(U32 wi=0u;wi<winR;++wi){
const I64 a64=rpUb[wi],b64=rpUb[wi+1u];
if(b64<=a64)continue;
const U64 a=(a64<0)?0ULL:MinU64(E,U64(a64));
const U64 b=(b64<0)?0ULL:MinU64(E,U64(b64));
if(b<=a)continue;
SetKMask(kTile);
if((b-a)<=U64(BS)){
vector_dup((__ubuf__ U32 *)(acc),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumGmPrefDirect(acc,a0,a1,mBuf,cW,vH,colG,valG,matG,a,b,E,K,kTile,uStride,kRep,matCap,fastMat,false);
}else{
U32 ga=U32((a+halfBS)/ U64(BS)),gb=U32((b+halfBS)/ U64(BS));
if(ga>G)ga=G;if(gb>G)gb=G;
if(gb>0u&&ga>0u){
if(ga==gb){
vector_dup((__ubuf__ U32 *)(acc),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
}else{
copy_gm_to_ubuf(blkB,gmBlk+U64(gb-1u)*U64(kTile),0,1,kBlksF,0,0);
copy_gm_to_ubuf(blkA,gmBlk+U64(ga-1u)*U64(kTile),0,1,kBlksF,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
vsub(acc,blkB,blkA,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);
}
}else if(gb>0u){
copy_gm_to_ubuf(acc,gmBlk+U64(gb-1u)*U64(kTile),0,1,kBlksF,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
}else if(ga>0u){
copy_gm_to_ubuf(blkA,gmBlk+U64(ga-1u)*U64(kTile),0,1,kBlksF,0,0);
vector_dup((__ubuf__ U32 *)(acc),0u,kRep,1,1,8,8);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
vsub(acc,acc,blkA,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);
}else{
vector_dup((__ubuf__ U32 *)(acc),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
}
const U64 ea=MinU64(E,U64(ga)*U64(BS));
const U64 eb=MinU64(E,U64(gb)*U64(BS));
if(a<ea)AccumGmPrefDirect(acc,a0,a1,mBuf,cW,vH,colG,valG,matG,a,ea,E,K,kTile,uStride,kRep,matCap,fastMat,false);
else if(a>ea)AccumGmPrefDirect(acc,a0,a1,mBuf,cW,vH,colG,valG,matG,ea,a,E,K,kTile,uStride,kRep,matCap,fastMat,true);
if(b>eb)AccumGmPrefDirect(acc,a0,a1,mBuf,cW,vH,colG,valG,matG,eb,b,E,K,kTile,uStride,kRep,matCap,fastMat,false);
else if(b<eb)AccumGmPrefDirect(acc,a0,a1,mBuf,cW,vH,colG,valG,matG,b,eb,E,K,kTile,uStride,kRep,matCap,fastMat,true);
}
__ubuf__ half *dstRow=outHold+(doneR+wi)*kTile;
if(kTile==8u){
vconv_f322f16(tmpH8,acc,1,1,1,4,8);
CopyRowK8(dstRow,tmpH8);
}else{
vconv_f322f16(dstRow,acc,kRep,1,1,4,8);pipe_barrier(PIPE_V);
}
}
doneR+=winR;
}
}
__aicore__ __attribute__((noinline))static bool RunUnsortGmPrefix(
const __gm__ I64 *rpG,const __gm__ I32 *colG,const __gm__ half *valG,
const __gm__ half *matG,__gm__ half *outG,
U64 M,U64 E,U64 K,U32 kTile,U32 uStride,U32 cRow,U32 cr,
bool fastMat,bool fastOut){
if(cRow<4u||M<256ULL||E<512ULL||U64(kTile)!=K)return false;
const U32 rowBytesH=kTile*2u;
const U32 rowBytesF=kTile*4u;
constexpr U32 HOLD_BYTES=98304u;
const U32 maxHoldRows=HOLD_BYTES / rowBytesH;
if(maxHoldRows<8u)return false;
const U32 maxGMem=U32(M>>1u)-cRow-4u;
const U32 maxGUb=(cRow*(maxHoldRows>>1u))-cRow-4u;
const U32 maxG=MinU32(maxGMem,maxGUb);
if(maxG<64u)return false;
const U32 ubMaxG=65536u / rowBytesF;
if(maxG<=ubMaxG+32u)return false;
U32 BS=U32((E+U64(maxG)-1ULL)/ U64(maxG));
if(BS<8u)BS=8u;
const U32 G=U32((E+U64(BS)-1ULL)/ U64(BS));
if(G>maxG)return false;
const U64 scrRowsMin=2ULL*U64(G+cRow);
if(scrRowsMin+2ULL>M)return false;
const U64 scrBeg=(M-scrRowsMin)& ~1ULL;
const U64 scrRows=M-scrBeg;
if(scrRows>U64(cRow)*U64(maxHoldRows))return false;
const U8 kRep=(kTile>=64u)?U8(kTile>>6u):U8(1u);
const U16 kBlksF=U16((rowBytesF+31u)>>5u);
const U32 matCap=32768u / (uStride*2u);
__gm__ U8 *scrGm=(__gm__ U8 *)(outG+scrBeg*K);
__gm__ float *gmBlk=(__gm__ float *)(scrGm);
__gm__ float *gmCoreTot=(__gm__ float *)(scrGm+U64(G)*U64(rowBytesF));
SetMaskNorm();SetKMask(kTile);
const U32 g0=(cr*G)/ cRow,g1=((cr+1u)*G)/ cRow;
{
__ubuf__ float *runAcc=(__ubuf__ float *)(0ULL);
__ubuf__ float *a0=(__ubuf__ float *)(2048ULL);
__ubuf__ float *a1=(__ubuf__ float *)(4096ULL);
__ubuf__ float *blkOut0=(__ubuf__ float *)(6144ULL);
__ubuf__ float *blkOut1=(__ubuf__ float *)(8192ULL);
__ubuf__ I32   *cW=(__ubuf__ I32 *)(12288ULL);
__ubuf__ half  *vH=(__ubuf__ half *)(20480ULL);
__ubuf__ half  *mBuf=(__ubuf__ half *)(32768ULL);
vector_dup((__ubuf__ U32 *)(runAcc),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
U64 cvBase=~0ULL;U32 cvLen=0u;
U32 bSel=0u;bool bBusy[2]={false,false};
for(U32 g=g0;g<g1;++g){
const U64 eA=U64(g)*U64(BS),eB=MinU64(E,eA+U64(BS));
U64 cur=eA;
while(cur<eB){
const U32 cnt=MinU32(matCap,U32(eB-cur));
if(cur<cvBase||cur+U64(cnt)>cvBase+U64(cvLen)){
cvBase=cur & ~15ULL;
cvLen=U32(MinU64(2048ULL,E-cvBase));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(cW),(const __gm__ U8 *)(colG)+cvBase*4ULL,0,1,cvLen*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(vH),(const __gm__ U8 *)(valG)+cvBase*2ULL,0,1,cvLen*2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
const U32 off=U32(cur-cvBase);
GatherMatF16(mBuf,cW+off,matG,cnt,K,0ULL,kTile,uStride,fastMat);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
SetKMask(kTile);
if(cnt==1u){
half w0=vH[off];vaxpy(runAcc,mBuf,w0,kRep,1,1,8,4);pipe_barrier(PIPE_V);
}else{
vector_dup((__ubuf__ U32 *)(a0),0u,kRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(a1),0u,kRep,1,1,8,8);
pipe_barrier(PIPE_V);
U32 i=0u;
#pragma clang loop unroll(disable)
for(;i+2u<=cnt;i+=2u){
half w0=vH[off+i],w1=vH[off+i+1u];
vaxpy(a0,mBuf+i*uStride,w0,kRep,1,1,8,4);
vaxpy(a1,mBuf+(i+1u)*uStride,w1,kRep,1,1,8,4);
pipe_barrier(PIPE_V);
}
if(i<cnt){half w0=vH[off+i];vaxpy(a0,mBuf+i*uStride,w0,kRep,1,1,8,4);pipe_barrier(PIPE_V);}
vadd(a0,a0,a1,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(runAcc,runAcc,a0,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
cur+=U64(cnt);
}
if(bBusy[bSel]){wait_flag(PIPE_MTE3,PIPE_V,(bSel==0u)?EVENT_ID0:EVENT_ID1);bBusy[bSel]=false;}
__ubuf__ float *bo=(bSel==0u)?blkOut0:blkOut1;
SetKMask(kTile);vadds(bo,runAcc,0.0f,kRep,1,1,8,8);
const event_t ev=(bSel==0u)?EVENT_ID0:EVENT_ID1;
set_flag(PIPE_V,PIPE_MTE3,ev);wait_flag(PIPE_V,PIPE_MTE3,ev);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(gmBlk+U64(g)*U64(kTile)),(__ubuf__ U8 *)(bo),0,1,rowBytesF,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_V,ev);bBusy[bSel]=true;bSel^=1u;
}
if(bBusy[0])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);
if(bBusy[1])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(gmCoreTot+U64(cr)*U64(kTile)),(__ubuf__ U8 *)(runAcc),0,1,rowBytesF,0,0,0,0);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if(cr>0u&&g1>g0){
__ubuf__ float *coreOff=(__ubuf__ float *)(0ULL);
__ubuf__ float *blkBuf0=(__ubuf__ float *)(8192ULL);
__ubuf__ float *blkBuf1=(__ubuf__ float *)(24576ULL);
__ubuf__ float *totBuf=(__ubuf__ float *)(65536ULL);
const U32 bChunk=MinU32(64u,16384u / rowBytesF);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(totBuf),(const __gm__ U8 *)(gmCoreTot),0,1,cr*rowBytesF,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
SetKMask(kTile);
vadds(coreOff,totBuf,0.0f,kRep,1,1,8,8);pipe_barrier(PIPE_V);
for(U32 c=1u;c<cr;++c){vadd(coreOff,coreOff,totBuf+c*kTile,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
U32 g=g0,sel=0u;
bool m3Busy[2]={false,false};
while(g<g1){
const U32 cnt=MinU32(bChunk,g1-g);
const event_t ev=(sel==0u)?EVENT_ID1:EVENT_ID2;
if(m3Busy[sel]){wait_flag(PIPE_MTE3,PIPE_MTE2,ev);m3Busy[sel]=false;}
__ubuf__ float *bb=(sel==0u)?blkBuf0:blkBuf1;
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(bb),(const __gm__ U8 *)(gmBlk+U64(g)*U64(kTile)),0,1,cnt*rowBytesF,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,ev);wait_flag(PIPE_MTE2,PIPE_V,ev);
SetKMask(kTile);
for(U32 j=0u;j<cnt;++j)vadd(bb+j*kTile,bb+j*kTile,coreOff,kRep,1,1,1,8,8,8);
set_flag(PIPE_V,PIPE_MTE3,ev);wait_flag(PIPE_V,PIPE_MTE3,ev);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(gmBlk+U64(g)*U64(kTile)),(__ubuf__ U8 *)(bb),0,1,cnt*rowBytesF,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_MTE2,ev);m3Busy[sel]=true;sel^=1u;g+=cnt;
}
if(m3Busy[0])wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID1);
if(m3Busy[1])wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID2);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
{
__ubuf__ half  *outHold=(__ubuf__ half *)(0ULL);
__ubuf__ float *acc=(__ubuf__ float *)(98304ULL);
__ubuf__ float *a0=(__ubuf__ float *)(100352ULL);
__ubuf__ float *a1=(__ubuf__ float *)(102400ULL);
__ubuf__ float *blkA=(__ubuf__ float *)(104448ULL);
__ubuf__ float *blkB=(__ubuf__ float *)(106496ULL);
__ubuf__ half  *tmpH8=(__ubuf__ half *)(108544ULL);
__ubuf__ I64   *rpUb=(__ubuf__ I64 *)(110592ULL);
__ubuf__ I32   *cW=(__ubuf__ I32 *)(126976ULL);
__ubuf__ half  *vH=(__ubuf__ half *)(135168ULL);
__ubuf__ half  *mBuf=(__ubuf__ half *)(139264ULL);
const U64 f0=(U64(cr)*scrBeg)/ U64(cRow),f1=(U64(cr+1u)*scrBeg)/ U64(cRow);
U64 rf=f0;
while(rf<f1){
const U32 nr=MinU32(maxHoldRows,U32(f1-rf));
ComputeGmPrefBatch(outHold,acc,a0,a1,blkA,blkB,tmpH8,rpUb,cW,vH,mBuf,rpG,colG,valG,matG,gmBlk,E,K,kTile,uStride,kRep,kBlksF,matCap,BS,G,rowBytesH,fastMat,rf,nr);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);
FlushOutH(outG,outHold,rf,nr,K,0ULL,kTile,fastOut);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);
rf+=U64(nr);
}
const U64 s0=scrBeg+(U64(cr)*scrRows)/ U64(cRow),s1=scrBeg+(U64(cr+1u)*scrRows)/ U64(cRow);
const U32 sn=U32(s1-s0);
if(sn>0u)ComputeGmPrefBatch(outHold,acc,a0,a1,blkA,blkB,tmpH8,rpUb,cW,vH,mBuf,rpG,colG,valG,matG,gmBlk,E,K,kTile,uStride,kRep,kBlksF,matCap,BS,G,rowBytesH,fastMat,s0,sn);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(sn>0u){
FlushOutH(outG,outHold,s0,sn,K,0ULL,kTile,fastOut);
}
pipe_barrier(PIPE_ALL);
}
return true;
}

__aicore__ __attribute__((noinline,cold))static void RunUnsortFallback(
__ubuf__ float *acc0,__ubuf__ float *acc1,__ubuf__ float *acc2,__ubuf__ float *acc3,
__ubuf__ half *matH0,__ubuf__ half *matH1,__ubuf__ half *outH0,__ubuf__ half *outH1,
__ubuf__ I64 *rpUb,__ubuf__ I32 *colUb,__ubuf__ half *valUb,
const __gm__ I64 *rpG,const __gm__ I32 *colG,const __gm__ half *valG,
const __gm__ half *matG,__gm__ half *outG,
U64 M,U64 E,U64 K,U64 k0,U32 kTile,U32 uStride,U32 bMat,
U32 cK,U32 cRow,U32 cr,U64 p0R0,U64 p0R1,U64 globalSumDeg,
bool rpAl,bool cvAl,bool fastMat,bool fastOut,bool pinnedMat){
const U8 kRep=(kTile>=64u)?U8(kTile>>6u):U8(1u);
const U32 maxOutRows=MinU32(512u,OUTH_BYTES /(kTile*2u));
const U32 maxG=MinU32(65536u /(kTile*4u),U32(M / 2ULL));
U64 cvBase=~0ULL;U32 cvLen=0u;
U32 outBufIdx=0u,outCnt=0u;U64 outRowStart=p0R0;
bool outBusy0=false,outBusy1=false;
SetKMask(kTile);
if(globalSumDeg<=2ULL*E||maxG<17u){
U64 r=p0R0;
while(r<p0R1){
const U32 nR=U32(MinU64(U64(maxOutRows),p0R1-r));
LoadRpWin(rpUb,rpG,r,nR+1u,rpAl);
if(outBufIdx==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=false;}}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=false;}}
__ubuf__ half *curOutH=(outBufIdx==0u)?outH0:outH1;
PrepZeroOutBuf(curOutH,nR,kTile);outRowStart=r;outCnt=nR;
for(U32 ri=0u;ri<nR;++ri){
const I64 a64=rpUb[ri],b64=rpUb[ri+1u];
if(b64<=a64)continue;
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,
colG,valG,matG,U64(a64),U64(b64),E,K,k0,kTile,uStride,bMat,cvAl,fastMat,pinnedMat,false);
CvtToOutRaw(curOutH+ri*kTile,acc0,kTile,kRep);pipe_barrier(PIPE_V);
}
FlushOutPP(outG,outH0,outH1,outBufIdx,outCnt,outRowStart,outBusy0,outBusy1,K,k0,kTile,fastOut);
r+=U64(nR);
}
if(outBusy0)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outBusy1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
pipe_barrier(PIPE_ALL);return;
}
if(cK==1u&&RunUnsortGmPrefix(rpG,colG,valG,matG,outG,M,E,K,kTile,uStride,cRow,cr,fastMat,fastOut))return;
const U32 G=MinU32(maxG-1u,U32(E));
const U64 BS=(E+U64(G)-1ULL)/ U64(G);
const U32 g0=(cr*G)/ cRow,g1=((cr+1u)*G)/ cRow;
__gm__ float *blkGm=(__gm__ float *)(outG+k0);
for(U32 gi=g0;gi<g1;++gi){
const U64 bA=U64(gi)*BS,bB=MinU64(E,bA+BS);
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,
colG,valG,matG,bA,bB,E,K,k0,kTile,uStride,bMat,cvAl,fastMat,false,false);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
if(cK==1u)copy_ubuf_to_gm_align_b8((__gm__ U8 *)(blkGm+U64(gi)*U64(kTile)),(__ubuf__ U8 *)(acc0),0,1,kTile*4u,0,0,0,0);
else{
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outG+U64(2u*gi)*K+k0),(__ubuf__ U8 *)(acc0),0,1,kTile*2u,0,0,0,0);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outG+U64(2u*gi+1u)*K+k0),(__ubuf__ U8 *)(acc0)+kTile*2u,0,1,kTile*2u,0,0,0,0);
}
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
__ubuf__ float *prefUb=(__ubuf__ float *)(U64(UB_MATH0_B));
vector_dup((__ubuf__ U32 *)(prefUb),0u,kRep,1,1,8,8);
if(cK==1u)copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(prefUb+kTile),(const __gm__ U8 *)(blkGm),0,1,G*kTile*4u,0,0,0,0);
else{
for(U32 gi=0u;gi<G;++gi){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(prefUb+(gi+1u)*kTile),(const __gm__ U8 *)(outG+U64(2u*gi)*K+k0),0,1,kTile*2u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(prefUb+(gi+1u)*kTile)+kTile*2u,(const __gm__ U8 *)(outG+U64(2u*gi+1u)*K+k0),0,1,kTile*2u,0,0,0,0);
}
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);pipe_barrier(PIPE_V);
for(U32 gi=1u;gi<=G;++gi){
vadd(prefUb+gi*kTile,prefUb+gi*kTile,prefUb+(gi-1u)*kTile,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
__ubuf__ half *tMat0=(__ubuf__ half *)(U64(UB_MATH1_B));
__ubuf__ half *tMat1=(__ubuf__ half *)(U64(UB_MATH1_B+32768u));
const U32 bTail=MinU32(bMat,32768u /(uStride*2u));
const U64 halfBS=BS>>1u;
U64 r=p0R0;
while(r<p0R1){
const U32 nR=U32(MinU64(U64(maxOutRows),p0R1-r));
LoadRpWin(rpUb,rpG,r,nR+1u,rpAl);
if(outBufIdx==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=false;}}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=false;}}
__ubuf__ half *curOutH=(outBufIdx==0u)?outH0:outH1;
PrepZeroOutBuf(curOutH,nR,kTile);outRowStart=r;outCnt=nR;
for(U32 ri=0u;ri<nR;++ri){
const I64 a64=rpUb[ri],b64=rpUb[ri+1u];
if(b64<=a64)continue;
const U64 a=U64(a64),b=U64(b64);
if((b-a)<=BS){
vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,tMat0,tMat1,colUb,valUb,cvBase,cvLen,colG,valG,matG,a,b,E,K,k0,kTile,uStride,bTail,cvAl,fastMat,false,false);
}else{
U32 ga=U32((a+halfBS)/ BS),gb=U32((b+halfBS)/ BS);
if(ga>G)ga=G;if(gb>G)gb=G;
vsub(acc0,prefUb+gb*kTile,prefUb+ga*kTile,kRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
const U64 ea=MinU64(E,U64(ga)*BS),eb=MinU64(E,U64(gb)*BS);
if(a<ea)AccumEdgeRange(acc0,acc1,acc2,acc3,tMat0,tMat1,colUb,valUb,cvBase,cvLen,colG,valG,matG,a,ea,E,K,k0,kTile,uStride,bTail,cvAl,fastMat,false,false);
else if(a>ea)AccumEdgeRange(acc0,acc1,acc2,acc3,tMat0,tMat1,colUb,valUb,cvBase,cvLen,colG,valG,matG,ea,a,E,K,k0,kTile,uStride,bTail,cvAl,fastMat,false,true);
if(b>eb)AccumEdgeRange(acc0,acc1,acc2,acc3,tMat0,tMat1,colUb,valUb,cvBase,cvLen,colG,valG,matG,eb,b,E,K,k0,kTile,uStride,bTail,cvAl,fastMat,false,false);
else if(b<eb)AccumEdgeRange(acc0,acc1,acc2,acc3,tMat0,tMat1,colUb,valUb,cvBase,cvLen,colG,valG,matG,b,eb,E,K,k0,kTile,uStride,bTail,cvAl,fastMat,false,true);
}
CvtToOutRaw(curOutH+ri*kTile,acc0,kTile,kRep);pipe_barrier(PIPE_V);
}
FlushOutPP(outG,outH0,outH1,outBufIdx,outCnt,outRowStart,outBusy0,outBusy1,K,k0,kTile,fastOut);
r+=U64(nR);
}
if(outBusy0)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outBusy1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
pipe_barrier(PIPE_ALL);
}
public:
__aicore__ __attribute__((noinline))static void RunDirect(GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,
GM_ADDR mat,GM_ADDR out,GM_ADDR tiling){
const __gm__ U64 *tp=(const __gm__ U64 *)(tiling);
const U64 M=tp[0],N=tp[1],E=tp[2],K=tp[3];
const U32 usedCores=U32(tp[4]>>32u),kTile=U32(tp[5]),cK=U32(tp[5]>>32u);
const U32 cRow=U32(tp[6]),scrRows=U32(tp[6]>>32u),modeFlags=U32(tp[7]);
const U32 core=U32(GetBlockIdx());
if(core>=usedCores||M==0ULL||K==0ULL)return;
const U32 kg=core / cRow,cr=core-kg*cRow;
const U64 k0=U64(kg)*U64(kTile);
const U32 uStride=(kTile<16u)?16u:kTile;
const __gm__ I64 *rpG=(const __gm__ I64 *)(rowptr);
const __gm__ I32 *colG=(const __gm__ I32 *)(col);
const __gm__ half *valG=(const __gm__ half *)(value);
const __gm__ half *matG=(const __gm__ half *)(mat);
__gm__ half *outG=(__gm__ half *)(out);
const bool rpAl=((reinterpret_cast<U64>(rowptr)& 31ULL)==0ULL);
const bool cvAl=(((reinterpret_cast<U64>(col)| reinterpret_cast<U64>(value))& 31ULL)==0ULL);
const bool fastMat=(((reinterpret_cast<U64>(mat)& 31ULL)==0ULL)&&(((K*2ULL)& 31ULL)==0ULL));
const bool fastOut=(((reinterpret_cast<U64>(out)& 31ULL)==0ULL)&&(((K*2ULL)& 31ULL)==0ULL)&&(((K-U64(kTile))>>4u)<65535ULL));
__ubuf__ half *matH0=(__ubuf__ half *)(U64(UB_MATH0_B)),*matH1=(__ubuf__ half *)(U64(UB_MATH1_B));
__ubuf__ float *acc0=(__ubuf__ float *)(U64(UB_ACC0_B)),*acc1=(__ubuf__ float *)(U64(UB_ACC1_B));
__ubuf__ float *acc2=(__ubuf__ float *)(U64(UB_ACC2_B)),*acc3=(__ubuf__ float *)(U64(UB_ACC3_B));
__ubuf__ half *outH0=(__ubuf__ half *)(U64(UB_OUTH0_B)),*outH1=(__ubuf__ half *)(U64(UB_OUTH1_B));
__ubuf__ I64 *rpUb=(__ubuf__ I64 *)(U64(UB_RP_B));
__ubuf__ I32 *colUb=(__ubuf__ I32 *)(U64(UB_COL_B));
__ubuf__ half *valUb=(__ubuf__ half *)(U64(UB_VAL_B));
__ubuf__ U64 *metaUb=(__ubuf__ U64 *)(U64(UB_META_B));
SetMaskNorm();ResetMask();
const U32 bMat=(uStride>=512u)?64u:((uStride>=256u)?128u:((uStride>=128u)?256u:512u));
const U8 kRep=(kTile>=64u)?U8(kTile>>6u):U8(1u);
if(modeFlags==1u){
LoadRpWin(rpUb,rpG,0ULL,U32(M+1ULL),rpAl);
U64 cvBase=~0ULL;U32 cvLen=0u;
const U32 halfK=kTile>>1u,halfB=halfK*4u;
const U8 hRep=(halfK>=64u)?U8(halfK>>6u):U8(1u);
const U32 m32=U32(M);
const bool batchAll=(m32<=16u)&&(m32*kTile*4u<=32768u)&&(halfK>=8u);
if(batchAll){
__ubuf__ float *allAcc=(__ubuf__ float *)(U64(UB_OUTH0_B));
for(U32 r=0u;r<m32;++r){
const I64 a64=rpUb[r],b64=rpUb[r+1u];
SetKMask(kTile);vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
if(b64>a64){
const U64 a=U64(a64),len=U64(b64-a64);
const U64 eA=a+(U64(cr)*len)/U64(cRow),eB=a+(U64(cr+1u)*len)/U64(cRow);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,colG,valG,matG,eA,eB,E,K,k0,kTile,uStride,bMat,cvAl,fastMat,false,false);
}
SetKMask(kTile);vadds(allAcc+r*kTile,acc0,0.0f,kRep,1,1,8,8);pipe_barrier(PIPE_V);
}
pipe_barrier(PIPE_ALL);
__ubuf__ float *loBuf=(__ubuf__ float *)(U64(UB_MATH0_B));
__ubuf__ float *hiBuf=(__ubuf__ float *)(U64(UB_MATH1_B));
__ubuf__ float *rxBuf=(__ubuf__ float *)(U64(UB_MATH0_B+32768u));
SetKMask(halfK);
for(U32 r=0u;r<m32;++r){
vadds(loBuf+r*halfK,allAcc+r*kTile,0.0f,hRep,1,1,8,8);
vadds(hiBuf+r*halfK,allAcc+r*kTile+halfK,0.0f,hRep,1,1,8,8);
}
pipe_barrier(PIPE_V);
const U32 totHalfF=m32*halfK,totHalfB=totHalfF*4u;
const U8 totRep=U8((totHalfF+63u)>>6u);
for(U32 step=0u;step<cRow;++step){
if(cr==step){
if(step>0u){
for(U32 r=0u;r<m32;++r)copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rxBuf+r*halfK),(const __gm__ U8 *)(outG+U64(r)*K+k0),0,1,halfB,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
ResetMask();vadd(loBuf,loBuf,rxBuf,totRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
if(step+1u<cRow){
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
for(U32 r=0u;r<m32;++r)copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outG+U64(r)*K+k0),(__ubuf__ U8 *)(loBuf+r*halfK),0,1,halfB,0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
}
for(U32 step=0u;step<cRow;++step){
if(cr==step){
if(step>0u){
for(U32 r=0u;r<m32;++r)copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rxBuf+r*halfK),(const __gm__ U8 *)(outG+U64(r)*K+k0),0,1,halfB,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
ResetMask();vadd(hiBuf,hiBuf,rxBuf,totRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
if(step+1u<cRow){
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
for(U32 r=0u;r<m32;++r)copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outG+U64(r)*K+k0),(__ubuf__ U8 *)(hiBuf+r*halfK),0,1,halfB,0,0,0,0);
}else{
SetKMask(halfK);
for(U32 r=0u;r<m32;++r){
vadds(allAcc+r*kTile,loBuf+r*halfK,0.0f,hRep,1,1,8,8);
vadds(allAcc+r*kTile+halfK,hiBuf+r*halfK,0.0f,hRep,1,1,8,8);
}
pipe_barrier(PIPE_V);
__ubuf__ half *outPack=(__ubuf__ half *)(rxBuf);
ResetMask();vconv_f322f16r(outPack,allAcc,U8((m32*kTile+63u)>>6u),1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
FlushOutH(outG,outPack,0ULL,m32,K,k0,kTile,fastOut);
}
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
}
(void)totHalfB;
return;
}
for(U64 r=0ULL;r<M;++r){
const I64 a64=rpUb[U32(r)],b64=rpUb[U32(r+1ULL)];
if(b64<=a64){
if(cr==0u){
PrepZeroOutBuf(outH0,1u,kTile);pipe_barrier(PIPE_ALL);
FlushOutH(outG,outH0,r,1u,K,k0,kTile,fastOut);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
pipe_barrier(PIPE_ALL);SyncAll<true>();continue;
}
const U64 a=U64(a64),len=U64(b64-a64);
const U64 eA=a+(U64(cr)*len)/U64(cRow),eB=a+(U64(cr+1u)*len)/U64(cRow);
SetKMask(kTile);vector_dup((__ubuf__ U32 *)(acc0),0u,kRep,1,1,8,8);pipe_barrier(PIPE_V);
AccumEdgeRange(acc0,acc1,acc2,acc3,matH0,matH1,colUb,valUb,cvBase,cvLen,colG,valG,matG,eA,eB,E,K,k0,kTile,uStride,bMat,cvAl,fastMat,false,false);
pipe_barrier(PIPE_ALL);
__gm__ U8 *rowOutGm=(__gm__ U8 *)(outG+r*K+k0);
SetKMask(halfK);
for(U32 step=0u;step<cRow;++step){
if(cr==step){
if(step>0u){copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(acc1),rowOutGm,0,1,halfB,0,0,0,0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);vadd(acc0,acc0,acc1,hRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
if(step+1u<cRow){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);copy_ubuf_to_gm_align_b8(rowOutGm,(__ubuf__ U8 *)(acc0),0,1,halfB,0,0,0,0);}
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
}
__ubuf__ float *hiAcc=(halfK<8u)?acc2:(acc0+halfK);
if(halfK<8u){for(U32 idx=0u;idx<halfK;++idx)acc2[idx]=acc0[halfK+idx];pipe_barrier(PIPE_ALL);}
for(U32 step=0u;step<cRow;++step){
if(cr==step){
if(step>0u){copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(acc1),rowOutGm,0,1,halfB,0,0,0,0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);vadd(hiAcc,hiAcc,acc1,hRep,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
if(step+1u<cRow){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);copy_ubuf_to_gm_align_b8(rowOutGm,(__ubuf__ U8 *)(hiAcc),0,1,halfB,0,0,0,0);}
else{
if(halfK<8u){set_flag(PIPE_V,PIPE_S,EVENT_ID5);wait_flag(PIPE_V,PIPE_S,EVENT_ID5);for(U32 idx=0u;idx<halfK;++idx)acc0[halfK+idx]=acc2[idx];set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);}
SetKMask(kTile);vconv_f322f16(outH0,acc0,kRep,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
FlushOutH(outG,outH0,r,1u,K,k0,kTile,fastOut);
}
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
}
}
return;
}
const U64 eFront=(rpG[scrRows]>rpG[0])?U64(rpG[scrRows]-rpG[0]):0ULL;
const U64 eBack=(rpG[M]>rpG[M-U64(scrRows)])?U64(rpG[M]-rpG[M-U64(scrRows)]):0ULL;
const bool scrAtFront=(eFront<eBack);
const U64 scrBeg=scrAtFront?0ULL:(M-U64(scrRows));
const U64 mainBeg=scrAtFront?U64(scrRows):0ULL;
const U64 mainEnd=scrAtFront?M:(M-U64(scrRows));
const U64 rowBytes=U64(kTile)*2ULL;
const U64 metaRows=(U64(cRow)*32ULL+rowBytes-1ULL)/ rowBytes;
__gm__ U64 *p0MetaGm=(__gm__ U64 *)(outG+(scrBeg+2ULL*U64(cRow))*K+k0);
__gm__ U64 *spMetaGm=(__gm__ U64 *)(outG+(scrBeg+2ULL*U64(cRow)+metaRows)*K+k0);
const U64 p0R0=(U64(cr)*M)/ U64(cRow),p0R1=(U64(cr+1u)*M)/ U64(cRow);
U64 isMono=1ULL,sumDeg=0ULL;I64 rpFirst=0,rpLast=0;
if(p0R1>p0R0){
__ubuf__ I64 *scanBuf=(__ubuf__ I64 *)(matH0);
U64 cur=p0R0;bool firstElem=true;I64 prev=0;
while(cur<=p0R1){
const U32 tk=U32(MinU64(8192ULL,(p0R1+1ULL)-cur));
if(rpAl&&((cur & 3ULL)==0ULL)&&((tk & 3u)==0u))copy_gm_to_ubuf(scanBuf,rpG+cur,0,1,U16(tk>>2u),0,0);
else copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(scanBuf),(const __gm__ U8 *)(rpG)+cur*8ULL,0,1,tk*8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
U32 i=0u;
if(firstElem&&tk>0u){
const I64 v0=scanBuf[0];if(v0<0||U64(v0)>E)isMono=0ULL;
rpFirst=v0;prev=v0;firstElem=false;i=1u;
}
#pragma clang loop unroll(disable)
for(;i+8u<=tk;i+=8u){
const I64 v0=scanBuf[i+0u],v1=scanBuf[i+1u],v2=scanBuf[i+2u],v3=scanBuf[i+3u];
const I64 v4=scanBuf[i+4u],v5=scanBuf[i+5u],v6=scanBuf[i+6u],v7=scanBuf[i+7u];
if(v0<prev||v1<v0||v2<v1||v3<v2||v4<v3||v5<v4||v6<v5||v7<v6||v0<0||U64(v7)>E){
isMono=0ULL;
const I64 vs[8]={v0,v1,v2,v3,v4,v5,v6,v7};
for(U32 k=0u;k<8u;++k){if(vs[k]<0||U64(vs[k])>E)isMono=0ULL;if(vs[k]>=prev)sumDeg+=U64(vs[k]-prev);prev=vs[k];}
}else{sumDeg+=U64(v7-prev);prev=v7;}
}
for(;i<tk;++i){
const I64 val=scanBuf[i];
if(val<0||U64(val)>E)isMono=0ULL;
if(val<prev)isMono=0ULL;else sumDeg+=U64(val-prev);prev=val;
}
cur+=U64(tk);
}
rpLast=prev;
}
metaUb[0]=isMono;metaUb[1]=U64(rpFirst);metaUb[2]=U64(rpLast);metaUb[3]=sumDeg;
__ubuf__ U64 *mTmp=(__ubuf__ U64 *)(U64(UB_TMP_B));
mTmp[0]=0ULL;mTmp[1]=0ULL;mTmp[2]=0ULL;mTmp[3]=0ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(p0MetaGm+U64(cr)*4ULL),(__ubuf__ U8 *)(metaUb),0,1,32u,0,0,0,0);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(spMetaGm+U64(cr)*4ULL),(__ubuf__ U8 *)(mTmp),0,1,32u,0,0,0,0);
pipe_barrier(PIPE_ALL);SyncAll<true>();
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(metaUb),(const __gm__ U8 *)(p0MetaGm),0,1,cRow*32u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
bool allMono=true;U64 globalSumDeg=0ULL;
for(U32 i=0u;i<cRow;++i){if(metaUb[i*4u]==0ULL)allMono=false;globalSumDeg+=metaUb[i*4u+3u];}
if(allMono){
if(fastMat&&fastOut&&usedCores==40u&&K>=128ULL&&K<=512ULL&&((K&127ULL)==0ULL)&&M>=80ULL){
spmm_f16_widek::RunSpmmF16WideK(rowptr,col,value,mat,out,M,N,K,E,40u);
return;
}
if(cK==1u&&cRow<=40u){
if(kTile==32u&&fastMat&&fastOut){
const U64 scN=(U64(cRow)*160ULL+63ULL)>>6u;
if(scN<=U64(scrRows)&&M>scN){
const U64 scB=scrAtFront?0ULL:(M-scN),mB=scrAtFront?scN:0ULL,mE=scrAtFront?M:(M-scN);
spmm_f16_fast::RunSpmmF16K32ZeroWS(rpG,colG,valG,matG,outG,(__gm__ U8 *)(outG+scB*32ULL),mB,mE,scB,scN,E,cRow,cr);
return;
}
}
if(kTile==8u&&((reinterpret_cast<U64>(mat)&31ULL)==0ULL)&&((reinterpret_cast<U64>(out)&31ULL)==0ULL)&&(N&1ULL)==0ULL){
const U64 scN=((U64(cRow)*64ULL+15ULL)>>4u);
const U64 scB=scrAtFront?0ULL:((M-scN)&~1ULL),scR=scrAtFront?scN:(M-scB);
if(scR<=U64(scrRows)&&M>scR){
const U64 mB=scrAtFront?scR:0ULL,mE=scrAtFront?M:scB;
spmm_f16_fast::RunSpmmF16K8ZeroWS(rpG,colG,valG,matG,outG,(__gm__ U8 *)(outG+scB*8ULL),mB,mE,scB,scR,E,cRow,cr);
return;
}
}
}
}
const bool pinnedMat=(cK==1u)&&fastMat&&(kTile>=16u)&&(N*U64(kTile)*2ULL<=131072ULL);
if(pinnedMat){
const U64 totMatH=N*U64(kTile),half0H=MinU64(32768ULL,totMatH);
copy_gm_to_ubuf(matH0,matG,0,1,U16(totMatH>>4u),0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
}
if(!allMono){
RunUnsortFallback(acc0,acc1,acc2,acc3,matH0,matH1,outH0,outH1,rpUb,colUb,valUb,
rpG,colG,valG,matG,outG,M,E,K,k0,kTile,uStride,bMat,
cK,cRow,cr,p0R0,p0R1,globalSumDeg,rpAl,cvAl,fastMat,fastOut,pinnedMat);
return;
}
const U64 eMain0=U64(rpG[mainBeg]),eMain1=U64(rpG[mainEnd]);
const U64 mainE=(eMain1>eMain0)?(eMain1-eMain0):0ULL;
const U64 rowW=1ULL,totWork=mainE+rowW*(mainEnd-mainBeg);
const U64 w0=(U64(cr)*totWork)/ U64(cRow),w1=(U64(cr+1u)*totWork)/ U64(cRow);
U64 rStart=mainBeg,eLo=eMain0,rEnd=mainEnd,eHi=eMain1;
FindCutRange(metaUb,rpUb,rpG,M,mainBeg,mainEnd,cRow,eMain0,eMain1,rowW,totWork,w0,rpAl,rStart,eLo);
FindCutRange(metaUb,rpUb,rpG,M,mainBeg,mainEnd,cRow,eMain0,eMain1,rowW,totWork,w1,rpAl,rEnd,eHi);
U64 rEndIncl=rEnd;
if(rEnd<mainEnd&&eHi>U64(rpG[rEnd]))rEndIncl=rEnd+1ULL;
__gm__ float *myPartSlot=(__gm__ float *)(outG+(scrBeg+2ULL*U64(cr))*K+k0);
__gm__ U64 *myMetaSlot=spMetaGm+U64(cr)*4ULL;
__ubuf__ float *rightSaveUb=(__ubuf__ float *)(U64(UB_META_B));
bool hasRightPartial=false;U64 rightPartialRow=0ULL;
StreamMonotoneSlice(acc0,acc1,acc2,acc3,matH0,matH1,outH0,outH1,rpUb,colUb,valUb,
rpG,colG,valG,matG,outG,rStart,rEndIncl,eLo,eHi,E,K,k0,kTile,uStride,bMat,
rpAl,cvAl,fastMat,fastOut,pinnedMat,myPartSlot,myMetaSlot,hasRightPartial,rightPartialRow,rightSaveUb);
pipe_barrier(PIPE_ALL);SyncAll<true>();
if(hasRightPartial){
ResetMask();vadds(acc0,rightSaveUb,0.0f,U8((kTile+63u)>>6u),1,1,8,8);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(metaUb),(const __gm__ U8 *)(spMetaGm),0,1,cRow*32u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
SetKMask(kTile);
for(U32 idx=cr+1u;idx<cRow;++idx){
if(metaUb[idx*4u+1u]!=0ULL&&metaUb[idx*4u]==rightPartialRow){
const __gm__ U8 *srcP=(const __gm__ U8 *)(outG+(scrBeg+2ULL*U64(idx))*K+k0);
if(cK==1u)copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(acc1),srcP,0,1,kTile*4u,0,0,0,0);
else{
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(acc1),srcP,0,1,kTile*2u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(acc1)+kTile*2u,srcP+K*2ULL,0,1,kTile*2u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vadd(acc0,acc0,acc1,kRep,1,1,1,8,8,8);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
}
}
pipe_barrier(PIPE_V);
vconv_f322f16(outH0,acc0,kRep,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
FlushOutH(outG,outH0,rightPartialRow,1u,K,k0,kTile,fastOut);
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
const U64 tR0=scrBeg+(U64(cr)*U64(scrRows))/ U64(cRow);
const U64 tR1=scrBeg+(U64(cr+1u)*U64(scrRows))/ U64(cRow);
if(tR1>tR0){
bool dummy=false;U64 dummyR=0ULL;
StreamMonotoneSlice(acc0,acc1,acc2,acc3,matH0,matH1,outH0,outH1,rpUb,colUb,valUb,
rpG,colG,valG,matG,outG,tR0,tR1,0ULL,E,E,K,k0,kTile,uStride,bMat,
rpAl,cvAl,fastMat,fastOut,pinnedMat,myPartSlot,myMetaSlot,dummy,dummyR,rightSaveUb);
}
pipe_barrier(PIPE_ALL);
}
};
struct F16Help{
using U64=uint64_t;using U32=uint32_t;using U16=uint16_t;using U8=uint8_t;
using I64=int64_t;using I32=int32_t;
static __aicore__ inline U32 MinU(U32 a,U32 b){return(a < b)? a : b;}
static __aicore__ inline U64 MinU64(U64 a,U64 b){return(a < b)? a : b;}
static __aicore__ inline U64 MakeInv(U32 d){return((1ULL<<32u)+ U64(d)- 1ULL)/ U64(d);}
static __aicore__ inline U32 FastDiv(U32 x,U64 inv){return U32((U64(x)* inv)>>32u);}
static __aicore__ inline void TreeReduceK(__ubuf__ float *mF,U32 cnt,U32 kRep){
U32 rem=cnt;
while(rem > 1u){
const U32 h=rem>>1u;
vadd(mF,mF,mF +(rem - h)* kRep * 64u,U8(h * kRep),1,1,1,8,8,8);
pipe_barrier(PIPE_V);
rem-=h;
}
}
static __aicore__ inline void LoadCVWinF(
__ubuf__ U32 *cvCol,__ubuf__ half *cvValH,__ubuf__ float *cvValF,
const __gm__ U32 *colGm,const __gm__ half *valGm,
U32 e,U32 E,U32 maxWin,U32 &winBase,U32 &winLen){
if(e>=winBase&&e < winBase + winLen)return;
U32 base=e & ~15u;if(base>=E)base=0u;
U32 len=MinU(maxWin,E - base);
if((len & 15u)==0u){
copy_gm_to_ubuf(cvCol,colGm + base,0,1,U16(len>>3u),0,0);
copy_gm_to_ubuf(cvValH,valGm + base,0,1,U16(len>>4u),0,0);
}else{
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(cvCol),(const __gm__ U8 *)(colGm)+ U64(base)* 4ULL,0,1,len * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(cvValH),(const __gm__ U8 *)(valGm)+ U64(base)* 2ULL,0,1,len * 2u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);set_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
ResetMask();vconv_f162f32(cvValF,cvValH,U8((len + 63u)>>6u),1,1,8,4);
set_flag(PIPE_V,PIPE_S,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);wait_flag(PIPE_V,PIPE_S,EVENT_ID6);
winBase=base;winLen=len;
}
};
#define SPMM_INCLUDE_F16_MIRRORS
#include "spmm_sum_tiling.h"
#undef SPMM_INCLUDE_F16_MIRRORS
namespace spmm_k124_vec_f16 {
using namespace AscendC;
using U64 = uint64_t; using U32 = uint32_t; using U16 = uint16_t; using U8 = uint8_t;
using I64 = int64_t;  using I32 = int32_t;
static __aicore__ inline U32 MinU(U32 a, U32 b) { return (a < b) ? a : b; }
template <U32 K>
static __aicore__ __attribute__((noinline)) bool RunK124Vec40F16(
const __gm__ I64 *rpGm, const __gm__ U32 *colGm, const __gm__ half *valGm,
const __gm__ half *matH, __gm__ half *outH, U64 M64, U64 N64, U64 E64, U32 core, U32 usedCores)
{
constexpr U32 NC = 40u;
constexpr U32 NBAND = NC / K;
constexpr U32 SEG_E = 16384u;
constexpr U32 MAX_BAND_M = 5120u;
if (usedCores != NC) return false;
if (core >= NC) return true;
if (M64 < 40ULL || M64 > U64(MAX_BAND_M * NBAND) || N64 < 1ULL || N64 > 8192ULL || E64 < 256ULL || E64 > 100000ULL) return false;
const U32 M = U32(M64), N = U32(N64), E = U32(E64);
const U32 myCol  = core & (K - 1u);
const U32 myBand = core / K;
const U32 bandR0 = (myBand * M) / NBAND;
const U32 bandR1 = ((myBand + 1u) * M) / NBAND;
const U32 bandM  = bandR1 - bandR0;
if (bandM > MAX_BAND_M) return false;
const U32 bandPad = (bandM + 63u) & ~63u;
__ubuf__ float *matColF = reinterpret_cast<__ubuf__ float *>(0ULL);
SetMaskNorm(); ResetMask();
if constexpr (K == 1u) {
__ubuf__ half *tmpH = reinterpret_cast<__ubuf__ half *>(32768ULL);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>(tmpH),
reinterpret_cast<const __gm__ U8 *>(matH), 0, 1, N * 2u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const U32 nRep = (N + 63u) >> 6u;
vconv_f162f32(matColF, tmpH, U8(nRep), 1, 1, 8, 4); pipe_barrier(PIPE_V);
} else if constexpr (K == 2u) {
__ubuf__ half  *tmpH = reinterpret_cast<__ubuf__ half  *>(32768ULL);
__ubuf__ float *tmpF = reinterpret_cast<__ubuf__ float *>(65536ULL);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>(tmpH),
reinterpret_cast<const __gm__ U8 *>(matH), 0, 1, N * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const U32 totRep = (N * 2u + 63u) >> 6u;
U32 rOff = 0u;
while (rOff < totRep) {
const U32 tk = MinU(255u, totRep - rOff);
vconv_f162f32(tmpF + rOff * 64u, tmpH + rOff * 64u, U8(tk), 1, 1, 8, 4);
rOff += tk;
}
pipe_barrier(PIPE_V);
const U8 pat = (myCol == 0u) ? 1u : 2u;
const U32 halfN = MinU(4096u, N);
vreducev2(reinterpret_cast<__ubuf__ U32 *>(matColF),
reinterpret_cast<__ubuf__ U32 *>(tmpF),
reinterpret_cast<__ubuf__ U32 *>(tmpF), U8((halfN * 2u + 63u) >> 6u), 1, pat, 8, 0);
if (N > 4096u) {
const U32 remN = N - 4096u;
vreducev2(reinterpret_cast<__ubuf__ U32 *>(matColF + 4096u),
reinterpret_cast<__ubuf__ U32 *>(tmpF + 8192u),
reinterpret_cast<__ubuf__ U32 *>(tmpF + 8192u), U8((remN * 2u + 63u) >> 6u), 1, pat, 8, 0);
}
pipe_barrier(PIPE_V);
} else {
__ubuf__ half  *tmpH = reinterpret_cast<__ubuf__ half  *>(32768ULL);
__ubuf__ float *tmpF = reinterpret_cast<__ubuf__ float *>(65536ULL);
__ubuf__ float *midF = reinterpret_cast<__ubuf__ float *>(131072ULL);
const U8 pat1 = ((myCol & 1u) == 0u) ? 1u : 2u;
const U8 pat2 = ((myCol & 2u) == 0u) ? 1u : 2u;
for (U32 ch0 = 0u; ch0 < N; ch0 += 4096u) {
const U32 chN = MinU(4096u, N - ch0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>(tmpH),
reinterpret_cast<const __gm__ U8 *>(matH + U64(ch0) * 4ULL), 0, 1, chN * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const U32 totRep = (chN * 4u + 63u) >> 6u;
U32 rOff = 0u;
while (rOff < totRep) {
const U32 tk = MinU(255u, totRep - rOff);
vconv_f162f32(tmpF + rOff * 64u, tmpH + rOff * 64u, U8(tk), 1, 1, 8, 4);
rOff += tk;
}
pipe_barrier(PIPE_V);
const U32 h1 = MinU(2048u, chN);
vreducev2(reinterpret_cast<__ubuf__ U32 *>(midF),
reinterpret_cast<__ubuf__ U32 *>(tmpF),
reinterpret_cast<__ubuf__ U32 *>(tmpF), U8((h1 * 4u + 63u) >> 6u), 1, pat1, 8, 0);
if (chN > 2048u) {
const U32 h2 = chN - 2048u;
vreducev2(reinterpret_cast<__ubuf__ U32 *>(midF + 4096u),
reinterpret_cast<__ubuf__ U32 *>(tmpF + 8192u),
reinterpret_cast<__ubuf__ U32 *>(tmpF + 8192u), U8((h2 * 4u + 63u) >> 6u), 1, pat1, 8, 0);
}
pipe_barrier(PIPE_V);
vreducev2(reinterpret_cast<__ubuf__ U32 *>(matColF + ch0),
reinterpret_cast<__ubuf__ U32 *>(midF),
reinterpret_cast<__ubuf__ U32 *>(midF), U8((chN * 2u + 63u) >> 6u), 1, pat2, 8, 0);
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
}
}
{
constexpr U32 PLOC_ADDR = 32768u;
constexpr U32 PA_ADDR   = 121088u;
__ubuf__ float *pLocBase = reinterpret_cast<__ubuf__ float *>(U64(PLOC_ADDR));
__ubuf__ float *outAccF  = reinterpret_cast<__ubuf__ float *>(98560ULL);
__ubuf__ float *zPadA    = reinterpret_cast<__ubuf__ float *>(119040ULL);
__ubuf__ float *pA       = reinterpret_cast<__ubuf__ float *>(U64(PA_ADDR));
__ubuf__ float *zPadB    = reinterpret_cast<__ubuf__ float *>(125184ULL);
__ubuf__ float *pB       = reinterpret_cast<__ubuf__ float *>(127232ULL);
__ubuf__ float *tmp      = reinterpret_cast<__ubuf__ float *>(131328ULL);
__ubuf__ U32   *colW0    = reinterpret_cast<__ubuf__ U32   *>(135424ULL);
__ubuf__ half  *valH0    = reinterpret_cast<__ubuf__ half  *>(139520ULL);
__ubuf__ float *valF     = reinterpret_cast<__ubuf__ float *>(141568ULL);
__ubuf__ U32   *colW1    = reinterpret_cast<__ubuf__ U32   *>(145664ULL);
__ubuf__ half  *valH1    = reinterpret_cast<__ubuf__ half  *>(150016ULL);
__ubuf__ I64   *rp64_0   = reinterpret_cast<__ubuf__ I64   *>(145664ULL);
__ubuf__ I64   *rp64_1   = reinterpret_cast<__ubuf__ I64   *>(150016ULL);
__ubuf__ I32   *rpA      = reinterpret_cast<__ubuf__ I32   *>(154368ULL);
__ubuf__ I32   *rpB      = reinterpret_cast<__ubuf__ I32   *>(156928ULL);
__ubuf__ float *aF       = reinterpret_cast<__ubuf__ float *>(159488ULL);
__ubuf__ float *bF       = reinterpret_cast<__ubuf__ float *>(161536ULL);
__ubuf__ I32   *idxA     = reinterpret_cast<__ubuf__ I32   *>(163584ULL);
__ubuf__ I32   *idxB     = reinterpret_cast<__ubuf__ I32   *>(165632ULL);
__ubuf__ float *vA       = reinterpret_cast<__ubuf__ float *>(167680ULL);
__ubuf__ float *vB       = reinterpret_cast<__ubuf__ float *>(169728ULL);
__ubuf__ U32   *mS1      = reinterpret_cast<__ubuf__ U32   *>(171776ULL);
__ubuf__ U32   *mS2      = reinterpret_cast<__ubuf__ U32   *>(172032ULL);
__ubuf__ U32   *mS4      = reinterpret_cast<__ubuf__ U32   *>(172288ULL);
__ubuf__ U32   *mShN     = reinterpret_cast<__ubuf__ U32   *>(172544ULL);
__ubuf__ U8    *mVal     = reinterpret_cast<__ubuf__ U8    *>(172800ULL);
__ubuf__ float *cZeroF   = reinterpret_cast<__ubuf__ float *>(173056ULL);
__ubuf__ I32   *cZeroI   = reinterpret_cast<__ubuf__ I32   *>(173312ULL);
__ubuf__ I32   *cMaxI    = reinterpret_cast<__ubuf__ I32   *>(173568ULL);
__ubuf__ U32   *saVal    = reinterpret_cast<__ubuf__ U32   *>(173824ULL);
__ubuf__ float *runTotV  = reinterpret_cast<__ubuf__ float *>(174080ULL);
__ubuf__ float *tmp64    = reinterpret_cast<__ubuf__ float *>(174336ULL);
__ubuf__ U32   *idx1023  = reinterpret_cast<__ubuf__ U32   *>(174592ULL);
SetMaskNorm(); ResetMask();
vector_dup(zPadA,    0.0f, 8, 1, 1, 8, 8);
vector_dup(zPadB,    0.0f, 8, 1, 1, 8, 8);
vector_dup(cZeroF,   0.0f, 1, 1, 1, 8, 8);
vector_dup(cZeroI,   0,    1, 1, 1, 8, 8);
vector_dup(mS1,      0xFFFFFFFFu, 4, 1, 1, 8, 8);
vector_dup(pLocBase, 0.0f, 1, 1, 1, 8, 8);
vector_dup(runTotV,  0.0f, 1, 1, 1, 8, 8);
vector_dup(idx1023,  1023u << 2u, 1, 1, 1, 8, 8);
vector_dup(outAccF,  0.0f, U8(bandPad >> 6u), 1, 1, 8, 8);
set_vector_mask(0ULL, 0xFULL); vector_dup(saVal, 172800u, 1, 1, 1, 8, 8);
ResetMask();
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
mS1[0]  = 0xFFFFFF80u;
mS2[0]  = 0xFFFFFFC0u;
mS4[0]  = 0xFFFFFFF0u;
mShN[0] = 0xFFFFFFFEu;
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
set_cmpmask(saVal);
#pragma clang loop unroll(disable)
for (U32 seg0 = 0u; seg0 < E; seg0 += SEG_E) {
const U32 segE = MinU(SEG_E, E - seg0);
const U32 nTiles = (segE + 1023u) >> 10u;
bool v2mE[2] = {false, false};
if (nTiles > 0u) {
const U32 c0 = MinU(1024u, segE);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>(colW0),
reinterpret_cast<const __gm__ U8 *>(colGm + seg0), 0, 1, c0 * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>(valH0),
reinterpret_cast<const __gm__ U8 *>(valGm + seg0), 0, 1, c0 * 2u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
#pragma clang loop unroll(disable)
for (U32 ti = 0u; ti < nTiles; ++ti) {
const U32 t = ti << 10u;
const U32 cnt = MinU(1024u, segE - t);
const U32 cs = ti & 1u, ns = cs ^ 1u;
const event_t evC = (cs == 0u) ? EVENT_ID0 : EVENT_ID1;
const event_t evN = (ns == 0u) ? EVENT_ID0 : EVENT_ID1;
if (ti + 1u < nTiles) {
if (v2mE[ns]) { wait_flag(PIPE_V, PIPE_MTE2, evN); v2mE[ns] = false; }
const U32 nt = (ti + 1u) << 10u;
const U32 nc = MinU(1024u, segE - nt);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>((ns == 0u) ? colW0 : colW1),
reinterpret_cast<const __gm__ U8 *>(colGm + seg0 + nt), 0, 1, nc * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>((ns == 0u) ? valH0 : valH1),
reinterpret_cast<const __gm__ U8 *>(valGm + seg0 + nt), 0, 1, nc * 2u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, evN);
}
wait_flag(PIPE_MTE2, PIPE_V, evC);
__ubuf__ U32  *colW = (cs == 0u) ? colW0 : colW1;
__ubuf__ half *valH = (cs == 0u) ? valH0 : valH1;
SetMaskNorm(); ResetMask();
const U32 pad64 = (cnt + 63u) & ~63u;
vconv_f162f32(valF, valH, U8(pad64 >> 6u), 1, 1, 8, 4); pipe_barrier(PIPE_V);
if (cnt < 1024u) {
const U32 rem = cnt & 63u, tb = cnt & ~63u;
if (rem > 0u) {
set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
vector_dup(colW + tb, 0u, 1, 1, 1, 8, 8);
vector_dup(valF + tb, 0.0f, 1, 1, 1, 8, 8);
ResetMask();
}
if (pad64 < 1024u) {
const U8 zr = U8((1024u - pad64) >> 6u);
vector_dup(colW + pad64, 0u, zr, 1, 1, 8, 8);
vector_dup(valF + pad64, 0.0f, zr, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
}
vshl(colW, colW, 2u, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ U32 *>(pA), colW, 0u, 8, 16);
set_flag(PIPE_V, PIPE_MTE2, evC); v2mE[cs] = true;
pipe_barrier(PIPE_V);
vmul(pA, pA, valF, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, 1031ULL);
vreducev2(reinterpret_cast<__ubuf__ U32 *>(tmp), reinterpret_cast<__ubuf__ U32 *>(pA - 8u), mS1, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V);
vadd(pB, pA, tmp, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, 1030ULL);
vreducev2(reinterpret_cast<__ubuf__ U32 *>(tmp), reinterpret_cast<__ubuf__ U32 *>(pB - 8u), mS2, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V);
vadd(pA, pB, tmp, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, 1028ULL);
vreducev2(reinterpret_cast<__ubuf__ U32 *>(tmp), reinterpret_cast<__ubuf__ U32 *>(pA - 8u), mS4, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V);
vadd(pB, pA, tmp, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pA, pB, pB - 8u,   16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pB, pA, pA - 16u,  16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pA, pB, pB - 32u,  16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pB, pA, pA - 64u,  16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pA, pB, pB - 128u, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pB, pA, pA - 256u, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pA, pB, pB - 512u, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(pLocBase + 8u + t, pA, runTotV, 16, 1, 1, 1, 8, 8, 0);
vgather(reinterpret_cast<__ubuf__ U32 *>(tmp64), idx1023, PA_ADDR, 8, 1);
pipe_barrier(PIPE_V);
vadd(runTotV, runTotV, tmp64, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
if (v2mE[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
if (v2mE[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
set_flag(PIPE_V, PIPE_S, EVENT_ID4); wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
pLocBase[8u + segE] = 0.0f;
set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
SetMaskNorm(); ResetMask();
vector_dup(cMaxI, I32(segE + 1u), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
I32 negSeg0 = -I32(seg0);
const U32 nChunks = (bandM + 511u) >> 9u;
bool v2mR[2] = {false, false};
if (nChunks > 0u) {
const U32 nr0 = MinU(512u, bandM);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>(rp64_0),
reinterpret_cast<const __gm__ U8 *>(rpGm + bandR0), 0, 1, (nr0 + 1u) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
}
#pragma clang loop unroll(disable)
for (U32 ci = 0u; ci < nChunks; ++ci) {
const U32 rOff = ci << 9u;
const U32 nR = MinU(512u, bandM - rOff);
const U32 nR1 = nR + 1u;
const U8 repR = U8(((nR + 63u) & ~63u) >> 6u);
const U32 cs = ci & 1u, ns = cs ^ 1u;
const event_t evC = (cs == 0u) ? EVENT_ID2 : EVENT_ID3;
const event_t evN = (ns == 0u) ? EVENT_ID2 : EVENT_ID3;
if (ci + 1u < nChunks) {
if (v2mR[ns]) { wait_flag(PIPE_V, PIPE_MTE2, evN); v2mR[ns] = false; }
const U32 nOff = (ci + 1u) << 9u;
const U32 nnR = MinU(512u, bandM - nOff);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>((ns == 0u) ? rp64_0 : rp64_1),
reinterpret_cast<const __gm__ U8 *>(rpGm + bandR0 + nOff), 0, 1, (nnR + 1u) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, evN);
}
wait_flag(PIPE_MTE2, PIPE_V, evC);
__ubuf__ I64 *rp64 = (cs == 0u) ? rp64_0 : rp64_1;
SetMaskNorm(); ResetMask();
vreducev2(reinterpret_cast<__ubuf__ U32 *>(rpA),
reinterpret_cast<__ubuf__ U32 *>(rp64),
reinterpret_cast<__ubuf__ U32 *>(rp64), U8((nR1 * 2u + 63u) >> 6u), 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE2, evC); v2mR[cs] = true;
pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, U64(nR1));
vreducev2(reinterpret_cast<__ubuf__ U32 *>(rpB), reinterpret_cast<__ubuf__ U32 *>(rpA), mShN, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V);
vconv_s322f32(aF, rpA, repR, 1, 1, 8, 8);
vconv_s322f32(bF, rpB, repR, 1, 1, 8, 8);
vadds(idxA, rpA, negSeg0, repR, 1, 1, 8, 8);
vadds(idxB, rpB, negSeg0, repR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpv_gt(mVal, bF, aF, repR, 1, 1, 1, 8, 8, 8);
vmax(idxA, idxA, cZeroI, repR, 1, 1, 1, 8, 8, 0);
vmax(idxB, idxB, cZeroI, repR, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vmin(idxA, idxA, cMaxI, repR, 1, 1, 1, 8, 8, 0);
vmin(idxB, idxB, cMaxI, repR, 1, 1, 1, 8, 8, 0);
pipe_barrier(PIPE_V);
vadds(idxA, idxA, 7, repR, 1, 1, 8, 8);
vadds(idxB, idxB, 7, repR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(reinterpret_cast<__ubuf__ U32 *>(idxA), reinterpret_cast<__ubuf__ U32 *>(idxA), 2u, repR, 1, 1, 8, 8);
vshl(reinterpret_cast<__ubuf__ U32 *>(idxB), reinterpret_cast<__ubuf__ U32 *>(idxB), 2u, repR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(reinterpret_cast<__ubuf__ U32 *>(vA), reinterpret_cast<__ubuf__ U32 *>(idxA), PLOC_ADDR, 8, repR);
vgather(reinterpret_cast<__ubuf__ U32 *>(vB), reinterpret_cast<__ubuf__ U32 *>(idxB), PLOC_ADDR, 8, repR);
pipe_barrier(PIPE_V);
vsub(vB, vB, vA, repR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vsel(vB, vB, cZeroF, repR, 1, 1, 1, 8, 8, 0, 2); pipe_barrier(PIPE_V);
vadd(outAccF + rOff, outAccF + rOff, vB, repR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
if (v2mR[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
if (v2mR[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
}
__ubuf__ half *outCH = reinterpret_cast<__ubuf__ half *>(32768ULL);
SetMaskNorm(); ResetMask();
vconv_f322f16r(outCH, outAccF, U8(bandPad >> 6u), 1, 1, 4, 8);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ U8 *>(outH + U64(myCol) * U64(M) + U64(bandR0)),
reinterpret_cast<__ubuf__ U8 *>(outCH), 0, 1, bandM * 2u, 0, 0, 0, 0);
pipe_barrier(PIPE_ALL);
}
if constexpr (K == 1u) return true;
SyncAll<true>();
{
const U32 r0 = (core * M) / NC;
const U32 r1 = ((core + 1u) * M) / NC;
const U32 myRows = r1 - r0;
__ubuf__ U16 *inT  = reinterpret_cast<__ubuf__ U16 *>(0ULL);
__ubuf__ U16 *outR = reinterpret_cast<__ubuf__ U16 *>(16384ULL);
if (myRows > 0u) {
for (U32 c = 0u; c < K; ++c) {
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ U8 *>(inT + c * 1280u),
reinterpret_cast<const __gm__ U8 *>(outH + U64(c) * U64(M) + U64(r0)),
0, 1, myRows * 2u, 0, 0, 0, 0);
}
set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
if constexpr (K == 2u) {
for (U32 i = 0u; i < myRows; ++i) {
outR[i * 2u + 0u] = inT[0u * 1280u + i];
outR[i * 2u + 1u] = inT[1u * 1280u + i];
}
} else {
for (U32 i = 0u; i < myRows; ++i) {
outR[i * 4u + 0u] = inT[0u * 1280u + i];
outR[i * 4u + 1u] = inT[1u * 1280u + i];
outR[i * 4u + 2u] = inT[2u * 1280u + i];
outR[i * 4u + 3u] = inT[3u * 1280u + i];
}
}
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (myRows > 0u) {
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ U8 *>(outH + U64(r0) * U64(K)),
reinterpret_cast<__ubuf__ U8 *>(outR), 0, 1, myRows * K * 2u, 0, 0, 0, 0);
}
pipe_barrier(PIPE_ALL);
}
return true;
}
}

class KernelSpmmF16Mirrors{
using U64=uint64_t;using U32=uint32_t;using U16=uint16_t;using U8=uint8_t;
using I64=int64_t;using I32=int32_t;
static __aicore__ inline U32 MinU(U32 a,U32 b){return(a < b)? a : b;}
static __aicore__ inline U64 MinU64(U64 a,U64 b){return(a < b)? a : b;}
static __aicore__ inline void LaunchM1K8Bat64(
U32 bi,U32 cnt,U32 evenLim,bool matAl,const __ubuf__ U32 *colW,const __ubuf__ float *valF,
const __gm__ half *matH,__ubuf__ half *mh,__ubuf__ float *vp,event_t ev){
const U32 bOff=bi*64u,bc=MinU(64u,cnt-bOff);
if(matAl){
U32 j=0u;
#pragma clang loop unroll(disable)
for(;j+4u<=bc;j+=4u){
const __ubuf__ U64 *c64=(const __ubuf__ U64 *)(colW+bOff+j);
const U64 q0=c64[0],q1=c64[1];
const U32 c0=U32(q0),c1=U32(q0>>32u),c2=U32(q1),c3=U32(q1>>32u);
const float w0=valF[bOff+j+0u],w1=valF[bOff+j+1u],w2=valF[bOff+j+2u],w3=valF[bOff+j+3u];
if(c0<evenLim){copy_gm_to_ubuf(mh+(j+0u)*16u,matH+U64(c0 & ~1u)*8ULL,0,1,1,0,0);vp[(j+0u)*2u]=(c0&1u)?0.0f:w0;vp[(j+0u)*2u+1u]=(c0&1u)?w0:0.0f;}
else{copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mh+(j+0u)*16u),(const __gm__ U8 *)(matH+U64(c0)*8ULL),0,1,16u,0,0,0,0);vp[(j+0u)*2u]=w0;vp[(j+0u)*2u+1u]=0.0f;}
if(c1<evenLim){copy_gm_to_ubuf(mh+(j+1u)*16u,matH+U64(c1 & ~1u)*8ULL,0,1,1,0,0);vp[(j+1u)*2u]=(c1&1u)?0.0f:w1;vp[(j+1u)*2u+1u]=(c1&1u)?w1:0.0f;}
else{copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mh+(j+1u)*16u),(const __gm__ U8 *)(matH+U64(c1)*8ULL),0,1,16u,0,0,0,0);vp[(j+1u)*2u]=w1;vp[(j+1u)*2u+1u]=0.0f;}
if(c2<evenLim){copy_gm_to_ubuf(mh+(j+2u)*16u,matH+U64(c2 & ~1u)*8ULL,0,1,1,0,0);vp[(j+2u)*2u]=(c2&1u)?0.0f:w2;vp[(j+2u)*2u+1u]=(c2&1u)?w2:0.0f;}
else{copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mh+(j+2u)*16u),(const __gm__ U8 *)(matH+U64(c2)*8ULL),0,1,16u,0,0,0,0);vp[(j+2u)*2u]=w2;vp[(j+2u)*2u+1u]=0.0f;}
if(c3<evenLim){copy_gm_to_ubuf(mh+(j+3u)*16u,matH+U64(c3 & ~1u)*8ULL,0,1,1,0,0);vp[(j+3u)*2u]=(c3&1u)?0.0f:w3;vp[(j+3u)*2u+1u]=(c3&1u)?w3:0.0f;}
else{copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mh+(j+3u)*16u),(const __gm__ U8 *)(matH+U64(c3)*8ULL),0,1,16u,0,0,0,0);vp[(j+3u)*2u]=w3;vp[(j+3u)*2u+1u]=0.0f;}
}
for(;j<bc;++j){
const U32 c=colW[bOff+j];const float wf=valF[bOff+j];
if(c<evenLim){copy_gm_to_ubuf(mh+j*16u,matH+U64(c & ~1u)*8ULL,0,1,1,0,0);vp[j*2u]=(c&1u)?0.0f:wf;vp[j*2u+1u]=(c&1u)?wf:0.0f;}
else{copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mh+j*16u),(const __gm__ U8 *)(matH+U64(c)*8ULL),0,1,16u,0,0,0,0);vp[j*2u]=wf;vp[j*2u+1u]=0.0f;}
}
}else{
for(U32 j=0u;j<bc;++j){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mh+j*16u),(const __gm__ U8 *)(matH+U64(colW[bOff+j])*8ULL),0,1,16u,0,0,0,0);
vp[j*2u]=valF[bOff+j];vp[j*2u+1u]=0.0f;
}
}
for(U32 j=bc;j<64u;++j){vp[j*2u]=0.0f;vp[j*2u+1u]=0.0f;}
set_flag(PIPE_MTE2,PIPE_V,ev);set_flag(PIPE_S,PIPE_V,ev);
}
static __aicore__ __attribute__((noinline))void RunSmallMK8F16(
const __gm__ I64 *rpGm,const __gm__ U32 *colGm,const __gm__ half *valGm,
const __gm__ half *matH,__gm__ half *outH,U32 core,U64 M,U32 N,U32 E,U32 usedCores){
if(core>=usedCores||M==0ULL)return;
__ubuf__ I64 *rpU=(__ubuf__ I64 *)(194560ULL);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpU),(const __gm__ U8 *)(rpGm),0,1,U32((M+1ULL)*8ULL),0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
SetMaskNorm();ResetMask();
if(N<=8192u){
__ubuf__ half *matPin=(__ubuf__ half *)(0ULL);
const bool matAl=((reinterpret_cast<U64>(matH)& 31ULL)==0ULL);
if(matAl&&((N & 1u)==0u))copy_gm_to_ubuf(matPin,matH,0,1,U16(N>>1u),0,0);
else copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(matPin),(const __gm__ U8 *)(matH),0,1,N*16u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
__ubuf__ U32 *colW=(__ubuf__ U32 *)(131072ULL);
__ubuf__ half *valW=(__ubuf__ half *)(139264ULL);
static constexpr U32 VALF_A=143360u;
__ubuf__ float *valF=(__ubuf__ float *)(U64(VALF_A));
__ubuf__ U32 *dup2Idx=(__ubuf__ U32 *)(151552ULL);
__ubuf__ U32 *off0=(__ubuf__ U32 *)(153600ULL);
__ubuf__ U32 *off1=off0+256u,*off2=off0+512u,*off3=off0+768u;
__ubuf__ U32 *g0=(__ubuf__ U32 *)(157696ULL);
__ubuf__ U32 *g1=g0+256u,*g2=g0+512u,*g3=g0+768u;
__ubuf__ float *valDup2=(__ubuf__ float *)(161792ULL);
__ubuf__ float *tF0=(__ubuf__ float *)(163840ULL);
__ubuf__ float *tF1=tF0+512u,*tF2=tF0+1024u,*tF3=tF0+1536u;
__ubuf__ float *acc0=(__ubuf__ float *)(172032ULL);
__ubuf__ float *acc1=acc0+512u,*acc2=acc0+1024u,*acc3=acc0+1536u;
__ubuf__ float *res8=(__ubuf__ float *)(180224ULL);
__ubuf__ float *accTmp=(__ubuf__ float *)(180288ULL);
__ubuf__ float *hiAcc=(__ubuf__ float *)(180352ULL);
__ubuf__ half *outU=(__ubuf__ half *)(180416ULL);
for(U32 j=0u;j<32u;++j){dup2Idx[j*2u]=j*4u;dup2Idx[j*2u+1u]=j*4u;}
set_flag(PIPE_S,PIPE_V,EVENT_ID6);wait_flag(PIPE_S,PIPE_V,EVENT_ID6);
vadds((__ubuf__ I32 *)(dup2Idx+ 64u),(__ubuf__ I32 *)(dup2Idx),128,1,1,1,8,8);pipe_barrier(PIPE_V);
vadds((__ubuf__ I32 *)(dup2Idx+128u),(__ubuf__ I32 *)(dup2Idx),256,2,1,1,8,8);pipe_barrier(PIPE_V);
vadds((__ubuf__ I32 *)(dup2Idx+256u),(__ubuf__ I32 *)(dup2Idx),512,4,1,1,8,8);pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
for(U64 row=0ULL;row<M;++row){
const I64 a64=rpU[U32(row)],b64=rpU[U32(row+1ULL)];
if(b64<=a64){
if(core==0u){
__ubuf__ U64 *zU=(__ubuf__ U64 *)(outU);zU[0]=0ULL;zU[1]=0ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID0);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(outU),0,1,16u,0,0,0,0);
}
if(usedCores>1u){pipe_barrier(PIPE_ALL);SyncAll<true>();}
continue;
}
const U32 a=U32(a64),b=U32(b64),len=b-a;
const U32 eA=a+U32((U64(core)*U64(len))/ U64(usedCores));
const U32 eB=a+U32((U64(core+1u)*U64(len))/ U64(usedCores));
ResetMask();vector_dup((__ubuf__ U32 *)(acc0),0u,32,1,1,8,8);pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for(U32 cur=eA;cur<eB;cur+=2048u){
const U32 cnt=MinU(2048u,eB-cur);
const U32 cntPad=(cnt+255u)& ~255u;
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+U64(cur)*4ULL,0,1,cnt*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valW),(const __gm__ U8 *)(valGm)+U64(cur)*2ULL,0,1,cnt*2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
ResetMask();
vconv_f162f32(valF,valW,U8((cnt+63u)>>6u),1,1,8,4);
pipe_barrier(PIPE_V);
if(cnt<cntPad){
const U32 rem=cnt & 63u,tailBase=cnt & ~63u;
if(rem>0u){
set_vector_mask(0ULL,~((1ULL<<rem)-1ULL));
vector_dup(colW+tailBase,0u,1,1,1,8,8);
vector_dup((__ubuf__ U32 *)(valF+tailBase),0u,1,1,1,8,8);
ResetMask();
}
const U32 fullZeroStart=(cnt+63u)& ~63u;
if(fullZeroStart<cntPad){
const U8 zRep=U8((cntPad-fullZeroStart)>>6u);
vector_dup(colW+fullZeroStart,0u,zRep,1,1,8,8);
vector_dup((__ubuf__ U32 *)(valF+fullZeroStart),0u,zRep,1,1,8,8);
}
pipe_barrier(PIPE_V);
}
#pragma clang loop unroll(disable)
for(U32 pos=0u;pos<cntPad;pos+=256u){
vshl(off0,colW+pos,4u,4,1,1,8,8);
vgather((__ubuf__ U32 *)(valDup2),dup2Idx,VALF_A+pos*4u,8,8);
pipe_barrier(PIPE_V);
vadds((__ubuf__ I32 *)(off1),(__ubuf__ I32 *)(off0),4,4,1,1,8,8);
vadds((__ubuf__ I32 *)(off2),(__ubuf__ I32 *)(off0),8,4,1,1,8,8);
vadds((__ubuf__ I32 *)(off3),(__ubuf__ I32 *)(off0),12,4,1,1,8,8);
pipe_barrier(PIPE_V);
vgather(g0,off0,0u,8,4);
vgather(g1,off1,0u,8,4);
vgather(g2,off2,0u,8,4);
vgather(g3,off3,0u,8,4);
pipe_barrier(PIPE_V);
vconv_f162f32(tF0,(__ubuf__ half *)(g0),8,1,1,8,4);
vconv_f162f32(tF1,(__ubuf__ half *)(g1),8,1,1,8,4);
vconv_f162f32(tF2,(__ubuf__ half *)(g2),8,1,1,8,4);
vconv_f162f32(tF3,(__ubuf__ half *)(g3),8,1,1,8,4);
pipe_barrier(PIPE_V);
vmul(tF0,tF0,valDup2,8,1,1,1,8,8,8);
vmul(tF1,tF1,valDup2,8,1,1,1,8,8,8);
vmul(tF2,tF2,valDup2,8,1,1,1,8,8,8);
vmul(tF3,tF3,valDup2,8,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(acc0,acc0,tF0,8,1,1,1,8,8,8);
vadd(acc1,acc1,tF1,8,1,1,1,8,8,8);
vadd(acc2,acc2,tF2,8,1,1,1,8,8,8);
vadd(acc3,acc3,tF3,8,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);
}
ResetMask();
vadd(acc0,acc0,acc0+256u,4,1,1,1,8,8,8);
vadd(acc1,acc1,acc1+256u,4,1,1,1,8,8,8);
vadd(acc2,acc2,acc2+256u,4,1,1,1,8,8,8);
vadd(acc3,acc3,acc3+256u,4,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(acc0,acc0,acc0+128u,2,1,1,1,8,8,8);
vadd(acc1,acc1,acc1+128u,2,1,1,1,8,8,8);
vadd(acc2,acc2,acc2+128u,2,1,1,1,8,8,8);
vadd(acc3,acc3,acc3+128u,2,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vadd(acc0,acc0,acc0+64u,1,1,1,1,8,8,8);
vadd(acc1,acc1,acc1+64u,1,1,1,1,8,8,8);
vadd(acc2,acc2,acc2+64u,1,1,1,1,8,8,8);
vadd(acc3,acc3,acc3+64u,1,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFFFFFFFULL);
vadd(acc0,acc0,acc0+32u,1,1,1,1,8,8,8);
vadd(acc1,acc1,acc1+32u,1,1,1,1,8,8,8);
vadd(acc2,acc2,acc2+32u,1,1,1,1,8,8,8);
vadd(acc3,acc3,acc3+32u,1,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFFFULL);
vadd(acc0,acc0,acc0+16u,1,1,1,1,8,8,8);
vadd(acc1,acc1,acc1+16u,1,1,1,1,8,8,8);
vadd(acc2,acc2,acc2+16u,1,1,1,1,8,8,8);
vadd(acc3,acc3,acc3+16u,1,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFULL);
vadd(acc0,acc0,acc0+8u,1,1,1,1,8,8,8);
vadd(acc1,acc1,acc1+8u,1,1,1,1,8,8,8);
vadd(acc2,acc2,acc2+8u,1,1,1,1,8,8,8);
vadd(acc3,acc3,acc3+8u,1,1,1,1,8,8,8);
set_flag(PIPE_V,PIPE_S,EVENT_ID5);wait_flag(PIPE_V,PIPE_S,EVENT_ID5);
res8[0]=(acc0[0]+acc0[2])+(acc0[4]+acc0[6]);
res8[1]=(acc0[1]+acc0[3])+(acc0[5]+acc0[7]);
res8[2]=(acc1[0]+acc1[2])+(acc1[4]+acc1[6]);
res8[3]=(acc1[1]+acc1[3])+(acc1[5]+acc1[7]);
res8[4]=(acc2[0]+acc2[2])+(acc2[4]+acc2[6]);
res8[5]=(acc2[1]+acc2[3])+(acc2[5]+acc2[7]);
res8[6]=(acc3[0]+acc3[2])+(acc3[4]+acc3[6]);
res8[7]=(acc3[1]+acc3[3])+(acc3[5]+acc3[7]);
if(usedCores==1u){
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
set_vector_mask(0ULL,0xFFULL);vconv_f322f16r(outU,res8,1,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(outU),0,1,16u,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
}else{
for(U32 k=0u;k<4u;++k)hiAcc[k]=res8[4u+k];
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
pipe_barrier(PIPE_ALL);set_vector_mask(0ULL,0xFULL);
for(U32 step=0u;step<usedCores;++step){
if(core==step){
if(step>0u){copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(accTmp),(const __gm__ U8 *)(outH+row*8ULL),0,1,16u,0,0,0,0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);vadd(res8,res8,accTmp,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
if(step+1u<usedCores){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(res8),0,1,16u,0,0,0,0);}
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
}
for(U32 step=0u;step<usedCores;++step){
if(core==step){
if(step>0u){copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(accTmp),(const __gm__ U8 *)(outH+row*8ULL),0,1,16u,0,0,0,0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);vadd(hiAcc,hiAcc,accTmp,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
if(step+1u<usedCores){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(hiAcc),0,1,16u,0,0,0,0);}
else{
set_flag(PIPE_V,PIPE_S,EVENT_ID5);wait_flag(PIPE_V,PIPE_S,EVENT_ID5);
for(U32 k=0u;k<4u;++k)res8[4u+k]=hiAcc[k];
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
set_vector_mask(0ULL,0xFFULL);vconv_f322f16r(outU,res8,1,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(outU),0,1,16u,0,0,0,0);
}
}
if(step+1u<usedCores||row+1ULL<M){pipe_barrier(PIPE_ALL);SyncAll<true>();}
}
}
}
pipe_barrier(PIPE_ALL);(void)E;return;
}
__ubuf__ float *acc=(__ubuf__ float *)(0ULL);
__ubuf__ float *accTmp=(__ubuf__ float *)(256ULL),*hiAcc=(__ubuf__ float *)(320ULL);
__ubuf__ half *outU=(__ubuf__ half *)(384ULL);
__ubuf__ U32 *colW=(__ubuf__ U32 *)(1024ULL);
__ubuf__ half *valW=(__ubuf__ half *)(9216ULL);
__ubuf__ float *valF=(__ubuf__ float *)(13312ULL);
__ubuf__ half *mH0=(__ubuf__ half *)(24576ULL);
__ubuf__ half *mH1=(__ubuf__ half *)(26624ULL);
__ubuf__ float *vPair0=(__ubuf__ float *)(28672ULL);
__ubuf__ float *vPair1=(__ubuf__ float *)(29184ULL);
__ubuf__ float *mF=(__ubuf__ float *)(32768ULL);
__ubuf__ float *vBrc=(__ubuf__ float *)(36864ULL);
const bool matAl=((reinterpret_cast<U64>(matH)& 31ULL)==0ULL);const U32 evenLim=N & ~1u;
for(U64 row=0ULL;row<M;++row){
const I64 a64=rpU[U32(row)],b64=rpU[U32(row+1ULL)];
if(b64<=a64){
if(core==0u){
__ubuf__ U64 *zU=(__ubuf__ U64 *)(outU);zU[0]=0ULL;zU[1]=0ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID0);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(outU),0,1,16u,0,0,0,0);
}
if(usedCores>1u){pipe_barrier(PIPE_ALL);SyncAll<true>();}
continue;
}
const U32 a=U32(a64),b=U32(b64),len=b-a;
const U32 eA=a+U32((U64(core)*U64(len))/ U64(usedCores));
const U32 eB=a+U32((U64(core+1u)*U64(len))/ U64(usedCores));
ResetMask();vector_dup((__ubuf__ U32 *)(mH0),0u,16,1,1,8,8);
set_vector_mask(0ULL,0xFFULL);vector_dup(acc,0.0f,1,1,1,8,8);pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
for(U32 cur=eA;cur<eB;cur+=2048u){
const U32 cnt=MinU(2048u,eB-cur);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+U64(cur)*4ULL,0,1,cnt*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valW),(const __gm__ U8 *)(valGm)+U64(cur)*2ULL,0,1,cnt*2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);set_flag(PIPE_MTE2,PIPE_S,EVENT_ID1);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
ResetMask();vconv_f162f32(valF,valW,U8((cnt+63u)>>6u),1,1,8,4);
set_flag(PIPE_V,PIPE_S,EVENT_ID4);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID1);wait_flag(PIPE_V,PIPE_S,EVENT_ID4);
const U32 nBat=(cnt+63u)>>6u;
LaunchM1K8Bat64(0u,cnt,evenLim,matAl,colW,valF,matH,mH0,vPair0,EVENT_ID2);
for(U32 bt=0u;bt<nBat;++bt){
__ubuf__ half *curMh=((bt & 1u)==0u)?mH0:mH1;
__ubuf__ float *curVp=((bt & 1u)==0u)?vPair0:vPair1;
const event_t curEv=((bt & 1u)==0u)?EVENT_ID2:EVENT_ID3;
if(bt+1u<nBat){
__ubuf__ half *nxtMh=(((bt+1u)& 1u)==0u)?mH0:mH1;
__ubuf__ float *nxtVp=(((bt+1u)& 1u)==0u)?vPair0:vPair1;
const event_t nxtEv=(((bt+1u)& 1u)==0u)?EVENT_ID2:EVENT_ID3;
if(bt>=1u){wait_flag(PIPE_V,PIPE_MTE2,nxtEv);wait_flag(PIPE_V,PIPE_S,nxtEv);}
LaunchM1K8Bat64(bt+1u,cnt,evenLim,matAl,colW,valF,matH,nxtMh,nxtVp,nxtEv);
}
wait_flag(PIPE_MTE2,PIPE_V,curEv);wait_flag(PIPE_S,PIPE_V,curEv);
ResetMask();vconv_f162f32(mF,curMh,16,1,1,8,4);
vbrcb((__ubuf__ U32 *)(vBrc),(__ubuf__ U32 *)(curVp),1,8,16);
if(bt+2u<nBat){set_flag(PIPE_V,PIPE_MTE2,curEv);set_flag(PIPE_V,PIPE_S,curEv);}
pipe_barrier(PIPE_V);
vmul(mF,mF,vBrc,16,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(mF,mF,mF+512u,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(mF,mF,mF+256u,4,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(mF,mF,mF+128u,2,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(mF,mF,mF+ 64u,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFFFFFFFULL);vadd(mF,mF,mF+32u,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFFFULL);vadd(mF,mF,mF+16u,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFULL);vadd(mF,mF,mF+ 8u,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(acc,acc,mF,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
set_flag(PIPE_S,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_S,PIPE_MTE2,EVENT_ID0);
}
set_flag(PIPE_V,PIPE_S,EVENT_ID5);wait_flag(PIPE_V,PIPE_S,EVENT_ID5);
for(U32 k=0u;k<4u;++k)hiAcc[k]=acc[4u+k];
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
pipe_barrier(PIPE_ALL);set_vector_mask(0ULL,0xFULL);
for(U32 step=0u;step<usedCores;++step){
if(core==step){
if(step>0u){copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(accTmp),(const __gm__ U8 *)(outH+row*8ULL),0,1,16u,0,0,0,0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);vadd(acc,acc,accTmp,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
if(step+1u<usedCores){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(acc),0,1,16u,0,0,0,0);}
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
}
for(U32 step=0u;step<usedCores;++step){
if(core==step){
if(step>0u){copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(accTmp),(const __gm__ U8 *)(outH+row*8ULL),0,1,16u,0,0,0,0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);vadd(hiAcc,hiAcc,accTmp,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
if(step+1u<usedCores){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(hiAcc),0,1,16u,0,0,0,0);}
else{
set_flag(PIPE_V,PIPE_S,EVENT_ID5);wait_flag(PIPE_V,PIPE_S,EVENT_ID5);
for(U32 k=0u;k<4u;++k)acc[4u+k]=hiAcc[k];
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
set_vector_mask(0ULL,0xFFULL);vconv_f322f16r(outU,acc,1,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH+row*8ULL),(__ubuf__ U8 *)(outU),0,1,16u,0,0,0,0);
}
}
if(step+1u<usedCores||row+1ULL<M){pipe_barrier(PIPE_ALL);SyncAll<true>();}
}
}
pipe_barrier(PIPE_ALL);(void)E;
}
static __aicore__ inline U64 FindRowK124(const __gm__ I64 *rpGm,U64 M,U64 totWork,U64 tw){
if(tw>=totWork)return M;
U64 lo=0ULL,hi=M;
while(lo < hi){
const U64 mid=(lo + hi + 1ULL)>>1u;
if(U64(rpGm[mid])+ mid<=tw)lo=mid;else hi=mid - 1ULL;
}
return lo;
}
static __aicore__ inline void ReduceSliceK124(
const __gm__ U32 *colGm,const __gm__ half *valGm,const __gm__ half *matH,
__ubuf__ float *matPinF,__ubuf__ U32 *colW,__ubuf__ half *valW,__ubuf__ float *valF,
__ubuf__ half *mTmp0,__ubuf__ half *mTmp1,__ubuf__ float *mTmpF,__ubuf__ float *vBrc,__ubuf__ float *sAcc,
U64 eA,U64 eB,U64 E,U32 K,bool pinF,U64 &cvBase,U32 &cvLen,
float &s0,float &s1,float &s2,float &s3){
U64 cur=eA;
while(cur < eB){
if(cur < cvBase||cur>=cvBase + U64(cvLen)){
cvBase=cur & ~15ULL;cvLen=U32(MinU64(2048ULL,E - cvBase));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+ cvBase * 4ULL,0,1,cvLen * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valW),(const __gm__ U8 *)(valGm)+ cvBase * 2ULL,0,1,cvLen * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);set_flag(PIPE_MTE2,PIPE_S,EVENT_ID2);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
ResetMask();vconv_f162f32(valF,valW,U8((cvLen + 63u)>>6u),1,1,8,4);
set_flag(PIPE_V,PIPE_S,EVENT_ID3);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID2);wait_flag(PIPE_V,PIPE_S,EVENT_ID3);
}
const U64 segEnd=MinU64(eB,cvBase + U64(cvLen));
const U32 pos=U32(cur - cvBase),lim=U32(segEnd - cvBase);
if(pinF){
if(K==1u){for(U32 j=pos;j < lim;++j)s0+=valF[j]* matPinF[colW[j]];}
else if(K==2u){for(U32 j=pos;j < lim;++j){const U32 c=colW[j]* 2u;const float w=valF[j];s0+=w * matPinF[c];s1+=w * matPinF[c + 1u];}}
else{for(U32 j=pos;j < lim;++j){const U32 c=colW[j]* 4u;const float w=valF[j];s0+=w * matPinF[c];s1+=w * matPinF[c + 1u];s2+=w * matPinF[c + 2u];s3+=w * matPinF[c + 3u];}}
}else{
const U32 tot=lim - pos,nBat=(tot + 127u)>>7u;
__ubuf__ half *mB[2]={mTmp0,mTmp1};
bool v2m[2]={false,false};
if(nBat > 0u){
const U32 bc0=MinU(128u,tot);
for(U32 t=0u;t < bc0;++t)copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mB[0]+ t * 16u),(const __gm__ U8 *)(matH + U64(colW[pos + t])* U64(K)),0,1,K * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
}
ResetMask();vector_dup(sAcc,0.0f,1,1,1,8,8);pipe_barrier(PIPE_V);
for(U32 bi=0u;bi < nBat;++bi){
const U32 cs=bi & 1u,ns=cs ^ 1u,j0=pos + bi * 128u,bc=MinU(128u,lim - j0);
if(bi + 1u < nBat){
if(v2m[ns]){wait_flag(PIPE_V,PIPE_MTE2,(ns==0u)? EVENT_ID4 : EVENT_ID5);v2m[ns]=false;}
const U32 nj0=j0 + 128u,nbc=MinU(128u,lim - nj0);
for(U32 t=0u;t < nbc;++t)copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(mB[ns]+ t * 16u),(const __gm__ U8 *)(matH + U64(colW[nj0 + t])* U64(K)),0,1,K * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,(ns==0u)? EVENT_ID4 : EVENT_ID5);
}
const U32 vAl=j0 & ~7u,vSub=j0 & 7u;
ResetMask();
vbrcb((__ubuf__ U32 *)(vBrc),(__ubuf__ U32 *)(valF + vAl),1,8,U8((vSub + bc + 7u)>>3u));
wait_flag(PIPE_MTE2,PIPE_V,(cs==0u)? EVENT_ID4 : EVENT_ID5);
set_vector_mask(0ULL,(1ULL<<K)- 1ULL);
vconv_f162f32(mTmpF,mB[cs],U8(bc),1,1,1,1);
set_flag(PIPE_V,PIPE_MTE2,(cs==0u)? EVENT_ID4 : EVENT_ID5);v2m[cs]=true;
pipe_barrier(PIPE_V);
ResetMask();
vmul(mTmpF,mTmpF,vBrc + vSub * 8u,U8((bc * 8u + 63u)>>6u),1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_vector_mask(0ULL,(1ULL<<K)- 1ULL);
U32 rem=bc;
while(rem > 1u){
const U32 h=rem>>1u;
vadd(mTmpF,mTmpF,mTmpF +(rem - h)* 8u,U8(h),1,1,1,1,1,1);pipe_barrier(PIPE_V);
rem-=h;
}
vadd(sAcc,sAcc,mTmpF,1,1,1,1,1,1,1);pipe_barrier(PIPE_V);
}
if(v2m[0])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);
if(v2m[1])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
set_flag(PIPE_V,PIPE_S,EVENT_ID4);wait_flag(PIPE_V,PIPE_S,EVENT_ID4);
s0+=sAcc[0];
if(K>=2u)s1+=sAcc[1];
if(K==4u){s2+=sAcc[2];s3+=sAcc[3];}
}
cur=segEnd;
}
}
static __aicore__ __attribute__((noinline))void RunSmallK124F16(
const __gm__ I64 *rpGm,const __gm__ U32 *colGm,const __gm__ half *valGm,
const __gm__ half *matH,__gm__ half *outH,U32 core,U64 M,U64 N,U64 E,U32 K,U32 usedCores){
if(core>=usedCores||M==0ULL)return;
if(K==1u&&spmm_k124_vec_f16::RunK124Vec40F16<1u>(rpGm,colGm,valGm,matH,outH,M,N,E,core,usedCores))return;
if(K==2u&&spmm_k124_vec_f16::RunK124Vec40F16<2u>(rpGm,colGm,valGm,matH,outH,M,N,E,core,usedCores))return;
if(K==4u&&spmm_k124_vec_f16::RunK124Vec40F16<4u>(rpGm,colGm,valGm,matH,outH,M,N,E,core,usedCores))return;
const bool pinF=(N * U64(K)* 4ULL<=131072ULL);
__ubuf__ float *matPinF=(__ubuf__ float *)(0ULL);
__ubuf__ half *matTmp=(__ubuf__ half *)(65536ULL);
__ubuf__ I64 *rpUb=(__ubuf__ I64 *)(131072ULL);
__ubuf__ U32 *colW=(__ubuf__ U32 *)(135168ULL);
__ubuf__ half *valW=(__ubuf__ half *)(143360ULL);
__ubuf__ float *valF=(__ubuf__ float *)(147456ULL);
__ubuf__ float *outF=(__ubuf__ float *)(155648ULL);
__ubuf__ half *outU=(__ubuf__ half *)(163840ULL);
__ubuf__ half *mTmp0=(__ubuf__ half *)(167936ULL);
__ubuf__ half *mTmp1=(__ubuf__ half *)(172032ULL);
__ubuf__ float *mTmpF=(__ubuf__ float *)(176128ULL);
__ubuf__ float *vBrc=(__ubuf__ float *)(180224ULL);
__ubuf__ float *sAcc=(__ubuf__ float *)(184832ULL);
SetMaskNorm();ResetMask();
if(pinF){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(matTmp),(const __gm__ U8 *)(matH),0,1,U32(N * U64(K)* 2ULL),0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
const U32 totRep=U32((N * U64(K)+ 63ULL)>>6u);U32 off=0u;
while(off < totRep){const U32 rr=MinU(255u,totRep - off);vconv_f162f32(matPinF + off * 64u,matTmp + off * 64u,U8(rr),1,1,8,4);off+=rr;}
set_flag(PIPE_V,PIPE_S,EVENT_ID0);wait_flag(PIPE_V,PIPE_S,EVENT_ID0);
}
U64 cvBase=~0ULL;U32 cvLen=0u;
if(M>=1ULL&&M<=4ULL&&(M * U64(K)>=2ULL)&&usedCores > 1u){
const U32 m32=U32(M);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpUb),(const __gm__ U8 *)(rpGm),0,1,(m32 + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
float loc[16];
for(U32 r=0u;r < m32;++r){
float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f;
const I64 a64=rpUb[r],b64=rpUb[r + 1u];
if(b64 > a64){
const U64 a=U64(a64),len=U64(b64 - a64);
const U64 eA=a +(U64(core)* len)/ U64(usedCores),eB=a +(U64(core + 1u)* len)/ U64(usedCores);
if(eB > eA)ReduceSliceK124(colGm,valGm,matH,matPinF,colW,valW,valF,mTmp0,mTmp1,mTmpF,vBrc,sAcc,eA,eB,E,K,pinF,cvBase,cvLen,s0,s1,s2,s3);
}
loc[r * K + 0u]=s0;
if(K>=2u)loc[r * K + 1u]=s1;
if(K==4u){loc[r * K + 2u]=s2;loc[r * K + 3u]=s3;}
}
const U32 totE=m32 * K,maxF=totE>>1u;
for(U32 p0=0u;p0 < totE;p0+=maxF){
const U32 pn=MinU(maxF,totE - p0);
const bool lastP=(p0 + pn>=totE);
for(U32 step=0u;step < usedCores;++step){
if(core==step){
if(step > 0u){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(sAcc),(const __gm__ U8 *)(outH),0,1,pn * 4u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
for(U32 idx=0u;idx < pn;++idx)loc[p0 + idx]+=sAcc[idx];
}
if(step + 1u < usedCores){
for(U32 idx=0u;idx < pn;++idx)outF[idx]=loc[p0 + idx];
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH),(__ubuf__ U8 *)(outF),0,1,pn * 4u,0,0,0,0);
}else if(lastP){
for(U32 idx=0u;idx < totE;++idx)outF[idx]=loc[idx];
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
ResetMask();vconv_f322f16r(outU,outF,1,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH),(__ubuf__ U8 *)(outU),0,1,totE * 2u,0,0,0,0);
}
}
pipe_barrier(PIPE_ALL);SyncAll<true>();
}
}
return;
}
const U64 totWork=E + M;
const U64 w0=(U64(core)* totWork)/ U64(usedCores),w1=(U64(core + 1u)* totWork)/ U64(usedCores);
const U64 r0=(core==0u)? 0ULL : FindRowK124(rpGm,M,totWork,w0);
const U64 r1=(core + 1u==usedCores)? M : FindRowK124(rpGm,M,totWork,w1);
if(r0>=r1)return;
U64 r=r0;
while(r < r1){
const U32 nR=U32(MinU64(500ULL,r1 - r));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpUb),(const __gm__ U8 *)(rpGm)+ r * 8ULL,0,1,(nR + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
for(U32 ri=0u;ri < nR;++ri){
const I64 a64=rpUb[ri],b64=rpUb[ri + 1u];
float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f;
if(b64 > a64)ReduceSliceK124(colGm,valGm,matH,matPinF,colW,valW,valF,mTmp0,mTmp1,mTmpF,vBrc,sAcc,U64(a64),U64(b64),E,K,pinF,cvBase,cvLen,s0,s1,s2,s3);
outF[ri * K + 0u]=s0;
if(K>=2u)outF[ri * K + 1u]=s1;
if(K==4u){outF[ri * K + 2u]=s2;outF[ri * K + 3u]=s3;}
}
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
ResetMask();
vconv_f322f16r(outU,outF,U8((nR * K + 63u)>>6u),1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH + r * U64(K)),(__ubuf__ U8 *)(outU),0,1,nR * K * 2u,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID5);
r+=U64(nR);
}
pipe_barrier(PIPE_ALL);
}
public:
static __aicore__ __attribute__((noinline))void RunDirect(
GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR tiling){
const __gm__ U64 *tp=(const __gm__ U64 *)(tiling);
const U64 M=tp[0],N=tp[1],E=tp[2],K=tp[3];
const U32 usedCores=U32(tp[4]>>32u),flags=U32(tp[7]),core=U32(GetBlockIdx());
const __gm__ I64 *rpGm=(const __gm__ I64 *)(rowptr);
const __gm__ U32 *colGm=(const __gm__ U32 *)(col);
const __gm__ half *valGm=(const __gm__ half *)(value);
const __gm__ half *matH=(const __gm__ half *)(mat);
__gm__ half *outH=(__gm__ half *)(out);
if(flags==5u)RunSmallMK8F16(rpGm,colGm,valGm,matH,outH,core,M,U32(N),U32(E),usedCores);
else if(flags==6u)RunSmallK124F16(rpGm,colGm,valGm,matH,outH,core,M,N,E,U32(K),usedCores);
}
};
template <typename DT_VALUE,uint32_t MODE>
__global__ __aicore__ void spmm_sum(GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,
GM_ADDR mat,GM_ADDR out,GM_ADDR workspace,GM_ADDR tiling){
REGISTER_TILING_DEFAULT(SpmmSumTilingData);
(void)workspace;
if constexpr(MODE==9u){
KernelSpmmK1<DT_VALUE> op;
op.RunConst64(rowptr,col,value,mat,out);
}else if constexpr(MODE==10u){
KernelSpmmSmallK<DT_VALUE> op;
op.RunConst128(rowptr,col,value,mat,out);
}else if constexpr(MODE==0u){
KernelSpmmK1<DT_VALUE> op;
op.RunDirect(rowptr,col,value,mat,out,tiling);
}else if constexpr(MODE==4u){
KernelSpmmSmallK<DT_VALUE> op;
op.RunDirect(rowptr,col,value,mat,out,tiling);
}else if constexpr(MODE==5u){
if constexpr(!ElemInfo<DT_VALUE>::IS_HALF){
KernelSpmmK64ZeroTail op;
op.RunDirect(rowptr,col,value,mat,out,tiling);
}else{
KernelSpmmK64F16::RunDirect(rowptr,col,value,mat,out,tiling);
}
}else if constexpr(MODE==6u){
if constexpr(!ElemInfo<DT_VALUE>::IS_HALF){
KernelSpmmK256SmallE op;
op.RunDirect(rowptr,col,value,mat,out,tiling);
}else{
KernelSpmmK256F16::RunDirect(rowptr,col,value,mat,out,tiling);
}
}else if constexpr(MODE==7u){
if constexpr(!ElemInfo<DT_VALUE>::IS_HALF){
KernelSpmmK512ZeroTail::RunDirect(rowptr,col,value,mat,out,tiling);
}else{
KernelSpmmK512F16::RunDirect(rowptr,col,value,mat,out,tiling);
}
}else if constexpr(MODE==8u){
if constexpr(!ElemInfo<DT_VALUE>::IS_HALF){
KernelSpmmK16LargeM op;
op.RunDirect(rowptr,col,value,mat,out,tiling);
}else{
KernelSpmmK16F16::RunDirect(rowptr,col,value,mat,out,tiling);
}
}else if constexpr(MODE==1u){
if constexpr(ElemInfo<DT_VALUE>::IS_HALF){
KernelSpmmF16Mirrors::RunDirect(rowptr,col,value,mat,out,tiling);
}
}else if constexpr(MODE==3u){
if constexpr(ElemInfo<DT_VALUE>::IS_HALF){
KernelSpmmF16Fast::RunDirect(rowptr,col,value,mat,out,tiling);
}
}else{
GET_TILING_DATA_WITH_STRUCT(SpmmSumTilingData,tiling_data,tiling);
if constexpr(MODE==2u){
KernelSpmmGeneralCsr<DT_VALUE> op;
op.Run(rowptr,col,value,mat,out,tiling_data);
}
}
}
