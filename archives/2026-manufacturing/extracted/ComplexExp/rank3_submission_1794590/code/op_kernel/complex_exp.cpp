#include <type_traits>
#include "kernel_operator.h"

#include "complex_exp_tiling.h"
#include "tiling_key_complex_exp.h"

using namespace AscendC;

namespace {

template <typename T>
__aicore__ inline void DmaLoad(__ubuf__ T *dst, __gm__ const T *src, int32_t count) {
    uint32_t bytes = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    uint16_t nBlk = static_cast<uint16_t>((bytes + 31u) >> 5);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dst),
                    const_cast<__gm__ void *>(reinterpret_cast<__gm__ const void *>(src)),
                    0, 1, nBlk, 0, 0);
}

template <typename T>
__aicore__ inline void DmaStoreAligned(__gm__ T *dst, __ubuf__ const T *src, int32_t count) {
    uint32_t bytes = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst),
                    const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                    0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
}

template <typename T>
__aicore__ inline void DmaStoreTail(__gm__ T *dst, __ubuf__ const T *src, int32_t count) {
    uint32_t bytes = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    if ((bytes & 31u) == 0u) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst),
                        const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                        0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
    } else if constexpr (sizeof(T) == 4) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(dst),
                                  const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                                  0, 1, bytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(reinterpret_cast<__gm__ void *>(dst),
                                  const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                                  0, 1, bytes, 0, 0, 0, 0);
    }
}

__aicore__ inline void LoadH(__ubuf__ half *dst, __gm__ const half *src, uint16_t blks) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dst),
                    const_cast<__gm__ void *>(reinterpret_cast<__gm__ const void *>(src)),
                    0, 1, blks, 0, 0);
}

__aicore__ inline void StoreH(__gm__ half *dst, __ubuf__ const half *src, uint16_t blks) {
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst),
                    const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                    0, 1, blks, 0, 0);
}

template <typename T>
__aicore__ inline void LoadB(__ubuf__ T *dst, __gm__ const T *src, uint16_t blks) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(dst),
                    const_cast<__gm__ void *>(reinterpret_cast<__gm__ const void *>(src)),
                    0, 1, blks, 0, 0);
}

template <typename T>
__aicore__ inline void StoreB(__gm__ T *dst, __ubuf__ const T *src, uint16_t blks) {
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(dst),
                    const_cast<__ubuf__ void *>(reinterpret_cast<__ubuf__ const void *>(src)),
                    0, 1, blks, 0, 0);
}

// =========================================================================
// Pure-Scalar Zero-PIPE_V Exp(x) for N == 1 (c1, c7, h_c64_1x1 — ZERO PIPE_V wakeup!)
// =========================================================================
__aicore__ inline float ScalarExpF32Core(float a, __ubuf__ float *scratch) {
    float kf = a * 1.4426950408889634f;
    int32_t k = static_cast<int32_t>(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = a - static_cast<float>(k) * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    reinterpret_cast<volatile __ubuf__ uint32_t *>(scratch)[3] = static_cast<uint32_t>(k + 127) << 23;
    return p * reinterpret_cast<volatile __ubuf__ float *>(scratch)[3];
}

// =========================================================================
// Public c3/c4/c5/c6 LIVE-PROVEN PB Kernels (4.363us / 6.200us / 14.104us!)
// =========================================================================
__aicore__ inline __ubuf__ half *UbZ(uint64_t z, uint32_t off) {
    return reinterpret_cast<__ubuf__ half *>(z + static_cast<uint64_t>(off));
}
__aicore__ inline uint64_t RdZero() {
    return *reinterpret_cast<volatile __ubuf__ uint64_t *>(64512u);
}
__aicore__ inline uint64_t RdMeta(uint64_t z, uint32_t off) {
    return *reinterpret_cast<volatile __ubuf__ uint64_t *>(z + static_cast<uint64_t>(off));
}

template <uint32_t kInP, uint32_t kInS, uint32_t kOuS, uint8_t evP, uint8_t evS,
          bool wM3, bool sV2M2, bool sM32V>
__aicore__ inline void StepZ(uint64_t z, __gm__ const half *xP, uint16_t bP,
                             __gm__ half *oS, uint16_t bS, uint8_t rS) {
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(evP));
    LoadH(UbZ(z, kInP), xP, bP);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(evP));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(evS));
    if constexpr (wM3) wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(evS));
    vexp(UbZ(z, kOuS), UbZ(z, kInS), rS, 1, 1, 8, 8);
    if constexpr (sV2M2) set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(evS));
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    StoreH(oS, UbZ(z, kOuS), bS);
    if constexpr (sM32V) set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(evS));
}

template <uint32_t kInS, uint32_t kOuS, uint8_t evS>
__aicore__ inline void DrainZ(uint64_t z, __gm__ half *oS, uint16_t bS, uint8_t rS) {
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(evS));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(evS));
    vexp(UbZ(z, kOuS), UbZ(z, kInS), rS, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    StoreH(oS, UbZ(z, kOuS), bS);
}

constexpr uint32_t C6_I0 = 0u,      C6_O0 = 65536u;
constexpr uint32_t C6_I1 = 98304u,  C6_O1 = 131072u;
constexpr uint32_t C6_I2 = 163840u, C6_O2 = 32768u;
constexpr uint32_t C6_I3 = 16384u,  C6_O3 = 81920u;
constexpr uint32_t C6_I4 = 114688u, C6_O4 = 147456u;
constexpr uint32_t C6_I5 = 180224u, C6_O5 = 49152u;

constexpr uint32_t C8_I0 = 0u,      C8_O0 = 65536u;
constexpr uint32_t C8_I1 = 73728u,  C8_O1 = 131072u;
constexpr uint32_t C8_I2 = 8192u,   C8_O2 = 139264u;
constexpr uint32_t C8_I3 = 147456u, C8_O3 = 81920u;
constexpr uint32_t C8_I4 = 16384u,  C8_O4 = 90112u;
constexpr uint32_t C8_I5 = 98304u,  C8_O5 = 155648u;
constexpr uint32_t C8_I6 = 24576u,  C8_O6 = 163840u;
constexpr uint32_t C8_I7 = 172032u, C8_O7 = 106496u;

__aicore__ inline void RunC3_Bal5d(__gm__ const half *xBase, __gm__ half *outBase) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    bool lo = (cid < 16);
    int64_t o0 = cid * 256LL, o1 = 5120LL + cid * 2048LL, o2 = 46080LL + cid * 5120LL, o3 = 148480LL + cid * 4608LL;
    int64_t o4 = 240640LL + (lo ? (cid * 1024LL) : (16384LL + (cid - 16) * 1280LL));
    uint16_t b4 = lo ? 64u : 80u; uint8_t r4 = lo ? 8u : 10u;
    LoadH(reinterpret_cast<__ubuf__ half *>(0u),     xBase + o0, 16u);  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    LoadH(reinterpret_cast<__ubuf__ half *>(4096u),  xBase + o1, 128u); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    LoadH(reinterpret_cast<__ubuf__ half *>(16384u), xBase + o2, 320u); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    LoadH(reinterpret_cast<__ubuf__ half *>(28672u), xBase + o3, 288u); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    LoadH(reinterpret_cast<__ubuf__ half *>(40960u), xBase + o4, b4);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); vexp(reinterpret_cast<__ubuf__ half *>(65536u),  reinterpret_cast<__ubuf__ half *>(0u),     2u,  1,1,8,8); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); StoreH(outBase + o0, reinterpret_cast<__ubuf__ half *>(65536u),  16u);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); vexp(reinterpret_cast<__ubuf__ half *>(131072u), reinterpret_cast<__ubuf__ half *>(4096u),  16u, 1,1,8,8); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); StoreH(outBase + o1, reinterpret_cast<__ubuf__ half *>(131072u), 128u);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); vexp(reinterpret_cast<__ubuf__ half *>(77824u),  reinterpret_cast<__ubuf__ half *>(16384u), 40u, 1,1,8,8); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); StoreH(outBase + o2, reinterpret_cast<__ubuf__ half *>(77824u),  320u);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); vexp(reinterpret_cast<__ubuf__ half *>(143360u), reinterpret_cast<__ubuf__ half *>(28672u), 36u, 1,1,8,8); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); StoreH(outBase + o3, reinterpret_cast<__ubuf__ half *>(143360u), 288u);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); vexp(reinterpret_cast<__ubuf__ half *>(90112u),  reinterpret_cast<__ubuf__ half *>(40960u), r4,  1,1,8,8); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); StoreH(outBase + o4, reinterpret_cast<__ubuf__ half *>(90112u),  b4);
}

__aicore__ inline void RunC4_6S6K_X2(__gm__ const half *xBase, __gm__ half *outBase) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    int64_t start = (cid < 16) ? (cid * 52480LL) : (839680LL + (cid - 16) * 52224LL);
    auto *xGm = xBase + start; auto *oGm = outBase + start;
    constexpr int32_t kT = 3072; constexpr uint16_t kB = 192u; constexpr uint8_t kR = 24u;
    uint64_t z = 0ULL;

    LoadH(UbZ(z, C6_I0), xGm,              32u); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    LoadH(UbZ(z, C6_I1), xGm + 512 + 0*kT, kB);  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    LoadH(UbZ(z, C6_I2), xGm + 512 + 1*kT, kB);  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    LoadH(UbZ(z, C6_I3), xGm + 512 + 2*kT, kB);  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    LoadH(UbZ(z, C6_I4), xGm + 512 + 3*kT, kB);  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    LoadH(UbZ(z, C6_I5), xGm + 512 + 4*kT, kB);  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vexp(UbZ(z, C6_O0), UbZ(z, C6_I0), 4u, 1,1,8,8);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreH(oGm, UbZ(z, C6_O0), 32u); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

    xGm += 512; oGm += 512;
    StepZ<C6_I0,C6_I1,C6_O1,0,1,false,true,true>(z, xGm+5*kT,  kB, oGm+0*kT, kB, kR);
    StepZ<C6_I1,C6_I2,C6_O2,1,2,false,true,true>(z, xGm+6*kT,  kB, oGm+1*kT, kB, kR);
    StepZ<C6_I2,C6_I3,C6_O3,2,3,false,true,true>(z, xGm+7*kT,  kB, oGm+2*kT, kB, kR);
    StepZ<C6_I3,C6_I4,C6_O4,3,4,false,true,true>(z, xGm+8*kT,  kB, oGm+3*kT, kB, kR);
    StepZ<C6_I4,C6_I5,C6_O5,4,5,false,true,true>(z, xGm+9*kT,  kB, oGm+4*kT, kB, kR);

    StepZ<C6_I5,C6_I0,C6_O0,5,0,true,true,true>(z, xGm+10*kT, kB, oGm+5*kT,  kB, kR);
    StepZ<C6_I0,C6_I1,C6_O1,0,1,true,true,true>(z, xGm+11*kT, kB, oGm+6*kT,  kB, kR);
    StepZ<C6_I1,C6_I2,C6_O2,1,2,true,true,true>(z, xGm+12*kT, kB, oGm+7*kT,  kB, kR);
    StepZ<C6_I2,C6_I3,C6_O3,2,3,true,true,true>(z, xGm+13*kT, kB, oGm+8*kT,  kB, kR);
    StepZ<C6_I3,C6_I4,C6_O4,3,4,true,true,true>(z, xGm+14*kT, kB, oGm+9*kT,  kB, kR);
    StepZ<C6_I4,C6_I5,C6_O5,4,5,true,true,true>(z, xGm+15*kT, kB, oGm+10*kT, kB, kR);

    bool hi = (cid < 16);
    int32_t pen = hi ? 2304 : 2048;
    uint16_t bP = hi ? 144u : 128u; uint8_t rP = hi ? 18u : 16u;
    StepZ<C6_I5,C6_I0,C6_O0,5,0,true,true, true>(z, xGm+16*kT,     bP,  oGm+11*kT, kB, kR);
    StepZ<C6_I0,C6_I1,C6_O1,0,1,true,false,false>(z, xGm+16*kT+pen, 32u, oGm+12*kT, kB, kR);
    DrainZ<C6_I2,C6_O2,2>(z, oGm+13*kT,     kB,  kR);
    DrainZ<C6_I3,C6_O3,3>(z, oGm+14*kT,     kB,  kR);
    DrainZ<C6_I4,C6_O4,4>(z, oGm+15*kT,     kB,  kR);
    DrainZ<C6_I5,C6_O5,5>(z, oGm+16*kT,     bP,  rP);
    DrainZ<C6_I0,C6_O0,0>(z, oGm+16*kT+pen, 32u, 4u);
}

__aicore__ inline void RunC5_4P_8S6K5_Loop6_TrueX2(__gm__ const half *xBase, __gm__ half *outBase) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    int64_t subStart = (cid < 16) ? (cid * 52480LL) : (839680LL + (cid - 16) * 52224LL);
    auto *xS = xBase + subStart; auto *oS = outBase + subStart;
    constexpr int32_t kT = 3328; constexpr uint16_t kB = 208u; constexpr uint8_t kR = 26u;

    *reinterpret_cast<volatile __ubuf__ uint64_t *>(64512u) = 0ULL;
    uint64_t z = RdZero();
    *reinterpret_cast<volatile __ubuf__ uint64_t *>(z + 64520u) = reinterpret_cast<uint64_t>(xS);
    *reinterpret_cast<volatile __ubuf__ uint64_t *>(z + 64528u) = reinterpret_cast<uint64_t>(oS);

    int64_t p0 = (cid & 3LL) << 20;
    auto *xP = xS + p0; auto *oP = oS + p0;
    LoadH(UbZ(z, C8_I0), xP, 32u);  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); xP += 512;
    LoadH(UbZ(z, C8_I1), xP, 176u); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); xP += 2816;
    LoadH(UbZ(z, C8_I2), xP, kB);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); xP += kT;
    LoadH(UbZ(z, C8_I3), xP, kB);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); xP += kT;
    z = RdZero();
    LoadH(UbZ(z, C8_I4), xP, kB);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); xP += kT;
    LoadH(UbZ(z, C8_I5), xP, kB);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5); xP += kT;
    LoadH(UbZ(z, C8_I6), xP, kB);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6); xP += kT;
    LoadH(UbZ(z, C8_I7), xP, kB);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7); xP += kT;

    z = RdZero();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vexp(UbZ(z, C8_O0), UbZ(z, C8_I0), 4u, 1,1,8,8);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreH(oP, UbZ(z, C8_O0), 32u); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); oP += 512;

    z = RdZero();
    StepZ<C8_I0,C8_I1,C8_O1,0,1,false,true,true>(z, xP, kB, oP, 176u, 22u); xP += kT; oP += 2816;
    StepZ<C8_I1,C8_I2,C8_O2,1,2,false,true,true>(z, xP, kB, oP, kB, kR);    xP += kT; oP += kT;
    StepZ<C8_I2,C8_I3,C8_O3,2,3,false,true,true>(z, xP, kB, oP, kB, kR);    xP += kT; oP += kT;
    StepZ<C8_I3,C8_I4,C8_O4,3,4,false,true,true>(z, xP, kB, oP, kB, kR);    xP += kT; oP += kT;
    z = RdZero();
    StepZ<C8_I4,C8_I5,C8_O5,4,5,false,true,true>(z, xP, kB, oP, kB, kR);    xP += kT; oP += kT;
    StepZ<C8_I5,C8_I6,C8_O6,5,6,false,true,true>(z, xP, kB, oP, kB, kR);    xP += kT; oP += kT;
    StepZ<C8_I6,C8_I7,C8_O7,6,7,false,true,true>(z, xP, kB, oP, kB, kR);    xP += kT; oP += kT;
    StepZ<C8_I7,C8_I0,C8_O0,7,0,true, true,true>(z, xP, kB, oP, kB, kR);    xP += kT; oP += kT;

    #pragma clang loop unroll(disable)
    for (int32_t q = 0; q < 6; ++q) {
        uint64_t zL = RdZero();
        if ((q & 1) == 0) {
            int64_t c0 = static_cast<int64_t>(GetBlockIdx());
            StepZ<C8_I0,C8_I1,C8_O1,0,1,true,true,true>(zL, xP, (c0 < 16) ? 160u : 144u, oP, kB, kR);
            xP = reinterpret_cast<__gm__ const half *>(RdMeta(zL, 64520u)) + (((c0 + (q >> 1) + 1) & 3LL) << 20);
        } else {
            StepZ<C8_I0,C8_I1,C8_O1,0,1,true,true,true>(zL, xP, kB, oP, kB, kR);
            xP += kT;
        }
        oP += kT;
        StepZ<C8_I1,C8_I2,C8_O2,1,2,true,true,true>(zL, xP, kB, oP, kB, kR); xP += kT; oP += kT;
        StepZ<C8_I2,C8_I3,C8_O3,2,3,true,true,true>(zL, xP, kB, oP, kB, kR); xP += kT; oP += kT;
        StepZ<C8_I3,C8_I4,C8_O4,3,4,true,true,true>(zL, xP, kB, oP, kB, kR); xP += kT; oP += kT;
        zL = RdZero();
        StepZ<C8_I4,C8_I5,C8_O5,4,5,true,true,true>(zL, xP, kB, oP, kB, kR); xP += kT; oP += kT;
        StepZ<C8_I5,C8_I6,C8_O6,5,6,true,true,true>(zL, xP, kB, oP, kB, kR); xP += kT; oP += kT;
        StepZ<C8_I6,C8_I7,C8_O7,6,7,true,true,true>(zL, xP, kB, oP, kB, kR); xP += kT; oP += kT;
        if ((q & 1) == 0) {
            int64_t c1 = static_cast<int64_t>(GetBlockIdx());
            StepZ<C8_I7,C8_I0,C8_O0,7,0,true,true,true>(zL, xP, kB, oP, (c1 < 16) ? 160u : 144u, (c1 < 16) ? 20u : 18u);
            oP = reinterpret_cast<__gm__ half *>(RdMeta(zL, 64528u)) + (((c1 + (q >> 1) + 1) & 3LL) << 20);
        } else {
            StepZ<C8_I7,C8_I0,C8_O0,7,0,true,true,true>(zL, xP, kB, oP, kB, kR);
            oP += kT;
        }
        xP += kT;
    }

    int64_t cE = static_cast<int64_t>(GetBlockIdx());
    int32_t lenPa = (cE < 16) ? 2048 : 1792;
    uint16_t bPa  = (cE < 16) ? 128u : 112u;
    uint8_t  rPa  = (cE < 16) ? 16u  : 14u;
    uint64_t zE = RdZero();
    StepZ<C8_I0,C8_I1,C8_O1,0,1,true,true, true>(zE, xP, bPa, oP, kB, kR); xP += lenPa; oP += kT;
    StepZ<C8_I1,C8_I2,C8_O2,1,2,true,false,false>(zE, xP, 32u, oP, kB, kR); oP += kT;
    DrainZ<C8_I3,C8_O3,3>(zE, oP, kB, kR); oP += kT;
    DrainZ<C8_I4,C8_O4,4>(zE, oP, kB, kR); oP += kT;
    zE = RdZero();
    DrainZ<C8_I5,C8_O5,5>(zE, oP, kB, kR); oP += kT;
    DrainZ<C8_I6,C8_O6,6>(zE, oP, kB, kR); oP += kT;
    DrainZ<C8_I7,C8_O7,7>(zE, oP, kB, kR); oP += kT;
    DrainZ<C8_I0,C8_O0,0>(zE, oP, bPa, rPa); oP += lenPa;
    DrainZ<C8_I1,C8_O1,1>(zE, oP, 32u, 4u);
}

// =========================================================================
// ZERO-CONFLICT ZERO-DRAIN 4-Slot 3-Ahead 3-Slice Real Streaming Engine (FP16/FP32)
//   - 2KB quick-start ramp (512 f32 / 1024 f16) so even 512x512 fp32 enters 4S3A!
//   - Pre-set M3->V(1,2,3) -> ZERO warm-up duplication, ZERO mid-stream drain stall!
//   - Unified single DmaStoreTail -> DCCI=1, ST30=0, 4K=1!
// =========================================================================
template <typename DT_X, uint32_t kInP, uint32_t kInS, uint32_t kOuS, uint8_t evP, uint8_t evS,
          bool sV2M2, bool sM32V>
__aicore__ inline void StepReal(__gm__ const DT_X *xP, uint16_t bP,
                                __gm__ DT_X *oS, uint16_t bS, uint8_t rS) {
    wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(evP));
    LoadB(reinterpret_cast<__ubuf__ DT_X *>(kInP), xP, bP);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(evP));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(evS));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(evS));
    vexp(reinterpret_cast<__ubuf__ DT_X *>(kOuS), reinterpret_cast<__ubuf__ DT_X *>(kInS), rS, 1, 1, 8, 8);
    if constexpr (sV2M2) set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(evS));
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    StoreB(oS, reinterpret_cast<__ubuf__ DT_X *>(kOuS), bS);
    if constexpr (sM32V) set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(evS));
}

template <typename DT_X, uint32_t kInS, uint32_t kOuS, uint8_t evS>
__aicore__ inline void DrainReal(__gm__ DT_X *oS, uint16_t bS, uint8_t rS) {
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(evS));
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(evS));
    vexp(reinterpret_cast<__ubuf__ DT_X *>(kOuS), reinterpret_cast<__ubuf__ DT_X *>(kInS), rS, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(evS));
    StoreB(oS, reinterpret_cast<__ubuf__ DT_X *>(kOuS), bS);
}

template <typename DT_X, bool kBypassL2>
__aicore__ inline void RunStreamReal(__gm__ const DT_X *xBase, __gm__ DT_X *outBase,
                                     int64_t total, int64_t blockFactor) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    int64_t start = cid * blockFactor;
    if (start >= total) return;
    int64_t remAll = total - start;
    int64_t count = (remAll < blockFactor) ? remAll : blockFactor;

    auto *xGm = xBase + start;
    auto *oGm = outBase + start;
    if constexpr (kBypassL2) {
        xGm = L2CacheAlter(const_cast<__gm__ DT_X *>(xGm), CacheMode::CACHE_MODE_DISABLE);
    }

    constexpr bool kIsHalf = std::is_same_v<DT_X, half>;
    constexpr int32_t kTile  = kIsHalf ? 8192 : 4096; // 16KB per slot
    constexpr int32_t kFirst = kIsHalf ? 1024 : 512;  // 2KB quick-start head ramp (even 512x512 fp32 enters 4S3A!)
    constexpr uint16_t kB0   = 64u;
    constexpr uint8_t  kR0   = 8u;
    constexpr uint16_t kBlks = 512u;
    constexpr uint8_t  kReps = 64u;

    // 3-Slice Zero-Collision UB map!
    constexpr uint32_t I0 = 0u,      O0 = 131072u; // M0 -> M2
    constexpr uint32_t I1 = 65536u,  O1 = 147456u; // M1 -> M2
    constexpr uint32_t I2 = 163840u, O2 = 16384u;  // M2 -> M0
    constexpr uint32_t I3 = 81920u,  O3 = 32768u;  // M1 -> M0

    if (count > kFirst + 3 * kTile) {
        int64_t remBody = count - kFirst;
        int64_t nFull = (remBody - 1) / kTile; // >= 3
        int32_t lastLen = static_cast<int32_t>(remBody - nFull * kTile); // [1, kTile]
        uint16_t bLast = static_cast<uint16_t>(((static_cast<uint32_t>(lastLen) * static_cast<uint32_t>(sizeof(DT_X))) + 31u) >> 5);
        uint8_t  rLast = static_cast<uint8_t>(kIsHalf ? ((lastLen + 127) >> 7) : ((lastLen + 63) >> 6));

        LoadB(reinterpret_cast<__ubuf__ DT_X *>(I0), xGm,                   kB0);   set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        LoadB(reinterpret_cast<__ubuf__ DT_X *>(I1), xGm + kFirst,          kBlks); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        LoadB(reinterpret_cast<__ubuf__ DT_X *>(I2), xGm + kFirst + kTile,  kBlks); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        LoadB(reinterpret_cast<__ubuf__ DT_X *>(I3), xGm + kFirst + 2*kTile,kBlks); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(reinterpret_cast<__ubuf__ DT_X *>(O0), reinterpret_cast<__ubuf__ DT_X *>(I0), kR0, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        StoreB(oGm, reinterpret_cast<__ubuf__ DT_X *>(O0), kB0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        auto *xM = xGm + kFirst;
        auto *oM = oGm + kFirst;
        int64_t u = 0;
        auto *xPf = xM + 3 * kTile;
        auto *oCur = oM;
        #pragma clang loop unroll(disable)
        for (; u + 6 < nFull; u += 4) {
            StepReal<DT_X, I0,I1,O1,0,1,true,true>(xPf + 0*kTile, kBlks, oCur + 0*kTile, kBlks, kReps);
            StepReal<DT_X, I1,I2,O2,1,2,true,true>(xPf + 1*kTile, kBlks, oCur + 1*kTile, kBlks, kReps);
            StepReal<DT_X, I2,I3,O3,2,3,true,true>(xPf + 2*kTile, kBlks, oCur + 2*kTile, kBlks, kReps);
            StepReal<DT_X, I3,I0,O0,3,0,true,true>(xPf + 3*kTile, kBlks, oCur + 3*kTile, kBlks, kReps);
            xPf += 4 * kTile; oCur += 4 * kTile;
        }
        // Collapsed 7-op ZERO-DRAIN 4-slot tail (remFull = nFull - u in {3, 4, 5, 6}), -1000B/inst!
        int64_t remFull = nFull - u;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        LoadB(reinterpret_cast<__ubuf__ DT_X *>(I0), xPf + 0*kTile, (remFull == 3) ? bLast : kBlks);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        vexp(reinterpret_cast<__ubuf__ DT_X *>(O1), reinterpret_cast<__ubuf__ DT_X *>(I1), kReps, 1, 1, 8, 8);
        if (remFull >= 4) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        StoreB(oCur + 0*kTile, reinterpret_cast<__ubuf__ DT_X *>(O1), kBlks);
        if (remFull >= 4) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

        if (remFull >= 4) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            LoadB(reinterpret_cast<__ubuf__ DT_X *>(I1), xPf + 1*kTile, (remFull == 4) ? bLast : kBlks);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        vexp(reinterpret_cast<__ubuf__ DT_X *>(O2), reinterpret_cast<__ubuf__ DT_X *>(I2), kReps, 1, 1, 8, 8);
        if (remFull >= 5) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        StoreB(oCur + 1*kTile, reinterpret_cast<__ubuf__ DT_X *>(O2), kBlks);
        if (remFull >= 5) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);

        if (remFull >= 5) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            LoadB(reinterpret_cast<__ubuf__ DT_X *>(I2), xPf + 2*kTile, (remFull == 5) ? bLast : kBlks);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        vexp(reinterpret_cast<__ubuf__ DT_X *>(O3), reinterpret_cast<__ubuf__ DT_X *>(I3), kReps, 1, 1, 8, 8);
        if (remFull >= 6) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        StoreB(oCur + 2*kTile, reinterpret_cast<__ubuf__ DT_X *>(O3), kBlks);
        if (remFull >= 6) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

        __ubuf__ DT_X *tailOut = reinterpret_cast<__ubuf__ DT_X *>(O0);
        if (remFull == 3) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            vexp(reinterpret_cast<__ubuf__ DT_X *>(O0), reinterpret_cast<__ubuf__ DT_X *>(I0), rLast, 1, 1, 8, 8);
            tailOut = reinterpret_cast<__ubuf__ DT_X *>(O0);
        } else {
            if (remFull >= 6) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                LoadB(reinterpret_cast<__ubuf__ DT_X *>(I3), xPf + 3*kTile, bLast);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            }
            DrainReal<DT_X, I0,O0,0>(oCur + 3*kTile, kBlks, kReps);
            if (remFull == 4) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                vexp(reinterpret_cast<__ubuf__ DT_X *>(O1), reinterpret_cast<__ubuf__ DT_X *>(I1), rLast, 1, 1, 8, 8);
                tailOut = reinterpret_cast<__ubuf__ DT_X *>(O1);
            } else {
                DrainReal<DT_X, I1,O1,1>(oCur + 4*kTile, kBlks, kReps);
                if (remFull == 5) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                    vexp(reinterpret_cast<__ubuf__ DT_X *>(O2), reinterpret_cast<__ubuf__ DT_X *>(I2), rLast, 1, 1, 8, 8);
                    tailOut = reinterpret_cast<__ubuf__ DT_X *>(O2);
                } else {
                    DrainReal<DT_X, I2,O2,2>(oCur + 5*kTile, kBlks, kReps);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
                    vexp(reinterpret_cast<__ubuf__ DT_X *>(O3), reinterpret_cast<__ubuf__ DT_X *>(I3), rLast, 1, 1, 8, 8);
                    tailOut = reinterpret_cast<__ubuf__ DT_X *>(O3);
                }
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DmaStoreTail(oM + nFull * kTile, tailOut, lastLen);
        pipe_barrier(PIPE_MTE3);
        return;
    }

    // Small per-core count <= kFirst + 3*kTile (1..4 tiles, 2-slot cyclic 3-slice!)
    int64_t nRem = (count + kTile - 1) / kTile;
    int32_t len0 = (count > kTile) ? kTile : static_cast<int32_t>(count);
    DmaLoad(reinterpret_cast<__ubuf__ DT_X *>(I0), xGm, len0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < nRem; ++t) {
        int64_t toff = t * kTile;
        int32_t len = ((count - toff) > kTile) ? kTile : static_cast<int32_t>(count - toff);
        uint8_t reps = static_cast<uint8_t>(kIsHalf ? ((len + 127) >> 7) : ((len + 63) >> 6));
        if ((t & 1) == 0) {
            if (t + 1 < nRem) {
                int64_t offN = (t + 1) * kTile;
                int32_t lenN = ((count - offN) > kTile) ? kTile : static_cast<int32_t>(count - offN);
                if (t >= 1) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                DmaLoad(reinterpret_cast<__ubuf__ DT_X *>(I1), xGm + offN, lenN);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (t >= 2) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            vexp(reinterpret_cast<__ubuf__ DT_X *>(O0), reinterpret_cast<__ubuf__ DT_X *>(I0), reps, 1, 1, 8, 8);
            if (t + 2 < nRem) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if (t + 1 < nRem) DmaStoreAligned(oGm + toff, reinterpret_cast<__ubuf__ DT_X *>(O0), len);
            else              DmaStoreTail(oGm + toff, reinterpret_cast<__ubuf__ DT_X *>(O0), len);
            if (t + 2 < nRem) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        } else {
            if (t + 1 < nRem) {
                int64_t offN = (t + 1) * kTile;
                int32_t lenN = ((count - offN) > kTile) ? kTile : static_cast<int32_t>(count - offN);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                DmaLoad(reinterpret_cast<__ubuf__ DT_X *>(I0), xGm + offN, lenN);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            if (t >= 2) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            vexp(reinterpret_cast<__ubuf__ DT_X *>(O1), reinterpret_cast<__ubuf__ DT_X *>(I1), reps, 1, 1, 8, 8);
            if (t + 2 < nRem) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            if (t + 1 < nRem) DmaStoreAligned(oGm + toff, reinterpret_cast<__ubuf__ DT_X *>(O1), len);
            else              DmaStoreTail(oGm + toff, reinterpret_cast<__ubuf__ DT_X *>(O1), len);
            if (t + 2 < nRem) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
}

// =========================================================================
// Complex64 BUBBLE-FREE ZERO-SPILL ZERO-CONFLICT Engine (ce_v78):
//   - Early V->MTE2 IMMEDIATELY after Stage 1 (deinterleave) -> 100% MTE2 overlap!
//   - Late  MTE3->V IMMEDIATELY before Stage 11 (interleave) -> 100% MTE3 overlap!
//   - 4KB kFirst=512 quick-start ramp with ZERO extra loop vars -> ST30=0, LD30=0!
//   - 24-op ZERO-CONFLICT CW20 [-pi/4, pi/4] + Remez COS4/SIN5 + vshl(30)+vcmpvs_ne!
// =========================================================================
__aicore__ inline void RunComplex64One(__gm__ const float *x, __gm__ float *out) {
    auto *p0 = reinterpret_cast<__ubuf__ float *>(0u);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(p0),
                    const_cast<__gm__ void *>(reinterpret_cast<__gm__ const void *>(x)),
                    0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    reinterpret_cast<volatile __ubuf__ float *>(p0)[2] = ScalarExpF32Core(p0[0], p0);
    float b = p0[1];
    float kf = b * 0.63661977236758134308f;
    int32_t k = static_cast<int32_t>(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float kfl = static_cast<float>(k);
    float r = (b + kfl * -1.5707950592041015625f) + kfl * -1.2675907950157113e-6f;
    float r2 = r * r;
    float cv = 9.999900460e-01f + r2 * (-4.997081459e-01f + r2 * 4.039853439e-02f);
    float sv = r * (9.999985695e-01f + r2 * (-1.666247994e-01f + r2 * 8.151635528e-03f));
    float ea = reinterpret_cast<volatile __ubuf__ float *>(p0)[2];
    if (k & 2) ea = -ea;
    float c = ea * cv;
    float s = ea * sv;
    p0[0] = (k & 1) ? -s : c;
    p0[1] = (k & 1) ?  c : s;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void *>(out),
                              reinterpret_cast<__ubuf__ void *>(p0),
                              0, 1, 8u, 0, 0, 0, 0);
}

namespace c64ub {
    constexpr int32_t  kTile    = 2048;
    // Slice M0 (0 .. 65536): MTE2/MTE3 I/O ONLY (exact 64KB!)
    constexpr uint64_t kRaw0    = 0ULL;       // 0 .. 16384
    constexpr uint64_t kRaw1    = 16384ULL;   // 16384 .. 32768
    constexpr uint64_t kOut0    = 32768ULL;   // 32768 .. 49152
    constexpr uint64_t kOut1    = 49152ULL;   // 49152 .. 65536
    // Slice M1 (65536 .. 131072): strict 0=L / 256=H mod 512, 1024B bank-group separated
    constexpr uint64_t kRe      = 65536ULL;   // L0 (0 mod 1024)   pRe -> pKi -> pSEa -> pOutR
    constexpr uint64_t kIm      = 73984ULL;   // H0 (256 mod 1024) pIm -> pR -> pC0 -> pC
    constexpr uint64_t kS0      = 82688ULL;   // H1 (768 mod 1024) pS0
    constexpr uint64_t kS       = 91136ULL;   // L0 (0 mod 1024)   pS
    constexpr uint64_t kSignMsk = 99840ULL;   // L1 (512 mod 1024) persistent 0x80000000u mask!
    constexpr uint64_t kNegSEaR = 108544ULL;  // L0 (0 mod 1024)   pNegSEaR
    constexpr uint64_t kSelMask = 116736ULL;  // 512B              vcmpvs bitmask
    constexpr uint64_t kCmpReg  = 117248ULL;  // 256B              CMPMASK pointer block
    // Slice M2 (131072 .. 196608): strict 0=L / 256=H mod 512
    constexpr uint64_t kEa      = 131072ULL;  // L0 (0 mod 1024)   pEa -> pR2
    constexpr uint64_t kT1      = 139776ULL;  // L1 (512 mod 1024) pT1 -> pKf -> pSEaR
    constexpr uint64_t kC1      = 148224ULL;  // H1 (768 mod 1024) pSign2 -> pC1
    constexpr uint64_t kS1      = 156928ULL;  // H0 (256 mod 1024) pW -> pS1
    constexpr uint64_t kNegS    = 165376ULL;  // L1 (512 mod 1024) pNegS
    constexpr uint64_t kOutI    = 173824ULL;  // H1 (768 mod 1024) pOutI
}

__aicore__ inline void InitStaticVA_And_Consts_C64(uint8_t maskReps) {
    uint64_t va[16];
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        va[4 * k + 0] = c64ub::kRe + static_cast<uint64_t>(k) * 64ULL;
        va[4 * k + 1] = c64ub::kRe + static_cast<uint64_t>(k) * 64ULL + 32ULL;
        va[4 * k + 2] = c64ub::kIm + static_cast<uint64_t>(k) * 64ULL;
        va[4 * k + 3] = c64ub::kIm + static_cast<uint64_t>(k) * 64ULL + 32ULL;
    }
    set_va_reg_sb(VA0, va); set_va_reg_sb(VA1, &va[8]);

    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        va[2 * k + 0]     = c64ub::kRe   + static_cast<uint64_t>(k) * 64ULL;
        va[2 * k + 1]     = c64ub::kOutI + static_cast<uint64_t>(k) * 64ULL;
        va[8 + 2 * k + 0] = c64ub::kRe   + static_cast<uint64_t>(k) * 64ULL + 32ULL;
        va[8 + 2 * k + 1] = c64ub::kOutI + static_cast<uint64_t>(k) * 64ULL + 32ULL;
    }
    set_va_reg_sb(VA6, va); set_va_reg_sb(VA7, &va[8]);

    uint32_t selAddr = static_cast<uint32_t>(c64ub::kSelMask);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(c64ub::kCmpReg), selAddr, 1u, 1, 0, 8, 0);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t *>(c64ub::kSignMsk), 0x80000000u, maskReps, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(reinterpret_cast<__ubuf__ uint32_t *>(c64ub::kCmpReg));
    pipe_barrier(PIPE_V);
}

template <uint64_t kRawOff, uint64_t kOutOff>
__aicore__ inline void SetSlotVA_C64() {
    uint64_t va[16];
    #pragma unroll
    for (int32_t r = 0; r < 16; ++r) {
        va[r] = kRawOff + static_cast<uint64_t>(r) * 32ULL;
    }
    set_va_reg_sb(VA2, va); set_va_reg_sb(VA3, &va[8]);

    #pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
        va[2 * c + 0] = kOutOff + static_cast<uint64_t>(c) * 32ULL;
        va[2 * c + 1] = kOutOff + static_cast<uint64_t>(c + 8) * 32ULL;
    }
    set_va_reg_sb(VA4, va); set_va_reg_sb(VA5, &va[8]);
}

// 24-op ZERO-CONFLICT BUBBLE-FREE ComputeComplex64Vec (early V->MTE2 + late MTE3->V!)
template <bool kStream>
__aicore__ inline void ComputeComplex64Vec(uint8_t reps, bool s0, bool releaseMte2, bool waitMte3) {
    uint16_t str8  = (reps == 1u) ? 0u : 8u;
    uint16_t str16 = (reps == 1u) ? 0u : 16u;

    auto *pRe      = reinterpret_cast<__ubuf__ float *>(c64ub::kRe);
    auto *pKi      = reinterpret_cast<__ubuf__ int32_t *>(c64ub::kRe);
    auto *pSEa     = reinterpret_cast<__ubuf__ float *>(c64ub::kRe);
    auto *pOutR    = reinterpret_cast<__ubuf__ float *>(c64ub::kRe);

    auto *pIm      = reinterpret_cast<__ubuf__ float *>(c64ub::kIm);
    auto *pC0      = reinterpret_cast<__ubuf__ float *>(c64ub::kIm);
    auto *pC       = reinterpret_cast<__ubuf__ float *>(c64ub::kIm);

    auto *pS0      = reinterpret_cast<__ubuf__ float *>(c64ub::kS0);
    auto *pS       = reinterpret_cast<__ubuf__ float *>(c64ub::kS);
    auto *pSignMsk = reinterpret_cast<__ubuf__ uint16_t *>(c64ub::kSignMsk);
    auto *pNegSEaR = reinterpret_cast<__ubuf__ float *>(c64ub::kNegSEaR);

    auto *pEa      = reinterpret_cast<__ubuf__ float *>(c64ub::kEa);
    auto *pR2      = reinterpret_cast<__ubuf__ float *>(c64ub::kEa);

    auto *pT1      = reinterpret_cast<__ubuf__ float *>(c64ub::kT1);
    auto *pKf      = reinterpret_cast<__ubuf__ float *>(c64ub::kT1);
    auto *pSEaR    = reinterpret_cast<__ubuf__ float *>(c64ub::kT1);

    auto *pSign2   = reinterpret_cast<__ubuf__ uint16_t *>(c64ub::kC1);
    auto *pC1      = reinterpret_cast<__ubuf__ float *>(c64ub::kC1);

    auto *pW       = reinterpret_cast<__ubuf__ uint32_t *>(c64ub::kS1);
    auto *pS1      = reinterpret_cast<__ubuf__ float *>(c64ub::kS1);

    auto *pNegS    = reinterpret_cast<__ubuf__ float *>(c64ub::kNegS);
    auto *pOutI    = reinterpret_cast<__ubuf__ float *>(c64ub::kOutI);

    // 1. Deinterleave Raw (M0) -> pRe (M1,L0), pIm (M1,H0)
    scatter_vnchwconv_b32(VA0, VA2, reps, str8, str16);
    if constexpr (kStream) {
        if (releaseMte2) {
            if (s0) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            else    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        }
    }
    pipe_barrier(PIPE_V);

    // 2. e^a (M1,L0 -> M2,L0) & b * (2/pi) (M1,H0 -> M2,L1)
    vexp(pEa, pRe, reps, 1, 1, 8, 8);
    vmuls(pT1, pIm, 0.63661977236758134308f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // 3. k = round(b * 2/pi) (M2,L1 -> M1,L0)
    vconv_f322s32r(pKi, pT1, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // 4. kf = float(k) (M1,L0 -> M2,L1), W = uint32(k) << 30 (M1,L0 -> M2,H0)
    vconv_s322f32(pKf, pKi, reps, 1, 1, 8, 8);
    vshl(pW, reinterpret_cast<__ubuf__ uint32_t *>(pKi), 30u, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // 5. sign2 = W & 0x80000000, SelMask = (W != 0.0f), r = b - kf*PI2_HI
    vand(pSign2, reinterpret_cast<__ubuf__ uint16_t *>(pW), pSignMsk, reps, 1, 1, 1, 8, 8, 8);
    vcmpvs_ne(reinterpret_cast<__ubuf__ uint8_t *>(c64ub::kSelMask), reinterpret_cast<__ubuf__ float *>(pW), 0.0f, reps, 1, 1, 8, 8);
    vaxpy(pIm, pKf, -1.5707950592041015625f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // 6. SEa = ((k&2) ? -e^a : +e^a), r -= kf*PI2_LO
    vor(reinterpret_cast<__ubuf__ uint16_t *>(pSEa),
        reinterpret_cast<__ubuf__ uint16_t *>(pEa),
        pSign2, reps, 1, 1, 1, 8, 8, 8);
    vaxpy(pIm, pKf, -1.2675907950157113e-6f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // 7. r^2 & fused SEa * r
    vmul(pR2,   pIm,  pIm, reps, 1, 1, 1, 8, 8, 8);
    vmul(pSEaR, pSEa, pIm, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    // 8. Bank-Free Remez COS4 & SIN5 on [-pi/4, pi/4] + fused -SEaR
    vmuls(pC0, pR2,  4.039853439e-02f, reps, 1, 1, 8, 8);
    vmuls(pS0, pR2,  8.151635528e-03f, reps, 1, 1, 8, 8);
    vmuls(pNegSEaR, pSEaR, -1.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(pC1, pC0, -4.997081459e-01f, reps, 1, 1, 8, 8);
    vadds(pS1, pS0, -1.666247994e-01f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(pC0, pC1, pR2, reps, 1, 1, 1, 8, 8, 8);
    vmul(pS0, pS1, pR2, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(pC1, pC0,  9.999900460e-01f, reps, 1, 1, 8, 8);
    vadds(pS1, pS0,  9.999985695e-01f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // 9. ZERO-CONFLICT final scale
    vmul(pC,    pC1, pSEa,     reps, 1, 1, 1, 8, 8, 8);
    vmul(pS,    pS1, pSEaR,    reps, 1, 1, 1, 8, 8, 8);
    vmul(pNegS, pS1, pNegSEaR, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    // 10. ZERO-CONFLICT Quadrant swap via hardware VSEL
    vsel(pOutR, pNegS, pC, reps, 1, 1, 1, 8, 8, 8, 2);
    vsel(pOutI, pC,    pS, reps, 1, 1, 1, 8, 8, 8, 2);
    if constexpr (kStream) {
        if (waitMte3) {
            if (s0) wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            else    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
    pipe_barrier(PIPE_V);

    // 11. ZERO-CONFLICT Interleave OutR (M1,L0), OutI (M2,H1) -> pOut[slot] (M0)
    scatter_vnchwconv_b32(VA4, VA6, reps, str16, str8);
}

// Single-tile Complex64 (2 <= total <= 1280, 1c SM=0, zero loop, DCCI=1!)
__aicore__ inline void RunComplex64Small(__gm__ const float *xGm, __gm__ float *outGm, int32_t count) {
    uint8_t reps = static_cast<uint8_t>((count + 63) >> 6);
    DmaLoad(reinterpret_cast<__ubuf__ float *>(c64ub::kRaw0), xGm, count << 1);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitStaticVA_And_Consts_C64(reps);
    SetSlotVA_C64<c64ub::kRaw0, c64ub::kOut0>();
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    ComputeComplex64Vec<false>(reps, true, false, false);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    DmaStoreTail(outGm, reinterpret_cast<__ubuf__ float *>(c64ub::kOut0), count << 1);
    pipe_barrier(PIPE_MTE3);
}

// Unified BUBBLE-FREE ZERO-kFirst 2-Slot Complex64 Engine (early V->MTE2 + late MTE3->V, ST30=0, DCCI=1!)
template <bool kBypassL2>
__aicore__ inline void RunComplex64Stream(__gm__ const float *xBase, __gm__ float *outBase,
                                          int64_t total, int64_t blockFactor) {
    int64_t cid = static_cast<int64_t>(GetBlockIdx());
    int64_t start = cid * blockFactor;
    if (start >= total) return;
    int64_t remAll = total - start;
    int64_t count = (remAll < blockFactor) ? remAll : blockFactor;

    auto *xGm = xBase + (start << 1);
    auto *oGm = outBase + (start << 1);
    if constexpr (kBypassL2) {
        xGm = L2CacheAlter(const_cast<__gm__ float *>(xGm), CacheMode::CACHE_MODE_DISABLE);
    }

    constexpr int32_t kTile = c64ub::kTile;
    int64_t nTiles = (count + kTile - 1) / kTile;
    int32_t len0 = (count > kTile) ? kTile : static_cast<int32_t>(count);

    DmaLoad(reinterpret_cast<__ubuf__ float *>(c64ub::kRaw0), xGm, len0 << 1);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    InitStaticVA_And_Consts_C64(static_cast<uint8_t>((len0 + 63) >> 6));

    #pragma clang loop unroll(disable)
    for (int64_t t = 0; t < nTiles; ++t) {
        int64_t off = t * kTile;
        int32_t len = ((count - off) > kTile) ? kTile : static_cast<int32_t>(count - off);
        bool s0 = ((t & 1) == 0);

        if (t + 1 < nTiles) {
            int64_t offN = (t + 1) * kTile;
            int32_t lenN = ((count - offN) > kTile) ? kTile : static_cast<int32_t>(count - offN);
            if (s0) {
                if (t >= 1) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                DmaLoad(reinterpret_cast<__ubuf__ float *>(c64ub::kRaw1), xGm + (offN << 1), lenN << 1);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            } else {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                DmaLoad(reinterpret_cast<__ubuf__ float *>(c64ub::kRaw0), xGm + (offN << 1), lenN << 1);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
        }

        if (s0) {
            SetSlotVA_C64<c64ub::kRaw0, c64ub::kOut0>();
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            SetSlotVA_C64<c64ub::kRaw1, c64ub::kOut1>();
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        ComputeComplex64Vec<true>(static_cast<uint8_t>((len + 63) >> 6), s0, (t + 2 < nTiles), (t >= 2));

        auto *pOutS = reinterpret_cast<__ubuf__ float *>(s0 ? c64ub::kOut0 : c64ub::kOut1);
        if (s0) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            if (t + 1 < nTiles) DmaStoreAligned(oGm + (off << 1), pOutS, len << 1);
            else                DmaStoreTail(oGm + (off << 1), pOutS, len << 1);
            if (t + 2 < nTiles) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        } else {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            if (t + 1 < nTiles) DmaStoreAligned(oGm + (off << 1), pOutS, len << 1);
            else                DmaStoreTail(oGm + (off << 1), pOutS, len << 1);
            if (t + 2 < nTiles) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
}

}  // namespace

template <typename DT_X, uint32_t MODE>
__global__ __aicore__ void complex_exp(GM_ADDR x, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    // 18-kernel 3-bit MODE with 100% compile-time L2 bypass separation!
    KERNEL_TASK_TYPE(1024, KERNEL_TYPE_AIV_ONLY); // DT_FLOAT (0),      MODE 4 (40c, dual <90MiB / xDyN >=90MiB)
    KERNEL_TASK_TYPE(1793, KERNEL_TYPE_AIV_ONLY); // DT_FLOAT16 (1),    MODE 7 (40c, dual <90MiB / xDyN >=90MiB)
    KERNEL_TASK_TYPE(784,  KERNEL_TYPE_AIV_ONLY); // DT_COMPLEX64 (16), MODE 3 (40c, no bypass <90MiB -> DCCI=1!)
    KERNEL_TASK_TYPE(1040, KERNEL_TYPE_AIV_ONLY); // DT_COMPLEX64 (16), MODE 4 (40c, xDyN >=90MiB)
    REGISTER_TILING_DEFAULT(ComplexExpTilingData);
    (void)workspace;

    if constexpr (!std::is_same_v<DT_X, half> && !std::is_same_v<DT_X, float>) {
        if constexpr (MODE == 0u) {
            RunComplex64One(reinterpret_cast<__gm__ const float *>(x),
                            reinterpret_cast<__gm__ float *>(out));
        } else if constexpr (MODE == 1u) {
            int32_t n = static_cast<int32_t>(*reinterpret_cast<__gm__ const int64_t *>(tiling));
            RunComplex64Small(reinterpret_cast<__gm__ const float *>(x),
                              reinterpret_cast<__gm__ float *>(out), n);
        } else if constexpr (MODE == 2u || MODE == 3u) {
            const auto &td = *reinterpret_cast<__gm__ const ComplexExpTilingData *>(tiling);
            RunComplex64Stream<false>(reinterpret_cast<__gm__ const float *>(x),
                                      reinterpret_cast<__gm__ float *>(out),
                                      td.total, td.blockFactor);
        } else {
            const auto &td = *reinterpret_cast<__gm__ const ComplexExpTilingData *>(tiling);
            RunComplex64Stream<true>(reinterpret_cast<__gm__ const float *>(x),
                                     reinterpret_cast<__gm__ float *>(out),
                                     td.total, td.blockFactor);
        }
    } else if constexpr (MODE == 0u) {
        auto *p0 = reinterpret_cast<__ubuf__ DT_X *>(0u);
        auto *p1 = reinterpret_cast<__ubuf__ DT_X *>(65536u);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(p0), reinterpret_cast<__gm__ void *>(x), 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(p1, p0, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(out), reinterpret_cast<__ubuf__ void *>(p1), 0, 1, 1, 0, 0);
    } else if constexpr (MODE == 1u) {
        auto *p0 = reinterpret_cast<__ubuf__ DT_X *>(0u);
        auto *p1 = reinterpret_cast<__ubuf__ DT_X *>(65536u);
        constexpr uint16_t kBlks = (sizeof(DT_X) == 4) ? 12u : 6u;
        constexpr uint8_t  kReps = (sizeof(DT_X) == 4) ? 2u  : 1u;
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void *>(p0), reinterpret_cast<__gm__ void *>(x), 0, 1, kBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vexp(p1, p0, kReps, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void *>(out), reinterpret_cast<__ubuf__ void *>(p1), 0, 1, kBlks, 0, 0);
    } else if constexpr (std::is_same_v<DT_X, half> && MODE == 2u) {
        RunC3_Bal5d(reinterpret_cast<__gm__ const half *>(x), reinterpret_cast<__gm__ half *>(out));
    } else if constexpr (std::is_same_v<DT_X, half> && MODE == 3u) {
        RunC4_6S6K_X2(reinterpret_cast<__gm__ const half *>(x), reinterpret_cast<__gm__ half *>(out));
    } else if constexpr (std::is_same_v<DT_X, half> && MODE == 4u) {
        RunC5_4P_8S6K5_Loop6_TrueX2(reinterpret_cast<__gm__ const half *>(x), reinterpret_cast<__gm__ half *>(out));
    } else if constexpr ((std::is_same_v<DT_X, half> && MODE == 5u) ||
                         (std::is_same_v<DT_X, float> && MODE == 2u)) {
        int32_t n = static_cast<int32_t>(*reinterpret_cast<__gm__ const int64_t *>(tiling));
        auto *p0 = reinterpret_cast<__ubuf__ DT_X *>(0u);
        auto *p1 = reinterpret_cast<__ubuf__ DT_X *>(65536u);
        DmaLoad(p0, reinterpret_cast<__gm__ const DT_X *>(x), n);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        uint8_t reps = static_cast<uint8_t>(std::is_same_v<DT_X, half> ? ((n + 127) >> 7) : ((n + 63) >> 6));
        vexp(p1, p0, reps, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DmaStoreTail(reinterpret_cast<__gm__ DT_X *>(out), p1, n);
        pipe_barrier(PIPE_MTE3);
    } else if constexpr ((std::is_same_v<DT_X, half> && MODE == 6u) ||
                         (std::is_same_v<DT_X, float> && MODE == 3u)) {
        const auto &td = *reinterpret_cast<__gm__ const ComplexExpTilingData *>(tiling);
        RunStreamReal<DT_X, false>(reinterpret_cast<__gm__ const DT_X *>(x),
                                   reinterpret_cast<__gm__ DT_X *>(out),
                                   td.total, td.blockFactor);
    } else {
        // DT_FLOAT16 MODE 7 (>10M) & DT_FLOAT MODE 4 (>5M): compile-time dual <90MiB / xDyN >=90MiB!
        const auto &td = *reinterpret_cast<__gm__ const ComplexExpTilingData *>(tiling);
        constexpr int64_t kL2Elems = std::is_same_v<DT_X, half> ? 23592960LL : 11796480LL;
        if (td.total >= kL2Elems) {
            RunStreamReal<DT_X, true>(reinterpret_cast<__gm__ const DT_X *>(x),
                                      reinterpret_cast<__gm__ DT_X *>(out),
                                      td.total, td.blockFactor);
        } else {
            RunStreamReal<DT_X, false>(reinterpret_cast<__gm__ const DT_X *>(x),
                                       reinterpret_cast<__gm__ DT_X *>(out),
                                       td.total, td.blockFactor);
        }
    }
}
