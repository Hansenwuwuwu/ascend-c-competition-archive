#pragma once
// Native FP32 512x512 Asymmetric 6-Pass All-Cube Engine (V6b: 0 B WS, 0 SyncAll, L2_W = 96.0 MiB exact)
//   Why Asymmetric 6-Pass Order B (Col-32 -> Row-32) beats both 5-Pass and 7-Pass on Ascend 910B4:
//     - Pass 1 (AIC, _BPGM field -> out): Fused 22-bit Hybrid Outer 32x32 Fwd (s = 4*gv_q + gu_q, nSize=128 = 512 B -> 1.00x L2_W!)
//       Overlaps core-needed M16 weight prefetch during Pass 1's last 2 tiles!
//     - Super-Pipelined 2-Slab Interleaved Center (s = 4*gv_q + gu_q, 4x(128x32x32), 3-ahead, ZERO SyncAll):
//       * Pass 2 (AIC): unitFlag=3 Streaming L0A Row-M16 + -I_32 + 4-call Col-M16 -> GM (nSize=128 = 512 B)
//       * Pass 3 (AIV): Pre-built dual-slot BuildAD + Double-Buffered 32 KiB DMA || 0% BG-Collision Quartet Filter
//       * Pass 4 (AIC): unitFlag=3 Streaming L0A Row-M16_inv + -I_32 + 4-call Col-M16_inv -> GM (nSize=128 = 512 B)
//     - Pass 5 (AIC, out -> out via 7-slot ring-buffered balanced rounds): Pure-FP32 Inv Col-32 (4x dValue=128 -> 2x Mmad -> 1x Fix 512x32)
//     - Pass 6 (AIC, out -> out IN-PLACE, ZERO AicBarrierMte2!): Pure-FP32 Inv Row-32 (2x dValue=16 -> 2x unitFlag=3 Mmad -> contiguous 64 KiB Fix!)
// Covers DTYPE_MODE == 1 (fp32), N == 512, M == 512, any B >= 1, Bh in {1, B}, norm in {0, 1}.

#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"

namespace fps_f32_512 {
using namespace AscendC;

template <bool BH_ONE>
class KernelF32_512 {
public:
  static constexpr uint32_t N = 512U;
  static constexpr uint64_t PLANE = 512ULL * 512ULL;
  static constexpr uint32_t SLAB_FLOATS = 16384U;      // 64 KiB
  static constexpr uint32_t HALF_SLAB_FLOATS = 8192U;  // 32 KiB
  static constexpr uint32_t P5_SLOTS = 7U;             // 7 x 64 KiB = 448 KiB <= 508 KiB L1
  static constexpr uint64_t BPGM_OFFSET = 0x100000000000ULL;

  // Payload offsets in uint32_t / float words (54,272 words = 212.0 KiB << 256 KiB):
  static constexpr uint32_t OFF_R32_FWD_F32    = 0U;      //  1024 f ( 4 KiB, L0A ZZ)
  static constexpr uint32_t OFF_R32_INV_F32    = 1024U;   //  1024 f ( 4 KiB, L0A ZZ: Pass 5 Inv Col-32)
  static constexpr uint32_t OFF_R32_FWD_F16    = 2048U;   //  1024 f ( 4 KiB = 2048 h, L0A ZZ: hi @+0, lo @+1024)
  static constexpr uint32_t OFF_R32_INV_P6_F32 = 3072U;   //  1024 f ( 4 KiB, L0A ZZ: Pass 6 Inv Row-32; x1024 if !norm)
  static constexpr uint32_t OFF_NEG_I32_F16    = 4096U;   //   512 f ( 2 KiB = 1024 h, symmetric ZZ/ZN)
  static constexpr uint32_t OFF_M16_FWD_F32    = 4608U;   // 16384 f (64 KiB: 16 x 1024 f, L0B ZN for M16_fwd^T)
  static constexpr uint32_t OFF_M16_INV_F32    = 20992U;  // 16384 f (64 KiB: 16 x 1024 f, L0B ZN for M16_inv^T)
  static constexpr uint32_t OFF_M16_FWD_F16    = 37376U;  // 16384 f (64 KiB: 16 x 2048 h, L0A ZZ)
  static constexpr uint32_t AIC_W_FLOATS       = 53760U;  // 210 KiB
  static constexpr uint32_t OFF_AIV_TBL        = 53760U;  //   512 u32 (2 KiB: idxV[256] + idxNegV[256])
  static constexpr uint32_t AIV_TBL_WORDS      = 512U;

  __aicore__ inline void Run(GM_ADDR field, GM_ADDR h, GM_ADDR out, GM_ADDR tilingAddr,
                             const FusedPropStepTilingHeader &t) {
    const uint32_t B = t.B;
    const uint32_t norm = t.norm;
    const uint32_t blocks = t.usedCores;
    if ASCEND_IS_AIC {
      RunCube(field, out, tilingAddr, static_cast<uint32_t>(GetBlockIdx()), blocks, B);
    }
    if ASCEND_IS_AIV {
      const uint32_t ratio = static_cast<uint32_t>(GetTaskRation());
      const uint32_t group = static_cast<uint32_t>(GetBlockIdx()) / ratio;
      const uint32_t sub   = static_cast<uint32_t>(GetSubBlockIdx());
      RunVec(h, out, tilingAddr, group, sub, blocks, B, norm);
    }
  }

private:
  // =========================================================================
  // Shared Slab Schedule: 16 * B slabs, s = 4*gv_q + gu_q, s-major / b-minor
  // =========================================================================
  __aicore__ inline void GetRange(uint32_t total, uint32_t group, uint32_t blocks,
                                  uint32_t &startOut, uint32_t &countOut) {
    const uint32_t base = total / blocks;
    const uint32_t rem  = total % blocks;
    countOut = base + ((group < rem) ? 1U : 0U);
    startOut = group * base + ((group < rem) ? group : rem);
  }

  __aicore__ inline void DecodeSlab(uint32_t ti, uint32_t B, uint32_t &sOut, uint32_t &bOut) {
    const uint32_t sRaw = ti / B;
    bOut = ti - sRaw * B;
    sOut = sRaw;
  }

  // =========================================================================
  // AIC Hardware Primitives
  // =========================================================================
  __aicore__ inline void AicBarrierFix() {
    CrossCoreSetFlag<0, PIPE_FIX>(7U);
    CrossCoreWaitFlag<0>(7U);
  }

  __aicore__ inline void AicBarrierMte2() {
    CrossCoreSetFlag<0, PIPE_MTE2>(7U);
    CrossCoreWaitFlag<0>(7U);
  }

  __aicore__ inline void RawFixGm(const GlobalTensor<float> &dstGm, uint64_t dstOff,
                                  const LocalTensor<float> &srcL0C,
                                  uint16_t nSize, uint16_t mSize,
                                  uint32_t dstStride, uint16_t srcStride, uint8_t unitFlag) {
    copy_matrix_cc_to_gm(const_cast<__gm__ float *>(dstGm.GetPhyAddr()) + dstOff,
                         (__cc__ float *)(srcL0C.GetPhyAddr()),
                         0, nSize, mSize, dstStride, srcStride, unitFlag,
                         QuantMode_t::NoQuant, 0, false, true);
  }

  __aicore__ inline void RawFixGmStrips(const GlobalTensor<float> &dstGm, uint64_t dstOff,
                                        const LocalTensor<float> &srcL0C,
                                        uint16_t nSize, uint16_t mSize,
                                        uint32_t dstStride32B, uint16_t srcStride, uint8_t unitFlag) {
    copy_matrix_cc_to_gm(const_cast<__gm__ float *>(dstGm.GetPhyAddr()) + dstOff,
                         (__cc__ float *)(srcL0C.GetPhyAddr()),
                         0, nSize, mSize, dstStride32B, srcStride, unitFlag,
                         QuantMode_t::NoQuant, 0, false, false);
  }

  __aicore__ inline void FixpipeL1NzRaw(const LocalTensor<half> &dstL1, const LocalTensor<float> &srcL0C,
                                        uint16_t nSize, uint16_t mSize,
                                        uint32_t dstStride32B, uint16_t srcStride, uint8_t unitFlag) {
    copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half *>(dstL1.GetPhyAddr()),
                           reinterpret_cast<__cc__ float *>(srcL0C.GetPhyAddr()),
                           0, nSize, mSize, dstStride32B, srcStride, unitFlag,
                           QuantMode_t::F322F16, 0, false, false);
  }

  __aicore__ inline void Load32x32_F32(const LocalTensor<float> &dst, const LocalTensor<float> &src) {
    LoadData2DParams ld{};
    ld.repeatTimes = 8U;
    ld.srcStride = 1U;
    LoadData(dst, src, ld);
  }

  __aicore__ inline void Load32x32_F16(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    LoadData2DParams ld{};
    ld.repeatTimes = 4U;
    ld.srcStride = 1U;
    LoadData(dst, src, ld);
  }

  __aicore__ inline void LoadL0A32Trans_F16(const LocalTensor<half> &dst, const LocalTensor<half> &src) {
    LoadData2DParams ld{};
    ld.repeatTimes = 2U;
    ld.srcStride = 2U;
    ld.ifTranspose = true;
    LoadData(dst[0U],   src[0U],   ld);
    LoadData(dst[512U], src[256U], ld);
  }

  __aicore__ inline void LoadL0B32x512Swiz_F16(const LocalTensor<half> &dstL0B, const LocalTensor<half> &srcL1) {
    img2colv2_cbuf_to_cb(reinterpret_cast<__cb__ half *>(dstL0B.GetPhyAddr()),
                         reinterpret_cast<__cbuf__ half *>(srcL1.GetPhyAddr()),
                         512U, 32U, 0U, 0U, 1U, 1U, 32U, 1U, 1U, 1U, false, false, false, true, 16U);
  }

  template <bool SPLIT_HALVES>
  __aicore__ inline void LoadOuterH0(const LocalTensor<float> &l0b, const LocalTensor<float> &l1Src) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 16U; tp.srcStride = 1U; tp.dstFracGap = 15U;
    LoadDataWithTranspose(l0b[0U],    l1Src[0U],                           tp);
    LoadDataWithTranspose(l0b[4096U], l1Src[SPLIT_HALVES ? 8192U : 4096U], tp);
  }

  template <bool SPLIT_HALVES>
  __aicore__ inline void LoadOuterH1(const LocalTensor<float> &l0b, const LocalTensor<float> &l1Src) {
    LoadData2dTransposeParams tp{};
    tp.repeatTimes = 16U; tp.srcStride = 1U; tp.dstFracGap = 15U;
    LoadDataWithTranspose(l0b[8192U],  l1Src[SPLIT_HALVES ? 4096U : 8192U], tp);
    LoadDataWithTranspose(l0b[12288U], l1Src[12288U],                       tp);
  }

  // =========================================================================
  // Pass 1: Fused 22-bit Hybrid Outer 2D 32x32 Fwd (fieldBp -> 16 slabs s=4*gv_q+gu_q)
  // =========================================================================
  __aicore__ inline void Outer32x32HybridStep(bool firstTile,
                                              const LocalTensor<float> &l0aR32f32,
                                              const LocalTensor<half>  &l0aNegI,
                                              const LocalTensor<half>  &l0aR32hi,
                                              const LocalTensor<half>  &l0aR32lo,
                                              const LocalTensor<float> &l0b_f,
                                              const LocalTensor<half>  &l0b_h,
                                              const LocalTensor<float> &l0c_in,
                                              const LocalTensor<float> &l0c_out,
                                              const LocalTensor<half>  &l1RawHi,
                                              const LocalTensor<half>  &l1SwizLo) {
    LoadData2DParams ldH16{}; ldH16.repeatTimes = 16U; ldH16.srcStride = 2U; ldH16.ifTranspose = true;
    LoadData2DParams ldH32{}; ldH32.repeatTimes = 32U; ldH32.srcStride = 2U; ldH32.ifTranspose = true;
    MmadParams mm32u{}; mm32u.m = 32; mm32u.n = 256; mm32u.k = 32; mm32u.cmatrixInitVal = true;  mm32u.unitFlag = 3;
    MmadParams mmN16{}; mmN16.m = 32; mmN16.n = 256; mmN16.k = 32; mmN16.cmatrixInitVal = false; mmN16.unitFlag = 0;
    MmadParams mm0{};   mm0.m = 32;   mm0.n = 512;   mm0.k = 32;   mm0.cmatrixInitVal = true;    mm0.unitFlag = 0;
    MmadParams mm1{};   mm1.m = 32;   mm1.n = 512;   mm1.k = 32;   mm1.cmatrixInitVal = false;   mm1.unitFlag = 0;

    if (!firstTile) WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::MTE1_M>(1);
    Mmad(l0c_in[8192U], l0aR32f32, l0b_f[8192U], mm32u);
    SetFlag<HardEvent::M_MTE1>(1);
    FixpipeL1NzRaw(l1RawHi[8192U], l0c_in[8192U], 256, 32, 32, 32, 3);
    SetFlag<HardEvent::FIX_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(2);

    WaitFlag<HardEvent::MTE1_M>(0);
    Mmad(l0c_in[0U], l0aR32f32, l0b_f[0U], mm32u);
    SetFlag<HardEvent::M_MTE1>(0);
    FixpipeL1NzRaw(l1RawHi[0U], l0c_in[0U], 256, 32, 32, 32, 3);
    SetFlag<HardEvent::FIX_MTE1>(0);
    SetFlag<HardEvent::FIX_M>(1);

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(1);
    LoadData(l0b_h[8192U],  l1RawHi[8192U],        ldH16);
    LoadData(l0b_h[12288U], l1RawHi[8192U + 256U], ldH16);
    SetFlag<HardEvent::MTE1_M>(3);

    WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::MTE1_M>(3);
    Mmad(l0c_in[8192U], l0aNegI, l0b_h[8192U], mmN16);

    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    LoadData(l0b_h[0U],    l1RawHi[0U],   ldH16);
    LoadData(l0b_h[4096U], l1RawHi[256U], ldH16);
    SetFlag<HardEvent::MTE1_M>(2);

    LoadL0B32x512Swiz_F16(l0b_h[16384U], l1RawHi);
    SetFlag<HardEvent::MTE1_M>(4);

    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::MTE1_M>(2);
    Mmad(l0c_in[0U], l0aNegI, l0b_h[0U], mmN16);
    SetFlag<HardEvent::M_FIX>(2);
    SetFlag<HardEvent::M_MTE1>(2);

    WaitFlag<HardEvent::M_FIX>(2);
    #pragma unroll
    for (uint32_t r = 0U; r < 32U; ++r) {
      FixpipeL1NzRaw(l1SwizLo[r * 512U], l0c_in[r * 16U], 512, 1, 1, 32, 0);
    }
    SetFlag<HardEvent::FIX_MTE1>(2);
    SetFlag<HardEvent::FIX_M>(0);

    if (!firstTile) WaitFlag<HardEvent::FIX_M>(3);
    WaitFlag<HardEvent::MTE1_M>(4);
    Mmad(l0c_out, l0aR32hi, l0b_h[16384U], mm0);
    Mmad(l0c_out, l0aR32lo, l0b_h[16384U], mm1);
    SetFlag<HardEvent::M_MTE1>(3);

    WaitFlag<HardEvent::M_MTE1>(2);
    WaitFlag<HardEvent::FIX_MTE1>(2);
    LoadData(l0b_h[0U],    l1SwizLo[0U],   ldH32);
    LoadData(l0b_h[8192U], l1SwizLo[256U], ldH32);
    SetFlag<HardEvent::MTE1_M>(5);

    WaitFlag<HardEvent::MTE1_M>(5);
    Mmad(l0c_out, l0aR32hi, l0b_h[0U], mm1);
    SetFlag<HardEvent::M_FIX>(3);
    SetFlag<HardEvent::M_MTE1>(4);
  }

  __aicore__ inline void ReadPass1Tile(const LocalTensor<float> &l1Dst,
                                       const GlobalTensor<float> &fieldBpGm,
                                       uint32_t b, uint32_t a) {
    Nd2NzParams nd{};
    nd.ndNum = 1; nd.nValue = 16; nd.dValue = 256;
    nd.srcDValue = 8192; nd.dstNzC0Stride = 16; nd.dstNzNStride = 1;
    const uint64_t base = static_cast<uint64_t>(b) * PLANE + static_cast<uint64_t>(a) * 512ULL;
    DataCopy(l1Dst[0U],     fieldBpGm[base],                            nd);
    DataCopy(l1Dst[4096U],  fieldBpGm[base + 16ULL * 8192ULL],          nd);
    DataCopy(l1Dst[8192U],  fieldBpGm[base + 256ULL],                   nd);
    DataCopy(l1Dst[12288U], fieldBpGm[base + 16ULL * 8192ULL + 256ULL], nd);
  }

  __aicore__ inline void LoadCoreM16Weights(const LocalTensor<float> &l1All_f,
                                            const GlobalTensor<float> &tblGm,
                                            uint32_t myStart, uint32_t myCount, uint32_t B) {
    if (myCount == 0U) return;
    uint32_t sMin = 0U, bTmp = 0U, sMax = 0U;
    DecodeSlab(myStart, B, sMin, bTmp);
    DecodeSlab(myStart + myCount - 1U, B, sMax, bTmp);
    uint32_t gvMask = 0U, guMask = 0U;
    for (uint32_t sIdx = sMin; sIdx <= sMax; ++sIdx) {
      gvMask |= (1U << (sIdx >> 2U));
      guMask |= (1U << (sIdx & 3U));
    }
    for (uint32_t q = 0U; q < 4U; ++q) {
      if (gvMask & (1U << q)) {
        DataCopy(l1All_f[OFF_M16_FWD_F32 + q * 4096U], tblGm[OFF_M16_FWD_F32 + q * 4096U], 4096U);
        DataCopy(l1All_f[OFF_M16_INV_F32 + q * 4096U], tblGm[OFF_M16_INV_F32 + q * 4096U], 4096U);
      }
      if (guMask & (1U << q)) {
        DataCopy(l1All_f[OFF_M16_FWD_F16 + q * 4096U], tblGm[OFF_M16_FWD_F16 + q * 4096U], 4096U);
      }
    }
    SetFlag<HardEvent::MTE2_MTE1>(7);
  }

  __aicore__ inline void RunPass1(const GlobalTensor<float> &fieldBpGm,
                                  const GlobalTensor<float> &outGm,
                                  const GlobalTensor<float> &tblGm,
                                  uint32_t group, uint32_t blocks, uint32_t B,
                                  uint32_t myStart, uint32_t myCount,
                                  const LocalTensor<float> &l1W_f,
                                  const LocalTensor<half>  &l1W_h,
                                  const LocalTensor<float> &l0a_f,
                                  const LocalTensor<half>  &l0a_h,
                                  const LocalTensor<float> &l0b_f,
                                  const LocalTensor<half>  &l0b_h,
                                  const LocalTensor<float> &l0c) {
    uint32_t tStart = 0U, tCount = 0U;
    GetRange(B * 16U, group, blocks, tStart, tCount);
    if (tCount == 0U) {
      LoadCoreM16Weights(l1W_f, tblGm, myStart, myCount, B);
      return;
    }

    LocalTensor<float> l0aR32f32 = l0a_f[0U];
    LocalTensor<half>  l0aNegI   = l0a_h[2048U];
    LocalTensor<half>  l0aR32hi  = l0a_h[3072U];
    LocalTensor<half>  l0aR32lo  = l0a_h[4096U];
    Load32x32_F32(l0aR32f32, l1W_f[OFF_R32_FWD_F32]);
    Load32x32_F16(l0aNegI,   l1W_h[OFF_NEG_I32_F16 * 2U]);
    Load32x32_F16(l0aR32hi,  l1W_h[OFF_R32_FWD_F16 * 2U]);
    Load32x32_F16(l0aR32lo,  l1W_h[OFF_R32_FWD_F16 * 2U + 1024U]);
    SetFlag<HardEvent::MTE1_M>(7);
    WaitFlag<HardEvent::MTE1_M>(7);

    LocalTensor<float> l1In0    = l1W_f[AIC_W_FLOATS];
    LocalTensor<float> l1In1    = l1W_f[AIC_W_FLOATS + 16384U];
    LocalTensor<half>  l1RawHi  = l1W_h[(AIC_W_FLOATS + 32768U) * 2U];
    LocalTensor<half>  l1SwizLo = l1W_h[(AIC_W_FLOATS + 40960U) * 2U];
    LocalTensor<float> l0c_in   = l0c[0U];
    LocalTensor<float> l0c_out  = l0c[16384U];

    ReadPass1Tile(l1In0, fieldBpGm, tStart >> 4U, tStart & 15U);
    SetFlag<HardEvent::MTE2_MTE1>(0);
    if (tCount > 1U) {
      ReadPass1Tile(l1In1, fieldBpGm, (tStart + 1U) >> 4U, (tStart + 1U) & 15U);
      SetFlag<HardEvent::MTE2_MTE1>(1);
    }
    bool m16Queued = false;
    if (tCount <= 2U) {
      LoadCoreM16Weights(l1W_f, tblGm, myStart, myCount, B);
      m16Queued = true;
    }

    WaitFlag<HardEvent::MTE2_MTE1>(0);
    LoadOuterH1<false>(l0b_f, l1In0);
    SetFlag<HardEvent::MTE1_M>(1);
    LoadOuterH0<false>(l0b_f, l1In0);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_M>(0);

    for (uint32_t i = 0U; i < tCount; ++i) {
      const uint32_t ti = tStart + i;
      const uint32_t b = ti >> 4U;
      const uint32_t a = ti & 15U;

      if (i + 2U < tCount) {
        const uint32_t pBank = i & 1U;
        const uint32_t pti = ti + 2U;
        WaitFlag<HardEvent::MTE1_MTE2>(pBank);
        ReadPass1Tile(pBank ? l1In1 : l1In0, fieldBpGm, pti >> 4U, pti & 15U);
        SetFlag<HardEvent::MTE2_MTE1>(pBank);
      } else if (!m16Queued) {
        // Last 2 tiles of Pass 1: MTE2 is idle -> prefetch core-needed M16 weights into l1W_f[4608..53759] for FREE!
        LoadCoreM16Weights(l1W_f, tblGm, myStart, myCount, B);
        m16Queued = true;
      }

      Outer32x32HybridStep(i == 0U, l0aR32f32, l0aNegI, l0aR32hi, l0aR32lo,
                           l0b_f, l0b_h, l0c_in, l0c_out, l1RawHi, l1SwizLo);

      // Write 16 512B-aligned Center slabs s = 4*gv_q + gu_q (nSize=128 = 512 B -> 1.00x L2_W!)
      WaitFlag<HardEvent::M_FIX>(3);
      const uint64_t bBase = static_cast<uint64_t>(b) * PLANE + static_cast<uint64_t>(a) * 128ULL;
      #pragma unroll
      for (uint32_t gv_q = 0U; gv_q < 4U; ++gv_q) {
        #pragma unroll
        for (uint32_t gu_q = 0U; gu_q < 4U; ++gu_q) {
          const uint32_t s = gv_q * 4U + gu_q;
          RawFixGm(outGm, bBase + static_cast<uint64_t>(s) * SLAB_FLOATS,
                   l0c_out[gu_q * 4096U + gv_q * 128U], 128, 8, 2048, 32, 0);
        }
      }
      SetFlag<HardEvent::FIX_M>(3);

      if (i + 1U < tCount) {
        const uint32_t nBank = (i + 1U) & 1U;
        const LocalTensor<float> &l1Next = nBank ? l1In1 : l1In0;
        WaitFlag<HardEvent::MTE2_MTE1>(nBank);
        WaitFlag<HardEvent::M_MTE1>(3);
        LoadOuterH1<false>(l0b_f, l1Next);
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::M_MTE1>(4);
        LoadOuterH0<false>(l0b_f, l1Next);
        SetFlag<HardEvent::MTE1_MTE2>(nBank);
        SetFlag<HardEvent::MTE1_M>(0);
      } else {
        WaitFlag<HardEvent::M_MTE1>(3);
        WaitFlag<HardEvent::M_MTE1>(4);
      }
    }

    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(3);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    if (tCount >= 2U) WaitFlag<HardEvent::MTE1_MTE2>(1);
  }

  // =========================================================================
  // 2-Slab Interleaved Center Engine (s = 4*gv_q + gu_q, 4x(128x32x32), ~1,051 ns/slab!)
  // =========================================================================
  struct CenterTask {
    bool isInv;
    uint32_t ti;
    uint64_t off;
    uint32_t gv_q;
    uint32_t gu_q;
  };

  __aicore__ inline CenterTask MakeCenterTask(bool isInv, uint32_t myStart, uint32_t locIdx, uint32_t B) {
    uint32_t s = 0U, b = 0U;
    DecodeSlab(myStart + locIdx, B, s, b);
    return CenterTask{isInv, locIdx,
                      static_cast<uint64_t>(b) * PLANE + static_cast<uint64_t>(s) * SLAB_FLOATS,
                      s >> 2U, s & 3U};
  }

  __aicore__ inline void ReadCenterSlab(const LocalTensor<float> &l1Dst,
                                        const GlobalTensor<float> &outGm,
                                        uint64_t slabOff) {
    Nd2NzParams nd{};
    nd.ndNum = 8; nd.nValue = 16; nd.dValue = 128;
    nd.srcNdMatrixStride = 2048; nd.srcDValue = 128;
    nd.dstNzC0Stride = 16; nd.dstNzNStride = 1; nd.dstNzMatrixStride = 2048;
    DataCopy(l1Dst, outGm[slabOff], nd);
  }

  template <bool IS_INV>
  __aicore__ inline void CenterStageC(const CenterTask &task, uint32_t slot,
                                      uint32_t &loadedFwdGuQ, uint32_t &loadedInvGuQ,
                                      const GlobalTensor<float> &outGm,
                                      const LocalTensor<half>  &l1W_h,
                                      const LocalTensor<half>  &l1Hi0,
                                      const LocalTensor<half>  &l1Lo0,
                                      const LocalTensor<half>  &l1Hi1,
                                      const LocalTensor<half>  &l1Lo1,
                                      const LocalTensor<half>  &l0a_h,
                                      const LocalTensor<half>  &l0b_h,
                                      const LocalTensor<float> &l0c0,
                                      const LocalTensor<float> &l0c1) {
    const LocalTensor<half>  &l1Hi = (slot == 0U) ? l1Hi0 : l1Hi1;
    const LocalTensor<half>  &l1Lo = (slot == 0U) ? l1Lo0 : l1Lo1;
    const LocalTensor<float> &l0cS = (slot == 0U) ? l0c0  : l0c1;

    bool reloadedGu = false;
    if constexpr (!IS_INV) {
      if (task.gu_q != loadedFwdGuQ) {
        WaitFlag<HardEvent::M_MTE1>(2);
        WaitFlag<HardEvent::M_MTE1>(3);
        #pragma unroll
        for (uint32_t k = 0U; k < 4U; ++k) {
          const uint32_t srcH = OFF_M16_FWD_F16 * 2U + (task.gu_q * 4U + k) * 2048U;
          Load32x32_F16(l0a_h[16384U + k * 2048U],         l1W_h[srcH]);
          Load32x32_F16(l0a_h[16384U + k * 2048U + 1024U], l1W_h[srcH + 1024U]);
        }
        loadedFwdGuQ = task.gu_q;
        reloadedGu = true;
      }
    } else {
      if (task.gu_q != loadedInvGuQ) {
        WaitFlag<HardEvent::M_MTE1>(2);
        WaitFlag<HardEvent::M_MTE1>(3);
        #pragma unroll
        for (uint32_t k = 0U; k < 4U; ++k) {
          const uint32_t srcW = OFF_M16_FWD_F16 * 2U + (task.gu_q * 4U + k) * 2048U;
          LoadL0A32Trans_F16(l0a_h[24576U + k * 2048U],         l1W_h[srcW]);
          LoadL0A32Trans_F16(l0a_h[24576U + k * 2048U + 1024U], l1W_h[srcW + 1024U]);
        }
        loadedInvGuQ = task.gu_q;
        reloadedGu = true;
      }
    }

    MmadParams mmC0{}; mmC0.m = 32; mmC0.n = 128; mmC0.k = 32; mmC0.cmatrixInitVal = true;  mmC0.unitFlag = 0;
    MmadParams mmC1{}; mmC1.m = 32; mmC1.n = 128; mmC1.k = 32; mmC1.cmatrixInitVal = false; mmC1.unitFlag = 0;
    MmadParams mmCu{}; mmCu.m = 32; mmCu.n = 128; mmCu.k = 32; mmCu.cmatrixInitVal = false; mmCu.unitFlag = 3;

    WaitFlag<HardEvent::FIX_M>(2);
    WaitFlag<HardEvent::FIX_MTE1>(1);

    LoadData2DParams ldC{};
    ldC.repeatTimes = 4U;
    ldC.srcStride = 16U;
    ldC.dstGap = IS_INV ? 1U : 0U;
    ldC.ifTranspose = true;

    #pragma unroll
    for (uint32_t gu_loc = 0U; gu_loc < 4U; ++gu_loc) {
      const uint32_t bk = gu_loc & 1U;
      const uint16_t ev = static_cast<uint16_t>(2U + bk);
      const uint32_t aOff = (IS_INV ? 24576U : 16384U) + gu_loc * 2048U;
      const uint32_t bHi = 16384U + bk * 8192U;
      const uint32_t bLo = bHi + 4096U;
      const uint32_t s1  = IS_INV ? 256U : 1024U;
      if (gu_loc >= 2U || !reloadedGu) WaitFlag<HardEvent::M_MTE1>(ev);

      const uint32_t f00 = (gu_loc * 2U + 0U) * 256U;
      const uint32_t f01 = (gu_loc * 2U + 8U) * 256U;
      const uint32_t f10 = (gu_loc * 2U + 1U) * 256U;
      const uint32_t f11 = (gu_loc * 2U + 9U) * 256U;
      LoadData(l0b_h[bHi + 0U],         l1Hi[f00], ldC);
      LoadData(l0b_h[bHi + s1],         l1Hi[f01], ldC);
      LoadData(l0b_h[bHi + 2048U],      l1Hi[f10], ldC);
      LoadData(l0b_h[bHi + 2048U + s1], l1Hi[f11], ldC);
      LoadData(l0b_h[bLo + 0U],         l1Lo[f00], ldC);
      LoadData(l0b_h[bLo + s1],         l1Lo[f01], ldC);
      LoadData(l0b_h[bLo + 2048U],      l1Lo[f10], ldC);
      LoadData(l0b_h[bLo + 2048U + s1], l1Lo[f11], ldC);
      SetFlag<HardEvent::MTE1_M>(ev);

      WaitFlag<HardEvent::MTE1_M>(ev);
      const uint32_t cOff = gu_loc * 4096U;
      Mmad(l0cS[cOff], l0a_h[aOff],         l0b_h[bHi], mmC0);
      Mmad(l0cS[cOff], l0a_h[aOff],         l0b_h[bLo], mmC1);
      Mmad(l0cS[cOff], l0a_h[aOff + 1024U], l0b_h[bHi], mmCu);
      SetFlag<HardEvent::M_MTE1>(ev);
      RawFixGm(outGm, task.off + static_cast<uint64_t>(gu_loc) * 4096ULL,
               l0cS[cOff], 128, 32, 128, 32, 3);
    }
    if constexpr (!IS_INV) {
      CrossCoreSetFlag<2, PIPE_FIX>(static_cast<uint16_t>(task.ti & 1U));
    }
    SetFlag<HardEvent::FIX_M>(static_cast<uint16_t>(slot));
  }

  template <bool IS_INV>
  __aicore__ inline void CenterStep(const CenterTask &cur, uint32_t cSlot,
                                    bool hasPrev, const CenterTask &prev, uint32_t pSlot,
                                    bool prefetchNextFwd, uint64_t prefetchNextFwdOff,
                                    uint32_t &loadedFwdGvQ, uint32_t &loadedFwdGuQ, uint32_t &loadedInvGuQ,
                                    const GlobalTensor<float> &outGm,
                                    const LocalTensor<float> &l1W_f,
                                    const LocalTensor<half>  &l1W_h,
                                    const LocalTensor<float> &l1FwdIn,
                                    const LocalTensor<float> &l1InvIn,
                                    const LocalTensor<half>  &l1Hi0,
                                    const LocalTensor<half>  &l1Lo0,
                                    const LocalTensor<half>  &l1Hi1,
                                    const LocalTensor<half>  &l1Lo1,
                                    const LocalTensor<float> &l0a_f,
                                    const LocalTensor<half>  &l0a_h,
                                    const LocalTensor<float> &l0b_f,
                                    const LocalTensor<half>  &l0b_h,
                                    const LocalTensor<float> &l0c0,
                                    const LocalTensor<float> &l0c1) {
    const LocalTensor<float> &l1In = IS_INV ? l1InvIn : l1FwdIn;
    const LocalTensor<half>  &l1Hi = (cSlot == 0U) ? l1Hi0 : l1Hi1;
    const LocalTensor<half>  &l1Lo = (cSlot == 0U) ? l1Lo0 : l1Lo1;
    const LocalTensor<float> &l0cC = (cSlot == 0U) ? l0c0  : l0c1;
    const uint16_t inEv = IS_INV ? 1U : 0U;

    MmadParams mmAu{}; mmAu.m = 128; mmAu.n = 32; mmAu.k = 32; mmAu.cmatrixInitVal = true; mmAu.unitFlag = 3;
    WaitFlag<HardEvent::FIX_M>(static_cast<uint16_t>(cSlot));

    bool reloadedGv = false;
    if constexpr (!IS_INV) {
      if (cur.gv_q != loadedFwdGvQ) {
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        #pragma unroll
        for (uint32_t k = 0U; k < 4U; ++k) {
          Load32x32_F32(l0b_f[k * 1024U], l1W_f[OFF_M16_FWD_F32 + (cur.gv_q * 4U + k) * 1024U]);
        }
        loadedFwdGvQ = cur.gv_q;
        reloadedGv = true;
      }
    }

    WaitFlag<HardEvent::MTE2_MTE1>(inEv);
    if constexpr (!IS_INV) {
      LoadData2DParams ld2a{}; ld2a.repeatTimes = 8U; ld2a.srcStride = 2U; ld2a.dstGap = 3U;
      #pragma unroll
      for (uint32_t gv_loc = 0U; gv_loc < 4U; ++gv_loc) {
        const uint32_t bk = gv_loc & 1U;
        const uint32_t aOff = bk * 4096U;
        if (gv_loc >= 2U || !reloadedGv) WaitFlag<HardEvent::M_MTE1>(static_cast<uint16_t>(bk));
        const uint32_t gBase = gv_loc * 4096U;
        LoadData(l0a_f[aOff + 0U],   l1In[gBase + 0U],    ld2a);
        LoadData(l0a_f[aOff + 128U], l1In[gBase + 128U],  ld2a);
        LoadData(l0a_f[aOff + 256U], l1In[gBase + 2048U], ld2a);
        LoadData(l0a_f[aOff + 384U], l1In[gBase + 2176U], ld2a);
        if (gv_loc == 3U) SetFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_M>(static_cast<uint16_t>(bk));

        WaitFlag<HardEvent::MTE1_M>(static_cast<uint16_t>(bk));
        Mmad(l0cC[gv_loc * 4096U], l0a_f[aOff], l0b_f[gv_loc * 1024U], mmAu);
        SetFlag<HardEvent::M_MTE1>(static_cast<uint16_t>(bk));
        FixpipeL1NzRaw(l1Hi[gv_loc * 4096U], l0cC[gv_loc * 4096U], 32, 128, 128, 128, 3);
      }
      if (prefetchNextFwd) {
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        ReadCenterSlab(l1FwdIn, outGm, prefetchNextFwdOff);
        SetFlag<HardEvent::MTE2_MTE1>(0);
      }
    } else {
      LoadData2DParams ld4a{}; ld4a.repeatTimes = 8U; ld4a.srcStride = 16U; ld4a.dstGap = 3U;
      #pragma unroll
      for (uint32_t gv_loc = 0U; gv_loc < 4U; ++gv_loc) {
        const uint32_t bk = gv_loc & 1U;
        const uint32_t aOff = bk * 4096U;
        const uint32_t wOff = 5120U + bk * 1024U;
        WaitFlag<HardEvent::M_MTE1>(static_cast<uint16_t>(bk));
        Load32x32_F32(l0b_f[wOff], l1W_f[OFF_M16_INV_F32 + (cur.gv_q * 4U + gv_loc) * 1024U]);
        const uint32_t fBase = gv_loc * 256U;
        LoadData(l0a_f[aOff + 0U],   l1In[fBase + 0U],    ld4a);
        LoadData(l0a_f[aOff + 128U], l1In[fBase + 128U],  ld4a);
        LoadData(l0a_f[aOff + 256U], l1In[fBase + 1024U], ld4a);
        LoadData(l0a_f[aOff + 384U], l1In[fBase + 1152U], ld4a);
        if (gv_loc == 3U) SetFlag<HardEvent::MTE1_MTE2>(1);
        SetFlag<HardEvent::MTE1_M>(static_cast<uint16_t>(bk));

        WaitFlag<HardEvent::MTE1_M>(static_cast<uint16_t>(bk));
        Mmad(l0cC[gv_loc * 4096U], l0a_f[aOff], l0b_f[wOff], mmAu);
        SetFlag<HardEvent::M_MTE1>(static_cast<uint16_t>(bk));
        FixpipeL1NzRaw(l1Hi[gv_loc * 4096U], l0cC[gv_loc * 4096U], 32, 128, 128, 128, 3);
      }
    }
    SetFlag<HardEvent::FIX_MTE1>(0);
    SetFlag<HardEvent::FIX_M>(3);

    if (hasPrev) {
      if (prev.isInv) {
        CenterStageC<true>(prev, pSlot, loadedFwdGuQ, loadedInvGuQ, outGm, l1W_h,
                           l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_h, l0b_h, l0c0, l0c1);
      } else {
        CenterStageC<false>(prev, pSlot, loadedFwdGuQ, loadedInvGuQ, outGm, l1W_h,
                            l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_h, l0b_h, l0c0, l0c1);
      }
    }

    MmadParams mmNu{}; mmNu.m = 128; mmNu.n = 32; mmNu.k = 32; mmNu.cmatrixInitVal = false; mmNu.unitFlag = 3;
    LoadData2DParams ld2b{}; ld2b.repeatTimes = 8U; ld2b.srcStride = 1U; ld2b.dstGap = 1U;

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    #pragma unroll
    for (uint32_t gv_loc = 0U; gv_loc < 4U; ++gv_loc) {
      LoadData(l0a_h[gv_loc * 4096U + 0U],   l1Hi[gv_loc * 4096U + 0U],    ld2b);
      LoadData(l0a_h[gv_loc * 4096U + 256U], l1Hi[gv_loc * 4096U + 2048U], ld2b);
    }
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::FIX_M>(3);
    WaitFlag<HardEvent::MTE1_M>(0);
    #pragma unroll
    for (uint32_t gv_loc = 0U; gv_loc < 4U; ++gv_loc) {
      Mmad(l0cC[gv_loc * 4096U], l0a_h[gv_loc * 4096U], l0b_h[8192U], mmNu);
      FixpipeL1NzRaw(l1Lo[gv_loc * 4096U], l0cC[gv_loc * 4096U], 32, 128, 128, 128, 3);
    }
    SetFlag<HardEvent::FIX_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(2);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
  }

  // =========================================================================
  // Pass 5: Pure-FP32 Inv Col-32 (out -> out via 7-slot ring-buffered balanced rounds)
  //   Input layout:  [b, 4 gv_q, 32 gu, 16 a, 8 gv_in_q, 16 c]
  //   Output layout: [b, 512 n (=16*r_n + a), 32 gv, 16 c]  (1.00x L2_W: nSize=512 = 2048 B!)
  // =========================================================================
  __aicore__ inline void GetPass5Round(uint32_t rd, uint32_t numRounds, uint32_t baseB, uint32_t remB,
                                       uint32_t group, uint32_t blocks,
                                       uint32_t &b0Out, uint32_t &tStartOut, uint32_t &tCountOut) {
    const uint32_t smallRounds = numRounds - remB;
    const uint32_t bChunk = baseB + ((rd >= smallRounds) ? 1U : 0U);
    b0Out = rd * baseB + ((rd > smallRounds) ? (rd - smallRounds) : 0U);
    GetRange(bChunk * 16U, group, blocks, tStartOut, tCountOut);
  }

  __aicore__ inline void ReadPass5ColTile(const LocalTensor<float> &l1Dst,
                                          const GlobalTensor<float> &outGm,
                                          uint32_t b, uint32_t a) {
    Nd2NzParams nd{};
    nd.ndNum = 2; nd.nValue = 16; nd.dValue = 128;
    nd.srcNdMatrixStride = 32768; nd.srcDValue = 2048;
    nd.dstNzC0Stride = 16; nd.dstNzNStride = 1; nd.dstNzMatrixStride = 8192;
    const uint64_t base = static_cast<uint64_t>(b) * PLANE + static_cast<uint64_t>(a) * 128ULL;
    #pragma unroll
    for (uint32_t gv_q = 0U; gv_q < 4U; ++gv_q) {
      DataCopy(l1Dst[gv_q * 2048U], outGm[base + static_cast<uint64_t>(gv_q) * 65536ULL], nd);
    }
  }

  __aicore__ inline void RunPass5InvCol32(const GlobalTensor<float> &outGm,
                                          uint32_t group, uint32_t blocks, uint32_t B,
                                          const LocalTensor<float> &l1All_f,
                                          const LocalTensor<float> &l0a_f,
                                          const LocalTensor<float> &l0b_f,
                                          const LocalTensor<float> &l0c) {
    // Load BOTH Pass 5 (l0a_f[0]) and Pass 6 (l0a_f[1024]) R32_inv weights so all 508 KiB L1 is free!
    Load32x32_F32(l0a_f[0U],    l1All_f[OFF_R32_INV_F32]);
    Load32x32_F32(l0a_f[1024U], l1All_f[OFF_R32_INV_P6_F32]);
    SetFlag<HardEvent::MTE1_MTE2>(7);
    SetFlag<HardEvent::MTE1_M>(7);
    WaitFlag<HardEvent::MTE1_MTE2>(7);
    WaitFlag<HardEvent::MTE1_M>(7);

    // 7 x 64 KiB = 448 KiB ring buffer; maxB keeps every round <= 6 tiles/core so freeSlots = 7 - tCount >= 1!
    uint32_t maxB = (blocks * 6U) / 16U;
    if (maxB == 0U) maxB = 1U;
    const uint32_t numRounds = (B + maxB - 1U) / maxB;
    const uint32_t baseB = B / numRounds;
    const uint32_t remB  = B % numRounds;

    for (uint32_t s = 0U; s < P5_SLOTS; ++s) {
      SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(s));
    }

    uint32_t r0B0 = 0U, r0Start = 0U, r0Count = 0U;
    GetPass5Round(0U, numRounds, baseB, remB, group, blocks, r0B0, r0Start, r0Count);
    for (uint32_t k = 0U; k < r0Count; ++k) {
      const uint32_t ti = r0Start + k;
      WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(k));
      ReadPass5ColTile(l1All_f[k * SLAB_FLOATS], outGm, r0B0 + (ti >> 4U), ti & 15U);
      SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(k));
    }
    AicBarrierMte2();

    MmadParams mm32{}; mm32.m = 32; mm32.n = 256; mm32.k = 32; mm32.cmatrixInitVal = true;
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);

    uint32_t step = 0U;
    uint32_t rdBase = 0U;
    for (uint32_t rd = 0U; rd < numRounds; ++rd) {
      uint32_t b0 = 0U, tStart = 0U, tCount = 0U;
      GetPass5Round(rd, numRounds, baseB, remB, group, blocks, b0, tStart, tCount);
      uint32_t nB0 = 0U, nStart = 0U, nCount = 0U;
      if (rd + 1U < numRounds) GetPass5Round(rd + 1U, numRounds, baseB, remB, group, blocks, nB0, nStart, nCount);

      const uint32_t freeSlots = P5_SLOTS - tCount;
      const uint32_t preImm = (rd + 1U < numRounds) ? ((nCount < freeSlots) ? nCount : freeSlots) : 0U;
      for (uint32_t j = 0U; j < preImm; ++j) {
        const uint32_t slot = (rdBase + tCount + j) % P5_SLOTS;
        const uint32_t pti = nStart + j;
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(slot));
        ReadPass5ColTile(l1All_f[slot * SLAB_FLOATS], outGm, nB0 + (pti >> 4U), pti & 15U);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(slot));
      }

      for (uint32_t k = 0U; k < tCount; ++k) {
        const uint32_t slot = (rdBase + k) % P5_SLOTS;
        const uint32_t ti = tStart + k;
        const uint32_t b = b0 + (ti >> 4U);
        const uint32_t a = ti & 15U;
        const uint32_t cs = step & 1U;
        const LocalTensor<float> &l1C = l1All_f[slot * SLAB_FLOATS];
        const LocalTensor<float> &l0cC = cs ? l0c[16384U] : l0c[0U];

        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(slot));
        WaitFlag<HardEvent::M_MTE1>(0);
        LoadOuterH0<true>(l0b_f, l1C);
        SetFlag<HardEvent::MTE1_M>(0);

        WaitFlag<HardEvent::FIX_M>(static_cast<uint16_t>(cs));
        WaitFlag<HardEvent::MTE1_M>(0);
        Mmad(l0cC[0U], l0a_f[0U], l0b_f[0U], mm32);
        SetFlag<HardEvent::M_MTE1>(0);

        WaitFlag<HardEvent::M_MTE1>(1);
        LoadOuterH1<true>(l0b_f, l1C);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(slot));
        SetFlag<HardEvent::MTE1_M>(1);

        if (rd + 1U < numRounds && (preImm + k) < nCount) {
          const uint32_t pti = nStart + preImm + k;
          WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(slot));
          ReadPass5ColTile(l1C, outGm, nB0 + (pti >> 4U), pti & 15U);
          SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(slot));
        }

        WaitFlag<HardEvent::MTE1_M>(1);
        Mmad(l0cC[8192U], l0a_f[0U], l0b_f[8192U], mm32);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::M_FIX>(static_cast<uint16_t>(cs));

        WaitFlag<HardEvent::M_FIX>(static_cast<uint16_t>(cs));
        RawFixGm(outGm, static_cast<uint64_t>(b) * PLANE + static_cast<uint64_t>(a) * 512ULL,
                 l0cC, 512, 32, 8192, 32, 0);
        SetFlag<HardEvent::FIX_M>(static_cast<uint16_t>(cs));
        ++step;
      }

      rdBase = (rdBase + tCount) % P5_SLOTS;
      if (rd + 1U < numRounds) {
        AicBarrierMte2();
      }
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    for (uint32_t s = 0U; s < P5_SLOTS; ++s) {
      WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(s));
    }
  }

  // =========================================================================
  // Pass 6: Pure-FP32 Inv Row-32 (out -> out IN-PLACE, ZERO AicBarrierMte2!, ~6.4 us!)
  //   16*B completely disjoint contiguous 64 KiB tiles (b, t = 0..15 -> 32 final rows each):
  //   Reads [32 n_loc, 32 gv, 16 c] -> R32_inv_p6 @ X -> 2x unitFlag=3 contiguous 32 KiB Strip Fix!
  // =========================================================================
  __aicore__ inline void ReadPass6RowTile(const LocalTensor<float> &l1Dst,
                                          const GlobalTensor<float> &outGm,
                                          uint64_t tileOff) {
    Nd2NzParams nd{};
    nd.ndNum = 32; nd.nValue = 16; nd.dValue = 16;
    nd.srcNdMatrixStride = 512; nd.srcDValue = 16;
    nd.dstNzC0Stride = 16; nd.dstNzNStride = 1; nd.dstNzMatrixStride = 256;
    DataCopy(l1Dst[0U],    outGm[tileOff],          nd);
    DataCopy(l1Dst[8192U], outGm[tileOff + 256ULL], nd);
  }

  __aicore__ inline void RunPass6InvRow32(const GlobalTensor<float> &outGm,
                                          uint32_t group, uint32_t blocks, uint32_t B,
                                          const LocalTensor<float> &l1All_f,
                                          const LocalTensor<float> &l0a_f,
                                          const LocalTensor<float> &l0b_f,
                                          const LocalTensor<float> &l0c) {
    uint32_t tStart = 0U, tCount = 0U;
    GetRange(B * 16U, group, blocks, tStart, tCount);
    if (tCount == 0U) {
      PipeBarrier<PIPE_ALL>();
      return;
    }

    LocalTensor<float> l1In0 = l1All_f[0U];
    LocalTensor<float> l1In1 = l1All_f[16384U];
    MmadParams mm32u{}; mm32u.m = 32; mm32u.n = 256; mm32u.k = 32; mm32u.cmatrixInitVal = true; mm32u.unitFlag = 3;

    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::FIX_M>(1);
    SetFlag<HardEvent::MTE1_MTE2>(0);
    SetFlag<HardEvent::MTE1_MTE2>(1);

    const uint32_t pCnt = (tCount < 2U) ? tCount : 2U;
    for (uint32_t p = 0U; p < pCnt; ++p) {
      const uint64_t off = static_cast<uint64_t>(tStart + p) * SLAB_FLOATS;
      WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(p));
      ReadPass6RowTile(p ? l1In1 : l1In0, outGm, off);
      SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(p));
    }

    for (uint32_t i = 0U; i < tCount; ++i) {
      const uint32_t bk = i & 1U;
      const uint32_t cs = i & 1U;
      const LocalTensor<float> &l1C = bk ? l1In1 : l1In0;
      const LocalTensor<float> &l0cC = cs ? l0c[16384U] : l0c[0U];
      const uint64_t tileOff = static_cast<uint64_t>(tStart + i) * SLAB_FLOATS;

      WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(bk));
      WaitFlag<HardEvent::M_MTE1>(0);
      LoadOuterH0<true>(l0b_f, l1C);
      SetFlag<HardEvent::MTE1_M>(0);

      WaitFlag<HardEvent::FIX_M>(static_cast<uint16_t>(cs));
      WaitFlag<HardEvent::MTE1_M>(0);
      Mmad(l0cC[0U], l0a_f[1024U], l0b_f[0U], mm32u);
      SetFlag<HardEvent::M_MTE1>(0);
      RawFixGmStrips(outGm, tileOff, l0cC[0U], 256, 32, 64, 32, 3);

      WaitFlag<HardEvent::M_MTE1>(1);
      LoadOuterH1<true>(l0b_f, l1C);
      SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(bk));
      SetFlag<HardEvent::MTE1_M>(1);

      if (i + 2U < tCount) {
        const uint64_t nextOff = static_cast<uint64_t>(tStart + i + 2U) * SLAB_FLOATS;
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint16_t>(bk));
        ReadPass6RowTile(l1C, outGm, nextOff);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint16_t>(bk));
      }

      WaitFlag<HardEvent::MTE1_M>(1);
      Mmad(l0cC[8192U], l0a_f[1024U], l0b_f[8192U], mm32u);
      SetFlag<HardEvent::M_MTE1>(1);
      RawFixGmStrips(outGm, tileOff + 8192ULL, l0cC[8192U], 256, 32, 64, 32, 3);
      SetFlag<HardEvent::FIX_M>(static_cast<uint16_t>(cs));
    }

    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::FIX_M>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(0);
    WaitFlag<HardEvent::MTE1_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
  }

  // =========================================================================
  // AIC Entry
  // =========================================================================
  __aicore__ __attribute__((noinline)) void RunCube(GM_ADDR fieldAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                                                    uint32_t group, uint32_t blocks, uint32_t B) {
    SetHF32Mode(false);
    SetLoadDataBoundary(0U);
    SetLoadDataPaddingValue(0.0f);
    set_nd_para(1ULL);
    constexpr uint8_t padList[4] = {0, 0, 0, 0};
    Load3DSetFMatrixBCal(32, 32, padList);

    GlobalTensor<float> fieldBpGm, outGm, tblGm;
    fieldBpGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(fieldAddr + BPGM_OFFSET),
                              static_cast<uint64_t>(B) * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE);
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(reinterpret_cast<__gm__ uint32_t *>(tilingAddr) + 8U),
                          AIC_W_FLOATS);

    LocalTensor<float> l1All_f(TPosition::A1, 0U, 130048U);  // 508 KiB
    LocalTensor<half>  l1All_h = l1All_f.ReinterpretCast<half>();
    LocalTensor<float> l0a_f(TPosition::A2, 0U, 16384U);     // 64 KiB
    LocalTensor<half>  l0a_h = l0a_f.ReinterpretCast<half>();
    LocalTensor<float> l0b_f(TPosition::B2, 0U, 16384U);     // 64 KiB
    LocalTensor<half>  l0b_h = l0b_f.ReinterpretCast<half>();
    LocalTensor<float> l0c(TPosition::CO1, 0U, 32768U);      // 128 KiB

    uint32_t myStart = 0U, myCount = 0U;
    GetRange(16U * B, group, blocks, myStart, myCount);

    // Load only R32 + -I32 (18 KiB) before Pass 1; M16 weights overlap last 2 tiles of Pass 1!
    DataCopy(l1All_f[0U], tblGm[0U], 4608U);
    SetFlag<HardEvent::MTE2_MTE1>(7);
    WaitFlag<HardEvent::MTE2_MTE1>(7);

    // Pass 1: Fused 22-bit Outer 32x32 Fwd
    RunPass1(fieldBpGm, outGm, tblGm, group, blocks, B, myStart, myCount,
             l1All_f, l1All_h, l0a_f, l0a_h, l0b_f, l0b_h, l0c);
    AicBarrierFix();

    // Super-Pipelined 2-Slab Interleaved Center: Pass 2 <-> Pass 3 (AIV) <-> Pass 4
    if (myCount > 0U) {
      WaitFlag<HardEvent::MTE2_MTE1>(7);
      Load32x32_F16(l0b_h[8192U], l1All_h[OFF_NEG_I32_F16 * 2U]);
      SetFlag<HardEvent::MTE1_M>(7);
      WaitFlag<HardEvent::MTE1_M>(7);

      LocalTensor<float> l1FwdIn = l1All_f[AIC_W_FLOATS];
      LocalTensor<half>  l1Hi0   = l1All_h[(AIC_W_FLOATS + 16384U) * 2U];
      LocalTensor<half>  l1Lo0   = l1All_h[(AIC_W_FLOATS + 24576U) * 2U];
      LocalTensor<float> l1InvIn = l1All_f[AIC_W_FLOATS + 32768U];
      LocalTensor<half>  l1Hi1   = l1All_h[(AIC_W_FLOATS + 49152U) * 2U];
      LocalTensor<half>  l1Lo1   = l1All_h[(AIC_W_FLOATS + 57344U) * 2U];
      LocalTensor<float> l0c0    = l0c[0U];
      LocalTensor<float> l0c1    = l0c[16384U];

      uint32_t loadedFwdGvQ = 0xFFU, loadedFwdGuQ = 0xFFU, loadedInvGuQ = 0xFFU;
      SetFlag<HardEvent::M_MTE1>(0);
      SetFlag<HardEvent::M_MTE1>(1);
      SetFlag<HardEvent::M_MTE1>(2);
      SetFlag<HardEvent::M_MTE1>(3);
      SetFlag<HardEvent::FIX_M>(0);
      SetFlag<HardEvent::FIX_M>(1);
      SetFlag<HardEvent::MTE1_MTE2>(0);
      SetFlag<HardEvent::MTE1_MTE2>(1);

      bool hasPrev = false;
      CenterTask prevTask{};
      uint32_t step = 0U;

      const uint32_t primeCnt = (myCount < 3U) ? myCount : 3U;
      CenterTask t0 = MakeCenterTask(false, myStart, 0U, B);
      WaitFlag<HardEvent::MTE1_MTE2>(0);
      ReadCenterSlab(l1FwdIn, outGm, t0.off);
      SetFlag<HardEvent::MTE2_MTE1>(0);

      for (uint32_t p = 0U; p < primeCnt; ++p) {
        CenterTask cur = MakeCenterTask(false, myStart, p, B);
        const bool hasNextFwd = (p + 1U < myCount);
        const uint64_t nextFwdOff = hasNextFwd ? MakeCenterTask(false, myStart, p + 1U, B).off : 0ULL;
        const uint32_t cSlot = step & 1U;
        CenterStep<false>(cur, cSlot, hasPrev, prevTask, cSlot ^ 1U, hasNextFwd, nextFwdOff,
                          loadedFwdGvQ, loadedFwdGuQ, loadedInvGuQ, outGm, l1All_f, l1All_h, l1FwdIn, l1InvIn,
                          l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_f, l0a_h, l0b_f, l0b_h, l0c0, l0c1);
        prevTask = cur;
        hasPrev = true;
        ++step;
      }

      for (uint32_t i = 0U; i < myCount; ++i) {
        if (hasPrev && !prevTask.isInv && prevTask.ti <= i + 1U) {
          CenterStageC<false>(prevTask, (step - 1U) & 1U, loadedFwdGuQ, loadedInvGuQ, outGm, l1All_h,
                              l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_h, l0b_h, l0c0, l0c1);
          hasPrev = false;
        }
        CrossCoreWaitFlag<2>(static_cast<uint16_t>(2U + (i & 1U)));

        CenterTask invT = MakeCenterTask(true, myStart, i, B);
        WaitFlag<HardEvent::MTE1_MTE2>(1);
        ReadCenterSlab(l1InvIn, outGm, invT.off);
        SetFlag<HardEvent::MTE2_MTE1>(1);

        if (i + 3U < myCount) {
          CenterTask fwdT = MakeCenterTask(false, myStart, i + 3U, B);
          const bool hasNextFwd = (i + 4U < myCount);
          const uint64_t nextFwdOff = hasNextFwd ? MakeCenterTask(false, myStart, i + 4U, B).off : 0ULL;
          const uint32_t cSlot = step & 1U;
          CenterStep<false>(fwdT, cSlot, hasPrev, prevTask, cSlot ^ 1U, hasNextFwd, nextFwdOff,
                            loadedFwdGvQ, loadedFwdGuQ, loadedInvGuQ, outGm, l1All_f, l1All_h, l1FwdIn, l1InvIn,
                            l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_f, l0a_h, l0b_f, l0b_h, l0c0, l0c1);
          prevTask = fwdT;
          hasPrev = true;
          ++step;
        }

        const uint32_t cSlot = step & 1U;
        CenterStep<true>(invT, cSlot, hasPrev, prevTask, cSlot ^ 1U, false, 0ULL,
                         loadedFwdGvQ, loadedFwdGuQ, loadedInvGuQ, outGm, l1All_f, l1All_h, l1FwdIn, l1InvIn,
                         l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_f, l0a_h, l0b_f, l0b_h, l0c0, l0c1);
        prevTask = invT;
        hasPrev = true;
        ++step;
      }

      if (hasPrev) {
        if (prevTask.isInv) {
          CenterStageC<true>(prevTask, (step - 1U) & 1U, loadedFwdGuQ, loadedInvGuQ, outGm, l1All_h,
                             l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_h, l0b_h, l0c0, l0c1);
        } else {
          CenterStageC<false>(prevTask, (step - 1U) & 1U, loadedFwdGuQ, loadedInvGuQ, outGm, l1All_h,
                              l1Hi0, l1Lo0, l1Hi1, l1Lo1, l0a_h, l0b_h, l0c0, l0c1);
        }
        hasPrev = false;
      }
      WaitFlag<HardEvent::M_MTE1>(0);
      WaitFlag<HardEvent::M_MTE1>(1);
      WaitFlag<HardEvent::M_MTE1>(2);
      WaitFlag<HardEvent::M_MTE1>(3);
      WaitFlag<HardEvent::FIX_M>(0);
      WaitFlag<HardEvent::FIX_M>(1);
      WaitFlag<HardEvent::MTE1_MTE2>(0);
      WaitFlag<HardEvent::MTE1_MTE2>(1);
    }

    AicBarrierFix();
    // Pass 5: Pure-FP32 Inv Col-32 (7-slot ring-buffered balanced rounds)
    RunPass5InvCol32(outGm, group, blocks, B, l1All_f, l0a_f, l0b_f, l0c);
    AicBarrierFix();
    // Pass 6: Pure-FP32 Inv Row-32 (disjoint contiguous 64 KiB tiles, ZERO AicBarrierMte2!)
    RunPass6InvRow32(outGm, group, blocks, B, l1All_f, l0a_f, l0b_f, l0c);
  }

  // =========================================================================
  // AIV Side: Ultra-Fast Quartet Filter (384 repeats/half-slab, 0% BG collision)
  // =========================================================================
  __aicore__ inline void VMask64() {
    set_mask_norm();
    set_vector_mask(0, 0xFFFFFFFFFFFFFFFFULL);
  }
  __aicore__ inline void VAdd(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) {
    Add<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VSub(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) {
    Sub<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VMul(const LocalTensor<float> &d, const LocalTensor<float> &a, const LocalTensor<float> &b, uint32_t n) {
    Mul<float, false>(d, a, b, 64ULL, static_cast<uint8_t>(n >> 6U), BinaryRepeatParams{1, 1, 1, 8, 8, 8});
  }
  __aicore__ inline void VMuls(const LocalTensor<float> &d, const LocalTensor<float> &a, float s, uint32_t n) {
    Muls<float, false>(d, a, s, 64ULL, static_cast<uint8_t>(n >> 6U), UnaryRepeatParams{1, 1, 8, 8});
  }
  __aicore__ inline void VCopy(const LocalTensor<float> &d, const LocalTensor<float> &s, uint32_t n) {
    Copy<float, false>(d, s, 64ULL, static_cast<uint8_t>(n >> 6U), CopyRepeatParams{1, 1, 8, 8});
  }

  __aicore__ inline void BuildAD(const GlobalTensor<float> &hGm, uint64_t bhOff,
                                 uint32_t gv_q, uint32_t gu_q, uint32_t sub, float scale,
                                 const LocalTensor<float> &A_mat,
                                 const LocalTensor<float> &D_mat,
                                 const LocalTensor<float> &hPos,
                                 const LocalTensor<float> &hNeg,
                                 const LocalTensor<float> &scr,
                                 const LocalTensor<uint32_t> &idxV,
                                 const LocalTensor<uint32_t> &idxNegV) {
    SetFlag<HardEvent::V_MTE2>(2);
    WaitFlag<HardEvent::V_MTE2>(2);

    const DataCopyParams cpH16{16, 64, 1984, 0};
    const float halfScale = 0.5f * scale;
    const float qtrScale  = 0.25f * scale;

    LocalTensor<float> t0 = scr[0U];
    LocalTensor<float> t1 = scr[64U];
    LocalTensor<float> t2 = scr[128U];
    LocalTensor<float> t3 = scr[192U];
    LocalTensor<float> hp = scr[256U];
    LocalTensor<float> hm = scr[320U];
    LocalTensor<float> av = scr[384U];
    LocalTensor<float> dv = scr[448U];

    for (uint32_t gl = 0U; gl < 2U; ++gl) {
      const uint32_t gu = gu_q * 4U + sub * 2U + gl;
      const uint32_t aBase = gl * 4096U;
      const uint32_t dBase = gl * 1024U;

      if (gl > 0U) {
        SetFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(2);
      }

      if (gu >= 1U) {
        DataCopy(hPos, hGm[bhOff + static_cast<uint64_t>(gu) * N],       cpH16);
        DataCopy(hNeg, hGm[bhOff + static_cast<uint64_t>(32U - gu) * N], cpH16);
        SetFlag<HardEvent::MTE2_V>(2);
        if (gv_q == 0U) SetFlag<HardEvent::MTE2_S>(2);
        WaitFlag<HardEvent::MTE2_V>(2);
        if (gv_q == 0U) WaitFlag<HardEvent::MTE2_S>(2);

        for (uint32_t ku = 0U; ku < 16U; ++ku) {
          const uint32_t rPos = ku * 512U;
          const uint32_t rNeg = (15U - ku) * 512U;
          Gather(t0, hPos[rPos], idxV,    0U, 64U);
          Gather(t1, hNeg[rNeg], idxNegV, 0U, 64U);
          Gather(t2, hPos[rPos], idxNegV, 0U, 64U);
          Gather(t3, hNeg[rNeg], idxV,    0U, 64U);
          VMask64();
          PipeBarrier<PIPE_V>();
          VAdd(hp, t0, t1, 64U);
          VAdd(hm, t2, t3, 64U);
          PipeBarrier<PIPE_V>();
          VAdd(av, hp, hm, 64U);
          VSub(dv, hp, hm, 64U);
          PipeBarrier<PIPE_V>();
          VMuls(av, av, qtrScale, 64U);
          VMuls(D_mat[dBase + ku * 64U], dv, qtrScale, 64U);
          PipeBarrier<PIPE_V>();
          VCopy(A_mat[aBase + ku * 128U + 0U],          av, 64U);
          VCopy(A_mat[aBase + ku * 128U + 64U],         av, 64U);
          VCopy(A_mat[aBase + 2048U + ku * 128U + 0U],  av, 64U);
          VCopy(A_mat[aBase + 2048U + ku * 128U + 64U], av, 64U);
          PipeBarrier<PIPE_V>();
        }

        if (gv_q == 0U) {
          SetFlag<HardEvent::V_S>(2);
          WaitFlag<HardEvent::V_S>(2);
          for (uint32_t ku = 0U; ku < 16U; ++ku) {
            const float h256 = (hPos.GetValue(ku * 512U + 256U) + hNeg.GetValue((15U - ku) * 512U + 256U)) * halfScale;
            A_mat.SetValue(aBase + ku * 128U + 64U,         h256);
            A_mat.SetValue(aBase + 2048U + ku * 128U + 64U, h256);
          }
          SetFlag<HardEvent::S_V>(2);
          WaitFlag<HardEvent::S_V>(2);
        }
      } else {
        DataCopy(hPos, hGm[bhOff],             cpH16);
        DataCopy(hNeg, hGm[bhOff + 16ULL * N], cpH16);
        SetFlag<HardEvent::MTE2_V>(2);
        SetFlag<HardEvent::MTE2_S>(2);
        WaitFlag<HardEvent::MTE2_V>(2);
        WaitFlag<HardEvent::MTE2_S>(2);

        Gather(t0, hPos[0U],        idxV,    0U, 64U);
        Gather(t1, hPos[0U],        idxNegV, 0U, 64U);
        Gather(t2, hPos[8U * 512U], idxV,    0U, 64U);
        Gather(t3, hPos[8U * 512U], idxNegV, 0U, 64U);
        VMask64();
        PipeBarrier<PIPE_V>();
        VAdd(hp, t0, t1, 64U);
        VAdd(hm, t2, t3, 64U);
        PipeBarrier<PIPE_V>();
        VMuls(hp, hp, halfScale, 64U);
        VMuls(hm, hm, halfScale, 64U);
        Duplicate<float, false>(D_mat[dBase], 0.0f, 64ULL, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        VCopy(A_mat[aBase + 0U],    hp, 64U);
        VCopy(A_mat[aBase + 64U],   hp, 64U);
        VCopy(A_mat[aBase + 2048U], hm, 64U);
        VCopy(A_mat[aBase + 2112U], hm, 64U);
        PipeBarrier<PIPE_V>();

        for (uint32_t ku = 1U; ku < 16U; ++ku) {
          const LocalTensor<float> &rP = (ku < 8U) ? hPos[ku * 512U]        : hNeg[(ku - 8U) * 512U];
          const LocalTensor<float> &rN = (ku < 8U) ? hPos[(16U - ku) * 512U] : hNeg[(23U - ku) * 512U];
          Gather(t0, rP, idxV,    0U, 64U);
          Gather(t1, rN, idxNegV, 0U, 64U);
          Gather(t2, rP, idxNegV, 0U, 64U);
          Gather(t3, rN, idxV,    0U, 64U);
          VMask64();
          PipeBarrier<PIPE_V>();
          VAdd(hp, t0, t1, 64U);
          VAdd(hm, t2, t3, 64U);
          PipeBarrier<PIPE_V>();
          VAdd(av, hp, hm, 64U);
          VSub(dv, hp, hm, 64U);
          PipeBarrier<PIPE_V>();
          VMuls(av, av, qtrScale, 64U);
          VMuls(D_mat[dBase + ku * 64U], dv, qtrScale, 64U);
          PipeBarrier<PIPE_V>();
          VCopy(A_mat[aBase + ku * 128U + 0U],          av, 64U);
          VCopy(A_mat[aBase + ku * 128U + 64U],         av, 64U);
          VCopy(A_mat[aBase + 2048U + ku * 128U + 0U],  av, 64U);
          VCopy(A_mat[aBase + 2048U + ku * 128U + 64U], av, 64U);
          PipeBarrier<PIPE_V>();
        }

        if (gv_q == 0U) {
          SetFlag<HardEvent::V_S>(2);
          WaitFlag<HardEvent::V_S>(2);
          A_mat.SetValue(aBase + 64U,   hPos.GetValue(256U) * scale);
          A_mat.SetValue(aBase + 2112U, hPos.GetValue(8U * 512U + 256U) * scale);
          for (uint32_t ku = 1U; ku < 8U; ++ku) {
            const float h256 = (hPos.GetValue(ku * 512U + 256U) + hPos.GetValue((16U - ku) * 512U + 256U)) * halfScale;
            A_mat.SetValue(aBase + ku * 128U + 64U,         h256);
            A_mat.SetValue(aBase + 2048U + ku * 128U + 64U, h256);
          }
          for (uint32_t ku = 8U; ku < 16U; ++ku) {
            const float h256 = (hNeg.GetValue((ku - 8U) * 512U + 256U) + hNeg.GetValue((23U - ku) * 512U + 256U)) * halfScale;
            A_mat.SetValue(aBase + ku * 128U + 64U,         h256);
            A_mat.SetValue(aBase + 2048U + ku * 128U + 64U, h256);
          }
          SetFlag<HardEvent::S_V>(2);
          WaitFlag<HardEvent::S_V>(2);
        }
      }
    }

    PipeBarrier<PIPE_V>();
  }

  __aicore__ __attribute__((noinline)) void RunVec(GM_ADDR hAddr, GM_ADDR outAddr, GM_ADDR tilingAddr,
                                                   uint32_t group, uint32_t sub,
                                                   uint32_t blocks, uint32_t B, uint32_t norm) {
    uint32_t myStart = 0U, myCount = 0U;
    GetRange(16U * B, group, blocks, myStart, myCount);
    if (myCount == 0U) return;

    GlobalTensor<float> hGm, outGm;
    GlobalTensor<uint32_t> tblGm;
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(hAddr),
                        static_cast<uint64_t>(BH_ONE ? 1U : B) * PLANE);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outAddr), static_cast<uint64_t>(B) * PLANE);
    tblGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(tilingAddr) + 8U + OFF_AIV_TBL, AIV_TBL_WORDS);

    // 181.0 KiB UB (<= 192 KiB): caches TWO complete (A_mat, D_mat) slots pre-built during Pass 1!
    LocalTensor<float> ub(TPosition::VECCALC, 0U, 46336U);
    LocalTensor<float> io0     = ub[0U];       //  8192 f (32 KiB)
    LocalTensor<float> io1     = ub[8192U];    //  8192 f (32 KiB)
    LocalTensor<float> tmpA    = ub[16384U];   //  4096 f (16 KiB)
    LocalTensor<float> tmpD    = ub[20544U];   //  4096 f (16 KiB, +64 f bank offset)
    LocalTensor<float> A_mat0  = ub[24704U];   //  8192 f (32 KiB, 128 mod 256)
    LocalTensor<float> D_mat0  = ub[32896U];   //  2048 f ( 8 KiB, 128 mod 256)
    LocalTensor<float> A_mat1  = ub[35008U];   //  8192 f (32 KiB, 192 mod 256)
    LocalTensor<float> D_mat1  = ub[43200U];   //  2048 f ( 8 KiB, 192 mod 256)
    LocalTensor<float> scr     = ub[45312U];   //   512 f ( 2 KiB)
    LocalTensor<uint32_t> idxAll = ub[45824U].ReinterpretCast<uint32_t>();

    DataCopy(idxAll, tblGm, AIV_TBL_WORDS);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    VMask64();

    const float scale = (norm != 0U) ? 1.0f : 256.0f;

    uint32_t s0 = 0U, b0 = 0U;
    DecodeSlab(myStart, B, s0, b0);
    const uint32_t gv_q0 = s0 >> 2U;
    const uint32_t gu_q0 = s0 & 3U;
    BuildAD(hGm, BH_ONE ? 0ULL : (static_cast<uint64_t>(b0) * PLANE),
            gv_q0, gu_q0, sub, scale, A_mat0, D_mat0, io0, io1, scr,
            idxAll[gv_q0 * 64U], idxAll[256U + gv_q0 * 64U]);
    uint32_t loadedS0 = s0;
    uint32_t loadedB0 = b0;
    uint32_t loadedS1 = 0xFFU;

    if constexpr (BH_ONE) {
      uint32_t sLast = 0U, bLast = 0U;
      DecodeSlab(myStart + myCount - 1U, B, sLast, bLast);
      if (sLast != s0) {
        const uint32_t s1 = s0 + 1U;
        const uint32_t gv_q1 = s1 >> 2U;
        const uint32_t gu_q1 = s1 & 3U;
        BuildAD(hGm, 0ULL, gv_q1, gu_q1, sub, scale, A_mat1, D_mat1, io0, io1, scr,
                idxAll[gv_q1 * 64U], idxAll[256U + gv_q1 * 64U]);
        loadedS1 = s1;
      }
    }

    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);

    const uint64_t halfOff0 = static_cast<uint64_t>(b0) * PLANE + static_cast<uint64_t>(s0) * SLAB_FLOATS
                              + static_cast<uint64_t>(sub) * HALF_SLAB_FLOATS;
    CrossCoreWaitFlag<2>(0U);
    DataCopy(io0, outGm[halfOff0], HALF_SLAB_FLOATS);
    SetFlag<HardEvent::MTE2_V>(0);

    const BinaryRepeatParams rpD{1, 1, 1, 16, 16, 8};
    const BinaryRepeatParams rpF{1, 1, 1, 16, 16, 16};
    bool bankBusy[2] = {false, false};

    for (uint32_t i = 0U; i < myCount; ++i) {
      const uint32_t bank = i & 1U;
      const uint32_t nextBank = bank ^ 1U;
      const LocalTensor<float> &io     = (bank == 0U) ? io0 : io1;
      const LocalTensor<float> &ioNext = (nextBank == 0U) ? io0 : io1;

      uint32_t s = 0U, b = 0U;
      DecodeSlab(myStart + i, B, s, b);
      const uint64_t halfOff = static_cast<uint64_t>(b) * PLANE + static_cast<uint64_t>(s) * SLAB_FLOATS
                               + static_cast<uint64_t>(sub) * HALF_SLAB_FLOATS;

      WaitFlag<HardEvent::MTE2_V>(bank);

      bool useSlot1 = false;
      if (BH_ONE && s == loadedS1) {
        useSlot1 = true;
      } else if (s != loadedS0 || (!BH_ONE && b != loadedB0)) {
        if (bankBusy[nextBank]) {
          WaitFlag<HardEvent::MTE3_MTE2>(nextBank);
          bankBusy[nextBank] = false;
        }
        const uint32_t gv_q = s >> 2U;
        const uint32_t gu_q = s & 3U;
        BuildAD(hGm, BH_ONE ? 0ULL : (static_cast<uint64_t>(b) * PLANE),
                gv_q, gu_q, sub, scale, A_mat0, D_mat0, ioNext, ub[16384U], scr,
                idxAll[gv_q * 64U], idxAll[256U + gv_q * 64U]);
        SetFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(2);
        loadedS0 = s;
        loadedB0 = b;
      }

      if (i + 1U < myCount) {
        if (bankBusy[nextBank]) {
          WaitFlag<HardEvent::MTE3_MTE2>(nextBank);
          bankBusy[nextBank] = false;
        }
        uint32_t sn = 0U, bn = 0U;
        DecodeSlab(myStart + i + 1U, B, sn, bn);
        const uint64_t nextHalfOff = static_cast<uint64_t>(bn) * PLANE + static_cast<uint64_t>(sn) * SLAB_FLOATS
                                     + static_cast<uint64_t>(sub) * HALF_SLAB_FLOATS;
        CrossCoreWaitFlag<2>(static_cast<uint16_t>((i + 1U) & 1U));
        DataCopy(ioNext, outGm[nextHalfOff], HALF_SLAB_FLOATS);
        SetFlag<HardEvent::MTE2_V>(nextBank);
      }

      const LocalTensor<float> &A_use = useSlot1 ? A_mat1 : A_mat0;
      const LocalTensor<float> &D_use = useSlot1 ? D_mat1 : D_mat0;

      #pragma unroll
      for (uint32_t g = 0U; g < 2U; ++g) {
        const uint32_t go   = g * 4096U;
        const uint32_t doff = g * 1024U;
        if (g > 0U) PipeBarrier<PIPE_V>();
        VMul(tmpA, io[go], A_use[go], 4096U);
        Mul<float, false>(tmpD[0U],    io[go + 2112U], D_use[doff], 64ULL, 16, rpD);
        Mul<float, false>(tmpD[64U],   io[go + 2048U], D_use[doff], 64ULL, 16, rpD);
        Mul<float, false>(tmpD[2048U], io[go + 64U],   D_use[doff], 64ULL, 16, rpD);
        Mul<float, false>(tmpD[2112U], io[go + 0U],    D_use[doff], 64ULL, 16, rpD);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(io[go + 0U],    tmpA[0U],    tmpD[0U],    64ULL, 16, rpF);
        Add<float, false>(io[go + 64U],   tmpA[64U],   tmpD[64U],   64ULL, 16, rpF);
        Add<float, false>(io[go + 2048U], tmpA[2048U], tmpD[2048U], 64ULL, 16, rpF);
        Sub<float, false>(io[go + 2112U], tmpA[2112U], tmpD[2112U], 64ULL, 16, rpF);
      }

      SetFlag<HardEvent::V_MTE3>(bank);
      WaitFlag<HardEvent::V_MTE3>(bank);
      DataCopy(outGm[halfOff], io, HALF_SLAB_FLOATS);
      CrossCoreSetFlag<2, PIPE_MTE3>(static_cast<uint16_t>(2U + bank));
      SetFlag<HardEvent::MTE3_MTE2>(bank);
      bankBusy[bank] = true;
    }

    if (bankBusy[0]) WaitFlag<HardEvent::MTE3_MTE2>(0);
    if (bankBusy[1]) WaitFlag<HardEvent::MTE3_MTE2>(1);
    PipeBarrier<PIPE_ALL>();
  }
};

}  // namespace fps_f32_512
