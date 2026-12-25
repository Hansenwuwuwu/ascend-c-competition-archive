#pragma once
using U8=uint8_t;using U16=uint16_t;using U32=uint32_t;using U64=uint64_t;
using I16=int16_t;using I32=int32_t;using I64=int64_t;using F32=float;using F16=half;
using TD_=SegmentMinCsrTilingData;
#define AC __aicore__
#define AI __aicore__ static inline
#define AII __aicore__ inline
#define NI __attribute__((noinline))
#define NIC __attribute__((noinline,cold))
#define AIN __aicore__ static __attribute__((noinline))
#define AIA __aicore__ static inline __attribute__((always_inline))
#define AAI __aicore__ __attribute__((always_inline)) inline
#define ANI __aicore__ __attribute__((noinline))
#define ANIC __aicore__ __attribute__((noinline,cold))
#define KU static constexpr U32
#define KE constexpr U32
#define CE constexpr
#define IC if constexpr
#define TP template
#define K_ const
#define R return
#define A_ auto
#define V void
#define F_ false
#define T_ true
#define E_ else
#define SZ sizeof
#define CT continue
#define BR break
#define SC static_cast
#define RC reinterpret_cast
#define UBP __ubuf__
#define GMP __gm__
#define HE HardEvent
#define M2V HardEvent::MTE2_V
#define VM2 HardEvent::V_MTE2
#define VS HardEvent::V_S
#define SV HardEvent::S_V
#define VM3 HardEvent::V_MTE3
#define M3V HardEvent::MTE3_V
#define M2S HardEvent::MTE2_S
#define SM2 HardEvent::S_MTE2
#define M3S HardEvent::MTE3_S
#define SM3 HardEvent::S_MTE3
#define GA GM_ADDR
#define L_ LocalTensor
#define GT_ GlobalTensor
#define R_ ReinterpretCast
#define GPA GetPhyAddr
#define SGB SetGlobalBuffer
#define TV TPosition::VECCALC
#define BI GetBlockIdx
#define BN GetBlockNum
#define SMC set_mask_count
#define SMN set_mask_norm
#define SAN set_atomic_none
#define SCM set_cmpmask
#define VD vector_dup
#define VCP vcopy
#define WF WaitFlag
#define SF SetFlag
#define SFL set_flag
#define WFL wait_flag
#define E0 EVENT_ID0
#define E1 EVENT_ID1
#define E2 EVENT_ID2
#define E3 EVENT_ID3
#define E4 EVENT_ID4
#define E5 EVENT_ID5
#define V_ pipe_barrier(PIPE_V)
#define PA_ PipeBarrier<PIPE_ALL>()
#define PB(x) pipe_barrier(x)
#define VM(h,l) set_vector_mask(h,l)
#define M0 set_vector_mask(0,~0ULL)
#define M0U set_vector_mask(0ULL,~0ULL)
#define M1 set_vector_mask(~0ULL,~0ULL)
#define S8 1,1,8,8
#define S88 1,1,1,8,8,8
#define S80 1,1,1,8,0
#define S880 1,1,1,8,8,0
#define S188 1,1,1,1,8,8,8
#define S180 1,1,1,1,8,8,0
#define SA static_assert
#define U2G copy_ubuf_to_gm
#define G2U copy_gm_to_ubuf
#define U2G16 copy_ubuf_to_gm_align_b16
#define G2U16 copy_gm_to_ubuf_align_b16
#define U2G32 copy_ubuf_to_gm_align_b32
#define G2U32 copy_gm_to_ubuf_align_b32
#define U2U copy_ubuf_to_ubuf
#define DCP DataCopyPad
#define DCEP DataCopyExtParams
#define DCPEP DataCopyPadExtParams
#define DC_ DataCopy
#define EXP __builtin_expect
#define VLE vcmpvs_le
#define VGE vcmpvs_ge
#define VLT vcmpvs_lt
#define VGT vcmpvs_gt
#define VEQ vcmpvs_eq
#define CLT vcmpv_lt
#define CLE vcmpv_le
#define CGT vcmpv_gt
#define CGE vcmpv_ge
#define CEQ vcmpv_eq
#define VSL_ vsel
#define VG vgather
#define VA vadds
#define VMU vmuls
#define VSB vsub
#define VAD vadd
#define VML vmul
#define VND vand
#define VOR vor
#define VNT vnot
#define VMX vmax
#define VMN vmin
#define VSHL vshl
#define VSHR vshr
#define VBR vbrcb
#define VCM vcmin
#define VCX vcmax
#define H2F vconv_f162f32
#define F2H vconv_f322f16
#define I2L vconv_s322s64
#define L2I vconv_s642s32
#define F2I vconv_f322s32z
#define I2F vconv_s322f32
#define F2L vconv_f322s64z
#define S2F vconv_s162f32
#define F2S vconv_f322s16z
#define H2S vconv_f162s16z
#define ISS InitSocState
#define ICP ICachePreLoad
#define SYA SyncAll
#define NU _Pragma("clang loop unroll(disable)")
#define PV PIPE_V
#define PS PIPE_S
#define PM2 PIPE_MTE2
#define PM3 PIPE_MTE3
#define PA PIPE_ALL
#define EV event_t
#define AL alignas
#define OF offsetof
#define HVF __builtin_huge_valf
#define CTZ __builtin_ctz
#define VGB vgatherb
#define M32 0xffffffffULL
#define M16 0xffffULL
#define MA_ ~0ULL
#define RU(T,x) reinterpret_cast<__ubuf__ T*>(x)
#define RG(T,x) reinterpret_cast<__gm__ T*>(x)
#define CU const uint32_t
#define CQ const uint64_t
#define CI const int32_t
#define CL const int64_t
#define CH const uint16_t
#define S8_ static_cast<uint8_t>
#define SH_ static_cast<uint16_t>
#define SU_ static_cast<uint32_t>
#define SI_ static_cast<int32_t>
#define SQ_ static_cast<uint64_t>
#define SL_ static_cast<int64_t>
#define SF_ static_cast<half>
#define UBP_ __ubuf__
#define RCU_ reinterpret_cast<__ubuf__
#define RCG_ reinterpret_cast<__gm__
#define RH(x) reinterpret_cast<__ubuf__ half*>(x)
#define RQ(x) reinterpret_cast<__ubuf__ uint16_t*>(x)
#define RW(x) reinterpret_cast<__ubuf__ uint32_t*>(x)
#define RI(x) reinterpret_cast<__ubuf__ int32_t*>(x)
#define RF(x) reinterpret_cast<__ubuf__ float*>(x)
#define RB(x) reinterpret_cast<__ubuf__ uint8_t*>(x)
#define RS(x) reinterpret_cast<__ubuf__ int16_t*>(x)
#define RL(x) reinterpret_cast<__ubuf__ int64_t*>(x)
#define GH(x) reinterpret_cast<__gm__ half*>(x)
#define GW(x) reinterpret_cast<__gm__ uint32_t*>(x)
#define VI_ Order_t::VALUE_INDEX
#define CLZ __builtin_clz
#define CTZL __builtin_ctzll
#define POPC __builtin_popcount
#define TN typename
#define FU for(U32
#define UH_ Ub<half>
#define US_ Ub<int16_t>
#define UF_ Ub<float>
#define UQ_ Ub<uint16_t>
#define UW_ Ub<uint32_t>
#define O3_ 1,1,1
#define O2_ 1,1
#define O4_ 1,1,1,1
#define Z1_ 0,1
#define Z2_ 0,0
#define B_ bool
#define W_ while
#define NP_ nullptr
#define F2V Fn_<HardEvent::MTE2_V>()
#define FV2 Fn_<HardEvent::V_MTE2>()
#define FVS Fn_<HardEvent::V_S>()
#define FSV Fn_<HardEvent::S_V>()
#define FM2S Fn_<HardEvent::MTE2_S>()
#define FV3 Fn_<HardEvent::V_MTE3>()
#define F3V Fn_<HardEvent::MTE3_V>()
#define CA_ const auto
#define SE_ static_cast<event_t>
#define S0_ static_cast<event_t>(0)
#define M0L set_vector_mask(0ULL,~0ULL)
#define M0H set_vector_mask(0ULL,0xffffULL)
#define E8_ 8,8,8
#define RT_ return true
#define RF_ return false
