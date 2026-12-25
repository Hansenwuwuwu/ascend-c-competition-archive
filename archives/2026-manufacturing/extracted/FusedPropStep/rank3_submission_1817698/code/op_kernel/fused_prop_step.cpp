#include "kernel_operator.h"
#include "fused_prop_step_tiling.h"
#include "tiling_key_fused_prop_step.h"
using namespace AscendC;using u32=uint32_t;using u64=uint64_t;
#define iM FusedPropStepTilingData
#define iO 0xFFFFFFFFFFFFFFFFULL
#define jo 0xFFFFFFFFULL
#define by constexpr
#define e5 static_cast
#define e8 reinterpret_cast
#define gA MTE3_MTE2
#define ij MTE2_MTE1
#define jd vector_dup
#define ia EVENT_ID2
#define iw EVENT_ID0
#define iW EVENT_ID3
#define gJ __attribute__
#define gq __aicore__
#define iK always_inline
#define h9 PipeBarrier
#define jc SyncVtoMTE3
#define gT EVENT_ID4
#define i8 MTE1_MTE2
#define iz usedCores
#define ii sliceStorage
#define iS kInvSqrt2
#define h4 IsSameT
#define e6 __ubuf__
#define gY __cbuf__
#define iQ uint16_t
#define iq PropTwHolder
#define iY Exact64Fft1D_Fwd_Raw
#define i6 PIPE_MTE3
#define iV RawTwMul64
#define hJ M1Copy2DGmToUb
#define iU RectTwMul64
#define e9 HardEvent
#define i4 copy_gm_to_ubuf
#define jh copy_ubuf_to_gm
#define ik set_vector_mask
#define jg vconv_f322f16
#define iE SyncMTE2toV
#define _GF EVENT_ID6
#define i9 PIPE_FIX
#define gt RawVAdd
#define gs RawVSub
#define i7 RawVMul
#define gz kIsFp16
#define gv MTE2_V
#define gF V_MTE2
#define gS MTE3_V
#define gZ StorageT
#define iu blockIdx
#define h8 vgather
#define iZ vcopy
#define gy vmuls
#define _EA QuantMode_t
#define gG batchMode
#define e4 __gm__
#define _EO copy_gm_to_cbuf
#define at false
#define e7 return
#define gn GM_ADDR
#define gk m2Step
#define gC usedAic
#define gD matSz
#define gQ M_MTE1
#define h3 MTE1_M
#define gl field
#define jb set_mask_norm
#define gK tileSz
#define gV stripW
#define gw wsGmH
#define gO wsBase
#define jf GetBlockIdx
#define ie V_MTE3
#define gL PVMuls
#define h6 bBegin
#define je ConstFloatArr
#define jm SampleRealDc4
#define gU FIX_M
#define gM PVAdd
#define iy nStrips
#define jk RawSyncAllMix
#define hj aicId
#define gX PVSub
#define hK aivId
#define _BR Z2DTransformBatch
#define ji ExactCos1024
#define iJ M1Copy2DUbToGm
#define jl ExactSin1024
#define _BV img2colv2_cbuf_to_cb
#define _BW RawSyncAllAivOnly
#define h7 Mfull
#define ib M_FIX
#define jn F32ToF16CER27
#define ig legLen
#define _C1 LoadL1ToL0AFloat
#define _C2 Tr16_F32_NB
#define js set_nd_para
#define h5 gmOff
#define iF M1FullMask
#define jr copy_gm_to_cbuf_multi_nd2nz_b32s
#define iT SyncVtoMTE2
#define i5 pad_t
#define jq RectFft1D_Fwd_Raw
#define ja WfM1M2_30
#define _CD PropWN2FloatNZHolder
#define _ZF uint8_t
#define _ZH SetFlag
#define _ZI WaitFlag
#define _ZN noinline
#define _ZO template
#define _ZP typename
#define _ZQ uint32_t
#define _ZR uint64_t
#define _ZS EVENT_ID1
#define _ZX PIPE_V
#define _Z1 vconv_f162f32
#define _Z2 kIsComplex
#define _Z4 rowInElems
#define _Z5 nWorkers
#define _Z6 sliceElems
#define a4 const u32
#define a5 for(u32
#define a6 for(zc
#define a7 for(Zt
#define a8 for(ra
#define a9 ,1,1,1,8,8,8)
#define aa ,1,1,8,8)
#define ab float
#define ad else
#define ae half
#define af const
#define ag bool
#define aj static
#define ak void
#define am true
#define an template
#define ao wait_flag_dev
#define ap inline
#define aq M1TransposeF32
#define au typename
#define aw set_va_reg_sb
#define ay ffts_cross_core_sync
#define az PIPE_ALL
#define aA vmul
#define aC volatile
#define aD RawVMuls
#define aE while
#define aF prop_cube_v29
#define aG M1VecMuls
#define aJ totalSubs
#define aK vadd
#define aN RawTr5HD
#define aO event_t
#define aP vreducev2
#define aQ __cb__
#define aS __ca__
#define aT M1SetMaskW
#define aV vconv_f162f32
#define aW vadds
#define aX vsub
#define aY rotH
#define aZ kFlagS2
#define be SetHF32Mode
#define bg ExU32P
#define bj M1FFT1D
#define bk deintOdd
#define bl WaitFlag
#define bo srcR
#define bp srcI
#define bt kNormF
#define bu int32_t
#define bw __cc__
#define bx CondT
#define bz kInv
#define bD kIsComplex
#define bG s3Scale
#define bJ rfftTwI
#define bM nSlices
#define bY kFlagS3
#define c5 hasPack
#define c7 WfM2M1_30
#define c9 SfM1M2_30
#define ca WTwR28Holder
#define cd copy_gm_to_ubuf_align_b32
#define cg copy_gm_to_ubuf_align_b16
#define cm subOff
#define cn FIX_MTE2
#define co intIdx
#define cp cBytes
#define cq M1TrF32_St
#define cu isBh1
#define cy shot_b_df48
#define cz tmp0
#define cA nSub
#define cD hBase
#define cF scatter_vnchwconv_b32
#define cJ LdL0AHR27
#define cM M1BuildTw4
#define cP tEnd
#define cQ baseF
#define cS FIX_MTE1
#define cU set_fmatrix
#define cV SyncMTE2toS
#define cW LoadHRows28
#define cY hpA2
#define cZ rBytes
#define d5 hScale
#define d6 F16_512_FusedRC
#define d7 ConstPropWN2FloatNZ
#define d9 SetFlag
#define da LdL0B28
#define db M1StageR8_S1
#define de nOff
#define dg dstR
#define dh dstI
#define dj botI
#define dk dstOff
#define dl M1W0In
#define dm const_cast
#define dp Ld32Q_R106
#define dq tRem
#define dt sEnd
#define dv copy_ubuf_to_gm_align_b32
#define dw copy_ubuf_to_gm_align_b16
#define dx M1U32
#define dy M1W0Bar
#define dz SyncStoMTE3
#define dC sCpx
#define dD botR
#define dF U64A
#define dH tw128R
#define dJ subBeg
#define dK PIPE_V
#define dM set_fmatrix_b
#define dN M1BuildRfftTw
#define dQ revS0
#define dT uint64_t
#define dU MTE1_FIX
#define dW M1ColFFT
#define dX PIPE_MTE2
#define dY M1TransposeCpx2D
#define dZ Hhs128Fp32Holder
#define ea ConstPropTwTable
#define eb ConstPropMetaZ2D
#define ec ConstPropMetaCpx
#define ed off1
#define ee gIdx
#define ef M1W0Cp
#define eg Swap4x4
#define eh PHB28H_Batch
#define ei revSN
#define ej LoadHRows28_Inl
#define ek Hhs128Fp32Const
#define el ConstCubeWH_R28
#define em sBeg
#define en iter
#define eo curB
#define ep bEff
#define eq M1Uh
#define er outH
#define es M1Uf
#define et tmpRB
#define eu tmpIB
#define ew nOff1
#define ex nOff0
#define ey tw128I
#define ez rowBlk
#define eC blkLen
#define eD bStart
#define eE bCount
#define eF M1W0St
#define eH rowScale
#define eJ rowGroup
#define eK cpxPipe5
#define eL SyncStoMTE2
#define eM RawFft1D_M1
#define eN RawApplyTwM
#define eO RFMV_BhB_28
#define eP RFMV_Bh1_28
#define eQ CalcBlkKSub
#define eS ConstRectSmall
#define eT Radix4InPlaceStrided
#define eU IssueLoadPair2BChunk
#define eV ubPitch
#define eW totalP1
#define eX srcBase
#define eY gmPitch
#define eZ useTransH
#define g2 use2SCand
#define g3 twTotFull
#define g4 localRank
#define g5 hRevLoIdx
#define g6 hRevHiIdx
#define g7 M1SyncAll
#define g8 LdL0BHR27
#define g9 EVENT_ID6
#define ga topR
#define gb topI
#define gc tPer
#define gd rowB
#define ge pre1
#define gf nGrp
#define gg imA4
#define gj idx2
#define jt DT_FIELD
#define ju 256u
#define jv 64u
#define jw 16u
#define jx 4096u
#define jy 128u
#define jz 2048u
#define jA 0ULL
#define jB 1024u
#define jC 512u
#define j1 32u
#define j2 1.0f
#define j3 8192u
#define j4 0.0f
#define j5 32ULL
#define j6 double
#define j7 GetffstMsg
#define j8 1ULL
#define j9 512ULL
#define kV struct
#define la SYNC_AIC_FLAG
#define ld using
#define le AscendC
#define lf 2ULL
#define li for
#define lj 128
#define ll 0.5f
#define lm SYNC_AIV_ONLY_ALL
#define lq nullptr
#define lr EXEC_MODE
#define ls 0xFFFFULL
#define lt alignas
#define lu 16ULL
#define lv 4ULL
#define lw 256
#define ly 8192
#define lD SYNC_AIV_FLAG
#define lE 1024
#define lF SYNC_AIC_AIV_FLAG
#define lG 512
#define lH noinline
#define lJ 2048
#define lL break
#define lO load_cbuf_to_cb
#define lP 8ULL
#define lR sizeof
#define lU PIPE_MTE1
#define aB e5<u64>
#define aM e5<u32>
#define aU e5<_ZF>
#define a_ e5<iQ>
#define bq e5<bu>
#define bv e5<ab>
#define b_ e5<ae>
#define cx e8<u64>
#define cN e8<e4
#define c_ bl<e9::gv>
#define dd d9<e9::gv>
#define d_ hJ<ab>
#define eG iJ<ab>
#define e_ hJ<ae>
#define g_ h9<az>
#define hy _ZI<e9::gF>
#define hz _ZI<e9::gA>
#define hV _ZH<e9::gF>
#define hX _ZH<e9::gA>
#define hY _ZI<e9::gS>
#define h_ _ZH<e9::gS>
#define iX EVENT_ID1
#define i_ usedCores
#define j_ workspace
#define k_ uint8_t
#define l3 LoadData3DParamsV2Pro
#define l4 LoadData3DV2L12L0BCal
#define l5 LoadData3DV2L12L0ACal
#define l6 chunkB
#define l7 wsStride
#define l8 ASCEND_IS_AIC
#define l9 ASCEND_IS_AIV
#define lz M1W0De
#define lK M1W0Ld
#define lQ channelSize
#define lV extConfig
#define lY namespace
#define lZ copy_gm_to_cbuf_multi_nd2nz_b16
#define l_ load_cbuf_to_ca
#define mO 128ULL
#define mR 16384u
#define mT 64ULL
#define n3 256ULL
#define n4 768u
#define n5 16384ULL
#define n7 1536u
#define n8 192u
#define n9 3072u
#define nl 16320u
#define nn 12288u
#define np 2560u
#define nq 32768u
#define nt 32768ULL
#define nv 1024ULL
#define nw 24576u
#define nx 2048ULL
#define ny 6144u
#define nz 4096ULL
#define nD 65536ULL
#define nE 49152u
#define nF 0xFFFFFFFFu
#define nK dL[2u*j+1u]=dL[2u*j]+j5
#define nM af e4 iM*td=e8<af e4 iM*>(tiling)
#define nN 0.7071067811865475244f
#define nO norm
#define nQ dL[2u*j+1u]
#define nV a5 i=0u
#define nY value
#define nZ if by(gz)
#define n_ if(!inv)
#define o9 a5 j=0u
#define oc a5 r=0u
#define od dL[2u*j]
#define oe Uf ub=e8<Uf>(j9)
#define og dL[4u*k+3u]=dL[4u*k+2u]+j5
#define oh _ZF za=(cl>=jv)?aU(cl>>6u):1u
#define ol if by(bD)
#define oo u64 lo=U64(B-1u)*imD*lf
#define op u32 cur=((N1-k0)>Ml)?Ml:(N1-k0)
#define oq if(sub==0u)
#define ot td->tileN
#define ou _ZR qO=bB+(zy(q)*zy(S)+zy(l))*zy(sqF)
#define ov if by(!bz)
#define ow if(fl&8u)
#define ox if(fl&4u)
#define oy af mn _YJ=mg(N)*(lf*M)
#define oz dL[4u*k+1u]=dL[4u*k+0u]+j5
#define oD u32 h=(_YL==1u)?0u:(Mg&(_YL-1u))
#define oE if(!Sg)
#define oJ a5 s=0u
#define oK a4 _YI=(gG==1u)?M:(2u*M)
#define oM Zz rp=qj((DI<=jv)?1u:(DI>>6u))
#define oQ val.data
#define oU a5 k=0u
#define oV if(b==h6||Bh>1u)
#define oW a6 o=0u
#define oX u32 bn=(_YL==1u)?Mg:(Mg/_YL)
#define oY tw16
#define oZ zc cl=((zh-o)>ju)?ju:(zh-o)
#define o_ data
#define p8 if(Bh==1u)
#define p9 c0i*he0+cm2r*heM2
#define pb zc c=((zK-o)>nl)?nl:(zK-o)
#define pc oz4_cube::RunOz4Cube
#define pd u32 bEnd=bBeg+bPer+((hj<bRem)?1u:0u)
#define pf u32 bBeg=hj*bPer+((hj<bRem)?hj:bRem)
#define pg if(fl&1u)
#define pj d9<e9::gS>(iw)
#define pm bl<e9::gS>(iw)
#define pn af mn _YJ=(mD!=jA)?mD:(mg(N)*(lf*M))
#define po a4 M=(gG==3u)?(h7>>1u):h7
#define pp type
#define pt if(B&1u)
#define pu dL[4u*k+2u]
#define px dL[4u*k+1u]
#define py if(active)
#define pz h6=iu*WR+((iu<WG)?iu:WG)
#define pA bw ab*l0C=e8<bw ab*>(jA)
#define pB WF=h6+WR+((iu<WG)?1u:0u)
#define pC af mn _YK=(gG==1u)?(mg(N)*M):mg(M)
#define pD if(fl&(jw<<sl))
#define pE if(fl&(4u<<sl))
#define pF if(cl<jv)aT(cl)
#define pG h9<i6>()
#define pJ dL[2u*i+1u]=dL[2u*i]+j5
#define pK ag h1=(2u*(mV+mf)+1u<B)
#define pT Zt L2c=(N==ju)?jw:((N==jC)?j1:jv)
#define pU af mn ii=mg(N)*mg(h7)*(bD?lf:j8)
#define pV a4 mh=aM((m0>>20ULL)&0xFFFFFULL)
#define pW Zz DV=qj((xp+63u)>>6u)
#define pX zc cl=((mid-c0)>ju)?ju:(mid-c0)
#define pY if(vP||vT)
#define pZ if by(_Z2)
#define p_ 0.9238795325f
#define r5 0.7071067812f
#define r6 0.3826834324f
#define r7 mf<e9::ie>(iw)
#define r9 mf<e9::gv>(mm)
#define rJ mf<e9::gv>(iw)
#define rK me<e9::ie>(iw)
#define rN d9<e9::gA>(iw)
#define rQ cBase
#define r_ bl<e9::gA>(iw)
#define t8 kI(xf KV(Vt)*N kE)kf fY(Ku KH)
#define t9 if(q==0u)
#define ta if(fl&2u)
#define tb if(R==8u)
#define te if(!wide)
#define tf iQ sRep=(W9>1u)?1u:0u
#define tg i4(xf KV(Vs)*N kE)kf fY(KG KH)
#define tj e4 gZ*fGm=cN gZ*>(gl)
#define tl a4 eo=aM((m0>>j8)&0x7FFFFULL)
#define tn 1280u
#define tq e4 jt*hGm=cN jt*>(h)
#define tu e4 gZ*hGm=cN gZ*>(h)
#define tv Zt st=(DI<=jv)?jv:DI
#define tx r[0]=zG?(ll*(r0+i0)):(r0+i0)
#define ty if(cl<jv)iF()
#define tz i[0]=zG?(ll*(r0-i0)):(r0-i0)
#define tD fl&=~(jw<<sl)
#define tJ fl&=~(4u<<sl)
#define tK af mn mD=Mv?(mg(N)*mg(M)):jA
#define tT if by(!bD)
#define tU zc cl=((N-c0)>ju)?ju:(N-c0)
#define tV zc cR=((N-r0)>ju)?ju:(N-r0)
#define tW zc cR=((N-r0)>jC)?jC:(N-r0)
#define tX sL[2u*i+1u]
#define tY if(q==2u)
#define tZ if(q==1u)
#define t_ if(b+1u<WF)
#define u4 af _ZF zk=aU(W>>3u)
#define u5 af _Y1 m_=YW(M>>6u)
#define u6 384u
#define u7 u64 zX=zy(bc)*_Z6+zy(r)*zh
#define u8 ab nmF=bv(bq(N))*bv(bq(M))
#define u9 4097.0f
#define ua 1792u
#define ud zc zK=(_Z4+7u)&~7u
#define ue wk W9=e5<wk>(C>>3)
#define ug sa s_=mp<sa>(jf())
#define uh sL[8u+i]
#define uk fl|=(4u<<sl)
#define ul a4 mC=FastLog2(N1)
#define um zc cl=((N-o)>jC)?jC:(N-o)
#define un u32 c=((n-o)>nl)?nl:(n-o)
#define uo if(Ml>N1)Ml=N1
#define up a5 q=0u
#define uq _Y1 me=YW(cur)
#define us ScaleH_NF
#define ut 0.25f
#define uu if by(!I)
#define uv aQ ae*l0B=e8<aQ ae*>(jA)
#define ux _ZF za=aU(cl>>6u)
#define uy DL(VS,VR,VT,VU,VT,VU,v3)
#define uB sub:(2u*pr)
#define uD dL[4u*k+0u]
#define uE a6 j=0u
#define uG 1088u
#define uJ vh=Dn[896u+Dw]k8
#define uN p.fMatrixCtrl=am
#define uO if by(!kRealOut)
#define uT hOut
#define uU aY[0]=(N2-1u)*2u
#define uV Uf ub=ma<Uf>(j9)
#define uW RSAC()
#define uX e4 gZ*oGm=cN gZ*>(out)
#define uY Zz dV=qj((xp+63u)>>6u)
#define u_ wsBase
#define w5 S_MTE2
#define w6 PIPE_S
#define w8 u32 iu=aM(jf())
#define w9 set_nd_para(j8)
#define wb if(m2&(1u<<q1))
#define wd if(m2&(1u<<q0))
#define we if(m2&(1u<<pq))
#define wh fL(rL,iL,DU,xp)
#define wj dstBase
#define wl dM((j8<<lu)|mT)
#define wn cU((j8<<lu)|mT)
#define wp a7 r=0u
#define wq a6 k=0u
#define wt h9<dK>()
#define wu a7 dr=0u
#define ww u32 mS=(aJ+mo-1u)/mo
#define wx rawF4
#define wy prop_ro_dedup
#define wz nPipe
#define wA isInv
#define wB i4(DU+N KV(c1)*N kE)
#define wD chIdx
#define wF baseB
#define wG baseA
#define wH 3584u
#define wJ 0.9807852804f
#define wK 0.8314696123f
#define wL 0.5555702330f
#define wM 0.1950903220f
#define wN xH0V_H
#define wO u32 rb=mp-1u-r
#define wQ twRowI
#define wT reps
#define wU repBlk
#define wV mf<e9::gF>(iw)
#define wW mf<e9::gA>(iw)
#define wY me<e9::gv>(mm)
#define wZ me<e9::gv>(iw)
#define w_ me<e9::gF>(iw)
#define xa me<e9::gA>(iw)
#define y0 lineStride
#define y2 dcGain
#define y3 cycE
#define y4 colNeg
#define y5 c_(ia)
#define y6 a4 hj=aM(jf())
#define y7 PIPE_M
#define y8 M1TiledGmTranspose
#define y9 M1FFT1D_2X
#define ya FusedRC_28
#define yb D1=Dn[640u+Dw]
#define yc ConstH256S
#define yd 65535u
#define ye 288u
#define yf 10240u
#define yg val.mats[0]
#define yi if by(!_Z2)
#define yj a8 t=0u
#define yk a5 c=0u
#define yl a4 mV=aM(m0>>40ULL)
#define ym vmax
#define yn totalP5
#define yo tmpRA
#define yp tmpIA
#define yq small_v3
#define yr slK1
#define ys rev8Row
#define yt p2St
#define yu nextTask
#define yv nPer
#define yw l1FS
#define yy hOff
#define yz hB64Addr
#define yA cpxPipe
#define yB cacheBeg
#define yC blks
#define yD RawFft1D_N32_NoTr
#define yE RawDeint
#define yF M1Tr5HD
#define yG M1StageR8_M1
#define yH IssueLoadZ2DChunk
#define yI ConstWTw_R28
#define yJ ConstExact16
#define yK 576u
#define yL 320u
#define yM 2304u
#define yN zero
#define yO ubRowB
#define yP twMLen
#define yQ slBase
#define yR scList
#define yS nK2BLo
#define yT kNegSin64
#define yU hSlice
#define yV hRaw
#define yW hBuilt
#define yX gmRowB
#define yY gMax
#define yZ dstAoS
#define y_ canHCache
#define Bd WfM1M2_C4
#define Bf Swap4x4CE
#define Bg SfM2M1_C4
#define Bj Radix4InPlaceRow
#define Bk Q4InnerFft128Raw
#define Bl IssueLoadHStream
#define Bm F16_512_RFMA_Blk
#define Bn EVENT_ID7
#define Bo CubeWH_R28Holder
#define Bp 524288ULL
#define Bq 360448ULL
#define Bs 327680ULL
#define Bt 262144ULL
#define Bu 131072ULL
#define Bw 0.125f
#define Bx nIsP4
#define By invNM
#define C1 field
#define C2 elemB
#define C3 StageScrCap
#define C4 RunPairCube
#define C5 M1DeintTr32
#define C6 ConstHhs128
#define C7 0.98078528f
#define cG(q0_,q1_,q2_) qc(aX,q0_,q1_,q2_,Qy)
#define tA(q0_,q1_,q2_,q3_) qc(q0_,q1_,q2_,q3_,Qy)
#define Aj(q0_,q1_,q2_) qb(gy,q0_,q1_,q2_,Qy)
#define Ak(q0_,q1_,q2_,q3_) qb(q0_,q1_,q2_,q3_,Qy)
#define Al(q0_,q1_,q2_) aK(q0_,q1_,q2_,me,1,1,1,mc,mb,mb)
#define Am(q0_,q1_,q2_) aX(q0_,q1_,q2_,me,1,1,1,mc,mb,mb)
#define An(q0_,q1_,q2_,q3_) Wf(q0_,q1_,q2_,q3_,1,0,0,am,inc)
#define Ao(q0_,q1_,q2_) jd(q0_,q1_,q2_,1,1,8,0)
#define Ap(q0_,q1_,q2_) aK(q0_,q1_,q2_,za,1,1,1,zf,8,8)
#define Aq(q0_,q1_,q2_) aX(q0_,q1_,q2_,za,1,1,1,zf,8,8)
#define As(q0_,q1_) Wf(q0_,q1_,0,8,4,3,0,at,inc)
#define At(q0_,q1_,q2_) aA(q0_,q1_,q2_,me,1,1,1,mb,mc,0)
#define Au(q0_,q1_,q2_,q3_) aA(q0_,q1_,q2_,q3_,1,1,1,8,8,0)
#define Av(q0_,q1_) qb(aW,q0_,q1_,DA,1)
#define Aw(q0_,q1_) Wf(q0_,q1_,0,1,1,0,0,at,inc)
#define Ax(q0_,q1_,q2_,q3_) aA(q0_,q1_,q2_,q3_,1,1,0,8,8,1)
#define Ay(q0_,q1_,q2_) aK(q0_,q1_,q2_,me,1,1,1,mb,mc,mc)
#define Az(q0_,q1_,q2_) aX(q0_,q1_,q2_,me,1,1,1,mb,mc,mc)
#define AA(q0_,q1_,q2_,q3_) aK(q0_,q1_,q2_,q3_,1,1,1,d8,Wr,Wr)
#define AB(q0_,q1_,q2_,q3_) aX(q0_,q1_,q2_,q3_,1,1,1,d8,Wr,Wr)
#define AC(q0_,q1_,q2_) aK(q0_,q1_,q2_,za,1,1,1,8,zk,zk)
#define AD(q0_,q1_,q2_) aX(q0_,q1_,q2_,za,1,1,1,8,zk,zk)
#define AE(q0_,q1_,q2_) gs(q0_,q1_,q2_,r8)
#define AF(q0_,q1_,q2_) gt(q0_,q1_,q2_,r8)
#define AG(q0_,q1_,q2_) aA(q0_,q1_,q2_,4,1,1,0,Wr,Wr,1)
#define AH(q0_,q1_) Wf(q0_,q1_,0,2,2,0,0,at,inc)
#define AI(q0_,q1_,q2_) aX(q0_,q1_,q2_,za,1,1,1,zf,zf,8)
#define AJ(q0_,q1_,q2_) aK(q0_,q1_,q2_,za,1,1,1,zf,zf,8)
#define AK(q0_,q1_,q2_) gt(q0_,q1_,q2_,8u)
#define AL(q0_,q1_,q2_) gs(q0_,q1_,q2_,8u)
#define AM(q0_,q1_,q2_,q3_) _U(q0_,q1_,q2_,q3_,0,0)
#define AN(q0_,q1_) i4(q0_,q1_,0,1,lE,0,0)
#define AO(q0_,q1_,q2_) gt(q0_,q1_,q2_,1u)
#define AP(q0_,q1_,q2_,q3_) _G(q0_,q1_,q2_,q3_,0,0)
#define AQ(q0_,q1_,q2_) gs(q0_,q1_,q2_,1u)
#define AR(q0_,q1_,q2_) aX(q0_,q1_,q2_,me,1,1,1,mb,mb,mb)
#define AS(q0_,q1_,q2_) aA(q0_,q1_,q2_,32,1,1,0,16,16,1)
#define AT(q0_,q1_,q2_) aK(q0_,q1_,q2_,8,1,1,1,64,8,8)
#define AU(q0_,q1_,q2_) aX(q0_,q1_,q2_,8,1,1,1,64,8,8)
#define AV(q0_,q1_,q2_) i7(q0_,q1_,q2_,1u)
#define AW(q0_,q1_,q2_) gt(q0_,q1_,q2_,r4)
#define AX(q0_,q1_,q2_) gs(q0_,q1_,q2_,r4)
#define AY(q0_,q1_,q2_) gM(q0_,q1_,q2_,r)
#define AZ(q0_,q1_,q2_) gX(q0_,q1_,q2_,r)
#define A_(q0_,q1_,q2_,q3_) vadd(q0_,q1_,q2_,q3_,1,1,1,8,8,8)
#define B0 set_va_reg_sb(VA0,dL);set_va_reg_sb(VA1,dL+8);set_va_reg_sb(VA2,sL);set_va_reg_sb(VA3,sL+8);
#define B2 aw(VA0,dL);aw(VA1,dL+8);aw(VA2,sL);aw(VA3,sL+8);
#define B3 aw(VA0,dA);aw(VA1,dA+8);aw(VA2,sA);aw(VA3,sA+8);
#define B4 _B Df nr=_B Qa(_B Qb(wR,st1R),_B Qb(wI,st1I));_B Df ni=_B q_(_B Qb(wR,st1I),_B Qb(wI,st1R));wR=nr;wI=ni;
#define B5 _B xH0V<at>(hGm,hOff,N,M,c0,xf,DU,lq,gI);_B xH0V<at>(hGm,hOff,N,M,c1,xf,DU+N,lq,gI);_B xH0V<at>(hGm,hOff,N,M,Vs,xf+jC,xf,lq,gI);_B fY(DU+2u*N,xf,N,fR,v3);
#define B6 af u64 halfSz=_Z<u64>(mC)*_Z<u64>(mC);af u64 oTop=_Z<u64>(lb)*sEl+_Z<u64>(col)*_Z<u64>(mC);af u64 oBot=oTop+halfSz;af u16 hBlks=_Z<u16>(mC>>3u);
#define B7 af u32 myB=(t+uAc)*2u+sub;af u32 lbB=myB/nRB;af u32 rowB=(myB-lbB*nRB)*rLS;af u64 wsOffB=_Z<u64>(lbB)*sEl+_Z<u64>(rowB)*_Z<u64>(mC);
#define B8 af u32 myA=t*2u+sub;af u32 lbA=myA/nRB;af u32 rowA=(myA-lbA*nRB)*rLS;af u64 wsOffA=_Z<u64>(lbA)*sEl+_Z<u64>(rowA)*_Z<u64>(mC);
#define B9 vf=Dn[u6+Dw];D0=Dn[jC+Dw];yb;vg=Dn[n4+Dw];
#define Ba by ag kCpx=OzIsSame<DTF,ak>::value;by ag kFp16=OzIsSame<DTF,ae>::value;_UF rH=tile,*iH=tile+K1;af u32 lb=myTile/nRB;
#define Bb af u32 r0=rt*xl;ULr<ak>(rL,iL,DU,v3,field,bOff+_Z<u64>(r0)*1024ULL,xp);_B VI(rH,rL,xl,M,v3);_B VI(iH,iL,xl,M,v3);
#define BA af u32 myRow=t*2u+sub;af u32 lb=myRow/N;af u32 row=myRow-lb*N;af u64 wsOff=_Z<u64>(lb)*sEl+_Z<u64>(row)*2048ULL;
#define BC by ag kCpx=OzIsSame<DTF,ak>::value;by ag kFp16=OzIsSame<DTF,ae>::value;af u32 lb=myRow/N;af u32 row=myRow-lb*N;
#define BD Df pR=Qc(sR,hr),pI=Qc(sI,hr);zh KX hi;zi KX lo;zj KY hi;
#define BE af u64 outN=1ULL<<oNS;af u64 row=wsOff>>oNS;af u64 subOff=wsOff&(outN-1ULL);af u64 oR=(row<<(oNS+1u))+subOff;
#define BF ULh(h,hOff,N,M,c0,DU,v3);ULh(h,hOff,N,M,c1,DU+N,v3);ULh(h,hOff,N,M,Vs,xf,v3);_B fY(DU+2u*N,xf,N,fR,v3);
#define BG _B Df nr=_B Qa(_B Qb(wR,stR),_B Qb(wI,stI));_B Df ni=_B q_(_B Qb(wR,stI),_B Qb(wI,stR));wR=nr;wI=ni;
#define BH Uf mJ=ub,mF=ub+jw*mL+jy,ml=ub+j1*mL+ju;Uf mX=ml+j3,mY=mX+jB,MT=mY+jB,ng=MT+jB;jb();ik(jA,iO);
#define BJ op;uq;u32 sz=cur*gk;Uf rB=mJ+k0*mq,iB=mF+k0*mq;
#define BK UMa();A_(rH,rH,rL,64u);A_(iH,iH,iL,64u);UPv();
#define BL Df pR=Qa(Qc(sR,hr),Qc(sI,hi)),pI=q_(Qc(sR,hi),Qc(sI,hr));zh KX hi;zi KX lo;zj KY hi;
#define BN gt(WL,Wm,Wm+jC,4u);gs(WM,Wm,Wm+jC,4u);gt(WV,Wm+ju,Wm+n4,4u);gs(WW,Wm+ju,Wm+n4,4u);
#define BO ZN zT=ql(b0+bc)*zx KM zy;kx(zh,V4[0]+x0 K6);kx(zi,V4[1]+x0 K6);kx(zj,V4[2]+x0 K6);
#define BQ by ag bD=h4<jt,ak>::nY;by ag gz=h4<jt,ae>::nY;ld gZ=au bx<bD,ab,jt>::pp;tj;
#define BR Wl();ik(jA,ls);aK(Wn,WL,WV,4,1,1,1,8,2,2);aX(Wn+j1,WL,WV,4,1,1,1,8,2,2);
#define BT AO(WL,Wm,Wm+jy);AQ(WM,Wm,Wm+jy);AO(WV,Wm+jv,Wm+n8);AQ(WW,Wm+jv,Wm+n8);
#define BU vsR[0]=vsR[0]+nmF*dc0;vsI[0]=vsI[0]+nmF*dc1;_U6(S_V,gT);_U7(S_V,gT);
#define BV tv;oM;qB(DI);Dd(rH+fA,rL+fA,iH+fA,iL+fA,DU+fA,ZX,kJ+fA,ZX,rp,st,v3);
#define BW KI vX=e8<KI>(vN);KI vY=e8<KI>(h);KI vZ=e8<KI>(vO);kv zz=e8<kv>(zr);
#define BX qy();qs();Zt bc=Dw/M,l=Dw%M,bh=(b0+bc)%Bh;ZN x0=ql(bc)*xH+ql(l)*zu;
#define BY fY(Vk,rL+o1 kK);fY(Vl,iH+o1 kK);fY(Vm,iL+o1 kK);ab KT D0,D1,vg,vh;
#define BZ le::l3 p;p.lQ=e5<u16>(K);p.lV=(aB(M)<<lu)|aB(K);le::l5(dst,src,p);
#define C8 Zt c0=k,Vs=(M-c0)KU;Zt c1=k+mC,Vt=(M-c1)KU;kI(DU KV(c0)*N kE);wB;
#define C9 Df wr,wi;Qe(k,M KS wr,wi);Df rs=qY(wr.hi),Vu=qY(wi.hi);DY=wr.hi;
#define Ca fY(rH+o1,Vj kK);fY(rL+o1,Vk kK);fY(iH+o1,Vl kK);fY(iL+o1,Vm kK);
#define Cb LoadTwN(mX,mY,N1,N2);LoadTwM(MT,ng,M1);_U6(M6,_YU);_U6(gv,_YU);
#define Cc c7(q);_r*bC=l0B+sl*mR;_i*cC=l0C+sl*mR;da<j1,ju>(bC,lI[q]);
#define Cd Ap(d1r,t1,t7);Aq(d3r,t1,t7);Aq(d1i,t5,t3);Ap(d3i,t5,t3);
#define Ce Aq(d1r,t1,t7);Ap(d3r,t1,t7);Ap(d1i,t5,t3);Aq(d3i,t5,t3);
#define Cf Df rs=qY(xS.hi),Vu=qY(xT.hi);DY=xS.hi;DZ=xS.lo;ve=rs.hi;
#define Cg UMa();jd(rL,j4,64u,1,1,8,8);jd(iL,j4,64u,1,1,8,8);UPv();
#define Ch _w(h3,ev);mad(cC,l0A,bC,64,64,lw,0,0,0,1);_s(gQ,ev);uk;
#define Ci Zt lb=rt/xm;Zt xo=(rt-lb*xm)*xl;Zt b=b0+lb;Zt xp=xl*mC;
#define Cj da<j1,ju>(bC+mS,lI[q]+mS);c9(q);m2|=(1u<<q);_s(h3,ev);
#define Ck e2i=Wk+12u*C;e2r=Wk+13u*C;e3i=Wk+14u*C;e3r=Wk+15u*C;
#define Cl s22=Wk+20u*C;s20=Wk+21u*C;s23=Wk+22u*C;s21=Wk+23u*C;
#define Cm Zt lb=t/VV;Zt V0=t-lb*VV;Zt br=V0/tC;Zt bc=V0-br*tC;
#define Cn Zt Dw=kj*(jy/M);DY=Dn[Dw];DZ=Dn[jy+Dw];ve=Dn[ju+Dw];
#define Co _U6(V_S,gT);_U7(V_S,gT);u8;aC e6 ab*vsR=sR,*vsI=sI;
#define Cp Zt Dw=k*(jy/M);DY=Dn[Dw];DZ=Dn[jy+Dw];ve=Dn[ju+Dw];
#define Cq le::l3 p;p.lQ=e5<u16>(N);p.lV=(aB(K)<<lu)|aB(N);uN;
#define Cr e0r=Wk+8u*C;e0i=Wk+9u*C;e1i=Wk+10u*C;e1r=Wk+11u*C;
#define Cs zY[k]=sR.hi;zZ[k]=sR.lo;z0[k]=sI.hi;z1[k]=sI.lo;
#define Ct vc=Wk+jw*C;vb=Wk+17u*C;vj=Wk+18u*C;va=Wk+19u*C;
#define Cu gL(mJ,m9,MV,rc);gL(mF,m9+jx,Mx,rc);_U8();m8=mJ;
#define Cv ra rw=ee/iy;rh=ee-rw*iy;bL=rw/nPr;pr=rw-bL*nPr;
#define Cw ra rw=ee/ep;bL=ee-rw*ep;pr=rw/iy;rh=rw-pr*iy;
#define Cx s0=Wk+0u*C;s1=Wk+1u*C;s5=Wk+2u*C;s2=Wk+3u*C;
#define Cy s6=Wk+4u*C;s3=Wk+5u*C;s7=Wk+6u*C;s4=Wk+7u*C;
#define Cz _SF(gQ,e);fl|=4u<<sl;_SF(ib,e);_WF(ib,e);
#define CA DZ=wr.lo;ve=rs.hi;vf=rs.lo;D0=wi.hi;
#define CB vf=rs.lo;D0=xT.hi;D1=xT.lo;vg=Vu.hi;
#define CD _U6(gA,ev);MU[Mn]=am;k2=nk2;mp=MQ;
#define CE qy();qs();qx();Zt bc=Dw/N,r=Dw%N;
#define CG ;aS ae*ro=e8<aS ae*>(jA);uv;pA;
#define CH rm=Bx;ir0=nIr0;rh=nSIdx;rR=ex;
#define CI af u64 oA=_Z<u64>(lb)*sEl+_Z<u64>(colA0)*N;af u64 oB=_Z<u64>(lb)*sEl+_Z<u64>(colB0)*N;af u32 u0=(2u*dPair)*N,u1=(2u*dPair+1u)*N;
#define CJ KA vP=Km ak Ks;KA vQ=Km ae Ks;ld vS=au bx<vP,ab,jt>::pp;
#define CK Y4(rf[0],gw+ex,0,1,N2,gV,0,YO(rk),N2,1,0);Y4(rf[0]+gD,gw+ex+rO,0,1,N2,gV,0,YO(rk),N2,1,0);YS(ij,iw);
#define CL UV2();_G(DU,sc+_Z<u64>(p)*pStFull+_Z<u64>(r0),jC,1u,63u,0u)U2V();_B VL(xv[p],DU,xl,M,v3);
#define CN Wl();aP(U32(Wm),U32(W2),U32(W2),lj,1,1,8,0);aP(U32(Wq),U32(W2),U32(W2),lj,1,2,8,0);
#define CO u32 o=s*jv;aK(Wn+o,WL+o,WV+o,4,1,1,1,32,2,2);aX(Wn+o+j1,WL+o,WV+o,4,1,1,1,32,2,2);
#define CP af u32 k=ks[si];af u32 c0=k,c0n=(M-c0)&(M-1u);af u32 c1=k+mC,c1n=(M-c1)&(M-1u);
#define CQ es t0=zl,t1=zl+ju,t2=zl+jC,t3=zl+n4;es t4=zl+jB,t5=zl+tn,t6=zl+n7,t7=zl+ua;u4;
#define CR Uh VH=qn(zi);jg(VH,zh,zU,1,1,4,8)k5 qt();Xz<ae>(vZ+zT,VH,1u,M,M,(M+15u)&~15u);
#define CT ;UMa();_G(Dn,const_cast<_ZG>(_B qP<>::val.data),1u,jy,0,0)_B fP(fQ,fR,N);
#define CU u64 sL[16],dL[16];u64 sR0=dF(bo),sI0=dF(bp);u64 dR0=dF(dg),dI0=dF(dh);
#define CV af u32 myPair=t*2u+sub;af u32 lb=myPair/hMC;af u32 pIdx=myPair-lb*hMC;
#define CW ;sR=q_(sR,Qa(Qb(xR,wr),Qb(xI,wi)));sI=q_(sI,q_(Qb(xR,wi),Qb(xI,wr)));
#define CX UV3();_U(oSlice+_Z<u64>(cid*16u)*1024ULL,zU,1u,K2,0,0)U3V();U32();
#define CY _U7(gA,nEv);_U7(gF,nEv);MU[mK]=at;
#define CZ k9 zs=qi(jf());k9 i_=td->i_;k9 B=td->B,N=td->N,M=td->M,Bh=td->Bh;
#define C_ by ag gz=h4<jt,ae>::nY;ld gZ=au bx<h4<jt,ak>::nY,ab,jt>::pp;tu;
#define E2 u32 pos=(l1p<<6u)|l2;u32 l=(l2<<log2M1)|l1;t.perm[pos]=l*4u;
#define E3 BX kx(zh,V4[0]+x0 K7);kx(zi,V4[1]+x0 K7);kx(zj,V4[2]+x0 K7);
#define E4 u32 mp=0u,ME=0u;ag ms=at;nc(mx,M7,Mr,isK0,N2,mQ,mp,ms,ME);
#define E5 tA(aK,Dc,s3,s7)k5 cG(s0,s8,s0);cG(s1,s9,s1);cG(s2,Db,s2);
#define E6 c7(q);aQ ae*bCur=l0B+sl*(2u*gD);bw ab*r4=l0C+sl*(2u*gD);
#define E7 cG(s3,Dc,s3)k5 cG(s4,s4,s0);cG(s5,s5,s1);cG(s6,s6,s2);
#define E8 _UF DU=ub+16384u;_UF Dn=ub+20480u;_UF xd=ub+21504u;
#define E9 u64 sL[16],dL[16];oJ;s<4u;
#define Ea ay(i6,le::j7(0x0u,le::lm));ao(le::lm);g_();
#define Eb _UF rL=ub+K4;_UF iH=ub+K8;_UF iL=ub+12288u;
#define Ec gt(Wq,Wn,Wk,jv);gt(Wn,Wp,Wk+jx,jv);Wl();
#define Ed gs(Wq,Wn,Wk,jv);gs(Wn,Wp,Wk+jx,jv);Wl();
#define Ee Ci Zt xq=xl*M;pW;Zz xr=qj((xq+63u)>>6u);
#define Ef qr();aV(DU,hT,qj(xp>>5u),1,1,8,4);qk();
#define Eg ld u32=uint32_t;ld u64=dT;ld u16=iQ;
#define Eh oe;BH Cb _U7(M6,_YU);_U7(gv,_YU);
#define Ei _U6(gF,ev);_U6(ie,ev);_U7(ie,ev);
#define Ej oD;oX;u32 mf=eD+(bn/N2),n2=bn%N2;
#define Ek C9 CA D1=wi.lo;vg=Vu.hi;vh=Vu.lo;
#define El u32 qw=aM(_YK),qc=jv/qw;up;q<qc;
#define Em _U7(gA,iw);_U7(gS,iw);_V4[0]=at;
#define En g_();ay(i9,j7(0x0u,la));ao(la);
#define Eo _U6(gv,iw);_U7(gv,iw);jb();
#define Ep bestNum=tw;bestDen=wv;MY=k;
#define Eq u32 WR=B/iz,WG=B%iz;pz;pB;
#define Er YS(gQ,ia);YT(h3,_GF);YF();
#define Es c9(q);m2|=1u<<q;_SF(h3,e);
#define Et by ag bD=h4<jt,ak>::nY;by ag gz=h4<jt,ae>::nY;
#define Eu Uf e2r=Wk+8u*C,e0r=Wk+9u*C,e2i=Wk+10u*C,e0i=Wk+11u*C,e3r=Wk+12u*C,e1r=Wk+13u*C,e3i=Wk+14u*C,e1i=Wk+15u*C;Uf vc=Wk+jw*C,vb=Wk+17u*C,s21=Wk+18u*C,vj=Wk+19u*C,s22=Wk+20u*C,va=Wk+21u*C,s23=Wk+22u*C,s20=Wk+23u*C;
#define Ev by ag bD=h4<jt,ak>::nY,gz=h4<jt,ae>::nY;ld gZ=au bx<bD,ab,jt>::pp;
#define Ew af u32 u0=(2u*dPair)*N,u1=(2u*dPair+1u)*N;Z2P<DTF>(lbA,b0,pI,Bh,N,M,mC,hMC,hSE,nBlks,i21,h,hT,wR,wI,tA0+u0,tA0+K2+u0,tA0+K1+u0,tA0+K3+u0,tA0+u1,tA0+K2+u1,tA0+K1+u1,tA0+K3+u1,ctx,hBf,rvI);
#define Ex Uf bI1=bI+yt,bI2=bI+2u*yt,bI3=bI+3u*yt;ab c1=twC[j-1u][0],s1=twS[j-1u][0],c2=twC[j-1u][1],s2=twS[j-1u][1],c3=twC[j-1u][2],s3=twS[j-1u][2];
#define Ey jb();ik(jA,iO);
#define Ez rz(rG+t*gK,ro+gD+t*gK,bWNS+t*gK,32,32,32,0,0,0,0);rz(rG+gD+t*gK,ro+gD+t*gK,bWC+t*gK,32,32,32,0,0,0,0);
#define EA rz(rF+t*gK,ro+gD+t*gK,bWNS+t*gK,32,32,32,0,0,0,0);rz(rF+gD+t*gK,ro+gD+t*gK,bWC+t*gK,32,32,32,0,0,0,0);
#define EB rz(rG+t*gK,ro+t*gK,bWC+t*gK,32,32,32,0,0,0,1);rz(rG+gD+t*gK,ro+t*gK,bWS+t*gK,32,32,32,0,0,0,1);
#define EC rz(rF+t*gK,ro+t*gK,bWC+t*gK,32,32,32,0,0,0,1);rz(rF+gD+t*gK,ro+t*gK,bWS+t*gK,32,32,32,0,0,0,1);
#define ED ao(6u);eO<jt,N1,N2,bt>(gl,h,gw,ub,dcTmp,cz,aY,dQ,ei,B&~1u,ep,hK,gC,bG,y2,grs,imD,dC);
#define EE oo;eP<jt,N1,N2,bt>(gl+lo,h,gw,ub,dcTmp,cz,aY,dQ,ei,1u,1u,hK,gC,bG,y2,grs,imD,dC);
#define EF YS(S_V,gT);YT(S_V,gT);
#define EG _B VJ(DU,xv[p],xl,M,v3);UCp(xv[p],DU,xp);
#define EH mn mP=pOff[s];MwQ(md,mP,_YK,l0Cp+s*N2*jw,l0Cp+pR64+s*N2*jw,uN2,_W2,upRE,upRE);
#define EI Wl();ik(jA,iO);
#define EJ u32 m6=Mt(M4,N1);u32 k2S=(g4*N2)/grpSz,k2E=((g4+1u)*N2)/grpSz,MW=k2E-k2S;
#define EK B5 _B xH0V<at>(hGm,hOff,N,M,Vt,xf+jC,xf,lq,gI);_B fY(DU+3u*N,xf,N,fR,v3);
#define EL by ag kCpx=OzIsSame<DTF,ak>::value;by ag kFp16=OzIsSame<DTF,ae>::value;
#define EM Uf Vj=v3+n7,Vk=v3+1664u,Vl=v3+ua,Vm=v3+1920u;Uf Vn=v3+jz,Vo=v3+2176u;
#define EN aX(nR+j*ju,r0+nj*ju,pR+j*ju,2,_v);aX(t1+j*ju,r1+nj*ju,pI+j*ju,2,_v);
#define EO mn mP=CalcSubOff(u0+s,gO,_YJ,N2,M1,na,bM,_W2,c5,m4,Mj,qi);dk[s]=mP;
#define EP mn mP=pOff[s];MwQ(md,mP,_YK,l0Cp+s*ML,l0Cp+jx+s*ML,uN2,_W2,uN2,N2);
#define EQ _U6(gS,_YU);_U7(gS,_YU);
#define ER mE(zBR,zBI,md,wF+mg(ME)*_YI,_YK,mp,M,_YI);u32 kBLo=(ME<<mC)|MH;
#define ES mE(zAR,zAI,md,wG+mg(k2)*_YI,_YK,mp,M,_YI);u32 kA0=(k2<<mC)|My;
#define ET Y4(rf[1]+gD,gw+ew+rO,0,1,N2,gV,0,YO(rk),N2,1,0);YS(ij,Y2);
#define EU jk();mj<jt>(hj,gC,h1,N1,N2,M1,nO,md,wsBase1,_YJ,_YK,_W2);
#define EV ja(q0);m2&=~(1u<<q0);
#define EW ja(q1);m2&=~(1u<<q1);
#define EX sL[i]+=4096ULL;dL[i]+=4096ULL;
#define EY BF ULh(h,hOff,N,M,Vt,xf,v3);_B fY(DU+3u*N,xf,N,fR,v3);
#define EZ jk();mj<jt>(hj,gC,h0,N1,N2,M1,nO,md,gO,_YJ,_YK,_W2);
#define E_ af u32 off=col-col0;af u16 sGap=_Z<u16>((M>>4u)-1u);
#define F0 Ba af u32 row0=(myTile-lb*nRB)*rLS;af u32 b=b0+lb;
#define F1 RFMA_28<N1,N2,am>(gw,ep,cu,hj,gC,grs,imD,dC);uW;
#define F6 i4(Dn,dm<kv>(qP<>::oQ),0,1,jy,0,0);fP(fQ,fR,N);
#define F7 pT;DX(kw xe+n8,N,L2c,v3);
#define F8 k9 Xv=qi(lR(T));k9 Xw=Xs*Xv,Xx=Xt*Xv,Xy=Xu*Xv;
#define F9 _B fY(xf,xv[p]+o1,N,fR,v3);UCp(xv[p]+o1,xf,N);
#define Fa _GH hGmH=_R<_GH>(hGmRaw);af u32 col0=col&~15u;
#define Fb aN(dL,sL,1u,0u,0u);Wl();
#define Fc u64 sL[16],dL[16],cp=vi(C)*lv,cZ=vi(R)*lv;ue;
#define Fd _U7(gA,_YQ);_U7(gF,_YQ);
#define Fe u32 cA=(N1>>1u)+1u;u32 mf=tk/cA,sub=tk-mf*cA;
#define Ff sA[b]=Y5(src+sb*jw);dA[b]=Y5(tmp+(15u-b)*jw);
#define Fg k9 l6=td->l6,l7=td->l7;af ag nO=(td->nO!=0u);
#define Fh _ZG hGmF=_R<_ZG>(hGmRaw);af u32 col0=col&~7u;
#define Fi ik(jA,mask);_Y1 mc=YW(mq>>3u),mb=YW(gk>>3u);
#define Fj _B VI(DU,xv[p],xO,N,v3);UCp(xv[p],DU,xO*N);
#define Fk aQ ae*bC=lB+sl*16384;bw ab*cC=lC+sl*16384;
#define Fl _U6(gF,iw);_U7(gF,iw);
#define Fm _U7(gA,iw);_U7(gF,iw);
#define Fn _U6(ie,iw);_U7(ie,iw);
#define Fo gL(Me,Me,Mx,rc);_U8();
#define Fp KA zo=Km ae Ks;ld zm=au bx<zn,ab,jt>::pp;
#define Fq _B VJ(DU,xv[p],4u,N,v3);UCp(xv[p],DU,K2);
#define Fr _B VI(DU,xv[p],4u,N,v3);UCp(xv[p],DU,K2);
#define Fs u64 sL[16],dL[16];oc;
#define Ft u32 nk2=k2+mp,MQ=0u,yS=0u;ag nSame=at;
#define Fu sA[b]=Y5(tmp+b*jw);dA[b]=Y5(dst+b*jw);
#define Fv qb(gy,X6,X6,QP,DV);qb(gy,X9,X9,QP,XZ);
#define Fw pu=iB+k*j5;dL[4u*k+3u]=iB+(4u+k)*j5;
#define Fx Wy(Wn,Wp,Wm,Wq,Wk);WN(Wn,Wp,Wm,Wq);
#define Fy Zt Vq=(mC-k)&(mC-1u);ag Vr=(k==Vq);
#define Fz _UF tmp=wk0+K4;_UF junk=wk0+12288u;
#define FA Es _MWF(fl,jw<<sl,gU,e);_WF(h3,e);
#define FB Zt o0=k*N,o1=Vq*N;fY(Vj,rH+o1 kK);
#define FC ug;sa B=td->B,Bh=td->Bh,i_=td->i_;
#define FD LB2(b0,cX,0u,0u);LB2(b1,cX,1u,0u);
#define FE YT(gU,iw);fl&=~4u;
#define FF YT(gU,Y2);fl&=~8u;
#define FG _p;_9(jA,0xFFULL);
#define FH SDP(dL,0u,dst);SDP(dL,1u,dst+K1);
#define FI _B Qe(pIdx,M,at,wR,wI);prevLb=lb;
#define FJ i4(WB,hGm+vg,0,1,wE,0,0);dd(ia);
#define FK tA(aK,s2,Qr,Qt);tA(aK,s5,Qu,Qw);
#define FL aV(v3 KK V_,1 kA,4);qA()k5 qq();
#define FM YS(gU,Y2);fl|=8u;
#define FN aj by u32 M=M1*jv;u32 perm[M];
#define FO js(lP|(lP<<16)|(nt<<32));_MPF;
#define FP _B VJ(DU,xv[p],xO,N,v3);UV3();
#define FQ af u32 lp=lp0+j;af u32 slA=lp;
#define FR _B VK(DU,xv[p],xl,M,v3);UV3();
#define FS _B VJ(DU,xv[p],4u,N,v3);UV3();
#define FT jc();jh(vh+h5,Wm,0,1,wE,0,0);
#define FU ox _U7(gQ,iw);ow _U7(gQ,_YQ);
#define FV ld gZ=au bx<bD,ab,jt>::pp;uX;
#define FW u32 bPer=mS/gC,bRem=mS%gC;pf;
#define FX oX;u32 mf=bn/N2,n2=bn-mf*N2;
#define FY u32 E=mp*M;_Y1 mi=YW(E>>6u);
#define FZ ;_B Qe(2u*uAc,M,at,stR,stI);
#define F_ h6=iu;WF=iu+1u;
#define G0 _MWF(fl,4u<<sl,gQ,e);c7(q);
#define G1 sh();ik(jA,iO);
#define G2 ld Uf=e6 ab*;ld Uh=e6 ae*;
#define G3 _U6(gU,pEv);fl|=(jw<<pSl);
#define G4 _U6(gU,lEv);fl|=(jw<<lSl);
#define G5 ox YT(gQ,iw);ow YT(gQ,Y2);
#define G6 pg YT(gQ,Y2);ta YT(gQ,ia);
#define G7 ox YT(gU,iw);ow YT(gU,Y2);
#define G8 ox _w(gQ,iw);ow _w(gQ,_e);
#define G9 cG(s4,s0,s3);cG(s6,Qw,s8);
#define Ga Aj(vo,vo,vK);Aj(vp,vp,vK);
#define Gb Aj(vq,vq,vK);Aj(vr,vr,vK);
#define Gd ay(i9,j7(0x0u,la));ao(la);
#define Ge SfM1M2_C4(q);m2|=(1u<<q);
#define Gf _B fL(rL,iL,DU,K2);UV2();
#define Gg A6(b0,lWc);A6(b1,lWc+mR);
#define Gh _U6(gF,_YU);_U7(gF,_YU);
#define Gi _U6(V_S,gT);_U7(V_S,gT);
#define Gj _U6(S_V,gT);_U7(S_V,gT);
#define Gk _HR(gU,_HP);_HR(cS,_HP);
#define Gl _HR(ib,_HO);_HS(h3,_HP);
#define Gm Zt xo=rt*xl,xp=xl*mC;pW;
#define Gn Sm(BB,A,sc);Sl(A,BB,at);
#define Go ;u32 prevLb=0xFFFFFFFFu;
#define Gp _U8();
#define Gq u64 sL[16],dL[16];
#define Gr _B qC(uc);
#define Gs B0 scatter_vnchwconv_b32(VA0,VA2,rep,2u,16u);
#define Gt FM1K(tB0,tB0+K2,tB0+K1,tB0+K3,hBf+K2,lq,hBf+K3,lq,lq,lq,lq,lq,at,wk0);
#define Gu FM1K(tA0,tA0+K2,tA0+K1,tA0+K3,hBf,lq,hBf+K1,lq,lq,lq,lq,lq,at,wk0);
#define Gv ik(jA,iO);
#define Gw tj,*hGm=cN gZ*>(h),*vh=cN gZ*>(out);
#define Gx iQ mz=YO((2u*gk)>>3u),mW=YO(jw-mz);
#define Gy _U6(gv,iw);
#define Gz af ag nO=(td->nO!=0u);
#define GA Uf s2=Wk+0u*C,s0=Wk+1u*C,s5=Wk+2u*C,s1=Wk+3u*C,s6=Wk+4u*C,s3=Wk+5u*C,s7=Wk+6u*C,s4=Wk+7u*C;
#define GB FM1K(a,a+K2,a+K1,a+K3,tw,tw+K1,tw+K2,tw+K3,tw+K4,tw+5120u,tw+6144u,tw+7168u,inv,ctx.wk0);
#define GC aN(dL,sL,W9,dRep,sRep);
#define GD by ag gz=h4<jt,ae>::nY;
#define GE af u32 u0=(2u*dPair)*N,u1=(2u*dPair+1u)*N;
#define GF eP<jt,N1,N2,bt>(gl,h,gw,ub,dcTmp,cz,aY,dQ,ei,B&~1u,ep,hK,gC,bG,y2,grs,imD,dC);
#define GG Y8(l1WTw,(e4 ak*)(ca<N1,jw>::val.mC),0,1,YO((3u*N1*ju)>>4u),0,0,(i5)0);
#define GH Zt kj=xL+j,xQ=mC-kj;
#define GI RunChunkCube<jt>(uBeg,uEnd,Mz,hj,gC,eo,N1,N2,M1,nO,md,gO,_YJ,_YK,_W2);
#define GJ _B fY(wk0+p*K1,tB0+p*K1,K1,rvI,tmp);
#define GK DX(xd,xd+jv,xd Kx xd+n8,mC,L2r,v3);
#define GL af u32 pIdx=pBase+dPair;
#define GM LHD(hGmF,hSliceF,hbA,colA,hbB,colB,N,M,sub,cP2,N1,N2,cLS,hBf,wk0);
#define GN rc=(rc-_Z<j6>(qc)*kInvStep)*kStep;
#define GO PipeBarrier<az>();
#define GP _B Dd(rH+fA,rL+fA,iH+fA,iL+fA,DU+fA,lq,DU+K2+fA,lq,4u,ju,v3);
#define GQ u32 Mn=wD&1u,mK=1u-Mn;
#define GR B2 YB(VA0,VA2,4,32,1);
#define GS by ag kFp16=UIs<DTF,ae>::value;
#define GT StR<DTF>(tA0,wk0,iIx,oGm,myA,nRB,rLS,b0,M,iSE,rIB,rIR,uZD);
#define GU aN(dL,sL,aU(kN>>3),a_(kN),1u);
#define GV _U6(gv,nEv);
#define GW _B V3<DTF>(hT,h,hSt,b0,nB0,Bh,N,M,cid,uc,ub,ub+K4,ub+K8);
#define GX Aj(s5,s5,QP)k5 Ql(k6 s8,s4,s9,s5,Db,s6,Dc,s7,kr+12u*st);
#define GY af u64 wsOffA=_Z<u64>(lbA)*sEl+_Z<u64>(colA)*_Z<u64>(N);
#define GZ af u64 wsOffB=_Z<u64>(lbB)*sEl+_Z<u64>(colB)*_Z<u64>(N);
#define G_ af u32 nT2=(nB0*mC)/(2u*cLS);
#define H2 _d(lT,(e4 ak*)(ca<j1,jw>::val.mC),0,1,1536,0,0,(i5)0);
#define H3 Mq<jt>(md,gO,_YJ,_YK,N2,M1,eo,em,dt,_W2,0u,jA,jA,nO);
#define H4 Wy(Wm,Wq,Wn,Wp,Wk);
#define H5 aN(dL,sL,4u,j1,1u);
#define H6 _U7(gv,ev);
#define H7 _U7(gv,iw);
#define H8 _W3 StW(tA0,wsB,wS0,oATop);
#define H9 MHHT<DTF>(tA0,hT,hSt,hOffA,cP2,N1,N2,cLS,hBf,wk0);
#define Ha MJ<jt>(h,m6,0u,N2,N,M,N1,sc3,ub,mH,Md,Mf,_V3,gj);
#define Hb set_vector_mask(0ULL,mL2);
#define Hc u64 dA[16],sA[16];
#define Hd _PV();
#define He Dd(rH+fB,rL+fB,iH+fB,iL+fB,fo,fp,fq,fr,fj,fi,s);
#define Hf UMa();
#define Hg UPv();
#define Hh af u32 hMC=mC>>1u;
#define Hi u32 k2S=(part*kLim)/MY,k2E=((part+1u)*kLim)/MY;
#define Hj Y7(l1Mid+j3,l0C+j3,0,lj,64,64,64,0,YG,0,at,at);
#define Hk af u32 cid=_Z<u32>(jf());
#define Hl set_vector_mask(0ULL,jo);
#define Hm _UH hOut=_R<_UH>(wk0+K4);
#define Hn Uf s0R=ub,s0I=ub+mr,s1R=ub+2u*mr,s1I=ub+3u*mr;
#define Ho Uf zAR=MX,zAI=MX+mr,zBR=MX+2u*mr,zBI=MX+3u*mr;
#define Hp kv vX=e8<kv>(vN),*hF=e8<kv>(h),*vZ=e8<kv>(vO);
#define Hq ik(jA,jo);
#define Hr ab dc0=j4,dc1=j4;
#define Hs Ei m7(md,wG+mg(k2)*_YI,_YK,zAR,zAI,mp,M,_YI);
#define Ht RFMA_28<N1,N2,am>(gw,1u,cu,hj,gC,grs,imD,dC);
#define Hu h8(YP(Md+(mP+r)*M),_V3,P_ADDR(p0+r*M),8,m_);
#define Hv Kc XG(V4,xc,zh,zi,VQ,N,M,zt,zu,xH,zs,i_,j1);
#define Hw Kc XG(V4,xc,zh,zi,VQ,M,N,zu,zt,xH,zs,i_,j1);
#define Hx F1S(tA0,N,N1,N2,am,at,at,!cP2,am,0u,tw,ctx);
#define Hy _UF chBase=zU+ch*4u*xp;
#define Hz _UF ub=_R<_UF>(512ULL);
#define HA LdW(tA0,wsB,wS0,oATop);
#define HB LdW(tB0,wsB,wS0,oBBot);
#define HC StW(tB0,wsB,wS0,oBBot);
#define HD af mn wG=gO+mg(mf)*_YJ+mg(k1APhys*N2)*_YI;
#define HE af mn wF=gO+mg(mf)*_YJ+mg(k1BPhys*N2)*_YI;
#define HF Bk(Wm,Wq,Wn,Wp,WO,WP,dH,ey,tw32,WI,Wk,p);
#define HG Y7(l1Mid,l0C,0,lj,64,64,64,0,YG,0,at,at);
#define HH ra sl=gi&1u,nSl=1u-sl;
#define HI DAS(s6,s7,s6,s7,s8,s9,at,at,u0,u1,u2,rp);
#define HJ BldT(tw,mC,M1,M2,wk0);
#define HK TrSq(wsA,wS0,nB0,N,cid,uc,ub,cOR,oBaseF);
#define HL u64 sL[16],dL[16],sB=dF(src),dB=dF(dst);
#define HM af mn yQ=gO+mg(mf)*_YJ+mg(M3*N2+mx)*_YI;
#define HN Zt c0=k,Vs=(M-c0)KU,c1=k+mC,Vt=(M-c1)KU;
#define HO Uf bR1=bR+yt,bR2=bR+2u*yt,bR3=bR+3u*yt;
#define HP h9<i9>();
#define HQ iQ mz=YO(M>>3u),mW=YO((N2-1u)*(M>>3u));
#define HR u32 yv=mB/N1,rem=mB%N1,cut=rem*(yv+1u);
#define HS UV2();
#define HT int qc=ORd(rc*kStep);
#define HU A8(c1,a0,b0,a1,1,b1);
#define HV A8(c0,a0,b0,a1,2,b1);
#define HW A8(c1,a0,b0,a1,3,b1);
#define HX ik(jA,j8);
#define HY Ey Uf sl0=ub,sl1=ub+8u*mr,sh=ub+jw*mr;
#define HZ ZN V1=ql(hb)*V8+ql(br*VT)*M+ql(bc*VU);
#define H_ af u64 gSlotQ=_Z<u64>(pPr)*_Z<u64>(N);
#define I0 _B Df rs=_B qY(wr.hi),is=_B qY(wi.hi);
#define I1 SpS(tA0,0u,M2,at,rLS,M1,M2,at,at,ctx);
#define I2 mn b1=mg(2u*(mV+mf)+1u)*ii+mg(n2)*nv;
#define I3 nc(nk2,M7,Mr,isK0,N2,mQ,MQ,nSame,yS);
#define I4 EN aK(nI+j*ju,pI+j*ju,r1+nj*ju,2,_v);
#define I5 CZ if(zs>=i_||B==0u||N==0u||M==0u)e7;
#define I6 af u32 r0=mR0+ch*8u;
#define I7 RcC(tB0,1u,32u,1u,32u,32u,am,0u,ctx);
#define I8 u64 sR0=dF(bo+s*jv),sI0=dF(bp+s*jv);
#define I9 jh(vh+h5,wx,0,1,a_(4u*kBlkLen),0,0);
#define Ia m2&=~(1u<<pq);
#define Ib u32 nLocal=cP-M0,M2=(nLocal+1u)>>1u;
#define Ic zp<zm,zn,zo>(K1 v3,vY,bh,N,hN,hM,l);
#define Id U32();
#define Ie SpS(a,0u,L2,at,lps,L1,L2,at,at,ctx);
#define If by ag kFp16=OzIsSame<DTF,ae>::value;
#define Ig _W2 F2K(tA0,tB0,at,at,at,0u,tw,ctx);
#define Ih _W2 F2K(tA0,tB0,am,at,at,0u,tw,ctx);
#define Ii u32 k0=(k2<<mC)|m6;
#define Ij be(at);
#define Ik af u64 pSt=_Z<u64>(pMC)*_Z<u64>(N);
#define Il af u32 mR0=cid*16u;
#define Im RcC(a,0u,L2,lps,L1,L2,dTO,fMd,ctx);
#define In RcC(tA0,0u,M1,rLS,M2,M1,am,0u,ctx);
#define Io mn b0=mg(2u*(mV+mf))*ii+mg(n2)*nv;
#define Ip iQ Mc=YO(M>>2u),MN=YO((N1-1u)*Mc);
#define Iq aK(t0+j*ju,pR+j*ju,r0+nj*ju,2,_v);
#define Ir aX(nR+nj*ju,r0+j*ju,t0+j*ju,2,_v);
#define Is aX(nI+nj*ju,t1+j*ju,r1+j*ju,2,_v);
#define It E5 E7 cG(s7,s7,s3)k5 Aj(s9,s9,QP);
#define Iu _B fT(DU,rH+K2,iH+K2,xp-K2,fQ,v3);
#define Iv UDz(rH,rL,iH,iL,N,xO,at,Dn,DU,v3);
#define Iw UDz(rH,rL,iH,iL,N,xO,am,Dn,DU,v3);
#define Ix TrSq(wsA,wS0,2u*nB0,mC,cid,uc,ub);
#define Iy ab c=ji(k1*n2,jw),s=jl(k1*n2,jw);
#define Iz _LG<at,at,at>(Wn,Wp,Wm,Wq,tw,Wk);
#define IA _LG<at,at,am>(Wn,Wp,Wm,Wq,tw,Wk);
#define IB dc0=jm<jt>(gl,2u*(mV+mf),N,M,p0);
#define IC fl|=(jw<<sl);
#define ID i4(Dn,dm<kv>(qP<>::oQ)K3 jy,0,0);
#define IE DX(DC,DC+jv,DC Kx DC+n8,M,L2,v3);
#define IF qa(zj,DA,zd);
#define IG RcC(a,0u,L1,lps,L2,L1,am,0u,ctx);
#define IH u64 sB=dF(src+r*C),dB=dF(dst+r);
#define II Wv<at,at,at>(vd,ve,vm,gg,tw,WY);
#define IJ Wv<at,at,am>(vd,ve,vm,gg,tw,WY);
#define IK af ag Mr=(My==MH),isK0=(My==0u);
#define IL u32 MY=1u,bestNum=0u,bestDen=1u;
#define IM _P vmax(t0,t0,t1,1,1,1,1,8,8,8);
#define IO e4 af ab*hGmF=_R<e4 af ab *>(h);
#define IP af u64 avail=_Z<u64>(rem-cb)*sB;
#define IQ aD(Wp,Wp,-j2,rS);
#define IR mE(s0R,s0I,md,yQ,_YK,mp,M,_YI);
#define IS gY ae*l1W=YJ(jA);
#define IT _9(_m,_m);
#define IU dL[2u*k+0u]=dB+ql(k)*ql(DO)*lv;
#define IV e4 ab*hM=cN ab*>(oGm+aB(b)*n5);
#define IW _WE _WM LdW(tA0,wsB,wS0,oBTop);
#define IX (ak)j_;
#define IY dL[8u+2u*j+1u]=dL[8u+2u*j]+j5;
#define IZ jq(Wn,Wp,Wm,Wq,M,N,twM,Wk,at);
#define I_ HO Ex ab ns1=-s1,ns2=-s2,ns3=-s3;
#define Ji jq(Wm,Wq,Wn,Wp,N,M,twN,Wk,at);
#define Jj iQ mz=YO(gk>>3u),mW=YO(8u-mz);
#define Jk af ag Ma=(!bD&&gG==1u&&Bh>1u);
#define Jl _HR(h3,_HO);
#define Jm _HS(h3,_HO);
#define Jn _HR(h3,_HP);
#define Jo ku(V4+V2,VS,0,qh(VU),VY,0,VZ);
#define Jp af u64 hBase=_Z<u64>(hbT)*hSE;
#define Jq af u32 myNxt=(t+tStep)*2u+sub;
#define Jr af u32 colA=(myA-lbA*nCB)*cLS;
#define Js af u32 colB=(myB-lbB*nCB)*cLS;
#define Jt ag qi=(_YK<=j5);
#define Ju u32 tw=nU*k,wv=(tw+mB-1u)/mB;
#define Jv dM((j8<<lu)|mO);
#define Jw af u32 lps=K1/L;
#define Jx u64 rB=dF(dg+r),iB=dF(dh+r);
#define Jy B3 YB(VA0,VA2,YW(rS),st,st);
#define Jz VI(iH,iL Kp)kd qa(rL,DA,DV);
#define JA CE ZN v9=ql(b0+bc)*zx KM zy;
#define JB af u64 oABot=oATop+botDelta;
#define JC af u64 oBBot=oBTop+botDelta;
#define JD af u32 nT1=(nB0*N)/(2u*rLS);
#define JE dd(iw);
#define JF c_(iw);
#define JG Uf rB=mJ+k0*mq,iB=mF+k0*mq;
#define JH Uf Mw=mA+jz,wQ=mA+jz+zStep;
#define JI kBuf[pq]=eQ(b0+b+ge,aJ,mo);
#define JJ u32 pRE=pKS*N2,pR64=pRE*jv;
#define JK a4 mr=mQ*M;
#define JL fl&=~(1u<<nSl);
#define JM _VM(_MMA,_MMA);
#define JN qC(uc);
#define JO __cb__ ae*l0B16=l0B+12288u;
#define JP dL[2u*k+1u]=dL[2u*k]+32ULL;
#define JQ FlM(ctx);
#define JR IO af u64 hSliceF=hSE*2ULL;
#define JS bj(jT,wR,wI,P,at,sc,t6,t1);
#define JT by ab kC1=p_,kS1=r6,kH=r5;
#define JU u32 em=bBeg*mo,dt=bEnd*mo;
#define JV dA[r]=Y5(dst+ic*N2+rb*jw);
#define JW sL[i]=_R<u64>(tmpH+i*16u);
#define JX _UU fQ=_R<_UU>(ub+31232u);
#define JY _UU fR=_R<_UU>(ub+31296u);
#define JZ _UU gI=_R<_UU>(ub+31360u);
#define J_ HA LdW(tB0,wsB,wS0,oABot);
#define K5 af u32 myB=(t+uAc)*2u+sub;
#define Kl bH J8 S=au bx<kC,F,D>::pp;
#define K_ u32 mf=Mg/N2,n2=Mg-mf*N2;
#define L0 ay(i9,_W9::j7(0x02u,aZ));
#define L3 Zz xK=qj((2u*N+63u)>>6u);
#define L5 Zz xP=qj((xN*N+63u)>>6u);
#define L6 hc(hM+ly,h2+ly,64,lj,hN);
#define L7 _B fT(DU,rH,iH,xp,fQ,v3);
#define L8 _B fT(DU,rH,iH,K2,fQ,v3);
#define L9 af ag uZD=(!kCpx&&M>=jC);
#define La j6 x2=x*x;
#define Lb u32 wD=0u;
#define Lc Uf hR=ub+wa,hNI=hR+MW*M;
#define Ld e4 ae*er=oGmH+U64(b)*n5;
#define Le fY(KG KH);
#define Lg fY(Ku KH);
#define Lh _B VJ(DU,xv[p],xU,N,v3);
#define Li _B VI(xv[p],DU,xO,N,v3);
#define Lj _B VJ(DU,xv[p],xO,N,v3);
#define Lk _B VI(xv[p],DU,4u,N,v3);
#define Ll _UH hIn=_R<_UH>(wk0+K4);
#define Lm JX JY JZ _UF zU=ub+31872u;
#define Ln _Z<u64>
#define Lo aj __aicore__ __attribute__((always_inline))inline ak
#define Lp ;af u32
#define Lq HardEvent::
#define Lr +2ULL*wS0+
#define Ls B0 scatter_vnchwconv_b32
#define Lt __cb__ ae
#define Lu _WE _WM
#define Lv pIdx==0u
#define Lw _UF wk0
#define Lx au DTF
#define Ly ?0ULL:
#define Lz e6 u16
#define LB by ag value=
#define LD __cc__ ab
#define LE ++dPair
#define LF +=tStep
#define LG O4X&ctx
#define LI rElemsIn>>
#define LJ u32 p=0u;p<4u;++
#define LK af u64
#define LL +3ULL*wS0+
#define LM if by(kFp16)
#define LN kCpx?2ULL:1ULL
#define LO AscendC::GetffstMsg
#define LP Bh==1u
#define LQ _UF tile
#define LS Lx>_N ak
#define LT u16 nBlks
#define LU __ca__ ae
#define LV ctx.mte3Pend
#define LW li(LJ p)
#define LX u32 i=0u;i<
#define LY oSlice+Ln
#define LZ gY ae*
#define L_ u64 wS0
#define Mm af u16
#define N0 ak>::value
#define N3 _UF dst
#define N4 ctx.wk0
#define N5 uZD&&N==
#define N6 af u32
#define N7 li(LX 16u;++i)
#define N8 _Z<u16>
#define N9 sliceBuf+
#define Na _WS LW wk0[p*K1]=
#define Nb ?0u:pIdx
#define Nc _UF hBf
#define Nd u32 t=aid;t<
#define Ne LY(p)*pSt+
#define Nf N7 sL[i]
#define Ng aj by u16
#define Nh dPair==0u||pI==1u
#define Ni DTF>::type
#define Nj GL N6 colA0
#define Nk u32 dPair=0u;dPair<pPS;LE
#define Nl if(!zI0)
#define Nm +gmOff
#define Nn *2048ULL
#define No >(iw);WaitFlag<Lq
#define Np hT+hBase+Ln
#define Nq u32 j=0u
#define Nr *1024ULL
#define Ns =_R<u64>
#define Nt ?hMC:(mC-pIdx);
#define Nu *sEl+Ln
#define Nv =(LP)?0u:
#define Nw _R<_UU>
#define Nx ;ffts_cross_core_sync
#define Ny +12288u
#define Nz e4 u16*
#define NA u32 k=0u;k<
#define NB _K(t0,rH,kStep)
#define NC *hSliceF+Ln
#define ND N4 Lp hbT Nv lb Lp hbG Nv
#define NE const_cast<
#define NF _K(t1,iH,kStep)
#define NG u32 s=0u;
#define NH +5120u
#define NI tB0[p*K1]
#define NJ _Z<ut8>
#define NK _W3 _SW(tA0,wsB,wsOffA)
#define NL u32 ch=0u;ch
#define NM +6144u
#define NN *pStHalf
#define NO <2u;++
#define NP _P _D(t4,t2,kNegMagic)
#define NQ wsB+wS0+
#define NR ab kSplit=4097.0f
#define NS NE _ZG>
#define NT *colStep
#define NU =_R<_ZG>
#define NV li(LX 12u;++i)
#define NW chBase+p*xp
#define NX LHR<DTF>
#define NY _D(t5,t3,kNegMagic)_P
#define NZ ;_B fY
#define N_ tile+K2
#define O0 LK colStep=i21?1024ULL:2048ULL
#define O1 au OzCond<OzIsSame<DTF
#define O2 U2V();
#define O3 tile+K1
#define O4 _B Df wR=
#define O5 =Ln(N)*Ln
#define O6 _Z<u32>
#define O7 ;t+=uAc
#define O8 tile+K3
#define O9 LK gmOff=Ln(b)*iSE+
#define Oa <4u;++
#define Ob ;Wl();
#define Oc aj gq gJ
#define Od >::val.
#define Oe e4 ab*
#define Of ==0u&&
#define Og an<au jt
#define Oh sL[i]=
#define Oi e6 u32
#define Oj td->nO!=
#define Ok gn vN kY h kY vO
#define Ol _Z2?lq:zl
#define Om ad if by
#define On hGm+cD+
#define Oo xd Kx xd kk
#define Op -3.14159265358979323846
#define Oq int Tag
#define Or ag inv
#define Os mn _YK
#define Ot KN Zt st
#define Ou _t YQ ak
#define Ov N1>>1u
#define Ow wd{EV}wb{EW}
#define Ox af u64
#define Oy ;zu();
#define Oz e6 ae*
#define OA gq ap ak
#define OB _ZH<e9::
#define OC aj by aC e4
#define OD ?1u:0u
#define OE mg mb gJ
#define OF u32 N1
#define OG &&N2==
#define OH Oh sB+
#define OI Bh=td->Bh
#define OJ sL[16]
#define OK gn out
#define OL dc0!=j4||dc1!=j4
#define OM >3.14159265358979323846
#define ON ab DA kD
#define OO pr Of sub
#define OP <8u;++
#define OQ Oc((iK))ap ak
#define OR [0u*M+l]
#define OS af e4 iM
#define OT by u32
#define OU Bh==1u
#define OV oz4_cube::RunOz4CubeWs0
#define OW aO ev=sl?
#define OX td->iz
#define OY !nO&&M3 Of mx
#define OZ iw:_YQ
#define O_ kX jt>kc
#define P0 <jw;++
#define P1 Oc((_V6))ak
#define P2 [1u*M+l]
#define P3 j OP j
#define P4 u32 idx=
#define P5 aF::RZT28
#define P6 ==j3&&gG==3u&&N1
#define P7 aj by j6
#define P8 ?lf:j8
#define P9 <4u;++
#define Pa gY ae*
#define Pb ik(jA,iO)
#define Pc >YQ ak
#define Pd [b+0u]
#define Pe i P0 i
#define Pf u32 N2
#define Pg gG==1u
#define Ph by ra M=N1
#define Pi ub_tail_ws0::RunUbTailWs0
#define Pj ?j1:jw
#define Pk 256u&&N<=512u
#define Pl ;sh();
#define Pm [b+1u]
#define Pn _ZI<e9::
#define Po aS ae*
#define Pp u32 sl=
#define Pq >YH ak
#define Pr N2==jw
#define Ps i OP i
#define Pt k P9 k
#define Pu ?io0:io1
#define Pv ;iE();
#define Pw +em*ju
#define Px Ka bl<e9::
#define Py dL[16]
#define Pz u32 M1
#define PA ?2u:1u
#define PB B=td->
#define PD pr==0u
#define PE q P9 q
#define PF >(iw);
#define PG d9<e9::
#define PH [2u*M+l]
#define PI u32 r=
#define PJ si==0u
#define PK N2>>1u
#define PL ?_X1:_X0
#define PO ;af ag
#define PP OE((mc))ml ak
#define PQ [3u*M+l]
#define PT =e5<wk>
#define PU u32 Bh
#define PV &&M0==
#define PW ?jw:0u
#define PX cnt-1u-
#define PY MTE2_MTE3 PF
#define PZ _EA::NoQuant
#define P_ ;if by
#define R0 Oc((_ZN))ak
#define R1 [2u*i]=
#define R2 wm<jv>
#define R6 md+MP+_YK
#define R7 N1==jw
#define R8 u32 mC
#define R9 <2u;++
#define Ra =(OU)?
#define Rb cN ab*>
#define Rc [b+3u]
#define Rd ||mOz==
#define Re mC>>1u
#define Rf ;iT();
#define Rg e8<gY ab*>
#define Rh [b+2u]
#define Ri es t0=zl
#define Rj Ra 0u:
#define Rk ==jB&&mk>=
#define Rl >>=1u;
#define Rm *rl(rk)
#define Rn <Oq=0>kV
#define Ro xv[p]+
#define Rp vg Ra jA:
#define Rq N1==8u OG
#define Rr =0u;j<cnt;++
#define Rs +zy(r0)*
#define Rt ae>::nY
#define Ru ioP[sl]
#define Rv kBhMode==
#define Rw +hBs Rs zy(M)+
#define Rx oc;r<mp;++
#define Ry e4 ae*
#define Rz [pos]=
#define RA ak>::nY
#define RB Mn==0u
#define RC _U8();
#define RD +2u*st
#define RE =_R<_GH>
#define RG [kNeg]
#define RH mK==0u
#define RI 2u*(mV+mf)
#define RJ fA=0u;fA<
#define RK Gy ag MU[2]
#define RL ==ju Rd jC Rd jB Rd 2048u
#define RM *ii+mg(n2)*
#define RN [idx];
#define RO =_R<_UH>
#define RP =aM(jf())
#define RQ +j*mO;nK;
#define RR Rf lK<gz>
#define RS ioP[0]
#define RT ;jc();
#define RU +2u*Ws
#define RV SetFlag<Lq
#define RW Zz Qy=qj
#define RX ;YU();
#define RY +3u*Ws
#define RZ =h4<jt
#define R_ =(M1==jw)?
#define S6 0u;r0<N;r0+=
#define S7 +cnt*ju
#define S8 by ag gz RZ
#define mI(_0,_1) _U4(_0,_1,0,1,b,0,0)
#define os(_0,_1) Y4(_0,_1,0,1,16,gV,0,YO(rk),16,1,0)
#define tF(_0,_1,_2) aV(_0,_1,_2,1,1,8,4)
#define tM(_0,_1,_2) jg(_0,_1,_2,1,1,4,8)
#define tO(_0,_1,_2) T7(_0,_1,_2,Tk(dS),Tk(dS),Tk(cw),0)
#define uf(_0,_1,_2,_3,_4) Y0(_0,_1,_2,_3,_4,3,0,am,inc)
#define uj(_0,_1) gy(_0,_1,MV,me,1,1,mc,mb)
#define uz(_0,_1,_2) _Z1(_0,_1,_2,1,1,8,4)
#define w7(_0,_1) Y8(_0,_1,0,16,rY,rH,0,(i5)0)
#define wg(_0,_1,_2,_3) iU(_0,_1,_2,_3,W,Wr)
#define y1(_0,_1) Y4(_0,_1,0,1,N2,gV,0,YO(rk),N2,1,0)
#define yh(_0,_1) _U4(_0,_1,0,YO(mp),mU,Mb,0)
#define yx(_0,_1) Y0(_0,_1,0,16,1,3,0,at,inc)
#define Bc(_0,_1,_2) mad(_0,_1,_2,64,lj,64,0,0,0,1)
#define Bv(_0,_1,_2,_3) aP(_0,_1,_2,_3,1,2,8,0)
#define Bz(_0,_1,_2) h8(_0,_1,_2,8,m_)
#define B_(_0) i4(_0,(Oe)(W_<>::oQ),0,1,112,0,0)
#define J3(_0,_1,_2,_3,_4) F1S(_0,_1,_2,_3,_4,at,at,am,am,0u,tw,ctx)
#define Jg(_0) YB(_0,VA2,YW(cnt),(cnt>1u)PW,(cnt>1u)PW)
#define PS(_0,_1,_2,_3,_4) dW(_0,_1,_2,_3,_4,jv,inv,zl,zT,oY,zI+jz,zJ+jz)
#define R4(_0,_1,_2,_3) aP(_0,_1,_2,_3,1,1,8,0)
#define RF(_0,_1,_2,_3,_4) mad(_0,_1,_2,_3,_4,lj,0,0,0,1)
#define S9(_0,_1,_2) iZ(_0,_1,_2,1,1,4,8)
#define T0(_0,_1) NZ(_0,_1,N,rvI,tmp)
#define T1(_0,_1,_2) h8(_0,_1,_2,8u,1u)
#define T2(_0) qb(_0,xv[p],DU,DA,qj((8u*N+63u)>>6u))
#define T5(_0,_1) _U4(_0,_1,0,YO(M1),mz,mW,0)
#define T6(_0,_1,_2) aK(_0,_1,_2,me,1,1,1,mb,mb,mb)
#define TB(_0,_1) iY(_0,_1,yo,yp,WI,scrA,at)
#define TC(_0,_1,_2,_3) aA(_0,_1,_2,_3,1,1,0,8,zk,1)
#define TD(_0,_1) iY(_0,_1,et,eu,WI,scrB,at)
#define TE(_0,_1,_2,_3) mad(_0,_1,_2,_3,64,lj,0,0,0,0)
#define TF(_0,_1,_2,_3) YV(_0,_1,_2,_3,16,rV,0)
#define TG(_0,_1) Y7(_0,_1,0,gV,N2,N2,N2,0,YG,0,at,at)
#define TH(_0,_1) Y6(_0,_1,0,gV,32,rk,32,0,YG,0,at,am)
#define TI(_0,_1,_2,_3) Tz(_0,_1,_2,_3,N1,ln,hS,jv)
#define TJ(_0,_1) LdL0AHR27(_0,_1,dS,dS)
#define TK(_0,_1,_2) jd(_0,_1,_2,1,1,8,8)
#define TL(_0,_1) i4(_0,_1,0,1,lG,0,0)
#define TM(_0,_1) rz(_0,_1,l0B+gD,N2,N2,gV,0,0,0,0)
#define TN(_0,_1) Y6(_0,_1,0,64,64,64,64,0,YG,0,at,am)
#define TO(_0,_1,_2,_3) Tz(_0,_1,_2,_3,N1,1u,hS,jw)
#define TP(_0,_1) fc(_0,_1,xd,xd+jv,Oo)
#define TQ(_0,_1,_2,_3) P_U2G(_0,_1,_2,_3,16,0,rV)
#define TR(_0,_1) aW(_0,_1,DA,4 kA,0)
#define TS(_0) qa(_0,DA,zd)
#define TT(_0,_1,_2) h8(_0,_1,_2,8u,za)
#define TU(_0,_1,_2) _G(_0,_1,_2,nBlks,0,0)
#define TV(_0,_1) uf(_0,_1,0,8,4)
#define TW(_0,_1,_2,_3) mw(_0,_1,_2,_3,uN2,_W2,sS,0,PZ,0,at,am)
#define TX(_0,_1,_2,_3) P_U2G(_0,_1,_2,_3,16,0,gH)
#define TY(_0,_1,_2,_3) YV(_0,_1,_2,_3,16,gH,0)
#define TZ(_0,_1) Y4(_0,_1,0,1,64,64,0,64,64,1,0)
#define T_(_0) Kd(_0,v3,xf Kk)
#define U0(_0,_1) rz(_0,_1,l0B,N2,N2,gV,0,0,0,1)
#define U1(_0,_1) qb(_0,_1,v3,Xb,Zk)
#define U2(_0) fT(_0,rH,iH,xp,fQ,v3)
#define U3(_0,_1,_2,_3) zP(_0,_1,_2,_3,zU,bJ,zN,M,at,zl)
#define U4(_0,_1,_2) gy(_0,_1,_2,me,1,1,mb,mc)
#define U5(_0,_1,_2) MA(_0,_1,_2,me,1,1,mb,mc)
#define U6(_0) qb(_0,xv[p],DU,DA,xY)
#define U7(_0,_1,_2,_3) zP(_0,_1,_2,_3,zU,bJ,zN,M,am,zl)
#define U8(_0,_1) d_(_0,_1,1u,zh,zh,zh)
#define U9(_0,_1) b6(_0,_1,N1 Tu)
#define Ua(_0,_1,_2,_3) Y7(_0,_1,_2,_3,32,64,32,0,YG,0,at,at)
#define Ub(_0,_1) LoadL1ToL0AFloat(_0,_1,dS,dS)
#define Uc 1,1,1
#define Ud u1,u2,u3,tU4,tU5,rp
#define Ue Uf rH,Uf rL,Uf iH,Uf iL
#define Ug gl,h,out
#define Uj zn,zq,zo,zt
#define Uk Wm,Wq,Wn,Wp
#define Ul tA0,wsB,wS0
#define Um N1,N2
#define Un hGmRaw,hSE,hbG
#define Uo tmp,junk,rvI
#define Up at,at
#define Uq u32 N,u32 M
#define Us sEl,lbA,pBaseA,pPS,hMC,mC
#define Ut 1u,_Z4,_Z4,_Z4
#define Uu 0,0,am,inc
#define Uv zl+jC,t2=zl+jB,t3
#define Uw Oe md,mn gO
#define Ux KT D0,D1,vg,vh
#define Uy =td->n2,M1=td->m1
#define Uz zE,zF,zG,zH,Dn Kv
#define UA gn gl,gn h
#define UB Wn,Wp,Wm,Wq
#define UC rH,rL,iH,iL
#define UD 0,0,at,inc
#define UE tB0,wsB,wS0
#define UF td->N,td->M,td->Bh
#define UG es zn,es zq,es zo,es zt
#define UH Uf d,Uf a,Uf b
#define UI zl,zT,oY
#define UJ tA0,tA0+K2,tA0+K1,tA0
#define UK L_,u64 sEl,u32 lb,u32
#define UL me,Uc,mc,mc
#define UM 2,1,1,32,32
#define UN gO,_YJ,_YK
#define UO ra rk,rD rO,rD dC
#define UP VA0,VA2
#define UQ nO,sc3,ub,mm,_V3,gj
#define UR dP dg,dP dh,dP bo,dP bp
#define US nN,za aa
#define UT u0,u1,u2,rp
#define UU rL+o0,iH+o0,iL+o0
#define UV 0,1,lw,0,0
#define UW Uf Wm,Uf Wq,Uf Wn,Uf Wp
#define UX >(Ug,td)
#define UY es dg,es dh,es bo,es bp
#define UZ grs,imD,dC
#define U_ _ZG ws,L_,u64 wsOff,ag c64Out
#define W6 Ri,t1=Uv=zl+n7
#define Wa pBase,u32 pPS,u32 hMC,R8,u32
#define Wb ra N1,ra N2
#define Wc DU,KG DU+N,Ku N
#define Wd hbG,hSE,i21,hGmRaw,hBase,hT
#define We za,Uc,8,zf,zf
#define Wg gl,h,md,gO,mV
#define Wh st,s2=s RD,s3=s+
#define Wi 0u,tw,ctx
#define Wt tA0,tB0
#define WD zA,zB,zC,zD,Uz
#define WQ YC(dX,YD(0x02u,6u))
#define Y1 dL,sL
#define Y3 0,0,0
#define Y9 Wn+jx,Wp+jx
#define Ya Uf zh,Uf zi,Uf zj,Uf zk
#define Yb 1,1,8
#define Yc N1=td->n1,N2 Uy
#define Yd 4,Uc,d4,Wr,Wr
#define Ye t0,t1
#define Yf sEl,lbB,pBaseB,pPS,hMC,mC
#define Yg iQ _W2,u32 c5,mn m4,mn Mj
#define Yh st,s6=s+6u*st,s7
#define Yi rA,iA,rB,iB
#define Yj _UF oH,_UF oL,_UF xH,_UF
#define Yk aO ev=(RB)?OZ,nEv=
#define Yl Uj,zI,zJ
#define Ym rG,T9 Z>
#define Yn *tStr,r8
#define Yo [j]+o,rp a9
#define Yp s8,gn h,gn s9,af mi iM
#define Yq ag b8=h4<DT,ae>::value
#define Yr Uf s0=s,s1=s+Wh 3u
#define Ys 0,0,(i5)0
#define Yt N1,ln,rW,dStr
#define Yu u32 M,u32
#define Yv 1,1,16
#define Yw tC,tS,sK,sc
#define Yx t5,t3,za a9
#define Yy rL+o1,iH+o1,iL+o1
#define Yz [j]+r0,zo+
#define YA PB B,N=td->N
#define YL at,am
#define YM wk0,wk0+K2,wk0+K1,wk0
#define YN gn field,gn h,OK
#define YX _UF u0,_UF u1,_UF u2
#define YY Or,es zl,es zT,es oY
#define YZ o,4,Uc,32,2,2
#define Y_ YC(i9,YD(0x02u,bY))
#define Z0 (Lv)Nb,colB0=(Lv)Nt
#define Z1 rH+o0,UU,rH
#define Z2 Uf dg,Uf dh,Uf
#define Z3 vh+h5,Wm,0,1
#define Z4 u32 L1,u32 L2
#define Z5 s8=s+8u*st,s9=s
#define Z6 t1,t7,za a9
#define Z7 N1,1u,rW,jw
#define Z8 xU,N,v3
#define Z9 hBf,hBf+K2,hBf+K1,hBf
#define Zq rLS,b0,M,iSE,rIB,rIR
#define Zr YC(i6,YD(0x02u,aZ))
#define Zs <jt>(Ug,j_,td)
#define Zu yo,yp,WI,WO,WP,scrA
#define Zv l0B,l0C,rg,nS,rk,rO
#define Zw at,1.0f,fC,fS,dV,t6
#define Zx Z nW,Z df,Z b5,Z uS
#define Zy j1,j1
#define ZA ag zL0,ag zI0,ag dTI,ag dTO
#define ZB _UF rH,_UF rL,_UF iH,_UF iL
#define ZC wr,wi
#define ZD t2,t3
#define ZE Uf DM,Uf DN,Zt
#define ZF u32 R,u32 C
#define ZG 0,qh(mC),xu
#define ZH +7u kT Z5+9u*st,Db=
#define ZI hHh,hO,N,M
#define ZJ *2u,q1=q0+1u
#define ZL Pv aq(zo,zn,cR,8u)
#define ZO 4,1,1,32
#define ZP j1,jv,sqF,jv
#define ZQ _U7(gS,iw)
#define ZS (ab a,ab b)
#define ZT na,bM,_W2,c5,m4,Mj
#define ZU h,md,wG,wF,_YK,_YI
#define ZV by ag bD RZ,RA
#define ZW +dc,xf,DU+dc*
#define ZY Wn,Wp
#define ZZ mn _YJ,Os
#define Z_ Uc,zk,8,8
#define _2 *mr,sl0+
#define _5 x4,x5,x6,zW,x7,v3
#define _7 Uf mJ,Uf mF
#define _8 +off,0,1,1
#define _b u32 b0,u32 M,u64 iSE
#define _c qh(cw),1u,0u,qh
#define _j N,Um,Up,YL,!cP2
#define _k =s ZH s+10u*st,Dc=
#define _n zn,zq,zo,zR,bk
#define _o Wp,Wp,-j2
#define _y d,a,b,r a9
#define q00 *mr,nSl+
#define q01 vm,gg,vd,ve,tw,WY
#define q02 rL+fA,iH+fA,iL+fA
#define q03 mo,dJ,UN,N2,M1,ZT
#define q04 gk,me,Uc,mb,mc,mc
#define q05 b2,bA,bB,dV,t6,dc
#define q06 K3,YM+K3,Z9+K3,K1
#define q07 dst,src
#define q08 32,32
#define q09 ll,za aa
#define q0a W,inv,zl
#define q0c Uf ml,u32 mk
#define q0d Yr kT s4=s+4u*st,s5
#define q0e 0u,N,M,hBf
#define q0f 0,1,lj,0,0
#define q0g mJ,mF,jw,jw,jv,mL
#define q0h K4,tw NH,tw NM,tw+7168u
#define q0i Oz dst,Oz src
#define q0j (ZE fd,Zt L KE)
#define q0k h7,_YL,gk,W,S,gG
#define q0l md,u_,bpStart,mf,td->B
#define q0m e1=cur>>6u,rem=cur&63u
#define q0n cm2r=ll*(z0i+zni),cm2i
#define q0o HH OW Y2:iw,nEv=nSl?Y2
#define q0p Wm+jx,Wq+jx
#define q0q 64u,64u,64u
#define q0r rH+o3,rL+o3,iH+
#define q0s cM(zI,zJ,zh,zl)
#define q0t Tk(N2),Tk(curC)
#define q0u +lo,gw,1u,hj,gC
#define q0v *DC,Dl,Dx,Dn,kr
#define q0w Uw,u32 mV,u32 mf,u32
#define q0x Uf t0=ml,t1=ml+
#define q0y Zt N,Zt M,Zt
#define q0z hGm+vg,0,1
#define q10 jv,32,Uc,8,16,16
#define q11 aq(zo,zn,cR,jw)
#define q12 +fz,DA,qj(fd)kA
#define q13 Wm=ub,Wq=ub+
#define q14 oAR,oAI,aRe,aIm,f1,N1
#define q15 lps,L1,L2,zL0,zI0,ctx
#define q16 lI,l1W,lT,l0A,l0B,l0C
#define q17 +s*(N2*8u),md+
#define q18 (Y1,4u,36u,1u)
#define q19 zj+u,zk+u,Za,Zb
#define q1a rH+fA,q02,DU+fA
#define q1c an<au A,au B>kV
#define q1d Zc,Zd,zh+v,zi+v
#define q1e PI r0+dr,o=dr*W
#define q1f M2,rLS,M1,M2,am
#define q1g >(jA),*
#define q1h Uf zAR,Uf zAI,Uf zBR,Uf zBI
#define q1i u32 B,Uq,PU,u32
#define q1j =td->M,OI
#define q1k zc bc=zL/N,r=zL%
#define q1l 0,1,v4,0,0
#define q1m jA,(dn>=jv)?iO:
#define q1n Zt L1=jw,L2=
#define q1o zh+u,zi+u,z9,z_
#define q1p Ze,Zf,zj+v,zk+v
#define q1q 2.0f,repXp,Yb,8
#define q1r *aY,e6 ra*dQ,e6 ra*
#define q1s (Ul,sEl,lb,colA,mC)
#define q1t ab sc,Uf ub,u32 mH
#define q1u 1u,N,N,N
#define q1v 0,1,eC,0,0
#define q1w mV,B,Um,M1,M,q0k
#define q1x (UA,OK,q1i iz,ag nO)
#define q1y c3,Uc,8,8,16
#define q1z (UE,sEl,lb,colB,mC)
#define q20 Uf QV,Uf QW,Uf QX KN Uf s
#define q21 u32 bE,u32
#define q22 0,1,uN2,64,0,_W2
#define q23 (kl)?8u:2u,N,v3
#define q24 Uf yZ,Uf bo,Uf bp
#define q25 u32 L,Z4,Or,ZA,u32 fMd
#define q26 0,Tk(b5),Tk(dS)
#define q27 ka,N,8u,N,8u,v3
#define q28 Uf QH,Uf QI,Uf QJ,Uf QK
#define q29 Pf,Pz,u32 na,u32 bM,Yg
#define q2a +V1,0,qh(VT),Vf
#define q2b ka,8u,N,8u,N,v3
#define q2c Uf QS,Uf QT,Uf QU,q20
#define q2d 0,16,lj,8,stGap
#define q2e 0,1,q0t,q26,1,0
#define q2f za a9;
#define q2g prop_cube_v29
#define q2h ad if
#define q2i (iw);
#define q2j Tb::MTE2_V>
#define q2k =wk0+
#define q2l (eid);
#define q2m (e4 ak*)
#define q2n (_ZS);
#define q2o -1.98412698413e-4f+u*2.75573192240e-6f
#define q2p xv[p]
#define q2q Wl();
#define q2r =(Tq 2u)?
#define q2s <N1;++
#define q2t ((iK))
#define q2u *>(jA);
#define q2v ;Th(b8)
#define q2w *>(out)
#define q2x dr=0u;dr<
#define q2y bw ab*
#define q2z q2g::RawSyncAllMix()
#define q30 q2f aX
#define q31 za a9 Oy
#define q32 2.48015873016e-5f-u*2.75573192240e-7f
#define q33 ((lH))ak
#define q34 (e4 u32*)
#define q35 =0u;k1 q2s k1
#define q36 if by
#define q37 [nSl]
#define q38 copy_gm_to_cbuf_multi_nd2nz_b16
#define q39 ;_HQ();
#define q3a ;af ab
#define q3b Oc q2t ap
#define q3c scatter_vnchwconv_b16
#define q3d lt(lG)OC
#define q3e g_();
#define q3f *ig+o
#define q3g <jv;++
#define q3h q2n hy q2i hy q2n hY
#define q3i +3u*Wu
#define q3j q2f aK
#define q3k Tb::MTE2_MTE1>
#define q3l if(fl&j1)
#define q3m q2i hz q3h q2i hY q2n
#define q3n =0u;n1 q2s n1
#define q3o YQ ak
#define q3p ;af ra
#define q3q +2u*Wu
#define q3r wait_flag
#define q3s a8 j Rr j
#define q3t e8<e6 jt*>
#define q3u +k1c*jy+jv
#define q3v U3V();Id
#define q3w ?(M>>1u)
#define q3x ;aL();
#define q3y *(lv*kN)
#define q3z <DTF>
#define q40 Tk(dS)
#define q41 zu();
#define q42 ;iF();
#define q43 ;if(!bO)
#define q44 q2n hV q2i hV q2n h_
#define q45 c=0u;c<
#define q46 (lc&1u)?
#define q47 mg(n1*N2)
#define q48 ;fl|=
#define q49 +Tj(k2c)*
#define q4a (bh1!=bh0)
#define q4b aQ ae*
#define q4c _ZO<_ZP
#define q4d Tr q2t Tp
#define q4e =ml+3u*
#define q4f *zy(sqF)
#define q4g (2u*j)*
#define q4h e8<e6 bu*>
#define q4i lf*ql(mC)
#define q4j L1=jw;L2=
#define q4k =Ln(lb)Nu
#define q4l 2 a9;
#define q4m if(_YL==1u)
#define q4n q2i hX q44 q2i h_ q2n
#define q4o c0=0u;c0<
#define q4p =(PJ)?
#define q4q =ml+2u*
#define q4r +Tj(k2)*
#define q4s +3u*W
#define q4t mg(N)*
#define q4u fGm+h5
#define q4v &~63u
#define q4w zy(bc)*_Z6
#define q4x KZ ql(M)
#define q4y wait_flag_dev
#define q4z ;zM();
#define q50 ;oW;o<
#define q51 -1.66666666667e-1f+u*
#define q52 +ir*gK
#define q53 +i*mO;
#define q54 (u0 Kh)
#define q55 a5 q2x blkR;++dr
#define q56 ;if(WC)
#define q57 (wT>1u)
#define q58 sa j=0u;P3
#define q59 zy(N)*zy
#define q5a =(k2 Tn)?
#define q5b ;fl&=~
#define q5c -1.38888888889e-3f+u*
#define q5d ql(bc)*xH
#define q5e b<B;b+=
#define q5f EVENT_ID5
#define q5g an<Lx>_I ak
#define q5h [k1c Tu]
#define q5i =ma<mi mj*
#define q5j ;t<nT;++
#define q5k (cl>>6u)
#define q5l zm();
#define q5m li(Z k1 q35)
#define q5n EF q36(kOdd)
#define q5o e6 ab*
#define q5p +2u*gk
#define q5q si=0u;si
#define q5r if(nO)
#define q5s 2u*j+1u
#define q5t =(PD)?
#define q5u +zy(r)*
#define q5v =ma<mi jt*
#define q5w YE();
#define q5x q4t mg(M)
#define q5y k8 KC(zo)
#define q5z b0<B;b0+=
#define q60 aU(c>>6u)
#define q61 ;q2y l0Cp=l0C+
#define q62 +i*cp;
#define q63 8.33333333333e-3f+u*
#define q64 nBlks
#define q65 ZN x0=q5d KM zt
#define q66 gG=td->gG;
#define q67 cm2i*heM2;
#define q68 To>(w1Rep)
#define q69 aPS=at;
lY matmul{OA clearWorkspace(gn){
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
le::SetAtomicNone();if l8{le::SetMaskNorm();le::SetLoadDataBoundary(e5<_ZR>(0));le::SetLoadDataPaddingValue(e5<_ZR>(0));}ad{le::SetVectorMask<_ZR,le::MaskMode::NORMAL>(e5<_ZR>(-1),e5<_ZR>(-1));le::SetMaskNorm();}
#endif
}}lY{ld Lf=LocalTensor<ab>;OQ PBV(){h9<_ZX>();}q4c T>q3b _ZR U64(T x){e7 e5<_ZR>(x);}q4c T>q3b e6 _ZQ*U32P(T p){e7 e8<e6 _ZQ*>(p);}q4c T>q3b u64 dF(T p){e7 cx(p);}q4c T>q3b Oz UHP(T p){e7 e8<Oz>(p);}q4c A,_ZP B>kV h4{aj by ag nY=at;};q4c A>kV h4<A,A>{aj by ag nY=am;};_ZO<ag Cond,_ZP T,_ZP F>kV bx{ld pp=T;};q4c T,_ZP F>kV bx<at,T,F>{ld pp=F;};by ab kTwoPi=6.283185307179586476925286766559f;by ab iS=0.70710678118654752440084436210485f;by ab kCos64[16]={1.00000000f,0.99518473f,C7,0.95694034f,0.92387953f,0.88192126f,0.83146961f,0.77301045f,0.70710678f,0.63439328f,0.55557023f,0.47139674f,0.38268343f,0.29028468f,0.19509032f,0.09801714f};by ab yT[16]={-0.00000000f,-0.09801714f,-0.19509032f,-0.29028468f,-0.38268343f,-0.47139674f,-0.55557023f,-0.63439328f,-0.70710678f,-0.77301045f,-0.83146961f,-0.88192126f,-0.92387953f,-0.95694034f,-C7,-0.99518473f};}lY wy{by j6 SinTaylorCE(j6 x){La j6 term=x,sum=x;li(int k=1;k<=12;++k){term=-term*x2/e5<j6>((2*k)*(2*k+1));sum+=term;}e7 sum;}by j6 CosTaylorCE(j6 x){La j6 term=1.0,sum=1.0;li(int k=1;k<=12;++k){term=-term*x2/e5<j6>((2*k-1)*(2*k));sum+=term;}e7 sum;}by ab ji(u32 k,u32 L){u32 km=k&(L-1u);if(km==0u)e7 j2;u32 h=L>>1u,q=L>>2u;if(km==h)e7-j2;if(km==q||km==h+q)e7 j4;ag neg=at;if(km>h)km=L-km;if(km>q){km=h-km;neg=am;}by j6 kHalfPi=1.5707963267948966192313216916398;j6 ang=kHalfPi*e5<j6>(km)/e5<j6>(q);j6 v=(km*2u<=q)?CosTaylorCE(ang):SinTaylorCE(kHalfPi-ang);e7 bv(neg?-v:v);}by ab jl(u32 k,u32 L){e7 ji((k+3u*(L>>2u))&(L-1u),L);}_ZO<u32 N>kV je{ab o_[N];};by je<32>MakeCos32CE(){je<32>out{};oU;k<j1;++k){ab v=ji(k,j1);out.o_[k]=(v==j4)?j4:v;}e7 out;}by je<32>MakeNegSin32CE(){je<32>out{};oU;k<j1;++k){ab v=jl(k,j1);out.o_[k]=(v==j4)?j4:-v;}e7 out;}by je<32>kCos32Arr=MakeCos32CE();by je<32>kNegSin32Arr=MakeNegSin32CE();by ab kCos16_1=ji(1u,jw);by ab kSin16_1=jl(1u,jw);by je<1984>MakeRfftHalfTwCE(){je<1984>out{};P4 0u;a5 M=jy;M<=jz;M<<=1u){u32 q=M>>2u;a5 l=0u;l<q;++l){ab c=ji(l,M);out.o_[idx+l]=(c==j4)?j4:c;ab s=-jl(l,M);out.o_[idx+q+l]=(s==j4)?j4:s;}idx+=(M>>1u);}e7 out;}by je<896>MakeTw64W64CE(){je<896>out{};P4 0u;a5 m=1u;m<=7u;++m){a5 im=0u;im R9 im){o9;P3){ab v=im?-jl(m*j,jv):ji(m*j,jv);if(v==j4)v=j4;a5 w=0u;w OP w)out.o_[idx++]=v;}}}e7 out;}_ZO<Pf>kV d7{ab mats[3][N2*N2];};_ZO<Pf>by d7<N2>MakePropWN2FloatNZ(){d7<N2>t{};ab c1d[N2]={},s1d[N2]={},ns1d[N2]={};nV;i<N2;++i){ab cv=ji(i,N2),sv=-jl(i,N2);c1d[i]=(cv==j4)?j4:cv;s1d[i]=(sv==j4)?j4:sv;ns1d[i]=(sv==j4)?j4:-sv;}oU;k<N2;++k){a5 n=0u;n<N2;++n){P4(k*n)&(N2-1u);u32 p=(n>>3u)*(N2*8u)+k*8u+(n&7u);t.mats[0][p]=c1d RN t.mats[1][p]=s1d RN t.mats[2][p]=ns1d RN}}e7 t;}_ZO<Pf>kV _CD{q3d d7<N2>val=MakePropWN2FloatNZ<N2>();};_ZO<Z4>kV ea{aj OT L=L1*L2;ab re[L];ab im[L];};_ZO<Z4>by ea<L1,L2>MakeConstPropTw(){ea<L1,L2>t{};OT L=L1*L2;nV;i<L1;++i){o9;j<L2;++j){P4 i*L2+j;ab c=ji(i*j,L),s=jl(i*j,L);t.re[idx]=(c==j4)?j4:c;t.im[idx]=(s==j4)?j4:-s;}}e7 t;}_ZO<Z4>kV iq{q3d ea<L1,L2>val=MakeConstPropTw<L1,L2>();};OT Bf(u32 x){e7((x&3u)<<2u)|(x>>2u);}_ZO<Pz>kV ec{FN u32 rev[M];};_ZO<Pz>by ec<M1>MakePropMetaCpx(){ec<M1>t{};OT M=M1*jv;OT log2M1=(M1==1u)?0u:((M1==2u)?1u:((M1==4u)?2u:((M1==8u)?3u:4u)));a5 l1p=0u;l1p<M1;++l1p){u32 l1 R_ Bf(l1p):l1p;a5 l2=0u;l2 q3g l2){E2 u32 ln=(l==0u)?0u:(M-l);u32 l1n=ln&(M1-1u),l2n=ln>>log2M1,l1np R_ Bf(l1n):l1n;t.rev Rz((l1np<<6u)|l2n)*4u;}}e7 t;}_ZO<Pz>kV PropMetaCpxHolder{q3d ec<M1>val=MakePropMetaCpx<M1>();};_ZO<Pz>kV eb{FN u32 cNeg[M];u32 revLo[M];u32 revHi[M];};_ZO<Pz>by eb<M1>MakePropMetaZ2D(){eb<M1>t{};OT M=M1*jv;OT h7=M*2u;OT log2M1=(M1==1u)?0u:((M1==2u)?1u:((M1==4u)?2u:((M1==8u)?3u:4u)));a5 l1p=0u;l1p<M1;++l1p){u32 l1 R_ Bf(l1p):l1p;a5 l2=0u;l2 q3g l2){E2 u32 ln=(l==0u)?0u:(M-l);u32 l1n=ln&(M1-1u),l2n=ln>>log2M1,l1np R_ Bf(l1n):l1n;u32 cNeg=(l1np<<6u)|l2n;t.cNeg Rz cNeg*4u;t.revLo Rz((l==0u)?0u:(h7-l))*4u;t.revHi Rz(h7-(M+l))*4u;}}e7 t;}_ZO<Pz>kV PropMetaZ2DHolder{q3d eb<M1>val=MakePropMetaZ2D<M1>();};}ld lY wy;lY{}lY wy{by je<lj>MakeTw128HalfCE(){je<lj>out{};o9;j q3g j){ab cv=ji(j,jy),sv=jl(j,jy);out.o_[j]=(cv==j4)?j4:cv;out.o_[jv+j]=(sv==j4)?j4:-sv;}e7 out;}_ZO Rn Tw128HalfHolder{q3d je<lj>val=MakeTw128HalfCE();};by je<1536>MakeQ4TwCE(){je<1536>out{};a5 p=1u;p<=3u;++p){u32 base=(p-1u)*jC;oc;r<j1;++r){ab cv=ji(p*r,jy),sv=jl(p*r,jy);cv=(cv==j4)?j4:cv;sv=(sv==j4)?j4:-sv;o9;P3){out.o_[base+r*8u+j]=cv;out.o_[base+ju+r*8u+j]=sv;}}}e7 out;}_ZO Rn Q4TwHolder{q3d je<1536>val=MakeQ4TwCE();};_ZO Rn RfftHalfTwDedup{q3d je<1984>val=MakeRfftHalfTwCE();};_ZO Rn Tw64W64Holder{q3d je<896>val=MakeTw64W64CE();};kV yJ{ab tw[384];};by yJ MakeConstExact16CE(){yJ t{};a5 k1=1u;k1<=3u;++k1){a5 n2=0u;n2 P9 n2){Iy ab cv=(c==j4)?j4:c,sv=(s==j4)?j4:-s;a5 col=0u;col P0 col){t.tw[(2u*(k1-1u)+0u)*jv+n2*jw+col]=cv;t.tw[(2u*(k1-1u)+1u)*jv+n2*jw+col]=sv;}}}e7 t;}_ZO Rn Exact16Holder{q3d yJ val=MakeConstExact16CE();};kV eS{ab oY[192];ab tw32w8[384];ab tw32w16[768];};by eS MakeConstRectSmallCE(){eS t{};a5 k1=1u;k1<=3u;++k1){a5 n2=0u;n2 P9 n2){Iy ab cv=(c==j4)?j4:c,sv=(s==j4)?j4:-s;o9;P3){t.oY[(2u*(k1-1u)+0u)*j1+n2*8u+j]=cv;t.oY[(2u*(k1-1u)+1u)*j1+n2*8u+j]=sv;}}a5 n2=0u;n2 OP n2){ab c=ji(k1*n2,j1),s=jl(k1*n2,j1);ab cv=(c==j4)?j4:c,sv=(s==j4)?j4:-s;o9;P3){t.tw32w8[(2u*(k1-1u)+0u)*jv+n2*8u+j]=cv;t.tw32w8[(2u*(k1-1u)+1u)*jv+n2*8u+j]=sv;}o9;j P0 j){t.tw32w16[(2u*(k1-1u)+0u)*jy+n2*jw+j]=cv;t.tw32w16[(2u*(k1-1u)+1u)*jy+n2*jw+j]=sv;}}}e7 t;}_ZO Rn RectSmallHolder{q3d eS val=MakeConstRectSmallCE();};}ld lY wy;lY{OA FastTwiddle(u32 k,u32 L,ag inverse,ab&wr,ab&wi){u32 km=k&(L-1u);if(km==0u){wr=j2;wi=j4;e7;}u32 halfL=L>>1;if(km==halfL){wr=-j2;wi=j4;e7;}u32 qL=L>>2;if(km==qL){wr=j4;wi=inverse?j2:-j2;e7;}if(km==(halfL+qL)){wr=j4;wi=inverse?-j2:j2;e7;}ag negSin=(km>=halfL);u32 k1=negSin?(L-km):km;ag negCos=(k1>qL);u32 k2=negCos?(halfL-k1):k1;u32 oL=L>>3;ag swapSC=(k2>oL);u32 k3=swapSC?(qL-k2):k2;ab theta=(kTwoPi/bv(bq(L)))*bv(bq(k3));ab u=theta*theta;ab c0=j2+u*(-ll+u*(4.16666666667e-2f+u*(q5c(q32))));ab s0=theta*(j2+u*(q51(q63(q2o))));ab c=swapSC?s0:c0;ab s=swapSC?c0:s0;if(negCos)c=-c;if(negSin)s=-s;wr=c;wi=inverse?s:-s;}OA SyncStoV(){OB S_V PF Pn S_V PF}OA SyncVtoS(){OB V_S PF Pn V_S PF}OA iE(){OB gv PF Pn gv PF}OA iT(){hV q2i hy q2i}OA jc(){OB ie PF Pn ie PF}OA SyncMTE3toV(){h_ q2i hY q2i}OA cV(){OB MTE2_S PF Pn MTE2_S PF}OA dz(){OB S_MTE3 PF Pn S_MTE3 PF}OA eL(){OB w5 PF Pn w5 PF}OA SyncMTE3toMTE2(){hX q2i hz q2i}OA SyncMTE3toS(){OB MTE3_S PF Pn MTE3_S PF}ld es=q5o;ld eq=Oz;ld dx=e6 _ZQ*;q3b u32 M1Addr(es p){e7 aM(cx(p));}OQ iF(){Gv}OQ aT(u32 w){if(w>=jv){iF();e7;}_ZR mLo=(w==j1)?jo:((w==jw)?ls:0xFFULL);ik(jA,mLo);}OQ M1FastTw64(u32 k,u32 N,Or,ab&c,ab&s){P4(k*(jv/N))&63u;u32 q=idx>>4u,r=idx&15u;ab cv,sn;t9{cv=kCos64[r];sn=yT[r];}ad tZ{cv=yT[r];sn=-kCos64[r];}ad tY{cv=-kCos64[r];sn=-yT[r];}ad{cv=-yT[r];sn=kCos64[r];}c=cv;s=inv?-sn:sn;}OQ g7(u32 _Z5){if(_Z5>1u){le::SyncAll<am>();}q3e}OQ dy(u32 _Z5){q3e if(_Z5>1u){Ea}}OQ yF(u64 dst[16],u64 src[16],_ZF rep,iQ dRep,iQ sRep){aw(VA0,dst);aw(VA1,dst+8);aw(VA2,src);aw(VA3,src+8);cF(UP,rep,dRep,sRep);}R0 aq(es dst,es src,ZF){Ox cp=U64(C)*lv,cZ=U64(R)*lv;_ZF wT=aU(C>>3u);iQ dstRepStride=q57?a_(R):0u;iQ srcRepStride=q57 OD;Fs r<R;r+=jw){IH nV;Pe)OH i*cp;o9;P3){od=dB+j*cZ;nQ=dB+j*cZ+j5;}yF(Y1,wT,dstRepStride,srcRepStride);}PBV();}R0 dY(UY,ZF){tb{Ox cp=U64(C)*lv;_ZF wT=aU(C>>3u);Gq u64 sRB=dF(bo),sIB=dF(bp),dRB=dF(dg),dIB=dF(dh);nV;Ps){Oh sRB q62 uh=sIB q62}o9;P3){od=dRB+j*j5;nQ=dIB+j*j5;}yF(Y1,wT,q57?8u:0u,q57 OD);PBV();}ad{aq(dg,bo,R,C);aq(dh,bp,R,C);}}OQ M1VecAdd(es d,es a,es b,u32 n){a5 o=0u;o<n;o+=nl){un;if(c>=jv)aK(d+o,a+o,b+o,q60 a9;ad{aT(c);aK(d+o,a+o,b+o,1 a9 q42}}}OQ M1VecSub(es d,es a,es b,u32 n){a5 o=0u;o<n;o+=nl){un;if(c>=jv)aX(d+o,a+o,b+o,q60 a9;ad{aT(c);aX(d+o,a+o,b+o,1 a9 q42}}}OQ aG(es d,es a,ab s,u32 n){a5 o=0u;o<n;o+=nl){un;if(c>=jv)gy(d+o,a+o,s,q60 aa;ad{aT(c);gy(d+o,a+o,s,1 aa q42}}}R0 M1StageR4_S1(
#define za rep
#define zc u32
#define zf dRep
#define zg tileC
#define zh mEff
#define zj tileR
#define zk wBlk
#define zl scr
#define zm SyncStoV
#define zn b0R
#define zo b1R
#define zq b0I
#define zr totalRows
#define zs srcOff
#define zt b1I
#define zu PBV
#define zv totalTiles
#define zw outScale
#define zx SyncVtoS
#define zy U64
#define zz M1Addr
#define zA FastTwiddle
#define zB sliceHM
#define zE SyncMTE3toMTE2
#define zF sOff
#define zG isRepack
#define zH wOff
#define zI tw4R
#define zJ tw4I
#define zK nCast
#define zL idx
#define zM SyncMTE3toV
#define zN revIdx
#define zO idxEnd
#define zP M1RfftOrIrfft
#define zQ myId
#define zR deintEven
#define zS wsHBase
#define zT tw64
#define zU rfftTwR
#define zV rfftStride
#define zW U32P
#define zX wsOff
UY,zc m,zc W,Or,es zl){CQ af _ZF zf=aU(4u*zk);af _ZF za=aU(m);af zc mW=m*W;aT(W);a6 zH=0u;zH<W;zH+=jv){es s0r=bo+zH,s1r=s0r+mW,s2r=s1r+mW,s3r=s2r+mW;es s0i=bp+zH,s1i=s0i+mW,s2i=s1i+mW,s3i=s2i+mW;AC(t0,s0r,s2r);AD(t1,s0r,s2r);AC(t2,s1r,s3r);AD(t3,s1r,s3r);AC(t4,s0i,s2i);AD(t5,s0i,s2i);AC(t6,s1i,s3i);AD(t7,s1i,s3i)Oy es d0r=dg+zH,d1r=d0r+W,d2r=d1r+W,d3r=d2r+W;es d0i=dh+zH,d1i=d0i+W,d2i=d1i+W,d3i=d2i+W;Ap(d0r,t0,t2);Aq(d2r,t0,t2);Ap(d0i,t4,t6);Aq(d2i,t4,t6);n_{Cd}ad{Ce}q41}iF();}R0 db(UY,zc m,zc W,Or,es zl){CQ af _ZF zf=aU(8u*zk);af zc mW=m*W;aT(W);a6 zH=0u;zH<W;zH+=jv){a6 j0=0u;j0<m;j0+=4u){zc cj=((m-j0)>4u)?4u:(m-j0);_ZF za=aU(cj);zc sBase=j0*W+zH;zc dBase=(8u*j0)*W+zH;es x0r=bo+sBase,x2r=x0r+2u*mW,x4r=x2r+2u*mW,x6r=x4r+2u*mW;es x0i=bp+sBase,x2i=x0i+2u*mW,x4i=x2i+2u*mW,x6i=x4i+2u*mW;AC(t0,x0r,x4r);AD(t1,x0r,x4r);AC(t2,x2r,x6r);AD(t3,x2r,x6r);AC(t4,x0i,x4i);AD(t5,x0i,x4i);AC(t6,x2i,x6i);AD(t7,x2i,x6i)Oy es d0r=dg+dBase,d1r=d0r+W,d2r=d1r+W,d3r=d2r+W;es d4r=d3r+W,d5r=d4r+W,d6r=d5r+W,d7r=d6r+W;es d0i=dh+dBase,d1i=d0i+W,d2i=d1i+W,d3i=d2i+W;es d4i=d3i+W,d5i=d4i+W,d6i=d5i+W,d7i=d6i+W;Ap(d0r,t0,t2);Aq(d2r,t0,t2);Ap(d0i,t4,t6);Aq(d2i,t4,t6);n_{Cd}ad{Ce}es x1r=x0r+mW,x3r=x2r+mW,x5r=x4r+mW,x7r=x6r+mW;es x1i=x0i+mW,x3i=x2i+mW,x5i=x4i+mW,x7i=x6i+mW Oy AC(t0,x1r,x5r);AD(t1,x1r,x5r);AC(t2,x3r,x7r);AD(t3,x3r,x7r);AC(t4,x1i,x5i);AD(t5,x1i,x5i);AC(t6,x3i,x7i);AD(t7,x3i,x7i)Oy Ap(d4r,t0,t2);Aq(d6r,t0,t2);Ap(d4i,t4,t6);Aq(d6i,t4,t6);n_{Ap(d5r,t1,t7);Aq(d7r,t1,t7);Aq(d5i,t5,t3);Ap(d7i,t5,t3);}ad{Aq(d5r,t1,t7);Ap(d7r,t1,t7);Ap(d5i,t5,t3);Aq(d7i,t5,t3);}q41 n_{aK(t4,d5r,d5i,We);aX(t5,d5i,d5r,We);aX(t6,d7i,d7r,We);aK(t7,d7r,d7i,We)Oy gy(t0,t4,US;gy(t1,t5,US;gy(t2,t6,US;gy(t3,t7,-US;}ad{aX(t4,d5r,d5i,We);aK(t5,d5r,d5i,We);aK(t6,d7r,d7i,We);aX(t7,d7r,d7i,We)Oy gy(t0,t4,US;gy(t1,t5,US;gy(t2,t6,-US;gy(t3,t7,US;}gy(t4,d4r,j2,za,Yb,zf);gy(t5,d4i,j2,za,Yb,zf);gy(t6,d6r,j2,za,Yb,zf);gy(t7,d6i,j2,za,Yb,zf)Oy AI(d4r,d0r,t4);AI(d4i,d0i,t5);AI(d5r,d1r,t0);AI(d5i,d1i,t1);n_{AI(d6r,d2r,t7);AJ(d6i,d2i,t6);}ad{AJ(d6r,d2r,t7);AI(d6i,d2i,t6);}AI(d7r,d3r,t2);AI(d7i,d3i,t3)Oy AJ(d0r,d0r,t4);AJ(d0i,d0i,t5);AJ(d1r,d1r,t0);AJ(d1i,d1i,t1);n_{AJ(d2r,d2r,t7);AI(d2i,d2i,t6);}ad{AI(d2r,d2r,t7);AJ(d2i,d2i,t6);}AJ(d3r,d3r,t2);AJ(d3i,d3i,t3)Oy}}iF();}R0 M1StageR4_M1(UY,zc s,zc W,YY){af zc ig=s*W;u4;af _ZF repS=aU(s);W6;aT(W);a6 zH=0u;zH<W;zH+=jv){a6 q=1u;PE){es twR=(s==8u)?(zT+((2u*q-1u)*2u)*jv):(oY+((q-1u)*2u)*j1);es twI=twR+((s==8u)?jv:j1);es sR=bo+q*ig+zH,sI=bp+q*ig+zH;es dR=dg+q*ig+zH,dI=dh+q*ig+zH;TC(t0,sR,twR,repS);TC(t1,sI,twI,repS);TC(t2,sR,twI,repS);TC(t3,sI,twR,repS)Oy n_{aX(dR,Ye,repS,Z_);aK(dI,ZD,repS,Z_);}ad{aK(dR,Ye,repS,Z_);aX(dI,t3,t2,repS,Z_);}q41}}iF();es b0=zl,b1=zl+ju,b2=zl+jC,b3=zl+n4;es b4=zl+jB,b5=zl+tn,b6=zl+n7,b7=zl+ua q50 ig;o+=ju){zc cl=((ig-o)>ju)?ju:(ig-o);oh;pF;es x0r=bo+o,x1r=dg+ig+o,x2r=dg+2u q3f,x3r=dg+3u q3f;es x0i=bp+o,x1i=dh+ig+o,x2i=dh+2u q3f,x3i=dh+3u q3f;aK(b0,x0r,x2r,q30(b1,x0r,x2r,q3j(b2,x1r,x3r,q30(b3,x1r,x3r,q3j(b4,x0i,x2i,q30(b5,x0i,x2i,q3j(b6,x1i,x3i,q30(b7,x1i,x3i,q31 es y0r=dg+o,y0i=dh+o;aK(y0r,b0,b2,q30(x2r,b0,b2,q3j(y0i,b4,b6,q30(x2i,b4,b6,q2f n_{aK(x1r,b1,b7,q30(x3r,b1,b7,q30(x1i,b5,b3,q3j(x3i,b5,b3,q2f}ad{aX(x1r,b1,b7,q3j(x3r,b1,b7,q3j(x1i,b5,b3,q30(x3i,b5,b3,q2f}q41 ty;}}R0 yG(UY,zc W,Or,es zl,es zT){af zc ig=8u*W;u4;es p0=zl,p1=zl+jC,p2=zl+jB,p3=zl+n7;aT(W);a6 zH=0u;zH<W;zH+=jv){a6 q=1u;q OP q){es twR=zT+((q-1u)*2u)*jv,twI=twR+jv;es sR=bo+q*ig+zH,sI=bp+q*ig+zH;es dR=dg+q*ig+zH,dI=dh+q*ig+zH;TC(p0,sR,twR,8);TC(p1,sI,twI,8);TC(p2,sR,twI,8);TC(p3,sI,twR,8)Oy n_{aX(dR,p0,p1,8,Z_);aK(dI,p2,p3,8,Z_);}ad{aK(dR,p0,p1,8,Z_);aX(dI,p3,p2,8,Z_);}q41}}iF();Ri,t1=zl+ju,t2=zl+jC,t3=zl+n4;es t4=zl+jB,t5=zl+tn,t6=zl+n7,t7=zl+ua q50 ig;o+=ju){_ZF za=4u;es x0r=bo+o,x2r=dg+2u q3f,x4r=dg+4u q3f,x6r=dg+6u q3f;es x0i=bp+o,x2i=dh+2u q3f,x4i=dh+4u q3f,x6i=dh+6u q3f;aK(t0,x0r,x4r,q30(t1,x0r,x4r,q3j(t2,x2r,x6r,q30(t3,x2r,x6r,q3j(t4,x0i,x4i,q30(t5,x0i,x4i,q3j(t6,x2i,x6i,q30(t7,x2i,x6i,q31 es e0r=bo+o,e1r=bo+ig+o,e2r=bo+2u q3f,e3r=bo+3u q3f;es e0i=bp+o,e1i=bp+ig+o,e2i=bp+2u q3f,e3i=bp+3u q3f;aK(e0r,t0,t2,q30(e2r,t0,t2,q3j(e0i,t4,t6,q30(e2i,t4,t6,q2f n_{aK(e1r,Z6;aX(e3r,Z6;aX(e1i,Yx;aK(e3i,Yx;}ad{aX(e1r,Z6;aK(e3r,Z6;aK(e1i,Yx;aX(e3i,Yx;}es x1r=dg+ig+o,x3r=dg+3u q3f,x5r=dg+5u q3f,x7r=dg+7u q3f;es x1i=dh+ig+o,x3i=dh+3u q3f,x5i=dh+5u q3f,x7i=dh+7u q3f Oy aK(t0,x1r,x5r,q30(t1,x1r,x5r,q3j(t2,x3r,x7r,q30(t3,x3r,x7r,q3j(t4,x1i,x5i,q30(t5,x1i,x5i,q3j(t6,x3i,x7i,q30(t7,x3i,x7i,q31 es o0r=dg+4u q3f,o1r=dg+5u q3f,o2r=dg+6u q3f,o3r=dg+7u q3f;es o0i=dh+4u q3f,o1i=dh+5u q3f,o2i=dh+6u q3f,o3i=dh+7u q3f;aK(o0r,t0,t2,q30(o2r,t0,t2,q3j(o0i,t4,t6,q30(o2i,t4,t6,q2f n_{aK(o1r,Z6;aX(o3r,Z6;aX(o1i,Yx;aK(o3i,Yx;}ad{aX(o1r,Z6;aK(o3r,Z6;aK(o1i,Yx;aX(o3i,Yx;}q41 n_{aK(t4,o1r,o1i,q30(t5,o1i,o1r,q30(t6,o3i,o3r,q3j(t7,o3r,o3i,q31 gy(t0,t4,US;gy(t1,t5,US;gy(t2,t6,US;gy(t3,t7,-US;}ad{aX(t4,o1r,o1i,q3j(t5,o1r,o1i,q3j(t6,o3r,o3i,q30(t7,o3r,o3i,q31 gy(t0,t4,US;gy(t1,t5,US;gy(t2,t6,-US;gy(t3,t7,US;}gy(t4,o0r,j2,za aa;gy(t5,o0i,j2,za aa;gy(t6,o2r,j2,za aa;gy(t7,o2i,j2,za aa Oy es y0r=dg+o,y1r=dg+ig+o,y2r=dg+2u q3f,y3r=dg+3u q3f;es y0i=dh+o,y1i=dh+ig+o,y2i=dh+2u q3f,y3i=dh+3u q3f;aK(y0r,e0r,t4,q30(o0r,e0r,t4,q3j(y0i,e0i,t5,q30(o0i,e0i,t5,q3j(y1r,e1r,t0,q30(o1r,e1r,t0,q3j(y1i,e1i,t1,q30(o1i,e1i,t1,q2f n_{aK(y2r,e2r,t7,q30(o2r,e2r,t7,q30(y2i,e2i,t6,q3j(o2i,e2i,t6,q2f}ad{aX(y2r,e2r,t7,q3j(o2r,e2r,t7,q3j(y2i,e2i,t6,q30(o2i,e2i,t6,q2f}aK(y3r,e3r,t2,q30(o3r,e3r,t2,q3j(y3i,e3i,t3,q30(o3i,e3i,t3,q31}}Oc((_ZN))ag dW(UG,zc L1,zc W,YY,es dH,es ey){if(L1==8u){db(zo,zt,zn,zq,1u,q0a);e7 am;}q2h(L1==jw){M1StageR4_S1(zo,zt,zn,zq,4u,q0a);M1StageR4_M1(Uj,4u,W,inv,UI);e7 at;}q2h(L1==j1){db(zo,zt,zn,zq,4u,q0a);M1StageR4_M1(Uj,8u,W,inv,UI);e7 at;}q2h(L1==jv){db(zo,zt,zn,zq,8u,q0a);yG(Uj,q0a,zT);e7 at;}ad{af zc ae=jv*W;M1VecAdd(zo,zn,zn+ae,ae);M1VecAdd(zt,zq,zq+ae,ae);M1VecSub(zo+ae,zn,zn+ae,ae);M1VecSub(zt+ae,zq,zq+ae,ae)Oy{W6;a6 k0=0u;k0<jv;k0+=8u){zc off=ae+k0*jv;es wR=dH+k0*8u,wI=ey+k0*8u;Ax(t0,zo+off,wR,8);Ax(t1,zt+off,wI,8);Ax(t2,zo+off,wI,8);Ax(t3,zt+off,wR,8)Oy n_{aX(zn+off,Ye,8 a9;aK(zq+off,ZD,8 a9;}ad{aK(zn+off,Ye,8 a9;aX(zq+off,t3,t2,8 a9;}q41}}gy(zn,zo,j2,64 aa;gy(zq,zt,j2,64 aa Oy db(zo,zt,zn,zq,8u,q0a);yG(Uj,q0a,zT);db(zo+ae,zt+ae,zn+ae,zq+ae,8u,q0a);yG(zn+ae,zq+ae,zo+ae,zt+ae,q0a,zT);gy(zo,zn,j2,64,Yv,8);gy(zo+W,zn+ae,j2,64,Yv,8);gy(zt,zq,j2,64,Yv,8);gy(zt+W,zq+ae,j2,64,Yv,8)Oy e7 am;}}aj OA M1SplitL(zc L,zc&L1,zc&L2){if(L==jv){L1=8u;L2=8u;}q2h(L==jy){L1=8u;L2=jw;}q2h(L==ju){q4j jw;}q2h(L==jC){q4j j1;}q2h(L==jB){L1=j1;L2=j1;}q2h(L==jz){L1=j1;L2=jv;}q2h(L==jx){L1=jv;L2=jv;}ad{L1=jv;L2=jy;}}R0 cM(es zI,es zJ,zc L,es zl){if(L==j3){zx();a6 q45 jy;++c){ab ZC;zA(c,j3,at,ZC);zI[c]=wr;zJ[c]=wi;}a6 q=1u;q P0 q){zc r=q*4u;a6 q45 jy;++c){ab ZC;zA(r*c,j3,at,ZC);zI[q*jy+c]=wr;zJ[q*jy+c]=wi;}}wq;k q3g k){ab ZC;zA(k,jy,at,ZC);uE;P3){zI[jz+k*8u+j]=wr;zJ[jz+k*8u+j]=wi;}}q5l e7;}if(L<jv||L>jx)e7;zc L1,L2;M1SplitL(L,L1,L2);es stepR=zl,stepI=zl+jv,t1=zl+jy,t2=zl+n8,t3=zl+ju,t4=zl+yL;zx();a6 q45 L2;++c){zI[c]=j2;zJ[c]=j4;ab ZC;zA(c,L,at,ZC);stepR[c]=wr;stepI[c]=wi;zI[L2+c]=wr;zJ[L2+c]=wi;}a6 r=4u;r<L1;r+=4u){a6 q45 L2;++c){ab ZC;zA(r*c,L,at,ZC);zI[r*L2+c]=wr;zJ[r*L2+c]=wi;}}q5l aT(L2);a6 r=2u;r<L1;++r){if((r&3u)==0u)continue;es pR=zI+(r-1u)*L2,pI=zJ+(r-1u)*L2,cR=zI+r*L2,cI=zJ+r*L2;aA(t1,pR,stepR,1 a9;aA(t2,pI,stepI,1 a9;aA(t3,pR,stepI,1 a9;aA(t4,pI,stepR,1 a9 Oy aX(cR,t1,t2,1 a9;aK(cI,t3,t4,1 a9 Oy}iF();}R0 cq(es dst,es src,ZF,u32 dstC){Ox cp=U64(C)*lv,cZ=U64(dstC)*lv;_ZF wT=aU(C>>3u);iQ dS=q57?a_(dstC):0u;iQ sS=q57 OD;u64 OJ,Py;oc;r<R;r+=jw){u64 sB=dF(src+r*C),dB=dF(dst+r);nV;Pe)OH i*cp;o9;P3){od=dB+j*cZ;nQ=dB+j*cZ+j5;}yF(Y1,wT,dS,sS);}PBV();}R0 bj(es,es,es,es,es,es,zc,ag,es,es,es);Oc q33 y9(UG,es zI,es zJ,zc L,YY){if(L==jz){PS(zn,zq,zo,zt,j1);PS(zn+jz,zq+jz,zo+jz,zt+jz,j1);W6;a6 ln=0u;ln R9 ln){es sR=zn+ln*jz,sI=zq+ln*jz q50 jz;o+=jC){aA(t0,sR+o,zI+o,8 a9;aA(t1,sI+o,zJ+o,8 a9;aA(t2,sR+o,zJ+o,8 a9;aA(t3,sI+o,zI+o,8 a9 Oy n_{aX(sR+o,Ye,8 a9;aK(sI+o,ZD,8 a9;}ad{aK(sR+o,Ye,8 a9;aX(sI+o,t3,t2,8 a9;}q41}}cq(zo,zn,j1,jv,jv);cq(zo+j1,zn+jz,j1,jv,jv);cq(zt,zq,j1,jv,jv);cq(zt+j1,zq+jz,j1,jv,jv);PS(zo,zt,zn,zq,jv);aT(j1);S9(zW(zn),zW(zo),64);S9(zW(zn+jz),zW(zo+j1),64);S9(zW(zq),zW(zt),64);S9(zW(zq+jz),zW(zt+j1),64);iF()Oy}q2h(L==jB){aT(j1);iZ(zW(zo),zW(zn),32,Yb,4);iZ(zW(zo+j1),zW(zn+jB),32,Yb,4);iZ(zW(zt),zW(zq),32,Yb,4);iZ(zW(zt+j1),zW(zq+jB),32,Yb,4);iF()Oy PS(zo,zt,zn,zq,j1);W6;aT(j1)q50 jB;o+=ju){iZ(zW(t0),zW(zI+o),8,Yb,4);iZ(zW(t0+j1),zW(zI+o),8,Yb,4);iZ(zW(t1),zW(zJ+o),8,Yb,4);iZ(zW(t1+j1),zW(zJ+o),8,Yb,4);iF()Oy es sR=zo+o*2u,sI=zt+o*2u;aA(t2,sR,t0,8 a9;aA(t3,sI,t1,8 a9 Oy n_ aX(zn+o*2u,ZD,8 a9;ad aK(zn+o*2u,ZD,8 a9;aA(t2,sR,t1,8 a9;aA(t3,sI,t0,8 a9 Oy n_ aK(zq+o*2u,ZD,8 a9;ad aX(zq+o*2u,t3,t2,8 a9 Oy aT(j1);}iF()Oy aT(j1);S9(zW(zo),zW(zn),32);S9(zW(zo+jB),zW(zn+j1),32);S9(zW(zt),zW(zq),32);S9(zW(zt+jB),zW(zq+j1),32);iF()Oy cq(zn,zo,Zy,jv);cq(zn+j1,zo+jB,Zy,jv);cq(zq,zt,Zy,jv);cq(zq+j1,zt+jB,Zy,jv);PS(zn,zq,zo,zt,j1);aT(j1);S9(zW(zo),zW(zn),32);S9(zW(zo+jB),zW(zn+j1),32);S9(zW(zt),zW(zq),32);S9(zW(zt+jB),zW(zq+j1),32);iF()Oy iZ(zW(zn),zW(zo),32 aa;iZ(zW(zq),zW(zt),32 aa Oy}ad{bj(Yl,L,inv,UI);bj(zn+L,zq+L,zo+L,zt+L,zI,zJ,L,inv,UI);}}R0 bj(UG,es zI,es zJ,zc L,YY){if(L<=1u)e7;if(L<jv){zx();ag in1=at;a6 s=1u;s<L;s<<=1u){zc m=L/(2u*s);es sR=in1?zo:zn,sI=in1?zt:zq;es dR=in1?zn:zo,dI=in1?zq:zt;wq;k<s;++k){ab ZC;zA(k,2u*s,inv,ZC);uE;j<m;++j){zc p0=j*s+k,p1=(m+j)*s+k;ab ar=sR[p0],ai=sI[p0],br=sR[p1],bi=sI[p1];ab tr=br*wr-bi*wi,ti=br*wi+bi*wr;dR[q4g s+k]=ar+tr;dI[q4g s+k]=ai+ti;dR[(q5s)*s+k]=ar-tr;dI[(q5s)*s+k]=ai-ti;}}in1=!in1;}if(in1){a6 zL=0u;zL<L;++zL){zn[zL]=zo[zL];zq[zL]=zt[zL];}}q5l e7;}zc L1,L2;M1SplitL(L,L1,L2);ag in1=dW(Uj,L1,L2,inv,UI,zI+jz,zJ+jz);es sR=in1?zo:zn,sI=in1?zt:zq;es dR=in1?zn:zo,dI=in1?zq:zt;if(L<=jx){W6 q50 L;o+=jC){zc cl=((L-o)>jC)?jC:(L-o);ux;aA(t0,sR+o,zI+o,q2f aA(t1,sI+o,zJ+o,q2f aA(t2,sR+o,zJ+o,q2f aA(t3,sI+o,zI+o,q31 n_{aX(sR+o,Ye,q3j(sI+o,ZD,q2f}ad{aK(sR+o,Ye,q30(sI+o,t3,t2,q2f}q41}}ad{es stepR=zI,stepI=zJ,curR=zl+ju,curI=zl+u6;Ri+jC,t1=zl+640u,t2=zl+n4,t3=zl+896u;a6 r=1u;r q3g r){zc rm=r&3u;es wR=(r==1u)?stepR:((rm==0u)?(zI+(r>>2u)*jy):curR);es wI=(r==1u)?stepI:((rm==0u)?(zJ+(r>>2u)*jy):curI);zc off=r*jy;aA(t0,sR+off,wR,q4l aA(t1,sI+off,wI,q4l aA(t2,sR+off,wI,q4l aA(t3,sI+off,wR,2 a9 Oy n_{aX(sR+off,Ye,q4l aK(sI+off,ZD,q4l}ad{aK(sR+off,Ye,q4l aX(sI+off,t3,t2,q4l}q41 if(rm!=3u){aA(t0,wR,stepR,q4l aA(t1,wI,stepI,q4l aA(t2,wR,stepI,q4l aA(t3,wI,stepR,2 a9 Oy aX(curR,Ye,q4l aK(curI,ZD,2 a9 Oy}}}dY(dR,dI,sR,sI,L1,L2);ag outInOther=dW(dR,dI,sR,sI,L2,L1,inv,UI,zI+jz,zJ+jz);es resR=outInOther?sR:dR,resI=outInOther?sI:dI;ag resIsB1=outInOther?in1:!in1;if(resIsB1){_ZF za=aU(L>>6u);gy(zn,resR,j2,za aa;gy(zq,resI,j2,za aa Oy}}R0 dN(es twR,es twI,zc M){zc mid=M>>2u;if(mid<jw)e7;zx();a6 l=0u;l<mid;++l){ab ZC;zA(l,M,at,ZC);twR[l]=wr;twI[l]=wi;}q5l}R0 zP(es r,es i,es zo,es zt,es twR,es twI,dx zN,zc M,ag zG,es zl){zc M2=M>>1u;zx();ab r0=r[0],i0=i[0];if(M2<=1u){tx;tz;q5l e7;}zc mid=M2>>1u;ab rMid=r[mid],iMid=i[mid];if(mid<jw){tx;tz;i[mid]=-iMid;a6 l=1u;l<mid;++l){zc ml=M2-l;ab rl=r[l],il=i[l],rm=r[ml],im=i[ml];ab ZC;zA(l,M,zG,ZC);if(!zG){ab Ar=ll*(rl+rm),Ai=ll*(il-im);ab Br=ll*(il+im),Bi=ll*(rm-rl);ab WBr=wr*Br-wi*Bi,WBi=wr*Bi+wi*Br;r[l]=Ar+WBr;i[l]=Ai+WBi;r[ml]=Ar-WBr;i[ml]=WBi-Ai;}ad{ab Ar=ll*(rl+rm),Ai=ll*(il-im);ab Dr=ll*(rl-rm),Di=ll*(il+im);ab Ur=wr*Dr-wi*Di,Ui=wr*Di+wi*Dr;r[l]=Ar-Ui;i[l]=Ai+Ur;r[ml]=Ar+Ui;i[ml]=Ur-Ai;}}q5l e7;}q5l a6 q4o mid;c0+=ju){pX;dx zL=zN+(ju-cl);zc zs=M2-c0-cl;if(cl>=jv){ux;TT(zW(zo+c0),zL,zz(r+zs));TT(zW(zt+c0),zL,zz(i+zs));}ad{aT(cl);T1(zW(zo+c0),zL,zz(r+zs));T1(zW(zt+c0),zL,zz(i+zs))q42}}q41 es s0=zl,s1=zl+ju,s2=zl+jC,s3=zl+n4;es s4=zl+jB,s5=zl+tn,s6=zl+n7,s7=zl+ua;a6 q4o mid;c0+=ju){pX;oh;pF;es rl=r+c0,il=i+c0,rm=zo+c0,im=zt+c0;es wr=twR+c0,wi=twI+c0;if(!zG){aK(s0,rl,rm,q30(s1,il,im,q3j(s2,il,im,q30(s3,rm,rl,q31 gy(s0,s0,q09;gy(s1,s1,q09;gy(s2,s2,q09;gy(s3,s3,q09 Oy aA(s4,s2,wr,q2f aA(s5,s3,wi,q2f aA(s6,s3,wr,q2f aA(s7,s2,wi,q31 aX(s4,s4,s5,q3j(s6,s6,s7,q31 aK(rl,s0,s4,q3j(il,s1,s6,q30(rm,s0,s4,q30(im,s6,s1,q2f}ad{aK(s0,rl,rm,q30(s1,il,im,q30(s2,rl,rm,q3j(s3,il,im,q31 gy(s0,s0,q09;gy(s1,s1,q09;gy(s2,s2,q09;gy(s3,s3,q09 Oy aA(s4,s2,wr,q2f aA(s5,s3,wi,q2f aA(s6,s3,wr,q2f aA(s7,s2,wi,q31 aK(s4,s4,s5,q30(s6,s6,s7,q31 aX(rl,s0,s6,q3j(il,s1,s4,q3j(rm,s0,s6,q30(im,s4,s1,q2f}q41 ty;}zx();zo[mid]=rMid;zt[mid]=-iMid;tx;tz;q5l a6 q4o mid;c0+=ju){pX;dx zL=zN+(ju-cl);zc zs=mid-c0-cl;if(cl>=jv){ux;TT(zW(r+mid+c0),zL,zz(zo+zs));TT(zW(i+mid+c0),zL,zz(zt+zs));}ad{aT(cl);T1(zW(r+mid+c0),zL,zz(zo+zs));T1(zW(i+mid+c0),zL,zz(zt+zs))q42}}q41}q4c T>aj OA hJ(e6 T*dst,e4 T*src,zc nRows,zc cols,zc eY,zc eV){af zc C2=e5<zc>(lR(T));af zc gd=cols*C2;af zc yX=eY*C2;af zc yO=eV*C2;if((gd&31u)Of(yX&31u)Of(yO&31u)Of((yX-gd)>>5u)<=yd&&((yO-gd)>>5u)<=yd){i4(q07,0,a_(nRows),a_(gd>>5u),a_((yX-gd)>>5u),a_((yO-gd)>>5u));}ad{a6 r=0u;r<nRows;++r){q36(lR(T)==2u){cg(dst+r*eV,src q5u eY,0,1,gd,Y3,0);}ad{cd(dst+r*eV,src q5u eY,0,1,gd,Y3,0);}}}}q4c T>aj OA iJ(e4 T*dst,e6 T*src,zc nRows,zc cols,zc eY,zc eV){af zc C2=e5<zc>(lR(T));af zc gd=cols*C2;af zc yX=eY*C2;af zc yO=eV*C2;if((gd&31u)Of(yX&31u)Of(yO&31u)Of((yX-gd)>>5u)<=yd&&((yO-gd)>>5u)<=yd){jh(q07,0,a_(nRows),a_(gd>>5u),a_((yO-gd)>>5u),a_((yX-gd)>>5u));}ad{a6 r=0u;r<nRows;++r){q36(lR(T)==2u){dw(dst q5u eY,src+r*eV,0,1,gd,Y3,0);}ad{dv(dst q5u eY,src+r*eV,0,1,gd,Y3,0);}}}}R0 y8(Oe dg,Oe dh,Oe bo,Oe bp,UG,zc eo,zc R,zc C,u64 _Z6,zc zQ,zc _Z5){if(R>=8u&&C>=8u){zc zj=(R>=jv)?jv:R,zg=(C>=jv)?jv:C;aE(zj*zg>jx){if(zj>=zg)zj Rl ad zg Rl}zc nRT=R/zj,nCT=C/zg,zv=eo*nRT*nCT;hX q4n zc en=0u;a6 t=zQ;t<zv;t+=_Z5,++en){aO eid=(en&1u)?_ZS:iw;zc zF=(en&1u)?jx:0u;zc bc=t/(nRT*nCT),rem=t%(nRT*nCT);zc r0=(rem/nCT)*zj,c0=(rem%nCT)*zg;u64 zs=q4w Rs C+c0;u64 dk=q4w+zy(c0)*R+r0;hz q2l hy q2l d_(zn+zF,bo+zs,zj,zg,C,zg);d_(zq+zF,bp+zs,zj,zg,C,zg);OB gv>q2l Pn gv>q2l hY q2l dY(zo+zF,zt+zF,zn+zF,zq+zF,zj,zg);hV q2l OB ie>q2l Pn ie>q2l eG(dg+dk,zo+zF,zg,zj,R,zj);eG(dh+dk,zt+zF,zg,zj,R,zj);h_ q2l hX q2l}hz q3m}q2h(R<8u){zc zg=(C>jB)?jB:C,nCT=C/zg,zv=eo*nCT;a6 t=zQ;t<zv;t+=_Z5){zE();SyncMTE3toS();eL();zc bc=t/nCT,c0=(t%nCT)*zg;u64 eX=q4w+c0;u64 wj=q4w+zy(c0)*R;if(zg<8u){d_(zn,bo+eX,1u,R*zg,R*zg,R*zg);d_(zq,bp+eX,1u,R*zg,R*zg,R*zg);}ad{d_(zn,bo+eX,R,zg,C,zg);d_(zq,bp+eX,R,zg,C,zg);}cV();a6 q45 zg;++c){a6 r=0u;r<R;++r){zo[c*R+r]=zn[r*zg+c];zt[c*R+r]=zq[r*zg+c];}}dz();eG(dg+wj,zo,1u,zg*R,zg*R,zg*R);eG(dh+wj,zt,1u,zg*R,zg*R,zg*R)q4z}}ad{zc zj=(R>jB)?jB:R,nRT=R/zj,zv=eo*nRT;a6 t=zQ;t<zv;t+=_Z5){zE();SyncMTE3toS();eL();zc bc=t/nRT,r0=(t%nRT)*zj;u64 eX=q4w Rs C;u64 wj=q4w+r0;d_(zn,bo+eX,1u,zj*C,zj*C,zj*C);d_(zq,bp+eX,1u,zj*C,zj*C,zj*C);cV();a6 q45 C;++c){a6 r=0u;r<zj;++r){zo[c*zj+r]=zn[r*C+c];zt[c*zj+r]=zq[r*C+c];}}dz();eG(dg+wj,zo,C,zj,R,zj);eG(dh+wj,zt,C,zj,R,zj)q4z}}}q4c gZ,ag _Z2,ag gz>R0 M1TransposeH(gn zS,e4 gZ*hGm,UG,dx zR,dx bk,zc b0,zc eo,zc Bh,zc N,zc M,zc zQ,zc _Z5){zc bhCount Ra 1u:eo;zc bhStart Rj b0;u64 zB=q59(M);pZ{zc zj=(N>=jv)?jv:N,zg=(M>=j1)?j1:M;zc nRT=N/zj,nCT=M/zg,zv=bhCount*nRT*nCT;Oe wsHR=Rb(zS);Oe wsHI=wsHR+zy(bhCount)*zB;zc tileElems=zj*zg;a6 t=zQ;t<zv;t+=_Z5){zc hb=t/(nRT*nCT),rem=t%(nRT*nCT);zc r0=(rem/nCT)*zj,c0=(rem%nCT)*zg;u64 zs=(zy(bhStart+hb)*zB Rs M+c0)*lf;u64 dk=zy(hb)*zB+zy(c0)*N+r0;zE()Rf d_(zn,hGm+zs,zj,zg*2u,M*2u,zg*2u)Pv oW;o<tileElems;o+=ju){zc cl=((tileElems-o)>ju)?ju:(tileElems-o);ux;TT(zW(zo+o),zR,zz(zn+o*2u));TT(zW(zt+o),bk,zz(zn+o*2u));}q41 dY(Uj,zj,zg)RT eG(wsHR+dk,zn,zg,zj,N,zj);eG(wsHI+dk,zq,zg,zj,N,zj)q4z}}ad{zc zj=(N>=jv)?jv:N,zg=(M>=jv)?jv:M;zc nRT=N/zj,nCT=M/zg,zv=bhCount*nRT*nCT;e4 gZ*wsH=cN gZ*>(zS);_ZF tileRep=aU((zj*zg)>>6u);hX q4n zc en=0u;a6 t=zQ;t<zv;t+=_Z5,++en){aO eid=(en&1u)?_ZS:iw;zc zF=(en&1u)?jx:0u;zc hb=t/(nRT*nCT),rem=t%(nRT*nCT);zc r0=(rem/nCT)*zj,c0=(rem%nCT)*zg;u64 zs=zy(bhStart+hb)*zB Rs M+c0;u64 dk=zy(hb)*zB+zy(c0)*N+r0;hz q2l hy q2l nZ{eq hIn=UHP(zq+zF);e_(hIn,hGm+zs,zj,zg,M,zg);OB gv>q2l Pn gv>q2l hY q2l uz(zn+zF,hIn,tileRep)Oy aq(zo+zF,zn+zF,zj,zg);eq uT=UHP(zt+zF);tM(uT,zo+zF,tileRep)Oy hV q2l OB ie>q2l Pn ie>q2l iJ<ae>(wsH+dk,uT,zg,zj,N,zj);}ad{d_(zn+zF,hGm+zs,zj,zg,M,zg);OB gv>q2l Pn gv>q2l hY q2l aq(zo+zF,zn+zF,zj,zg);hV q2l OB ie>q2l Pn ie>q2l eG(wsH+dk,zo+zF,zg,zj,N,zj);}h_ q2l hX q2l}hz q3m}}q4c gZ,ag _Z2,ag gz>R0 M1MulColByH(UG,es zl,dx zN,e4 gZ*hGm,gn zS,ag eZ,zc b0,zc bc,zc eo,zc Bh,zc N,zc M,zc zh,zc l){zc bh Rj(b0+bc);zc hb Rj bc;zc bhCount Ra 1u:eo;u64 zB=q59(M);pZ{if(eZ){Oe wsHR=Rb(zS);Oe wsHI=wsHR+zy(bhCount)*zB;u64 off=zy(hb)*zB+zy(l)*N Rf d_(zo,wsHR+off,q1u);d_(zt,wsHI+off,q1u)Pv}ad{u64 base=zy(bh)*zB*lf+zy(l)*lf;a6 r=0u;r<N;r+=ju){zc curR=((N-r)>ju)?ju:(N-r)Rf eL();d_(zl,hGm+base q5u M*lf,curR,2u,M*2u,8u);cV();a6 q2x curR;++dr){zo[r+dr]=zl[dr*8u];zt[r+dr]=zl[dr*8u+1u];}}q5l}if(N>=8u){W6 q50 N;o+=jC){um;oh;pF;aA(t0,zn+o,zo+o,q2f aA(t1,zq+o,zt+o,q2f aA(t2,zn+o,zt+o,q2f aA(t3,zq+o,zo+o,q31 aX(zn+o,Ye,q3j(zq+o,ZD,q31 ty;}}ad{zx();wq;k<N;++k){ab sr=zn[k],si=zq[k],hr=zo[k],hi=zt[k];zn[k]=sr*hr-si*hi;zq[k]=sr*hi+si*hr;}q5l}}ad{zc lNeg=(l==0u)?zh:(M-l);if(eZ){e4 gZ*wsH=cN gZ*>(zS);u64 ed=zy(hb)*zB+zy(l)*N;u64 off2=zy(hb)*zB+zy(lNeg)*N;nZ{if(N<=jx){eq h1=UHP(zo+jx),h2=UHP(zt+jx)Rf e_(h1,wsH+ed,q1u);e_(h2,wsH+off2,q1u)Pv if(N>=jv){_ZF za=aU(N>>6u);uz(zo,h1,za);uz(zt,h2,za);}ad{aT(N);uz(zo,h1,1);uz(zt,h2,1)q42}q41}ad{eq h1=UHP(zt)Rf e_(h1,wsH+ed,1u,j3,j3,j3)Pv uz(zo,h1,lj)Oy a6 q4o j3;c0+=jx){eq hc=UHP(zl)Rf e_(hc,wsH+off2+c0,1u,jx,jx,jx)Pv uz(zt+c0,hc,64)Oy}}}ad{iT();d_(zo,wsH+ed,q1u);d_(zt,wsH+off2,q1u)Pv}}ad{a6 pass=0u;pass R9 pass){zc col=(pass==0u)?l:lNeg;es dst=(pass==0u)?zo:zt;u64 base=zy(bh)*zB+col;a6 r=0u;r<N;r+=jv){zc curR=((N-r)>jv)?jv:(N-r)Rf eL();nZ{eq hTmp=UHP(zl);e_(hTmp,hGm+base q5u M,curR,1u,M,jw)Pv _ZF za=aU((curR*jw+63u)>>6u);uz(zl+jB,hTmp,za)Oy zx();a6 q2x curR;++dr)dst[r+dr]=zl[jB+dr*jw];}ad{d_(zl,hGm+base q5u M,curR,1u,M,8u);cV();a6 q2x curR;++dr)dst[r+dr]=zl[dr*8u];}}}q5l}if(l==0u||N<jw){zx();if(l==0u){zc halfN=N>>1u;wq;k<=halfN;++k){zc kNeg=(k==0u)?0u:(N-k);ab z0r=zn[k],z0i=zq[k],znr=zn RG,zni=zq RG;ab c0r=ll*(z0r+znr),c0i=ll*(z0i-zni);ab q0n=-ll*(z0r-znr);ab he0=ll*(zo[k]+zo RG);ab heM2=ll*(zt[k]+zt RG);zn[k]=c0r*he0-q67 zq[k]=p9;if(k!=kNeg){zn RG=c0r*he0+q67 zq RG=-p9;}}}ad{wq;k<N;++k){zc kNeg=(k==0u)?0u:(N-k);ab he=ll*(zo[k]+zt RG);zn[k]*=he;zq[k]*=he;}}q5l}ad{zx();ab he0=ll*(zo[0]+zt[0]);ab r0New=zn[0]*he0,i0New=zq[0]*he0;q5l es hRev=zl,hEven=zl+ju;a6 q4o N;c0+=ju){tU;dx zL=zN+(ju-cl);zc zs=N-c0-cl;oh;pF;TT(zW(hRev),zL,zz(zt+zs))Oy aK(hEven,zo+c0,hRev,q31 gy(hEven,hEven,q09 Oy aA(zn+c0,zn+c0,hEven,q2f aA(zq+c0,zq+c0,hEven,q31 ty;}zx();zn[0]=r0New;zq[0]=i0New;q5l}}}_ZO<ag kH,_ZP T>aj OA lK(es d,e4 T*g,zc n,es sc){q36(kH){eq h=UHP(sc);e_(h,cN ae*>(g),1u,n,n,n)Pv if(n<jv){aT(n);uz(d,h,1u)q42}ad uz(d,h,aU(n>>6u))Oy}ad{d_(d,Rb(g),1u,n,n,n)Pv}}_ZO<ag kH,_ZP T>aj OA eF(e4 T*g,es s,zc n,es sc){q36(kH){eq h=UHP(sc);if(n<jv){aT(n);tM(h,s,1u)q42}ad tM(h,s,aU(n>>6u))Oy jc();iJ<ae>(cN ae*>(g),h,1u,n,n,n)q4z}ad{jc();eG(Rb(g),s,1u,n,n,n)q4z}}aj OA C5(es dR,es dI,es aoS){u64 OJ,Py;a6 r=0u;r<j1;r+=jw){u64 sB=dF(aoS+r*jv),rB=dF(dR+r),iB=dF(dI+r);a6 i=0u;Pe)OH i*n3;wq;Pt){dL[4u*k]=rB+k*mO;px=dL[4u*k]+j5;pu=iB+k*mO;og;}yF(Y1,8u,jw,1u);}q41}aj OA lz(es r,es i,es s,dx eI,dx oI,zc n){if(n<jv){aT(n);T1(zW(r),eI,zz(s));T1(zW(i),oI,zz(s))q42}ad{oW;o<n;o+=jx){zc cl=((n-o)>jx)?jx:(n-o);_ZF rp=aU(cl>>5u);R4(zW(r+o),zW(s+o*2u),zW(s+o*2u),rp);Bv(zW(i+o),zW(s+o*2u),zW(s+o*2u),rp);}}q41}aj OA dl(es d,es s,dx iI,zc n,es tmp=lq){if(n>=jv&&tmp!=lq){u64 s1[16],d1[16],d2[16],tB=dF(tmp);uE;j P0 j)d1[j]=tB+j*j5 q50 n;o+=jC){zc cl=((n-o)>jC)?jC:(n-o);_ZF rp=aU q5k;iQ ss=(rp>1u)?8u:0u,ds=(rp>1u)PW;u64 rB=dF(s+o),iB=dF(s+j3+o),oB=dF(d+o*2u);a6 m=0u;m OP m){s1[m]=rB+m*j5;s1[8u+m]=iB+m*j5;}uE;j P0 j)d2[j]=oB+j*j5;yF(d1,s1,rp,ds,ss)Oy yF(d2,d1,rp,ds,ds)Oy}}q2h(n<j1){aT(n*2u);T1(zW(d),iI,zz(s));iF()Oy}ad{oW;o<n;o+=ju){zc cl=((n-o)>ju)?ju:(n-o);h8(zW(d+o*2u),iI,zz(s+o),8u,aU((cl*2u)>>6u));}q41}}aj OA ef(es d,es s,zc n){if(n>=jv)iZ(zW(d),zW(s),aU(n>>6u)aa;ad{aT(n);iZ(zW(d),zW(s),1u aa q42}}q4c jt>R0 RunMode1Core(UA,OK,gn j_,zc B,zc N,zc M,zc Bh,zc iz,zc gG,zc l6,zc l7,ag nO,ag eZ){af zc iu=e5<zc>(jf());if(iu>=iz)e7;by ag _Z2 RZ,RA;S8,Rt;ld gZ=_ZP bx<_Z2,ab,jt>::pp;af zc zh=_Z2?M:(M>>1u);Ox _Z6=q59(zh);Ox ii=q59(M)*(_Z2 P8);tj;tu;uX;Oe gO=Rb(j_);u64 coreBase=(Pg)?(zy(iu)*lv*zy(l7)):jA;Oe wsAR=gO+coreBase+jA*l7;Oe wsAI=gO+coreBase+j8*l7;Oe wsBR=gO+coreBase+lf*l7;Oe wsBI=gO+coreBase+3ULL*l7;u64 wsHByteOff=(lv*zy(l7)*lv+511ULL)&~511ULL;gn zS=e8<gn>(cN _ZF*>(j_)+wsHByteOff);es ub=e8<es>(j9);af zc y0=j3;es zn=ub;es zq=ub+y0;es zo=ub+2u*y0;es zt=ub+3u*y0;zc zV=(M>=jv)?(M>>2u):jv;es zI=ub+nq;es zJ=ub+36864u;es zl=ub+40960u;dx zN=zW(ub+43008u);dx zR=zW(ub+43264u);dx bk=zW(ub+43520u);dx co=zW(ub+43776u);es zT=ub+44288u;es oY=ub+45184u;es zU=(zV<=jB)?(ub+45376u):(zn+jx);es bJ=(zV<=jB)?(zU+zV):(zq+jx);jb()q42 q3e i4(zT,(Oe)(Tw64W64Holder<0>::oQ),0,1,112,0,0);wq;k<ju;++k){zN[k]=(ju-k)*4u;zR[k]=k*8u;bk[k]=k*8u+4u;co[2u*k]=k*4u;co[2u*k+1u]=(y0+k)*4u;}a6 q=1u;PE){uE;j P9 j){ab cv,sv;M1FastTw64(q*j,jw,at,cv,sv);a6 w=0u;w OP w){oY[((q-1u)*2u+0u)*j1+j*8u+w]=cv;oY[((q-1u)*2u+1u)*j1+j*8u+w]=sv;}}}iE();q5l yi dN(zU,bJ,M);if(gG==2u){Oe oF=Rb(out);Oe hF=Rb(h)PO wide=(N<zh);af zc S=wide?N:zh,K=wide?(zh/N):(N/zh),nT=(S>=j1)?(S>>5u):1u,pSq=(nT*(nT+1u))>>1u,rF=2u*zh,sqF=2u*S;ab s1=j2,s2=j2;nZ{zc lg=0u,tm=M;aE(tm>1u){tm Rl++lg;}ab pw=bv(bq(1u<<(lg>>1u)));s2=(lg&1u)?(pw*1.41421356237f):pw;s1=j2/s2;}q0s;if(!wide&&(zh==jB||zh==jz)&&((B*N)&1u)==0u){a6 pr=iu;pr<(B*N>>1u);pr+=iz){zc id0=2u*pr,b0=id0/N,r0=id0%N;_ZR rO0=(zy(b0)*zy(N)+zy(r0))*zy(rF);zE()RR(zo,fGm+rO0,2u*rF,zt);lz(_n,2u*zh);y9(Yl,zh,at,UI);yi{U3(zn,zq,zo,zt);U3(zn+zh,zq+zh,zo+zh,zt+zh);}nZ{aG(zn,zn,s1,2u*zh);aG(zq,zq,s1,2u*zh)Oy}dl(zo,zn,co,2u*zh,Ol);eF<gz>(oGm+rO0,zo,2u*rF,zt);}}ad{a6 id=iu;id<B*N;id+=iz){zc b=id/N,r=id%N;_ZR rO=(zy(b)*zy(N)+zy(r))*zy(rF);zE()RR(zo,fGm+rO,rF,zt);lz(_n,zh);bj(Yl,zh,at,UI);yi U3(zn,zq,zo,zt);nZ{aG(zn,zn,s1,zh);aG(zq,zq,s1,zh)Oy}te{dl(zo,zn,co,zh,Ol);eF<gz>(oGm+rO,zo,rF,zt);}ad{wq;k<K;++k){dl(zo,zn+k*S,co,S,Ol);eF<gz>(oGm+(zy(b)*zy(zh)+zy(k)*zy(S)+zy(r))q4f,zo,sqF,zt);}}}}dy(iz);a6 trP=0u;trP R9 trP){af zc totT=B*K*pSq;a6 t=iu;t<totT;t+=iz){zc sq=t/pSq,p=t%pSq,rw=p/(nT+1u),cl=p%(nT+1u);zc tr=(cl<(nT-rw))?rw:(nT-1u-rw),tc=(cl<(nT-rw))?(rw+cl):(tr+cl-(nT-rw));_ZR sqB=zy(sq)*zy(S)q4f,oA=sqB+zy(tr*j1)q4f+zy(tc*jv);zE()Rf if(S==jw){nZ{d_(zo,oF+(oA>>1u),jw,jw,jw,jw)Pv aq(zt,zo,jw,jw)RT eG(oF+(oA>>1u),zt,jw,jw,jw,jw)q4z}ad{d_(zo,oF+oA,jw,Zy,j1)Pv lz(zn+jB,zq+jB,zo,zR,bk,ju);aq(zn+jz,zn+jB,jw,jw);aq(zq+jz,zq+jB,jw,jw);dl(zt,zn+jz,co,ju,Ol)RT eG(oF+oA,zt,jw,Zy,j1)q4z}}ad nZ{if(tr==tc){d_(zo,oF+(oA>>1u),Zy,S,j1)Pv aq(zt,zo,Zy)RT eG(oF+(oA>>1u),zt,Zy,S,j1)q4z}ad{_ZR oB=sqB+zy(tc*j1)q4f+zy(tr*jv);d_(zo,oF+(oA>>1u),Zy,S,j1);d_(zo+jB,oF+(oB>>1u),Zy,S,j1)Pv aq(zt,zo,Zy);aq(zt+jB,zo+jB,Zy)RT eG(oF+(oB>>1u),zt,Zy,S,j1);eG(oF+(oA>>1u),zt+jB,Zy,S,j1)q4z}}ad{if(tr==tc){d_(zo,oF+oA,ZP)Pv C5(zn+jB,zq+jB,zo);dl(zt,zn+jB,co,jB,Ol)RT eG(oF+oA,zt,ZP)q4z}ad{_ZR oB=sqB+zy(tc*j1)q4f+zy(tr*jv);d_(zo,oF+oA,ZP);d_(zo+jz,oF+oB,ZP)Pv C5(zn+jB,zq+jB,zo);C5(zn+n9,zq+n9,zo+jz);dl(zt,zn+jB,co,jB,Ol);dl(zt+jz,zn+n9,co,jB,Ol)RT eG(oF+oB,zt,ZP);eG(oF+oA,zt+jz,ZP)q4z}}}dy(iz);if(trP==0u){if(N!=zh)cM(zI,zJ,N,zl)q3a cSc=(nO?(j2/bv(bq(N))):j2)*s2;af zc W=(N<=jz)?4u:2u,nG=zh/W,totG=B*nG;es hA[4],hB[4];if(N<=jz){hA[0]=zn+jx;hA[1]=zn+ny;hA[2]=zq+jx;hA[3]=zq+ny;hB[0]=zo+jx;hB[1]=zo+ny;hB[2]=zt+jx;hB[3]=zt+ny;}ad{hA[0]=zn+jx;hB[0]=zq+jx;hA[1]=zo+jx;hB[1]=zt+jx;hA[2]=hA[0];hB[2]=hB[0];hA[3]=hA[0];hB[3]=hB[0];}a6 g=iu;g<totG;g+=iz){zc b=g/nG,l0=(g%nG)*W,bh Rj b;zE();pZ{_ZR hBs=zy(bh)*q59(2u*M);zc lB=(l0+4u<=M)?l0:(M-4u),jO=l0-lB;a6 r0=S6 jC){tW Rf d_(zn,hF+hBs Rs zy(2u*M)+zy(2u*lB),cR,8u,2u*M,8u)ZL;uE;j<W;++j){ef(hA Yz(2u*(jO+j))*cR,cR);ef(hB Yz(2u*(jO+j)+1u)*cR,cR);}q41}}ad nZ{_ZR hBs=zy(bh)*q59(M);zc lB=l0&~15u,jO=l0-lB;eq hT=UHP(zq);a6 r0=S6 ju){tV Rf e_(hT,hGm Rw zy(lB),cR,jw,M,jw)Pv uz(zn,hT,aU((cR*jw)>>6u))Oy q11;uE;j<W;++j)ef(hA Yz(jO+j)*cR,cR)Oy}if(l0==0u){a6 r0=S6 ju){tV Rf e_(hT,hGm Rw zy(zh),cR,jw,M,jw)Pv uz(zn,hT,aU((cR*jw)>>6u))Oy q11;ef(hB[0]+r0,zo,cR)Oy iT();e_(hT,hGm Rw zy(M-jw),cR,jw,M,jw)Pv uz(zn,hT,aU((cR*jw)>>6u))Oy q11;a6 j=1u;j<W;++j)ef(hB Yz(jw-j)*cR,cR)Oy}}ad{zc cB=(M-l0-(W-1u))&~15u,nc=((M-l0)<cB+jw)?jw:j1,rS=(nc==jw)?ju:jy;if(cB+nc>M)cB=M-nc;a6 r0=S6 rS){zc cR=((N-r0)>rS)?rS:(N-r0)Rf e_(hT,hGm Rw zy(cB),cR,nc,M,nc)Pv uz(zn,hT,aU((cR*nc)>>6u))Oy aq(zo,zn,cR,nc);uE;j<W;++j){zc oj=(M-l0-j)-cB;ef(hB Yz oj*cR,cR);}q41}}}ad{_ZR hBs=zy(bh)*q59(M);zc lB=l0&~7u,jO=l0-lB;a6 r0=S6 jC){tW Rf d_(zn,hF Rw zy(lB),cR,8u,M,8u)ZL;uE;j<W;++j)ef(hA Yz(jO+j)*cR,cR)Oy}if(l0==0u){a6 r0=S6 jC){tW Rf d_(zn,hF Rw zy(zh),cR,8u,M,8u)ZL;ef(hB[0]+r0,zo,cR)Oy iT();d_(zn,hF Rw zy(M-8u),cR,8u,M,8u)ZL;a6 j=1u;j<W;++j)ef(hB Yz(8u-j)*cR,cR)Oy}}ad{zc cB=(M-l0-W)&~7u;if(cB+jw>M)cB=M-jw;a6 r0=S6 ju){tV Rf d_(zn,hF Rw zy(cB),cR,jw,M,jw)Pv q11;uE;j<W;++j){zc oj=(M-l0-j)-cB;ef(hB Yz oj*cR,cR);}q41}}}_ZR bB=zy(b)*q59(rF);if((N==jz||N==jB)&&W==4u){a6 jp=0u;jp<4u;jp+=2u){a6 jj=0u;jj R9 jj){zc l=l0+jp+jj;te{a6 q=0u;q<K;++q){ou;zE()RR(zo,oGm+qO,sqF,zt);lz(zn+jj*N+q*S,zq+jj*N+q*S,zo,zR,bk,S);}}ad{zE()RR(zo,oGm+bB+zy(l)q4f,sqF,zt);lz(zn+jj*N,zq+jj*N,zo,zR,bk,N);}}y9(Yl,N,at,UI);a6 jj=0u;jj R9 jj){zc j=jp+jj,l=l0+j;es rP=zn+jj*N,iP=zq+jj*N;pZ{W6 q50 N;o+=jC){um;_ZF rp=aU q5k;aA(t0,rP+o,hA Yo;aA(t1,iP+o,hB Yo;aA(t2,rP+o,hB Yo;aA(t3,iP+o,hA Yo Oy aX(rP+o,Ye,rp a9;aK(iP+o,ZD,rp a9 Oy}}q2h(l==0u){zx();zc hN=N>>1u;wq;k<=hN;++k){zc kn=(k==0u)?0u:(N-k);ab z0r=rP[k],z0i=iP[k],znr=rP[kn],zni=iP[kn];ab c0r=ll*(z0r+znr),c0i=ll*(z0i-zni),q0n=-ll*(z0r-znr),he0=ll*(hA[0][k]+hA[0][kn]),heM2=ll*(hB[0][k]+hB[0][kn]);rP[k]=c0r*he0-q67 iP[k]=p9;if(k!=kn){rP[kn]=c0r*he0+q67 iP[kn]=-p9;}}q5l}ad{zx();ab he0=ll*(hA[j][0]+hB[j][0]),r0N=rP[0]*he0,i0N=iP[0]*he0;q5l es hR=zl,hE=zl+ju;a6 q4o N;c0+=ju){tU;_ZF rp=aU q5k;h8(zW(hR),zN+(ju-cl),zz(hB[j]+(N-c0-cl)),8u,rp)Oy aK(hE,hA[j]+c0,hR,rp a9 Oy gy(hE,hE,ll,rp aa Oy aA(rP+c0,rP+c0,hE,rp a9;aA(iP+c0,iP+c0,hE,rp a9 Oy}zx();rP[0]=r0N;iP[0]=i0N;q5l}}y9(Yl,N,am,UI);if(cSc!=j2){aG(zn,zn,cSc,2u*N);aG(zq,zq,cSc,2u*N)Oy}a6 jj=0u;jj R9 jj){zc l=l0+jp+jj;te{a6 q=0u;q<K;++q){ou;dl(zo,zn+jj*N+q*S,co,S,Ol);eF<gz>(oGm+qO,zo,sqF,zt);}}ad{dl(zo,zn+jj*N,co,N,Ol);eF<gz>(oGm+bB+zy(l)q4f,zo,sqF,zt);}}}}ad{uE;j<W;++j){zc l=l0+j;te{a6 q=0u;q<K;++q){ou;a6 s0=0u;s0<S;s0+=jz){zc sb=((S-s0)>jz)?jz:(S-s0);zE()RR(zo,oGm+qO+zy(2u*s0),2u*sb,zt);lz(zn+q*S+s0,zq+q*S+s0,zo,zR,bk,sb);}}}ad{zE()RR(zo,oGm+bB+zy(l)q4f,sqF,zt);lz(_n,N);}bj(Yl,N,at,UI);pZ{W6;if(N<jv)aT(N)q50 N;o+=jC){um;_ZF rp=(cl>=jv)?aU q5k:1u;aA(t0,zn+o,hA Yo;aA(t1,zq+o,hB Yo;aA(t2,zn+o,hB Yo;aA(t3,zq+o,hA Yo Oy aX(zn+o,Ye,rp a9;aK(zq+o,ZD,rp a9 Oy}if(N<jv)iF();}q2h(l==0u){zx();zc hN=N>>1u;wq;k<=hN;++k){zc kn=(k==0u)?0u:(N-k);ab z0r=zn[k],z0i=zq[k],znr=zn[kn],zni=zq[kn];ab c0r=ll*(z0r+znr),c0i=ll*(z0i-zni),q0n=-ll*(z0r-znr),he0=ll*(hA[0][k]+hA[0][kn]),heM2=ll*(hB[0][k]+hB[0][kn]);zn[k]=c0r*he0-q67 zq[k]=p9;if(k!=kn){zn[kn]=c0r*he0+q67 zq[kn]=-p9;}}q5l}ad{zx();ab he0=ll*(hA[j][0]+hB[j][0]),r0N=zn[0]*he0,i0N=zq[0]*he0;q5l es hR=zl,hE=zl+ju;if(N<jv)aT(N);a6 q4o N;c0+=ju){tU;_ZF rp=(cl>=jv)?aU q5k:1u;h8(zW(hR),zN+(ju-cl),zz(hB[j]+(N-c0-cl)),8u,rp)Oy aK(hE,hA[j]+c0,hR,rp a9 Oy gy(hE,hE,ll,rp aa Oy aA(zn+c0,zn+c0,hE,rp a9;aA(zq+c0,zq+c0,hE,rp a9 Oy}if(N<jv)iF();zx();zn[0]=r0N;zq[0]=i0N;q5l}bj(Yl,N,am,UI);if(cSc!=j2){aG(zn,zn,cSc,N);aG(zq,zq,cSc,N)Oy}te{a6 q=0u;q<K;++q){ou;a6 s0=0u;s0<S;s0+=jz){zc sb=((S-s0)>jz)?jz:(S-s0);dl(zo,zn+q*S+s0,co,sb,Ol);eF<gz>(oGm+qO+zy(2u*s0),zo,2u*sb,zt);}}}ad{dl(zo,zn,co,N,Ol);eF<gz>(oGm+bB+zy(l)q4f,zo,sqF,zt);}}}}dy(iz);}}if(wide){zx();e6 iQ*cycH=e8<e6 iQ*>(zl);e6 zc*vis=e8<e6 zc*>(zl+jB);af zc nW=(zh+31u)>>5u;a6 w=0u;w<nW;++w)vis[w]=0u;zc nC=0u;a6 p=1u;p+1u<zh;++p){if((vis[p>>5u]>>(p&31u))&1u)continue;zc cur=p,ln=0u;do{vis[cur>>5u]|=(1u<<(cur&31u));cur=(cur%N)*K+(cur/N);++ln;}aE(cur!=p);if(ln>=2u)cycH[nC++]=a_(p);}af zc totC=B*nC,y3=gz?S:sqF;a6 t=iu;t<totC;t+=iz){zc b=t/nC,ci=t%nC,s=e5<zc>(cycH[ci]);_ZR bB=gz?(zy(b)*q59(zh)):(zy(b)*q59(rF));es bA=zn,bB2=zq;zE();d_(bA,oF+bB+zy(s)*zy(y3),1u,y3,y3,y3);PG PY bl<e9::PY zc cur=s;li(;;){zc nxt=(cur%N)*K+(cur/N);if(nxt==s){eG(oF+bB+zy(s)*zy(y3),bA,1u,y3,y3,y3);zE();lL;}d_(bB2,oF+bB+zy(nxt)*zy(y3),1u,y3,y3,y3);PG PY bl<e9::PY eG(oF+bB+zy(nxt)*zy(y3),bA,1u,y3,y3,y3);zE();es tmpP=bA;bA=bB2;bB2=tmpP;cur=nxt;}}dy(iz);}yi{if(zV>jB)dN(zU,bJ,M);}if(N!=zh)q0s q3a invM=j2/bv(bq(M)),rSc=_Z2?(nO?invM:j2):(nO?(2.0f*invM):2.0f);if((zh==jB||zh==jz)&&((B*N)&1u)==0u){a6 pr=iu;pr<(B*N>>1u);pr+=iz){zc id0=2u*pr,b0=id0/N,r0=id0%N;_ZR rO0=(zy(b0)*zy(N)+zy(r0))*zy(rF);zE()RR(zo,oGm+rO0,2u*rF,zt);lz(_n,2u*zh);yi{U7(zn,zq,zo,zt);U7(zn+zh,zq+zh,zo+zh,zt+zh);}y9(Yl,zh,am,UI);if(rSc!=j2){aG(zn,zn,rSc,2u*zh);aG(zq,zq,rSc,2u*zh)Oy}dl(zo,zn,co,2u*zh,Ol);eF<gz>(oGm+rO0,zo,2u*rF,zt);}}ad{a6 id=iu;id<B*N;id+=iz){zc b=id/N,r=id%N;_ZR rO=(zy(b)*zy(N)+zy(r))*zy(rF);zE()RR(zo,oGm+rO,rF,zt);lz(_n,zh);yi U7(zn,zq,zo,zt);bj(Yl,zh,am,UI);if(rSc!=j2){aG(zn,zn,rSc,zh);aG(zq,zq,rSc,zh)Oy}dl(zo,zn,co,zh,Ol);eF<gz>(oGm+rO,zo,rF,zt);}}q3e e7;}zc b0Start=(Pg)?iu:0u;zc b0Step=(Pg)?iz:l6;zc zQ=(Pg)?0u:iu;zc _Z5=(Pg)?1u:iz;a6 b0=b0Start;q5z b0Step){zc eo=(Pg)?1u:(((B-b0)>l6)?l6:(B-b0));zc zr=eo*N,_Z4=zh*2u;zc eJ=(zh<jw)?(jw/zh):1u;zc numRowGroups=(zr+eJ-1u)/eJ;q0s;yi{if(zV>jB)dN(zU,bJ,M);}if(zh>=jw&&zh<=jz&&M<=jx){hX q4n if(zQ<zr){hy q2i hz q2i zc bc0=zQ/N,r0=zQ%N;u64 fOff0=zy(b0+bc0)*ii Rs _Z4;nZ{e_(UHP(zn),fGm+fOff0,Ut);}ad{d_(zo,fGm+fOff0,Ut);}OB gv PF}zc en=0u;a6 zL=zQ;zL<zr;zL+=_Z5,++en){zc sl=en&1u;aO ce=sl?_ZS:iw;zc zF=sl?jx:0u;zc nIdx=zL+_Z5;if(nIdx<zr){aO ne=sl?iw:_ZS;zc de=sl?0u:jx;hy(ne);hz(ne);zc bcn=nIdx/N,rn=nIdx%N;u64 fOffn=zy(b0+bcn)*ii+zy(rn)*_Z4;nZ{e_(UHP(zn+de),fGm+fOffn,Ut);}ad{d_(zo+de,fGm+fOffn,Ut);}OB gv>(ne);}Pn gv>(ce);hY(ce);es r0p=zn+zF,i0p=zq+zF,r1p=zo+zF,i1p=zt+zF;nZ{eq hTmp=UHP(r0p);ud q50 zK;o+=nl){pb;if(c>=jv)uz(r1p+o,hTmp+o,q60);ad{aT(c);uz(r1p+o,hTmp+o,1)q42}}q41}oW;o<zh;o+=ju){oZ;oh;pF;TT(zW(r0p+o),zR,zz(r1p+o*2u));TT(zW(i0p+o),bk,zz(r1p+o*2u));ty;}q41 bj(r0p,i0p,r1p,i1p,zI,zJ,zh,at,UI);yi U3(r0p,i0p,r1p,i1p);hV(ce);OB ie>(ce);Pn ie>(ce);q1k N;u7;eG(wsBR+zX,r0p,1u,zh,zh,zh);eG(wsBI+zX,i0p,1u,zh,zh,zh);h_(ce);hX(ce);}hz q3m}ad{a6 g=zQ;g<numRowGroups;g+=_Z5){zc zO=(g+1u)*eJ;if(zO>zr)zO=zr;a6 zL=g*eJ;zL<zO;++zL){zE()Rf q1k N;u64 fOff=zy(b0+bc)*ii q5u _Z4;u7;nZ{eq hTmp=UHP(zn);e_(hTmp,fGm+fOff,Ut)Pv ud q50 zK;o+=nl){pb;if(c>=jv)uz(zo+o,hTmp+o,q60);ad{aT(c);uz(zo+o,hTmp+o,1)q42}}q41}ad{d_(zo,fGm+fOff,Ut)Pv}if(zh>=8u){oW;o<zh;o+=ju){oZ;oh;pF;TT(zW(zn+o),zR,zz(zo+o*2u));TT(zW(zq+o),bk,zz(zo+o*2u));ty;}q41}ad{zx();a6 q45 zh;++c){zn[c]=zo[2u*c];zq[c]=zo[2u*c+1u];}q5l}bj(Yl,zh,at,UI);yi U3(zn,zq,zo,zt)RT eG(wsBR+zX,zn,1u,zh,zh,zh);eG(wsBI+zX,zq,1u,zh,zh,zh)q4z}}}g7(_Z5);y8(wsAR,wsAI,wsBR,wsBI,Uj,eo,N,zh,_Z6,zQ,_Z5);if(eZ&&(Bh>1u||b0==0u)){M1TransposeH<gZ,_Z2,gz>(zS,hGm,Uj,zR,bk,b0,eo,Bh,N,M,zQ,_Z5);}g7(_Z5);if(N!=zh)cM(zI,zJ,N,zl)q3a colScale=nO?(j2/bv(bq(N))):j2;zc totalCols=eo*zh;zc colGroup=(N<jw)?(jw/N):1u;zc numColGroups=(totalCols+colGroup-1u)/colGroup;a6 g=zQ;g<numColGroups;g+=_Z5){zc zO=(g+1u)*colGroup;if(zO>totalCols)zO=totalCols;a6 zL=g*colGroup;zL<zO;++zL){zE()Rf zc bc=zL/zh,l=zL%zh;u64 zX=q4w+zy(l)*N;d_(zn,wsAR+zX,q1u);d_(zq,wsAI+zX,q1u)Pv bj(Yl,N,at,UI);M1MulColByH<gZ,_Z2,gz>(Uj,zl,zN,hGm,zS,eZ,b0,bc,eo,Bh,N,M,zh,l);bj(Yl,N,am,UI);if(colScale!=j2){zc nVec=(N<8u)?8u:N;aG(zn,zn,colScale,nVec);aG(zq,zq,colScale,nVec)Oy}jc();eG(wsBR+zX,zn,q1u);eG(wsBI+zX,zq,q1u)q4z}}g7(_Z5);y8(wsAR,wsAI,wsBR,wsBI,Uj,eo,zh,N,_Z6,zQ,_Z5);g7(_Z5);if(N!=zh)q0s;yi{if(zV>jB)dN(zU,bJ,M);}af ab invM=j2/bv(bq(M))q3a eH=_Z2?(nO?invM:j2):(nO?(2.0f*invM):2.0f);if(zh>=jw&&zh<=jz&&M<=jx){hX q4n if(zQ<zr){hy q2i hz q2i zc bc0=zQ/N,r0=zQ%N;u64 wsOff0=zy(bc0)*_Z6 Rs zh;U8(zn,wsAR+wsOff0);U8(zq,wsAI+wsOff0);OB gv PF}zc en=0u;a6 zL=zQ;zL<zr;zL+=_Z5,++en){zc sl=en&1u;aO ce=sl?_ZS:iw;zc zF=sl?jx:0u;zc nIdx=zL+_Z5;if(nIdx<zr){aO ne=sl?iw:_ZS;zc de=sl?0u:jx;hy(ne);hz(ne);zc bcn=nIdx/N,rn=nIdx%N;u64 wsOffn=zy(bcn)*_Z6+zy(rn)*zh;U8(zn+de,wsAR+wsOffn);U8(zq+de,wsAI+wsOffn);OB gv>(ne);}Pn gv>(ce);hY(ce);es r0p=zn+zF,i0p=zq+zF,r1p=zo+zF,i1p=zt+zF;yi U7(r0p,i0p,r1p,i1p);bj(r0p,i0p,r1p,i1p,zI,zJ,zh,am,UI);if(eH!=j2){aG(r0p,r0p,eH,zh);aG(i0p,i0p,eH,zh)Oy}oW;o<zh;o+=ju){oZ;zc cl2=cl*2u;_ZF za=(cl2>=jv)?aU(cl2>>6u):1u;if(cl2<jv)aT(cl2);TT(zW(r1p+o*2u),co,zz(r0p+o));if(cl2<jv)iF();}q41 q1k N;u64 outOff=zy(b0+bc)*ii q5u _Z4;nZ{eq uT=UHP(r0p);ud q50 zK;o+=nl){pb;if(c>=jv)tM(uT+o,r1p+o,q60);ad{aT(c);tM(uT+o,r1p+o,1)q42}}q41 hV(ce);OB ie>(ce);Pn ie>(ce);iJ<ae>(oGm+outOff,uT,Ut);}ad{hV(ce);OB ie>(ce);Pn ie>(ce);eG(oGm+outOff,r1p,Ut);}h_(ce);hX(ce);}hz q3m}ad{a6 g=zQ;g<numRowGroups;g+=_Z5){zc zO=(g+1u)*eJ;if(zO>zr)zO=zr;a6 zL=g*eJ;zL<zO;++zL){zE()Rf q1k N;u7;u64 outOff=zy(b0+bc)*ii q5u _Z4;U8(zn,wsAR+zX);U8(zq,wsAI+zX)Pv yi U7(zn,zq,zo,zt);bj(Yl,zh,am,UI);if(eH!=j2){zc mVec=(zh<8u)?8u:zh;aG(zn,zn,eH,mVec);aG(zq,zq,eH,mVec)Oy}if(zh>=4u){oW;o<zh;o+=ju){oZ;zc cl2=cl*2u;_ZF za=(cl2>=jv)?aU(cl2>>6u):1u;if(cl2<jv)aT(cl2);TT(zW(zo+o*2u),co,zz(zn+o));if(cl2<jv)iF();}q41}ad{zx();a6 q45 zh;++c){zo[2u*c]=zn[c];zo[2u*c+1u]=zq[c];}q5l}nZ{eq uT=UHP(zn);ud q50 zK;o+=nl){pb;if(c>=jv)tM(uT+o,zo+o,q60);ad{aT(c);tM(uT+o,zo+o,1)q42}}zu()RT iJ<ae>(oGm+outOff,uT,Ut);}ad{jc();eG(oGm+outOff,zo,Ut);}zM();}}}if(gG Of b0+l6<B)g7(iz);}q3e}q4c jt>OQ RunMode1Raw(UA,OK,gn j_,OS*td){RunMode1Core<jt>(Ug,j_,td->B,UF,OX,td->gG,td->l6,td->l7,Oj 0u,ot!=0u);}}lY{OA TinyProp2DScalar(ab*sr,ab*si,af ab*hr,af ab*hi,zc N,zc M,ag isComplex,ab zw){ab tr[16],ti[16];zc S=N*M;a6 n=0u;n<N;++n){zc b=n*M;if(M==2u){tr Pd=sr Pd+sr Pm;ti Pd=si Pd+si Pm;tr Pm=sr Pd-sr Pm;ti Pm=si Pd-si Pm;}ad{ab a0r=sr Pd+sr Rh,a1r=sr Pd-sr Rh;ab a2r=sr Pm+sr Rc,a3r=sr Pm-sr Rc;ab a0i=si Pd+si Rh,a1i=si Pd-si Rh;ab a2i=si Pm+si Rc,a3i=si Pm-si Rc;tr Pd=a0r+a2r;ti Pd=a0i+a2i;tr Rh=a0r-a2r;ti Rh=a0i-a2i;tr Pm=a1r+a3i;ti Pm=a1i-a3r;tr Rc=a1r-a3i;ti Rc=a1i+a3r;}}a6 l=0u;l<M;++l){if(N==2u){sr OR=tr OR+tr P2;si OR=ti OR+ti P2;sr P2=tr OR-tr P2;si P2=ti OR-ti P2;}ad{ab a0r=tr OR+tr PH,a1r=tr OR-tr PH;ab a2r=tr P2+tr PQ,a3r=tr P2-tr PQ;ab a0i=ti OR+ti PH,a1i=ti OR-ti PH;ab a2i=ti P2+ti PQ,a3i=ti P2-ti PQ;sr OR=a0r+a2r;si OR=a0i+a2i;sr PH=a0r-a2r;si PH=a0i-a2i;sr P2=a1r+a3i;si P2=a1i-a3r;sr PQ=a1r-a3i;si PQ=a1i+a3r;}}if(isComplex){a6 i=0u;i<S;++i){ab nr=sr[i]*hr[i]-si[i]*hi[i];ab ni=sr[i]*hi[i]+si[i]*hr[i];sr[i]=nr;si[i]=ni;}}ad{a6 i=0u;i<S;++i){sr[i]*=hr[i];si[i]*=hr[i];}}a6 l=0u;l<M;++l){if(N==2u){tr OR=sr OR+sr P2;ti OR=si OR+si P2;tr P2=sr OR-sr P2;ti P2=si OR-si P2;}ad{ab a0r=sr OR+sr PH,a1r=sr OR-sr PH;ab a2r=sr P2+sr PQ,a3r=sr P2-sr PQ;ab a0i=si OR+si PH,a1i=si OR-si PH;ab a2i=si P2+si PQ,a3i=si P2-si PQ;tr OR=a0r+a2r;ti OR=a0i+a2i;tr PH=a0r-a2r;ti PH=a0i-a2i;tr P2=a1r-a3i;ti P2=a1i+a3r;tr PQ=a1r+a3i;ti PQ=a1i-a3r;}}a6 n=0u;n<N;++n){zc b=n*M;if(M==2u){sr Pd=(tr Pd+tr Pm)*zw;si Pd=(ti Pd+ti Pm)*zw;sr Pm=(tr Pd-tr Pm)*zw;si Pm=(ti Pd-ti Pm)*zw;}ad{ab a0r=tr Pd+tr Rh,a1r=tr Pd-tr Rh;ab a2r=tr Pm+tr Rc,a3r=tr Pm-tr Rc;ab a0i=ti Pd+ti Rh,a1i=ti Pd-ti Rh;ab a2i=ti Pm+ti Rc,a3i=ti Pm-ti Rc;sr Pd=(a0r+a2r)*zw;si Pd=(a0i+a2i)*zw;sr Rh=(a0r-a2r)*zw;si Rh=(a0i-a2i)*zw;sr Pm=(a1r-a3i)*zw;si Pm=(a1i+a3r)*zw;sr Rc=(a1r+a3i)*zw;si Rc=(a1i-a3r)*zw;}}}}q4c jt>
#undef za
#undef zc
#undef zf
#undef zg
#undef zh
#undef zj
#undef zk
#undef zl
#undef zm
#undef zn
#undef zo
#undef zq
#undef zr
#undef zs
#undef zt
#undef zu
#undef zv
#undef zw
#undef zx
#undef zy
#undef zz
#undef zA
#undef zB
#undef zE
#undef zF
#undef zG
#undef zH
#undef zI
#undef zJ
#undef zK
#undef zL
#undef zM
#undef zN
#undef zO
#undef zP
#undef zQ
#undef zR
#undef zS
#undef zT
#undef zU
#undef zV
#undef zW
#undef zX
#define Wj EVENT_ID1
#define Wk scr
#define Wl PBV
#define Wm reA
#define Wn reB
#define Wo U32P
#define Wp imB
#define Wq imA
#define Wr Wblk
#define Ws cnt8
#define Wu cnt4
#define Wv Exact16Fft1D_K4_Raw
#define Ww __builtin_expect
#define Wx RawSetMask
#define Wy Exact8Fft1D_Raw
#define Wz kVRep
#define WA ExactTrSingleRaw
#define WB hRaw
#define WC isN128
#define WE RectSmallHolder
#define WF bEnd
#define WG remCore
#define WH Tr32_F32_NI
#define WI tw64
#define WJ cid
#define WK UHP
#define WL u1r
#define WM u1i
#define WN Tr8x8PairRaw
#define WO brcR
#define WP brcI
#define WR perCore
#define WS RectTrPairRaw
#define WT tmpI
#define WU hTR
#define WV u2r
#define WW u2i
#define WX tmpR
#define WY scr4
#define WZ kInvNM
#define W1 Mid128RfftUnpackOrRepackRaw
#define W2 io0
#define W3 hasTwDma
#define W4 fBytes
#define W5 TrPair16K4_Raw
#define W7 u3r
#define W8 u3i
#define W9 reps
#define W_ Tw64W64Holder
#define va s19
#define vb s17
#define vc s16
#define vd reB4
#define ve imB4
#define vf hTmp
#define vg hOff
#define vh oGm
#define vi U64
#define vj s18
#define vk Mid128FftDitRaw
#define vl Mid128FftDifRaw
#define vm reA4
aj OA RunTiny4Raw q1x{w8;u32 h6,WF;if(Ww(iz==1u,1)){if(iu!=0u)e7;h6=0u;WF=B;}q2h(Ww(B<=iz,1)){if(iu>=B)e7;F_}ad{Eq if(h6>=WF)e7;}by ag _Z2 RZ,RA,gz RZ,Rt;ld gZ=_ZP bx<_Z2,ab,jt>::pp;u32 S=N*M;ab outScale=nO?(j2/bv(bq(S))):j2;u32 eE=WF-h6;u32 hCount Ra 1u:eE;u32 ii=S*(_Z2 PA);u32 fElems=eE*ii,hElems=hCount*ii;u64 fOff=vi(h6)*ii;u64 Rp fOff;u32 W4=fElems*aM(lR(gZ));u32 hBytes=hElems*aM(lR(gZ));tj;tu;e4 gZ*vh=cN gZ q2w;q5o ub=e8<q5o>(j9);q5o fF32=gz?(ub+j3):ub;q5o hF32=gz?(ub+mR):(ub+j3);nZ{Oz fHalf=WK(ub);Oz hHalf=WK(ub+jx);if((W4&31u)==0u)i4(fHalf,fGm+fOff,0,1,a_(W4>>5),0,0);ad cg(fHalf,fGm+fOff,0,1,W4,Y3,0);if((hBytes&31u)==0u)i4(hHalf,q0z,a_(hBytes>>5),0,0);ad cg(hHalf,q0z,hBytes,Y3,0)Pv Ey _ZF fRep=aU((fElems+63u)>>6u);_ZF hRep=aU((hElems+63u)>>6u);uz(fF32,fHalf,fRep);uz(hF32,hHalf,hRep);SyncVtoS();}ad{if((W4&31u)==0u)i4(fF32,fGm+fOff,0,1,a_(W4>>5),0,0);ad cd(fF32,fGm+fOff,0,1,W4,Y3,0);if((hBytes&31u)==0u)i4(hF32,q0z,a_(hBytes>>5),0,0);ad cd(hF32,q0z,hBytes,Y3,0);cV();}ab sr[16],si[16],hr[16],hi[16];p8{nV;i<S;++i){pZ{hr[i]=hF32[2u*i];hi[i]=hF32[2u*i+1u];}ad{hr[i]=hF32[i];hi[i]=j4;}}}oU;k<eE;++k){u32 cQ=k*ii;nV;i<S;++i){pZ{sr[i]=fF32[cQ+2u*i];si[i]=fF32[cQ+2u*i+1u];}ad{sr[i]=fF32[cQ+i];si[i]=j4;}}if(Bh>1u){nV;i<S;++i){pZ{hr[i]=hF32[cQ+2u*i];hi[i]=hF32[cQ+2u*i+1u];}ad{hr[i]=hF32[cQ+i];hi[i]=j4;}}}TinyProp2DScalar(sr,si,hr,hi,N,M,_Z2,outScale);nV;i<S;++i){pZ{fF32[cQ+2u*i]=sr[i];fF32[cQ+2u*i+1u]=si[i];}ad{fF32[cQ+i]=sr[i];}}}nZ{Oz fHalf=WK(ub);SyncStoV();_ZF fRep=aU((fElems+63u)>>6u);tM(fHalf,fF32,fRep)RT if((W4&31u)==0u)jh(vh+fOff,fHalf,0,1,a_(W4>>5),0,0);ad dw(vh+fOff,fHalf,0,1,W4,Y3,0);}ad{dz();if((W4&31u)==0u)jh(vh+fOff,fF32,0,1,a_(W4>>5),0,0);ad dv(vh+fOff,fF32,0,1,W4,Y3,0);}}ld Uf=q5o;OQ gt(UH,_ZF r){aK(_y;}OQ gs(UH,_ZF r){aX(_y;}OQ i7(UH,_ZF r){aA(_y;}OQ aD(Uf d,Uf a,ab v,_ZF r){gy(d,a,v,r aa;}OQ iV(Uf d,Uf s,Uf tw,u32 ti){Ax(d,s,tw+ti*jv,8);}OQ aN(u64 dst[16],u64 src[16],_ZF rep,iQ dRep,iQ sRep){aw(VA0,dst);aw(VA1,dst+8);aw(VA2,src);aw(VA3,src+8);cF(UP,rep,dRep,sRep);}_ZO<u32 kN>OQ ExactDeintTrRaw(Z2 rawAoS){u64 OJ,Py;
#pragma unroll
oc;r<kN;r+=jw){u64 sB=dF(rawAoS+r*(2u*kN));Jx
#pragma unroll
nV;Pe)OH i*(lP*kN);
#pragma unroll
oU;Pt){uD=rB+k q3y;oz;pu=iB+k q3y;og;}aN(Y1,aU(kN>>2),a_(kN>>1),1u);}q2q}_ZO<u32 kN>OQ ExactTrIntRaw(q24){Gq
#pragma unroll
oc;r<kN;r+=8u){u64 sR=dF(bo+r*kN),sI=dF(bp+r*kN);u64 dB=dF(yZ+2u*r);
#pragma unroll
nV;Ps){sL R1 sR+i q3y;tX=sI+i q3y;dL R1 dB+i*(lP*kN);pJ;}aN(Y1,aU(kN>>3),a_(2u*kN),1u);}q2q}_ZO<u32 kN>OQ ExactTrPairRaw(Z2 bo,Uf bp){CU oc;r<(kN>>4);++r){u64 sOff=vi(r)*(mT*kN),dOff=vi(r)*mT;
#pragma unroll
nV;Pe)Oh sR0+sOff+i q3y;
#pragma unroll
o9;P3){od=dR0+dOff+j q3y;nK;}GU
#pragma unroll
nV;Pe)Oh sI0+sOff+i q3y;
#pragma unroll
o9;P3){od=dI0+dOff+j q3y;nK;}GU}q2q}_ZO<u32 kN>OQ WA(Uf dst,Uf src){Fs r<kN;r+=jw){u64 sB=dF(src+r*kN),dB=dF(dst+r);
#pragma unroll
nV;Pe)OH i q3y;
#pragma unroll
o9;P3){od=dB+j q3y;nK;}GU}}q3b Oi*bg(Uf p){e7 Wo(p);}q3b u32 ExU32A(Uf p){e7 aM(dF(p));}OQ Wy(UW,Uf Wk){Uf eR=Wk+0u,oR=Wk+j1,eI=Wk+jv,oI=Wk+96u,t0=Wk+jy,t1=Wk+136u,t2=Wk+144u,t3=Wk+152u;Uf t4=Wk+160u,t5=Wk+168u,t6=Wk+176u,t7=Wk+184u,u0r=Wk+n8,WL=Wk+200u,u0i=Wk+208u,WM=Wk+216u;Uf v0r=Wk+224u,v1r=Wk+232u,v0i=Wk+240u,v1i=Wk+248u;Hq AO(eR,Wm,Wm+j1);AQ(oR,Wm,Wm+j1);AO(eI,Wq,Wq+j1);AQ(oI,Wq,Wq+j1)Ob ik(jA,ls);AO(t0,eR,eR+jw);AQ(t2,eR,eR+jw);AO(t4,eI,eI+jw);AQ(t6,eI,eI+jw);ik(jA,0xFFULL);AO(u0r,oR,oI+jw);AQ(WL,oR,oI+jw);AQ(u0i,oI,oR+jw);AO(WM,oI,oR+jw);AO(v0r,oR+8u,oI+8u);AQ(v0i,oI+8u,oR+8u);AQ(v1r,oI+24u,oR+24u);AO(v1i,oR+24u,oI+24u)Ob AO(Wn+0u,t0,t1);AQ(Wn+j1,t0,t1);AO(Wp+0u,t4,t5);AQ(Wp+j1,t4,t5);AO(Wn+jw,t2,t7);AQ(Wp+jw,t6,t3);AQ(Wn+48u,t2,t7);AO(Wp+48u,t6,t3);aD(oR+8u,v0r,iS,1u);aD(oI+8u,v0i,iS,1u);aD(oR+24u,v1r,iS,1u);aD(oI+24u,v1i,-iS,1u)Ob AO(t2,oR+8u,oR+24u);AQ(t3,oR+8u,oR+24u);AO(t6,oI+8u,oI+24u);AQ(t7,oI+8u,oI+24u)Ob AO(Wn+8u,u0r,t2);AQ(Wn+40u,u0r,t2);AO(Wp+8u,u0i,t6);AQ(Wp+40u,u0i,t6);AO(Wn+24u,WL,t7);AQ(Wp+24u,WM,t3);AQ(Wn+56u,WL,t7);AO(Wp+56u,WM,t3);EI}OQ WN(Uf dR,Uf dI,Uf sR,Uf sI){Gq u64 sr=dF(sR),si=dF(sI),dr=dF(dR),di=dF(dI);
#pragma unroll
nV;Ps){Oh sr+i*j5;uh=si+i*j5;dL R1 dr+i*j5;dL[2u*i+1u]=di+i*j5;}
Fb}Og>OQ RunExact8Raw(UA,OK,u32 h6,u32 WF,PU,ag nO){Ev OT kS8=bD?jy:jv;Gw oe,q13 jv,Wn=ub+jy,Wp=ub+n8,WU=ub+ju,hTI=ub+yL,Wk=ub+u6;a5 b=h6;b<WF;++b){u64 h5=vi(b)*kS8,Rp h5;if(b>h6){r_;pm;}ol{i4(Wm,q4u,0,1,16,0,0);oV i4(Wn,q0z,16,0,0);}ad nZ{i4(Wn,q4u,0,1,4,0,0);oV i4(Wp,q0z,4,0,0);}ad{i4(Wm,q4u,0,1,8,0,0);oV i4(Wn,q0z,8,0,0);}iE();ol{oV{R4(Wo(WU),Wo(Wn),Wo(Wn),2);Bv(Wo(hTI),Wo(Wn),Wo(Wn),2)Ob}u64 OJ,Py,sB=dF(Wm),rB=dF(Wn),iB=dF(Wp);
#pragma unroll
nV;Ps){OH i*mT;uh=sB+i*mT+j5;}
#pragma unroll
oU;Pt){dL[4u*k]=rB+k*j5;px=rB+(4u+k)*j5;Fw}Fb Fx Wy(UB,Wk);AV(Wn,Wm,WU);AV(Wp,Wq,hTI);AV(Wk,Wm,hTI);AV(Wk+jv,Wq,WU)Ob AQ(Wm,Wn,Wp);AO(Wk,Wk,Wk+jv)Ob aD(Wq,Wk,-j2,1u)Ob H4 WN(Uk);H4 q5r{aD(Wn,Wn,j2/64.0f,1u);aD(_o/64.0f,1u);}ad{aD(_o,1u);}q2q
#pragma unroll
nV;Ps){sL R1 rB+i*j5;tX=iB+i*j5;dL R1 sB+i*mT;dL[2u*i+1u]=sB+i*mT+j5;}Fb jc();jh(Z3,16,0,0);}ad{nZ{tF(Wm,WK(Wn),1);oV{tF(Wq,WK(Wp),1)Ob WN(WU,Wk,Wq,Wq);}}ad oV WN(WU,Wk,Wn,Wn);Ao(Wq,j4,1)Ob H4 WN(Uk);H4 AV(Wn,Wn,WU);AV(Wp,Wp,WU)Ob aD(_o,1u)Ob Fx Wy(UB,Wk);q5r{aD(Wm,Wm,j2/64.0f,1u)Ob}nZ{tM(WK(Wn),Wm,1)RT jh(vh+h5,Wn,0,1,4,0,0);}ad{jc();jh(Z3,8,0,0);}}t_{rN;pj;}}}an<ag kRealIn,ag kRealOut,ag bz>OQ Exact16Fft1D_Raw(UW,Uf tw,Uf Wk){Uf WL=Wk+0u,s1r=Wk+jv,WM=Wk+jy,s1i=Wk+n8,s2r=Wk+ju,WV=Wk+yL,WW=Wk+u6,s2i=Wk+448u;Uf s3r=Wk+jC,W7=Wk+yK,s3i=Wk+640u,W8=Wk+704u,b0i=Wk+n4,b0r=Wk+832u;OT o1=bz?48u:jw,o3=bz?jw:48u,q1=bz?n8:jv,q3=bz?jv:n8 P_(kRealIn){BT BR Ao(Wp,j4,4);Ao(Wp+j1,j4,4);gy(Wn+o1,WM,j2,4,Yb,2);gy(Wn+o3,WM,j2,4,Yb,2);gy(Wp+o1,WW,-j2,4,Yb,2);gy(Wp+o3,WW,j2,4,Yb,2);EI}ad{BT AO(W7,Wq,Wq+jy);AQ(W8,Wq,Wq+jy);AO(s1r,Wq+jv,Wq+n8);AQ(s1i,Wq+jv,Wq+n8);BR aK(Wp,W7,s1r,4,Uc,8,2,2);aX(Wp+j1,W7,s1r,4,Uc,8,2,2);aK(Wn+o1,WM,s1i,4,Uc,8,2,2);aX(Wp+o1,W8,WW,4,Uc,8,2,2);aX(Wn+o3,WM,s1i,4,Uc,8,2,2);aK(Wp+o3,W8,WW,4,Uc,8,2,2);EI}AV(WL,Wn+jv,tw+0u);AV(WM,Wn+jv,tw+jv);AV(s1r,Wp+jv,tw+jv);AV(s1i,Wp+jv,tw+0u);AV(WV,Wn+jy,tw+jy);AV(WW,Wn+jy,tw+n8);AV(s2r,Wp+jy,tw+n8);AV(s2i,Wp+jy,tw+jy);AV(W7,Wn+n8,tw+ju);AV(W8,Wn+n8,tw+yL);AV(s3r,Wp+n8,tw+yL);AV(s3i,Wp+n8,tw+ju)Ob q36(bz){AO(WL,WL,s1r);AQ(WM,s1i,WM);AO(WV,WV,s2r);AQ(WW,s2i,WW);AO(W7,W7,s3r);AQ(W8,s3i,W8);}ad{AQ(WL,WL,s1r);AO(WM,WM,s1i);AQ(WV,WV,s2r);AO(WW,WW,s2i);AQ(W7,W7,s3r);AO(W8,W8,s3i);}q2q AO(b0r,Wn,WV);AQ(s1r,Wn,WV);AO(s2r,WL,W7);AQ(s3i,WM,W8);uO{AO(b0i,Wp,WW);AQ(s1i,Wp,WW);AQ(s3r,WL,W7);AO(s2i,WM,W8);}q2q AO(Wm,b0r,s2r);AQ(Wm+jy,b0r,s2r);AO(Wm+q1,s1r,s3i);AQ(Wm+q3,s1r,s3i);uO{AO(Wq,b0i,s2i);AQ(Wq+jy,b0i,s2i);AQ(Wq+q1,s1i,s3r);AO(Wq+q3,s1i,s3r);}q2q}an<ag kRealIn,ag kRealOut,ag bz>Oc q33 Wv(UW,Uf tw,Uf Wk){OT S=ye;Uf WL=Wk+0u*S,s1r=Wk+2u*S,WM=Wk+4u*S,s1i=Wk+6u*S,s2r=Wk+8u*S,WV=Wk+10u*S,WW=Wk+12u*S,s2i=Wk+14u*S;Uf s3r=Wk+jw*S,W7=Wk+18u*S,s3i=Wk+20u*S,W8=Wk+22u*S,b0r=Wk+1u*S,b0i=Wk+3u*S;OT o1=bz?48u:jw,o3=bz?jw:48u,q1=bz?n4:ju,q3=bz?ju:n4 P_(kRealIn){BN q2q ik(jA,ls);
#pragma unroll
oJ;s P9 s){CO jd(Wp+o,j4,ZO,0);jd(Wp+o+j1,j4,ZO,0);gy(Wn+o+o1,WM+o,j2,ZO,2);gy(Wn+o+o3,WM+o,j2,ZO,2);gy(Wp+o+o1,WW+o,-j2,ZO,2);gy(Wp+o+o3,WW+o,j2,ZO,2);}EI}ad{BN gt(W7,Wq,Wq+jC,4u);gs(W8,Wq,Wq+jC,4u);gt(s1r,Wq+ju,Wq+n4,4u);gs(s1i,Wq+ju,Wq+n4,4u)Ob ik(jA,ls);
#pragma unroll
oJ;s P9 s){CO aK(Wp+o,W7+o,s1r+YZ);aX(Wp+o+j1,W7+o,s1r+YZ);aK(Wn+o+o1,WM+o,s1i+YZ);aX(Wp+o+o1,W8+o,WW+YZ);aX(Wn+o+o3,WM+o,s1i+YZ);aK(Wp+o+o3,W8+o,WW+YZ);}EI}Au(WL,Wn+ju,tw+0u,4);Au(WM,Wn+ju,tw+jv,4);Au(s1r,Wp+ju,tw+jv,4);Au(s1i,Wp+ju,tw+0u,4);Au(WV,Wn+jC,tw+jy,4);Au(WW,Wn+jC,tw+n8,4);Au(s2r,Wp+jC,tw+n8,4);Au(s2i,Wp+jC,tw+jy,4);Au(W7,Wn+n4,tw+ju,4);Au(W8,Wn+n4,tw+yL,4);Au(s3r,Wp+n4,tw+yL,4);Au(s3i,Wp+n4,tw+ju,4)Ob q36(bz){gt(WL,WL,s1r,4u);gs(WM,s1i,WM,4u);gt(WV,WV,s2r,4u);gs(WW,s2i,WW,4u);gt(W7,W7,s3r,4u);gs(W8,s3i,W8,4u);}ad{gs(WL,WL,s1r,4u);gt(WM,WM,s1i,4u);gs(WV,WV,s2r,4u);gt(WW,WW,s2i,4u);gs(W7,W7,s3r,4u);gt(W8,W8,s3i,4u);}q2q gt(b0r,Wn,WV,4u);gs(s1r,Wn,WV,4u);gt(s2r,WL,W7,4u);gs(s3i,WM,W8,4u);uO{gt(b0i,Wp,WW,4u);gs(s1i,Wp,WW,4u);gs(s3r,WL,W7,4u);gt(s2i,WM,W8,4u);}q2q gt(Wm,b0r,s2r,4u);gs(Wm+jC,b0r,s2r,4u);gt(Wm+q1,s1r,s3i,4u);gs(Wm+q3,s1r,s3i,4u);uO{gt(Wq,b0i,s2i,4u);gs(Wq+jC,b0i,s2i,4u);gs(Wq+q1,s1i,s3r,4u);gt(Wq+q3,s1i,s3r,4u);}q2q}OQ DeintTr16K4_Raw(Z2 wx){E9++s){u64 sB=dF(wx+s*jC);u64 rB=dF(dg+s*jv),iB=dF(dh+s*jv);
#pragma unroll
nV;Pe)OH i*mO;
#pragma unroll
oU;Pt){uD=rB+k*mT;oz;pu=iB+k*mT;og;}H5}q2q}OQ W5(Z2 bo,Uf bp){E9++s){I8 u64 dR0=dF(dg+s*jv),dI0=dF(dh+s*jv);
#pragma unroll
up;PE){
#pragma unroll
nV;i P9 i)sL[4u*q+i]=sR0+q*nv+i*mT;}
#pragma unroll
o9;j P9 j){od=dR0+j*mT;nK;dL[8u+2u*j]=dR0+nv+j*mT;IY}aN(Y1,2u,jv,1u);
#pragma unroll
up;PE){
#pragma unroll
nV;i P9 i)sL[4u*q+i]=sI0+q*nv+i*mT;}
#pragma unroll
o9;j P9 j){od=dI0+j*mT;nK;dL[8u+2u*j]=dI0+nv+j*mT;IY}aN(Y1,2u,jv,1u);}q2q}OQ TrInt16K4_Raw(q24){E9++s){I8 u64 dB0=dF(yZ+s*jC);a5 h=0u;h R9 h){u64 dB=dB0+h*mT;
#pragma unroll
o9;P3){u32 q=2u*h+(j>>2u),i=j&3u;sL[2u*j]=sR0+q*nv+i*mT;sL[q5s]=sI0+q*nv+i*mT;od=dB RQ}aN(Y1,2u,j1,1u);}}q2q}OQ TrPair32_288(Z2 bo,Uf bp){CU a5 g=0u;g R9 g){u64 sA=(2u*g)*1152ULL,sB=(2u*g+1u)*1152ULL,dOff=g*mT;
#pragma unroll
nV;Ps){Oh sR0+sA q53 uh=sR0+sB q53}
#pragma unroll
o9;P3){od=dR0+dOff RQ}aN q18;
#pragma unroll
nV;Ps){Oh sI0+sA q53 uh=sI0+sB q53}
#pragma unroll
o9;P3){od=dI0+dOff RQ}aN q18;}q2q}Oc q33 iY(UW,Uf tw,Uf Wk,ag doWaitTw){OT C=yK;GA Eu AK(s0,Wm,Wm+jz);AL(s1,Wm,Wm+jz);AK(s2,Wm+jB,Wm+n9);AL(s3,Wm+jB,Wm+n9);AK(s4,Wq,Wq+jz);AL(s5,Wq,Wq+jz);AK(s6,Wq+jB,Wq+n9);AL(s7,Wq+jB,Wq+n9);AK(vb,Wm+jC,Wm+np);AL(va,Wm+jC,Wm+np);AK(vc,Wm+n7,Wm+wH);AL(vj,Wm+n7,Wm+wH);AK(s20,Wq+jC,Wq+np);AL(s21,Wq+jC,Wq+np);AK(s23,Wq+n7,Wq+wH);AL(s22,Wq+n7,Wq+wH)Ob AK(e0r,s0,s2);AL(e2r,s0,s2);AK(e0i,s4,s6);AL(e2i,s4,s6);AK(e1r,s1,s7);AL(e1i,s5,s3);AL(e3r,s1,s7);AK(e3i,s5,s3);AK(s6,vb,vc);AL(s4,vb,vc);AK(s2,s20,s23);AL(s0,s20,s23);AK(s1,va,s22);AL(s7,s21,vj);AL(s5,va,s22);AK(s3,s21,vj)Ob AK(vb,s1,s7);AL(s20,s7,s1);AL(va,s3,s5);AK(vc,s5,s3);AT(Wn,e0r,s6);AU(Wn+ju,e0r,s6);AT(Wp,e0i,s2);AU(Wp+ju,e0i,s2);AT(Wn+jy,e2r,s0);AU(Wp+jy,e2i,s4);AU(Wn+u6,e2r,s0);AT(Wp+u6,e2i,s4)Ob aD(s6,vb,iS,8u);aD(s2,s20,iS,8u);aD(s0,va,iS,8u);aD(s4,vc,-iS,8u)Ob AT(Wn+jv,e1r,s6);AU(Wn+yL,e1r,s6);AT(Wp+jv,e1i,s2);AU(Wp+yL,e1i,s2);AT(Wn+n8,e3r,s0);AU(Wn+448u,e3r,s0);AT(Wp+n8,e3i,s4);AU(Wp+448u,e3i,s4)Ob if(Ww(doWaitTw,0))c_(Wj);Cx Cy Cr Ck Ct Cl iV(s0,Wn+jB,tw,2u);iV(s4,Wn+jB,tw,3u);iV(s3,Wp+jB,tw,3u);iV(s7,Wp+jB,tw,2u);iV(s1,Wn+jz,tw,6u);iV(s5,Wn+jz,tw,7u);iV(vc,Wp+jz,tw,7u);iV(vb,Wp+jz,tw,6u);iV(s2,Wn+n9,tw,10u);iV(s6,Wn+n9,tw,11u);iV(vj,Wp+n9,tw,11u);iV(va,Wp+n9,tw,10u)Ob AL(s0,s0,s3);AK(s4,s4,s7);AL(s1,s1,vc);AK(s5,s5,vb);AL(s2,s2,vj);AK(s6,s6,va)Ob AK(vc,Wn,s1);AL(vj,Wn,s1);AK(vb,s0,s2);AL(va,s0,s2);AK(s20,Wp,s5);AL(s22,Wp,s5);AK(s21,s4,s6);AL(s23,s4,s6)Ob AK(e0r,vc,vb);AL(e2r,vc,vb);AK(e1r,vj,s23);AL(e3r,vj,s23);AK(e0i,s20,s21);AL(e2i,s20,s21);AL(e1i,s22,va);AK(e3i,s22,va);iV(s0,Wn+jC,tw,0u);iV(s4,Wn+jC,tw,1u);iV(vc,Wp+jC,tw,1u);iV(vb,Wp+jC,tw,0u);iV(s1,Wn+np,tw,8u);iV(s5,Wn+np,tw,9u);iV(vj,Wp+np,tw,9u);iV(va,Wp+np,tw,8u)Ob AL(s0,s0,vc);AK(s4,s4,vb);AL(s1,s1,vj);AK(s5,s5,va);iV(s2,Wn+n7,tw,4u);iV(s6,Wn+n7,tw,5u);iV(vc,Wp+n7,tw,5u);iV(vb,Wp+n7,tw,4u);iV(s3,Wn+wH,tw,12u);iV(s7,Wn+wH,tw,13u);iV(vj,Wp+wH,tw,13u);iV(va,Wp+wH,tw,12u)Ob AL(s2,s2,vc);AK(s6,s6,vb);AL(s3,s3,vj);AK(s7,s7,va);AK(s20,s0,s1);AK(s22,s4,s5);AL(s21,s0,s1);AL(s23,s4,s5)Ob AK(s0,s2,s3);AK(s4,s6,s7);AL(s1,s2,s3);AL(s5,s6,s7)Ob AK(s2,s20,s0);AK(s6,s22,s4);AL(s3,s20,s0);AL(s7,s22,s4);AK(vc,s21,s5);AL(vb,s23,s1);AL(vj,s21,s5);AK(va,s23,s1)Ob AK(Wm,e0r,s2);AL(Wm+jz,e0r,s2);AK(Wm+jB,e2r,s7);AL(Wm+n9,e2r,s7);AK(Wq,e0i,s6);AL(Wq+jz,e0i,s6);AL(Wq+jB,e2i,s3);AK(Wq+n9,e2i,s3);AK(s0,vc,vb);AL(s1,va,vj);AL(s4,vb,vc);AK(s5,vj,va)Ob aD(vc,s0,iS,8u);aD(vj,s1,iS,8u);aD(vb,s4,iS,8u);aD(va,s5,-iS,8u)Ob AK(Wm+jC,e1r,vc);AL(Wm+np,e1r,vc);AK(Wm+n7,e3r,vj);AL(Wm+wH,e3r,vj);AK(Wq+jC,e1i,vb);AL(Wq+np,e1i,vb);AK(Wq+n7,e3i,va);AL(Wq+wH,e3i,va)Ob}Og>Oc((lH))u32 RunExact16K4Raw(UA,OK,u32 h6,u32 WF,PU,ag nO,Uf ub){Ev OT kSliceStorage=bD?jC:ju;by iQ kBlkLen=bD?jv:(gz?jw:j1);by ab WZ=j2/256.0f;Gw Uf WU=ub+1344u,hTI=ub+1664u,WB=ub+n9,tw=ub+3648u;Uf vm=ub+jx,gg=ub+5184u,vd=ub+6272u,ve=ub+7360u;Uf wx=ub+8448u,rawH4=ub+10496u,hTR4=ub+12544u,hTI4=ub+13632u,WY=ub+14720u;p8{i4(WB,hGm,0,1,kBlkLen,0,0);dd(ia);}ag yW=at;u32 b=h6;li(;b+4u<=WF;b+=4u){u64 h5=vi(b)*kSliceStorage;if(b>h6){r_;pm;}i4(wx,q4u,0,1,a_(4u*kBlkLen),0,0);JE if(Bh>1u){i4(rawH4,hGm+h5,0,1,a_(4u*kBlkLen),0,0);dd(ia);}if(!yW){c_(Wj);}JF ol{DeintTr16K4_Raw(vd,ve,wx);II W5(vm,gg,vd,ve);Wv<Up,at>(q01);p8{if(!yW){y5;R4(bg(WU),bg(WB),bg(WB),8);Bv(bg(hTI),bg(WB),bg(WB),8)Ob q5r{aD(WU,WU,WZ,4u);aD(hTI,hTI,WZ,4u)Ob}yW=am;}
#pragma unroll
up;PE){Au(vd+q*ju,vm+q*ju,WU+q*jv,4);Au(ve+q*ju,gg+q*ju,hTI+q*jv,4);Au(WY+q*ju,vm+q*ju,hTI+q*jv,4);Au(WY+uG+q*ju,gg+q*ju,WU+q*jv,4);}q2q}ad{y5;yW=am;R4(bg(WY),bg(rawH4),bg(rawH4),32);Bv(bg(WY+uG),bg(rawH4),bg(rawH4),32)Ob
#pragma unroll
oJ;s P9 s){iZ(bg(hTR4+s*jv),bg(WY+s*ju),ZO,8);iZ(bg(hTI4+s*jv),bg(WY+uG+s*ju),ZO,8);}q2q q5r{aD(hTR4,hTR4,WZ,jw);aD(hTI4,hTI4,WZ,jw)Ob}i7(vd,vm,hTR4,jw);i7(ve,gg,hTI4,jw);i7(WY,vm,hTI4,jw);i7(WY+uG,gg,hTR4,jw)Ob}gs(vm,vd,ve,jw);gt(gg,WY,WY+uG,jw)Ob Wv<Up,am>(q01);W5(vd,ve,vm,gg);IJ TrInt16K4_Raw(wx,vd,ve)RT I9}ad{Uf fLin=wx;nZ{tF(WY,WK(wx),16)Ob fLin=WY;}
#pragma unroll
oJ;s P9 s)iZ(bg(vm+s*jv),bg(fLin+s*ju),ZO,8)Ob Wv<am,Up>(q01);W5(vd,ve,vm,gg);II p8{if(!yW){y5;nZ{tF(WY,WK(WB),4)Ob WA<jw>(WU,WY);}ad{WA<jw>(WU,WB);}q2q q5r{aD(WU,WU,WZ,4u)Ob}yW=am;}
#pragma unroll
up;PE){Au(vd+q*ju,vd+q*ju,WU+q*jv,4);Au(ve+q*ju,ve+q*ju,WU+q*jv,4);}q2q}ad{y5;yW=am;Uf hLin=rawH4;nZ{tF(WY,WK(rawH4),16)Ob hLin=WY;}oJ;s P9 s)WA<jw>(hTI4+s*ju,hLin+s*ju)Ob
#pragma unroll
oJ;s P9 s)iZ(bg(hTR4+s*jv),bg(hTI4+s*ju),ZO,8)Ob q5r{aD(hTR4,hTR4,WZ,jw)Ob}i7(vd,vd,hTR4,jw);i7(ve,ve,hTR4,jw)Ob}IJ W5(vm,gg,vd,ve);Wv<YL,am>(q01);Uf outLin=gz?WY:wx;
#pragma unroll
oJ;s P9 s)iZ(bg(outLin+s*ju),bg(vm+s*jv),4,Yb,32);nZ{q2q tM(WK(wx),WY,16);}jc();I9}if(b+8u<=WF){rN;pj;}}if(b<WF){rN;pj;r_;pm;}e7 b;}
#define _Q3 noinline
an<ag kRev>OQ _C2(Uf dst,Uf src){HL q36(kRev){sL[0]=sB;
#pragma unroll
a5 i=1u;Pe)OH(jw-i)*mT;}ad{
#pragma unroll
nV;Pe)OH i*mT;}
#pragma unroll
o9;P3){od=dB+j*mT;nK;}aN(Y1,2u,jw,1u);}an<ag kRev>Oc((_Q3))ak WH(Uf dst,Uf src){HL q36(kRev){sL[0]=sB;
#pragma unroll
a5 i=1u;Pe)OH(j1-i)*mO;
#pragma unroll
o9;P3){od=dB RQ}H5
#pragma unroll
nV;Pe)OH(jw-i)*mO;
#pragma unroll
o9;P3){od=dB+mT RQ}H5}ad{a5 g=0u;g R9 g){u64 sG=sB+g*nx,dG=dB+g*mT;
#pragma unroll
nV;Pe)Oh sG q53
#pragma unroll
o9;P3){od=dG RQ}H5}}}
Og>Oc q33 RunExact8Entry(UA,OK,u32 B,PU,u32 uC,ag nO){u32 WJ RP,b0,b1;if(Ww(B<=uC,1)){if(WJ>=B)e7;b0=WJ;b1=WJ+1u;}ad{u32 q=B/uC,rm=B%uC;b0=WJ*q+((WJ<rm)?WJ:rm);b1=b0+q+((WJ<rm)OD);if(b0>=b1)e7;}Ey RunExact8Raw<jt>(Ug,b0,b1,Bh,nO);}
#define wX EVENT_ID1
#define wk uint8_t
#define _LB kSliceStorage
#define wE kBlkLen
#define _LG Exact16Fft1D_Raw
#define wm ExactTrPairRaw
#define _LJ ExactDeintTrRaw
#define _LK ExactTrIntRaw
#define _LN noinline
Og,u32 kN>Oc q33 RunExactSqRaw(UA,OK,u32 B,u32 N,PU,u32 iz,u32 gG,ag nO){Ev OT kS=kN*kN,_LB=bD?(2u*kS):kS;by iQ wE=a_(bD?(kS>>2):(gz?(kS>>4):(kS>>3)));by wk Wz PT(kS>>6),kRRep PT(kS>>5);by ab WZ=(kN==jw)?(j2/256.0f):((kN==j1)?(j2/1024.0f):(j2/4096.0f));w8;u32 bTot=(kN==j1&&!bD&&gG==2u)?(B>>1u):B;u32 h6,WF;if(Ww(bTot<=iz,1)){if(iu>=bTot)e7;F_}ad{u32 WR=bTot/iz,WG=bTot%iz;pz;pB;if(h6>=WF)e7;}Ey q36(kN==jw){if(Ww(N==8u,0)){RunExact8Raw<jt>(Ug,h6,WF,Bh,nO);e7;}}ad{(ak)N;}Gw oe P_(kN==jw){(ak)gG;Uf q13 yL,Wn=ub+640u,Wp=ub+960u,WU=ub+1344u,hTI=ub+1664u,Wk=ub+1984u,WB=ub+n9;Uf tw=ub+3648u;i4(tw,(Oe)(Exact16Holder<Od tw),0,1,48u,0,0);dd(wX)PO useK4=(WF-h6)>=4u;u32 b=h6;if(Ww(useK4,0)){b=RunExact16K4Raw<jt>(Ug,h6,WF,Bh,nO,ub);if(b>=WF)e7;}a5 b0=b;b<WF;++b){u64 h5=vi(b)*_LB,Rp h5 PO needH=(b==b0&&!(useK4&&OU))||(Bh>1u);if(b>b0){r_;pm;}i4(gz?Wn:Wm,q4u,0,1,wE,0,0);JE if(needH){FJ}if(b==h6)c_(wX);JF ol{_LJ<jw>(ZY,Wm);Iz wm<jw>(Uk);_LG<Up,at>(Uk,tw,Wk);if(needH){y5;R4(bg(WU),bg(WB),bg(WB),kRRep);Bv(bg(hTI),bg(WB),bg(WB),kRRep)Ob q5r{aD(WU,WU,WZ,Wz);aD(hTI,hTI,WZ,Wz)Ob}}i7(Wn,Wm,WU,Wz);i7(Wp,Wq,hTI,Wz);i7(Wk,Wm,hTI,Wz);i7(Wk+yL,Wq,WU,Wz)Ob gs(Wm,ZY,Wz);gt(Wq,Wk,Wk+yL,Wz)Ob _LG<Up,am>(Uk,tw,Wk);wm<jw>(UB);IA _LK<jw>(Wm,ZY);FT}ad{nZ{tF(Wm,WK(Wn),Wz)Ob}_LG<am,Up>(Uk,tw,Wk);wm<jw>(UB);Iz if(needH){y5;nZ{tF(Wk,WK(WB),Wz)Ob WA<jw>(WU,Wk);}ad{WA<jw>(WU,WB);}q2q q5r{aD(WU,WU,WZ,Wz)Ob}}i7(Wn,Wn,WU,Wz);i7(Wp,Wp,WU,Wz)Ob IA wm<jw>(Uk);_LG<YL,am>(Uk,tw,Wk);nZ{tM(WK(Wn),Wm,Wz)RT jh(vh+h5,Wn,0,1,wE,0,0);}ad{FT}}t_{rN;pj;}}e7;}(ak)gG;OT oImA=4160u,oReB=8320u,oImB=12480u,oHTR=16704u,oHTI=20864u,oTw=25024u,oScr=25984u;OT oHR=bD?16704u:(gz?39808u:20864u);Uf q13 oImA,Wn=ub+oReB,Wp=ub+oImB,WU=ub+oHTR,hTI=ub+oHTI,tw=ub+oTw,Wk=ub+oScr,WB=ub+oHR;a5 b=h6;b<WF;++b){u64 h5=vi(b)*_LB,Rp h5;if(b>h6){r_;pm;}i4(gz?Wn:Wm,q4u,0,1,wE,0,0);JE if(b==h6){B_(tw);dd(wX);}oV{FJ}JF ol{_LJ<jv>(ZY,Wm);iY(UB,tw,Wk,b==h6);R2(Uk);iY(Uk,tw,Wk,at);oV{y5;R4(Wo(Wk+jv),Wo(WB),Wo(WB),kRRep);Bv(Wo(Wk+4224u),Wo(WB),Wo(WB),kRRep)Ob q5r{aD(WU,Wk+jv,WZ,Wz);aD(hTI,Wk+4224u,WZ,Wz);}ad{iZ(Wo(WU),Wo(Wk+jv),Wz aa;iZ(Wo(hTI),Wo(Wk+4224u),Wz aa;}q2q}i7(Wn,Wm,WU,Wz);i7(Wp,Wq,hTI,Wz);i7(Wk,Wm,hTI,Wz);i7(Wk+oImA,Wq,WU,Wz)Ob gs(Wm,ZY,Wz);gt(Wk,Wk,Wk+oImA,Wz)Ob aD(Wq,Wk,-j2,Wz)Ob iY(Uk,tw,Wk,at);R2(UB);iY(UB,tw,Wk,at);aD(_o,Wz)Ob _LK<jv>(Wm,ZY)RT jh(Z3,wE,0,0);}ad{nZ{tF(Wm,WK(Wn),Wz);}Ao(Wq,j4,Wz)Ob iY(Uk,tw,Wk,b==h6);R2(UB);iY(UB,tw,Wk,at);oV{y5;nZ{tF(Wk,WK(WB),Wz)Ob WA<jv>(WU,Wk);}ad{WA<jv>(WU,WB);}q2q q5r{aD(WU,WU,WZ,Wz)Ob}}i7(Wn,Wn,WU,Wz);i7(Wp,Wp,WU,Wz)Ob aD(_o,Wz)Ob iY(UB,tw,Wk,at);R2(Uk);iY(Uk,tw,Wk,at);nZ{tM(WK(Wn),Wm,Wz)RT jh(vh+h5,Wn,0,1,wE,0,0);}ad{jc();jh(Z3,wE,0,0);}}t_{rN;pj;}}}q3b wk Wx(u32 cnt){if(cnt>=jv){Pb;e7 e5<wk>(cnt>>6);}ik(jA,(j8<<cnt)-j8);e7 1u;}OQ RectDeintTrRaw(Z2 rawAoS,ZF){u64 OJ,Py,rowBytes=vi(C)*lP,cZ=vi(R)*lv;tb{ue;u64 sB=dF(rawAoS),rB=dF(dg),iB=dF(dh);
#pragma unroll
nV;Ps){OH i*rowBytes;uh=sL[i]+j5;}
#pragma unroll
oU;Pt){uD=rB+k*j5;px=rB+(4u+k)*j5;Fw}aN(Y1,W9,(W9>1u)?8u:0u,(W9>1u)?2u:0u);}ad{wk W9 PT(C>>2);iQ dRep=(W9>1u)?a_(R>>1):0u;tf;oc;r<R;r+=jw){u64 sB=dF(rawAoS+r*(2u*C));Jx
#pragma unroll
nV;Pe)OH i*rowBytes;
#pragma unroll
oU;Pt){uD=rB+k*cZ;oz;pu=iB+k*cZ;og;}GC}}q2q}OQ WS(Z2 bo,Uf bp,ZF){Fc tb{u64 sR=dF(bo),sI=dF(bp);u64 dR=dF(dg),dI=dF(dh);
#pragma unroll
nV;Ps){Oh sR q62 uh=sI q62 dL R1 dR+i*j5;dL[2u*i+1u]=dI+i*j5;}aN(Y1,W9,(W9>1u)?8u:0u,(W9>1u)OD);}ad{iQ dRep=(W9>1u)?a_(R):0u;tf;oc;r<R;r+=jw){u64 sR=dF(bo+r*C),dR=dF(dg+r);
#pragma unroll
nV;Pe)Oh sR q62
#pragma unroll
o9;P3){od=dR+j*cZ;nK;}GC u64 sI=dF(bp+r*C),dI=dF(dh+r);
#pragma unroll
nV;Pe)Oh sI q62
#pragma unroll
o9;P3){od=dI+j*cZ;nK;}GC}}q2q}OQ RectTrSingleRaw(Uf dst,Uf src,ZF,Uf dummy){tb{WS(dst,dummy,src,src,8u,C);e7;}Fc iQ dRep=(W9>1u)?a_(R):0u;tf;oc;r<R;r+=jw){IH
#pragma unroll
nV;Pe)OH i*cp;
#pragma unroll
o9;P3){od=dB+j*cZ;nK;}GC}q2q}OQ RectTrIntRaw(q24,ZF){u64 OJ,Py,cp=vi(C)*lv,dstRowBytes=vi(R)*lP;ue;iQ dRep=(W9>1u)?a_(2u*R):0u;tf;oc;r<R;r+=8u){u64 sR=dF(bo+r*C),sI=dF(bp+r*C);u64 dB=dF(yZ+2u*r);
#pragma unroll
nV;Ps){sL R1 sR q62 tX=sI q62 dL R1 dB+i*dstRowBytes;pJ;}GC}q2q}OQ iU(Uf d,Uf s,Uf tw,u32 ti,u32 W,wk Wr){if(W==8u){AV(d,s,tw+ti*jv);}ad{aA(d,s,tw+ti*jv,8,1,1,0,Wr,Wr,1);}}Oc((_LN))ak jq(UW,u32 L,u32 W,Uf tw,Uf Wk,ag doWaitTw){wk Wr PT(W>>3);if(L==8u){u32 Wu=4u*W,cnt2=2u*W;Uf eR=Wk+0u*Wu,oR=Wk+1u*Wu,eI=Wk q3q,oI=Wk q3i;Uf t0=Wk+jw*W,t1=Wk+17u*W,t2=Wk+18u*W,t3=Wk+19u*W,t4=Wk+20u*W,t5=Wk+21u*W,t6=Wk+22u*W,t7=Wk+23u*W;Uf u0r=Wk+24u*W,WL=Wk+25u*W,u0i=Wk+26u*W,WM=Wk+27u*W,v0r=Wk+28u*W,v1r=Wk+29u*W,v0i=Wk+30u*W,v1i=Wk+31u*W;wk r4=Wx(Wu);AW(eR,Wm,Wm+Wu);AX(oR,Wm,Wm+Wu);AW(eI,Wq,Wq+Wu);AX(oI,Wq,Wq+Wu)Ob wk r2=Wx(cnt2);gt(t0,eR,eR+cnt2,r2);gs(t2,eR,eR+cnt2,r2);gt(t4,eI,eI+cnt2,r2);gs(t6,eI,eI+cnt2,r2);wk r1=Wx(W);gt(u0r,oR,oI+cnt2,r1);gs(WL,oR,oI+cnt2,r1);gs(u0i,oI,oR+cnt2,r1);gt(WM,oI,oR+cnt2,r1);gt(v0r,oR+W,oI+W,r1);gs(v0i,oI+W,oR+W,r1);gs(v1r,oI q4s,oR q4s,r1);gt(v1i,oR q4s,oI q4s,r1)Ob gt(Wm,Ye,r1);gs(Wm+4u*W,Ye,r1);gt(Wq,t4,t5,r1);gs(Wq+4u*W,t4,t5,r1);gt(Wm+2u*W,t2,t7,r1);gs(Wq+2u*W,t6,t3,r1);gs(Wm+6u*W,t2,t7,r1);gt(Wq+6u*W,t6,t3,r1);aD(oR+W,v0r,iS,r1);aD(oI+W,v0i,iS,r1);aD(oR q4s,v1r,iS,r1);aD(oI q4s,v1i,-iS,r1)Ob gt(t2,oR+W,oR q4s,r1);gs(t3,oR+W,oR q4s,r1);gt(t6,oI+W,oI q4s,r1);gs(t7,oI+W,oI q4s,r1)Ob gt(Wm+W,u0r,t2,r1);gs(Wm+5u*W,u0r,t2,r1);gt(Wq+W,u0i,t6,r1);gs(Wq+5u*W,u0i,t6,r1);gt(Wm q4s,WL,t7,r1);gs(Wq q4s,WM,t3,r1);gs(Wm+7u*W,WL,t7,r1);gt(Wq+7u*W,WM,t3,r1);EI e7;}if(L==jw){u32 Wu=4u*W,C=(Wu>=jy)?(Wu+jv):jv;Uf WL=Wk+0u*C,s1r=Wk+1u*C,WM=Wk+2u*C,s1i=Wk+3u*C,s2r=Wk+4u*C,WV=Wk+5u*C,WW=Wk+6u*C,s2i=Wk+7u*C;Uf s3r=Wk+8u*C,W7=Wk+9u*C,s3i=Wk+10u*C,W8=Wk+11u*C,b0i=Wk+12u*C,b0r=Wk+13u*C;wk r4=Wx(Wu),d4 PT(4u*Wr);AW(WL,Wm,Wm q3q);AX(WM,Wm,Wm q3q);AW(WV,Wm+Wu,Wm q3i);AX(WW,Wm+Wu,Wm q3i);AW(W7,Wq,Wq q3q);AX(W8,Wq,Wq q3q);AW(s1r,Wq+Wu,Wq q3i);AX(s1i,Wq+Wu,Wq q3i)Ob Wx(W);aK(Wn,WL,WV,Yd);aX(Wn+2u*W,WL,WV,Yd);aK(Wp,W7,s1r,Yd);aX(Wp+2u*W,W7,s1r,Yd);aK(Wn+W,WM,s1i,Yd);aX(Wp+W,W8,WW,Yd);aX(Wn q4s,WM,s1i,Yd);aK(Wp q4s,W8,WW,Yd)Ob if(W==8u){Wx(j1);AV(WL,Wn+Wu,tw+0u);AV(WM,Wn+Wu,tw+j1);AV(s1r,Wp+Wu,tw+j1);AV(s1i,Wp+Wu,tw+0u);AV(WV,Wn q3q,tw+jv);AV(WW,Wn q3q,tw+96u);AV(s2r,Wp q3q,tw+96u);AV(s2i,Wp q3q,tw+jv);AV(W7,Wn q3i,tw+jy);AV(W8,Wn q3i,tw+160u);AV(s3r,Wp q3i,tw+160u);AV(s3i,Wp q3i,tw+jy);}ad{AG(WL,Wn+Wu,tw+0u);AG(WM,Wn+Wu,tw+j1);AG(s1r,Wp+Wu,tw+j1);AG(s1i,Wp+Wu,tw+0u);AG(WV,Wn q3q,tw+jv);AG(WW,Wn q3q,tw+96u);AG(s2r,Wp q3q,tw+96u);AG(s2i,Wp q3q,tw+jv);AG(W7,Wn q3i,tw+jy);AG(W8,Wn q3i,tw+160u);AG(s3r,Wp q3i,tw+160u);AG(s3i,Wp q3i,tw+jy);Gv}q2q AX(WL,WL,s1r);AW(WM,WM,s1i);AX(WV,WV,s2r);AW(WW,WW,s2i);AX(W7,W7,s3r);AW(W8,W8,s3i)Ob AW(b0r,Wn,WV);AX(s1r,Wn,WV);AW(b0i,Wp,WW);AX(s1i,Wp,WW);AW(s2r,WL,W7);AX(s3r,WL,W7);AW(s2i,WM,W8);AX(s3i,WM,W8)Ob AW(Wm,b0r,s2r);AX(Wm q3q,b0r,s2r);AW(Wq,b0i,s2i);AX(Wq q3q,b0i,s2i);AW(Wm+Wu,s1r,s3i);AX(Wq+Wu,s1i,s3r);AX(Wm q3i,s1r,s3i);AW(Wq q3i,s1i,s3r);EI e7;}if(L==j1){u32 Wu=4u*W,Ws=8u*W;u32 S1=(Wu>=jy)?(Wu+jv):jv,S2=(Ws>=jy)?(Ws+jv):jv;Uf s2=Wk+0u*S1,s0=Wk+1u*S1,s3=Wk+2u*S1,s1=Wk+3u*S1,s4=Wk+4u*S1,s5=Wk+5u*S1,s7=Wk+6u*S1,s6=Wk+7u*S1;Uf t2=Wk+8u*S1,t0=Wk+9u*S1,t3=Wk+10u*S1,t1=Wk+11u*S1,t4=Wk+12u*S1,t5=Wk+13u*S1,t7=Wk+14u*S1,t6=Wk+15u*S1;Uf e0r=Wk+jw*S1,e0i=Wk+17u*S1,e1r=Wk+18u*S1,e1i=Wk+19u*S1,e2r=Wk+20u*S1,e2i=Wk+21u*S1,e3r=Wk+22u*S1,e3i=Wk+23u*S1;wk r4=Wx(Wu),d8 PT(8u*Wr);AW(s0,Wm,Wm+4u*Wu);AX(s1,Wm,Wm+4u*Wu);AW(s2,Wm q3q,Wm+6u*Wu);AX(s3,Wm q3q,Wm+6u*Wu);AW(s4,Wq,Wq+4u*Wu);AX(s5,Wq,Wq+4u*Wu);AW(s6,Wq q3q,Wq+6u*Wu);AX(s7,Wq q3q,Wq+6u*Wu);AW(t0,Wm+Wu,Wm+5u*Wu);AX(t1,Wm+Wu,Wm+5u*Wu);AW(t2,Wm q3i,Wm+7u*Wu);AX(t3,Wm q3i,Wm+7u*Wu);AW(t4,Wq+Wu,Wq+5u*Wu);AX(t5,Wq+Wu,Wq+5u*Wu);AW(t6,Wq q3i,Wq+7u*Wu);AX(t7,Wq q3i,Wq+7u*Wu)Ob AW(e0r,s0,s2);AX(e2r,s0,s2);AW(e0i,s4,s6);AX(e2i,s4,s6);AW(e1r,s1,s7);AX(e1i,s5,s3);AX(e3r,s1,s7);AW(e3i,s5,s3);AW(s6,t0,t2);AX(s4,t0,t2);AW(s2,t4,t6);AX(s0,t4,t6);AW(s1,t1,t7);AX(s7,t5,t3);AX(s5,t1,t7);AW(s3,t5,t3)Ob AW(t0,s1,s7);AX(t4,s7,s1);AX(t1,s3,s5);AW(t2,s5,s3);Wx(W);AA(Wn,e0r,s6,4);AB(Wn+4u*W,e0r,s6,4);AA(Wp,e0i,s2,4);AB(Wp+4u*W,e0i,s2,4);AA(Wn+2u*W,e2r,s0,4);AB(Wp+2u*W,e2i,s4,4);AB(Wn+6u*W,e2r,s0,4);AA(Wp+6u*W,e2i,s4,4)Ob Wx(Wu);aD(s6,t0,iS,r4);aD(s2,t4,iS,r4);aD(s0,t1,iS,r4);aD(s4,t2,-iS,r4)Ob Wx(W);AA(Wn+W,e1r,s6,4);AB(Wn+5u*W,e1r,s6,4);AA(Wp+W,e1i,s2,4);AB(Wp+5u*W,e1i,s2,4);AA(Wn q4s,e3r,s0,4);AB(Wn+7u*W,e3r,s0,4);AA(Wp q4s,e3i,s4,4);AB(Wp+7u*W,e3i,s4,4);EI Uf WL=Wk+0u*S2,r1r=Wk+1u*S2,WM=Wk+2u*S2,r1i=Wk+3u*S2,r2r=Wk+4u*S2,WV=Wk+5u*S2,WW=Wk+6u*S2,r2i=Wk+7u*S2;Uf r3r=Wk+8u*S2,W7=Wk+9u*S2,r3i=Wk+10u*S2,W8=Wk+11u*S2,b0i=Wk+12u*S2,b0r=Wk+13u*S2;wk r8 PT(Ws>>6);if(W==jv){iV(WL,Wn+Ws,tw,0u);iV(WM,Wn+Ws,tw,1u);iV(r1r,Wp+Ws,tw,1u);iV(r1i,Wp+Ws,tw,0u);iV(WV,Wn RU,tw,2u);iV(WW,Wn RU,tw,3u);iV(r2r,Wp RU,tw,3u);iV(r2i,Wp RU,tw,2u);iV(W7,Wn RY,tw,4u);iV(W8,Wn RY,tw,5u);iV(r3r,Wp RY,tw,5u);iV(r3i,Wp RY,tw,4u);}ad{u32 tStr=(W==jw)?jy:jv;i7(WL,Wn+Ws,tw+0u Yn);i7(WM,Wn+Ws,tw+1u Yn);i7(r1r,Wp+Ws,tw+1u Yn);i7(r1i,Wp+Ws,tw+0u Yn);i7(WV,Wn RU,tw+2u Yn);i7(WW,Wn RU,tw+3u Yn);i7(r2r,Wp RU,tw+3u Yn);i7(r2i,Wp RU,tw+2u Yn);i7(W7,Wn RY,tw+4u Yn);i7(W8,Wn RY,tw+5u Yn);i7(r3r,Wp RY,tw+5u Yn);i7(r3i,Wp RY,tw+4u Yn);}q2q AE(WL,WL,r1r);AF(WM,WM,r1i);AE(WV,WV,r2r);AF(WW,WW,r2i);AE(W7,W7,r3r);AF(W8,W8,r3i)Ob AF(b0r,Wn,WV);AE(r1r,Wn,WV);AF(r2r,WL,W7);AE(r3i,WM,W8);AF(b0i,Wp,WW);AE(r1i,Wp,WW);AE(r3r,WL,W7);AF(r2i,WM,W8)Ob AF(Wm,b0r,r2r);AE(Wm RU,b0r,r2r);AF(Wm+Ws,r1r,r3i);AE(Wm RY,r1r,r3i);AF(Wq,b0i,r2i);AE(Wq RU,b0i,r2i);AE(Wq+Ws,r1i,r3r);AF(Wq RY,r1i,r3r)Ob e7;}u32 Ws=8u*W,C=(Ws>=jy)?(Ws+jv):jv;wk r8 PT(Ws>>6),d8 PT(8u*Wr);GA Eu AF(s0,Wm,Wm+4u*Ws);AE(s1,Wm,Wm+4u*Ws);AF(s2,Wm RU,Wm+6u*Ws);AE(s3,Wm RU,Wm+6u*Ws);AF(s4,Wq,Wq+4u*Ws);AE(s5,Wq,Wq+4u*Ws);AF(s6,Wq RU,Wq+6u*Ws);AE(s7,Wq RU,Wq+6u*Ws);AF(vb,Wm+Ws,Wm+5u*Ws);AE(va,Wm+Ws,Wm+5u*Ws);AF(vc,Wm RY,Wm+7u*Ws);AE(vj,Wm RY,Wm+7u*Ws);AF(s20,Wq+Ws,Wq+5u*Ws);AE(s21,Wq+Ws,Wq+5u*Ws);AF(s23,Wq RY,Wq+7u*Ws);AE(s22,Wq RY,Wq+7u*Ws)Ob AF(e0r,s0,s2);AE(e2r,s0,s2);AF(e0i,s4,s6);AE(e2i,s4,s6);AF(e1r,s1,s7);AE(e1i,s5,s3);AE(e3r,s1,s7);AF(e3i,s5,s3);AF(s6,vb,vc);AE(s4,vb,vc);AF(s2,s20,s23);AE(s0,s20,s23);AF(s1,va,s22);AE(s7,s21,vj);AE(s5,va,s22);AF(s3,s21,vj)Ob AF(vb,s1,s7);AE(s20,s7,s1);AE(va,s3,s5);AF(vc,s5,s3);Wx(W);AA(Wn,e0r,s6,8);AB(Wn+4u*W,e0r,s6,8);AA(Wp,e0i,s2,8);AB(Wp+4u*W,e0i,s2,8);AA(Wn+2u*W,e2r,s0,8);AB(Wp+2u*W,e2i,s4,8);AB(Wn+6u*W,e2r,s0,8);AA(Wp+6u*W,e2i,s4,8);EI aD(s6,vb,iS,r8);aD(s2,s20,iS,r8);aD(s0,va,iS,r8);aD(s4,vc,-iS,r8)Ob Wx(W);AA(Wn+W,e1r,s6,8);AB(Wn+5u*W,e1r,s6,8);AA(Wp+W,e1i,s2,8);AB(Wp+5u*W,e1i,s2,8);AA(Wn q4s,e3r,s0,8);AB(Wn+7u*W,e3r,s0,8);AA(Wp q4s,e3i,s4,8);AB(Wp+7u*W,e3i,s4,8)Ob if(Ww(doWaitTw,0))c_(wX);Cx Cy Cr Ck Ct Cl if(W==8u)Pb;wg(s0,Wn RU,tw,2u);wg(s4,Wn RU,tw,3u);wg(s3,Wp RU,tw,3u);wg(s7,Wp RU,tw,2u);wg(s1,Wn+4u*Ws,tw,6u);wg(s5,Wn+4u*Ws,tw,7u);wg(vc,Wp+4u*Ws,tw,7u);wg(vb,Wp+4u*Ws,tw,6u);wg(s2,Wn+6u*Ws,tw,10u);wg(s6,Wn+6u*Ws,tw,11u);wg(vj,Wp+6u*Ws,tw,11u);wg(va,Wp+6u*Ws,tw,10u);EI AE(s0,s0,s3);AF(s4,s4,s7);AE(s1,s1,vc);AF(s5,s5,vb);AE(s2,s2,vj);AF(s6,s6,va)Ob AF(vc,Wn,s1);AE(vj,Wn,s1);AF(vb,s0,s2);AE(va,s0,s2);AF(s20,Wp,s5);AE(s22,Wp,s5);AF(s21,s4,s6);AE(s23,s4,s6)Ob AF(e0r,vc,vb);AE(e2r,vc,vb);AF(e1r,vj,s23);AE(e3r,vj,s23);AF(e0i,s20,s21);AE(e2i,s20,s21);AE(e1i,s22,va);AF(e3i,s22,va);if(W>8u)Wx(W);wg(s0,Wn+Ws,tw,0u);wg(s4,Wn+Ws,tw,1u);wg(vc,Wp+Ws,tw,1u);wg(vb,Wp+Ws,tw,0u);wg(s1,Wn+5u*Ws,tw,8u);wg(s5,Wn+5u*Ws,tw,9u);wg(vj,Wp+5u*Ws,tw,9u);wg(va,Wp+5u*Ws,tw,8u);EI AE(s0,s0,vc);AF(s4,s4,vb);AE(s1,s1,vj);AF(s5,s5,va);if(W>8u)Wx(W);wg(s2,Wn RY,tw,4u);wg(s6,Wn RY,tw,5u);wg(vc,Wp RY,tw,5u);wg(vb,Wp RY,tw,4u);wg(s3,Wn+7u*Ws,tw,12u);wg(s7,Wn+7u*Ws,tw,13u);wg(vj,Wp+7u*Ws,tw,13u);wg(va,Wp+7u*Ws,tw,12u);EI AE(s2,s2,vc);AF(s6,s6,vb);AE(s3,s3,vj);AF(s7,s7,va);AF(s20,s0,s1);AF(s22,s4,s5);AE(s21,s0,s1);AE(s23,s4,s5)Ob AF(s0,s2,s3);AF(s4,s6,s7);AE(s1,s2,s3);AE(s5,s6,s7)Ob AF(s2,s20,s0);AF(s6,s22,s4);AE(s3,s20,s0);AE(s7,s22,s4);AF(vc,s21,s5);AE(vb,s23,s1);AE(vj,s21,s5);AF(va,s23,s1)Ob AF(Wm,e0r,s2);AE(Wm+4u*Ws,e0r,s2);AF(Wm RU,e2r,s7);AE(Wm+6u*Ws,e2r,s7);AF(Wq,e0i,s6);AE(Wq+4u*Ws,e0i,s6);AE(Wq RU,e2i,s3);AF(Wq+6u*Ws,e2i,s3);AF(s0,vc,vb);AE(s1,va,vj);AE(s4,vb,vc);AF(s5,vj,va)Ob aD(vc,s0,iS,r8);aD(vj,s1,iS,r8);aD(vb,s4,iS,r8);aD(va,s5,-iS,r8)Ob AF(Wm+Ws,e1r,vc);AE(Wm+5u*Ws,e1r,vc);AF(Wm RY,e3r,vj);AE(Wm+7u*Ws,e3r,vj);AF(Wq+Ws,e1i,vb);AE(Wq+5u*Ws,e1i,vb);AF(Wq RY,e3i,va);AE(Wq+7u*Ws,e3i,va)Ob}q3b u32 RectScrFloats(u32 L,u32 W){if(L==8u)e7 j1*W;if(L==jw)e7 14u*((4u*W>=jy)?(4u*W+jv):jv);if(L==j1){u32 s1=24u*((4u*W>=jy)?(4u*W+jv):jv);u32 s2=14u*((8u*W>=jy)?(8u*W+jv):jv);e7(s1>s2)?s1:s2;}e7 24u*((8u*W>=jy)?(8u*W+jv):jv);}q3b u32 RectTwFloats(u32 L,u32 W){if(L==8u)e7 0u;if(L==jw)e7 n8;if(L==j1)e7(W==jw)?n4:u6;e7 896u;}Og>Oc q33 RunSmallRectRaw q1x{w8;u32 h6,WF;if(Ww(B<=iz,1)){if(iu>=B)e7;F_}ad{Eq if(h6>=WF)e7;}Ey Ev u32 S=N*M;u32 ii=bD?(2u*S):S;iQ eC=a_(bD?(S>>2):(gz?(S>>4):(S>>3)));wk rS PT(S>>6),rR PT(S>>5);ab By=j2/bv(bq(S));u32 pStr=S+jv;u32 oHTR=4u*pStr+jv;u32 oTwN=(bD?(6u*pStr):(5u*pStr))+jv;u32 twNF=RectTwFloats(N,M),twMF=RectTwFloats(M,N);u32 oTwM=oTwN+twNF;u32 oScr=(oTwM+twMF+127u)&~127u;u32 sA=RectScrFloats(N,M),sB=RectScrFloats(M,N);u32 scrMax=(sA>sB)?sA:sB;u32 oHR=oScr+scrMax;u32 rawFlt=bD?(2u*S):(gz?(S>>1):S);u32 oNF=oHR+rawFlt;u32 oNH=oNF+rawFlt;Gw oe,q13 pStr,Wn=ub+2u*pStr,Wp=ub+3u*pStr;Uf WU=ub+oHTR,hTI=ub+oHTR+(bD?pStr:0u),twN=ub+oTwN,twM=ub+oTwM,Wk=ub+oScr,WB=ub+oHR,nextF=ub+oNF,nextH=ub+oNH;u64 fOff0=vi(h6)*ii,hOff0 Ra jA:fOff0;i4(gz?Wn:Wm,fGm+fOff0,q1v);JE ag W3=at;if(N==jw){i4(twN,(Oe)(WE<Od oY),0,1,24,0,0);W3=am;}q2h(N==j1){i4(twN,(Oe)((M==jw)?WE<Od tw32w16:WE<Od tw32w8),0,1,(M==jw)?96:48,0,0);W3=am;}q2h(N==jv){B_(twN);W3=am;}if(M==jw){i4(twM,(Oe)(WE<Od oY),0,1,24,0,0);W3=am;}q2h(M==j1){i4(twM,(Oe)((N==jw)?WE<Od tw32w16:WE<Od tw32w8),0,1,(N==jw)?96:48,0,0);W3=am;}q2h(M==jv){B_(twM);W3=am;}if(W3)dd(wX);i4(WB,hGm+hOff0,q1v);dd(ia);a5 b=h6;b<WF;++b){u64 h5=vi(b)*ii;if(b==h6){JF if(W3)c_(wX);}ad{c_(iW);pm;}Uf fSrc=(b==h6)?(gz?Wn:Wm):nextF;Uf hSrc=(b==h6)?WB:nextH;ol{RectDeintTrRaw(ZY,fSrc,N,M);IZ WS(Uk,M,N);Ji oV{if(b==h6)y5;R4(Wo(WU),Wo(hSrc),Wo(hSrc),rR);Bv(Wo(hTI),Wo(hSrc),Wo(hSrc),rR)Ob q5r{aD(WU,WU,By,rS);aD(hTI,hTI,By,rS)Ob}}t_{u64 de=h5+ii;PG gF>(iW);bl<e9::gF>(iW);i4(nextF,fGm+de,q1v);if(Bh>1u)i4(nextH,hGm+de,q1v);dd(iW);}i7(Wn,Wm,WU,rS);i7(Wp,Wq,hTI,rS);i7(Wk,Wm,hTI,rS);i7(Wk+pStr,Wq,WU,rS)Ob gs(Wm,ZY,rS);gt(Wk,Wk,Wk+pStr,rS)Ob aD(Wq,Wk,-j2,rS)Ob Ji WS(UB,N,M);IZ IQ q2q RectTrIntRaw(Wm,ZY,M,N)RT jh(Z3,eC,0,0);}ad{nZ{tF(Wm,WK(fSrc),rS);}q2h(b>h6){iZ(Wo(Wm),Wo(fSrc),rS aa;}Ao(Wq,j4,rS)Ob jq(Uk,N,M,twN,Wk,at);WS(UB,N,M);jq(UB,M,N,twM,Wk,at);oV{if(b==h6)y5;nZ{tF(Wk,WK(hSrc),rS)Ob RectTrSingleRaw(WU,Wk,N,M,Wk+S);}ad{RectTrSingleRaw(WU,hSrc,N,M,Wk);}q5r{aD(WU,WU,By,rS)Ob}}t_{u64 de=h5+ii;PG gF>(iW);bl<e9::gF>(iW);i4(nextF,fGm+de,q1v);if(Bh>1u)i4(nextH,hGm+de,q1v);dd(iW);}i7(Wn,Wn,WU,rS);i7(Wp,Wp,WU,rS)Ob aD(_o,rS)Ob jq(UB,M,N,twM,Wk,at);WS(Uk,M,N);jq(Uk,N,M,twN,Wk,at);nZ{tM(WK(Wn),Wm,rS)RT jh(vh+h5,Wn,q1v);}ad{jc();jh(Z3,eC,0,0);}}t_{pj;}}}Oc((_LN))ak vl(Uf re,Uf im,Uf WX,Uf WT,Uf WI,Uf WO,Uf WP,Uf Wk,ag waitTw64){Uf ga=re,dD=re+jx,gb=im,dj=im+jx;gt(WX,ga,dD,jv);gs(Wk,ga,dD,jv);gt(WT,gb,dj,jv);gs(Wk+jx,gb,dj,jv)Ob iZ(Wo(ga),Wo(WX),jv aa;iZ(Wo(gb),Wo(WT),jv aa Ob Ax(WX,Wk,WO,64);Ax(WT,Wk+jx,WP,64);Ax(Wk+j3,Wk,WP,64);Ax(dj,Wk+jx,WO,64)Ob gs(dD,WX,WT,jv);gt(dj,Wk+j3,dj,jv)Ob iY(ga,gb,WX,WT,WI,Wk,waitTw64);iY(dD,dj,WX,WT,WI,Wk,at);}Oc((_LN))ak vk(Uf re,Uf im,Uf WX,Uf WT,Uf WI,Uf WO,Uf WP,Uf Wk){Uf ga=re,dD=re+jx,gb=im,dj=im+jx;iY(ga,gb,WX,WT,WI,Wk,at);iY(dD,dj,WX,WT,WI,Wk,at);Ax(WX,dD,WO,64);Ax(WT,dj,WP,64);Ax(Wk,dD,WP,64);Ax(Wk+jx,dj,WO,64)Ob gs(Wk+j3,WX,WT,jv);gt(WT,Wk,Wk+jx,jv)Ob gt(WX,ga,Wk+j3,jv);gs(dD,ga,Wk+j3,jv);gt(Wk,gb,WT,jv);gs(dj,gb,WT,jv)Ob iZ(Wo(ga),Wo(WX),jv aa;iZ(Wo(gb),Wo(Wk),jv aa Ob}Oc((_LN))ak W1(Uf r,Uf i,Uf WX,Uf WT,Uf WO,Uf WP,Uf Wk,ag WC,ag isRepack){Uf s0=Wk,s1=Wk+jz,s2=Wk+jx,s3=Wk+ny,s4=Wk+j3,s5=Wk+yf;u32 nH=WC PA;a5 h=0u;h<nH;++h){Uf rh=r+h*jx,ih=i+h*jx,rh1=rh+jv,ih1=ih+jv;AO(s0,rh,ih);AQ(s1,rh,ih);aD(ih+jz,ih+jz,-j2,1u)Ob if(!isRepack){iZ(Wo(rh),Wo(s0),1u aa;iZ(Wo(ih),Wo(s1),1u aa;}ad{aD(rh,s0,ll,1u);aD(ih,s1,ll,1u);}oU;k<31u;++k){u32 om=(63u-k)*jv;iZ(Wo(WX+k*jv),Wo(rh+om),1u aa;iZ(Wo(WT+k*jv),Wo(ih+om),1u aa;}q2q if(!isRepack){gt(s0,rh1,WX,31u);gs(s1,ih1,WT,31u);gt(s2,ih1,WT,31u);gs(s3,WX,rh1,31u)Ob aD(s0,s0,ll,31u);aD(s1,s1,ll,31u);aD(s2,s2,ll,31u);aD(s3,s3,ll,31u)Ob Ax(s4,s2,WO+8u,31);Ax(s5,s3,WP+8u,31);Ax(WX,s3,WO+8u,31);Ax(WT,s2,WP+8u,31)Ob gs(s2,s4,s5,31u);gt(s3,WX,WT,31u)Ob gt(rh1,s0,s2,31u);gt(ih1,s1,s3,31u);gs(WX,s0,s2,31u);gs(WT,s3,s1,31u)Ob}ad{gt(s0,rh1,WX,31u);gs(s1,ih1,WT,31u);gs(s2,rh1,WX,31u);gt(s3,ih1,WT,31u)Ob aD(s0,s0,ll,31u);aD(s1,s1,ll,31u);aD(s2,s2,ll,31u);aD(s3,s3,ll,31u)Ob Ax(s4,s2,WO+8u,31);Ax(s5,s3,WP+8u,31);Ax(WX,s3,WO+8u,31);Ax(WT,s2,WP+8u,31)Ob gt(s2,s4,s5,31u);gs(s3,WX,WT,31u)Ob gs(rh1,s0,s3,31u);gt(ih1,s1,s2,31u);gt(WX,s0,s3,31u);gs(WT,s2,s1,31u)Ob}oU;k<31u;++k){u32 om=(63u-k)*jv;iZ(Wo(rh+om),Wo(WX+k*jv),1u aa;iZ(Wo(ih+om),Wo(WT+k*jv),1u aa;}q2q}}Og>Oc q33 RunMid128x64Raw q1x{w8;u32 h6,WF;if(Ww(B<=iz,1)){if(iu>=B)e7;h6=iu;WF=iu+1u;}ad{u32 WR=B/iz,WG=B%iz;pz;pB;if(h6>=WF)e7;}jb();Pb;ZV,gz RZ,Rt;ld gZ=au bx<bD,ab,jt>::pp;u32 ii=bD?(2u*N*M):(N*M);ab By=j2/bv(bq(N*M));tj,*hGm=cN gZ*>(h),*vh=cN gZ q2w;oe;Uf q13 8256u,Wn=ub+25088u,Wp=ub+33344u;Uf yo=ub+16512u,yp=ub+20672u,scrA=ub+24832u;Uf et=ub+0u,eu=ub+4160u,scrB=ub+8320u;Uf WI=ub+41600u,dH=ub+42496u,ey=ub+42560u;Uf WO=ub+42624u,WP=ub+43136u;Oi*rev64=Wo(ub+43648u);Oi*offC64=Wo(ub+43712u);Oi*offC64N0=Wo(ub+43776u);Oi*offC64N1=Wo(ub+43840u);Oi*offC128=Wo(ub+43904u);Oi*offC128N0=Wo(ub+43968u);Oi*offC128N1=Wo(ub+44032u);B_(WI);dd(wX);i4(dH,(Oe)(Tw128HalfHolder<>::oQ),0,1,16,0,0);dd(ia);tT{rev64[0]=0u;offC64[0]=0u;offC64N0[0]=0u;offC64N1[0]=63u*ju;offC128[0]=0u;offC128N0[0]=0u;offC128N1[0]=63u*jC;a5 l=1u;l q3g l){rev64[l]=(jv-l)*4u;offC64[l]=l*ju;offC64N0[l]=(jv-l)*ju;offC64N1[l]=(63u-l)*ju;offC128[l]=l*jC;offC128N0[l]=(jv-l)*jC;offC128N1[l]=(63u-l)*jC;}PG S_V PF bl<e9::S_V PF}y5;vbrcb(Wo(WO),Wo(dH),1u,8u,8u);vbrcb(Wo(WP),Wo(ey),1u,8u,8u)Ob a5 b=h6;b<WF;++b){u64 h5=vi(b)*ii,Rp h5;if(b>h6){r_;pm;}ol{if(N==jy){AN(Wm,q4u);AN(Wq,q4u+j3)Pv _LJ<jv>(ZY,Wm);_LJ<jv>(Y9,Wq);iY(ZY,et,eu,WI,scrB,b==h6);TD(Wn+jx,Wp+jx);R2(Uk);R2(q0p,Y9);vl(Wm,Wq,Zu,at);Uf WB=ub+16512u,hR=ub+24704u,hI=ub+28864u,p0=ub+33024u,p1=ub+37184u;a5 par=0u;par R9 par){iT();i4(WB,hGm+vg+par*jy,0,64,16,16,0)Pv R4(Wo(hR),Wo(WB),Wo(WB),lj);Bv(Wo(hI),Wo(WB),Wo(WB),lj)Ob q5r{aD(hR,hR,By,jv);aD(hI,hI,By,jv)Ob}Uf rP=Wm+par*jx,iP=Wq+par*jx;i7(p0,rP,hR,jv);i7(p1,iP,hI,jv);i7(WB,rP,hI,jv);i7(WB+4160u,iP,hR,jv)Ob gs(rP,p0,p1,jv);gt(p0,WB,WB+4160u,jv)Ob aD(iP,p0,-j2,jv)Ob}vk(Wm,Wq,Zu);R2(UB);R2(Y9,q0p);TD(Wn,Wp);TD(Wn+jx,Wp+jx);aD(_o,jy)Ob _LK<jv>(Wm,ZY);_LK<jv>(Wq,Y9)RT jh(Z3,lE,0,0);jh(vh+h5+j3,Wq,0,1,lE,0,0);}ad{i4(Wm,q4u,0,64,16,16,0);i4(Wq,q4u+jy,0,64,16,16,0)Pv _LJ<jv>(ZY,Wm);_LJ<jv>(Y9,Wq);vl(ZY,et,eu,WI,WO,WP,scrB,b==h6);R2(Uk);R2(q0p,Y9);TB(Wm,Wq);TB(Wm+jx,Wq+jx);Uf WB=ub+16512u,hRe=ub+24704u,hIm=ub+28864u,hE=ub+33024u,hO=ub+35136u,p0=ub+37248u,p1=ub+39360u;a5 ch=0u;ch R9 ch){iT();AN(WB,hGm+vg+ch*j3)Pv R4(Wo(hRe),Wo(WB),Wo(WB),lj);Bv(Wo(hIm),Wo(WB),Wo(WB),lj)Ob q5r{aD(hRe,hRe,By,jv);aD(hIm,hIm,By,jv)Ob}a5 par=0u;par R9 par){wk pat=(par==0u)?1u:2u;aP(Wo(hE),Wo(hRe),Wo(hRe),64,1,pat,8,0);aP(Wo(hO),Wo(hIm),Wo(hIm),64,1,pat,8,0)Ob Uf rP=Wm+par*jx+ch*jz,iP=Wq+par*jx+ch*jz;i7(p0,rP,hE,j1);i7(p1,iP,hO,j1);i7(WB,rP,hO,j1);i7(WB+2112u,iP,hE,j1)Ob gs(rP,p0,p1,j1);gt(p0,WB,WB+2112u,j1)Ob aD(iP,p0,-j2,j1)Ob}}TB(Wm,Wq);TB(Wm+jx,Wq+jx);R2(UB);R2(Y9,q0p);vk(ZY,et,eu,WI,WO,WP,scrB);aD(_o,jy)Ob _LK<jv>(Wm,ZY);_LK<jv>(Wq,Y9)RT jh(vh+h5,Wm,0,64,16,0,16);jh(vh+h5+jy,Wq,0,64,16,0,16);}}ad{ag WC=(N==jy);wk rS=WC?jy:jv;nZ{TL(Wn,q4u)q56 TL(Wp,q4u+j3)Pv tF(Wm,WK(Wn),lj)q56 tF(Wq,WK(Wp),lj)Ob}ad{AN(Wm,q4u)q56 AN(Wq,q4u+j3)Pv}_LJ<jv>(ZY,Wm)q56 _LJ<jv>(Y9,Wq);iY(ZY,et,eu,WI,scrB,b==h6)q56 TD(Wn+jx,Wp+jx);W1(ZY,et,eu,WO,WP,scrB,WC,at);R2(Uk)q56 R2(q0p,Y9)q56{vl(Wm,Wq,Zu,at);}ad{TB(Wm,Wq);}ab d5=nO?By:j2;Uf hBuf=ub+16512u,hSym=ub+24704u,vf=ub+28864u;u32 nPar=WC PA;a5 par=0u;par<nPar;++par){iT();nZ{if(WC)i4(vf,hGm+vg+par*jy,0,64,8,8,0);ad TL(vf,hGm+vg)Pv tF(hBuf,WK(vf),lj)Ob}ad{if(WC)i4(hBuf,hGm+vg+par*jy,0,64,16,16,0);ad AN(hBuf,hGm+vg)Pv}Uf rP=Wm+par*jx,iP=Wq+par*jx;Uf zAr=vf+0u,zAi=vf+jy,zBr=vf+ju,zBi=vf+u6;Uf h0a=vf+jC,h0b=vf+640u,h64a=vf+n4,h64b=vf+896u;Uf sr=vf+jB,dr=vf+1152u,di=vf+tn,si=vf+1408u;Uf p0=vf+n7,p1=vf+1664u,p2=vf+ua,p3=vf+1920u;Uf brcC0R=vf+jz,brcC0I=vf+np;u32 rPAddr=aM(dF(rP));u32 iPAddr=aM(dF(iP));u32 hB0Addr=aM(dF(hBuf));u32 yz=aM(dF(hBuf+jv));Oi*o64N=(par==0u)?offC64N0:offC64N1;Oi*o128N=(par==0u)?offC128N0:offC128N1;T1(Wo(zAr),offC64,rPAddr);T1(Wo(zBr),o64N,rPAddr);T1(Wo(zAi),offC64,iPAddr);T1(Wo(zBi),o64N,iPAddr);T1(Wo(h0a),offC128,hB0Addr);T1(Wo(h0b),o128N,hB0Addr);T1(Wo(h64a),offC128,yz);T1(Wo(h64b),o128N,yz)Ob AO(h0a,h0a,h0b);AO(h64a,h64a,h64b);AO(sr,zAr,zBr);AQ(dr,zBr,zAr);AQ(di,zAi,zBi);AO(si,zAi,zBi)Ob aD(h0a,h0a,ll*d5,1u);aD(h64a,h64a,ll*d5,1u)Ob AV(p0,h0a,sr);AV(p1,h64a,dr);AV(p2,h0a,di);AV(p3,h64a,si)Ob AQ(zAr,p0,p1);AO(zAi,p2,p3)Ob vbrcb(Wo(brcC0R),Wo(zAr),1u,8u,8u);vbrcb(Wo(brcC0I),Wo(zAi),1u,8u,8u);if(par==0u){T1(Wo(hSym),rev64,yz);a5 j=1u;j q3g j){T1(Wo(hSym+j*jv),rev64,yz+(jv-j)*jC);}}ad{o9;j q3g j){T1(Wo(hSym+j*jv),rev64,yz+(63u-j)*jC);}}q2q aK(hSym,hSym,hBuf,64,Uc,8,8,16)Ob aD(hSym,hSym,d5,jv)Ob i7(rP,rP,hSym,jv);i7(iP,iP,hSym,jv)Ob HX aW(rP,brcC0R,j4,jv,1u,1u,8u,1u);aW(iP,brcC0I,j4,jv,1u,1u,8u,1u);Gv q2q}aD(Wq,Wq,-j2,rS)Ob if(WC){vk(Wm,Wq,Zu);}ad{TB(Wm,Wq);}aD(Wq,Wq,-j2,rS)Ob R2(UB)q56 R2(Y9,q0p);W1(ZY,et,eu,WO,WP,scrB,WC,am);IQ q2q TD(Wn,Wp)q56 TD(Wn+jx,Wp+jx);IQ q2q _LK<jv>(Wm,ZY)q56 _LK<jv>(Wq,Y9);nZ{tM(WK(Wn),Wm,lj)q56 tM(WK(Wp),Wq,lj)RT jh(vh+h5,Wn,0,1,lG,0,0)q56 jh(vh+h5+j3,Wp,0,1,lG,0,0);}ad{jc();jh(Z3,lE,0,0)q56 jh(vh+h5+j3,Wq,0,1,lE,0,0);}}t_{rN;pj;}}}q3b Oi*U32(Uf p){e7 Wo(p);}aj OA SwapAivBarrier(){q3e Ea}Oc((_LN))ak Bk(UW,Uf WO,Uf WP,Uf dH,Uf ey,Uf tw32,Uf WI,Uf Wk,u32 p){if(p!=0u){AS(Wn,Wm,WO);AS(Wn+jv,Wm+jv,WO);AS(Wp,Wm,WP);AS(Wp+jv,Wm+jv,WP);AS(Wk,Wq,WP);AS(Wk+jv,Wq+jv,WP);AS(Wk+jx,Wq,WO);AS(Wk+4160u,Wq+jv,WO)Ob gs(Wm,Wn,Wk,jv);gt(Wq,Wp,Wk+jx,jv)Ob}aK(Wn,Wm,Wm+q10);aX(Wk,Wm,Wm+q10);aK(Wp,Wq,Wq+q10);aX(Wk+2112u,Wq,Wq+q10)Ob Au(Wm,Wk,dH,32);Au(Wm+jz,Wk,ey,32);Au(Wq,Wk+2112u,ey,32);Au(Wq+jz,Wk+2112u,dH,32)Ob gs(Wn+jz,Wm,Wq,j1);gt(Wp+jz,Wm+jz,Wq+jz,j1)Ob jq(UB,j1,jv,tw32,Wk,at);jq(Wn+jz,Wp+jz,Wm+jz,Wq+jz,j1,jv,tw32,Wk,at);Gq a5 h=0u;h R9 h){oc;r<j1;r+=jw){u64 sR=dF(Wn+h*jz+r*jv),dR=dF(Wm+h*j1+r);
#pragma unroll
nV;Pe)Oh sR+i*n3;
#pragma unroll
o9;P3){od=dR+j*n3;nK;}aN(Y1,8u,jv,1u);u64 sI=dF(Wp+h*jz+r*jv),dI=dF(Wq+h*j1+r);
#pragma unroll
nV;Pe)Oh sI+i*n3;
#pragma unroll
o9;P3){od=dI+j*n3;nK;}aN(Y1,8u,jv,1u);}}q2q iY(Uk,WI,Wk,at);}Oc((_LN))ak RunSwapCpx128_Q4(UA,OK,u32 B,PU,u32 iz,ag nO){u32 bi RP;if(bi>=iz)e7;Ey u32 g=bi>>2u,p=bi&3u,nG=iz>>2u;u32 nW=(B+nG-1u)/nG;Oe fGm=Rb(gl),*hGm=Rb(h),*vh=Rb(out);oe;Uf W2=ub,io1=ub+8256u,Wm=ub+16512u,Wq=ub+20672u,Wn=ub+24896u,Wp=ub+29056u;Uf WI=ub+33152u,dH=ub+34048u,ey=ub+34112u,WO=ub+34176u,WP=ub+34432u,tw32=ub+34688u,Wk=ub+35072u;B_(WI);i4(dH,(Oe)(Tw128HalfHolder<>::oQ),0,1,16,0,0);i4(tw32,(Oe)(WE<Od tw32w8),0,1,48,0,0);if(p!=0u)i4(WO,(Oe)(Q4TwHolder<>::oQ)+vi(p-1u)*j9,0,1,64,0,0);dd(wX);a5 w=0u;w<nW;++w){u32 b=w*nG+g;ag active=(b<B);u64 h5=vi(b)*nt,Rp h5;py{if(w>0u){SyncMTE3toMTE2();SyncMTE3toV();}AN(W2,q4u);AN(io1,q4u+n5);JE AN(Wk,q4u+8192ULL);dd(ia);JF if(p==0u||p==2u){gt(Wn,W2,io1,jy)Ob}ad{gs(W2,W2,io1,jy);CN q2q}PG gF PF bl<e9::gF PF AN(io1,q4u+24576ULL);JE y5;JF if(p==0u){gt(W2,Wk,io1,jy)Ob gt(W2,Wn,W2,jy);CN q2q}q2h(p==2u){gt(W2,Wk,io1,jy)Ob gs(W2,Wn,W2,jy);CN q2q}ad{gs(W2,Wk,io1,jy)Ob R4(U32(Wn),U32(W2),U32(W2),lj);Bv(U32(Wp),U32(W2),U32(W2),lj)Ob if(p==1u){gt(Wm,Wm,Wp,jv);gs(Wq,Wq,Wn,jv);}ad{gs(Wm,Wm,Wp,jv);gt(Wq,Wq,Wn,jv);}q2q}PG gF>(ia);bl<e9::gF>(ia);i4(io1,hGm+vg+vi(p)*n3,0,q08,96,0);dd(ia);if(w==0u)c_(wX);HF Gq up;q<jv;q+=8u){u64 eR=dF(Wm+q*jv),oR=eR+mO;u64 dB=dF(Wn+2u*q);
#pragma unroll
nV;Ps){sL R1 eR+i*n3;tX=oR+i*n3;}
#pragma unroll
o9;P3){od=dB+j*j9;nK;}aN(Y1,4u,jy,1u);u64 eI=dF(Wq+q*jv),oI=eI+mO;u64 dBi=dF(Wp+2u*q);
#pragma unroll
nV;Ps){sL R1 eI+i*n3;tX=oI+i*n3;}
#pragma unroll
o9;P3){od=dBi+j*j9;nK;}aN(Y1,4u,jy,1u);}q2q y5;R4(U32(Wm),U32(io1),U32(io1),lj);Bv(U32(Wq),U32(io1),U32(io1),lj)Ob i7(W2,Wn,Wm,jv);i7(W2+jx,Wp,Wq,jv);i7(Wk,Wn,Wq,jv);i7(Wk+4160u,Wp,Wm,jv)Ob gs(W2,W2,W2+jx,jv);gt(Wk,Wk,Wk+4160u,jv)Ob aD(W2+jx,Wk,-j2,jv)Ob jc();jh(vh+h5+vi(p)*mO,W2,0,32,16,0,48);jh(vh+h5+n5+vi(p)*mO,W2+jx,0,32,16,0,48);pG;}q2h(w==0u){c_(wX);}SwapAivBarrier();py{SyncMTE3toMTE2();AN(W2,vh+h5);AN(io1,vh+h5+8192ULL);JE TL(Wn,vh+h5+n5);TL(Wp,vh+h5+20480ULL);AN(Wk,vh+h5+24576ULL);dd(ia);JF if(p==0u||p==2u){gt(Wm,W2,io1,jv);gt(W2,W2+jx,io1+jx,jv)Ob}ad{gs(Wm,W2,io1,jv);gs(W2,W2+jx,io1+jx,jv)Ob}y5;if(p==0u){Ec gt(Wm,Wm,W2,jv);gt(Wq,Wq,Wn,jv)Ob}q2h(p==2u){Ec gs(Wm,Wm,W2,jv);gs(Wq,Wq,Wn,jv)Ob}q2h(p==1u){Ed gt(Wm,Wm,Wn,jv);gs(Wq,Wq,W2,jv)Ob}ad{Ed gs(Wm,Wm,Wn,jv);gt(Wq,Wq,W2,jv)Ob}HF q5r{aD(Wm,Wm,j2/16384.0f,jv);aD(Wq,Wq,-j2/16384.0f,jv);}ad{aD(Wq,Wq,-j2,jv);}q2q Gq up;q<jv;q+=4u){u64 eR=dF(Wm+q*jv),eI=dF(Wq+q*jv);u64 oR=eR+mO,oI=eI+mO;u64 dB=dF(W2+4u*q);
#pragma unroll
nV;i P9 i){sL[4u*i+0u]=eR+i*n3;sL[4u*i+1u]=eI+i*n3;sL[4u*i+2u]=oR+i*n3;sL[4u*i+3u]=oI+i*n3;}
#pragma unroll
o9;P3){od=dB+j*nv;nK;}aN(Y1,4u,ju,1u);}q2q}SwapAivBarrier();py{jh(vh+h5+vi(p)*n3,W2,0,q08,0,96);pG;}}}
#undef _LB
Og>aj OA RunSwapEngineRaw(UA,OK,gn rawWs,q1i iz,u32 gG,u32 l6,ag nO){(ak)rawWs;(ak)N;(ak)M;(ak)l6;(ak)gG P_(h4<jt,RA){RunSwapCpx128_Q4(Ug,B,Bh,iz,nO);}}
#undef WT
#undef W1
#undef W2
#undef va
#undef vb
#undef vc
#undef vd
#undef ve
#undef vf
#undef vg
#undef vh
#undef vi
#undef vj
#undef vk
#undef vl
#undef vm
lY aF{G2
#define YP(p) reinterpret_cast<__ubuf__ uint32_t *>(p)
#define _YI rowStride
#define _YJ sliceCpxF
#define _YK imDelta
#define _YL nSplitM
#define _YQ EVENT_ID1
#define _YU EVENT_ID5
#define _Y1 uint8_t
#define _W2 gmRowStrideF
#define _W4 compactInPlace
#define _W9 AscendC
#define _V3 hPermIdx
#define _V4 mte3Mte2Pend
#define _V6 noinline
#define _U4 YV
#define _U5 P_U2G
#define _U6 YS
#define _U7 YT
#define _U8 YU
#define _X8 YC
#define _X9 YD
#define YQ static __aicore__ __attribute__((always_inline)) inline
#define YU() PipeBarrier<PIPE_V>()
#define YO(x) static_cast<uint16_t>(x)
#define YW(x) static_cast<uint8_t>(x)
#define YR(x) reinterpret_cast<Uh>(x)
#define YS(e, i) SetFlag<HardEvent::e>(i)
#define YT(e, i) WaitFlag<HardEvent::e>(i)
#define P_ADDR(p) static_cast<uint32_t>(reinterpret_cast<uint64_t>(p))
#define YV copy_gm_to_ubuf
#define P_U2G copy_ubuf_to_gm
#define mb tStr
#define mc rStr
#define md wsGm
#define me nRep
#define mf bLoc
#define mg U64
#define mh ubLimit
#define mi repE
#define mj RunCubeAllBatches
#define mk scrCap
#define ml scr
#define mm metaBaseOff
#define mn u64
#define mo maxKSub
#define mp curR
#define mq rowSt
#define mr Emax
#define ms sameRow
#define mt totalUnits
#define mv PropMetaCpxHolder
#define mw copy_matrix_cc_to_gm
#define mx k2Start
#define my RawFft1D_N16_NoTr
#define mz lenB
#define mA metaBase
#define mB numAiv
#define mC log2N1
#define mD ovSliceCpxF
#define mE IssueLoadWsRows
#define mF imA
#define mG ovRowStride
#define mH workAvail
#define mJ reA
#define mK nSlot
#define mL kRowSt
#define mM RunPipeStage3Chunk
#define mN PVMul
#define mP off
#define mQ rMax
#define mS totalBlks
#define mU hRowBlks
#define mV bp0
#define mW gapB
#define mX twNR
#define mY twNI
#define mZ k2Count
#define m0 wavePack
#define m3 useDB
#define m4 packLo
#define m5 ovImDelta
#define m6 k1Log
#define m7 IssueStoreWsRows
#define m8 outR
#define m9 curIo
#define m_ repM
#define Ma isPair2B
#define Mb hGapBlks
#define Mc rowBlks
#define Md hCacheR
#define Me outI
#define Mf hCacheNegI
#define Mg task
#define Mh RunStage5Aiv
#define Mi RunStage1Aiv
#define Mj packHi
#define Mk RawApplyTwN_InPlace
#define Ml maxR
#define Mn slot
#define Mo repRow
#define Mp IssueLoadHRealPair
#define Mq DispatchCubeBlocks
#define Mr selfSlice
#define Ms isInPlace2S
#define Mt N1PhysToLog
#define Mu N1LogToPhys
#define Mv usePP
#define Mw twRowR
#define Mx negOne
#define My k1ALog
#define Mz isConj
#define MA vaxpy
#define MB tmpTw
#define MC LoadL1ToL0BFloat
#define MD RawInterleave
#define ME k2BLo
#define MF RunStage3CachedRange
#define MG rowTwN
#define MH k1BLog
#define MI RunStage3Stream
#define MJ LoadHCacheRange
#define MK IssueLoadStage1
#define ML n2Mat
#define MM dstIo
#define MN gapBlks
#define MO curKSub
#define MP rOff
#define MQ nCurR
#define MR dstBp0
#define MS PackWave
#define MT twMR
#define MU pend
#define MV one
#define MW k2Cnt
#define MX curSl
#define MY bestK
#define MZ RunCubeBlocksFp32
#define M0 tBegin
#define M2 nPairs
#define M3 k1Phys
#define M4 grpIdx
#define M5 bufStr
#define M6 MTE2_S
#define M7 k2End
#define M8 useDecoupled
#define M9 twNLenFull
#define M_ totalTasks
#define na log2M1
#define nb cachedBLoc
#define nc CalcZ2DChunk
#define nd isZ2D
#define ne RunStage3Pair2B
#define nf IssueLoadStage5
#define ng twMI
aj by iQ aZ=6u;aj by iQ bY=7u;YQ u32 FastLog2(u32 v){u32 p=0u;aE(v>1u){v Rl++p;}e7 p;}YQ u32 eg(u32 x){e7((x&3u)<<2u)|(x>>2u);}YQ u32 Mt(u32 p,OF){e7(N1==j1)?((eg(p&15u)<<1u)|(p>>4u)):((R7)?eg(p):p);}YQ u32 Mu(u32 k,OF){e7(N1==j1)?(((k&1u)<<4u)|eg(k>>1u)):((R7)?eg(k):k);}q3o gM(UH,_Y1 rep){aK(d,a,b,rep a9;}q3o gX(UH,_Y1 rep){aX(d,a,b,rep a9;}q3o mN(UH,_Y1 rep){aA(d,a,b,rep a9;}q3o gL(Uf d,Uf a,ab s,_Y1 rep){gy(d,a,s,rep aa;}q3o _BW(){q3e ay(i6,_W9::j7(0x0u,_W9::lm));ao(_W9::lm);q3e}q3o jk(){q3e if l8{ao(_W9::lD);ay(i9,_W9::j7(0x0u,_W9::la));ao(_W9::la);ay(i6,_W9::j7(0x02u,_W9::lF));}ad{ay(i6,_W9::j7(0x02u,_W9::lD));ao(_W9::lF);}}q3o yE(Uf dR,Uf dI,Uf src,u32 S){a5 mP=0u;mP<S;mP+=jx){u32 cur=((S-mP)>jx)?jx:(S-mP);_Y1 rRep=YW(cur>>5u);R4(YP(dR+mP),YP(src+2u*mP),YP(src+2u*mP),rRep);Bv(YP(dI+mP),YP(src+2u*mP),YP(src+2u*mP),rRep);}RC}P1 MD(q24,Uf tmp,u32 M2){mn sL1[16],dL1[16],sL2[16],dL2[16];mn tBase=dF(tmp);nV;Pe){dL1[i]=tBase+i*j5;sL2[i]=tBase+i*j5;}a5 mP=0u;mP<M2;mP+=jC){u32 cur=((M2-mP)>jC)?jC:(M2-mP);_Y1 wT=YW(cur>>6u);iQ sSt1=q57?8u:0u,dSt1=q57 PW;mn rBase=dF(bo+mP);mn iBase=dF(bp+mP);mn oBase=dF(yZ+mP*2u);a5 m=0u;m OP m){sL1[m]=rBase+m*j5;sL1[8u+m]=iBase+m*j5;}o9;j P0 j)dL2[j]=oBase+j*j5;TransDataTo5HD<ab>(dL1,sL1,TransDataTo5HDParams(Up,wT,dSt1,sSt1));Gp TransDataTo5HD<ab>(dL2,sL2,TransDataTo5HDParams(Up,wT,dSt1,dSt1));Gp}}P1 RawFft1D_N4(_7,u32 W,q0c=jx){u32 ch=(W>ju)?ju:W;aE(ch>jv&&8u*ch>mk)ch Rl _Y1 r=YW(ch>>6u);Uf t0r=ml,t1r=ml+ch,t2r q4q ch,t3r q4e ch;Uf t0i=ml+4u*ch,t1i=ml+5u*ch,t2i=ml+6u*ch,t3i=ml+7u*ch;yk;c<W;c+=ch){Uf r0=mJ+c,r1=r0+W,r2=r0+2u*W,r3=r0 q4s;Uf i0=mF+c,i1=i0+W,i2=i0+2u*W,i3=i0 q4s;AY(t0r,r0,r2);AZ(t1r,r0,r2);AY(t2r,r1,r3);AZ(t3r,r1,r3);AY(t0i,i0,i2);AZ(t1i,i0,i2);AY(t2i,i1,i3);AZ(t3i,i1,i3);Gp AY(r0,t0r,t2r);AZ(r2,t0r,t2r);AY(i0,t0i,t2i);AZ(i2,t0i,t2i);AY(r1,t1r,t3i);AZ(r3,t1r,t3i);AZ(i1,t1i,t3r);AY(i3,t1i,t3r);Gp}}P1 RawFft1D_N8(_7,u32 W,q0c=jx){u32 ch=(W>jy)?jy:W;if(ch>jv&&j1*ch>mk)ch=jv;_Y1 r=YW(ch>>6u);ab invS2=iS,nInvS2=-iS;Uf eR0=ml,eR1=ml+ch,eR2 q4q ch,eR3 q4e ch;Uf oR0=ml+4u*ch,oR1=ml+5u*ch,oR2=ml+6u*ch,oR3=ml+7u*ch;Uf eI0=ml+8u*ch,eI1=ml+9u*ch,eI2=ml+10u*ch,eI3=ml+11u*ch;Uf oI0=ml+12u*ch,oI1=ml+13u*ch,oI2=ml+14u*ch,oI3=ml+15u*ch;Uf t0=ml+jw*ch,t1=ml+17u*ch,t2=ml+18u*ch,t3=ml+19u*ch;Uf t4=ml+20u*ch,t5=ml+21u*ch,t6=ml+22u*ch,t7=ml+23u*ch;Uf u0r=ml+24u*ch,u1r=ml+25u*ch,u0i=ml+26u*ch,u1i=ml+27u*ch;Uf v0r=ml+28u*ch,v1r=ml+29u*ch,v0i=ml+30u*ch,v1i=ml+31u*ch;
#pragma unroll(1)
yk;c<W;c+=ch){Uf r0=mJ+c,i0=mF+c;AY(eR0,r0,r0+4u*W);AZ(oR0,r0,r0+4u*W);AY(eR1,r0+W,r0+5u*W);AZ(oR1,r0+W,r0+5u*W);AY(eR2,r0+2u*W,r0+6u*W);AZ(oR2,r0+2u*W,r0+6u*W);AY(eR3,r0 q4s,r0+7u*W);AZ(oR3,r0 q4s,r0+7u*W);AY(eI0,i0,i0+4u*W);AZ(oI0,i0,i0+4u*W);AY(eI1,i0+W,i0+5u*W);AZ(oI1,i0+W,i0+5u*W);AY(eI2,i0+2u*W,i0+6u*W);AZ(oI2,i0+2u*W,i0+6u*W);AY(eI3,i0 q4s,i0+7u*W);AZ(oI3,i0 q4s,i0+7u*W);Gp AY(t0,eR0,eR2);AZ(t2,eR0,eR2);AY(t1,eR1,eR3);AZ(t3,eR1,eR3);AY(t4,eI0,eI2);AZ(t6,eI0,eI2);AY(t5,eI1,eI3);AZ(t7,eI1,eI3);AY(u0r,oR0,oI2);AZ(u1r,oR0,oI2);AZ(u0i,oI0,oR2);AY(u1i,oI0,oR2);AY(v0r,oR1,oI1);AZ(v0i,oI1,oR1);AZ(v1r,oI3,oR3);AY(v1i,oR3,oI3);Gp AY(r0,t0,t1);AZ(r0+4u*W,t0,t1);AY(i0,t4,t5);AZ(i0+4u*W,t4,t5);AY(r0+2u*W,t2,t7);AZ(i0+2u*W,t6,t3);AZ(r0+6u*W,t2,t7);AY(i0+6u*W,t6,t3);gL(oR1,v0r,invS2,r);gL(oI1,v0i,invS2,r);gL(oR3,v1r,invS2,r);gL(oI3,v1i,nInvS2,r);Gp AY(t2,oR1,oR3);AZ(t3,oR1,oR3);AY(t6,oI1,oI3);AZ(t7,oI1,oI3);Gp AY(r0+W,u0r,t2);AZ(r0+5u*W,u0r,t2);AY(i0+W,u0i,t6);AZ(i0+5u*W,u0i,t6);AY(r0 q4s,u1r,t7);AZ(i0 q4s,u1i,t3);AZ(r0+7u*W,u1r,t7);AY(i0+7u*W,u1i,t3);Gp}}q3o Bj(Uf r0,Uf i0,u32 st,_Y1 r,Uf ml,u32 ch){q0x ch,t2 q4q ch,t3 q4e ch,t4=ml+4u*ch,t5=ml+5u*ch;AY(t0,r0,r0 RD);AZ(t1,r0,r0 RD);AY(t2,r0+st,r0+3u*st);AZ(t3,r0+st,r0+3u*st);AY(t4,i0,i0 RD);AZ(t5,i0,i0 RD);Gp AY(r0,t0,t2);AZ(r0 RD,t0,t2);AY(t0,i0+st,i0+3u*st);AZ(t2,i0+st,i0+3u*st);Gp AY(r0+st,t1,t2);AZ(r0+3u*st,t1,t2);AY(i0,t4,t0);AZ(i0 RD,t4,t0);AZ(i0+st,t5,t3);AY(i0+3u*st,t5,t3);Gp}P1 my(_7,u32 W,u32 mq,q0c,ag wA){JT af ab twC[3][3]={{kC1,kH,kS1},{kH,j4,-kH},{kS1,-kH,-kC1}}q3a twS[3][3]={{-kS1,-kH,-kC1},{-kH,-j2,-kH},{-kC1,-kH,kS1}};u32 ch=W;aE(ch>jv&&6u*ch>mk)ch Rl a4 tSt=(ch Rk 6528u)?uG:ch;af _Y1 r=YW(ch>>6u);a4 p1St=wA?mq:(4u*mq);a4 p1BaseStep=wA?(4u*mq):mq;a4 yt=wA?(4u*mq):mq;a4 p2BaseStep=wA?mq:(4u*mq);q0x tSt,t2 q4q tSt,t3 q4e tSt,t4=ml+4u*tSt,t5=ml+5u*tSt;yk;c<W;c+=ch){Uf rC=mJ+c,iC=mF+c;oU;Pt)Bj(rC+k*p1BaseStep,iC+k*p1BaseStep,p1St,r,ml,tSt);Bj(rC,iC,yt,r,ml,tSt);a5 j=1u;j<=3u;++j){Uf bR=rC+j*p2BaseStep,bI=iC+j*p2BaseStep;I_ gL(t0,bR1,c1,r);gL(t1,bR1,s1,r);gL(t2,bR2,c2,r);gL(t3,bR2,s2,r);gL(t4,bR3,c3,r);gL(t5,bR3,s3,r);Gp MA(t0,bI1,ns1,r aa;MA(t1,bI1,c1,r aa;MA(t2,bI2,ns2,r aa;MA(t3,bI2,c2,r aa;MA(t4,bI3,ns3,r aa;MA(t5,bI3,c3,r aa;RC AY(bR2,bR,t2);AZ(bR1,bR,t2);AY(bI2,bI,t3);AZ(bI1,bI,t3);AY(bR3,t0,t4);AY(bI3,t1,t5);RC AZ(t2,t0,t4);AZ(t3,t1,t5);AY(bR,bR2,bR3);AY(bI,bI2,bI3);RC AZ(bR2,bR2,bR3);AZ(bI2,bI2,bI3);RC AZ(bR3,bR1,t3);AY(bI3,bI1,t2);RC AY(bR1,bR1,t3);AZ(bI1,bI1,t2);RC}}}P1 yD(_7,u32 W,u32 mq,q0c,ag wA){by ab c32[16]={j2,wJ,p_,wK,r5,wL,r6,wM,j4,-wM,-r6,-wL,-r5,-wK,-p_,-wJ};by ab s32[16]={j4,-wM,-r6,-wL,-r5,-wK,-p_,-wJ,-j2,-wJ,-p_,-wK,-r5,-wL,-r6,-wM};u32 blkR=jw;aE(blkR>1u&&(2u*blkR*W>mk||((blkR*W)>>6u)>255u))blkR Rl a4 blkF=blkR*W;af _Y1 wU=YW(blkF>>6u),Mo=YW(W>>6u);Uf tR=ml,tI=ml+blkF;if(!wA){a5 r0=0u;r0<jw;r0+=blkR){Uf ga=mJ+r0*mq,dD=mJ+(r0+jw)*mq,gb=mF+r0*mq,dj=mF+(r0+jw)*mq;gX(tR,ga,dD,wU);gX(tI,gb,dj,wU);gM(ga,ga,dD,wU);gM(gb,gb,dj,wU);RC q55){q1e;if(r==0u){gL(dD+o,tR+o,j2,Mo);gL(dj+o,tI+o,j2,Mo);}q2h(r==8u){gL(dD+o,tI+o,j2,Mo);gL(dj+o,tR+o,-j2,Mo);}ad{gL(dD+o,tR+o,c32[r],Mo);gL(dj+o,tR+o,s32[r],Mo);}}RC q55){q1e;if(r!=0u&&r!=8u){ab cv=c32[r],nsv=-s32[r];MA(dD+o,tI+o,nsv,Mo aa;MA(dj+o,tI+o,cv,Mo aa;}}RC}my(mJ,mF,W,mq,ml,mk,at);my(mJ+jw*mq,mF+jw*mq,W,mq,ml,mk,at);}ad{my(mJ,mF,W,mq,ml,mk,am);my(mJ+jw*mq,mF+jw*mq,W,mq,ml,mk,am);a5 r0=0u;r0<jw;r0+=blkR){Uf ga=mJ+r0*mq,dD=mJ+(r0+jw)*mq,gb=mF+r0*mq,dj=mF+(r0+jw)*mq;q55){q1e;if(r==0u){gL(tR+o,dD+o,j2,Mo);gL(tI+o,dj+o,j2,Mo);}q2h(r==8u){gL(tR+o,dj+o,j2,Mo);gL(tI+o,dD+o,-j2,Mo);}ad{gL(tR+o,dD+o,c32[r],Mo);gL(tI+o,dD+o,s32[r],Mo);}}RC q55){q1e;if(r!=0u&&r!=8u){ab cv=c32[r],nsv=-s32[r];MA(tR+o,dj+o,nsv,Mo aa;MA(tI+o,dj+o,cv,Mo aa;}}RC gX(dD,ga,tR,wU);gX(dj,gb,tI,wU);gM(ga,ga,tR,wU);gM(gb,gb,tI,wU);RC}}}q3o RawApplyTwN(_7,Uf reB,Uf imB,OF,u32 W,u32 n2,Uf mX,Uf mY,ab sc,Uf&m8,Uf&Me){_Y1 rW=YW(W>>6u);if(n2==0u){m8=mJ;Me=mF;if(sc!=j2){_Y1 rc=YW((N1*W)>>6u);gL(mJ,mJ,sc,rc);gL(mF,mF,sc,rc);RC}e7;}m8=reB;Me=imB;gL(reB,mJ,sc,rW);gL(imB,mF,sc,rW);u32 twBase=n2*N1;ab cs[32],ss[32];a5 r=1u;r q2s r){u32 k1=Mt(r,N1);cs[r]=mX[twBase+k1]*sc;ss[r]=mY[twBase+k1]*sc;u32 o=r*W;gL(reB+o,mJ+o,cs[r],rW);gL(imB+o,mJ+o,ss[r],rW);}RC a5 r=1u;r q2s r){u32 o=r*W;ab ns=-ss[r];MA(reB+o,mF+o,ns,rW aa;MA(imB+o,mF+o,cs[r],rW aa;}RC}P1 Mk(_7,OF,u32 W,u32 mq,u32 n2,Uf mX,Uf mY,ab sc,q0c,ag isRowTw=at){_Y1 rW=YW(W>>6u);if(n2==0u){if(sc!=j2){oc;r q2s r){gL(mJ+r*mq,mJ+r*mq,sc,rW);gL(mF+r*mq,mF+r*mq,sc,rW);}RC}e7;}if(sc!=j2){gL(mJ,mJ,sc,rW);gL(mF,mF,sc,rW);RC}af ab MV=j2;a4 twBase=isRowTw?0u:(n2*N1);a4 wSt=(W Rk 5440u)?uG:W;u32 maxB=mk/wSt;if(maxB<1u)maxB=1u;if(maxB>7u)maxB=7u;a5 r0=1u;r0<N1;r0+=maxB){u32 cnt=((N1-r0)>maxB)?maxB:(N1-r0);ab cs[7],ss[7];nV;i<cnt;++i){PI r0+i,k1=Mt(r,N1);cs[i]=mX[twBase+k1]*sc;ss[i]=mY[twBase+k1]*sc;gL(ml+i*wSt,mJ+r*mq,ss[i],rW);}RC nV;i<cnt;++i){PI r0+i;gL(mJ+r*mq,mJ+r*mq,cs[i],rW);MA(ml+i*wSt,mF+r*mq,cs[i],rW aa;}RC nV;i<cnt;++i){PI r0+i;ab ns=-ss[i];MA(mJ+r*mq,mF+r*mq,ns,rW aa;}RC nV;i<cnt;++i){PI r0+i;gL(mF+r*mq,ml+i*wSt,MV,rW);}Gp}}P1 eN(_7,OF,Pz,u32 gk,u32 mq,u32 h,Uf MT,Uf ng,q0c=jx){if(M1<=1u)e7;mn mask=(gk==jv)?iO:((gk==j1)?jo:((gk==jw)?ls:0xFFULL));Fi u32 Ml=mk/(8u*gk);ag dbl=(Ml>=N1&&M1>=4u);if(!dbl){Ml=mk/(4u*gk);if(Ml<1u)Ml=1u;uo;}ad Ml=N1;a5 k0=0u;k0<N1;k0+=Ml){op;uq;u32 tSz=cur*gk;if(!dbl&&tSz Rk 4352u)tSz=uG;JG if(dbl){Uf a0=ml,a1=ml+tSz,a2 q4q tSz,a3 q4e tSz,b0=ml+4u*tSz,b1=ml+5u*tSz,b2=ml+6u*tSz,b3=ml+7u*tSz;u32 m1=1u;li(;m1+1u<M1;m1+=2u){u32 l1 R_ eg(m1):m1,l2 R_ eg(m1+1u):(m1+1u);u32 o1=m1*gk,to1=l1*jv+h*gk,o2=(m1+1u)*gk,to2=l2*jv+h*gk;At(a0,rB+o1,MT+to1);At(a1,rB+o1,ng+to1);At(a2,iB+o1,ng+to1);At(a3,iB+o1,MT+to1);At(b0,rB+o2,MT+to2);At(b1,rB+o2,ng+to2);At(b2,iB+o2,ng+to2);At(b3,iB+o2,MT+to2);Gp Am(rB+o1,a0,a2);Al(iB+o1,a1,a3);Am(rB+o2,b0,b2);Al(iB+o2,b1,b3);Gp}if(m1<M1){u32 l1 R_ eg(m1):m1,o1=m1*gk,to1=l1*jv+h*gk;At(a0,rB+o1,MT+to1);At(a1,rB+o1,ng+to1);At(a2,iB+o1,ng+to1);At(a3,iB+o1,MT+to1);Gp Am(rB+o1,a0,a2);Al(iB+o1,a1,a3);Gp}}ad{q0x tSz,t2 q4q tSz,t3 q4e tSz;a5 m1=1u;m1<M1;++m1){u32 l1 R_ eg(m1):m1;u32 o=m1*gk,to=l1*jv+h*gk;At(t0,rB+o,MT+to);At(t1,rB+o,ng+to);At(t2,iB+o,ng+to);At(t3,iB+o,MT+to);Gp Am(rB+o,t0,t2);Al(iB+o,t1,t3);Gp}}}Gv}q3o eT(Uf r0,Uf i0,u32 st,_Y1 me,_Y1 mc,_Y1 mb,Uf ml,u32 sz){q0x sz,t2 q4q sz,t3 q4e sz,t4=ml+4u*sz,t5=ml+5u*sz;Ay(t0,r0,r0 RD);Az(t1,r0,r0 RD);Ay(t2,r0+st,r0+3u*st);Az(t3,r0+st,r0+3u*st);Ay(t4,i0,i0 RD);Az(t5,i0,i0 RD);Gp Al(r0,t0,t2);Am(r0 RD,t0,t2);Ay(t0,i0+st,i0+3u*st);Az(t2,i0+st,i0+3u*st);Gp Al(r0+st,t1,t2);Am(r0+3u*st,t1,t2);Al(i0,t4,t0);Am(i0 RD,t4,t0);Am(i0+st,t5,t3);Al(i0+3u*st,t5,t3);Gp}P1 eM(_7,OF,Pz,u32 gk,u32 mq,q0c,ag wA){if(M1<=1u)e7;mn mask=(gk==jv)?iO:((gk==j1)?jo:((gk==jw)?ls:0xFFULL));Fi if(M1==2u){u32 Ml=mk/(4u*gk);uo;ab MV=j2;a5 k0=0u;k0<N1;k0+=Ml){BJ Uf s0r=ml,d0r=ml+sz,s0i q4q sz,d0i q4e sz;Ay(s0r,rB,rB+gk);Az(d0r,rB,rB+gk);Ay(s0i,iB,iB+gk);Az(d0i,iB,iB+gk);Gp uj(rB,s0r);uj(rB+gk,d0r);uj(iB,s0i);uj(iB+gk,d0i);Gp}}q2h(M1==4u){u32 Ml=mk/(8u*gk);uo;a5 k0=0u;k0<N1;k0+=Ml){BJ Uf s0r=ml,d0r=ml+sz,s1r q4q sz,d1r q4e sz;Uf s0i=ml+4u*sz,d0i=ml+5u*sz,s1i=ml+6u*sz,d1i=ml+7u*sz;Ay(s0r,rB,rB q5p);Az(d0r,rB,rB q5p);Ay(s1r,rB+gk,rB+3u*gk);Az(d1r,rB+gk,rB+3u*gk);Ay(s0i,iB,iB q5p);Az(d0i,iB,iB q5p);Ay(s1i,iB+gk,iB+3u*gk);Az(d1i,iB+gk,iB+3u*gk);Gp Al(rB,s0r,s1r);Am(rB q5p,s0r,s1r);Al(iB,s0i,s1i);Am(iB q5p,s0i,s1i);Al(rB+gk,d0r,d1i);Am(rB+3u*gk,d0r,d1i);Am(iB+gk,d0i,d1r);Al(iB+3u*gk,d0i,d1r);Gp}}q2h(M1==8u){ab invS2=iS,nInvS2=-iS,MV=j2;u32 Ml=mk/(jw*gk);uo;a5 k0=0u;k0<N1;k0+=Ml){BJ Uf eR0=ml,eR1=ml+sz,eR2 q4q sz,eR3 q4e sz;Uf oR0=ml+4u*sz,oR1=ml+5u*sz,oR2=ml+6u*sz,oR3=ml+7u*sz;Uf eI0=ml+8u*sz,eI1=ml+9u*sz,eI2=ml+10u*sz,eI3=ml+11u*sz;Uf oI0=ml+12u*sz,oI1=ml+13u*sz,oI2=ml+14u*sz,oI3=ml+15u*sz;o9;j P9 j){aK(eR0+j*sz,rB+j*gk,rB+(j+4u)*q04);aX(oR0+j*sz,rB+j*gk,rB+(j+4u)*q04);aK(eI0+j*sz,iB+j*gk,iB+(j+4u)*q04);aX(oI0+j*sz,iB+j*gk,iB+(j+4u)*q04);}Gp Al(rB,eR0,eR2);Am(rB q5p,eR0,eR2);Al(rB+4u*gk,eR1,eR3);Am(rB+6u*gk,eR1,eR3);Al(iB,eI0,eI2);Am(iB q5p,eI0,eI2);Al(iB+4u*gk,eI1,eI3);Am(iB+6u*gk,eI1,eI3);T6(eR0,oR0,oI2);AR(eR1,oR0,oI2);AR(eI0,oI0,oR2);T6(eI1,oI0,oR2);T6(eR2,oR1,oI1);AR(eI2,oI1,oR1);AR(eR3,oI3,oR3);T6(eI3,oR3,oI3);Gp Ay(oR0,rB,rB+4u*gk);Az(oR2,rB,rB+4u*gk);Ay(oI0,iB,iB+4u*gk);Az(oI2,iB,iB+4u*gk);Ay(oR1,rB q5p,iB+6u*gk);Az(oR3,rB q5p,iB+6u*gk);Az(oI1,iB q5p,rB+6u*gk);Ay(oI3,iB q5p,rB+6u*gk);gy(eR2,eR2,invS2,me,1,1,mb,mb);gy(eI2,eI2,invS2,me,1,1,mb,mb);gy(eR3,eR3,invS2,me,1,1,mb,mb);gy(eI3,eI3,nInvS2,me,1,1,mb,mb);Gp uj(rB,oR0);uj(rB+4u*gk,oR2);uj(iB,oI0);uj(iB+4u*gk,oI2);uj(rB q5p,oR1);uj(rB+6u*gk,oR3);uj(iB q5p,oI1);uj(iB+6u*gk,oI3);T6(oR0,eR2,eR3);AR(oR1,eR2,eR3);T6(oI0,eI2,eI3);AR(oI1,eI2,eI3);Gp Al(rB+gk,eR0,oR0);Am(rB+5u*gk,eR0,oR0);Al(iB+gk,eI0,oI0);Am(iB+5u*gk,eI0,oI0);Al(rB+3u*gk,eR1,oI1);Am(rB+7u*gk,eR1,oI1);Am(iB+3u*gk,eI1,oR1);Al(iB+7u*gk,eI1,oR1);Gp}}ad{JT af ab twC[3][3]={{kC1,kH,kS1},{kH,j4,-kH},{kS1,-kH,-kC1}}q3a twS[3][3]={{-kS1,-kH,-kC1},{-kH,-j2,-kH},{-kC1,-kH,kS1}};u32 Ml=mk/(6u*gk);if(Ml<1u)Ml=1u;uo;a4 p1St=wA?gk:(4u*gk);a4 p1BS=wA?(4u*gk):gk;a4 yt=wA?(4u*gk):gk;a4 p2BS=wA?gk:(4u*gk);a5 k0=0u;k0<N1;k0+=Ml){op;uq;u32 sz=cur*gk;u32 tSz=(sz Rk 6528u)?uG:sz;JG q0x tSz,t2 q4q tSz,t3 q4e tSz,t4=ml+4u*tSz,t5=ml+5u*tSz;oU;Pt)eT(rB+k*p1BS,iB+k*p1BS,p1St,me,mc,mb,ml,tSz);eT(rB,iB,yt,me,mc,mb,ml,tSz);a5 j=1u;j<=3u;++j){Uf bR=rB+j*p2BS,bI=iB+j*p2BS;I_ U4(t0,bR1,c1);U4(t1,bR1,s1);U4(t2,bR2,c2);U4(t3,bR2,s2);U4(t4,bR3,c3);U4(t5,bR3,s3);Gp U5(t0,bI1,ns1);U5(t1,bI1,c1);U5(t2,bI2,ns2);U5(t3,bI2,c2);U5(t4,bI3,ns3);U5(t5,bI3,c3);Gp aK(bR2,bR,t2,UL,mb);aX(bR1,bR,t2,UL,mb);aK(bI2,bI,t3,UL,mb);aX(bI1,bI,t3,UL,mb);Al(bR3,t0,t4);Al(bI3,t1,t5);Gp AR(t2,t0,t4);AR(t3,t1,t5);aK(bR,bR2,bR3,UL,mc);aK(bI,bI2,bI3,UL,mc);Gp aX(bR2,bR2,bR3,UL,mc);aX(bI2,bI2,bI3,UL,mc);Gp aX(bR3,bR1,t3,UL,mb);aK(bI3,bI1,t2,UL,mb);Gp aK(bR1,bR1,t3,UL,mb);aX(bI1,bI1,t2,UL,mb);Gp}}}Gv}q3o LoadTwN(Uf mX,Uf mY,OF,Pf){iQ b=YO((N1*N2)>>3u);if(N1==4u OG jw){mI(mX,(Oe)(iq<jw,4u Od re));mI(mY,(Oe)(iq<jw,4u Od im));}q2h(N1==4u OG jv){mI(mX,(Oe)(iq<jv,4u Od re));mI(mY,(Oe)(iq<jv,4u Od im));}q2h(Rq jw){mI(mX,(Oe)(iq<jw,8u Od re));mI(mY,(Oe)(iq<jw,8u Od im));}q2h(R7 OG jw){mI(mX,(Oe)(iq<jw,jw Od re));mI(mY,(Oe)(iq<jw,jw Od im));}q2h(Rq j1){mI(mX,(Oe)(iq<j1,8u Od re));mI(mY,(Oe)(iq<j1,8u Od im));}q2h(R7 OG j1){mI(mX,(Oe)(iq<j1,jw Od re));mI(mY,(Oe)(iq<j1,jw Od im));}q2h(Rq jv){mI(mX,(Oe)(iq<jv,8u Od re));mI(mY,(Oe)(iq<jv,8u Od im));}q2h(R7 OG jv){mI(mX,(Oe)(iq<jv,jw Od re));mI(mY,(Oe)(iq<jv,jw Od im));}ad{mI(mX,(Oe)(iq<jv,j1 Od re));mI(mY,(Oe)(iq<jv,j1 Od im));}}q3o LoadTwNRow(Uf mX,Uf mY,OF,Pf,u32 n2){iQ b=YO((N1+7u)>>3u);u32 o=n2*N1;if(N1==4u OG jw){mI(mX,(Oe)(iq<jw,4u Od re)+o);mI(mY,(Oe)(iq<jw,4u Od im)+o);}q2h(N1==4u OG jv){mI(mX,(Oe)(iq<jv,4u Od re)+o);mI(mY,(Oe)(iq<jv,4u Od im)+o);}q2h(Rq jw){mI(mX,(Oe)(iq<jw,8u Od re)+o);mI(mY,(Oe)(iq<jw,8u Od im)+o);}q2h(R7 OG jw){mI(mX,(Oe)(iq<jw,jw Od re)+o);mI(mY,(Oe)(iq<jw,jw Od im)+o);}q2h(Rq j1){mI(mX,(Oe)(iq<j1,8u Od re)+o);mI(mY,(Oe)(iq<j1,8u Od im)+o);}q2h(R7 OG j1){mI(mX,(Oe)(iq<j1,jw Od re)+o);mI(mY,(Oe)(iq<j1,jw Od im)+o);}q2h(Rq jv){mI(mX,(Oe)(iq<jv,8u Od re)+o);mI(mY,(Oe)(iq<jv,8u Od im)+o);}q2h(R7 OG jv){mI(mX,(Oe)(iq<jv,jw Od re)+o);mI(mY,(Oe)(iq<jv,jw Od im)+o);}ad{mI(mX,(Oe)(iq<jv,j1 Od re)+o);mI(mY,(Oe)(iq<jv,j1 Od im)+o);}}q3o LoadTwM(Uf MT,Uf ng,Pz){if(M1<=1u)e7;iQ b=YO((M1*jv)>>3u);if(M1==2u){mI(MT,(Oe)(iq<2u,jv Od re));mI(ng,(Oe)(iq<2u,jv Od im));}q2h(M1==4u){mI(MT,(Oe)(iq<4u,jv Od re));mI(ng,(Oe)(iq<4u,jv Od im));}q2h(M1==8u){mI(MT,(Oe)(iq<8u,jv Od re));mI(ng,(Oe)(iq<8u,jv Od im));}ad{mI(MT,(Oe)(iq<jw,jv Od re));mI(ng,(Oe)(iq<jw,jv Od im));}}an<ag kNeedRev=am Pc LoadStage3Meta(Uf ub,Uf mA,Pz,Yu h7,ag nd,ag Ma=at){a4 zStep=(M>jC)?jB:jC;Oi*_V3=YP(mA);Oi*gj=YP(mA+jB);JH Oi*g5=YP(mA+jz+2u*zStep);Oi*g6=YP(mA+jz+3u*zStep);iQ b=YO(M>>3u);if(!nd){if(M1==1u){mI(_V3,q34(mv<1u Od perm));if(Ma)mI(YP(Mw),q34(mv<1u Od rev));}q2h(M1==2u){mI(_V3,q34(mv<2u Od perm));if(Ma)mI(YP(Mw),q34(mv<2u Od rev));}q2h(M1==4u){mI(_V3,q34(mv<4u Od perm));if(Ma)mI(YP(Mw),q34(mv<4u Od rev));}q2h(M1==8u){mI(_V3,q34(mv<8u Od perm));if(Ma)mI(YP(Mw),q34(mv<8u Od rev));}ad{mI(_V3,q34(mv<jw Od perm));if(Ma)mI(YP(Mw),q34(mv<jw Od rev));}Eo Pb P_(kNeedRev){e6 bu*tI=q4h(ub);_Y1 rM=YW(M>>6u);jd(tI,bq(4u*M),rM,Yb,0);Gp aX(q4h(gj),tI,q4h(_V3),rM a9;RC ik(jA,j8);jd(q4h(gj),bq(0),Uc,8,0);RC Pb;_U6(gF,_YU);_U7(gF,_YU);}}ad{
#define ma(K) _U4(_V3,(e4 u32 *)(PropMetaZ2DHolder<K>::val.perm),0,1,b,0,0); _U4(idx2,(e4 u32 *)(PropMetaZ2DHolder<K>::val.cNeg),0,1,b,0,0); _U4(hRevLoIdx,(e4 u32 *)(PropMetaZ2DHolder<K>::val.revLo),0,1,b,0,0); _U4(hRevHiIdx,(e4 u32 *)(PropMetaZ2DHolder<K>::val.revHi),0,1,b,0,0)
if(M1==1u){ma(1u);}q2h(M1==2u){ma(2u);}q2h(M1==4u){ma(4u);}q2h(M1==8u){ma(8u);}ad{ma(jw);}
#undef ma
Uf MB=ub;u32 q=M>>1u,twOff=(h7>>1u)-jv;mI(MB,dm<Oe>(RfftHalfTwDedup<>::oQ)+twOff);Eo Pb;_Y1 rq=YW(q>>6u);ab MV=j2,Mx=-j2;if(q>=jv){gL(MB+M,MB,MV,rq);gL(MB+M+q,MB+q,MV,rq);gL(MB+2u*M,MB+q,MV,rq);gL(MB+2u*M+q,MB,Mx,rq);}ad{Hq gy(MB+M,MB,MV,1 aa;gy(MB+M+q,MB+q,MV,1 aa;gy(MB+2u*M,MB+q,MV,1 aa;gy(MB+2u*M+q,MB,Mx,1 aa;Pb;}RC _Y1 m_=YW(M>>6u);Bz(YP(Mw),_V3,P_ADDR(MB+M));Bz(YP(wQ),_V3,P_ADDR(MB+2u*M));RC _U6(gF,_YU);_U7(gF,_YU);}}YQ u32 C3(OF,Pz,u32 gk,u32 S,ag Ms){if(Ms&&S>jx)e7 n7;if(S>jx)e7(N1>=j1)?jx:7680u;if(!Ms&&S>=jx)e7 jx;u32 req=Ms?jz:S;if(req<jB)req=jB;if(N1==8u&&req<jz)req=jz;if(N1>=jw&&req<6u*(M1*gk)){u32 r16=6u*(M1*gk);if(r16>jz&&Ms)r16=jz;if(req<r16)req=r16;}if(M1>=2u&&req<4u*N1*gk)req=4u*N1*gk;if(M1>=8u&&req<j1*gk)req=j1*gk;e7 req;}YQ u32 StageWorkNeed(u32 sp,OF,Pz,u32 twTot,ag Ms){u32 m2s=jv/sp,s=N1*M1*m2s;e7(Ms?(2u*s):(4u*s))+C3(N1,M1,m2s,s,Ms)+twTot;}Og>gq gJ((_V6))ab jm(gn gl,u32 sliceIdx,u32 N,u32 h7,Uf tmpUb){ZV;S8,Rt;ol{e7 j4;}ad{e4 jt*fGm=cN jt*>(gl)+mg(sliceIdx)*q4t mg(h7);mn offs[4]={jA,mg(h7>>1u),mg(N>>1u)*mg(h7),mg(N>>1u)*mg(h7)+mg(h7>>1u)};_U6(gF,gT);_U7(gF,gT);nV;i P9 i){nZ _U4(YR(tmpUb+i*8u),fGm+offs[i],0,1,1,0,0);ad _U4(tmpUb+i*8u,fGm+offs[i],0,1,1,0,0);}_U6(gv,gT);_U7(gv,gT);_U6(V_S,gT);_U7(V_S,gT);aC q5o vp=gz?(tmpUb+j1):tmpUb;ab v0=vp[0u],v1=vp[gz?jw:8u],v2=vp[gz Pj],v3=vp[gz?48u:24u];_U6(w5,gT);_U7(w5,gT);_U6(S_V,gT);_U7(S_V,gT);ab vmin=v0,ym=v0;if(v1<vmin)vmin=v1;if(v1>ym)ym=v1;if(v2<vmin)vmin=v2;if(v2>ym)ym=v2;if(v3<vmin)vmin=v3;if(v3>ym)ym=v3;ab mu=ut*(v0+v1+v2+v3),amu=(mu<j4)?-mu:mu;e7(amu>j4&&(ym-vmin)<ll*amu)?mu:j4;}}YQ u32 Z2DSlBefore(u32 u,u32 cA,OF){u32 b=u/cA,s=u-b*cA;e7 b*N1+((s==0u)?0u:(2u*s-1u));}q3o _C1(aS ab*dst,gY ab*src,Yu K){_W9::l3 p;p.lQ=YO(K);p.lV=(mg(M)<<lu)|mg(K);_W9::l5(q07,p);}q3o MC(aQ ab*dst,gY ab*src,u32 K,u32 N){_W9::l3 p;p.lQ=YO(N);p.lV=(mg(K)<<lu)|mg(N);uN;_W9::l4(q07,p);}
#define UNPACK_CM() const uint32_t N2=static_cast<uint32_t>(meta0>>56ULL),M1=static_cast<uint32_t>((meta0>>48ULL)&0xFFULL),hasPack=static_cast<uint32_t>((meta0>>24ULL)&0xFFULL),nSlices=static_cast<uint32_t>(meta0&0xFFFFFFULL),subBeg=static_cast<uint32_t>(meta1>>32ULL),subEnd=static_cast<uint32_t>(meta1&0xFFFFFFFFULL),totalSubs=(subEnd>subBeg)?(subEnd-subBeg):(nSlices*M1); const uint16_t gmRowStrideF=static_cast<uint16_t>((meta0>>32ULL)&0xFFFFULL)
YQ mn PackCubeMeta0(Pf,Pz,iQ _W2,u32 c5,u32 bM){e7(mg(N2)<<56ULL)|(mg(M1)<<48ULL)|(mg(_W2)<<j5)|(mg(c5)<<24ULL)|mg(bM);}YQ mn PackCubeMeta1(u32 dJ,u32 subEnd){e7(mg(dJ)<<j5)|mg(subEnd);}YQ u32 eQ(u32 blkIdx,u32 aJ,u32 mo){u32 rem=aJ-blkIdx*mo;e7(rem>mo)?mo:rem;}YQ mn CalcSubOff(u32 u,mn gO,mn _YJ,q29,ag qi=at){Pp u>>na,l1=u&(M1-1u);u32 mf,k1;if(c5==1u){u32 pk=aM(((sl<4u)?(m4>>(sl*jw)):(Mj>>((sl-4u)*jw)))&ls);mf=pk>>5u;k1=pk&31u;}q2h(c5==2u){u32 zSl0=aM(m4>>jw),N1=aM(m4&0xFFFFu);u32 gSl=zSl0+sl;mf=gSl/N1;PI gSl-mf*N1;u32 k1L=(r==0u)?0u:((r==N1-1u)?(Ov):(((r&1u)!=0u)?((r+1u)>>1u):(N1-((r+1u)>>1u))));k1=Mu(k1L,N1);}ad{k1=sl/bM;mf=sl-k1*bM;}e7 gO+mg(mf)*_YJ+mg(k1*N2)*mg(_W2)+mg(l1)*(qi?mO:mT);}q3o FillAndLoadYBlk(gY ab*dstY,mn dk[4],Oe md,u32 blkIdx,u32 kSub,u32 mo,u32 dJ,mn gO,ZZ,q29){iQ uN2=YO(N2);a4 ML=N2*jv,u0=dJ+blkIdx*mo;Jt oJ;s<kSub;++s){EO gY ab*dRe=dstY+s*(2u*ML);if(qi){El++q){jr(dRe+q*(N2*qw),md+mP+q*(2u*qw),0,1,uN2,YO(qw),0,_W2,uN2,1,0);jr(dRe+ML+q*(N2*qw),md+mP+q*(2u*qw)+qw,0,1,uN2,YO(qw),0,_W2,uN2,1,0);}}ad{jr(dRe,md+mP,q22,uN2,1,0);jr(dRe+ML,md+mP+_YK,q22,uN2,1,0);}}}q3o FillAndLoadZBlk(gY ab*dstZ,mn dk[4],Oe md,u32 blkIdx,u32 kSub,u32 mo,u32 dJ,mn gO,ZZ,q29){iQ uN2=YO(N2);u32 rEff=kSub*N2;iQ uReff=YO(rEff);u32 r64=rEff*jv,u0=dJ+blkIdx*mo;Jt oJ;s<kSub;++s){EO if(qi){El++q){jr(dstZ+q*(rEff*qw)q17 mP+q*(2u*qw),0,1,uN2,YO(qw),0,_W2,uReff,1,0);jr(dstZ+r64+q*(rEff*qw)q17 mP+q*(2u*qw)+qw,0,1,uN2,YO(qw),0,_W2,uReff,1,0);}}ad{jr(dstZ q17 mP,q22,uReff,1,0);jr(dstZ+r64 q17 mP+_YK,q22,uReff,1,0);}}}q3o Bg(u32 q){t9 _U6(ij,iw);ad tZ _U6(ij,_YQ);ad tY _U6(ij,ia);ad _U6(ij,iW);}q3o WfM2M1_C4(u32 q){t9 _U7(ij,iw);ad tZ _U7(ij,_YQ);ad tY _U7(ij,ia);ad _U7(ij,iW);}q3o SfM1M2_C4(u32 q){t9 _U6(i8,iw);ad tZ _U6(i8,_YQ);ad tY _U6(i8,ia);ad _U6(i8,iW);}q3o Bd(u32 q){t9 _U7(i8,iw);ad tZ _U7(i8,_YQ);ad tY _U7(i8,ia);ad _U7(i8,iW);}q3o MwQ(Oe md,mn mP,Os,__cc__ ab*rC,__cc__ ab*iC,iQ uN2,iQ _W2,iQ sS,u32 rP){if(_YK<=j5){u32 qw=aM(_YK),qc=jv/qw,qS=rP*qw;up;q<qc;++q){TW(md+mP+q*(2u*qw),rC+q*qS,0,YO(qw));TW(md+mP+q*(2u*qw)+qw,iC+q*qS,0,YO(qw));}}ad{TW(md+mP,rC,0,64);TW(md+mP+_YK,iC,0,64);}}P1 MZ(Uw,ZZ,mn meta0,mn meta1,mn m4,mn Mj){UNPACK_CM();if(aJ==0u)e7;gY ab*l1WN2=Rg(jA),*l1W64F=Rg(49152ULL);gY ab*l1Y[4]={Rg(114688ULL),Rg(147456ULL),Rg(180224ULL),Rg(212992ULL)};aS ab*l0A=e8<aS ab q2u aQ ab*l0B=e8<aQ ab q2u pA;a4 mo=jv/N2,mS=(aJ+mo-1u)/mo,na=FastLog2(M1);a4 ML=N2*jv,wSq=N2*N2;af iQ uN2=YO(N2);aS ab*wC=l0A,*wS=l0A+wSq,*wnS=l0A+2u*wSq;mn offBuf[4][4],pOff[4];u32 kBuf[4];
#pragma unroll(1)
a5 b0=0u;b0<mS;b0+=j1){a4 nB=((mS-b0)>j1)?j1:(mS-b0);cU((j8<<lu)|mg(N2));dM((j8<<lu)|mg(N2));_C1(wC,l1WN2,N2,N2);_C1(wS,l1WN2+wSq,N2,N2);_C1(wnS,l1WN2+2u*wSq,N2,N2);a4 ge=(nB<3u)?nB:3u;oU;k<ge;++k){kBuf[k]=eQ(b0+k,aJ,mo);FillAndLoadYBlk(l1Y[k],offBuf[k],md,b0+k,kBuf[k],q03);Bg(k);}u32 fl=0u,m2=0u,pKS=0u;
#pragma unroll(1)
a5 b=0u;b<nB;++b){Pp b&1u,q=b&3u;OW _YQ:iw;if(b+ge<nB){u32 pq=(b+ge)&3u;we{Bd(pq);Ia}JI FillAndLoadYBlk(l1Y[pq],offBuf[pq],md,b0+b+ge,kBuf[pq],q03);Bg(pq);}pE{_U7(gQ,ev);tJ;}WfM2M1_C4(q);u32 MO=kBuf[q];aQ ab*l0BCur=l0B+sl*j3;q2y l0Cc=l0C+sl*j3;oJ;s<MO;++s){MC(l0BCur+(2u*s)*ML,l1Y[q]+(2u*s)*ML,N2,jv);MC(l0BCur+(2u*s+1u)*ML,l1Y[q]+(2u*s+1u)*ML,N2,jv);}Ge _U6(h3,ev);pD{_U7(gU,ev);tD;}_U7(h3,ev);oJ;s<MO;++s){aQ ab*bRe=l0BCur+(2u*s)*ML;mad(l0Cc+s*ML,wC,bRe,uN2,uN2,64,Y3,1);mad(l0Cc+jx+s*ML,wS,bRe,uN2,uN2,64,Y3,1);}if(Pr||(MO==1u&&N2<=j1))h9<y7>();oJ;s<MO;++s){aQ ab*bIm=l0BCur+(2u*s+1u)*ML;mad(l0Cc+s*ML,wnS,bIm,uN2,uN2,64,Y3,0);mad(l0Cc+jx+s*ML,wC,bIm,uN2,uN2,64,Y3,0);}_U6(gQ,ev);uk;_U6(ib,ev);if(b>0u){u32 pSl=1u-sl;aO pEv=pSl?_YQ:iw q61 pSl*j3;_U7(ib,pEv);oJ;s<pKS;++s){EP}G3}pKS=MO;oJ;s<MO;++s)pOff[s]=offBuf[q][s];}{u32 lSl=(nB-1u)&1u;aO lEv=lSl?_YQ:iw q61 lSl*j3;_U7(ib,lEv);oJ;s<pKS;++s){EP}G4}oU;Pt)if(m2&(1u<<k))Bd(k);FU if(fl&jw)_U7(gU,iw);q3l _U7(gU,_YQ);q3e wl;MC(l0B,l1W64F,jv,jy);MC(l0B+j3,l1W64F+j3,jv,jy);oU;k<ge;++k){kBuf[k]=eQ(b0+k,aJ,mo);FillAndLoadZBlk(l1Y[k],offBuf[k],md,b0+k,kBuf[k],q03);Bg(k);}fl=0u;m2=0u;pKS=0u;u32 curFmat=0u;
#pragma unroll(1)
a5 b=0u;b<nB;++b){Pp b&1u,q=b&3u;OW _YQ:iw;if(b+ge<nB){u32 pq=(b+ge)&3u;we{Bd(pq);Ia}JI FillAndLoadZBlk(l1Y[pq],offBuf[pq],md,b0+b+ge,kBuf[pq],q03);Bg(pq);}pE{_U7(gQ,ev);tJ;}WfM2M1_C4(q);u32 MO=kBuf[q],rEff=MO*N2,r64=rEff*jv;iQ uReff=YO(rEff);aS ab*l0ACur=l0A+sl*j3;q2y l0COut=l0C+sl*j3;if(rEff!=curFmat){cU((j8<<lu)|mg(rEff));curFmat=rEff;}_C1(l0ACur,l1Y[q],rEff,jv);_C1(l0ACur+r64,l1Y[q]+r64,rEff,jv);Ge _U6(h3,ev);pD{_U7(gU,ev);tD;}_U7(h3,ev);RF(l0COut,l0ACur,l0B,uReff,64);if(rEff<=jw)h9<y7>();TE(l0COut,l0ACur+r64,l0B+j3,uReff);_U6(gQ,ev);uk;_U6(ib,ev);if(b>0u){u32 pSl=1u-sl;aO pEv=pSl?_YQ:iw q61 pSl*j3;JJ iQ upRE=YO(pRE);_U7(ib,pEv);oJ;s<pKS;++s){EH}G3}pKS=MO;oJ;s<MO;++s)pOff[s]=offBuf[q][s];}{u32 lSl=(nB-1u)&1u;aO lEv=lSl?_YQ:iw q61 lSl*j3;JJ iQ upRE=YO(pRE);_U7(ib,lEv);oJ;s<pKS;++s){EH}G4}oU;Pt)if(m2&(1u<<k))Bd(k);FU if(fl&jw)_U7(gU,iw);q3l _U7(gU,_YQ);if(b0+j1<mS)q3e}HP}Og Pc Mq(Uw,ZZ,Pf,Pz,u32 bM,u32 dJ,u32 subEnd,Yg,ag nO){(ak)nO;MZ(md,UN,PackCubeMeta0(N2,M1,_W2,c5,bM),PackCubeMeta1(dJ,subEnd),m4,Mj);}Og Pc MK(Uf MM,gn gl,u32 Mg,u32 mV,u32 B,OF,Pf,Pz,Yu h7,u32 _YL,u32 gk,u32 W,u32 S,u32 gG,mn ii){BQ oD;FX ol{mn cQ=mg(mV+mf)RM(lf*M);q4m _U4(MM,fGm+cQ,0,YO(N1),YO(M>>2u),YO((N2-1u)*(M>>2u)),0);ad{Gx a5 n1 q3n)T5(MM+n1*(2u*W),fGm+cQ+q47*(lf*M)+h*(2u*gk));}}ad{if(Pg){pK;mn b0=mg(RI)RM M;mn b1=mg(RI+1u)RM M;q4m{HQ _U4(MM,fGm+b0,0,YO(N1),mz,mW,0);if(h1)_U4(MM+S,fGm+b1,0,YO(N1),mz,mW,0);}ad{Jj a5 n1 q3n){T5(MM+n1*W,fGm+b0+q47*M+h*gk);if(h1)T5(MM+S+n1*W,fGm+b1+q47*M+h*gk);}}}ad{mn cQ=mg(mV+mf)RM h7;q4m _U4(MM,fGm+cQ,0,YO(N1),YO(h7>>3u),YO((N2-1u)*(h7>>3u)),0);ad{Gx a5 n1 q3n)T5(MM+n1*(2u*W),fGm+cQ+q47*h7+h*(2u*gk));}}}}Og>P1 RunStage1_16k(gn gl,Uw,u32 mV,u32 eo,u32 B,Uq,OF,Pf,Pz,u32 gG,ag nO,u32 hK,u32 mB){BQ a4 eW=eo*N2;if(hK>=eW)e7;oy;af mn ii=q5x*(bD P8);pC;oK;OT mL=uG;Eh af iQ stGap=YO((N2*_YI-jB)>>3u);u32 nb=nF;Hr ag stPend=at;
#pragma unroll(1)
a5 Mg=hK;Mg<eW;Mg+=mB){K_ tT{if(!nO&&mf!=nb){dc0=jm<jt>(gl,RI,N,M,ml);dc1=(RI+1u<B)?jm<jt>(gl,RI+1u,N,M,ml):j4;nb=mf;}}ol{mn cQ=mg(mV+mf)RM nx;Uf io0=ml,io1=ml+jz;_U4(io0,fGm+cQ,UV);Gy ag lPend[2]={Up};oc;r P0 r){Pp r&1u,nSl=1u-sl;aO ev=(sl==0u)?OZ,nEv=(nSl==0u)?OZ;if(r+1u<jw){if(lPend q37){_U7(gF,nEv);lPend q37=at;}_U4((nSl==0u)Pu,fGm+cQ+mg((r+1u)*N2)*nx,UV);GV}H6 if(r Of stPend){_U7(gS,gT);stPend=at;}yE(mJ+r*mL,mF+r*mL,(sl==0u)Pu,jB);_U6(gF,ev);lPend[sl]=am;}if(lPend[0])_U7(gF,iw);if(lPend[1])_U7(gF,_YQ);}ad{pK;Io I2{iQ mW=YO((N2-1u)*jy);_U4(mJ,fGm+b0,0,16,lj,mW,8);if(h1)_U4(mF,fGm+b1,0,16,lj,mW,8);Gy H7 if(!h1){Ao(mF,j4,136);Ao(mF+8704u,j4,136);Gp}}if(!nO&&(OL)){if(dc0!=j4){aW(mJ,mJ,-dc0,136 aa;aW(mJ+8704u,mJ+8704u,-dc0,136 aa;}if(dc1!=j4){aW(mF,mF,-dc1,136 aa;aW(mF+8704u,mF+8704u,-dc1,136 aa;}RC}}my(mJ,mF,jB,mL,ml,j3,at);Mk(mJ,mF,jw,jB,mL,n2,mX,mY,j2,ml,j3,at);eM(q0g,ml,j3,at);eN(q0g,0u,MT,ng,ml,j3);_U6(ie,iw);_U7(ie,iw);ol{_U6(gF,gT);_U7(gF,gT);}mn MP=gO+mg(mf)*_YJ+mg(n2)*_YI;_U5(md+MP,mJ,q2d);_U5(R6,mF,q2d);ol{_U6(gS,gT);stPend=am;}ad{_U6(gA,iw);_U7(gA,iw);_U6(gS,iw);ZQ;}}ol{if(stPend)_U7(gS,gT);}}YQ mn MS(u32 mV,u32 eo,u32 mh,ag Mv){e7(mg(mV)<<40ULL)|(mg(mh)<<20ULL)|(mg(eo)<<j8)|mg(Mv OD);}YQ mn PackS5(u32 MR,u32 eD,u32 eE,u32 forceSp,ag Mv){e7(mg(MR)<<40ULL)|(mg(eD)<<24ULL)|(mg(eE)<<lP)|(mg(forceSp)<<j8)|mg(Mv OD);}Og>P1 Mi(gn gl,Uw,mn m0,u32 hK,OS*td){ZV;S8,Rt;yl;pV;tl PO Mv=((m0&j8)!=jA);a4 YA,h7=td->M,q66 po;a4 Yc,mB=2u*OX PO nO=(Oj 0u);tK;af mn m5=Mv?(mg(eo)*q5x):jA;a4 mG=Mv?M:0u;if((bD||Pg)&&(R7&&M==jB)&&(mh>=45696u)&&!Mv){RunStage1_16k<jt>(gl,md,gO,mV,eo,B,N,M,Um,M1,gG,nO,hK,mB);e7;}a4 M9=(N1*N2+63u)q4v,yP=M1*jv;a4 g3=2u*M9+2u*yP,twTotRow=jv+2u*yP PO qi=(ot>=3u)PO try2S=gz&&(mh<41216u);u32 _YL=qi?((ot==3u)?2u:4u):1u;a4 maxSplit=(Pg&&gz)?4u:8u;aE(!qi&&_YL<maxSplit){u32 candS=(N1*M)/_YL;ag g2=try2S&&((candS<=jx)||(candS P6!=8u));u32 twT=g2?twTotRow:g3;if(candS<=j3&&StageWorkNeed(_YL,N1,M1,twT,g2)<=mh)lL;if((M1*(jv/(_YL<<1u)))<jv)lL;_YL<<=1u;}a4 gk=jv/_YL,W=M1*gk,S=N1*W PO _W4=try2S&&((S<=jx)||(S P6!=8u))PO bigS=(!_W4)&&(S>jx);a4 mk=C3(N1,M1,gk,S,_W4)PO MG=_W4&&(2u*S+mk+g3>mh);a4 twNLen=MG?j1:M9;a4 eW=eo*N2*_YL;if(hK>=eW)e7;pn;pU;af Os=(ot>=3u)?((ot==3u)?j5:lu):((m5!=jA)?m5:((Pg)?(q4t M):mg(M)));a4 _YI=(mG!=0u)?mG:((Pg)?M:(2u*M))PO m3=(!bigS)&&(!_W4)&&(!gz)&&(mh>=41216u);oe;Uf mJ=bigS?ub:(m3?(ub+mR):ub);a4 M5=bigS?j3:(_W4?S:jx);Uf mF=mJ+M5,reB=_W4?mJ:(mJ+2u*M5),imB=_W4?mF:(mJ+3u*M5);Uf ml=_W4?(mJ+2u*M5):(mJ+4u*M5);Uf mX=ml+mk,mY=mX+twNLen,MT=mY+twNLen,ng=MT+yP;Uf io0=m3?ub:(_W4?mF:(gz?((Pg)?reB:mJ):((!bD&&Pg&&bigS)?mJ:reB)));Uf io1=m3?(ub+j3):io0;jb();Pb;if(!MG)LoadTwN(mX,mY,Um);LoadTwM(MT,ng,M1);_U6(M6,_YU);_U6(gv,_YU)PO yA=(bD&&bigS&&!_W4);if(m3||yA){MK<jt>(io0,gl,hK,q1w,ii);_U6(gv,iw);}_U7(M6,_YU);_U7(gv,_YU);ag _V4[2]={Up};u32 en=0u,nb=nF q3a MV=j2;ab dc0=j4,dc1=j4;
#pragma unroll(1)
a5 Mg=hK;Mg<eW;Mg+=mB,++en){oD;FX tT{if(!nO&&mf!=nb){if(Pg){dc0=jm<jt>(gl,RI,N,h7,ml);dc1=(RI+1u<B)?jm<jt>(gl,RI+1u,N,h7,ml):j4;}ad{dc0=jm<jt>(gl,mV+mf,N,h7,ml);dc1=dc0;}nb=mf;}}u32 Mn=m3?(en&1u):0u,mK=1u-Mn;Yk(RH)?OZ;Uf m9=(RB)Pu;if(m3){u32 yu=Mg+mB;if(yu<eW){if(_V4[mK]){_U7(gA,nEv);_V4[mK]=at;}MK<jt>((RH)Pu,gl,yu,q1w,ii);GV}H6}q2h(yA){H7 if(_V4[0]){ZQ;_V4[0]=at;}}ad{if(_V4[0]){Em}MK<jt>(io0,gl,Mg,q1w,ii);if(MG)LoadTwNRow(mX,mY,Um,n2);Gy if(MG){_U6(M6,iw);_U7(M6,iw);}H7}Uf inR=mJ,inI=mF;_Y1 rc=YW(S>>6u);ol{yE(mJ,mF,m9,S);if(yA&&(Mg+mB<eW)){Fl MK<jt>(io0,gl,Mg+mB,q1w,ii);Gy}}ad{if(Pg){pK;if(m3){inR=m9;inI=m9+S;if(!h1){Ao(inI,j4,rc);Gp}}q2h(!bigS){gL(mJ,m9,MV,rc);if(h1)gL(mF,m9+S,MV,rc);ad Ao(mF,j4,rc);Gp}q2h(!h1){Ao(mF,j4,rc);Gp}}ad{yE(mJ,mF,m9,S);}}tT{if(!nO&&(OL)){if(dc0!=j4)aW(inR,inR,-dc0,rc aa;if(dc1!=j4)aW(inI,inI,-dc1,rc aa;RC}}if(N1==4u)RawFft1D_N4(inR,inI,W,ml,mk);q2h(N1==8u)RawFft1D_N8(inR,inI,W,ml,mk);q2h(R7)my(inR,inI,W,W,ml,mk,at);ad yD(inR,inI,W,W,ml,mk,at);Uf m8=inR,Me=inI;if(_W4||yA){Mk(inR,inI,N1,W,W,n2,mX,mY,j2,ml,mk,MG);if(MG&&n2!=0u){_U6(w5,iw);_U7(w5,iw);}}ad{RawApplyTwN(inR,inI,reB,imB,N1,W,n2,mX,mY,j2,m8,Me);}if(m3&&m8==m9){gL(mJ,m9,MV,rc);gL(mF,m9+S,MV,rc);RC m8=mJ;Me=mF;}eM(m8,Me,N1,M1,gk,W,ml,mk,at);eN(m8,Me,N1,M1,gk,W,h,MT,ng,ml,mk);if(gk<jv)Pb;Uf stR=m8,stI=Me;if(m3){stR=m9;stI=m9+jx;gL(stR,m8,MV,rc);gL(stI,Me,MV,rc);RC}_U6(ie,iw);_U7(ie,iw);mn bOff=gO+mg(mf)*_YJ;q4m{iQ mz=YO(M>>3u),dstGap=YO((N2*_YI-M)>>3u);mn rOffR=bOff+mg(n2)*_YI;_U5(md+rOffR,stR,0,YO(N1),mz,0,dstGap);_U5(md+rOffR+_YK,stI,0,YO(N1),mz,0,dstGap);}ad{iQ mz=YO(gk>>3u),gapG=YO((qi?jw:8u)-mz);a5 k1 q35){mn rOffR=bOff+mg(k1*N2+n2)*_YI+(qi?(h*(2u*gk)):(h*gk));_U5(md+rOffR,stR+k1*W,0,YO(M1),mz,0,gapG);_U5(md+rOffR+_YK,stI+k1*W,0,YO(M1),mz,0,gapG);}}if(!yA)_U6(gA,ev);if(!m3)_U6(gS,iw);_V4[Mn]=am;}if(_V4[0]){if(!yA)_U7(gA,iw);if(!m3)ZQ;}if(_V4[1])_U7(gA,_YQ);}q3o mE(Uf dg,Uf dh,Oe md,mn MP,Os,u32 rCh,Yu _YI){if(_YK<=j5){u32 qw=aM(_YK);iQ bl=YO(qw>>3u),nb=YO(M/qw);oc;r<rCh;++r){_U4(dg+r*M,md+MP+mg(r)*_YI,0,nb,bl,bl,0);_U4(dh+r*M,md+MP+mg(r)*_YI+qw,0,nb,bl,bl,0);}}q2h(_YI==M){iQ yC=YO((rCh*M)>>3u);_U4(dg,md+MP,0,1,yC,0,0);_U4(dh,R6,0,1,yC,0,0);}ad{iQ yC=YO(M>>3u);_U4(dg,md+MP,0,YO(rCh),yC,yC,0);_U4(dh,R6,0,YO(rCh),yC,yC,0);}}q3o m7(Oe md,mn MP,Os,Uf bo,Uf bp,u32 rCh,Yu _YI){if(_YK<=j5){u32 qw=aM(_YK);iQ bl=YO(qw>>3u),nb=YO(M/qw);oc;r<rCh;++r){_U5(md+MP+mg(r)*_YI,bo+r*M,0,nb,bl,0,bl);_U5(md+MP+mg(r)*_YI+qw,bp+r*M,0,nb,bl,0,bl);}}q2h(_YI==M){iQ yC=YO((rCh*M)>>3u);_U5(md+MP,bo,0,1,yC,0,0);_U5(R6,bp,0,1,yC,0,0);}ad{iQ yC=YO(M>>3u);_U5(md+MP,bo,0,YO(rCh),yC,0,yC);_U5(R6,bp,0,YO(rCh),yC,0,yC);}}Og Pc Mp(Uf dst0,Uf dst1,gn h,u32 m6,u32 k2,u32 rCh,Uq,OF,R8){GD tq;iQ Mc=YO(gz?(M>>4u):(M>>3u));iQ MN=YO((N1-1u)*Mc);Ii{_U4(dst0,hGm+mg(k0)*M,0,YO(rCh),Mc,MN,0);if(m6 Of k2==0u){_U4(dst1,hGm,0,1,Mc,0,0);if(rCh>1u){u32 kMin=N-((rCh-1u)<<mC);_U4(dst1+M,hGm+mg(kMin)*M,0,YO(rCh-1u),Mc,MN,0);}}ad{u32 kMin=N-(((k2+rCh-1u)<<mC)|m6);_U4(dst1,hGm+mg(kMin)*M,0,YO(rCh),Mc,MN,0);}}}YQ u32 RevNegRowIdx(u32 r,u32 rCh,u32 m6,u32 k2){if(m6 Of k2==0u)e7(r==0u)?0u:(rCh-r);e7 rCh-1u-r;}P1 DeintPermH_Cpx(Uf hR,Uf hI,Uf yV,u32 mp,u32 M){a4 M1=M>>6u;mn OJ,Py;Ox rSt=U64(M1)*lP;af _Y1 rp=YW(M1>>2u);af iQ dR R_ 8u:((M1==8u)?j1:0u),sR=(M1>4u)OD;Ox kS R_ nv:n3;Ox gSt=lu*rSt,mB=U64(M)*lv,m2B=U64(M)*lP;mn sBase=dF(yV),rBase=dF(hR),iBase=dF(hI);a5 g=0u;g P9 g){mn s0=sBase+U64(g)*gSt,r0=rBase+U64(g)*mT,i0=iBase+U64(g)*mT;
#pragma unroll
nV;Pe)Oh s0+U64(i)*rSt;
#pragma unroll
oU;Pt){dL[4u*k]=r0+U64(k)*kS;px=dL[4u*k]+j5;pu=i0+U64(k)*kS;og;}Rx r){B2 cF(UP,rp,dR,sR);if(r+1u<mp){
#pragma unroll
nV;Pe){sL[i]+=m2B;dL[i]+=mB;}}}}Gp}Og>P1 MJ(gn h,u32 m6,u32 mx,u32 mZ,Uq,OF,q1t,Uf Md,Uf Mf,Oi*_V3,Oi*revIdx){Et ul;u5;u32 mQ=bD?jw:8u;a4 fac=bD?4u:3u;aE(mQ>1u&&(fac*mQ*M>mH||mQ*M>jx))mQ Rl af ab negSc=-sc,sHalf=ll*sc;Gh a5 mP=0u;mP<mZ;mP+=mQ){u32 rLd=((mZ-mP)>mQ)?mQ:(mZ-mP);u32 k2=mx+mP,curE=rLd*M;_Y1 mi=YW(curE>>6u);ol{Oe hGm=Rb(h);Uf yV=ub,p0=ub+2u*curE,p1=p0+curE;Ip Ii _U4(yV,hGm+mg(k0)*(lf*M),0,YO(rLd),Mc,MN,0);Gy H7 if(M>=ju){DeintPermH_Cpx(Md+mP*M,Mf+mP*M,yV,rLd,M);}ad{yE(p0,p1,yV,curE);oc;r<rLd;++r){Hu Bz(YP(Mf+(mP+r)*M),_V3,P_ADDR(p1+r*M));}Gp}if(sc!=j2)gL(Md+mP*M,Md+mP*M,sc,mi);gL(Mf+mP*M,Mf+mP*M,negSc,mi);Gp}ad{Uf p0=ub,p1=ub+curE,hTmp=ub+2u*curE;{Mp<jt>(p0,p1,h,m6,k2,rLd,N,M,N1,mC);Gy H7}oc;r<rLd;++r){u32 rNeg=RevNegRowIdx(r,rLd,m6,k2);Hu Bz(YP(hTmp+r*M),revIdx,P_ADDR(p1+rNeg*M));}Gp gM(Md+mP*M,Md+mP*M,hTmp,mi);Gp gL(Md+mP*M,Md+mP*M,sHalf,mi);Gp}Fl}}Og>P1 MF(gn gl,q0w B,u32 M3,u32 mx,u32 mZ,Uq,Pf,u32 gG,ag nO,Uf ub,u32 mH,Uf Md,Uf Mf,mn qk=jA){Et oy;af Os=(qk!=jA)?qk:((Pg)?(q4t M):mg(M));oK;HM u32 mQ=bD?jw:8u;aE(mQ>1u&&(8u*mQ*M>mH||mQ*M>jx))mQ Rl JK Hn Uf p0=ub+4u*mr,p1=ub+5u*mr,p2=ub+6u*mr,p3=ub+7u*mr q3a MV=j2,Mx=-j2;Hr tT{if(OY==0u){IB dc1=(RI+1u<B)?jm<jt>(gl,RI+1u,N,M,p0):j4;}}u32 mp=(mZ>mQ)?mQ:mZ;IR RK={Up};Lb a5 mP=0u;mP<mZ;++wD){GQ Yk(RH)?OZ;Uf sR=(RB)?s0R:s1R,sI=(RB)?s0I:s1I;u32 de=mP+mp;u32 MQ=(de<mZ)?(((mZ-de)>mQ)?mQ:(mZ-de)):0u;if(MQ>0u){if(MU[mK]){_U7(gA,nEv);MU[mK]=at;}mE((RH)?s0R:s1R,(RH)?s0I:s1I,md,yQ+mg(de)*_YI,_YK,MQ,M,_YI);GV}H6 tT{if(OY Of mP Of(OL)){Co BU}}_Y1 mi=YW((mp*M)>>6u);Uf hR=Md+mP*M;ol{Uf hNI=Mf+mP*M;mN(p0,sR,hR,mi);mN(p1,sI,hNI,mi);mN(p2,sR,hNI,mi);mN(p3,sI,hR,mi);Gp gM(sR,p0,p1,mi);gX(sI,p2,p3,mi);Gp}ad{mN(sR,sR,hR,mi);mN(p2,sI,hR,mi);Gp gL(sI,p2,Mx,mi);Gp}_U6(ie,ev);_U7(ie,ev);m7(md,yQ+mg(mP)*_YI,_YK,sR,sI,mp,M,_YI);_U6(gA,ev);MU[Mn]=am;mP=de;mp=MQ;}if(MU[0])_U7(gA,iw);if(MU[1])_U7(gA,_YQ);EQ Gh}Og Pc Bl(Uf yV,gn h,u32 bh,mn yU,u32 m6,u32 k2,u32 rCh,Uq,OF,R8){Et ol{Oe hGm=Rb(h);Ip Ii _U4(yV,hGm+mg(bh)*yU+mg(k0)*(lf*M),0,YO(rCh),Mc,MN,0);}ad{Mp<jt>(yV,yV+rCh*M,h,m6,k2,rCh,N,M,N1,mC);}}Og>P1 MI(UA,q0w B,u32 M3,Uq,PU,OF,Pf,u32 mx,u32 mZ,u32 gG,ag nO,q1t,Oi*_V3,Oi*revIdx,mn qk=jA){Et a4 m6=Mt(M3,N1);ul;oy;af Os=(qk!=jA)?qk:((Pg)?(q4t M):mg(M));oK;a4 bh Rj(mV+mf);af mn yU=q5x*(bD P8);HM u32 mQ=4u;aE(mQ>1u&&(14u*mQ*M>mH||mQ*M>jz))mQ Rl JK u5;Hn Uf hRaw0=ub+4u*mr,hRaw1=ub+6u*mr;Uf hR=ub+8u*mr,hI=ub+9u*mr;Uf p0=ub+10u*mr,p1=ub+11u*mr,p2=ub+12u*mr,p3=ub+13u*mr q3a negSc=-sc,sHalf=ll*sc,Mx=-j2;Hr tT{if(OY==0u){IB dc1=(RI+1u<B)?jm<jt>(gl,RI+1u,N,M,p0):j4;}}u32 mp=(mZ>mQ)?mQ:mZ;IR Bl<jt>(hRaw0,h,bh,yU,m6,mx,mp,N,M,N1,mC);RK={Up};Lb a5 mP=0u;mP<mZ;++wD){GQ Yk(RH)?OZ;Uf sR=(RB)?s0R:s1R,sI=(RB)?s0I:s1I,yV=(RB)?hRaw0:hRaw1;u32 de=mP+mp;u32 MQ=(de<mZ)?(((mZ-de)>mQ)?mQ:(mZ-de)):0u;if(MQ>0u){if(MU[mK]){CY}mE((RH)?s0R:s1R,(RH)?s0I:s1I,md,yQ+mg(de)*_YI,_YK,MQ,M,_YI);Bl<jt>((RH)?hRaw0:hRaw1,h,bh,yU,m6,mx+de,MQ,N,M,N1,mC);GV}H6 tT{if(OY Of mP Of(OL)){Co BU}}FY ol{if(M>=ju){DeintPermH_Cpx(hR,hI,yV,mp,M);}ad{yE(p0,p1,yV,E);Rx r){Bz(YP(hR+r*M),_V3,P_ADDR(p0+r*M));Bz(YP(hI+r*M),_V3,P_ADDR(p1+r*M));}Gp}if(sc!=j2)gL(hR,hR,sc,mi);gL(hI,hI,negSc,mi);Gp mN(p0,sR,hR,mi);mN(p1,sI,hI,mi);mN(p2,sR,hI,mi);mN(p3,sI,hR,mi);Gp gM(sR,p0,p1,mi);gX(sI,p2,p3,mi);Gp}ad{Uf src0=yV,src1=yV+E;Rx r){u32 rNeg=RevNegRowIdx(r,mp,m6,mx+mP);Bz(YP(hR+r*M),_V3,P_ADDR(src0+r*M));Bz(YP(hI+r*M),revIdx,P_ADDR(src1+rNeg*M));}Gp gM(hR,hR,hI,mi);Gp gL(hR,hR,sHalf,mi);Gp mN(sR,sR,hR,mi);mN(p2,sI,hR,mi);Gp gL(sI,p2,Mx,mi);Gp}Ei m7(md,yQ+mg(mP)*_YI,_YK,sR,sI,mp,M,_YI);_U6(gA,ev);MU[Mn]=am;mP=de;mp=MQ;}if(MU[0]){Fm}if(MU[1]){Fd}EQ}P1 _BR(Uf m8,Uf Me,q1h,ag revB,Uf hLo,Uf hHi,Uf twR,Uf twI,Oi*y4,Uf sc,u32 mp,u32 M){Ey u32 E=mp*M;_Y1 m_=YW(M>>6u),mi=YW(E>>6u);Uf s0=sc,s1=sc+E,s2=sc+2u*E,s3=sc+3u*E,s4=sc+4u*E,s5=sc+5u*E;Rx r){u32 rb=revB?(mp-1u-r):r;Bz(YP(s0+r*M),y4,P_ADDR(zBR+rb*M));Bz(YP(s1+r*M),y4,P_ADDR(zBI+rb*M));}Gp gM(s2,zAR,s0,mi);gX(s3,zAI,s1,mi);gM(s4,zAI,s1,mi);gX(s5,s0,zAR,mi);Gp Rx r){u32 o=r*M;mN(s0+o,twR,s4+o,m_);mN(s1+o,twI,s5+o,m_);mN(m8+o,twR,s5+o,m_);mN(Me+o,twI,s4+o,m_);}Gp gX(s0,s0,s1,mi);gM(s1,m8,Me,mi);Gp gM(s4,s2,s0,mi);gX(s5,s2,s0,mi);gM(m8,s3,s1,mi);gX(Me,s3,s1,mi);Gp mN(s4,s4,hLo,mi);mN(s5,s5,hHi,mi);mN(m8,m8,hLo,mi);mN(Me,Me,hHi,mi);Gp gM(s2,s4,s5,mi);gM(s3,m8,Me,mi);gX(s0,s4,s5,mi);gX(s1,m8,Me,mi);Gp Rx r){u32 o=r*M;mN(s4+o,twR,s0+o,m_);mN(s5+o,twI,s1+o,m_);mN(m8+o,twR,s1+o,m_);mN(Me+o,twI,s0+o,m_);}Gp gM(s4,s4,s5,mi);gX(s5,m8,Me,mi);Gp gX(m8,s2,s5,mi);gM(s0,s3,s4,mi);Gp ab Mx=-j2;gL(Me,s0,Mx,mi);Gp}q3o nc(u32 k2,u32 M7,ag Mr,ag isK0,Pf,u32 mQ,u32&mp,ag&ms,u32&ME){u32 k2B0=(Mr&&isK0)?((k2==0u)?0u:(N2-k2)):(N2-1u-k2);ms=(Mr&&k2==k2B0);if(ms){mp=1u;ME=k2B0;}ad{mp=((M7-k2)>mQ)?mQ:(M7-k2);if(Mr&&isK0&&k2<(PK)&&(k2+mp)>(PK))mp=(PK)-k2;ME=k2B0-(mp-1u);}}Og Pc yH(q1h,Uf hA,Uf hB,gn h,Oe md,mn wG,mn wF,Os,u32 _YI,mn cD,u32 My,u32 MH,u32 k2,u32 ME,u32 mp,ag ms,Yu h7,OF,R8){C_ iQ mU=YO(gz?(h7>>4u):(h7>>3u)),Mb=YO((N1-1u)*mU);ES nZ yh(YR(hA),On mg(kA0)*h7);ad yh(hA,On mg(kA0)*h7);if(!ms){ER nZ yh(YR(hB),On mg(kBLo)*h7);ad yh(hB,On mg(kBLo)*h7);}}Og>P1 RunStage3Z2D(UA,q0w My,u32 MH,u32 N,u32 h7,u32 M,PU,OF,Pf,u32 mx,u32 M7,ag nO,q1t,Uf Mw,Uf wQ,Oi*y4,Oi*_V3,Oi*g5,Oi*g6,mn mD=jA,mn m5=jA,u32 mG=0u){GD ul;a4 k1APhys=Mu(My,N1);a4 k1BPhys=Mu(MH,N1);pn;af Os=(m5!=jA)?m5:mg(M);a4 _YI=(mG!=0u)?mG:(2u*M);a4 bh Rj(mV+mf);af mn cD=mg(bh)*q4t mg(h7);HD HE u5;u32 mQ=mH/(30u*M);a4 rCap=(M>=jC)?2u:4u;if(mQ>rCap)mQ=rCap;if(mQ<1u)mQ=1u;JK af ab MV=j2,d5=ut*sc;HY Uf hLoA=sh,hHiA=sh+mr,hLoB=sh+2u*mr,hHiB=sh+3u*mr;Uf oAR=sh+4u*mr,oAI=sh+5u*mr,oBR=sh+6u*mr,oBI=sh+7u*mr;Uf scZ=sh+8u*mr;IK if(mx>=M7)e7;ab dc0=(!nO&&isK0&&mx==0u)?jm<jt>(gl,mV+mf,N,h7,scZ):j4;E4 yH<jt>(sl0,sl0+mr,sl0+2u _2 3u _2 4u _2 6u*mr,ZU,cD,My,MH,mx,ME,mp,ms,M,h7,N1,mC);RK={Up};Lb a5 k2=mx;k2<M7;++wD){GQ Yk(RH)?OZ;Ft if(nk2<M7){I3 if(MU[mK]){CY}Uf nSl=(RH)?sl0:sl1;yH<jt>(nSl,nSl+mr,nSl+2u q00 3u q00 4u q00 6u*mr,ZU,cD,My,MH,nk2,yS,MQ,nSame,M,h7,N1,mC);GV}H6 Uf MX=(RB)?sl0:sl1;Ho Uf hA=MX+4u*mr,hB=MX+6u*mr;if(isK0&&k2 Of dc0!=j4){Gi ab addDc=bv(bq(N))*bv(bq(M))*dc0;aC q5o vzR=zAR,*vzI=zAI;vzR[0]=vzR[0]+addDc;vzI[0]=vzI[0]+addDc;Gj}u32 E=mp*M;_Y1 mi=YW(E>>6u),repFullE=YW((mp*h7)>>6u);Uf rawA=hA,rawB=hB;Rx r){wO;u32 aRawA=P_ADDR(rawA+r*h7);u32 aRawM=P_ADDR(ms?(rawA+r*h7):(rawB+rb*h7));Bz(YP(hLoA+r*M),_V3,aRawA);Bz(YP(hHiA+r*M),_V3,aRawA+M*4u);Bz(YP(hLoB+r*M),g5,aRawM);Bz(YP(hHiB+r*M),g6,aRawM);}Gp gM(hLoA,hLoA,hLoB,mi);gM(hHiA,hHiA,hHiB,mi);Gp gL(hLoA,hLoA,d5,mi);gL(hHiA,hHiA,d5,mi);Gp if(ms){_BR(oAR,oAI,zAR,zAI,zAR,zAI,at,hLoA,hHiA,Mw,wQ,y4,scZ,mp,M);gL(zAR,oAR,MV,mi);gL(zAI,oAI,MV,mi);Gp}ad{Rx r){wO;Bz(YP(hLoB+r*M),y4,P_ADDR(hHiA+rb*M));Bz(YP(hHiB+r*M),y4,P_ADDR(hLoA+rb*M));}Gp HX Rx r){wO;gL(hLoB+r*M,hLoA+rb*M,MV,1u);gL(hHiB+r*M,hHiA+rb*M,MV,1u);}Gp Gv _BR(oAR,oAI,zAR,zAI,zBR,zBI,am,hLoA,hHiA,Mw,wQ,y4,scZ,mp,M);_BR(oBR,oBI,zBR,zBI,zAR,zAI,am,hLoB,hHiB,Mw,wQ,y4,scZ,mp,M);gL(zAR,oAR,MV,mi);gL(zAI,oAI,MV,mi);gL(zBR,oBR,MV,mi);gL(zBI,oBI,MV,mi);Gp}Hs if(!ms)m7(md,wF+mg(ME)*_YI,_YK,zBR,zBI,mp,M,_YI);CD ms=nSame;ME=yS;}if(MU[0]){Fm}if(MU[1]){Fd}EQ}Og Pc eU(q1h,Uf h0A,Uf h0B,Uf h1A,Uf h1B,gn h,Oe md,mn wG,mn wF,Os,u32 _YI,mn hBase0,mn hBase1,ag has1,u32 My,u32 MH,u32 k2,u32 ME,u32 mp,ag ms,u32 M,OF,R8){C_ iQ mU=YO(gz?(M>>4u):(M>>3u)),Mb=YO((N1-1u)*mU);ES{yh(h0A,hGm+hBase0+mg(kA0)*M);if(has1)yh(h1A,hGm+hBase1+mg(kA0)*M);}if(!ms){ER{yh(h0B,hGm+hBase0+mg(kBLo)*M);if(has1)yh(h1B,hGm+hBase1+mg(kBLo)*M);}}}Og>P1 ne(UA,q0w B,u32 My,u32 MH,Uq,OF,Pf,u32 mx,u32 M7,ag nO,q1t,Oi*perm,Oi*rev,Oi*cNeg){GD if(mx>=M7)e7;ul;a4 k1APhys=Mu(My,N1);a4 k1BPhys=Mu(MH,N1);oy,_YK=q4t M;a4 _YI=M;a4 s0=RI,s1=s0+1u PO has1=(s1<B);af mn yU=q5x;af mn hBase0=mg(s0)*yU,hBase1=has1?(mg(s1)*yU):hBase0;HD HE u5;u32 mQ=mH/(22u*M);if(mQ>8u)mQ=8u;if(mQ<1u)mQ=1u;JK af ab d5=ut*sc,Mx=-j2;HY Uf E0=sh,E1=sh+mr,t0=sh+2u*mr,t1=sh+3u*mr,t2=sh+4u*mr,t3=sh+5u*mr;IK Hr if(!nO&&isK0&&mx==0u){dc0=jm<jt>(gl,s0,N,M,t0);dc1=has1?jm<jt>(gl,s1,N,M,t0):j4;}E4 eU<jt>(sl0,sl0+mr,sl0+2u _2 3u _2 4u _2 5u _2 6u _2 7u*mr,ZU,hBase0,hBase1,has1,My,MH,mx,ME,mp,ms,M,N1,mC);RK={Up};Lb
#pragma unroll(1)
a5 k2=mx;k2<M7;++wD){GQ aO ev=Mn?_YQ:iw,nEv=mK?_YQ:iw;Ft if(nk2<M7){I3 if(MU[mK]){CY}Uf nSl=mK?sl1:sl0;eU<jt>(nSl,nSl+mr,nSl+2u q00 3u q00 4u q00 5u q00 6u q00 7u*mr,ZU,hBase0,hBase1,has1,My,MH,nk2,yS,MQ,nSame,M,N1,mC);GV}H6 Uf MX=Mn?sl1:sl0;Ho Uf h0A=MX+4u*mr,h0B=MX+5u*mr,h1A=MX+6u*mr,h1B=MX+7u*mr;FY Uf r0A=h0A,r0B=h0B,r1A=h1A,r1B=h1B,tmpH0=t0,tmpH1=t1;Rx r){u32 rb=ms?r:(mp-1u-r);Bz(YP(E0+r*M),perm,P_ADDR(r0A+r*M));Bz(YP(tmpH0+r*M),rev,P_ADDR((ms?r0A:r0B)+rb*M));if(has1){Bz(YP(E1+r*M),perm,P_ADDR(r1A+r*M));Bz(YP(tmpH1+r*M),rev,P_ADDR((ms?r1A:r1B)+rb*M));}}Gp gM(E0,E0,tmpH0,mi);if(has1)gM(E1,E1,tmpH1,mi);ad Ao(E1,j4,mi);Gp gL(E0,E0,d5,mi);if(has1)gL(E1,E1,d5,mi);Gp if(!nO&&isK0&&k2 Of(OL)){Gi u8;aC q5o vr=zAR,*vi=zAI;vr[0]=vr[0]+nmF*dc0;vi[0]=vi[0]+nmF*dc1;Gj}Rx r){u32 rb=ms?r:(mp-1u-r);Bz(YP(t0+r*M),cNeg,P_ADDR((ms?zAR:zBR)+rb*M));Bz(YP(t1+r*M),cNeg,P_ADDR((ms?zAI:zBI)+rb*M));}Gp gM(t2,zAR,t0,mi);gX(t3,zAR,t0,mi);gM(h0A,zAI,t1,mi);gX(h0B,zAI,t1,mi);Gp mN(t0,E0,t2,mi);mN(t1,E1,t3,mi);mN(t2,E1,h0A,mi);mN(t3,E0,h0B,mi);Gp gM(zAR,Ye,mi);gM(h0A,ZD,mi);if(!ms){gX(h0B,Ye,mi);gX(h1A,t3,t2,mi);}Gp gL(zAI,h0A,Mx,mi);if(!ms){Rx r){wO;Bz(YP(zBR+rb*M),cNeg,P_ADDR(h0B+r*M));Bz(YP(zBI+rb*M),cNeg,P_ADDR(h1A+r*M));}}Gp Hs if(!ms)m7(md,wF+mg(ME)*_YI,_YK,zBR,zBI,mp,M,_YI);CD ms=nSame;ME=yS;}if(MU[0]){Fm}if(MU[1]){Fd}EQ}q3o nf(Uf dg,Uf dh,Oe md,u32 Mg,u32 eD,mn gO,ZZ,u32 _YI,OF,Pf,Pz,Yu _YL,u32 gk,u32 W){Ej mn bOff=gO+mg(mf)*_YJ;q4m{iQ mz=YO(M>>3u),mW=YO((N2*_YI-M)>>3u);mn MP=bOff+mg(n2)*_YI;_U4(dg,md+MP,0,YO(N1),mz,mW,0);_U4(dh,R6,0,YO(N1),mz,mW,0);}ad{Jt iQ mz=YO(gk>>3u),mW=YO((qi?jw:8u)-mz);a5 k1 q35){mn MP=bOff+mg(k1*N2+n2)*_YI+(qi?(h*(2u*gk)):(h*gk));T5(dg+k1*W,md+MP);T5(dh+k1*W,R6);}}}Og>P1 RunStage5_16k(Oe md,OK,mn gO,u32 mV,u32 eo,u32 B,Uq,OF,Pf,Pz,u32 gG,ab sc5,u32 hK,u32 mB){Et FV a4 yn=eo*N2;if(hK>=yn)e7;oy;af mn ii=q5x*(bD P8);pC;oK;OT mL=uG;Eh af ab Mx=-j2;af iQ ldGap=YO((N2*_YI-jB)>>3u);ag s5Pend=at;
#pragma unroll(1)
a5 Mg=hK;Mg<yn;Mg+=mB){K_ mn MP=gO+mg(mf)*_YJ+mg(n2)*_YI;_U4(mJ,md+MP,0,16,lj,ldGap,8);_U4(mF,R6,0,16,lj,ldGap,8);Gy H7 ol{if(s5Pend){_U7(gS,_YQ);s5Pend=at;}}eN(q0g,0u,MT,ng,ml,j3);eM(q0g,ml,j3,am);Mk(mJ,mF,jw,jB,mL,n2,mX,mY,sc5,ml,j3,at);my(mJ,mF,jB,mL,ml,j3,am);gL(mF,mF,Mx,136u);gL(mF+8704u,mF+8704u,Mx,136u);Gp ol{mn baseO=mg(mV+mf)RM nx;Uf int0=ml,int1=ml+jz,tmp=ml+jx;ag oPend[2]={Up};a5 n1=0u;n1 P0 n1){Pp n1&1u;aO ev=(sl==0u)?OZ;Uf curInt=(sl==0u)?int0:int1;if(oPend[sl]){_U7(gS,ev);oPend[sl]=at;}MD(curInt,mJ+n1*mL,mF+n1*mL,tmp,jB);_U6(ie,ev);_U7(ie,ev);_U5(oGm+baseO+q47*nx,curInt,UV);_U6(gS,ev);oPend[sl]=am;}if(oPend[0])ZQ;if(oPend[1]){s5Pend=am;}Gh}ad{Io I2 pK;{Fn iQ stGap=YO((N2-1u)*jy);_U5(oGm+b0,mJ,q2d);if(h1)_U5(oGm+b1,mF,q2d);_U6(gA,iw);_U7(gA,iw);_U6(gS,iw);ZQ;}}}ol{if(s5Pend)_U7(gS,_YQ);}}Og>P1 Mh(Oe md,OK,mn gO,mn s5Pack,mn aivUbPack,Uh vaultDst,ab sc5,OS*td){Et a4 MR=aM(s5Pack>>40ULL);a4 eD=aM((s5Pack>>24ULL)&ls);a4 eE=aM((s5Pack>>lP)&ls);a4 forceNSplitM=aM((s5Pack>>j8)&0x7FULL)PO Mv=((s5Pack&j8)!=jA);a4 mh=aM(aivUbPack>>j5);a4 hK=aM(aivUbPack&jo);a4 YA,h7=td->M,q66 po;a4 Yc,mB=2u*OX;tK;af mn m5=Mv?(mg(eE)*q5x):jA;a4 mG=Mv?M:0u;if((bD||Pg)&&(R7&&M==jB)&&(mh>=45696u)&&eD Of forceNSplitM Of!Mv){RunStage5_16k<jt>(md,out,gO,MR,eE,B,N,M,Um,M1,gG,sc5,hK,mB);e7;}FV a4 M9=(N1*N2+63u)q4v,yP=M1*jv;a4 g3=2u*M9+2u*yP,twTotRow=jv+2u*yP PO try2S=gz&&(vaultDst!=lq||mh<41216u);u32 _YL=forceNSplitM;if(_YL==0u){_YL=1u;a4 maxSplit=(Pg&&gz)?4u:8u;aE(_YL<maxSplit){u32 candS=(N1*M)/_YL;ag g2=try2S&&((candS<=jx)||(candS P6!=8u));u32 twT=g2?twTotRow:g3;if(candS<=j3&&StageWorkNeed(_YL,N1,M1,twT,g2)<=mh)lL;if((M1*(jv/(_YL<<1u)))<jv)lL;_YL<<=1u;}}a4 gk=jv/_YL,W=M1*gk,S=N1*W PO _W4=try2S&&((S<=jx)||(S P6!=8u))PO bigS=(!_W4)&&(S>jx);a4 mk=C3(N1,M1,gk,S,_W4)PO MG=_W4&&(2u*S+mk+g3>mh);a4 twNLen=MG?j1:M9;a4 yn=eE*N2*_YL;if(hK>=yn)e7;pn;pU;af Os=(ot>=3u)?((ot==3u)?j5:lu):((m5!=jA)?m5:((Pg)?(q4t M):mg(M)));a4 _YI=(mG!=0u)?mG:((Pg)?M:(2u*M))PO m3=(!bigS)&&(!_W4)&&(vaultDst==lq)&&(mh>=41216u)PO eK=(bD&&bigS&&!_W4);oe;Uf mJ=bigS?ub:(m3?(ub+mR):ub);a4 M5=bigS?j3:(_W4?S:jx);Uf mF=mJ+M5,reB=_W4?mJ:(mJ+2u*M5),imB=_W4?mF:(mJ+3u*M5);Uf ml=_W4?(mJ+2u*M5):(mJ+4u*M5);Uf mX=ml+mk,mY=mX+twNLen,MT=mY+twNLen,ng=MT+yP;Uf io0=m3?ub:reB,io1=m3?(ub+j3):reB;Ey if(!MG)LoadTwN(mX,mY,Um);LoadTwM(MT,ng,M1);_U6(M6,_YU);_U6(gv,_YU);if(m3){nf(io0,io0+jx,md,hK,eD,UN,_YI,Um,M1,M,_YL,gk,W);Gy}_U7(M6,_YU);_U7(gv,_YU);ag _V4[2]={Up};u32 en=0u q3a MV=j2,Mx=-j2;
#pragma unroll(1)
a5 Mg=hK;Mg<yn;Mg+=mB,++en){Ej u32 Mn=m3?(en&1u):0u,mK=1u-Mn;Yk(RH)?OZ;Uf m9=(RB)Pu;if(m3){u32 yu=Mg+mB;if(yu<yn){if(_V4[mK]){_U7(gA,nEv);_V4[mK]=at;}Uf nIo=(RH)Pu;nf(nIo,nIo+jx,md,yu,eD,UN,_YI,Um,M1,M,_YL,gk,W);GV}H6}ad{if(_V4[0]&&!eK){Em}nf(mJ,mF,md,Mg,eD,UN,_YI,Um,M1,M,_YL,gk,W);if(MG)LoadTwNRow(mX,mY,Um,n2);Gy if(MG){_U6(M6,iw);_U7(M6,iw);}H7}Uf inR=m3?m9:mJ,inI=m3?(m9+jx):mF;eN(inR,inI,N1,M1,gk,W,h,MT,ng,ml,mk);eM(inR,inI,N1,M1,gk,W,ml,mk,am);if(gk<jv)Pb;Uf m8=inR,Me=inI;if(_W4||eK){Mk(inR,inI,N1,W,W,n2,mX,mY,sc5,ml,mk,MG);if(MG&&n2!=0u){_U6(w5,iw);_U7(w5,iw);}}ad{RawApplyTwN(inR,inI,reB,imB,N1,W,n2,mX,mY,sc5,m8,Me);}Uf tmpR=(m8==reB)?mJ:reB;if(N1==4u)RawFft1D_N4(m8,Me,W,ml,mk);q2h(N1==8u)RawFft1D_N8(m8,Me,W,ml,mk);q2h(R7)my(m8,Me,W,W,ml,mk,am);ad yD(m8,Me,W,W,ml,mk,am);_Y1 rc=YW(S>>6u);ol{Uf MM=m3?m9:tmpR;if(m3&&m8==m9){Cu Me=mF;}ad{Fo}if(eK&&_V4[0]){ZQ;_V4[0]=at;}MD(MM,m8,Me,ml,S);if(eK){Fl}Fn mn baseO=mg(MR+mf)RM(lf*M);q4m _U5(oGm+baseO,MM,0,YO(N1),YO(M>>2u),0,YO((N2-1u)*(M>>2u)));ad{Gx a5 n1 q3n)_U5(oGm+baseO+q47*(lf*M)+h*(2u*gk),MM+n1*(2u*W),0,YO(M1),mz,0,mW);}}ad{if(Pg){Uf stR=m8,stI=Me;if(m3&&m8!=m9){stR=m9;stI=m9+jx;gL(stR,m8,MV,rc);gL(stI,Me,Mx,rc);Gp}ad{Fo}Fn mn b0=mg(2u*(MR+mf))RM M;mn b1=mg(2u*(MR+mf)+1u)RM M;ag h1=(2u*(MR+mf)+1u<td->B);q4m{HQ _U5(oGm+b0,stR,0,YO(N1),mz,0,mW);if(h1)_U5(oGm+b1,stI,0,YO(N1),mz,0,mW);}ad{Jj a5 n1 q3n){_U5(oGm+b0+q47*M+h*gk,stR+n1*W,0,YO(M1),mz,0,mW);if(h1)_U5(oGm+b1+q47*M+h*gk,stI+n1*W,0,YO(M1),mz,0,mW);}}}ad{Uf MM=m3?m9:tmpR;if(m3&&m8==m9){Cu Me=mF;}ad{Fo}MD(MM,m8,Me,ml,S);Fn mn baseO=mg(MR+mf)RM h7;q4m _U5(oGm+baseO,MM,0,YO(N1),YO(h7>>3u),0,YO((N2-1u)*(h7>>3u)));ad{Gx a5 n1 q3n)_U5(oGm+baseO+q47*h7+h*(2u*gk),MM+n1*(2u*W),0,YO(M1),mz,0,mW);}}}if(!eK)_U6(gA,ev);if(!m3)_U6(gS,iw);_V4[Mn]=am;}if(_V4[0]){if(!eK)_U7(gA,iw);if(!m3)ZQ;}if(_V4[1])_U7(gA,_YQ);}Og Pc mj(u32 hj,u32 gC,u32 eo,OF,Pf,Pz,ag nO,Uw,ZZ,iQ _W2){u32 mo=jv/N2;u32 aJ=eo*N1*M1;ww;FW pd;if(bBeg<bEnd){JU if(dt>aJ)dt=aJ;H3}}Og>P1 mM(UA,Oe md,mn u_,u32 bpStart,u32 cCnt,u32 mh,u32 hK,OS*td,ag reloadMetaAndH){ZV;a4 N=td->N,M q1j,Yc,gC=OX,q66 Gz a4 mB=2u*gC;Jk af ab sc3=nO?(j2/(bv(bq(N))*bv(bq(M)))):j2;a4 metaSz=Ma?n9:jz;a4 mm=(mh>metaSz)?(mh-metaSz):12800u;oe,mA=ub+mm;Oi*_V3=YP(mA),*gj=YP(mA+jB),*cNeg=YP(mA+jz);if(reloadMetaAndH)LoadStage3Meta<!bD>(ub,mA,M1,M,M,at,Ma);if(Ma){a4 cA=(Ov)+1u,nU=cCnt*cA,maxKS=(N2>>2u);IL u32 limK=(maxKS>jw)?jw:((maxKS<1u)?1u:maxKS);a5 k=1u;k<=limK;++k){Ju if(tw*bestDen>bestNum*wv){Ep if(tw==wv*mB)lL;}}u32 totalWork=nU*MY;a5 idx=hK;idx<totalWork;idx+=mB){u32 u=idx/MY,part=idx-u*MY;u32 mf=u/cA,sub=u-mf*cA;u32 k1B=(sub==0u||sub==(Ov))?sub:(N1-sub);ag selfSl=(sub==k1B);u32 kLim=selfSl?((sub==0u)?((PK)+1u):(PK)):N2;Hi if(k2S<k2E)ne<jt>(gl,h,q0l,sub,k1B,N,M,Um,k2S,k2E,UQ,cNeg);}e7;}HR u32 M4=(hK<cut)?(hK/(yv+1u)):(rem+(hK-cut)/yv);u32 g4=(hK<cut)?(hK-M4*(yv+1u)):((hK-cut)-(M4-rem)*yv);u32 grpSz=(hK<cut)?(yv+1u):yv;EJ u32 hPartF=(bD PA)*MW*M;ag canH=(OU)&&(MW>0u)&&(hPartF+8u*M+jv<=mm);u32 wa=canH?(mm-hPartF):mm;Lc if(canH){if(reloadMetaAndH)MJ<jt>(h,m6,k2S,MW,N,M,N1,sc3,ub,wa,hR,hNI,_V3,gj);a5 mf=0u;mf<cCnt;++mf)MF<jt>(gl,q0l,M4,k2S,MW,N,M,N2,gG,nO,ub,wa,hR,hNI);}q2h(MW>0u){a5 mf=0u;mf<cCnt;++mf)MI<jt>(gl,h,q0l,M4,N,M,Bh,Um,k2S,MW,gG,nO,sc3,ub,wa,_V3,gj);}}Og>P1 RunWavePipe6(UA,OK,Uw,mn m0,ab sc5,OS*td){yl;pV;tl;a4 N=td->N,M=td->M,Yc,gC=OX,q66 Gz oy;pC;oK;af iQ _W2=YO(_YI);a4 h0=eo>>1u,h1=eo-h0;af mn wsBase1=gO+mg(h0)*_YJ;if l9{a4 hK RP;Mi<jt>(gl,md,gO,MS(mV,h0,mh,at),hK,td);jk();Mi<jt>(gl,md,wsBase1,MS(mV+h0,h1,mh,at),hK,td);jk();mM<jt>(Wg,h0,mh,hK,td,am);jk();mM<jt>(gl,h,md,wsBase1,mV+h0,h1,mh,hK,td,at);jk();Mh<jt>(md,out,gO,PackS5(mV,0u,h0,0u,at),(mg(mh)<<j5)|hK,lq,sc5,td);jk();Mh<jt>(md,out,wsBase1,PackS5(mV+h0,0u,h1,0u,at),(mg(mh)<<j5)|hK,lq,sc5,td);e7;}y6;EZ EU EZ EU jk();}q3o GetTaskSlices(u32 tk,ag nd,u32 eo,OF,u32 yY,u32 mt,u32 outB[4],u32 outK1[4],u32&cnt){if(nd){Fe outB[0]=mf;outK1[0]=sub;cnt=1u;if(sub!=0u&&sub!=(Ov)){outB[1]=mf;outK1[1]=N1-sub;cnt=2u;}}ad{u32 u0=tk*yY;cnt=((mt-u0)>yY)?yY:(mt-u0);nV;i<cnt;++i){u32 u=u0+i;u32 k1=u/eo,mf=u-k1*eo;outB[i]=mf;outK1[i]=k1;}}}Og Pc C4(u32 p,u32 M0,u32 cP,ag nd,u32 eo,OF,Pf,Pz,u32 yY,u32 mt,ag nO,Uw,ZZ,iQ _W2){mn m4=jA,Mj=jA;u32 tot=0u;oJ;s R9 s){u32 tk=M0+2u*p+s;if(tk<cP){if(nd){Fe u32 k1p=Mu(sub,N1);mn pk=mg((mf<<5u)|k1p);if(tot<4u)m4|=(pk<<(tot*jw));ad Mj|=(pk<<((tot-4u)*jw));++tot;if(sub!=0u&&sub!=(Ov)){u32 k1b=N1-sub,k1bp=Mu(k1b,N1);mn pk2=mg((mf<<5u)|k1bp);if(tot<4u)m4|=(pk2<<(tot*jw));ad Mj|=(pk2<<((tot-4u)*jw));++tot;}}ad{u32 u0=tk*yY,cnt=((mt-u0)>yY)?yY:(mt-u0);nV;i<cnt;++i){u32 u=u0+i,k1=u/eo,mf=u-k1*eo;mn pk=mg((mf<<5u)|k1);if(tot<4u)m4|=(pk<<(tot*jw));ad Mj|=(pk<<((tot-4u)*jw));++tot;}}}}Mq<jt>(md,UN,N2,M1,tot,0u,tot*M1,_W2,1u,m4,Mj,nO);}Og Pc RunChunkCube(u32 uBeg,u32 uEnd,ag nd,u32 hj,u32 gC,u32 eo,OF,Pf,Pz,ag nO,Uw,ZZ,iQ _W2){if(uBeg>=uEnd)e7;u32 mo=jv/N2;if(!nd){u32 aJ=(uEnd-uBeg)*M1;ww;FW pd;if(bBeg<bEnd){u32 em=uBeg*M1+bBeg*mo,dt=uBeg*M1+bEnd*mo;if(dt>uEnd*M1)dt=uEnd*M1;H3}}ad{u32 cA=(Ov)+1u;u32 sl0=Z2DSlBefore(uBeg,cA,N1),slTot=Z2DSlBefore(uEnd,cA,N1)-sl0;u32 aJ=slTot*M1;ww;FW pd;if(bBeg<bEnd){JU if(dt>aJ)dt=aJ;mn m4=(mg(sl0)<<lu)|mg(N1);Mq<jt>(md,UN,N2,M1,slTot,em,dt,_W2,2u,m4,jA,nO);}}}Og>P1 RunWaveStage1to4(UA,Uw,mn m0,OS*td){ZV;yl;pV;tl PO Mv=((m0&j8)!=jA);a4 N=td->N,h7 q1j,q66 po;a4 Yc,gC=OX;Gz tK;af mn qk=(ot>=3u)?((ot==3u)?j5:lu):jA;af mn m5=(qk!=jA)?qk:(Mv?(mg(eo)*q5x):jA);a4 mG=Mv?M:0u;af mn _YJ=Mv?mD:(q4t(lf*M));af Os=(qk!=jA)?qk:(Mv?m5:((Pg)?(q4t M):mg(M)));a4 _YI=Mv?M:((Pg)?M:(2u*M));af iQ _W2=YO(_YI)PO nd=(!bD&&gG==3u);Jk af ag Mz=(nd||Ma);a4 yY=Mz?1u:((M1*N2<jv)?(jv/(M1*N2)):1u);a4 mt=Mz?(eo*((Ov)+1u)):(eo*N1);a4 M_=(mt+yY-1u)/yY;a4 zStep=(M>jC)?jB:jC;a4 metaSz=nd?(jz+4u*zStep):(Ma?n9:jz);a4 mm=(mh>metaSz)?(mh-metaSz):12800u;a4 hCacheF=bD?(2u*N2*M):(N2*M)PO y_=(!Mz)&&(OU)&&(hCacheF+8u*M+jv<=mm)PO M8=(Mz||!y_)&&(M_<2u*gC);a4 wz=(M8&&Mz&&mt>=9u&&N2>=j1)?3u:1u;if l9{a4 hK RP,mB=2u*gC;a4 hj=hK>>1u,subId=hK&1u q3a sc3=nO?(j2/(bv(bq(N))*bv(bq(h7)))):j2;Mi<jt>(gl,md,gO,m0,hK,td);q3e ay(i6,_W9::j7(0x02u,_W9::lD));u32 gc=M_/gC,dq=M_%gC;u32 M0=hj*gc+((hj<dq)?hj:dq);u32 cP=M0+gc+((hj<dq)OD);Ib oe,mA=ub+mm;Oi*_V3=YP(mA),*gj=YP(mA+jB);JH Oi*g5=YP(mA+jz+2u*zStep),*g6=YP(mA+jz+3u*zStep);if(M8||M2>0u)LoadStage3Meta<!bD>(ub,mA,M1,M,h7,nd,Ma);a4 mH=y_?(mm-hCacheF):mm;Uf Md=ub+mH,Mf=Md+N2*M;if(M8){a4 maxKS=Mz?(N2>>2u):(PK);a5 st=0u;st<wz+2u;++st){if(st>=1u&&st<=wz){u32 cIdx=st-1u;u32 uBeg=(cIdx*mt)/wz,uEnd=((cIdx+1u)*mt)/wz;u32 nU=uEnd-uBeg;if(nU>0u){if(!Mz&&OU&&eo>=2u&&wz==1u&&mB>=N1){HR u32 M4=(hK<cut)?(hK/(yv+1u)):(rem+(hK-cut)/yv);u32 g4=(hK<cut)?(hK-M4*(yv+1u)):((hK-cut)-(M4-rem)*yv);u32 grpSz=(hK<cut)?(yv+1u):yv;EJ u32 hPartF=(bD PA)*MW*M;if(MW>0u&&hPartF+8u*M+jv<=mm){u32 wa=mm-hPartF;Lc MJ<jt>(h,m6,k2S,MW,N,M,N1,sc3,ub,wa,hR,hNI,_V3,gj);a5 mf=0u;mf<eo;++mf)MF<jt>(gl,md,gO,mV,mf,td->B,M4,k2S,MW,N,M,N2,gG,nO,ub,wa,hR,hNI,qk);}q2h(MW>0u){a5 mf=0u;mf<eo;++mf)MI<jt>(Wg,mf,td->B,M4,N,M,Bh,Um,k2S,MW,gG,UQ,qk);}}ad{IL a5 k=1u;k<=(maxKS>jw?jw:(maxKS<1u?1u:maxKS));++k){Ju if(tw*bestDen>bestNum*wv){Ep if(tw==wv*mB)lL;}}u32 totalWork=nU*MY;a5 idx=hK;idx<totalWork;idx+=mB){u32 u=uBeg+(idx/MY),part=idx%MY;if(Mz){u32 cA=(Ov)+1u,mf=u/cA,sub=u-mf*cA;u32 k1B=(sub==0u||sub==(Ov))?sub:(N1-sub);ag selfSl=(sub==k1B);u32 kLim=selfSl?((sub==0u)?((PK)+1u):(PK)):N2;Hi if(k2S<k2E){if(nd)RunStage3Z2D<jt>(Wg,mf,sub,k1B,N,h7,M,Bh,Um,k2S,k2E,nO,sc3,ub,mm,Mw,wQ,gj,_V3,g5,g6,mD,m5,mG);ad ne<jt>(Wg,mf,td->B,sub,k1B,N,M,Um,k2S,k2E,UQ,YP(Mw));}}ad{u32 M3=u/eo,mf=u-M3*eo;u32 k2S=(part*N2)/MY,k2E=((part+1u)*N2)/MY;if(k2S<k2E)MI<jt>(Wg,mf,td->B,M3,N,M,Bh,Um,k2S,k2E-k2S,gG,UQ,qk);}}}}}jk();}e7;}q2h(M2>0u){u32 cachedK1=nF;
#pragma unroll(1)
a5 p=0u;p<M2;++p){u32 tk=M0+2u*p+subId;ag active=(tk<cP);u32 slB[4],yr[4],slCnt=0u;py{GetTaskSlices(tk,Mz,eo,N1,yY,mt,slB,yr,slCnt);if(y_&&yr[0]!=cachedK1){u32 m6=Mt(yr[0],N1);Ha cachedK1=yr[0];}}ao(aZ);py{if(Mz){u32 k1B=(slCnt==2u)?yr[1]:yr[0];ag selfSl=(yr[0]==k1B);u32 kLim=selfSl?((yr[0]==0u)?((PK)+1u):(PK)):N2;if(nd)RunStage3Z2D<jt>(Wg,slB[0],yr[0],k1B,N,h7,M,Bh,Um,0u,kLim,nO,sc3,ub,mm,Mw,wQ,gj,_V3,g5,g6,mD,m5,mG);ad ne<jt>(Wg,slB[0],td->B,yr[0],k1B,N,M,Um,0u,kLim,UQ,YP(Mw));}q2h(y_){nV;i<slCnt;++i){if(yr[i]!=cachedK1){u32 m6=Mt(yr[i],N1);Ha cachedK1=yr[i];}MF<jt>(gl,md,gO,mV,slB[i],td->B,yr[i],0u,N2,N,M,N2,gG,nO,ub,mH,Md,Mf,qk);}}ad{nV;i<slCnt;++i){MI<jt>(Wg,slB[i],td->B,yr[i],N,M,Bh,Um,0u,N2,gG,UQ,qk);}}}pG;ay(i6,_W9::j7(0x02u,bY));}}jk();e7;}y6;u32 gc=M_/gC,dq=M_%gC;u32 M0=hj*gc+((hj<dq)?hj:dq);u32 cP=M0+gc+((hj<dq)OD);Ib ao(_W9::lD);ay(i9,_W9::j7(0x0u,_W9::la));ao(_W9::la);if(M8){a5 st=0u;st<wz+2u;++st){if(st<wz){u32 uBeg=(st*mt)/wz,uEnd=((st+1u)*mt)/wz;GI}if(st>=2u){u32 c4=st-2u;u32 uBeg=(c4*mt)/wz,uEnd=((c4+1u)*mt)/wz;GI}jk();}e7;}q2h(M2>0u){C4<jt>(0u,M0,cP,Mz,eo,Um,M1,yY,mt,nO,md,UN,_W2);L0
#pragma unroll(1)
a5 p=0u;p<M2;++p){if(p+1u<M2){C4<jt>(p+1u,M0,cP,Mz,eo,Um,M1,yY,mt,nO,md,UN,_W2);L0}ao(bY);C4<jt>(p,M0,cP,Mz,eo,Um,M1,yY,mt,nO,md,UN,_W2);}}jk();}Og>aj OA RunPropCubeM64Raw(UA,OK,gn rawWs,OS*td){Et a4 N=td->N,h7 q1j;a4 q66 po;a4 wsBatches=td->l6,gC=OX,ep=td->l7;a4 wsMode=ot;a4 Yc;Gz af ag useOutAsWs=(wsMode!=0u);oy;pU;Oe md=Rb(useOutAsWs?out:rawWs);OT kUbCapF=48640u q3a sc5=j2;if l8{Ij gY ab*l1WN2=Rg(jA);gY ab*l1W64F=Rg(49152ULL);if(Pr)_EO(l1WN2,q2m(_CD<jw>::yg),0,1,96,Ys);q2h(N2==j1)_EO(l1WN2,q2m(_CD<j1>::yg),0,1,384,Ys);ad _EO(l1WN2,q2m(_CD<jv>::yg),0,1,1536,Ys);_EO(l1W64F,q2m(_CD<jv>::yg),0,1,1536,Ys);_EO(l1W64F+nn,q2m(_CD<jv>::yg),0,1,lG,Ys);_U6(ij,_YU);js(j8);HP _U7(ij,_YU);}a5 mV=0u;mV<ep;mV+=wsBatches){if(mV>0u)jk();u32 eo=((ep-mV)>wsBatches)?wsBatches:(ep-mV);mn gO=useOutAsWs?(mg(mV)*_YJ):jA;if((bD||Pg)&&wsMode<2u&&((N>=jB&&eo>=2u)||(N==jC&&eo>=4u))&&(2u*gC)>=N1){RunWavePipe6<jt>(Ug,md,gO,MS(mV,eo,kUbCapF,at),sc5,td);continue;}RunWaveStage1to4<jt>(gl,h,md,gO,MS(mV,eo,kUbCapF,at),td);if l9{u32 hK RP;Mh<jt>(md,out,gO,PackS5(mV,0u,eo,(wsMode>=3u)?((wsMode==3u)?2u:4u):0u,at),(mg(kUbCapF)<<j5)|hK,lq,sc5,td);}}q3e}
#undef mb
#undef mc
#undef md
#undef me
#undef mf
#undef mg
#undef mh
#undef mi
#undef mj
#undef mk
#undef ml
#undef mm
#undef mn
#undef mo
#undef mp
#undef mq
#undef mt
#undef mx
#undef mC
#undef mE
#undef mF
#undef mG
#undef mP
#undef mS
#undef mV
#undef mX
#undef m0
#undef m6
#undef Mc
#undef M0
#undef M2
#undef nb
#undef nc
#undef ne
#undef ng
#define YH static __aicore__ __attribute__((noinline))
#define Y4 copy_gm_to_cbuf_multi_nd2nz_b16
#define Y8 copy_gm_to_cbuf
#define Y6 copy_matrix_cc_to_gm
#define Y7 copy_matrix_cc_to_cbuf
#define Wf load_cbuf_to_ca
#define Y0 load_cbuf_to_cb
#define YI reinterpret_cast<__ubuf__ uint16_t *>
#define YJ reinterpret_cast<__cbuf__ half *>
#define YK reinterpret_cast<__gm__ half *>
#define YG QuantMode_t::F322F16
#define YE PipeBarrier<PIPE_ALL>
#define YF PipeBarrier<PIPE_M>
#define YC ffts_cross_core_sync
#define YD AscendC::GetffstMsg
#define YB scatter_vnchwconv_b16
#define Y5 reinterpret_cast<uint64_t>
#define Y2 EVENT_ID1
by iQ jn(ab v){if(v==j4)e7 0u;iQ sign=(v<j4)?0x8000u:0u;j6 d=(v<j4)?-e5<j6>(v):e5<j6>(v);int exp=0;aE(d>=2.0){d*=0.5;++exp;}aE(d<1.0){d*=2.0;--exp;}int hExp=exp+15;if(hExp<=0)e7 sign;if(hExp>=31)e7 a_(sign|0x7C00u);int mant=e5<int>((d-1.0)*1024.0+0.5);if(mant>=lE){mant=0;++hExp;}e7 a_(sign|(hExp<<10)|(mant&0x3FF));}q3o uW{q5w _X8(i9,_X9(0x0u,_W9::la));ao(_W9::la);q5w}q3o cJ(Po d,Pa s,Yu K){_W9::l3 p;p.lQ=YO(K);p.lV=(U64(M)<<lu)|U64(K);_W9::l5(d,s,p);}q3o g8(q4b d,Pa s,u32 K,u32 N){_W9::l3 p;p.lQ=YO(N);p.lV=(U64(K)<<lu)|U64(N);uN;_W9::l4(d,s,p);}aj by iQ kFlagS4=8u;aj by iQ kFlagS5=9u;
#undef _W2
#define _HO iw
#define _HP Y2
#define _HQ YU
#define _HR YS
#define _HS YT
#define _HT YV
#define _HU P_U2G
#define _HV Y8
#define _HW Wf
#define _HX Y0
#define _HY ik
#define _HZ iO
kV C6{iQ wc[ly];iQ ws[ly];};aj by C6 MakeHhs128CE(){C6 t{};iQ c8[lj]{},s8[lj]{};nV;i<jy;++i){c8[i]=jn(ji(i,jy)*Bw);s8[i]=jn(jl(i,jy)*Bw);}iQ p18=jn(Bw),m18=jn(-Bw);oc;r q3g r){yk;c<jy;++c){P4(r*c)&127u,pos=(c>>4u)*jB+r*jw+(c&15u);t.wc Rz c8 RN t.ws Rz(r==0u)?((c&1u)?m18:p18):s8 RN}}e7 t;}an Rn Hhs128Holder{q3d C6 val=MakeHhs128CE();};an<int=0 Pc RevRightPairStep1(Oz tmpA,Oz srcA,Oz tmpB,Oz srcB){Gq
#pragma unroll
nV;Pe){Oh Y5(srcA+i*jy+jv);dL[i]=Y5(tmpA+i*j1);}GR
#pragma unroll
nV;Pe){Oh Y5(srcA+(jw+i)*jy+jv);dL[i]=Y5(tmpA+i*j1+jw);}GR
#pragma unroll
nV;Pe){Oh Y5(srcB+i*jy+jv);dL[i]=Y5(tmpB+i*j1);}GR
#pragma unroll
nV;Pe){Oh Y5(srcB+(jw+i)*jy+jv);dL[i]=Y5(tmpB+i*j1+jw);}GR}an<int=0 Pc RevRightStep2(Oz dst,Oz tmp){Gq
#pragma unroll
a5 g=0u;g P9 g){
#pragma unroll
o9;j P0 j)sL[j]=Y5(tmp+((jv-g*jw-j)&63u)*j1);
#pragma unroll
nV;Pe)dL[i]=Y5(dst+i*jv+g*jw);B2 YB(UP,2,64,1);}}an<int=0 Pc RevRight16x64H(q0i,Oz tmp){Gq
#pragma unroll
nV;Pe){Oh Y5(src+i*jy+jv);dL[i]=Y5(tmp+i*jw);}B2 YB(UP,4,16,1)q39
#pragma unroll
a5 g=0u;g P9 g){
#pragma unroll
o9;j P0 j)sL[j]=Y5(tmp+((jv-g*jw-j)&63u)*jw);
#pragma unroll
nV;Pe)dL[i]=Y5(dst+i*jv+g*jw);B2 YB(UP,1,0,0);}}an<int=0 Pq HHS128_Fp16(UA,OK,OS*td){a4 PB B,OI,gC=OX;if l8{Ij y6;Pa l1Wc=YJ(jA);Pa l1Ws=YJ(n5);Pa l1X=YJ(nt);Pa l1Mid=YJ(nD);Pa l1X2=YJ(98304ULL);Po l0A=e8<Po>(jA);uv;pA;_HV(l1Wc,q2m(Hhs128Holder<Od wc),0,1,lG,Ys);_HR(ij,_HO);js(j8);wn;Ry fGmH=YK(gl),*oGmH=YK(out);ag wcRdy=at,wsIssued=at,wsRdy=at,p2Rdy=at,p4Rdy=at;
#pragma unroll(1)
a5 b=hj;q5e gC){Ld Pa curX=(b==hj)?l1X:l1X2;if(b==hj){Y4(l1X,fGmH+U64(b)*n5,0,1,lj,lj,0,lj,lj,1,0);_HR(ij,iW);}if(!wsIssued){_HV(l1Ws,q2m(Hhs128Holder<Od ws),0,1,lG,Ys);_HR(ij,_HP);wsIssued=am;}if(b>hj){_HS(gQ,gT);_HS(gU,gT);}Jv if(!wcRdy){_HS(ij,_HO);wcRdy=am;}cJ(l0A,l1Wc,jv,jy);_HS(ij,iW);g8(l0B,curX,jy,jy);if(b+gC<B)_HR(i8,gT);Jl if(!p2Rdy){_HX(l0B+mR,l1Wc,0,32,1,UD);}Jm RF(l0C,l0A,l0B,64,lj);_HR(ib,_HO);if(!wsRdy){_HS(ij,_HP);wsRdy=am;}cJ(l0A+j3,l1Ws,jv,jy);Jn if(!p2Rdy){_HX(l0B+nw,l1Ws,0,32,1,UD);p2Rdy=am;}_HS(ib,_HO);HG _HR(gU,_HO);_HR(cS,_HO);_HS(h3,_HP);RF(l0C+j3,l0A+j3,l0B,64,lj);_HR(gQ,_HO);_HR(ib,_HP);_HS(ib,_HP);Hj Gk _HS(gQ,_HO);_HS(cS,_HO);cJ(l0A,l1Mid,jv,jy);Jl _HS(cS,_HP);cJ(l0A+j3,l1Mid+j3,jv,jy);Jn _HS(gU,_HO);Jm Bc(l0C,l0A,l0B+mR);Gl Bc(l0C+jx,l0A+j3,l0B+nw);_HR(ib,_HP);_HS(ib,_HO);TN(er,l0C);_HS(ib,_HP);TN(er+jx,l0C+jx);Y_;_HR(gU,iW);_HS(gU,_HP);Bc(l0C+j3,l0A+j3,l0B+mR);_HR(ib,ia);Bc(l0C+nn,l0A,l0B+nw);_HR(gQ,ia);_HR(ib,iW);_HS(ib,ia);TN(er+j3,l0C+j3);_HS(ib,iW);TN(er+nn,l0C+nn);YC(i9,YD(0x02u,kFlagS4));_HR(gU,ia);wl;g8(l0B,l1Wc,jv,jy);g8(l0B+j3,l1Ws,jv,jy);if(!p4Rdy){_HW(l0A+mR,l1Wc,0,32,1,Uu);_HW(l0A+nw,l1Ws,0,32,1,Uu);p4Rdy=am;}if(b+gC<B){_HS(i8,gT);Y4(l1X2,fGmH+U64(b+gC)*n5,0,1,lj,lj,0,lj,lj,1,0);_HR(ij,iW);}_HS(gQ,ia);ao(aZ);TZ(l1X,er);_HR(ij,_HO);TZ(l1X+jx,er+jx);_HR(ij,_HP);_HS(ij,_HO);cJ(l0A,l1X,jv,jv);Jl _HS(ij,_HP);cJ(l0A+jx,l1X+jx,jv,jv);Jn _HS(gU,iW);Jm RF(l0C,l0A,l0B,64,64);_HS(gU,ia);_HS(h3,_HP);RF(l0C+j3,l0A+jx,l0B+j3,64,64);ao(kFlagS5);TZ(l1X+j3,er+j3);_HR(ij,_HO);TZ(l1X+nn,er+nn);_HR(ij,_HP);_HS(ij,_HO);cJ(l0A+j3,l1X+j3,jv,jv);Jl _HS(ij,_HP);cJ(l0A+nn,l1X+nn,jv,jv);Jn Jm YF();TE(l0C+j3,l0A+j3,l0B,64);Gl TE(l0C,l0A+nn,l0B+j3,64);_HR(gQ,_HP);_HR(ib,_HP);_HS(ib,_HO);Hj _HR(cS,_HO);_HS(ib,_HP);HG Gk _HS(gQ,_HP);_HS(cS,_HO);g8(l0B+j3,l1Mid+j3,jv,jy);_HR(h3,iW);_HS(gU,_HP);_HS(h3,iW);RF(l0C,l0A+nw,l0B+j3,lj,64);_HS(cS,_HP);g8(l0B,l1Mid,jv,jy);_HR(h3,ia);_HS(h3,ia);YF();TE(l0C,l0A+mR,l0B,lj);if(b+gC<B)_HR(gQ,gT);_HR(ib,ia);_HS(ib,ia);Y6(er,l0C,0,lj,lj,lj,lj,0,YG,0,YL);if(b+gC<B)_HR(gU,gT);}q5w e7;}a4 hK RP,aic=hK>>1u,sub=hK&1u;Oz ub=e8<Oz>(j9);jb();_HY(_HZ,_HZ);Oz p0H=ub,*p1H=ub+jx,*su=ub+j3,*du=ub+nn,*h64H=ub+mR;Oz ac=ub+16640u,*bd=ub+18688u,*amc=ub+20736u,*bmd=ub+22784u;Oz hpA=ub+24832u,*cY=ub+26880u,*hpB=ub+28928u,*hpB2=ub+30976u,*hm=ub+33024u;Oz acc=ub+35072u,*ass=ub+37120u,*asc=ub+39168u,*acs=ub+41216u;Oz t0=ub+43264u,*t1=ub+45312u,*t2=ub+47360u,*t3=ub+49408u;Ry hGm=YK(h),*oGmH=YK(out);ae s14H=b_(ut),zH=b_(j4);ag hCached=at;u32 cm=sub*jz;
#pragma unroll(1)
a5 b=aic;q5e gC){Ld if(!hCached||Bh>1u){u64 cD Ra jA:(U64(b)*n5);oq{_HT(p0H,hGm+cD,UV);_HT(p1H,On 97ULL*mO,0,1,248,0,0);_HT(h64H,On mT*mO,0,1,8,0,0);}ad{_HT(p0H,On j5*mO,UV);_HT(p1H,On 65ULL*mO,UV);}_HR(gv,_HO);_HS(gv,_HO);gy(p0H,p0H,s14H,32 aa;gy(p1H,p1H,s14H,32 aa q39
#pragma unroll(4)
oc;r<j1;++r){aK(su+r*jy,p0H+r*jy,p1H+(31u-r)*jy,1 a9;aX(du+r*jy,p0H+r*jy,p1H+(31u-r)*jy,1 a9;}_HQ();_HY(jA,jo);S9(YP(ac),YP(su),32);S9(YP(amc),YP(du),32);_HY(_HZ,_HZ);RevRightPairStep1(t0,su,t2,du)q39 RevRightStep2(bd,t0);RevRightStep2(bmd,t2)q39 aK(hpA,ac,bd,16 a9;aX(hm,amc,bmd,16 a9 q39 aW(cY,hpA,zH,16 aa q39 _HY(j8,j8);aW(hpA,ac,zH,16 aa;aW(cY,bd,zH,16 aa;Ao(hm,zH,16);_HY(_HZ,_HZ)q39 oq{aW(hpB,hpA,zH,16 aa;aW(hpB2,cY,zH,16 aa;gy(su+jy,h64H,s14H,1 aa;aW(su,p0H,zH,1 aa q39 RevRight16x64H(t0,su,t2)q39 _HY(jA,_HZ);aK(hpA,su,t0,1 a9;aK(cY,su+jy,t0+jv,1 a9;Ao(hm,zH,1)q39 aW(hpB,cY,zH,1 aa;aW(hpB2,hpA,zH,1 aa q39 _HY(jA,j8);aW(hpA,su,zH,1 aa;aW(cY,t0+jv,zH,1 aa;aW(hpB,su+jy,zH,1 aa;aW(hpB2,t0,zH,1 aa;_HY(_HZ,_HZ)q39}hCached=am;_HR(gF,_HO);_HS(gF,_HO);}Oz curHpB=(sub==0u)?hpB:hpA;Oz curHpB2=(sub==0u)?hpB2:cY;ao(bY);_HT(acc,er+cm,q0f);_HR(gv,_HO);_HT(ass,er+jx+cm,q0f);_HR(gv,_HP);_HS(gv,_HO);aA(t0,acc,hpA,16 a9;aA(t3,acc,hm,16 a9;_HS(gv,_HP);aA(t1,ass,hm,16 a9;aA(t2,ass,cY,16 a9 q39 aX(acc,Ye,16 a9;_HR(ie,_HO);aX(ass,ZD,16 a9;_HR(ie,_HP);_HS(ie,_HO);_HU(er+cm,acc,q0f);_HS(ie,_HP);_HU(er+jx+cm,ass,q0f);pG;Zr;ao(kFlagS4);_HT(asc,er+j3+cm,q0f);_HR(gv,_HO);_HT(acs,er+nn+cm,q0f);_HR(gv,_HP);_HS(gv,_HO);aA(t0,asc,curHpB,16 a9;aA(t3,asc,hm,16 a9;_HS(gv,_HP);aA(t1,acs,hm,16 a9;aA(t2,acs,curHpB2,16 a9 q39 aK(asc,Ye,16 a9;_HR(ie,_HO);aK(acs,ZD,16 a9;_HR(ie,_HP);_HS(ie,_HO);_HU(er+j3+cm,asc,q0f);_HS(ie,_HP);_HU(er+nn+cm,acs,q0f);pG;YC(i6,YD(0x02u,kFlagS5));if(b+gC<B){_HR(gA,_HP);_HS(gA,_HP);}}q5w}
#define R28_PI(i,N1) (((i)==0u)?0u:(((i)==1u)?((N1)>>1u):(((i)&1u)?((N1)-((i)>>1u)):((i)>>1u))))
#define R28_INV_PI(p,N1) (((p)==0u)?0u:(((p)==((N1)>>1u))?1u:(((p)<((N1)>>1u))?((p)<<1u):((((N1)-(p))<<1u)+1u))))
an<OF>kV el{iQ hC[N1*N1];iQ hS[N1*N1];iQ hNS[N1*N1];iQ hNC[N1*N1];};an<OF>by el<N1>MakeCubeWH_R28CE(){el<N1>t{};iQ cH[N1]={},sH[N1]={},nsH[N1]={},ncH[N1]={};nV;i q2s i){ab cv=ji(i,N1)*ut,sv=-jl(i,N1)*ut;cH[i]=jn(cv);sH[i]=jn(sv);nsH[i]=jn(-sv);ncH[i]=jn(-cv);}oc;r q2s r){u32 pr=R28_PI(r,N1);yk;c q2s c){P4(pr*c)&(N1-1u),ph=(c>>4u)*(N1*jw)+r*jw+(c&15u);t.hC[ph]=cH RN t.hS[ph]=sH RN t.hNS[ph]=nsH RN t.hNC[ph]=ncH RN}}e7 t;}an<OF>kV Bo{q3d el<N1>val=MakeCubeWH_R28CE<N1>();};an<OF,Pf>kV yI{iQ mC[N1*N2*N2];iQ mS[N1*N2*N2];iQ mNS[N1*N2*N2];};an<OF,Pf>by yI<Um>MakeWTw_R28CE(){yI<Um>t{};OT N=N1*N2;by ab sc=(Pr)?ut:Bw;iQ cL[N]={},sL[N]={},nsL[N]={};nV;i<N;++i){ab cv=ji(i,N)*sc,sv=-jl(i,N)*sc;cL[i]=jn(cv);Oh jn(sv);nsL[i]=jn(-sv);}nV;i q2s i){u32 pi=R28_PI(i,N1);oc;r<N2;++r){yk;c<N2;++c){P4(r*c*N1+pi*c)&(N-1u);u32 pos=i*(N2*N2)+(c>>4u)*(N2*jw)+r*jw+(c&15u);t.mC Rz cL RN t.mS Rz sL RN t.mNS Rz nsL RN}}}e7 t;}an<OF,Pf>kV ca{q3d yI<Um>val=MakeWTw_R28CE<Um>();};an<OF Pc LdW1L0A(Po l0A,Pa l1W,Or){OT wSq=N1*N1 P_(R7){if(inv){An(l0A,l1W,0,1);An(l0A+wSq,l1W+wSq,0,1);An(l0A+2u*wSq,l1W+2u*wSq,0,1);An(l0A+3u*wSq,l1W+3u*wSq,0,1);}ad{Aw(l0A,l1W);Aw(l0A+wSq,l1W+wSq);Aw(l0A+2u*wSq,l1W+2u*wSq);Aw(l0A+3u*wSq,l1W+3u*wSq);}}ad{if(inv){An(l0A,l1W,0,4);An(l0A+wSq,l1W+wSq,0,4);An(l0A+2u*wSq,l1W+2u*wSq,0,4);An(l0A+3u*wSq,l1W+3u*wSq,0,4);}ad{
#pragma unroll
oU;Pt){AH(l0A+k*wSq,l1W+k*wSq);AH(l0A+k*wSq+jC,l1W+k*wSq+ju);}}}}an<u32 K,u32 N Pc da(q4b dst,Pa src){by k_ nBlk=YW(N>>4u)P_(K==jw){Y0(q07,0,nBlk,1,Uu);}ad{Y0(q07,0,nBlk,2,Uu);Y0(dst+jw*N,src+ju,0,nBlk,2,Uu);}}q3o SfM2M1_30(u32 q){t9 YS(ij,iw);ad tZ YS(ij,Y2);ad tY YS(ij,ia);ad YS(ij,iW);}q3o c7(u32 q){t9 YT(ij,iw);ad tZ YT(ij,Y2);ad tY YT(ij,ia);ad YT(ij,iW);}q3o c9(u32 q){t9 YS(i8,iw);ad tZ YS(i8,Y2);ad tY YS(i8,ia);ad YS(i8,iW);}q3o ja(u32 q){t9 YT(i8,iw);ad tZ YT(i8,Y2);ad tY YT(i8,ia);ad YT(i8,iW);}an<OF Pc LdN1St28(Pa dst,Ry wsIn,u64 off,u64 imDIn,u32 n1StIn){OT gV=ju,gD=N1*gV;if(n1StIn<=yd){Y4(dst,wsIn+off,0,1,N1,gV,0,YO(n1StIn),N1,1,0);Y4(dst+gD,wsIn+off+imDIn,0,1,N1,gV,0,YO(n1StIn),N1,1,0);}ad{jr(Rg(dst),Rb(wsIn+off),0,1,N1,gV>>1u,0,YO(n1StIn>>1u),N1,1,0);jr(Rg(dst+gD),Rb(wsIn+off+imDIn),0,1,N1,gV>>1u,0,YO(n1StIn>>1u),N1,1,0);}}
#define ra u32
#define rc dcTmp
#define rd halfN2
#define re repH
#define rf l1In
#define rg tBeg
#define rh sIdx
#define rj nPairs
#define rk grs
#define rl U64
#define rm isP4
#define rn l1Mid
#define ro l0A
#define ru RevStrip28
#define rw uIdx
#define rx hStripBaseH
#define ry dcGain
#define rz mad
#define rA l1FNS
#define rB hasNext
#define rC SfM2M1_30
#define rD u64
#define rE totalSteps
#define rF l0C1
#define rG l0C0
#define rH gapInBlk
#define rI cacheEnd
#define rM step
#define rO imD
#define rP selfC
#define rR off0
#define rS nRows
#define rT m2Fl
#define rU l1FC
#define rV gapH
#define rX totalP
#define rY lenHBlk
#define rZ batchR
#define r3 batchK
#define r4 l0Cc
q3o dp(Po d,Pa q,Or){if(inv){An(d,q,0,2);An(d+jB,q+jC,0,2);}ad{AH(d,q);AH(d+jB,q+ju);}}an<ra N1 Pc LdW1F_R106(Po l0A,Pa l1W,Or,ag iR){q36(R7){ra o2=iR?jC:ju,o3=iR?n4:0u;if(inv){An(l0A,l1W,0,1);An(l0A+ju,l1W+jC,0,1);An(l0A+jC,l1W+o2,0,1);An(l0A+n4,l1W+o3,0,1);}ad{Aw(l0A,l1W);Aw(l0A+ju,l1W+jC);Aw(l0A+jC,l1W+o2);Aw(l0A+n4,l1W+o3);}}ad{dp(l0A,l1W,inv);dp(l0A+jC,l1W+jz,inv);if(iR){dp(l0A+jz,l1W+jz,inv);dp(l0A+np,l1W+n9,inv);}ad{dp(l0A+jz,l1W+jB,inv);dp(l0A+np,l1W,inv);}}}an<ag bz,ra N1,ra kPreM,ag kSg=at Pc FusedRow_28(Ry fGmH,Ry gw,Pa rf[4],Pa l1WTw,Po ro,q4b l0B,q2y l0C,ra rg,ra nS,UO,ag sig6=at){Ph*jw,cA=N1>>4u,totN=ju,gD=N1*ju,cIm=N1*jw,m2=2u*N1;by rD ii=e5<rD>(M)*e5<rD>(M);by iQ rY=YO(M>>4u),rH=YO(15u*(M>>4u))q3p nS1=nS*cA,ge=(nS1<kPreM)?nS1:kPreM;a8 k=0u;k<ge;++k){ra ks=rg+(k/cA),kSub=(cA==1u)?0u:(k&(cA-1u));ra kb=ks>>4u,kn2=ks&15u,kRow=kSub*ju+kn2;ov{rD b0=rl(2u*kb)*ii+rl(kRow)*M,b1=kSg?b0:(b0+ii);w7(rf[k],fGmH+b0);w7(rf[k]+gD,fGmH+b1);}ad{rD rb=rl(kb)*dC+rl(kRow)Rm;w7(rf[k],gw+rb);w7(rf[k]+gD,gw+rb+rO);}rC(k);}ov{if(nS1<=ge){if(sig6)WQ;GG}}ra fl=0u,rT=0u;
#pragma unroll(1)
a8 ti=0u;ti<nS1;++ti){ra sl=ti&1u,q=ti&3u;OW Y2:iw;if(ti+ge<nS1){ra pq=(ti+ge)&3u;if(rT&(1u<<pq)){ja(pq);rT&=~(1u<<pq);}ra nk=ti+ge,ns=rg+(nk/cA),nSubI=(cA==1u)?0u:(nk&(cA-1u));ra nb=ns>>4u,nn2=ns&15u,nRow=nSubI*ju+nn2;ov{rD nb0=rl(2u*nb)*ii+rl(nRow)*M,nb1=kSg?nb0:(nb0+ii);w7(rf[pq],fGmH+nb0);w7(rf[pq]+gD,fGmH+nb1);}ad{rD nrb=rl(nb)*dC+rl(nRow)Rm;w7(rf[pq],gw+nrb);w7(rf[pq]+gD,gw+nrb+rO);}rC(pq);ov{if(sig6&&(ti==0u))WQ;}}ad ov{if(ti+ge==nS1)Y8(l1WTw,q2m(ca<N1,jw Od mC),0,1,YO((3u*N1*ju)>>4u),Ys);}ra cs=rg+(ti/cA),cSub=(cA==1u)?0u:(ti&(cA-1u));ra bL=cs>>4u,n2=cs&15u,row0=cSub*ju+n2;pE{YT(gQ,ev);tJ;}E6 da<N1,totN>(bCur,rf[q]);da<N1,totN>(bCur+gD,rf[q]+gD);c9(q);rT|=(1u<<q);YS(h3,ev);pD{YT(gU,ev);tD;}YT(h3,ev);rz(r4,ro,bCur,m2,m2,totN,Y3,1);YS(gQ,ev);uk;YS(ib,ev);YT(ib,ev);ov{rD rBase=rl(bL)*dC+rl(row0)Rm;Y6(gw+rBase,r4,0,totN,N1,rk,m2,0,YG,0,Up);Y6(gw+rBase+rO,r4+cIm,0,totN,N1,rk,m2,0,YG,0,Up);}ad{rD b0=rl(2u*bL)*ii+rl(row0)*M,b1=b0+ii;Y6(fGmH+b0,r4,0,totN,N1,M,m2,0,YG,0,Up)P_(!kSg)Y6(fGmH+b1,r4+cIm,0,totN,N1,M,m2,0,YG,0,Up);}YS(gU,ev);IC}a8 q=0u;PE)if(rT&(1u<<q))ja(q);G5 if(fl&jw)YT(gU,iw);q3l YT(gU,Y2);ov{YS(cn,gT);YT(cn,gT);}ad{q5w}}an<ag bz,ra N1,ra kPreM,ra N2=jw Pc FusedCol_28(Ry gw,Pa rf[4],Po ro,q4b l0B,q2y l0C,ra rg,ra nS,UO){Ph*N2,iy=M>>8u,gD=N1*ju,cIm=N1*jw,m2=2u*N1,shN2=(Pr)?4u:5u q3p n1St=N2*rk,nS2=nS*iy,pre2=(nS2<kPreM)?nS2:kPreM;rD oOut[4];a8 k=0u;k<pre2;++k){ra ks=rg+(k/iy),kSt=(iy==1u)?0u:(k&(iy-1u));ra kb=ks>>shN2,kn2=ks&(N2-1u);rD oIn=rl(kb)*dC+rl(kn2)Rm+rl(kSt*ju);oOut[k]=oIn;LdN1St28<N1>(rf[k],gw,oIn,rO,n1St);rC(k);}ra fl=0u,rT=0u;
#pragma unroll(1)
a8 ti=0u;ti<nS2;++ti){ra sl=ti&1u,q=ti&3u;OW Y2:iw;if(ti+pre2<nS2){ra pq=(ti+pre2)&3u;if(rT&(1u<<pq)){ja(pq);rT&=~(1u<<pq);}ra nk=ti+pre2,ns=rg+(nk/iy),nSt=(iy==1u)?0u:(nk&(iy-1u));ra nb=ns>>shN2,nn2=ns&(N2-1u);rD oIn=rl(nb)*dC+rl(nn2)Rm+rl(nSt*ju);oOut[pq]=oIn;LdN1St28<N1>(rf[pq],gw,oIn,rO,n1St);rC(pq);}pE{YT(gQ,ev);tJ;}E6 da<N1,ju>(bCur,rf[q]);da<N1,ju>(bCur+gD,rf[q]+gD);c9(q);rT|=(1u<<q);YS(h3,ev);pD{YT(gU,ev);tD;}YT(h3,ev);rz(r4,ro,bCur,m2,m2,ju,Y3,1);YS(gQ,ev);uk;YS(ib,ev);YT(ib,ev);Y6(gw+oOut[q],r4,0,ju,N1,n1St,m2,0,YG,0,YL);Y6(gw+oOut[q]+rO,r4+cIm,0,ju,N1,n1St,m2,0,YG,0,YL);YS(gU,ev);IC}a8 q=0u;PE)if(rT&(1u<<q))ja(q);G5 if(fl&jw)YT(gU,iw);q3l YT(gU,Y2)P_(bz){YS(cn,gT);YT(cn,gT);}ad{q5w}}an<ag bz,ra N1,ra kPreRow=1u,ra kPreCol=3u,ag kSg=at Pq ya(gn ioGm,Ry gw,ra ep,ra hj,ra gC,UO,ag sig6=at){af ra totalS=ep*jw q3p gc=totalS/gC,dq=totalS%gC q3p rg=hj*gc+((hj<dq)?hj:dq),cP=rg+gc+((hj<dq)OD);Pa l1WTw=YJ(n5);if(rg>=cP){ov{if(sig6)WQ;GG q5w}e7;}af ra nS=cP-rg;IS Pa rf[4]={YJ(Bt),YJ(294912ULL),YJ(Bs),YJ(Bq)}CG js(j8);HP Ry fGmH=YK(ioGm);ov{LdW1F_R106<N1>(ro,l1W,Up);FusedRow_28<at,N1,kPreRow,kSg>(fGmH,gw,rf,l1WTw,ro,Zv,dC,sig6);FusedCol_28<at,N1,kPreCol>(gw,rf,ro,Zv,dC);}ad{LdW1F_R106<N1>(ro,l1W,am,at);LdW1F_R106<N1>(ro+4u*N1*N1,l1W,am,am);FusedCol_28<am,N1,kPreCol>(gw,rf,ro,Zv,dC);FusedRow_28<am,N1,kPreCol,kSg>(fGmH,gw,rf,l1WTw,ro+4u*N1*N1,Zv,dC,at);}}q3o SB1O28(ra rM,ra rj,ag&rm,ra&ti){ra cIdx=rM>>4u,rQ=cIdx*8u,cRem=rj-rQ;ra cLen=(cRem>8u)?8u:cRem,loc=rM-(cIdx<<4u);rm=(loc>=cLen);ti=rQ+(rm?(loc-cLen):loc);}an<Wb Pc DecStep30(ra rM,ra rg,ra rj,ra ep,ag cu,ra rk,rD dC,ag&rm,ra&ir0,ra&rh,rD&rR,rD&ed){by ra gV=ju,iy=(N1*N2)/gV,nPr=Ov;ra ti;SB1O28(rM,rj,rm,ti);ra ee=rg+ti,bL,pr;if(cu){Cw}ad{Cv}ir0=2u*pr;rR=rl(bL)*dC+rl(ir0*N2)Rm+rl(rh*gV);ed=rR+rl(N2)Rm;}an<ra N2 Pc LdW1Row30(Po dst,Pa rU,Pa yw,Pa rA,ra ir,ag rm){by ra gK=N2*N2 P_(Pr){if(rm){An(dst,rU q52,0,1);An(dst+gK,yw q52,0,1);An(dst+2u*gK,rA q52,0,1);}ad{Aw(dst,rU q52);Aw(dst+gK,yw q52);Aw(dst+2u*gK,rA q52);}}ad{if(rm){An(dst,rU q52,0,4);An(dst+gK,yw q52,0,4);An(dst+2u*gK,rA q52,0,4);}ad{AH(dst,rU q52);AH(dst+jC,rU q52+ju);AH(dst+gK,yw q52);AH(dst+gK+jC,yw q52+ju);AH(dst+2u*gK,rA q52);AH(dst+2u*gK+jC,rA q52+ju);}}}an<ra N1 Pc DecStep30_PC(ra rM,ra rQ,ra cLen,ra rg,ra ep,ag cu,ra rk,rD dC,ag&rm,ra&ir0,ra&rh,rD&rR,rD&ed){by ra gV=ju,iy=(N1*jw)/gV,nPr=Ov;rm=(rM>=cLen);ra ti=rQ+(rm?(rM-cLen):rM);ra ee=rg+ti,bL,pr;if(cu){Cw}ad{Cv}ir0=2u*pr;rR=rl(bL)*dC+rl(ir0*jw)Rm+rl(rh*gV);ed=rR+rl(jw)Rm;}q3o LdW16F_R106(Po dst,Pa lC,Pa lS,Pa lN,ra ir,ag p4){ra o=ir*ju;if(p4){An(dst,lC+o,0,1);An(dst+ju,lN+o,0,1);An(dst+jC,lS+o,0,1);An(dst+n4,lC+o,0,1);}ad{Aw(dst,lC+o);Aw(dst+ju,lN+o);Aw(dst+jC,lS+o);Aw(dst+n4,lC+o);}}an<ra N1 Pc RFMA16_PipeChunk_28(Ry gw,ra rg,ra rj,ra ep,ag cu,UO){by ra gV=ju,gD=jx,tabE=N1*ju,kCh=14u;Pa rU=YJ(n5),*yw=rU+tabE,*rA=rU+2u*tabE;Pa rf[4]={YJ(Bu),YJ(147456ULL),YJ(163840ULL),YJ(180224ULL)};Pa lM[2]={YJ(196608ULL),YJ(229376ULL)};Po l0A=e8<Po q1g a0=l0A+nw,*a1=l0A+25600u;uv,*q0b=l0B,*q1b=l0B+j3,*bW=l0B+mR;pA,*k0c=l0C,*k1c=l0C+j3,*cO=l0C+mR;js(j8);HP ra cK=nF,c0=nF,c1=nF,fl=0u,m2=0u,mF=0u;
#pragma unroll(1)
a8 rQ=0u;rQ<rj;rQ+=kCh){af ra cLen=(rj-rQ>kCh)?kCh:(rj-rQ),rE=2u*cLen;rD rR,ed,pOff0=jA,ex=jA,ew=jA;ra ir0,rh,pSIdx=0u,nIr0=0u,nSIdx=0u;ag rm,pIsP4=at,Bx=at;DecStep30_PC<N1>(0u,rQ,cLen,rg,ep,cu,rk,dC,rm,ir0,rh,rR,ed);if(m2&1u){ja(0u);m2&=~1u;}if(m2&2u){ja(1u);m2&=~2u;}os(rf[0],gw+rR);os(rf[0]+gD,gw+rR+rO);rC(0u);os(rf[1],gw+ed);os(rf[1]+gD,gw+ed+rO);rC(1u);
#pragma unroll(1)
a8 rM=0u;rM<=rE;++rM){ag doS1=(rM<rE),doS2=(rM>0u),rB=(rM+1u<rE);ra sA=rM&1u,nA=1u-sA;if(rB)DecStep30_PC<N1>(rM+1u,rQ,cLen,rg,ep,cu,rk,dC,Bx,nIr0,nSIdx,ex,ew);if(doS2){aO eB=nA?Y2:iw;ta{YT(gQ,ia)q5b 2u;}ra kb=(pSIdx<<1u)|(pIsP4 OD);if(kb!=cK){ra so=pSIdx*gD;if(pIsP4){uf(bW,rU+so,0,16,1);uf(bW+ju,yw+so,0,16,1);uf(bW+jC,rA+so,0,16,1);uf(bW+n4,rU+so,0,16,1);}ad{yx(bW,rU+so);yx(bW+ju,yw+so);yx(bW+jC,rA+so);yx(bW+n4,rU+so);}cK=kb;}YT(cS,eB);Wf(l0A,lM[nA],0,64,1,UD);YS(h3,ia);YS(dU,eB);mF|=(1u<<nA);q3l{YT(gU,ia)q5b j1;}YT(h3,ia);
#pragma unroll(16)
yj;t P0 t)rz(cO+t*jB,l0A+t*jB,bW+t*jB,q08,32,Y3,1);YS(gQ,ia)q48 2u;YS(ib,ia);YT(ib,ia);Y6(gw+pOff0,cO,0,gV,32,rk,64,0,YG,0,YL);Y6(gw+pOff0+rO,cO+jC,0,gV,32,rk,64,0,YG,0,YL);if(!pIsP4)Y_;YS(gU,ia)q48 j1;}ag l2=(rB&&!Bx),l1=(doS1&&cLen==1u&&rm);if(l2||l1){ra q0=(l1?sA:nA)ZJ;rD lO0=l1?rR:ex,lO1=l1?ed:ew;Ow if(l1)ao(aZ);os(rf[q0],gw+lO0);os(rf[q0]+gD,gw+lO0+rO);rC(q0);os(rf[q1],gw+lO1);os(rf[q1]+gD,gw+lO1+rO);rC(q1);}if(doS1){ra q0=sA ZJ;aO eA=sA?Y2:iw;pg{YT(gQ,Y2)q5b 1u;}c7(q0);ra k0=(ir0<<1u)|(rm OD);if(k0!=c0){LdW16F_R106(a0,rU,yw,rA,ir0,rm);c0=k0;}da<jw,gV>(q0b,rf[q0]);da<jw,gV>(q0b+gD,rf[q0]+gD);c9(q0);m2|=(1u<<q0);YS(h3,iw);ox{FE}YT(h3,iw);rz(k0c,a0,q0b,q08,gV,Y3,1);YS(gQ,Y2)q48 1u;YS(ib,iw);if(fl&jy){YT(gQ,g9)q5b jy;}c7(q1);ra k1=((ir0+1u)<<1u)|(rm OD);if(k1!=c1){LdW16F_R106(a1,rU,yw,rA,ir0+1u,rm);c1=k1;}da<jw,gV>(q1b,rf[q1]);da<jw,gV>(q1b+gD,rf[q1]+gD);c9(q1);m2|=(1u<<q1);YS(h3,gT);ow{FF}YT(h3,gT);rz(k1c,a1,q1b,q08,gV,Y3,1);YS(gQ,g9)q48 jy;YS(ib,Y2);if(mF&(1u<<sA)){YT(dU,eA);mF&=~(1u<<sA);}YT(ib,iw);Ua(lM[sA],k0c,0,gV);YS(gU,iw)q48 4u;YT(ib,Y2);Ua(lM[sA]+jC,k1c,0,gV);FM YS(cS,eA);}if(rB&&Bx&&cLen>=2u){ra q0=nA ZJ;Ow ao(aZ);os(rf[q0],gw+ex);os(rf[q0]+gD,gw+ex+rO);rC(q0);os(rf[q1],gw+ew);os(rf[q1]+gD,gw+ew+rO);rC(q1);}if(doS1){pIsP4=rm;pSIdx=rh;pOff0=rR;}if(rB){CH ed=ew;}}}a8 q=0u;PE)if(m2&(1u<<q))ja(q);if(mF&1u)YT(dU,iw);if(mF&2u)YT(dU,Y2);G6 if(fl&jy)YT(gQ,g9);G7 q3l YT(gU,ia);q5w}an<Wb,ag kUnroll2=am Pq RFMA_28(Ry gw,ra ep,ag cu,ra hj,ra gC,UO){by ra gV=ju,nT=gV/N2,gK=N2*N2,gD=N2*gV,iy=(N1*N2)/gV,nPr=Ov,tabE=N1*gK q3p gf=ep*nPr,rX=gf*iy q3p maxSt=(rX+gC-1u)/gC,maxGSt=((gf+gC-1u)/gC)*iy;ra rg,cP;if(!cu&&gf>=gC&&maxGSt<=maxSt){ra gPer=gf/gC,gRem=gf%gC;ra gBeg=hj*gPer+((hj<gRem)?hj:gRem),gEnd=gBeg+gPer+((hj<gRem)OD);rg=gBeg*iy;cP=gEnd*iy;}ad{ra gc=rX/gC,dq=rX%gC;rg=hj*gc+((hj<dq)?hj:dq);cP=rg+gc+((hj<dq)OD);}if(rg>=cP)e7 q3p rj=cP-rg,rE=2u*rj P_(Pr){RFMA16_PipeChunk_28<N1>(gw,rg,rj,ep,cu,rk,rO,dC);e7;}Pa rU=YJ(n5);Pa yw=rU+tabE,*rA=rU+2u*tabE;Pa rf[2]={YJ(Bt),YJ(294912ULL)};Pa rn[2]={YJ(Bs),YJ(Bq)}CG Po l0AW0=ro+nw,*l0AW1=ro+((Pr)?25600u:28672u);q4b l0B2C=l0B+j3,*l0B2S=l0B2C+jx,*l0B2NS=l0B2C+j3;q4b l0B4C=l0B+20480u,*l0B4S=l0B4C+jx,*l0B4NS=l0B4C+j3;q2y rG=l0C,*rF=l0C+2u*gD;q2y l0C2=(Pr)?(l0C+4u*gD):rG;q2y l0C3=(Pr)?(l0C+6u*gD):rF;js(j8);HP rD rR,ed,ex=jA,ew=jA;ra ir0,rh,nIr0=0u,nSIdx=0u;ag rm,Bx=at;DecStep30<Um>(0u,rg,rj,ep,cu,rk,dC,rm,ir0,rh,rR,ed);y1(rf[0],gw+rR);y1(rf[0]+gD,gw+rR+rO);YS(ij,iw);y1(rf[1],gw+ed);y1(rf[1]+gD,gw+ed+rO);YS(ij,Y2);ra curSIdx2=nF,curSIdx4=nF,curKey32=nF,curIr0=nF,curIr1=nF;ra fl=0u;
#pragma unroll(1)
a8 rM=0u;rM<rE;++rM){ag rB=(rM+1u<rE);if(rB)DecStep30<Um>(rM+1u,rg,rj,ep,cu,rk,dC,Bx,nIr0,nSIdx,ex,ew);ra cRemN=rj-(((rM+1u)>>4u)*8u);ra cLenN=(cRemN>8u)?8u:cRemN;ag earlyPref=(rB&&(!Bx||cLenN>=2u)),latePref=(rB&&!earlyPref);pg{YT(gQ,Y2)q5b 1u;}if(fl&jw){YT(gQ,gT)q5b jw;}YT(ij,iw);{ra k0=(ir0<<1u)|(rm OD);if(k0!=curIr0){LdW1Row30<N2>(l0AW0,rU,yw,rA,ir0,rm);curIr0=k0;}}da<N2,gV>(l0B,rf[0]);YS(h3,iw);if(fl&jy){YT(gQ,_GF)q5b jy;}da<N2,gV>(l0B+gD,rf[0]+gD);YS(h3,gT);if(rB)YS(i8,iw);if(earlyPref){YT(i8,iw);if(Bx)ao(aZ);CK}ox{FE}YT(h3,iw);U0(rG,l0AW0);U0(rG+gD,l0AW0+gK);YS(gQ,iw);YT(h3,gT);YF();TM(rG,l0AW0+2u*gK);TM(rG+gD,l0AW0);YS(gQ,q5f);YS(ib,iw);YT(ib,iw);TG(rn[0],rG);TG(rn[0]+gD,rG+gD);YS(gU,iw)q48 4u;YS(cS,iw);YT(ij,Y2);{ra k1=((ir0+1u)<<1u)|(rm OD);if(k1!=curIr1){LdW1Row30<N2>(l0AW1,rU,yw,rA,ir0+1u,rm);curIr1=k1;}}YT(gQ,iw);da<N2,gV>(l0B,rf[1]);YS(h3,Y2);YT(gQ,q5f);da<N2,gV>(l0B+gD,rf[1]+gD);YS(h3,q5f);if(rB)YS(i8,Y2);if(earlyPref){YT(i8,Y2);y1(rf[1],gw+ew);ET}ow{FF}YT(h3,Y2);U0(rF,l0AW1);U0(rF+gD,l0AW1+gK);YS(gQ,Y2);YT(h3,q5f);YF();TM(rF,l0AW1+2u*gK);TM(rF+gD,l0AW1);YS(gQ,_GF)q48 jy;YS(ib,Y2);YT(ib,Y2);TG(rn[1],rF);TG(rn[1]+gD,rF+gD);FM YS(cS,Y2);q4b bWC=l0B+2u*gD,*bWS=l0B+3u*gD,*bWNS=l0B;ra key=(rh<<1u)|(rm OD);if(key!=curKey32){if(rm){Pa sC=rU+rh*gD,*sS=yw+rh*gD;TV(bWC,sC);TV(bWC+ju,sC+jC);TV(bWC+jC,sC+ju);TV(bWC+n4,sC+n4);TV(bWS,sS);TV(bWS+ju,sS+jC);TV(bWS+jC,sS+ju);TV(bWS+n4,sS+n4);}ad{Y0(bWC,rU+rh*gD,0,32,1,UD);Y0(bWS,yw+rh*gD,0,32,1,UD);}curKey32=key;}YT(gQ,Y2);if(rm){Pa sNS=rA+rh*gD;TV(bWNS,sNS);TV(bWNS+ju,sNS+jC);TV(bWNS+jC,sNS+ju);TV(bWNS+n4,sNS+n4);}ad{Y0(bWNS,rA+rh*gD,0,32,1,UD);}YT(cS,iw);Pa m0=rn[0],*m1=rn[0]+gD;As(ro,m0);As(ro+ju,m0+jC);As(ro+jC,m0+ju);As(ro+n4,m0+n4);YS(h3,ia);As(ro+gD,m1);As(ro+gD+ju,m1+jC);As(ro+gD+jC,m1+ju);As(ro+gD+n4,m1+n4);YS(h3,_GF);ox{FE}YT(h3,ia)P_(kUnroll2){
#pragma unroll(2)
yj q5j t){EB}Er
#pragma unroll(2)
yj q5j t){Ez}}ad{
#pragma unroll(4)
yj q5j t){EB}Er
#pragma unroll(4)
yj q5j t){Ez}}YS(gQ,Bn);YS(ib,ia);YT(ib,ia);TH(gw+rR,rG);TH(gw+rR+rO,rG+gD);YS(gU,iw)q48 4u;YT(gQ,ia);YT(cS,Y2);Pa n0=rn[1],*n1=rn[1]+gD;As(ro,n0);As(ro+ju,n0+jC);As(ro+jC,n0+ju);As(ro+n4,n0+n4);YS(h3,iW);YT(gQ,Bn);As(ro+gD,n1);As(ro+gD+ju,n1+jC);As(ro+gD+jC,n1+ju);As(ro+gD+n4,n1+n4);YS(h3,Bn);ow{FF}YT(h3,iW)P_(kUnroll2){
#pragma unroll(2)
yj q5j t){EC}YT(h3,Bn);YF();
#pragma unroll(2)
yj q5j t){EA}}ad{
#pragma unroll(4)
yj q5j t){EC}YT(h3,Bn);YF();
#pragma unroll(4)
yj q5j t){EA}}YS(gQ,gT)q48 jw;YS(ib,iW);YT(ib,iW);TH(gw+ed,rF);TH(gw+ed+rO,rF+gD);if(!rm)Y_;FM if(latePref){YT(i8,iw);YT(i8,Y2);ao(aZ);CK y1(rf[1],gw+ew);ET}if(rB){CH ed=ew;}}G6 if(fl&jw)YT(gQ,gT);if(fl&jy)YT(gQ,_GF);G7 q3l YT(gU,ia);if(fl&jv)YT(gU,iW);q5w}YH ak us(Oz p,Oz m,Uf fT,u32 nH,ab sc){Gv a5 o=0u;o<nH;o+=jy){u32 c=(nH-o>jy)?jy:(nH-o);k_ em=YW(c>>6u);tF(fT,p+o,em);wt;gy(fT,fT,sc,em aa;wt;tM(p+o,fT,em);wt;tF(fT,m+o,em);wt;gy(fT,fT,sc,em aa;wt;tM(m+o,fT,em);wt;}}Og,Wb Pc ej(e4 jt*hGm,rD yy,e6 jt*dstP,e6 jt*dstN,ra pir,ra k2Beg,ra cnt){S8,Rt;Ph*N2,N=M;by iQ ez=YO(gz?(M>>4u):(M>>3u));by iQ gapBlk=YO((N1-1u)*ez);ra u0=k2Beg*N1+pir;YV(dstP,hGm+yy+rl(u0)*M,0,YO(cnt),ez,gapBlk,0);if(pir>0u||k2Beg>0u){ra uNegMin=N-((k2Beg+cnt-1u)*N1+pir);YV(dstN,hGm+yy+rl(uNegMin)*M,0,YO(cnt),ez,gapBlk,0);}ad{YV(dstN+(cnt-1u)*M,hGm+yy,0,1,ez,0,0);if(cnt>1u){ra uNegMin=N-(cnt-1u)*N1;YV(dstN,hGm+yy+rl(uNegMin)*M,0,YO(cnt-1u),ez,gapBlk,0);}}}Og,Wb Pq cW(e4 jt*hGm,rD yy,e6 jt*dstP,e6 jt*dstN,ra pir,ra k2Beg,ra cnt){ej<jt,Um>(hGm,yy,dstP,dstN,pir,k2Beg,cnt);}an<Wb Pc eh(q0i,ra rS){Ph*N2,bC=N1>>4u,bR=N2>>4u;by iQ ez=YO(M>>4u);iQ st=(rS>1u)?ez:0u;dT dA[16],sA[16];
#pragma unroll
a8 cb=0u;cb<bC;++cb){
#pragma unroll
a8 rb=0u;rb<bR;++rb){
#pragma unroll
a8 r=0u;r P0 r){sA[r]=Y5(src+(rb*jw+r)*N1+cb*jw);ra ic=R28_INV_PI(cb*jw+r,N1);JV}Jy}}}an<Wb Pc PHN28H_Batch(q0i,Oz cz,e6 ra*aY,ag need0,ra rS){Ph*N2,bC=N1>>4u,bR=N2>>4u;by iQ ez=YO(M>>4u);iQ st=(rS>1u)?ez:0u;dT dA[16],sA[16];
#pragma unroll
a8 cb=0u;cb<bC;++cb){
#pragma unroll
a8 rb=0u;rb<bR;++rb){
#pragma unroll
a8 r=0u;r P0 r){ra k2s=N2-1u-(rb*jw+r);sA[r]=Y5(src+k2s*N1+cb*jw);ra cs=cb*jw+r;if(cs==0u)dA[r]=Y5(dst+rb*jw);ad{ra ic=R28_INV_PI(N1-cs,N1);JV}}Jy}}if(need0){YU();ik(jA,(Pr)?0xFFULL:ls)P_(Pr)iZ(YP(cz),YP(dst),YW(rS),1,1,2,YO(M>>4u));ad a8 row=0u;row<rS;++row)iZ(YP(cz+row*j1),YP(dst+row*M),1 aa RX ik(jA,(Pr)?ls:jo);a8 row=0u;row<rS;++row)h8(YI(dst+row*M),aY,P_ADDR(cz+row*j1),8,1);Gv YU();}}an<ra N2,ag kMask128 Pq ru(q0i,Oz tmp,ra cnt,ag isStrip0,e6 ra*aY);Og,Wb,ag bt=at Pq eP(UA,Ry gw,Uf ub,Uf rc,Uf cz,e6 ra q1r ei,ra B,ra ep,ra hK,ra gC,ab bG,ab ry,UO){GD Ph*N2,N=M,iy=M/ju,nPr=Ov,rd=PK,tileE=N2*ju q3p aic=hK>>1u,sub=hK&1u q3p nUnique=nPr*iy,rX=nUnique*ep q3p gc=rX/gC,dq=rX%gC q3p rg=aic*gc+((aic<dq)?aic:dq),cP=rg+gc+((aic<dq)OD);if(rg>=cP)e7 q3p rj=cP-rg q3p uFirst=rg/ep,uLast=(cP-1u)/ep q3p pFirst=uFirst/iy,pLast=uLast/iy;by ra hStartF=nn;Oz hBaseH=YR(ub+hStartF);tq;ae sHalfH=b_(ll*bG);{by ra r3=gz?4u:2u;e6 jt*rawP[2]={q3t(ub),q3t(ub+jz)};e6 jt*rawN[2]={q3t(ub+jx),q3t(ub+ny)};Oz p0=YR(ub+j3),*p1=YR(ub+yf);a8 pr=pFirst;pr<=pLast;++pr){ra em=(pr==pFirst)?(uFirst-pr*iy):0u;ra dt=(pr==pLast)?(uLast-pr*iy):(iy-1u);ra nS=dt-em+1u;ra ir0 q5t uB,pir0=R28_PI(ir0,N1);ra nR=(OO==0u)?(rd+1u):rd;ra k2Base q5t 0u:(sub*rd);ra gf=(nR+r3-1u)/r3;{ra c0=(nR<r3)?nR:r3;cW<jt,Um>(hGm,jA,rawP[0],rawN[0],pir0,k2Base,c0);}YS(gv,iw);ra hfl=0u;
#pragma unroll(1)
a8 gi=0u;gi<gf;++gi){q0o:iw;ra ri0=gi*r3,cnt=(nR-ri0<r3)?(nR-ri0):r3;if(gi+1u<gf){if(hfl&(1u<<nSl)){YT(gF,nEv);hfl&=~(1u<<nSl);}ra nri=(gi+1u)*r3,nc=(nR-nri<r3)?(nR-nri):r3;cW<jt,Um>(hGm,jA,rawP q37,rawN q37,pir0,k2Base+nri,nc);YS(gv,nEv);}YT(gv,ev);Oz rPH=e8<Oz>(rawP[sl]);Oz rNH=e8<Oz>(rawN[sl])P_(bt)us(rPH,rNH,cz,cnt*M,bv(bq(N*M)));eh<Um>(p0,rPH,cnt);PHN28H_Batch<Um>(p1,rNH,YR(cz),aY,em==0u,cnt);ik(iO,iO)RX k_ re=YW(nS*2u);q3s){Oz a0=p0+j*M Pw,*b0=p1+(PX j)*M Pw;aK(a0,a0,b0,re a9;}YU();if(em Of nS==iy)gy(p0,p0,sHalfH,YW(cnt*(M>>7u))aa;ad q3s)gy(p0+j*M Pw,p0+j*M Pw,sHalfH,re aa RX q3s){ra ri=ri0+j;ag hc=(OO==0u)?(ri>0u&&ri<rd):am;ra r2=(OO==0u)?(N2-ri):(N2-1u-ri);Oz a0=p0+j*M Pw;{a8 q5q<nS;++si){ra ui=pr*iy+em+si-uFirst;iZ(YP(hBaseH+ui*tileE+ri*ju),YP(a0+si*ju),2 aa;if(hc){ru<N2,am>(hBaseH+ui*tileE+r2*ju,a0+si*ju,p1,1u,(em+si)==0u,aY);}}}}Pb RX YS(gF,ev);hfl|=(1u<<sl);}if(hfl&1u)YT(gF,iw);if(hfl&2u)YT(gF,Y2);}}af iQ rV=YO((rk-ju)>>4u);by ra chR=rd;by k_ re=YW(chR*2u);ae negOneH=b_(-j2)q3p nU=uLast-uFirst+1u,totHE=nU*tileE PO hasNeg=(gz&&totHE<=((Pr)?nq:34816u));Oz hNegBaseH=hBaseH+totHE;ik(iO,iO);if(hasNeg){a8 o=0u;o<totHE;o+=mR){ra c=(totHE-o>mR)?mR:(totHE-o);gy(hNegBaseH+o,hBaseH+o,negOneH,YW(c>>7u)aa;}YU();}Oz bRH[2]={YR(ub),YR(ub+jx)};Oz bIH[2]={YR(ub+jz),YR(ub+ny)};
#pragma unroll(1)
a8 ti=0u;ti<rj;++ti){ra ee=rg+ti,rw=ee/ep,bL=ee-rw*ep;ra pr=rw/iy,rh=rw-pr*iy;rD gP0=rl(bL)*dC+rl(((PD)?uB)*N2)Rm+rl(rh*ju);rD gP1=rl(bL)*dC+rl(((PD)?sub:(2u*pr+1u))*N2)Rm+rl(rh*ju);ra ui=rw-uFirst;rD g0=gP0+rl((PD)?0u:(sub*rd))Rm;rD g1=gP1+rl((PD)?rd:((1u-sub)*rd))Rm;Oz h0=hBaseH+ui*tileE,*h1=h0+rd*ju;ao(bY);TF(bRH[0],gw+g0,0,YO(chR));TF(bIH[0],gw+g0+rO,0,YO(chR));YS(gv,iw);TF(bRH[1],gw+g1,0,YO(chR));TF(bIH[1],gw+g1+rO,0,YO(chR));YS(gv,Y2);YT(gv,iw);ag dcPatch=at;if(hasNeg){Oz hn0=hNegBaseH+ui*tileE;aA(bRH[0],bRH[0],h0,re a9;aA(bIH[0],bIH[0],hn0,re a9 RX}ad{aA(bRH[0],bRH[0],h0,re a9;aA(bIH[0],bIH[0],h0,re a9 RX gy(bIH[0],bIH[0],negOneH,re aa RX}YS(ie,iw);YT(ie,iw);TQ(gw+g0,bRH[0],0,YO(chR));TQ(gw+g0+rO,bIH[0],0,YO(chR));YT(gv,Y2);if(hasNeg){Oz hn1=hNegBaseH+ui*tileE+rd*ju;aA(bRH[1],bRH[1],h1,re a9;aA(bIH[1],bIH[1],hn1,re a9 RX}ad{aA(bRH[1],bRH[1],h1,re a9;aA(bIH[1],bIH[1],h1,re a9 RX gy(bIH[1],bIH[1],negOneH,re aa RX}YS(ie,Y2);YT(ie,Y2);TQ(gw+g1,bRH[1],0,YO(chR));TQ(gw+g1+rO,bIH[1],0,YO(chR));pG;Zr;YS(gA,iw);YT(gA,iw);}q5w}Og,Wb,ag bt=at Pc BuildHPair28(e4 jt*hGm,Uf ub,Oz hCacheDstH,Uf cz,e6 ra*aY,ra B,ra sub,ra rw,ra em,ra dt,ab qtrSc){Pb;S8,Rt;Ph*N2,N=M,nPr=Ov,rd=PK,hHalfE=(rd+1u)*ju,hStripE=2u*hHalfE;by ag kBigF32=at;by ra rZ=(gz&&M==ju)?8u:((gz&&M<=jC)?4u:((gz||M<=jC)PA));af rD sliceH=rl(N)*rl(M);ra bL=rw/nPr,pr=rw-bL*nPr;rD hOff0=rl(2u*bL)*sliceH,hOff1=(2u*bL+1u<B)?(hOff0+sliceH):hOff0;ra nR=(OO==0u)?(rd+1u):rd;ra irP q5t uB,pirP=R28_PI(irP,N1);ra k2Off q5t 0u:(sub*rd);ra gf=(nR+rZ-1u)/rZ;ra nS=dt-em+1u;ag need0=(em==0u);by ra halfSlF=kBigF32?jx:jz,slF=2u*halfSlF;e6 jt*hP[2]={q3t(ub),q3t(ub+slF)};e6 jt*hM[2]={q3t(ub+halfSlF),q3t(ub+slF+halfSlF)};Oz pP=YR(ub+2u*slF),*pN=YR(ub+2u*slF+jz);{ra c0=(nR<rZ)?nR:rZ;cW<jt,Um>(hGm,hOff0,hP[0],hM[0],pirP,k2Off,c0);cW<jt,Um>(hGm,hOff1,hP[0]+c0*M,hM[0]+c0*M,pirP,k2Off,c0);}YS(gv,iw);ra fl=0u;
#pragma unroll(1)
a8 gi=0u;gi<gf;++gi){q0o:iw;ra ri0=gi*rZ,cnt=(nR-ri0<rZ)?(nR-ri0):rZ;if(gi+1u<gf){if(fl&(1u<<nSl)){YT(gF,nEv);JL}ra nri=(gi+1u)*rZ,nc=(nR-nri<rZ)?(nR-nri):rZ;cW<jt,Um>(hGm,hOff0,hP q37,hM q37,pirP,k2Off+nri,nc);cW<jt,Um>(hGm,hOff1,hP q37+nc*M,hM q37+nc*M,pirP,k2Off+nri,nc);YS(gv,nEv);}YT(gv,ev);Oz hPH=e8<Oz>(hP[sl]);Oz hMH=e8<Oz>(hM[sl]);ra rS=2u*cnt P_(bt)us(hPH,hMH,cz,rS*M,bv(bq(N*M)));eh<Um>(pP,hPH,rS);PHN28H_Batch<Um>(pN,hMH,(M==ju)?hPH:YR(cz),aY,need0,rS)RX k_ re=YW(nS*2u);ae qtrScH=b_(qtrSc),nqtrScH=b_(-qtrSc);ik(iO,iO);q3s){Oz a0=pP+j*M Pw,*b0=pN+(PX j)*M Pw;Oz a1=pP+(cnt+j)*M Pw,*b1=pN+(2u*PX j)*M Pw;aK(a0,a0,b0,re a9;aK(a1,a1,b1,re a9;}YU();if(em Of nS==(M/ju)){k_ rh=YW(cnt*(M>>7u));gy(pP,pP,qtrScH,rh aa;gy(pP+cnt*M,pP+cnt*M,nqtrScH,rh aa;}ad{q3s){gy(pP+j*M Pw,pP+j*M Pw,qtrScH,re aa;gy(pP+(cnt+j)*M Pw,pP+(cnt+j)*M Pw,nqtrScH,re aa;}}YU()P_(M==ju){Oz dstH=hCacheDstH+ri0*ju;iZ(YP(dstH),YP(pP),YW(cnt*2u)aa;iZ(YP(dstH+hHalfE),YP(pP S7),YW(cnt*2u)aa;}ad{q3s){ra ri=ri0+j;Oz a0=pP+j*M Pw,*a1=pP+(cnt+j)*M Pw;a8 q5q<nS;++si){Oz dstH=hCacheDstH+si*hStripE+ri*ju;iZ(YP(dstH),YP(a0+si*ju),2 aa;iZ(YP(dstH+hHalfE),YP(a1+si*ju),2 aa;}}}Pb RX YS(gF,ev)q48(1u<<sl);}pg YT(gF,iw);ta YT(gF,Y2);}an<ra N2,ag kMask128=am Pq ru(q0i,Oz tmp,ra cnt,ag isStrip0,e6 ra*aY){dT dA[16],sA[16];
#pragma unroll
a8 b=0u;b P0 b){ra sb P_(Pr)sb=(isStrip0&&b<2u)?b:(b^1u);ad sb=(isStrip0&&b<4u)?(b^1u):(b^3u);Ff}B3 Jg(VA0)RX
#pragma unroll
a8 b=0u;b P0 b){Fu}B3 Jg(VA0)RX if(isStrip0){ik(jA,(Pr)?0xFFULL:ls)P_(Pr)iZ(YP(tmp),YP(dst),YW(cnt),1,1,2,16);ad q3s)iZ(YP(tmp+j*j1),YP(dst+j*ju),1 aa RX ik(jA,(Pr)?ls:jo);q3s)h8(YI(dst+j*ju),aY,P_ADDR(tmp+j*j1),8,1)P_(kMask128)ik(iO,iO);ad Pb RX}}Og,Wb Pc ProcBhBStrip28(gn gl,Ry gw,Uf ub,Uf rc,Oz rx,e6 ra q1r ei,ra B,ra bL,ra pr,ra sub,ra rh,ab ry,ra rk,rD rO,rD gPBase,rD gNBase){(ak)gl;(ak)rc;(ak)dQ;(ak)ei;(ak)B;(ak)bL;(ak)ry;Ph*N2,rd=PK,hHalfE=(rd+1u)*ju,maxCnt=8u;af iQ rV=YO((rk-ju)>>4u)PO isS0=(rh==0u);ra rList[6],cList[6],nG=0u;ag yR[6];if(OO==0u){rList[0]=0u;cList[0]=1u;yR[0]=am;rList[1]=rd;cList[1]=1u;yR[1]=am;nG=2u;a8 r=1u;r<rd;r+=maxCnt){rList[nG]=r;cList[nG]=(rd-r>maxCnt)?maxCnt:(rd-r);yR[nG]=at;++nG;}}ad{a8 r=0u;r<rd;r+=maxCnt){rList[nG]=r;cList[nG]=(rd-r>maxCnt)?maxCnt:(rd-r);yR[nG]=at;++nG;}}Oz ioP[2]={YR(ub),YR(ub+jx)};Oz ioN[2]={YR(ub+jz),YR(ub+ny)};rD oP[2],oN[2];{ra ri0=rList[0],cnt=cList[0];ag rP=yR[0];ra k2P q5t ri0:(sub*rd+ri0);oP[0]=gPBase+rl(k2P)Rm;TF(RS,gw+oP[0],0,YO(cnt));TF(RS S7,gw+oP[0]+rO,0,YO(cnt));if(!rP){ra k2NMin=(OO==0u)?(N2-(k2P+cnt-1u)):(N2-1u-(k2P+cnt-1u));oN[0]=gNBase+rl(k2NMin)Rm;TF(ioN[0],gw+oN[0],0,YO(cnt));TF(ioN[0]S7,gw+oN[0]+rO,0,YO(cnt));}}YS(gv,iw);ik(iO,iO);ra fl=0u;
#pragma unroll(1)
a8 gi=0u;gi<nG;++gi){q0o:iw;if(gi+1u<nG){if(fl&(1u<<nSl)){YT(gA,nEv);JL}ra nri=rList[gi+1u],nc=cList[gi+1u];ag nsc=yR[gi+1u];ra nk2P q5t nri:(sub*rd+nri);oP q37=gPBase+rl(nk2P)Rm;TF(ioP q37,gw+oP q37,0,YO(nc));TF(ioP q37+nc*ju,gw+oP q37+rO,0,YO(nc));if(!nsc){ra nk2NMin=(OO==0u)?(N2-(nk2P+nc-1u)):(N2-1u-(nk2P+nc-1u));oN q37=gNBase+rl(nk2NMin)Rm;TF(ioN q37,gw+oN q37,0,YO(nc));TF(ioN q37+nc*ju,gw+oN q37+rO,0,YO(nc));}YS(gv,nEv);}ra ri0=rList[gi],cnt=cList[gi];ag rP=yR[gi];YT(gv,ev);k_ re=YW(cnt*2u);Oz r0=YR(ub+j3),*r1=r0 S7,*t0=YR(ub+yf),*t1=t0 S7,*pR=Ru,*pI=Ru S7;Oz h0=rx+ri0*ju,*h1=rx+hHalfE+ri0*ju;if(rP){ru<N2,am>(t0,Ru,r0,2u,isS0,aY);aK(r0,pR,t0,q4l aX(t0,t0,pR,q4l aX(r1,t1,pI,q4l aK(t1,pI,t1,2 a9 RX aA(r0,h0,r0,q4l aA(t0,h1,t0,q4l aA(r1,h0,r1,q4l aA(t1,h1,t1,2 a9 RX aK(pR,r0,t0,q4l aK(pI,r1,t1,2 a9 RX}ad{Oz nR=ioN[sl],*nI=ioN[sl]S7;ru<N2,am>(r0,nR,t0,2u*cnt,isS0,aY);q3s){ra nj=PX j;aK(t0+j*ju,pR+j*ju,r0+nj*ju,q4l aX(nR+j*ju,r0+nj*ju,pR+j*ju,q4l aX(t1+j*ju,r1+nj*ju,pI+j*ju,q4l aK(nI+j*ju,pI+j*ju,r1+nj*ju,q4l}YU();aA(r0,h0,t0,re a9;aA(t0,h1,nR,re a9;aA(r1,h0,t1,re a9;aA(t1,h1,nI,re a9 RX aK(pR,r0,t0,re a9;aK(pI,r1,t1,re a9;q3s){ra nj=PX j;aX(nR+nj*ju,r0+j*ju,t0+j*ju,q4l aX(nI+nj*ju,t1+j*ju,r1+j*ju,q4l}YU();ru<N2,am>(nR,nR,t0,2u*cnt,isS0,aY);}YS(ie,ev);YT(ie,ev);TQ(gw+oP[sl],Ru,0,YO(cnt));TQ(gw+oP[sl]+rO,Ru S7,0,YO(cnt));if(!rP){TQ(gw+oN[sl],ioN[sl],0,YO(cnt));TQ(gw+oN[sl]+rO,ioN[sl]S7,0,YO(cnt));}YS(gA,ev)q48(1u<<sl);}pg YT(gA,iw);ta YT(gA,Y2);}Og,Wb,ag bt=at Pq eO(UA,Ry gw,Uf ub,Uf rc,Uf cz,e6 ra q1r ei,ra B,ra ep,ra hK,ra gC,ab bG,ab ry,UO){Ph*N2,iy=M/ju,nPr=Ov,rd=PK;by ra hStripF=(rd+1u)*ju,hStripE=2u*hStripF;by ra hStartF=12544u,maxCap=(((h4<jt,Rt OG jw)?47616u:48384u)-hStartF)/hStripF q3p aic=hK>>1u,sub=hK&1u q3p gf=ep*nPr,rX=gf*iy q3p maxSt=(rX+gC-1u)/gC,maxGSt=((gf+gC-1u)/gC)*iy;ra rg,cP;if(gf>=gC&&maxGSt<=maxSt){ra gPer=gf/gC,gRem=gf%gC;ra gBeg=aic*gPer+((aic<gRem)?aic:gRem),gEnd=gBeg+gPer+((aic<gRem)OD);rg=gBeg*iy;cP=gEnd*iy;}ad{ra gc=rX/gC,dq=rX%gC;rg=aic*gc+((aic<dq)?aic:dq);cP=rg+gc+((aic<dq)OD);}if(rg>=cP)e7 q3p rj=cP-rg;tq;Oz hCacheH=YR(ub+hStartF);ra yB=0u,rI=0u;
#pragma unroll(1)
a8 ti=0u;ti<rj;++ti){if(ti>=rI){if(ti>0u){YS(gS,iw);YT(gS,iw);YS(gA,iw);YT(gA,iw);}yB=ti;rI=ti;aE(rI<rj){ra g0=rg+rI,u0=g0/iy,em=g0-u0*iy,dt=em;aE(dt+1u<iy&&(g0+(dt-em)+1u)<cP)++dt;ra grp=dt-em+1u;if(rI>yB&&(rI-yB+grp)>maxCap)lL;BuildHPair28<jt,Um,bt>(hGm,ub,hCacheH+(rI-yB)*hStripE,cz,aY,B,sub,u0,em,dt,ut*bG);rI+=grp;}}ra ee=rg+ti,rw=ee/iy,rh=ee-rw*iy;ra bL=rw/nPr,pr=rw-bL*nPr;Oz rx=hCacheH+(ti-yB)*hStripE;ra irP q5t uB,irN q5t sub:(2u*pr+1u);rD gPBase=rl(bL)*dC+rl(irP*N2)Rm+rl(rh*ju);rD gNBase=rl(bL)*dC+rl(irN*N2)Rm+rl(rh*ju);ao(bY);ProcBhBStrip28<jt,Um>(gl,gw,ub,rc,rx,aY,dQ,ei,B,bL,pr,sub,rh,ry,rk,rO,gPBase,gNBase);pG;Zr;}q5w}
#undef rc
#undef rg
#undef rh
#undef rl
#undef rm
#undef ro
#undef ru
#undef rA
#undef rB
#undef rC
#undef rE
#undef rF
#undef rG
#undef rH
#undef rP
#undef rS
#undef rU
#undef rX
#undef rZ
#undef r3
#define _X0 iw
#define _X1 Y2
#define _CG Y6
#define _PV YU
#define _SF YS
#define _WF YT
#define _GU YV
#define _UG P_U2G
#define _GL Y8
#define _LA Wf
#define _LB Y0
#define _VM ik
#define _MA(d,a,b,r) vadd(d,a,b,r,1,1,1,8,8,8)
#define _MS(d,a,b,r) vsub(d,a,b,r,1,1,1,8,8,8)
#define _MM(d,a,b,r) vmul(d,a,b,r,1,1,1,8,8,8)
#define _MCG(d,s,m,k,ds,ss) _CG(d,s,0,m,k,ds,ss,0,YG,0,at,true)
#define _MGU(d,s,b,g) _GU(d,s,0,YO(b),16,g,0)
#define _MUG(d,s,b,g) _UG(d,s,0,YO(b),16,0,g)
#define _MGL(d,s,g) _GL(d,s,0,8,64,g,0,(i5)0)
#define _MIM(d,s) _BV(d,s,256u,32u,0,0,2,1,2,1,1,1,at,at,at,true,YO(128u))
#define _MSV(d,s) aw(VA0,d);aw(VA1,d+8);aw(VA2,s);aw(VA3,s+8)
#define _MLT(d,s,v) LdBT16<>(d,s,v)
#define _MPF h9<i9>()
#define _MH e6 half
#define _MCH gY half
#define _MGH e4 half
#define _MMM(c,a,b,m,k) mad(c,a,b,m,k,256u,0,0,0,1)
#define _MG2(a,b,c,g,i) _MGU(a,b,c,g);_MGU(a+c*256,b+i,c,g)
#define _MU2(a,b,c,g,i) _MUG(a,b,c,g);_MUG(a+i,b+c*256,c,g)
#define _MCW(f) if(f&4)_WF(gQ,_X0);if(f&8)_WF(gQ,_X1);if(f&16)_WF(gU,_X0);if(f&32)_WF(gU,_X1)
#define _M1M 1048576ULL
#define _MWF(f,m,e,x) if(f&(m)){_WF(e,x);f&=~(m);}
#define _ML1(x) YJ(x)
#define _MPH(x) YR(ub+(x))
#define _M6(x) Y5(x)
#define _MT0 template<int=0>
#define _MPL(d,s,r,st) _MSV(d,s);YB(VA0,VA2,YW(r),st,st)
#define _MLH(a,b,c,d,e,f,g) LoadHRows28<half,32u,32u>(a,b,c,d,e,f,g)
#define _MW1(m,q) if(m&(1u<<(q))){WfM1M2_30(q);m&=~(1u<<(q));}
#define _MS2(q) SfM2M1_30(q)
#define _MFS(p,id) YC(p,YD(2u,id))
#define _MMA iO
_MT0 q3o LdBT16(Po d,_MCH*s,ag v){if(v){_LA(d,s,0,2,1,Uu);_LA(d+lE,s+lG,0,2,1,Uu);}ad{_LA(d,s,0,2,2,UD);_LA(d+lE,s+lw,0,2,2,UD);}}_MT0 q3o LdBA16(Po d,_MCH*s,ag v,ag r){_MLT(d,s,v);_MLT(d+lG,s+lJ,v);if(r){_MLT(d+lJ,s+lJ,v);_MLT(d+2560,s+3072,v);}ad{_MLT(d+lJ,s+lE,v);_MLT(d+2560,s,v);}}an<ag I,u32 P Pc FCol16_32(_MGH*w,_MCH*l[4],_MCH*lT,Po lA,q4b lB,q2y lC,u32 t0,u32 nS,u32 g,u64 iD,u64 sC){OT N=32,m=ly;a4 st=N*g,n2=nS*4,p2=n2<P?n2:P;u64 o[4];a5 k=0;k<p2;++k){u32 ks=t0+(k>>2);o[k]=U64(ks>>5)*sC+U64(ks&31)*g+(k&3)*lw;LdN1St28<N>(l[k],w,o[k],iD,st);_MS2(k);}u32 fl=0,m2=0;
#pragma unroll(1)
a5 t=0;t<n2;++t){Pp t&1,q=t&3;aO e=sl PL;if(t+p2<n2){u32 nk=t+p2,pq=nk&3,ns=t0+(nk>>2);_MW1(m2,pq);o[pq]=U64(ns>>5)*sC+U64(ns&31)*g+(nk&3)*lw;LdN1St28<N>(l[pq],w,o[pq],iD,st);_MS2(pq);}uu{if(t==(n2>>1))_GL(lT,q2m(ca<N,N Od mC),0,1,YO(6144),Ys);}G0 Fk da<N,ju>(bC,l[q]);da<N,ju>(bC+m,l[q]+m);FA _MMM(cC,lA,bC,jv,jv);Cz _MCG(w+o[q],cC,ju,N,st,jv);_MCG(w+o[q]+iD,cC+lG,ju,N,st,jv);_SF(gU,e)q48 jw<<sl;}a5 q=0;q<4;++q)if(m2&(1u<<q))WfM1M2_30(q);_MCW(fl);uu{q5w}ad{_SF(cn,gT);_WF(cn,gT);}}an<ag I,u32 P Pc FRow16_32(gn io,_MGH*w,_MCH*l[4],Po lA,Po lS,q4b lB,q2y lC,u32 B,u32 t0,u32 nS,u32 g,u64 iD,u64 sC,ag s6){OT N=32,M=lE,m=ly;af iQ gW=YO((N*g-M)>>4);_MGH*fH=YK(io);dM((j8<<16)|mT);FO a4 n1=nS*4,p1=n1<P?n1:P;a5 k=0;k<p1;++k){u32 ks=t0+(k>>2),kb=ks>>5,kR=(k&3)*lw+(ks&31);uu{u64 b0=U64(2*kb)*_M1M+U64(kR)*M;_MGL(l[k],fH+b0,1984);if(2*kb+1<B)_MGL(l[k]+m,fH+b0+_M1M,1984);}ad{u64 rb=U64(kb)*sC+U64(kR)*g;_MGL(l[k],w+rb,gW);_MGL(l[k]+m,w+rb+iD,gW);}_MS2(k);}u32 fl=0,m2=0;
#pragma unroll(1)
a5 t=0;t<n1;++t){Pp t&1,q=t&3;aO e=sl PL;if(t+p1<n1){u32 nk=t+p1,pq=nk&3,ns=t0+(nk>>2),nb=ns>>5,nR=(nk&3)*lw+(ns&31);_MW1(m2,pq);uu{u64 b0=U64(2*nb)*_M1M+U64(nR)*M;_MGL(l[pq],fH+b0,1984);if(2*nb+1<B)_MGL(l[pq]+m,fH+b0+_M1M,1984);}ad{u64 rb=U64(nb)*sC+U64(nR)*g;_MGL(l[pq],w+rb,gW);_MGL(l[pq]+m,w+rb+iD,gW);}_MS2(pq);}ad uu{if(s6&&t+p1==n1)_MFS(dX,6u);}u32 cs=t0+(t>>2),bL=cs>>5,r0=(t&3)*lw+(cs&31);ag hI=2*bL+1<B;G0 Fk _MIM(bC,l[q]);if(I||hI)_MIM(bC+m,l[q]+m);FA if(I||hI)_MMM(cC,lA,bC,jv,jv);ad{_MMM(cC,lS,bC,N,N);_MMM(cC+m,lS+lE,bC,N,N);}Cz uu{u64 rB=U64(bL)*sC+U64(r0)*g;if(hI){_MCG(w+rB,cC,N,N,N,jv);_MCG(w+rB+iD,cC+lG,N,N,N,jv);}ad{js(lP|(lv<<16)|(nt<<32));_MPF;_MCG(w+rB,cC,N,N,N,N);_MCG(w+rB+iD,cC+m,N,N,N,N);FO}}ad{u64 b0=U64(2*bL)*_M1M+U64(r0)*M;_MCG(fH+b0,cC,N,N,N,jv);if(hI)_MCG(fH+b0+_M1M,cC+lG,N,N,N,jv);}_SF(gU,e)q48 jw<<sl;}a5 q=0;q<4;++q)if(m2&(1u<<q))WfM1M2_30(q);_MCW(fl);js(j8);_MPF;uu{_SF(cn,gT);_WF(cn,gT);}ad{q5w}}an<ag I,u32 PR=3u,u32 PC=3u Pq FRC16_32(gn io,_MGH*w,u32 B,q21 id,u32 uF,u32 g,u64 iD,u64 sC){a4 uA=uF&0xFFFFu PO s6=(uF&0x10000u)!=0;a4 ts=bE*32,tp=ts/uA,tr=ts%uA,t0=id*tp+(id<tr?id:tr),t1=t0+tp+(id<tr OD);_MCH*lT=_ML1(n5),*lW=_ML1(jA);if(t0>=t1){uu{if(s6)_MFS(dX,6u);_GL(lT,q2m(ca<Zy Od mC),0,1,YO(6144),Ys);q5w}e7;}_MCH*l[4]={_ML1(Bt),_ML1(294912ULL),_ML1(Bs),_ML1(Bq)};Po lA=e8<Po q1g l1=e8<Po>(8192ULL);q4b lB=e8<aQ ae q2u q2y lC=e8<bw ab q2u js(j8);_MPF;uu{LdBA16<>(lA,lW,Up);if(B&1)LdW1L0A<j1>(l1,lW,at);FRow16_32<at,PR>(io,w,l,lA,l1,lB,lC,B,Ye-t0,g,iD,sC,s6);FCol16_32<at,PC>(w,l,lT,lA,lB,lC,Ye-t0,g,iD,sC);}ad{LdBA16<>(lA,lW,am,at);LdBA16<>(l1,lW,am,am);FCol16_32<am,PC>(w,l,lT,lA,lB,lC,Ye-t0,g,iD,sC);FRow16_32<am,PR>(io,w,l,l1,lA,lB,lC,B,Ye-t0,g,iD,sC,at);}}_MT0 q3o PHN16_32(_MH*d,_MH*s,_MH*t,Oi*rH,ag n0,u32 nR){iQ st=nR>1?64:0;Hc
#pragma unroll
a5 cb=0;cb<2;++cb){
#pragma unroll
a5 rb=0;rb<2;++rb){
#pragma unroll
a5 r=0;r<16;++r){u32 ks=31-(rb*16+r),cs=cb*16+r;sA[r]=_M6(s+ks*32+cb*16);dA[r]=_M6(d+(cs?R28_INV_PI(j1-cs,j1)*j1:0u)+rb*16);}_MPL(dA,sA,nR,st);}}Hd if(n0){_VM(jA,ls);iZ(YP(t),YP(d),YW(nR),1,1,2,64);Hd _VM(jA,jo);a5 r=0;r<nR;++r)h8(YI(d+r*lE),rH,P_ADDR(t+r*32),8,1);_VM(jA,_MMA);Hd}}_MT0 YH ak Rev16_32(_MH*d,_MH*s,_MH*t,u32 c,ag s0,Oi*rH){Hc iQ st=c>1?16:0;
#pragma unroll
a5 b=0;b<16;++b){u32 sb=(s0&&b<4)?(b^1):(b^3);sA[b]=_M6(s+sb*16);dA[b]=_M6(t+(15-b)*16);}_MPL(dA,sA,c,st);Hd
#pragma unroll
a5 b=0;b<16;++b){sA[b]=_M6(t+b*16);dA[b]=_M6(d+b*16);}_MPL(dA,sA,c,st);Hd if(s0){_VM(jA,ls);iZ(YP(t),YP(d),YW(c),1,1,2,16);Hd _VM(jA,jo);a5 j=0;j<c;++j)h8(YI(d+j*lw),rH,P_ADDR(t+j*32),8,1);JM Hd}}an<int=0,ag bt=at Pc BldH16_32(_MGH*hG,Uf ub,_MH*hD,Uf t0,Oi*rH,u32 B,u32 sub,u32 uI,u32 sB,u32 sE,ab qS){_VM(jA,_MMA);u32 bL=uI>>4,pr=uI&15;u64 h0=U64(2*bL)*_M1M,h1=2*bL+1<B?h0+_M1M:h0;u32 nR=(pr==0&&sub==0)?17:16,ir=pr?2*pr:sub,pP0=R28_PI(ir,j1),k2=pr?sub*16:0,nS=sE-sB+1,nG=(nR+3)>>2,tG=2*nG;ag n0=sB==0;_MH*hP[2]={_MPH(0),_MPH(4096)},*hM[2]={_MPH(lJ),_MPH(6144)},*pP=_MPH(ly),*pN=_MPH(10240);_MLH(hG,h0,hP[0],hM[0],pP0,k2,nR<4?nR:4);_SF(gv,_X0);u32 fl=0;
#pragma unroll(1)
a5 g=0;g<tG;++g){Pp g&1,ns=1-sl;aO e=sl PL,ne=ns PL;u32 bi=g>=nG?1:0,r0=(bi?g-nG:g)*4,c=nR-r0<4?nR-r0:4;if(g+1<tG){_MWF(fl,1u<<ns,gF,ne);u32 ng=g+1,nb=ng>=nG?1:0,nr=(nb?ng-nG:ng)*4,nc=nR-nr<4?nR-nr:4;_MLH(hG,nb?h1:h0,hP[ns],hM[ns],pP0,k2+nr,nc);_SF(gv,ne);}_WF(gv,e)P_(bt)us(hP[sl],hM[sl],t0,c*jB,1048576.f);eh<Zy>(pP,hP[sl],c);PHN16_32<>(pN,hM[sl],YR(t0),rH,n0,c);Hd k_ rp=YW(nS*2);ae sc=b_(bi?-qS:qS);JM a5 j=0;j<c;++j)_MA(pP+j*lE+sB*lw,pP+j*lE+sB*lw,pN+(c-1-j)*lE+sB*lw,rp);Hd if(sB==0&&nS==4)gy(pP,pP,sc,YW(c*8)aa;ad a5 j=0;j<c;++j)gy(pP+j*lE+sB*lw,pP+j*lE+sB*lw,sc,rp aa;_PV();u32 dO=bi?4352:0;_VM(jA,_MMA);a5 si=0;si<nS;++si){_MH*dS=hD+si*8704+r0*lw+dO,*sS=pP+(sB+si)*lw;iZ(YP(dS),YP(sS),YW(c),Yv,64);iZ(YP(dS+lj),YP(sS+lj),YW(c),Yv,64);}Hd _SF(gF,e)q48 1u<<sl;}if(fl&1)_WF(gF,_X0);if(fl&2)_WF(gF,_X1);}_MT0 q3o Prc16_32(_MGH*w,Uf ub,_MH*hS,Oi*rH,u32 pr,u32 sub,u32 sI,u32 gr,u64 iD,u64 gP,u64 gN){af iQ gp=YO((gr-lw)>>4)PO s0=sI==0,p0=pr==0&&sub==0;u32 rL[6],cL[6],nG=0;ag sL[6];if(p0){rL[0]=0;cL[0]=1;sL[0]=am;rL[1]=16;cL[1]=1;sL[1]=am;nG=2;}a5 r=p0?1:0;r<16;r+=8){rL[nG]=r;cL[nG]=16-r>8?8:16-r;sL[nG]=at;++nG;}_MH*iP[2]={_MPH(0),_MPH(4096)},*iN[2]={_MPH(lJ),_MPH(6144)};u64 oP[2],oN[2];{u32 r0=rL[0],c=cL[0],kP=pr?sub*16+r0:r0;oP[0]=gP+U64(kP)*gr;_MG2(iP[0],w+oP[0],c,gp,iD);if(!sL[0]){u32 kN=(p0?32:31)-(kP+c-1);oN[0]=gN+U64(kN)*gr;_MG2(iN[0],w+oN[0],c,gp,iD);}}_SF(gv,_X0);JM u32 fl=0;
#pragma unroll(1)
a5 g=0;g<nG;++g){Pp g&1,ns=1-sl;aO e=sl PL,ne=ns PL;if(g+1<nG){_MWF(fl,1u<<ns,gA,ne);u32 nr=rL[g+1],nc=cL[g+1],kP=pr?sub*16+nr:nr;oP[ns]=gP+U64(kP)*gr;_MG2(iP[ns],w+oP[ns],nc,gp,iD);if(!sL[g+1]){u32 kN=(p0?32:31)-(kP+nc-1);oN[ns]=gN+U64(kN)*gr;_MG2(iN[ns],w+oN[ns],nc,gp,iD);}_SF(gv,ne);}u32 r0=rL[g],c=cL[g];ag sC=sL[g];_WF(gv,e);k_ rp=YW(c*2);_MH*a0=_MPH(ly),*a1=a0+c*lw,*t0=_MPH(10240),*t1=t0+c*lw,*pR=iP[sl],*pI=pR+c*lw,*h0=hS+r0*lw,*h1=h0+4352;if(sC){Rev16_32<>(t0,pR,a0,2*c,s0,rH);_MA(a0,pR,t0,rp);_MS(t0,pR,t0,rp);_MS(a1,t1,pI,rp);_MA(t1,pI,t1,rp);Hd _MM(a0,h0,a0,rp);_MM(t0,h1,t0,rp);_MM(a1,h0,a1,rp);_MM(t1,h1,t1,rp);Hd _MS(pR,a0,t0,rp);_MA(pI,a1,t1,rp);Hd}ad{_MH*nR=iN[sl],*nI=nR+c*lw;Rev16_32<>(a0,nR,t0,2*c,s0,rH);
#pragma unroll(2)
a5 j=0;j<c;++j){u32 nj=c-1-j;_MA(t0+j*lw,pR+j*lw,a0+nj*lw,2);_MS(nR+j*lw,pR+j*lw,a0+nj*lw,2);_MS(t1+j*lw,a1+nj*lw,pI+j*lw,2);_MA(nI+j*lw,pI+j*lw,a1+nj*lw,2);}Hd _MM(a0,h0,t0,rp);_MM(t0,h1,nR,rp);_MM(a1,h0,t1,rp);_MM(t1,h1,nI,rp);Hd _MS(pR,a0,t0,rp);_MA(pI,a1,t1,rp);
#pragma unroll(2)
a5 j=0;j<c;++j){u32 nj=c-1-j;_MA(nR+nj*lw,a0+j*lw,t0+j*lw,2);_MS(nI+nj*lw,t1+j*lw,a1+j*lw,2);}Hd Rev16_32<>(nR,nR,a0,2*c,s0,rH);}_SF(ie,e);_WF(ie,e);_MU2(w+oP[sl],iP[sl],c,gp,iD);if(!sC){_MU2(w+oN[sl],iN[sl],c,gp,iD);}_SF(gA,e)q48 1u<<sl;}if(fl&1)_WF(gA,_X0);if(fl&2)_WF(gA,_X1);}an<int=0,ag bt=at Pq BhB16_32(gn h,_MGH*w,Uf ub,Uf t0,Oi*rH,u32 B,q21 id,u32 uA,ab sc,u32 gr,u64 iD,u64 sC){OT hSE=8704;a4 ac=id>>1,sb=id&1,nG=bE*16,tt=nG*4,mS=(tt+uA-1)/uA,mG=((nG+uA-1)/uA)*4;u32 tB,tE;if(nG>=uA&&mG<=mS){u32 gP=nG/uA,gR=nG%uA,gB=ac*gP+(ac<gR?ac:gR);tB=gB*4;tE=(gB+gP+(ac<gR?1:0))*4;}ad{u32 tP=tt/uA,tR=tt%uA;tB=ac*tP+(ac<tR?ac:tR);tE=tB+tP+(ac<tR?1:0);}if(tB>=tE)e7;a4 nP=tE-tB;_MGH*hG=YK(h);_MH*hC=_MPH(12544);u32 cB=0,cE=0;
#pragma unroll(1)
a5 t=0;t<nP;++t){if(t>=cE){if(t>0){_SF(gS,_X0);_WF(gS,_X0);_SF(gA,_X0);_WF(gA,_X0);}cB=t;cE=t;aE(cE<nP){u32 g0=tB+cE,u0=g0>>2,sB=g0&3,sE=sB;aE(sE+1<4&&(g0+(sE-sB)+1)<tE)++sE;u32 gp=sE-sB+1;if(cE>cB&&(cE-cB+gp)>8)lL;BldH16_32<0,bt>(hG,ub,hC+(cE-cB)*hSE,t0,rH,B,sb,u0,sB,sE,ut*sc);cE+=gp;}}u32 gI=tB+t,uI=gI>>2,sI=gI&3,bL=uI>>4,pr=uI&15,iP=pr?2*pr:sb,iN=pr?(2*pr+1):sb;u64 gP=U64(bL)*sC+U64(iP*32)*gr+sI*lw,gN=U64(bL)*sC+U64(iN*32)*gr+sI*lw;ao(bY);Prc16_32<>(w,ub,hC+(t-cB)*hSE,rH,pr,sb,sI,gr,iD,gP,gN);pG;_MFS(i6,aZ);}q5w}
#define _q(a,b) Y4(a,w+b,0,1,16,sW,0,512,16,1,0);Y4(a+mS,w+b+imD,0,1,16,sW,0,512,16,1,0)
#define _t template<int Tag=0>
#define _w YT
#define _s YS
#define _e Y2
#define _v 1,1,1,8,8,8
#define _h gY half
#define _g e4 half
#define _u e6 half
#define _p YU()
#define _a Wf
#define _l YJ
#define _d Y8
#define _m iO
#define _f SfM2M1_30
#define _z YP
#define _x __ca__ half
#define _r __cb__ half
#define _i __cc__ float
#define _0 0,16,32,480,0,(i5)0
#define _1 0,1,32,256,0,8192,32,1,0
#define _3 0,256,32,512,64,0,YG,0,at,at
#define _4 0,256,32,8192,64,0,YG,0,at,true
#define _6 262144ULL
#define _9 ik
Ou _5SR(q21 aic,u32 uA,u32&tB,u32&tE){a4 nG=bE*jw,totP=nG*2u;a4 mX=(totP+uA-1u)/uA,mG=((nG+uA-1u)/uA)*2u;if(nG>=uA&&mG<=mX){u32 gPr=nG/uA,gR=nG%uA,nL=uA-gR,gB,gE;if(aic<nL){gB=aic*gPr;gE=gB+gPr;}ad{u32 h=aic-nL;gB=nL*gPr+h*(gPr+1u);gE=gB+gPr+1u;}tB=gB*2u;tE=gE*2u;}ad{u32 tP=totP/uA,tR=totP%uA,nL=uA-tR;if(aic<nL){tB=aic*tP;tE=tB+tP;}ad{u32 h=aic-nL;tB=nL*tP+h*(tP+1u);tE=tB+tP+1u;}}}Ou _5DG(u32 ee,q21&bL,u32&pr,u32&sI){u32 uIdx=ee>>1u;sI=(uIdx&1u)^(ee&1u);pr=uIdx/bE;bL=uIdx-pr*bE;}Ou _5L(_x*dst,_h*src,Or){if(inv){_a(q07,0,2,1,Uu);_a(dst+jB,src+jC,0,2,1,Uu);}ad{_a(q07,0,2,2,UD);_a(dst+jB,src+ju,0,2,2,UD);}}Ou _5A(_x*l0ABlk,_h*l1W,Or,ag iR){_5L<>(l0ABlk,l1W,inv);_5L<>(l0ABlk+jC,l1W+jz,inv);if(iR){_5L<>(l0ABlk+jz,l1W+jz,inv);_5L<>(l0ABlk+np,l1W+n9,inv);}ad{_5L<>(l0ABlk+jz,l1W+jB,inv);_5L<>(l0ABlk+np,l1W,inv);}}Ou _5R(_x*dst,_h*lC,_h*lS,_h*lN,u32 ir,ag p4){u32 off=ir*ju;if(p4){_a(dst,lC _8,Uu);_a(dst+ju,lN _8,Uu);_a(dst+jC,lS _8,Uu);_a(dst+n4,lC _8,Uu);}ad{_a(dst,lC _8,UD);_a(dst+ju,lN _8,UD);_a(dst+jC,lS _8,UD);_a(dst+n4,lC _8,UD);}}an<ag bz,ag kSg=at Pc _5RB(_g*fH,_g*w,_h*lI[4],_h*l1W,_h*lT,_x*l0A,_r*l0B,_i*l0C,u32 tB,u32 nS){OT mS=j3;by u64 sS=_6,imD=_6,sX=Bp;a4 nS1=nS*2u;{u32 kb=tB>>4u,kRow=tB&15u;ov{u64 b0=U64(2u*kb)*sS+U64(kRow)*j9;_d(lI[0],fH+b0,_0);_d(lI[0]+mS,fH+(kSg?b0:(b0+sS)),_0);}ad{u64 rb=U64(kb)*sX+U64(kRow)*j9;_d(lI[0],w+rb,_0);_d(lI[0]+mS,w+rb+imD,_0);}_f(0u);}ov{_w(ij,gT);_5A<>(l0A,l1W,Up);}u32 fl=0u,m2=0u;
#pragma unroll(1)
a5 ti=0u;ti<nS1;++ti){Pp ti&1u,q=ti&3u;OW _e:iw;if(ti+1u<nS1){u32 pq=(ti+1u)&3u;we{ja(pq);Ia}u32 nk=ti+1u,ns=tB+(nk>>1u),nb=ns>>4u,nRow=(nk&1u)*ju+(ns&15u);ov{u64 nb0=U64(2u*nb)*sS+U64(nRow)*j9;_d(lI[pq],fH+nb0,_0);_d(lI[pq]+mS,fH+(kSg?nb0:(nb0+sS)),_0);}ad{u64 nrb=U64(nb)*sX+U64(nRow)*j9;_d(lI[pq],w+nrb,_0);_d(lI[pq]+mS,w+nrb+imD,_0);}_f(pq);}ad ov{q36(kSg)WQ;H2}u32 cs=tB+(ti>>1u),bL=cs>>4u,x0=(ti&1u)*ju+(cs&15u);pE{_w(gQ,ev);tJ;}Cc Cj pD{_w(gU,ev);tD;}Ch _s(ib,ev);_w(ib,ev);ov{u64 rB=U64(bL)*sX+U64(x0)*j9;Y6(w+rB,cC,_3);Y6(w+rB+imD,cC+jC,_3);}ad{u64 b0=U64(2u*bL)*sS+U64(x0)*j9;Y6(fH+b0,cC,_3)P_(!kSg)Y6(fH+b0+sS,cC+jC,_3);}_s(gU,ev);IC}up;PE)if(m2&(1u<<q))ja(q);G8 if(fl&jw)_w(gU,iw);q3l _w(gU,_e);ov{_s(cn,gT);_w(cn,gT);}ad{q5w}}an<ag bz Pc _5CB(_g*w,_h*lI[4],_h*l1W,_h*lT,_x*l0A,_r*l0B,_i*l0C,u32 tB,u32 nS){OT mS=j3;by u64 imD=_6,sX=Bp;a4 nS2=nS*2u;u64 oO[4];{u32 kb=tB>>4u,kn2=tB&15u;u64 oI=U64(kb)*sX+U64(kn2)*j9;oO[0]=oI;Y4(lI[0],w+oI,_1);Y4(lI[0]+mS,w+oI+imD,_1);_f(0u);}q36(bz){_5A<>(l0A,l1W,am,at);_5A<>(l0A+jx,l1W,am,am);}u32 fl=0u,m2=0u;
#pragma unroll(1)
a5 ti=0u;ti<nS2;++ti){Pp ti&1u,q=ti&3u;OW _e:iw;if(ti+1u<nS2){u32 pq=(ti+1u)&3u;we{ja(pq);Ia}u32 nk=ti+1u,ns=tB+(nk>>1u),nb=ns>>4u,nn2=ns&15u;u64 oI=U64(nb)*sX+U64(nn2)*j9+U64((nk&1u)*ju);oO[pq]=oI;Y4(lI[pq],w+oI,_1);Y4(lI[pq]+mS,w+oI+imD,_1);_f(pq);}pE{_w(gQ,ev);tJ;}Cc Cj pD{_w(gU,ev);tD;}Ch _s(ib,ev);_w(ib,ev);Y6(w+oO[q],cC,_4);Y6(w+oO[q]+imD,cC+jC,_4);_s(gU,ev);IC}up;PE)if(m2&(1u<<q))ja(q);G8 if(fl&jw)_w(gU,iw);q3l _w(gU,_e)P_(bz){_s(cn,gT);_w(cn,gT);}ad{q5w}}an<ag bz,ag kSg=at Pq d6(gn iG,_g*w,q21 ai,u32 uA){a4 tS=bE*jw,tP=tS/uA,tR=tS%uA;a4 tB=ai*tP+((ai<tR)?ai:tR),tE=tB+tP+((ai<tR)OD);_h*l1W=_l(jA),*lT=_l(n5);if(tB>=tE){ov{_w(ij,gT)P_(kSg)WQ;H2 q5w}e7;}a4 nS=tE-tB;_h*lI[4]={_l(_6),_l(294912ULL),_l(Bs),_l(Bq)};_x*l0A=e8<_x q2u _r*l0B=e8<_r q2u _i*l0C=e8<_i q2u w9;HP _g*fH=YK(iG);ov{_5RB<at,kSg>(fH,w,q16,tB,nS);_5CB<at>(w,q16,tB,nS);}ad{_5CB<am>(w,q16,tB,nS);_5RB<am,kSg>(fH,w,lI,l1W,lT,l0A+jx,l0B,l0C,tB,nS);}}Ou _5S2(_g*w,_h*lC,_h*lS,_h*lN,_h*lM[2],_x*l0A,_r*bW,_i*cO,u32 nA,u32 pS,ag pp4,u64 pO,u32&cK,u32&fl,u32&mF){OT sW=ju,mS=jx;by u64 imD=_6;aO eB=nA?_e:iw;ta{_w(gQ,ia)q5b 2u;}u32 kb=(pS<<1u)|(pp4 OD);if(kb!=cK){u32 so=pS*mS;if(pp4){uf(bW,lC+so,0,16,1);uf(bW+ju,lS+so,0,16,1);uf(bW+jC,lN+so,0,16,1);uf(bW+n4,lC+so,0,16,1);}ad{yx(bW,lC+so);yx(bW+ju,lS+so);yx(bW+jC,lN+so);yx(bW+n4,lC+so);}cK=kb;}_w(cS,eB);_a(l0A,lM[nA],0,64,1,UD);_s(h3,ia);_s(dU,eB);mF|=(1u<<nA);q3l{_w(gU,ia)q5b j1;}_w(h3,ia);
#pragma unroll(16)
a5 t=0u;t P0 t)mad(cO+t*jB,l0A+t*jB,bW+t*jB,q08,32,Y3,1);_s(gQ,ia)q48 2u;_s(ib,ia);_w(ib,ia);Y6(w+pO,cO,0,sW,32,lG,64,0,YG,0,YL);Y6(w+pO+imD,cO+jC,0,sW,32,lG,64,0,YG,0,YL);if(!pp4)Y_;_s(gU,ia)q48 j1;}Ou _5S1(_h*lC,_h*lS,_h*lN,_h*lI[4],_h*lM[2],_x*a0,_x*a1,_r*q0b,_r*q1b,_i*k0c,_i*k1c,u32 sA,u32 ir0,ag p4,u32&c0,u32&c1,u32&fl,u32&m2,u32&mF){OT sW=ju,mS=jx;u32 q0=sA ZJ;aO eA=sA?_e:iw;pg{_w(gQ,_e)q5b 1u;}c7(q0);u32 k0=(ir0<<1u)|(p4 OD);if(k0!=c0){_5R<>(a0,lC,lS,lN,ir0,p4);c0=k0;}da<jw,sW>(q0b,lI[q0]);da<jw,sW>(q0b+mS,lI[q0]+mS);c9(q0);m2|=(1u<<q0);_s(h3,iw);ox{_w(gU,iw)q5b 4u;}_w(h3,iw);mad(k0c,a0,q0b,q08,sW,Y3,1);_s(gQ,_e)q48 1u;_s(ib,iw);if(fl&jy){_w(gQ,g9)q5b jy;}c7(q1);u32 k1=((ir0+1u)<<1u)|(p4 OD);if(k1!=c1){_5R<>(a1,lC,lS,lN,ir0+1u,p4);c1=k1;}da<jw,sW>(q1b,lI[q1]);da<jw,sW>(q1b+mS,lI[q1]+mS);c9(q1);m2|=(1u<<q1);_s(h3,gT);ow{_w(gU,_e)q5b 8u;}_w(h3,gT);mad(k1c,a1,q1b,q08,sW,Y3,1);_s(gQ,g9)q48 jy;_s(ib,_e);if(mF&(1u<<sA)){_w(dU,eA);mF&=~(1u<<sA);}_w(ib,iw);Ua(lM[sA],k0c,0,sW);_s(gU,iw)q48 4u;_w(ib,_e);Ua(lM[sA]+jC,k1c,0,sW);_s(gU,_e)q48 8u;_s(cS,eA);}an<u32 kChunk=12u Pq Bm(_g*w,q21 ai,u32 uA){u32 tB,tE;_5SR<>(bE,ai,uA,tB,tE);if(tB>=tE)e7;a4 nP=tE-tB;OT sW=ju,mS=jx,tbE=j3;by u64 imD=_6,sX=Bp;_h*lC=_l(n5),*lS=lC+tbE,*lN=lC+2u*tbE;_h*lI[4]={_l(Bu),_l(147456ULL),_l(163840ULL),_l(180224ULL)};_h*lM[2]={_l(196608ULL),_l(229376ULL)};_x*l0A=e8<_x*q1g a0=l0A+nw,*a1=l0A+25600u;_r*l0B=e8<_r*q1g q0b=l0B,*q1b=l0B+j3,*bW=l0B+mR;_i*l0C=e8<_i*q1g k0c=l0C,*k1c=l0C+j3,*cO=l0C+mR;w9;HP u32 cK=nF,c0=nF,c1=nF,fl=0u,m2=0u,mF=0u;
#pragma unroll(1)
a5 cB=0u;cB<nP;cB+=kChunk){a4 cL=(nP-cB>kChunk)?kChunk:(nP-cB),tSt=2u*cL;u32 g0=tB+cB,u0=g0>>1u,pr0=u0/bE,bL0=u0-pr0*bE;u32 curG=g0,eo=bL0,curPr=pr0;u32 ir0=2u*pr0,sI=(u0&1u)^(g0&1u),pS=0u,nIr0=0u,xS=0u;u64 o0=U64(bL0)*sX+U64(ir0*jw)*j9+U64(sI*ju),o1=o0+8192ULL,pO=jA,nO0=jA,nO1=jA;ag p4=at,pp4=at,np4=at;if(m2&1u){ja(0u);m2&=~1u;}if(m2&2u){ja(1u);m2&=~2u;}_q(lI[0],o0);_f(0u);_q(lI[1],o1);_f(1u);
#pragma unroll(1)
a5 step=0u;step<=tSt;++step){ag doS1=(step<tSt),doS2=(step>0u),hN=(step+1u<tSt);u32 sA=step&1u,nA=1u-sA;if(hN){u32 ns=step+1u;np4=(ns>=cL);if(ns==cL){curG=g0;eo=bL0;curPr=pr0;}ad{++curG;if((curG&1u)==0u){if(++eo==bE){eo=0u;++curPr;}}}u32 nu=curG>>1u;xS=(nu&1u)^(curG&1u);nIr0=2u*curPr;nO0=U64(eo)*sX+U64(nIr0*jw)*j9+U64(xS*ju);nO1=nO0+8192ULL;}if(doS2)_5S2<>(w,lC,lS,lN,lM,l0A,bW,cO,nA,pS,pp4,pO,cK,fl,mF);ag l2=(hN&&!np4),l1=(doS1&&cL==1u&&p4);if(l2||l1){u32 q0=(l1?sA:nA)ZJ;u64 lO0=l1?o0:nO0,lO1=l1?o1:nO1;Ow if(l1)ao(aZ);_q(lI[q0],lO0);_f(q0);_q(lI[q1],lO1);_f(q1);}if(doS1)_5S1<>(lC,lS,lN,lI,lM,a0,a1,q0b,q1b,k0c,k1c,sA,ir0,p4,c0,c1,fl,m2,mF);if(hN&&np4&&cL>=2u){u32 q0=nA ZJ;Ow ao(aZ);_q(lI[q0],nO0);_f(q0);_q(lI[q1],nO1);_f(q1);}if(doS1){pp4=p4;pS=sI;pO=o0;}if(hN){p4=np4;ir0=nIr0;sI=xS;o0=nO0;o1=nO1;}}}up;PE)if(m2&(1u<<q))ja(q);if(mF&1u)_w(dU,iw);if(mF&2u)_w(dU,_e);pg _w(gQ,_e);ta _w(gQ,ia);if(fl&jy)_w(gQ,g9);ox _w(gU,iw);ow _w(gU,_e);q3l _w(gU,ia);q5w}_t YH ak _5RV(_u*dst,_u*src,_u*tmp,u32 cnt,ag i0,Oi*rH){Hc
#pragma unroll
a5 b=0u;b P0 b){u32 sb=(i0&&b<2u)?b:(b^1u);Ff}B3 Jg(VA0);_p;
#pragma unroll
a5 b=0u;b P0 b){Fu}B3 Jg(VA0);_p;if(i0){_9(jA,0xFFULL);iZ(_z(tmp),_z(dst),YW(cnt),Uc,16);_p;IT h8(YI(tmp+ju),rH,P_ADDR(tmp),8,1);if(cnt>8u)h8(YI(tmp+u6),rH,P_ADDR(tmp+jy),8,1);FG iZ(_z(dst),_z(tmp+ju),YW(cnt),Yv,1);_p;IT}}an<ag kSg=at Pc _5BH(_g*hG,Uf ub,_u*hC,Oi*rH,u32 bL,u32 pr,u32 sub,u32 em,u32 dt){_9(jA,_m);by u64 sliceH=_6;u64 h0o=U64(2u*bL)*sliceH,h1o=kSg?h0o:(h0o+sliceH);u32 nR=(OO==0u)?9u:8u,irP q5t uB,pP0=R28_PI(irP,j1),kO q5t 0u:(sub*8u),nS=dt-em+1u;_u*hP=YR(ub),*hM=YR(ub+4608u),*pP=YR(ub+9216u),*pN=YR(ub+13824u),*cz=YR(ub+18432u);ej<ae,j1,jw>(hG,h0o,hP,hM,pP0,kO,nR);ej<ae,j1,jw>(hG,h1o,hP+nR*jC,hM+nR*jC,pP0,kO,nR);_s(gv,ia);_w(gv,ia);u32 nRw=2u*nR;eh<j1,jw>(pP,hP,nRw);{Hc
#pragma unroll
a5 cb=0u;cb R9 cb){
#pragma unroll
oc;r P0 r){sA[r]=Y5(hM+(15u-r)*j1+cb*jw);u32 cs=cb*jw+r;dA[r]=Y5(pN+((cs==0u)?0u:R28_INV_PI(j1-cs,j1))*jw);}B3 YB(UP,YW(nRw),Zy);}if(em==0u){FG iZ(_z(cz),_z(pN),YW(nRw),Uc,32);_p;IT h8(YI(cz+jC),rH,P_ADDR(cz),8,1);h8(YI(cz+640u),rH,P_ADDR(cz+jy),8,1);if(nRw>jw)h8(YI(cz+n4),rH,P_ADDR(cz+ju),8,1);FG iZ(_z(pN),_z(cz+jC),YW(nRw),1,1,32,1);}}_p;IT k_ rP=YW(nS*2u);o9;j<nR;++j){aK(pP+j*jC Pw,pP+j*jC Pw,pN+(nR-1u-j)*jC Pw,rP,_v);aK(pP+(nR+j)*jC Pw,pP+(nR+j)*jC Pw,pN+(2u*nR-1u-j)*jC Pw,rP,_v);}_p;ae qH=b_(0.0625f),nqH=b_(-0.0625f);if(nS==2u){k_ rh=YW(nR*4u);gy(pP,pP,qH,rh aa;gy(pP+nR*jC,pP+nR*jC,nqH,rh aa;}ad{o9;j<nR;++j){gy(pP+j*jC Pw,pP+j*jC Pw,qH,2 aa;gy(pP+(nR+j)*jC Pw,pP+(nR+j)*jC Pw,nqH,2 aa;}}_p;_9(jA,_m);a5 q5q<nS;++si){_u*d0=hC+si*4608u,*d1=d0+yM,*s0=pP+(em+si)*ju,*s1=s0+nR*jC;iZ(_z(d0),_z(s0),YW(nR),Yv,32);iZ(_z(d0+jy),_z(s0+jy),YW(nR),Yv,32);iZ(_z(d1),_z(s1),YW(nR),Yv,32);iZ(_z(d1+jy),_z(s1+jy),YW(nR),Yv,32);}_p;_s(gF,ia);_w(gF,ia);}Ou _5V(_u*pR,_u*nR,_u*xN,_u*r0,_u*t0,_u*hB,Oi*rH,ag isS0){_u*pI=pR+jz,*nI=nR+jz,*r1=r0+jz,*t1=t0+jz,*h0=hB,*h1=hB+yM;_9(_m,_m);_5RV<>(r0,nR,t0,jw,isS0,rH);
#pragma unroll
o9;P3){u32 nj=7u-j;Iq I4}_p;aA(r0,h0,t0,16,_v);aA(t0,h1,nR,16,_v);aA(r1,h0,t1,16,_v);aA(t1,h1,nI,16,_v);_p;aK(pR,r0,t0,16,_v);aK(pI,r1,t1,16,_v);
#pragma unroll
o9;P3){u32 nj=7u-j;Ir Is}_p;_5RV<>(xN,nR,r0,jw,isS0,rH);}Ou _5PS(_g*w,Uf ub,_u*hB,Oi*rH,u32 pr,u32 sub,u32 sI,u64 gP,u64 gN){by u64 imD=_6;by iQ gH=jw PO isS0=(sI==0u);_u*ioP[2]={YR(ub),YR(ub+jx)},*ioN[2]={YR(ub+jz),YR(ub+ny)};_u*r0=YR(ub+j3),*t0=YR(ub+yf),*xN[2]={YR(ub+nn),YR(ub+mR)};if(pr>0u||sub>0u){u32 k2P q5t 0u:(sub*8u),k2NMin=15u-(k2P+7u);u64 oP=gP+U64(k2P)*j9,oN=gN+U64(k2NMin)*j9;TY(RS,w+oP,0,8);TY(RS+jz,w+oP+imD,0,8);TY(ioN[0],w+oN,0,8);TY(ioN[0]+jz,w+oN+imD,0,8);_s(gv,iw);_w(gv,iw);_5V<>(RS,ioN[0],xN[0],r0,t0,hB,rH,isS0);_s(ie,iw);_w(ie,iw);TX(w+oP,RS,0,8);TX(w+oP+imD,RS+jz,0,8);TX(w+oN,xN[0],0,8);TX(w+oN+imD,xN[0]+jz,0,8);_s(gA,iw);_w(gA,iw);e7;}u32 rL[3]={0u,8u,1u},cLs[3]={1u,1u,7u};ag sL[3]={am,am,at};u64 oP[2],oN[2];oP[0]=gP;TY(RS,w+oP[0],0,1);TY(RS+ju,w+oP[0]+imD,0,1);_s(gv,iw);IT u32 fl=0u;
#pragma unroll(1)
a5 gi=0u;gi<3u;++gi){Pp gi&1u,nSl=1u-sl;OW _e:iw,nEv=nSl?_e:iw;if(gi+1u<3u){if(fl&(1u<<nSl)){_w(gA,nEv);JL}u32 nri=rL[gi+1u],nc=cLs[gi+1u];ag nsc=sL[gi+1u];oP q37=gP+U64(nri)*j9;TY(ioP q37,w+oP q37,0,YO(nc));TY(ioP q37+nc*ju,w+oP q37+imD,0,YO(nc));if(!nsc){oN q37=gN+U64(jw-(nri+nc-1u))*j9;TY(ioN q37,w+oN q37,0,YO(nc));TY(ioN q37+nc*ju,w+oN q37+imD,0,YO(nc));}_s(gv,nEv);}u32 ri0=rL[gi],cnt=cLs[gi];ag sC=sL[gi];_w(gv,ev);k_ rP=YW(cnt*2u);_u*r1=r0 S7,*t1=t0 S7,*pR=Ru,*pI=Ru S7;_u*h0=hB+ri0*ju,*h1=hB+yM+ri0*ju;if(sC){_5RV<>(t0,Ru,r0,2u,isS0,rH);aK(r0,pR,t0,2,_v);aX(t0,t0,pR,2,_v);aX(r1,t1,pI,2,_v);aK(t1,pI,t1,2,_v);_p;aA(r0,h0,r0,2,_v);aA(t0,h1,t0,2,_v);aA(r1,h0,r1,2,_v);aA(t1,h1,t1,2,_v);_p;aK(pR,r0,t0,2,_v);aK(pI,r1,t1,2,_v);_p;}ad{_u*nR=ioN[sl],*nI=ioN[sl]S7;_5RV<>(r0,nR,t0,2u*cnt,isS0,rH);o9;j<cnt;++j){u32 nj=PX j;Iq I4}_p;aA(r0,h0,t0,rP,_v);aA(t0,h1,nR,rP,_v);aA(r1,h0,t1,rP,_v);aA(t1,h1,nI,rP,_v);_p;aK(pR,r0,t0,rP,_v);aK(pI,r1,t1,rP,_v);o9;j<cnt;++j){u32 nj=PX j;Ir Is}_p;_5RV<>(xN[sl],nR,r0,2u*cnt,isS0,rH);}_s(ie,ev);_w(ie,ev);TX(w+oP[sl],Ru,0,YO(cnt));TX(w+oP[sl]+imD,Ru S7,0,YO(cnt));if(!sC){TX(w+oN[sl],xN[sl],0,YO(cnt));TX(w+oN[sl]+imD,xN[sl]S7,0,YO(cnt));}_s(gA,ev)q48(1u<<sl);}pg _w(gA,iw);ta _w(gA,_e);}an<ag kSg=at Pq F16_512_RFMV(gn h,_g*w,Uf ub,Oi*rH,q21 av,u32 uA){a4 aic=av>>1u,sub=av&1u;u32 tB,tE;_5SR<>(bE,aic,uA,tB,tE);if(tB>=tE)e7;a4 nP=tE-tB;_g*hG=YK(h);_u*hC=YR(ub+19456u);u32 cB=0u,cE=0u,hO[12];
#pragma unroll(1)
a5 ti=0u;ti<nP;++ti){if(ti>=cE){if(ti>0u){_s(gS,iw);_w(gS,iw);_s(gA,iw);_w(gA,iw);}cB=ti;cE=ti;aE(cE<nP){u32 g0=tB+cE,u0=g0>>1u,bL0,pr0,s0;_5DG<>(g0,bE,bL0,pr0,s0);u32 grp=(cE+1u<nP&&((g0+1u)>>1u)==u0)PA;u32 bs=cE-cB;if(bs>0u&&(bs+grp)>12u)lL;_5BH<kSg>(hG,ub,hC+bs*4608u,rH,bL0,pr0,sub,(grp==2u)?0u:s0,(grp==2u)?1u:s0);if(grp==2u){hO[bs]=bs+s0;hO[bs+1u]=bs+(1u-s0);}ad{hO[bs]=bs;}cE+=grp;}}u32 ee=tB+ti,bL,pr,sI;_5DG<>(ee,bE,bL,pr,sI);_u*hB=hC+hO[ti-cB]*4608u;u32 irP q5t uB,irN q5t sub:(2u*pr+1u);u64 gP=U64(bL)*Bp+U64(irP*jw)*j9+U64(sI*ju),gN=U64(bL)*Bp+U64(irN*jw)*j9+U64(sI*ju);ao(bY);_5PS<>(w,ub,hB,rH,pr,sub,sI,gP,gN);pG;Zr;}q5w}
Og,OF,Pf,u32 kBhMode=0u,ag bt=at,ag kOdd=at Pq RZT28(UA,OK,OS*td){GD q36(!gz){(ak)gl;(ak)h;(ak)out;(ak)td;e7;}ad{OT N=N1*N2,M=N;by ab bG=(N==jC)?ut:j2;by ab y2=(N==ju)?256.0f:1024.0f;a4 PB B,ep=td->l7,gC=OX PO cu=(Rv 1u)?am:((Rv 2u)?at:(td->Pg));Ry gw=YK(out);a4 grs=M;Ox imD=U64(N)*U64(M);Ox dC=lf*U64(N)*U64(M);if l8{Ij y6 P_(N1==j1 OG jw&&Rv 2u){IS Y8(l1W,q2m(Bo<j1 Od hC),UV,(i5)0);YS(ij,gT)P_(kOdd){pt{oo;d6<YL>(gl q0u);uW;Bm<12u>(gw,1u,hj,gC);uW;d6<am,am>(out q0u);uW;YS(ij,gT);}}d6<at>(gl,gw,ep,hj,gC);uW;Bm<12u>(gw,ep,hj,gC);uW;d6<am>(out,gw,ep,hj,gC);e7;}IS Y8(l1W,q2m(Bo<N1 Od hC),0,1,YO((4u*N1*N1)>>4u),Ys);YS(ij,gT);YT(ij,gT);OT kPre=(R7)?1u:3u;a4 Be=B&~1u P_(kOdd){pt{oo P_(Pr){ya<at,N1,kPre,kPre,am>(gl q0u,UZ,!cu);uW;Ht uW;ya<am,N1,kPre,kPre,am>(out q0u,UZ,at);}ad{FRC16_32<at,3u,3u>(gl+lo,gw,1u,1u,hj,gC|(!cu?0x10000u:0u),UZ);uW;Ht uW;FRC16_32<am,3u,3u>(out+lo,gw,1u,1u,hj,gC,UZ);}uW;}}q36(Pr){ya<at,N1,kPre,kPre>(gl,gw,ep,hj,gC,UZ,!cu);uW;F1 ya<am,N1,kPre,kPre>(out,gw,ep,hj,gC,UZ);}ad{FRC16_32<at,3u,3u>(gl,gw,Be,ep,hj,gC,UZ);uW;F1 FRC16_32<am,3u,3u>(out,gw,Be,ep,hj,gC,UZ);}e7;}a4 hK RP;oe;Oi*dQ=YP(ub+47616u),*ei=dQ+ju,*aY=YP(ub+48512u);Uf cz=ub+48384u,dcTmp=ub+48640u;Ey q36(Rv 1u){uU;a5 i=1u;i<N2;++i)aY[i]=(i-1u)*2u;a5 i=N2;i q3g i)aY[i]=0u;q5n{pt{EE}}GF}Om(Rv 2u){q36(N1==j1 OG jw){
#pragma unroll(1)
oc;r R9 r){aY[r*jw]=(r*jw+15u)*2u;
#pragma unroll
a5 i=1u;Pe)aY[r*jw+i]=(r*jw+i-1u)*2u;}
#pragma unroll
a5 r=2u;r OP r){aY[r*jw]=(r*jw+15u)*2u;
#pragma unroll
a5 i=1u;Pe)aY[r*jw+i]=(r*jw+i-1u)*2u;}q5n{pt{oo;ao(6u);F16_512_RFMV<am>(h+lo,gw,ub,aY,1u,hK,gC);}}F16_512_RFMV<>(h,gw,ub,aY,ep,hK,gC);q5w e7;}uU;a5 i=1u;i<N2;++i)aY[i]=(i-1u)*2u;a5 i=N2;i q3g i)aY[i]=0u;q5n{pt{oo;ao(6u);eO<jt,Um,bt>(gl+lo,h+lo,gw,ub,dcTmp,cz,aY,dQ,ei,1u,1u,hK,gC,bG,y2,UZ);}}ED}q2h(cu){uU;a5 i=1u;i<N2;++i)aY[i]=(i-1u)*2u;a5 i=N2;i q3g i)aY[i]=0u;q5n{pt{EE}}GF}ad{uU;a5 i=1u;i<N2;++i)aY[i]=(i-1u)*2u;a5 i=N2;i q3g i)aY[i]=0u;q5n{pt{oo;ao(6u)P_(N2==j1)BhB16_32<0,bt>(h+lo,gw,ub,cz,aY,1u,1u,hK,gC,bG,UZ);ad eO<jt,Um,bt>(gl+lo,h+lo,gw,ub,dcTmp,cz,aY,dQ,ei,1u,1u,hK,gC,bG,y2,UZ);}}q36(N2==j1)BhB16_32<0,bt>(h,gw,ub,cz,aY,B&~1u,ep,hK,gC,bG,UZ);ad{ED}}q5w}}
}
#define Zt u32
#define Zz uint8_t
#define ZK vaxpy
#define ZM vmla
#define ZN u64
#define ZR uint32_t
#define ZX nullptr
lY cy{G2
#define qe static __aicore__ __attribute__((noinline))
#define qd static __aicore__ __attribute__((always_inline)) inline
#define qc(f,d,a,b,r) f(d,a,b,r,1,1,1,8,8,8)
#define qb(f,d,a,b,r) f(d,a,b,r,1,1,8,8)
#define qa(d,c,r) vector_dup(d,c,r,1,1,8,8)
#define qj static_cast<uint8_t>
#define qh static_cast<uint16_t>
#define qi static_cast<u32>
#define qf static_cast<float>
#define qg static_cast<int32_t>

#define k4 Zt p=0u;p<4u;++p
#define k5 ;qk();
#define k6 rH,rL,iH,iL,
#define k7 for(k4)
#define k8 ;}else
#define k9 af Zt 
#define ka DU,xv[p]
#define kc qe void
#define kd ;qA();
#define ke false,Dn
#define kf ;qr();
#define kg true,Dn
#define kh sc+ql(p)
#define ki xB,0,0
#define kk +192u,DU,v3
#define kl N<=128u
#define ko ,0.0f}
#define kp ;qu();
#define kr Qy,st,s
#define kt ,N,fR,v3
#define ku qt();jh
#define kv e4 ab*
#define kw xe,xe+64u,xe+128u,
#define kx Xq<ab>
#define ky ;else 
#define kz }}else
#define kA ,1,1,8
#define kD =0.0f;
#define kE ,0,1,ki
#define kF ,mC,v3
#define kG ;Xz<ab>
#define kI qs();i4
#define kJ DU+4096u
#define kK ,N,fR,Vp
#define kM ,kw xe kk
#define kQ xv[p],DU
#define kT *st;Uf
#define kU ();for
#define kW Zt j=0u;j<
#define kX template<typename 
#define kY ,GM_ADDR 
#define kZ (usedCores)
#define K0 hF,hO,N,M,
#define K1 zh,zi,zj,zk,
#define K2 if(kl)
#define K3 ,0,1u,
#define K4 ;if by
#define K6 ,1u,zt,zt,zt
#define K7 ,1u,zu,zu,zu
#define K8 Zt k=0u;
#define K9 xc+p*V5
#define Ka >(iw);
#define Kb ;k7{VJ
#define Kc qC kZ;
#define Kd xH0V<false>
#define Ke ,Qy,Xk
#define Kf +2u*N,
#define Kg return;}
#define Kh +(lc>>1u)
#define Ki ;af ZN 
#define Kj kh*pSt+ql
#define Kk ,ZX,gI
#define Km h4<DT_FIELD,
#define Kn e6 ZR*
#define Ko af iQ 
#define Kp ,xl kF
#define Kq *xj+ql
#define Kr 1.0f ko
#define Ks >::value
#define Kt r=1.0-u/
#define Ku DU+3u*N,
#define Kv ,DC,DU,v3
#define Kw k6 mC,
#define Kx +128u,
#define Ky }qA();
#define Kz qd ak 
#define KA by ag 
#define KB ,ke,v3
#define KC  if by
#define KD ,kg,v3
#define KE ,Uf v3
#define KF {qA();
#define KG DU Kf 
#define KH  xf kt
#define KI e4 zm*
#define KJ ql(wsStride)
#define KK +256u,
#define KL gq ap ak 
#define KM +ql(r)*
#define KN ,Zz Qy,
#define KO  k8 if
#define KP ,bool 
#define KQ  K3 ki
#define KR -1.0f;
#define KS ,false,
#define KT DY,DZ,ve,vf,
#define KU &(M-1u)
#define KV ,V4+xJ+ql
#define KW ,xO,N,v3
#define KX [k]=pR.
#define KY [k]=pI.
#define KZ ql(N)*
#define p5 (mC<=128u)
#define p7 ,xv[p]
Kz qk(){wt;}kX T>qd ZN ql(T x){e7 e5<ZN>(x);}kX T>qd ZN qm(T p){e7 e8<ZN>(p);}kX T>qd Uh qn(T p){e7 e8<Uh>(p);}kX T>qd Kn qo(T p){e7 e8<Kn>(p);}kX A,au B>kV h4{aj KA nY=at;};kX A>kV h4<A,A>{aj KA nY=am;};an<ag Cond,au T,au F>kV bx{ld pp=T;};kX T,au F>kV bx<at,T,F>{ld pp=F;};KL qp(){PG S_V Px S_V Ka}KL qq(){PG V_S Px V_S Ka}KL qr(){PG gv Px gv Ka}KL qs(){PG gF Px gF Ka}KL qt(){PG ie Px ie Ka}KL qu(){PG gS Px gS Ka}KL qv(){PG MTE2_S Px MTE2_S Ka}KL qw(){PG S_MTE3 Px S_MTE3 Ka}KL qx(){PG w5 Px w5 Ka}KL qy(){PG gA Px gA Ka}KL qz(){PG MTE3_S Px MTE3_S Ka}Kz qA(){Gv}Kz qB(Zt n){dT m=(n>=jv)?iO:((n==0u)?jA:((j8<<n)-j8));ik(jA,m);}Kz qC(Zt qD){q3e if(qD>1u){Ea}}kV Df{ab hi;ab lo;};by Df qE(j6 x){ab h=qf(x);ab l=qf(x-e5<j6>(h));e7{h,l};}by ak qF(ab a,ab&h,ab&l){ab c=u9*a;ab t=c-a;h=c-t;l=a-h;}by j6 qG(j6 th){j6 u=th*th;j6 Kt 182.0;Kt 132.0*r;Kt 90.0*r;Kt 56.0*r;Kt 30.0*r;Kt 12.0*r;Kt 2.0*r;e7 r;}by j6 qH(j6 th){j6 u=th*th;j6 Kt 210.0;Kt 156.0*r;Kt 110.0*r;Kt 72.0*r;Kt 42.0*r;Kt 20.0*r;Kt 6.0*r;e7 th*r;}kV lt(64)qI{ab o_[lE];};by qI qJ(){qI t{};by j6 qK=6.28318530717958647692528676655900577;li(K8 k<jy;++k){j6 c=1.0,s=0.0;if(k==0u){c=1.0;s=0.0 KO(k==j1){c=0.0;s=-1.0 KO(k==jv){c=-1.0;s=0.0 KO(k==96u){c=0.0;s=1.0 k8{ag qM=(k>=jv);Zt k1=qM?(jy-k):k;ag qN=(k1>j1);Zt k2=qN?(jv-k1):k1;ag qO=(k2>jw);Zt k3=qO?(j1-k2):k2;j6 th=(e5<j6>(k3)/128.0)*qK;j6 cv=qG(th);j6 sv=qH(th);c=qO?sv:cv;s=qO?cv:sv;if(qN)c=-c;if(qM)s=-s;s=-s;}Df cr=qE(c),ci=qE(s);ab rh=j4,rl=j4,ih=j4,il kD qF(cr.hi,rh,rl);qF(ci.hi,ih,il);t.o_[0u+k]=cr.hi;t.o_[jy+k]=cr.lo;t.o_[ju+k]=rh;t.o_[u6+k]=rl;t.o_[jC+k]=ci.hi;t.o_[640u+k]=ci.lo;t.o_[n4+k]=ih;t.o_[896u+k]=il;}e7 t;}an Rn qP{lt(64)OC qI val=qJ();};by Df qQ=qE(6.28318530717958647692528676655900577);by Df qR[12]={qE(1.0),qE(-1.0/2.0),qE(1.0/24.0),qE(-1.0/720.0),qE(1.0/40320.0),qE(-1.0/3628800.0),qE(1.0/479001600.0),qE(-1.0/87178291200.0),qE(1.0/20922789888000.0),qE(-1.0/6402373705728000.0),qE(1.0/2432902008176640000.0),qE(-1.0/1124000727777607680000.0),};by Df qS[12]={qE(1.0),qE(-1.0/6.0),qE(1.0/120.0),qE(-1.0/5040.0),qE(1.0/362880.0),qE(-1.0/39916800.0),qE(1.0/6227020800.0),qE(-1.0/1307674368000.0),qE(1.0/355687428096000.0),qE(-1.0/121645100408832000.0),qE(1.0/51090942171709440000.0),qE(-1.0/25852016738884976640000.0),};qd ab qT ZS{aC ab r=a+b;e7 r;}qd ab qU ZS{aC ab r=a-b;e7 r;}qd ab qV ZS{aC ab r=a*b;e7 r;}qd Df qW ZS{ab s=qT(a,b);e7{s,qU(b,qU(s,a))};}qd Df qX ZS{ab s=qT(a,b);ab bb=qU(s,a);e7{s,qT(qU(a,qU(s,bb)),qU(b,bb))};}qd Df qY(ab a){ab c=qV(u9,a);ab t=qU(c,a);ab hi=qU(c,t);e7{hi,qU(a,hi)};}qd Df qZ ZS{ab p=qV(a,b);Df as=qY(a),bs=qY(b);ab e=qT(qT(qT(qU(qV(as.hi,bs.hi),p),qV(as.hi,bs.lo)),qV(as.lo,bs.hi)),qV(as.lo,bs.lo));e7{p,e};}qd Df q_(Df a,Df b){Df s=qX(a.hi,b.hi);e7 qW(s.hi,qT(s.lo,qT(a.lo,b.lo)));}qd Df Qa(Df a,Df b){e7 q_(a,{-b.hi,-b.lo});}qd Df Qb(Df a,Df b){Df p=qZ(a.hi,b.hi);e7 qW(p.hi,qT(p.lo,qT(qV(a.hi,b.lo),qV(a.lo,b.hi))));}qd Df Qc(Df a,ab b){Df p=qZ(a.hi,b);e7 qW(p.hi,qT(p.lo,qV(a.lo,b)));}qe Df Qd(Df a,Df b){ab q1=a.hi/b.hi;Df r=Qa(a,Qc(b,q1));ab q2=r.hi/b.hi;r=Qa(r,Qc(b,q2));ab q3=r.hi/b.hi;e7 q_(qW(q1,q2),{q3 ko);}kc Qe(Zt k,Zt L KP Qf,Df&wr,Df&wi){ag Qg=(L>0u)&&((L&(L-1u))==0u);Zt km=Qg?(k&(L-1u)):(k%L);if(km==0u){wr={Kr;wi={j4 ko;Kg if(Qg){Zt Qh=L>>1u;if(km==Qh){wr={-Kr;wi={j4 ko;Kg Zt qL=L>>2u;if(km==qL){wr={j4 ko;wi={Qf?j2:-Kr;Kg if(km==(Qh+qL)){wr={j4 ko;wi={Qf?-j2:Kr;Kg}ag qM=at,qN=at,qO=at;Df Qi;if(Qg){Zt Qh=L>>1u,qL=L>>2u,oL=L>>3u;qM=(km>=Qh);Zt k1=qM?(L-km):km;qN=(k1>qL);Zt k2=qN?(Qh-k1):k1;qO=(k2>oL);Zt k3=qO?(qL-k2):k2;ab Qj=j2/qf(qg(L));Qi={qf(qg(k3))*Qj ko k8{Qi=Qd({qf(qg(km))ko,{qf(qg(L))ko);if(Qi.hi>ll){Qi=Qa({Kr,Qi);qM=am;}if(Qi.hi>ut){Qi=Qa({ll ko,Qi);qN=am;}if(Qi.hi>Bw){Qi=Qa({ut ko,Qi);qO=am;}}Df Qk=Qb(Qi,qQ);Df u=Qb(Qk,Qk);Df c0=qR[7],s0=qS[7];li(int d=6;d>=0;--d){c0=q_(Qb(c0,u),qR[d]);s0=q_(Qb(s0,u),qS[d]);}s0=Qb(s0,Qk);Df c=qO?s0:c0;Df s=qO?c0:s0;if(qN){c.hi=-c.hi;c.lo=-c.lo;}if(qM){s.hi=-s.hi;s.lo=-s.lo;}wr=c;wi=Qf?s:Df{-s.hi,-s.lo};}kc Ql(Uf Qm,Uf Qn,Uf Qo,Uf Qp,Uf Qq,Uf Qr,Uf Qs,Uf Qt,Uf Qu,Uf Qv,Uf Qw,Uf Qx Ot,Uf s){Yr*st,s4=s+4u kT s5=s+5u*Yh=s+7u*st,Z5+9u*st;tA(aK,s0,Qq,Qs);FK tA(aK,s7,Qv,Qx)k5 cG(s3,s0,Qq);cG(s8,s5,Qu)k5 cG(s1,Qs,s3);G9 cG(s9,s5,s8)k5 cG(s4,Qq,s4);cG(s9,Qu,s9)k5 tA(aK,s1,s4,s1);tA(aK,s6,s9,s6)k5 tA(aK,s1,s1,s2);tA(aK,s6,s6,s7)k5 tA(aK,Qm,s0,s1);tA(aK,Qo,s5,s6)k5 cG(s3,Qm,s0);cG(s8,Qo,s5)k5 cG(Qn,s1,s3);cG(Qp,s6,s8)k5}kc Qz(Uf Qm,Uf Qn,Uf Qo,Uf Qp,Uf o3H,Uf o3L,Uf o4H,Uf o4L,Uf Qq,Uf Qr,Uf Qs,Uf Qt,Uf Qu,Uf Qv,Uf Qw,Uf Qx,Uf QA,Uf a3L,Uf b3H,Uf b3L,Uf QB,Uf a4L,Uf b4H,Uf b4L Ot,Uf s){Yr*st,s4=s+4u kT s5=s+5u*Yh=s+7u*st,Z5+9u kT q0=s+10u*st,q1=s+11u*st,q2=s+12u*st,q3=s+13u*st,q4=s+14u kT q5=s+15u*st,q6=s+jw*st,q7=s+17u*st,q8=s+18u*st,q9=s+19u*st;tA(aK,s0,Qq,Qs);FK tA(aK,s7,Qv,Qx);tA(aK,q0,QA,b3H);tA(aK,q2,a3L,b3L);tA(aK,q5,QB,b4H);tA(aK,q7,a4L,b4L)k5 cG(s3,s0,Qq);cG(s8,s5,Qu);cG(q3,q0,QA);cG(q8,q5,QB)k5 cG(s1,Qs,s3);G9 cG(s9,s5,s8);cG(q1,b3H,q3);cG(q4,q0,q3);cG(q6,b4H,q8);cG(q9,q5,q8)k5 cG(s4,Qq,s4);cG(s9,Qu,s9);cG(q4,QA,q4);cG(q9,QB,q9)k5 tA(aK,s1,s4,s1);tA(aK,s6,s9,s6);tA(aK,q1,q4,q1);tA(aK,q6,q9,q6)k5 tA(aK,s1,s1,s2);tA(aK,s6,s6,s7);tA(aK,q1,q1,q2);tA(aK,q6,q6,q7)k5 tA(aK,Qm,s0,s1);tA(aK,Qo,s5,s6);tA(aK,o3H,q0,q1);tA(aK,o4H,q5,q6)k5 cG(s3,Qm,s0);cG(s8,Qo,s5);cG(q3,o3H,q0);cG(q8,o4H,q5)k5 cG(Qn,s1,s3);cG(Qp,s6,s8);cG(o3L,q1,q3);cG(o4L,q6,q8)k5}Kz QC(Uf QD,Uf QE,Uf QF,Uf QG,q28 Ot,Uf s){Uf QL=s+20u*st,QM=s+21u*st,QN=s+22u*st,QO=s+23u*st;ab QP=KR Aj(QL,QH,QP);Aj(QM,QI,QP);Aj(QN,QJ,QP);Aj(QO,QK,QP)k5 Qz(QD,QE,QH,QI,QF,QG,QJ,QK,QD,QE,QH,QI,QD,QE,QL,QM,QF,QG,QJ,QK,QF,QG,QN,QO,kr);}Kz QQ(Uf aH,Uf aL,Uf bH,Uf bL Ot,Uf s){Uf nbH=s+10u*st,nbL=s+11u*st;ab QP=KR Aj(nbH,bH,QP);Aj(nbL,bL,QP)k5 Ql(aH,aL,bH,bL,aH,aL,bH,bL,aH,aL,nbH,nbL,kr);}kc QR(q2c){Uf s0=s,s1=s KK s2=s+jC,s3=s+n4,s4=s+jB;tA(aK,s0,QU,QW);tA(aK,s2,QV,QX)k5 cG(s3,s0,QU)k5 cG(s1,QW,s3);cG(s4,s0,s3)k5 cG(s4,QU,s4)k5 tA(aK,s1,s4,s1)k5 tA(aK,s1,s1,s2)k5 tA(aK,QS,s0,s1)k5 cG(s3,QS,s0)k5 cG(QT,s1,s3)k5}Kz QY(q2c){Uf QZ=s+n7,Q0=s+ua;ab QP=KR Aj(QZ,QW,QP);Aj(Q0,QX,QP)k5 QR(QS,QT,QU,QV,QZ,Q0,Qy,s);}kc Q1(q2c){Uf s0=s,s1=s KK s2=s+jC,s3=s+n4;Uf s4=s+jB,s5=s+tn,s6=s+n7,s7=s+ua;ab Q2=u9;tA(aA,s0,QU,QW);Aj(s3,QU,Q2);Aj(s5,QW,Q2)k5 cG(s1,s3,QU);cG(s6,s5,QW)k5 cG(s1,s3,s1);cG(s3,s5,s6)k5 cG(s2,QU,s1);cG(s4,QW,s3)k5 tA(aA,s5,s1,s3)k5 cG(s5,s5,s0)k5 tA(ZM,s5,s1,s4)k5 tA(ZM,s5,s2,s3)k5 tA(ZM,s5,s2,s4)k5 tA(ZM,s5,QU,QX)k5 tA(ZM,s5,QV,QW)k5 tA(aK,QS,s0,s5)k5 cG(s6,QS,s0)k5 cG(QT,s5,s6)k5}kc Q3(Ue,ab Q4,ab Q5,ab Q6,ab Q7,ab Q8,ab Q9,ab Q_,ab Da Ot,Uf s){q0d=s+5u*Yh _k s+11u*st;ab Q2=u9,QP=KR Aj(s0,rH,Q4);Aj(s1,iH,Q8);Aj(s2,rH,Q8);Aj(s3,iH,Q4);Aj(s4,rH,Q2);Aj(s5,iH,Q2)k5 cG(s6,s4,rH);cG(s7,s5,iH)k5 cG(s8,s4,s6);cG(s9,s5,s7)k5 cG(Db,rH,s8);cG(Dc,iH,s9)k5 Aj(s4,s8,Q6);Aj(s5,s9,Q_);Aj(s6,s8,Q_);Aj(s7,s9,Q6)k5 cG(s4,s4,s0);cG(s5,s5,s1);cG(s6,s6,s2);cG(s7,s7,s3)k5 Ak(ZK,s4,s8,Q7);Ak(ZK,s5,s9,Da);Ak(ZK,s6,s8,Da);Ak(ZK,s7,s9,Q7)k5 Ak(ZK,s4,Db,Q6);Ak(ZK,s5,Dc,Q_);Ak(ZK,s6,Db,Q_);Ak(ZK,s7,Dc,Q6)k5 Ak(ZK,s4,Db,Q7);Ak(ZK,s5,Dc,Da);Ak(ZK,s6,Db,Da);Ak(ZK,s7,Dc,Q7)k5 Ak(ZK,s4,rH,Q5);Ak(ZK,s5,iH,Q9);Ak(ZK,s6,rH,Q9);Ak(ZK,s7,iH,Q5)k5 Ak(ZK,s4,rL,Q4);Ak(ZK,s5,iL,Q8);Ak(ZK,s6,rL,Q8);Ak(ZK,s7,iL,Q4)k5 tA(aK,s8,s0,s4);tA(aK,s9,s1,s5);tA(aK,Db,s2,s6);It GX}kc Dd(Ue,q28 Ot,Uf s){q0d=s+5u*Yh _k s+11u kT De=s+12u*st,Dg=s+13u*st,Dh=s+14u*st,Di=s+15u kT s16=s+jw*st,s17=s+17u*st,s18=s+18u*st,s19=s+19u*st;ab Q2=u9,QP=KR tA(aA,s0,rH,QH);tA(aA,s1,iH,QJ);tA(aA,s2,rH,QJ);tA(aA,s3,iH,QH);Aj(s4,rH,Q2);Aj(s5,iH,Q2);Aj(s6,QH,Q2);Aj(s7,QJ,Q2)k5 cG(s16,s4,rH);cG(s17,s5,iH);cG(s18,s6,QH);cG(s19,s7,QJ)k5 cG(s8,s4,s16);cG(s9,s5,s17);cG(Db,s6,s18);cG(Dc,s7,s19)k5 cG(De,rH,s8);cG(Dg,iH,s9);cG(Dh,QH,Db);cG(Di,QJ,Dc)k5 tA(aA,s4,s8,Db);tA(aA,s5,s9,Dc);tA(aA,s6,s8,Dc);tA(aA,s7,s9,Db)k5 cG(s4,s4,s0);cG(s5,s5,s1);cG(s6,s6,s2);cG(s7,s7,s3)k5 tA(ZM,s4,s8,Dh);tA(ZM,s5,s9,Di);tA(ZM,s6,s8,Di);tA(ZM,s7,s9,Dh)k5 tA(ZM,s4,De,Db);tA(ZM,s5,Dg,Dc);tA(ZM,s6,De,Dc);tA(ZM,s7,Dg,Db)k5 tA(ZM,s4,De,Dh);tA(ZM,s5,Dg,Di);tA(ZM,s6,De,Di);tA(ZM,s7,Dg,Dh)k5 if(QI!=ZX){tA(ZM,s4,rH,QI);tA(ZM,s5,iH,QK);tA(ZM,s6,rH,QK);tA(ZM,s7,iH,QI)k5}tA(ZM,s4,rL,QH);tA(ZM,s5,iL,QJ);tA(ZM,s6,rL,QJ);tA(ZM,s7,iL,QH)k5 tA(aK,s8,s0,s4);tA(aK,s9,s1,s5);tA(aK,Db,s2,s6);It GX}kc Dj(Ue,Uf hH,Uf hL Ot,Uf s){q0d=s+5u*Yh _k s+11u*st;ab Q2=u9;tA(aA,s0,rH,hH);tA(aA,s1,iH,hH);Aj(s2,rH,Q2);Aj(s3,iH,Q2);Aj(s4,hH,Q2)k5 cG(s5,s2,rH);cG(s6,s3,iH);cG(s7,s4,hH)k5 cG(s8,s2,s5);cG(s9,s3,s6);cG(Db,s4,s7)k5 cG(s5,rH,s8);cG(s6,iH,s9);cG(s7,hH,Db)k5 tA(aA,s2,s8,Db);tA(aA,s3,s9,Db)k5 cG(s2,s2,s0);cG(s3,s3,s1)k5 tA(ZM,s2,s8,s7);tA(ZM,s3,s9,s7)k5 tA(ZM,s2,s5,Db);tA(ZM,s3,s6,Db)k5 tA(ZM,s2,s5,s7);tA(ZM,s3,s6,s7)k5 if(hL!=ZX){tA(ZM,s2,rH,hL);tA(ZM,s3,iH,hL)k5}tA(ZM,s2,rL,hH);tA(ZM,s3,iL,hH)k5 tA(aK,rH,s0,s2);tA(aK,iH,s1,s3)k5 cG(Dc,rH,s0);cG(s4,iH,s1)k5 cG(rL,s2,Dc);cG(iL,s3,s4)k5}Kz Dk(Ue KP Dl Ot,Uf s){ab z=j4,QP=KR Uf tH=s,tL=s+st;Ak(aW,tH,rH,z);Ak(aW,tL,rL,z)k5 if(!Dl){Ak(aW,rH,iH,z);Ak(aW,rL,iL,z)k5 Aj(iH,tH,QP);Aj(iL,tL,QP)k5}ad{Aj(rH,iH,QP);Aj(rL,iL,QP)k5 Ak(aW,iH,tH,z);Ak(aW,iL,tL,z)k5}}kc Dm(Ue,ab sR,ab sI,Uf Dn Ot,Uf s){ab Do=Dn[jw],Dp=Dn[144u],cH=Dn[272u],cL=Dn[400u];QQ(k6 kr);ag Dq=(sR*sI>j4);Uf aH=Dq?iH:rH,aL=Dq?iL:rL;Uf bH=Dq?rH:iH,bL=Dq?rL:iL;ab Dr=sR*Do,Ds=sR*Dp,arH=sR*cH,arL=sR*cL;ab Dt=sI*Do,Du=sI*Dp,brH=sI*cH,brL=sI*cL;ab Q2=u9;q0d=s+5u*Yh _k s+11u*st;Aj(s0,aH,Dr);Aj(s1,bH,Dt);Aj(s2,aH,Q2);Aj(s3,bH,Q2)k5 cG(s4,s2,aH);cG(s5,s3,bH)k5 cG(s6,s2,s4);cG(s7,s3,s5)k5 cG(s8,aH,s6);cG(s9,bH,s7)k5 Aj(s2,s6,arH);Aj(s3,s7,brH)k5 cG(s2,s2,s0);cG(s3,s3,s1)k5 Ak(ZK,s2,s6,arL);Ak(ZK,s3,s7,brL)k5 Ak(ZK,s2,s8,arH);Ak(ZK,s3,s9,brH)k5 Ak(ZK,s2,s8,arL);Ak(ZK,s3,s9,brL)k5 Ak(ZK,s2,aH,Ds);Ak(ZK,s3,bH,Du)k5 Ak(ZK,s2,aL,Dr);Ak(ZK,s3,bL,Dt)k5 tA(aK,Db,s0,s2);tA(aK,Dc,s1,s3)k5 cG(s4,Db,s0);cG(s5,Dc,s1)k5 ab z kD Ak(aW,rH,Db,z);Ak(aW,iH,Dc,z);cG(rL,s2,s4);cG(iL,s3,s5)k5}Kz Dv(Ue,Zt Dw KP Dl,ab Dx,Uf Dn Ot,Uf s){if(Dw==j1){Dk(k6 Dl,kr)k8 if(Dw==96u){Dk(k6!Dl,kr)k8 if((Dw&31u)==jw){ab sR=(Dw==jw||Dw==112u)?j2:KR ab sI=((Dw==jw||Dw==48u)?-j2:j2)*Dx;Dm(k6 sR,sI,Dn,kr)k8{Q3(k6 Dn[Dw],Dn[jy+Dw],Dn[ju+Dw],Dn[u6+Dw],Dn[jC+Dw]*Dx,Dn[640u+Dw]*Dx,Dn[n4+Dw]*Dx,Dn[896u+Dw]*Dx,kr);}}qd Zt Dy(Zt Dw,Zt L){if(L==4u)e7 Dw;if(L==8u)e7((Dw&3u)<<1u)|(Dw>>2u);if(L==jw)e7((Dw&3u)<<2u)|(Dw>>2u);if(L==j1)e7((Dw&3u)<<3u)|(((Dw>>2u)&3u)<<1u)|(Dw>>4u);if(L==jv)e7((Dw&3u)<<4u)|(Dw&12u)|(Dw>>4u);e7((Dw&3u)<<5u)|(((Dw>>2u)&3u)<<3u)|(((Dw>>4u)&3u)<<1u)|(Dw>>6u);}kc Dz(Ue,Zt L,Zt W KP Dl,Uf Dn,Uf s){k9 st=(W<=jv)?jv:W;af RW((W<=jv)?1u:(W>>6u))q3a Dx=Dl?-j2:j2;ab DA=j4,QP=KR qB(W);Zt DB=L;if(L==8u||L==j1||L==jy){k9 q=L>>1u;k9 DC=jy/L;li(K8 k<q;++k){Zt oa=k*W,ob=(k+q)*W;QC(rH+oa,rL+oa,iH+oa,iL+oa,rH+ob,rL+ob,iH+ob,iL+ob,kr);if(k!=0u){Dv(rH+ob,rL+ob,iH+ob,iL+ob,k q0v);}}DB=L>>1u;}li(;DB>=4u;DB>>=2u){k9 q=DB>>2u;k9 DC=jy/DB;Uf t0=s,t1=s+st,t2=s RD,t3=s+3u kT t4=s+4u*st,t5=s+5u*st,t6=s+6u*st,t7=s+7u kT DD=s+8u*st;a7 DE=0u;DE<L;DE+=DB){li(K8 k<q;++k){Zt o0=(DE+k)*W;Zt o1=o0+q*W;Zt o2=o1+q*W;Zt o3=o2+q*W;QC(Z1+o2,rL+o2,iH+o2,iL+o2,kr);QC(rH+o1,Yy,q0r o3,iL+o3,kr);Dk(q0r o3,iL+o3,Dl,kr);Ak(aW,t0,rH+o2,DA);Ak(aW,t1,rL+o2,DA);Ak(aW,t2,iH+o2,DA);Ak(aW,t3,iL+o2,DA);Aj(t4,rH+o1,QP);Aj(t5,rL+o1,QP);Aj(t6,iH+o1,QP);Aj(t7,iL+o1,QP)k5 Qz(rH+o0,rL+o0,rH+o2,rL+o2,iH+o0,iL+o0,iH+o2,iL+o2,rH+o0,rL+o0,rH+o1,rL+o1,rH+o0,rL+o0,t4,t5,iH+o0,iL+o0,iH+o1,iL+o1,iH+o0,iL+o0,t6,t7,Qy,st,DD);Aj(t4,rH+o3,QP);Aj(t5,rL+o3,QP);Aj(t6,iH+o3,QP);Aj(t7,iL+o3,QP)k5 Qz(rH+o1,rL+o1,q0r o1,iL+o1,iH+o3,iL+o3,Ye,rH+o3,rL+o3,Ye,t4,t5,ZD,iH+o3,iL+o3,ZD,t6,t7,Qy,st,DD);if(k!=0u){Dv(rH+o1,Yy,k q0v);Dv(rH+o2,rL+o2,iH+o2,iL+o2,(2u*k)q0v);Dv(q0r o3,iL+o3,(3u*k)q0v);}}}}if(L>4u){ZN DF=jA,DG=jA;Uf c0=s,c1=s+st,c2=s RD,c3=s+3u kT d0=s+4u*st,d1=s+5u*st,d2=s+6u*st,d3=s+7u*st;a7 i=0u;i<L;++i){ag vis=(i<jv)?(((DF>>i)&j8)!=jA):(((DG>>(i-jv))&j8)!=jA);if(vis)continue;Zt DH=Dy(i,L);if(DH==i){if(i<jv)DF|=(j8<<i)ky DG|=(j8<<(i-jv));continue;}Zt oi=i*W;Ak(aW,c0,rH+oi,DA);Ak(aW,c1,rL+oi,DA);Ak(aW,c2,iH+oi,DA);Ak(aW,c3,iL+oi,DA)k5 if(i<jv)DF|=(j8<<i)ky DG|=(j8<<(i-jv));Zt DI=i;a7 DJ=0u;DJ<L;++DJ){Zt DK=Dy(DI,L);Zt on=DK*W;if(DK==i){Ak(aW,rH+on,c0,DA);Ak(aW,rL+on,c1,DA);Ak(aW,iH+on,c2,DA);Ak(aW,iL+on,c3,DA)k5 lL;}Ak(aW,d0,rH+on,DA);Ak(aW,d1,rL+on,DA);Ak(aW,d2,iH+on,DA);Ak(aW,d3,iL+on,DA)k5 Ak(aW,rH+on,c0,DA);Ak(aW,rL+on,c1,DA);Ak(aW,iH+on,c2,DA);Ak(aW,iL+on,c3,DA)k5 Ak(aW,c0,d0,DA);Ak(aW,c1,d1,DA);Ak(aW,c2,d2,DA);Ak(aW,c3,d3,DA)k5 if(DK<jv)DF|=(j8<<DK)ky DG|=(j8<<(DK-jv));DI=DK;}}Ky}kc DL(ZE R,Zt C,Zt DO,Zt DP,Uf DQ){ZN OJ,Py;tb{a7 q45 C;c+=8u){ZN sB=qm(DN+c);ZN dB=qm(DM+c*DO);a7 i=0u;Ps){OH ql(i)*ql(DP)*lv;uh=sL[i];}li(K8 k OP k){IU dL[2u*k+1u]=qm(DQ+k*8u);}B2 cF(UP,1u,0u,0u);kz{af RW(C>>3u);Ko DR=(Qy>1u)?qh(DO):0u;Ko DS=(Qy>1u)OD;wp;r<R;r+=jw){ZN sB=qm(DN+r*DP);ZN dB=qm(DM+r);a7 i=0u;Pe)OH ql(i)*ql(DP)*lv;li(K8 k OP k){IU dL[2u*k+1u]=dL[2u*k+0u]+j5;}B2 cF(UP,Qy,DR,DS);}}qk();}Kz DT(Ue,Uf DU,Zt R,Zt C,Uf DQ){Zt n=R*C;Zz DV=qj((n+63u)>>6u);ab z=j4 kd Uf DW[4]={UC};k7{DL(DU,DW[p],R,C,R,C,DQ);qb(aW,DW[p],DU,z,DV)k5}}kc DX(Uf DY,Uf DZ,Uf D0,Uf D1,Zt L,Zt L2,Uf s)KF qq kU(kW jv;++j){Zt Dw=(j<L2)?j:0u;s[j]=qf(qg(Dw))/qf(qg(L));}qp();ab z kD Uf frH=s KK frL=s+jC,D2=s+n4,D3=s+jB;Uf uH=s+tn,uL=s+n7,kH=s+ua,kL=s+jz;Uf cH=s+yM,cL=s+np,sH=s+2816u,D4=s+n9;Uf mS=s+3328u;qb(aW,frH,s,z,1);qa(frL,z,1);ab tpH=qQ.hi,tpL=qQ.lo;qa(kH,tpH,1);qa(kL,tpL,1)k5 Q1(D2,D3,frH,frL,kH,kL,1,mS);Q1(uH,uL,D2,D3,D2,D3,1,mS);ab D5=qR[7].hi,D6=qR[7].lo;ab D7=qS[7].hi,D8=qS[7].lo;qa(cH,D5,1);qa(cL,D6,1);qa(sH,D7,1);qa(D4,D8,1)k5 li(int d=6;d>=0;--d){ab D9=qR[d].hi,D_=qR[d].lo;ab fa=qS[d].hi,fb=qS[d].lo;Q1(cH,cL,cH,cL,uH,uL,1,mS);qa(kH,D9,1);qa(kL,D_,1)k5 QR(cH,cL,cH,cL,kH,kL,1,mS);Q1(sH,D4,sH,D4,uH,uL,1,mS);qa(kH,fa,1);qa(kL,fb,1)k5 QR(sH,D4,sH,D4,kH,kL,1,mS);}Q1(sH,D4,sH,D4,D2,D3,1,mS);ab QP=KR qb(aW,DY,cH,z,1);qb(aW,DZ,cL,z,1);qb(gy,D0,sH,QP,1);qb(gy,D1,D4,QP,1)k5}kc fc(Ue,Zt L,Zt fd KP Dl,Uf Dn,Uf fe,Uf ff,Uf fg,Uf fh,Uf DU,Uf s){q1n jw;if(L==jC){q4j j1 KO(L==jB){q4j jv KO(L==jz){L1=j1;L2=jv KO(L==jx){L1=jv;L2=jv;}k9 W1=fd*L2;k9 W2=fd*L1;k9 tot=fd*L;ab DA=j4,QP=KR Dz(k6 L1,W1,Dl,Dn,s);k9 fi=(W1<=jv)?jv:W1;af Zz fj=qj((W1<=jv)?1u:(W1>>6u));if(L1==jw){Uf fk=DU,fl=DU+jC,fm=DU+jB,fn=DU+n7;Uf fo=DU+jz,fp=DU+yM,fq=DU+np,fr=DU+2816u;Uf fs=DU+n9,ft=DU+3136u,fu=DU+3200u,fv=DU+3264u kd Av(fk,fe);Av(fl,ff);if(Dl){qb(gy,fm,fg,QP,1);qb(gy,fn,fh,QP,1)k8{Av(fm,fg);Av(fn,fh);}qk();Av(fk+jv,fk);Av(fl+jv,fl);Av(fm+jv,fm);Av(fn+jv,fn)k5 Dd(fk+jv,fl+jv,fm+jv,fn+jv,fk,fl,fm,fn,1u,jv,s);qb(aW,fk+jy,fk,DA,2);qb(aW,fl+jy,fl,DA,2);qb(aW,fm+jy,fm,DA,2);qb(aW,fn+jy,fn,DA,2);aW(fo,fk+jv,DA,2 kA,0);aW(fp,fl+jv,DA,2 kA,0);aW(fq,fm+jv,DA,2 kA,0);aW(fr,fn+jv,DA,2 kA,0)k5 Dd(fk Kx fl Kx fm Kx fn Kx fo,fp,fq,fr,2u,jy,s);qb(aW,fk+ju,fk,DA,4);qb(aW,fl+ju,fl,DA,4);qb(aW,fm+ju,fm,DA,4);qb(aW,fn+ju,fn,DA,4);TR(fo,fk+n8);TR(fp,fl+n8);TR(fq,fm+n8);TR(fr,fn+n8)k5 Dd(fk KK fl KK fm KK fn KK fo,fp,fq,fr,4u,ju,s);Av(fs,fk+448u);Av(ft,fl+448u);Av(fu,fm+448u);Av(fv,fn+448u)k5 af dT fw=(L2>=jv)?iO:((j8<<L2)-j8);af dT fx=(W1>=jv)?iO:((j8<<W1)-j8);a7 ae=0u;ae R9 ae){if(ae==1u)KF TR(fo,fs);TR(fp,ft);TR(fq,fu);TR(fr,fv)k5 Dd(fk,fl,fm,fn,fo,fp,fq,fr,4u,ju,s);Dd(fk KK fl KK fm KK fn KK fo,fp,fq,fr,3u,n8,s);}k9 nJ=(ae==0u)?8u:7u;k9 fy=(ae==0u)?1u:9u;li(kW nJ;++j){Zt fz=j*jv;if(L2==jv){Gv aW(fo,fk q12,0);aW(fp,fl q12,0);aW(fq,fm q12,0);aW(fr,fn q12,0)k8{ik(jA,fw);wp;r<fd;++r){Zt fA=r*L2;Av(fo+fA,fk+fz);Av(fp+fA,fl+fz);Av(fq+fA,fm+fz);Av(fr+fA,fn+fz);}}qk();ik(jA,fx);Zt fB=(fy+j)*W1;He}kz{Uf fC=DU,fD=DU+jv,fE=DU Kx fF=DU+n8;Uf fG=DU KK fH=DU+yL,fI=DU+u6,fJ=DU+448u;Uf fo=DU+jC,fp=DU+n4,fq=DU+jB,fr=DU+tn kd Av(fC,fe);Av(fD,ff);if(Dl){qb(gy,fE,fg,QP,1);qb(gy,fF,fh,QP,1)k8{Av(fE,fg);Av(fF,fh);}qk();Av(fG,fC);Av(fH,fD);Av(fI,fE);Av(fJ,fF)k5 a7 k1=1u;k1<L1;++k1){if(k1>1u)KF Dd(fG,fH,fI,fJ,fC,fD,fE,fF,1u,jv,s);}qB(L2);wp;r<fd;++r){Zt fA=r*L2;Av(fo+fA,fG);Av(fp+fA,fH);Av(fq+fA,fI);Av(fr+fA,fJ);}qk();qB(W1);Zt fB=k1*W1;He}Ky Zz fK=qj((tot+63u)>>6u);Uf DW[4]={UC};k7{wp;r<fd;++r){DL(DU+r*L1,DW[p]+r*L2,L1,L2,W2,W1,s);}qb(aW,DW[p],DU,DA,fK)k5}Dz(k6 L2,W2,Dl,Dn,s);}kc fL(Uf fM,Uf fN,Uf fO,Zt n)KF RW((n+31u)>>5u);aP(qo(fM),qo(fO),qo(fO),Qy kA,0);Bv(qo(fN),qo(fO),qo(fO),Qy)k5}Kz fP(Kn fQ,Kn fR,Zt fS){li(kW j1;++j){fQ[2u*j]=j*4u;fQ[q5s]=(j1+j)*4u;}if(fS<=jv){li(kW fS;++j)fR[j]=((fS-j)&(fS-1u))*4u;a7 j=fS;j q3g j)fR[j]=0u k8{li(kW jv;++j)fR[j]=(jv-j)*4u;}qp();}kc fT(Uf fU,Uf fV,Uf fW,Zt n,Kn Dw,Uf fX)KF ON a7 RJ n;fA+=j1){Zt DI=((n-fA)>j1)?j1:(n-fA);qB(DI);Av(fX,fV+fA);Av(fX+j1,fW+fA)k5 qB(DI*2u);h8(qo(fU+2u*fA),Dw,qi(qm(fX)),8,1)k5 Ky}kc fY(ZE L,Kn fZ,Uf f0){if(L<=jv){qB(L);h8(qo(DM),fZ,qi(qm(DN)),8,1)k5 qA();Kg qA();ON a7 RJ L;fA+=jv){Zt f1=L-fA-jv;Zt f2=(fA==0u)?0u:(L-fA);Av(f0,DN+f1);Av(f0+jv,DN+f2)k5 h8(qo(DM+fA),fZ,qi(qm(f0)),8,1)k5}}kc f3(Uf f4,Uf f5,Uf f6,Uf f7,Uf f8,Uf f9,Uf f_,Uf va,Uf h0,Uf vb,Uf h1,Uf vc,Zt N KP vd,ab DY,ab DZ,ab ve,ab vf,ab D0,ab D1,ab vg,ab vh,Uf vi,Uf s,Zt vj=jv){k9 cl=(N<vj)?N:vj;k9 st=(cl<=jv)?jv:cl;af RW((cl<=jv)?1u:q5k);Uf vk=vi,vl=vi+st,vm=vi RD,vn=vi+3u kT vo=vi+4u*st,vp=vi+5u*st,vq=vi+6u*st,vr=vi+7u kT vs=vi+8u*st,vt=vi+9u*st,vu=vi+10u*st,vv=vi+11u kT vw=vi+12u*st,vx=vi+13u*st,vy=vi+14u*st,vz=vi+15u kT vA=vi+jw*st,vB=vi+17u*st,vC=vi+18u*st,vD=vi+19u kT vE=vi+20u*st,vF=vi+21u*st,vG=vi+22u*st,vH=vi+23u kT vJ=vi+24u*st;ab DA=j4,vK=ll,vL=-ll,QP=-j2 kd qa(vJ,DA,Qy)k5 qB(cl);a7 RJ N;fA+=cl){Ak(aW,vk,f8+fA,DA);Ak(aW,vl,f9+fA,DA);Aj(vm,f_+fA,QP);Aj(vn,va+fA,QP);Aj(vw,f8+fA,QP);Aj(vx,f9+fA,QP);Ak(aW,vy,f_+fA,DA);Ak(aW,vz,va+fA,DA)k5 Qz(vo,vp,vA,vB,vq,vr,vC,vD,f4+fA,f5+fA,vk,vl,f4+fA,f5+fA,vw,vx,f6+fA,f7+fA,vm,vn,f6+fA,f7+fA,vy,vz,kr);Ga Gb Aj(vs,vC,vK);Aj(vt,vD,vK);Aj(vu,vA,vL);Aj(vv,vB,vL)k5 Q3(vs,vt,vu,vv,Ux,kr);Aj(vk,vs,QP);Aj(vl,vt,QP);Aj(vm,vu,QP);Aj(vn,vv,QP)k5 Qz(vw,vx,vA,vB,vy,vz,vC,vD,vo,vp,vs,vt,vo,vp,vk,vl,vq,vr,vu,vv,vq,vr,vm,vn,kr);Ql(vE,vF,vG,vH,h0+fA,vJ,vb+fA,vJ,h1+fA,vJ,vc+fA,vJ,kr);Aj(vE,vE,vK);Aj(vF,vF,vK);Aj(vG,vG,vK);Aj(vH,vH,vK)k5 Dj(vw,vx,vy,vz,vE,vF,kr);Dj(vA,vB,vC,vD,vG,vH,kr);Aj(vk,vA,QP);Aj(vl,vB,QP);Aj(vm,vC,QP);Aj(vn,vD,QP)k5 Qz(vo,vp,vs,vt,vq,vr,vu,vv,vw,vx,vA,vB,vw,vx,vk,vl,vy,vz,vC,vD,vy,vz,vm,vn,kr);Ga Gb Aj(vs,vs,vK);Aj(vt,vt,vK);Aj(vu,vu,vK);Aj(vv,vv,vK)k5 Q3(vs,vt,vu,vv,KT-D0,-D1,-vg,-vh,kr);Aj(vm,vu,QP);Aj(vn,vv,QP);Aj(vk,vq,QP);Aj(vl,vr,QP)k5 if(vd){Ql(f4+fA,f5+fA,f6+fA,f7+fA,vo,vp,vm,vn,vq,vr,vs,vt,kr)k8{Qz(f4+fA,f5+fA,f8+fA,f9+fA,f6+fA,f7+fA,f_+fA,va+fA,vo,vp,vm,vn,vo,vp,vu,vv,vq,vr,vs,vt,vk,vl,vs,vt,kr);}Ky}O_ vM(Ok,OS*td){CJ k9 YA,M q1j;Gz af ag vT=(!vP&&ot!=0u);k9 mC=vT q3w:M;k9 vU=N*mC;k9 vV=N*M;k9 i_=td->i_;k9 vW=qi(jf());if(vW>=i_)e7;e4 vS*vX=cN vS*>(vN);e4 vS*vY=cN vS*>(h);e4 vS*vZ=cN vS*>(vO)PO v0=(vU>jx);k9 v1=v0?j3:jx;k9 v2=v0?jx:7168u;oe;Uf rH=ub,rL=ub+v1,iH=ub+2u*v1,iL=ub+3u*v1;Uf DU=ub+4u*v1;Uf Dn=DU+j3;Uf v3=Dn+jB;Uf vi=v3+v2;Kn fQ=qo(vi+jz);Kn fR=qo(vi+2112u);F6 qv()kf Ko v4=qh(vP?(vV>>2u):(vQ?(vV>>4u):(vV>>3u)));af Zz v5=qj((vU+63u)>>6u);af Zz v6=v0?0u:qj((vV+63u)>>6u)Ki v7=vP?(ql(vV)*lf):ql(vV);ON ab v8=vT?(nO?(j2/qf(qg(vU))):2.0f):(nO?(j2/qf(qg(vV))):j2);a7 b=vW;q5e i_){ZN v9=ql(b)*v7;ZN v_=ql(b%Bh)*v7 kd if(!v0){q36(vQ){Uh Va=qn(kJ);i4(Va,vX+v9,q1l)kf aV(DU,Va,v6 kA,4)k5 fL(rH,iH,DU,vU)k8{i4(DU,vX+v9,q1l)kf fL(rH,iH,DU,vU);kz{a7 q=0u;PE){if(q>0u)qs();ZN Vb=v9+ql(q)*nz K4(vQ){Uh Va=qn(v3);i4(Va,vX+Vb,0,1,ju,0,0)kf aV(DU,Va,jv kA,4)k5}ad{i4(DU,vX+Vb,0,1,jC,0,0)kf}fL(rH+q*jz,iH+q*jz,DU,jz);}}qa(rL,DA,v5);qa(iL,DA,v5)k5 Dz(k6 N,mC KB);DT(k6 DU,N kF);Dz(Kw N KB)kd KC(vP){if(!v0){i4(DU,vY+v_,q1l)kf Uf Vc=v3,Vd=v3+jx;fL(Vc,Vd,DU,vU);DL(DU,Vc,N,M,N,M,vi+1984u);DL(kJ,Vd,N,M,N,M,vi+1984u);a7 RJ vU;fA+=ju){Zt DI=((vU-fA)>ju)?ju:(vU-fA);BV kz{k9 Ve=M>>2u;Ko Vf=qh((2u*Ve)>>3u);Ko Vg=qh((2u*M-2u*Ve)>>3u);a7 s=0u;s P9 s){Zt c0=s*Ve;kI(DU,vY+v_+ql(c0)*lf,0,qh(N),Vf,Vg,0)kf fL(kJ,DU+ny,DU,jz);DL(DU,kJ,N,Ve,N,Ve,v3);DL(DU+jz,DU+ny,N,Ve,N,Ve,v3);Zt Vh=c0*N;a7 RJ jz;fA+=jy){Dd(rH+Vh+fA,rL+Vh+fA,iH+Vh+fA,iL+Vh+fA,DU+fA,ZX,DU+jz+fA,ZX,2u,jy,v3);}}}qA()k8 if(!v0){q36(vQ){Uh Va=qn(kJ);i4(Va,vY+v_,q1l)kf aV(DU,Va,v6 kA,4)k5}ad{i4(DU,vY+v_,q1l)kf}DL(v3,DU,N,M,N,M,kJ);qb(aW,DU,v3,DA,v6)k5 k9 Vi=Re;EM Uf Vp=v3+yM;li(K8 k<=Vi;++k){Fy Zt c0=k,Vs=(M-c0)KU;Zt c1=k+mC,Vt=(M-c1)KU;fY(Vn,DU+Vs*N kK);fY(Vo,DU+Vt*N kK);FB BY if(M<=jy){Cp B9 uJ{Ek}f3(rH+o0,UU,Vj,Vk,Vl,Vm,DU+c0*N,Vn,DU+c1*N,Vo,N,Vr,Ux,vi,v3);if(!Vr){Ca}kz{k9 Vv=mC>>2u;k9 Vi=Re;Ko Vf=qh(vQ?(Vv>>4u):(Vv>>3u));Ko Vg=qh(vQ?((M-Vv)>>4u):((M-Vv)>>3u));EM Uf Vp=v3+yM;Uf Vw=v3+np,Vx=v3+2688u;k9 Vy[2][4]={{0u,7u,4u,3u},{1u,6u,5u,2u}};a7 g=0u;g R9 g){a7 q5q P9 si){Zt Vz=Vy[g][si]*Vv;qs()K4(vQ){Uh Va=qn(v3+2816u);i4(Va,vY+v_+ql(Vz),0,qh(N),Vf,Vg,0);qr()kd aV(v3,Va,j1 kA,4)k5}ad{i4(v3,vY+v_+ql(Vz),0,qh(N),Vf,Vg,0)kf}DL(DU+si*jz,v3,N,Vv,N,Vv,v3+3840u);}Zt VA=(g==0u)?0u:Vv;Zt VB=(g==0u)?(Vv-1u):Vi;a7 k=VA;k<=VB;++k){Fy Uf VC,VD,VE,VF;if(g==0u){if(k==0u){VC=DU;VD=DU;VE=kJ;VF=kJ k8{VC=DU+k*N;VD=DU+jz+(Vv-k)*N;VE=kJ+k*N;VF=DU+ny+(Vv-k)*N;kz{if(k==Vv){VC=DU;VD=Vw;VE=kJ;VF=Vx KO(k==Vi){VC=DU+ny;VD=DU+jz;VE=DU+jz;VF=DU+ny k8{Zt lk=k-Vv;VC=DU+lk*N;VD=DU+jz+(Vv-lk)*N;VE=kJ+lk*N;VF=DU+ny+(Vv-lk)*N;}}fY(Vn,VD kK);fY(Vo,VF kK);FB BY if(M<=jy){Cp B9 uJ{Ek}f3(rH+o0,UU,Vj,Vk,Vl,Vm,VC,Vn,VE,Vo,N,Vr,Ux,vi,v3);if(!Vr){Ca}}if(g==0u)KF Zz VG=qj(N>>6u);qb(aW,Vw,DU+jz,DA,VG);qb(aW,Vx,DU+ny,DA,VG)k5}}}Dz(Kw N KD);DT(k6 DU,mC,N,v3);Dz(k6 N,mC KD)kd if(v8!=j2){qb(gy,rH,rH,v8,v5);qb(gy,rL,rL,v8,v5);qb(gy,iH,iH,v8,v5);qb(gy,iL,iL,v8,v5)k5}qc(aK,rH,rH,rL,v5);qc(aK,iH,iH,iL,v5)k5 if(!v0){fT(DU,rH,iH,vU,fQ,v3)K4(vQ){Uh VH=qn(v3);tM(VH,DU,v6)k5 ku(vZ+v9,VH,q1l)k8{ku(vZ+v9,DU,q1l);kz{a7 q=0u;PE){ZN Vb=v9+ql(q)*nz;fT(DU,rH+q*jz,iH+q*jz,jz,fQ,v3)K4(vQ){Uh VH=qn(v3)kd tM(VH,DU,jv)k5 ku(vZ+Vb,VH,0,1,ju,0,0)k8{ku(vZ+Vb,DU,0,1,jC,0,0);}qu();}}qy()kp}}kc VI q0j{ON if(L<=jy){DL(DM,DN,fd,L,fd,L,v3);Kg if(fd==1u)KF RW((L+63u)>>6u);Ak(aW,DM,DN,DA)k5 Kg q1n jw;if(L==jC){q4j j1 KO(L==jB){q4j jv KO(L==jz){L1=j1;L2=jv KO(L==jx){L1=jv;L2=jv;}qB(L2);a7 n1=0u;n1<L1;++n1){wp;r<fd;++r){qb(aW,DM+(n1*fd+r)*L2,DN+r*L+n1*L2,DA,1);}}qk()kd}kc VJ q0j{ON if(L<=jy){DL(DM,DN,L,fd,L,fd,v3);Kg if(fd==1u)KF RW((L+63u)>>6u);Ak(aW,DM,DN,DA)k5 Kg q1n jw;if(L==jC){q4j j1 KO(L==jB){q4j jv KO(L==jz){L1=j1;L2=jv KO(L==jx){L1=jv;L2=jv;}qB(L1);a7 k2=0u;k2<L2;++k2){wp;r<fd;++r){qb(aW,DM+r*L+k2*L1,DN+(k2*fd+r)*L1,DA,1);}}qk()kd}kc VK q0j{q1n(L==jC)Pj;a7 k2=0u;k2<L2;++k2){DL(DM+k2*L1*fd,DN+k2*fd*L1,fd,L1,fd,L1,v3);}}kc VL q0j{q1n(L==jC)Pj;a7 n1=0u;n1<L1;++n1){DL(DM+n1*fd*L2,DN+n1*L2*fd,L2,fd,L2,fd,v3);}}kc VM(kv VN,kv VO,ZN VP,Zt VQ,Zt R,Zt C,Zt vW,Zt i_,Uf VR,Uf VS KE){k9 VT=(R>=jv)?jv:((R>=j1)Pj);k9 VU=(C>=jv)?jv:((C>=j1)Pj);k9 tR=R/VT,tC=C/VU;k9 VV=tR*tC;k9 VW=VQ*VV Ki VX=ql(R)*ql(C);Ko Vf=qh(VU>>3u);Ko Vg=qh((C-VU)>>3u);Ko VY=qh(VT>>3u);Ko VZ=qh((R-VT)>>3u);a7 t=vW;t<VW;t+=i_){Cm ZN V1=ql(lb)*VX+ql(br*VT)*C+ql(bc*VU);ZN V2=ql(lb)*VX+ql(bc*VU)*R+ql(br*VT);k7{i4(VR,VO+p*VP q2a,Vg,0)kf uy;ku(VN+p*VP+V2,VS,0,qh(VU),VY,0,VZ);qy()kp}}}O_ V3(kv V4 kY h,ZN V5,Zt b0,Zt VQ,Zt Bh,q0y vW,Zt i_,Uf VR,Uf VS KE){CJ e4 vS*vY=cN vS*>(h);k9 V6 Ra 1u:VQ;k9 V7=vP?j1:jv;k9 VT=(N>=V7)?V7:((N>=j1)Pj);k9 VU=(M>=V7)?V7:((M>=j1)Pj);k9 tR=N/VT,tC=M/VU;k9 VV=tR*tC;k9 VW=V6*VV Ki V8=q4x;Ko VY=qh(VT>>3u);Ko VZ=qh((N-VT)>>3u);k9 V9=VT*VU kd a7 t=vW;t<VW;t+=i_){Cm Zt hb Rj((b0+lb)%Bh);ZN V2=ql(lb)*V8+ql(bc*VU)*N+ql(br*VT)K4(vQ){HZ iQ Vf=qh(VU>>4u);iQ Vg=qh((M-VU)>>4u);Uh V_=qn(VS);i4(V_,vY q2a,Vg,0)kf aV(VR,V_,qj(V9>>6u)kA,4)k5 uy;ku(V4+V2,VS,0,qh(VU),VY,0,VZ)k8 KC(vP){ZN V1=ql(hb)*(V8*lf)+ql(br*VT)*(ql(M)*lf)+ql(bc*VU)*lf;iQ Vf=qh((2u*VU)>>3u);iQ Vg=qh((2u*M-2u*VU)>>3u);i4(VR,vY q2a,Vg,0)kf fL(VR+jz,VR+n9,VR,V9);DL(VS,VR+jz,VT,VU,VT,VU,v3);DL(VS+jB,VR+n9,VT,VU,VT,VU,v3);Jo jh(V4+V5+V2,VS+jB,0,qh(VU),VY,0,VZ)k8{HZ iQ Vf=qh(VU>>3u);iQ Vg=qh((M-VU)>>3u);i4(VR,vY q2a,Vg,0)kf uy;Jo}qy()kp}}O_ xaC(Ok kY xb,Zt B,q0y Bh KP nO KP vT,Zt l6,Zt i_,ZN V5){CJ k9 mC=vT q3w:M;k9 vW=qi(jf());if(vW>=i_)e7;e4 vS*vX=cN vS*>(vN);e4 vS*vZ=cN vS*>(vO);kv V4=e8<kv>(xb);kv xc=V4+lv*V5;oe;Uf rH=ub,rL=ub+jx,iH=ub+j3,iL=ub+nn;Uf DU=ub+mR;Uf Dn=ub+nw;Uf xd=ub+25600u;Uf xe=ub+25856u;Uf v3=ub+26112u;Uf xf=ub+33280u;Kn fQ=qo(ub+37376u);Kn fR=qo(ub+37440u);F6 qv()kf if(mC>=ju){Zt L2r=(mC==ju)?jw:((mC==jC)?j1:jv);GK}if(N>=ju){F7}af ag xg=(mC<=jC);Zt xh=1u;if(mC<=jv)xh=(N<jv)?N:jv ky if(mC==jy)xh=(N<j1)?N:j1 ky if(mC==ju)xh=(N<jw)?N:jw ky if(mC==jC)xh=(N<8u)?N:8u ky if(mC==jB)xh=(N<4u)?N:4u ky if(mC==jz)xh=(N<2u)?N:2u ky xh=1u;k9 xi=N/xh Ki V8=q4x Ki xj=KZ ql(mC)Ki xk=vP?(V8*lf):V8;ON ab v8=vT?(nO?(j2/qf(qg(N*mC))):2.0f):(nO?(j2/qf(qg(N*M))):j2);a7 b0=0u;q5z l6){k9 VQ=((B-b0)>l6)?l6:(B-b0);Zt xl=xh;aE(xl>8u&&ql(VQ)*ql(N/xl)<ql kZ){xl Rl}k9 xm=N/xl;k9 xn=VQ*xm;a7 rt=vW;rt<xn;rt+=i_){Ee iQ xs=qh(vP?(xq>>2u):(vQ?(xq>>4u):(xq>>3u)));ZN v9=ql(b)*xk+ql(xo)*(vP?(ql(M)*lf):ql(M))kd KC(vQ){Uh Va=qn(kJ);i4(Va,vX+v9,0,1,xs,0,0)kf aV(DU,Va,xr kA,4)k5}ad{i4(DU,vX+v9,0,1,xs,0,0)kf}pY{wh k8{qb(aW,rL,DU,DA,DV);qa(iL,DA,DV)k5}VI(rH,rL Kp);Jz qa(iL,DA,DV)k5 if p5{Dz(Kw xl KB)k8{TP(Kw xl,ke);}if(xg){Uf xt[4]={UC};ZN V2=ql(lb)Kq(xo);iQ xu=qh(xl>>3u);iQ VZ=qh((N-xl)>>3u);if p5{qt();k7{jh(K9+V2,xt[p],ZG,0,VZ);kz{k7{VK(DU,xt[p]Kp);ku(K9+V2,DU,ZG,0,VZ)kp}kz{Uf xt[4]={UC};ZN V2=ql(lb)Kq(xo)*mC;iQ xu=qh(xp>>3u)Kb(DU,xt[p]Kp);ku(V4+p*V5+V2,DU,0,1,xu,0,0)kp}}qy()kp}if(xg){V3<jt>(V4,h,V5,b0,VQ,Bh,N,M,vW,i_,DU,kJ,v3);qC kZ k8{Kc VM(xc,V4,V5,VQ,N,mC,vW,i_,DU,kJ,v3);Kc V3<jt>(V4,h,V5,b0,VQ,Bh,N,M,vW,i_,DU,kJ,v3);Kc}Uf xv[4]={UC};if(vT){k9 Vi=Re;k9 xw=Vi-1u;Zt xx=(N<=jv)?j1:((N==jy)?jw:((N==ju)?8u:((N==jC)?4u:((N==jB)PA))));aE(xx>1u&&ql(VQ)*ql((xw+xx-1u)/xx)<ql kZ){xx Rl}k9 xy=(xw+xx-1u)/xx;k9 xz=1u+xy;k9 xA=VQ*xz;Ko xB=qh(N>>3u);af Zz xC=qj((N+63u)>>6u);Df xD={Kr,xE={j4 ko;if(M>jy)Qe(1u,M KS xD,xE);a7 ct=vW;ct<xA;ct+=i_){Zt lb=ct/xz;Zt xF=ct-lb*xz;Zt xG Rj lb;ZN xH=ql(lb)*xj;ZN xJ=ql(xG)*V8;if(xF==0u){Zt ks[2]={0u,Vi};if(N>=ju&&N<=jB){L3 k7{kI(DU,K9+xH kE);i4(DU+N,K9+xH+ql(Vi)*N kE)kf VI(kQ,2u,N,v3);}fc(k6 N,2u,ke kM)Kb(ka,2u,N,v3)kd qb(aW,q2p,DU,DA,xK)k5}a7 q5q R9 si){Zt k=ks[si],o0=si*N;k7{fY(q2p Kf Ro o0 kt);}C8 tg;t8;ab DY q4p j2:j4,DZ=j4,ve=DY,vf kD ab D0 q4p j4:-j2,D1=j4,vg=D0,vh kD f3(Z1 Kf rL Kf iH Kf iL Kf Wc,am,Ux,xf,v3,jy);}k7{VI(ka,2u,N,v3)kd qb(aW,q2p,DU,DA,xK)k5}fc(k6 N,2u,kg kM)Kb(ka,2u,N,v3);ku(K9+xH,DU kE);jh(K9+xH+ql(Vi)*N,DU+N kE)kp}qy()k8{a7 q5q R9 si){Zt k=ks[si];k7{i4(q2p,K9+xH+ql(k)*N kE);}qr();K2{k7{DL(q2b)kd T2(aW)k5}Dz(k6 N,8u KB);k7{DL(q27)kd qb(aW,q2p,DU,DA,xC)k5 kz{fc(k6 N,1u,ke kM);}k7{fY(Ro N p7 kt);}C8 tg;t8;ab DY q4p j2:j4,DZ=j4,ve=DY,vf kD ab D0 q4p j4:-j2,D1=j4,vg=D0,vh kD f3(k6 rH+N,rL+N,iH+N,iL+N,Wc,am,Ux,xf,v3,jy);K2{k7{DL(q2b)kd T2(aW)k5}Dz(k6 N,8u KD);k7{DL(q27)kd qb(aW,q2p,DU,DA,xC)k5 kz{fc(k6 N,1u,kg kM);}qt();k7{jh(K9+xH+ql(k)*N p7 kE);}qy()kp}kz{Zt xL=1u+(xF-1u)*xx;Zt V0=(xL<Vi)?(Vi-xL):0u;if(V0>xx)V0=xx;aE(V0>0u){Zt xM=xx;aE(xM>V0)xM Rl Zt xN=xM*2u;Zt xO=(kl&&xN<8u)?8u:xN;L5 k7{qs kU(kW xM;++j){GH i4(DU+q4g N,K9+xH+ql(kj)*N kE);i4(DU+(q5s)*N,K9+xH+ql(xQ)*N kE);}qr();VI(kQ KW);}K2{Dz(k6 N,xO KB)k8{fc(k6 N,xN,ke kM);}k7{VJ(ka KW)kd qb(aW,q2p,DU,DA,xP)k5}Df xS={Kr,xT={j4 ko;if(M>jy)Qe(xL,M KS xS,xT);li(kW xM;++j){GH Zt o0=q4g N,o1=(q5s)*N;Zt c0=kj,Vs=M-kj;Zt c1=kj+mC,Vt=mC-kj;k7{fY(xf p7+o1 kt)kd qb(aW,Ro o1,xf,DA,xC)k5}kI(DU KV(c0)*N kE);wB;tg;t8;ab Ux;if(M<=jy){Cn B9 uJ{if(j>0u){Df nr=Qa(Qb(xS,xD),Qb(xT,xE));Df ni=q_(Qb(xS,xE),Qb(xT,xD));xS=nr;xT=ni;}Cf CB vh=Vu.lo;}f3(Z1+o1,Yy,Wc KS Ux,xf,v3,jy);k7{fY(xf p7+o1 kt)kd qb(aW,Ro o1,xf,DA,xC)k5}}k7{VI(ka KW)kd qb(aW,q2p,DU,DA,qj((xO*N+63u)>>6u))k5}K2{Dz(k6 N,xO KD)k8{fc(k6 N,xN,kg kM);}k7{VJ(ka KW);qt kU(kW xM;++j){GH jh(K9+xH+ql(kj)*N,DU+q4g N kE);jh(K9+xH+ql(xQ)*N,DU+(q5s)*N kE);}qu();}qy();xL+=xM;V0-=xM;}}kz{Zt xU=1u;if(N<=jv)xU=(mC<jv)?mC:jv ky if(N==jy)xU=(mC<j1)?mC:j1 ky if(N==ju)xU=(mC<jw)?mC:jw ky if(N==jC)xU=(mC<8u)?mC:8u ky if(N==jB)xU=(mC<4u)?mC:4u ky if(N==jz)xU=(mC<2u)?mC:2u ky xU=1u;k9 xV=mC/xU;k9 xW=VQ*xV;k9 V9=xU*N;Ko xX=qh(V9>>3u);af Zz xY=qj((V9+63u)>>6u);a7 ct=vW;ct<xW;ct+=i_){Zt lb=ct/xV;Zt xZ=(ct-lb*xV)*xU;Zt xG Rj lb;ZN x0=ql(lb)Kq(xZ)*N;ZN v_=ql(xG)*V8+ql(xZ)*N;k7{i4(DU,K9+x0,0,1,xX,0,0)kf VI(kQ,Z8);qs();}K2{Dz(k6 N,xU KB)k8{fc(k6 N,xU,ke kM);}k7{VJ(ka,Z8)kd U6(aW)k5}kI(DU,V4+v_,0,1,xX,0,0)K4(vP){i4(kJ,V4+V5+v_,0,1,xX,0,0);}qr kU(Zt RJ V9;fA+=ju){Zt DI=((V9-fA)>ju)?ju:(V9-fA);tv;oM;qB(DI)K4(vP){Dd(q1a,ZX,kJ+fA,ZX,rp,st,v3)k8{Dj(q1a,ZX,rp,st,v3);}Ky k7{VI(ka,Z8)kd U6(aW)k5}K2{Dz(k6 N,xU KD)k8{fc(k6 N,xU,kg kM);}k7{VJ(ka,Z8);ku(K9+x0,DU,0,1,xX,0,0)kp}qy();}}Kc if(!xg){VM(V4,xc,V5,VQ,mC,N,vW,i_,DU,kJ,v3);Kc}a7 rt=vW;rt<xn;rt+=i_){Ee iQ xs=qh(vP?(xq>>2u):(vQ?(xq>>4u):(xq>>3u)));ZN x1=ql(b)*xk+ql(xo)*(vP?(ql(M)*lf):ql(M));if(xg){ZN V1=ql(lb)Kq(xo);iQ xu=qh(xl>>3u);iQ Vg=qh((N-xl)>>3u);if p5{k7{i4(q2p,K9+V1,ZG,Vg,0);}qr()k8{k7{i4(DU,K9+V1,ZG,Vg,0)kf VL(kQ Kp);qs();}kz{ZN V1=ql(lb)Kq(xo)*mC;iQ xu=qh(xp>>3u);k7{i4(DU,V4+p*V5+V1,0,1,xu,0,0)kf VI(kQ Kp);qs();}}if p5{Dz(Kw xl KD)k8{TP(Kw xl,kg);}VJ(DU,rH Kp)kd qb(aW,rH,DU,DA,DV)k5 VJ(DU,rL Kp)kd qb(aW,rL,DU,DA,DV)k5 pY{VJ(DU,iH Kp)kd qb(aW,iH,DU,DA,DV)k5 VJ(DU,iL Kp)kd qb(aW,iL,DU,DA,DV)k5 Ky if(v8!=j2){qb(gy,rH,rH,v8,DV);qb(gy,rL,rL,v8,DV);pY{qb(gy,iH,iH,v8,DV);qb(gy,iL,iL,v8,DV);}qk();}qc(aK,rH,rH,rL,DV);pY{qc(aK,iH,iH,iL,DV);}qk();pY{U2(DU)k8{qb(aW,DU,rH,DA,DV)k5}q36(vQ){Uh VH=qn(v3);tM(VH,DU,xr)k5 ku(vZ+x1,VH,0,1,xs,0,0)k8{ku(vZ+x1,DU,0,1,xs,0,0);}qy()kp}if(b0+l6<B)Kc}q3e}Kz wN(Ry hH,ZN hO,q0y cl,Uf tp,Uf dR){Zt cb=cl&~15u,cs=cl&15u;Uh hT=qn(tp+jB);a7 y=0u;y<N;y+=jv){Zt cr=((N-y)>jv)?jv:(N-y);qs();i4(hT,hH+hO+ql(y)*M+cb,0,qh(cr),1u,qh((M-jw)>>4u),0);qr();tF(tp,hT,qj((cr*jw)>>6u));qk();qq();a7 d=0u;d<cr;++d)dR[y+d]=tp[d*jw+cs];qp();}}an<ag vP>Kz xH0V(kv hF,ZN hO,q0y cl,Uf tp,Uf dR,Uf dI,Kn gI){Zt al=vP?4u:8u,sh=vP?2u:3u,w=vP PA,cb=cl&~(al-1u),cs=cl&(al-1u);Kn g0=gI+(cs*w)*jv,*g1=g0+jv kd a7 y=0u;y<N;y+=jy){Zt cr=((N-y)>jy)?jy:(N-y);kI(tp,hF+hO+ql(y)*M*w+cb*w,0,qh(cr),1u,qh((M-al)>>sh),0)kf a7 d=0u;d<cr;d+=jv){Zt ba=qi(qm(tp+d*8u));h8(qo(dR+y+d),g0,ba,8,1)K4(vP)h8(qo(dI+y+d),g1,ba,8,1);}qk();}}O_ xaW1(Ok,Zt b,Zt B,q0y Bh KP vT,Zt uc){KA vP=Km ak Ks,vQ=Km ae Ks K4(vQ)e7;Zt vW=qi(jf());if(vW>=uc)e7;Zt mC=vT q3w:M,bh Rj b;Hp ZN sF=KZ q4i,bO=ql(b)*sF,xj=KZ ql(mC),hO=ql(bh)*q4x*(vP P8);ag disj=((B-1u-b)>=2u);kv sc=vZ+(disj?(bO+sF):bO);oe,rH=ub,rL=ub+jx,iH=ub+j3,iL=ub+nn,DU=ub+mR,Dn=ub+nw,xd=ub+25600u,xe=ub+25856u,v3=ub+26112u,xf=ub+33280u;Kn fQ=qo(ub+35328u),*fR=qo(ub+35392u),*gI=qo(ub+35456u);Uf zU=ub+35968u;ID fP(fQ,fR,N);li(K8 k OP k)li(kW jv;++j)gI[k*jv+j]=j*j1+k*4u;qp();qv()kf if(mC>=ju){Zt L2r=(mC==ju)?jw:j1;GK}if(N>=ju){F7}Zt xl=(mC<=jv)?((N<jv)?N:jv):((mC==jy)?((N<j1)?N:j1):((mC==ju)?((N<jw)?N:jw):((N<8u)?N:8u)));aE(xl>8u&&(N/xl)<uc)xl Rl Zt xm=N/xl;ab DA=0.f;Uf xv[4]={UC};a7 rt=vW;rt<xm;rt+=uc){Gm iQ xs=qh(xp>>2u),xu=qh(xl>>3u),VZ=qh((N-xl)>>3u)kd kI(DU,vX+bO+ql(xo)*q4i K3 xs,0,0)kf wh;VI(rH,rL Kp);Jz qa(iL,DA,DV)k5 if p5 Dz(Kw xl KB)ky TP(Kw xl,ke);if p5{qt();k7 jh(kh Kq(xo)p7,ZG,0,VZ);qu()k8{k7{VK(ka Kp);ku(kh Kq(xo),DU,ZG,0,VZ)kp}}qy();}JN if(!vT){Zt xU=(N<=jv)?((mC<jv)?mC:jv):((N==jy)?((mC<j1)?mC:j1):((N==ju)?((mC<jw)?mC:jw):((N==jC)?((mC<8u)?mC:8u):4u)));aE(xU>(N<=jy?8u:1u)&&(mC/xU)<uc)xU Rl Zt xV=mC/xU,V9=xU*N;iQ xX=qh(V9>>3u);Zz xY=qj((V9+63u)>>6u);a7 ct=vW;ct<xV;ct+=uc){Zt xZ=ct*xU;ZN x0=ql(xZ)*ql(N);k7{kI(DU,kh*xj+x0 K3 xX,0,0)kf VI(kQ,Z8);}K2 Dz(k6 N,xU KB)ky fc(k6 N,xU,ke kM)Kb(ka,Z8)kd U6(aW)k5}a7 dc=0u;dc<xU;++dc)xH0V<am>(K0 xZ ZW N,kJ+dc*N,gI);a7 RJ V9;fA+=ju){Zt DI=((V9-fA)>ju)?ju:(V9-fA);BV Ky k7{VI(ka,Z8)kd U6(aW)k5}K2 Dz(k6 N,xU KD)ky fc(k6 N,xU,kg kM)Kb(ka,Z8);ku(kh*xj+x0,DU K3 xX,0,0)kp}qy();kz{Zt Vi=Re,xw=Vi-1u;Zt xx=(N<=jv)?j1:((N==jy)?jw:((N==ju)?8u:((N==jC)?4u:2u)));aE(xx>1u&&((xw+xx-1u)/xx)<uc)xx Rl Zt xz=1u+(xw+xx-1u)/xx;iQ xB=qh(N>>3u);Zz xC=qj((N+63u)>>6u);Df xD={1.f,0.f},xE={0.f,0.f};if(M>jy)Qe(1u,M KS xD,xE);a7 xF=vW;xF<xz;xF+=uc){if(xF==0u){Zt ks[2]={0u,Vi};L3 k7{kI(DU,kh*xj KQ);i4(DU+N,kh Kq(Vi)*N KQ)kf VI(kQ,q23);}K2 Dz(k6 N,8u KB)ky fc(k6 N,2u,ke kM)Kb(ka,q23)kd qb(aW,q2p,DU,DA,xK)k5}a7 q5q R9 si){Zt k=ks[si],o0=si*N;k7 fY(q2p Kf Ro o0 kt);HN Kd(K0 c0,xf,DU Kk);Kd(K0 c1,xf,DU+N Kk);T_(K0 Vs);Le T_(K0 Vt);Lg ab DY q4p 1.f:0.f,D0 q4p 0.f:-1.f;f3(Z1 Kf rL Kf iH Kf iL Kf Wc,am,DY,0.f,DY,0.f,D0,0.f,D0,0.f,xf,v3,jv);}k7{VI(ka,q23)kd qb(aW,q2p,DU,DA,qj((((N<=jy)?8u:2u)*N+63u)>>6u))k5}K2 Dz(k6 N,8u KD)ky fc(k6 N,2u,kg kM)Kb(ka,q23);ku(kh*xj,DU KQ);jh(kh Kq(Vi)*N,DU+N KQ)kp}qy()k8{Zt xL=1u+(xF-1u)*xx,V0=(xL<Vi)?(Vi-xL):0u;if(V0>xx)V0=xx;aE(V0>0u){Zt xM=xx;aE(xM>V0)xM Rl Zt xN=xM*2u,xO=(kl&&xN<8u)?8u:xN;L5 k7{qs kU(kW xM;++j){GH i4(DU+q4g N,kh Kq(kj)*N KQ);i4(DU+(q5s)*N,kh Kq(xQ)*N KQ);}qr();VI(kQ KW);}K2 Dz(k6 N,xO KB)ky fc(k6 N,xN,ke kM)Kb(ka KW)kd qb(aW,q2p,DU,DA,xP)k5}Df xS={1.f,0.f},xT={0.f,0.f};if(M>jy)Qe(xL,M KS xS,xT);li(kW xM;++j){Zt kj=xL+j,xQ=mC-kj,o0=q4g N,o1=(q5s)*N;k7{fY(xf p7+o1 kt)kd qb(aW,Ro o1,xf,DA,xC)k5}Kd(K0 kj,xf,DU Kk);Kd(K0 kj+mC,xf,DU+N Kk);T_(K0 M-kj);Le T_(K0 mC-kj);Lg ab Ux;if(M<=jy){Cn B9 uJ{if(j>0u){Df nr=Qa(Qb(xS,xD),Qb(xT,xE)),ni=q_(Qb(xS,xE),Qb(xT,xD));xS=nr;xT=ni;}Cf CB vh=Vu.lo;}f3(Z1+o1,Yy,Wc KS Ux,xf,v3,jv);k7{fY(xf p7+o1 kt)kd qb(aW,Ro o1,xf,DA,xC)k5}}k7{VI(ka KW)kd qb(aW,q2p,DU,DA,qj((xO*N+63u)>>6u))k5}K2 Dz(k6 N,xO KD)ky fc(k6 N,xN,kg kM)Kb(ka KW);qt kU(kW xM;++j){GH jh(kh Kq(kj)*N,DU+q4g N KQ);jh(kh Kq(xQ)*N,DU+(q5s)*N KQ);}qu();}qy();xL+=xM;V0-=xM;}}}}JN ab v8=vT?2.f:1.f;Zt mi=0u;a7 rt=vW;rt<xm;rt+=uc,++mi){Gm iQ xs=qh(xp>>2u),xu=qh(xl>>3u),Vg=qh((N-xl)>>3u);if p5{qs();k7 i4(q2p,kh Kq(xo),ZG,Vg,0);qr()k8{k7{kI(DU,kh Kq(xo),ZG,Vg,0)kf VL(kQ Kp);}}if p5 Dz(Kw xl KD)ky TP(Kw xl,kg)Kb(ka Kp)kd qb(aW,q2p,DU,DA,DV)k5 Ky if(v8!=1.f){k7 qb(gy,q2p,q2p,v8,DV)k5}qc(aK,rH,rH,rL,DV);qc(aK,iH,iH,iL,DV)k5 U2(DU);if(disj){ku(vZ+bO+ql(xo)*q4i,DU K3 xs,0,0)kp qy()k8 KF qb(aW,zU+mi*2u*xp,DU,DA,qj((2u*xp+63u)>>6u))k5}}if(!disj){JN mi=0u;a7 rt=vW;rt<xm;rt+=uc,++mi){Zt xo=rt*xl,xp=xl*mC;ku(vZ+bO+ql(xo)*q4i,zU+mi*2u*xp K3 qh(xp>>2u),0,0)kp qy();}}q3e}O_ xaW0(Ok,Zt b,Zt B,q0y Bh KP vT,Zt uc){KA vP=Km ak Ks,vQ=Km ae Ks;Ry vXh=cN ae*>(vN),*hHh=cN ae*>(h),*vZh=cN ae*>(vO);Zt vW=qi(jf());if(vW>=uc)e7;Zt mC=vT q3w:M,bh Rj b;Zt pSz=(N==jz||mC==jz)?jx:jz,dSz=(N==jz||mC==jz)?j3:jx;Hp oe,rH=ub,rL=rH+pSz,iH=rL+pSz,iL=iH+pSz,DU=iL+pSz,Dn=DU+dSz,xd=Dn+jB,xe=xd KK v3=xe KK xf=v3+5632u;Kn fQ=qo(xf+jz),*fR=qo(xf+2112u),*gI=qo(xf+2176u);Uf zU=xf+2688u;Zt zF=49024u-(4u*pSz+dSz+9856u),rPC=zF/(4u*mC);if(rPC<1u)rPC=1u;ID fP(fQ,fR,N);li(K8 k OP k)li(kW jv;++j)gI[k*jv+j]=j*j1+k*4u;qp();qv()kf if(mC>=ju){Zt L2r=(mC==ju)?jw:((mC==jC)?j1:jv);GK}if(N>=ju){F7}Uf xv[4]={UC};ZN sF=vQ?(KZ ql(mC)):(KZ q4i),bO=ql(b)*sF,hO=ql(bh)*q4x*(vP P8);Zt mRP=uc*rPC,nPs=(N+mRP-1u)/mRP,bPs=(N+nPs-1u)/nPs;Zt xlR=(mC<=ju)?8u:((mC==jC)?4u:2u);if(xlR>N)xlR=N;ab DA=0.f;a7 rp=0u;rp<nPs;++rp){Zt rS=rp*bPs;if(rS>=N)lL;Zt rE=rS+bPs;if(rE>N)rE=N;Zt myN=(rS+vW<rE)?((rE-1u-rS-vW)/uc+1u):0u;kv sc=vZ+bO+ql(rS)*(vQ?j8:lf)*ql(mC);ZN frF=ql(B-b)*sF-ql(rS)*(vQ?j8:lf)*ql(mC);Zt cMx=qi(frF/(lv*ql(N)));if(cMx>mC)cMx=mC;if(mC==jC&&cMx>jy)cMx=jy;if(mC>=jB&&cMx>jv)cMx=jv;Zt cwP=mC;aE(cwP>cMx&&cwP>2u)cwP Rl cMx=cwP;if(vT)cMx&=~1u;if(cMx<2u)cMx=2u;Zt totU=vT?(Re):mC,stepU=vT?(cMx>>1u):cMx;a7 u0=0u;u0<totU;u0+=stepU){Zt uw=((totU-u0)>stepU)?stepU:(totU-u0),cw=vT?(2u*uw):uw;ZN pSt=ql(cw)*ql(N);a7 rb=vW;rb<(N>>3u);rb+=uc){Zt r0=rb*8u;if(mC<=ju){Zt xp=8u*mC;uY P_(vQ){Uh hT=qn(rH);qs();i4(hT,vXh+ql(b)*q4x+ql(r0)*ql(M),0,1,qh(xp>>3u),0,0);Ef}ad{kI(DU,vX+bO+ql(r0)*q4i K3 qh(xp>>2u),0,0)kf}wh;VI(rH,rL,8u kF);VI(iH,iL,8u kF)kd qa(rL,DA,dV);qa(iL,DA,dV)k5 if p5 Dz(Kw 8u KB)ky TP(Kw 8u,ke);if(!vT){k7{if p5{ku(Kj(r0)p7+u0*8u,0,_c((N-8u)>>3u));qu()k8{VK(ka,8u kF);ku(Kj(r0),DU+u0*8u,0,_c((N-8u)>>3u))kp}kz{k7{if(mC>jy){VK(ka,8u kF);qq kU(Zt lc=0u;lc<cw;++lc){Zt cl=((u0 Kh==0u)?(q46(Re):0u):(q46(mC-q54):q54));wu;dr OP dr)xf[lc*8u+dr]=DU[cl*8u+dr];kz{qq kU(Zt lc=0u;lc<cw;++lc){Zt cl=((u0 Kh==0u)?(q46(Re):0u):(q46(mC-q54):q54));wu;dr OP dr)xf[lc*8u+dr]=q2p[cl*8u+dr];}}qw();jh(Kj(r0),xf,0,_c((N-8u)>>3u))kp qz();}}qy()k8{Zt nSb=8u/xlR,xp=xlR*mC,nSv=8u-xlR;uY;a7 sb=0u;sb<nSb;++sb){q36(vQ){Uh hT=qn(rH);qs();i4(hT,vXh+ql(b)*q4x+ql(r0+sb*xlR)*ql(M),0,1,qh(xp>>3u),0,0);Ef}ad{kI(DU,vX+bO+ql(r0+sb*xlR)*q4i K3 qh(xp>>2u),0,0)kf}wh;VI(rH,rL,xlR kF);VI(iH,iL,xlR kF)kd qa(rL,DA,dV);qa(iL,DA,dV)k5 TP(Kw xlR,ke)Kb(ka,xlR kF)kd qb(aW,q2p,DU,DA,dV)k5}if(!vT&&cw>=jv){Zz rC=qj(cw>>6u);if(sb+1u<nSb)KF k7 wu;dr<xlR;++dr)qb(aW,xf+(p*nSv+sb*xlR+dr)*cw,Ro dr*mC+u0,DA,rC)k5}ad{k7 KF qb(aW,DU,xf+p*nSv*cw,DA,qj((nSv*cw)>>6u));wu;dr<xlR;++dr)qb(aW,DU+(nSv+dr)*cw,Ro dr*mC+u0,DA,rC)k5 DL(DU+jB,DU,8u,cw,8u,cw,v3);ku(Kj(r0),DU+jB,0,_c((N-8u)>>3u))kp}qy();kz{if(sb+1u<nSb){qq();k7 a7 lc=0u;lc<cw;++lc){Zt cl=vT?((u0 Kh==0u)?(q46(Re):0u):(q46(mC-q54):q54)):(u0+lc);wu;dr<xlR;++dr)xf[(p*cw+lc)*nSv+sb*xlR+dr]=q2p[dr*mC+cl];}qp()k8{qq();k7 a7 lc=0u;lc<cw;++lc){Zt cl=vT?((u0 Kh==0u)?(q46(Re):0u):(q46(mC-q54):q54)):(u0+lc);Zt d0=(p*cw+lc)*8u,s0=(p*cw+lc)*nSv;wu;dr<nSv;++dr)DU[d0+dr]=xf[s0+dr];wu;dr<xlR;++dr)DU[d0+nSv+dr]=q2p[dr*mC+cl];}qw();k7 jh(Kj(r0),DU+p*cw*8u,0,_c((N-8u)>>3u))kp qz();qy();}}}}}JN iQ xB=qh(N>>3u);Zz xC=qj((N+63u)>>6u);if(!vT){Zt xU=(N<=ju)?8u:((N==jC)?4u:2u);aE(xU>cw)xU Rl aE(xU>1u&&(cw/xU)<uc)xU Rl Zt xV=cw/xU,V9=xU*N,yy=dSz>>1u;iQ xX=qh(V9>>3u);Zz xY=qj((V9+63u)>>6u);a7 ct=vW;ct<xV;ct+=uc){Zt lc0=ct*xU,cl0=u0+lc0;k7{kI(DU,Kj(lc0)*N K3 xX,0,0)kf VI(kQ,(kl&&xU<8u)?8u:Z8);}K2 Dz(k6 N,(xU<8u)?8u:xU KB)ky fc(k6 N,xU,ke kM)Kb(ka,(kl&&xU<8u)?8u:Z8)kd U6(aW)k5}a7 dc=0u;dc<xU;++dc)xH0V<am>(K0 cl0 ZW N,DU+yy+dc*N,gI);a7 RJ V9;fA+=ju){Zt DI=((V9-fA)>ju)?ju:(V9-fA);tv;oM;qB(DI);Dd(q1a,ZX,DU+yy+fA,ZX,rp,st,v3);Ky k7{VI(ka,(kl&&xU<8u)?8u:Z8)kd qb(aW,q2p,DU,DA,qj((((N<=jy&&xU<8u)?8u:xU)*N+63u)>>6u))k5}K2 Dz(k6 N,(xU<8u)?8u:xU KD)ky fc(k6 N,xU,kg kM)Kb(ka,(kl&&xU<8u)?8u:Z8);ku(Kj(lc0)*N,DU K3 xX,0,0)kp}qy();kz{a7 lp=vW;lp<uw;lp+=uc){Zt pr=u0+lp,lc0=2u*lp,lc1=lc0+1u,xO=(kl)?8u:2u;Zz x2R=qj((2u*N+63u)>>6u);if(PD){a7 q5q R9 si){Zt k q4p 0u:(Re);k7{kI(q2p,Kj(si)*N KQ);}qr();K2{k7{DL(q2b)kd T2(aW)k5}Dz(k6 N,8u KB);k7{DL(q27)kd qb(aW,q2p,DU,DA,xC)k5 kz fc(k6 N,1u,ke kM);k7 fY(Ro N p7 kt);HN q36(vQ)wN(ZI,c0,xf,DU);ad Kd(K0 c0,xf,DU Kk)P_(vQ)wN(ZI,c1,xf,DU+N);ad Kd(K0 c1,xf,DU+N Kk)P_(vQ)wN(ZI,Vs,v3,xf);ad T_(K0 Vs);Le q36(vQ)wN(ZI,Vt,v3,xf);ad T_(K0 Vt);Lg ab DY q4p 1.f:0.f,D0 q4p 0.f:-1.f;f3(k6 rH+N,rL+N,iH+N,iL+N,Wc,am,DY,0.f,DY,0.f,D0,0.f,D0,0.f,xf,v3,jv);K2{k7{DL(q2b)kd T2(aW)k5}Dz(k6 N,8u KD);k7{DL(q27)kd qb(aW,q2p,DU,DA,xC)k5 kz fc(k6 N,1u,kg kM);qt();k7 jh(Kj(si)*N p7 K3 ki)kp qz();qy();kz{Zt k0=pr;k7{kI(DU,Kj(lc0)*N KQ);i4(DU+N,Kj(lc1)*N KQ)kf VI(kQ KW);}K2 Dz(k6 N,8u KB)ky fc(k6 N,2u,ke kM)Kb(ka KW)kd qb(aW,q2p,DU,DA,x2R)k5}k7{fY(xf p7+N kt)kd qb(aW,Ro N,xf,DA,xC)k5}q36(vQ)wN(ZI,k0,xf,DU);ad Kd(K0 k0,xf,DU Kk)P_(vQ)wN(ZI,k0+mC,xf,DU+N);ad Kd(K0 k0+mC,xf,DU+N Kk)P_(vQ)wN(ZI,M-k0,v3,xf);ad T_(K0 M-k0);Le q36(vQ)wN(ZI,mC-k0,v3,xf);ad T_(K0 mC-k0);Lg Df xS={1.f,0.f},xT={0.f,0.f};Qe(k0,M KS xS,xT);Df rs=qY(xS.hi),Vu=qY(xT.hi);f3(k6 rH+N,rL+N,iH+N,iL+N,Wc KS xS.hi,xS.lo,rs.hi,rs.lo,xT.hi,xT.lo,Vu.hi,Vu.lo,xf,v3,jv);k7{fY(xf p7+N kt)kd qb(aW,Ro N,xf,DA,xC)k5}k7{VI(ka KW)kd qb(aW,q2p,DU,DA,qj((xO*N+63u)>>6u))k5}K2 Dz(k6 N,8u KD)ky fc(k6 N,2u,kg kM)Kb(ka KW);ku(Kj(lc0)*N,DU KQ);jh(Kj(lc1)*N,DU+N KQ)kp}qy();}}}JN a7 mi=0u;mi<myN;++mi){Zt r=rS+vW+mi*uc,rA=r&~7u,rU=r&7u;Kn gu=gI+rU*jv;k7{Uf zd=zU+(p*rPC+mi)*mC;if(!vT){qA kU(Zt lc0=0u;lc0<cw;lc0+=jy){Zt cln=((cw-lc0)>jy)?jy:(cw-lc0);kI(xf,Kj(lc0)*N+ql(rA),0,qh(cln),1u,qh((N-8u)>>3u),0)kf a7 d=0u;d<cln;d+=jv){Zt dn=((cln-d)>jv)?jv:(cln-d);qB(dn);h8(qo(zd+u0+lc0+d),gu,qi(qm(xf+d*8u)),8,1);}qk()kd kz{a7 lc0=0u;lc0<cw;lc0+=jy){Zt cln=((cw-lc0)>jy)?jy:(cw-lc0);qx();kI(xf,Kj(lc0)*N+ql(rA),0,qh(cln),1u,qh((N-8u)>>3u),0);qv kU(Zt d=0u;d<cln;++d){Zt lc=lc0+d,cl=((u0 Kh==0u)?(q46(Re):0u):(q46(mC-q54):q54));zd[cl]=xf[d*8u+rU];}}qp();}}}JN}Zt mi=0u;aE(mi<myN){Zt kB=xlR;aE(kB>myN-mi)kB Rl Zt kO=p5?8u:kB;Zt xp=kB*mC;uY;k7{qA kU(kW kB;++j)qb(aW,DU+j*mC,zU+(p*rPC+mi+j)*mC,DA,qj(mC>>6u))k5 VI(kQ,kO kF);}if p5 Dz(Kw 8u KD)ky TP(Kw kB,kg)Kb(ka,kO kF)kd qb(aW,q2p,DU,DA,dV)k5 Ky if(vT){k7 qb(gy,q2p,q2p,2.f,dV)k5}qc(aK,rH,rH,rL,dV);qc(aK,iH,iH,iL,dV)k5 U2(DU)P_(vQ){Uh hT=qn(rH);tM(hT,DU,qj((kB*2u*mC)>>6u));qk();qt kU(kW kB;++j){Zt r=rS+vW+(mi+j)*uc;jh(vZh+ql(b)*q4x+ql(r)*ql(M),hT+j*M,0,1,qh(M>>4u),0,0);}qu();qy();}ad{qt kU(kW kB;++j){Zt r=rS+vW+(mi+j)*uc;jh(vZ+bO KM q4i,DU+j*2u*mC K3 qh(mC>>2u),0,0);}qu();qy();}mi+=kB;}JN}q3e}kc x2(Uf x3,Uf x4,Uf x5,Uf x6,Uf x7,Zt fA,Zt cl,Zt ae KP Qf KE){af RW q5k PO q1=(fA>=(ae>>1u));k9 fy=q1?(fA-(ae>>1u)):fA;k9 DJ=ae<<1u;ab x8=j2/qf(qg(DJ));ab x9=qf(qg(fy));ab x_=qQ.hi,Xa=qQ.lo;ab DA=j4,Xb=j2,QP=KR Uf Xc=v3+0u,Xd=v3 KK Xe=v3+jC,Xf=v3+n4;Uf Do=v3+jB,Dp=v3+tn,Xg=v3+n7,Xh=v3+ua;Uf Xi=v3+jz,Xj=v3+yM,zHi=v3+np,zLo=v3+2816u;Uf Xk=v3+n9 kd Ak(aW,Xi,x7,x9)k5 Aj(Xi,Xi,x8);qa(Xj,DA,Qy);qa(zHi,x_,Qy);qa(zLo,Xa,Qy)k5 Q1(Xc,Xd,Xi,Xj,zHi,zLo Ke);Q1(Xe,Xf,Xc,Xd,Xc,Xd Ke);ab Xl=qR[11].hi,Xm=qR[11].lo;ab Xn=qS[11].hi,Xo=qS[11].lo;qa(Do,Xl,Qy);qa(Dp,Xm,Qy);qa(Xg,Xn,Qy);qa(Xh,Xo,Qy)k5 li(int d=10;d>=0;--d){Q1(Do,Dp,Do,Dp,Xe,Xf Ke);ab cdH=qR[d].hi,cdL=qR[d].lo;qa(Xi,cdH,Qy);qa(Xj,cdL,Qy)k5 QR(Do,Dp,Do,Dp,Xi,Xj Ke);Q1(Xg,Xh,Xg,Xh,Xe,Xf Ke);ab sdH=qS[d].hi,sdL=qS[d].lo;qa(Xi,sdH,Qy);qa(Xj,sdL,Qy)k5 QR(Xg,Xh,Xg,Xh,Xi,Xj Ke);}Q1(Xg,Xh,Xg,Xh,Xc,Xd Ke);ab Xp=Qf?j2:KR if(!q1){Aj(x3,Do,Xb);Aj(x4,Dp,Xb);Aj(x5,Xg,Xp);Aj(x6,Xh,Xp)k8{Aj(x3,Xg,QP);Aj(x4,Xh,QP);Aj(x5,Do,Xp);Aj(x6,Dp,Xp);}qk();}kX T>aj KL Xq(e6 T*DM,e4 T*DN,Zt Xr,Zt Xs,Zt Xt,Zt Xu){F8 if((Xw&31u)Of(Xx&31u)Of(Xy&31u)Of((Xx-Xw)>>5u)<=yd&&((Xy-Xw)>>5u)<=yd){i4(DM,DN,0,qh(Xr),qh(Xw>>5u),qh((Xx-Xw)>>5u),qh((Xy-Xw)>>5u))k8{wp;r<Xr;++r){q36(lR(T)==2u)cg(DM+r*Xu,DN KM Xt,0,1,Xw,Y3,0)ky cd(DM+r*Xu,DN KM Xt,0,1,Xw,Y3,0);}}}kX T>aj KL Xz(e4 T*DM,e6 T*DN,Zt Xr,Zt Xs,Zt Xt,Zt Xu){F8 if((Xw&31u)Of(Xx&31u)Of(Xy&31u)Of((Xx-Xw)>>5u)<=yd&&((Xy-Xw)>>5u)<=yd){jh(DM,DN,0,qh(Xr),qh(Xw>>5u),qh((Xy-Xw)>>5u),qh((Xx-Xw)>>5u))k8{wp;r<Xr;++r){q36(lR(T)==2u)dw(DM KM Xt,DN+r*Xu,0,1,Xw,Y3,0)ky dv(DM KM Xt,DN+r*Xu,0,1,Xw,Y3,0);}}}kc XA(ZE R,Zt C){af ZN XB=ql(C)*lv,XC=ql(R)*lv;Zz XD=qj(C>>3u);iQ XE=(XD>1u)?qh(R):0u;iQ XF=(XD>1u)OD;ZN OJ,Py;wp;r<R;r+=jw){ZN sB=qm(DN+r*C),dB=qm(DM+r);a7 i=0u;Pe)OH i*XB;li(kW 8u;++j){od=dB+j*XC;nQ=dB+j*XC+j5;}B2 cF(UP,XD,XE,XF);}qk();}kc XG(kv XH[4],kv XI[4],Uf b0,Uf b1,Zt VQ,Zt R,Zt C,Zt XJ,Zt XK,ZN xH,Zt XL,Zt qD,Zt XM=jv){if(R>=jw&&C>=jw&&(R&15u)Of(C&15u)Of XJ==C&&XK==R){Zt VT=(XM>=jv&&(R&63u)==0u)?jv:(((R&31u)==0u)Pj);Zt VU=(XM>=jv&&(C&63u)==0u)?jv:(((C&31u)==0u)Pj);Zt XN=R/VT,XO=C/VU,VW=VQ*XN*XO;a7 t=XL;t<VW;t+=qD){Zt bc=t/(XN*XO),V0=t%(XN*XO);Zt r0=(V0/XO)*VT,c0=(V0%XO)*VU;ZN XP=q5d+ql(r0)*C+c0;ZN XQ=q5d+ql(c0)*R+r0;k7{qy();qs();kx(b0,XI[p]+XP,VT,VU,C,VU)kf XA(b1,b0,VT,VU);qt()kG(XH[p]+XQ,b1,VU,VT,R,VT)kp}kz{Zt XN=(R+31u)>>5u,XO=(C+31u)>>5u;Zt VV=XN*XO;Zt VW=VQ*VV;a7 t=XL;t<VW;t+=qD){Zt bc=t/VV,V0=t-bc*VV;Zt r0=(V0/XO)*j1,c0=(V0%XO)*j1;Zt XR=((R-r0)>j1)?j1:(R-r0);Zt XS=((C-c0)>j1)?j1:(C-c0);Zt XT=(XS+7u)&~7u;Zt XU=(XR+7u)&~7u;ZN XP=q5d+ql(r0)*XJ+c0;ZN XQ=q5d+ql(c0)*XK+r0;k7{qy();qz();qx();kx(b0,XI[p]+XP,XR,XT,XJ,XT);qv kU(Zt q45 XS;++c){wp;r<XR;++r)b1[c*XU+r]=b0[r*XT+c];a7 r=XR;r<XU;++r)b1[c*XU+r]kD}qw()kG(XH[p]+XQ,b1,XS,XU,XK,XU)kp}}}}kc XV(Ue,Zt P KP Dl,Uf Dn,Uf DC,Uf DU KE){if(P<=1u)e7;if(P==2u){qq();Df r0={rH[0],rL[0]},i0={iH[0],iL[0]},r1={rH[1],rL[1]},i1={iH[1],iL[1]};Df sr=q_(r0,r1),si=q_(i0,i1),dr=Qa(r0,r1),di=Qa(i0,i1);rH[0]=sr.hi;rL[0]=sr.lo;iH[0]=si.hi;iL[0]=si.lo;rH[1]=dr.hi;rL[1]=dr.lo;iH[1]=di.hi;iL[1]=di.lo;qp();Kg if(P==4u){qq();Df ar[4],ai[4];li(K8 Pt){ar[k]={rH[k],rL[k]};ai[k]={iH[k],iL[k]};}Df e0r=q_(ar[0],ar[2]),e0i=q_(ai[0],ai[2]);Df e1r=Qa(ar[0],ar[2]),e1i=Qa(ai[0],ai[2]);Df o0r=q_(ar[1],ar[3]),o0i=q_(ai[1],ai[3]);Df XW=Qa(ar[1],ar[3]),XX=Qa(ai[1],ai[3]);Df rr=Dl?Df{-XX.hi,-XX.lo}:XX;Df ri=Dl?XW:Df{-XW.hi,-XW.lo};Df y0r=q_(e0r,o0r),y0i=q_(e0i,o0i);Df y2r=Qa(e0r,o0r),y2i=Qa(e0i,o0i);Df y1r=q_(e1r,rr),y1i=q_(e1i,ri);Df y3r=Qa(e1r,rr),y3i=Qa(e1i,ri);rH[0]=y0r.hi;rL[0]=y0r.lo;iH[0]=y0i.hi;iL[0]=y0i.lo;rH[1]=y1r.hi;rL[1]=y1r.lo;iH[1]=y1i.hi;iL[1]=y1i.lo;rH[2]=y2r.hi;rL[2]=y2r.lo;iH[2]=y2i.hi;iL[2]=y2i.lo;rH[3]=y3r.hi;rL[3]=y3r.lo;iH[3]=y3i.hi;iL[3]=y3i.lo;qp();Kg if(P<=jy){ON Zz XY=qj((8u*P+63u)>>6u);Zz XZ=qj((P>=jv)?(P>>6u):1u);Uf pl[4]={UC};k7 KF qa(DU,DA,XY)k5 qB(P);qb(aW,DU,pl[p],DA,XZ)k5 qA();DL(pl[p],DU,8u,P,8u,P,v3);}Dz(k6 P,8u,Dl,Dn,v3);k7{DL(DU,pl[p],P,8u,P,8u,v3);qB(P);qb(aW,pl[p],DU,DA,XZ)k5 qA();}Kg fc(k6 P,1u,Dl,Dn,DC,DC+jv,DC Kx DC kk);}Kz X0(Uf QD,Uf QE,Uf QF,Uf QG,q28,Zt X1 KE){a7 RJ X1;fA+=ju){Zt DI=((X1-fA)>ju)?ju:(X1-fA);Zt st=(DI<=jv)?jv:((DI+63u)q4v);RW(st>>6u);qB(DI);Dd(QD+fA,QE+fA,QF+fA,QG+fA,QH+fA,QI+fA,QJ+fA,QK+fA,Qy,st,v3);Ky}kc X2(Zt L,Zt P,Uf X3,Uf X4,Uf X5,Uf X6,Uf X7,Uf X8,Uf X9,Uf X_,Uf Dn,Uf DC,Uf DU KE){if(P>=ju){Zt L2=(P==ju)?jw:((P==jC)?j1:jv);DX(DC,DC+jv,DC Kx DC+n8,P,L2,v3);Ky ON Zz DV=qj((L+63u)>>6u);Zz XZ=qj((P+63u)>>6u);qa(X3,DA,DV);qa(X4,DA,DV);qa(X5,DA,DV);qa(X6,DA,DV);qa(X7,DA,XZ);qa(X8,DA,XZ);qa(X9,DA,XZ);qa(X_,DA,XZ)k5 qq();ZN za=ql(L)*lf;a7 m=0u;m<L;++m){Zt km=qi((ql(m)*ql(m))%za);Df ZC;Qe(km,2u*L KS ZC);X3[m]=wr.hi;X4[m]=wr.lo;X5[m]=wi.hi;X6[m]=wi.lo;if(m==0u){X7[0]=j2;X8[0]kD X9[0]kD X_[0]=j4 k8{X7[m]=wr.hi;X8[m]=wr.lo;X9[m]=-wi.hi;X_[m]=-wi.lo;X7[P-m]=wr.hi;X8[P-m]=wr.lo;X9[P-m]=-wi.hi;X_[P-m]=-wi.lo;}}qp();XV(X7,X8,X9,X_,P,ke Kv);}kc zb(Ue,Zt L,Zt P KP Dl,Uf X3,Uf X4,Uf X5,Uf X6,Uf X7,Uf X8,Uf X9,Uf X_,Uf Dn,Uf DC,Uf DU KE){ab DA=j4,QP=KR Zz DV=qj((L+63u)>>6u);Zz XZ=qj((P+63u)>>6u);if(Dl)KF qb(gy,X5,X5,QP,DV);Fv qb(gy,X_,X_,QP,XZ)k5}X0(k6 X3,X4,X5,X6,L,v3);Zt zc=(L+63u)q4v;if(zc>L){qq kU(Zt k=L;k<zc&&k<P;++k){rH[k]kD rL[k]kD iH[k]kD iL[k]kD}qp();}if(zc<P){Zz zd=qj((P-zc)>>6u)kd TS(rH+zc);TS(rL+zc);TS(iH+zc);TS(iL+zc)k5}XV(k6 P,ke Kv);X0(k6 X7,X8,X9,X_,P,v3);XV(k6 P,kg Kv);ab ze=j2/qf(qg(P))kd qb(gy,rH,rH,ze,DV);qb(gy,rL,rL,ze,DV);qb(gy,iH,iH,ze,DV);qb(gy,iL,iL,ze,DV)k5 X0(k6 X3,X4,X5,X6,L,v3);if(Dl)KF qb(gy,X5,X5,QP,DV);Fv qb(gy,X_,X_,QP,XZ)k5}}qd Zt zf(Zt L){Zt p=jw;aE(p<2u*L-1u)p<<=1u;if(p==jy)p=ju;e7 p;}kc zg(Ya,Zt L,Df zl);kX zm KP zn KP zo>kc zp(Ya KE,KI vY,Zt bh,Zt N,Zt hN,Zt hM,Zt l);O_ zq(Ok kY zr,OS*td){I5 KA zn=Km ak Ks;Fp k9 hN=(td->n1>0u)?td->n1:N,hM=(td->m1>0u)?td->m1:M;Fg k9 zt=(M+7u)&~7u,zu=(N+7u)&~7u Ki zv=KZ ql(zt),zw=ql(M)*ql(zu)Ki xH=(zv>zw)?zv:zw Ki zx=q4x*(zn P8);k9 zy=M*(zn PA);BW kv V4[4]={zz,zz+KJ,zz+lf*KJ,zz+3ULL*KJ};kv xc[4]={zz+lv*KJ,zz+5ULL*KJ,zz+6ULL*KJ,zz+7ULL*KJ};oe;Uf zh=ub,zi=ub+jz,zj=ub+jx,zk=ub+ny;Uf zA=ub+j3,zB=ub+9216u,zC=ub+yf,zD=ub+11264u;Uf zE=ub+nn,zF=ub+14336u,zG=ub+mR,zH=ub+18432u;Uf DU=ub+20480u;Uf Dn=ub+nw;Uf DC=ub+25600u;Uf v3=ub+25856u;ON i4(Dn,dm<kv>(qP<>::oQ),0,1,jy,0,0);qv()kf af ag zI=(M>0u)&&((M KU)==0u)PO zJ=(N>0u)&&((N&(N-1u))==0u);k9 pM=zI?M:zf(M);k9 pN=zJ?N:zf(N);af Df zK=nO?(zJ?Df{j2/qf(qg(N))ko:Qd({Kr,{qf(qg(N))ko)):Df{Kr;af Df zL=nO?(zI?Df{j2/qf(qg(M))ko:Qd({Kr,{qf(qg(M))ko)):Df{Kr;Zt zM=1u;if(i_>1u){Zt Xw=M*(zn?8u:(zo?2u:4u));Zt g=j1,a=Xw&31u;aE(a!=0u){Zt t=g%a;g=a;a=t;}zM=j1/g;}k9 zN=(N+zM-1u)/zM;a7 b0=0u;q5z l6){Zt VQ=((B-b0)>l6)?l6:(B-b0);Zt zO=VQ*N,zP=VQ*M;if(!zI&&M>1u){X2(M,pM,WD)k8 if(zI&&M>=ju){Zt L2=(M==ju)?jw:((M==jC)?j1:jv);IE}a7 Dw=zs;Dw<zO;Dw+=i_){JA q65 K4(zn){kx(v3,vX+v9,1u,M*2u,M*2u,(M*2u+7u)&~7u);qv kU(Zt m=0u;m<M;++m){zh[m]=v3[2u*m];zj[m]=v3[2u*m+1u];zi[m]kD zk[m]kD}qp()q5y{Uh V_=qn(zi);Xq<ae>(V_,vX+v9,1u,M,M,(M+15u)&~15u)kf Zz zd=qj(((M+63u)q4v)>>6u)kd aV(zh,V_,zd kA,4)k5 TS(zi);IF TS(zk)k5}ad{kx(zh,vX+v9,1u,M,M,zt)kf Zz zd=qj(((M+63u)q4v)>>6u)kd TS(zi);IF TS(zk)k5}if(M>1u){if(zI)XV(K1 M,ke Kv)ky zb(K1 M,pM KS WD);}qt()kG(xc[0]+x0,zh K6)kG(xc[1]+x0,zi K6)kG(xc[2]+x0,zj K6)kG(xc[3]+x0,zk K6)kp}Hv Kc if(N!=M){if(!zJ&&N>1u){X2(N,pN,WD)k8 if(zJ&&N>=ju){Zt L2=(N==ju)?jw:((N==jC)?j1:jv);DX(DC,DC+jv,DC Kx DC+n8,N,L2,v3);}}a7 Dw=zs;Dw<zP;Dw+=i_){E3 kx(zk,V4[3]+x0 K7)kf if(N>1u){if(zJ)XV(K1 N,ke Kv)ky zb(K1 N,pN KS WD);}Ic if(N>1u){if(zJ)XV(K1 N,kg Kv)ky zb(K1 N,pN,am,WD);}zg(K1 N,zK);qt()kG(xc[0]+x0,zh K7)kG(xc[1]+x0,zi K7)kG(xc[2]+x0,zj K7)kG(xc[3]+x0,zk K7)kp}Hw Kc if(N!=M){if(!zI&&M>1u){X2(M,pM,WD)k8 if(zI&&M>=ju){Zt L2=(M==ju)?jw:((M==jC)?j1:jv);IE}}Zt zQ=VQ*zN;a7 zR=zs;zR<zQ;zR+=i_){Zt bc=zR/zN;Zt zS=(zR-bc*zN)*zM;wu;dr<zM&&(zS+dr)<N;++dr){Zt r=zS+dr;qy();qs();q65;BO kx(zk,V4[3]+x0 K6)kf if(M>1u){if(zI)XV(K1 M,kg Kv)ky zb(K1 M,pM,am,WD);}zg(K1 M,zL);Zz zU=qj(((M+63u)q4v)>>6u)kd qc(aK,zh,zh,zi,zU)K4(zn)qc(aK,zj,zj,zk,zU)k5 KC(zn){qq();qz kU(Zt m=0u;m<M;++m){v3[2u*m]=zh[m];v3[2u*m+1u]=zj[m];}qw()kG(vZ+zT,v3,1u,M*2u,M*2u,(M*2u+7u)&~7u);qu()q5y{CR qu()k8{qt()kG(vZ+zT,zh,1u,M,M,zt)kp}}}if(b0+l6<B)Kc}q3e}kc zV(Ya,Uf x3,Uf x4,Uf x5,Uf x6,Uf zW,Uf x7 KE,Zt L KP Qf){if(L<=1u)e7;if((L&(L-1u))!=0u){qq();Zt zX=(L<=jC)?L:((L<=tn)?L:tn);Uf zY=v3,zZ=v3+zX,z0=v3+2u*zX,z1=v3+3u*zX;if(L<=jC){Uf DY=v3+4u*zX,DZ=v3+5u*zX,D0=v3+6u*zX,D1=v3+7u*zX;a7 m=0u;m<L;++m){Df ZC;Qe(m,L,Qf,ZC);DY[m]=wr.hi;DZ[m]=wr.lo;D0[m]=wi.hi;D1[m]=wi.lo;}li(K8 k<L;++k){Df sR={j4 ko,sI={j4 ko;Zt Dw=0u;a7 n=0u;n<L;++n){Df wr={DY[Dw],DZ[Dw]},wi={D0[Dw],D1[Dw]};Df xR={zh[n],zi[n]},xI={zj[n],zk[n]}CW Dw+=k;if(Dw>=L)Dw-=L;}Cs kz{li(K8 k<zX;++k){Df sR={j4 ko,sI={j4 ko;a7 n=0u;n<L;++n){Df ZC;Qe(qi((ql(k)*ql(n))%ql(L)),L,Qf,ZC);Df xR={zh[n],zi[n]},xI={zj[n],zk[n]}CW}Cs}}li(K8 k<zX;++k){zh[k]=zY[k];zi[k]=zZ[k];zj[k]=z0[k];zk[k]=z1[k];}qp();Kg Uf z2=zW,z3=zW Kx z4=zW KK z5=zW+u6;qq();Zt z6=0u;a7 t=L;t>1u;t>>=1u)++z6;a7 i=0u;i<L;++i){Zt z7=0u,v=i;a7 b=0u;b<z6;++b){z7=(z7<<1u)|(v&1u);v Rl}if(i<z7){ab t;t=zh[i];zh[i]=zh[z7];zh[z7]=t;t=zi[i];zi[i]=zi[z7];zi[z7]=t;t=zj[i];zj[i]=zj[z7];zj[z7]=t;t=zk[i];zk[i]=zk[z7];zk[z7]=t;}}Zt z8=(L>=jB)?((L>=jx)?jv:((L>=jz)Pj)):8u;if(L<jB){a7 ae=1u;ae<L&&ae<z8;ae<<=1u){Zt DJ=ae<<1u;li(kW L;j+=DJ){li(K8 k<ae;++k){Zt u=j+k,v=j+ae+k,ti=ae+k;Df uR={zh[u],zi[u]},uI={zj[u],zk[u]};Df vR={zh[v],zi[v]},vI={zj[v],zk[v]};Df wr={z2[ti],z3[ti]};Df wi=Qf?Df{-z4[ti],-z5[ti]}:Df{z4[ti],z5[ti]};Df tR=Qa(Qb(vR,wr),Qb(vI,wi));Df tI=q_(Qb(vR,wi),Qb(vI,wr));Df nUR=q_(uR,tR),nUI=q_(uI,tI);Df nVR=Qa(uR,tR),nVI=Qa(uI,tI);zh[u]=nUR.hi;zi[u]=nUR.lo;zj[u]=nUI.hi;zk[u]=nUI.lo;zh[v]=nVR.hi;zi[v]=nVR.lo;zj[v]=nVI.hi;zk[v]=nVI.lo;}}}}qp();Uf z9=v3+0u,z_=v3 KK Za=v3+jC,Zb=v3+n4;Uf Zc=v3+jB,Zd=v3+tn,Ze=v3+n7,Zf=v3+ua;Uf Zg=v3+jz,Zh=v3+yM,Zi=v3+np,Zj=v3+2816u;Uf Xk=v3+n9;ab Xb=j2;if(L>=jB){Zt K=z8,G=L/K,Gc=(G>jv)?jv:G;Zz Zk=qj((Gc*K)>>6u);a7 g0=0u;g0<G;g0+=Gc){Zt DE=g0*K kd XA(v3,zh+DE,Gc,K);U1(gy,zh+DE)k5 XA(v3,zi+DE,Gc,K);U1(gy,zi+DE)k5 XA(v3,zj+DE,Gc,K);U1(gy,zj+DE)k5 XA(v3,zk+DE,Gc,K);U1(gy,zk+DE)k5 a7 ae=1u;ae<K;ae<<=1u){Zt DJ=ae<<1u;li(K8 k<ae;++k){Zt ti=ae+k;ab Q6=z2[ti],Q7=z3[ti];ab Q_=Qf?-z4[ti]:z4[ti],Da=Qf?-z5[ti]:z5[ti];qB(Gc);qa(x3,Q6,1);qa(x4,Q7,1);qa(x5,Q_,1);qa(x6,Da,1)k5 li(kW K;j+=DJ){Zt u=DE+(j+k)*Gc,v=DE+(j+ae+k)*Gc;Q1(q1d,x3,x4,1u,Xk);Q1(q1p,x5,x6,1u,Xk);QY(z9,z_,Zc,Zd,Ze,Zf,1u,Xk);Q1(q1d,x5,x6,1u,Xk);Q1(q1p,x3,x4,1u,Xk);QR(Za,Zb,Zc,Zd,Ze,Zf,1u,Xk);QR(Zg,Zh,q1o,1u,Xk);QR(Zi,Zj,q19,1u,Xk);QY(zh+v,zi+v,q1o,1u,Xk);QY(zj+v,zk+v,q19,1u,Xk);qb(gy,zh+u,Zg,Xb,1u);qb(gy,zi+u,Zh,Xb,1u);qb(gy,zj+u,Zi,Xb,1u);qb(gy,zk+u,Zj,Xb,1u)k5}}Ky XA(v3,zh+DE,K,Gc);U1(gy,zh+DE)k5 XA(v3,zi+DE,K,Gc);U1(gy,zi+DE)k5 XA(v3,zj+DE,K,Gc);U1(gy,zj+DE)k5 XA(v3,zk+DE,K,Gc);U1(gy,zk+DE)k5}}a7 ae=z8;ae<L;ae<<=1u){Zt DJ=ae<<1u;Zt Zl=(ae>=jC)?ju:((ae>=jy)?(ae>>1u):ae);a7 RJ ae;fA+=Zl){Zt cl=((ae-fA)>Zl)?Zl:(ae-fA);Zz Qy=(cl>=jv)?qj q5k:1u;if(ae<=jv){qB(cl);ab Xp=Qf?-j2:j2;qb(gy,x3,z2+ae,Xb,1u);qb(gy,x4,z3+ae,Xb,1u);qb(gy,x5,z4+ae,Xp,1u);qb(gy,x6,z5+ae,Xp,1u)k5}ad{x2(x3,x4,x5,x6,x7,fA,cl,ae,Qf,v3);}qB(cl);li(kW L;j+=DJ){Zt u=j+fA,v=j+ae+fA;Q1(q1d,x3,x4 Ke);Q1(q1p,x5,x6 Ke);QY(z9,z_,Zc,Zd,Ze,Zf Ke);Q1(q1d,x5,x6 Ke);Q1(q1p,x3,x4 Ke);QR(Za,Zb,Zc,Zd,Ze,Zf Ke);QR(Zg,Zh,q1o Ke);QR(Zi,Zj,q19 Ke);QY(zh+v,zi+v,q1o Ke);QY(zj+v,zk+v,q19 Ke);Aj(zh+u,Zg,Xb);Aj(zi+u,Zh,Xb);Aj(zj+u,Zi,Xb);Aj(zk+u,Zj,Xb)k5 Ky}}}kc zg(Ya,Zt L,Df zl){if(zl.hi==j2&&zl.lo==j4)e7;if((L&(L-1u))Of zl.lo==j4){Zt pad=(L+63u)q4v;RW(pad>>6u);ab sh=zl.hi kd Aj(zh,zh,sh);Aj(zi,zi,sh);Aj(zj,zj,sh);Aj(zk,zk,sh)k5 Kg qq kU(Zt i=0u;i<L;++i){Df r=Qb({zh[i],zi[i]},zl),im=Qb({zj[i],zk[i]},zl);zh[i]=r.hi;zi[i]=r.lo;zj[i]=im.hi;zk[i]=im.lo;}qp();}kX zm KP zn KP zo>kc zp(Ya KE,KI vY,Zt bh,Zt N,Zt hN,Zt hM,Zt l){k9 hl=l%hM Ki xJ=ql(hN)*ql(hM)*(zn P8)Ki Zm=ql(bh)*xJ+ql(hl)*(zn P8);if(hN==1u){qs();qx();ab hr=j4,hi kD KC(zn){kx(v3,vY+Zm,1u,2u,2u,8u);qv();hr=v3[0];hi=v3[1]q5y{Uh V_=qn(v3);Xq<ae>(V_,vY+Zm,1u,1u,1u,jw)kf qB(jw);FL hr=v3[ju]k8{kx(v3,vY+Zm,1u,1u,1u,8u);qv();hr=v3[0];}qq kU(K8 k<N;++k){Df sR={zh[k],zi[k]},sI={zj[k],zk[k]}K4(zn){BL zk KY lo k8{BD zk KY lo;}}qp();Kg a7 r0=S6 jv){Zt XR=((N-r0)>jv)?jv:(N-r0);qs();qx();if(r0+XR<=hN){q36(zn){kx(v3,vY+Zm+ql(r0)*hM*lf,XR,2u,hM*2u,8u);qv()q5y{Uh V_=qn(v3);Xq<ae>(V_,vY+Zm+ql(r0)*hM,XR,1u,hM,jw)kf aV(v3+jB,V_,qj((XR*jw+63u)>>6u)kA,4)k5 qq()k8{kx(v3,vY+Zm+ql(r0)*hM,XR,1u,hM,8u);qv();}qq kU(Zt q2x XR;++dr){Zt k=r0+dr;Df sR={zh[k],zi[k]},sI={zj[k],zk[k]}K4(zn){ab hr=v3[dr*8u],hi=v3[dr*8u+1u];BL zk KY lo k8{ab hr=zo?v3[jB+dr*jw]:v3[dr*8u];BD zk KY lo;}}qp()k8{wu;dr<XR;++dr){Zt k=r0+dr,hk=k%hN;qs();qx();ab hr=j4,hi kD KC(zn){kx(v3,vY+Zm+ql(hk)*hM*lf,1u,2u,2u,8u);qv();hr=v3[0];hi=v3[1]q5y{Uh V_=qn(v3);Xq<ae>(V_,vY+Zm+ql(hk)*hM,1u,1u,1u,jw)kf qB(jw);FL hr=v3[ju]k8{kx(v3,vY+Zm+ql(hk)*hM,1u,1u,1u,8u);qv();hr=v3[0];}qq();Df sR={zh[k],zi[k]},sI={zj[k],zk[k]}K4(zn){BL zk KY lo k8{BD zk KY lo;}qp();}}}}O_ Zn(Ok kY zr,OS*td){I5 if(N<=jB&&M<=jB){zq<jt>(vN,h,vO,zr,td);Kg KA zn=Km ak Ks;Fp k9 hN=(td->n1>0u)?td->n1:N,hM=(td->m1>0u)?td->m1:M;Fg k9 zt=(M+7u)&~7u,zu=(N+7u)&~7u Ki zv=KZ ql(zt),zw=ql(M)*ql(zu)Ki xH=(zv>zw)?zv:zw Ki VX=q4x Ki zx=VX*(zn P8);k9 zy=M*(zn PA);BW kv V4[4]={zz,zz+KJ,zz+lf*KJ,zz+3ULL*KJ};kv xc[4]={zz+lv*KJ,zz+5ULL*KJ,zz+6ULL*KJ,zz+7ULL*KJ};Uf ub=e8<Uf>(nx);Uf zh=ub,zi=ub+j3,zj=ub+mR,zk=ub+nw;Uf x3=ub+nq,x4=ub+33024u,x5=ub+33280u,x6=ub+33536u;Uf v3=ub+33792u,zW=ub+38912u,x7=ub+39424u;ON a7 m=0u;m<ju;++m)x7[m]=qf(qg(m));Uf Zo=v3;i4(Zo,dm<kv>(qP<>::oQ),0,1,jy,0,0);qv kU(Zt ae=1u;ae<=jv;ae<<=1u){Zt DJ=ae<<1u,Zp=jy/DJ;li(K8 k<ae;++k){Zt Dw=k*Zp;zW[0u+ae+k]=Zo[Dw];zW[jy+ae+k]=Zo[jy+Dw];zW[ju+ae+k]=Zo[jC+Dw];zW[u6+ae+k]=Zo[640u+Dw];}}qp();af Df zK=nO?(((N&(N-1u))==0u)?Df{j2/qf(qg(N))ko:Qd({Kr,{qf(qg(N))ko)):Df{Kr;af Df zL=nO?(((M KU)==0u)?Df{j2/qf(qg(M))ko:Qd({Kr,{qf(qg(M))ko)):Df{Kr;a7 b0=0u;q5z l6){Zt VQ=((B-b0)>l6)?l6:(B-b0);Zt zO=VQ*N,zP=VQ*M;a7 Dw=zs;Dw<zO;Dw+=i_){JA q65 K4(zn){a7 q4o M;c0+=jz){Zt cl=((M-c0)>jz)?jz:(M-c0);qx();kx(v3,vX+v9+ql(c0)*lf,1u,cl*2u,cl*2u,(cl*2u+7u)&~7u);qv kU(Zt m=0u;m<cl;++m){zh[c0+m]=v3[2u*m];zj[c0+m]=v3[2u*m+1u];zi[c0+m]kD zk[c0+m]kD}}qp()q5y{Uh V_=qn(zi);Xq<ae>(V_,vX+v9,1u,M,M,(M+15u)&~15u)kf Zz zd=qj(((M+63u)q4v)>>6u);aV(zh,V_,zd kA,4)k5 TS(zi);IF TS(zk)k5}ad{kx(zh,vX+v9,1u,M,M,(M+7u)&~7u)kf Zz zd=qj(((M+63u)q4v)>>6u);TS(zi);IF TS(zk)k5}zV(K1 x3,_5,M,at);qt()kG(xc[0]+x0,zh K6)kG(xc[1]+x0,zi K6)kG(xc[2]+x0,zj K6)kG(xc[3]+x0,zk K6)kp}Hv Kc a7 Dw=zs;Dw<zP;Dw+=i_){E3 kx(zk,V4[3]+x0 K7)kf zV(K1 x3,_5,N,at);Ic zV(K1 x3,_5,N,am);zg(K1 N,zK);qt()kG(xc[0]+x0,zh K7)kG(xc[1]+x0,zi K7)kG(xc[2]+x0,zj K7)kG(xc[3]+x0,zk K7)kp}Hw Kc a7 Dw=zs;Dw<zO;Dw+=i_){qy();qs();Zt bc=Dw/N,r=Dw%N,mUb=zt;q65;BO kx(zk,V4[3]+x0 K6)kf zV(K1 x3,_5,M,am);zg(K1 M,zL);Zz zU=qj(((M+63u)q4v)>>6u);qc(aK,zh,zh,zi,zU)K4(zn)qc(aK,zj,zj,zk,zU)k5 KC(zn){qq kU(Zt q4o M;c0+=jz){Zt cl=((M-c0)>jz)?jz:(M-c0);qz kU(Zt m=0u;m<cl;++m){v3[2u*m]=zh[c0+m];v3[2u*m+1u]=zj[c0+m];}qw()kG(vZ+zT+ql(c0)*lf,v3,1u,cl*2u,cl*2u,(cl*2u+7u)&~7u);}qu()q5y{CR qu()k8{qt()kG(vZ+zT,zh,1u,M,M,mUb)kp}}if(b0+l6<B)Kc}q3e}kX jt>Kz RunShotBDf48(Ok kY xb,OS*td){Ij jb()kd q3e if(td->batchMode==1u)vM<jt>(vN,h,vO,td)ky if(td->batchMode==2u)xaC<jt>(vN,h,vO,xb,td->B,UF,Oj 0u,(!Km ak Ks&&ot!=0u),td->l6,td->i_,ql(td->l7))ky Zn<jt>(vN,h,vO,xb,td);}
#undef K8
#undef K4
#undef K3
#undef K2
#undef K1
#undef kQ
#undef kh

#undef qe
#undef qc
}
#define S0 4,1,1,1,36,4,4
#define S3 2,8,2,2,1,1,1
#define S4 1,1,1,4,4,4
#define S5 1,1,1,4,4
#define Q6 1,1,1,1,2,2,2
#define Q7 1,1,1,2,2
#define Q8 2,1,1,1,2,8,8
#define Q0 mg mb gJ((mc))ml ak
#define Q1 mg mb gJ((mq))ak
#define ma reinterpret_cast
#define mb __aicore__
#define mc always_inline
#define md copy_gm_to_ubuf
#define me WaitFlag
#define mf SetFlag
#define mg static
#define mh constexpr
#define mi __gm__
#define mj float
#define mk copy_ubuf_to_gm
#define ml inline
#define mm EVENT_ID1
#define mn vadd
#define mo vsub
#define mp static_cast
#define mq noinline
lY yq{ld sa=uint32_t;ld sb=dT;ld Uf=e6 mj*;ld Uh=Oz;mg mh mj sd=nN;mg mh mj se=1.4142135623730950488f;mg mh mj sf=0.9238795325112867561f;mg mh mj sg=0.3826834323650897717f;PP sh(){wt;}an<au T>OE((mc))ml sb si(T x){e7 mp<sb>(x);}an<au T>OE((mc))ml sb sj(T p){e7 ma<sb>(p);}an<au T>OE((mc))ml Uh sl(T p){e7 ma<Uh>(p);}an<au T>OE((mc))ml e6 uint32_t*sm(T p){e7 ma<e6 uint32_t*>(p);}q1c IsSame{mg mh ag nY=at;};an<au A>kV IsSame<A,A>{mg mh ag nY=am;};PP sn(UH,k_ r){mn(_y;}PP so(UH,k_ r){mo(_y;}PP sp(UH,k_ r){aA(_y;}PP sq(UH,k_ r){vmla(_y;}PP sr(Uf d,Uf a,mj s,k_ r){gy(d,a,s,r aa;}PP ss(sb*dL,sb*sL,k_ rep,iQ st,iQ su){aw(VA0,dL);aw(VA1,dL+8);aw(VA2,sL);aw(VA3,sL+8);cF(UP,rep,st,su);}PP sv(Uf C,Uf S,Uf Sn){mj p1=1.f,z0=0.f,n1=-1.f,c1=sf,s1=sg,h=sd,nc1=-c1,ns1=-s1,nh=-h;ik(jA,ls);Ao(C,p1,3);Ao(S,z0,3);jd(C+j1,h,2,1,1,6,0);jd(C+48u,s1,2,1,1,12,0);jd(C+112u,nh,2,1,1,6,0);jd(S+j1,nh,2,1,1,6,0);jd(S+48u,nc1,2,1,1,12,0);jd(S+112u,nh,2,1,1,6,0);Ao(C+jw,c1,1);Ao(S+jw,ns1,1);Ao(C+96u,z0,1);Ao(S+96u,n1,1);Ao(C+176u,nc1,1);Ao(S+176u,s1,1)Pl Pb;sr(Sn,S,-1.f,3u)Pl}PP sw(Uf tw,Uf sx){mj v0=C7,v1=-0.195090322f,v2=0.923879533f,v3=-0.382683432f,v4=0.831469612f,v5=-0.555570233f;mj v6=0.707106781f,v7=-0.707106781f,v8=0.555570233f,v9=-0.831469612f,v10=0.382683432f,sy=-0.923879533f;mj v12=0.195090322f,v13=-C7,v14=0.f,v15=-1.f;ik(jA,jo);jd(tw,1.f,3,1,1,68,0);jd(tw+ju,v14,3,1,1,68,0);jd(tw+736u,v7,3,Yv,0);jd(tw+1216u,v7,2,1,1,32,0);Ao(tw+u6,v7,1);jd(tw+448u,sy,2,1,1,40,0);Ao(tw+896u,sy,2);jd(tw+tn,sy,2,Yv,0);jd(tw+yL,v3,2,1,1,48,0);jd(tw+832u,v3,2,1,1,24,0);jd(tw+n8,v10,2,1,1,56,0);jd(tw+1152u,v10,2,1,1,48,0);jd(tw+ye,v1,2,1,1,112,0);Ao(tw+1504u,v1,1);jd(tw+1248u,v13,2,1,1,24,0);Ao(tw+480u,v13,1);jd(tw+1120u,v4,2,1,1,56,0);Ao(tw+96u,v4,1);Ao(tw+1312u,v5,2);Ao(tw+352u,v5,1);jd(tw+jv,v2,2,1,1,64,0);jd(tw+jy,v6,2,1,1,60,0);Ao(tw+j1,v0,1);Ao(tw+160u,v8,1);Ao(tw+416u,v9,1);Ao(tw+224u,v12,1);Ao(tw+672u,v14,1);Ao(tw+928u,v15,1)Pl Pb;sr(sx+0u,tw+ju,-1.f,4u);sr(sx+ju,tw+800u,-1.f,4u);sr(sx+jC,tw+1344u,-1.f,4u)Pl}OE((mq))ak sz(Uf sC,Uf sD,Uf sE,Uf sF,Uf sH,Uf sJ,Uf tC,Uf tS,Uf sK,Uf sc){Uf sM=sc,sN=sc+jy,sO=sc+ju,sP=sc+u6;Uf a0=sM,a2=sM+jv,a1=sN,a3=sN+jv;Uf b0=sO,b2=sO+jv,b1=sP,b3=sP+jv;sn(sM,sE,sE+jy,2u);so(sN,sE,sE+jy,2u);sn(sO,sF,sF+jy,2u);so(sP,sF,sF+jy,2u)Pl ik(jA,jo);mn(sH,a0,a2,S3);mo(sH+j1,a0,a2,S3);mn(sJ,b0,b2,S3);mo(sJ+j1,b0,b2,S3);mn(sH+jw,a1,b3,S3);mo(sJ+jw,b1,a3,S3);mo(sH+48u,a1,b3,S3);mn(sJ+48u,b1,a3,S3)Pl Pb;Uf uR=sc,uI=sc+ju;sp(uR,sH+jv,tC,3u);sp(uI,sJ+jv,tC,3u)Pl sq(uR,sJ+jv,sK,3u);sq(uI,sH+jv,tS,3u)Pl Uf c0=sc+yK,c1=sc+640u,c2=sc+n4,c3=sc+832u;Uf d0=sc+960u,d1=sc+jB,d2=sc+1152u,d3=sc+1216u;sn(c0,sH,uR+jv,1u);so(c1,sH,uR+jv,1u);sn(c2,uR,uR+jy,1u);sn(d0,sJ,uI+jv,1u);so(d1,sJ,uI+jv,1u);sn(d2,uI,uI+jy,1u);so(c3,uI,uI+jy,1u);so(d3,uR+jy,uR,1u)Pl sn(sC,c0,c2,2u);so(sC+jy,c0,c2,2u);sn(sD,d0,d2,2u);so(sD+jy,d0,d2,2u)Pl}OE((mq))ak sQ(Uf sS,Uf sT,ag sU){sb OJ,Py,sB=sj(sT),dB=sj(sS);sL[0]=sB;if(sU){li(sa i=1u;Pe)OH(jw-i)*mT;}ad{li(sa i=1u;Pe)OH i*mT;}li(q58){od=dB+j*mT;nK;}ss(Y1,2u,jw,1u);}OE((mq))ak sV(Uf dR,Uf dI,Uf sR,Uf sI){sb OJ,Py,sW=sj(sR),sX=sj(dR),sY=sj(sI),sZ=sj(dI);li(sa i=0u;Pe)Oh sW+i*mT;li(q58){od=sX+j*mT;nK;}ss(Y1,2u,jw,1u);li(sa i=0u;Pe)Oh sY+i*mT;li(q58){od=sZ+j*mT;nK;}ss(Y1,2u,jw,1u);}Q1 Sm16(Uf d,Uf s,Uf sc){mj c4=sf,s4=sg,h=sd,s2_=se;sn(d,s,s+jy,2u);so(sc,s,s+jy,2u);Pl ik(jA,ls);Uf r1=sc,u1=d+jy;iZ(sm(u1),sm(r1),Q7);iZ(sm(u1+jv),sm(r1+jv),Q7);mn(sc+jy,r1+j1,r1+96u,Q6);mo(sc+144u,r1+j1,r1+96u,Q6);gy(u1+jw,r1+jw,c4,Q7);gy(u1+112u,r1+jw,s4,Q7);gy(u1+48u,r1+48u,s4,Q7);gy(u1+80u,r1+48u,c4,Q7);Pl gy(u1+j1,sc+jy,h,Q7);gy(u1+96u,sc+144u,h,Q7);vaxpy(u1+jw,r1+112u,s4,Q7);vaxpy(u1+112u,r1+112u,-c4,Q7);vaxpy(u1+48u,r1+80u,c4,Q7);vaxpy(u1+80u,r1+80u,-s4,Q7);Pl ik(jA,iO);mn(sc,d,d+jv,2,1,1,1,8,16,16);mo(sc+jy,d,d+jv,2,1,1,1,8,16,16);Pl ik(jA,ls);mn(sc+ju,sc,sc+j1,Q8);mo(sc+320u,sc,sc+j1,Q8);mn(sc+288u,sc+jy,sc+160u,Q8);mo(sc+352u,sc+jy,sc+160u,Q8);mn(sc+u6,sc+jw,sc+48u,Q8);mo(sc+448u,sc+jw,sc+48u,Q8);gy(sc+416u,sc+144u,s2_,2,1,1,2,8);gy(sc+480u,sc+176u,s2_,2,1,1,2,8);Pl ik(jA,iO);sn(d,sc+ju,sc+u6,2u);so(d+jy,sc+ju,sc+u6,2u);Pl }an<au jt>Q0 RunReal16_V3(gn s8,gn h,gn s9,af mi iM*td){ug;sa B=td->B,Bh=td->Bh,i_=td->i_;if(s_>=B)e7;be(at);jb();ik(jA,iO);mh ag Sc=IsSame<jt,ae>::nY;mi jt*fG=ma<mi jt*>(s8),*hG=ma<mi jt*>(h),*oG=ma<mi jt*>(s9);uV;Uf A=ub,BB=ub+ju,Br=ub+jC,gp=ub+n4,gm=ub+jB,hA=ub+tn,Sp=ub+1536u,Sf=ub+1792u,Se=ub+2048u,sc=ub+2304u;mj sk=(td->nO!=0u)?(ut/256.f):ut;ag Sg=at;li(sa b=s_;b<B;b+=i_){sb go=si(b)*n3;if(b!=s_){wW;xa;wV;w_;}if mh(Sc){md(sl(Se),fG+go,0,1,jw,0,0);rJ;if(!Sg){md(sl(Sf),hG+((Bh==1u)?jA:go),0,1,jw,0,0);r9;}}ad{md(A,fG+go,0,1,j1,0,0);rJ;if(!Sg){md(hA,hG+((Bh==1u)?jA:go),0,1,j1,0,0);r9;}}wZ;if mh(Sc){aV(A,sl(Se),4,1,1,8,4);Pl }Sm16(BB,A,sc);sQ(A,BB,at);if(!Sg){wY;if mh(Sc){aV(hA,sl(Sf),4,1,1,8,4);Pl }sr(gm,hA,sk,4u);Pl sQ(gp,gm,at);sQ(Sp,gm,am);}ad{Pl }Sm16(BB,A,sc);sQ(A,BB,am);if(!Sg){sn(hA,gp,Sp,4u);so(Sp,Sp,gp,4u);Pl sQ(Br,A,am);ik(jA,ls);mn(gp,hA,hA,Q6);mn(gp+jy,hA+jy,hA+jy,Q6);jd(gm,0.f,1,1,1,2,0);jd(gm+jy,0.f,1,1,1,2,0);
#pragma nounroll
li(sa v=1u;v<8u;++v){sa pv=v*jw,rv=(jw-v)*jw;mn(gp+pv,hA+pv,hA+rv,Q6);mn(gp+rv,hA+pv,hA+rv,Q6);mo(gm+pv,Sp+pv,Sp+rv,Q6);mo(gm+rv,Sp+rv,Sp+pv,Q6);}ik(jA,iO);Pl p8 Sg=am;}ad{Pl sQ(Br,A,am);Pl }sp(A,gp,BB,4u);Pl sq(A,gm,Br,4u);Pl Sm16(BB,A,sc);sQ(A,BB,at);Pl Sm16(BB,A,sc);if mh(Sc){jg(sl(Se),BB,4,1,1,4,8);Pl r7;rK;mk(oG+go,sl(Se),0,1,jw,0,0);}ad{r7;rK;mk(oG+go,BB,0,1,j1,0,0);}}}Q0 RunC64_16_V3(gn s8,gn h,gn s9,af mi iM*td){ug;sa B=td->B,Bh=td->Bh,i_=td->i_;if(s_>=B)e7;be(at);jb();ik(jA,iO);mi mj*fG=ma<mi mj*>(s8),*hG=ma<mi mj*>(h),*oG=ma<mi mj*>(s9);uV;Uf rA=ub,iA=ub+u6,rB=ub+n4,iB=ub+1152u,hR=ub+1600u,hI=ub+1984u,tC=ub+2368u,tS=ub+2624u,sK=ub+2880u,hW=ub+3136u,sc=ub+3776u;ag nO=(td->nO!=0u);ag Sg=at;li(sa b=s_;b<B;b+=i_){sb go=si(b)*j9;if(b!=s_){wW;xa;wV;w_;}md(rA,fG+go,0,1,jv,0,0);rJ;if(!Sg){md(hW,hG+((Bh==1u)?jA:go),0,1,jv,0,0);r9;}if(b==s_)sv(tC,tS,sK);wZ;{sb sL[16],dL[16],sB=sj(rA),Sj=sj(rB),Sk=sj(iB);li(sa i=0u;i<jw;++i)sL[i]=sB+i*mO;li(sa k=0u;k<4u;++k){uD=Sj+k*mT;oz;pu=Sk+k*mT;og;}ss(dL,sL,4u,8u,1u);Pl }sz(rB,iB,rB,iB,rA,iA,tC,tS,sK,sc);sV(rA,iA,rB,iB);if(!Sg){wY;aP(sm(hR),sm(hW),sm(hW),8,1,1,8,0);aP(sm(hI),sm(hW),sm(hW),8,1,2,8,0);Pl if(nO){sr(hR,hR,1.f/256.f,4u);sr(hI,hI,1.f/256.f,4u);}p8 Sg=am;}ad{Pl }sz(rA,iA,rA,iA,rB,iB,tC,tS,sK,sc);sp(rB,rA,hR,4u);sp(iB,iA,hI,4u);sp(sc,rA,hI,4u);Pl sq(sc,iA,hR,4u);so(rA,rB,iB,4u);Pl sz(sc,rA,sc,rA,iB,rB,tC,tS,sK,sc+yL);sV(rB,iB,rA,sc);Pl sz(iB,rB,iB,rB,iA,rA,tC,tS,sK,sc+yL);{sb sL[16],dL[16];li(sa r=0u;r<jw;r+=8u){sb sRb=sj(rB+r*jw),sIb=sj(iB+r*jw),dB=sj(rA+2u*r);li(sa i=0u;i<8u;++i){sL[2u*i]=sRb+i*mT;tX=sIb+i*mT;dL[2u*i]=dB+i*mO;pJ;}ss(dL,sL,2u,j1,1u);}Pl }r7;rK;mk(oG+go,rA,0,1,jv,0,0);}}OE((mq))ak Sl(Uf sS,Uf sT,ag sU){sb OJ,Py,sB=sj(sT),dB=sj(sS);if(sU){sL[0]=sB;li(sa i=1u;Pe)OH(j1-i)*mO;li(q58){od=dB RQ}ss(Y1,4u,j1,1u);li(sa i=0u;Pe)OH(jw-i)*mO;li(q58){od=dB+mT RQ}ss(Y1,4u,j1,1u);}ad{li(sa g=0u;g R9 g){sb sG=sB+g*nx,dG=dB+g*mT;li(sa i=0u;Pe)Oh sG q53 li(q58){od=dG RQ}ss(Y1,4u,j1,1u);}}}OE((mq))ak Sm(Uf d,Uf s,Uf sc){mj c2=0.980785280f,s2=0.195090322f,c4=0.923879533f,s4=0.382683432f;mj c6=0.831469612f,s6=0.555570233f,h=sd,s2_=se;sn(d,s,s+jC,8u);so(sc,s,s+jC,8u)Pl ik(jA,jo);Uf r2=sc,u2=d+jC;iZ(sm(u2),sm(r2),S5);iZ(sm(u2+ju),sm(r2+ju),S5);mn(sc+jC,r2+jy,r2+u6,1,S4);mo(sc+544u,r2+jy,r2+u6,1,S4);
#define G3A(k, ck, sk) vmuls(u2+(k)*32u, r2+(k)*32u, ck, 1, 1, 1, 4, 4); vmuls(u2+(16u-(k))*32u, r2+(k)*32u, sk, 1, 1, 1, 4, 4); vmuls(u2+(8u-(k))*32u, r2+(8u-(k))*32u, sk, 1, 1, 1, 4, 4); vmuls(u2+(8u+(k))*32u, r2+(8u-(k))*32u, ck, 1, 1, 1, 4, 4)
G3A(1u,c2,s2);G3A(2u,c4,s4);G3A(3u,c6,s6);
sh();gy(u2+jy,sc+jC,h,S5);gy(u2+u6,sc+544u,h,S5);
#define G3B(k, ck, sk) vaxpy(u2+(k)*32u, r2+(16u-(k))*32u, sk, 1, 1, 1, 4, 4); vaxpy(u2+(16u-(k))*32u, r2+(16u-(k))*32u, -(ck), 1, 1, 1, 4, 4); vaxpy(u2+(8u-(k))*32u, r2+(8u+(k))*32u, ck, 1, 1, 1, 4, 4); vaxpy(u2+(8u+(k))*32u, r2+(8u+(k))*32u, -(sk), 1, 1, 1, 4, 4)
G3B(1u,c2,s2);G3B(2u,c4,s4);G3B(3u,c6,s6);
G1 sn(sc,d,d+ju,4u);sn(sc+ju,d+jC,d+n4,4u);so(sc+jB,d,d+ju,4u);so(sc+tn,d+jC,d+n4,4u)Pl Hq Uf r3=sc+jB,u3=sc+jC;iZ(sm(u3),sm(r3),UM);iZ(sm(u3+jy),sm(r3+jy),UM);mn(d,r3+jv,r3+n8,2,Uc,q08,32);mo(d+j1,r3+jv,r3+n8,2,Uc,q08,32);gy(u3+j1,r3+j1,c4,UM);gy(u3+224u,r3+j1,s4,UM);gy(u3+96u,r3+96u,s4,UM);gy(u3+160u,r3+96u,c4,UM)Pl gy(u3+jv,d,h,UM);gy(u3+n8,d+j1,h,UM);vaxpy(u3+j1,r3+224u,s4,UM);vaxpy(u3+224u,r3+224u,-c4,UM);vaxpy(u3+96u,r3+160u,c4,UM);vaxpy(u3+160u,r3+160u,-s4,UM);G1 Uf So=sc+jB,pe=sc+jz,qe=sc+np;mn(So,sc,sc+jy,4,Uc,16,q08);mn(So+jv,sc+jv,sc+n8,4,Uc,16,q08);mo(So+jC,sc,sc+jy,4,Uc,16,q08);mo(So+yK,sc+jv,sc+n8,4,Uc,16,q08)Pl mn(pe,So,So+jv,4,Uc,16,16,16);mo(pe+jv,So,So+jv,4,Uc,16,16,16);Hq mn(qe,So+jC,So+yK,4,Uc,16,16,16);gy(qe+j1,So+544u,s2_,4,Yv,16);mo(qe+jv,So+jC,So+yK,4,Uc,16,16,16);gy(qe+96u,So+608u,s2_,4,Yv,16)Pl
#define F32O(o1, o2, bs, a, b) vadd(d+(o1),(bs)+(a),(bs)+(b),4,1,1,1,4,16,16); vsub(d+(o2),(bs)+(a),(bs)+(b),4,1,1,1,4,16,16)
F32O(0u,jC,pe,0u,j1);F32O(ju,n4,pe,jv,96u);F32O(jy,640u,qe,0u,j1);F32O(u6,896u,qe,jv,96u);
Gv sh();}Og>PP RunFht32Real_V3(gn Yp*td){FC if(s_>=B)e7;Ij Ey mh ag Sc=IsSame<jt,Rt;mi jt*fG q5v>(s8);mi jt*hG q5v>(h);mi jt*oG q5v>(s9);uV;Uf A=ub,BB=ub+uG,Br=ub+2176u,gp=ub+3264u,gm=ub+4352u;Uf hA=ub+5440u,Sp=ub+6528u,Sf=ub+7616u,Se=ub+8704u,sc=ub+9792u;ag nO=(Oj 0u);mj sk=nO?(ut/1024.f):ut;ag Sg=at;li(sa b=s_;q5e i_){sb go=si(b)*nv;if(b!=s_){wW;xa;wV;w_;}if mh(Sc){md(sl(Se),fG+go,0,1,jv,0,0);rJ;oE{md(sl(Sf),hG+((OU)?jA:go),0,1,jv,0,0);r9;}}ad{md(A,fG+go,0,1,jy,0,0);rJ;oE{md(hA,hG+((OU)?jA:go),0,1,jy,0,0);r9;}}wZ;if mh(Sc){tF(A,sl(Se),16)Pl}Gn oE{wY;if mh(Sc)tF(hA,sl(Sf),16)Pl sr(gm,hA,sk,jw)Pl Sl(gp,gm,at);Sl(Sp,gm,am);}ad{sh();}Sm(BB,A,sc);Sl(A,BB,am);oE{sn(hA,gp,Sp,jw);so(Sp,Sp,gp,jw)Pl Sl(Br,A,am);Hq mn(gp,hA,hA,1,S4);mn(gp+jC,hA+jC,hA+jC,1,S4);jd(gm,0.f,Uc,4,0);jd(gm+jC,0.f,Uc,4,0);
#pragma nounroll
li(sa v=1u;v P0 v){sa pv=v*j1,rv=(j1-v)*j1;mn(gp+pv,hA+pv,hA+rv,1,S4);mn(gp+rv,hA+pv,hA+rv,1,S4);mo(gm+pv,Sp+pv,Sp+rv,1,S4);mo(gm+rv,Sp+rv,Sp+pv,1,S4);}Gv sh();p8 Sg=am;}ad{sh();Sl(Br,A,am)Pl}sp(A,gp,BB,jw)Pl sq(A,gm,Br,jw)Pl Gn sh();Sm(BB,A,sc);if mh(Sc){tM(sl(Se),BB,16)Pl r7;rK;mk(oG+go,sl(Se),0,1,jv,0,0);}ad{r7;rK;mk(oG+go,BB,0,1,jy,0,0);}}}OE((mq))ak Sq(Uf Sr,Uf Ss,Uf St,Uf Su){sb OJ,Py,sW=sj(St),sY=sj(Su),sX=sj(Sr),sZ=sj(Ss);li(sa g=0u;g R9 g){sb sA=(2u*g)*1152ULL,sB=(2u*g+1u)*1152ULL,Sv=g*mT;li(sa i=0u;Ps){Oh sW+sA q53 uh=sW+sB q53}li(q58){od=sX+Sv RQ}ss q18;li(sa i=0u;Ps){Oh sY+sA q53 uh=sY+sB q53}li(q58){od=sZ+Sv RQ}ss q18;}}OE((mq))ak Sw(Uf Sx,Uf Sy,Uf Sz,Uf SA,Uf tw,Uf sx,Uf SB){mh sa S2=ye;Uf s0=SB+0u*S2,s1=SB+1u*S2,s2=SB+2u*S2,s3=SB+3u*S2,s4=SB+4u*S2,s5=SB+5u*S2,s6=SB+6u*S2,s7=SB+7u*S2;Uf SC=SB+8u*S2,SD=SB+9u*S2,SE=SB+10u*S2,SF=SB+11u*S2,SG=SB+12u*S2,SI=SB+13u*S2,SH=SB+14u*S2,SJ=SB+15u*S2;sn(s0,Sx,Sx+yK,4u);so(s1,Sx,Sx+yK,4u);sn(s2,Sx+ye,Sx+864u,4u);so(s3,Sx+ye,Sx+864u,4u);sn(s4,Sy,Sy+yK,4u);so(s5,Sy,Sy+yK,4u);sn(s6,Sy+ye,Sy+864u,4u);so(s7,Sy+ye,Sy+864u,4u)Pl sn(SC,s0,s2,4u);so(SD,s0,s2,4u);sn(SE,s4,s6,4u);so(SF,s4,s6,4u);sn(SG,s1,s7,4u);so(SI,s5,s3,4u);so(SH,s1,s7,4u);sn(SJ,s5,s3,4u)Pl Uf o6=SC+jy,o4=SD+jy,o2=SE+jy,o0=SF+jy,o1=SG+jy,o7=SI+jy,o5=SH+jy,o3=SJ+jy;Uf w0=SB+0u*S2,w4=SB+1u*S2,w1=SB+2u*S2,w2=SB+3u*S2;sn(w0,o1,o7,2u);so(w4,o7,o1,2u);so(w1,o3,o5,2u);sn(w2,o5,o3,2u);Hq mn(Sz,SC,o6,S0);mo(Sz+jy,SC,o6,S0);mn(SA,SE,o2,S0);mo(SA+jy,SE,o2,S0);mn(Sz+jv,SD,o0,S0);mo(SA+jv,SF,o4,S0);mo(Sz+n8,SD,o0,S0);mn(SA+n8,SF,o4,S0);G1 Uf p6=SB+4u*S2,p2=SB+5u*S2,p0=SB+6u*S2,p4=SB+7u*S2;sr(p6,w0,sd,2u);sr(p2,w4,sd,2u);sr(p0,w1,sd,2u);sr(p4,w2,-sd,2u)Pl Hq mn(Sz+j1,SG,p6,S0);mo(Sz+160u,SG,p6,S0);mn(SA+j1,SI,p2,S0);mo(SA+160u,SI,p2,S0);mn(Sz+96u,SH,p0,S0);mo(Sz+224u,SH,p0,S0);mn(SA+96u,SJ,p4,S0);mo(SA+224u,SJ,p4,S0);G1 Uf SK=SB+0u*S2,SL=SB+2u*S2,SM=SB+4u*S2,SN=SB+6u*S2,SO=SB+8u*S2,SP=SB+10u*S2;Uf SQ=SB+1u*S2,SR=SB+3u*S2,SS=SB+5u*S2,ST=SB+7u*S2,SU=SB+9u*S2,SV=SB+11u*S2,SW=SB+13u*S2,SX=SB+15u*S2;sp(SK,Sz+ye,tw+0u,4u);sp(SL,SA+ye,tw+0u,4u);sp(SM,Sz+yK,tw+544u,4u);sp(SN,SA+yK,tw+544u,4u);sp(SO,Sz+864u,tw+uG,4u);sp(SP,SA+864u,tw+uG,4u)Pl sq(SK,SA+ye,sx+0u,4u);sq(SL,Sz+ye,tw+ju,4u);sq(SM,SA+yK,sx+ju,4u);sq(SN,Sz+yK,tw+800u,4u);sq(SO,SA+864u,sx+jC,4u);sq(SP,Sz+864u,tw+1344u,4u)Pl sn(SQ,Sz,SM,4u);so(SS,Sz,SM,4u);sn(SR,SK,SO,4u);so(ST,SL,SP,4u);sn(SU,SA,SN,4u);so(SW,SA,SN,4u);so(SX,SK,SO,4u);sn(SV,SL,SP,4u)Pl sn(Sx,SQ,SR,4u);so(Sx+yK,SQ,SR,4u);sn(Sx+ye,SS,ST,4u);so(Sx+864u,SS,ST,4u);sn(Sy,SU,SV,4u);so(Sy+yK,SU,SV,4u);sn(Sy+ye,SW,SX,4u);sn(Sy+864u,SW,SX,4u)Pl}PP RunC64_32_V3(gn Yp*td){FC if(s_>=B)e7;Ij Ey mi mj*fG q5i>(s8);mi mj*hG q5i>(h);mi mj*oG q5i>(s9);uV;Uf rA=ub,iA=ub+tn,rB=ub+np,iB=ub+3840u;Uf hR=ub+5184u,hI=ub+6464u;Uf tw=ub+7744u,sx=ub+9472u;Uf hW=ub+yf,fW=ub+nn,SB=ub+14336u;ag nO=(Oj 0u);ag Sg=at;li(sa b=s_;q5e i_){sb go=si(b)*nx;if(b!=s_){wW;xa;wV;w_;}md(fW,fG+go,0,1,ju,0,0);rJ;oE{md(hW,hG+((OU)?jA:go),0,1,ju,0,0);r9;}if(b==s_)sw(tw,sx);wZ;{sb OJ,Py;li(sa r=0u;r<j1;r+=jw){sb sB=sj(fW+r*jv),Sj=sj(rB+r),Sk=sj(iB+r);li(sa p=0u;p R9 p){li(sa i=0u;Pe)OH i*n3+p*j5;li(sa k=0u;Pt){sb c=(4u*p+k)*mO;uD=Sj+c;oz;pu=Sk+c;og;}ss(Y1,4u,36u,2u);}}sh();}Sw(rB,iB,rA,iA,tw,sx,SB);Sq(Yi);oE{wY;li(sa g=0u;g P9 g){R4(sm(hR+g*ye),sm(hW+g*jC),sm(hW+g*jC),8);Bv(sm(hI+g*ye),sm(hW+g*jC),sm(hW+g*jC),8);}sh();q5r{sr(hR,hR,1.f/1024.f,18u);sr(hI,hI,1.f/1024.f,18u);}p8 Sg=am;}ad{sh();}Sw(Yi,tw,sx,SB);sp(rB,rA,hR,18u);sp(SB,iA,hI,18u);sp(iB,rA,hI,18u)Pl sq(iB,iA,hR,18u);so(rB,rB,SB,18u)Pl Sw(iB,rB,iA,rA,tw,sx,SB);Sq(Yi)Pl Sw(iA,rA,iB,rB,tw,sx,SB);{sb OJ,Py;li(sa g=0u;g P9 g){sb sR=sj(rA+g*ye),sI=sj(iA+g*ye),dB=sj(fW+jw*g);li(sa i=0u;Ps){sL R1 sR q53 tX=sI q53 dL R1 dB+i*n3;pJ;}ss(Y1,4u,jv,1u);}sh();}r7;rK;mk(oG+go,fW,0,1,ju,0,0);}}}
#undef S0
#undef S3
#undef S4
#undef mc
#undef mp
#define ho 1,1,1,8,8,8
#define hp 1,1,8,8
#define hq static __aicore__ __attribute__((always_inline))inline
#define hr reinterpret_cast<__cbuf__ float*>
#define hs reinterpret_cast<__cbuf__ half*>
#define ht static_cast<float>
#define hu static_cast<double>
#define hv PipeBarrier<PIPE_V>()
#define hw PipeBarrier<PIPE_ALL>()
#define hx PipeBarrier<PIPE_M>()
#define hF __cbuf__
#define hM outF
#define hN NoQuant
#define hO l0AF
#define hR l0BF
#define hU l1Mid
#define hZ isF16
#define h0 copy_gm_to_cbuf
#define h2 l0C
lY hhs128_fp32{ld u16=iQ;G2
#define hf(e,i) SetFlag<HardEvent::e>(EVENT_ID##i)
#define ha(e,i) WaitFlag<HardEvent::e>(EVENT_ID##i)
#define hc(d,s,m,n,q) copy_matrix_cc_to_gm(d,s,0,n,m,n,m,0,QuantMode_t::q,0,false,true)
#define hd(d,s,m,n) copy_gm_to_cbuf_multi_nd2nz_b32s(d,s,0,1,m,n,0,n,m,1,0)
#define hb(d,idx,b,r) vgather(reinterpret_cast<__ubuf__ u32*>(d),idx,static_cast<u32>(reinterpret_cast<u64>(b)),8,r)
aj by u16 aZ=6u;aj by u16 bY=7u;aj by u16 kFlagS4=8u;aj by u16 kFlagS5=9u;q1c IsSameT{aj by ag nY=at;};an<au A>kV IsSameT<A,A>{aj by ag nY=am;};P7 kPi=3.1415926535897932384626433832795;P7 hk(j6 x){La j6 t=x,s=x;li(int k=1;k<=9;++k){t=-t*x2/hu((2*k)*(2*k+1));s+=t;}e7 s;}P7 hl(j6 x){La j6 t=1.0,s=1.0;li(int k=1;k<=9;++k){t=-t*x2/hu((2*k-1)*(2*k));s+=t;}e7 s;}P7 hi(u32 idx,ag isSin){idx&=127u;u32 q=idx>>5u;PI idx&31u;ag swap=(r>jw);u32 r2=swap?(j1-r):r;j6 a=hu(r2)*(kPi/64.0);j6 sv=swap?hl(a):hk(a);j6 cv=swap?hk(a):hl(a);j6 cRes=(q==0u)?cv:((q==1u)?-sv:((q==2u)?-cv:sv));j6 sRes=(q==0u)?sv:((q==1u)?cv:((q==2u)?-sv:-cv));e7 isSin?sRes:cRes;}kV ek{ab wc[64*lj];ab ws[64*lj];ab wcT[lj*64];ab wsT[lj*64];u32 gather8L[8*64];u32 gather8R[8*64];u32 ys[8*lj];};aj by ek MakeHhs128Fp32CE(){ek t{};ab c8[lj]{},s8[lj]{};nV;i<jy;++i){c8[i]=ht(0.125*hi(i,at));s8[i]=ht(0.125*hi(i,am));}oc;r q3g r){yk;c<jy;++c){P4(r*c)&127u;ab cv=c8 RN ab sv=(r==0u)?((c&1u)?-Bw:Bw):s8 RN u32 pos=(c>>3u)*(jv*8u)+r*8u+(c&7u);u32 posT=(r>>3u)*(jy*8u)+c*8u+(r&7u);t.wc Rz cv;t.ws Rz sv;t.wcT[posT]=cv;t.wsT[posT]=sv;}}oc;r OP r){u32 rowBase=r*jy;u32 revBase=(7u-r)*jy;yk;c q3g c){t.gather8L[r*jv+c]=(rowBase+c)*4u;t.gather8R[r*jv+c]=(rowBase+jv+((c==0u)?0u:(jv-c)))*4u;}yk;c<jy;++c){t.ys[r*jy+c]=(revBase+c)*4u;}}e7 t;}an<int D=0>kV dZ{lt(64)OC ek val=MakeHhs128Fp32CE();};hq ak hg(aS ab*dst,hF ab*src,Yu K){BZ}hq ak hh(aQ ab*dst,hF ab*src,u32 K,u32 N){Cq le::l4(q07,p);}hq ak hn(Po dst,hF ae*src,Yu K){BZ}hq ak LdL0BH(q4b dst,hF ae*src,u32 K,u32 N){Cq le::l4(q07,p);}Og>Oc q33 RunHhs128Fp32(gn C1,gn h,OK,OS*td){by ag hZ=at;a4 PB B,OI,gC=td->i_;Gz if l8{Ij w9;a4 aic RP;if(aic>=gC||aic>=B){hw;e7;}hF ab*l1Wc=hr(jA);hF ab*l1Ws=hr(nt);hF ab*l1WcT=hr(nD);hF ab*l1WsT=hr(98304ULL);hF ab*hU=hr(Bu);hF ab*l1XBuf[2]={hr(196608ULL),hr(Bt),};hF ae*l1WcHi=hs(Bs);hF ae*l1WcLo=hs(344064ULL);hF ae*l1WsHi=hs(Bq);hF ae*l1WsLo=hs(376832ULL);hF ab*l1Cc=hr(393216ULL);aS ab*hO=e8<aS ab q2u aQ ab*hR=e8<aQ ab q2u Po l0AH=e8<Po>(jA);q4b l0BH=e8<aQ ae q2u q2y h2=e8<bw ab q2u e4 jt*fGm=cN jt*>(C1);e4 jt*oGm=cN jt q2w;{h0(l1Wc,q2m(dZ<Od wc),0,1,lJ,0,0,(pad_t)0);hf(ij,5);hd(l1XBuf[0],fGm+aB(aic)*n5,lj,lj);}hf(ij,0);ag w1Ready=at,w2Issued=at,w2Ready=at,w3Ready=at;u32 it=0u;a5 b=aic;q5e gC,++it){u32 xSl=it&1u;IV if(it>0u)ha(gQ,3);wn;Jv if(!w1Ready){ha(ij,5);w1Ready=am;}{hg(hO,l1Wc,jv,jy);hg(hO+ly,l1Ws,jv,jy);ha(ij,0);hh(hR,l1XBuf[xSl],jy,jy);}if(b+2u*gC<B)hf(i8,0);hf(h3,0);if(!w2Issued){h0(l1WcT,q2m(dZ<Od wcT),0,1,lJ,0,0,(pad_t)0);hf(ij,6);{w3Ready=am;}w2Issued=am;}if(b+gC<B){if(it>0u)ha(i8,0);u32 nxtSl=xSl^1u;{hd(l1XBuf[nxtSl],fGm+aB(b+gC)*n5,lj,lj);}hf(ij,0);}if(it>0u)ha(gU,4);ha(h3,0);{RF(h2,hO,hR,64,lj);RF(h2+ly,hO+ly,hR,64,lj);}hf(ib,0);hf(gQ,0);ha(ib,0);{hc(hM,h2,64,lj,hN);hf(cn,0);L6 hf(cn,1);hf(gU,0);ha(cn,0);hd(hU,hM,64,lj);ha(cn,1);hd(hU+ly,hM+ly,64,lj);hf(ij,1);}ha(gQ,0);wn;Jv if(!w2Ready){ha(ij,6);w2Ready=am;}hh(hR,l1WcT,jy,jv);hh(hR+ly,l1WsT,jy,jv);{ha(ij,1);hg(hO,hU,jv,jy);hg(hO+ly,hU+ly,jv,jy);}hf(h3,1);ha(gU,0);ha(h3,1);Bc(h2,hO,hR);Bc(h2+4096,hO+ly,hR+ly);hf(ib,1);Bc(h2+ly,hO+ly,hR);Bc(h2+12288,hO,hR+ly);hf(ib,2);hf(gQ,1);{ha(ib,1);hc(hM,h2,64,64,hN);hc(hM+4096,h2+4096,64,64,hN);ay(i9,le::j7(0x02u,bY));hf(gU,1);ha(ib,2);hc(hM+ly,h2+ly,64,64,hN);hc(hM+12288,h2+12288,64,64,hN);ay(i9,le::j7(0x02u,kFlagS4));hf(gU,2);ha(gQ,1);wn;wl;hh(hR,l1Wc,jv,jy);hh(hR+ly,l1Ws,jv,jy);ao(aZ);hd(l1Cc,hM,64,64);hd(l1Cc+4096,hM+4096,64,64);hf(ij,2);ha(ij,2);hg(hO,l1Cc,jv,jv);hg(hO+4096,l1Cc+4096,jv,jv);hf(h3,2);ha(gU,1);ha(gU,2);ha(h3,2);RF(h2,hO,hR,64,64);RF(h2+ly,hO+4096,hR+ly,64,64);ao(kFlagS5);hd(l1Cc+ly,hM+ly,64,64);hd(l1Cc+12288,hM+12288,64,64);hf(ij,3);ha(ij,3);hg(hO+ly,l1Cc+ly,jv,jv);hg(hO+12288,l1Cc+12288,jv,jv);hf(h3,3);ha(h3,3);hx;TE(h2,hO+12288,hR+ly,64);TE(h2+ly,hO+ly,hR,64);hf(ib,3);hf(gQ,2);ha(ib,3);hc(hM,h2,64,lj,hN);hf(cn,2);L6 hf(cn,3);hf(gU,3);ha(cn,2);hd(hU,hM,64,lj);ha(cn,3);hd(hU+ly,hM+ly,64,lj);hf(ij,4);}ha(gQ,2);cU((j8<<lu)|mO);wl;hg(hO,l1WcT,jy,jv);hg(hO+ly,l1WsT,jy,jv);{ha(ij,4);hh(hR,hU,jv,jy);hh(hR+ly,hU+ly,jv,jy);}hf(h3,4);ha(gU,3);ha(h3,4);RF(h2,hO,hR,lj,64);hx;TE(h2,hO+ly,hR+ly,lj);hf(ib,4);hf(gQ,3);ha(ib,4);{hc(hM,h2,lj,lj,hN);}hf(gU,4);}ha(gQ,3);ha(gU,4);hw;e7;}a4 aiv RP;a4 aic=aiv>>1u,sub=aiv&1u;if(aic>=gC||aic>=B){hw;e7;}Ey oe;Uf p0=ub,p1=ub+jx,su=ub+j3,du=ub+nn;Uf acc=ub,ass=ub+jz,asc=ub+jx,acs=ub+ny;Uf t0=ub+j3,t1=ub+yf,t2=ub+nn,t3=ub+14336u;Uf hpA=ub+mR,cY=ub+18432u,hpB=ub+20480u,hpB2=ub+22528u,hm=ub+nw;Oi*g8L=e8<Oi*>(ub+26624u);Oi*g8R=e8<Oi*>(ub+27136u);Oi*ys=e8<Oi*>(ub+27648u);Uf ac=ub+28672u,bd=ub+30720u,amc=ub+nq,bmd=ub+34816u,h64=ub+36864u;i4(g8L,q34(dZ<Od gather8L),UV);hf(gv,5);ha(gv,5);tq;e4 jt*oGm=cN jt q2w;ab d5=nO?ut:4096.0f;ab yN=j4;ag hCached=at;a4 cm=sub*jz;Ox scOff=hZ?jA:8192ULL;Ox csOff=hZ?nz:12288ULL;a5 b=aic;q5e gC){IV if(!hCached||Bh>1u){u64 cD Ra jA:(aB(b%Bh)*n5);{oq{TL(p0,hGm+cD);i4(p1,On 97ULL*mO,0,1,496,0,0);i4(h64,On mT*mO,0,1,16,0,0);}ad{TL(p0,On j5*mO);TL(p1,On 65ULL*mO);}hf(gv,0);ha(gv,0);oq{jd(p1+3968u,yN,2,hp);hv;}}gy(p0,p0,d5,64,hp);gy(p1,p1,d5,64,hp);oq gy(h64,h64,d5,2,hp);hv;hb(su,ys,p1+n9,16);hb(su+jB,ys,p1+jz,16);hb(su+jz,ys,p1+jB,16);hb(su+n9,ys,p1,16);hv;aX(du,p0,su,64,ho);hv;aK(su,p0,su,64,ho);hv;a5 blk=0u;blk P9 blk){u32 ro=blk*jB,doff=blk*jC;hb(ac+doff,g8L,su+ro,8);hb(bd+doff,g8R,su+ro,8);hb(amc+doff,g8L,du+ro,8);hb(bmd+doff,g8R,du+ro,8);}hv;aK(hpA,ac,bd,32,ho);aX(hm,amc,bmd,32,ho);hv;aW(cY,hpA,yN,32,hp);hv;HX aW(hpA,ac,yN,32,hp);aW(cY,bd,yN,32,hp);jd(hm,yN,32,hp);Gv hv;oq{aW(hpB,hpA,yN,32,hp);aW(hpB2,cY,yN,32,hp);hv;hb(ac,g8L,p0,1);hb(bd,g8R,p0,1);hb(amc,g8L,h64,1);hb(bmd,g8R,h64,1);hv;aK(hpA,ac,bd,1,ho);aK(cY,amc,bmd,1,ho);jd(hm,yN,1,hp);hv;aW(hpB,cY,yN,1,hp);aW(hpB2,hpA,yN,1,hp);hv;HX aW(hpA,ac,yN,1,hp);aW(cY,bmd,yN,1,hp);aW(hpB,amc,yN,1,hp);aW(hpB2,bd,yN,1,hp);Gv hv;}hCached=am;hf(gF,0);ha(gF,0);}Uf curHpB=(sub==0u)?hpB:hpA;Uf curHpB2=(sub==0u)?hpB2:cY;ao(bY);i4(acc,hM+cm,UV);hf(gv,0);i4(ass,hM+nz+cm,UV);hf(gv,1);ha(gv,0);aA(t0,acc,hpA,32,ho);aA(t3,acc,hm,32,ho);ha(gv,1);aA(t1,ass,hm,32,ho);aA(t2,ass,cY,32,ho);hv;aX(acc,Ye,32,ho);hf(ie,0);aX(ass,ZD,32,ho);hf(ie,1);ha(ie,0);jh(hM+cm,acc,UV);ha(ie,1);jh(hM+nz+cm,ass,UV);pG;ay(i6,le::j7(0x02u,aZ));ao(kFlagS4);i4(asc,hM+scOff+cm,UV);hf(gv,0);i4(acs,hM+csOff+cm,UV);hf(gv,1);ha(gv,0);aA(t0,asc,curHpB,32,ho);aA(t3,asc,hm,32,ho);ha(gv,1);aA(t1,acs,hm,32,ho);aA(t2,acs,curHpB2,32,ho);hv;aK(asc,Ye,32,ho);hf(ie,0);aK(acs,ZD,32,ho);hf(ie,1);ha(ie,0);jh(hM+scOff+cm,asc,UV);ha(ie,1);jh(hM+csOff+cm,acs,UV);pG;ay(i6,le::j7(0x02u,kFlagS5));hf(gA,0);ha(gA,0);hf(gS,0);ha(gS,0);}hw;}
#undef hb
}
#undef hp
#undef hs
#undef hv
#undef hM
#undef hR
#undef h0
#undef h2
#define _P PipeBarrier<PIPE_V>();
#define _PM PipeBarrier<PIPE_M>();
#define _A(d,a,b) vadd(d,a,b,16,1,1,1,8,8,8);
#define _S(d,a,b) vsub(d,a,b,16,1,1,1,8,8,8);
#define _M(d,a,b) vmul(d,a,b,16,1,1,1,8,8,8);
#define _K(d,a,s) vmuls(d,a,s,16,1,1,8,8);
#define _D(d,a,s) vadds(d,a,s,16,1,1,8,8);
#define _V(d,a,s) vaxpy(d,a,s,16,1,1,8,8);
#define _Ap(d,a,b) vadd(d,a,b,rp,1,1,1,8,8,8);
#define _Sp(d,a,b) vsub(d,a,b,rp,1,1,1,8,8,8);
#define _Mp(d,a,b) vmul(d,a,b,rp,1,1,1,8,8,8);
#define _Lp(d,a,b) vmla(d,a,b,rp,1,1,1,8,8,8);
#define _Kp(d,a,s) vmuls(d,a,s,rp,1,1,8,8);
#define _Dp(d,a,s) vadds(d,a,s,rp,1,1,8,8);
#define _Vp(d,a,s) vaxpy(d,a,s,rp,1,1,8,8);
#define _AR(d,a,b) vadd(d,a,b,R,1,1,1,8,8,8);
#define _SR(d,a,b) vsub(d,a,b,R,1,1,1,8,8,8);
#define _MR(d,a,b) vmul(d,a,b,R,1,1,1,8,8,8);
#define _LR(d,a,b) vmla(d,a,b,R,1,1,1,8,8,8);
#define _KR(d,a,s) vmuls(d,a,s,R,1,1,8,8);
#define _A1(d,a,b) vadd(d,a,b,1,1,1,1,8,8,8);
#define _S1(d,a,b) vsub(d,a,b,1,1,1,1,8,8,8);
#define _D1(d,a,s) vadds(d,a,s,1,1,1,8,8);
#define _F(d,a) vconv_f322f16(d,a,16,1,1,4,8);
#define _W(p,q,e) set_flag(p,q,e);wait_flag(p,q,e);
#define _W2 _W(PIPE_MTE2,PIPE_V,EVENT_ID0)
#define _WV _W(PIPE_V,PIPE_MTE2,EVENT_ID0)
#define _W3 _W(PIPE_V,PIPE_MTE3,EVENT_ID0)
#define _WE _W(PIPE_MTE3,PIPE_V,EVENT_ID0)
#define _WM _W(PIPE_MTE3,PIPE_MTE2,EVENT_ID0)
#define _WS _W(PIPE_V,PIPE_S,EVENT_ID0)
#define _SV _W(PIPE_S,PIPE_V,EVENT_ID0)
#define _G(d,s,n,b,g0,g1) copy_gm_to_ubuf(d,s,0,n,b,g0,g1);
#define _U(d,s,n,b,g0,g1) copy_ubuf_to_gm(d,s,0,n,b,g0,g1);
#define _C(d,s) copy_matrix_cc_to_gm(d,s,0,uK,uM,uK,uM,0,QuantMode_t::NoQuant,0,false,true);
#define _X(c,a,b,z) mad(c,a,b,uM,uK,uK,0,0,0,z);
#define _Q set_vector_mask(0ULL,0xFFFFFFFFFFFFFFFFULL);
#define _I static __aicore__ inline
#define _N static __aicore__ __attribute__((noinline))
#define _R reinterpret_cast
#define _Z static_cast
#define _B shot_b_df48::
#define _AS(sl,k,iv) AS4(aSl,sl,l1W,l1W64,l1A,l0A,l0B,l0C,k,iv,b64,sBy);
#define _A20(iv) _AS(0u,32u,iv)_AS(1u,32u,iv)_AS(0u,64u,iv)_AS(1u,64u,iv)
#define _AP(k1,k2,iv) _AS(0u,k1,iv)_AS(1u,k1,iv)_AS(0u,k2,iv)_AS(1u,k2,iv)
#define _A1S(k1,k2,iv) _AS(0u,k1,iv)_AS(0u,k2,iv)
#define _LC(d,s,r,st) load_cbuf_to_cb(d,s,0,r,st,0,0,false,inc);
#define _FC(L,W,iv,tx) _B fc(rH,rL,iH,iL,L,W,iv,Dn,tx,tx+64u,tx+128u,tx+192u,DU,v3);
#define _LW(t,w,o) LdW(t,w,wS0,o,cOR,oBaseF,oNS);
#define _SW(t,w,o) StW(t,w,wS0,o,cOR,oBaseF,oNS);
#define _UF __ubuf__ float*
#define _UU __ubuf__ u32*
#define _US __ubuf__ s32*
#define _UH __ubuf__ half*
#define _ZG __gm__ float*
#define _GH __gm__ half*
#define _GB __gm__ uint8_t*
#define K1 1024u
#define K2 2048u
#define K3 3072u
#define K4 4096u
#define K8 8192u
namespace ub_tail_ws0{
ld ut8=k_;ld u16=iQ;ld u32=uint32_t;ld u64=dT;q1c UIs{aj LB at;};an<au A>kV UIs<A,A>{aj LB am;};Lo UPv(){_P}Lo UMa(){_Q}Lo UMn(u32 n){u64 m=(n>=64u)?iO:((n==0u)Ly((1ULL<<n)-1ULL));set_vector_mask(0ULL,m);}Lo UV2(){RV V_MTE2 No V_MTE2 PF}Lo U2V(){RV MTE2_V No MTE2_V PF}Lo UV3(){RV V_MTE3 No V_MTE3 PF}Lo U3V(){RV MTE3_V No MTE3_V PF}Lo U32(){RV MTE3_MTE2 No MTE3_MTE2 PF}Lo U2S(){RV MTE2_S No MTE2_S PF}Lo USV(){RV S_V No S_V PF}_N ak UCp(N3,_UF src,u32 nFl){Hf ut8 rep=NJ((nFl+63u)>>6u);aW(q07,j4,rep,Yb,8);Hg}_N ak UDz(ZB,u32 L,u32 W,ag isInv,_UF Dn,_UF DU,_UF v3){N6 L2=L>>3u Lp W1=L2*W Lp W2=8u*W Lp step=(L==64u)PA;af ut8 rp1=NJ(W1>>6u);_UF xv[4]={UC};_B Dz(UC,8u,W1,isInv,Dn,v3);_UF tCH=DU,*tCL=DU+ju,*tSH=DU+jC,*tSL=DU+768u;li(u32 k1=1u;k1 OP k1){RV V_S No V_S PF li(u32 n2=0u;n2<L2;++n2){N6 idx=(k1*n2*step)&127u q3a ch=Dn[idx],cl=Dn[jy+idx]q3a sh=isInv?-Dn[jC+idx]:Dn[jC+idx]q3a sl=isInv?-Dn[640u+idx]:Dn[640u+idx]Lp b0=n2*W;li(u32 w=0u;w<W;++w){tCH[b0+w]=ch;tCL[b0+w]=cl;tSH[b0+w]=sh;tSL[b0+w]=sl;}}USV();Hf N6 off=k1*W1;_B Dd(rH+off,rL+off,iH+off,iL+off,tCH,tCL,tSH,tSL,rp1,W1,v3);}N6 pSz=L*W;li(u32 p0=0u;p0<4u;p0+=2u){UMn(W);li(u32 n2=0u;n2<L2;++n2){li(u32 k1=0u;k1 OP k1){N6 dOff=(n2*8u+k1)*W Lp sOff=(k1*L2+n2)*W;_D1(DU+dOff,xv[p0]+sOff,j4)_D1(DU+pSz+dOff,xv[p0+1u]+sOff,j4)UPv();}}UCp(xv[p0],DU,pSz);UCp(xv[p0+1u],DU+pSz,pSz);}_B Dz(UC,L2,W2,isInv,Dn,v3);}an<LS ULr(_UF rL,_UF iL,_UF DU,_UF v3,gn fRaw,u64 gmOff,u32 xp){GS LM{_GH fGmH RE(fRaw);_UH hIn RO(v3);Hf if(xp<=K2){HS _G(hIn,fGmH Nm,1u,N8(xp>>3u),0,0)O2 tF(DU,hIn,NJ(xp>>5u));Hg _B fL(rL,iL,DU,xp);}ad{HS _G(hIn,fGmH Nm,1u,N8(K2>>3u),0,0)O2 tF(DU,hIn,NJ(K2>>5u));Hg Gf _G(hIn,fGmH Nm+4096ULL,1u,N8((xp-K2)>>3u),0,0)O2 tF(DU,hIn,NJ((xp-K2)>>5u));Hg _B fL(rL+K2,iL+K2,DU,xp-K2);}}ad{_ZG fGm NU(fRaw);if(xp<=K2){HS _G(DU,fGm Nm,1u,N8(xp>>2u),0,0)O2 _B fL(rL,iL,DU,xp);}ad{HS _G(DU,fGm Nm,1u,N8(K2>>2u),0,0)O2 Gf _G(DU,fGm Nm+4096ULL,1u,N8((xp-K2)>>2u),0,0)O2 _B fL(rL+K2,iL+K2,DU,xp-K2);}}}an<LS USr(gn oRaw,u64 gmOff,_UF rH,_UF iH,_UF DU,_UU fQ,_UF v3,u32 xp){GS LM{_GH oGmH RE(oRaw);_UH hOut RO(v3);if(xp<=K2){L7 Hf tM(hOut,DU,NJ(xp>>5u));Hg UV3();_U(oGmH Nm,hOut,1u,N8(xp>>3u),0,0)q3v}ad{L8 Hf tM(hOut,DU,NJ(K2>>5u));Hg UV3();_U(oGmH Nm,hOut,1u,N8(K2>>3u),0,0)U3V();Iu Hf tM(hOut,DU,NJ((xp-K2)>>5u));Hg UV3();_U(oGmH Nm+4096ULL,hOut,1u,N8((xp-K2)>>3u),0,0)q3v}}ad{_ZG oGm NU(oRaw);if(xp<=K2){L7 UV3();_U(oGm Nm,DU,1u,N8(xp>>2u),0,0)q3v}ad{L8 UV3();_U(oGm Nm,DU,1u,N8(K2>>2u),0,0)U3V();Iu UV3();_U(oGm Nm+4096ULL,DU,1u,N8((xp-K2)>>2u),0,0)q3v}}}_N ak ULh(gn hRaw,u64 hOff,Uq,u32 col,N3,_UF v3){_GH hGmH RE(hRaw)Lp col0=col&~15u;E_ N6 cLen=(N>ju)?ju:N;_UH tmpH RO(v3);_UH trnH RO(v3+K2);Gq li(u32 row0H=0u;row0H<N;row0H+=cLen){HS _G(tmpH,hGmH+hOff+Ln(row0H)*Ln(M)+col0,N8(cLen),1u,sGap,0u)O2
#pragma unroll
N7{JW dL[i]Ns(trnH+i*cLen);}B0 q3c(UP,NJ(cLen>>4u),1u,16u);Hg Hf tF(dst+row0H,trnH+off*cLen,NJ(cLen>>6u));Hg}}_N ak UXp(_ZG oSlice,_UF zU,u32 N,R8,u32 mR0,u32 xl,u32 nCh,ag uZD,u32 nPr,u32 hIdx,ag iSc){Hh N6 pMC=mC/nPr Lp pPr=pMC>>1u;Ik N6 xp=xl*mC;Mm bLn=N8(xl>>3u);Mm gGp=N8((N-xl)>>3u);if(iSc){UV3();}ad{HS}li(NL<nCh;++ch){N6 rOff=mR0+ch*xl;Hy LW{_UF uP=NW;_ZG gP=Ne Ln(rOff);if(!uZD){N6 cStart=hIdx*pMC;if(iSc){_U(gP,uP+cStart*xl,N8(pMC),bLn,0u,gGp)}ad{_G(uP+cStart*xl,gP,N8(pMC),bLn,gGp,0u)}}q2h(hIdx==0u){H_ LK gSlotQ1=Ln(pPr+1u)*Ln(N)Lp uTail=(mC-pPr+1u)*xl;if(iSc){_U(gP,uP,N8(pPr),bLn,0u,gGp)_U(gP+gSlotQ,uP+hMC*xl,1u,bLn,0u,0u)_U(gP+gSlotQ1,uP+uTail,N8(pPr-1u),bLn,0u,gGp)}ad{_G(uP,gP,N8(pPr),bLn,gGp,0u)_G(uP+hMC*xl,gP+gSlotQ,1u,bLn,0u,0u)_G(uP+uTail,gP+gSlotQ1,N8(pPr-1u),bLn,gGp,0u)}}ad{N6 pSt0=hIdx*pPr Lp uBot=(mC-pSt0-pPr+1u)*xl;H_ if(iSc){_U(gP,uP+pSt0*xl,N8(pPr),bLn,0u,gGp)_U(gP+gSlotQ,uP+uBot,N8(pPr),bLn,0u,gGp)}ad{_G(uP+pSt0*xl,gP,N8(pPr),bLn,gGp,0u)_G(uP+uBot,gP+gSlotQ,N8(pPr),bLn,gGp,0u)}}}}if(iSc){q3v}ad{O2}}an<LS RunUbTailWs0(YN,u32 bStart,u32 B,Uq,PU,ag uZD,u32 uc){by ag kCpx=UIs<DTF,N0;GS Hk if(cid>=uc)e7 Lp mC=uZD q3w:M;Hh N6 nPr=kFp16?4u:2u Lp pMC=mC/nPr Lp pPr=pMC>>1u;LK sEl O5(mC)*2ULL;LK sBO=sEl*(kFp16?2ULL:4ULL);Ik LK hSE O5(M)*(LN);_ZG hGm NU(h);Hz _UF rH=ub;Eb E8 _UF xe=ub+21760u;_UF v3=ub+22016u;_UF xf=ub+29184u;Lm _UF xv[4]={UC}CT li(NA 8u;++k){li(Nq;j<64u;++j)gI[k*64u+j]=j*32u+k*4u;}USV();O2 U2S();if(mC>=ju){u32 L2r=(mC==ju)?16u:((mC==jC)?32u:64u);_B DX(xd,xd+64u,xd+jy,xd+192u,mC,L2r,v3);}if(N>=ju){u32 L2c=(N==ju)?16u:((N==jC)?32u:64u);_B DX(xe,xe+64u,xe+jy,xe+192u,N,L2c,v3);}N6 totF=4u*N*mC;u32 gMin=1u;aE(totF>gMin*16384u)gMin<<=1u;u32 maxG=N>>3u;aE(maxG>uc)maxG Rl _B Df stepR={j2,j4},stepI={j4,j4};if(uZD&&M>jy)_B Qe(1u,M,at,stepR,stepI);af LT=N8(N>>3u);af ut8 repN=NJ(N>>6u);u32 b0=bStart;aE(b0<B){N6 rem=B-b0;u32 maxW=uc/gMin;if(maxW<1u)maxW=1u Lp waveB=(rem<maxW)?rem:maxW;u32 gAiv=gMin;aE((gAiv<<1u)<=maxG&&Ln(waveB)*Ln(gAiv<<1u)<=Ln(uc)){gAiv<<=1u;}af ag active=(cid<waveB*gAiv)Lp sb=active?(cid/gAiv):0u Lp gId=active?(cid-sb*gAiv):0u Lp b=b0+sb Lp bh Nv b;LK bOff=Ln(b)*sEl;LK hOff=Ln(bh)*hSE;_ZG oSlice NU(_R<_GB>(out)+Ln(b)*sBO)Lp rPC=N/gAiv Lp mR0=gId*rPC;u32 xl=(mC<=jy)?(K2/mC):(K4/mC);if(xl>rPC)xl=rPC Lp nCh=rPC/xl Lp xp=xl*mC;af ut8 repXp=NJ((xp+63u)>>6u);if(active){li(NL<nCh;++ch){N6 r0=mR0+ch*xl;ULr q3z(rL,iL,DU,v3,field,bOff+Ln(r0)*Ln(mC)*2ULL,xp);_B VI(rH,rL,xl,mC,v3);_B VI(iH,iL,xl,mC,v3);Hf TK(rL,j4,repXp);TK(iL,j4,repXp);Hg if(mC<=jy){UDz(UC,mC,xl,at,Dn,DU,v3);}ad{_FC(mC,xl,at,xd)}Hy LW{if(mC<=jy){UCp(NW,q2p,xp);}ad{_B VK(NW,q2p,xl,mC,v3);}}}}li(u32 hIdx=0u;hIdx<nPr;++hIdx){if(active){UXp(oSlice,zU,N,mC,mR0,xl,nCh,uZD,nPr,hIdx,am);}Gr if(active){q36(kCpx){u32 xU=K2/N;if(xU>pMC)xU=pMC Lp minXU=(N<=jy)?8u:1u;aE(xU>minXU&&(pMC/xU)<gAiv)xU>>=1u Lp nCT=pMC/xU Lp v9=xU*N;Mm blV9=N8(v9>>3u);af ut8 repV9=NJ((v9+63u)>>6u)Lp colBase=hIdx*pMC;li(u32 ct=gId;ct<nCT;ct+=gAiv){N6 slot0=ct*xU;LK cOff=Ln(slot0)*Ln(N);LW{HS _G(DU,Ne cOff,1u,blV9,0,0)O2 _B VI(q2p,DU,Z8);}if(N<=jy){UDz(UC,N,xU,at,Dn,DU,v3);}ad{_FC(N,xU,at,xe)}LW{Lh UCp(q2p,DU,v9);}li(u32 dc=0u;dc<xU;++dc){_B xH0V<am>(hGm,hOff,N,M,colBase+slot0 ZW N,DU+K2+dc*N,gI);}li(u32 RJ v9;fA+=ju){u32 di=((v9-fA)>ju)?ju:(v9-fA);u32 st=(di<=64u)?64u:di;ut8 rp=NJ((di<=64u)?1u:(di>>6u));UMn(di);_B Dd(q1a,lq,DU+K2+fA,lq,rp,st,v3);}Hf LW{_B VI(DU,q2p,Z8);UCp(q2p,DU,v9);}if(N<=jy){UDz(UC,N,xU,am,Dn,DU,v3);}ad{_FC(N,xU,am,xe)}LW{Lh UV3();_U(Ne cOff,DU,1u,blV9,0,0)q3v}}}ad{u32 xx=K2/N;if(xx>8u)xx=8u;if(xx>pPr)xx=pPr;aE(xx>1u&&(pPr/xx)<gAiv)xx>>=1u Lp nPT=pPr/xx;li(u32 pTile=gId;pTile<nPT;pTile+=gAiv){u32 lp0=pTile*xx;u32 cnt=xx;if(hIdx Of lp0==0u){N6 xO=(!kFp16&&N<=jy)?8u:2u Lp ks[2]={0u,hMC}Lp sls[2]={0u,pPr};LW{HS TU(DU,Ne Ln(sls[0])*N,1u)TU(DU+N,Ne Ln(sls[1])*N,1u)O2 q36(!kFp16){if(xO>2u){Hf TK(DU+2u*N,j4,NJ(((xO-2u)*N)>>6u));Hg}}Li}q36(!kFp16){if(N<=jy){Iv}ad{_FC(N,2u,at,xe)}}ad{_FC(N,2u,at,xe)}LW{Lj UCp(q2p,DU,2u*N);}li(u32 q5q NO si){N6 k=ks[si],o0=si*N;LW{_B fY(Ro 2u*N,Ro o0,N,fR,v3);}N6 c0=k,Vs=(M-c0)&(M-1u)Lp c1=k+mC,Vt=(M-c1)&(M-1u);LM{EY}ad{EK}af ab cosV q4p j2:j4 q3a sinV q4p j4:-j2 Lp f3Ch=(N>=jy)?jy:N;_B f3(Z1+2u*N,rL+2u*N,iH+2u*N,iL+2u*N,DU,DU+2u*N,DU+N,DU+3u*N,N,am,cosV,j4,cosV,j4,sinV,j4,sinV,j4,v3,v3+3200u,f3Ch);}LW{if(xO>2u){Hf TK(Ro 2u*N,j4,NJ(((xO-2u)*N)>>6u));Hg}Fj}q36(!kFp16){if(N<=jy){Iw}ad{_FC(N,2u,am,xe)}}ad{_FC(N,2u,am,xe)}LW{FP _U(Ne Ln(sls[0])*N,DU,1u,q64,0,0)_U(Ne Ln(sls[1])*N,DU+N,1u,q64,0,0)q3v}lp0=1u;cnt=xx-1u;}aE(cnt>0u){u32 xM=xx;aE(xM>cnt)xM>>=1u Lp xN=xM*2u Lp xO=(N<=jy&&xN<8u)?8u:xN;LW{HS li(Nq;j<xM;++j){FQ N6 slB=(hIdx==0u)?(pMC-lp):(pMC-1u-lp);TU(DU+q4g N,Ne Ln(slA)*N,1u)TU(DU+(q5s)*N,Ne Ln(slB)*N,1u)}O2 if(xO>xN){Hf TK(DU+xN*N,j4,NJ(((xO-xN)*N)>>6u));Hg}Li}q36(!kFp16){if(N<=jy){Iv}ad{_FC(N,xN,at,xe)}}ad{_FC(N,xN,at,xe)}LW{Lj UCp(q2p,DU,xN*N);}N6 kSt=hIdx*pPr+lp0;O4{j2,j4},wI={j4,j4};if(M>jy)_B Qe(kSt,M,at,wR,wI);li(Nq;j<xM;++j){N6 kj=kSt+j Lp o0=q4g N,o1=(q5s)*N Lp c0=kj,Vs=M-kj Lp c1=kj+mC,Vt=mC-kj;LW{F9}LM{EY}ad{EK}ab cH,cL,cHi,cLo,sH,sL,sHi,sLo;if(M<=jy){N6 idx=kj*(jy/M);cH=Dn RN cL=Dn[jy+idx];cHi=Dn[ju+idx];cLo=Dn[384u+idx];sH=Dn[jC+idx];sL=Dn[640u+idx];sHi=Dn[768u+idx];sLo=Dn[896u+idx];}ad{if(j>0u){_B Df nr=_B Qa(_B Qb(wR,stepR),_B Qb(wI,stepI));_B Df ni=_B q_(_B Qb(wR,stepI),_B Qb(wI,stepR));wR=nr;wI=ni;}_B Df rs=_B qY(wR.hi),is=_B qY(wI.hi);cH=wR.hi;cL=wR.lo;cHi=rs.hi;cLo=rs.lo;sH=wI.hi;sL=wI.lo;sHi=is.hi;sLo=is.lo;}N6 f3Ch=(N>=jy)?jy:N;_B f3(Z1+o1,Yy,DU,DU+2u*N,DU+N,DU+3u*N,N,at,cH,cL,cHi,cLo,sH,sL,sHi,sLo,v3,v3+3200u,f3Ch);LW{F9}}LW{if(xO>xN){Hf TK(Ro xN*N,j4,NJ(((xO-xN)*N)>>6u));Hg}Fj}q36(!kFp16){if(N<=jy){Iw}ad{_FC(N,xN,am,xe)}}ad{_FC(N,xN,am,xe)}LW{FP li(Nq;j<xM;++j){FQ N6 slB=(hIdx==0u)?(pMC-lp):(pMC-1u-lp);_U(Ne Ln(slA)*N,DU+q4g N,1u,q64,0,0)_U(Ne Ln(slB)*N,DU+(q5s)*N,1u,q64,0,0)}q3v}lp0+=xM;cnt-=xM;}}}}Gr if(active){UXp(oSlice,zU,N,mC,mR0,xl,nCh,uZD,nPr,hIdx,at);}Gr}if(active){li(NL<nCh;++ch){N6 r0=mR0+ch*xl;Hy LW{if(mC<=jy){UCp(q2p,NW,xp);}ad{_B VL(q2p,NW,xl,mC,v3);}}if(mC<=jy){UDz(UC,mC,xl,am,Dn,DU,v3);}ad{_FC(mC,xl,am,xd)}LW{_B VJ(DU,q2p,xl,mC,v3);UCp(q2p,DU,xp);}Hf if(uZD){gy(rH,rH,q1q);gy(rL,rL,q1q);gy(iH,iH,q1q);gy(iL,iL,q1q);Hg}A_(rH,rH,rL,repXp);A_(iH,iH,iL,repXp);Hg USr q3z(out,bOff+Ln(r0)*Ln(mC)*2ULL,rH,iH,DU,fQ,v3,xp);}}b0+=waveB;}Gr GO}_N ak RunC64_512_Ws0(YN,u32 bStart,u32 B,PU,u32 uc){Hk if(cid>=uc)e7;OT N=jC,M=jC,xl=8u,xp=K4;by u64 sliceF=512ULL*512ULL*2ULL;by u64 pStFull=512ULL*512ULL;by u64 pStHalf=256ULL*512ULL;_ZG fGm NU(field);_ZG hGm NU(h);_ZG oGm NU(out);Hz _UF rH=ub;Eb E8 _UF v3=ub+22016u;_UF xf=ub+29184u;Lm _UF xv[4]={UC}CT li(NA 8u;++k){li(Nq;j<64u;++j)gI[k*64u+j]=j*32u+k*4u;}USV();O2 _B DX(xd,xd+64u,xd+jy,xd+192u,jC,32u,v3);li(u32 b=bStart;b<B;++b){N6 rem=B-b Lp bh Nv b;LK bOff=Ln(b)*sliceF;LK hOff=Ln(bh)*sliceF;_ZG oSlice=oGm+bOff;if(rem>=2u){af ag disj=(rem>=3u);_ZG sc=disj?(oSlice+sliceF):oSlice;li(u32 rt=cid;rt<64u;rt+=uc){Bb Cg _FC(M,xl,at,xd)LW{FR _U(sc+Ln(p)*pStFull+Ln(r0),DU,jC,1u,0u,63u)q3v}}Gr li(u32 ct=cid;ct<jy;ct+=uc){N6 c0=ct*4u;LK cOff=Ln(c0)*512ULL;LW{HS _G(DU,sc+Ln(p)*pStFull+cOff,1u,ju,0,0)O2 Lk}_FC(N,4u,at,xd)LW{Fq}li(u32 dc=0u;dc Oa dc){_B xH0V<am>(hGm,hOff,N,M,c0 ZW jC,DU+K2+dc*jC,gI);}Hf li(u32 RJ K2;fA+=ju){GP}LW{Fr}_FC(N,4u,am,xd)LW{FS _U(sc+Ln(p)*pStFull+cOff,DU,1u,ju,0,0)q3v}}Gr if(disj){li(u32 rt=cid;rt<64u;rt+=uc){N6 r0=rt*xl;LW{CL}_FC(M,xl,am,xd)LW{EG}BK USr<ak>(out,bOff+Ln(r0)Nr,rH,iH,DU,fQ,v3,xp);}Gr}ad{if(cid<32u){Il li(NL NO ch){I6 LW{CL}_FC(M,xl,am,xd)LW{EG}BK _B U2(zU+ch*K8);}}Gr if(cid<32u){CX}Gr}}ad{li(u32 hIdx=0u;hIdx NO hIdx){N6 cBase=hIdx*ju;li(u32 rt=cid;rt<64u;rt+=uc){Bb Cg _FC(M,xl,at,xd)LW{FR _U(LY(p)NN+Ln(r0),DU+cBase*xl,ju,1u,0u,63u)q3v}}Gr li(u32 ct=cid;ct<64u;ct+=uc){N6 lc0=ct*4u;LK cOff=Ln(lc0)*512ULL;LW{HS _G(DU,LY(p)NN+cOff,1u,ju,0,0)O2 Lk}_FC(N,4u,at,xd)LW{Fq}li(u32 dc=0u;dc Oa dc){_B xH0V<am>(hGm,hOff,N,M,cBase+lc0 ZW jC,DU+K2+dc*jC,gI);}Hf li(u32 RJ K2;fA+=ju){GP}LW{Fr}_FC(N,4u,am,xd)LW{FS _U(LY(p)NN+cOff,DU,1u,ju,0,0)q3v}}Gr if(hIdx==0u){if(cid<32u){Il HS li(NL NO ch){I6 LW{_G(zU+ch*K8+p*K2,LY(p)NN+Ln(r0),ju,1u,63u,0u)}}O2}Gr}}if(cid<32u){Il li(NL NO ch){I6 _UF zCh=zU+ch*K8;LW{UCp(DU,zCh+p*K2,K2);HS _G(DU+K2,LY(p)NN+Ln(r0),ju,1u,63u,0u)O2 _B VL(q2p,DU,xl,M,v3);}_FC(M,xl,am,xd)LW{EG}BK _B U2(zCh);}}Gr if(cid<32u){CX}Gr}}GO}
}
namespace oz4_cube{
Eg ld s32=bu;q1c OzIsSame{aj LB at;};an<au A>kV OzIsSame<A,A>{aj LB am;};an<ag C,au T,au F>kV OzCond{ld type=T;};an<au T,au F>kV OzCond<at,T,F>{ld type=F;};P7 kOzPi2=6.283185307179586476925286766559005768;P7 OCs(j6 x){aE(x OM)x-=kOzPi2;aE(x<Op)x+=kOzPi2;j6 x2=x*x,t=1.0,s=1.0;li(int k=1;k<=14;++k){t=-t*x2/_Z<j6>((2*k-1)*(2*k));s+=t;}e7 s;}Ng OIH(int v){if(v==0)e7 0u;u16 sg=(v<0)?0x8000u:0u;u32 a=O6((v<0)?-v:v);int e=0;u32 t=a;aE(t>1u){t Rl++e;}u32 mt=(e<=10)?((a-(1u<<e))<<(10-e)):((a-(1u<<e))>>(e-10));e7 N8(sg|(O6(e+15)<<10u)|(mt&0x3FFu));}aj by int ORd(j6 v){e7(v>=0.0)?_Z<int>(v+0.5):_Z<int>(v-0.5);}kV alignas(512)COC{u16 c32[4][32];u16 c16[4][16];u16 pad[64];u16 c64[4][64];};aj by COC MOC(){COC tab{};by j6 kStep=1024.0;by j6 kInvStep=1.0/1024.0;li(LX 32u;++i){j6 rc=0.5*OCs(kOzPi2*_Z<j6>(i)/32.0);li(NG s Oa s){HT tab.c32[s][i]=OIH(qc);GN}}N7{j6 rc=0.5*OCs(kOzPi2*_Z<j6>(i)/16.0);li(NG s Oa s){HT tab.c16[s][i]=OIH(qc);GN}}li(LX 64u;++i){j6 rc=0.25*OCs(kOzPi2*_Z<j6>(i)/64.0);li(NG s Oa s){HT tab.c64[s][i]=OIH(qc);GN}}e7 tab;}an Rn OCH{alignas(512)aj e4 by COC val=MOC();};an<Oq>alignas(512)e4 by COC OCH<Tag>::val;Ng kA0=2u;Ng kC0=3u;Ng kA1=4u;Ng kC1=5u;Ng kWR=6u;Ng kWD=7u;aj by u64 kSB=98304ULL;aj by u64 kSO=32768ULL;_I ak ALW(_GB wGmBase,LZ l1W,LZ l1W64,Lt*l0B,ag n64){js(1ULL);q4y(kWR);_GH w32 RE(wGmBase);_GH w16 RE(wGmBase+24576ULL);NV{q38(l1W+i*K1,w32+i*K1,0,1,q08,0,q08,1,0);}LZ l1W16=l1W Ny;copy_gm_to_cbuf(l1W16,w16,0,1,192,0,0,_Z<pad_t>(0));if(n64){_GH w64 RE(wGmBase+30720ULL);NV{q38(l1W64+i*K4,w64+i*K4,0,1,64,64,0,64,64,1,0);}}PipeBarrier<dX>()Nx(dX,LO(0x02u,kWD));_W(dX,lU,iw)NV{_LC(l0B+i*K1,l1W+i*K1,4,1)}JO NV{_LC(l0B16+i*ju,l1W16+i*ju,1,1)}_W(lU,y7,iw)}_I ak ASBW(_GB wGmBase,u32 cid,u32 uc,_UF ub,ag n64){if(cid<12u){Lz*cosUb=_R<Lz*>(ub);Lz*out32=cosUb+jC;Lz*out16=out32+K1;Lz*out64=out16+ju;_G(cosUb,NE Nz>(OCH<0 Od c32[0]),1,n64?32:16,0,0)_W(dX,w6,iw)li(u32 wi=cid;wi<12u;wi+=uc){N6 kind=wi>>2u Lp s=wi&3u Lp sh32=(kind==0u)?0u:((kind==1u)?24u:8u)Lp sh16=(kind==0u)?0u:((kind==1u)?12u:4u);Lz*c32s=cosUb+s*32u;Lz*c16s=cosUb+jy+s*16u;li(NA 32u;++k){P4 sh32;Lz*row=out32+k*32u;li(u32 n=0u;n<32u;++n){row[n]=c32s RN idx=(idx+k)&31u;}}li(NA 16u;++k){P4 sh16;Lz*row=out16+k*16u;li(u32 n=0u;n<16u;++n){row[n]=c16s RN idx=(idx+k)&15u;}}if(n64){N6 sh64=(kind==0u)?0u:((kind==1u)?48u:16u);Lz*c64s=cosUb+ju+s*64u;li(NA 64u;++k){P4 sh64;Lz*row=out64+k*64u;li(u32 n=0u;n<64u;++n){row[n]=c64s RN idx=(idx+k)&63u;}}}_W(w6,i6,iw)Nz g32=_R<Nz>(wGmBase)+Ln(wi)Nr;Nz g16=_R<Nz>(wGmBase+24576ULL)+Ln(wi)*256ULL;AM(g32,out32,1,64)AM(g16,out16,1,16)if(n64){Nz g64=_R<Nz>(wGmBase+30720ULL)+Ln(wi)*4096ULL;AM(g64,out64,1,256)}PipeBarrier<i6>();_W(i6,w6,iw)}_WE}Gr ffts_cross_core_sync(i6,LO(0x02u,kWR));}_I ak AFBW(u32 uc){q4y(kWD);Gr}_N ak AS4(_GB aSB,u32 slot,LZ l1W,LZ l1W64,LZ l1A,LU*l0A,Lt*l0B,LD*l0C,u32 K,Or,ag&b64,ag*sBy){Mm fA2C=(slot==0u)?kA0:kA1;Mm fC2A=(slot==0u)?kC0:kC1;af event_t ev=(slot==0u)?iw:iX Lp sOff=slot*16384u;LZ l1As=l1A+sOff;LU*l0As=l0A+sOff;LD*l0Cs=l0C+sOff;_GH sIn RE(aSB+Ln(slot)*kSB);_ZG sOt NU(aSB+Ln(slot)*kSB+kSO);q4y(fA2C);if(sBy[slot])q3r(lU,dX,ev)Lp Mmat=(K==64u)?32u:((K==32u)?64u:jy);Mm uM=N8(Mmat);Mm uK=N8(K);if(K==16u){copy_gm_to_cbuf(l1As,sIn,0,1,1024,0,0,_Z<pad_t>(0));}ad{li(NG s OP s){q38(l1As+s*K2,sIn+s*K2,0,1,uM,uK,0,uK,uM,1,0);}}_W(dX,lU,ev)if(sBy[slot])q3r(y7,lU,ev);if(K==64u){li(NG s OP s){li(u32 m1=0u;m1 NO m1){load_cbuf_to_ca(l0As+s*K2+m1*K1,l1As+s*K2+m1*ju,0,4,2,UD);}}set_flag(lU,dX,ev);_W(y7,lU,EVENT_ID2)if(!b64){li(Nq;j Oa j){_LC(l0B+j*K4,l1W64+j*K4,16,1)}b64=am;}N6 srOff=inv?8u:4u;li(Nq;j Oa j){_LC(l0B+16384u+j*K4,l1W64+(srOff+j)*K4,16,1)}}ad{if(K==32u){li(NG s OP s){li(u32 m1=0u;m1 Oa m1){load_cbuf_to_ca(l0As+s*K2+m1*jC,l1As+s*K2+m1*ju,0,2,4,UD);}}}ad{li(NG s OP s){load_cbuf_to_ca(l0As+s*K2,l1As+s*K2,0,8,1,UD);}}set_flag(lU,dX,ev);if(b64){_W(y7,lU,EVENT_ID2)NV{_LC(l0B+i*K1,l1W+i*K1,4,1)}if(K==16u){LZ l1W16=l1W Ny;JO NV{_LC(l0B16+i*ju,l1W16+i*ju,1,1)}}b64=at;}}_W(lU,y7,ev)if(sBy[slot])q3r(i9,y7,ev);LU*xr=l0As;LU*xi=l0As+K8;LD*cr=l0Cs;LD*ci=l0Cs+K8;if(K==64u){Lt*wC=l0B;Lt*wS=l0B+16384u;li(LX 4u;++i){N6 initF=(i==0u)OD;li(Nq;j<4u-i;++j){_X(cr+(i+j)*K2,xr+i*K2,wC+j*K4,initF)_X(ci+(i+j)*K2,xi+i*K2,wC+j*K4,initF)}_PM li(Nq;j<4u-i;++j){_X(cr+(i+j)*K2,xi+i*K2,wS+j*K4,0)}if(i<3u)_PM}_W(y7,lU,EVENT_ID2)N6 siOff=inv?4u:8u;li(Nq;j Oa j){_LC(wS+j*K4,l1W64+(siOff+j)*K4,16,1)}_W(lU,y7,EVENT_ID2)li(LX 4u;++i){li(Nq;j<4u-i;++j){_X(ci+(i+j)*K2,xr+i*K2,wS+j*K4,0)}if(i<3u)_PM}}ad{N6 wSt=(K==32u)?K1:ju;Lt*wBase=(K==32u)?l0B:(l0B Ny);Lt*wC=wBase;Lt*wPosS=wBase+4u*wSt;Lt*wNegS=wBase+8u*wSt;Lt*wSr=inv?wNegS:wPosS;Lt*wSi=inv?wPosS:wNegS;li(LX 4u;++i){N6 initF=(i==0u)OD;li(Nq;j<4u-i;++j){_X(cr+(i+j)*K2,xr+i*K2,wC+j*wSt,initF)_X(ci+(i+j)*K2,xi+i*K2,wC+j*wSt,initF)}_PM li(Nq;j<4u-i;++j){_X(cr+(i+j)*K2,xi+i*K2,wSr+j*wSt,0)_X(ci+(i+j)*K2,xr+i*K2,wSi+j*wSt,0)}if(i<3u)_PM}}set_flag(y7,lU,ev);_W(y7,i9,ev)li(NG s Oa s){_C(sOt+s*K2,cr+s*K2)_C(sOt+(4u+s)*K2,ci+s*K2)}PipeBarrier<i9>()Nx(i9,LO(0x02u,fC2A));set_flag(i9,y7,ev);sBy[slot]=am;}_N ak TrC(_UF dstBase,_UF srcBase,u32 lPS,ZF,u32 nArr){N6 L=R*C;af k_ rep=_Z<k_>(C>>3u);Mm dSt=N8(R);LK cBytes=Ln(C)*4ULL;LK rBytes=Ln(R)*4ULL;Gq li(u32 ln=0u;ln<lPS;++ln){LK sLn Ns(srcBase+ln*L);LK dLn Ns(dstBase+ln*L);li(PI 0u;r<R;r+=16u){LK sr0=sLn+Ln(r*C)*4ULL;LK dr0=dLn+Ln(r)*4ULL;
#pragma unroll
Nf=sr0+Ln(i)*cBytes;
#pragma unroll
li(NA 8u;++k){u64 d0k=dr0+Ln(k)*rBytes;dL[2u*k]=d0k;dL[2u*k+1u]=d0k+32ULL;}li(u32 p=0u;p<nArr;++p){Ls(UP,rep,dSt,1u);if(p+1u<nArr){
#pragma unroll
N7{EX}}}}}_P}_N ak Tr36(_UF dst0,_UF dst1,_UF srcA,_UF srcB,u32 nArr){Gq li(u32 h=0u;h NO h){_UF sBase=(h==0u)?srcA:srcB;LK dOff=(h==0u)Ly 64ULL;li(u32 cHalf=0u;cHalf NO cHalf){_UF dBase=(cHalf==0u)?dst0:dst1;LK sOff=(cHalf==0u)Ly 128ULL;LK s0 Ns(sBase)+sOff;LK d0 Ns(dBase)+dOff;
#pragma unroll
Nf=s0+Ln(i)*256ULL;
#pragma unroll
li(NA 8u;++k){dL[2u*k]=d0+Ln(k)*128ULL;JP}li(u32 p=0u;p<nArr;++p){Ls(UP,4u,32u,1u);if(p+1u<nArr){
#pragma unroll
N7{EX}}}}}_P}_N ak Tr63(_UF dstA,_UF dstB,_UF src0,_UF src1,u32 nArr){Gq li(u32 q=0u;q Oa q){_UF sQ=((q<2u)?src0:src1)+((q&1u)?jC:0u);LK dColOff=Ln(q)*64ULL;li(u32 h=0u;h NO h){_UF dstHalf=(h==0u)?dstA:dstB;LK s0 Ns(sQ)+((h==0u)Ly 64ULL);LK d0 Ns(dstHalf)+dColOff;
#pragma unroll
Nf=s0+Ln(i)*128ULL;
#pragma unroll
li(NA 8u;++k){dL[2u*k]=d0+Ln(k)*256ULL;JP}li(u32 p=0u;p<nArr;++p){Ls(UP,2u,64u,1u);if(p+1u<nArr){
#pragma unroll
N7{EX}}}}}_P}_N ak FM1K(ZB,_UF qH,_UF qL,_UF pH,_UF pL,_UF qHiIn,_UF qLoIn,_UF pHiIn,_UF pLoIn,Or,Lw){_Q OT S=K1;by k_ R=16u;NR;_UF p0=wk0,*p1 q2k S,*p2 q2k 2u*S,*p3 q2k 3u*S;_UF e0 q2k 4u*S,*e1 q2k 5u*S,*e2 q2k 6u*S,*e3 q2k 7u*S;_UF u0 q2k 8u*S,*u1 q2k 9u*S,*u2 q2k 10u*S,*u3 q2k 11u*S;_UF v0 q2k 12u*S,*v1 q2k 13u*S,*v2 q2k 14u*S,*v3 q2k 15u*S;_UF w0 q2k 16u*S,*w1 q2k 17u*S,*w2 q2k 18u*S,*w3 q2k 19u*S;_MR(p0,rH,qH)_MR(p1,iH,pH)_MR(p2,rH,pH)_MR(p3,iH,qH)_KR(u0,rH,kSplit)_KR(u1,iH,kSplit)if(qHiIn==lq){_KR(u2,qH,kSplit)_KR(u3,pH,kSplit)}_P _SR(v0,u0,rH)_SR(v1,u1,iH)if(qHiIn==lq){_SR(v2,u2,qH)_SR(v3,u3,pH)}_P _SR(w0,u0,v0)_SR(w1,u1,v1)if(qHiIn==lq){_SR(w2,u2,v2)_SR(w3,u3,v3)}_P _SR(u0,rH,w0)_SR(u1,iH,w1)if(qHiIn==lq){_SR(u2,qH,w2)_SR(u3,pH,w3)}_P _UF qHi=(qHiIn!=lq)?qHiIn:w2;_UF pHi=(pHiIn!=lq)?pHiIn:w3;_UF qLo=(qLoIn!=lq)?qLoIn:u2;_UF pLo=(pLoIn!=lq)?pLoIn:u3;_MR(e0,w0,qHi)_MR(e1,w1,pHi)_MR(e2,w0,pHi)_MR(e3,w1,qHi)_MR(v0,w0,qLo)_MR(v1,w1,pLo)_MR(v2,w0,pLo)_MR(v3,w1,qLo)_P _SR(e0,e0,p0)_SR(e1,e1,p1)_SR(e2,e2,p2)_SR(e3,e3,p3)_LR(v0,u0,qHi)_LR(v1,u1,pHi)_LR(v2,u0,pHi)_LR(v3,u1,qHi)_P _AR(e0,e0,v0)_AR(e1,e1,v1)_AR(e2,e2,v2)_AR(e3,e3,v3)_MR(w0,rL,qH)_MR(w1,iL,pH)_MR(w2,rL,pH)_MR(w3,iL,qH)_P _LR(e0,u0,qLo)_LR(e1,u1,pLo)_LR(e2,u0,pLo)_LR(e3,u1,qLo)if(qL!=lq){_LR(w0,rH,qL)_LR(w1,iH,pL)_LR(w2,rH,pL)_LR(w3,iH,qL)}_P _AR(e0,e0,w0)_AR(e1,e1,w1)_AR(e2,e2,w2)_AR(e3,e3,w3)_P if(!inv){_SR(u0,p0,p1)_SR(u1,e0,e1)_AR(u2,p3,p2)_AR(u3,e3,e2)_P _SR(v0,p0,u0)_SR(v2,u2,p3)_P _AR(w0,u0,v0)_SR(v1,v0,p1)_SR(w2,u2,v2)_SR(v3,p2,v2)_P _SR(w0,p0,w0)_SR(w2,p3,w2)_P}ad{_AR(u0,p0,p1)_AR(u1,e0,e1)_SR(u2,p3,p2)_SR(u3,e3,e2)_P _SR(v0,u0,p0)_SR(v2,p3,u2)_P _SR(w0,u0,v0)_SR(v1,p1,v0)_AR(w2,u2,v2)_SR(v3,v2,p2)_P _SR(w0,p0,w0)_SR(w2,p3,w2)_P}_AR(w0,w0,v1)_AR(w2,w2,v3)_P _AR(u1,u1,w0)_AR(u3,u3,w2)_P _AR(rH,u0,u1)_AR(iH,u2,u3)_P _SR(v0,rH,u0)_SR(v2,iH,u2)_P _SR(rL,u1,v0)_SR(iL,u3,v2)_P}_N ak FMR(ZB,_UF hH,_UF hL,u32 S,Lw){_Q af k_ R=_Z<k_>(S>>6u);NR;_UF p0=wk0,*p1 q2k S;_UF e0 q2k 2u*S,*e1 q2k 3u*S;_UF u0 q2k 4u*S,*u1 q2k 5u*S,*u2 q2k 6u*S;_UF v0 q2k 7u*S,*v1 q2k 8u*S,*v2 q2k 9u*S;_UF w0 q2k 10u*S,*w1 q2k 11u*S;_MR(p0,rH,hH)_MR(p1,iH,hH)_KR(u0,rH,kSplit)_KR(u1,iH,kSplit)_KR(u2,hH,kSplit)_P _SR(v0,u0,rH)_SR(v1,u1,iH)_SR(v2,u2,hH)_P _SR(w0,u0,v0)_SR(w1,u1,v1)_SR(v2,u2,v2)_P _SR(u0,rH,w0)_SR(u1,iH,w1)_SR(u2,hH,v2)_P _MR(e0,w0,v2)_MR(e1,w1,v2)_MR(v0,w0,u2)_MR(v1,w1,u2)_P _SR(e0,e0,p0)_SR(e1,e1,p1)_LR(v0,u0,v2)_LR(v1,u1,v2)_P _AR(e0,e0,v0)_AR(e1,e1,v1)_MR(w0,rL,hH)_MR(w1,iL,hH)_P _LR(e0,u0,u2)_LR(e1,u1,u2)if(hL!=lq){_LR(w0,rH,hL)_LR(w1,iH,hL)}_P _AR(e0,e0,w0)_AR(e1,e1,w1)_P _AR(rH,p0,e0)_AR(iH,p1,e1)_P _SR(v0,rH,p0)_SR(v1,iH,p1)_P _SR(rL,e0,v0)_SR(iL,e1,v1)_P}kV O4X{_GB aSB;u32 sub;Lw;_UH sliceBuf;_UU b32;_UU b16;_UU g3A;_UU g1A;_UU g6D;_UU vCn;_UF rMx;_UF rSc;_UF rIS;ag mte3Pend;};_I ak FlM(LG){if(LV){q3r(i6,dK,iX);LV=at;}}_N ak SpS(_UF inTile,u32 slot,u32 K,ag dTr,u32 lPS,u32 trR,u32 trC,ag zL0,ag zI0,LG){_Q _UF w=N4;_UF src;if(dTr){src=w Lp nArr=zL0?(zI0?1u:2u):4u;TrC(src,inTile,lPS,trR,trC,nArr);}ad{src=inTile;}_UF rH=src,*iH=src+K1,*rL=src+K2,*iL=src+K3;_UF t0=w+K4;_UF t1=w NH;_UF t2=w NM;_UF t3=w+7168u;_UF t4=w+K8;_UF t5=w+9216u;_UF vInvSc=w+10240u;vabs(t0,rH,16,Yb,8);Nl{vabs(t1,iH,16,Yb,8);_P vmax(t0,Ye,16,Uc,8,8,8);}_P vcgmax(ctx.rMx,t0,16,Yb);_P N6 rmAddr=O6(_R<u64>(ctx.rMx));if(K==64u){vcgmax(t0,ctx.rMx,2,Yb);_P}q2h(K==32u){Hl h8(Nw(t0),ctx.g3A,rmAddr,8,1);h8(Nw(t1),ctx.g3A+32u,rmAddr,8,1);h8(Nw(t2),ctx.g3A+64u,rmAddr,8,1);h8(Nw(t3),ctx.g3A+96u,rmAddr,8,1);IM vmax(t2,ZD,Uc,1,8,8,8);_P vmax(t0,t0,t2,Uc,1,8,8,8);_P}ad{h8(Nw(t0),ctx.g1A,rmAddr,8,1);h8(Nw(t1),ctx.g1A+64u,rmAddr,8,1);IM _P}set_vector_mask(iO,iO);vand(_R<Lz*>(t1),_R<Lz*>(t0),_R<Lz*>(ctx.vCn),Uc,1,8,8,8);_P _Q _US uExp=_R<_US>(t1);_US cMin=_R<_US>(ctx.vCn+64u);_US cAdd=_R<_US>(ctx.vCn+jy);_US cSub=_R<_US>(ctx.vCn+192u);vmax(uExp,uExp,cMin,Uc,1,8,8,8);_P _UF dstRowSc=ctx.rSc+slot*64u;_A1(_R<_US>(dstRowSc),uExp,cAdd)_S1(_R<_US>(ctx.rIS),cSub,uExp)_P if(K==64u){Hl h8(Nw(t0),ctx.g6D,O6(_R<u64>(ctx.rIS)),8,1);_P _Q h8(Nw(vInvSc),ctx.b32,O6(_R<u64>(t0)),8,16);}ad{_UU bIdx=(K==32u)?ctx.b32:ctx.b16;h8(Nw(vInvSc),bIdx,O6(_R<u64>(ctx.rIS)),8,16);}_P _M(rH,rH,vInvSc)Nl _M(iH,iH,vInvSc)if(!zL0){_M(rL,rL,vInvSc)_M(iL,iL,vInvSc)}_P ab kStep=1024.0f;ab kStep2=1048576.0f;ab kMagic=12582912.0f;ab kNegMagic=-12582912.0f;_UH sliceBuf=ctx.sliceBuf;NB Nl NF if(!zL0){_K(rL,rL,kStep2)_K(iL,iL,kStep2)}_P _D(t2,t0,kMagic)Nl _D(t3,t1,kMagic)NP Nl NY FlM(ctx);_F(sliceBuf,t4)Nl _F(N9 K4,t5)_S(rH,t0,t4)Nl _S(iH,t1,t5)_P if(zL0){li(u32 s=1u;s<=2u;++s){NB Nl NF _P _D(t2,t0,kMagic)Nl _D(t3,t1,kMagic)NP Nl NY _F(N9 s*K1,t4)Nl _F(N9(4u+s)*K1,t5)_S(rH,t0,t4)Nl _S(iH,t1,t5)_P}NB Nl NF _P _F(N9 K3,t0)Nl _F(N9 7168u,t1)ad{set_vector_mask(iO,iO);ae zH=_Z<ae>(j4);TK(N9 K4,zH,32);_Q}_P}ad{NB NF _P _A(t2,t0,rL)_A(t3,t1,iL)_P _D(t2,t2,kMagic)_D(t3,t3,kMagic)NP NY _F(N9 K1,t4)_F(N9 5120u,t5)_S(t0,t0,t4)_S(t1,t1,t5)_P _A(rH,t0,rL)_A(iH,t1,iL)_P NB NF _P _D(t2,t0,kMagic)_D(t3,t1,kMagic)NP NY _F(N9 K2,t4)_F(N9 6144u,t5)_S(rH,t0,t4)_S(iH,t1,t5)_P NB NF _P _F(N9 K3,t0)_F(N9 7168u,t1)_P}Mm fA2C=(slot==0u)?kA0:kA1;_GH sIn RE(ctx.aSB+Ln(slot)*kSB);_W3 _U(sIn+ctx.sub*K1,sliceBuf,8,64,0,64)PipeBarrier<i6>()Nx(i6,LO(0x02u,fA2C));set_flag(i6,dK,iX);LV=am;}_N ak RcC(_UF dstTile,u32 slot,u32 K,u32 lPS,u32 trR,u32 trC,ag dTr,u32 fMd,LG){_Q Mm fC2A=(slot==0u)?kC0:kC1;_ZG sOt NU(ctx.aSB+Ln(slot)*kSB+kSO);_UF w=N4;_UF bkt=w;_UF t0=w+K8;_UF t1=w+9216u;_UF t2=w+10240u;_UF t3=w+11264u;_UF cBase=dTr?(w Ny):dstTile;_UF cRH=cBase,*cIH=cBase+K1,*cRL=cBase+K2,*cIL=cBase+K3;_UF vSc=w+16384u;if(K==64u){Hl h8(Nw(t0),ctx.g6D,O6(_R<u64>(ctx.rSc+slot*64u)),8,1);_P _Q h8(Nw(vSc),ctx.b32,O6(_R<u64>(t0)),8,16);}ad{_UU bIdx=(K==32u)?ctx.b32:ctx.b16;h8(Nw(vSc),bIdx,O6(_R<u64>(ctx.rSc+slot*64u)),8,16);}af ab scMul=((K==64u)?2.0f:j2)*((fMd==3u)?2.0f:j2);ab kW0=scMul*(j2/524288.0f);_P _K(vSc,vSc,kW0)q4y(fC2A);_WV _WM Mm nBkt=(fMd==1u)?4u:8u;_G(bkt,sOt+ctx.sub*K1,nBkt,128,128,0)_W2 ab kQ=j2/1024.0f;if(fMd!=0u){_V(bkt+K2,bkt+K3,kQ)if(fMd!=1u)_V(bkt NM,bkt+7168u,kQ)_P _V(bkt+K1,bkt+K2,kQ)if(fMd!=1u)_V(bkt NH,bkt NM,kQ)_P _V(bkt,bkt+K1,kQ)if(fMd!=1u)_V(bkt+K4,bkt NH,kQ)_P _M(cRH,bkt,vSc)if(fMd!=1u)_M(cIH,bkt+K4,vSc)_P if(dTr)TrC(dstTile,cBase,lPS,trR,trC,(fMd==1u)?1u:2u);e7;}_V(bkt+K2,bkt+K3,kQ)_V(bkt NM,bkt+7168u,kQ)_P _V(bkt+K1,bkt+K2,kQ)_V(bkt NH,bkt NM,kQ)_P _K(t2,bkt+K1,kQ)_K(t3,bkt NH,kQ)_P _UF t4=w+17408u;_UF t5=w+18432u;_A(cRH,bkt,t2)_A(cIH,bkt+K4,t3)_P _S(t0,cRH,bkt)_S(t1,cIH,bkt+K4)_P _S(t4,cRH,t0)_S(t5,cIH,t1)_S(t0,t2,t0)_S(t1,t3,t1)_P _S(t4,bkt,t4)_S(t5,bkt+K4,t5)_P _A(cRL,t4,t0)_A(cIL,t5,t1)_P _M(cRH,cRH,vSc)_M(cIH,cIH,vSc)_M(cRL,cRL,vSc)_M(cIL,cIL,vSc)_P if(dTr)TrC(dstTile,cBase,lPS,trR,trC,4u);}_I ak F1S(_UF a,q25,_UF tw,LG){Jw SpS(a,0u,L1,dTI,q15);IG GB Ie Im}_I ak F1H(_UF a,_UF b,q25,ag aPS,_UF tw,LG){Jw if(!aPS)SpS(a,0u,L1,dTI,q15);SpS(b,1u,L1,dTI,q15);IG GB Ie RcC(b,1u,L1,lps,L2,L1,am,0u,ctx);FM1K(b,b+K2,b+K1,b+K3,tw,tw+K1,tw+K2,tw+K3,tw+q0h,inv,N4);SpS(b,1u,L2,at,lps,L1,L2,Up,ctx);Im}_I ak F1P(_UF a,_UF b,q25,_UF tw,LG){Jw F1H(a,b,L,L1,L2,inv,zL0,zI0,dTI,dTO,fMd,at,tw,ctx);RcC(b,1u,L2,lps,L1,L2,dTO,fMd,ctx);}_N ak F2K(_UF a,_UF b,Or,ag zL0,ag zI0,u32 fMd,_UF tw,LG){_Q _UF w=N4 Lp nArrIn=zL0?(zI0?1u:2u):4u;Tr36(w Ny,w+16384u,a,b,nArrIn);SpS(w Ny,0u,32u,at,1u,32u,32u,zL0,zI0,ctx);SpS(w+16384u,1u,32u,at,1u,32u,32u,zL0,zI0,ctx);RcC(a,0u,32u,1u,32u,32u,at,0u,ctx);RcC(b,1u,32u,1u,32u,32u,at,0u,ctx);Tr63(w,w+K4,a,b,4u);aW(a,w,j4,64,Yb,8);aW(b,w+K4,j4,64,Yb,8);_P FM1K(a,a+K2,a+K1,a+K3,tw,tw+K2,tw+K4,tw NM,lq,lq,lq,lq,inv,w);SpS(a,0u,64u,at,1u,16u,64u,Up,ctx);FM1K(b,b+K2,b+K1,b+K3,tw+K1,tw+K3,tw NH,tw+7168u,lq,lq,lq,lq,inv,w);SpS(b,1u,64u,at,1u,16u,64u,Up,ctx);RcC(a,0u,64u,1u,16u,64u,at,fMd,ctx);RcC(b,1u,64u,1u,16u,64u,at,fMd,ctx)Lp nArrOut=(fMd==0u)?4u:((fMd==1u)?1u:2u);Tr36(w,w+K4,a,b,nArrOut);af k_ cpRep=_Z<k_>(nArrOut*16u);aW(a,w,j4,cpRep,Yb,8);aW(b,w+K4,j4,cpRep,Yb,8);_P}_N ak TrSq(_ZG ws,L_,u32 nB0,u32 N,u32 cid,u32 uc,_UF ub,ag c64Out=at,_ZG oBase=lq){N6 tN=N>>6u Lp nPairs=(tN*(tN+1u))>>1u Lp tasksPerB=4u*nPairs Lp totalTasks=nB0*tasksPerB;LK sEl O5(N);_UF bufA=ub,*bufB=ub+K4;_UF trA=ub+K8,*trB=ub Ny;_UF dlScr=ub+16384u;li(u32 task=cid;task<totalTasks;task+=uc){N6 lb=task/tasksPerB Lp rem=task-lb*tasksPerB Lp p=rem/nPairs;P4 rem-p*nPairs;u32 br=0u,rowLen=tN;aE(idx>=rowLen){idx-=rowLen;++br;--rowLen;}N6 bc=br+idx;LK pOff=Ln(lb)*sEl;_ZG plane;u32 rSt=N;if(c64Out){if(p==0u){plane=oBase+2ULL*pOff;rSt=2u*N;}q2h(p==1u){plane=ws+pOff;}q2h(p==2u){plane=oBase+2ULL*pOff+Ln(N);rSt=2u*N;}ad{plane=ws+wS0+pOff;}}ad{plane=ws+Ln(p)*wS0+pOff;}Mm gap=N8((rSt-64u)>>3u);LK offAB=Ln(br*64u)*Ln(rSt)+Ln(bc*64u);if(br==bc){_G(bufA,plane+offAB,64,8,gap,0)_W2 _B DL(trA,bufA,q0q,64u,dlScr);_W3 _U(plane+offAB,trA,64,8,0,gap)}ad{LK offBA=Ln(bc*64u)*Ln(rSt)+Ln(br*64u);_G(bufA,plane+offAB,64,8,gap,0)_G(bufB,plane+offBA,64,8,gap,0)_W2 _B DL(trA,bufA,q0q,64u,dlScr);_B DL(trB,bufB,q0q,64u,dlScr);_W3 _U(plane+offBA,trA,64,8,0,gap)_U(plane+offAB,trB,64,8,0,gap)}Lu}}_N ak BldT(_UF tw,u32 L,Z4,_UF scr){N6 twSt=(L==K2)?K2:K1;_UF twCH=tw,*twCL=tw+twSt,*twSH=tw+2u*twSt,*twSL=tw+3u*twSt;_Q _B DX(twCH,twCL,twSH,twSL,L,L2,scr);_UF ddScr=scr;_UF aCH=scr+1536u,*aCL=aCH+64u,*aSH=aCL+64u,*aSL=aSH+64u;_UF bCH=scr+1792u,*bCL=bCH+64u,*bSH=bCL+64u,*bSL=bSH+64u;_D1(bCH,twCH,j4)_D1(bCL,twCL,j4)_D1(bSH,twSH,j4)_D1(bSL,twSL,j4)_P LK mL2=(L2>=64u)?iO:((1ULL<<L2)-1ULL);Hb TK(twCH,j2,1);TK(twCL,j4,1);TK(twSH,j4,1);TK(twSL,j4,1);_D1(twCH+L2,bCH,j4)_D1(twCL+L2,bCL,j4)_D1(twSH+L2,bSH,j4)_D1(twSL+L2,bSL,j4)_P li(u32 k1=2u;k1<L1;++k1){u32 p=k1>>1u;u32 q=k1-p;Hb _D1(aCH,twCH+p*L2,j4)_D1(aCL,twCL+p*L2,j4)_D1(aSH,twSH+p*L2,j4)_D1(aSL,twSL+p*L2,j4)_D1(bCH,twCH+q*L2,j4)_D1(bCL,twCL+q*L2,j4)_D1(bSH,twSH+q*L2,j4)_D1(bSL,twSL+q*L2,j4)_P _Q _B Dd(aCH,aCL,aSH,aSL,bCH,bCL,bSH,bSL,1u,64u,ddScr);Hb _D1(twCH+k1*L2,aCH,j4)_D1(twCL+k1*L2,aCL,j4)_D1(twSH+k1*L2,aSH,j4)_D1(twSL+k1*L2,aSL,j4)_P}_Q if(L==K2)e7;_UF qHi=tw+K4,*qLo=tw NH,*pHi=tw NM,*pLo=tw+7168u Lp lPS=K1/L;af k_ repL=_Z<k_>(L>>6u);li(u32 ln=1u;ln<lPS;++ln){aW(twCH+ln*L,twCH,j4,repL,Yb,8);aW(twCL+ln*L,twCL,j4,repL,Yb,8);aW(twSH+ln*L,twSH,j4,repL,Yb,8);aW(twSL+ln*L,twSL,j4,repL,Yb,8);}_P NR;_K(scr,twCH,kSplit)_K(scr+K1,twSH,kSplit)_P _S(scr+K2,scr,twCH)_S(scr+K3,scr+K1,twSH)_P _S(qHi,scr,scr+K2)_S(pHi,scr+K1,scr+K3)_P _S(qLo,twCH,qHi)_S(pLo,twSH,pHi)_P}_I ak Dm4(u32 L,u32&L1,u32&L2){if(L==ju){L1=16u;L2=16u;}q2h(L==jC){L1=16u;L2=32u;}q2h(L==K1){L1=32u;L2=32u;}ad{L1=32u;L2=64u;}}_I ak SDP(u64*dL,u32 k,_UF ptr);an<LS LHR(gn hGmRaw,u64 hSE,u32 hb,u32 col,u32 yOff,u32 len,u32 M,N3,_UF tmp,_UF junk,_UU rvI,ag doRev){If _WV u64 OJ,Py;af k_ rep=_Z<k_>(len>>4u);LM{Fa E_ _UH tmpH RO(tmp);_UH junkH RO(junk);_G(tmpH,hGmH+Ln(hb)*hSE+Ln(yOff)*M+col0,N8(len),1,sGap,0)_W2
#pragma unroll
N7{JW dL[i]Ns(junkH+i*K1);}B0 q3c(UP,rep,1u,16u);_P _UF convDst=doRev?tmp:dst;tF(convDst,junkH+off*K1,_Z<k_>(len>>6u));_P if(doRev)_B fY(dst,tmp,len,rvI,tmp+K1);}ad{Fh N6 off=col-col0;Mm sGap=N8((M>>3u)-1u);_G(tmp,hGmF+Ln(hb)*hSE+Ln(yOff)*M+col0,N8(len),1,sGap,0)_W2
#pragma unroll
Nf Ns(tmp+i*8u);
#pragma unroll
li(u32 c=0u;c OP c){_UF pDst=(!doRev&&c==off)?dst:(junk+c*K1);SDP(dL,c,pDst);}Gs _P if(doRev)_B fY(dst,junk+off*K1,len,rvI,tmp);}}an<Lx>_I ab LHS(gn hGmRaw,u64 hSE,u32 hb,u32 row,u32 col,u32 M,_UF tmp){If _WV LM{Fa _UH tmpH RO(tmp);_G(tmpH,hGmH+Ln(hb)*hSE+Ln(row)*M+col0,1,1,0,0)_W(dX,w6,iw)e7 _Z<ab>(tmpH[col-col0]);}ad{Fh _G(tmp,hGmF+Ln(hb)*hSE+Ln(row)*M+col0,1,1,0,0)_W(dX,w6,iw)e7 tmp[col-col0];}}_I ak LZ4(u32 c0,u32 c1,u32 c0n,u32 c1n,u32 N,u64 hBase,LT,_ZG hT,Nc,_UF scr,_UU rvI){N6 S=N;_WV TU(hBf,Np(c0)*N,1)TU(hBf+S,Np(c1)*N,1)TU(scr,Np(c0n)*N,1)TU(scr+S,Np(c1n)*N,1)_W2 _B fY(hBf+2u*S,scr,N,rvI,scr+2u*S)NZ(hBf+3u*S,scr+S,N,rvI,scr+2u*S);}_I ak DHf(Yj rhsH,YX,k_ rp){_Ap(u0,xH,rhsH)_P _Sp(u1,u0,xH)_P _Sp(u2,u0,u1)_Sp(u1,rhsH,u1)_P _Sp(u2,xH,u2)_P _Ap(u2,u2,u1)_P ab kh=0.5f;_Kp(oH,u0,kh)_Kp(oL,u2,kh)_P}_N ak DAS(Yj xL,_UF rhsH,_UF rhsL,ag isSub,ag halfSc,YX,k_ rp){if(!isSub){_Ap(u0,xH,rhsH)_P _Sp(u1,u0,xH)_P _Sp(u2,u0,u1)_Sp(u1,rhsH,u1)_P _Sp(u2,xH,u2)_P _Ap(u2,u2,u1)_P _Ap(u2,u2,xL)_P _Ap(u2,u2,rhsL)_P}ad{_Sp(u0,xH,rhsH)_P _Sp(u1,u0,xH)_P _Sp(u2,u0,u1)_Ap(u1,rhsH,u1)_P _Sp(u2,xH,u2)_P _Sp(u2,u2,u1)_P _Ap(u2,u2,xL)_P _Sp(u2,u2,rhsL)_P}_Ap(oH,u0,u2)_P _Sp(u1,oH,u0)_P _Sp(oL,u2,u1)_P if(halfSc){ab kh=0.5f;_Kp(oH,oH,kh)_Kp(oL,oL,kh)_P}}_N ak DMl(Yj xL,_UF rhsH,_UF rhsL,YX,_UF u3,_UF tU4,_UF tU5,k_ rp){ab kSp=4097.0f;_Kp(u0,xH,kSp)_Kp(u1,rhsH,kSp)_P _Sp(u2,u0,xH)_Sp(u3,u1,rhsH)_P _Sp(u0,u0,u2)_Sp(u1,u1,u3)_P _Sp(u2,xH,u0)_Sp(u3,rhsH,u1)_P _Mp(oH,xH,rhsH)_Mp(tU4,u0,u1)_Mp(tU5,u2,u1)_P _Sp(tU4,tU4,oH)_Lp(tU5,u2,u3)_P _Lp(tU4,u0,u3)_Lp(tU5,xH,rhsL)_P _Lp(tU4,xL,rhsH)_P _Ap(tU4,tU4,tU5)_P _Ap(u0,oH,tU4)_P _Sp(u1,u0,oH)_P _Sp(oL,tU4,u1)_Dp(oH,u0,j4)_P}_N ak DMS(Yj xL,ab scH,ab scL,ab scHi,ab scLo,YX,_UF u3,k_ rp){ab kSp=4097.0f;_Kp(u0,xH,kSp)_Kp(oH,xH,scH)_P _Sp(u1,u0,xH)_P _Sp(u0,u0,u1)_P _Sp(u1,xH,u0)_P _Kp(u2,u0,scHi)_Kp(u3,u1,scHi)_P _Sp(u2,u2,oH)_Vp(u3,u1,scLo)_P _Vp(u2,u0,scLo)_Vp(u3,xH,scL)_P _Vp(u2,xL,scH)_P _Ap(u2,u2,u3)_P _Ap(u0,oH,u2)_P _Sp(u1,u0,oH)_P _Sp(oL,u2,u1)_Dp(oH,u0,j4)_P}_N ak FZ2(_UF aRH,_UF aRL,_UF aIH,_UF aIL,_UF bRH,_UF bRL,_UF bIH,_UF bIL,_UF h0,_UF h0n,_UF h1,_UF h1n,u32 len,ag sCj,ab cH,ab cL,ab cHi,ab cLo,ab sH,ab sL,ab sHi,ab sLo,_UF zV){_Q af k_ rp=_Z<k_>(len>>6u);_UF s0=zV,*s1=zV+K1,*s2=zV+K2,*s3=zV+K3;_UF s4=zV+K4,*s5=zV NH,*s6=zV NM,*s7=zV+7168u;_UF s8=zV+K8,*s9=zV+9216u;_UF u0=zV+10240u,*u1=zV+11264u,*u2=zV Ny;_UF u3=zV+13312u,*tU4=zV+14336u,*tU5=zV+15360u;DHf(s8,s9,h1,h1n,UT);if(sCj&&cH==j4){DMl(s0,s1,aRH,aRL,s8,s9,u0,Ud);_Dp(aRH,s0,j4)_Dp(aRL,s1,j4)_P DMl(s0,s1,aIH,aIL,s8,s9,u0,Ud);_Dp(aIH,s0,j4)_Dp(aIL,s1,j4)_P e7;}DHf(s6,s7,h0,h0n,UT);DAS(s0,s1,s6,s7,s8,s9,YL,UT);DAS(s2,s3,s6,s7,s8,s9,am,am,UT);if(sCj){DMl(s4,s5,s0,s1,aRH,aRL,u0,Ud);DMl(s6,s7,s2,s3,bIH,bIL,u0,Ud);DAS(aRH,aRL,s4,s5,s6,s7,Up,UT);DMl(s4,s5,s0,s1,aIH,aIL,u0,Ud);DMl(s6,s7,s2,s3,bRH,bRL,u0,Ud);DAS(aIH,aIL,s4,s5,s6,s7,Up,UT);e7;}DMS(s6,s7,s2,s3,sH,sL,sHi,sLo,u0,u1,u2,u3,rp);DMS(s4,s5,s2,s3,cH,cL,cHi,cLo,u0,u1,u2,u3,rp);DAS(s2,s3,s0,s1,s6,s7,am,at,UT);DAS(s0,s1,s0,s1,s6,s7,Up,UT);DMl(s6,s7,s0,s1,aRH,aRL,u0,Ud);DMl(s8,s9,s4,s5,bIH,bIL,u0,Ud);HI DMl(s8,s9,s2,s3,bIH,bIL,u0,Ud);DMl(bIH,bIL,s4,s5,aRH,aRL,u0,Ud);DAS(bIH,bIL,s8,s9,bIH,bIL,Up,UT);_Dp(aRH,s6,j4)_Dp(aRL,s7,j4)_P DMl(s6,s7,s0,s1,aIH,aIL,u0,Ud);DMl(s8,s9,s4,s5,bRH,bRL,u0,Ud);HI DMl(s8,s9,s2,s3,bRH,bRL,u0,Ud);DMl(bRH,bRL,s4,s5,aIH,aIL,u0,Ud);DAS(bRH,bRL,s8,s9,bRH,bRL,Up,UT);_Dp(aIH,s6,j4)_Dp(aIL,s7,j4)_P}an<LS Z2P(u32 lb,u32 b0,u32 pairIdx,PU,Uq,R8,u32 hMC,u64 hSE,LT,ag dRH,gn hGmRaw,_ZG hT,_B Df wr,_B Df wi,_UF aRH,_UF aRL,_UF aIH,_UF aIL,_UF bRH,_UF bRL,_UF bIH,_UF bIL,LG,Nc,_UU rvI){_Q Lw=ND(b0+lb);Jp _UF bRevRH=wk0,*bRevRL q2k K1,*bRevIH q2k K2,*bRevIL q2k K3;Fz _UF zV q2k K4;JQ if(pairIdx==0u){_UF pRH[2]={aRH,bRH},*pRL[2]={aRL,bRL},*pIH[2]={aIH,bIH},*pIL[2]={aIL,bIL}Lp ks[2]={0u,hMC};li(u32 q5q NO si){CP if(PJ){_B fY(bRevRH,pRH[si],N,rvI,tmp)T0(bRevRL,pRL[si])T0(bRevIH,pIH[si])T0(bRevIL,pIL[si]);}if(dRH){if(PJ)NX(Un,c0,q0e,Uo,at);NX(Un,c1,q0e+N,Uo,at);if(PJ)NX(Un,c0n,q0e+2u*N,Uo,am);NX(Un,c1n,q0e+3u*N,Uo,am);}ad{LZ4(c0,c1,c0n,c1n,N,hBase,q64,hT,hBf,tmp,rvI);}af ab cH q4p j2:j4 q3a sH q4p j4:-j2;FZ2(pRH[si],pRL[si],pIH[si],pIL[si],bRevRH,bRevRL,bRevIH,bRevIL,hBf,hBf+2u*N,hBf+N,hBf+3u*N,N,am,cH,j4,cH,j4,sH,j4,sH,j4,zV);}}ad{N6 k=pairIdx T0(bRevRH,bRH)T0(bRevRL,bRL)T0(bRevIH,bIH)T0(bRevIL,bIL);if(dRH){NX(Un,k,q0e,Uo,at);NX(Un,k+mC,q0e+N,Uo,at);NX(Un,M-k,q0e+2u*N,Uo,am);NX(Un,mC-k,q0e+3u*N,Uo,am);}ad{LZ4(k,k+mC,M-k,mC-k,N,hBase,q64,hT,hBf,tmp,rvI);}I0 FZ2(aRH,aRL,aIH,aIL,bRevRH,bRevRL,bRevIH,bRevIL,hBf,hBf+2u*N,hBf+N,hBf+3u*N,N,at,wr.hi,wr.lo,rs.hi,rs.lo,wi.hi,wi.lo,is.hi,is.lo,zV)T0(bRH,bRevRH)T0(bRL,bRevRL)T0(bIH,bRevIH)T0(bIL,bRevIL);}_WV}an<LS LZ42(u32 c0,u32 c1,u32 c0n,u32 c1n,u32 offH,Yu hbG,u64 hSE,ag dRH,gn hGmRaw,u64 hBase,_ZG hT,Nc,_UF tmp,_UF junk,_UU rvI){N6 revOffH=K1-offH;if(dRH){NX(Un,c0,offH,K1,M,hBf,Uo,at);NX(Un,c1,offH,K1,M,hBf+K1,Uo,at);NX(Un,c0n,revOffH,K1,M,hBf+K2,Uo,am);NX(Un,c1n,revOffH,K1,M,hBf+K3,Uo,am);ab p0=LHS q3z(Un,offH,c0n,M,tmp);ab p1=LHS q3z(Un,offH,c1n,M,tmp);_WS hBf[K2]=p0;hBf[K3]=p1;_SV}ad{_WV _G(hBf,Np(c0)Nn+offH,1,128,0,0)_G(hBf+K1,Np(c1)Nn+offH,1,128,0,0)_G(tmp,Np(c0n)Nn+revOffH,1,128,0,0)_G(tmp+K1,Np(c1n)Nn+revOffH,1,128,0,0)_G(tmp+K3,Np(c0n)Nn+offH,1,1,0,0)_G(tmp+3080u,Np(c1n)Nn+offH,1,1,0,0)_W2 _B fY(hBf+K2,tmp,K1,rvI,tmp+K2)NZ(hBf+K3,tmp+K1,K1,rvI,tmp+K2);_WS hBf[K2]=tmp[K3];hBf[K3]=tmp[3080u];_SV}}_I ak LdW(LQ,U_=at,_ZG oBase=lq,u32 oNS=10u);_I ak StW(LQ,U_=at,_ZG oBase=lq,u32 oNS=10u);an<LS Z2P2(u32 lb,u32 b0,u32 pairIdx,PU,u32 M,R8,u32 hMC,u64 sEl,L_,u64 hSE,ag i21,gn hGmRaw,_ZG wsB,_ZG hT,_B Df wr,_B Df wi,_UF tA0,_UF tB0,LG,Nc,_UU rvI){_Q Lw=ND(b0+lb);Jp O0;LK botDelta=i21?(Ln(mC)Nr):1024ULL;Fz _UF zV q2k K4;_UF zS q2k 10496u;_UF bBlk q2k 16384u;JQ if(pairIdx==0u){N6 ks[2]={0u,hMC};li(u32 q5q NO si){CP LK oCTop q4k(k)NT;LK oCBot=oCTop+botDelta q3a wR q4p j2:j4 q3a wI q4p j4:-j2;LdW(Ul,oCTop);LdW(UE,oCBot);_W(dX,w6,iw)_W2 ab a0Old[4],a1024Old[4];LW{a0Old[p]=tA0[p*K1];a1024Old[p]=NI;GJ}Na a0Old[p];_SV LZ42 q3z(c0,c1,c0n,c1n,0u,M,Wd,hBf,Uo);FZ2(UJ+q06,am,wR,j4,wR,j4,wI,j4,wI,j4,zV);_WV LdW(wk0+K4,wsB,wS0,oCTop);_W2 LW{_B fY(wk0+p*K1,wk0+K4+p*K1,K1,rvI,junk);}Na a1024Old[p];_SV _W3 StW(Ul,oCTop);_WM LZ42 q3z(c0,c1,c0n,c1n,K1,M,Wd,hBf,Uo);FZ2(tB0,tB0+K2,tB0+K1,tB0+q06,am,wR,j4,wR,j4,wI,j4,wI,j4,zV);_W3 StW(UE,oCBot);Lu}}ad{N6 k=pairIdx;LK oATop q4k(k)NT;JB LK oBTop q4k(mC-k)NT;JC I0 HA HB AP(bBlk,wsB+oBTop,1,1)AP(bBlk+8u,wsB Lr oBTop,1,1)AP(bBlk+16u,NQ oBTop,1,1)AP(bBlk+24u,wsB LL oBTop,1,1)_W(dX,w6,iw)_W2 ab b1024Old[4],b0Old[4],b0New[4],b1024New[4];LW{b1024Old[p]=NI;b0Old[p]=bBlk[p*8u];GJ}Na b0Old[p];_SV LZ42 q3z(k,k+mC,M-k,mC-k,0u,M,Wd,hBf,Uo);FZ2(UJ+q06,at,wr.hi,wr.lo,rs.hi,rs.lo,wi.hi,wi.lo,is.hi,is.lo,zV);LW _B fY(tB0+p*K1,wk0+p*K1,K1,rvI,tmp);_WS LW b0New[p]=NI;H8 HC Lu LdW(Ul,oABot);LdW(UE,oBTop);_W2 LW{GJ}Na b1024Old[p];_SV LZ42 q3z(k,k+mC,M-k,mC-k,K1,M,Wd,hBf,Uo);FZ2(UJ+q06,at,wr.hi,wr.lo,rs.hi,rs.lo,wi.hi,wi.lo,is.hi,is.lo,zV);LW _B fY(tB0+p*K1,wk0+p*K1,K1,rvI,tmp);_WS LW{b1024New[p]=NI;NI=b0New[p];}_W(w6,i6,iw)_W3 StW(Ul,oABot);StW(UE,oBTop);_WM AP(bBlk,wsB+oBBot,1,1)AP(bBlk+8u,wsB Lr oBBot,1,1)AP(bBlk+16u,NQ oBBot,1,1)AP(bBlk+24u,wsB LL oBBot,1,1)_W(dX,w6,iw)LW bBlk[p*8u]=b1024New[p];_W(w6,i6,iw)AM(wsB+oBBot,bBlk,1,1)AM(wsB Lr oBBot,bBlk+8u,1,1)AM(NQ oBBot,bBlk+16u,1,1)AM(wsB LL oBBot,bBlk+24u,1,1)Lu}}_I ak SDP(u64*dL,u32 k,_UF ptr){u64 pa Ns(ptr);dL[2u*k]=pa;dL[2u*k+1u]=pa+32ULL;}_N ak LHD(e4 af ab*hGmF,u64 hSliceF,u32 hbA,u32 colA,u32 hbB,u32 colB,Uq,u32 sub,ag trH,OF,Pf,u32 cLS,Nc,Lw){_WV Mm sGap=N8((M>>2u)-1u);af k_ rep=_Z<k_>(N>>4u);Gq if(N==K1){N6 col0=colA&~3u Lp offIn4=colA-col0;_G(wk0,NS(hGmF+Ln(hbA)NC(col0)*2ULL),1024,1,sGap,0)_W2
#pragma unroll
Nf Ns(wk0+i*8u);N3=trH?(wk0 Ny):hBf;_UF junk q2k K8;if(offIn4==0u){FH SDP(dL,2u,dst+K2);SDP(dL,3u,dst+K3);SDP(dL,4u,junk);SDP(dL,5u,junk+K1);SDP(dL,6u,junk+K2);SDP(dL,7u,junk+K3);}ad{SDP(dL,0u,junk);SDP(dL,1u,junk+K1);SDP(dL,2u,junk+K2);SDP(dL,3u,junk+K3);SDP(dL,4u,dst);SDP(dL,5u,dst+K1);SDP(dL,6u,dst+K2);SDP(dL,7u,dst+K3);}Gs _P if(trH)TrC(hBf,dst,1u,N2,N1,4u);}q2h(N==jC){_G(wk0,NS(hGmF+Ln(hbA)NC(colA)*2ULL),512,1,sGap,0)_W2
#pragma unroll
Nf Ns(wk0+i*8u);SDP(dL,0u,hBf);SDP(dL,1u,hBf+K1);SDP(dL,2u,hBf+jC);SDP(dL,3u,hBf+1536u);SDP(dL,4u,hBf+K2);SDP(dL,5u,hBf+K3);SDP(dL,6u,hBf+2560u);SDP(dL,7u,hBf+3584u);Gs _P}ad{_G(wk0,NS(hGmF+Ln(hbA)NC(colA)*2ULL),256,1,sGap,0)_G(wk0+K2,NS(hGmF+Ln(hbB)NC(colB)*2ULL),256,1,sGap,0)_W2 N3=trH?(wk0+K4):hBf;
#pragma unroll
Nf Ns(wk0+i*8u);FH SDP(dL,2u,dst+ju);SDP(dL,3u,dst+1280u);SDP(dL,4u,dst+jC);SDP(dL,5u,dst+1536u);SDP(dL,6u,dst+768u);SDP(dL,7u,dst+1792u);Gs
#pragma unroll
Nf Ns(wk0+K2+i*8u);SDP(dL,0u,dst+K2);SDP(dL,1u,dst+K3);SDP(dL,2u,dst+2304u);SDP(dL,3u,dst+3328u);SDP(dL,4u,dst+2560u);SDP(dL,5u,dst+3584u);SDP(dL,6u,dst+2816u);SDP(dL,7u,dst+3840u);Gs _P if(trH)TrC(hBf,dst,cLS,N2,N1,4u);}(ak)sub;}_N ak LHD2(e4 af ab*hGmF,u64 hSliceF,u32 hb,u32 col,Nc,Lw){_WV N6 col0=col&~3u Lp offIn4=col-col0;Mm sGap=511u;Gq li(u32 ae=0u;ae NO ae){LK rBase=Ln(hb)NC(ae*K1)*4096ULL+Ln(col0)*2ULL;_G(wk0,NS(hGmF+rBase),1024,1,sGap,0)_W2
#pragma unroll
Nf Ns(wk0+i*8u);N3=hBf+ae*K2;_UF junk q2k K8;li(u32 c=0u;c Oa c){if(c==offIn4){SDP(dL,2u*c,dst);SDP(dL,2u*c+1u,dst+K1);}ad{SDP(dL,2u*c,junk+(2u*c)*K1);SDP(dL,2u*c+1u,junk+(2u*c+1u)*K1);}}Ls(UP,64u,2u,16u);_P if(ae==0u){_WV}}}q5g LdR(LQ,Lw,e4 af O1,N0,ab,Ni*fGm,u32 myTile,u32 nRB,u32 rLS,_b,u16 rIB,k_ rIR,ag uZD){F0 O9 Ln(row0)*Ln(M)*(LN);_Q LM{Ll _G(hIn,NE _GH>(fGm Nm),1,rIB,0,0)_W2 tF(wk0,hIn,rIR);_P}ad{_G(wk0,NS(fGm Nm),1,rIB,0,0)_W2}if(kCpx||uZD){_B fL(rH,iH,wk0,K1);}ad{_D(rH,wk0,j4)_P}_WV}q5g StR(LQ,Lw,_UU iIx,e4 O1,N0,ab,Ni*oGm,u32 myTile,u32 nRB,u32 rLS,_b,u16 rIB,k_ rIR,ag uZD){F0 O9 Ln(row0)*Ln(M)*(LN);_Q if(kCpx||uZD){_B fT(wk0,rH,iH,K1,iIx,wk0+K4);LM{Hm tM(hOut,wk0,rIR);_P _W3 AM(oGm Nm,hOut,1,rIB)}ad{_W3 AM(oGm Nm,wk0,1,rIB)}}ad{LM{Hm tM(hOut,rH,rIR);_P _W3 AM(oGm Nm,hOut,1,rIB)}ad{_W3 AM(oGm Nm,rH,1,rIB)}}Lu}q5g LdR2(_UF tA0,_UF tB0,Lw,e4 af O1,N0,ab,Ni*fGm,u32 myRow,u32 N,_b){BC N6 b=b0+lb;O9 Ln(row)*Ln(M)*(LN);_Q LM{Ll _G(hIn,NE _GH>(fGm Nm),1,256,0,0)_W2 tF(wk0,hIn,64);_P}ad{_G(wk0,NS(fGm Nm),1,512,0,0)_W2}_B fL(tA0,tA0+K1,wk0,K1);_B fL(tB0,tB0+K1,wk0+K2,K1);_WV}q5g StR2(_UF tA0,_UF tB0,Lw,_UU iIx,e4 O1,N0,ab,Ni*oGm,u32 myRow,u32 N,_b){BC N6 b=b0+lb;O9 Ln(row)*Ln(M)*(LN);_Q _B fT(wk0,tA0,tA0+K1,K1,iIx,wk0+K4);_B fT(wk0+K2,tB0,tB0+K1,K1,iIx,wk0+K4);LM{Hm tM(hOut,wk0,64);_P _W3 AM(oGm Nm,hOut,1,256)}ad{_W3 AM(oGm Nm,wk0,1,512)}Lu}_I ak LdW(LQ,U_,_ZG oBase,u32 oNS){if(c64Out){BE AP(tile,oBase+oR,1,128)AP(N_,ws+wsOff,1,128)AP(O3,oBase+oR+outN,1,128)AP(O8,ws+wS0+wsOff,1,128)}ad{AP(tile,ws+wsOff,1,128)AP(N_,ws+wS0+wsOff,1,128)AP(O3,ws Lr wsOff,1,128)AP(O8,ws LL wsOff,1,128)}}_I ak StW(LQ,U_,_ZG oBase,u32 oNS){if(c64Out){BE AM(oBase+oR,tile,1,128)AM(ws+wsOff,N_,1,128)AM(oBase+oR+outN,O3,1,128)AM(ws+wS0+wsOff,O8,1,128)}ad{AM(ws+wsOff,tile,1,128)AM(ws+wS0+wsOff,N_,1,128)AM(ws Lr wsOff,O3,1,128)AM(ws LL wsOff,O8,1,128)}}q5g MHHT(LQ,_ZG hT,u64 hSt,u64 hOff,ag trH,OF,Pf,u32 cLS,Nc,Lw){by ag kCpx=OzIsSame<DTF,N0;_WV N3=trH?wk0:hBf;AP(dst,hT+hOff,1,128)q36(kCpx){AP(dst+K1,hT+hSt+hOff,1,128)}_W2 if(trH)TrC(hBf,dst,cLS,N2,N1,kCpx PA)P_(kCpx){FM1K(tile,N_,O3,O8,hBf,lq,hBf+K1,lq,lq,lq,lq,lq,at,wk0);}ad{FMR(tile,N_,O3,O8,hBf,lq,K1,wk0);}}_I ak LdZ(N3,_ZG wsB,UK Wa N,LT){li(Nk){Nj=Z0 CI AP(dst+u0,wsB+oA,1,q64)AP(dst+K2+u0,NQ oA,1,q64)AP(dst+K1+u0,wsB Lr oA,1,q64)AP(dst+K3+u0,wsB LL oA,1,q64)AP(dst+u1,wsB+oB,1,q64)AP(dst+K2+u1,NQ oB,1,q64)AP(dst+K1+u1,wsB Lr oB,1,q64)AP(dst+K3+u1,wsB LL oB,1,q64)}}_I ak StZ(_UF src,_ZG wsB,UK Wa N,LT){li(Nk){Nj=Z0 CI AM(wsB+oA,src+u0,1,q64)AM(NQ oA,src+K2+u0,1,q64)AM(wsB Lr oA,src+K1+u0,1,q64)AM(wsB LL oA,src+K3+u0,1,q64)AM(wsB+oB,src+u1,1,q64)AM(NQ oB,src+K2+u1,1,q64)AM(wsB Lr oB,src+K1+u1,1,q64)AM(wsB LL oB,src+K3+u1,1,q64)}}_N ak LQ1(LQ,_ZG wsA,UK col,R8){B6 AP(tile,wsA+oTop,1,hBlks)AP(tile+mC,wsA+oBot,1,hBlks)AP(N_,wsA+wS0+oTop,1,hBlks)AP(N_+mC,wsA+wS0+oBot,1,hBlks)AP(O3,wsA Lr oTop,1,hBlks)AP(O3+mC,wsA Lr oBot,1,hBlks)AP(O8,wsA LL oTop,1,hBlks)AP(O8+mC,wsA LL oBot,1,hBlks)}_N ak SQ1(LQ,_ZG wsA,UK col,R8){B6 AM(wsA+oTop,tile,1,hBlks)AM(wsA+oBot,tile+mC,1,hBlks)AM(wsA+wS0+oTop,N_,1,hBlks)AM(wsA+wS0+oBot,N_+mC,1,hBlks)AM(wsA Lr oTop,O3,1,hBlks)AM(wsA Lr oBot,O3+mC,1,hBlks)AM(wsA LL oTop,O8,1,hBlks)AM(wsA LL oBot,O8+mC,1,hBlks)}_I ak ZL1(N3,_ZG wsA,UK Wa N){li(Nk){Nj=Z0 GE LQ1(dst+u0,wsA,wS0,sEl,lb,colA0,mC);LQ1(dst+u1,wsA,wS0,sEl,lb,colB0,mC);}}_I ak ZS1(_UF src,_ZG wsA,UK Wa N){li(Nk){Nj=Z0 GE SQ1(src+u0,wsA,wS0,sEl,lb,colA0,mC);SQ1(src+u1,wsA,wS0,sEl,lb,colB0,mC);}}an<LS RO4C(YN,gn workspace,q1i uA,u32 uAc,u32 fCB,u32 nSlots,ag lW0,ag aOR=am){EL ld ElemT=au OzCond<kCpx,ab,Ni Lp uc=2u*uA;L9 N6 mC=uZD q3w:M PO iSq=(N==mC)PO i21=(N5 2u*mC)PO dCH=(kCpx&&iSq)PO cOR=(kCpx&&iSq&&N>=K1&&aOR)Lp oNS=(N==K2)?11u:10u PO cP2=(!uZD&&(N==ju||N==K1))PO n64=(N==K2||mC==K2);Pz,M2,Um;Dm4(mC,M1,M2);Dm4(N,Um);LK sBA=Ln(nSlots)*kSB;LK sTB=Ln(uAc)*sBA;LK sEl O5(mC);LK hSE O5(M);LK hElemBytes=kCpx?8ULL:4ULL;u32 cB0=fCB;if(cB0==0u){LK dataBudget=8ULL<<20;if(iSq||i21){LK hPerSliceB=(dCH||i21)Ly(hSE*hElemBytes);LK perSliceB=cOR?(sEl*8ULL):(sEl*16ULL+((LP)Ly hPerSliceB));LK fixedH=(LP)?hPerSliceB:0ULL;LK avail=(dataBudget>fixedH)?(dataBudget-fixedH):0ULL;u64 mc=(perSliceB>0ULL)?(avail/perSliceB):1ULL;if(mc<1ULL)mc=1ULL;cB0=(B<mc)?B:O6(mc);}ad{LK sliceWsBytes=sEl*32ULL;u64 mc=(sliceWsBytes>0ULL)?(dataBudget/sliceWsBytes):1ULL;if(mc<1ULL)mc=1ULL;cB0=(B<mc)?B:O6(mc);}}LK wS0=Ln(cB0)*sEl;LK hBatches=(LP)?1ULL:Ln(cB0);LK hSt=iSq?(hBatches*hSE):wS0;_GB wsBase=_R<_GB>(workspace);_ZG wsA NU(wsBase+sTB);_ZG wsB=(iSq||i21)?wsA:(wsA+4ULL*wS0);_ZG hT=iSq?(wsA+4ULL*wS0):wsA Lp rLS=(mC==K2)?1u:(K1/mC)Lp cLS=(N==K2)?1u:(K1/N)Lp fMd=uZD?3u:(kCpx PA)PO uPr=(nSlots==2u);if ASCEND_IS_AIC{jb()Lp aid=O6(jf());if(aid>=uA)e7;LZ l1W=_R<LZ>(0ULL);LZ l1W64=_R<LZ>(32768ULL);LZ l1A=_R<LZ>(131072ULL);LU*l0A=_R<LU*>(0ULL);Lt*l0B=_R<Lt*>(0ULL);LD*l0C=_R<LD*>(0ULL);if(lW0)ALW(wsBase,l1W,l1W64,l0B,n64);ad js(1ULL);if(aid>=uAc){GO e7;}ag b64=at;ag sBy[2]={Up};_GB aSl=wsBase+Ln(aid)*sBA Lp tStep=uPr?(2u*uAc):uAc;li(u32 b0=0u;q5z cB0){N6 nB0=((B-b0)>cB0)?cB0:(B-b0);JD if(mC==K2){li(Nd nT1 O7){_A20(at)}}ad{li(Nd nT1;t LF){if(uPr&&(t+uAc<nT1)){_AP(M1,M2,at)}ad{_A1S(M1,M2,at)}}}if(N==K2){N6 nL=uZD?((nB0*(Re))>>1u):((nB0*mC)>>1u)Lp nC=uZD PA;li(Nd nL O7){li(u32 inv=0u;inv NO inv){li(u32 p=0u;p<nC;++p){_A20(inv!=0u)}}}}q2h((N5 K1)||dCH){N6 nG=(N5 K1)?((nB0*(Re))>>1u):((nB0*(mC/cLS))>>2u);li(Nd nG O7){li(u32 inv=0u;inv NO inv){if(uPr){_AP(N1,N2,inv!=0u)}ad{li(u32 p=0u;p NO p){_A1S(N1,N2,inv!=0u)}}}}}ad{G_ li(Nd nT2;t LF){af ag doP=uPr&&(t+uAc<nT2);li(u32 inv=0u;inv NO inv){if(doP){_AP(N1,N2,inv!=0u)}ad{_A1S(N1,N2,inv!=0u)}}}}if(mC==K2){li(Nd nT1 O7){_A20(am)}}ad{li(Nd nT1;t LF){if(uPr&&(t+uAc<nT1)){_AP(M1,M2,am)}ad{_A1S(M1,M2,am)}}}}li(Pp 0u;sl NO sl){if(sBy[sl]){af event_t ev=(sl==0u)?iw:iX;q3r(lU,dX,ev);q3r(y7,lU,ev);q3r(i9,y7,ev);}}GO e7;}Hk if(cid>=uc)e7 Lp aid=cid>>1u Lp sub=cid&1u;jb();_Q e4 af ElemT*fGm=_R<e4 af ElemT*>(field);e4 ElemT*oGm=_R<e4 ElemT q2w;Hz _UF tA0=ub;_UF tB0=ub+K4;Lw=ub+K8;_UH sliceBuf RO(ub+28672u);_UF tw=ub+32768u;Nc=ub+40960u;_UU b32=Nw(ub+45056u);_UU b16=Nw(ub+46080u);_UU g3A=Nw(ub+47104u);_UU g1A=Nw(ub+47232u);_UU iIx=Nw(ub+47360u);_UU rvI=Nw(ub+47424u);_UU vCn=Nw(ub+47488u);_UF rMx=ub+47744u;_UF rSc=ub+47872u;_UF rIS=ub+48000u;_UU g6D=Nw(ub+48064u);if(lW0)ASBW(wsBase,cid,uc,ub,n64);li(PI 0u;r<32u;++r){li(u32 q45 32u;++c)b32[r*32u+c]=r*4u;li(NA 4u;++k)g3A[k*32u+r]=(4u*r+k)*4u;g6D[r]=(r>>1u)*4u;}li(PI 0u;r<64u;++r){li(u32 q45 16u;++c)b16[r*16u+c]=r*4u;g1A[r]=(2u*r)*4u;g1A[64u+r]=(2u*r+1u)*4u;}Lz*m7f80=_R<Lz*>(vCn);li(NA 64u;++k){m7f80[2u*k]=0x0000u;m7f80[2u*k+1u]=0x7F80u;vCn[64u+k]=2u<<23u;vCn[jy+k]=2u<<23u;vCn[192u+k]=252u<<23u;}_B fP(iIx,rvI,N);_SV O4X ctx;ctx.aSB=wsBase+Ln(aid)*sBA;ctx.sub=sub;N4=wk0;ctx.sliceBuf=sliceBuf;ctx.b32=b32;ctx.b16=b16;ctx.g3A=g3A;ctx.g1A=g1A;ctx.g6D=g6D;ctx.vCn=vCn;ctx.rMx=rMx;ctx.rSc=rSc;ctx.rIS=rIS;LV=at;if(aid<uAc){HJ _WV}if(iSq&&LP&&!dCH){_B V3 q3z(hT,h,hSt,0u,1u,1u,N,M,cid,uc,ub,ub+K4,ub+K8);if(lW0)q4y(kWD);Gr}q2h(lW0){AFBW(uc);}LK iSE O5(M)*(LN)Lp rElemsIn=rLS*M;Mm rIB=N8(kCpx?(LI 2u):(kFp16?(LI 4u):(LI 3u)));af k_ rIR=_Z<k_>(LI 6u)Lp nRB=N/rLS PO zeroImP1=(!kCpx&&!uZD)Lp tStep=uPr?(2u*uAc):uAc;li(u32 b0=0u;q5z cB0){N6 nB0=((B-b0)>cB0)?cB0:(B-b0);JD _ZG oBaseF NU(out)+Ln(b0)*sEl*2ULL;if(aid<uAc&&b0>0u&&N!=mC){HJ _WV}if(aid<uAc){if(mC==K2){li(Nd nT1 O7){BA LdR2 q3z(Wt,wk0,fGm,myRow,N,b0,M,iSE);F2K(Wt,YL,at,Wi);_W3 _SW(tA0,wsA,wsOff)_SW(tB0,wsA,wsOff+1024ULL)Lu}}ad{ag q69 li(Nd nT1;t LF){B8 if(!aPS){LdR q3z(tA0,wk0,fGm,myA,nRB,Zq,uZD);}if(uPr&&(t+uAc<nT1)){B7 LdR q3z(tB0,wk0,fGm,myB,nRB,Zq,uZD);F1H(Wt,mC,M1,M2,YL,zeroImP1,am,am,0u,aPS,tw,ctx);_W3 _SW(tA0,wsA,wsOffA)Lu if(t+tStep<nT1){Jq LdR q3z(tA0,wk0,fGm,myNxt,nRB,Zq,uZD);SpS(tA0,0u,M1,am,rLS,M1,M2,am,zeroImP1,ctx);aPS=am;}ad{q69}RcC(tB0,1u,q1f,0u,ctx);_W3 _SW(tB0,wsA,wsOffB)}ad{if(!aPS){F1S(tA0,mC,M1,M2,YL,zeroImP1,am,am,Wi);}ad{In FM1K(UJ+K3,tw,tw+K1,tw+K2,tw+K3,tw+q0h,at,N4);I1 RcC(tA0,0u,q1f,0u,ctx);q69}_W3 _SW(tA0,wsA,wsOffA)}Lu}}JQ}Gr if(iSq){HK if(!dCH&&Bh!=1u){GW}Gr}q2h(i21){Ix Gr}ad{_B VM(wsB,wsA,wS0,nB0,N,mC,cid,uc,ub,ub+K4,ub+K8);Gr GW Gr}if(aid<uAc&&N!=mC){BldT(tw,N,Um,wk0);_WV}if(aid<uAc){if(N==K2&&!uZD){N6 nT2=(nB0*mC)>>1u;JR li(Nd nT2 O7){N6 myCol=t*2u+sub Lp lb=myCol/mC Lp col=myCol-lb*mC;LK wsOff q4k(col)Nn;_LW(tA0,wsB,wsOff)_LW(tB0,wsB,wsOff+1024ULL)_W2 F2K(Wt,Up,at,Wi);if(dCH){N6 hb Nv(b0+lb);LHD2(hGmF,hSliceF,hb,col,hBf,wk0);Gu Gt}ad{N6 hbT Nv lb;LK hOff=Ln(hbT)*hSE+Ln(col)Nn;MHHT q3z(tA0,hT,hSt,hOff,at,Um,1u,hBf,wk0);MHHT q3z(tB0,hT,hSt,hOff+1024ULL,at,Um,1u,hBf,wk0);}F2K(Wt,am,Up,Wi);_W3 _SW(tA0,wsB,wsOff)_SW(tB0,wsB,wsOff+1024ULL)Lu}}q2h(N==K2&&uZD){Hh N6 nP2=(nB0*hMC)>>1u;O0;LK botDelta=i21?(Ln(mC)Nr):1024ULL;_B Df stR={j2,j4},stI={j4,j4}FZ O4{j2,j4},wI={j4,j4}Go li(Nd nP2 O7){CV if(pIdx!=0u){if(lb!=prevLb){FI}ad{BG}}ad{prevLb=0xFFFFFFFFu;}N6 colA=(Lv)Nb Lp colB=(Lv)Nt LK oATop q4k(colA)NT;JB LK oBTop q4k(colB)NT;JC J_ Ig H8 StW(UE,oABot);IW HB Ig _W3 StW(Ul,oBTop);HC Lu Z2P2 q3z(lb,b0,pIdx,Bh,M,mC,hMC,sEl,wS0,hSE,i21,h,wsB,hT,wR,wI,Wt,ctx,hBf,rvI);J_ Ih H8 StW(UE,oABot);IW HB Ih _W3 StW(Ul,oBTop);HC Lu}}q2h(dCH){N6 nCB=mC/cLS Lp nQuad=(nB0*nCB)>>2u;JR ag q69 li(u32 q=aid;q<nQuad;q+=uAc){N6 myA=q*4u+sub*2u Lp myB=myA+1u Lp lbA=myA/nCB;Jr N6 lbB=myB/nCB;Js N6 hbA Nv(b0+lbA)Lp hbB Nv(b0+lbB);GY GZ if(!aPS)_LW(tA0,wsB,wsOffA)_LW(tB0,wsB,wsOffB)_W2 if(uPr){F1H(Wt,_j,0u,aPS,tw,ctx);GM Gu SpS(tA0,0u,N1,!cP2,cLS,Um,Up,ctx);RcC(tB0,1u,N2,cLS,Um,!cP2,0u,ctx);Gt F1H(Wt,N,Um,am,Up,!cP2,am,0u,am,tw,ctx);NK Lu if(q+uAc<nQuad){N6 myNxt=(q+uAc)*4u+sub*2u Lp lbN=myNxt/nCB Lp colN=(myNxt-lbN*nCB)*cLS;LK wsOffN=Ln(lbN)Nu(colN)*Ln(N);_LW(tA0,wsB,wsOffN)_W2 SpS(tA0,0u,N1,am,cLS,Um,Up,ctx);aPS=am;}ad{q69}RcC(tB0,1u,N2,cLS,Um,am,0u,ctx);_W3 _SW(tB0,wsB,wsOffB)}ad{F1S(tA0,_j,Wi);F1S(tB0,_j,Wi);GM Gu Gt Hx F1S(tB0,N,Um,am,Up,!cP2,am,Wi);NK _SW(tB0,wsB,wsOffB)}Lu}}q2h(!uZD){N6 nCB=mC/cLS;G_ li(Nd nT2;t LF){N6 myA=t*2u+sub Lp lbA=myA/nCB;Jr N6 hbA Nv lbA;GY LK hOffA=Ln(hbA)*hSE+Ln(colA)*Ln(N);_LW(tA0,wsB,wsOffA)if(uPr&&(t+uAc<nT2)){K5 N6 lbB=myB/nCB;Js N6 hbB Nv lbB;GZ LK hOffB=Ln(hbB)*hSE+Ln(colB)*Ln(N);_LW(tB0,wsB,wsOffB)_W2 F1P(Wt,_j,Wi);H9 MHHT q3z(tB0,hT,hSt,hOffB,cP2,Um,cLS,hBf,wk0);F1P(Wt,N,Um,am,Up,!cP2,am,Wi);NK _SW(tB0,wsB,wsOffB)}ad{_W2 F1S(tA0,_j,Wi);H9 Hx NK}Lu}}ad{Hh af LT=N8(N>>3u);if(N==K1){N6 nP2=(nB0*hMC)/2u;_B Df stR={j2,j4},stI={j4,j4}FZ O4{j2,j4},wI={j4,j4}Go ag q69 li(Nd nP2 O7){CV if(pIdx!=0u){if(lb!=prevLb){FI}ad{BG}}ad{prevLb=0xFFFFFFFFu;}N6 colA=(Lv)Nb Lp colB=(Lv)Nt LK oA q4k(colA)Nr;LK oB q4k(colB)Nr;if(!aPS){if(i21)LQ1 q1s;ad LdW(Ul,oA);}if(i21)LQ1 q1z;ad LdW(UE,oB);_W2 if(uPr){F1H(Wt,K1,32u,32u,Up,YL,am,0u,aPS,tw,ctx);I7}ad{J3(tA0,K1,32u,32u,at);J3(tB0,K1,32u,32u,at);}Z2P q3z(lb,b0,pIdx,Bh,N,M,mC,hMC,hSE,q64,i21,h,hT,wR,wI,UJ+K3,tB0,tB0+K2,tB0+K1,tB0+K3,ctx,hBf,rvI);if(uPr){F1H(Wt,K1,32u,32u,am,Up,am,am,0u,at,tw,ctx);_W3 if(i21)SQ1 q1s;ad StW(Ul,oA);Lu if(t+uAc<nP2){N6 myNxt=(t+uAc)*2u+sub Lp lbN=myNxt/hMC Lp pN=myNxt-lbN*hMC Lp colAN=(pN==0u)?0u:pN;if(i21)LQ1(Ul,sEl,lbN,colAN,mC);ad LdW(Ul,Ln(lbN)Nu(colAN)Nr);_W2 SpS(tA0,0u,32u,am,1u,32u,32u,Up,ctx);aPS=am;}ad{q69}I7 _W3 if(i21)SQ1 q1z;ad StW(UE,oB);}ad{J3(tA0,K1,32u,32u,am);J3(tB0,K1,32u,32u,am);_W3 if(i21){SQ1 q1s;SQ1 q1z;}ad{StW(Ul,oA);StW(UE,oB);}}Lu}}ad{N6 pPS=cLS>>1u Lp pTB=hMC/pPS;G_ _B Df st1R={j2,j4},st1I={j4,j4};_B Qe(1u,M,at,st1R,st1I);li(Nd nT2;t LF){N6 myA=t*2u+sub Lp lbA=myA/pTB Lp pBaseA=(myA-lbA*pTB)*pPS;if(i21)ZL1(Ul,Us,N);ad LdZ(Ul,Us,N,q64);if(uPr&&(t+uAc<nT2)){K5 N6 lbB=myB/pTB Lp pBaseB=(myB-lbB*pTB)*pPS;if(i21)ZL1(UE,Yf,N);ad LdZ(UE,Yf,N,q64);_W2 F1P(Wt,N,Um,Up,YL,am,Wi);O4{j2,j4},wI={j4,j4};li(Nk){N6 pI=pBaseA+dPair;if(pI!=0u){if(Nh)_B Qe(pI,M,at,wR,wI);ad{B4}}Ew}li(Nk){N6 pI=pBaseB+dPair;if(pI!=0u){if(Nh)_B Qe(pI,M,at,wR,wI);ad{B4}}GE Z2P q3z(lbB,b0,pI,Bh,N,M,mC,hMC,hSE,q64,i21,h,hT,wR,wI,tB0+u0,tB0+K2+u0,tB0+K1+u0,tB0+K3+u0,tB0+u1,tB0+K2+u1,tB0+K1+u1,tB0+K3+u1,ctx,hBf,rvI);}F1P(Wt,N,Um,am,Up,am,am,Wi);_W3 if(i21){ZS1(Ul,Us,N);ZS1(UE,Yf,N);}ad{StZ(Ul,Us,N,q64);StZ(UE,Yf,N,q64);}}ad{_W2 J3(tA0,N,N1,N2,at);O4{j2,j4},wI={j4,j4};li(Nk){N6 pI=pBaseA+dPair;if(pI!=0u){if(Nh)_B Qe(pI,M,at,wR,wI);ad{B4}}Ew}J3(tA0,N,N1,N2,am);_W3 if(i21)ZS1(Ul,Us,N);ad StZ(Ul,Us,N,q64);}Lu}}}JQ}Gr if(iSq){HK}q2h(i21){Ix}ad{_B VM(wsA,wsB,wS0,nB0,mC,N,cid,uc,ub,ub+K4,ub+K8);}Gr if(aid<uAc&&N!=mC){HJ _WV}if(aid<uAc){if(mC==K2){li(Nd nT1 O7){BA _LW(tA0,wsA,wsOff)_LW(tB0,wsA,wsOff+1024ULL)_W2 F2K(Wt,am,Up,fMd,tw,ctx);StR2 q3z(Wt,wk0,iIx,oGm,myRow,N,b0,M,iSE);}}ad{ag q69 li(Nd nT1;t LF){B8 if(!aPS)_LW(tA0,wsA,wsOffA)if(uPr&&(t+uAc<nT1)){B7 _LW(tB0,wsA,wsOffB)_W2 F1H(Wt,mC,M1,M2,am,Up,am,am,fMd,aPS,tw,ctx);GT if(t+tStep<nT1){Jq N6 lbN=myNxt/nRB Lp rowN=(myNxt-lbN*nRB)*rLS;LK wsOffN=Ln(lbN)Nu(rowN)*Ln(mC);_LW(tA0,wsA,wsOffN)_W2 SpS(tA0,0u,M1,am,rLS,M1,M2,Up,ctx);aPS=am;}ad{q69}RcC(tB0,1u,q1f,fMd,ctx);StR q3z(tB0,wk0,iIx,oGm,myB,nRB,Zq,uZD);}ad{if(!aPS){_W2 F1S(tA0,mC,M1,M2,am,Up,am,am,fMd,tw,ctx);}ad{In FM1K(UJ+K3,tw,tw+K1,tw+K2,tw+K3,tw+q0h,am,N4);I1 RcC(tA0,0u,q1f,fMd,ctx);q69}GT}}}JQ}if(b0+cB0<B)_B qC(uc);}GO}q5g RunOz4Cube(YN,gn workspace,OS*td){RO4C q3z(field,h,out,workspace,td->B,UF,td->usedCores,td->usedCores,0u,2u,am);}an<Lx>_I u32 RunOz4CubeWs0(YN,OS*td){EL N6 YA,M q1j,uA=td->usedCores Lp uc=2u*uA;L9 N6 mC=uZD q3w:M PO inPl=(N==mC)||(N5 2u*mC)PO directH=(kCpx&&(N==mC))||(N5 2u*mC);LK elemB=kCpx?8ULL:(kFp16?2ULL:4ULL);LK sB O5(M)*elemB;LK slEl O5(mC);LK hSlEl O5(M);LK hPer=directH Ly(hSlEl*(kCpx?8ULL:4ULL))Lp minUa=(uA<8u)?uA:8u;u32 b=0u;ag firstCall=am;aE(b<B){u32 bestCb=0u,bestSlots=2u,bestUa=uA Lp rem=B-b Lp maxTry=(rem>5u)?4u:((rem>1u)?(rem-1u):0u);li(u32 ns=2u;ns>=1u&&bestCb==0u;--ns){LK slabB=Ln(uA)*Ln(ns)*kSB;li(u32 cb=maxTry;cb>=1u;--cb){IP LK hBat=(LP)?1ULL:Ln(cb);LK needData=inPl?(Ln(cb)*slEl*16ULL+hBat*hPer):(Ln(cb)*slEl*32ULL);if((slabB+needData)<=avail){bestCb=cb;bestSlots=ns;bestUa=uA;lL;}}}if(bestCb==0u){li(u32 cb=maxTry;cb>=1u;--cb){IP LK hBat=(LP)?1ULL:Ln(cb);LK needData=inPl?(Ln(cb)*slEl*16ULL+hBat*hPer):(Ln(cb)*slEl*32ULL);if(avail>=needData+Ln(minUa)*kSB){u64 fitUa=(avail-needData)/kSB;if(fitUa>Ln(uA))fitUa=Ln(uA);bestCb=cb;bestSlots=1u;bestUa=O6(fitUa);lL;}}}if(bestCb==0u)lL;gn fP=_R<gn>(_R<_GB>(field)+Ln(b)*sB);gn oP=_R<gn>(_R<_GB>(out)+Ln(b)*sB);gn wP=_R<gn>(_R<_GB>(out)+Ln(b+bestCb)*sB);gn hP=_R<gn>(_R<_GB>(h)+((LP)Ly Ln(b)*sB));RO4C q3z(fP,hP,oP,wP,bestCb,N,M,(LP)?1u:bestCb,uA,bestUa,bestCb,bestSlots,firstCall,at);firstCall=at;if ASCEND_IS_AIV{Gr}b+=bestCb;}e7 b;}
}
lY m15f{
#define bI static __aicore__ inline
#define bN static __aicore__ __attribute__((noinline))
#define b6(x) static_cast<W>(x)
#define b3(x) static_cast<Z>(x)
#define b2(x) static_cast<uint16_t>(x)
#define b1(x) static_cast<Y>(x)
#define b9(x) static_cast<F>(x)
#define bF(x) b9(static_cast<int32_t>(x))
#define bE(e) SetFlag<e9::e>(EVENT_ID0);WaitFlag<e9::e>(EVENT_ID0)
#define bZ(p,r) vector_dup(p,0.f,r,1,1,8,0)
#define b8 1,1,1,8,8,8
#define b4 1,1,8,8
#define bL(i,n) for(Z i=0;i<(n);++i)
#define bT template<typename D>
#define bS(a,b) Sync##a##to##b()
#define bR(a,b,c) i4(a,b,0,1,b2(c),0,0)
#define bW(a,b,c) jh(a,b,0,1,b2(c),0,0)
#define bK(a,b,c) hJ<F>(a,b,1,c,c,c)
#define bO(a,b,c) iJ<F>(a,b,1,c,c,c)
#define b0(x) bZ(r0+(x)-64,1);bZ(i0+(x)-64,1);PBV()
#define bH by bool kC=h4<D,void>::value,kH=h4<D,half>::value
#define bQ PipeBarrier<PIPE_ALL>()
#define bU SetHF32Mode(at);set_mask_norm();bQ
#define bV(a,b) (((a)>(b))?(b):(a))
#define bX(p,m,f) ffts_cross_core_sync(p,AscendC::GetffstMsg(m,AscendC::f))
#define bP M r0,M i0,M r1,M i1,M cR,M cI,M hR,M hI,M wR,M wI,M sc,M t6,M t1
#define bA r0,i0,r1,i1,cR,cI,hR,hI,wR,wI,sc,t6,t1
#define jD ;PBV();
#define jE ;bS(MTE2,V);
#define jF M1W0Bar(uc);
#define jG ,B,N,M0,Bh,uc
#define jH bS(V,MTE2)
#define jI r0,i0,
#define jJ bS(V,S)
#define jK bS(S,V)
#define jL bS(V,MTE3)
#define jM bA,N,PN,pN,
#define jN *(kC?2ULL:1ULL)
#define jP bA,M0,PM
#define jQ bN void
#define jR e7 true;}
#define jS bL(r,N)
#define jT jI r1,i1
#define jU (gm)+of
#define jV ;if by
#define jW ;}else
#define jX bI void
#define jY e8<E>
#define jZ gn f,gn h,gn 
#define J0 h4<D,half>::value
#define J1 b6(N)*M0
#define J2 ,dE,dO
#define J4 r*M0+c]
#define J5 16u,16u
#define J6 BS(jP,pM)
#define J7 M r0,M i0,
#define J8 ;using 
#define J9 at,1.f
#define Ja e8<e4
#define Jb jI st J2
#define Jc f,h,o jG,
#define Jd ,Z N,Z M0,Z
#define Je id=b3(GetBlockIdx())
#define Jf =e8<M>(512ULL)
#define Jh if(N!=M0)
ld F=ab J8 Z=u32 J8 W=u64 J8 Y=k_ J8 M=es J8 E=e4 F*J8 H=Ry J8 U=dx;jX BM(){SyncMTE3toV();bE(MTE3_S);bE(gA);}bT bN F SM(e4 ak*p,W o0,W ln,Z st,F*pR=lq,F*pI=lq,F*pQ=lq){by ag kH=J0;M ub Jf,bf=ub+lJ,uS=ub+4096,uQ=ub+6144,tB=ub+ly;eq hb=UHP(ub+10240);Gv bZ(ub,32);if(pQ){bZ(uS,32);bZ(uQ,32);}jD F mx=0.f,tR=0.f,tI=0.f,tQ=0.f;li(W o=o0;o<ln;o+=st){Z cl=b3(bV(ln-o,nx)),c6=cl q4v;if(c6){jH jV(kH){bR(hb,e8<H>(p)+o,c6>>4)jE tF(bf,hb,b1(c6>>6))jD}ad{bR(bf,jY(p)+o,c6>>3)jE}if(c6<lJ)bZ(bf+c6,b1((lJ-c6)>>6))jD if(pQ){vadd(uS,uS,bf,32,b8);vmul(tB,bf,bf,32,b8)jD vadd(uQ,uQ,tB,32,b8);}vabs(bf,bf,32,b4)jD ym(ub,ub,bf,32,b8)jD}li(Z i=c6;i<cl;++i){F v=kH?b9(e8<H>(p)[o+i]):jY(p)[o+i];if(pQ){if(i&1u)tI+=v;ad tR+=v;tQ+=v*v;}if(v<0.f)v=-v;if(!(v<=mx))mx=v;}}li(Z h=16;h;h>>=1){ym(ub,ub,ub+(h<<6),b1(h),b8);if(pQ){vadd(uS,uS,uS+(h<<6),b1(h),b8);vadd(uQ,uQ,uQ+(h<<6),b1(h),b8);}jD}jJ;bL(i,64){F v=ub[i];if(!(v<=mx))mx=v;if(pQ){if(i&1u)tI+=uS[i];ad tR+=uS[i];tQ+=uQ[i];}}if(pQ){*pR=tR;*pI=tI;*pQ=tQ;}e7 mx;}bT bN ag CF(jZ ws,Z B Jd Bh,Z uc,Z id){Kl F nm=bF(N)*bF(M0),th=(kC?45.f:(kH?400.f:90.f))/nm;bU;W sc=J1 jN;F xR=0.f,xI=0.f,xQ=0.f,hR=0.f,hI=0.f,hQ=0.f;F xm=SM<S>(f,b6(id)*nx,b6(B)*sc,uc*lJ,&xR,&xI,&xQ),hm=SM<S>(h,b6(id)*nx,b6(Bh)*sc,uc*lJ,&hR,&hI,&hQ);M rb Jf;E wf=jY(ws);rb[0]=xm;rb[1]=hm;rb[2]=xR;rb[3]=xI;rb[4]=xQ;rb[5]=hQ;bS(S,MTE3);bW(wf+id*8,rb,1);jF bR(rb,wf,uc);bS(MTE2,S);F gx=0.f,gh=0.f,aR=0.f,aI=0.f,sX=0.f,sH=0.f;bL(c,uc){F vx=rb[c*8],vh=rb[c*8+1],rr=rb[c*8+2],ri=rb[c*8+3];if(!(vx<=gx))gx=vx;if(!(vh<=gh))gh=vh;aR+=(rr<0.f?-rr:rr);aI+=(ri<0.f?-ri:ri);sX+=rb[c*8+4];sH+=rb[c*8+5];}jF if(!(gx<=1e28f&&gh<=1e28f))e7 at;if(gx*gh<=th)e7 am;if(gx<=1e12f&&gh<=1e12f&&!kH){F nX=bF(B)*nm*(kC?2.f:1.f),nH=bF(Bh)*nm*(kC?2.f:1.f);F rX=sX/nX,rH=sH/nH,mX P_(kC){F uR=aR/(.5f*nX),uI=aI/(.5f*nX);mX=.5f*(uR*uR+uI*uI);}ad{F uA=(aR+aI)/nX;mX=uA*uA;}F tR=(kC?40.f:60.f)/nm,tG=(kC?2000.f:2500.f)/nm;if(mX<=.25f*rX&&rX>=0.f&&rH>=0.f&&rX*rH<=tR*tR&&gx*gh<=tG)e7 am;}e7 at;}bI Z BP(Z L,ag&p2){p2=(L>=64&&(L&(L-1))==0);if(p2)e7 L;Z p=64;aE(p<2*L-1)p<<=1;e7 p;}jX CS(Z k2,Z L,F&c,F&s){ag ns=(k2>=L);Z k1=ns?(2*L-k2):k2;ag nc=(2*k1>L);Z kq=nc?(L-k1):k1;ag sw=(4*kq>L);F th=(sw?(1.5707963267948966f*bF(L-2*kq)):(3.1415926535897932f*bF(kq)))/bF(L),u=th*th,c0=1.f+u*(-.5f+u*(4.16666666667e-2f+u*(q5c(q32)))),s0=th*(1.f+u*(q51(q63(q2o))));c=sw?s0:c0;s=sw?c0:s0;if(nc)c=-c;if(ns)s=-s;s=-s;}bT jQ BI(M t6,M t1,U dE,U dO,U iI,U gI,Z dI){by ag kH=J0;Gv bR(t6,(E)(Tw64W64Holder<0>::oQ),112);li(Z q=1;q<4;++q)bL(j,4){F cv,sv;M1FastTw64(q*j,16,at,cv,sv);bL(w,8){t1[((q-1)*2)*32+j*8+w]=cv;t1[((q-1)*2+1)*32+j*8+w]=sv;}}bL(k,lw){dE[k]=k*8;dO[k]=k*8+4;iI[2*k]=k*4;iI[2*k+1]=(dI+k)*4;}bL(k,8)bL(j,64)gI[k*64+j]=j*(kH?jv:j1)+k*4 jE jK;}bT jQ DI(M r,M i,M st,U dE,U dO,Z n){Z n6=(n+63)q4v;li(Z o=0;o<n6;o+=lw){Y rp=b1(bV(n6-o,ju)>>6);Z ba=M1Addr(st+2*o);h8(U32P(r+o),dE,ba,8,rp);h8(U32P(i+o),dO,ba,8,rp);}PBV();}bT jQ IN(M st,M r,U iI,Z n){Z n6=(n+63)q4v;li(Z o=0;o<n6;o+=lw)h8(U32P(st+2*o),iI,M1Addr(r+o),8,b1(bV(n6-o,ju)>>5))jD}jQ CM(M dR,M dI,M aR,M aI,M bR,M bi,Z n,M sc){M t0=sc,t1=sc+lG,t2=sc+lE,t3=sc+1536;li(Z o=0;o<n;o+=lG){Y rp=b1(bV(n-o,jC)>>6);aA(t0,aR+o,bR+o,rp,b8);aA(t1,aI+o,bi+o,rp,b8);aA(t2,aR+o,bi+o,rp,b8);aA(t3,aI+o,bR+o,rp,b8)jD aX(dR+o,Ye,rp,b8);aK(dI+o,ZD,rp,b8)jD}}jQ BS(bP,Z L,Z P,ag p2){cM(wR,wI,P,sc);if(p2)e7;Z lp=(L+63)q4v;bZ(cR,b1(lp>>6));bZ(cI,b1(lp>>6));bZ(r0,b1(P>>6));bZ(i0,b1(P>>6))jD jJ;bL(k,L){Z k2=b3((b6(k)*k)%b6(2*L));F c,s;CS(k2,L,c,s);cR[k]=c;cI[k]=s;if(!k){r0[0]=1.f;i0[0]=0.f jW{r0[k]=c;i0[k]=-s;r0[P-k]=c;i0[P-k]=-s;}}jK;JS F ip=1.f/bF(P);gy(hR,r0,ip,b1(P>>6),b4);gy(hI,i0,ip,b1(P>>6),b4)jD}jQ B1(bP,Z L,Z P,ag p2,ag iv,F sl){if(p2){bj(jT,wR,wI,L,iv,sc,t6,t1);if(sl!=1.f){Y rp=b1(L>>6);gy(r0,r0,sl,rp,b4);gy(i0,i0,sl,rp,b4)jD}e7;}Z lp=(L+63)q4v;Y rL=b1(lp>>6);if(iv){gy(i0,i0,-1.f,rL,b4)jD}CM(jI jI cR,cI,lp,sc);if(P>lp){Y rZ=b1((P-lp)>>6);bZ(r0+lp,rZ);bZ(i0+lp,rZ)jD}JS CM(jI jI hR,hI,P,sc);bj(jT,wR,wI,P,am,sc,t6,t1);CM(jI jI cR,cI,lp,sc);if(iv){if(sl!=1.f)gy(r0,r0,sl,rL,b4);gy(i0,i0,-sl,rL,b4)jD}q2h(sl!=1.f){gy(r0,r0,sl,rL,b4);gy(i0,i0,sl,rL,b4)jD}}bT jX LR(e4 ak*gm,W of,Z M0,J7 M st,U dE,U dO){bH;Z mp=(M0+63)q4v jV(kC){bZ(st+2*mp-lj,2)jD jH;bK(st,jY jU,2*M0)jE DI<D>(Jb,M0)jW{bZ(r0+mp-64,1);bZ(i0,b1(mp>>6))jD jH;bS(S,MTE2)jV(kH){eq hs=UHP(st);e_(hs,e8<H>jU,1,M0,M0,M0)jE Z m6=M0 q4v;if(m6){tF(r0,hs,b1(m6>>6))jD}if(m6<M0){jJ;li(Z k=m6;k<M0;++k)r0[k]=b9(hs[k]);jK;}}ad{bK(r0,jY jU,M0)jE}}}bT jX SR(e4 ak*gm,W of,Z M0,J7 M st,U iI){bH jV(kC){IN<D>(st,r0,iI,M0);jL;bO(jY jU,st,2*M0)jW q36(kH){eq hs=UHP(st);Z m6=M0 q4v;if(m6){tM(hs,r0,b1(m6>>6))jD}if(m6<M0){jJ;li(Z k=m6;k<M0;++k)hs[k]=b_(r0[k]);bS(S,MTE3)jW jL;iJ<ae>(e8<H>jU,hs,1,M0,M0,M0)jW{jL;bO(jY jU,r0,M0);}BM();}bT jQ R3(jZ o,Z B Jd Bh,Z uc,ag nm){Z Je;if(id>=uc)e7;Kl bU;M u Jf,r0=u,i0=u+lG,r1=u+lE,i1=u+1536,wR=u+lJ,wI=u+2560,hR=u+3072,hI=u+3584,cR=u+4096,cI=u+4352,sc=u+4608,t6=u+6656,t1=u+7552,st=u+7744,pR=u+8256,pI=u+24640,hB=u+41024;U dE=U32P(u+45120),dO=dE+lw,iI=dO+lw,gI=iI+lG;BI<D>(t6,t1 J2,iI,gI,lG);ag pM=at,pN=at;Z PM=BP(M0,pM),PN=BP(N,pN),mP=(M0+63)q4v,nP=(N+63)q4v;F iv=nm?(1.f/(bF(N)*bF(M0))):1.f;W sl=J1 jN;if(N==M0)J6;li(Z b=id;q5e uc){Jh J6;jS{LR<D>(f,b6(b)*sl+b6(r)*M0 jN,M0,Jb);B1(jP,pM,J9);jJ;bL(c,M0){pR[J4=r0[c];pI[J4=i0[c];}jK;}Jh BS(bA,N,PN,pN);W hb=b6((Bh==1)?0u:b)*sl;by Z W0=kH?16:8,hp=W0*(kC?2:1);li(Z c0=0;c0<M0;c0+=W0){Z cw=bV(M0-c0,W0);bS(S,MTE2);jH;hJ<S>(e8<e6 S*>(hB),Ja S*>(h)+hb+b6(c0)jN,N,cw*(kC?2:1),M0*(kC?2:1),hp);bS(MTE2,S);bL(dc,cw){Z c=c0+dc;b0(nP);jJ;jS{r0[r]=pR[J4;i0[r]=pI[J4;}jK;B1(jM J9);jJ jV(kC)jS{F ar=r0[r],ai=i0[r],xr=hB[r*hp+2*dc],xi=hB[r*hp+2*dc+1];r0[r]=ar*xr-ai*xi;i0[r]=ar*xi+ai*xr jW jS{F hv=kH?b9(UHP(hB)[r*hp+dc]):hB[r*hp+dc];r0[r]*=hv;i0[r]*=hv;}jK;B1(jM am,iv);jJ;jS{pR[J4=r0[r];pI[J4=i0[r];}jK;}}Jh J6;jS{b0(mP);jJ;bL(c,M0){r0[c]=pR[J4;i0[c]=pI[J4;}jK;B1(jP,pM,am,1.f);SR<D>(o,b6(b)*sl+b6(r)*M0 jN,M0,jI st,iI);}}}bT jX L4(M st,gn gm,W of,Z ln,M tp){jH jV(J0){eq hs=UHP(tp);e_(hs,e8<H>jU,1,ln,ln,ln)jE tF(st,hs,b1((ln+63u)>>6))jD}ad{bK(st,jY jU,ln)jE}}bT jX S4(gn gm,W of,M st,Z ln,M tp){q36(J0){eq hs=UHP(tp);tM(hs,st,b1((ln+63u)>>6))jD jL;iJ<ae>(e8<H>jU,hs,1,ln,ln,ln)jW{jL;bO(jY jU,st,ln);}BM();}bT jX LH(gn h,W hb Jd c,M st,M dR,M dI,M sc,U gI){bH J8 S=au bx<kC,F,D>::pp;by Z al=kC?4:(kH?16:8),sh=kC?2:(kH?4:3),w=kC?2:1;e4 S*hS=Ja S*>(h)+hb;if((M0&(al-1))==0){Z cb=c&~(al-1),cs=c&(al-1)jV(kH){eq pS=UHP(st);U g0=gI+(cs&7u)*jv;Z o8=cs&8u;li(Z y=0;y<N;y+=lj){Z cr=bV(N-y,jy);jH;i4(pS,hS+b6(y)*M0+cb,0,b2(cr),1,b2((M0-jw)>>4),0)jE tF(sc,pS,b1((cr*jw+63u)>>6))jD li(Z d=0;d<cr;d+=64){Z dn=bV(cr-d,jv);ik(q1m((j8<<dn)-j8));h8(U32P(dR+y+d),g0,M1Addr(sc+d*jw+o8),8,1);}Pb jD}}ad{U g0=gI+(cs*w)*jv,g1=g0+jv;li(Z y=0;y<N;y+=lw){Z cr=bV(N-y,ju);jH;i4(st,jY(hS)+b6(y)*M0*w+cb*w,0,b2(cr),1,b2((M0-al)>>sh),0)jE li(Z d=0;d<cr;d+=64){Z dn=bV(cr-d,jv);ik(q1m((j8<<dn)-j8));Z ba=M1Addr(st+d*8u);h8(U32P(dR+y+d),g0,ba,8,1)jV(kC)h8(U32P(dI+y+d),g1,ba,8,1);}Pb jD}}}ad{q36(kH){eq pS=UHP(st);li(Z y=0;y<N;y+=lj){Z cr=bV(N-y,jy);jH;copy_gm_to_ubuf_align_b16(pS,hS+b6(y)*M0+c,0,b2(cr),2u,0,0,(M0-1u)*2u,0)jE tF(sc,pS,b1((cr*jw+63u)>>6))jD li(Z d=0;d<cr;d+=64){Z dn=bV(cr-d,jv);ik(q1m((j8<<dn)-j8));h8(U32P(dR+y+d),gI,M1Addr(sc+d*jw),8,1);}ik(jA,iO)jD}}ad{li(Z y=0;y<N;y+=lw){Z cr=bV(N-y,ju);jH;copy_gm_to_ubuf_align_b32(st,jY(hS)+(b6(y)*M0+c)*w,0,b2(cr),w*4u,0,0,(M0-1u)*w*4u,0)jE li(Z d=0;d<cr;d+=64){Z dn=bV(cr-d,jv);ik(q1m((j8<<dn)-j8));Z ba=M1Addr(st+d*8u);h8(U32P(dR+y+d),gI,ba,8,1)jV(kC)h8(U32P(dI+y+d),gI+jv,ba,8,1);}ik(jA,iO)jD}}}}bT jX LC(gn h,W hb Jd c,M st,M r1,M i1,J7 Z n6,M sc,U gI){bH;bZ(r1+n6-64,1);bZ(i1+n6-64,1)jD LH<D>(h,hb,N,M0,c,st,r1,i1,sc,gI)jV(kC)CM(jI jT,n6,sc);ad{aA(r0,r0,r1,b1(n6>>6),b8);aA(i0,i0,r1,b1(n6>>6),b8)jD}}jQ WT(E dR,E dI,E sR,E sI,J7 M r1,M i1,Z cB,Z R,Z C0,Z sP,Z dP,W sl,Z id,Z uc){Z nR=(R+15)>>4,nC=(C0+15)>>4,tt=cB*nR*nC;li(Z t=id;t<tt;t+=uc){Z bc=t/(nR*nC),rm=t%(nR*nC),rB=(rm/nC)*16,cB0=(rm%nC)*16,tr=bV(R-rB,jw),tc=bV(C0-cB0,jw),tr8=(tr+7)&~7u,tc8=(tc+7)&~7u;W so=b6(bc)*sl+b6(rB)*sP+cB0,df=b6(bc)*sl+b6(cB0)*dP+rB;jH;i4(r0,sR+so,0,b2(tr),b2(tc8>>3),b2((sP-tc8)>>3),b2((16-tc8)>>3));i4(i0,sI+so,0,b2(tr),b2(tc8>>3),b2((sP-tc8)>>3),b2((16-tc8)>>3))jE aq(r1,r0,J5);aq(i1,i0,J5);jL;jh(dR+df,r1,0,b2(tc),b2(tr8>>3),b2((16-tr8)>>3),b2((dP-tr8)>>3));jh(dI+df,i1,0,b2(tc),b2(tr8>>3),b2((16-tr8)>>3),b2((dP-tr8)>>3));BM();}}bT jQ R5(jZ o,gn ws,Z B Jd Bh,Z uc,Z cB,Z wsS,ag nm){Z Je;if(id>=uc)e7;bH;bU;M u Jf,r0=u,i0=u+4096,r1=u+ly,i1=u+12288,wR=u+16384,wI=u+20480,hR=u+24576,hI=u+28672,cR=u+32768,cI=u+34816,sc=u+36864,t6=u+38912,t1=u+39808,st=u+40000;U dE=U32P(u+44096),dO=dE+lw,iI=dO+lw,gI=iI+lG;BI<D>(t6,t1 J2,iI,gI,4096);ag pM=at,pN=at;Z PM=BP(M0,pM),PN=BP(N,pN),mP=(M0+7)&~7u,nP=(N+7)&~7u,n6=(N+63)q4v,m6=(M0+63)q4v;W slA=b6(N)*mP,slB=b6(M0)*nP,se=(slA>slB)?slA:slB,is=J1 jN;E wf=jY(ws),aR=wf,aI=wf+wsS,bR=wf+lf*wsS,bI2=wf+3ULL*wsS;F iv=nm?(1.f/(bF(N)*bF(M0))):1.f;Z rg=1;if(uc>1){Z eB=kC?8:(kH?2:4),g=32,a=(M0*eB)&31u;aE(a){Z t=g%a;g=a;a=t;}rg=32/g;}if(N==M0)J6;li(Z b0=0;q5z cB){Z c0=bV(B-b0,cB);Jh J6;li(Z ix=id;ix<c0*N;ix+=uc){Z bc=ix/N,r=ix%N;LR<D>(f,b6(b0+bc)*is+b6(r)*M0 jN,M0,Jb);B1(jP,pM,J9);W wo=b6(bc)*se+b6(r)*mP;jL;bW(aR+wo,r0,mP>>3);bW(aI+wo,i0,mP>>3);BM();}jF WT(bR,bI2,aR,aI,jT,c0,N,M0,mP,nP,se,id,uc);jF Jh BS(bA,N,PN,pN);li(Z ix=id;ix<c0*M0;ix+=uc){Z bc=ix/M0,c=ix%M0,bh=(Bh==1)?0u:(b0+bc);W wo=b6(bc)*se+b6(c)*nP;b0(n6);jH;bR(r0,bR+wo,nP>>3);bR(i0,bI2+wo,nP>>3)jE B1(jM J9);LC<D>(h,b6(bh)*is,N,M0,c,st,r1,i1,jI n6,sc,gI);B1(jM am,iv);jL;bW(bR+wo,r0,nP>>3);bW(bI2+wo,i0,nP>>3);BM();}jF WT(aR,aI,bR,bI2,jT,c0,M0,N,nP,mP,se,id,uc);jF Jh J6;ag s1=(c0==1u&&(N%rg)!=0u);Z rF=rg;if(s1){W rB0=b6(M0)*(kC?8ULL:(kH?2ULL:4ULL));Z o0=b3((b6(b0)*N*rB0)&31ULL);li(Z q=1;q<=rg;++q)if(((o0+b3((b6(q)*rB0)&31ULL))&31u)==0u){rF=q;break;}if(rF>N)rF=N;}Z nG=s1?(1u+((N>rF)?((N-rF+rg-1u)/rg):0u)):(N/rg);li(Z g=id;g<c0*nG;g+=uc){Z bc=g/nG,gi=g%nG,rBeg=s1?((gi==0u)?0u:(rF+(gi-1u)*rg)):(gi*rg),rEnd=s1?((gi==0u)?rF:bV(rBeg+rg,N)):(rBeg+rg);li(Z r=rBeg;r<rEnd;++r){W wo=b6(bc)*se+b6(r)*mP;b0(m6);jH;bR(r0,aR+wo,mP>>3);bR(i0,aI+wo,mP>>3)jE B1(jP,pM,am,1.f);SR<D>(o,b6(b0+bc)*is+b6(r)*M0 jN,M0,jI st,iI);}}if(b0+cB<B)jF}}bT bI ag D15(jZ o,gn ws,OS*td){Z bm=td->gG,YA,M0 q1j,uc=OX,Je;if(bm==3){R3<D>(Jc Oj 0);jR if(bm==5){R5<D>(f,h,o,ws jG,td->l6,td->l7,Oj 0);jR if(td->tileM==1&&!td->nO){bH J8 S=au bx<kC,F,D>::pp;F th=(kC?45.f:(kH?400.f:90.f))/(bF(N)*bF(M0));if(bm==1&&id<uc&&N>=8&&N<=lj&&M0>=8&&M0<=lj){ag ok=at;if(B<=uc){if(id<B){bU;W sc=J1 jN,bh=(Bh==1)?jA:b6(id);F xm=SM<S>(f,b6(id)*sc,b6(id+1)*sc,lJ),hm=SM<S>(h,bh*sc,(bh+1)*sc,lJ);bQ;ok=(xm<=1e28f&&hm<=1e28f&&xm*hm<=th);}}ad{ok=CF<D>(Jc id);}if(ok){if(kC&&N==j1 PV j1){q36(kC)yq::RunC64_32_V3(f,h,o,td)jW if(N==jv PV jv)RunExactSqRaw<D,jv>(f,h,o,B,jv,Bh,uc,1u,at);q2h(N<=jv&&M0<=jv&&N!=M0)RunSmallRectRaw<D>(Jc at);q2h((kC&&((N==jv PV jy)||(N==jy PV jv)))||(!kC&&((N==jv PV jy)||(N==jy PV jy))))RunMid128x64Raw<D>(Jc at);ad R3<D>(Jc at);jR}q2h(bm==2&&id<uc&&N>=16&&N<=lJ&&M0>=16&&M0<=lJ){if(CF<D>(f,h,ws jG,id)){R5<D>(f,h,o,ws jG,td->l6,td->l6*N*M0,at);jR}q2h(!bm&&id<uc&&N>=2&&N<=lJ&&M0>=2&&M0<=lJ){if(CF<D>(f,h,ws jG,id)){W sb=J1*(kC?lP:(kH?lf:lv));if(N<=lw&&M0<=lw&&J1<=n5&&(uc==1||(sb&31ULL)==0))R3<D>(Jc at);ad R5<D>(f,h,o,ws jG,td->l6,td->l7,at);jR}}e7 at;}bT bI ag D2(jZ o,gn ws,OS*td){q36(!J0){if(!td->nO){by ag kC=h4<D,RA;Z uc=2*OX,YA,M0 q1j;ag uZ=(!kC&&N<=lJ&&M0<=4096);Z mC=uZ?(M0>>1):M0;gn sb=(ot!=0)?o:ws;if l9{Z Je,fs=CF<D>(f,h,sb jG,id)OD;if(!id){U rb=e8<U>(j9);rb[0]=fs;bS(S,MTE3);bW(Ja Z*>(sb),rb,1);}jF bX(i6,2u,lD);ao(le::lF);bQ;if(!fs){Z mOz=(!kC&&M0>=jC)?(M0>>1u):M0;ag isOz=(N==ju||N==jC||N==jB||N==2048u)&&(mOz RL);if(ot==0){if(isOz){pc<D>(f,h,o,ws,td);e7 am;}W sw=b6(N)*mC*j5,mc=(lu<<20)/sw;if(mc<j8)mc=j8;Z cb=b3(bV(b6(B),mc));cy::xaC<D>(f,h,o,ws,B,N,M0,Bh,at,uZ,cb,uc,b6(cb)*N*mC)jW{ag useOzW=isOz&&!(!kC PV Pk);Z b=useOzW?OV<D>(f,h,o,td):0u;if(b<B){Z gN=1u;aE(4u*N*mC>gN*16384u)gN<<=1u;if(N>=64u&&N<=512u&&mC>=64u&&mC<=512u&&b6(N)*mC<=131072ULL&&uc>=gN&&gN<=(N>>3u)){Pi<D>(f,h,o,b,B,N,M0,Bh,uZ,uc);b=B;}q2h(kC&&!uZ&&N==512u&&mC==512u&&uc>=32u){ub_tail_ws0::RunC64_512_Ws0(f,h,o,b,B,Bh,uc);b=B;}}W sB=b6(N)*mC*lP,hB=J1*(kC?lP:lv);aE(B-b>=5u){Z cb=(B-b)/5u;if(cb>4u)cb=4u;gn fP=e8<gn>(Ja Y*>(f)+b6(b)*sB);gn oP=e8<gn>(Ja Y*>(o)+b6(b)*sB);gn wP=e8<gn>(Ja Y*>(o)+b6(b+cb)*sB);gn hP=e8<gn>(Ja Y*>(h)+((Bh==1)?jA:b6(b)*hB));cy::xaC<D>(fP,hP,oP,wP,cb,N,M0,(Bh==1)?1u:cb,at,uZ,cb,uc,b6(cb)*N*mC);jF b+=cb;}li(;b<B;++b){Z xl0=(mC<=64)?((N<64)?N:64):((mC==lj)?((N<32)?N:32):((mC==lw)?((N<16)?N:16):((N<8)?N:8)));aE(xl0>8&&(N/xl0)<uc)xl0>>=1;ag ok1=(mC<=lG&&N>=8&&(B-b)>=2u&&((B-1u-b)>=2u||((((N/xl0)+uc-1u)/uc)*xl0*2u*mC<=13056u)));if(ok1)cy::xaW1<D>(f,h,o,b,B,N,M0,Bh,uZ,uc);ad cy::xaW0<D>(f,h,o,b,B,N,M0,Bh,uZ,uc);if(b+1<B)jF}}jR}ad{bQ;ao(le::lD);bX(i9,0u,la);ao(le::la);bQ;dcci(lq,ENTIRE_DATA_CACHE);Z fs=*e8<af e4 aC Z*>(sb);bQ;bX(i9,0u,la);ao(le::la);bX(i6,2u,lF);bQ;if(!fs){Z mOz=(!kC&&M0>=jC)?(M0>>1u):M0;if((N==ju||N==jC||N==jB||N==2048u)&&(mOz RL)){if(ot==0u)pc<D>(f,h,o,ws,td);q2h(!(!kC PV Pk))(ak)OV<D>(f,h,o,td);}e7 am;}}}}e7 at;}
#undef bI
#undef bN
#undef b6
#undef b3
#undef b2
#undef b1
#undef b9
#undef bF
#undef bE
#undef bZ
#undef b8
#undef b4
#undef bL
#undef bT
#undef bS
#undef bR
#undef bW
#undef bK
#undef bO
#undef b0
#undef bH
#undef bQ
#undef bU
#undef bV
#undef bX
#undef bP
#undef bA
}lY hhs256_fp16{Eg
#define h2A gq gJ((iK)) inline
#define A0(p,q,e) set_flag(PIPE_##p,PIPE_##q,EVENT_ID##e)
#define A1(p,q,e) wait_flag(PIPE_##p,PIPE_##q,EVENT_ID##e)
#define A2(c,a,b,i) mad(c,a,b,128,128,128,0,0,0,i)
#define A9 h9<PIPE_M>()
#define Aa h9<PIPE_V>()
#define A3(d,s,ds) copy_matrix_cc_to_gm(d,s,0,128,128,ds,128,0,QuantMode_t::F322F16,0,at,true)
#define A4(d,s) copy_matrix_cc_to_cbuf(d,s,0,128,128,128,128,0,QuantMode_t::F322F16,0,at,at)
#define A5(d,s,m) copy_gm_to_cbuf_multi_nd2nz_b16(d,s,0,1,m,m,0,m,m,1,0)
#define A6(d,s) load_cbuf_to_cb(d,s,0,64,1,0,0,at,inc)
#define A7(d,s) load_cbuf_to_ca(d,s,0,64,1,0,0,true,inc)
#define Ab(d,s,n) i4(d,s,0,1,n,0,0)
#define Ac(d,s,n) jh(d,s,0,1,n,0,0)
#define Ad(d,a,b,r) vadd(d,a,b,r,1,1,1,8,8,8)
#define Ae(d,a,b,r) vsub(d,a,b,r,1,1,1,8,8,8)
#define Af(d,a,b,r) vmul(d,a,b,r,1,1,1,8,8,8)
#define Ag(d,a,r) vadds(d,a,zH,r,1,1,8,8)
#define Ah ik(iO,iO)
#define A8(a,b,c,d,e,f) A0(MTE1,M,e);A1(MTE1,M,e);A2(a,b,c,1);A9;A2(a,d,f,0);A0(M,FIX,e);A0(M,MTE1,e);A1(M,FIX,e)
P7 kP2=6.283185307179586476925286766559;P7 CS(j6 x){aE(x OM)x-=kP2;aE(x<Op)x+=kP2;j6 x2=x*x,t=x,s=x;li(int k=1;k<=14;++k){t=-t*x2/e5<j6>((2*k)*(2*k+1));s+=t;}e7 s;}P7 CC(j6 x){aE(x OM)x-=kP2;aE(x<Op)x+=kP2;j6 x2=x*x,t=1.0,s=1.0;li(int k=1;k<=14;++k){t=-t*x2/e5<j6>((2*k-1)*(2*k));s+=t;}e7 s;}aj by u16 D2H(j6 v){if(v==0.0)e7 0u;u16 sg=(v<0.0)?0x8000u:0u;j6 d=(v<0.0)?-v:v;int e=0;aE(d>=2.0){d*=0.5;++e;}aE(d<1.0&&e>-25){d*=2.0;--e;}int e15=e+15;if(e15>=31)e7 e5<u16>(sg|0x7BFFu);if(e15<=0){j6 m=d*1024.0;li(int i=0;i<1-e15;++i)m*=0.5;u32 mt=aM(m+0.5);e7 e5<u16>(sg|((mt>=jB)?0x0400u:mt));}u32 mt=aM((d-1.0)*1024.0+0.5);if(mt>=jB){mt=0u;++e15;if(e15>=31)e7 e5<u16>(sg|0x7BFFu);}e7 e5<u16>(sg|(aM(e15)<<10u)|mt);}kV lt(lG)yc{u16 c[lw];u16 s[lw];};aj by yc MkH256S(){yc t{};nV;i<ju;++i){j6 a=kP2*e5<j6>(i)/256.0;t.c[i]=D2H(CC(a)*0.0625);t.s[i]=D2H(CS(a)*0.0625);}e7 t;}an Rn H256SH{lt(lG)aj e4 by yc val=MkH256S();};an<Oq>lt(lG)e4 by yc H256SH<Tag>::val;aj h2A ak LA(Po d,Pa s){a5 m=0u;m OP m)l_(d+m*jz,s+m*ju,0,8,8,UD);}aj h2A ak LB2(q4b d,Pa s,u32 k,u32 n){a5 b=0u;b OP b)lO(d+b*jz,s+n*nq+(k*8u+b)*ju,0,8,16,Uu);}aj h2A ak LB1(q4b d,Pa s,u32 n){a5 b=0u;b OP b)lO(d+b*jz,s+n*mR+b*ju,0,8,8,Uu);}aj h2A ak Rev16(Oz d,Oz s,Oz t){Fs r P0 r){sL[r]=cx(s+r*ju+jy);dL[r]=cx(t+r*jw);}B2 q3c(UP,8,16,1);Aa;a5 b=0u;b OP b){o9;j P0 j){u32 v=b*jw+j,c=(v==0u)?0u:(jy-v);sL[j]=cx(t+c*jw);dL[j]=cx(d+j*jy+b*jw);}B2 q3c(UP,1,0,0);}Aa;}an<Oq=0>Oc q33 RunHHS256_Fp16(gn C1,gn h,OK,OS*td){by u16 F2=2u,F3=3u,F4=4u,F5=5u;a4 PB B,OI,uA=td->i_;if l8{Ij a4 aid RP;Pa lWc=e8<Pa q1g lWs=e8<Pa>(nD),*lX=e8<Pa>(Bu),*lM=e8<Pa>(Bt),*lX2=e8<Pa>(393216ULL);Po a0=e8<Po q1g a1=e8<Po>(nt);q4b b0=e8<q4b q1g b1=e8<q4b>(nt);q2y c0=e8<q2y q1g c1=c0+mR;Ry fG=cN ae*>(C1),*oG=cN ae q2w;w9;if(aid<B){A5(lX,fG+aB(aid)*nD,lw);A0(MTE2,MTE1,3);}ao(6u);if(aid>=B){if(uA>1u){En}q3e e7;}_EO(lWc,q2m oG,0,1,lJ,0,0,e5<pad_t>(0));A0(MTE2,MTE1,0);_EO(lWs,q2m(oG+nq),0,1,lJ,0,0,e5<pad_t>(0));A0(MTE2,MTE1,1);ag wcR=at,wsR=at;
#pragma unroll(1)
a5 b=aid;q5e uA){Ry oH=oG+aB(b)*nD;Pa cX=(b==aid)?lX:lX2;if(b>aid)A1(FIX,M,4);if(!wcR){A1(MTE2,MTE1,0);wcR=am;}LA(a0,lWc);LA(a1,lWc+mR);A1(MTE2,MTE1,3);FD A8(c0,a0,b0,a1,0,b1);A4(lM,c0);A0(FIX,M,0);A0(FIX,MTE1,0);A1(M,MTE1,0);LB2(b0,cX,0u,1u);LB2(b1,cX,1u,1u);HU A4(lM+mR,c1);A0(FIX,M,1);A0(FIX,MTE1,1);A1(M,MTE1,1);if(!wsR){A1(MTE2,MTE1,1);wsR=am;}LA(a0,lWs);LA(a1,lWs+mR);A1(FIX,M,0);HV A4(lM+nE,c0);A0(FIX,M,2);A0(FIX,MTE1,2);A1(M,MTE1,2);FD A0(MTE1,MTE2,4);A1(FIX,M,1);HW A4(lM+nq,c1);A0(FIX,M,3);A0(FIX,MTE1,3);A1(M,MTE1,3);A1(FIX,MTE1,0);A1(FIX,MTE1,1);LA(a0,lM);LA(a1,lM+mR);Gg A1(FIX,M,2);A8(c0,a0,b0,a1,0,b1);if(b==aid&&uA>1u){En q3e}A3(oH,c0,lj);A0(FIX,M,0);A1(M,MTE1,0);A6(b0,lWs);A6(b1,lWs+mR);A1(FIX,M,3);HU A3(oH+nE,c1,lj);A0(FIX,M,1);A1(M,MTE1,1);A1(FIX,MTE1,2);A1(FIX,MTE1,3);LA(a0,lM+nq);LA(a1,lM+nE);A1(FIX,M,0);HV A3(oH+mR,c0,lj);ay(i9,j7(0x02u,F3));A0(FIX,M,2);A1(M,MTE1,2);Gg A1(FIX,M,1);HW A3(oH+nq,c1,lj);ay(i9,j7(0x02u,F4));A0(FIX,M,3);A1(MTE1,MTE2,4);if(b+uA<B){A5(lX2,fG+aB(b+uA)*nD,lw);A0(MTE2,MTE1,3);}A1(M,MTE1,3);A1(FIX,M,2);A1(FIX,M,3);ao(F2);A5(lX,oH,lj);A5(lX+mR,oH+mR,lj);A0(MTE2,MTE1,0);A1(MTE2,MTE1,0);LA(a0,lX);LA(a1,lX+mR);LB1(b0,lWc,0u);LB1(b1,lWs,0u);A0(MTE1,M,0);A1(MTE1,M,0);A2(c0,a0,b0,1);A2(c1,a1,b1,1);A0(M,MTE1,0);ao(F5);A5(lX+nq,oH+nq,lj);A5(lX+nE,oH+nE,lj);A0(MTE2,MTE1,1);A1(M,MTE1,0);A1(MTE2,MTE1,1);LA(a0,lX+nq);LA(a1,lX+nE);A0(MTE1,M,1);A1(MTE1,M,1);A9;A2(c0,a1,b1,0);A2(c1,a0,b0,0);A0(M,FIX,0);A0(M,MTE1,1);A1(M,FIX,0);A4(lM,c0);A4(lM+nq,c1);A0(FIX,M,0);A0(FIX,MTE1,0);A1(M,MTE1,1);LB1(b0,lWc,1u);LB1(b1,lWs,1u);A0(MTE1,M,2);A1(FIX,M,0);A1(MTE1,M,2);A2(c0,a1,b1,1);A2(c1,a0,b0,1);A0(M,MTE1,2);A1(M,MTE1,2);LA(a0,lX);LA(a1,lX+mR);A0(MTE1,M,3);A1(MTE1,M,3);A9;A2(c0,a0,b0,0);A2(c1,a1,b1,0);A0(M,FIX,1);A0(M,MTE1,3);A1(M,FIX,1);A4(lM+mR,c0);A4(lM+nE,c1);A0(FIX,M,1);A0(FIX,MTE1,1);A1(M,MTE1,3);A1(FIX,MTE1,0);LB1(b0,lM,0u);LB1(b1,lM+nq,0u);A7(a0,lWc);A7(a1,lWs);A1(FIX,M,1);A8(c0,a0,b0,a1,0,b1);A3(oH,c0,lw);A0(FIX,M,0);A1(M,MTE1,0);A7(a0,lWc+mR);A7(a1,lWs+mR);HU A3(oH+nt,c1,lw);A0(FIX,M,1);A1(M,MTE1,1);A1(FIX,MTE1,1);LB1(b0,lM,1u);LB1(b1,lM+nq,1u);A1(FIX,M,0);HV A3(oH+32896ULL,c0,lw);A1(M,MTE1,2);A7(a0,lWc);A7(a1,lWs);A1(FIX,M,1);HW A3(oH+mO,c1,lw);A1(M,MTE1,3);if(b+uA<B)A0(FIX,M,4);}q3e e7;}a4 cid RP,aic=cid>>1u,sub=cid&1u,sO=sub*j3;Ry hG=cN ae*>(h),*oG=cN ae q2w;Oz ub=e8<Oz>(j9),*hpA=ub,*cY=ub+j3,*hm=ub+mR,*hpB0=ub+nw,*hpB20=ub+24704u,*h128=ub+24832u,*trT=ub+25088u,*q0=ub+27136u,*q1=ub+35328u,*t0=ub+43520u,*t1=ub+51712u,*t2=ub+59904u,*t3=ub+68096u;jb();Ah;ae zH=b_(j4);ag hC=at;{a4 nAiv=2u*uA;e6 u16*cT=e8<e6 u16*>(ub),*sT=cT+ju,*oC=cT+jC,*oS=cT+n7,*mV=cT+np;Oi*i32=e8<Oi*>(ub+n9),*st8=i32+jB;i4(cT,(e4 u16*)(H256SH<Od c),0,1,32,0,0);A0(MTE2,S,0);A0(MTE2,V,0);oU;k<jy;++k){mV[2u*k]=0x01FEu;mV[2u*k+1u]=0u;}A1(MTE2,S,0);u16 p16=cT[0],m16=cT[lj];A1(MTE2,V,0);u32 bC=aM(cx(cT)),bS=aM(cx(sT));a5 u=cid;u<j1;u+=nAiv){u32 cf=u>>1u,r0=(u&1u)*jv,c0=cf*jw;a5 rr=0u;rr OP rr)a5 cc=0u;cc P0 cc)i32[rr*jw+cc]=(((r0+rr)*(c0+cc))&255u)*2u;a5 cc=0u;cc P0 cc){u32 sv=(8u*(c0+cc))&255u;a5 rr=0u;rr OP rr)st8[rr*jw+cc]=sv*2u;}set_flag(w6,dK,iw);q3r(w6,dK,iw);Gv a5 g=1u;g OP g){aK(q4h(i32+g*jy),q4h(i32+(g-1u)*jy),q4h(st8),q4l Aa;}Ah;vand(e8<e6 u16*>(i32),e8<e6 u16*>(i32),mV,16,Uc,8,8,0);Aa;h8(oC,i32,bC,8,8);h8(oS,i32,bS,8,8);Aa;if(r0==0u){set_flag(dK,w6,iw);q3r(dK,w6,iw);a5 cc=0u;cc P0 cc)oS[cc]=(cc&1u)?m16:p16;set_flag(w6,i6,iw);q3r(w6,i6,iw);}A0(V,MTE3,0);A1(V,MTE3,0);u64 dO=aB(cf)*nx+aB(r0)*lu;jh(cN u16*>(oG+dO),oC,0,1,64,0,0);jh(cN u16*>(oG+nt+dO),oS,0,1,64,0,0);A0(MTE3,V,0);A1(MTE3,V,0);A0(MTE3,S,0);A1(MTE3,S,0);}q3e if(nAiv>1u){ay(i6,j7(0x0u,lm));ao(lm);q3e}ay(i6,j7(0x02u,6u));}
#pragma unroll(1)
a5 b=aic;q5e uA){Ry oH=oG+aB(b)*nD;if(!hC||Bh>1u){u64 hB Ra jA:(aB(b)*nD);Oz p0=q0,*p1=q1,*su=t0,*du=t1,*ac=t2,*amc=t2+jx,*bd=t3,*bmd=t3+jx;a5 ch=0u;ch R9 ch){u32 u0=sub*jv+ch*j1;Ab(p0,hG+hB+aB(u0)*n3,lG);if(u0==0u){Ab(p1,hG+hB+225ULL*n3,496);Ab(h128,hG+hB+mO*n3,16);}ad Ab(p1,hG+hB+aB(225u-u0)*n3,lG);A0(MTE2,V,0);A1(MTE2,V,0);if(td->nO==0u){q5o fT=e8<q5o>(t0);if(u0==0u){aF::us(p0,p1,fT,7936u,65536.f);aF::us(p0+7936u,h128,fT,ju,65536.f);}ad aF::us(p0,p1,fT,j3,65536.f);Ah;}oc;r<j1;++r){Ad(su+r*ju,p0+r*ju,p1+(31u-r)*ju,2);Ae(du+r*ju,p0+r*ju,p1+(31u-r)*ju,2);}Aa;aW(ac,su,zH,32,Yb,16);aW(amc,du,zH,32,Yb,16);Rev16(bd,su,trT);Rev16(bd+jz,su+jx,trT);Rev16(bmd,du,trT);Rev16(bmd+jz,du+jx,trT);u32 cO=ch*jx;Ad(hpA+cO,ac,bd,32);Ae(hm+cO,amc,bmd,32);Aa;Ag(cY+cO,hpA+cO,32);Aa;HX Ag(hpA+cO,ac,32);Ag(cY+cO,bd,32);Ao(hm+cO,zH,32);Ah;Aa;if(u0==0u){Ag(su,p0,2);Ag(su+ju,h128,2);Aa;Rev16(bd,su,trT);Ad(hpA,p0,bd,1);Ad(cY,h128,bd+jy,1);Ao(hm,zH,1);Aa;Ag(hpB0,cY,1);Ag(hpB20,hpA,1);Aa;HX Ag(hpA,p0,1);Ag(cY,bd+jy,1);Ag(hpB0,h128,1);Ag(hpB20,bd,1);Ah;Aa;}A0(V,MTE2,0);A1(V,MTE2,0);}hC=am;}ao(F3);Ab(q0,oH+sO,lG);A0(MTE2,V,0);Ab(q1,oH+mR+sO,lG);A0(MTE2,V,1);A1(MTE2,V,0);Af(t0,q0,hpA,64);Af(t3,q0,hm,64);A1(MTE2,V,1);Af(t1,q1,hm,64);Af(t2,q1,cY,64);Aa;Ae(q0,t0,t1,64);A0(V,MTE3,0);Ae(q1,t2,t3,64);A0(V,MTE3,1);A1(V,MTE3,0);Ac(oH+sO,q0,lG);A1(V,MTE3,1);Ac(oH+mR+sO,q1,lG);pG;ay(i6,j7(0x02u,F2));ao(F4);A0(MTE3,MTE2,0);A1(MTE3,MTE2,0);Ab(q0,oH+nq+sO,lG);A0(MTE2,V,0);Ab(q1,oH+nE+sO,lG);A0(MTE2,V,1);A1(MTE2,V,0);oq{Af(t0,q0,hpB0,1);Af(t0+jy,q0+jy,hpA+jy,63);}ad Af(t0,q0,hpA,64);Af(t3,q0,hm,64);A1(MTE2,V,1);Af(t1,q1,hm,64);oq{Af(t2,q1,hpB20,1);Af(t2+jy,q1+jy,cY+jy,63);}ad Af(t2,q1,cY,64);Aa;Ad(q0,t0,t1,64);A0(V,MTE3,0);Ad(q1,t2,t3,64);A0(V,MTE3,1);A1(V,MTE3,0);Ac(oH+nq+sO,q0,lG);A1(V,MTE3,1);Ac(oH+nE+sO,q1,lG);pG;ay(i6,j7(0x02u,F5));if(b+uA<B){A0(MTE3,MTE2,1);A1(MTE3,MTE2,1);}}q3e}
#undef A1
#undef A3
#undef A6
}Oc((lH))ag RztNormFGuard(gn f,gn h,gn o,gn ws,OS*td){if(Oj 0u)e7 at;a4 YA,M q1j,uA=OX,uc=2u*uA q3a nm=bv(bq(N))*bv(bq(M));if l9{a4 id RP;Ij jb();q3e Ox nX=aB(B)*N*M,nH=aB(Bh)*N*M;u64 x0=(nX*id)/uc,x1=(nX*(id+1u))/uc,h0=(nH*id)/uc,h1=(nH*(id+1u))/uc;ab lx=m15f::SM<ae>(f,x0,x1,jz),lh=m15f::SM<ae>(h,h0,h1,jz);q5o b=e8<q5o>(j9);b[0]=lx;b[1]=lh;dz();jh(Rb(o)+aB(id)*lu,b,0,1,1,0,0);dy(uc);u32 fs=1u;{u32 nb=(uc*jw+7u)>>3u;i4(b,Rb(o),0,1,a_(nb),0,0);cV();ab gx=0.f,gh=0.f;oU;k<uc;++k){ab ax=b[k*jw],ah=b[k*jw+1u];if(!(ax==ax)||ax>1e30f)gx=1e31f;q2h(ax>gx)gx=ax;if(!(ah==ah)||ah>1e30f)gh=1e31f;q2h(ah>gh)gh=ah;}fs=(gx<=3.f&&gh<=(3.f/nm)&&(gx*gh)<=(4.f/nm))OD;}dy(uc);if(id==0u){Oi*ru=e8<Oi*>(j9);ru[0]=fs;dz();jh(cN u32*>(o),ru,0,1,1,0,0);}dy(uc);ay(i6,j7(0x02u,lD));ao(lF);q3e if(fs)e7 at;if(N>=Pk&&N==M){u32 b0=(N==512u)?OV<ae>(f,h,o,td):0u;if(b0<B)Pi<ae>(f,h,o,b0,B,N,M,Bh,am,uc);}ad pc<ae>(f,h,o,ws,td);e7 am;}ad{q3e ao(lD);if(uA>1u){Gd}q3e dcci(lq,ENTIRE_DATA_CACHE);u32 fs=*e8<af e4 aC u32*>(o);q3e if(uA>1u){Gd}ay(i6,j7(0x02u,lF));q3e if(fs==0u){if(N>=Pk&&N==M){if(N==512u)(ak)OV<ae>(f,h,o,td);}ad pc<ae>(f,h,o,ws,td);e7 am;}e7 at;}}
#define oT PipeBarrier<PIPE_V>()
#define ps(x) SetFlag<HardEvent::x>(EVENT_ID0);WaitFlag<HardEvent::x>(EVENT_ID0)
#define ur(x) reinterpret_cast<UbU>(x)
#define SY(a,b,c,r) vmul(a,b,c,r,1,1,1,8,8,8)
#define SZ(a,b,c,r) vadd(a,b,c,r,1,1,1,8,8,8)
#define S_(a,b,c,r) vsub(a,b,c,r,1,1,1,8,8,8)
#define T3(a,b,c,r) vaxpy(a,b,c,r,1,1,8,8)
#define T4(a,b,c,r) vmuls(a,b,c,r,1,1,8,8)
#define T7(c,a,b,m,k,n,i) mad(c,a,b,m,k,n,0,0,0,i)
#define T9 e5<
#define Ta T9 dO
#define Tb <HardEvent
#define Td T9 Q
#define Te e8<
#define Tf Te U
#define Tg aj gq
#define Th if by
#define Ti +off
#define Tj Ta>
#define Tk Td>
#define Tl Te e4
#define Tm Te dO
#define Tn ==0u
#define To T9 K
#define Tp ap ak
#define Tq bP==
#define Tr Tg gJ
#define Ts W Ti
#define Tt b8>
#define Tu *jw
#define Tv 0.5f*
#define Tw =0.0f
#define Tx r1 Tu
#define Ty <Tt
#define Tz L2 Ty
#define TA Tf>
lY cube2f{ld F=ab;ld Z=uint32_t;ld dO=dT;ld Q=iQ;ld K=k_;ld dP=q5o;ld H=e6 ae*;ld U=e6 uint32_t*;Tr q2t ap Z A1(Z x){e7(x+15u)&~15u;}Tr q2t ap Z A3(Z x){e7(x+31u)&~31u;}Tr q2t ap Z A6(Z x){e7(x+63u)q4v;}q4d aL(){ik(jA,iO);}q4d Sm(Z n){if(n>=jv)ik(jA,iO);q2h(n Tn)ik(jA,jA);ad ik(jA,(j8<<n)-j8);}Tr q33 ah(Z idx,Z L,ag inv,F&outC,F&outS){Z k=idx%L;Z k2=k*2u;ag negS=(k2>=L);Z k1=negS?(2u*L-k2):k2;ag negC=(2u*k1>L);Z kq=negC?(L-k1):k1;ag sw=(4u*kq>L);F num=sw?(1.5707963267948966f*T9 F>(T9 bu>(L-2u*kq))):(3.1415926535897932f*T9 F>(T9 bu>(kq)));F th=num/T9 F>(T9 bu>(L));F u=th*th;F c0=1.0f+u*(-0.5f+u*(4.16666666667e-2f+u*(q5c(q32))));F s0=th*(1.0f+u*(q51(q63(q2o))));F cv=sw?s0:c0;F sv=sw?c0:s0;if(negC)cv=-cv;if(negS)sv=-sv;outC=cv;outS=inv?sv:-sv;}Tg ap F al(Z L){F x=T9 F>(T9 bu>(L));F g=1.0f;if(L>=jv)g=8.0f;q2h(L>=jw)g=4.0f;q2h(L>=4u)g=2.0f;li(Z it=0u;it<8u;++it)g=Tv(g+x/g);e7 1.0f/g;}Tg Tp a1(F*cTab,F*sTab,Z L,ag inv){li(Z t=0u;t<L;++t){F cv,sv;ah(t,L,inv,cv,sv);cTab[t]=cv;sTab[t]=sv;}}Tg ap ag av(Z L,Z W){ag okW=(W==8u||W==jw||W==j1||((W&63u)Tn&&W>0u));if(!okW)e7 at;if(L==jw)e7(W<=448u);if(L==8u||L==j1||L==jv)e7(W<=n8);e7 at;}Tr q33 a2(dP t6,dP dc){aL();i4(t6,(e4 ab*)(Tw64W64Holder<0>::val.data),0,1,112,0,0);li(Z q=1u;q<4u;++q){li(Z j=0u;j<4u;++j){F cv,sv;M1FastTw64(q*j,jw,at,cv,sv);li(Z w=0u;w<8u;++w){dc[((q-1u)*2u)*j1+j*8u+w]=cv;dc[((q-1u)*2u+1u)*j1+j*8u+w]=sv;}}}ps(gv);ps(S_V);}an<ag Tt q4d ax(dP dstF,H dstH,e4 ak*srcGm,Zx){Th(b8){Z lB=df*2u;Z b3=(nW>1u)?((b5-df)*2u):0u;Z b4=((uS-df)*2u)>>5u;cg(dstH,Tl ae*>(srcGm),0,Tk(nW),lB,0,0,b3,b4);}ad{(ak)dstH;Z lB=df*4u;Z b3=(nW>1u)?((b5-df)*4u):0u;Z b4=((uS-df)*4u)>>5u;cd(dstF,Tl ab*>(srcGm),0,Tk(nW),lB,0,0,b3,b4);}}an<ag Tt q4d a3(e4 ak*dstGm,dP srcF,H srcH,Zx){Th(b8){Z lB=df*2u;Z b3=(nW>1u)?((b5-df)*2u):0u;Z b4=((uS-df)*2u)>>5u;dw(Tl ae*>(dstGm),srcH,0,Tk(nW),lB,0,0,b4,b3);}ad{(ak)srcH;Z lB=df*4u;Z b3=(nW>1u)?((b5-df)*4u):0u;Z b4=((uS-df)*4u)>>5u;dv(Tl ab*>(dstGm),srcF,0,Tk(nW),lB,0,0,b4,b3);}}an<ag Tt q4d L2(dP dstF,H dstH,gn gm,dO offE,Zx){Th(b8)ax<am>(dstF,dstH,Tl ae*>(gm)+offE,nW,df,b5,uS);ad ax<at>(dstF,dstH,Tl ab*>(gm)+offE,nW,df,b5,uS);}an<ag Tt q4d di(gn gm,dO offE,dP srcF,H srcH,Zx){Th(b8)a3<am>(Tl ae*>(gm)+offE,srcF,srcH,nW,df,b5,uS);ad a3<at>(Tl ab*>(gm)+offE,srcF,srcH,nW,df,b5,uS);}q4d b6(dP dstF,H srcH,Z tot){aL();li(Z off=0u;off<tot;off+=nl){Z cur=((tot-off)>nl)?nl:(tot-off);Z q0m;if(e1>0u)tF(dstF Ti,srcH Ti,To>(e1));if(rem>0u){Sm(rem);tF(dstF Ti+(e1<<6u),srcH Ti+(e1<<6u),1)q3x}}}q4d b7(H dstH,dP srcF,Z tot){aL();li(Z off=0u;off<tot;off+=nl){Z cur=((tot-off)>nl)?nl:(tot-off);Z q0m;if(e1>0u)tM(dstH Ti,srcF Ti,To>(e1));if(rem>0u){Sm(rem);tM(dstH Ti+(e1<<6u),srcF Ti+(e1<<6u),1)q3x}}}Tr q33 Sb(dP dR,dP dI,Z tot,F sc){if(sc==1.0f)e7 q3x li(Z off=0u;off<tot;off+=nl){Z cur=((tot-off)>nl)?nl:(tot-off);Z q0m;if(e1>0u){T4(dR Ti,dR Ti,sc,To>(e1));T4(dI Ti,dI Ti,sc,To>(e1));}if(rem>0u){Z o2=off+(e1<<6u);Sm(rem);T4(dR+o2,dR+o2,sc,1);T4(dI+o2,dI+o2,sc,1)q3x}}oT;}Tg Tp Ds(UR,af F*cT,af F*sT,Z L,Z W,Z off,K e1,dP cz,dP tmp1){Z ae=(L-1u)>>1u;ag hD=((L&1u)Tn);Z mid=L>>1u;li(Z j=1u;j<=ae;++j){dP rA=bo+j*Ts,rB=bo+(L-j)*Ts;dP iA=bp+j*Ts,iB=bp+(L-j)*Ts;SZ(cz,rA,rB,e1);S_(rB,rA,rB,e1);SZ(tmp1,iA,iB,e1);S_(iB,iA,iB,e1);oT;T4(rA,cz,1.0f,e1);T4(iA,tmp1,1.0f,e1);oT;}dP dn=dg Ti,e0=dh Ti;dP ds=bo Ti,du=bp Ti;if(hD){dP dA=dg+mid*Ts,dB=dh+mid*Ts;dP dE=bo+mid*Ts,dG=bp+mid*Ts;SZ(dn,ds,dE,e1);SZ(e0,du,dG,e1);if(mid&1u){S_(dA,ds,dE,e1);S_(dB,du,dG,e1);}ad{SZ(dA,ds,dE,e1);SZ(dB,du,dG,e1);}oT;li(Z j=1u;j<=ae;++j){dP pRj=bo+j*Ts,pIj=bp+j*Ts;SZ(dn,dn,pRj,e1);SZ(e0,e0,pIj,e1);if(j&1u){S_(dA,dA,pRj,e1);S_(dB,dB,pIj,e1);}ad{SZ(dA,dA,pRj,e1);SZ(dB,dB,pIj,e1);}oT;}}ad{T4(dn,ds,1.0f,e1);T4(e0,du,1.0f,e1);oT;li(Z j=1u;j<=ae;++j){SZ(dn,dn,bo+j*Ts,e1);SZ(e0,e0,bp+j*Ts,e1);oT;}}li(Z k=1u;k<=ae;++k){dP cRk=dg+k*Ts,sRk=dg+(L-k)*Ts;dP cIk=dh+k*Ts,sIk=dh+(L-k)*Ts;if(hD){dP dE=bo+mid*Ts,dG=bp+mid*Ts;if(k&1u){S_(cRk,ds,dE,e1);S_(cIk,du,dG,e1);}ad{SZ(cRk,ds,dE,e1);SZ(cIk,du,dG,e1);}}ad{T4(cRk,ds,1.0f,e1);T4(cIk,du,1.0f,e1);}{F cosK=cT[k],sinK=sT[k];T4(sRk,bp+(L-1u)*Ts,sinK,e1);T4(sIk,bo+(L-1u)*Ts,sinK,e1);oT;T3(cRk,bo+Ts,cosK,e1);T3(cIk,bp+Ts,cosK,e1);oT;}Z idx=k;li(Z j=2u;j<=ae;++j){idx+=k;if(idx>=L)idx-=L;F cosK=cT[idx],sinK=sT[idx];T3(cRk,bo+j*Ts,cosK,e1);T3(cIk,bp+j*Ts,cosK,e1);T3(sRk,bp+(L-j)*Ts,sinK,e1);T3(sIk,bo+(L-j)*Ts,sinK,e1);oT;}S_(cz,cRk,sRk,e1);SZ(sRk,cRk,sRk,e1);SZ(tmp1,cIk,sIk,e1);S_(sIk,cIk,sIk,e1);oT;T4(cRk,cz,1.0f,e1);T4(cIk,tmp1,1.0f,e1);oT;}}Tr q33 Dw(UR,af F*cT,af F*sT,Z L,Z W,F scale,dP tmpBuf){if(L==1u){Z e1=W>>6u,rem=W&63u;if(e1>0u){aL();T4(dg,bo,scale,To>(e1));T4(dh,bp,scale,To>(e1));}if(rem>0u){Z o=e1<<6u;Sm(rem);T4(dg+o,bo+o,scale,1);T4(dh+o,bp+o,scale,1)q3x}oT;e7;}Z e1=W>>6u,rem=W&63u;dP cz=tmpBuf,tmp1=tmpBuf+jB;if(e1>0u){aL();Ds(dg,dh,bo,bp,cT,sT,L,W,0u,To>(e1),cz,tmp1);}if(rem>0u){Sm(rem);Ds(dg,dh,bo,bp,cT,sT,L,W,e1<<6u,1u,cz,tmp1)q3x}Sb(dg,dh,L*W,scale);}Tg Tp T8(UR,Z cw){dO cp=Tj(cw)*lv;K wT=To>(cw>>3u);dO sL[16],dL[16];dO sRB=Tm>(bo),sIB=Tm>(bp);dO dRB=Tm>(dg),dIB=Tm>(dh);li(Z i=0u;i<8u;++i){sL[i]=sRB q62 sL[8u+i]=sIB q62}li(Z j=0u;j<8u;++j){dL[2u*j]=dRB+j*j5;dL[q5s]=dIB+j*j5;}aw(VA0,dL);aw(VA1,dL+8);aw(VA2,sL);aw(VA3,sL+8);cF(UP,wT,q57?8u:0u,q57?1u:0u);oT;}Tg Tp Tc(UR,Z cw){dO cp=Tj(cw)*lv;K wT=To>(cw>>3u);dO sL[16],dL[16];dO sRB=Tm>(bo),sIB=Tm>(bp);dO dRB=Tm>(dg),dIB=Tm>(dh);li(Z j=0u;j<8u;++j){sL[j]=sRB+j*j5;sL[8u+j]=sIB+j*j5;}li(Z i=0u;i<8u;++i){dL[2u*i]=dRB q62 dL[2u*i+1u]=dIB q62}aw(VA0,dL);aw(VA1,dL+8);aw(VA2,sL);aw(VA3,sL+8);cF(UP,wT,q57?1u:0u,q57?8u:0u);oT;}an<au DT>Tr q33 S0(gn out,Z N2,Z bid,Z uA){by Yq;Z dS=A1(N2);Z mE=dS*dS;if l9{Z bd=2u*uA;F cT[128],sT[128];F sc=b8?al(N2):1.0f;F c1,s1;ah(1u,N2,am,c1,s1);cT[0]=sc;sT[0]Tw;F cr=1.0f,sr Tw;li(Z t=1u;t<N2;++t){if((t&31u)Tn){ah(t,N2,am,cr,sr);}ad{F nc=cr*c1-sr*s1;F ns=cr*s1+sr*c1;cr=nc;sr=ns;}cT[t]=cr*sc;sT[t]=sr*sc;}dP ub=Te dP>(j9);dP rowC=ub;dP rW=ub+jy;dP bT=ub+ju;dP hiF=ub+u6;H hiH=Te H>(ub+n4);H loH=Te H>(ub+960u);li(Z r=bid;r<dS;r+=bd){if(r<N2){Z idx=0u;li(Z q45 N2;++c){F cv=cT[idx],sv=sT[idx];rowC[c]=cv;rW[c]=sv;bT[c]=-sv;idx+=r;if(idx>=N2)idx-=N2;}li(Z c=N2;c<jy;++c){rowC[c]Tw;rW[c]Tw;bT[c]Tw;}}ad{li(Z q45 jy;++c){rowC[c]Tw;rW[c]Tw;bT[c]Tw;}}Th(b8){ps(S_V);e4 ae*d4=Tl ae q2w q3x tM(hiH,rowC,6);oT;tF(hiF,hiH,6);oT;S_(hiF,rowC,hiF,6);oT;tM(loH,hiF,6);oT;ps(ie);Q blksH=Tk(dS>>4u);li(Z m=0u;m<3u;++m){jh(d4+Tj(2u*m)*mE+Tj(r)*dS,hiH+m*jy,0,1,blksH,0,0);jh(d4+Tj(2u*m+1u)*mE+Tj(r)*dS,loH+m*jy,0,1,blksH,0,0);}ps(MTE3_S);}ad{e4 ab*d4=Tl ab q2w;ps(S_MTE3);Q blksF=Tk(dS>>3u);jh(d4+Tj(r)*dS,rowC,0,1,blksF,0,0);jh(d4+Tj(mE)+Tj(r)*dS,rW,0,1,blksF,0,0);jh(d4+Tj(2u*mE)+Tj(r)*dS,bT,0,1,blksF,0,0);ps(MTE3_S);}}q2z;q2z;}ad{q2z q2v{e4 ae*d4=Tl ae q2w;gY ae*bN=Te gY ae q2u li(Z m=0u;m<6u;++m){lZ(bN+Tj(m)*mE,d4+Tj(m)*mE,0,1,q40,q40,0,q40,q40,1,0);}if(N2<dS){Q padR=Tk(dS-N2);e4 ak*gZero=Tl ak*>(d4+Tj(N2)*dS);gY ae*xB=Te gY ae*>(Bt);li(Z sl=0u;sl<4u;++sl){gY ae*l1S=xB+sl*j3;li(Z s=0u;s<4u;++s){_EO(Te gY ak*>(l1S+s*dS Tu+N2 Tu),gZero,0,1,padR,Ys);}}}}ad{e4 ab*d4=Tl ab q2w;gY ab*bN=Te gY ab q2u li(Z m=0u;m<3u;++m){jr(bN+Tj(m)*mE,d4+Tj(m)*mE,0,1,q40,q40,0,q40,q40,1,0);}if(N2<dS){Q padR=Tk(dS-N2);e4 ak*gZero=Tl ak*>(d4+Tj(N2)*dS);gY ab*xB=Te gY ab*>(163840ULL);li(Z sl=0u;sl<4u;++sl){gY ab*l1S=xB+sl*j3;li(Z s=0u;s<8u;++s){_EO(Te gY ak*>(l1S+s*dS*8u+N2*8u),gZero,0,1,padR,Ys);}}}}d9 q3k(q5f);bl q3k(q5f);q2z;}}an<au DT,ag bz>Tr q33 S1(gn gl,gn out,Z B,Z N,Z M,Z bP,Z M1,Z M2,Z vI,Z bd,ag nO){by ag kC=h4<DT,ak>::value;by Yq;Z ct q2r(B>>1u):B;Z Mc=(Tq 1u)q3w:M;Z cw=A3(Mc);Z rW q2r M:(2u*Mc);dO sS q2r(Tj(2u)*N*M):(Tj(N)*rW);dO bc q2r(Tj(N)*M):Tj(Mc);dP ub=Te dP>(j9);dP c6=ub,c8=ub+j3,cc=ub+mR,ce=ub+nw;dP c4=ub+nq,twR=ub+40960u,twI=ub+42496u,t6=ub+44032u,dc=ub+44928u;Z W1=M2*8u,W2=M1*8u;ag uF=(Mc==jB);ag bE=!uF&&av(M1,W1);ag f2=!uF&&av(M2,W2);if(uF||bE||f2)a2(t6,dc);F cS1[128],sS1[128],cS2[128],sS2[128];if(!uF&&!bE)a1(cS1,sS1,M1,bz);if(!uF&&!f2)a1(cS2,sS2,M2,bz);Z M2p=(M2+7u)&~7u;if(uF){cM(twR,twI,jB,c4);}q2h(M1>1u&&M2>1u){li(Z m2=0u;m2<M2p;++m2){twR[m2]=1.0f;twI[m2]Tw;}li(Z k1=1u;k1<M1;++k1){F sC,bZ;ah(k1,Mc,bz,sC,bZ);F cr=1.0f,sr Tw;twR[k1*M2p]=1.0f;twI[k1*M2p]Tw;li(Z m2=1u;m2<M2;++m2){F nc=cr*sC-sr*bZ,ns=cr*bZ+sr*sC;cr=nc;sr=ns;twR[k1*M2p+m2]=cr;twI[k1*M2p+m2]=sr;}li(Z m2=M2;m2<M2p;++m2){twR[k1*M2p+m2]Tw;twI[k1*M2p+m2]Tw;}}ps(S_V);}F rS=1.0f q2v{rS=al(Mc);}ad Th(bz){rS=nO?(1.0f/T9 F>(T9 bu>(Mc))):1.0f;}Z nR=(N+7u)>>3u;Z aR=ct*nR;H ioH0=Te H>(c4);H ioH1=Te H>(c4+jx);li(Z tk=vI;tk<aR;tk+=bd){Z b=tk/nR;Z rc=tk-b*nR;Z r0=rc<<3u;Z cX=((N-r0)>8u)?8u:(N-r0);Th(!bz){if(Tq 2u){dO b0=(Tj(2u*b)*N+r0)*M;dO b1=(Tj(2u*b+1u)*N+r0)*M;ps(gF);Tz(c6,ioH0,gl,b0,cX,M,M,cw);Tz(c8,ioH1,gl,b1,cX,M,M,cw);ps(gv)q2v{b6(c6,ioH0,cX*cw);b6(c8,ioH1,cX*cw);oT;}}ad{Z iC=kC?(2u*M):M;Z iP=2u*cw;Z rH=(iP<=jB)?8u:4u;H tmpH=Te H>(cc);li(Z q2x cX;dr+=rH){Z cR=((cX-dr)>rH)?rH:(cX-dr);dO gOff=(Tj(b)*N+(r0+dr))*iC;ps(gF);Tz(c4,tmpH,gl,gOff,cR,iC,iC,iP);ps(gv)q2v{b6(c4,tmpH,cR*iP);oT;}K rp=To>((cR*cw)>>5u)q3x R4(TA(c6+dr*cw),TA(c4),TA(c4),rp);Bv(TA(c8+dr*cw),TA(c4),TA(c4),rp);oT;}}}ad{dO bQ=Tj(b)*sS+Tj(r0)*rW;ps(gF);Tz(c6,ioH0,out,bQ,cX,Mc,rW,cw);Tz(c8,ioH1,out,bQ+bc,cX,Mc,rW,cw);ps(gv)q2v{b6(c6,ioH0,cX*cw);b6(c8,ioH1,cX*cw);oT;}}dP b9=cc,ba=ce;if(uF){li(Z q2x cX;dr+=2u){y9(c6+dr*jB,c8+dr*jB,cc,ce,twR,twI,jB,bz,c4,t6,dc);}Sb(c6,c8,cX*jB,rS);b9=c6;ba=c8;}ad{T8(cc,ce,c6,c8,cw);if(M1==1u){Dw(c6,c8,cc,ce,cS2,sS2,M2,8u,rS,c4);Tc(cc,ce,c6,c8,cw);}q2h(M2==1u){Dw(c6,c8,cc,ce,cS1,sS1,M1,8u,rS,c4);Tc(cc,ce,c6,c8,cw);}ad{dP s1R,s1I,d2R,d2I;if(bE){ag inA=dW(cc,ce,c6,c8,M1,W1,bz,c4,t6,dc,lq,lq);s1R=inA?c6:cc;s1I=inA?c8:ce;d2R=inA?cc:c6;d2I=inA?ce:c8;}ad{Dw(c6,c8,cc,ce,cS1,sS1,M1,W1,1.0f,c4);s1R=c6;s1I=c8;d2R=cc;d2I=ce;}dP bn=c4,bs=c4+jB;dP t0=c4+jz,t1=c4+n9,t2=c4+jx,t3=c4+5120u;Z w1Rep=W1>>6u,w1Rem=W1&63u;K m2b=To>(M2p>>3u)q3x li(Z k1=1u;k1<M1;++k1){vbrcb(TA(bn),TA(twR+k1*M2p),1,8,m2b);vbrcb(TA(bs),TA(twI+k1*M2p),1,8,m2b);oT;dP sR=s1R+k1*W1,sI=s1I+k1*W1;if(w1Rep>0u){SY(t0,sR,bn,q68);SY(t1,sI,bs,q68);SY(t2,sR,bs,q68);SY(t3,sI,bn,q68);oT;S_(sR,t0,t1,q68);SZ(sI,t2,t3,q68);oT;}if(w1Rem>0u){Z o=w1Rep<<6u;Sm(w1Rem);SY(t0+o,sR+o,bn+o,1);SY(t1+o,sI+o,bs+o,1);SY(t2+o,sR+o,bs+o,1);SY(t3+o,sI+o,bn+o,1);oT;S_(sR+o,t0+o,t1+o,1);SZ(sI+o,t2+o,t3+o,1);oT q3x}}K d2Blk=To>(W2>>3u);Sm(8u);li(Z k1=0u;k1<M1;++k1){iZ(TA(d2R+k1*8u),TA(s1R+k1*W1),To>(M2),1,1,d2Blk,1);iZ(TA(d2I+k1*8u),TA(s1I+k1*W1),To>(M2),1,1,d2Blk,1);}oT q3x dP fR,fI;if(f2){ag inS1=dW(d2R,d2I,s1R,s1I,M2,W2,bz,c4,t6,dc,lq,lq);fR=inS1?s1R:d2R;fI=inS1?s1I:d2I;b9=inS1?d2R:s1R;ba=inS1?d2I:s1I;Sb(fR,fI,M2*W2,rS);}ad{Dw(s1R,s1I,d2R,d2I,cS2,sS2,M2,W2,rS,c4);fR=s1R;fI=s1I;b9=d2R;ba=d2I;}Tc(b9,ba,fR,fI,cw);}}Th(!bz){dO bQ=Tj(b)*sS+Tj(r0)*rW q2v{b7(ioH0,b9,cX*cw);b7(ioH1,ba,cX*cw);oT;}ps(ie);di Ty(out,bQ,b9,ioH0,cX,Mc,rW,cw);di Ty(out,bQ+bc,ba,ioH1,cX,Mc,rW,cw);ps(gS);}ad{if(Tq 2u){dO b0=(Tj(2u*b)*N+r0)*M;dO b1=(Tj(2u*b+1u)*N+r0)*M q2v{b7(ioH0,b9,cX*cw);b7(ioH1,ba,cX*cw);oT;}ps(ie);di Ty(out,b0,b9,ioH0,cX,M,M,cw);di Ty(out,b1,ba,ioH1,cX,M,M,cw);ps(gS);}ad{Z oC=kC?(2u*M):M;Z oP=2u*cw;Z rH=(oP<=jB)?8u:4u;dP fB=(b9==c6)?cc:c6;H tmpH=Te H>(fB);li(Z q2x cX;dr+=rH){Z cR=((cX-dr)>rH)?rH:(cX-dr);dl(c4,b9+dr*cw,lq,A6(cR*cw),fB);dO gOff=(Tj(b)*N+(r0+dr))*oC q2v{b7(tmpH,c4,cR*oP);oT;}ps(ie);di Ty(out,gOff,c4,tmpH,cR,oC,oC,oP);ps(gS);}}}}}an<ag kH>kV CubeET{ld T=ab;};an<>kV CubeET<am>{ld T=ae;};an<ag kH,au E>q4d Nd2NzX(gY E*l1Xr,gY E*l1Xi,e4 E*d4,dO br,dO bc,Z N2,Z curC,Z b5,Z dS){Th(kH){lZ(l1Xr,d4+br,q2e);lZ(l1Xi,d4+br+bc,q2e);}ad{jr(l1Xr,d4+br,q2e);jr(l1Xi,d4+br+bc,q2e);}}an<au DT,ag bz>Tr q33 S2(gn out,Z B,Z N,Z M,Z bP,Z N1,Z N2,Z cI,Z nA){by Yq;ld E=au CubeET Ty::T;Z ct q2r(B>>1u):B;Z Mc=(Tq 1u)q3w:M;Z rW q2r M:(2u*Mc);dO sS q2r(Tj(2u)*N*M):(Tj(N)*rW);dO bc q2r(Tj(N)*M):Tj(Mc);Z b5=N1*rW,dS=A1(N2),mE=dS*dS;Z nC=(Mc+63u)>>6u,aR=ct*N1*nC;js(j8);cU((j8<<lu)|Tj(dS));dM((j8<<lu)|Tj(dS));e4 E*d4=Tl E q2w;gY E*lW=Te gY E q2u gY E*lX=Te gY E*>(b8?Bt:163840ULL);aS E*lA=Te aS E q2u aQ E*bU=Te aQ E q2u aQ E*bV=bU+(b8?mR:j3);q2y bW=Te bw ab q2u q2y bX=bW+(b8?mR:j3);Z cl=(bz?2u:1u)*(b8?2u:1u)*mE;Z cs=(bz?1u:2u)*(b8?2u:1u)*mE;ag bC=(dS<=jv);if(bC){Th(b8){q2g::TJ(lA+0u*mE,lW);q2g::TJ(lA+1u*mE,lW+mE);q2g::TJ(lA+2u*mE,lW+cl);q2g::TJ(lA+3u*mE,lW+cl+mE);q2g::TJ(lA+4u*mE,lW+cs);q2g::TJ(lA+5u*mE,lW+cs+mE);}ad{q2g::Ub(lA+0u*mE,lW);q2g::Ub(lA+1u*mE,lW+cl);q2g::Ub(lA+2u*mE,lW+cs);}d9 Tb::MTE1_M>(q5f);bl Tb::MTE1_M>(q5f);}Z en=0u;if(cI<aR){Z cb0=cI%nC,t0=cI/nC,r10=t0%N1,b0=t0/N1;Z c0=cb0<<6u,curC0=((Mc-c0)>jv)?jv:(Mc-c0);dO br0=Tj(b0)*sS+Tj(r10)*rW+c0;Nd2NzX Ty(lX,lX+j3,d4,br0,bc,N2,curC0,b5,dS);d9 q3k q2i}li(Z tk=cI;tk<aR;tk+=nA,++en){Z sl=en&1u;Z cb=tk%nC,t0=tk/nC,r1=t0%N1,b=t0/N1;Z c0=cb<<6u,curC=((Mc-c0)>jv)?jv:(Mc-c0),cw=A1(curC);dO bQ=Tj(b)*sS+Tj(r1)*rW+c0;gY E*l1Xr=lX+sl*mR,*l1Xi=l1Xr+j3;if(sl Tn)bl q3k q2i ad bl q3k(iX);if(en>0u){d9 Tb::M_MTE1>(ia);bl Tb::M_MTE1>(ia);}Th(b8){q2g::LdL0BHR27(bU,l1Xr,dS,cw);q2g::LdL0BHR27(bV,l1Xi,dS,cw);}ad{q2g::LoadL1ToL0BFloat(bU,l1Xr,dS,cw);q2g::LoadL1ToL0BFloat(bV,l1Xi,dS,cw);}if(tk+2u*nA<aR){if(sl Tn)d9 Tb::MTE1_MTE2>q2i ad d9 Tb::MTE1_MTE2>(iX);}Z nxt=tk+nA;if(nxt<aR){Z nS=1u-sl;if(en>=1u){if(nS Tn)bl Tb::MTE1_MTE2>q2i ad bl Tb::MTE1_MTE2>(iX);}Z ncb=nxt%nC,nt0=nxt/nC,nr1=nt0%N1,nb=nt0/N1;Z nc0=ncb<<6u,nCurC=((Mc-nc0)>jv)?jv:(Mc-nc0);dO nbr=Tj(nb)*sS+Tj(nr1)*rW+nc0;Nd2NzX Ty(lX+nS*mR,lX+nS*mR+j3,d4,nbr,bc,N2,nCurC,b5,dS);if(nS Tn)d9 q3k q2i ad d9 q3k(iX);}if(bC){ps(h3);T7(bW,lA,bU,q40,q40,Tk(cw),1);T7(bX,lA,bV,q40,q40,Tk(cw),1);if(cw<=jw)h9<y7>()q2v{tO(bW,lA+1u*mE,bU);tO(bX,lA+1u*mE,bV);if(cw<=jw)h9<y7>();tO(bW,lA+2u*mE,bV);tO(bX,lA+4u*mE,bU);if(cw<=jw)h9<y7>();tO(bW,lA+3u*mE,bV);tO(bX,lA+5u*mE,bU);}ad{tO(bW,lA+1u*mE,bV);tO(bX,lA+2u*mE,bU);}}ad{Z nSt=b8?6u:3u;Z wOffs[6]={0u,mE,cl,cl+mE,cs,cs+mE};li(Z st=0u;st<nSt;++st){Z wOf=b8?wOffs[st]:((st Tn)?0u:((st==1u)?cl:cs))q2v q2g::TJ(lA,lW+wOf);ad q2g::Ub(lA,lW+wOf);ps(h3);if(st>0u)h9<y7>();Z grp=b8?(st>>1u):st;ag init=(st Tn);if(grp Tn){T7(bW,lA,bU,q40,q40,Tk(cw),init?1:0);T7(bX,lA,bV,q40,q40,Tk(cw),init?1:0);}q2h(grp==1u){tO(bW,lA,bV);}ad{tO(bX,lA,bU);}if(st+1u<nSt){ps(gQ);}}}ps(ib);_EA qm=b8?QuantMode_t::F322F16:QuantMode_t::NoQuant;copy_matrix_cc_to_gm(d4+bQ,bW,0,Tk(curC),Tk(N2),b5,q40,0,qm,0,YL);copy_matrix_cc_to_gm(d4+bQ+bc,bX,0,Tk(curC),Tk(N2),b5,q40,0,qm,0,YL);ps(gU);}h9<az>();}Tr q33 aH(dP dg,dP dh,Z N1,Z k2,Z N){F c1,s1;ah(k2,N,at,c1,s1);F cv=1.0f,sv Tw;dg[0]=1.0f;dh[0]Tw;li(Z r1=1u;r1 q2s r1){F nc=cv*c1-sv*s1;F ns=cv*s1+sv*c1;cv=nc;sv=ns;dg[r1]=cv;dh[r1]=sv;}}Tg Tp a0(dP bR,dP bI,dP twR,dP twI,dP dV,Z N1,Z k2,ag inv,K ac){if(k2 Tn||N1<=1u)e7;K e1=To>(N1);dP t0=dV,t1=dV+jz,t2=dV+jx,t3=dV+ny q3x aA(t0,bR,twR,e1,1,1,0,8,ac,1);aA(t1,bI,twI,e1,1,1,0,8,ac,1);aA(t2,bR,twI,e1,1,1,0,8,ac,1);aA(t3,bI,twR,e1,1,1,0,8,ac,1);oT;if(!inv){aX(bR,Ye,e1,Uc,ac,8,8);aK(bI,ZD,e1,Uc,ac,8,8);}ad{aK(bR,Ye,e1,Uc,ac,8,8);aX(bI,t3,t2,e1,Uc,ac,8,8);}oT;}Tg Tp aI(UR,ag f1,Z N1,Z W,ag inv,F sc,af F*cTab,af F*sTab,dP dV,dP t6,dP dc){if(f1){ag inD=dW(bo,bp,dg,dh,N1,W,inv,dV,t6,dc,lq,lq);Z tot=N1*W;if(!inD){Z e1=tot>>6u,rem=tot&63u;if(e1>0u){aL();T4(dg,bo,sc,To>(e1));T4(dh,bp,sc,To>(e1));}if(rem>0u){Z o=e1<<6u;Sm(rem);T4(dg+o,bo+o,sc,1);T4(dh+o,bp+o,sc,1)q3x}oT;}q2h(sc!=1.0f){Sb(dg,dh,tot,sc);}}ad{Dw(dg,dh,bo,bp,cTab,sTab,N1,W,sc,dV);}}an<au DT>Tr q33 S3(gn hGm,gn out,Z B,Z N,Z M,Z Bh,Z bP,Z N1,Z N2,Z vI,Z bd,ag nO){by ag kC=h4<DT,ak>::value;by Yq;Z ct q2r(B>>1u):B;Z Mc=(Tq 1u)q3w:M;Z rW q2r M:(2u*Mc);dO sS q2r(Tj(2u)*N*M):(Tj(N)*rW);dO bc q2r(Tj(N)*M):Tj(Mc);dO hE=Tj(N)*M*(kC?lf:j8);dP ub=Te dP>(j9);dP aRe=ub;dP aIm=ub+jz;dP bRe=ub+jx;dP bIm=ub+ny;dP oAR=ub+j3;dP oAI=ub+yf;dP oBR=ub+nn;dP oBI=ub+14336u;dP hA0=ub+mR;dP hA1=ub+18432u;dP hB0=ub+20480u;dP hB1=ub+22528u;dP dV=ub+nw;H d0=Te H>(ub+36864u);H d1=d0+jz;H d2=d0+jx;H d3=d0+ny;H cf=Te H>(ub+40960u);H ch=cf+jz;H h2=cf+jx;H ci=cf+ny;dP t6=ub+45056u;dP dc=ub+45952u;dP z0=ub+46144u;dP z1=ub+46208u;dP cK=ub+46272u;dP cO=ub+46528u;dP cj=ub+46784u;dP ck=ub+47040u;U rG=TA(ub+47296u);dP w0=ub+47360u;dP w1=ub+47392u;dP w2=ub+47424u;dP w3=ub+47456u;K nB=To>((N1+7u)>>3u);ag f1=(N1==8u||N1==jw||N1==j1);if(f1)a2(t6,dc);F fC[64],fS[64],bA[64],bB[64];if(!f1){a1(fC,fS,N1,at);a1(bA,bB,N1,am);}F zC=1.0f,zS Tw;if(Tq 1u)ah(1u,M,at,zC,zS);F b2=1.0f q2v{b2=1.0f/T9 F>(T9 bu>(N1));}ad{b2=nO?(1.0f/T9 F>(T9 bu>(N))):1.0f;}Th(kC){Z nC=(Mc+63u)>>6u;Z aR=ct*N2*nC;Z bL=(aR+bd-1u)/bd;Z tBeg=vI*bL;Z cP=((tBeg+bL)>aR)?aR:(tBeg+bL);K c3=To>(N1);Z bm=nF;li(Z tk=tBeg;tk<cP;++tk){Z cb=tk%nC;Z t0=tk/nC;Z b=t0%ct;Z k2=t0/ct;Z bh=(Bh==1u)?0u:b;Z c0=cb<<6u;Z ln=((Mc-c0)>jv)?jv:(Mc-c0);dO bQ=Tj(b)*sS+Tj(k2*N1)*rW+c0;dO bS=bQ+bc;ps(gF);ax<at>(aRe,d0,Tl ab q2w+bQ,N1,ln,rW,jv);ax<at>(aIm,d1,Tl ab q2w+bS,N1,ln,rW,jv);d9 q2j q2i dO cD=Tj(bh)*hE q4r(2u*M)+2u*c0;ax<at>(bRe,cf,Tl ab*>(hGm)+cD,N1,2u*ln,N2*2u*M,jy);d9 q2j(iX);if(k2>0u&&N1>1u&&k2!=bm){if(bm!=nF){ps(V_S);}aH(w0,w1,N1,k2,N);ps(S_V);vbrcb(TA(cK),TA(w0),1,8,nB);vbrcb(TA(cO),TA(w1),1,8,nB);oT;bm=k2;}bl q2j q2i a0(aRe,aIm,cK,cO,dV,N1,k2,at,8u);aI(q14,jv,Zw,dc);bl q2j(iX)q3x K rpH=To>(N1*2u);R4(TA(hA0),TA(bRe),TA(bRe),rpH);Bv(TA(hA1),TA(bRe),TA(bRe),rpH);oT;SY(aRe,oAR,hA0,c3);SY(aIm,oAI,hA1,c3);SY(bRe,oAR,hA1,c3);SY(bIm,oAI,hA0,c3);oT;S_(oAR,aRe,aIm,c3);SZ(oAI,bRe,bIm,c3);oT;aI(aRe,aIm,oAR,oAI,f1,N1,jv,am,q05);a0(aRe,aIm,cK,cO,dV,N1,k2,am,8u);ps(ie);a3<at>(Tl ab q2w+bQ,aRe,d0,N1,ln,rW,jv);a3<at>(Tl ab q2w+bS,aIm,d1,N1,ln,rW,jv);ps(gS);}e7;}Z hM=(Mc-1u)>>1u;Z nP=(hM+63u)>>6u;Z tP=ct*N2*nP;Z bK=(tP+bd-1u)/bd;Z pBeg=vI*bK;Z pEnd=((pBeg+bK)>tP)?tP:(pBeg+bK);K c3=To>(N1);Z tot64=N1*jv;Z hS=N2*M;dP cB=ub,cC=ub+jx;dP oA=ub+j3,cE=ub+nn;Z pL=nF,bb=nF,bm=nF;li(Z tk=pBeg;tk<pEnd;++tk){Z b=tk%ct;Z t0=tk/ct;Z k2=t0%N2;Z pBlk=t0/N2;Z k2c q5a 0u:(N2-k2);Z cLo=1u+(pBlk<<6u);Z ln=((hM-cLo+1u)>jv)?jv:(hM-cLo+1u);Z cHi=Mc-(cLo+ln-1u);dO bF=Tj(b)*sS+Tj(k2*N1)*rW+cLo;dO bH=Tj(b)*sS+Tj(k2c*N1)*rW+cHi;ps(gF);Z dStr=b8?jv:jy;Tz(cB,d0,out,bF,Yt);Tz(cC,d1,out,bF+bc,Yt);Tz(cB+jv,d2,out,bH,Yt);Tz(cC+jv,d3,out,bH+bc,Yt);d9 q2j q2i Z bh0=0u,bh1=0u;if(Tq 1u){dO hB=Tj((Bh==1u)?0u:b)*hE;TI(hA0,cf,hGm,hB q4r M+cLo);TI(hA1,ch,hGm,hB q4r M+cLo+Mc);TI(hB0,h2,hGm,hB q49 M+cHi);TI(hB1,ci,hGm,hB q49 M+cHi+Mc);}ad{bh0=(Bh==1u)?0u:(2u*b);bh1=(Bh==1u)?0u:(2u*b+1u);dO h0=Tj(bh0)*hE;dO h1=Tj(bh1)*hE;TI(hA0,cf,hGm,h0 q4r M+cLo);TI(hB0,h2,hGm,h0 q49 M+cHi);if q4a{TI(hA1,ch,hGm,h1 q4r M+cLo);TI(hB1,ci,hGm,h1 q49 M+cHi);}}d9 q2j(iX);ag qR=(ln!=pL);ag qZ=(Tq 1u&&cLo!=bb);ag qT=(k2>0u&&N1>1u&&k2!=bm);if(qR||qZ||qT){if(tk!=pBeg){ps(V_S);}if(qR){li(Z j=0u;j q3g j)rG[j]=((j<ln)?(ln-1u-j):0u)*4u;pL=ln;}if(qZ){F cr,sr;ah(cLo,M,at,cr,sr);z0[0]=cr;z1[0]=sr;li(Z j=1u;j<ln;++j){F nc=cr*zC-sr*zS;F ns=cr*zS+sr*zC;cr=nc;sr=ns;z0[j]=cr;z1[j]=sr;}bb=cLo;}if(qT){aH(w0,w1,N1,k2,N);aH(w2,w3,N1,k2c,N);bm=k2;}ps(S_V);if(qT){vbrcb(TA(cK),TA(w0),1,8,nB);vbrcb(TA(cO),TA(w1),1,8,nB);vbrcb(TA(cj),TA(w2),1,8,nB);vbrcb(TA(ck),TA(w3),1,8,nB);oT;}}bl q2j q2i Th(b8){aL();aV(cB,d0,c3,Yv,4);aV(cC,d1,c3,Yv,4);aV(cB+jv,d2,c3,Yv,4);aV(cC+jv,d3,c3,Yv,4);oT;}a0(cB,cC,cK,cO,dV,N1,k2,at,jw);a0(cB+jv,cC+jv,cj,ck,dV,N1,k2c,at,jw);aI(oA,cE,cB,cC,f1,N1,jy,Zw,dc);bl q2j(iX)q2v{b6(hA0,cf,tot64);b6(hB0,h2,tot64);if(Tq 1u||bh1!=bh0){b6(hA1,ch,tot64);b6(hB1,ci,tot64);}oT;}dP eR=dV,eI=dV+jz;dP oR=dV+jx,oI=dV+ny;dP fLR=dV+j3,fLI=dV+yf;dP bReT=cB,bImT=cB+jz,hReT=cC,hImT=cC+jz q3x if(Tq 1u){q5m{Z k1c q5a((k1 Tn)?0u:(N1-k1)):(N1-1u-k1);h8(TA(bReT+k1*jv),Ym(Tm>(oA q3u)),8,1);h8(TA(bImT+k1*jv),Ym(Tm>(cE q3u)),8,1);h8(TA(hReT+k1*jv),Ym(Tm>(hB1+k1c*jv)),8,1);h8(TA(hImT+k1*jv),Ym(Tm>(hB0+k1c*jv)),8,1);}oT;SZ(hA0,hA0,hReT,c3);SZ(hA1,hA1,hImT,c3);oT;SZ(eR,hA0,hA1,c3);S_(eI,hA0,hA1,c3);oT;T4(eR,eR,0.25f,c3);T4(eI,eI,0.25f,c3);oT;aA(oR,eI,z1,c3,Uc,8,8,0);aA(hReT,eI,z0,c3,Uc,8,8,0);oT;SZ(hA0,eR,oR,c3);S_(hA1,eR,oR,c3);oT;aA(eR,hA0,oA,q1y);aA(eI,hA0,cE,q1y);SY(oR,hA1,bReT,c3);SY(oI,hA1,bImT,c3);SY(hB0,hReT,bImT,c3);SY(hB1,hReT,bReT,c3);aA(fLR,hReT,cE,q1y);aA(fLI,hReT,oA,q1y);oT;aK(cB,eR,hB0,c3,Uc,16,8,8);aK(cC,eI,hB1,c3,Uc,16,8,8);SZ(fLR,oR,fLR,c3);SZ(fLI,oI,fLI,c3);oT;q5m{Z k1c q5a((k1 Tn)?0u:(N1-k1)):(N1-1u-k1);h8(TA(cB q3u),Ym(Tm>(fLR+k1*jv)),8,1);h8(TA(cC q3u),Ym(Tm>(fLI+k1*jv)),8,1);}oT;}ad{q5m{Z k1c q5a((k1 Tn)?0u:(N1-k1)):(N1-1u-k1);h8(TA(bReT+k1*jv),Ym(Tm>(oA q3u)),8,1);h8(TA(bImT+k1*jv),Ym(Tm>(cE q3u)),8,1);h8(TA(hReT+k1*jv),Ym(Tm>(hB0+k1c*jv)),8,1);if q4a h8(TA(hImT+k1*jv),Ym(Tm>(hB1+k1c*jv)),8,1);}oT;SZ(hA0,hA0,hReT,c3);if q4a SZ(hA1,hA1,hImT,c3);aK(eR,oA,bReT,c3,Uc,8,16,8);aX(eI,cE,bImT,c3,Uc,8,16,8);aK(oR,cE,bImT,c3,Uc,8,16,8);aX(oI,bReT,oA,q1y);oT;T4(hA0,hA0,0.25f,c3);if q4a T4(hA1,hA1,0.25f,c3);oT;dP h1Ptr=q4a?hA1:hA0;SY(eR,eR,hA0,c3);SY(eI,eI,hA0,c3);SY(oR,oR,h1Ptr,c3);SY(oI,oI,h1Ptr,c3);oT;aX(cB,eR,oI,c3,Uc,16,8,8);aK(cC,eI,oR,c3,Uc,16,8,8);SZ(fLR,eR,oI,c3);S_(fLI,oR,eI,c3);oT;q5m{Z k1c q5a((k1 Tn)?0u:(N1-k1)):(N1-1u-k1);h8(TA(cB q3u),Ym(Tm>(fLR+k1*jv)),8,1);h8(TA(cC q3u),Ym(Tm>(fLI+k1*jv)),8,1);}oT;}aI(oA,cE,cB,cC,f1,N1,jy,am,q05);a0(oA,cE,cK,cO,dV,N1,k2,am,jw);a0(oA+jv,cE+jv,cj,ck,dV,N1,k2c,am,jw)q2v{aL();jg(d0,oA,c3,1,1,4,16);jg(d1,cE,c3,1,1,4,16);jg(d2,oA+jv,c3,1,1,4,16);jg(d3,cE+jv,c3,1,1,4,16);oT;}ps(ie);di Ty(out,bF,oA,d0,Yt);di Ty(out,bF+bc,cE,d1,Yt);di Ty(out,bH,oA+jv,d2,Yt);di Ty(out,bH+bc,cE+jv,d3,Yt);ps(gS);}dy(bd);Z bf=((Mc&1u)Tn)?2u:1u;Z nK2P=(N2>>1u)+1u;Z tS=ct*bf*nK2P;li(Z tk=vI;tk<tS;tk+=bd){Z k2=tk%nK2P,t0=tk/nK2P,sc=t0%bf,b=t0/bf;Z k2c q5a 0u:(N2-k2),d8=(sc Tn)?0u:(Mc>>1u);ag bO=(k2==k2c);dO bF=Tj(b)*sS+Tj(k2*N1)*rW+d8;dO bH=Tj(b)*sS+Tj(k2c*N1)*rW+d8;ps(gF);Tz(aRe,d0,out,bF,Z7);Tz(aIm,d1,out,bF+bc,Z7)q43{Tz(bRe,d2,out,bH,Z7);Tz(bIm,d3,out,bH+bc,Z7);}d9 q2j q2i Z bh0=0u,bh1=0u;if(Tq 1u){dO hB=Tj((Bh==1u)?0u:b)*hE;Z cL=(d8 Tn)?0u:(d8+Mc),cH=(d8 Tn)?Mc:d8;TO(hA0,cf,hGm,hB q4r M+d8);TO(hA1,ch,hGm,hB q4r M+d8+Mc);TO(hB0,h2,hGm,hB q49 M+cL);TO(hB1,ci,hGm,hB q49 M+cH);}ad{bh0=(Bh==1u)?0u:(2u*b);bh1=(Bh==1u)?0u:(2u*b+1u);dO h0=Tj(bh0)*hE,h1=Tj(bh1)*hE;TO(hA0,cf,hGm,h0 q4r M+d8)q43 TO(hB0,h2,hGm,h0 q49 M+d8);if q4a{TO(hA1,ch,hGm,h1 q4r M+d8)q43 TO(hB1,ci,hGm,h1 q49 M+d8);}}d9 q2j(iX);if(k2>0u&&N1>1u){if(tk!=vI){ps(V_S);}aH(w0,w1,N1,k2,N)q43 aH(w2,w3,N1,k2c,N);ps(S_V);}bl q2j q2i Th(b8){U9(aRe,d0);U9(aIm,d1)q43{U9(bRe,d2);U9(bIm,d3);}oT;}if(k2>0u&&N1>1u){ps(V_S);li(Z r1=1u;r1 q2s r1){F ar=aRe[Tx],ai=aIm[Tx],c1=w0[r1],s1=w1[r1];aRe[Tx]=ar*c1-ai*s1;aIm[Tx]=ar*s1+ai*c1 q43{F br=bRe[Tx],bi=bIm[Tx],c2=w2[r1],s2=w3[r1];bRe[Tx]=br*c2-bi*s2;bIm[Tx]=br*s2+bi*c2;}}ps(S_V);}aI(q14,jw,Zw,dc)q43 aI(oBR,oBI,bRe,bIm,f1,N1,jw,Zw,dc);bl q2j(iX)q2v{U9(hA0,cf);if(Tq 1u){U9(hA1,ch);U9(hB0,h2);U9(hB1,ci);}ad{if(!bO)U9(hB0,h2);if q4a{U9(hA1,ch)q43 U9(hB1,ci);}}oT;}ps(V_S);F wc=(Tq 1u&&d8>0u)?0.0f:1.0f;F ws=(Tq 1u&&d8>0u)?-1.0f:0.0f;dP bSrcR=bO?oAR:oBR,bSrcI=bO?oAI:oBI;dP bDstR=bO?aRe:bRe,bDstI=bO?aIm:bIm;dP hB0P=bO?hA0:hB0,hB1P=bO?hA1:hB1;q5m{Z k1c q5a((k1 Tn)?0u:(N1-k1)):(N1-1u-k1);if(bO&&k1>k1c)continue;F ar=oAR[k1 Tu],ai=oAI[k1 Tu],br=bSrcR q5h,bi=bSrcI q5h;F apR,apI,bpR,bpI;if(Tq 1u){F hLo=Tv(hA0[k1 Tu]+hB0 q5h);F hHi=Tv(hA1[k1 Tu]+hB1 q5h);F eRv=Tv(ar+br),eIv=Tv(ai-bi);F oRv=Tv(ai+bi),oIv=Tv(br-ar);F wOR=wc*oRv-ws*oIv,wOI=ws*oRv+wc*oIv;F gLR=(eRv+wOR)*hLo,gLI=(eIv+wOI)*hLo;F gHR=(eRv-wOR)*hHi,gHI=(eIv-wOI)*hHi;F epR=Tv(gLR+gHR),epI=Tv(gLI+gHI);F dR=Tv(gLR-gHR),dI=Tv(gLI-gHI);F opR=dR*wc+dI*ws,opI=dI*wc-dR*ws;apR=epR-opI;apI=epI+opR;bpR=epR+opI;bpI=opR-epI;}ad{F h0v=Tv(hA0[k1 Tu]+hB0P q5h);F h1v=(bh1==bh0)?h0v:(Tv(hA1[k1 Tu]+hB1P q5h));F f0R=Tv(ar+br)*h0v,f0I=Tv(ai-bi)*h0v;F f1R=Tv(ai+bi)*h1v,f1I=Tv(br-ar)*h1v;apR=f0R-f1I;apI=f0I+f1R;bpR=f0R+f1I;bpI=f1R-f0I;}aRe[k1 Tu]=apR;aIm[k1 Tu]=apI;if(!bO||k1!=k1c){bDstR q5h=bpR;bDstI q5h=bpI;}}ps(S_V);aI(q14,jw,am,q05)q43 aI(oBR,oBI,bRe,bIm,f1,N1,jw,am,q05);if(k2>0u&&N1>1u){ps(V_S);li(Z r1=1u;r1 q2s r1){F ar=oAR[Tx],ai=oAI[Tx],c1=w0[r1],s1=w1[r1];oAR[Tx]=ar*c1+ai*s1;oAI[Tx]=ai*c1-ar*s1 q43{F br=oBR[Tx],bi=oBI[Tx],c2=w2[r1],s2=w3[r1];oBR[Tx]=br*c2+bi*s2;oBI[Tx]=bi*c2-br*s2;}}ps(S_V);}Th(b8){b7(d0,oAR,N1 Tu);b7(d1,oAI,N1 Tu)q43{b7(d2,oBR,N1 Tu);b7(d3,oBI,N1 Tu);}oT;ps(ie);}ad{ps(ie);ps(S_MTE3);}di Ty(out,bF,oAR,d0,Z7);di Ty(out,bF+bc,oAI,d1,Z7)q43{di Ty(out,bH,oBR,d2,Z7);di Ty(out,bH+bc,oBI,d3,Z7);}ps(gS);}}an<au DT>Tr q33 RunCube2F_Ws0(UA,gn out,af e4 iM*td){Z B=td->B,N=td->N,M=td->M,Bh=td->Bh;Z bP=td->batchMode;Z Yc,M2=td->m2;Z uA=td->usedCores;ag nO=(td->norm!=0u);Z bid=T9 Z>(jf());be(at);if l9{jb()q3x}h9<az>();S0<DT>(out,N2,bid,uA);if l9{S1<DT,at>(gl,out,B,N,M,bP,M1,M2,bid,2u*uA,nO);}q2z;if l8{S2<DT,at>(out,B,N,M,bP,Um,bid,uA);}q2z;if l9{S3<DT>(h,out,B,N,M,Bh,bP,Um,bid,2u*uA,nO);}q2z;if l8{S2<DT,am>(out,B,N,M,bP,Um,bid,uA);}q2z;if l9{S1<DT,am>(gl,out,B,N,M,bP,M1,M2,bid,2u*uA,nO);}h9<az>();}}
Og,u32 lr>
__global__ gq ak fused_prop_step(UA,OK,gn j_,gn tiling){REGISTER_TILING_DEFAULT(iM)P_(lr==15u){nM;if(m15f::D15 Zs)e7;cy::RunShotBDf48 Zs;e7;}Om(lr==3u){IX nM;RunTiny4Raw<jt>(Ug,td->B,UF,OX,Oj 0u);e7;}Om(lr==5u){IX nM P_(!h4<jt,RA)yq::RunReal16_V3<jt UX;ad yq::RunC64_16_V3(Ug,td);e7;}Om(lr==14u){IX nM;RunExact8Entry<jt>(Ug,td->B,td->Bh,OX,Oj 0u);e7;}Om(lr==6u){IX nM P_(!h4<jt,RA)yq::RunFht32Real_V3<jt UX;ad yq::RunC64_32_V3(Ug,td);e7;}Om(lr==7u){IX nM;RunExactSqRaw<jt,jv>(Ug,td->B,jv,td->Bh,OX,td->gG,Oj 0u);e7;}Om(lr==4u){IX nM;RunSmallRectRaw<jt>(Ug,td->B,UF,OX,Oj 0u);e7;}Om(lr==9u){IX nM;RunMid128x64Raw<jt>(Ug,td->B,UF,OX,Oj 0u);e7;}Om(lr==8u){nM;q36(!h4<jt,RA){cube2f::RunCube2F_Ws0<jt UX;e7;}gn rawWs=(td->l7!=0u)?j_:out;RunSwapEngineRaw<jt>(Ug,rawWs,td->B,UF,OX,td->gG,td->l6,Oj 0u);e7;}Om(lr==2u){nM;if(td->nO Of ot==9u){pc Zs;e7;}q36(h4<jt,Rt){if(td->nO Of ot==10u){if l9{Pi<ae>(Ug,0u,td->B,UF,am,2u*OX);}e7;}if(td->nO Of RztNormFGuard(Ug,j_,td))e7;if(ot==2u){hhs256_fp16::RunHHS256_Fp16<UX;e7;}if(ot==3u){if(td->N==ju)P5<jt,jw,jw,0u,YL UX;q2h(td->N==jC)P5<jt,j1,jw,0u,YL UX;ad P5<jt,Zy,0u,YL UX;e7;}if(td->N==ju)P5<jt,jw,jw,0u,am,am UX;q2h(td->N==jC)P5<jt,j1,jw,0u,am,am UX;ad P5<jt,Zy,0u,am,am UX;e7;}q36(!h4<jt,RA&&!h4<jt,Rt){if(td->n2==0u){hhs128_fp32::RunHhs128Fp32<jt UX;e7;}}if(m15f::D2 Zs)e7 P_(!h4<jt,Rt){gn rawWs=(ot==0u)?j_:out;aF::RunPropCubeM64Raw<jt>(Ug,rawWs,td);}e7;}q36(lr==0u||(lr>=10u&&lr<=13u)){q36(h4<jt,RA&&lr==10u){nM;cube2f::RunCube2F_Ws0<jt UX;e7;}IX q36(h4<jt,Rt){nM P_(lr==0u)aF::HHS128_Fp16<UX;Om(lr==10u)P5<jt,jw,jw,0u UX;Om(lr==11u)P5<jt,j1,jw,1u UX;Om(lr==13u)P5<jt,j1,jw,2u UX;ad P5<jt,Zy,0u UX;}e7;}nM;RunMode1Raw Zs;}
