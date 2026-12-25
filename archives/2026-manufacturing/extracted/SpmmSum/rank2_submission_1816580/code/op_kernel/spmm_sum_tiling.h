// Tiling struct + FP16 fast engine definitions (Zero-Workspace)
#ifndef SPMM_SUM_TILING_H_STRUCT_
#define SPMM_SUM_TILING_H_STRUCT_
#include <cstdint>

struct SpmmSumTilingData {
    uint64_t M;
    uint64_t N;
    uint64_t E;
    uint64_t K;
    uint32_t mode;
    uint32_t usedCores;
    uint32_t kTile;
    uint32_t numKTiles;
    uint32_t blockSize;
    uint32_t numBlocks;
    uint32_t flags;
    uint32_t bsDisj;
};
#endif

#ifdef SPMM_INCLUDE_F16_FAST_V3
#ifndef SPMM_SUM_TILING_H_F16_FAST_V3_
#define SPMM_SUM_TILING_H_F16_FAST_V3_
namespace spmm_f16_fast{
using namespace AscendC;
using u64=uint64_t;
using u32=uint32_t;
using u16=uint16_t;
using u8=uint8_t;
using i64=int64_t;
using i32=int32_t;
#ifdef __DAV_C220_VEC__
__aicore__ inline __ubuf__ u8 *UbB(u64 bOff){return reinterpret_cast<__ubuf__ u8 *>(bOff);}
__aicore__ inline __ubuf__ half *UbH(u64 bOff){return reinterpret_cast<__ubuf__ half *>(bOff);}
__aicore__ inline __ubuf__ float *UbF(u64 bOff){return reinterpret_cast<__ubuf__ float *>(bOff);}
__aicore__ inline __ubuf__ u32 *UbU(u64 bOff){return reinterpret_cast<__ubuf__ u32 *>(bOff);}
__aicore__ inline __ubuf__ i32 *UbI(u64 bOff){return reinterpret_cast<__ubuf__ i32 *>(bOff);}
__aicore__ inline __ubuf__ i64 *UbL(u64 bOff){return reinterpret_cast<__ubuf__ i64 *>(bOff);}
__aicore__ inline __ubuf__ u64 *UbQ(u64 bOff){return reinterpret_cast<__ubuf__ u64 *>(bOff);}
__aicore__ inline void PbV(){pipe_barrier(PIPE_V);}
__aicore__ inline void Mask64(){SetMaskNorm();set_vector_mask(0ULL,~0ULL);}
__aicore__ inline void Mask32(){SetMaskNorm();set_vector_mask(0ULL,0xFFFFFFFFULL);}
__aicore__ inline void Mask8(){SetMaskNorm();set_vector_mask(0ULL,0xFFULL);}
__aicore__ inline void Shl4I32(__ubuf__ i32 *dst,__ubuf__ i32 *src,u8 rep){
vadd(dst,src,src,rep,1,1,1,8,8,8);PbV();
vadd(dst,dst,dst,rep,1,1,1,8,8,8);PbV();
vadd(dst,dst,dst,rep,1,1,1,8,8,8);PbV();
vadd(dst,dst,dst,rep,1,1,1,8,8,8);PbV();
}
__aicore__ inline void DirectCut(const __gm__ i64 *rpG,u64 mainBeg,u64 mainEnd,
u64 eMain0,u64 eMain1,u64 rowW,u64 targetW,
u64 &outR,u64 &outE){
const u64 totWork=(eMain1 - eMain0)+ rowW *(mainEnd - mainBeg);
if(targetW==0ULL){outR=mainBeg;outE=eMain0;return;}
if(targetW>=totWork){outR=mainEnd;outE=eMain1;return;}
u64 lo=mainBeg,hi=mainEnd;
#pragma clang loop unroll(disable)
while(lo + 1ULL < hi){
const u64 mid=(lo + hi)>>1u;
const u64 w=(u64(rpG[mid])- eMain0)+ rowW *(mid - mainBeg);
if(w<=targetW)lo=mid;else hi=mid;
}
const u64 eLo=u64(rpG[lo]),eHi=u64(rpG[lo + 1ULL]);
const u64 wLo=(eLo - eMain0)+ rowW *(lo - mainBeg);
const u64 rem=(targetW > wLo)?(targetW - wLo): 0ULL;
outR=lo;
outE=(eLo + rem < eHi)?(eLo + rem): eHi;
if(outE==eHi&&lo + 1ULL<=mainEnd)outR=lo + 1ULL;
}
__aicore__ inline u32 FindBatchEnd(const __ubuf__ i64 *rpUb,u32 ri,u32 nR,u64 e0,u64 WMAX){
if(u64(rpUb[nR])- e0<=WMAX)return nR;
u32 lo=ri + 1u,hi=nR;
#pragma clang loop unroll(disable)
while(lo + 1u < hi){
const u32 mid=(lo + hi)>>1u;
if(u64(rpUb[mid])- e0<=WMAX)lo=mid;else hi=mid;
}
return lo;
}
__aicore__ inline void LoadRp(__ubuf__ i64 *rpUb,const __gm__ i64 *rpG,u64 rBase,u32 cnt){
if(((rBase & 3ULL)==0ULL)&&((cnt & 3u)==0u)){
copy_gm_to_ubuf(rpUb,const_cast<__gm__ i64 *>(rpG + rBase),0,1,u16(cnt>>2u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ u8 *>(rpUb),
reinterpret_cast<__gm__ u8 *>(const_cast<__gm__ i64 *>(rpG))+ rBase * 8ULL,
0,1,cnt * 8u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
__aicore__ inline void LoadColVal(__ubuf__ i32 *colUb,__ubuf__ half *valUb,
const __gm__ i32 *colG,const __gm__ half *valG,
u64 eBase,u32 cnt){
const u32 cntAl=(cnt + 15u)& ~15u;
if((eBase & 15ULL)==0ULL&&((cnt & 15u)==0u)){
copy_gm_to_ubuf(colUb,const_cast<__gm__ i32 *>(colG + eBase),0,1,u16(cntAl>>3u),0,0);
copy_gm_to_ubuf(valUb,const_cast<__gm__ half *>(valG + eBase),0,1,u16(cntAl>>4u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ u8 *>(colUb),
reinterpret_cast<__gm__ u8 *>(const_cast<__gm__ i32 *>(colG))+ eBase * 4ULL,
0,1,cnt * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ u8 *>(valUb),
reinterpret_cast<__gm__ u8 *>(const_cast<__gm__ half *>(valG))+ eBase * 2ULL,
0,1,cnt * 2u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
}
__aicore__ inline void GatherMatK32(__ubuf__ half *dst,const __ubuf__ i32 *cp,
const __gm__ half *matG,u32 cnt){
__gm__ half *mG=const_cast<__gm__ half *>(matG);
u32 j=0u;
if((reinterpret_cast<u64>(cp)& 7ULL)!=0ULL&&cnt > 0u){
copy_gm_to_ubuf(dst,mG + u64(u32(cp[0]))* 32ULL,0,1,2,0,0);
j=1u;
}
#pragma clang loop unroll(disable)
for(;j + 16u<=cnt;j+=16u){
const __ubuf__ u64 *p=reinterpret_cast<const __ubuf__ u64 *>(cp + j);
const u64 q0=p[0],q1=p[1],q2=p[2],q3=p[3];
const u64 q4=p[4],q5=p[5],q6=p[6],q7=p[7];
copy_gm_to_ubuf(dst +(j + 0u)* 32u,mG +(q0 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 1u)* 32u,mG +(q0>>32u)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 2u)* 32u,mG +(q1 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 3u)* 32u,mG +(q1>>32u)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 4u)* 32u,mG +(q2 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 5u)* 32u,mG +(q2>>32u)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 6u)* 32u,mG +(q3 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 7u)* 32u,mG +(q3>>32u)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 8u)* 32u,mG +(q4 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 9u)* 32u,mG +(q4>>32u)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 10u)* 32u,mG +(q5 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 11u)* 32u,mG +(q5>>32u)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 12u)* 32u,mG +(q6 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 13u)* 32u,mG +(q6>>32u)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 14u)* 32u,mG +(q7 & 0xFFFFFFFFULL)* 32ULL,0,1,2,0,0);
copy_gm_to_ubuf(dst +(j + 15u)* 32u,mG +(q7>>32u)* 32ULL,0,1,2,0,0);
}
for(;j < cnt;++j){
copy_gm_to_ubuf(dst + j * 32u,mG + u64(u32(cp[j]))* 32ULL,0,1,2,0,0);
}
}
__aicore__ inline void GatherMatK8Aligned(__ubuf__ half *dst,const __ubuf__ i32 *cp,
const __gm__ half *matG,u32 cnt){
__gm__ half *mG=const_cast<__gm__ half *>(matG);
u32 j=0u;
if((reinterpret_cast<u64>(cp)& 7ULL)!=0ULL&&cnt > 0u){
copy_gm_to_ubuf(dst,mG +(u64(u32(cp[0]))& ~1ULL)* 8ULL,0,1,1,0,0);
j=1u;
}
#pragma clang loop unroll(disable)
for(;j + 16u<=cnt;j+=16u){
const __ubuf__ u64 *p=reinterpret_cast<const __ubuf__ u64 *>(cp + j);
const u64 q0=p[0],q1=p[1],q2=p[2],q3=p[3];
const u64 q4=p[4],q5=p[5],q6=p[6],q7=p[7];
copy_gm_to_ubuf(dst +(j + 0u)* 16u,mG +(q0 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 1u)* 16u,mG +((q0>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 2u)* 16u,mG +(q1 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 3u)* 16u,mG +((q1>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 4u)* 16u,mG +(q2 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 5u)* 16u,mG +((q2>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 6u)* 16u,mG +(q3 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 7u)* 16u,mG +((q3>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 8u)* 16u,mG +(q4 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 9u)* 16u,mG +((q4>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 10u)* 16u,mG +(q5 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 11u)* 16u,mG +((q5>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 12u)* 16u,mG +(q6 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 13u)* 16u,mG +((q6>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 14u)* 16u,mG +(q7 & 0xFFFFFFFEULL)* 8ULL,0,1,1,0,0);
copy_gm_to_ubuf(dst +(j + 15u)* 16u,mG +((q7>>32u)& ~1ULL)* 8ULL,0,1,1,0,0);
}
for(;j < cnt;++j){
copy_gm_to_ubuf(dst + j * 16u,mG +(u64(u32(cp[j]))& ~1ULL)* 8ULL,0,1,1,0,0);
}
}
__aicore__ inline void EmitRowK32(__ubuf__ float *outF32,__ubuf__ float *mF32,
u32 rr,u64 ra,u64 rb,u64 e0,
__ubuf__ u64 *remQ,u32 &nRem){
if(rb<=ra)return;
const u32 deg=u32(rb - ra),rel=u32(ra - e0);
__ubuf__ float *src=mF32 + rel * 32u;
if(deg==1u){
vadds(outF32 + rr * 32u,src,0.0f,1,1,1,4,4);
}else if(deg==2u){
vadd(outF32 + rr * 32u,src,src + 32u,1,1,1,1,4,4,4);
}else{
const u32 h=deg>>1u;
vadd(src,src,src +(deg - h)* 32u,u8(h),1,1,1,4,4,4);
remQ[nRem++]=u64(rr)|(u64(rel)<<16u)|(u64(deg - h)<<32u);
}
}
static __aicore__ __attribute__((noinline))void LevelReduceK32(
__ubuf__ float *outF32,__ubuf__ float *mF32,const __ubuf__ i64 *rpUb,
u32 r0,u32 r1,u64 e0,__ubuf__ u64 *remQ){
Mask32();
u32 nRem=0u;
u64 prev=u64(rpUb[r0]);
u32 rr=r0;
#pragma clang loop unroll(disable)
for(;rr + 8u<=r1;rr+=8u){
const u64 p1=u64(rpUb[rr + 1u]),p2=u64(rpUb[rr + 2u]),p3=u64(rpUb[rr + 3u]),p4=u64(rpUb[rr + 4u]);
const u64 p5=u64(rpUb[rr + 5u]),p6=u64(rpUb[rr + 6u]),p7=u64(rpUb[rr + 7u]),p8=u64(rpUb[rr + 8u]);
if(p8!=prev){
EmitRowK32(outF32,mF32,rr + 0u,prev,p1,e0,remQ,nRem);
EmitRowK32(outF32,mF32,rr + 1u,p1,p2,e0,remQ,nRem);
EmitRowK32(outF32,mF32,rr + 2u,p2,p3,e0,remQ,nRem);
EmitRowK32(outF32,mF32,rr + 3u,p3,p4,e0,remQ,nRem);
EmitRowK32(outF32,mF32,rr + 4u,p4,p5,e0,remQ,nRem);
EmitRowK32(outF32,mF32,rr + 5u,p5,p6,e0,remQ,nRem);
EmitRowK32(outF32,mF32,rr + 6u,p6,p7,e0,remQ,nRem);
EmitRowK32(outF32,mF32,rr + 7u,p7,p8,e0,remQ,nRem);
prev=p8;
}
}
for(;rr < r1;++rr){
const u64 rb=u64(rpUb[rr + 1u]);
EmitRowK32(outF32,mF32,rr,prev,rb,e0,remQ,nRem);
prev=rb;
}
if(nRem==0u)return;
PbV();
#pragma clang loop unroll(disable)
while(nRem > 0u){
u32 nextN=0u,i=0u;
#pragma clang loop unroll(disable)
for(;i + 4u<=nRem;i+=4u){
const u64 w0=remQ[i + 0u],w1=remQ[i + 1u],w2=remQ[i + 2u],w3=remQ[i + 3u];
const u64 ws[4]={w0,w1,w2,w3};
#pragma unroll
for(u32 k=0u;k < 4u;++k){
const u64 w=ws[k];
const u32 r=u32(w & 0xFFFFu),rel=u32((w>>16u)& 0xFFFFu),rem=u32(w>>32u);
__ubuf__ float *src=mF32 + rel * 32u;
if(rem==2u){
vadd(outF32 + r * 32u,src,src + 32u,1,1,1,1,4,4,4);
}else{
const u32 h=rem>>1u;
vadd(src,src,src +(rem - h)* 32u,u8(h),1,1,1,4,4,4);
remQ[nextN++]=u64(r)|(u64(rel)<<16u)|(u64(rem - h)<<32u);
}
}
}
for(;i < nRem;++i){
const u64 w=remQ[i];
const u32 r=u32(w & 0xFFFFu),rel=u32((w>>16u)& 0xFFFFu),rem=u32(w>>32u);
__ubuf__ float *src=mF32 + rel * 32u;
if(rem==2u){
vadd(outF32 + r * 32u,src,src + 32u,1,1,1,1,4,4,4);
}else{
const u32 h=rem>>1u;
vadd(src,src,src +(rem - h)* 32u,u8(h),1,1,1,4,4,4);
remQ[nextN++]=u64(r)|(u64(rel)<<16u)|(u64(rem - h)<<32u);
}
}
nRem=nextN;
if(nRem > 0u)PbV();
}
}
__aicore__ inline void EmitRowK8(__ubuf__ float *outF32,__ubuf__ float *mF32,
u32 rr,u64 ra,u64 rb,u64 e0,
__ubuf__ u64 *remQ,u32 &nRem){
if(rb<=ra)return;
const u32 deg=u32(rb - ra),rel=u32(ra - e0);
__ubuf__ float *src=mF32 + rel * 8u;
if(deg==1u){
vadds(outF32 + rr * 8u,src,0.0f,1,1,1,1,1);
}else if(deg==2u){
vadd(outF32 + rr * 8u,src,src + 8u,1,1,1,1,1,1,1);
}else{
const u32 h=deg>>1u;
if(h<=255u){
vadd(src,src,src +(deg - h)* 8u,u8(h),1,1,1,1,1,1);
}else{
vadd(src,src,src +(deg - h)* 8u,255u,1,1,1,1,1,1);
vadd(src + 255u * 8u,src + 255u * 8u,src +(deg - h + 255u)* 8u,u8(h - 255u),1,1,1,1,1,1);
}
remQ[nRem++]=u64(rr)|(u64(rel)<<16u)|(u64(deg - h)<<32u);
}
}
static __aicore__ __attribute__((noinline))void LevelReduceK8(
__ubuf__ float *outF32,__ubuf__ float *mF32,const __ubuf__ i64 *rpUb,
u32 r0,u32 r1,u64 e0,__ubuf__ u64 *remQ){
Mask8();
u32 nRem=0u;
u64 prev=u64(rpUb[r0]);
u32 rr=r0;
#pragma clang loop unroll(disable)
for(;rr + 8u<=r1;rr+=8u){
const u64 p1=u64(rpUb[rr + 1u]),p2=u64(rpUb[rr + 2u]),p3=u64(rpUb[rr + 3u]),p4=u64(rpUb[rr + 4u]);
const u64 p5=u64(rpUb[rr + 5u]),p6=u64(rpUb[rr + 6u]),p7=u64(rpUb[rr + 7u]),p8=u64(rpUb[rr + 8u]);
if(p8!=prev){
EmitRowK8(outF32,mF32,rr + 0u,prev,p1,e0,remQ,nRem);
EmitRowK8(outF32,mF32,rr + 1u,p1,p2,e0,remQ,nRem);
EmitRowK8(outF32,mF32,rr + 2u,p2,p3,e0,remQ,nRem);
EmitRowK8(outF32,mF32,rr + 3u,p3,p4,e0,remQ,nRem);
EmitRowK8(outF32,mF32,rr + 4u,p4,p5,e0,remQ,nRem);
EmitRowK8(outF32,mF32,rr + 5u,p5,p6,e0,remQ,nRem);
EmitRowK8(outF32,mF32,rr + 6u,p6,p7,e0,remQ,nRem);
EmitRowK8(outF32,mF32,rr + 7u,p7,p8,e0,remQ,nRem);
prev=p8;
}
}
for(;rr < r1;++rr){
const u64 rb=u64(rpUb[rr + 1u]);
EmitRowK8(outF32,mF32,rr,prev,rb,e0,remQ,nRem);
prev=rb;
}
if(nRem==0u)return;
PbV();
#pragma clang loop unroll(disable)
while(nRem > 0u){
u32 nextN=0u,i=0u;
#pragma clang loop unroll(disable)
for(;i + 4u<=nRem;i+=4u){
const u64 w0=remQ[i + 0u],w1=remQ[i + 1u],w2=remQ[i + 2u],w3=remQ[i + 3u];
const u64 ws[4]={w0,w1,w2,w3};
#pragma unroll
for(u32 k=0u;k < 4u;++k){
const u64 w=ws[k];
const u32 r=u32(w & 0xFFFFu),rel=u32((w>>16u)& 0xFFFFu),rem=u32(w>>32u);
__ubuf__ float *src=mF32 + rel * 8u;
if(rem==2u){
vadd(outF32 + r * 8u,src,src + 8u,1,1,1,1,1,1,1);
}else{
const u32 h=rem>>1u;
vadd(src,src,src +(rem - h)* 8u,u8(h),1,1,1,1,1,1);
remQ[nextN++]=u64(r)|(u64(rel)<<16u)|(u64(rem - h)<<32u);
}
}
}
for(;i < nRem;++i){
const u64 w=remQ[i];
const u32 r=u32(w & 0xFFFFu),rel=u32((w>>16u)& 0xFFFFu),rem=u32(w>>32u);
__ubuf__ float *src=mF32 + rel * 8u;
if(rem==2u){
vadd(outF32 + r * 8u,src,src + 8u,1,1,1,1,1,1,1);
}else{
const u32 h=rem>>1u;
vadd(src,src,src +(rem - h)* 8u,u8(h),1,1,1,1,1,1);
remQ[nextN++]=u64(r)|(u64(rel)<<16u)|(u64(rem - h)<<32u);
}
}
nRem=nextN;
if(nRem > 0u)PbV();
}
}
static __aicore__ __attribute__((noinline))void AccumLongK32(
__ubuf__ float *acc32,__ubuf__ half *matH0,
__ubuf__ float *mF32,__ubuf__ float *vF32,__ubuf__ float *vBrc,
__ubuf__ i32 *colUb,__ubuf__ half *valUb,u64 &cvBase,u32 &cvLen,
const __gm__ i32 *colG,const __gm__ half *valG,const __gm__ half *matG,
u64 eA,u64 eB,u64 E){
Mask32();
vector_dup(reinterpret_cast<__ubuf__ u32 *>(acc32),0u,1,1,1,4,4);PbV();
if(eB<=eA)return;
u64 cur=eA;
#pragma clang loop unroll(disable)
while(cur < eB){
if(cur < cvBase||cur>=cvBase + u64(cvLen)){
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);
cvBase=cur & ~15ULL;
cvLen=u32((E - cvBase > 2048ULL)? 2048ULL :(E - cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen);
}
const u64 segEnd=(eB < cvBase + u64(cvLen))? eB :(cvBase + u64(cvLen));
u32 off=u32(cur - cvBase),endOff=u32(segEnd - cvBase);
while(off < endOff){
const u32 cnt=(endOff - off > 256u)? 256u :(endOff - off);
GatherMatK32(matH0,colUb + off,matG,cnt);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
const u32 vAl=off & ~15u,vSub=off & 15u,vLen=vSub + cnt;
Mask64();
vconv_f162f32(vF32,valUb + vAl,u8((vLen + 63u)>>6u),1,1,8,4);
vconv_f162f32(mF32,matH0,u8((cnt * 32u + 63u)>>6u),1,1,8,4);PbV();
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
const u32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32 + vSubAl),1,8,u8((vSubRem + cnt + 7u)>>3u));PbV();
Mask32();
u32 ed=0u;
while(ed < cnt){
const u32 ec=(cnt - ed > 255u)? 255u :(cnt - ed);
vmul(mF32 + ed * 32u,mF32 + ed * 32u,vBrc +(vSubRem + ed)* 8u,u8(ec),1,1,0,4,4,1);
ed+=ec;
}
PbV();
u32 rem=cnt;
while(rem > 1u){
const u32 h=rem>>1u;
vadd(mF32,mF32,mF32 +(rem - h)* 32u,u8(h),1,1,1,4,4,4);PbV();
rem-=h;
}
vadd(acc32,acc32,mF32,1,1,1,1,4,4,4);PbV();
off+=cnt;
}
cur=segEnd;
}
}
static __aicore__ __attribute__((noinline))void RunSpmmF16K32ZeroWS(
const __gm__ i64 *rpG,const __gm__ i32 *colG,const __gm__ half *valG,
const __gm__ half *matG,__gm__ half *outG,__gm__ u8 *wsB,
u64 mainBeg,u64 mainEnd,u64 scrBeg,u64 scrRows,u64 E,u32 cores,u32 core){
if(core>=cores){PipeBarrier<PIPE_ALL>();return;}
const u64 e0All=u64(rpG[mainBeg]),e1All=u64(rpG[mainEnd]);
const u64 rowW=1ULL;
const u64 totWork=(e1All - e0All)+ rowW *(mainEnd - mainBeg);
const u64 w0=(u64(core)* totWork)/ u64(cores);
const u64 w1=(u64(core + 1u)* totWork)/ u64(cores);
u64 rStart=mainBeg,eLo=e0All,rEnd=mainEnd,eHi=e1All;
DirectCut(rpG,mainBeg,mainEnd,e0All,e1All,rowW,w0,rStart,eLo);
DirectCut(rpG,mainBeg,mainEnd,e0All,e1All,rowW,w1,rEnd,eHi);
u64 rEndIncl=rEnd;
if(rEnd < mainEnd&&eHi > u64(rpG[rEnd]))rEndIncl=rEnd + 1ULL;
__gm__ float *myPartGm=reinterpret_cast<__gm__ float *>(wsB + u64(core)* 160ULL);
__gm__ u64 *myMetaGm=reinterpret_cast<__gm__ u64 *>(wsB + u64(core)* 160ULL + 128ULL);
__ubuf__ half *matH0=UbH(0ULL);
__ubuf__ half *matH1=UbH(16384ULL);
__ubuf__ float *mF32=UbF(32768ULL);
__ubuf__ float *outF32=UbF(65536ULL);
__ubuf__ half *outH0=UbH(98304ULL);
__ubuf__ half *outH1=UbH(114688ULL);
__ubuf__ i32 *colUb=UbI(131072ULL);
__ubuf__ half *valUb=UbH(139264ULL);
__ubuf__ i64 *rpUb=UbL(143360ULL);
__ubuf__ float *vF32=UbF(147456ULL);
__ubuf__ float *vBrc=UbF(149504ULL);
__ubuf__ u64 *remQ=UbQ(158720ULL);
__ubuf__ float *acc32=UbF(160768ULL);
__ubuf__ float *rightSav=UbF(160896ULL);
__ubuf__ u64 *metaTmp=UbQ(161024ULL);
__ubuf__ float *wsRdF=UbF(161088ULL);
metaTmp[0]=0ULL;metaTmp[1]=0ULL;metaTmp[2]=0ULL;metaTmp[3]=0ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(myMetaGm,metaTmp,0,1,1,0,0);
set_flag(PIPE_MTE3,PIPE_S,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID4);
const u32 maxRows=256u,WMAX=256u;
u64 cvBase=~0ULL;u32 cvLen=0u;
bool hasRight=false;u64 rightRow=0ULL;
if(rStart < rEndIncl){
const u64 rpAtEnd=u64(rpG[rEndIncl]);
const u64 fullLim=(rEndIncl > 0ULL&&eHi < rpAtEnd)?(rEndIncl - 1ULL): rEndIncl;
u64 r=rStart;
{
const u64 a=u64(rpG[r]),b=u64(rpG[r + 1ULL]);
if(eLo > a){
const u64 cb=(b < eHi)? b : eHi;
if(cb > eLo){
AccumLongK32(acc32,matH0,mF32,vF32,vBrc,colUb,valUb,cvBase,cvLen,
colG,valG,matG,eLo,cb,E);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(myPartGm,acc32,0,1,4,0,0);
metaTmp[0]=r;metaTmp[1]=1ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(myMetaGm,metaTmp,0,1,1,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
++r;
}
}
u32 outBuf=0u;bool outBusy0=false,outBusy1=false;
#pragma clang loop unroll(disable)
while(r < fullLim){
const u32 nR=u32((fullLim - r > u64(maxRows))? u64(maxRows):(fullLim - r));
LoadRp(rpUb,rpG,r,nR + 1u);
Mask64();
vector_dup(reinterpret_cast<__ubuf__ u32 *>(outF32),0u,u8((nR * 32u + 63u)>>6u),1,1,8,8);PbV();
bool pipeAct=false,v2m0=false,v2m1=false;
u32 curBuf=0u,curR0=0u,curR1=0u,curCOff=0u,curTotE=0u;
u64 curE0=0ULL;
u32 ri=0u;
#pragma clang loop unroll(disable)
while(ri < nR||pipeAct){
bool launched=false;
u32 nxtR0=ri,nxtR1=ri,nxtCOff=0u,nxtTotE=0u;
u64 nxtE0=0ULL,nxtE1=0ULL;
const u32 nxtBuf=pipeAct ?(curBuf ^ 1u): 0u;
while(ri < nR){
const u64 a=u64(rpUb[ri]);
if(u64(rpUb[nR])==a){ri=nR;break;}
const u64 b=u64(rpUb[ri + 1u]);
if(b > a&&(b - a)> u64(WMAX))break;
nxtR0=ri;nxtE0=a;
nxtR1=FindBatchEnd(rpUb,ri,nR,a,u64(WMAX));
nxtE1=u64(rpUb[nxtR1]);
nxtTotE=u32(nxtE1 - nxtE0);
if(nxtTotE==0u){ri=nxtR1;continue;}
if(pipeAct&&(nxtE0 < cvBase||nxtE1 > cvBase + u64(cvLen)))break;
if(nxtE0 < cvBase||nxtE1 > cvBase + u64(cvLen)){
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);
cvBase=nxtE0 & ~15ULL;
cvLen=u32((E - cvBase > 2048ULL)? 2048ULL :(E - cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen);
}
nxtCOff=u32(nxtE0 - cvBase);
if(nxtBuf==0u){if(v2m0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=false;}}
else{if(v2m1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=false;}}
GatherMatK32((nxtBuf==0u)? matH0 : matH1,colUb + nxtCOff,matG,nxtTotE);
if(nxtBuf==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
ri=nxtR1;launched=true;break;
}
if(pipeAct){
if(curBuf==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
__ubuf__ half *mPtr=(curBuf==0u)? matH0 : matH1;
const u32 vAl=curCOff & ~15u,vSub=curCOff & 15u,vLen=vSub + curTotE;
Mask64();
vconv_f162f32(vF32,valUb + vAl,u8((vLen + 63u)>>6u),1,1,8,4);
vconv_f162f32(mF32,mPtr,u8((curTotE * 32u + 63u)>>6u),1,1,8,4);PbV();
if(curBuf==0u){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=true;}
else{set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=true;}
const u32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32 + vSubAl),1,8,u8((vSubRem + curTotE + 7u)>>3u));PbV();
Mask32();
u32 ed=0u;
while(ed < curTotE){
const u32 ec=(curTotE - ed > 255u)? 255u :(curTotE - ed);
vmul(mF32 + ed * 32u,mF32 + ed * 32u,vBrc +(vSubRem + ed)* 8u,u8(ec),1,1,0,4,4,1);
ed+=ec;
}
PbV();
LevelReduceK32(outF32,mF32,rpUb,curR0,curR1,curE0,remQ);PbV();
}
if(launched){
pipeAct=true;curBuf=nxtBuf;curR0=nxtR0;curR1=nxtR1;curE0=nxtE0;curCOff=nxtCOff;curTotE=nxtTotE;
}else{
pipeAct=false;
if(ri < nR){
const u64 a=u64(rpUb[ri]),b=u64(rpUb[ri + 1u]);
if(b > a&&(b - a)> u64(WMAX)){
if(v2m0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=false;}
if(v2m1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=false;}
AccumLongK32(outF32 + ri * 32u,matH0,mF32,vF32,vBrc,colUb,valUb,cvBase,cvLen,
colG,valG,matG,a,b,E);
++ri;
}
}
}
}
if(v2m0)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
if(v2m1)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);
if(outBuf==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=false;}}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=false;}}
__ubuf__ half *curOutH=(outBuf==0u)? outH0 : outH1;
Mask64();
vconv_f322f16(curOutH,outF32,u8((nR * 32u + 63u)>>6u),1,1,4,8);PbV();
if(outBuf==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);}
else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);}
copy_ubuf_to_gm(outG + r * 32ULL,curOutH,0,1,u16(nR * 2u),0,0);
if(outBuf==0u){set_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=true;}
else{set_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=true;}
outBuf^=1u;
r+=u64(nR);
}
if(r < rEndIncl){
const u64 a=u64(rpG[r]),ca=(a > eLo)? a : eLo;
if(eHi > ca){
AccumLongK32(rightSav,matH0,mF32,vF32,vBrc,colUb,valUb,cvBase,cvLen,
colG,valG,matG,ca,eHi,E);
hasRight=true;rightRow=r;
}
}
if(outBusy0)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outBusy1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
}
PipeBarrier<PIPE_ALL>();
SyncAll<true>();
if(hasRight){
Mask32();
vadds(acc32,rightSav,0.0f,1,1,1,4,4);PbV();
for(u32 idx=core + 1u;idx < cores;++idx){
__gm__ u64 *mG=reinterpret_cast<__gm__ u64 *>(wsB + u64(idx)* 160ULL + 128ULL);
copy_gm_to_ubuf(metaTmp,mG,0,1,1,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
if(metaTmp[1]!=0ULL&&metaTmp[0]==rightRow){
__gm__ float *pG=reinterpret_cast<__gm__ float *>(wsB + u64(idx)* 160ULL);
copy_gm_to_ubuf(wsRdF,pG,0,1,4,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vadd(acc32,acc32,wsRdF,1,1,1,1,4,4,4);PbV();
}else if(metaTmp[1]!=0ULL&&metaTmp[0]> rightRow){
break;
}
}
vconv_f322f16(outH0,acc32,1,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outG + rightRow * 32ULL,outH0,0,1,2,0,0);
}
PipeBarrier<PIPE_ALL>();
SyncAll<true>();
const u64 tR0=scrBeg +(u64(core)* scrRows)/ u64(cores);
const u64 tR1=scrBeg +(u64(core + 1u)* scrRows)/ u64(cores);
if(tR1 > tR0){
const u32 tn=u32(tR1 - tR0);
LoadRp(rpUb,rpG,tR0,tn + 1u);
for(u32 ri=0u;ri < tn;++ri){
const u64 a=u64(rpUb[ri]),b=u64(rpUb[ri + 1u]);
AccumLongK32(outF32 + ri * 32u,matH0,mF32,vF32,vBrc,colUb,valUb,cvBase,cvLen,colG,valG,matG,a,b,E);
}
Mask64();
vconv_f322f16(outH0,outF32,u8((tn * 32u + 63u)>>6u),1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);
copy_ubuf_to_gm(outG + tR0 * 32ULL,outH0,0,1,u16(tn * 2u),0,0);
}
ResetMask();
PipeBarrier<PIPE_ALL>();
}
static __aicore__ __attribute__((noinline))void AccumLongK8(
__ubuf__ float *acc8,__ubuf__ half *matH0,__ubuf__ half *matPack,
__ubuf__ float *mF32,__ubuf__ float *vF32,__ubuf__ float *vBrc,
__ubuf__ u32 *offPack,__ubuf__ u32 *baseOff4,__ubuf__ u32 *off8to4,__ubuf__ u16 *mask1U16,
__ubuf__ i32 *colUb,__ubuf__ half *valUb,u64 &cvBase,u32 &cvLen,
const __gm__ i32 *colG,const __gm__ half *valG,const __gm__ half *matG,
u64 eA,u64 eB,u64 E){
Mask8();
vector_dup(reinterpret_cast<__ubuf__ u32 *>(acc8),0u,1,1,1,1,1);PbV();
if(eB<=eA)return;
u64 cur=eA;
#pragma clang loop unroll(disable)
while(cur < eB){
if(cur < cvBase||cur>=cvBase + u64(cvLen)){
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);
cvBase=cur & ~15ULL;
cvLen=u32((E - cvBase > 2048ULL)? 2048ULL :(E - cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen);
}
const u64 segEnd=(eB < cvBase + u64(cvLen))? eB :(cvBase + u64(cvLen));
u32 off=u32(cur - cvBase),endOff=u32(segEnd - cvBase);
while(off < endOff){
const u32 cnt=(endOff - off > 512u)? 512u :(endOff - off);
GatherMatK8Aligned(matH0,colUb + off,matG,cnt);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
const u32 cAl=off & ~7u,cSub=off & 7u;
const u32 nU32=cnt * 4u,nRep4=(nU32 + 63u)>>6u;
const u32 cLenPad=cSub + nRep4 * 16u;
set_vector_mask(~0ULL,~0ULL);
vand(reinterpret_cast<__ubuf__ u16 *>(vF32),reinterpret_cast<__ubuf__ u16 *>(colUb + cAl),mask1U16,u8((cLenPad * 2u + 127u)>>7u),1,1,1,8,8,0);PbV();
Mask64();
Shl4I32(reinterpret_cast<__ubuf__ i32 *>(vF32),reinterpret_cast<__ubuf__ i32 *>(vF32),u8((cLenPad + 63u)>>6u));
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32),1,8,u8((cLenPad + 7u)>>3u));PbV();
vgather(offPack,off8to4,u32(reinterpret_cast<u64>(vBrc + cSub * 8u)),8,u8(nRep4));PbV();
vadd(reinterpret_cast<__ubuf__ i32 *>(offPack),reinterpret_cast<__ubuf__ i32 *>(offPack),reinterpret_cast<__ubuf__ i32 *>(baseOff4),u8(nRep4),1,1,1,8,8,8);PbV();
vgather(reinterpret_cast<__ubuf__ u32 *>(matPack),offPack,u32(reinterpret_cast<u64>(matH0)),8,u8(nRep4));PbV();
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
const u32 vAl=off & ~15u,vSub=off & 15u,vLen=vSub + cnt;
vconv_f162f32(vF32,valUb + vAl,u8((vLen + 63u)>>6u),1,1,8,4);
vconv_f162f32(mF32,matPack,u8((cnt * 8u + 63u)>>6u),1,1,8,4);PbV();
const u32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32 + vSubAl),1,8,u8((vSubRem + cnt + 7u)>>3u));PbV();
vmul(mF32,mF32,vBrc + vSubRem * 8u,u8((cnt * 8u + 63u)>>6u),1,1,1,8,8,8);PbV();
Mask8();
u32 rem=cnt;
while(rem > 1u){
const u32 h=rem>>1u;
u32 d=0u;
while(d < h){
const u32 c=(h - d > 255u)? 255u :(h - d);
vadd(mF32 + d * 8u,mF32 + d * 8u,mF32 +(rem - h + d)* 8u,u8(c),1,1,1,1,1,1);
d+=c;
}
PbV();
rem-=h;
}
vadd(acc8,acc8,mF32,1,1,1,1,1,1,1);PbV();
off+=cnt;
}
cur=segEnd;
}
}
static __aicore__ __attribute__((noinline))void RunSpmmF16K8ZeroWS(
const __gm__ i64 *rpG,const __gm__ i32 *colG,const __gm__ half *valG,
const __gm__ half *matG,__gm__ half *outG,__gm__ u8 *wsB,
u64 mainBeg,u64 mainEnd,u64 scrBeg,u64 scrRows,u64 E,u32 cores,u32 core){
if(core>=cores){PipeBarrier<PIPE_ALL>();return;}
const u64 e0All=u64(rpG[mainBeg]),e1All=u64(rpG[mainEnd]);
const u64 rowW=1ULL;
const u64 totWork=(e1All - e0All)+ rowW *(mainEnd - mainBeg);
const u64 w0=(u64(core)* totWork)/ u64(cores);
const u64 w1=(u64(core + 1u)* totWork)/ u64(cores);
u64 rStart=mainBeg,eLo=e0All,rEnd=mainEnd,eHi=e1All;
DirectCut(rpG,mainBeg,mainEnd,e0All,e1All,rowW,w0,rStart,eLo);
DirectCut(rpG,mainBeg,mainEnd,e0All,e1All,rowW,w1,rEnd,eHi);
u64 rEndIncl=rEnd;
if(rEnd < mainEnd&&eHi > u64(rpG[rEnd]))rEndIncl=rEnd + 1ULL;
__gm__ float *myPartGm=reinterpret_cast<__gm__ float *>(wsB + u64(core)* 64ULL);
__gm__ u64 *myMetaGm=reinterpret_cast<__gm__ u64 *>(wsB + u64(core)* 64ULL + 32ULL);
__ubuf__ half *matH0=UbH(0ULL);
__ubuf__ half *matH1=UbH(16384ULL);
__ubuf__ half *matPack=UbH(32768ULL);
__ubuf__ float *mF32=UbF(40960ULL);
__ubuf__ float *outF32=UbF(57344ULL);
__ubuf__ half *outH0=UbH(73728ULL);
__ubuf__ half *outH1=UbH(81920ULL);
__ubuf__ i32 *colUb=UbI(90112ULL);
__ubuf__ half *valUb=UbH(98304ULL);
__ubuf__ i64 *rpUb=UbL(102400ULL);
__ubuf__ float *vF32=UbF(108544ULL);
__ubuf__ float *vBrc=UbF(111616ULL);
__ubuf__ u32 *offPack=UbU(129280ULL);
__ubuf__ u32 *baseOff4=UbU(137472ULL);
__ubuf__ u32 *off8to4=UbU(145664ULL);
__ubuf__ u16 *mask1U16=reinterpret_cast<__ubuf__ u16 *>(UbB(153856ULL));
__ubuf__ u64 *remQ=UbQ(154112ULL);
__ubuf__ float *acc8=UbF(158208ULL);
__ubuf__ float *rightSav=UbF(158272ULL);
__ubuf__ u64 *metaTmp=UbQ(158336ULL);
__ubuf__ float *wsRdF=UbF(158400ULL);
metaTmp[0]=0ULL;metaTmp[1]=0ULL;metaTmp[2]=0ULL;metaTmp[3]=0ULL;
for(u32 i=0u;i < 64u;++i){
const u32 j=i>>2u,t=i & 3u;
baseOff4[i]=j * 32u + t * 4u;
off8to4[i]=j * 32u;
mask1U16[2u * i]=1u;mask1U16[2u * i + 1u]=0u;
}
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(myMetaGm,metaTmp,0,1,1,0,0);
set_flag(PIPE_S,PIPE_V,EVENT_ID4);wait_flag(PIPE_S,PIPE_V,EVENT_ID4);
Mask64();
for(u32 b=1u;b < 32u;++b){
const i32 dv=i32(b * 512u);
vadds(reinterpret_cast<__ubuf__ i32 *>(baseOff4)+ b * 64u,reinterpret_cast<__ubuf__ i32 *>(baseOff4),dv,1,1,1,8,8);
vadds(reinterpret_cast<__ubuf__ i32 *>(off8to4)+ b * 64u,reinterpret_cast<__ubuf__ i32 *>(off8to4),dv,1,1,1,8,8);
}
PbV();
set_flag(PIPE_MTE3,PIPE_S,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID4);
const u32 maxRows=512u,WMAX=512u;
u64 cvBase=~0ULL;u32 cvLen=0u;
bool hasRight=false;u64 rightRow=0ULL;
if(rStart < rEndIncl){
const u64 rpAtEnd=u64(rpG[rEndIncl]);
const u64 fullLim=(rEndIncl > 0ULL&&eHi < rpAtEnd)?(rEndIncl - 1ULL): rEndIncl;
u64 r=rStart;
{
const u64 a=u64(rpG[r]),b=u64(rpG[r + 1ULL]);
if(eLo > a){
const u64 cb=(b < eHi)? b : eHi;
if(cb > eLo){
AccumLongK8(acc8,matH0,matPack,mF32,vF32,vBrc,offPack,baseOff4,off8to4,mask1U16,
colUb,valUb,cvBase,cvLen,colG,valG,matG,eLo,cb,E);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(myPartGm,acc8,0,1,1,0,0);
metaTmp[0]=r;metaTmp[1]=1ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(myMetaGm,metaTmp,0,1,1,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
++r;
}
}
u32 outBuf=0u;bool outBusy0=false,outBusy1=false;
#pragma clang loop unroll(disable)
while(r < fullLim){
const u32 nR=u32((fullLim - r > u64(maxRows))? u64(maxRows):(fullLim - r));
LoadRp(rpUb,rpG,r,nR + 1u);
Mask64();
vector_dup(reinterpret_cast<__ubuf__ u32 *>(outF32),0u,u8((nR * 8u + 63u)>>6u),1,1,8,8);PbV();
bool pipeAct=false,v2m0=false,v2m1=false;
u32 curBuf=0u,curR0=0u,curR1=0u,curCOff=0u,curTotE=0u;
u64 curE0=0ULL;
u32 ri=0u;
#pragma clang loop unroll(disable)
while(ri < nR||pipeAct){
bool launched=false;
u32 nxtR0=ri,nxtR1=ri,nxtCOff=0u,nxtTotE=0u;
u64 nxtE0=0ULL,nxtE1=0ULL;
const u32 nxtBuf=pipeAct ?(curBuf ^ 1u): 0u;
while(ri < nR){
const u64 a=u64(rpUb[ri]);
if(u64(rpUb[nR])==a){ri=nR;break;}
const u64 b=u64(rpUb[ri + 1u]);
if(b > a&&(b - a)> u64(WMAX))break;
nxtR0=ri;nxtE0=a;
nxtR1=FindBatchEnd(rpUb,ri,nR,a,u64(WMAX));
nxtE1=u64(rpUb[nxtR1]);
nxtTotE=u32(nxtE1 - nxtE0);
if(nxtTotE==0u){ri=nxtR1;continue;}
if(pipeAct&&(nxtE0 < cvBase||nxtE1 > cvBase + u64(cvLen)))break;
if(nxtE0 < cvBase||nxtE1 > cvBase + u64(cvLen)){
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);
cvBase=nxtE0 & ~15ULL;
cvLen=u32((E - cvBase > 2048ULL)? 2048ULL :(E - cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen);
}
nxtCOff=u32(nxtE0 - cvBase);
if(nxtBuf==0u){if(v2m0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=false;}}
else{if(v2m1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=false;}}
GatherMatK8Aligned((nxtBuf==0u)? matH0 : matH1,colUb + nxtCOff,matG,nxtTotE);
if(nxtBuf==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
ri=nxtR1;launched=true;break;
}
if(pipeAct){
if(curBuf==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
__ubuf__ half *mPtr=(curBuf==0u)? matH0 : matH1;
const u32 cAl=curCOff & ~7u,cSub=curCOff & 7u;
const u32 nU32=curTotE * 4u,nRep4=(nU32 + 63u)>>6u;
const u32 cLenPad=cSub + nRep4 * 16u;
set_vector_mask(~0ULL,~0ULL);
vand(reinterpret_cast<__ubuf__ u16 *>(vF32),reinterpret_cast<__ubuf__ u16 *>(colUb + cAl),mask1U16,u8((cLenPad * 2u + 127u)>>7u),1,1,1,8,8,0);PbV();
Mask64();
Shl4I32(reinterpret_cast<__ubuf__ i32 *>(vF32),reinterpret_cast<__ubuf__ i32 *>(vF32),u8((cLenPad + 63u)>>6u));
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32),1,8,u8((cLenPad + 7u)>>3u));PbV();
vgather(offPack,off8to4,u32(reinterpret_cast<u64>(vBrc + cSub * 8u)),8,u8(nRep4));PbV();
vadd(reinterpret_cast<__ubuf__ i32 *>(offPack),reinterpret_cast<__ubuf__ i32 *>(offPack),reinterpret_cast<__ubuf__ i32 *>(baseOff4),u8(nRep4),1,1,1,8,8,8);PbV();
vgather(reinterpret_cast<__ubuf__ u32 *>(matPack),offPack,u32(reinterpret_cast<u64>(mPtr)),8,u8(nRep4));PbV();
if(curBuf==0u){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=true;}
else{set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=true;}
const u32 vAl=curCOff & ~15u,vSub=curCOff & 15u,vLen=vSub + curTotE;
vconv_f162f32(vF32,valUb + vAl,u8((vLen + 63u)>>6u),1,1,8,4);
vconv_f162f32(mF32,matPack,u8((curTotE * 8u + 63u)>>6u),1,1,8,4);PbV();
const u32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32 + vSubAl),1,8,u8((vSubRem + curTotE + 7u)>>3u));PbV();
vmul(mF32,mF32,vBrc + vSubRem * 8u,u8((curTotE * 8u + 63u)>>6u),1,1,1,8,8,8);PbV();
LevelReduceK8(outF32,mF32,rpUb,curR0,curR1,curE0,remQ);PbV();
}
if(launched){
pipeAct=true;curBuf=nxtBuf;curR0=nxtR0;curR1=nxtR1;curE0=nxtE0;curCOff=nxtCOff;curTotE=nxtTotE;
}else{
pipeAct=false;
if(ri < nR){
const u64 a=u64(rpUb[ri]),b=u64(rpUb[ri + 1u]);
if(b > a&&(b - a)> u64(WMAX)){
if(v2m0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=false;}
if(v2m1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=false;}
AccumLongK8(outF32 + ri * 8u,matH0,matPack,mF32,vF32,vBrc,offPack,baseOff4,off8to4,mask1U16,
colUb,valUb,cvBase,cvLen,colG,valG,matG,a,b,E);
++ri;
}
}
}
}
if(v2m0)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
if(v2m1)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);
if(outBuf==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=false;}}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=false;}}
__ubuf__ half *curOutH=(outBuf==0u)? outH0 : outH1;
Mask64();
vconv_f322f16(curOutH,outF32,u8((nR * 8u + 63u)>>6u),1,1,4,8);PbV();
if(outBuf==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);}
else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);}
const u32 totB=nR * 16u;
if(((r * 16ULL)& 31ULL)==0ULL&&((totB & 31u)==0u)){
copy_ubuf_to_gm(outG + r * 8ULL,curOutH,0,1,u16(totB>>5u),0,0);
}else{
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ u8 *>(outG + r * 8ULL),
reinterpret_cast<__ubuf__ u8 *>(curOutH),0,1,totB,0,0,0,0);
}
if(outBuf==0u){set_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=true;}
else{set_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=true;}
outBuf^=1u;
r+=u64(nR);
}
if(r < rEndIncl){
const u64 a=u64(rpG[r]),ca=(a > eLo)? a : eLo;
if(eHi > ca){
AccumLongK8(rightSav,matH0,matPack,mF32,vF32,vBrc,offPack,baseOff4,off8to4,mask1U16,
colUb,valUb,cvBase,cvLen,colG,valG,matG,ca,eHi,E);
hasRight=true;rightRow=r;
}
}
if(outBusy0)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outBusy1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
}
PipeBarrier<PIPE_ALL>();
SyncAll<true>();
if(hasRight){
Mask8();
vadds(acc8,rightSav,0.0f,1,1,1,1,1);PbV();
for(u32 idx=core + 1u;idx < cores;++idx){
__gm__ u64 *mG=reinterpret_cast<__gm__ u64 *>(wsB + u64(idx)* 64ULL + 32ULL);
copy_gm_to_ubuf(metaTmp,mG,0,1,1,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
if(metaTmp[1]!=0ULL&&metaTmp[0]==rightRow){
__gm__ float *pG=reinterpret_cast<__gm__ float *>(wsB + u64(idx)* 64ULL);
copy_gm_to_ubuf(wsRdF,pG,0,1,1,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vadd(acc8,acc8,wsRdF,1,1,1,1,1,1,1);PbV();
}else if(metaTmp[1]!=0ULL&&metaTmp[0]> rightRow){
break;
}
}
vconv_f322f16(outH0,acc8,1,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ u8 *>(outG + rightRow * 8ULL),
reinterpret_cast<__ubuf__ u8 *>(outH0),0,1,16u,0,0,0,0);
}
PipeBarrier<PIPE_ALL>();
SyncAll<true>();
const u64 tR0=scrBeg +(u64(core)* scrRows)/ u64(cores);
const u64 tR1=scrBeg +(u64(core + 1u)* scrRows)/ u64(cores);
if(tR1 > tR0){
const u32 tn=u32(tR1 - tR0);
LoadRp(rpUb,rpG,tR0,tn + 1u);
for(u32 ri=0u;ri < tn;++ri){
const u64 a=u64(rpUb[ri]),b=u64(rpUb[ri + 1u]);
AccumLongK8(outF32 + ri * 8u,matH0,matPack,mF32,vF32,vBrc,offPack,baseOff4,off8to4,mask1U16,colUb,valUb,cvBase,cvLen,colG,valG,matG,a,b,E);
}
Mask64();
vconv_f322f16(outH0,outF32,u8((tn * 8u + 63u)>>6u),1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);
copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ u8 *>(outG + tR0 * 8ULL),reinterpret_cast<__ubuf__ u8 *>(outH0),0,1,tn * 16u,0,0,0,0);
}
ResetMask();
PipeBarrier<PIPE_ALL>();
}
#endif
}


namespace spmm_f16_widek{
using namespace AscendC;
using u64=uint64_t;
using u32=uint32_t;
using u16=uint16_t;
using u8=uint8_t;
using i64=int64_t;
using i32=int32_t;
#ifdef __DAV_C220_VEC__
__aicore__ inline __ubuf__ half *UbH(u64 bOff){return reinterpret_cast<__ubuf__ half *>(bOff);}
__aicore__ inline __ubuf__ float *UbF(u64 bOff){return reinterpret_cast<__ubuf__ float *>(bOff);}
__aicore__ inline __ubuf__ i32 *UbI(u64 bOff){return reinterpret_cast<__ubuf__ i32 *>(bOff);}
__aicore__ inline __ubuf__ i64 *UbL(u64 bOff){return reinterpret_cast<__ubuf__ i64 *>(bOff);}
__aicore__ inline __ubuf__ u64 *UbQ(u64 bOff){return reinterpret_cast<__ubuf__ u64 *>(bOff);}
__aicore__ inline void PbV(){pipe_barrier(PIPE_V);}
__aicore__ inline void Mask64(){SetMaskNorm();set_vector_mask(0ULL,~0ULL);}
__aicore__ inline void DirectCut(const __gm__ i64 *rpG,u64 mainBeg,u64 mainEnd,
u64 eMain0,u64 eMain1,u64 rowW,u64 targetW,
u64 &outR,u64 &outE){
const u64 totWork=(eMain1 - eMain0)+ rowW *(mainEnd - mainBeg);
if(targetW==0ULL){outR=mainBeg;outE=eMain0;return;}
if(targetW>=totWork){outR=mainEnd;outE=eMain1;return;}
u64 lo=mainBeg,hi=mainEnd;
#pragma clang loop unroll(disable)
while(lo + 1ULL < hi){
const u64 mid=(lo + hi)>>1u;
const u64 w=(u64(rpG[mid])- eMain0)+ rowW *(mid - mainBeg);
if(w<=targetW)lo=mid;else hi=mid;
}
const u64 eLo=u64(rpG[lo]),eHi=u64(rpG[lo + 1ULL]);
const u64 wLo=(eLo - eMain0)+ rowW *(lo - mainBeg);
const u64 rem=(targetW > wLo)?(targetW - wLo): 0ULL;
outR=lo;
outE=(eLo + rem < eHi)?(eLo + rem): eHi;
if(outE==eHi&&lo + 1ULL<=mainEnd)outR=lo + 1ULL;
}
__aicore__ inline u32 FindBatchEnd(const __ubuf__ i64 * __restrict__ rpUb,u32 ri,u32 nR,u64 e0,u64 WMAX){
if(u64(rpUb[nR])- e0<=WMAX)return nR;
u32 lo=ri + 1u,hi=nR;
#pragma clang loop unroll(disable)
while(lo + 1u < hi){
const u32 mid=(lo + hi)>>1u;
if(u64(rpUb[mid])- e0<=WMAX)lo=mid;else hi=mid;
}
return lo;
}
__aicore__ inline void LoadRp(__ubuf__ i64 *rpUb,const __gm__ i64 *rpG,u64 rBase,u32 cnt){
if(((rBase & 3ULL)==0ULL)&&((cnt & 3u)==0u)){
copy_gm_to_ubuf(rpUb,const_cast<__gm__ i64 *>(rpG + rBase),0,1,u16(cnt>>2u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ u8 *>(rpUb),
reinterpret_cast<__gm__ u8 *>(const_cast<__gm__ i64 *>(rpG))+ rBase * 8ULL,
0,1,cnt * 8u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
__aicore__ inline void LoadColVal(__ubuf__ i32 *colUb,__ubuf__ half *valUb,
const __gm__ i32 *colG,const __gm__ half *valG,
u64 eBase,u32 cnt){
const u32 cntAl=(cnt + 15u)& ~15u;
if((eBase & 15ULL)==0ULL&&((cnt & 15u)==0u)){
copy_gm_to_ubuf(colUb,const_cast<__gm__ i32 *>(colG + eBase),0,1,u16(cntAl>>3u),0,0);
copy_gm_to_ubuf(valUb,const_cast<__gm__ half *>(valG + eBase),0,1,u16(cntAl>>4u),0,0);
}else{
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ u8 *>(colUb),
reinterpret_cast<__gm__ u8 *>(const_cast<__gm__ i32 *>(colG))+ eBase * 4ULL,
0,1,cnt * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ u8 *>(valUb),
reinterpret_cast<__gm__ u8 *>(const_cast<__gm__ half *>(valG))+ eBase * 2ULL,
0,1,cnt * 2u,0,0,0,0);
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID4);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
}
template <u32 KC>
__aicore__ inline void GatherMatWideK(__ubuf__ half * __restrict__ dst,
const __ubuf__ i32 * __restrict__ cp,
const __gm__ half *matStripG,u64 K,u32 cnt){
constexpr u16 BURST=u16(KC>>4u);
__gm__ half *mG=const_cast<__gm__ half *>(matStripG);
u32 j=0u;
if((reinterpret_cast<u64>(cp)& 7ULL)!=0ULL&&cnt > 0u){
copy_gm_to_ubuf(dst,mG + u64(u32(cp[0]))* K,0,1,BURST,0,0);
j=1u;
}
#pragma clang loop unroll(disable)
for(;j + 16u<=cnt;j+=16u){
const __ubuf__ u64 *p=reinterpret_cast<const __ubuf__ u64 *>(cp + j);
const u64 q0=p[0],q1=p[1],q2=p[2],q3=p[3];
const u64 q4=p[4],q5=p[5],q6=p[6],q7=p[7];
copy_gm_to_ubuf(dst +(j + 0u)* KC,mG +(q0 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 1u)* KC,mG +(q0>>32u)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 2u)* KC,mG +(q1 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 3u)* KC,mG +(q1>>32u)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 4u)* KC,mG +(q2 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 5u)* KC,mG +(q2>>32u)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 6u)* KC,mG +(q3 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 7u)* KC,mG +(q3>>32u)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 8u)* KC,mG +(q4 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 9u)* KC,mG +(q4>>32u)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 10u)* KC,mG +(q5 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 11u)* KC,mG +(q5>>32u)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 12u)* KC,mG +(q6 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 13u)* KC,mG +(q6>>32u)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 14u)* KC,mG +(q7 & 0xFFFFFFFFULL)* K,0,1,BURST,0,0);
copy_gm_to_ubuf(dst +(j + 15u)* KC,mG +(q7>>32u)* K,0,1,BURST,0,0);
}
for(;j < cnt;++j){
copy_gm_to_ubuf(dst + j * KC,mG + u64(u32(cp[j]))* K,0,1,BURST,0,0);
}
}
template <u32 KC>
__aicore__ inline void EmitRowWideK(__ubuf__ float * __restrict__ outF32,
__ubuf__ float * __restrict__ mF32,
u32 rr,u64 ra,u64 rb,u64 e0,
__ubuf__ u64 * __restrict__ remQ,u32 &nRem){
constexpr u32 C64=KC>>6u;
if(rb<=ra)return;
const u32 deg=u32(rb - ra),rel=u32(ra - e0);
__ubuf__ float *src=mF32 + rel * KC;
if(deg==1u){
vadds(outF32 + rr * KC,src,0.0f,u8(C64),1,1,8,8);
}else if(deg==2u){
vadd(outF32 + rr * KC,src,src + KC,u8(C64),1,1,1,8,8,8);
}else{
const u32 h=deg>>1u;
vadd(src,src,src +(deg - h)* KC,u8(h * C64),1,1,1,8,8,8);
remQ[nRem++]=u64(rr)|(u64(rel)<<16u)|(u64(deg - h)<<32u);
}
}
template <u32 KC>
static __aicore__ __attribute__((noinline))void LevelReduceWideK(
__ubuf__ float * __restrict__ outF32,__ubuf__ float * __restrict__ mF32,
const __ubuf__ i64 * __restrict__ rpUb,u32 r0,u32 r1,u64 e0,
__ubuf__ u64 * __restrict__ remQ){
constexpr u32 C64=KC>>6u;
Mask64();
u32 nRem=0u;
u64 prev=u64(rpUb[r0]);
u32 rr=r0;
#pragma clang loop unroll(disable)
for(;rr + 8u<=r1;rr+=8u){
const u64 p1=u64(rpUb[rr + 1u]),p2=u64(rpUb[rr + 2u]),p3=u64(rpUb[rr + 3u]),p4=u64(rpUb[rr + 4u]);
const u64 p5=u64(rpUb[rr + 5u]),p6=u64(rpUb[rr + 6u]),p7=u64(rpUb[rr + 7u]),p8=u64(rpUb[rr + 8u]);
if(p8!=prev){
EmitRowWideK<KC>(outF32,mF32,rr + 0u,prev,p1,e0,remQ,nRem);
EmitRowWideK<KC>(outF32,mF32,rr + 1u,p1,p2,e0,remQ,nRem);
EmitRowWideK<KC>(outF32,mF32,rr + 2u,p2,p3,e0,remQ,nRem);
EmitRowWideK<KC>(outF32,mF32,rr + 3u,p3,p4,e0,remQ,nRem);
EmitRowWideK<KC>(outF32,mF32,rr + 4u,p4,p5,e0,remQ,nRem);
EmitRowWideK<KC>(outF32,mF32,rr + 5u,p5,p6,e0,remQ,nRem);
EmitRowWideK<KC>(outF32,mF32,rr + 6u,p6,p7,e0,remQ,nRem);
EmitRowWideK<KC>(outF32,mF32,rr + 7u,p7,p8,e0,remQ,nRem);
prev=p8;
}
}
for(;rr < r1;++rr){
const u64 rb=u64(rpUb[rr + 1u]);
EmitRowWideK<KC>(outF32,mF32,rr,prev,rb,e0,remQ,nRem);
prev=rb;
}
if(nRem==0u)return;
PbV();
#pragma clang loop unroll(disable)
while(nRem > 0u){
u32 nextN=0u,i=0u;
#pragma clang loop unroll(disable)
for(;i + 4u<=nRem;i+=4u){
const u64 w0=remQ[i + 0u],w1=remQ[i + 1u],w2=remQ[i + 2u],w3=remQ[i + 3u];
const u64 ws[4]={w0,w1,w2,w3};
#pragma unroll
for(u32 k=0u;k < 4u;++k){
const u64 w=ws[k];
const u32 r=u32(w & 0xFFFFu),rel=u32((w>>16u)& 0xFFFFu),rem=u32(w>>32u);
__ubuf__ float *src=mF32 + rel * KC;
if(rem==2u){
vadd(outF32 + r * KC,src,src + KC,u8(C64),1,1,1,8,8,8);
}else{
const u32 h=rem>>1u;
vadd(src,src,src +(rem - h)* KC,u8(h * C64),1,1,1,8,8,8);
remQ[nextN++]=u64(r)|(u64(rel)<<16u)|(u64(rem - h)<<32u);
}
}
}
for(;i < nRem;++i){
const u64 w=remQ[i];
const u32 r=u32(w & 0xFFFFu),rel=u32((w>>16u)& 0xFFFFu),rem=u32(w>>32u);
__ubuf__ float *src=mF32 + rel * KC;
if(rem==2u){
vadd(outF32 + r * KC,src,src + KC,u8(C64),1,1,1,8,8,8);
}else{
const u32 h=rem>>1u;
vadd(src,src,src +(rem - h)* KC,u8(h * C64),1,1,1,8,8,8);
remQ[nextN++]=u64(r)|(u64(rel)<<16u)|(u64(rem - h)<<32u);
}
}
nRem=nextN;
if(nRem > 0u)PbV();
}
}
template <u32 KC>
__aicore__ inline void MulScaleWideK(__ubuf__ float *mF32,__ubuf__ float *vBrcBase,u32 cnt){
constexpr u8 RSTR=u8(KC>>3u);
Mask64();
vmul(mF32 + 0u,mF32 + 0u,vBrcBase,u8(cnt),1,1,0,RSTR,RSTR,1);
vmul(mF32 + 64u,mF32 + 64u,vBrcBase,u8(cnt),1,1,0,RSTR,RSTR,1);
if constexpr(KC>=256u){
vmul(mF32 + 128u,mF32 + 128u,vBrcBase,u8(cnt),1,1,0,RSTR,RSTR,1);
vmul(mF32 + 192u,mF32 + 192u,vBrcBase,u8(cnt),1,1,0,RSTR,RSTR,1);
}
}
template <u32 KC,u32 WMAX>
static __aicore__ __attribute__((noinline))void AccumLongWideK(
__ubuf__ float *accF32,__ubuf__ half *matH0,__ubuf__ half *matH1,
__ubuf__ float *mF32,__ubuf__ float *vF32,__ubuf__ float *vBrc,
__ubuf__ i32 *colUb,__ubuf__ half *valUb,u64 &cvBase,u32 &cvLen,
const __gm__ i32 *colG,const __gm__ half *valG,const __gm__ half *matStripG,
u64 K,u64 eA,u64 eB,u64 E){
constexpr u32 C64=KC>>6u;
Mask64();
vector_dup(reinterpret_cast<__ubuf__ u32 *>(accF32),0u,u8(C64),1,1,8,8);PbV();
if(eB<=eA)return;
u64 cur=eA;
bool pipeAct=false,v2m0=false,v2m1=false;
u32 curBuf=0u,curOff=0u,curCnt=0u;
#pragma clang loop unroll(disable)
while(cur < eB||pipeAct){
bool launched=false;
u32 nxtOff=0u,nxtCnt=0u;
const u32 nxtBuf=pipeAct ?(curBuf ^ 1u): 0u;
if(cur < eB){
bool needLoad=(cur < cvBase||cur>=cvBase + u64(cvLen));
if(!(pipeAct&&needLoad)){
if(needLoad){
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);
cvBase=cur & ~15ULL;
cvLen=u32((E - cvBase > 2048ULL)? 2048ULL :(E - cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen);
}
const u64 segEnd=(eB < cvBase + u64(cvLen))? eB :(cvBase + u64(cvLen));
nxtOff=u32(cur - cvBase);
const u32 avail=u32(segEnd - cur);
nxtCnt=(avail > WMAX)? WMAX : avail;
if(nxtBuf==0u){if(v2m0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=false;}}
else{if(v2m1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=false;}}
GatherMatWideK<KC>((nxtBuf==0u)? matH0 : matH1,colUb + nxtOff,matStripG,K,nxtCnt);
if(nxtBuf==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
cur+=u64(nxtCnt);
launched=true;
}
}
if(pipeAct){
if(curBuf==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
__ubuf__ half *mPtr=(curBuf==0u)? matH0 : matH1;
const u32 vAl=curOff & ~15u,vSub=curOff & 15u,vLen=vSub + curCnt;
Mask64();
vconv_f162f32(vF32,valUb + vAl,u8((vLen + 63u)>>6u),1,1,8,4);
vconv_f162f32(mF32,mPtr,u8(curCnt * C64),1,1,8,4);PbV();
if(curBuf==0u){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=true;}
else{set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=true;}
const u32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32 + vSubAl),
1,8,u8((vSubRem + curCnt + 7u)>>3u));PbV();
MulScaleWideK<KC>(mF32,vBrc + vSubRem * 8u,curCnt);PbV();
u32 rem=curCnt;
while(rem > 1u){
const u32 h=rem>>1u;
vadd(mF32,mF32,mF32 +(rem - h)* KC,u8(h * C64),1,1,1,8,8,8);PbV();
rem-=h;
}
vadd(accF32,accF32,mF32,u8(C64),1,1,1,8,8,8);PbV();
}
if(launched){
pipeAct=true;curBuf=nxtBuf;curOff=nxtOff;curCnt=nxtCnt;
}else{
pipeAct=false;
}
}
if(v2m0)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
if(v2m1)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);
}
template <u32 KC,u32 WMAX,u32 MAX_ROWS>
static __aicore__ __attribute__((noinline))void RunStripBodyWideK(
__ubuf__ half *matH0,__ubuf__ half *matH1,
__ubuf__ float *mF32,__ubuf__ float *outF32,
__ubuf__ half *outH0,__ubuf__ half *outH1,
__ubuf__ i32 *colUb,__ubuf__ half *valUb,__ubuf__ i64 *rpUb,
__ubuf__ float *vF32,__ubuf__ float *vBrc,__ubuf__ u64 *remQ,
u64 &cvBase,u32 &cvLen,
const __gm__ i64 *rpG,const __gm__ i32 *colG,const __gm__ half *valG,
const __gm__ half *matStripG,__gm__ half *outStripG,
u64 K,u64 E,u64 bodyStart,u64 bodyEnd){
constexpr u32 C64=KC>>6u;
constexpr u16 BURST=u16(KC>>4u);
const u16 dstGap=u16((K - u64(KC))>>4u);
u32 outBuf=0u;
bool outBusy0=false,outBusy1=false;
u64 r=bodyStart;
#pragma clang loop unroll(disable)
while(r < bodyEnd){
const u32 nR=u32((bodyEnd - r > u64(MAX_ROWS))? u64(MAX_ROWS):(bodyEnd - r));
LoadRp(rpUb,rpG,r,nR + 1u);
Mask64();
vector_dup(reinterpret_cast<__ubuf__ u32 *>(outF32),0u,u8(nR * C64),1,1,8,8);PbV();
bool pipeAct=false,v2m0=false,v2m1=false;
u32 curBuf=0u,curR0=0u,curR1=0u,curCOff=0u,curTotE=0u;
u64 curE0=0ULL;
u32 ri=0u;
#pragma clang loop unroll(disable)
while(ri < nR||pipeAct){
bool launched=false;
u32 nxtR0=ri,nxtR1=ri,nxtCOff=0u,nxtTotE=0u;
u64 nxtE0=0ULL,nxtE1=0ULL;
const u32 nxtBuf=pipeAct ?(curBuf ^ 1u): 0u;
while(ri < nR){
const u64 a=u64(rpUb[ri]);
if(u64(rpUb[nR])==a){ri=nR;break;}
const u64 b=u64(rpUb[ri + 1u]);
if(b > a&&(b - a)> u64(WMAX))break;
nxtR0=ri;nxtE0=a;
nxtR1=FindBatchEnd(rpUb,ri,nR,a,u64(WMAX));
nxtE1=u64(rpUb[nxtR1]);
nxtTotE=u32(nxtE1 - nxtE0);
if(nxtTotE==0u){ri=nxtR1;continue;}
if(pipeAct&&(nxtE0 < cvBase||nxtE1 > cvBase + u64(cvLen)))break;
if(nxtE0 < cvBase||nxtE1 > cvBase + u64(cvLen)){
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID4);
cvBase=nxtE0 & ~15ULL;
cvLen=u32((E - cvBase > 2048ULL)? 2048ULL :(E - cvBase));
LoadColVal(colUb,valUb,colG,valG,cvBase,cvLen);
}
nxtCOff=u32(nxtE0 - cvBase);
if(nxtBuf==0u){if(v2m0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=false;}}
else{if(v2m1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=false;}}
GatherMatWideK<KC>((nxtBuf==0u)? matH0 : matH1,colUb + nxtCOff,matStripG,K,nxtTotE);
if(nxtBuf==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
ri=nxtR1;launched=true;break;
}
if(pipeAct){
if(curBuf==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
__ubuf__ half *mPtr=(curBuf==0u)? matH0 : matH1;
const u32 vAl=curCOff & ~15u,vSub=curCOff & 15u,vLen=vSub + curTotE;
Mask64();
vconv_f162f32(vF32,valUb + vAl,u8((vLen + 63u)>>6u),1,1,8,4);
vconv_f162f32(mF32,mPtr,u8(curTotE * C64),1,1,8,4);PbV();
if(curBuf==0u){set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=true;}
else{set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=true;}
const u32 vSubAl=vSub & ~7u,vSubRem=vSub & 7u;
vbrcb(reinterpret_cast<__ubuf__ u32 *>(vBrc),reinterpret_cast<__ubuf__ u32 *>(vF32 + vSubAl),
1,8,u8((vSubRem + curTotE + 7u)>>3u));PbV();
MulScaleWideK<KC>(mF32,vBrc + vSubRem * 8u,curTotE);PbV();
LevelReduceWideK<KC>(outF32,mF32,rpUb,curR0,curR1,curE0,remQ);PbV();
}
if(launched){
pipeAct=true;curBuf=nxtBuf;curR0=nxtR0;curR1=nxtR1;
curE0=nxtE0;curCOff=nxtCOff;curTotE=nxtTotE;
}else{
pipeAct=false;
if(ri < nR){
const u64 a=u64(rpUb[ri]),b=u64(rpUb[ri + 1u]);
if(b > a&&(b - a)> u64(WMAX)){
if(v2m0){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);v2m0=false;}
if(v2m1){wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);v2m1=false;}
AccumLongWideK<KC,WMAX>(outF32 + ri * KC,matH0,matH1,mF32,vF32,vBrc,
colUb,valUb,cvBase,cvLen,colG,valG,matStripG,K,a,b,E);
++ri;
}
}
}
}
if(v2m0)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
if(v2m1)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);
if(outBuf==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=false;}}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=false;}}
__ubuf__ half *curOutH=(outBuf==0u)? outH0 : outH1;
Mask64();
vconv_f322f16(curOutH,outF32,u8(nR * C64),1,1,4,8);PbV();
if(outBuf==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);}
else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);}
if(dstGap==0u){
copy_ubuf_to_gm(outStripG + r * K,curOutH,0,1,u16(nR * u32(BURST)),0,0);
}else{
copy_ubuf_to_gm(outStripG + r * K,curOutH,0,u16(nR),BURST,0,dstGap);
}
if(outBuf==0u){set_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);outBusy0=true;}
else{set_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);outBusy1=true;}
outBuf^=1u;
r+=u64(nR);
}
if(outBusy0)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);
if(outBusy1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);
}
template <u32 KC,u32 WMAX,u32 MAX_ROWS>
__aicore__ inline void RunSpmmF16WideKImpl(GM_ADDR rpGm,GM_ADDR colGm,GM_ADDR valGm,
GM_ADDR matGm,GM_ADDR outGm,
u64 M,u64 N,u64 K,u64 E,u32 cores){
(void)N;
const u32 core=u32(GetBlockIdx());
if(core>=cores||M==0ULL||K==0ULL){PipeBarrier<PIPE_ALL>();return;}
const __gm__ i64 *rpG=reinterpret_cast<const __gm__ i64 *>(rpGm);
const __gm__ i32 *colG=reinterpret_cast<const __gm__ i32 *>(colGm);
const __gm__ half *valG=reinterpret_cast<const __gm__ half *>(valGm);
const __gm__ half *matG=reinterpret_cast<const __gm__ half *>(matGm);
__gm__ half *outG=reinterpret_cast<__gm__ half *>(outGm);
const u32 nStripsTotal=u32(K / u64(KC));
u32 kGroups=1u;
if((nStripsTotal>=8u)&&((cores & 7u)==0u)&&((nStripsTotal & 7u)==0u))kGroups=8u;
else if((nStripsTotal>=4u)&&((cores & 3u)==0u)&&((nStripsTotal & 3u)==0u))kGroups=4u;
else if((nStripsTotal>=2u)&&((cores & 1u)==0u)&&((nStripsTotal & 1u)==0u))kGroups=2u;
const u32 rCores=cores / kGroups;
const u32 kg=core / rCores;
const u32 rc=core - kg * rCores;
const u32 stripsPerCore=nStripsTotal / kGroups;
__ubuf__ half *matH0=UbH(0ULL);
__ubuf__ half *matH1=UbH(24576ULL);
__ubuf__ float *mF32=UbF(49152ULL);
__ubuf__ float *outF32=UbF(98304ULL);
__ubuf__ half *outH0=UbH(131072ULL);
__ubuf__ half *outH1=UbH(147456ULL);
__ubuf__ i32 *colUb=UbI(163840ULL);
__ubuf__ half *valUb=UbH(172032ULL);
__ubuf__ i64 *rpUb=UbL(176128ULL);
__ubuf__ float *vF32=UbF(177152ULL);
__ubuf__ float *vBrc=UbF(178176ULL);
__ubuf__ u64 *remQ=UbQ(182272ULL);
__ubuf__ float *headAccF32=UbF(183296ULL);
__ubuf__ float *wsRdF=UbF(184320ULL);
__ubuf__ float *tailAcc0=UbF(185344ULL);
__ubuf__ float *tailAcc1=UbF(186368ULL);
__ubuf__ half *tailOut0=UbH(187392ULL);
__ubuf__ half *tailOut1=UbH(187904ULL);
const u64 S=u64(2u * rCores);
const bool canSplit=(rCores > 1u)&&(M>=S);
const u64 e0All=u64(rpG[0]),e1All=u64(rpG[M]);
const u64 rowW=1ULL;
const u64 totWork=(e1All - e0All)+ rowW * M;
u64 cvBase=~0ULL;u32 cvLen=0u;
if(!canSplit){
const u64 rBeg=(u64(rc)* M)/ u64(rCores);
const u64 rEnd=(u64(rc + 1u)* M)/ u64(rCores);
for(u32 st=0u;st < stripsPerCore;++st){
const u64 colBase=u64(kg + st * kGroups)* u64(KC);
RunStripBodyWideK<KC,WMAX,MAX_ROWS>(
matH0,matH1,mF32,outF32,outH0,outH1,
colUb,valUb,rpUb,vF32,vBrc,remQ,cvBase,cvLen,
rpG,colG,valG,matG + colBase,outG + colBase,K,E,rBeg,rEnd);
}
ResetMask();PipeBarrier<PIPE_ALL>();return;
}
u64 scrBeg=0ULL;
u64 bestE=u64(rpG[S])- e0All;
const u64 tailBeg=M - S;
const u64 tailE=e1All - u64(rpG[tailBeg]);
if(tailE < bestE){bestE=tailE;scrBeg=tailBeg;}
if(M>=3ULL * S){
const u64 midBeg=(M - S)>>1u;
const u64 midE=u64(rpG[midBeg + S])- u64(rpG[midBeg]);
if(midE < bestE){bestE=midE;scrBeg=midBeg;}
}
const u64 scrEnd=scrBeg + S;
const u64 w0=(u64(rc)* totWork)/ u64(rCores);
const u64 w1=(u64(rc + 1u)* totWork)/ u64(rCores);
u64 rStart=0ULL,eLo=e0All,rEnd=M,eHi=e1All;
DirectCut(rpG,0ULL,M,e0All,e1All,rowW,w0,rStart,eLo);
DirectCut(rpG,0ULL,M,e0All,e1All,rowW,w1,rEnd,eHi);
const u64 eStartRow0=(rStart < M)? u64(rpG[rStart]): e1All;
const u64 eStartRow1=(rStart < M)? u64(rpG[rStart + 1ULL]): e1All;
const bool isHelper=(rStart < M)&&(eLo > eStartRow0);
const u64 eHeadEnd=(eStartRow1 < eHi)? eStartRow1 : eHi;
bool isOwner=false;
u64 ownerRow=0ULL,eTailStart=0ULL,eTailEnd=0ULL;
if((rStart < M)&&(eLo==eStartRow0)&&(rStart==rEnd)&&(eHi < eStartRow1)){
isOwner=true;ownerRow=rStart;eTailStart=eLo;eTailEnd=eHi;
}else if((rEnd < M)&&(rEnd > rStart)){
const u64 eEndRow0=u64(rpG[rEnd]);
if(eHi > eEndRow0){
isOwner=true;ownerRow=rEnd;eTailStart=eEndRow0;eTailEnd=eHi;
}
}
const u64 bodyStart=(isHelper||(isOwner&&ownerRow==rStart))?(rStart + 1ULL): rStart;
const u64 bodyEnd=rEnd;
const u64 preBeg=bodyStart,preEnd=(bodyEnd < scrBeg)? bodyEnd : scrBeg;
const u64 postBeg=(bodyStart > scrEnd)? bodyStart : scrEnd,postEnd=bodyEnd;
const u64 inBeg=(bodyStart > scrBeg)? bodyStart : scrBeg,inEnd=(bodyEnd < scrEnd)? bodyEnd : scrEnd;
constexpr u32 C64=KC>>6u;
constexpr u16 BURST=u16(KC>>4u);
const u16 gap2D=u16((K - u64(KC))>>4u);
for(u32 stBase=0u;stBase < stripsPerCore;stBase+=2u){
const u32 stLim=(stBase + 2u<=stripsPerCore)?(stBase + 2u): stripsPerCore;
const u32 nSt=stLim - stBase;
for(u32 s=0u;s < nSt;++s){
const u64 colBase=u64(kg +(stBase + s)* kGroups)* u64(KC);
const __gm__ half *matS=matG + colBase;
__gm__ half *outS=outG + colBase;
if(isHelper){
AccumLongWideK<KC,WMAX>(headAccF32,matH0,matH1,mF32,vF32,vBrc,
colUb,valUb,cvBase,cvLen,colG,valG,matS,K,eLo,eHeadEnd,E);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outS +(scrBeg + u64(2u * rc))* K,
reinterpret_cast<__ubuf__ half *>(headAccF32),
0,2,BURST,0,gap2D);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
if(preBeg < preEnd){
RunStripBodyWideK<KC,WMAX,MAX_ROWS>(
matH0,matH1,mF32,outF32,outH0,outH1,
colUb,valUb,rpUb,vF32,vBrc,remQ,cvBase,cvLen,
rpG,colG,valG,matS,outS,K,E,preBeg,preEnd);
}
if(postBeg < postEnd){
RunStripBodyWideK<KC,WMAX,MAX_ROWS>(
matH0,matH1,mF32,outF32,outH0,outH1,
colUb,valUb,rpUb,vF32,vBrc,remQ,cvBase,cvLen,
rpG,colG,valG,matS,outS,K,E,postBeg,postEnd);
}
if(isOwner){
__ubuf__ float *tAcc=(s==0u)? tailAcc0 : tailAcc1;
AccumLongWideK<KC,WMAX>(tAcc,matH0,matH1,mF32,vF32,vBrc,
colUb,valUb,cvBase,cvLen,colG,valG,matS,K,eTailStart,eTailEnd,E);
}
}
PipeBarrier<PIPE_ALL>();
SyncAll<true>();
if(isOwner){
const u64 ownerRowEndWork=(u64(rpG[ownerRow + 1ULL])- e0All)+ rowW * ownerRow;
for(u32 s=0u;s < nSt;++s){
const u64 colBase=u64(kg +(stBase + s)* kGroups)* u64(KC);
__gm__ half *outS=outG + colBase;
__ubuf__ float *tAcc=(s==0u)? tailAcc0 : tailAcc1;
__ubuf__ half *tOut=(s==0u)? tailOut0 : tailOut1;
Mask64();
for(u32 c=rc + 1u;c < rCores;++c){
const u64 cw0=(u64(c)* totWork)/ u64(rCores);
if(cw0>=ownerRowEndWork)break;
copy_gm_to_ubuf(reinterpret_cast<__ubuf__ half *>(wsRdF),
outS +(scrBeg + u64(2u * c))* K,
0,2,BURST,gap2D,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vadd(tAcc,tAcc,wsRdF,u8(C64),1,1,1,8,8,8);PbV();
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
}
vconv_f322f16(tOut,tAcc,u8(C64),1,1,4,8);PbV();
}
}
PipeBarrier<PIPE_ALL>();
SyncAll<true>();
for(u32 s=0u;s < nSt;++s){
const u64 colBase=u64(kg +(stBase + s)* kGroups)* u64(KC);
const __gm__ half *matS=matG + colBase;
__gm__ half *outS=outG + colBase;
if(inBeg < inEnd){
RunStripBodyWideK<KC,WMAX,MAX_ROWS>(
matH0,matH1,mF32,outF32,outH0,outH1,
colUb,valUb,rpUb,vF32,vBrc,remQ,cvBase,cvLen,
rpG,colG,valG,matS,outS,K,E,inBeg,inEnd);
}
if(isOwner){
__ubuf__ half *tOut=(s==0u)? tailOut0 : tailOut1;
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outS + ownerRow * K,tOut,0,1,BURST,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
}
}
ResetMask();
PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void RunSpmmF16WideK(GM_ADDR rpGm,GM_ADDR colGm,GM_ADDR valGm,
GM_ADDR matGm,GM_ADDR outGm,
u64 M,u64 N,u64 K,u64 E,u32 cores){
if((K & 255ULL)==0ULL&&K>=256ULL){
RunSpmmF16WideKImpl<256u,48u,32u>(rpGm,colGm,valGm,matGm,outGm,M,N,K,E,cores);
}else{
RunSpmmF16WideKImpl<128u,96u,64u>(rpGm,colGm,valGm,matGm,outGm,M,N,K,E,cores);
}
}
#endif
}

#endif
#endif

#ifdef SPMM_INCLUDE_F16_MIRRORS
#ifndef SPMM_SUM_TILING_H_F16_MIRRORS_
#define SPMM_SUM_TILING_H_F16_MIRRORS_
class KernelSpmmK64F16{
using U64=uint64_t;using U32=uint32_t;using U16=uint16_t;using U8=uint8_t;
using I64=int64_t;using I32=int32_t;
static __aicore__ inline U32 MinU(U32 a,U32 b){return(a < b)? a : b;}
static __aicore__ inline U64 MinU64(U64 a,U64 b){return(a < b)? a : b;}
static __aicore__ inline void SetM2VK64(U32 s){if(s==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else if(s==1u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);else if(s==2u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);}
static __aicore__ inline void WaitM2VK64(U32 s){if(s==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else if(s==1u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);else if(s==2u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);}
static __aicore__ inline void SetV2M2K64(U32 s){if(s==0u)set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);else if(s==1u)set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);else if(s==2u)set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);else set_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);}
static __aicore__ inline void WaitV2M2K64(U32 s){if(s==0u)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);else if(s==1u)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);else if(s==2u)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);else wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);}
static __aicore__ inline void SetM3M2K64(U32 s){if(s==0u)set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID0);else if(s==1u)set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID1);else if(s==2u)set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID2);else set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID3);}
static __aicore__ inline void WaitM3M2K64(U32 s){if(s==0u)wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID0);else if(s==1u)wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID1);else if(s==2u)wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID2);else wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID3);}
static __aicore__ inline void SetM3VK64(U32 s){if(s==0u)set_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);else if(s==1u)set_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);else if(s==2u)set_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);else set_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);}
static __aicore__ inline void WaitM3VK64(U32 s){if(s==0u)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);else if(s==1u)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);else if(s==2u)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID2);else wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID3);}
static __aicore__ inline void FenceVM3K64(U32 s){if(s==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);}else if(s==1u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID1);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID1);}else if(s==2u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);}else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);}}
static __aicore__ inline void BuildIdx2048Sh10F16(__ubuf__ I32 *dst){
__ubuf__ U64 *i64=(__ubuf__ U64 *)(dst);
i64[0]=(0ULL<<10u)|(1ULL<<42u);i64[1]=(2ULL<<10u)|(3ULL<<42u);
i64[2]=(4ULL<<10u)|(5ULL<<42u);i64[3]=(6ULL<<10u)|(7ULL<<42u);
set_flag(PIPE_S,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
set_mask_norm();
set_vector_mask(0ULL,0xFFULL);vadds(dst + 8u,dst,8<<10,1,1,1,8,8);pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFFFULL);vadds(dst + 16u,dst,16<<10,1,1,1,8,8);pipe_barrier(PIPE_V);
set_vector_mask(0ULL,0xFFFFFFFFULL);vadds(dst + 32u,dst,32<<10,1,1,1,8,8);pipe_barrier(PIPE_V);
ResetMask();
vadds(dst + 64u,dst,64<<10,1,1,1,8,8);pipe_barrier(PIPE_V);
vadds(dst + 128u,dst,128<<10,2,1,1,8,8);pipe_barrier(PIPE_V);
vadds(dst + 256u,dst,256<<10,4,1,1,8,8);pipe_barrier(PIPE_V);
vadds(dst + 512u,dst,512<<10,8,1,1,8,8);pipe_barrier(PIPE_V);
vadds(dst + 1024u,dst,1024<<10,16,1,1,8,8);pipe_barrier(PIPE_V);
}
static __aicore__ inline void DirGatherByteShifted4F16(__ubuf__ U8 *gd,const __ubuf__ I32 *cp,const __gm__ U8 *mp,U32 cnt){
const __ubuf__ U64 *c64=(const __ubuf__ U64 *)(cp);
U32 nPair=cnt>>1u;
#pragma clang loop unroll(disable)
while(nPair>=4u){
const U64 u0=c64[0],u1=c64[1],u2=c64[2],u3=c64[3];
copy_gm_to_ubuf((__ubuf__ half *)(gd + 0u),(const __gm__ half *)(mp + U64(U32(u0))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 128u),(const __gm__ half *)(mp + U64(U32(u0>>32u))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 256u),(const __gm__ half *)(mp + U64(U32(u1))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 384u),(const __gm__ half *)(mp + U64(U32(u1>>32u))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 512u),(const __gm__ half *)(mp + U64(U32(u2))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 640u),(const __gm__ half *)(mp + U64(U32(u2>>32u))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 768u),(const __gm__ half *)(mp + U64(U32(u3))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 896u),(const __gm__ half *)(mp + U64(U32(u3>>32u))),0,1,4,0,0);
c64+=4u;gd+=1024u;nPair-=4u;
}
#pragma clang loop unroll(disable)
while(nPair > 0u){
const U64 u=*c64++;
copy_gm_to_ubuf((__ubuf__ half *)(gd + 0u),(const __gm__ half *)(mp + U64(U32(u))),0,1,4,0,0);
copy_gm_to_ubuf((__ubuf__ half *)(gd + 128u),(const __gm__ half *)(mp + U64(U32(u>>32u))),0,1,4,0,0);
gd+=256u;--nPair;
}
if(cnt & 1u)copy_gm_to_ubuf((__ubuf__ half *)(gd),(const __gm__ half *)(mp + U64(U32(cp[cnt - 1u]))),0,1,4,0,0);
}
static __aicore__ inline void MergePass4F16(__ubuf__ float *dst,__ubuf__ float *src,U32 total,U32 runLen){
const U32 step=runLen<<2u;
#pragma clang loop unroll(disable)
for(U32 off=0u;off < total;off+=step){
const U32 rem=total - off;
const U32 l0=MinU(runLen,rem);
const U32 l1=(rem > runLen)? MinU(runLen,rem - runLen): 0u;
if(l1==0u){
vadds(dst + off * 2u,src + off * 2u,0.0f,U8((l0 + 31u)>>5u),1,1,8,8);
}else{
const U32 l2=(rem > 2u * runLen)? MinU(runLen,rem - 2u * runLen): 0u;
const U32 l3=(rem > 3u * runLen)? MinU(runLen,rem - 3u * runLen): 0u;
const U64 validBit=(l3 > 0u)? 0xFULL :((l2 > 0u)? 0x7ULL : 0x3ULL);
const U64 src1=U64(l0)|(U64(l1)<<16u)|(U64(l2)<<32u)|(U64(l3)<<48u);
const U64 cfg=1ULL |(validBit<<8u);
__ubuf__ float *addrs[4]={
src + off * 2u,src +(off + runLen)* 2u,
src +(off + 2u * runLen)* 2u,src +(off + 3u * runLen)* 2u
};
vmrgsort4(dst + off * 2u,addrs,src1,cfg);
}
}
pipe_barrier(PIPE_V);
}
static __aicore__ inline void PrefixWave64FusedF16(__ubuf__ float *stageBase,__ubuf__ float *runSum,__ubuf__ float *pref0,__ubuf__ float *pref1){
__ubuf__ float *gP=stageBase + 64u;
vadd(gP + 1u * 64u,gP + 1u * 64u,gP + 0u * 64u,16,1,1,1,32,32,32);
vadd(gP + 3u * 64u,gP + 3u * 64u,gP + 2u * 64u,16,1,1,1,32,32,32);
vadds(stageBase,runSum,0.0f,1,1,1,8,8);
pipe_barrier(PIPE_V);
vadd(gP + 2u * 64u,gP + 2u * 64u,gP + 1u * 64u,16,1,1,1,32,32,32);
vadd(gP + 3u * 64u,gP + 3u * 64u,gP + 1u * 64u,16,1,1,1,32,32,32);
pipe_barrier(PIPE_V);
vadds(pref1,runSum,0.0f,1,1,1,8,8);
vadd(pref1 + 64u,gP + 3u * 64u,runSum,1,1,1,1,8,8,8);
vadd(pref1 + 2u * 64u,gP + 7u * 64u,gP + 3u * 64u,15,1,1,1,8,32,32);
pipe_barrier(PIPE_V);
vadds(pref0,pref1,0.0f,2,1,1,8,8);
vadd(pref0 + 2u * 64u,pref1 + 2u * 64u,pref1,15,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadds(pref1,pref0,0.0f,4,1,1,8,8);
vadd(pref1 + 4u * 64u,pref0 + 4u * 64u,pref0,13,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadds(pref0,pref1,0.0f,8,1,1,8,8);
vadd(pref0 + 8u * 64u,pref1 + 8u * 64u,pref1,9,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(gP + 0u * 64u,gP + 0u * 64u,pref0,16,1,1,1,32,32,8);
vadd(gP + 1u * 64u,gP + 1u * 64u,pref0,16,1,1,1,32,32,8);
vadd(gP + 2u * 64u,gP + 2u * 64u,pref0,16,1,1,1,32,32,8);
vadd(gP + 3u * 64u,gP + 3u * 64u,pref0,16,1,1,1,32,32,8);
vadd(runSum,stageBase,pref0 + 16u * 64u,1,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
}
static __aicore__ __attribute__((noinline))void RunK64F16ZeroTailM5(
const __gm__ I64 *rpGm,const __gm__ U32 *colGm,const __gm__ half *valGm,
const __gm__ half *matH,__gm__ half *outH,U32 core,U32 M32,U32 N32,U32 E32){
constexpr U32 NC=20u,W=64u,W_SH=6u,W_MK=63u,RES_SLOTS=21u,MAX_SAV_SLOTS=300u;
if(core>=NC)return;
constexpr U32 MG_STG_B=16896u;
constexpr U32 MG0_B=512u;
constexpr U32 RUNSUM_B=68096u;
constexpr U32 VALBRC_B=68352u;
constexpr U32 PREF0_B=70400u;
constexpr U32 COLW_B=74752u;
constexpr U32 VALW_B=78848u;
constexpr U32 SORTVAL_B=82944u;
constexpr U32 SAVLOW_B=91136u;
constexpr U32 SAVIDX_B=167936u;
constexpr U32 SAVSLT_B=172032u;
constexpr U32 PREF1_B=176128u;
constexpr U32 RP64_B=91136u;
constexpr U32 RPALLI_B=107520u;
constexpr U32 CIDX_B=115712u;
constexpr U32 RPFPAD_B=123904u;
constexpr U32 RPTMPF_B=132352u;
constexpr U32 PACKK_B=140544u;
constexpr U32 PACKV_B=148736u;
constexpr U32 RPTMPF2_B=156928u;
constexpr U32 MGE_B=165120u;
constexpr U32 MLT_B=165376u;
constexpr U32 MNEED_B=165632u;
constexpr U32 MSHN_B=165888u;
constexpr U32 MSHP_B=166144u;
constexpr U32 CLOF_B=166400u;
constexpr U32 CHIF_B=166656u;
constexpr U32 MNEED2_B=166912u;
constexpr U32 VALPBRC_B=184320u;
constexpr U32 POSBRC_B=188416u;
constexpr U32 ZEROV_B=192512u;
constexpr U32 ZI32_B=192768u;
constexpr U32 MAXI32_B=193024u;
constexpr U32 ONES_B=193280u;
constexpr U32 MYRPA_B=193536u;
constexpr U32 MYRPB_B=194048u;
constexpr U32 CAOFF_B=194560u;
constexpr U32 CBOFF_B=195072u;
constexpr U32 MYRPR_B=195584u;
constexpr U32 CHITBL_B=512u;
constexpr U32 MYP_B=6144u;
constexpr U32 OUTB_B=39424u;
constexpr U32 P3SCR_B=176128u;
constexpr U32 TMPB_B=91136u;
constexpr U32 OUTUH_B=123904u;
const U32 sId=core;
const U32 epc=(((E32 + NC - 1u)/ NC)+ 7u)& ~7u;
const U32 e0=MinU(E32,sId * epc),e1=MinU(E32,e0 + epc),myE=(e1 > e0)?(e1 - e0): 0u;
const U32 r0=U32((U64(core)* U64(M32))/ NC),r1=U32((U64(core + 1u)* U64(M32))/ NC),myRows=r1 - r0;
const U32 outCap=M32>>1u,wave2Hi=outCap<<1u;
const __gm__ I32 *colG=(const __gm__ I32 *)(colGm);
const __gm__ U8 *matG8=(const __gm__ U8 *)(matH);
__gm__ float *outG=(__gm__ float *)(outH);
__ubuf__ I32 *colW=(__ubuf__ I32 *)(U64(COLW_B));
__ubuf__ float *valW=(__ubuf__ float *)(U64(VALW_B));
__ubuf__ half *valH=(__ubuf__ half *)(U64(PREF0_B));
__ubuf__ U32 *sortedVal=(__ubuf__ U32 *)(U64(SORTVAL_B));
__ubuf__ I64 *rpAll64=(__ubuf__ I64 *)(U64(RP64_B));
__ubuf__ I32 *rpAllI=(__ubuf__ I32 *)(U64(RPALLI_B)),*cIdx=(__ubuf__ I32 *)(U64(CIDX_B));
__ubuf__ float *zeroV=(__ubuf__ float *)(U64(ZEROV_B));
__ubuf__ I32 *zI32=(__ubuf__ I32 *)(U64(ZI32_B)),*maxI32=(__ubuf__ I32 *)(U64(MAXI32_B));
__ubuf__ U32 *onesV=(__ubuf__ U32 *)(U64(ONES_B));
__ubuf__ I32 *myRpR=(__ubuf__ I32 *)(U64(MYRPR_B)),*myRpA=(__ubuf__ I32 *)(U64(MYRPA_B)),*myRpB=(__ubuf__ I32 *)(U64(MYRPB_B));
__ubuf__ U32 *cAOff=(__ubuf__ U32 *)(U64(CAOFF_B)),*cBOff=(__ubuf__ U32 *)(U64(CBOFF_B));
__ubuf__ U32 *valPBrc=(__ubuf__ U32 *)(U64(VALPBRC_B)),*posBrc=(__ubuf__ U32 *)(U64(POSBRC_B));
if(myE > 0u){
if(((e0 | myE)& 7u)==0u)copy_gm_to_ubuf(colW,colG + e0,0,1,U16(myE>>3u),0,0);
else copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colG)+ U64(e0)* 4ULL,0,1,myE * 4u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
}
const U32 totB=M32>>2u,midB=(core * 31u)% totB;
copy_gm_to_ubuf(rpAll64 + U64(midB)* 4ULL,rpGm + U64(midB)* 4ULL,0,1,U16(totB - midB),0,0);
if(midB > 0u)copy_gm_to_ubuf(rpAll64,rpGm,0,1,U16(midB),0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpAll64 + U64(totB)* 4ULL),(const __gm__ U8 *)(rpGm + U64(totB)* 4ULL),0,1,(M32 + 1u - totB * 4u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
if(myE > 0u){
if(((e0 | myE)& 15u)==0u)copy_gm_to_ubuf(valH,valGm + e0,0,1,U16(myE>>4u),0,0);
else copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH),(const __gm__ U8 *)(valGm)+ U64(e0)* 2ULL,0,1,myE * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID7);
}
SetMaskNorm();ResetMask();
vector_dup((__ubuf__ U32 *)(zeroV),0u,1,1,1,8,8);
vector_dup((__ubuf__ U32 *)(zI32),0u,1,1,1,8,8);
vector_dup((__ubuf__ U32 *)(maxI32),N32 - 1u,1,1,1,8,8);
vector_dup(onesV,0xFFFFFFFFu,1,1,1,8,8);
__ubuf__ U32 *mShN=(__ubuf__ U32 *)(U64(MSHN_B)),*mShP=(__ubuf__ U32 *)(U64(MSHP_B));
vector_dup(mShN,0xFFFFFFFFu,1,1,1,8,8);
vector_dup(mShP,0xFFFFFFFFu,1,1,1,8,8);
__ubuf__ float *cLoF=(__ubuf__ float *)(U64(CLOF_B)),*cHiF=(__ubuf__ float *)(U64(CHIF_B));
float eLoF=(myE==0u)?(float(I32(E32))+ 1.0f):((sId==0u)? 0.5f :(float(I32(e0))- 0.5f));
float eHiF=float(I32(e1))- 0.5f;
vector_dup(cLoF,eLoF,1,1,1,8,8);
vector_dup(cHiF,eHiF,1,1,1,8,8);
__ubuf__ float *rpPadF=(__ubuf__ float *)(U64(RPFPAD_B)),*rpAllF=rpPadF + 8u;
__ubuf__ float *rpTmpF=(__ubuf__ float *)(U64(RPTMPF_B)),*rpTmpF2=(__ubuf__ float *)(U64(RPTMPF2_B));
vector_dup(rpPadF,1e30f,1,1,1,8,8);
__ubuf__ float *packKey=(__ubuf__ float *)(U64(PACKK_B));
__ubuf__ U32 *packVal=(__ubuf__ U32 *)(U64(PACKV_B));
vector_dup(packKey,-1e30f,32,1,1,8,8);
const U32 nWaves=(myE + W_MK)>>W_SH;
const U32 preWaves=MinU(2u,nWaves);
if(myE > 0u){
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID4);
const U8 cRep=U8((myE + 63u)>>6u);
vmax(colW,colW,zI32,cRep,1,1,1,8,8,0);pipe_barrier(PIPE_V);
vmin(colW,colW,maxI32,cRep,1,1,1,8,8,0);pipe_barrier(PIPE_V);
vshl(colW,colW,I32(7),cRep,1,1,8,8);pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_S,EVENT_ID4);wait_flag(PIPE_V,PIPE_S,EVENT_ID4);
DirGatherByteShifted4F16((__ubuf__ U8 *)(U64(MG0_B + 8576u)),colW,matG8,MinU(W,myE));
SetM2VK64(0u);
}else{
set_flag(PIPE_V,PIPE_S,EVENT_ID4);wait_flag(PIPE_V,PIPE_S,EVENT_ID4);
}
mShN[0]=0xFFFFFFFEu;mShP[0]=0xFFFFFF80u;
BuildIdx2048Sh10F16(cIdx);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
rpAll64[M32 + 1u]=-1000000000LL;
set_flag(PIPE_S,PIPE_V,EVENT_ID6);wait_flag(PIPE_S,PIPE_V,EVENT_ID6);
vreducev2((__ubuf__ U32 *)(rpAllI),(__ubuf__ U32 *)(rpAll64),(__ubuf__ U32 *)(rpAll64),64,1,1,8,0);
pipe_barrier(PIPE_V);
const U32 r0Al=r0 & ~7u,myRpOff=r0 - r0Al;
vadds(myRpR,rpAllI + r0Al,0,3,1,1,8,8);
vconv_s322f32(rpAllF,rpAllI,32,1,1,8,8);
vadds(rpAllI,rpAllI,-I32(e0),32,1,1,8,8);
pipe_barrier(PIPE_V);
SetMaskCount();
set_vector_mask(0ULL,U64(M32 + 2u));
vreducev2((__ubuf__ U32 *)(rpTmpF),(__ubuf__ U32 *)(rpAllF),mShN,1,1,0,8,0);
set_vector_mask(0ULL,U64(M32 + 8u));
vreducev2((__ubuf__ U32 *)(rpTmpF2),(__ubuf__ U32 *)(rpPadF),mShP,1,1,0,8,0);
SetMaskNorm();ResetMask();pipe_barrier(PIPE_V);
__ubuf__ U8 *mGE=(__ubuf__ U8 *)(U64(MGE_B)),*mLT=(__ubuf__ U8 *)(U64(MLT_B));
__ubuf__ U8 *mNeed=(__ubuf__ U8 *)(U64(MNEED_B)),*mNeed2=(__ubuf__ U8 *)(U64(MNEED2_B));
vcmpv_gt(mGE,rpAllF,cLoF,32,1,1,1,8,8,0);
vcmpv_lt(mLT,rpAllF,cHiF,32,1,1,1,8,8,0);
vcmpv_gt(mNeed,rpTmpF,rpAllF,32,1,1,1,8,8,8);
vcmpv_gt(mNeed2,rpAllF,rpTmpF2,32,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vor((__ubuf__ U16 *)(mNeed),(__ubuf__ U16 *)(mNeed),(__ubuf__ U16 *)(mNeed2),1,1,1,1,8,8,8);
vand((__ubuf__ U16 *)(mGE),(__ubuf__ U16 *)(mGE),(__ubuf__ U16 *)(mLT),1,1,1,1,8,8,8);
vmuls(rpTmpF,rpAllF,-1.0f,32,1,1,8,8);
vor((__ubuf__ U16 *)(cIdx),(__ubuf__ U16 *)(cIdx),(__ubuf__ U16 *)(rpAllI),32,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
vand((__ubuf__ U16 *)(mGE),(__ubuf__ U16 *)(mGE),(__ubuf__ U16 *)(mNeed),1,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
SetMaskCount();set_vector_mask(0ULL,U64(M32 + 1u));
vreducev2((__ubuf__ U32 *)(packKey),(__ubuf__ U32 *)(rpTmpF),(__ubuf__ U32 *)(mGE),1,1,0,8,0);
vreducev2(packVal,(__ubuf__ U32 *)(cIdx),(__ubuf__ U32 *)(mGE),1,1,0,8,0);
set_flag(PIPE_V,PIPE_S,EVENT_ID6);
if(preWaves>=2u){
DirGatherByteShifted4F16((__ubuf__ U8 *)(U64(MG0_B + MG_STG_B + 8576u)),colW + W,matG8,MinU(W,myE - W));
SetM2VK64(1u);
}
wait_flag(PIPE_V,PIPE_S,EVENT_ID6);
const U32 nHit=U32(get_rsvd_cnt());
SetMaskNorm();ResetMask();
if(myE > 0u&&nHit > 0u){
__ubuf__ float *sortA=(__ubuf__ float *)(U64(RP64_B)),*sortB=(__ubuf__ float *)(U64(RPALLI_B));
const U32 nBlk=(nHit + 31u)>>5u;
vbitsort(sortA,packKey,packVal,U8(nBlk));pipe_barrier(PIPE_V);
__ubuf__ float *cur=sortA,*nxt=sortB;
#pragma clang loop unroll(disable)
for(U32 runLen=32u;runLen < nHit;runLen<<=2u){
MergePass4F16(nxt,cur,nHit,runLen);
__ubuf__ float *t=cur;cur=nxt;nxt=t;
}
vreducev2(sortedVal,(__ubuf__ U32 *)(cur),(__ubuf__ U32 *)(cur),U8(nBlk),1,2,8,0);
pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_S,EVENT_ID6);wait_flag(PIPE_V,PIPE_S,EVENT_ID6);
}
__ubuf__ float *runSum=(__ubuf__ float *)(U64(RUNSUM_B)),*valBrc=(__ubuf__ float *)(U64(VALBRC_B));
__ubuf__ float *pref0=(__ubuf__ float *)(U64(PREF0_B)),*pref1=(__ubuf__ float *)(U64(PREF1_B));
__ubuf__ float *savLow=(__ubuf__ float *)(U64(SAVLOW_B));
__ubuf__ U16 *savLowIdx=(__ubuf__ U16 *)(U64(SAVIDX_B)),*savLowSlot=(__ubuf__ U16 *)(U64(SAVSLT_B));
if(myE > 0u){
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID7);
vconv_f162f32(valW,valH,U8((myE + 63u)>>6u),1,1,8,4);
}
vector_dup((__ubuf__ U32 *)(runSum),0u,1,1,1,8,8);pipe_barrier(PIPE_V);
U32 lowCnt=0u,nSavSlots=0u;
bool savOvB=false;
if(myE > 0u){
const __ubuf__ U64 *sv64=(const __ubuf__ U64 *)(sortedVal);
U32 curHit=0u;
U64 pvPair=(nHit > 0u)? sv64[0]: 0xFFFFFFFFFFFFFFFFULL;
U32 curPv=U32(pvPair);
U32 v2m2Mask=0u,m3m2Mask=0u,m3vMask=0u;
U32 curG=preWaves & 3u,prevG=0u;
const U32 lag=preWaves,nSteps=nWaves + lag;
#pragma clang loop unroll(disable)
for(U32 wi=preWaves;wi < nSteps;++wi){
if(wi < nWaves){
const U32 bitC=1u<<curG;
if((v2m2Mask & bitC)!=0u){WaitV2M2K64(curG);v2m2Mask^=bitC;}
if((m3m2Mask & bitC)!=0u){WaitM3M2K64(curG);m3m2Mask^=bitC;}
const U32 pos=wi<<W_SH;
DirGatherByteShifted4F16((__ubuf__ U8 *)(U64(MG0_B + curG * MG_STG_B + 8576u)),colW + pos,matG8,MinU(W,myE - pos));
SetM2VK64(curG);curG=(curG + 1u)& 3u;
}
{
const U32 wIdx=wi - lag,pos=wIdx<<W_SH,cnt=MinU(W,myE - pos);
const U32 bitP=1u<<prevG;
vbrcb((__ubuf__ U32 *)(valBrc),(__ubuf__ U32 *)(valW + pos),1,8,U8((cnt + 7u)>>3u));
if((m3vMask & bitP)!=0u){WaitM3VK64(prevG);m3vMask^=bitP;}
WaitM2VK64(prevG);
__ubuf__ U8 *stgB=(__ubuf__ U8 *)(U64(MG0_B + prevG * MG_STG_B));
__ubuf__ float *stgBase=(__ubuf__ float *)(stgB),*gP=stgBase + 64u;
vconv_f162f32(gP,(__ubuf__ half *)(stgB + 8576u),U8(cnt),1,1,8,4);
pipe_barrier(PIPE_V);
vmul(gP,gP,valBrc,U8(cnt),1,1,0,8,8,1);
if(__builtin_expect(cnt < W,0))vector_dup((__ubuf__ U32 *)(gP + cnt * 64u),0u,U8(W - cnt),1,1,8,8);
pipe_barrier(PIPE_V);
const U32 wEnd=(wIdx + 1u)<<W_SH;
if(curHit>=nHit||(curPv & 1023u)>=wEnd){
vadd(gP,gP,gP + 32u * 64u,32,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(gP,gP,gP + 16u * 64u,16,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(gP,gP,gP + 8u * 64u,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(gP,gP,gP + 4u * 64u,4,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(gP,gP,gP + 2u * 64u,2,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(gP,gP,gP + 1u * 64u,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(runSum,runSum,gP,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
SetV2M2K64(prevG);v2m2Mask|=bitP;
}else{
PrefixWave64FusedF16(stgBase,runSum,pref0,pref1);
FenceVM3K64(prevG);
bool anyM3=false,anyLow=false;
U32 lastSavPos=0xFFFFFFFFu,lastSavSid=0u;
#pragma clang loop unroll(disable)
while(curHit < nHit&&(curPv & 1023u)< wEnd){
const U32 rr=curPv>>10u,pLoc=curPv & W_MK;
__ubuf__ float *src=(__ubuf__ float *)(stgB +(pLoc<<8u));
if(rr==M32||(rr>=RES_SLOTS&&rr < outCap)){
copy_ubuf_to_gm(outG + U64((rr==M32)? NC : rr)* 64ULL,src,0,1,8,0,0);
anyM3=true;
}else{
if(pLoc==lastSavPos){
savLowIdx[lowCnt]=U16(rr);savLowSlot[lowCnt]=U16(lastSavSid);++lowCnt;
}else if(nSavSlots < MAX_SAV_SLOTS){
const U32 sid=nSavSlots++;
vadds(savLow + sid * 64u,src,0.0f,1,1,1,8,8);
lastSavPos=pLoc;lastSavSid=sid;
savLowIdx[lowCnt]=U16(rr);savLowSlot[lowCnt]=U16(sid);++lowCnt;
anyLow=true;
}else{
savOvB=true;
}
}
++curHit;
if(curHit < nHit){
if((curHit & 1u)!=0u)curPv=U32(pvPair>>32u);
else{pvPair=sv64[curHit>>1u];curPv=U32(pvPair);}
}
}
if(anyLow)pipe_barrier(PIPE_V);
if(anyM3){SetM3M2K64(prevG);m3m2Mask|=bitP;SetM3VK64(prevG);m3vMask|=bitP;}
if(anyLow||!anyM3){SetV2M2K64(prevG);v2m2Mask|=bitP;}
}
prevG=(prevG + 1u)& 3u;
}
}
for(U32 s=0u;s < 4u;++s){
const U32 bit=1u<<s;
if((v2m2Mask & bit)!=0u)WaitV2M2K64(s);
if((m3m2Mask & bit)!=0u)WaitM3M2K64(s);
if((m3vMask & bit)!=0u)WaitM3VK64(s);
}
}
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outG + U64(sId)* 64ULL,runSum,0,1,8,0,0);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
__ubuf__ float *cHiTbl=(__ubuf__ float *)(U64(CHITBL_B)),*myP=(__ubuf__ float *)(U64(MYP_B));
__ubuf__ float *outB=(__ubuf__ float *)(U64(OUTB_B));
const U32 nLd=(core + 1u < NC)?(myRows + 1u): myRows;
copy_gm_to_ubuf(cHiTbl + 64u,outG,0,1,U16(RES_SLOTS * 8u),0,0);
const U32 w1Lo=(r0 > RES_SLOTS)? r0 : RES_SLOTS,w1Hi=MinU(r0 + nLd,outCap);
if(w1Lo < w1Hi)copy_gm_to_ubuf(myP +(w1Lo - r0)* 64u,outG + U64(w1Lo)* 64ULL,0,1,U16((w1Hi - w1Lo)* 8u),0,0);
__ubuf__ float *sF0=(__ubuf__ float *)(U64(P3SCR_B + 0u));
__ubuf__ float *sF1=(__ubuf__ float *)(U64(P3SCR_B + 512u));
__ubuf__ float *sC0=(__ubuf__ float *)(U64(P3SCR_B + 1024u));
__ubuf__ float *sCE=(__ubuf__ float *)(U64(P3SCR_B + 1280u));
__ubuf__ U8 *m0=(__ubuf__ U8 *)(U64(P3SCR_B + 1536u));
__ubuf__ U8 *m1=(__ubuf__ U8 *)(U64(P3SCR_B + 1792u));
__ubuf__ U32 *mShA=(__ubuf__ U32 *)(U64(P3SCR_B + 2048u));
__ubuf__ U32 *mShB=(__ubuf__ U32 *)(U64(P3SCR_B + 2304u));
__ubuf__ U32 *vpU=(__ubuf__ U32 *)(U64(P3SCR_B + 2560u));
__ubuf__ U32 *pmU=(__ubuf__ U32 *)(U64(P3SCR_B + 3072u));
__ubuf__ U32 *sa0=(__ubuf__ U32 *)(U64(P3SCR_B + 3584u));
__ubuf__ U32 *sa1=(__ubuf__ U32 *)(U64(P3SCR_B + 3840u));
__ubuf__ I32 *ncV=(__ubuf__ I32 *)(U64(P3SCR_B + 4096u));
__ubuf__ U8 *m2=(__ubuf__ U8 *)(U64(P3SCR_B + 4352u));
__ubuf__ U8 *m3=(__ubuf__ U8 *)(U64(P3SCR_B + 4608u));
__ubuf__ U32 *saEA=(__ubuf__ U32 *)(U64(P3SCR_B + 4864u));
__ubuf__ U32 *saEB=(__ubuf__ U32 *)(U64(P3SCR_B + 5120u));
vector_dup(mShA,0xFFFFFFFFu,1,1,1,8,8);
vector_dup(mShB,0xFFFFFFFFu,1,1,1,8,8);
vector_dup((__ubuf__ U32 *)(myRpA),0u,2,1,1,8,8);
vector_dup((__ubuf__ U32 *)(myRpB),0u,2,1,1,8,8);
vector_dup(sa0,P3SCR_B + 1536u,1,1,1,8,8);
vector_dup(sa1,P3SCR_B + 4352u,1,1,1,8,8);
vector_dup(saEA,P3SCR_B + 1792u,1,1,1,8,8);
vector_dup(saEB,P3SCR_B + 4608u,1,1,1,8,8);
vector_dup(ncV,I32(NC),1,1,1,8,8);
vector_dup(sC0,0.5f,1,1,1,8,8);
vector_dup(sCE,float(I32(E32))- 0.5f,1,1,1,8,8);
vadds(cHiTbl,zeroV,0.0f,1,1,1,8,8);
pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_S,EVENT_ID4);wait_flag(PIPE_V,PIPE_S,EVENT_ID4);
mShA[0]=~((1u<<myRpOff)- 1u);
mShB[0]=~((1u<<(myRpOff + 1u))- 1u);
set_flag(PIPE_S,PIPE_V,EVENT_ID4);wait_flag(PIPE_S,PIPE_V,EVENT_ID4);
vreducev2((__ubuf__ U32 *)(myRpA),(__ubuf__ U32 *)(myRpR),mShA,2,1,0,8,1);
vreducev2((__ubuf__ U32 *)(myRpB),(__ubuf__ U32 *)(myRpR),mShB,2,1,0,8,1);
pipe_barrier(PIPE_V);
float invEpcF=1.0f / float(I32(epc));
vconv_s322f32(sF0,myRpA,2,1,1,8,8);
vconv_s322f32(sF1,myRpB,2,1,1,8,8);
pipe_barrier(PIPE_V);
vcmpv_gt(m0,sF0,sC0,2,1,1,1,8,8,0);
vcmpv_lt(m1,sF0,sCE,2,1,1,1,8,8,0);
vcmpv_gt(m2,sF1,sF0,2,1,1,1,8,8,8);
vcmpv_lt(m3,sF1,sCE,2,1,1,1,8,8,0);
pipe_barrier(PIPE_V);
vand((__ubuf__ U16 *)(m0),(__ubuf__ U16 *)(m0),(__ubuf__ U16 *)(m1),1,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
set_cmpmask(sa0);pipe_barrier(PIPE_V);
vsel((__ubuf__ float *)(vpU),(__ubuf__ float *)(onesV),zeroV,2,1,1,1,8,0,0,2);pipe_barrier(PIPE_V);
set_cmpmask(sa1);pipe_barrier(PIPE_V);
vsel((__ubuf__ float *)(pmU),(__ubuf__ float *)(onesV),zeroV,2,1,1,1,8,0,0,2);
vmuls(sF0,sF0,invEpcF,2,1,1,8,8);
vmuls(sF1,sF1,invEpcF,2,1,1,8,8);
pipe_barrier(PIPE_V);
vbrcb(valPBrc,vpU,1,8,U8((myRows + 8u)>>3u));
vbrcb(posBrc,pmU,1,8,U8((myRows + 7u)>>3u));
vadds(sF0,sF0,5e-5f,2,1,1,8,8);
vadds(sF1,sF1,5e-5f,2,1,1,8,8);
pipe_barrier(PIPE_V);
vconv_f322s32f((__ubuf__ I32 *)(cAOff),sF0,2,1,1,8,8);
vconv_f322s32f((__ubuf__ I32 *)(cBOff),sF1,2,1,1,8,8);
pipe_barrier(PIPE_V);
vmax((__ubuf__ I32 *)(cAOff),(__ubuf__ I32 *)(cAOff),zI32,2,1,1,1,8,8,0);
vmax((__ubuf__ I32 *)(cBOff),(__ubuf__ I32 *)(cBOff),zI32,2,1,1,1,8,8,0);
pipe_barrier(PIPE_V);
vmin((__ubuf__ I32 *)(cAOff),(__ubuf__ I32 *)(cAOff),ncV,2,1,1,1,8,8,0);
vmin((__ubuf__ I32 *)(cBOff),(__ubuf__ I32 *)(cBOff),ncV,2,1,1,1,8,8,0);
pipe_barrier(PIPE_V);
set_cmpmask(saEA);pipe_barrier(PIPE_V);
vsel((__ubuf__ float *)(cAOff),(__ubuf__ float *)(cAOff),(__ubuf__ float *)(ncV),2,1,1,1,8,8,0,2);pipe_barrier(PIPE_V);
set_cmpmask(saEB);pipe_barrier(PIPE_V);
vsel((__ubuf__ float *)(cBOff),(__ubuf__ float *)(cBOff),(__ubuf__ float *)(ncV),2,1,1,1,8,8,0,2);pipe_barrier(PIPE_V);
vshl((__ubuf__ I32 *)(cAOff),(__ubuf__ I32 *)(cAOff),I32(8),2,1,1,8,8);
vshl((__ubuf__ I32 *)(cBOff),(__ubuf__ I32 *)(cBOff),I32(8),2,1,1,8,8);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(__builtin_expect(!savOvB,1)){
for(U32 k=0u;k < lowCnt;++k){
const U32 rr=U32(savLowIdx[k]);
if(rr>=outCap&&rr < wave2Hi)copy_ubuf_to_gm(outG + U64(rr - outCap)* 64ULL,savLow + U32(savLowSlot[k])* 64u,0,1,8,0,0);
}
}else if(myE > 0u){
__ubuf__ float *ovRun=(__ubuf__ float *)(U64(OUTB_B));
__ubuf__ half *ovH=(__ubuf__ half *)(U64(OUTB_B + 256u));
__ubuf__ float *ovF=(__ubuf__ float *)(U64(OUTB_B + 2304u));
__ubuf__ float *ovBrc=(__ubuf__ float *)(U64(OUTB_B + 6400u));
vector_dup((__ubuf__ U32 *)(ovRun),0u,1,1,1,8,8);pipe_barrier(PIPE_V);
U32 h=0u;
for(U32 pos=0u;pos < myE;pos+=16u){
const U32 cnt=MinU(16u,myE - pos);
DirGatherByteShifted4F16((__ubuf__ U8 *)(ovH),colW + pos,matG8,cnt);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
vbrcb((__ubuf__ U32 *)(ovBrc),(__ubuf__ U32 *)(valW + pos),1,8,U8((cnt + 7u)>>3u));
vconv_f162f32(ovF,ovH,U8(cnt),1,1,8,4);pipe_barrier(PIPE_V);
vmul(ovF,ovF,ovBrc,U8(cnt),1,1,0,8,8,1);pipe_barrier(PIPE_V);
for(U32 j=0u;j < cnt;++j){
while(h < nHit&&(sortedVal[h]& 1023u)==pos + j){
const U32 rr=sortedVal[h]>>10u;++h;
if(rr>=outCap&&rr < wave2Hi){
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outG + U64(rr - outCap)* 64ULL,ovRun,0,1,8,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
}
vadd(ovRun,ovRun,ovF + j * 64u,1,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
}
}
if(core + 1u==NC)vadds(myP + myRows * 64u,cHiTbl + RES_SLOTS * 64u,0.0f,1,1,1,8,8);
{
__ubuf__ float *cS=cHiTbl + 64u,*cD=outB;
#pragma clang loop unroll(disable)
for(U32 step=1u;step < NC;step<<=1u){
vadds(cD,cS,0.0f,U8(step),1,1,8,8);
vadd(cD + step * 64u,cS + step * 64u,cS,U8(NC - step),1,1,1,8,8,8);
pipe_barrier(PIPE_V);
__ubuf__ float *t=cS;cS=cD;cD=t;
}
if(cS!=cHiTbl + 64u){vadds(cHiTbl + 64u,cS,0.0f,U8(NC),1,1,8,8);pipe_barrier(PIPE_V);}
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
const U32 w2Lo=(r0 > outCap)? r0 : outCap,w2Hi=MinU(r0 + nLd,wave2Hi);
if(w2Lo < w2Hi)copy_gm_to_ubuf(myP +(w2Lo - r0)* 64u,outG + U64(w2Lo - outCap)* 64ULL,0,1,U16((w2Hi - w2Lo)* 8u),0,0);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
for(U32 k=0u;k < lowCnt;++k){
const U32 rr=U32(savLowIdx[k]);
if(rr < RES_SLOTS)copy_ubuf_to_gm(outG + U64(rr)* 64ULL,savLow + U32(savLowSlot[k])* 64u,0,1,8,0,0);
else if(rr>=wave2Hi&&rr < M32)copy_ubuf_to_gm(outG + U64(RES_SLOTS)* 64ULL,savLow + U32(savLowSlot[k])* 64u,0,1,8,0,0);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
const U32 w3Hi=MinU(r0 + nLd,RES_SLOTS);
if(r0 < w3Hi)copy_gm_to_ubuf(myP,outG + U64(r0)* 64ULL,0,1,U16((w3Hi - r0)* 8u),0,0);
if(wave2Hi < M32&&r0<=wave2Hi&&(r0 + nLd)> wave2Hi){
copy_gm_to_ubuf(myP +(wave2Hi - r0)* 64u,outG + U64(RES_SLOTS)* 64ULL,0,1,8,0,0);
}
__ubuf__ float *tmpB=(__ubuf__ float *)(U64(TMPB_B));
__ubuf__ half *outUH=(__ubuf__ half *)(U64(OUTUH_B));
const U32 cHiAddr=U32(U64(cHiTbl));
const U8 gRep=U8((myRows + 7u)>>3u);
#pragma clang loop unroll(disable)
for(U32 k=0u;k < 8u;++k){
vgatherb((__ubuf__ U32 *)(outB + k * 8u),cAOff,cHiAddr + k * 32u,64,8,gRep);
vgatherb((__ubuf__ U32 *)(tmpB + k * 8u),cBOff,cHiAddr + k * 32u,64,8,gRep);
}
pipe_barrier(PIPE_V);
vsub(tmpB,tmpB,outB,U8(myRows),1,1,1,8,8,8);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
vand((__ubuf__ U16 *)(myP),(__ubuf__ U16 *)(myP),(__ubuf__ U16 *)(valPBrc),U8(myRows + 1u),1,1,0,8,8,1);
pipe_barrier(PIPE_V);
vsub(outB,myP + 64u,myP,U8(myRows),1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(outB,outB,tmpB,U8(myRows),1,1,1,8,8,8);pipe_barrier(PIPE_V);
vand((__ubuf__ U16 *)(outB),(__ubuf__ U16 *)(outB),(__ubuf__ U16 *)(posBrc),U8(myRows),1,1,0,8,8,1);
pipe_barrier(PIPE_V);
vconv_f322f16r(outUH,outB,U8(myRows),1,1,4,8);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(myRows > 0u)copy_ubuf_to_gm(outH + U64(r0)* 64ULL,outUH,0,1,U16(myRows * 4u),0,0);
pipe_barrier(PIPE_ALL);
}
public:
static __aicore__ __attribute__((noinline))void RunDirect(
GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR tiling){
const __gm__ U64 *tp=(const __gm__ U64 *)(tiling);
RunK64F16ZeroTailM5((const __gm__ I64 *)(rowptr),(const __gm__ U32 *)(col),(const __gm__ half *)(value),
(const __gm__ half *)(mat),(__gm__ half *)(out),U32(GetBlockIdx()),U32(tp[0]),U32(tp[1]),U32(tp[2]));
}
};
class KernelSpmmK256F16{
using U64=uint64_t;using U32=uint32_t;using U16=uint16_t;using U8=uint8_t;
using I64=int64_t;using I32=int32_t;
static __aicore__ inline U32 MinU(U32 a,U32 b){return(a < b)? a : b;}
static __aicore__ inline U64 MakeInv(U32 d){return F16Help::MakeInv(d);}
static __aicore__ inline U32 FastDiv(U32 x,U64 inv){return F16Help::FastDiv(x,inv);}
static __aicore__ inline void Gather256F16(__ubuf__ half *dst,const __ubuf__ I32 *cp,const __gm__ half *matH,U32 cnt,event_t ev){
U32 i=0u;
if(((reinterpret_cast<U64>(cp)& 7ULL)!=0ULL)&&cnt > 0u){
copy_gm_to_ubuf(dst,matH + U64(U32(cp[0]))* 256ULL,0,1,16,0,0);i=1u;
}
#pragma clang loop unroll(disable)
for(;i + 8u<=cnt;i+=8u){
const __ubuf__ U64 *p=(const __ubuf__ U64 *)(cp + i);
const U64 q0=p[0],q1=p[1],q2=p[2],q3=p[3];
copy_gm_to_ubuf(dst +(i+0u)*256u,matH +(q0 & 0xFFFFFFFFULL)*256ULL,0,1,16,0,0);
copy_gm_to_ubuf(dst +(i+1u)*256u,matH +(q0>>32u)*256ULL,0,1,16,0,0);
copy_gm_to_ubuf(dst +(i+2u)*256u,matH +(q1 & 0xFFFFFFFFULL)*256ULL,0,1,16,0,0);
copy_gm_to_ubuf(dst +(i+3u)*256u,matH +(q1>>32u)*256ULL,0,1,16,0,0);
copy_gm_to_ubuf(dst +(i+4u)*256u,matH +(q2 & 0xFFFFFFFFULL)*256ULL,0,1,16,0,0);
copy_gm_to_ubuf(dst +(i+5u)*256u,matH +(q2>>32u)*256ULL,0,1,16,0,0);
copy_gm_to_ubuf(dst +(i+6u)*256u,matH +(q3 & 0xFFFFFFFFULL)*256ULL,0,1,16,0,0);
copy_gm_to_ubuf(dst +(i+7u)*256u,matH +(q3>>32u)*256ULL,0,1,16,0,0);
}
for(;i < cnt;++i)copy_gm_to_ubuf(dst + i*256u,matH + U64(U32(cp[i]))*256ULL,0,1,16,0,0);
set_flag(PIPE_MTE2,PIPE_V,ev);
}
static __aicore__ __attribute__((noinline))void RunP4F16Simd(
const __gm__ I64 *rpGm,const __gm__ I32 *colGm,const __gm__ half *valGm,
const __gm__ half *matH,__gm__ half *outH,U32 core,U32 M,U32 E,U32 nCores){
if(core>=nCores||M==0u||E==0u)return;
__gm__ float *outF=(__gm__ float *)(outH);
const bool useBS4=(M>=2u *(E>>2u))&&((E>>2u)>=nCores);
const U32 BS=useBS4 ? 4u : 8u;
const U32 T=useBS4 ?(E>>2u):(E>>3u);
const U32 qB=T / nCores,rB=T - qB * nCores,qB1=qB + 1u,tHi=rB * qB1;
const U64 invQb=MakeInv(qB),invQb1=MakeInv(qB1);
const U64 ctRow0=U64(T - nCores);
const U32 myBlks=(core < rB)? qB1 : qB;
const U32 b0=(core < rB)?(core * qB1):(tHi +(core - rB)* qB);
const U32 myEdges=myBlks * BS;
const U32 qR=M / nCores,rR=M - qR * nCores;
const U32 myRowBeg=(core < rR)?(core *(qR + 1u)):(rR *(qR + 1u)+(core - rR)* qR);
const U32 myRows=(core < rR)?(qR + 1u): qR;
__ubuf__ U8 *s0B=(__ubuf__ U8 *)(512ULL),*s1B=(__ubuf__ U8 *)(65536ULL),*s2B=(__ubuf__ U8 *)(131072ULL);
__ubuf__ float *s0F=(__ubuf__ float *)(s0B),*s1F=(__ubuf__ float *)(s1B),*s2F=(__ubuf__ float *)(s2B);
__ubuf__ I32 *colW=(__ubuf__ I32 *)(s0B + 0u);
__ubuf__ half *valH=(__ubuf__ half *)(s0B + 1024u);
__ubuf__ float *valW=(__ubuf__ float *)(s0B + 1536u);
__ubuf__ float *mF0=(__ubuf__ float *)(s0B + 4096u);
__ubuf__ half *mH0=(__ubuf__ half *)(s0B + 20480u);
__ubuf__ float *mF1=(__ubuf__ float *)(s0B + 28672u);
__ubuf__ half *mH1=(__ubuf__ half *)(s0B + 45056u);
__ubuf__ float *blkOut=s1F;
__ubuf__ float *valBrc=(__ubuf__ float *)(s2B + 256u);
constexpr U32 S2_RP_B=60416u;
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+ U64(b0 * BS)* 4ULL,0,1,myEdges * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH),(const __gm__ U8 *)(valGm)+ U64(b0 * BS)* 2ULL,0,1,myEdges * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
if(myRows > 0u){
copy_gm_to_ubuf_align_b8(s2B + S2_RP_B,(const __gm__ U8 *)(rpGm)+ U64(myRowBeg)* 8ULL,0,1,(myRows + 1u)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
}
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID0);
const U32 bWave=useBS4 ? 4u : 2u;
const U32 nBat=(myBlks + bWave - 1u)/ bWave;
bool gBusy[2]={false,false};U32 curG=0u;
Gather256F16(mH0,colW,matH,MinU(bWave,myBlks)* BS,EVENT_ID2);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
SetMaskNorm();ResetMask();
vconv_f162f32(valW,valH,U8((myEdges + 63u)>>6u),1,1,8,4);pipe_barrier(PIPE_V);
vbrcb((__ubuf__ U32 *)(valBrc),(__ubuf__ U32 *)(valW),1,8,U8((myEdges + 7u)>>3u));pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for(U32 bi=0u;bi < nBat;++bi){
const U32 blkOff=bi * bWave,curBlks=MinU(bWave,myBlks - blkOff),curE=curBlks * BS;
const U32 nxtG=curG ^ 1u;
const event_t evCur=(curG==0u)? EVENT_ID2 : EVENT_ID3;
const event_t evNxt=(nxtG==0u)? EVENT_ID2 : EVENT_ID3;
if(bi + 1u < nBat){
if(gBusy[nxtG]){wait_flag(PIPE_V,PIPE_MTE2,evNxt);gBusy[nxtG]=false;}
const U32 nxtOff=blkOff + bWave;
Gather256F16((nxtG==0u)? mH0 : mH1,colW + nxtOff * BS,matH,MinU(bWave,myBlks - nxtOff)* BS,evNxt);
}
wait_flag(PIPE_MTE2,PIPE_V,evCur);
__ubuf__ half *mh=(curG==0u)? mH0 : mH1;
__ubuf__ float *mg=(curG==0u)? mF0 : mF1;
vconv_f162f32(mg,mh,U8(curE * 4u),1,1,8,4);
set_flag(PIPE_V,PIPE_MTE2,evCur);gBusy[curG]=true;
pipe_barrier(PIPE_V);
for(U32 r=0u;r < 4u;++r)vmul(mg + r * 64u,mg + r * 64u,valBrc + blkOff * BS * 8u,U8(curE),1,1,0,32,32,1);
pipe_barrier(PIPE_V);
if(useBS4){
for(U32 u=0u;u < curBlks;++u){
__ubuf__ float *bp=mg + u * 1024u;
vadd(bp + 0u,bp + 0u,bp + 512u,4,1,1,1,8,8,8);
vadd(bp + 256u,bp + 256u,bp + 768u,4,1,1,1,8,8,8);
}
pipe_barrier(PIPE_V);
for(U32 u=0u;u < curBlks;++u){
__ubuf__ float *bp=mg + u * 1024u;
vadd(blkOut +(blkOff + u)* 256u,bp + 0u,bp + 256u,4,1,1,1,8,8,8);
}
pipe_barrier(PIPE_V);
}else{
for(U32 u=0u;u < curBlks;++u)vadd(mg + u * 2048u,mg + u * 2048u,mg + u * 2048u + 1024u,16,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
for(U32 u=0u;u < curBlks;++u)vadd(mg + u * 2048u,mg + u * 2048u,mg + u * 2048u + 512u,8,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
for(U32 u=0u;u < curBlks;++u)vadd(blkOut +(blkOff + u)* 256u,mg + u * 2048u,mg + u * 2048u + 256u,4,1,1,1,8,8,8);
pipe_barrier(PIPE_V);
}
const U32 uStart=(blkOff==0u)? 1u : blkOff;
for(U32 u=uStart;u < blkOff + curBlks;++u){
vadd(blkOut + u * 256u,blkOut + u * 256u,blkOut +(u - 1u)* 256u,4,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
curG=nxtG;
}
if(gBusy[0])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
if(gBusy[1])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
if(myBlks > 1u)copy_ubuf_to_gm(outF + U64(b0 - core)* 256ULL,blkOut,0,1,U16((myBlks - 1u)* 32u),0,0);
copy_ubuf_to_gm(outF +(ctRow0 + U64(core))* 256ULL,blkOut +(myBlks - 1u)* 256u,0,1,32,0,0);
pipe_barrier(PIPE_ALL);SyncAll<true>();
if(myRows > 0u){
__ubuf__ float *cHiPin=s2F;
__ubuf__ float *hZero=(__ubuf__ float *)(s2B + 22528u);
__ubuf__ I32 *tCol=(__ubuf__ I32 *)(s2B + 23552u);
__ubuf__ half *tValH=(__ubuf__ half *)(s2B + 39936u);
__ubuf__ float *tVal=(__ubuf__ float *)(s2B + 48128u);
__ubuf__ I64 *rpUb=(__ubuf__ I64 *)(s2B + S2_RP_B);
__ubuf__ float *outAcc=s1F;
__ubuf__ float *locA=(__ubuf__ float *)(s1B + 32768u);
__ubuf__ float *hsTmp=s0F;
__ubuf__ float *bT0=s0F;
__ubuf__ float *locB=(__ubuf__ float *)(s0B + 33024u);
copy_gm_to_ubuf(cHiPin + 256u,outF + ctRow0 * 256ULL,0,1,U16(nCores * 32u),0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
SetMaskNorm();ResetMask();
vector_dup((__ubuf__ U32 *)(hZero),0u,4,1,1,8,8);pipe_barrier(PIPE_V);
vadds(cHiPin,hZero,0.0f,4,1,1,8,8);pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
U32 actMeta[32];int16_t actIdxA[32],actIdxB[32];
U32 segMeta[128];U32 nAct=0u,nSeg=0u,zeroMask=0u;
U32 minE=0xFFFFu,maxE=0u;
const bool fastExact=(rB==0u);
U32 prevA=U32(rpUb[0]);
#pragma clang loop unroll(disable)
for(U32 i=0u;i < myRows;++i){
const U32 a=prevA,b=U32(rpUb[i + 1u]);prevA=b;
if(a>=b){zeroMask|=(1u<<i);}
else{
U32 ba=useBS4 ?((a + 2u)>>2u):((a + 4u)>>3u);
U32 bb=useBS4 ?((b + 1u)>>2u):((b + 3u)>>3u);
if(ba > T)ba=T;if(bb > T)bb=T;
if(ba < bb){
U32 ca,remA,cb,remB;
if(fastExact){
ca=(ba==T)? nCores : FastDiv(ba,invQb);remA=ba - ca * qB;
cb=(bb==T)? nCores : FastDiv(bb,invQb);remB=bb - cb * qB;
}else{
if(ba==T){ca=nCores;remA=0u;}else if(ba < tHi){ca=FastDiv(ba,invQb1);remA=ba - ca * qB1;}else{U32 d=ba - tHi;U32 c2=FastDiv(d,invQb);ca=rB + c2;remA=d - c2 * qB;}
if(bb==T){cb=nCores;remB=0u;}else if(bb < tHi){cb=FastDiv(bb,invQb1);remB=bb - cb * qB1;}else{U32 d=bb - tHi;U32 c2=FastDiv(d,invQb);cb=rB + c2;remB=d - c2 * qB;}
}
actMeta[nAct]=i |(ca<<8u)|(cb<<16u);
actIdxA[nAct]=(remA==0u)? int16_t(-1): int16_t(ba - ca - 1u);
actIdxB[nAct]=(remB==0u)? int16_t(-1): int16_t(bb - cb - 1u);
++nAct;
const U32 eA=ba * BS,eB=bb * BS;
if(a!=eA){
U32 st=(a < eA)? a : eA,en=(a < eA)? eA : a,ln=en - st;
const U32 rRaw=(a < eA)? i :(i | 0x80u);
if(st < minE)minE=st;if(en > maxE)maxE=en;
while(ln > 4u){segMeta[nSeg++]=st |(4u<<16u)|(rRaw<<24u);st+=4u;ln-=4u;}
segMeta[nSeg++]=st |(ln<<16u)|(rRaw<<24u);
}
if(b!=eB){
U32 st=(b > eB)? eB : b,en=(b > eB)? b : eB,ln=en - st;
const U32 rRaw=(b > eB)? i :(i | 0x80u);
if(st < minE)minE=st;if(en > maxE)maxE=en;
while(ln > 4u){segMeta[nSeg++]=st |(4u<<16u)|(rRaw<<24u);st+=4u;ln-=4u;}
segMeta[nSeg++]=st |(ln<<16u)|(rRaw<<24u);
}
}else{
zeroMask|=(1u<<i);
U32 st=a,ln=b - a;
if(a < minE)minE=a;if(b > maxE)maxE=b;
while(ln > 4u){segMeta[nSeg++]=st |(4u<<16u)|(i<<24u);st+=4u;ln-=4u;}
segMeta[nSeg++]=st |(ln<<16u)|(i<<24u);
}
}
}
set_flag(PIPE_S,PIPE_MTE2,EVENT_ID6);wait_flag(PIPE_S,PIPE_MTE2,EVENT_ID6);
constexpr U32 maxActBat=26u;
const U32 nAct0=MinU(maxActBat,nAct);
if(nAct0 > 0u){
for(U32 u=0u;u < nAct0;++u){
const I32 ia=I32(actIdxA[u]),ib=I32(actIdxB[u]);
if(ia>=0)copy_gm_to_ubuf(locA + u * 256u,outF + U64(ia)* 256ULL,0,1,32,0,0);
if(ib>=0)copy_gm_to_ubuf(locB + u * 256u,outF + U64(ib)* 256ULL,0,1,32,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);
}
U32 eMinAl=0u,cntE=0u;
if(nSeg > 0u){
eMinAl=minE & ~15u;
cntE=maxE - eMinAl;
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(tCol),(const __gm__ U8 *)(colGm + eMinAl),0,1,cntE * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(tValH),(const __gm__ U8 *)(valGm + eMinAl),0,1,cntE * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
}
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);
__ubuf__ float *hS=cHiPin + 256u,*hD=hsTmp;
for(U32 st=1u;st < nCores;st<<=1u){
vadds(hD,hS,0.0f,U8(st * 4u),1,1,8,8);
vadd(hD + st * 256u,hS + st * 256u,hS,U8((nCores - st)* 4u),1,1,1,8,8,8);
pipe_barrier(PIPE_V);
__ubuf__ float *t=hS;hS=hD;hD=t;
}
if(hS!=cHiPin + 256u){vadds(cHiPin + 256u,hS,0.0f,U8(nCores * 4u),1,1,8,8);pipe_barrier(PIPE_V);}
if(zeroMask!=0u){
U32 zm=zeroMask;
while(zm!=0u){const U32 i=U32(__builtin_ctz(zm));vadds(outAcc + i * 256u,hZero,0.0f,4,1,1,8,8);zm&=(zm - 1u);}
pipe_barrier(PIPE_V);
}
for(U32 aOff=0u;aOff < nAct;aOff+=maxActBat){
const U32 aCnt=MinU(maxActBat,nAct - aOff);
if(aOff > 0u){
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
for(U32 u=0u;u < aCnt;++u){
const I32 ia=I32(actIdxA[aOff + u]),ib=I32(actIdxB[aOff + u]);
if(ia>=0)copy_gm_to_ubuf(locA + u * 256u,outF + U64(ia)* 256ULL,0,1,32,0,0);
if(ib>=0)copy_gm_to_ubuf(locB + u * 256u,outF + U64(ib)* 256ULL,0,1,32,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);
}
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);
bool anyZ=false;
for(U32 u=0u;u < aCnt;++u){
if(actIdxA[aOff + u]< 0){vadds(locA + u * 256u,hZero,0.0f,4,1,1,8,8);anyZ=true;}
if(actIdxB[aOff + u]< 0){vadds(locB + u * 256u,hZero,0.0f,4,1,1,8,8);anyZ=true;}
}
if(anyZ)pipe_barrier(PIPE_V);
vsub(locB,locB,locA,U8(aCnt * 4u),1,1,1,8,8,8);
for(U32 u=0u;u < aCnt;++u){
const U32 am=actMeta[aOff + u],ca=(am>>8u)& 0xFFu,cb=(am>>16u)& 0xFFu;
if(ca!=cb)vsub(bT0 + u * 256u,cHiPin + cb * 256u,cHiPin + ca * 256u,4,1,1,1,8,8,8);
}
pipe_barrier(PIPE_V);
for(U32 u=0u;u < aCnt;++u){
const U32 am=actMeta[aOff + u];
__ubuf__ float *dstR=outAcc +(am & 0xFFu)* 256u;
if(((am>>8u)& 0xFFu)==((am>>16u)& 0xFFu))vadds(dstR,locB + u * 256u,0.0f,4,1,1,8,8);
else vadd(dstR,bT0 + u * 256u,locB + u * 256u,4,1,1,1,8,8,8);
}
pipe_barrier(PIPE_V);
}
if(nSeg > 0u){
__ubuf__ float *gTF[2]={s0F,(__ubuf__ float *)(s0B + 30720u)};
__ubuf__ half *gTH[2]={(__ubuf__ half *)(s0B + 16384u),(__ubuf__ half *)(s0B + 47104u)};
__ubuf__ I32 *tColPack=(__ubuf__ I32 *)(s1B + 54272u);
__ubuf__ I32 *vOffUb=(__ubuf__ I32 *)(s1B + 55296u);
__ubuf__ float *vPackUb=(__ubuf__ float *)(s1B + 56320u);
__ubuf__ float *valBrcT=(__ubuf__ float *)(s1B + 57600u);
valBrcT=(__ubuf__ float *)(s1B + 32768u);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);
U32 totTailE=0u;
for(U32 s=0u;s < nSeg;++s){
const U32 sm=segMeta[s],sl=(sm & 0xFFFFu)- eMinAl,ln=(sm>>16u)& 0xFFu;
for(U32 j=0u;j < ln;++j)vOffUb[totTailE++]=I32((sl + j)<<2u);
}
const U32 pad64=(totTailE + 63u)& ~63u;
for(U32 j=totTailE;j < pad64;++j)vOffUb[j]=0;
set_flag(PIPE_S,PIPE_V,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_S,PIPE_V,EVENT_ID5);
ResetMask();
vconv_f162f32(tVal,tValH,U8((cntE + 63u)>>6u),1,1,8,4);pipe_barrier(PIPE_V);
const U8 vgRep=U8(pad64>>6u);
vgather((__ubuf__ U32 *)(tColPack),(__ubuf__ U32 *)(vOffUb),U32(reinterpret_cast<U64>(tCol)),8,vgRep);
vgather((__ubuf__ U32 *)(vPackUb),(__ubuf__ U32 *)(vOffUb),U32(reinterpret_cast<U64>(tVal)),8,vgRep);
pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_S,EVENT_ID5);wait_flag(PIPE_V,PIPE_S,EVENT_ID5);
constexpr U32 twCap=16u;
U32 wS0[2]={0u,0u},wS1[2]={0u,0u},wE0[2]={0u,0u},wCnt[2]={0u,0u};
U32 sCur=0u,eCur=0u;
{
U32 cnt=0u;wS0[0]=0u;wE0[0]=0u;
while(sCur < nSeg){const U32 ln=(segMeta[sCur]>>16u)& 0xFFu;if(cnt + ln > twCap)break;cnt+=ln;++sCur;}
wS1[0]=sCur;wCnt[0]=cnt;eCur=cnt;
if(cnt > 0u)Gather256F16(gTH[0],tColPack,matH,cnt,EVENT_ID2);
}
vbrcb((__ubuf__ U32 *)(valBrcT),(__ubuf__ U32 *)(vPackUb),1,8,U8((totTailE + 7u)>>3u));pipe_barrier(PIPE_V);
bool gBusy2[2]={false,false};U32 curG2=0u;
while(wCnt[curG2]> 0u){
const U32 nxtG2=curG2 ^ 1u;
const event_t evCur=(curG2==0u)? EVENT_ID2 : EVENT_ID3;
const event_t evNxt=(nxtG2==0u)? EVENT_ID2 : EVENT_ID3;
if(sCur < nSeg){
if(gBusy2[nxtG2]){wait_flag(PIPE_V,PIPE_MTE2,evNxt);gBusy2[nxtG2]=false;}
U32 cnt=0u;wS0[nxtG2]=sCur;wE0[nxtG2]=eCur;
while(sCur < nSeg){const U32 ln=(segMeta[sCur]>>16u)& 0xFFu;if(cnt + ln > twCap)break;cnt+=ln;++sCur;}
wS1[nxtG2]=sCur;wCnt[nxtG2]=cnt;eCur+=cnt;
Gather256F16(gTH[nxtG2],tColPack + wE0[nxtG2],matH,cnt,evNxt);
}else{wCnt[nxtG2]=0u;}
wait_flag(PIPE_MTE2,PIPE_V,evCur);
ResetMask();
const U32 sBeg=wS0[curG2],sEnd=wS1[curG2],totE=wCnt[curG2],e0W=wE0[curG2];
__ubuf__ float *mg=gTF[curG2];
vconv_f162f32(mg,gTH[curG2],U8(totE * 4u),1,1,8,4);
set_flag(PIPE_V,PIPE_MTE2,evCur);gBusy2[curG2]=true;
pipe_barrier(PIPE_V);
for(U32 r=0u;r < 4u;++r)vmul(mg + r * 64u,mg + r * 64u,valBrcT + e0W * 8u,U8(totE),1,1,0,32,32,1);
pipe_barrier(PIPE_V);
U32 maxC=1u,off=0u;
for(U32 s=sBeg;s < sEnd;++s){
const U32 tk=(segMeta[s]>>16u)& 0xFFu;
if(tk > maxC)maxC=tk;
if(tk>=2u){
vadd(mg + off * 256u,mg + off * 256u,mg +(off + 1u)* 256u,4,1,1,1,8,8,8);
if(tk==4u)vadd(mg +(off + 2u)* 256u,mg +(off + 2u)* 256u,mg +(off + 3u)* 256u,4,1,1,1,8,8,8);
}
off+=tk;
}
if(maxC>=2u)pipe_barrier(PIPE_V);
if(maxC>=3u){
off=0u;
for(U32 s=sBeg;s < sEnd;++s){
const U32 tk=(segMeta[s]>>16u)& 0xFFu;
if(tk>=3u)vadd(mg + off * 256u,mg + off * 256u,mg +(off + 2u)* 256u,4,1,1,1,8,8,8);
off+=tk;
}
pipe_barrier(PIPE_V);
}
U32 rMask=0u;off=0u;
for(U32 s=sBeg;s < sEnd;++s){
const U32 sm=segMeta[s],tk=(sm>>16u)& 0xFFu,rawR=sm>>24u,r=rawR & 0x7Fu,bit=1u<<r;
if((rMask & bit)!=0u){pipe_barrier(PIPE_V);rMask=0u;}
rMask|=bit;
if((rawR & 0x80u)!=0u)vsub(outAcc + r * 256u,outAcc + r * 256u,mg + off * 256u,4,1,1,1,8,8,8);
else vadd(outAcc + r * 256u,outAcc + r * 256u,mg + off * 256u,4,1,1,1,8,8,8);
off+=tk;
}
pipe_barrier(PIPE_V);
curG2=nxtG2;
}
if(gBusy2[0])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
if(gBusy2[1])wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);
}
ResetMask();
vconv_f322f16r((__ubuf__ half *)(s0B),outAcc,U8(myRows * 4u),1,1,4,8);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if(myRows > 0u){
copy_ubuf_to_gm(outH + U64(myRowBeg)* 256ULL,(__ubuf__ half *)(s0B),0,1,U16(myRows * 16u),0,0);
pipe_barrier(PIPE_ALL);
}
}
public:
static __aicore__ __attribute__((noinline))void RunDirect(
GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR tiling){
const __gm__ U64 *tp=(const __gm__ U64 *)(tiling);
RunP4F16Simd((const __gm__ I64 *)(rowptr),(const __gm__ I32 *)(col),(const __gm__ half *)(value),
(const __gm__ half *)(mat),(__gm__ half *)(out),U32(GetBlockIdx()),U32(tp[0]),U32(tp[2]),U32(tp[4]>>32u));
}
};
class KernelSpmmK512F16{
using U64=uint64_t;using U32=uint32_t;using U16=uint16_t;using U8=uint8_t;
using I64=int64_t;using I32=int32_t;
static __aicore__ inline U32 MinU(U32 a,U32 b){return(a < b)? a : b;}
static __aicore__ inline U64 MinU64(U64 a,U64 b){return(a < b)? a : b;}
static __aicore__ inline void Gather8K512F16(__ubuf__ half *dst,const __ubuf__ U32 *cp,const __gm__ half *matH,U32 cnt){
if(__builtin_expect(cnt==8u&&((reinterpret_cast<U64>(cp)& 7ULL)==0ULL),1)){
const __ubuf__ U64 *p=(const __ubuf__ U64 *)(cp);
const U64 q0=p[0],q1=p[1],q2=p[2],q3=p[3];
copy_gm_to_ubuf(dst + 0u*512u,matH +(q0 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(dst + 1u*512u,matH +(q0>>32u)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(dst + 2u*512u,matH +(q1 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(dst + 3u*512u,matH +(q1>>32u)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(dst + 4u*512u,matH +(q2 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(dst + 5u*512u,matH +(q2>>32u)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(dst + 6u*512u,matH +(q3 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(dst + 7u*512u,matH +(q3>>32u)*512ULL,0,1,32,0,0);
}else{
for(U32 j=0u;j < cnt;++j)copy_gm_to_ubuf(dst + j*512u,matH + U64(cp[j])*512ULL,0,1,32,0,0);
}
}
static __aicore__ inline void SetM2VK512(U32 s){if(s==0u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else if(s==1u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);else if(s==2u)set_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);else set_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);}
static __aicore__ inline void WaitM2VK512(U32 s){if(s==0u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);else if(s==1u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1);else if(s==2u)wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);else wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);}
static __aicore__ inline void SetV2MK512(U32 s){if(s==0u)set_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);else if(s==1u)set_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);else if(s==2u)set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);else set_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);}
static __aicore__ inline void WaitV2MK512(U32 s){if(s==0u)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID0);else if(s==1u)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID1);else if(s==2u)wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);else wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);}
static __aicore__ inline void ConvScale8K512(__ubuf__ float *wF,__ubuf__ half *mH,__ubuf__ float *vBrc,U32 cnt){
constexpr U32 ST=576u;
for(U32 j=0u;j < cnt;++j)vconv_f162f32(wF + j * ST,mH + j * 512u,8,1,1,8,4);
pipe_barrier(PIPE_V);
for(U32 j=0u;j < cnt;++j)vmul(wF + j * ST,wF + j * ST,vBrc + j * 8u,8,1,1,0,8,8,0);
pipe_barrier(PIPE_V);
}
static __aicore__ inline void AccumRange512F16(
__ubuf__ float *acc,__ubuf__ half *mH0,__ubuf__ float *wF,__ubuf__ float *vBrc,
__ubuf__ U32 *colW,__ubuf__ half *valH,__ubuf__ float *valF,
U64 &cvBase,U32 &cvLen,const __gm__ U32 *colGm,const __gm__ half *valGm,const __gm__ half *matH,
U64 eA,U64 eB,U64 E){
constexpr U32 ST=576u;
if(eB<=eA)return;
U64 cur=eA;
while(cur < eB){
if(cur < cvBase||cur>=cvBase + U64(cvLen)){
cvBase=cur & ~15ULL;cvLen=U32(MinU(2048u,U32(E - cvBase)));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+ cvBase * 4ULL,0,1,cvLen * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH),(const __gm__ U8 *)(valGm)+ cvBase * 2ULL,0,1,cvLen * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vconv_f162f32(valF,valH,U8((cvLen + 63u)>>6u),1,1,8,4);pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
const U32 off=U32(cur - cvBase),endOff=U32(MinU(U32(eB - cvBase),cvLen));
const U32 segE=endOff - off,nBat=(segE + 7u)>>3u,pre=MinU(3u,nBat);
for(U32 b=0u;b < pre;++b){
const U32 p=off +(b<<3u);
Gather8K512F16(mH0 + b * 4096u,colW + p,matH,MinU(8u,endOff - p));
SetM2VK512(b);
}
U32 v2mMask=0u;
#pragma clang loop unroll(disable)
for(U32 wi=0u;wi < nBat;++wi){
const U32 s=wi & 3u,p=off +(wi<<3u),cnt=MinU(8u,endOff - p);
if(wi + pre < nBat){
const U32 ns=(wi + pre)& 3u,np=off +((wi + pre)<<3u);
if((v2mMask &(1u<<ns))!=0u){WaitV2MK512(ns);v2mMask^=(1u<<ns);}
Gather8K512F16(mH0 + ns * 4096u,colW + np,matH,MinU(8u,endOff - np));
SetM2VK512(ns);
}
const U32 vAl=p & ~7u,vSub=p & 7u;
vbrcb((__ubuf__ U32 *)(vBrc),(__ubuf__ U32 *)(valF + vAl),1,8,U8((vSub + cnt + 7u)>>3u));
WaitM2VK512(s);
ConvScale8K512(wF,mH0 + s * 4096u,vBrc + vSub * 8u,cnt);
SetV2MK512(s);v2mMask|=(1u<<s);
if(__builtin_expect(cnt==8u,1)){
vadd(wF + 0u*ST,wF + 0u*ST,wF + 1u*ST,8,1,1,1,8,8,8);
vadd(wF + 2u*ST,wF + 2u*ST,wF + 3u*ST,8,1,1,1,8,8,8);
vadd(wF + 4u*ST,wF + 4u*ST,wF + 5u*ST,8,1,1,1,8,8,8);
vadd(wF + 6u*ST,wF + 6u*ST,wF + 7u*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(wF + 0u*ST,wF + 0u*ST,wF + 2u*ST,8,1,1,1,8,8,8);
vadd(wF + 4u*ST,wF + 4u*ST,wF + 6u*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(wF + 0u*ST,wF + 0u*ST,wF + 4u*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}else{
U32 rem=cnt;
while(rem > 1u){U32 h=rem>>1u;for(U32 k=0u;k < h;++k)vadd(wF + k*ST,wF + k*ST,wF +(rem - h + k)*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);rem-=h;}
}
vadd(acc,acc,wF,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
for(U32 s=0u;s < 4u;++s)if((v2mMask &(1u<<s))!=0u)WaitV2MK512(s);
cur+=U64(segE);
}
}
static __aicore__ inline void FindCutK512Gm(
const __gm__ I64 *rpGm,U64 mainBeg,U64 mainEnd,U64 eMain0,U64 rowW,U64 totW,U64 targetW,
U64 &outR,U64 &outE){
if(targetW==0ULL){outR=mainBeg;outE=eMain0;return;}
if(targetW>=totW){outR=mainEnd;outE=U64(rpGm[mainEnd]);return;}
U64 lo=mainBeg,hi=mainEnd;
while(lo < hi){
const U64 mid=lo +((hi - lo)>>1u);
const U64 wM=(U64(rpGm[mid])- eMain0)+ rowW *(mid - mainBeg);
if(wM<=targetW)lo=mid + 1ULL;else hi=mid;
}
const U64 r=lo - 1ULL;
const U64 eR=U64(rpGm[r]),eN=U64(rpGm[r + 1ULL]);
const U64 wR=(eR - eMain0)+ rowW *(r - mainBeg);
const U64 rem=targetW - wR;
outR=r;outE=(eR + rem<=eN)?(eR + rem): eN;
}
static __aicore__ inline void FindCutK512Ub(
const __ubuf__ I64 *rpUb,U64 mainBeg,U64 mainEnd,U64 eMain0,U64 rowW,U64 totW,U64 targetW,
U64 &outR,U64 &outE){
if(targetW==0ULL){outR=mainBeg;outE=eMain0;return;}
if(targetW>=totW){outR=mainEnd;outE=U64(rpUb[U32(mainEnd)]);return;}
U64 lo=mainBeg,hi=mainEnd;
while(lo < hi){
const U64 mid=lo +((hi - lo)>>1u);
const U64 wM=(U64(rpUb[U32(mid)])- eMain0)+ rowW *(mid - mainBeg);
if(wM<=targetW)lo=mid + 1ULL;else hi=mid;
}
const U64 r=lo - 1ULL;
const U64 eR=U64(rpUb[U32(r)]),eN=U64(rpUb[U32(r + 1ULL)]);
const U64 wR=(eR - eMain0)+ rowW *(r - mainBeg);
const U64 rem=targetW - wR;
outR=r;outE=(eR + rem<=eN)?(eR + rem): eN;
}
static __aicore__ inline half NegH512(half x){
union{half h;U16 u;}v;v.h=x;v.u^=0x8000u;return v.h;
}
static __aicore__ inline void AccumRange512Direct(
__ubuf__ float *acc,__ubuf__ float *a0,__ubuf__ float *a1,
__ubuf__ half *matBuf,__ubuf__ U32 *colW,__ubuf__ half *valH,
const __gm__ U32 *colGm,const __gm__ half *valGm,const __gm__ half *matH,
U64 eA,U64 eB,U64 E,bool neg){
if(eB<=eA)return;
if(eB>E)eB=E;
if(eB<=eA)return;
U64 cur=eA;
while(cur<eB){
const U32 cnt=MinU(32u,U32(eB-cur));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+cur*4ULL,0,1,cnt*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH),(const __gm__ U8 *)(valGm)+cur*2ULL,0,1,cnt*2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
U32 j=0u;
#pragma clang loop unroll(disable)
for(;j+8u<=cnt;j+=8u){
const __ubuf__ U64 *p=(const __ubuf__ U64 *)(colW+j);
const U64 q0=p[0],q1=p[1],q2=p[2],q3=p[3];
copy_gm_to_ubuf(matBuf+(j+0u)*512u,matH+(q0 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(matBuf+(j+1u)*512u,matH+(q0>>32u)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(matBuf+(j+2u)*512u,matH+(q1 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(matBuf+(j+3u)*512u,matH+(q1>>32u)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(matBuf+(j+4u)*512u,matH+(q2 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(matBuf+(j+5u)*512u,matH+(q2>>32u)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(matBuf+(j+6u)*512u,matH+(q3 & 0xFFFFFFFFULL)*512ULL,0,1,32,0,0);
copy_gm_to_ubuf(matBuf+(j+7u)*512u,matH+(q3>>32u)*512ULL,0,1,32,0,0);
}
for(;j<cnt;++j){
copy_gm_to_ubuf(matBuf+j*512u,matH+U64(colW[j])*512ULL,0,1,32,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
if(cnt==1u){
half w0=valH[0];if(neg)w0=NegH512(w0);
vaxpy(acc,matBuf,w0,8,1,1,8,4);pipe_barrier(PIPE_V);
}else{
vector_dup((__ubuf__ U32 *)(a0),0u,16,1,1,8,8);pipe_barrier(PIPE_V);
U32 i=0u;
#pragma clang loop unroll(disable)
for(;i+2u<=cnt;i+=2u){
half w0=valH[i],w1=valH[i+1u];
if(neg){w0=NegH512(w0);w1=NegH512(w1);}
vaxpy(a0,matBuf+i*512u,w0,8,1,1,8,4);
vaxpy(a1,matBuf+(i+1u)*512u,w1,8,1,1,8,4);
pipe_barrier(PIPE_V);
}
if(i<cnt){
half w0=valH[i];if(neg)w0=NegH512(w0);
vaxpy(a0,matBuf+i*512u,w0,8,1,1,8,4);pipe_barrier(PIPE_V);
}
vadd(a0,a0,a1,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(acc,acc,a0,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
cur+=U64(cnt);
}
}
static __aicore__ inline void ComputeBatch512Prefix(
__ubuf__ half *outHold,__ubuf__ float *acc,__ubuf__ float *a0,__ubuf__ float *a1,
__ubuf__ float *blkA,__ubuf__ float *blkB,__ubuf__ I64 *rpUb,
__ubuf__ U32 *colW,__ubuf__ half *valH,__ubuf__ half *matBuf,
const __gm__ I64 *rpGm,const __gm__ U32 *colGm,const __gm__ half *valGm,
const __gm__ half *matH,const __gm__ float *gmBlk,
U64 E,U32 BS,U32 G,U64 rBase,U32 nR){
if(nR==0u)return;
const U64 halfBS=U64(BS>>1u);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpUb),(const __gm__ U8 *)(rpGm+rBase),0,1,(nR+1u)*8u,0,0,0,0);
{
U32 zOff=0u,zTot=nR*256u;
while(zOff<zTot){
const U32 chunk=MinU(16320u,zTot-zOff);
vector_dup((__ubuf__ U32 *)(outHold)+zOff,0u,U8((chunk+63u)>>6u),1,1,8,8);
zOff+=chunk;
}
}
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID6);
pipe_barrier(PIPE_V);
for(U32 ri=0u;ri<nR;++ri){
const I64 a64=rpUb[ri],b64=rpUb[ri+1u];
if(b64<=a64)continue;
const U64 a=(a64<0)?0ULL:MinU64(E,U64(a64));
const U64 b=(b64<0)?0ULL:MinU64(E,U64(b64));
if(b<=a)continue;
if((b-a)<=U64(BS)){
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
AccumRange512Direct(acc,a0,a1,matBuf,colW,valH,colGm,valGm,matH,a,b,E,false);
}else{
U32 ga=U32((a+halfBS)/ U64(BS)),gb=U32((b+halfBS)/ U64(BS));
if(ga>G)ga=G;if(gb>G)gb=G;
if(gb>0u&&ga>0u){
if(ga==gb){
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
}else{
copy_gm_to_ubuf(blkB,gmBlk+U64(gb-1u)*512ULL,0,1,64,0,0);
copy_gm_to_ubuf(blkA,gmBlk+U64(ga-1u)*512ULL,0,1,64,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
vsub(acc,blkB,blkA,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);
}
}else if(gb>0u){
copy_gm_to_ubuf(acc,gmBlk+U64(gb-1u)*512ULL,0,1,64,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
}else if(ga>0u){
copy_gm_to_ubuf(blkA,gmBlk+U64(ga-1u)*512ULL,0,1,64,0,0);
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
vsub(acc,acc,blkA,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID6);
}else{
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
}
const U64 ea=MinU64(E,U64(ga)*U64(BS));
const U64 eb=MinU64(E,U64(gb)*U64(BS));
if(a<ea)AccumRange512Direct(acc,a0,a1,matBuf,colW,valH,colGm,valGm,matH,a,ea,E,false);
else if(a>ea)AccumRange512Direct(acc,a0,a1,matBuf,colW,valH,colGm,valGm,matH,ea,a,E,true);
if(b>eb)AccumRange512Direct(acc,a0,a1,matBuf,colW,valH,colGm,valGm,matH,eb,b,E,false);
else if(b<eb)AccumRange512Direct(acc,a0,a1,matBuf,colW,valH,colGm,valGm,matH,b,eb,E,true);
}
vconv_f322f16(outHold+ri*512u,acc,8,1,1,4,8);pipe_barrier(PIPE_V);
}
}
static __aicore__ __attribute__((noinline))bool RunK512F16BlockPrefix(
const __gm__ I64 *rpGm,const __gm__ U32 *colGm,const __gm__ half *valGm,
const __gm__ half *matH,__gm__ half *outH,U64 M,U64 E,U32 core){
constexpr U32 NC=40u;
constexpr U32 MAX_HOLD=112u;
if(M<120ULL||E<256ULL)return false;
const U32 maxGMem=U32(M>>1u)-NC-2u;
const U32 maxGUb=(NC*(MAX_HOLD>>1u))-NC-2u;
const U32 maxG=MinU(maxGMem,maxGUb);
if(maxG<32u)return false;
U32 BS=U32((E+U64(maxG)-1ULL)/ U64(maxG));
if(BS<8u)BS=8u;
const U32 G=U32((E+U64(BS)-1ULL)/ U64(BS));
if(G>maxG)return false;
const U64 scrRows=2ULL*U64(G+NC);
if(scrRows>M)return false;
const U64 scrBeg=M-scrRows;
__gm__ float *gmBlk=(__gm__ float *)(outH+scrBeg*512ULL);
__gm__ float *gmCoreTot=gmBlk+U64(G)*512ULL;
SetMaskNorm();set_vector_mask(0ULL,~0ULL);
const U32 g0=(core*G)/ NC,g1=((core+1u)*G)/ NC;
{
__ubuf__ float *runAcc=(__ubuf__ float *)(0ULL);
__ubuf__ float *a0=(__ubuf__ float *)(2048ULL);
__ubuf__ float *a1=(__ubuf__ float *)(4096ULL);
__ubuf__ float *blkOut0=(__ubuf__ float *)(6144ULL);
__ubuf__ float *blkOut1=(__ubuf__ float *)(8192ULL);
__ubuf__ U32   *colW=(__ubuf__ U32 *)(12288ULL);
__ubuf__ half  *valH=(__ubuf__ half *)(20480ULL);
__ubuf__ half  *matBuf=(__ubuf__ half *)(32768ULL);
vector_dup((__ubuf__ U32 *)(runAcc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
U64 cvBase=~0ULL;U32 cvLen=0u;
U32 bSel=0u;bool bBusy[2]={false,false};
for(U32 g=g0;g<g1;++g){
const U64 eA=U64(g)*U64(BS);
const U64 eB=MinU64(E,eA+U64(BS));
U64 cur=eA;
while(cur<eB){
const U32 cnt=MinU(32u,U32(eB-cur));
if(cur<cvBase||cur+U64(cnt)>cvBase+U64(cvLen)){
cvBase=cur & ~15ULL;
cvLen=U32(MinU64(2048ULL,E-cvBase));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+cvBase*4ULL,0,1,cvLen*4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH),(const __gm__ U8 *)(valGm)+cvBase*2ULL,0,1,cvLen*2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
const U32 off=U32(cur-cvBase);
for(U32 j=0u;j<cnt;++j){
copy_gm_to_ubuf(matBuf+j*512u,matH+U64(colW[off+j])*512ULL,0,1,32,0,0);
}
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
if(cnt==1u){
half w0=valH[off];vaxpy(runAcc,matBuf,w0,8,1,1,8,4);pipe_barrier(PIPE_V);
}else{
vector_dup((__ubuf__ U32 *)(a0),0u,16,1,1,8,8);pipe_barrier(PIPE_V);
U32 i=0u;
#pragma clang loop unroll(disable)
for(;i+2u<=cnt;i+=2u){
half w0=valH[off+i],w1=valH[off+i+1u];
vaxpy(a0,matBuf+i*512u,w0,8,1,1,8,4);
vaxpy(a1,matBuf+(i+1u)*512u,w1,8,1,1,8,4);
pipe_barrier(PIPE_V);
}
if(i<cnt){half w0=valH[off+i];vaxpy(a0,matBuf+i*512u,w0,8,1,1,8,4);pipe_barrier(PIPE_V);}
vadd(a0,a0,a1,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(runAcc,runAcc,a0,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
cur+=U64(cnt);
}
if(bBusy[bSel]){wait_flag(PIPE_MTE3,PIPE_V,(bSel==0u)?EVENT_ID0:EVENT_ID1);bBusy[bSel]=false;}
__ubuf__ float *bo=(bSel==0u)?blkOut0:blkOut1;
vadds(bo,runAcc,0.0f,8,1,1,8,8);
const event_t ev=(bSel==0u)?EVENT_ID0:EVENT_ID1;
set_flag(PIPE_V,PIPE_MTE3,ev);wait_flag(PIPE_V,PIPE_MTE3,ev);
copy_ubuf_to_gm(gmBlk+U64(g)*512ULL,bo,0,1,64,0,0);
set_flag(PIPE_MTE3,PIPE_V,ev);bBusy[bSel]=true;bSel^=1u;
}
if(bBusy[0])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID0);
if(bBusy[1])wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID2);
copy_ubuf_to_gm(gmCoreTot+U64(core)*512ULL,runAcc,0,1,64,0,0);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if(core>0u&&g1>g0){
__ubuf__ float *coreOff=(__ubuf__ float *)(0ULL);
__ubuf__ float *blkBuf0=(__ubuf__ float *)(8192ULL);
__ubuf__ float *blkBuf1=(__ubuf__ float *)(24576ULL);
__ubuf__ float *totBuf=(__ubuf__ float *)(65536ULL);
copy_gm_to_ubuf(totBuf,gmCoreTot,0,1,U16(core*64u),0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
vadds(coreOff,totBuf,0.0f,8,1,1,8,8);pipe_barrier(PIPE_V);
for(U32 c=1u;c<core;++c){vadd(coreOff,coreOff,totBuf+c*512u,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
U32 g=g0,sel=0u;
bool m3Busy[2]={false,false};
while(g<g1){
const U32 cnt=MinU(8u,g1-g);
const event_t ev=(sel==0u)?EVENT_ID1:EVENT_ID2;
if(m3Busy[sel]){wait_flag(PIPE_MTE3,PIPE_MTE2,ev);m3Busy[sel]=false;}
__ubuf__ float *bb=(sel==0u)?blkBuf0:blkBuf1;
copy_gm_to_ubuf(bb,gmBlk+U64(g)*512ULL,0,1,U16(cnt*64u),0,0);
set_flag(PIPE_MTE2,PIPE_V,ev);wait_flag(PIPE_MTE2,PIPE_V,ev);
for(U32 j=0u;j<cnt;++j)vadd(bb+j*512u,bb+j*512u,coreOff,8,1,1,1,8,8,8);
set_flag(PIPE_V,PIPE_MTE3,ev);wait_flag(PIPE_V,PIPE_MTE3,ev);
copy_ubuf_to_gm(gmBlk+U64(g)*512ULL,bb,0,1,U16(cnt*64u),0,0);
set_flag(PIPE_MTE3,PIPE_MTE2,ev);m3Busy[sel]=true;sel^=1u;g+=cnt;
}
if(m3Busy[0])wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID1);
if(m3Busy[1])wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID2);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
{
__ubuf__ half  *outHold=(__ubuf__ half *)(0ULL);
__ubuf__ float *acc=(__ubuf__ float *)(114688ULL);
__ubuf__ float *a0=(__ubuf__ float *)(116736ULL);
__ubuf__ float *a1=(__ubuf__ float *)(118784ULL);
__ubuf__ float *blkA=(__ubuf__ float *)(120832ULL);
__ubuf__ float *blkB=(__ubuf__ float *)(122880ULL);
__ubuf__ I64   *rpUb=(__ubuf__ I64 *)(126976ULL);
__ubuf__ U32   *colW=(__ubuf__ U32 *)(135168ULL);
__ubuf__ half  *valH=(__ubuf__ half *)(143360ULL);
__ubuf__ half  *matBuf=(__ubuf__ half *)(147456ULL);
const U64 f0=(U64(core)*scrBeg)/ U64(NC),f1=(U64(core+1u)*scrBeg)/ U64(NC);
U64 rf=f0;
while(rf<f1){
const U32 nr=MinU(MAX_HOLD,U32(f1-rf));
ComputeBatch512Prefix(outHold,acc,a0,a1,blkA,blkB,rpUb,colW,valH,matBuf,rpGm,colGm,valGm,matH,gmBlk,E,BS,G,rf,nr);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);
copy_ubuf_to_gm(outH+rf*512ULL,outHold,0,1,U16(nr*32u),0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);
rf+=U64(nr);
}
const U64 s0=scrBeg+(U64(core)*scrRows)/ U64(NC),s1=scrBeg+(U64(core+1u)*scrRows)/ U64(NC);
const U32 sn=U32(s1-s0);
if(sn>0u)ComputeBatch512Prefix(outHold,acc,a0,a1,blkA,blkB,rpUb,colW,valH,matBuf,rpGm,colGm,valGm,matH,gmBlk,E,BS,G,s0,sn);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(sn>0u){
copy_ubuf_to_gm(outH+s0*512ULL,outHold,0,1,U16(sn*32u),0,0);
}
pipe_barrier(PIPE_ALL);
}
return true;
}

static __aicore__ __attribute__((noinline))void RunK512F16OnePass(
const __gm__ I64 *rpGm,const __gm__ U32 *colGm,const __gm__ half *valGm,
const __gm__ half *matH,__gm__ half *outH,U32 core,U64 M,U64 E){
constexpr U32 NC=40u,SCR_ROWS=84u,ST=576u;
if(core>=NC||M==0ULL)return;
__ubuf__ half *mH0=(__ubuf__ half *)(0ULL);
__ubuf__ float *wF=(__ubuf__ float *)(32768ULL);
__ubuf__ half *outH0=(__ubuf__ half *)(51200ULL);
__ubuf__ half *outH1=(__ubuf__ half *)(67584ULL);
__ubuf__ float *acc=(__ubuf__ float *)(83968ULL);
__ubuf__ float *rightSav=(__ubuf__ float *)(86016ULL);
__ubuf__ float *accTmp=(__ubuf__ float *)(88064ULL);
__ubuf__ float *vBrc=(__ubuf__ float *)(90112ULL);
__ubuf__ U32 *colW=(__ubuf__ U32 *)(91136ULL);
__ubuf__ half *valH=(__ubuf__ half *)(99328ULL);
__ubuf__ float *valF=(__ubuf__ float *)(103424ULL);
__ubuf__ U64 *metaUb=(__ubuf__ U64 *)(111616ULL);
__ubuf__ I64 *rpUb=(__ubuf__ I64 *)(113664ULL);
SetMaskNorm();ResetMask();
const bool fullRp=(M<=5370ULL);
const U64 p0R0=(U64(core)* M)/ U64(NC),p0R1=(U64(core + 1u)* M)/ U64(NC);
U64 isMono=1ULL;
if(fullRp){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpUb),(const __gm__ U8 *)(rpGm),0,1,U32(M + 1ULL)* 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
I64 prev=rpUb[U32(p0R0)];
if(prev < 0||U64(prev)> E)isMono=0ULL;
for(U32 i=U32(p0R0)+ 1u;i<=U32(p0R1);++i){
const I64 v=rpUb[i];
if(v < prev||U64(v)> E){isMono=0ULL;break;}
prev=v;
}
}else if(p0R1 > p0R0){
U64 cur=p0R0;I64 prev=-1;
while(cur<=p0R1){
const U32 tk=U32(MinU(5000u,U32((p0R1 + 1ULL)- cur)));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpUb),(const __gm__ U8 *)(rpGm + cur),0,1,tk * 8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
for(U32 i=0u;i < tk;++i){
const I64 v=rpUb[i];
if(v < 0||U64(v)> E||(prev>=0&&v < prev))isMono=0ULL;
prev=v;
}
cur+=U64(tk);
}
}
const U64 eFront=fullRp ?((rpUb[SCR_ROWS]> rpUb[0])? U64(rpUb[SCR_ROWS]- rpUb[0]): 0ULL):((rpGm[SCR_ROWS]> rpGm[0])? U64(rpGm[SCR_ROWS]- rpGm[0]): 0ULL);
const U64 eBack=fullRp ?((rpUb[U32(M)]> rpUb[U32(M - SCR_ROWS)])? U64(rpUb[U32(M)]- rpUb[U32(M - SCR_ROWS)]): 0ULL):((rpGm[M]> rpGm[M - U64(SCR_ROWS)])? U64(rpGm[M]- rpGm[M - U64(SCR_ROWS)]): 0ULL);
const bool scrAtFront=(eFront < eBack);
const U64 scrBeg=scrAtFront ? 0ULL :(M - U64(SCR_ROWS));
const U64 mainBeg=scrAtFront ? U64(SCR_ROWS): 0ULL;
const U64 mainEnd=scrAtFront ? M :(M - U64(SCR_ROWS));
__gm__ U64 *p0MetaGm=(__gm__ U64 *)(outH +(scrBeg + 80ULL)* 512ULL);
__gm__ U64 *spMetaGm=(__gm__ U64 *)(outH +(scrBeg + 82ULL)* 512ULL);
metaUb[0]=isMono;metaUb[1]=0ULL;metaUb[2]=0ULL;metaUb[3]=0ULL;
metaUb[4]=0ULL;metaUb[5]=0ULL;metaUb[6]=0ULL;metaUb[7]=0ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(p0MetaGm + U64(core)* 4ULL),(__ubuf__ U8 *)(metaUb),0,1,32u,0,0,0,0);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(spMetaGm + U64(core)* 4ULL),(__ubuf__ U8 *)(metaUb + 4u),0,1,32u,0,0,0,0);
pipe_barrier(PIPE_ALL);
SyncAll<true>();
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(metaUb),(const __gm__ U8 *)(p0MetaGm),0,1,NC * 32u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
bool allMono=true;
for(U32 i=0u;i < NC;++i)if(metaUb[i * 4u]==0ULL)allMono=false;
if(!allMono){
if(RunK512F16BlockPrefix(rpGm,colGm,valGm,matH,outH,M,E,core))return;
U64 cvBase=~0ULL;U32 cvLen=0u;
for(U64 r=p0R0;r < p0R1;++r){
const I64 a64=rpGm[r],b64=rpGm[r + 1ULL];
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
if(b64 > a64)AccumRange512F16(acc,mH0,wF,vBrc,colW,valH,valF,cvBase,cvLen,colGm,valGm,matH,U64(a64),U64(b64),E);
vconv_f322f16r(outH0,acc,8,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outH + r * 512ULL,outH0,0,1,32,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
pipe_barrier(PIPE_ALL);return;
}
const U64 eMain0=fullRp ? U64(rpUb[U32(mainBeg)]): U64(rpGm[mainBeg]);
const U64 eMain1=fullRp ? U64(rpUb[U32(mainEnd)]): U64(rpGm[mainEnd]);
const U64 rowW=2ULL,totW=(eMain1 - eMain0)+ rowW *(mainEnd - mainBeg);
const U64 t0=(U64(core)* totW)/ U64(NC),t1=(U64(core + 1u)* totW)/ U64(NC);
U64 rStart=mainBeg,eLo=eMain0,rEnd=mainEnd,eHi=eMain1;
if(fullRp){
FindCutK512Ub(rpUb,mainBeg,mainEnd,eMain0,rowW,totW,t0,rStart,eLo);
FindCutK512Ub(rpUb,mainBeg,mainEnd,eMain0,rowW,totW,t1,rEnd,eHi);
}else{
FindCutK512Gm(rpGm,mainBeg,mainEnd,eMain0,rowW,totW,t0,rStart,eLo);
FindCutK512Gm(rpGm,mainBeg,mainEnd,eMain0,rowW,totW,t1,rEnd,eHi);
}
const U64 rpREnd=fullRp ? U64(rpUb[U32(rEnd)]): U64(rpGm[rEnd]);
U64 rEndIncl=rEnd;
if(rEnd < mainEnd&&eHi > rpREnd)rEndIncl=rEnd + 1ULL;
if(core + 1u==NC)rEndIncl=mainEnd;
U64 cvBase=~0ULL;U32 cvLen=0u;
bool hasRightPartial=false;U64 rightPartialRow=0ULL;
__gm__ float *myPartGm=(__gm__ float *)(outH +(scrBeg + 2ULL * U64(core))* 512ULL);
__gm__ U64 *myMetaGm=spMetaGm + U64(core)* 4ULL;
if(eHi > eLo){
cvBase=eLo & ~15ULL;cvLen=U32(MinU(2048u,U32(E - cvBase)));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+ cvBase * 4ULL,0,1,cvLen * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH),(const __gm__ U8 *)(valGm)+ cvBase * 2ULL,0,1,cvLen * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vconv_f162f32(valF,valH,U8((cvLen + 63u)>>6u),1,1,8,4);pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
U64 rCur=rStart;
if(rCur < rEndIncl){
const U64 ra=fullRp ? U64(rpUb[U32(rCur)]): U64(rpGm[rCur]);
const U64 rb=fullRp ? U64(rpUb[U32(rCur + 1ULL)]): U64(rpGm[rCur + 1ULL]);
if(eLo > ra){
const U64 cb=(rb < eHi)? rb : eHi;
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
AccumRange512F16(acc,mH0,wF,vBrc,colW,valH,valF,cvBase,cvLen,colGm,valGm,matH,eLo,cb,E);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(myPartGm,acc,0,1,64,0,0);
metaUb[0]=rCur;metaUb[1]=1ULL;metaUb[2]=0ULL;metaUb[3]=0ULL;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(myMetaGm),(__ubuf__ U8 *)(metaUb),0,1,32u,0,0,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
++rCur;
}
}
const U64 rpEndIncl=(rCur < rEndIncl)?(fullRp ? U64(rpUb[U32(rEndIncl)]): U64(rpGm[rEndIncl])): 0ULL;
const bool tailSplit=(rCur < rEndIncl)&&(eHi < rpEndIncl);
const U64 fullLim=tailSplit ?(rEndIncl - 1ULL): rEndIncl;
if(rCur < fullLim){
U32 outBuf=0u;bool outBusy0=false,outBusy1=false;
U64 winR0=rCur;
U32 winNR=U32(MinU(16u,U32(fullLim - winR0)));
__ubuf__ half *curOut=outH0;
vector_dup((__ubuf__ U32 *)(curOut),0u,U8(winNR * 4u),1,1,8,8);pipe_barrier(PIPE_V);
const U64 fullE0=fullRp ? U64(rpUb[U32(rCur)]): U64(rpGm[rCur]);
const U64 fullE1=fullRp ? U64(rpUb[U32(fullLim)]): U64(rpGm[fullLim]);
if(fullE1==fullE0){
while(winR0 < fullLim){
const U32 nr=U32(MinU(16u,U32(fullLim - winR0)));
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
copy_ubuf_to_gm(outH + winR0 * 512ULL,outH0,0,1,U16(nr * 32u),0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);
winR0+=U64(nr);
}
}else{
U64 curRow=rCur;
while(curRow < fullLim&&(fullRp ? U64(rpUb[U32(curRow + 1ULL)]): U64(rpGm[curRow + 1ULL]))<=fullE0){
++curRow;
if(curRow==winR0 + U64(winNR)){
if(outBuf==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);copy_ubuf_to_gm(outH + winR0 * 512ULL,outH0,0,1,U16(winNR * 32u),0,0);set_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);outBusy0=true;}
else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);copy_ubuf_to_gm(outH + winR0 * 512ULL,outH1,0,1,U16(winNR * 32u),0,0);set_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);outBusy1=true;}
outBuf^=1u;winR0=curRow;winNR=U32(MinU(16u,U32(fullLim - winR0)));
if(winNR > 0u){
if(outBuf==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);outBusy0=false;}curOut=outH0;}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);outBusy1=false;}curOut=outH1;}
vector_dup((__ubuf__ U32 *)(curOut),0u,U8(winNR * 4u),1,1,8,8);pipe_barrier(PIPE_V);
}
}
}
U64 curE=fullE0;
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
while(curE < fullE1){
if(curE < cvBase||curE>=cvBase + U64(cvLen)){
cvBase=curE & ~15ULL;cvLen=U32(MinU(2048u,U32(E - cvBase)));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(colW),(const __gm__ U8 *)(colGm)+ cvBase * 4ULL,0,1,cvLen * 4u,0,0,0,0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH),(const __gm__ U8 *)(valGm)+ cvBase * 2ULL,0,1,cvLen * 2u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vconv_f162f32(valF,valH,U8((cvLen + 63u)>>6u),1,1,8,4);pipe_barrier(PIPE_V);
wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
}
const U32 off=U32(curE - cvBase),endOff=U32(MinU(U32(fullE1 - cvBase),cvLen));
const U32 segE=endOff - off,nBat=(segE + 7u)>>3u,pre=MinU(3u,nBat);
for(U32 b=0u;b < pre;++b){
const U32 p=off +(b<<3u);
Gather8K512F16(mH0 + b * 4096u,colW + p,matH,MinU(8u,endOff - p));
SetM2VK512(b);
}
U32 v2mMask=0u;
#pragma clang loop unroll(disable)
for(U32 wi=0u;wi < nBat;++wi){
const U32 s=wi & 3u,p=off +(wi<<3u),cnt=MinU(8u,endOff - p);
const U64 wE0=cvBase + U64(p),wE1=wE0 + U64(cnt);
if(wi + pre < nBat){
const U32 ns=(wi + pre)& 3u,np=off +((wi + pre)<<3u);
if((v2mMask &(1u<<ns))!=0u){WaitV2MK512(ns);v2mMask^=(1u<<ns);}
Gather8K512F16(mH0 + ns * 4096u,colW + np,matH,MinU(8u,endOff - np));
SetM2VK512(ns);
}
const U32 vAl=p & ~7u,vSub=p & 7u;
vbrcb((__ubuf__ U32 *)(vBrc),(__ubuf__ U32 *)(valF + vAl),1,8,U8((vSub + cnt + 7u)>>3u));
WaitM2VK512(s);
ConvScale8K512(wF,mH0 + s * 4096u,vBrc + vSub * 8u,cnt);
SetV2MK512(s);v2mMask|=(1u<<s);
const U64 nxtRowEnd=(curRow < fullLim)?(fullRp ? U64(rpUb[U32(curRow + 1ULL)]): U64(rpGm[curRow + 1ULL])):(wE1 + 1ULL);
if(nxtRowEnd > wE1){
if(__builtin_expect(cnt==8u,1)){
vadd(wF + 0u*ST,wF + 0u*ST,wF + 1u*ST,8,1,1,1,8,8,8);
vadd(wF + 2u*ST,wF + 2u*ST,wF + 3u*ST,8,1,1,1,8,8,8);
vadd(wF + 4u*ST,wF + 4u*ST,wF + 5u*ST,8,1,1,1,8,8,8);
vadd(wF + 6u*ST,wF + 6u*ST,wF + 7u*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(wF + 0u*ST,wF + 0u*ST,wF + 2u*ST,8,1,1,1,8,8,8);
vadd(wF + 4u*ST,wF + 4u*ST,wF + 6u*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
vadd(wF + 0u*ST,wF + 0u*ST,wF + 4u*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}else{
U32 rem=cnt;
while(rem > 1u){U32 h=rem>>1u;for(U32 k=0u;k < h;++k)vadd(wF + k*ST,wF + k*ST,wF +(rem - h + k)*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);rem-=h;}
}
vadd(acc,acc,wF,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
}else{
U32 j0=0u;
while(j0 < cnt){
const U64 rEndE=(curRow < fullLim)?(fullRp ? U64(rpUb[U32(curRow + 1ULL)]): U64(rpGm[curRow + 1ULL])): wE1;
const U32 j1=(rEndE < wE1)? U32(rEndE - wE0): cnt;
const U32 seg=j1 - j0;
if(seg > 1u){
U32 rem=seg;
while(rem > 1u){U32 h=rem>>1u;for(U32 k=0u;k < h;++k)vadd(wF +(j0+k)*ST,wF +(j0+k)*ST,wF +(j0+rem-h+k)*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);rem-=h;}
}
if(seg > 0u){vadd(acc,acc,wF + j0*ST,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);}
j0=j1;
while(curRow < fullLim&&(fullRp ? U64(rpUb[U32(curRow + 1ULL)]): U64(rpGm[curRow + 1ULL]))==wE0 + U64(j0)){
const U64 rA=fullRp ? U64(rpUb[U32(curRow)]): U64(rpGm[curRow]);
if(wE0 + U64(j0)> rA){
vconv_f322f16r(curOut + U32(curRow - winR0)* 512u,acc,8,1,1,4,8);
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
}
++curRow;
if(curRow==winR0 + U64(winNR)){
if(outBuf==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);copy_ubuf_to_gm(outH + winR0 * 512ULL,outH0,0,1,U16(winNR * 32u),0,0);set_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);outBusy0=true;}
else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);copy_ubuf_to_gm(outH + winR0 * 512ULL,outH1,0,1,U16(winNR * 32u),0,0);set_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);outBusy1=true;}
outBuf^=1u;winR0=curRow;winNR=U32(MinU(16u,U32(fullLim - winR0)));
if(winNR > 0u){
if(outBuf==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);outBusy0=false;}curOut=outH0;}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);outBusy1=false;}curOut=outH1;}
vector_dup((__ubuf__ U32 *)(curOut),0u,U8(winNR * 4u),1,1,8,8);pipe_barrier(PIPE_V);
}
}
}
}
}
}
for(U32 s=0u;s < 4u;++s)if((v2mMask &(1u<<s))!=0u)WaitV2MK512(s);
curE+=U64(segE);
}
while(winR0 < fullLim){
if(outBuf==0u){set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);copy_ubuf_to_gm(outH + winR0 * 512ULL,outH0,0,1,U16(winNR * 32u),0,0);set_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);outBusy0=true;}
else{set_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID7);copy_ubuf_to_gm(outH + winR0 * 512ULL,outH1,0,1,U16(winNR * 32u),0,0);set_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);outBusy1=true;}
outBuf^=1u;winR0+=U64(winNR);winNR=U32(MinU(16u,U32(fullLim - winR0)));
if(winNR > 0u){
if(outBuf==0u){if(outBusy0){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);outBusy0=false;}curOut=outH0;}
else{if(outBusy1){wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);outBusy1=false;}curOut=outH1;}
vector_dup((__ubuf__ U32 *)(curOut),0u,U8(winNR * 4u),1,1,8,8);pipe_barrier(PIPE_V);
}
}
}
if(outBusy0)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID6);
if(outBusy1)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID7);
}
if(tailSplit){
const U64 ra=fullRp ? U64(rpUb[U32(fullLim)]): U64(rpGm[fullLim]);
vector_dup((__ubuf__ U32 *)(rightSav),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
AccumRange512F16(rightSav,mH0,wF,vBrc,colW,valH,valF,cvBase,cvLen,colGm,valGm,matH,ra,eHi,E);
hasRightPartial=true;rightPartialRow=fullLim;
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
if(hasRightPartial){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(metaUb),(const __gm__ U8 *)(spMetaGm),0,1,NC * 32u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID5);
for(U32 idx=core + 1u;idx < NC;++idx){
if(metaUb[idx * 4u + 1u]!=0ULL&&metaUb[idx * 4u]==rightPartialRow){
copy_gm_to_ubuf(accTmp,(__gm__ float *)(outH +(scrBeg + 2ULL * U64(idx))* 512ULL),0,1,64,0,0);
set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
vadd(rightSav,rightSav,accTmp,8,1,1,1,8,8,8);pipe_barrier(PIPE_V);
set_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID5);
}
}
vconv_f322f16r(outH0,rightSav,8,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outH + rightPartialRow * 512ULL,outH0,0,1,32,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
pipe_barrier(PIPE_ALL);
SyncAll<true>();
const U64 sr0=scrBeg +(U64(core)* U64(SCR_ROWS))/ U64(NC);
const U64 sr1=scrBeg +(U64(core + 1u)* U64(SCR_ROWS))/ U64(NC);
for(U64 r=sr0;r < sr1;++r){
const I64 a64=fullRp ? rpUb[U32(r)]: rpGm[r],b64=fullRp ? rpUb[U32(r + 1ULL)]: rpGm[r + 1ULL];
vector_dup((__ubuf__ U32 *)(acc),0u,8,1,1,8,8);pipe_barrier(PIPE_V);
if(b64 > a64)AccumRange512F16(acc,mH0,wF,vBrc,colW,valH,valF,cvBase,cvLen,colGm,valGm,matH,U64(a64),U64(b64),E);
vconv_f322f16r(outH0,acc,8,1,1,4,8);
set_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID4);
copy_ubuf_to_gm(outH + r * 512ULL,outH0,0,1,32,0,0);
set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
}
pipe_barrier(PIPE_ALL);
}
public:
static __aicore__ __attribute__((noinline))void RunDirect(
GM_ADDR rowptr,GM_ADDR col,GM_ADDR value,GM_ADDR mat,GM_ADDR out,GM_ADDR tiling){
const __gm__ U64 *tp=(const __gm__ U64 *)(tiling);
const U64 M=tp[0],N=tp[1],E=tp[2];
const U32 cid=U32(GetBlockIdx());
if(cid>=40u)return;
if(M>=80ULL&&((reinterpret_cast<U64>(mat)&31ULL)==0ULL)&&((reinterpret_cast<U64>(out)&31ULL)==0ULL)){
const __gm__ I64 *rpG=(const __gm__ I64 *)(rowptr);
__gm__ U64 *wsM=(__gm__ U64 *)((__gm__ half *)(out)+(M-2ULL)*512ULL);
__ubuf__ I64 *rpU=(__ubuf__ I64 *)(256ULL);
__ubuf__ U64 *mU=(__ubuf__ U64 *)(16640ULL);
const U32 r0=U32((U64(cid)*M)/40ULL),r1=U32((U64(cid+1u)*M)/40ULL);
const U32 nC=(r1>r0)?(r1-r0+1u):0u;
U64 bad=0ULL;
if(nC>0u&&nC<=2000u){
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rpU),(const __gm__ U8 *)(rpG+r0),0,1,nC*8u,0,0,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);
I64 prev=rpU[0];
if(prev<0||U64(prev)>E)bad=1ULL;
U32 i=1u;
#pragma clang loop unroll(disable)
for(;i+8u<=nC;i+=8u){
const I64 v0=rpU[i+0u],v1=rpU[i+1u],v2=rpU[i+2u],v3=rpU[i+3u];
const I64 v4=rpU[i+4u],v5=rpU[i+5u],v6=rpU[i+6u],v7=rpU[i+7u];
if(v0<prev||v1<v0||v2<v1||v3<v2||v4<v3||v5<v4||v6<v5||v7<v6||U64(v7)>E)bad=1ULL;
prev=v7;
}
for(;i<nC;++i){const I64 v=rpU[i];if(v<prev||U64(v)>E)bad=1ULL;prev=v;}
}else if(nC>2000u){bad=1ULL;}
mU[0]=bad;
set_flag(PIPE_S,PIPE_MTE3,EVENT_ID7);wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID7);
copy_ubuf_to_gm(wsM+cid*4u,mU,0,1,1,0,0);
pipe_barrier(PIPE_ALL);SyncAll<true>();
copy_gm_to_ubuf(mU,wsM,0,1,40,0,0);
set_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);
bool mono=true;
for(U32 c=0u;c<40u;++c)if(mU[c*4u]!=0ULL)mono=false;
pipe_barrier(PIPE_ALL);SyncAll<true>();
if(mono){
spmm_f16_widek::RunSpmmF16WideK(rowptr,col,value,mat,out,M,N,512ULL,E,40u);
return;
}
}
RunK512F16OnePass((const __gm__ I64 *)(rowptr),(const __gm__ U32 *)(col),(const __gm__ half *)(value),
(const __gm__ half *)(mat),(__gm__ half *)(out),cid,M,E);
}
};
class KernelSpmmK16F16 {
using U64 = uint64_t; using U32 = uint32_t; using U16 = uint16_t; using U8 = uint8_t;
using I64 = int64_t;  using I32 = int32_t;
static __aicore__ inline void Vnchw16H(__ubuf__ U64 *va64, U8 rep, U16 dstS, U16 srcS) {
vld_va_reg(VA0, va64 + 0u, L128); vld_va_reg(VA1, va64 + 0u, H128);
vld_va_reg(VA2, va64 + 4u, L128); vld_va_reg(VA3, va64 + 4u, H128);
scatter_vnchwconv_b16(VA0, VA2, rep, dstS, srcS);
}
static __aicore__ __attribute__((noinline)) void Vnchw16F(__ubuf__ U64 *va64, U8 rep, U16 dstS, U16 srcS) {
vld_va_reg(VA0, va64 + 0u,  L128); vld_va_reg(VA1, va64 + 0u,  H128);
vld_va_reg(VA2, va64 + 4u,  L128); vld_va_reg(VA3, va64 + 4u,  H128);
vld_va_reg(VA4, va64 + 8u,  L128); vld_va_reg(VA5, va64 + 8u,  H128);
vld_va_reg(VA6, va64 + 12u, L128); vld_va_reg(VA7, va64 + 12u, H128);
scatter_vnchwconv_b32(VA0, VA2, rep, dstS, srcS);
scatter_vnchwconv_b32(VA4, VA6, rep, dstS, srcS);
}
public:
static __aicore__ __attribute__((noinline)) void RunDirect(
GM_ADDR rowptr, GM_ADDR col, GM_ADDR value, GM_ADDR mat, GM_ADDR out, GM_ADDR tiling)
{
const __gm__ U64 *tp = (const __gm__ U64 *)(tiling);
const U32 M = U32(tp[0]), N = U32(tp[1]), E = U32(tp[2]);
const U32 core = U32(GetBlockIdx());
if (core >= 40u) return;
const __gm__ I64  *rpGm  = (const __gm__ I64  *)(rowptr);
const __gm__ U32  *colGm = (const __gm__ U32  *)(col);
const __gm__ half *valGm = (const __gm__ half *)(value);
const __gm__ half *matH  = (const __gm__ half *)(mat);
__gm__ half *outH = (__gm__ half *)(out);
__gm__ U8   *outB = (__gm__ U8   *)(outH);
const U32 totOutB = M * 32u;
__gm__ float *gmMeta = (__gm__ float *)(outB + U64(totOutB - 16384u));
__gm__ float *gmSwap = (__gm__ float *)(outB);
const U32 halfM = (M + 1u) >> 1u;
const U32 swapChunk = F16Help::MinU(halfM, (totOutB / (32u * 4u)) & ~7u);
const U32 half0E = F16Help::MinU(24576u, E);
const U32 half1E = (E > 24576u) ? (E - 24576u) : 0u;
{
const U32 r0M = core * 208u;
const U32 nrM = (r0M < N) ? F16Help::MinU(208u, N - r0M) : 0u;
const U32 nrMPad = (nrM + 15u) & ~15u;
if (nrM > 0u) {
__ubuf__ half *matInH = (__ubuf__ half *)(0ULL);
__ubuf__ half *matTrH = (__ubuf__ half *)(16384ULL);
__ubuf__ U16  *vaH    = (__ubuf__ U16  *)(32768ULL);
SetMaskNorm(); ResetMask();
if (nrM < nrMPad) {
vector_dup((__ubuf__ U32 *)(matInH), 0u, U8((nrMPad * 32u + 255u) >> 8u), 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
}
copy_gm_to_ubuf(matInH, matH + U64(r0M) * 16ULL, 0, 1, U16(nrM), 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
const U32 dB = 16384u >> 5u;
for (U32 r = 0u; r < 16u; ++r) vaH[16u + r] = U16(r);
for (U32 c = 0u; c < 16u; ++c) vaH[c]       = U16(dB + c * 13u);
set_flag(PIPE_S, PIPE_V, EVENT_ID4); wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
const U8 nB16 = U8(nrMPad >> 4u);
const U16 dS = (nB16 > 1u) ? 1u : 0u;
const U16 sS = (nB16 > 1u) ? 16u : 0u;
Vnchw16H((__ubuf__ U64 *)(vaH), nB16, dS, sS);
set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
const U16 bOut = U16(nB16);
copy_ubuf_to_gm(outH + U64(r0M), matTrH, 0, 16, bOut, U16(13u - U32(bOut)), U16(500u - U32(bOut)));
}
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
const bool active = (core < 32u);
if (active) {
const U32 myCol = core >> 1u, myHalf = core & 1u;
const U32 myE = (myHalf == 0u) ? half0E : half1E;
const U64 halfOff = (myHalf == 0u) ? 0ULL : 24576ULL;
__ubuf__ float *matCol  = (__ubuf__ float *)(256ULL);
__ubuf__ float *term    = (__ubuf__ float *)(32256ULL);
__ubuf__ float *eT1     = (__ubuf__ float *)(48896ULL);
__ubuf__ float *trBuf   = (__ubuf__ float *)(65536ULL);
__ubuf__ float *gT      = (__ubuf__ float *)(81920ULL);
__ubuf__ float *g0      = (__ubuf__ float *)(82432ULL);
__ubuf__ float *g1      = (__ubuf__ float *)(82688ULL);
__ubuf__ float *g2      = (__ubuf__ float *)(82944ULL);
__ubuf__ float *gQuad   = (__ubuf__ float *)(195328ULL);
__ubuf__ U32   *qIdx0   = (__ubuf__ U32   *)(83456ULL);
__ubuf__ U32   *qIdx1   = (__ubuf__ U32   *)(83712ULL);
__ubuf__ U32   *qIdx2   = (__ubuf__ U32   *)(83968ULL);
__ubuf__ U32   *qIdx3   = (__ubuf__ U32   *)(84224ULL);
__ubuf__ U16   *vaFwd   = (__ubuf__ U16   *)(84480ULL);
__ubuf__ U16   *vaBwd   = (__ubuf__ U16   *)(84992ULL);
__ubuf__ float *blkTot  = (__ubuf__ float *)(85504ULL);
__ubuf__ float *pLoc    = (__ubuf__ float *)(93440ULL);
__ubuf__ half  *matColH = (__ubuf__ half  *)(65536ULL);
copy_gm_to_ubuf(matColH, outH + U64(myCol) * 8000ULL, 0, 1, 500, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
for (U32 k = 0u; k < 64u; ++k) {
const U32 q = k & ~3u, r = k & 3u;
qIdx0[k] = ((r >= 1u) ? (q + 0u) : 64u) << 2u;
qIdx1[k] = ((r >= 2u) ? (q + 1u) : 64u) << 2u;
qIdx2[k] = ((r >= 3u) ? (q + 2u) : 64u) << 2u;
qIdx3[k] = ((k < 16u) ? (k * 4u + 3u) : 0u) << 2u;
}
gT[64] = 0.0f;
const U32 tB = 32256u >> 5u, trB = 65536u >> 5u, e1B = 48896u >> 5u, pB0 = 93440u >> 5u;
for (U32 st = 0u; st < 4u; ++st) {
__ubuf__ U16 *fA = vaFwd + st * 64u, *fB = fA + 32u, *bA = vaBwd + st * 64u, *bB = bA + 32u;
for (U32 n = 0u; n < 8u; ++n) {
const U32 fd = trB + n * 8u + st * 2u, bd = pB0 + (st * 16u + n) * 8u;
fA[2u * n] = U16(fd);        fA[2u * n + 1u] = U16(fd + 1u);
fB[2u * n] = U16(fd + 64u);  fB[2u * n + 1u] = U16(fd + 65u);
bA[2u * n] = U16(bd);        bA[2u * n + 1u] = U16(bd + 1u);
bB[2u * n] = U16(bd + 64u);  bB[2u * n + 1u] = U16(bd + 65u);
}
for (U32 r = 0u; r < 16u; ++r) {
const U32 fs = tB + (st * 16u + r) * 8u, bs = e1B + r * 8u + st * 2u;
fA[16u + r] = U16(fs); fB[16u + r] = U16(fs + 1u);
bA[16u + r] = U16(bs); bB[16u + r] = U16(bs + 1u);
}
}
set_flag(PIPE_S, PIPE_V, EVENT_ID3); wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
SetMaskNorm(); ResetMask();
vconv_f162f32(matCol, matColH, 125, 1, 1, 8, 4);
vector_dup(blkTot, 0.0f, 2, 1, 1, 8, 8);
vector_dup((myHalf == 0u) ? (pLoc + 24576u) : (__ubuf__ float *)(92928ULL), 0.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
__ubuf__ U64 *vf64 = (__ubuf__ U64 *)(vaFwd), *vb64 = (__ubuf__ U64 *)(vaBwd);
const U32 nBat = (myE + 4095u) >> 12u;
__ubuf__ half *valH0 = (__ubuf__ half *)(86528ULL);
__ubuf__ half *valH1 = (__ubuf__ half *)(trBuf + 2048u);
if (nBat > 0u) {
const U32 hc0 = F16Help::MinU(2048u, myE);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(term),  (const __gm__ U8 *)(colGm + halfOff), 0, 1, hc0 * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH0), (const __gm__ U8 *)(valGm + halfOff), 0, 1, hc0 * 2u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
#pragma clang loop unroll(disable)
for (U32 bat = 0u; bat < nBat; ++bat) {
const U32 bOff = bat * 4096u, bCnt = F16Help::MinU(4096u, myE - bOff);
const U32 nHh = (bCnt > 2048u) ? 2u : 1u;
if (nHh == 2u) {
const U32 hc1 = F16Help::MinU(2048u, myE - (bOff + 2048u));
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(eT1),   (const __gm__ U8 *)(colGm + halfOff + U64(bOff + 2048u)), 0, 1, hc1 * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH1), (const __gm__ U8 *)(valGm + halfOff + U64(bOff + 2048u)), 0, 1, hc1 * 2u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
}
for (U32 hh = 0u; hh < nHh; ++hh) {
const U32 hOff = bOff + hh * 2048u, hCnt = F16Help::MinU(2048u, myE - hOff);
const U32 hPad = (hCnt + 63u) & ~63u;
const U8 repH = U8(hPad >> 6u);
__ubuf__ U32   *colS = (hh == 0u) ? (__ubuf__ U32 *)(term) : (__ubuf__ U32 *)(eT1);
__ubuf__ float *valS = (hh == 0u) ? (term + 2048u) : (eT1 + 2048u);
__ubuf__ half  *valH = (hh == 0u) ? valH0 : valH1;
__ubuf__ float *tmpS = (hh == 0u) ? trBuf : (trBuf + 2048u);
__ubuf__ float *dstS = (hh == 0u) ? term  : (term + 2048u);
if (hh == 0u) wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); else wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
vconv_f162f32(valS, valH, repH, 1, 1, 8, 4); pipe_barrier(PIPE_V);
if (hCnt < 2048u) {
const U32 rem = hCnt & 63u, tB0 = hCnt & ~63u;
if (rem > 0u) {
set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
vector_dup(colS + tB0, 0u, 1, 1, 1, 8, 8);
vector_dup((__ubuf__ U32 *)(valS + tB0), 0u, 1, 1, 1, 8, 8);
ResetMask();
}
if (hPad < 2048u) {
const U8 zR = U8((2048u - hPad) >> 6u);
vector_dup(colS + hPad, 0u, zR, 1, 1, 8, 8);
vector_dup((__ubuf__ U32 *)(valS + hPad), 0u, zR, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
}
vshl(colS, colS, 2u, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather((__ubuf__ U32 *)(tmpS), colS, 256u, 8, 32); pipe_barrier(PIPE_V);
vmul(dstS, tmpS, valS, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
if (nHh == 1u) { vector_dup(term + 2048u, 0.0f, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
for (U32 st = 0u; st < 4u; ++st) Vnchw16F(vf64 + st * 16u, 4u, 128u, 2u);
if (bat + 1u < nBat) {
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
const U32 nOff = (bat + 1u) * 4096u, nhc = F16Help::MinU(2048u, myE - nOff);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(term),  (const __gm__ U8 *)(colGm + halfOff + U64(nOff)), 0, 1, nhc * 4u, 0, 0, 0, 0);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(valH0), (const __gm__ U8 *)(valGm + halfOff + U64(nOff)), 0, 1, nhc * 2u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
pipe_barrier(PIPE_V);
for (U32 k = 0u; k < 6u; ++k) {
const U32 d = 1u << k;
__ubuf__ float *src = ((k & 1u) != 0u) ? eT1 : trBuf;
__ubuf__ float *dst = ((k & 1u) != 0u) ? trBuf : eT1;
vadds(dst, src, 0.0f, U8(d), 1, 1, 8, 8);
vadd(dst + d * 64u, src + d * 64u, src, U8(64u - d), 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}
vadds(gT, trBuf + 63u * 64u, 0.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather((__ubuf__ U32 *)(g0), qIdx0, 81920u, 8, 1);
vgather((__ubuf__ U32 *)(g1), qIdx1, 81920u, 8, 1);
vgather((__ubuf__ U32 *)(g2), qIdx2, 81920u, 8, 1); pipe_barrier(PIPE_V);
vadd(gQuad, g0, g1, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(gQuad, gQuad, g2, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(g0, gQuad, gT, 1, 1, 1, 1, 8, 8, 8);
vadds(eT1, gQuad, 0.0f, 1, 1, 1, 8, 8);
vadd(eT1 + 64u, gQuad, trBuf, 63, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFULL);
vgather((__ubuf__ U32 *)(blkTot + bat * 16u), qIdx3, 82432u, 8, 1);
ResetMask();
const U32 nSt = (bCnt + 1023u) >> 10u;
for (U32 st = 0u; st < nSt; ++st) Vnchw16F(vb64 + st * 16u, 4u, 2u, 128u);
if (bat + 1u < nBat) {
pipe_barrier(PIPE_V);
set_vector_mask(0x0000FFFF0000FFFFULL, 0x0000FFFF0000FFFFULL);
vadds((__ubuf__ int16_t *)(vaBwd), (__ubuf__ int16_t *)(vaBwd), int16_t(512), 2, 1, 1, 8, 8);
ResetMask();
set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}
pipe_barrier(PIPE_V);
}
set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
if (myHalf == 1u && half1E > 0u) {
pLoc[half1E] = ((half1E & 255u) == 0u) ? 0.0f : blkTot[half1E >> 8u];
}
set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}
if (active) {
const U32 myHalf = core & 1u, peerHalf = myHalf ^ 1u;
__ubuf__ float *pRowPeer = (__ubuf__ float *)(288ULL);
__ubuf__ I64   *rp64B[2] = {(__ubuf__ I64 *)(41472ULL), (__ubuf__ I64 *)(43520ULL)};
__ubuf__ I32   *rpI32    = (__ubuf__ I32   *)(45568ULL);
__ubuf__ float *blkSave  = (__ubuf__ float *)(49920ULL);
__ubuf__ float *pRowMine = (__ubuf__ float *)(51200ULL);
__ubuf__ I32   *cLimI    = (__ubuf__ I32   *)(92672ULL);
__ubuf__ float *blkTot   = (__ubuf__ float *)(85504ULL);
__ubuf__ float *pLoc     = (__ubuf__ float *)(93440ULL);
SetMaskNorm(); ResetMask();
vadds(blkSave, blkTot, 0.0f, 2, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID2); wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
const I32 baseLim = (myHalf == 0u) ? 24576 : 0;
for (U32 k = 0u; k < 64u; ++k) cLimI[k] = baseLim + I32((k & 15u) * 8u);
set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
const U32 gBase = (myHalf == 0u) ? 93440u : 92928u;
for (U32 side = 0u; side < 2u; ++side) {
const U32 who = (side == 0u) ? peerHalf : myHalf;
const U32 r0S = who * halfM, nS = (who == 0u) ? halfM : (M - halfM);
__ubuf__ float *dstArr = (side == 0u) ? pRowPeer : pRowMine;
const U32 nIt = (nS + 255u) >> 8u;
bool v2m[2] = {false, false};
if (nIt > 0u) {
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rp64B[0]), (const __gm__ U8 *)(rpGm + r0S),
0, 1, F16Help::MinU(256u, nS) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
for (U32 it = 0u; it < nIt; ++it) {
const U32 cs = it & 1u, ns = cs ^ 1u, off = it << 8u, cnt = F16Help::MinU(256u, nS - off);
if (it + 1u < nIt) {
if (v2m[ns]) { wait_flag(PIPE_V, PIPE_MTE2, (ns == 0u) ? EVENT_ID0 : EVENT_ID1); v2m[ns] = false; }
const U32 nOff = (it + 1u) << 8u;
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rp64B[ns]), (const __gm__ U8 *)(rpGm + r0S + nOff),
0, 1, F16Help::MinU(256u, nS - nOff) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, (ns == 0u) ? EVENT_ID0 : EVENT_ID1);
}
wait_flag(PIPE_MTE2, PIPE_V, (cs == 0u) ? EVENT_ID0 : EVENT_ID1);
vreducev2((__ubuf__ U32 *)(rpI32), (__ubuf__ U32 *)(rp64B[cs]), (__ubuf__ U32 *)(rp64B[cs]), 8, 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE2, (cs == 0u) ? EVENT_ID0 : EVENT_ID1); v2m[cs] = true;
pipe_barrier(PIPE_V);
if (cnt < 256u) {
const U32 rem = cnt & 63u, tb = cnt & ~63u, pad = (cnt + 63u) & ~63u;
if (rem > 0u) { set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL)); vector_dup(rpI32 + tb, 0, 1, 1, 1, 8, 8); ResetMask(); }
if (pad < 256u) vector_dup(rpI32 + pad, 0, U8((256u - pad) >> 6u), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
if (myHalf == 1u) {
vadds(rpI32, rpI32, -24448, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vmax(rpI32, rpI32, cLimI, 4, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
} else {
vmin(rpI32, rpI32, cLimI, 4, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
}
vshl((__ubuf__ U32 *)(rpI32), (__ubuf__ U32 *)(rpI32), 2u, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather((__ubuf__ U32 *)(dstArr + off), (__ubuf__ U32 *)(rpI32), gBase, 8, 4); pipe_barrier(PIPE_V);
}
if (v2m[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
if (v2m[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}
const I32 rpMid = I32(rpGm[halfM]), rpEnd = I32(rpGm[M]);
const I32 loH = (myHalf == 0u) ? 0 : 24576, hiH = (myHalf == 0u) ? 24576 : I32(E + 1u);
blkSave[100] = (rpMid >= loH && rpMid < hiH) ? pLoc[rpMid - loH] : 0.0f;
blkSave[101] = (rpEnd >= loH && rpEnd < hiH) ? pLoc[rpEnd - loH] : 0.0f;
set_flag(PIPE_S, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
copy_ubuf_to_gm(gmMeta + U64(core) * 128ULL, blkSave, 0, 1, 16, 0, 0);
vadds((__ubuf__ float *)(40960ULL), blkSave, 0.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (active) {
copy_gm_to_ubuf((__ubuf__ float *)(41472ULL), gmMeta + U64(core ^ 1u) * 128ULL, 0, 1, 16, 0, 0);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
for (U32 off = 0u; off < halfM; off += swapChunk) {
const U32 cnt = F16Help::MinU(swapChunk, halfM - off);
if (active) {
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(gmSwap + U64(core) * U64(swapChunk)),
(__ubuf__ U8 *)((__ubuf__ float *)(288ULL) + off), 0, 1, cnt * 4u, 0, 0, 0, 0);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (active) {
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)((__ubuf__ float *)(288ULL) + off),
(const __gm__ U8 *)(gmSwap + U64(core ^ 1u) * U64(swapChunk)), 0, 1, cnt * 4u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
SetMaskNorm(); ResetMask();
const U32 fullR = cnt >> 6u, rem = cnt & 63u;
if (fullR > 0u) vadd((__ubuf__ float *)(288ULL) + off, (__ubuf__ float *)(288ULL) + off, (__ubuf__ float *)(51200ULL) + off, U8(fullR), 1, 1, 1, 8, 8, 8);
if (rem > 0u) {
set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
vadd((__ubuf__ float *)(288ULL) + off + fullR * 64u, (__ubuf__ float *)(288ULL) + off + fullR * 64u, (__ubuf__ float *)(51200ULL) + off + fullR * 64u, 1, 1, 1, 1, 8, 8, 8);
ResetMask();
}
pipe_barrier(PIPE_ALL);
}
if (off + swapChunk < halfM) SyncAll<true>();
}
if (active) {
const U32 myHalf = core & 1u, myR0 = myHalf * halfM, myRows = (myHalf == 0u) ? halfM : (M - halfM);
__ubuf__ float *pRowUb = (__ubuf__ float *)(288ULL);
__ubuf__ float *m0     = (__ubuf__ float *)((myHalf == 0u) ? 40960ULL : 41472ULL);
__ubuf__ float *m1     = (__ubuf__ float *)((myHalf == 0u) ? 41472ULL : 40960ULL);
__ubuf__ float *bPinH  = (__ubuf__ float *)(43008ULL);
__ubuf__ float *cZer   = (__ubuf__ float *)(46848ULL);
__ubuf__ U32   *mShN   = (__ubuf__ U32   *)(48640ULL);
__ubuf__ U8    *mAct   = (__ubuf__ U8    *)(49920ULL);
__ubuf__ U32   *saAct  = (__ubuf__ U32   *)(50688ULL);
__ubuf__ I32   *rpA    = (__ubuf__ I32   *)(51200ULL);
__ubuf__ I32   *rpB    = (__ubuf__ I32   *)(55552ULL);
__ubuf__ float *cA     = (__ubuf__ float *)(60416ULL);
__ubuf__ float *cB     = (__ubuf__ float *)(65024ULL);
__ubuf__ float *pB     = (__ubuf__ float *)(69632ULL);
__ubuf__ float *lB     = (__ubuf__ float *)(74240ULL);
__ubuf__ U32   *bOff   = (__ubuf__ U32   *)(78848ULL);
__ubuf__ float *oF     = (__ubuf__ float *)(83456ULL);
__ubuf__ I64   *rp64_0 = (__ubuf__ I64   *)(88064ULL);
__ubuf__ I64   *rp64_1 = (__ubuf__ I64   *)(96768ULL);
__ubuf__ half  *outCH  = (__ubuf__ half  *)(131072ULL);
SetMaskNorm(); ResetMask();
vector_dup(bPinH, 0.0f, 4, 1, 1, 8, 8);
vector_dup(cZer,  0.0f, 1, 1, 1, 8, 8);
vector_dup(mShN,  0xFFFFFFFFu, 2, 1, 1, 8, 8);
set_vector_mask(0ULL, 0xFULL); vector_dup(saAct, 49920u, 1, 1, 1, 8, 8);
ResetMask(); pipe_barrier(PIPE_V);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
mShN[0] = 0xFFFFFFFEu;
pRowUb[myRows] = (myHalf == 0u) ? (m0[100] + m1[100]) : (m0[101] + m1[101]);
__ubuf__ U32 *mS1 = (__ubuf__ U32 *)(106496ULL), *mS2 = mS1 + 64u, *mS4 = mS1 + 128u;
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
vector_dup(cA, 0.0f, 6, 1, 1, 8, 8); vector_dup(cB, 0.0f, 6, 1, 1, 8, 8);
vector_dup(mS1, 0xFFFFFFFFu, 3, 1, 1, 8, 8);
set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
mS1[0] = 0xFFFFFF80u; mS2[0] = 0xFFFFFFC0u; mS4[0] = 0xFFFFFFF0u;
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
__ubuf__ float *px0 = cA + 128u, *px1 = cB + 128u;
SetMaskCount();
set_vector_mask(0ULL, 96ULL);  vadds(px0, m0, 0.0f, 1, 1, 1, 8, 8);
set_vector_mask(0ULL, 100ULL); vadds(px0 + 96u, m1, 0.0f, 1, 1, 1, 8, 8);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, 263ULL); vreducev2((__ubuf__ U32 *)(pB), (__ubuf__ U32 *)(px0 - 8u), mS1, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V); vadd(px1, px0, pB, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, 262ULL); vreducev2((__ubuf__ U32 *)(pB), (__ubuf__ U32 *)(px1 - 8u), mS2, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V); vadd(px0, px1, pB, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, 260ULL); vreducev2((__ubuf__ U32 *)(pB), (__ubuf__ U32 *)(px0 - 8u), mS4, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V); vadd(px1, px0, pB, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(px0, px1, px1 - 8u,   4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(px1, px0, px0 - 16u,  4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(px0, px1, px1 - 32u,  4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(px1, px0, px0 - 64u,  4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(px0, px1, px1 - 128u, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, 263ULL); vreducev2((__ubuf__ U32 *)(bPinH), (__ubuf__ U32 *)(px0 - 8u), mS1, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V);
set_cmpmask(saAct);
const U32 nCh = (myRows + 1023u) >> 10u;
bool v2m3[2] = {false, false};
if (nCh > 0u) {
const U32 c0 = F16Help::MinU(1024u, myRows);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(rp64_0), (const __gm__ U8 *)(rpGm + myR0), 0, 1, (c0 + 1u) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}
for (U32 ci = 0u; ci < nCh; ++ci) {
const U32 rOff = ci << 10u, cnt = F16Help::MinU(1024u, myRows - rOff), cnt1 = cnt + 1u;
const U32 pad = (cnt + 63u) & ~63u;
const U8 rep = U8(pad >> 6u), rep1 = U8((cnt1 + 63u) >> 6u);
const U32 cs = ci & 1u, ns = cs ^ 1u;
const event_t evC = (cs == 0u) ? EVENT_ID0 : EVENT_ID1;
const event_t evN = (ns == 0u) ? EVENT_ID0 : EVENT_ID1;
if (ci + 1u < nCh) {
if (v2m3[ns]) { wait_flag(PIPE_V, PIPE_MTE2, evN); v2m3[ns] = false; }
const U32 nOff = (ci + 1u) << 10u, nc = F16Help::MinU(1024u, myRows - nOff);
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)((ns == 0u) ? rp64_0 : rp64_1),
(const __gm__ U8 *)(rpGm + myR0 + nOff), 0, 1, (nc + 1u) * 8u, 0, 0, 0, 0);
set_flag(PIPE_MTE2, PIPE_V, evN);
}
wait_flag(PIPE_MTE2, PIPE_V, evC);
__ubuf__ I64 *rp64 = (cs == 0u) ? rp64_0 : rp64_1;
vreducev2((__ubuf__ U32 *)(rpA), (__ubuf__ U32 *)(rp64), (__ubuf__ U32 *)(rp64), U8((cnt1 * 2u + 63u) >> 6u), 1, 1, 8, 0);
set_flag(PIPE_V, PIPE_MTE2, evC); v2m3[cs] = true;
pipe_barrier(PIPE_V);
const U32 rem1 = cnt1 & 63u;
if (rem1 > 0u) {
set_vector_mask(0ULL, ~((1ULL << rem1) - 1ULL));
vector_dup(rpA + (cnt1 & ~63u), 0, 1, 1, 1, 8, 8);
ResetMask(); pipe_barrier(PIPE_V);
}
vshr(bOff, (__ubuf__ U32 *)(rpA), 8u, rep1, 1, 1, 8, 8, false); pipe_barrier(PIPE_V);
vshl(bOff, bOff, 2u, rep1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vgather((__ubuf__ U32 *)(cA), bOff, 43008u, 8, rep1); pipe_barrier(PIPE_V);
SetMaskCount(); set_vector_mask(0ULL, U64(cnt1));
vreducev2((__ubuf__ U32 *)(rpB), (__ubuf__ U32 *)(rpA), mShN, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ U32 *)(cB),  (__ubuf__ U32 *)(cA),  mShN, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ U32 *)(pB),  (__ubuf__ U32 *)(pRowUb + rOff), mShN, 1, 1, 0, 8, 0);
SetMaskNorm(); ResetMask(); pipe_barrier(PIPE_V);
vsub(pB, pB, pRowUb + rOff, rep, 1, 1, 1, 8, 8, 8);
vsub(cB, cB, cA, rep, 1, 1, 1, 8, 8, 8);
vsub((__ubuf__ I32 *)(lB), rpB, rpA, rep, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
vadd(oF, cB, pB, rep, 1, 1, 1, 8, 8, 8);
vconv_s322f32(lB, (__ubuf__ I32 *)(lB), rep, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vcmpv_gt(mAct, lB, cZer, rep, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
vsel(oF, oF, cZer, rep, 1, 1, 1, 8, 8, 0, 2); pipe_barrier(PIPE_V);
vconv_f322f16r(outCH + rOff, oF, rep, 1, 1, 4, 8); pipe_barrier(PIPE_V);
}
if (v2m3[0]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
if (v2m3[1]) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (active) {
const U32 myCol = core >> 1u, myHalf = core & 1u, myR0 = myHalf * halfM, myRows = (myHalf == 0u) ? halfM : (M - halfM);
copy_ubuf_to_gm_align_b8((__gm__ U8 *)(outH + U64(myCol) * U64(M) + U64(myR0)), (__ubuf__ U8 *)(131072ULL), 0, 1, myRows * 2u, 0, 0, 0, 0);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
{
const U32 r0 = core * 512u;
const U32 nr = (r0 < M) ? F16Help::MinU(512u, M - r0) : 0u;
const U32 nrPad = (nr + 15u) & ~15u;
__ubuf__ half *inH   = (__ubuf__ half *)(0ULL);
__ubuf__ half *outRH = (__ubuf__ half *)(16384ULL);
__ubuf__ U16  *vaH   = (__ubuf__ U16  *)(32768ULL);
if (nr > 0u) {
if (((M | nr | r0) & 15u) == 0u && ((M - nr) >> 4u) < 65535u) {
copy_gm_to_ubuf(inH, outH + U64(r0), 0, 16, U16(nr >> 4u), U16((M - nr) >> 4u), U16(32u - (nr >> 4u)));
} else {
for (U32 c = 0u; c < 16u; ++c) {
copy_gm_to_ubuf_align_b8((__ubuf__ U8 *)(inH + c * 512u),
(const __gm__ U8 *)(outH + U64(c) * U64(M) + U64(r0)), 0, 1, nr * 2u, 0, 0, 0, 0);
}
}
set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const U32 dB = 16384u >> 5u;
for (U32 c = 0u; c < 16u; ++c) vaH[16u + c] = U16(c * 32u);
for (U32 r = 0u; r < 16u; ++r) vaH[r]       = U16(dB + r);
set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
const U8 nB16 = U8(nrPad >> 4u);
const U16 dS = (nB16 > 1u) ? 16u : 0u;
const U16 sS = (nB16 > 1u) ? 1u : 0u;
Vnchw16H((__ubuf__ U64 *)(vaH), nB16, dS, sS);
pipe_barrier(PIPE_ALL);
}
SyncAll<true>();
if (nr > 0u) {
copy_ubuf_to_gm(outH + U64(r0) * 16ULL, outRH, 0, 1, U16(nr), 0, 0);
pipe_barrier(PIPE_ALL);
}
}
}
};

#endif
#endif
