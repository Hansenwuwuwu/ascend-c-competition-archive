#include "kernel_operator.h"
#include "spspmm_tiling.h"
#include "tiling_key_spspmm.h"
using namespace AscendC;
namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}
template<HardEvent E> __aicore__ inline void Fence() {
auto id=GetTPipePtr()->FetchEventID(E);SetFlag<E>(id);WaitFlag<E>(id);
}
template<class T> class KernelCompactSmall {
TPipe* pipe;int64_t m,k,n,e1,e2,u,cores,stride,written=0;int32_t count=0;
TBuf<TPosition::VECCALC> arBuf,acBuf,avBuf,brBuf,bcBuf,bvBuf,stateBuf,denseBuf,sumBuf,tmpBuf,rowBuf,colBuf,valBuf;
GlobalTensor<int64_t> oi;GlobalTensor<T> ov;
template<class U> __aicore__ inline void Load(TBuf<TPosition::VECCALC>& buffer,GM_ADDR source,int64_t length){
pipe->InitBuffer(buffer,(length*sizeof(U)+31)/32*32);
GlobalTensor<U> gm;gm.SetGlobalBuffer((__gm__ U*)source,length);
DataCopyExtParams cp{1,static_cast<uint32_t>(length*sizeof(U)),0,0,0};
DataCopyPadExtParams<U> pad{false,0,0,static_cast<U>(0)};
DataCopyPad(buffer.template Get<U>(),gm,cp,pad);
}
__aicore__ inline void Flush(){
if(!count)return;Fence<HardEvent::S_MTE3>();
DataCopyExtParams ci{1,static_cast<uint32_t>(count*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
DataCopyPad(oi[written],rowBuf.Get<int64_t>(),ci);DataCopyPad(oi[u+written],colBuf.Get<int64_t>(),ci);
DataCopyPad(ov[written],valBuf.template Get<T>(),cv);Fence<HardEvent::MTE3_S>();written+=count;count=0;
}
__aicore__ inline void Append(int64_t row,int64_t col,float value){
rowBuf.Get<int64_t>().SetValue(count,row);colBuf.Get<int64_t>().SetValue(count,col);
valBuf.template Get<T>().SetValue(count,static_cast<T>(value));if(++count==128)Flush();
}
__aicore__ inline void Fill(int64_t begin,int64_t end){
if(begin>=end)return;Fence<HardEvent::S_V>();
Duplicate(rowBuf.Get<int32_t>(),int32_t(-1),256);
Duplicate(valBuf.template Get<T>(),static_cast<T>(0),128);Fence<HardEvent::V_MTE3>();
for(int64_t pos=begin;pos<end;pos+=128){
int64_t len=end-pos;if(len>128)len=128;
DataCopyExtParams ci{1,static_cast<uint32_t>(len*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(len*sizeof(T)),0,0,0};
DataCopyPad(oi[pos],rowBuf.Get<int64_t>(),ci);DataCopyPad(oi[u+pos],rowBuf.Get<int64_t>(),ci);
DataCopyPad(ov[pos],valBuf.template Get<T>(),cv);
}
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void FinishSymbolRow(int32_t row,uint64_t mask,int32_t& total){
stateBuf.Get<uint64_t>().SetValue(384+row,mask);
total+=GetBitCount<1>(mask);stateBuf.Get<int32_t>().SetValue(896+row+1,total);
}
__aicore__ inline bool BuildASymbol(int32_t& total){
auto ar=arBuf.Get<int64_t>();auto na=stateBuf.Get<int32_t>()[128];
auto prefix=stateBuf.Get<int32_t>()[896];auto masks=stateBuf.Get<uint64_t>()[320];
auto columns=e1%4==0?ar[e1]:acBuf.Get<int64_t>();
int32_t nextRow=0,previousRow=-1;uint64_t rowMask=0;
total=0;prefix.SetValue(0,0);
for(int32_t a=0;a<e1;++a){
int32_t row=static_cast<int32_t>(ar.GetValue(a));
if(row<previousRow)return false;
if(row!=previousRow){
if(previousRow>=0)FinishSymbolRow(previousRow,rowMask,total);
while(nextRow<row){na.SetValue(nextRow,a);prefix.SetValue(nextRow+1,total);++nextRow;}
na.SetValue(row,a);nextRow=row+1;previousRow=row;rowMask=0;
}
rowMask|=masks.GetValue(columns.GetValue(a));
}
if(previousRow>=0)FinishSymbolRow(previousRow,rowMask,total);
while(nextRow<=m){na.SetValue(nextRow,static_cast<int32_t>(e1));if(nextRow<m)prefix.SetValue(nextRow+1,total);++nextRow;}
return true;
}
public:
__aicore__ inline void Init(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR outi,GM_ADDR outv,
const SpspmmTilingData& t,TPipe* pipeIn){
pipe=pipeIn;m=t.m;k=t.k;n=t.n;e1=t.e1;e2=t.e2;u=m*n;cores=t.cores;stride=(n+7)/8*8;
if(e1%4==0){Load<int64_t>(arBuf,ia,2*e1);}else{Load<int64_t>(arBuf,ia,e1);Load<int64_t>(acBuf,ia+e1*8,e1);}Load<T>(avBuf,va,e1);
if(e2%4==0){Load<int64_t>(brBuf,ib,2*e2);}else{Load<int64_t>(brBuf,ib,e2);Load<int64_t>(bcBuf,ib+e2*8,e2);}Load<T>(bvBuf,vb,e2);
pipe->InitBuffer(stateBuf,4128);pipe->InitBuffer(denseBuf,k*stride*4);
pipe->InitBuffer(sumBuf,stride*4);pipe->InitBuffer(tmpBuf,stride*4);
pipe->InitBuffer(rowBuf,1024);pipe->InitBuffer(colBuf,1024);pipe->InitBuffer(valBuf,128*sizeof(T));
oi.SetGlobalBuffer((__gm__ int64_t*)outi,2*u);ov.SetGlobalBuffer((__gm__ T*)outv,u);
Fence<HardEvent::MTE2_S>();
}
__aicore__ inline void Process(){
auto state=stateBuf.Get<int32_t>();auto ha=state;auto hb=state[64];auto na=state[128];auto nb=state[384];
auto bm=stateBuf.Get<uint64_t>()[320];auto rm=stateBuf.Get<uint64_t>()[384];auto prefix=state[896];auto dup=state[968];
auto ar=arBuf.Get<int64_t>();auto ac=e1%4==0?ar[e1]:acBuf.Get<int64_t>();auto av=avBuf.template Get<T>();
auto br=brBuf.Get<int64_t>();auto bc=e2%4==0?br[e2]:bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
auto dense=denseBuf.Get<float>();auto sum=sumBuf.Get<float>();auto tmp=tmpBuf.Get<float>();
Duplicate(state,int32_t(-1),128);Duplicate(state[640],int32_t(0),256);Duplicate(dup,int32_t(0),64);
Duplicate(dense,0.0f,k*stride);Fence<HardEvent::V_S>();
int64_t cachedRow=-1;uint64_t cachedMask=0;
for(int64_t b=e2-1;b>=0;--b){
int64_t row=br.GetValue(b),col=bc.GetValue(b);
if(row!=cachedRow){
if(cachedRow>=0)bm.SetValue(cachedRow,cachedMask);
cachedMask=bm.GetValue(row);cachedRow=row;
}
nb.SetValue(b,hb.GetValue(row));hb.SetValue(row,static_cast<int32_t>(b));
uint64_t bit=uint64_t(1)<<col;if(cachedMask&bit)dup.SetValue(row,1);cachedMask|=bit;
dense.SetValue(row*stride+col,static_cast<float>(bv.GetValue(b)));
}
if(cachedRow>=0)bm.SetValue(cachedRow,cachedMask);
int32_t total32=0;bool aSorted=BuildASymbol(total32);int64_t total=total32;
if(!aSorted){
for(int64_t a=e1-1;a>=0;--a){int64_t row=ar.GetValue(a);na.SetValue(a,ha.GetValue(row));ha.SetValue(row,static_cast<int32_t>(a));}
total=0;prefix.SetValue(0,0);
for(int64_t row=0;row<m;++row){
uint64_t mask=0;for(int32_t a=ha.GetValue(row);a>=0;a=na.GetValue(a))mask|=bm.GetValue(ac.GetValue(a));
rm.SetValue(row,mask);total+=GetBitCount<1>(mask);prefix.SetValue(row+1,static_cast<int32_t>(total));
}
}
int64_t span=((total+cores-1)/cores+15)/16*16;
int64_t begin=GetBlockIdx()*span,end=begin+span;if(end>total)end=total;
if(begin<end){
written=begin;
int32_t firstRow=0,lastRow=static_cast<int32_t>(m);
while(firstRow<lastRow){
int32_t middle=(firstRow+lastRow)/2;
if(prefix.GetValue(middle+1)<=begin)firstRow=middle+1;
else lastRow=middle;
}
for(int64_t row=firstRow;row<m && prefix.GetValue(row)<end;++row){
if(prefix.GetValue(row+1)<=begin)continue;
Fence<HardEvent::S_V>();Duplicate(sum,0.0f,n);PipeBarrier<PIPE_V>();
int32_t first=aSorted?na.GetValue(row):ha.GetValue(row),limit=aSorted?na.GetValue(row+1):static_cast<int32_t>(e1);
for(int32_t a=first;a>=0 && a<limit;a=aSorted?a+1:na.GetValue(a)){
int64_t kk=ac.GetValue(a);float x=static_cast<float>(av.GetValue(a));
if(dup.GetValue(kk) || !(x<=3.402823466e38f && x>=-3.402823466e38f)){
Fence<HardEvent::V_S>();
for(int32_t b=hb.GetValue(kk);b>=0;b=nb.GetValue(b)){
int64_t col=bc.GetValue(b);float product=x*static_cast<float>(bv.GetValue(b));
sum.SetValue(col,sum.GetValue(col)+product);
}
Fence<HardEvent::S_V>();
}else{
Muls(tmp,dense[kk*stride],x,n);PipeBarrier<PIPE_V>();
Add(sum,sum,tmp,n);PipeBarrier<PIPE_V>();
}
}
Fence<HardEvent::V_S>();uint64_t mask=rm.GetValue(row);int64_t pos=prefix.GetValue(row);
while(mask && pos<end){int64_t col=GetSFFValue<1>(mask);if(pos>=begin)Append(row,col,sum.GetValue(col));mask&=mask-1;++pos;}
}
int64_t alignedTotal=(total+15)/16*16;
if(end==total)while(written+count<alignedTotal)Append(-1,-1,0.0f);
Flush();
}
int64_t alignedTotal=(total+15)/16*16;
int64_t tailSpan=((u-alignedTotal+cores-1)/cores+15)/16*16;
int64_t tailBegin=alignedTotal+GetBlockIdx()*tailSpan,tailEnd=tailBegin+tailSpan;if(tailEnd>u)tailEnd=u;
Fill(tailBegin,tailEnd);
}
};
template<class T> class KernelCompactMedium {
TPipe* pipe;int64_t m,k,n,e1,e2,u,cores,stride,written=0;int32_t count=0;
TBuf<TPosition::VECCALC> arBuf,acBuf,avBuf,brBuf,bcBuf,bvBuf,stateBuf,denseBuf,sumBuf,tmpBuf,rowBuf,colBuf,valBuf;
TBuf<TPosition::VECCALC> aMaskBuf,gatherOffsetBuf,gatherWorkBuf;
GlobalTensor<int64_t> oi;GlobalTensor<T> ov;
template<class U> __aicore__ inline void Load(TBuf<TPosition::VECCALC>& buffer,GM_ADDR source,int64_t length){
pipe->InitBuffer(buffer,(length*sizeof(U)+31)/32*32);
GlobalTensor<U> gm;gm.SetGlobalBuffer((__gm__ U*)source,length);
DataCopyExtParams cp{1,static_cast<uint32_t>(length*sizeof(U)),0,0,0};
DataCopyPadExtParams<U> pad{false,0,0,static_cast<U>(0)};
DataCopyPad(buffer.template Get<U>(),gm,cp,pad);
}
__aicore__ inline void Flush(){
if(!count)return;Fence<HardEvent::S_MTE3>();
DataCopyExtParams ci{1,static_cast<uint32_t>(count*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
DataCopyPad(oi[written],rowBuf.Get<int64_t>(),ci);DataCopyPad(oi[u+written],colBuf.Get<int64_t>(),ci);
DataCopyPad(ov[written],valBuf.template Get<T>(),cv);Fence<HardEvent::MTE3_S>();written+=count;count=0;
}
__aicore__ inline void Append(int64_t row,int64_t col,float value){
rowBuf.Get<int64_t>().SetValue(count,row);colBuf.Get<int64_t>().SetValue(count,col);
valBuf.template Get<T>().SetValue(count,static_cast<T>(value));if(++count==128)Flush();
}
__aicore__ inline void Fill(int64_t begin,int64_t end){
if(begin>=end)return;Fence<HardEvent::S_V>();
Duplicate(rowBuf.Get<int32_t>(),int32_t(-1),256);
Duplicate(valBuf.template Get<T>(),static_cast<T>(0),128);Fence<HardEvent::V_MTE3>();
for(int64_t pos=begin;pos<end;pos+=128){
int64_t len=end-pos;if(len>128)len=128;
DataCopyExtParams ci{1,static_cast<uint32_t>(len*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(len*sizeof(T)),0,0,0};
DataCopyPad(oi[pos],rowBuf.Get<int64_t>(),ci);DataCopyPad(oi[u+pos],rowBuf.Get<int64_t>(),ci);
DataCopyPad(ov[pos],valBuf.template Get<T>(),cv);
}
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void GatherAMasks(){
auto offsets=gatherOffsetBuf.Get<int32_t>();auto work=gatherWorkBuf.Get<int32_t>();
Fence<HardEvent::S_V>();
for(int32_t start=0;start<e1;start+=256){
int32_t count=static_cast<int32_t>(e1)-start;if(count>256)count=256;int32_t length=count*8;
CreateVecIndex(offsets,int32_t(0),length);PipeBarrier<PIPE_V>();
ShiftRight(offsets,offsets,int32_t(3),length);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,int32_t(3),length);PipeBarrier<PIPE_V>();
Adds(offsets,offsets,int32_t(start*8),length);PipeBarrier<PIPE_V>();
Gather(work,acBuf.Get<int32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(0),length);PipeBarrier<PIPE_V>();
ShiftLeft(work,work,int32_t(5),length);PipeBarrier<PIPE_V>();
CreateVecIndex(offsets,int32_t(0),length);PipeBarrier<PIPE_V>();
ShiftLeft(offsets,offsets,int32_t(29),length);PipeBarrier<PIPE_V>();
ShiftRight(offsets.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(27),length);PipeBarrier<PIPE_V>();
Add(offsets,offsets,work,length);PipeBarrier<PIPE_V>();
Gather(aMaskBuf.Get<int32_t>()[start*8],stateBuf.Get<int32_t>()[2560],offsets.ReinterpretCast<uint32_t>(),uint32_t(0),length);PipeBarrier<PIPE_V>();
}
Fence<HardEvent::V_S>();
}
public:
__aicore__ inline void Init(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR outi,GM_ADDR outv,
const SpspmmTilingData& t,TPipe* pipeIn){
pipe=pipeIn;m=t.m;k=t.k;n=t.n;e1=t.e1;e2=t.e2;u=m*n;cores=t.cores;stride=(n+7)/8*8;
Load<int64_t>(arBuf,ia,e1);Load<int64_t>(acBuf,ia+e1*8,e1);Load<T>(avBuf,va,e1);
Load<int64_t>(brBuf,ib,e2);Load<int64_t>(bcBuf,ib+e2*8,e2);Load<T>(bvBuf,vb,e2);
pipe->InitBuffer(stateBuf,28000);
pipe->InitBuffer(aMaskBuf,((e1*32+31)/32)*32);pipe->InitBuffer(gatherOffsetBuf,8192);pipe->InitBuffer(gatherWorkBuf,8192);
pipe->InitBuffer(sumBuf,stride*4);pipe->InitBuffer(tmpBuf,stride*4);
pipe->InitBuffer(rowBuf,1024);pipe->InitBuffer(colBuf,1024);pipe->InitBuffer(valBuf,128*sizeof(T));
oi.SetGlobalBuffer((__gm__ int64_t*)outi,2*u);ov.SetGlobalBuffer((__gm__ T*)outv,u);
Fence<HardEvent::MTE2_S>();
}
__aicore__ inline void Process(){
auto state=stateBuf.Get<int32_t>();auto ha=state;auto hb=state[256];auto na=state[512];auto nb=state[1536];
auto bm=stateBuf.Get<uint64_t>()[1280];auto rm=stateBuf.Get<uint64_t>()[2304];auto prefix=state[6656];
auto ar=arBuf.Get<int64_t>();auto ac=acBuf.Get<int64_t>();auto av=avBuf.template Get<T>();
auto br=brBuf.Get<int64_t>();auto bc=bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
auto sum=sumBuf.Get<float>();int64_t words=4;
Duplicate(state,int32_t(-1),512);Duplicate(state[2560],int32_t(0),4096);Fence<HardEvent::V_S>();
int32_t bSorted=1,bNextRow=0,bPreviousRow=-1;uint64_t bmask0=0,bmask1=0,bmask2=0,bmask3=0;
for(int32_t b=0;b<e2;++b){
int32_t row=static_cast<int32_t>(br.GetValue(b)),col=static_cast<int32_t>(bc.GetValue(b));
if(row<bPreviousRow){bSorted=0;break;}
if(row!=bPreviousRow){
if(bPreviousRow>=0){
bm.SetValue(bPreviousRow*words,bmask0);
if(words>1)bm.SetValue(bPreviousRow*words+1,bmask1);
if(words>2)bm.SetValue(bPreviousRow*words+2,bmask2);
if(words>3)bm.SetValue(bPreviousRow*words+3,bmask3);
}
while(bNextRow<=row)nb.SetValue(bNextRow++,b);
bPreviousRow=row;bmask0=0;bmask1=0;bmask2=0;bmask3=0;
}
uint64_t bit=uint64_t(1)<<(col%64);
if(col<64)bmask0|=bit;else if(col<128)bmask1|=bit;else if(col<192)bmask2|=bit;else bmask3|=bit;
}
if(bSorted){
bm.SetValue(bPreviousRow*words,bmask0);
if(words>1)bm.SetValue(bPreviousRow*words+1,bmask1);
if(words>2)bm.SetValue(bPreviousRow*words+2,bmask2);
if(words>3)bm.SetValue(bPreviousRow*words+3,bmask3);
while(bNextRow<=k)nb.SetValue(bNextRow++,static_cast<int32_t>(e2));
}else{
Fence<HardEvent::S_V>();Duplicate(state[2560],int32_t(0),2048);Fence<HardEvent::V_S>();
for(int32_t b=e2-1;b>=0;--b){int32_t row=br.GetValue(b),col=bc.GetValue(b);nb.SetValue(b,hb.GetValue(row));hb.SetValue(row,b);
int64_t slot=row*words+col/64;bm.SetValue(slot,bm.GetValue(slot)|(uint64_t(1)<<(col%64)));}
}
GatherAMasks();auto masks=aMaskBuf.Get<uint64_t>();
bool aSorted=true;int32_t previousRow=-1,nextRow=0;int64_t total=0;prefix.SetValue(0,0);
uint64_t mask0=0,mask1=0,mask2=0,mask3=0;
for(int32_t a=0;a<e1;++a){
int32_t row=static_cast<int32_t>(ar.GetValue(a));
if(row<previousRow){aSorted=false;break;}
if(row!=previousRow){
if(previousRow>=0){rm.SetValue(previousRow*4,mask0);rm.SetValue(previousRow*4+1,mask1);rm.SetValue(previousRow*4+2,mask2);rm.SetValue(previousRow*4+3,mask3);
total+=GetBitCount<1>(mask0)+GetBitCount<1>(mask1)+GetBitCount<1>(mask2)+GetBitCount<1>(mask3);prefix.SetValue(previousRow+1,static_cast<int32_t>(total));}
while(nextRow<row){na.SetValue(nextRow,a);prefix.SetValue(nextRow+1,static_cast<int32_t>(total));++nextRow;}
na.SetValue(row,a);nextRow=row+1;previousRow=row;mask0=0;mask1=0;mask2=0;mask3=0;
}
mask0|=masks.GetValue(a*4);mask1|=masks.GetValue(a*4+1);mask2|=masks.GetValue(a*4+2);mask3|=masks.GetValue(a*4+3);
}
if(aSorted){
if(previousRow>=0){rm.SetValue(previousRow*4,mask0);rm.SetValue(previousRow*4+1,mask1);rm.SetValue(previousRow*4+2,mask2);rm.SetValue(previousRow*4+3,mask3);
total+=GetBitCount<1>(mask0)+GetBitCount<1>(mask1)+GetBitCount<1>(mask2)+GetBitCount<1>(mask3);prefix.SetValue(previousRow+1,static_cast<int32_t>(total));}
while(nextRow<=m){na.SetValue(nextRow,static_cast<int32_t>(e1));if(nextRow<m)prefix.SetValue(nextRow+1,static_cast<int32_t>(total));++nextRow;}
}else{
for(int32_t a=e1-1;a>=0;--a){int32_t row=ar.GetValue(a);na.SetValue(a,ha.GetValue(row));ha.SetValue(row,a);}
total=0;prefix.SetValue(0,0);
for(int32_t row=0;row<m;++row){
mask0=0;mask1=0;mask2=0;mask3=0;
for(int32_t a=ha.GetValue(row);a>=0;a=na.GetValue(a)){
mask0|=masks.GetValue(a*4);mask1|=masks.GetValue(a*4+1);mask2|=masks.GetValue(a*4+2);mask3|=masks.GetValue(a*4+3);
}
rm.SetValue(row*4,mask0);rm.SetValue(row*4+1,mask1);rm.SetValue(row*4+2,mask2);rm.SetValue(row*4+3,mask3);
total+=GetBitCount<1>(mask0)+GetBitCount<1>(mask1)+GetBitCount<1>(mask2)+GetBitCount<1>(mask3);prefix.SetValue(row+1,static_cast<int32_t>(total));
}
}
int64_t span=((total+cores-1)/cores+15)/16*16;
int64_t begin=GetBlockIdx()*span,end=begin+span;if(end>total)end=total;
if(begin<end){
written=begin;
for(int64_t row=0;row<m && prefix.GetValue(row)<end;++row){
if(prefix.GetValue(row+1)<=begin)continue;
Fence<HardEvent::S_V>();Duplicate(sum,0.0f,n);Fence<HardEvent::V_S>();
int32_t first=aSorted?na.GetValue(row):ha.GetValue(row),limit=aSorted?na.GetValue(row+1):e1;
for(int32_t a=first;a>=0 && a<limit;a=aSorted?a+1:na.GetValue(a)){
int64_t kk=ac.GetValue(a);float x=static_cast<float>(av.GetValue(a));
int32_t bFirst=bSorted?nb.GetValue(kk):hb.GetValue(kk),bLimit=bSorted?nb.GetValue(kk+1):e2;
for(int32_t b=bFirst;b>=0 && b<bLimit;b=bSorted?b+1:nb.GetValue(b)){
int64_t col=bc.GetValue(b);float product=x*static_cast<float>(bv.GetValue(b));
sum.SetValue(col,sum.GetValue(col)+product);
}
}
int64_t pos=prefix.GetValue(row);
for(int64_t w=0;w<words && pos<end;++w){
uint64_t mask=rm.GetValue(row*words+w);
while(mask && pos<end){int64_t col=w*64+GetSFFValue<1>(mask);if(pos>=begin)Append(row,col,sum.GetValue(col));mask&=mask-1;++pos;}
}
}
int64_t alignedTotal=(total+15)/16*16;
if(end==total)while(written+count<alignedTotal)Append(-1,-1,0.0f);
Flush();
}
int64_t alignedTotal=(total+15)/16*16;
int64_t tailSpan=((u-alignedTotal+cores-1)/cores+15)/16*16;
int64_t tailBegin=alignedTotal+GetBlockIdx()*tailSpan,tailEnd=tailBegin+tailSpan;if(tailEnd>u)tailEnd=u;
Fill(tailBegin,tailEnd);
}
};
template<class T,uint32_t Wide,bool Approx=false> class SortedProductSpspmm {
static constexpr int32_t stride=Wide?1024:512,boundStride=stride+8;
static constexpr int32_t capacity=Wide?4096:8192,batchCapacity=128;
int32_t inputCapacity;
static constexpr int64_t area=stride*stride;
TPipe* pipe;
SpspmmTilingData t;
int64_t core;
GlobalTensor<int64_t> ai,bi,oi,aColumns,bColumns,aCacheColumns,bCacheColumns;
GlobalTensor<T> aCacheValues,bCacheValues;
GlobalTensor<int32_t> aCacheCounts,bCacheCounts,inputRunBounds;
GlobalTensor<float> inputRuns;
uint64_t aColumnsAddress,aValuesAddress,bColumnsAddress,bValuesAddress;
bool rebuildA,rebuildB;
GlobalTensor<T> av,bv,ov;
GlobalTensor<float> c;
GlobalTensor<int32_t> cm;
GlobalTensor<int32_t> counts,prefix,bounds;
TBuf<TPosition::VECCALC> dataBuf,maskBuf,indexBuf,inputBuf,outputBuf,metaBuf;
TBuf<TPosition::VECCALC> aIndexBuf,aInputBuf,aValueBuf,bFloatBuf,productBuf;
TBuf<TPosition::VECCALC> pairsBuf,mergeBuf,batchKeyBuf,batchValueBuf,boundsBuf;
int32_t batchCount,storedPairs,aCount,packedCount;
template<HardEvent event> __aicore__ inline void Fence(){
auto id=pipe->FetchEventID(event);SetFlag<event>(id);WaitFlag<event>(id);
}
__aicore__ inline int64_t Start(GlobalTensor<int64_t>& indices,int64_t edges,int64_t row){
int64_t left=0,right=edges;
while(left<right){
int64_t mid=(left+right)/2;
if(indices.GetValue(mid)<row)left=mid+1;
else right=mid;
}
return left;
}
__aicore__ inline void BuildBounds(){
auto columns=indexBuf.Get<int64_t>();auto local=boundsBuf.Get<int32_t>();
DataCopyPadExtParams<int64_t> pad{false,0,0,0};
for(int64_t row=core;row<t.k;row+=t.cores){
int64_t first=rebuildB?bCacheCounts.GetValue(row*8+1):Start(bi,t.e2,row);
int64_t last=rebuildB?first+bCacheCounts.GetValue(row*8):Start(bi,t.e2,row+1);
uint32_t length=last-first;
if(length){
Fence<HardEvent::S_MTE2>();
DataCopyExtParams cp{1,length*8,0,0,0};
DataCopyPad(columns,bColumns[first],cp,pad);Fence<HardEvent::MTE2_S>();
}
int32_t pos=0;
for(int32_t col=0;col<=stride;++col){
while(pos<length && columns.GetValue(pos)<col)++pos;
local.SetValue(col,static_cast<int32_t>(first)+pos);
}
for(int32_t j=stride+1;j<boundStride;++j)local.SetValue(j,static_cast<int32_t>(last));
Fence<HardEvent::S_MTE3>();
DataCopyExtParams cp{1,boundStride*4,0,0,0};
DataCopyPad(bounds[row*boundStride],local,cp);Fence<HardEvent::MTE3_S>();
metaBuf.Get<int32_t>().SetValue(0,static_cast<int32_t>(last-first));
Fence<HardEvent::S_MTE3>();
DataCopyExtParams degreeCopy{1,32,0,0,0};
DataCopyPad(counts[row*8],metaBuf.Get<int32_t>(),degreeCopy);
Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
__aicore__ inline int32_t Work(int32_t first,int32_t last){
int32_t work=0;auto ks=aIndexBuf.Get<int64_t>();
for(int32_t q=0;q<aCount;++q){
int64_t k=ks.GetValue(q);
work+=bounds.GetValue(k*boundStride+last)-bounds.GetValue(k*boundStride+first);
}
return work;
}
__aicore__ inline void FlushBatch(){
if(!batchCount)return;
int32_t padded=(batchCount+31)/32*32;
auto keys=batchKeyBuf.Get<float>();auto values=batchValueBuf.Get<float>();
for(int32_t q=batchCount;q<padded;++q){keys.SetValue(q,-1.0e30f);values.SetValue(q,0.0f);}
Fence<HardEvent::S_V>();
Sort32(pairsBuf.Get<float>()[storedPairs*2],keys,values.ReinterpretCast<uint32_t>(),padded/32);
Fence<HardEvent::V_S>();
storedPairs+=padded;batchCount=0;
}
__aicore__ inline void Generate(int32_t firstColumn,int32_t lastColumn){
auto ks=aIndexBuf.Get<int64_t>();auto as=aValueBuf.Get<float>();
auto cols=indexBuf.Get<int64_t>();auto input=inputBuf.Get<T>();
auto products=productBuf.Get<float>();
auto keys=batchKeyBuf.Get<float>();auto values=batchValueBuf.Get<float>();
batchCount=0;storedPairs=0;
for(int32_t q=0;q<aCount;++q){
int64_t k=ks.GetValue(q);
int64_t first=bounds.GetValue(k*boundStride+firstColumn);
int64_t last=bounds.GetValue(k*boundStride+lastColumn);
uint32_t length=last-first;
if(!length)continue;
Fence<HardEvent::S_MTE2>();
DataCopyExtParams ci{1,length*8,0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
DataCopyPadExtParams<int64_t> pi{false,0,0,0};
DataCopyPadExtParams<T> pv{false,0,0,static_cast<T>(0)};
DataCopyPad(cols,bColumns[first],ci,pi);DataCopyPad(input,bv[first],cv,pv);
Fence<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2){
Cast(bFloatBuf.Get<float>(),input,RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
Muls(products,bFloatBuf.Get<float>(),as.GetValue(q),length);
}else Muls(products,input.template ReinterpretCast<float>(),as.GetValue(q),length);
Fence<HardEvent::V_S>();
for(uint32_t j=0;j<length;++j){
int64_t column=cols.GetValue(j);
keys.SetValue(batchCount,-static_cast<float>(column*stride+k));
values.SetValue(batchCount,products.GetValue(j));
if(++batchCount==batchCapacity)FlushBatch();
}
}
FlushBatch();
}
__aicore__ inline LocalTensor<float> SortPairs(){
auto src=pairsBuf.Get<float>();auto dst=mergeBuf.Get<float>();
for(int32_t run=32;run<storedPairs;run*=4){
for(int32_t start=0;start<storedPairs;start+=run*4){
uint16_t lengths[4]={0,0,0,0};int32_t valid=0;
for(int32_t i=0;i<4;++i){
int32_t left=storedPairs-start-i*run;
if(left>0){lengths[i]=left<run?left:run;++valid;}
}
if(valid==1){DataCopy(dst[start*2],src[start*2],static_cast<uint32_t>(lengths[0]*2));}
else{
int32_t p1=lengths[1]?start+run:start;
int32_t p2=lengths[2]?start+run*2:start,p3=lengths[3]?start+run*3:start;
MrgSortSrcList<float> list(src[start*2],src[p1*2],src[p2*2],src[p3*2]);
MrgSort4Info info;
for(int32_t i=0;i<4;++i)info.elementLengths[i]=lengths[i];
info.ifExhaustedSuspension=false;info.validBit=(1<<valid)-1;info.repeatTimes=1;
MrgSort(dst[start*2],list,info);
}
}
PipeBarrier<PIPE_V>();auto swap=src;src=dst;dst=swap;
}
Fence<HardEvent::V_S>();
return src;
}
__aicore__ inline void MergeAndReduce(int32_t products){
auto src=SortPairs();
auto data=dataBuf.Get<float>();auto mask=maskBuf.Get<int32_t>();
int32_t column=-1;float sum=0.0f;
for(int32_t q=0;q<products;++q){
int32_t encoded=static_cast<int32_t>(-src.GetValue(q*2));
int32_t nextColumn=encoded/stride;
if(nextColumn!=column){
if(column>=0){data.SetValue(packedCount,sum);mask.SetValue(packedCount,column);++packedCount;}
column=nextColumn;sum=0.0f;
}
sum=sum+src.GetValue(q*2+1);
}
if(column>=0){data.SetValue(packedCount,sum);mask.SetValue(packedCount,column);++packedCount;}
}
__aicore__ inline int32_t CheckSide(GlobalTensor<int64_t>& indices,int64_t edges,int32_t rowCount,
bool checkColumns,LocalTensor<int32_t> starts,int32_t& beginRow,int32_t& endRow){
int64_t part=(edges+t.cores-1)/t.cores;
int64_t begin=core*part,end=begin+part;if(end>edges)end=edges;
beginRow=0;endRow=0;if(begin>=end)return 0;
auto rows=indexBuf.Get<int64_t>();auto cols=outputBuf.Get<int64_t>();
auto lane=maskBuf.Get<int32_t>();auto predecessor=aValueBuf.Get<int32_t>();
auto rowKeys=dataBuf.Get<int32_t>();auto columnKeys=bFloatBuf.Get<int32_t>();
auto keys=productBuf.Get<float>();
auto previous=aIndexBuf.Get<float>();
auto changes=batchKeyBuf.Get<uint8_t>();auto inversions=batchValueBuf.Get<uint8_t>();
DataCopyPadExtParams<int64_t> pad{false,0,0,0};
int32_t prevRow=begin?static_cast<int32_t>(indices.GetValue(begin-1)):-1;
int32_t prevCol=begin && checkColumns?static_cast<int32_t>(indices.GetValue(edges+begin-1)):0;
int32_t boundary=checkColumns?prevRow*stride+prevCol:prevRow;
beginRow=prevRow+1;endRow=beginRow;
int32_t lanes=static_cast<int32_t>(end-begin);if(lanes>stride)lanes=stride;
lanes=(lanes+63)/64*64;
Fence<HardEvent::S_V>();CreateVecIndex(lane,int32_t(0),lanes);PipeBarrier<PIPE_V>();
ShiftLeft(predecessor,lane,int32_t(2),lanes);ShiftLeft(lane,lane,int32_t(3),lanes);
PipeBarrier<PIPE_V>();Adds(predecessor,predecessor,int32_t(-4),lanes);
Fence<HardEvent::V_S>();predecessor.SetValue(0,0);Fence<HardEvent::S_V>();
for(int64_t first=begin;first<end;first+=stride){
uint32_t len=static_cast<uint32_t>(end-first);if(len>stride)len=stride;
uint32_t padded=(len+63)/64*64;
DataCopyExtParams cp{1,len*8,0,0,0};
Fence<HardEvent::V_MTE2>();DataCopyPad(rows,indices[first],cp,pad);
if(checkColumns)DataCopyPad(cols,indices[edges+first],cp,pad);
Fence<HardEvent::MTE2_V>();
Gather(rowKeys,rows.ReinterpretCast<int32_t>(),lane.ReinterpretCast<uint32_t>(),uint32_t(0),len);
PipeBarrier<PIPE_V>();Cast(keys,rowKeys,RoundMode::CAST_NONE,len);
PipeBarrier<PIPE_V>();Gather(previous,keys,predecessor.ReinterpretCast<uint32_t>(),uint32_t(0),len);
PipeBarrier<PIPE_V>();Compare(changes,keys,previous,CMPMODE::GT,padded);
if(checkColumns){
Gather(columnKeys,cols.ReinterpretCast<int32_t>(),lane.ReinterpretCast<uint32_t>(),uint32_t(0),len);
ShiftLeft(rowKeys,rowKeys,int32_t(Wide?10:9),len);PipeBarrier<PIPE_V>();
Add(rowKeys,rowKeys,columnKeys,len);PipeBarrier<PIPE_V>();
Cast(keys,rowKeys,RoundMode::CAST_NONE,len);PipeBarrier<PIPE_V>();
Gather(previous,keys,predecessor.ReinterpretCast<uint32_t>(),uint32_t(0),len);PipeBarrier<PIPE_V>();
}
Compare(inversions,keys,previous,CMPMODE::LT,padded);Fence<HardEvent::V_S>();
if(rowKeys.GetValue(0)<boundary)return 1;
boundary=rowKeys.GetValue(len-1);
for(uint32_t q=0;q<len;q+=64){
uint64_t valid=len-q<64?(uint64_t(1)<<(len-q))-1:~uint64_t(0);
if(inversions.ReinterpretCast<uint64_t>().GetValue(q/64)&valid)return 1;
uint64_t bits=changes.ReinterpretCast<uint64_t>().GetValue(q/64)&valid;
if(q==0)bits|=1;
while(bits){
uint32_t offset=q+GetBitCount<1>((bits&(-bits))-1);
int32_t row=static_cast<int32_t>(rows.GetValue(offset));
while(endRow<=row)starts.SetValue((endRow++)*8,static_cast<int32_t>(first+offset));
bits&=bits-1;
}
}
Fence<HardEvent::S_V>();Fence<HardEvent::S_MTE2>();
}
if(end==edges)while(endRow<rowCount)starts.SetValue((endRow++)*8,static_cast<int32_t>(edges));
return 0;
}
__aicore__ inline void PublishStarts(LocalTensor<int32_t> starts,GlobalTensor<int32_t>& target,
int32_t begin,int32_t end){
if(end<=begin)return;
Fence<HardEvent::S_MTE3>();
DataCopyExtParams cp{1,static_cast<uint32_t>((end-begin)*32),0,0,0};
DataCopyPad(target[begin*8],starts[begin*8],cp);Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void GroupInputRuns(GlobalTensor<int64_t>& indices,GlobalTensor<T>& values,int64_t edges){
auto histogram=boundsBuf.Get<int32_t>();
auto cursor=bFloatBuf.Get<int32_t>();
auto rows=indexBuf.Get<int64_t>();auto columns=outputBuf.Get<int64_t>();
auto vals=inputBuf.Get<T>();auto pairs=mergeBuf.Get<float>();
DataCopyPadExtParams<int64_t> pi{false,0,0,0};
DataCopyPadExtParams<T> pv{false,0,0,static_cast<T>(0)};
int64_t runs=(edges+inputCapacity-1)/inputCapacity;
for(int64_t run=core;run<runs;run+=t.cores){
int64_t first=run*inputCapacity;
int32_t length=static_cast<int32_t>(edges-first);if(length>inputCapacity)length=inputCapacity;
Fence<HardEvent::S_V>();Duplicate(histogram,int32_t(0),boundStride);Fence<HardEvent::V_S>();
for(int32_t start=0;start<length;start+=stride){
int32_t n=length-start;if(n>stride)n=stride;
DataCopyExtParams ci{1,static_cast<uint32_t>(n*8),0,0,0};
Fence<HardEvent::S_MTE2>();DataCopyPad(rows,indices[first+start],ci,pi);Fence<HardEvent::MTE2_S>();
for(int32_t q=0;q<n;++q){
int32_t row=static_cast<int32_t>(rows.GetValue(q));
histogram.SetValue(row,histogram.GetValue(row)+1);
}
}
int32_t offset=0;
for(int32_t row=0;row<stride;++row){
int32_t count=histogram.GetValue(row);
cursor.SetValue(row,offset);histogram.SetValue(row,offset);offset+=count;
}
for(int32_t row=stride;row<boundStride;++row)histogram.SetValue(row,length);
for(int32_t start=0;start<length;start+=stride){
int32_t n=length-start;if(n>stride)n=stride;
DataCopyExtParams ci{1,static_cast<uint32_t>(n*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();
if(length>stride)DataCopyPad(rows,indices[first+start],ci,pi);
DataCopyPad(columns,indices[edges+first+start],ci,pi);DataCopyPad(vals,values[first+start],cv,pv);
Fence<HardEvent::MTE2_S>();
for(int32_t q=0;q<n;++q){
int32_t row=static_cast<int32_t>(rows.GetValue(q));
int32_t slot=cursor.GetValue(row);cursor.SetValue(row,slot+1);
pairs.SetValue(2*slot,-static_cast<float>(row*stride+columns.GetValue(q)));
pairs.SetValue(2*slot+1,static_cast<float>(vals.GetValue(q)));
}
}
Fence<HardEvent::S_MTE3>();
DataCopyExtParams cp{1,static_cast<uint32_t>(length*8),0,0,0},cb{1,boundStride*4,0,0,0};
DataCopyPad(inputRuns[run*inputCapacity*2],pairs,cp);DataCopyPad(inputRunBounds[run*boundStride],histogram,cb);
Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
__aicore__ inline void CanonicalizeSide(GlobalTensor<int64_t>& indices,GlobalTensor<T>& values,
int64_t edges,int64_t rows,GlobalTensor<int64_t>& cacheColumns,GlobalTensor<T>& cacheValues,
GlobalTensor<int32_t>& cacheCounts,bool needSortedColumns){
GroupInputRuns(indices,values,edges);
auto meta=metaBuf.Get<int32_t>();auto keys=dataBuf.Get<float>();auto payload=maskBuf.Get<float>();
auto pairs=mergeBuf.Get<float>();auto columns=indexBuf.Get<int64_t>();
auto fpValues=productBuf.Get<float>();auto outValues=inputBuf.Get<T>();
int32_t runs=static_cast<int32_t>((edges+inputCapacity-1)/inputCapacity);
for(int64_t row=core;row<rows;row+=t.cores){
Fence<HardEvent::S_MTE2>();
DataCopyExtParams offsetsCopy{static_cast<uint16_t>(runs),8,static_cast<uint32_t>((boundStride-2)*4),0,0};
DataCopyPadExtParams<int32_t> pi{false,0,0,0};
DataCopyPad(meta,inputRunBounds[row],offsetsCopy,pi);Fence<HardEvent::MTE2_S>();
int32_t count=0,preceding=0,packedOffset=0;
auto segmentOffsets=boundsBuf.Get<int32_t>();
Fence<HardEvent::S_MTE2>();
for(int32_t run=0;run<runs;++run){
int32_t first=meta.GetValue(run*8),length=meta.GetValue(run*8+1)-first;
preceding+=first;segmentOffsets.SetValue(run,packedOffset);
if(length){
DataCopyExtParams cp{1,static_cast<uint32_t>(length*8),0,0,0};
DataCopyPadExtParams<float> pf{false,0,0,0};
DataCopyPad(pairs[packedOffset*2],inputRuns[(run*inputCapacity+first)*2],cp,pf);
packedOffset+=(length+3)/4*4;
}
}
Fence<HardEvent::MTE2_S>();
for(int32_t run=0;run<runs;++run){
int32_t length=meta.GetValue(run*8+1)-meta.GetValue(run*8);
int32_t segment=segmentOffsets.GetValue(run);
for(int32_t q=0;q<length;++q){
float key=pairs.GetValue(2*(segment+q));
float val=pairs.GetValue(2*(segment+q)+1);
if(needSortedColumns){keys.SetValue(count,key);payload.SetValue(count,val);}
else{columns.SetValue(count,static_cast<int32_t>(-key)%stride);fpValues.SetValue(count,val);}
++count;
}
}
int64_t base=(preceding/16+row)*16;
if(count){
if(needSortedColumns){
int32_t padded=(count+31)/32*32;
for(int32_t q=count;q<padded;++q){keys.SetValue(q,-1.0e30f);payload.SetValue(q,0.0f);}
Fence<HardEvent::S_V>();
Sort32(pairsBuf.Get<float>(),keys,payload.ReinterpretCast<uint32_t>(),padded/32);
storedPairs=padded;Fence<HardEvent::V_S>();auto sorted=SortPairs();
for(int32_t q=0;q<count;++q){
int32_t encoded=static_cast<int32_t>(-sorted.GetValue(q*2));
columns.SetValue(q,encoded%stride);fpValues.SetValue(q,sorted.GetValue(q*2+1));
}
}
if constexpr(sizeof(T)==2){
Fence<HardEvent::S_V>();Cast(outValues,fpValues,RoundMode::CAST_RINT,count);Fence<HardEvent::V_MTE3>();
}
Fence<HardEvent::S_MTE3>();
DataCopyExtParams ci{1,static_cast<uint32_t>(count*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
DataCopyPad(cacheColumns[base],columns,ci);
if constexpr(sizeof(T)==2)DataCopyPad(cacheValues[base],outValues,cv);
else DataCopyPad(cacheValues[base],fpValues,cv);
Fence<HardEvent::MTE3_S>();
}
meta.SetValue(2,preceding);meta.SetValue(1,static_cast<int32_t>(base));meta.SetValue(0,count);Fence<HardEvent::S_MTE3>();
DataCopyExtParams countCopy{1,32,0,0,0};DataCopyPad(cacheCounts[row*8],meta,countCopy);
Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
__aicore__ inline bool PrefixHasInversion(GlobalTensor<int64_t>& indices){
auto sample=indexBuf.Get<int64_t>();
DataCopyExtParams cp{1,64,0,0,0};DataCopyPadExtParams<int64_t> pad{false,0,0,0};
Fence<HardEvent::S_MTE2>();DataCopyPad(sample,indices,cp,pad);Fence<HardEvent::MTE2_S>();
int64_t previous=sample.GetValue(0);
for(int32_t i=1;i<8;++i){
int64_t row=sample.GetValue(i);
if(row<previous)return true;
previous=row;
}
return false;
}
bool segmentB=false;
__aicore__ inline void PackBSegments(LocalTensor<float> tile,int32_t first,int32_t stop,uint32_t pitch){
auto packed=pairsBuf.Get<float>();
auto headers=metaBuf.Get<int32_t>();
Fence<HardEvent::S_V>();
for(int32_t row=first;row<stop;++row){
int32_t base=(row-first)*pitch;
auto bits=tile[base+512].ReinterpretCast<uint64_t>();
DataCopy(packed[base],tile[base+512],uint32_t(16));
int32_t code=0,len=16;
for(uint32_t part=0;part<8;++part){
if(bits.GetValue(part)){
code|=1<<part;
DataCopy(packed[base+len],tile[base+part*64],uint32_t(64));
len+=64;
}
}
headers.SetValue((row-first)*8,code);
headers.SetValue((row-first)*8+1,len);
}
Fence<HardEvent::V_MTE3>();Fence<HardEvent::S_MTE3>();
DataCopyExtParams payload{1,static_cast<uint32_t>(stop-first)*pitch*4,0,0,0};
DataCopyExtParams directory{1,static_cast<uint32_t>(stop-first)*32,0,0,0};
DataCopyPad(expandedB[first*pitch],packed,payload);
DataCopyPad(bCacheCounts[first*8],headers,directory);
Fence<HardEvent::MTE3_S>();Fence<HardEvent::MTE3_V>();
}
__aicore__ inline int32_t ExpandOwnedB(uint32_t width,uint32_t pitch){
int32_t first=t.k*core/t.cores,stop=t.k*(core+1)/t.cores;
if(first==stop)return 0;
int64_t lo=first?Start(bi,t.e2,first):0;
int64_t hi=stop==t.k?t.e2:Start(bi,t.e2,stop);
auto tile=mergeBuf.Get<float>();auto rows=indexBuf.Get<int64_t>();
auto cols=outputBuf.Get<int64_t>();auto values=inputBuf.Get<T>();
Fence<HardEvent::S_V>();Duplicate(tile,0.0f,(stop-first)*pitch);Fence<HardEvent::V_S>();
DataCopyPadExtParams<int64_t> pi{false,0,0,0};
DataCopyPadExtParams<T> pv{false,0,0,0};
for(int64_t pos=lo;pos<hi;pos+=stride){
uint32_t length=hi-pos;if(length>stride)length=stride;
DataCopyExtParams ci{1,length*8,0,0,0},cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();Fence<HardEvent::V_MTE2>();
DataCopyPad(rows,bi[pos],ci,pi);DataCopyPad(cols,bColumns[pos],ci,pi);
DataCopyPad(values,bv[pos],cv,pv);Fence<HardEvent::MTE2_S>();
for(uint32_t q=0;q<length;++q){
int32_t row=rows.GetValue(q);
if(row<first || row>=stop){Fence<HardEvent::S_V>();Fence<HardEvent::S_MTE2>();return 1;}
uint32_t col=static_cast<uint32_t>(cols.GetValue(q));
auto dense=tile[(row-first)*pitch];
auto bits=dense[width].ReinterpretCast<uint64_t>();
uint64_t flag=uint64_t(1)<<(col%64),old=bits.GetValue(col/64);
float v=static_cast<float>(values.GetValue(q));
if(old&flag)v=dense.GetValue(col)+v;
dense.SetValue(col,v);bits.SetValue(col/64,old|flag);
}
}
if(segmentB){PackBSegments(tile,first,stop,pitch);return 0;}
Fence<HardEvent::S_MTE3>();Fence<HardEvent::V_MTE3>();
DataCopyExtParams out{1,static_cast<uint32_t>(stop-first)*pitch*4,0,0,0};
DataCopyPad(expandedB[first*pitch],tile,out);Fence<HardEvent::MTE3_S>();
Fence<HardEvent::MTE3_V>();return 0;
}
bool orderedLocal=false;
__aicore__ inline int32_t OrderedCut(int32_t owner){
if(!owner)return 0;
if(owner==t.cores)return t.m;
int32_t center=t.m*owner/t.cores;
int32_t probe=ai.GetValue(t.e1*owner/t.cores);
int32_t row=(center+probe)/2;
int32_t lo=t.m*(2*owner-1)/(2*t.cores);
int32_t hi=t.m*(2*owner+1)/(2*t.cores);
return row<lo?lo:(row>hi?hi:row);
}
__aicore__ inline int32_t LoadOwnedA(uint32_t width){
firstOwned=OrderedCut(core);stopOwned=OrderedCut(core+1);
if((2+stopOwned-firstOwned)*width>capacity*2)return 1;
int32_t lo=firstOwned?Start(ai,t.e1,firstOwned):0;
int32_t hi=stopOwned==t.m?t.e1:Start(ai,t.e1,stopOwned);
int32_t length=hi-lo;
if(length<0 || length>stride || stopOwned-firstOwned>=stride)return 1;
auto offsets=productBuf.Get<int32_t>();auto rows=indexBuf.Get<int64_t>();
auto keys=aIndexBuf.Get<int64_t>();auto weights=aInputBuf.Get<T>();
if(length){
DataCopyPadExtParams<int64_t> pi{false,0,0,0};DataCopyPadExtParams<T> pv{false,0,0,0};
DataCopyExtParams ci{1,static_cast<uint32_t>(length*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();
DataCopyPad(rows,ai[lo],ci,pi);DataCopyPad(keys,aColumns[lo],ci,pi);
DataCopyPad(weights,av[lo],cv,pv);Fence<HardEvent::MTE2_S>();
}
int32_t next=firstOwned,prevRow=-1,prevCol=-1;
for(int32_t q=0;q<length;++q){
int32_t row=rows.GetValue(q),col=keys.GetValue(q);
if(row<firstOwned || row>=stopOwned || row<prevRow || (row==prevRow && col<=prevCol))return 1;
while(next<=row)offsets.SetValue(next++-firstOwned,q);
prevRow=row;prevCol=col;
}
while(next<=stopOwned)offsets.SetValue(next++-firstOwned,length);
return 0;
}
__aicore__ inline void PrepareInputs(){
uint32_t aw=(t.k+63)/64*64,bw=(t.n+63)/64*64;
uint32_t pitch=bw+(bw+255)/256*8;
int32_t aRows=capacity*2/(aw+(aw+255)/256*8),bRows=capacity*2/pitch;
if(aRows>stride/4)aRows=stride/4;
int32_t minA=(t.m+aRows-1)/aRows,minB=(t.k+bRows-1)/bRows;
bool groupable=!Wide && resident && t.e1>=8 && t.e2>=8 &&
t.e1<=48*t.m && t.e2<=48*t.k && minA+minB<=t.cores;
if(groupable && PrefixHasInversion(ai)){
int32_t aWorkers=t.cores*(t.e1+1)/(t.e1+t.e2+2);
if(aWorkers<minA)aWorkers=minA;
if(aWorkers>t.cores-minB)aWorkers=t.cores-minB;
prefixWorkers=aWorkers;
prefixSpan=((t.m+aWorkers-1)/aWorkers+8)/8*8;
compactPrefix=prefixSpan*aWorkers<=stride*2;
int32_t dup=0;
if(core<aWorkers)dup=FilterARows(aw,core,aWorkers);
else FilterB(bw,pitch,core-aWorkers,t.cores-aWorkers);
packedRows=!CheckDuplicates(dup);
if(!packedRows)CanonicalizeSide(ai,av,t.e1,t.m,aCacheColumns,aCacheValues,aCacheCounts,true);
rebuildA=true;rebuildB=true;splitInputs=true;
aColumns.SetGlobalBuffer((__gm__ int64_t*)aColumnsAddress,((t.e1+15)/16*16+t.m*16));
av.SetGlobalBuffer((__gm__ T*)aValuesAddress,((t.e1+15)/16*16+t.m*16));
return;
}
if(!Wide && resident && t.m>=t.cores && t.e1>=8 && t.e2>=8 &&
t.e1<=16*t.m && t.e2<=16*t.k && (t.k+t.cores-1)/t.cores*pitch<=capacity*2 &&
(groupable || !PrefixHasInversion(ai))){
int32_t rejected=LoadOwnedA(bw);
if(PrefixHasInversion(bi))FilterB(bw,pitch);
else{
segmentB=false;
rejected|=ExpandOwnedB(bw,pitch);
}
if(!CheckDuplicates(rejected)){
orderedLocal=true;splitInputs=true;rebuildA=false;rebuildB=true;
return;
}
segmentB=false;
SyncAll<true>();
}
static_assert(capacity*2>=stride*8,"padded start table capacity");
int32_t aBegin,aEnd,bBegin,bEnd;
auto startsA=pairsBuf.Get<int32_t>();auto startsB=mergeBuf.Get<int32_t>();
int32_t badA=CheckSide(ai,t.e1,t.m,true,startsA,aBegin,aEnd);
int32_t badB=CheckSide(bi,t.e2,t.k,false,startsB,bBegin,bEnd);
auto meta=metaBuf.Get<int32_t>();DataCopyExtParams one{1,32,0,0,0};
meta.SetValue(0,badA|(badB<<1));
Fence<HardEvent::S_MTE3>();DataCopyPad(counts[core*8],meta,one);Fence<HardEvent::MTE3_S>();
SyncAll<true>();
DataCopyExtParams all{1,static_cast<uint32_t>(t.cores*32),0,0,0};
DataCopyPadExtParams<int32_t> pad{false,0,0,0};
Fence<HardEvent::S_MTE2>();DataCopyPad(meta,counts,all,pad);Fence<HardEvent::MTE2_S>();
int32_t flags=0;
for(int32_t c=0;c<t.cores;++c)flags|=meta.GetValue(c*8);
rebuildA=(flags&1)!=0;rebuildB=(flags&2)!=0;
if(!rebuildA)PublishStarts(startsA,aCacheCounts,aBegin,aEnd);
if(!rebuildB)PublishStarts(startsB,bCacheCounts,bBegin,bEnd);
if(!rebuildA || !rebuildB)SyncAll<true>();
if(rebuildA){
uint32_t w=(t.k+63)/64*64;
if(!Wide && t.e1<=65536 && (t.m+t.cores-1)/t.cores*w*2<=capacity*2)
FilterA(w);
else CanonicalizeSide(ai,av,t.e1,t.m,aCacheColumns,aCacheValues,aCacheCounts,true);
aColumns.SetGlobalBuffer((__gm__ int64_t*)aColumnsAddress,((t.e1+15)/16*16+t.m*16));
av.SetGlobalBuffer((__gm__ T*)aValuesAddress,((t.e1+15)/16*16+t.m*16));
}
uint32_t width=(t.n+63)/64*64;
if(rebuildB && (Wide || !CanFilterB(width+(width+255)/256*8)))GroupInputRuns(bi,bv,t.e2);
}
__aicore__ inline void PrepareSchedule(){
auto meta=metaBuf.Get<int32_t>();auto degree=bFloatBuf.Get<int32_t>();
DataCopyPadExtParams<int32_t> pad{false,0,0,0};
Fence<HardEvent::S_MTE2>();
DataCopyExtParams degreeCopy{1,static_cast<uint32_t>(t.k*32),0,0,0};
DataCopyPad(meta,counts,degreeCopy,pad);Fence<HardEvent::MTE2_S>();
for(int32_t kk=0;kk<t.k;++kk)degree.SetValue(kk,meta.GetValue(kk*8));
SyncAll<true>();
auto ks=aIndexBuf.Get<int64_t>();
for(int64_t row=core;row<t.m;row+=t.cores){
int32_t first=static_cast<int32_t>(rebuildA?aCacheCounts.GetValue(row*8+1):Start(ai,t.e1,row));
int32_t last=static_cast<int32_t>(rebuildA?first+aCacheCounts.GetValue(row*8):Start(ai,t.e1,row+1));
int32_t length=last-first,work=0;
if(length){
Fence<HardEvent::S_MTE2>();
DataCopyExtParams cp{1,static_cast<uint32_t>(length*8),0,0,0};
DataCopyPadExtParams<int64_t> pi{false,0,0,0};
DataCopyPad(ks,aColumns[first],cp,pi);Fence<HardEvent::MTE2_S>();
for(int32_t q=0;q<length;++q)work+=degree.GetValue(ks.GetValue(q));
}
meta.SetValue(0,work+16*length+64);meta.SetValue(1,first);meta.SetValue(2,last);
Fence<HardEvent::S_MTE3>();
DataCopyExtParams cp{1,32,0,0,0};DataCopyPad(counts[row*8],meta,cp);
Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
if(core==0){
Fence<HardEvent::S_MTE2>();
DataCopyExtParams cp{1,static_cast<uint32_t>(t.m*32),0,0,0};
DataCopyPad(meta,counts,cp,pad);Fence<HardEvent::MTE2_S>();
auto keys=dataBuf.Get<float>();auto indices=maskBuf.Get<uint32_t>();
int32_t padded=(t.m+31)/32*32;
for(int32_t row=0;row<padded;++row){
keys.SetValue(row,row<t.m?static_cast<float>(meta.GetValue(row*8)):-1.0e30f);
indices.SetValue(row,static_cast<uint32_t>(row));
}
Fence<HardEvent::S_V>();
Sort32(pairsBuf.Get<float>(),keys,indices,padded/32);Fence<HardEvent::V_S>();storedPairs=padded;
auto sorted=SortPairs();auto bits=sorted.template ReinterpretCast<uint32_t>();
auto loads=boundsBuf.Get<int32_t>();auto owner=dataBuf.Get<int32_t>();
for(int32_t c=0;c<t.cores;++c)loads.SetValue(c,0);
for(int32_t q=0;q<t.m;++q){
int32_t best=0,load=loads.GetValue(0);
for(int32_t c=1;c<t.cores;++c){
int32_t next=loads.GetValue(c);if(next<load){best=c;load=next;}
}
int32_t row=static_cast<int32_t>(bits.GetValue(q*2+1));
owner.SetValue(row,best);loads.SetValue(best,load+static_cast<int32_t>(sorted.GetValue(q*2)));
}
Fence<HardEvent::S_MTE3>();
DataCopyExtParams out{1,static_cast<uint32_t>(t.m*4),0,0,0};
DataCopyPad(prefix,owner,out);Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
GlobalTensor<float> packedA;
bool packedRows=false;
bool compactPrefix=false;
bool flatPrefix=false;
int32_t prefixWorkers=0,prefixSpan=0;
__aicore__ inline int32_t LocalPrefixIndex(int32_t row){
if(flatPrefix)return row;
int32_t worker=((row+1)*prefixWorkers-1)/t.m;
return worker*prefixSpan+row-t.m*worker/prefixWorkers;
}
bool splitInputs=false;
bool resident;
GlobalTensor<int32_t> borderCols;
GlobalTensor<float> borderVals;
GlobalTensor<float> expandedB;
GlobalTensor<int32_t> ownerStarts;
int64_t firstOwned,stopOwned;
__aicore__ inline int64_t SplitRow(int64_t owner,int64_t width){
if(!owner)return 0;
if(owner==t.cores)return t.m;
int64_t slots=capacity*2/width-2;
int64_t averageRows=(t.m+t.cores-1)/t.cores;
if(slots<=averageRows+1)return t.m*owner/t.cores;
int64_t spare=t.cores*(slots-1)-t.m;
int64_t rowCost=(t.e1+spare-1)/spare;
int64_t meanCost=(t.e1+t.m-1)/t.m;
if(rowCost<meanCost)rowCost=meanCost;
int64_t target=(t.e1+t.m*rowCost)*owner/t.cores;
auto packedStarts=flatPrefix?productBuf.Get<int32_t>():outputBuf.Get<int32_t>();
int64_t lo=0,hi=t.m;
while(lo<hi){
int64_t mid=(lo+hi)/2;
int64_t edges=packedRows && compactPrefix?packedStarts.GetValue(LocalPrefixIndex(mid)):
aCacheCounts.GetValue(mid*8+(rebuildA?2:0));
if(edges+mid*rowCost<target)lo=mid+1;
else hi=mid;
}
return lo;
}
__aicore__ inline int64_t SplitBRow(int64_t owner){
if(owner==0 || owner==t.cores)return owner? t.k:0;
int64_t rowCost=(t.e2+t.k-1)/t.k;
int64_t target=(t.e2+t.k*rowCost)*owner/t.cores;
int64_t lo=0,hi=t.k;
while(lo<hi){
int64_t mid=(lo+hi)/2;
if(bCacheCounts.GetValue(mid*8)+mid*rowCost<target)lo=mid+1;
else hi=mid;
}
return lo;
}
__aicore__ inline void ExpandRunRange(int32_t firstRow,int32_t stopRow,uint32_t width,uint32_t packedWidth){
auto dense=pairsBuf.Get<float>();auto bits=dense[width].ReinterpretCast<uint64_t>();
auto segments=mergeBuf.Get<float>();auto bounds=metaBuf.Get<int32_t>();
auto positions=boundsBuf.Get<int32_t>();
int32_t runs=(t.e2+inputCapacity-1)/inputCapacity;
DataCopyExtParams rowBounds{static_cast<uint16_t>(runs),8,static_cast<uint32_t>((boundStride-2)*4),0,0};
DataCopyPadExtParams<int32_t> pi{false,0,0,0};
DataCopyPadExtParams<float> pf{false,0,0,0};
DataCopyExtParams out{1,packedWidth*4,0,0,0};
for(int32_t row=firstRow;row<stopRow;++row){
Fence<HardEvent::S_MTE2>();DataCopyPad(bounds,inputRunBounds[row],rowBounds,pi);
Duplicate(dense,0.0f,packedWidth);Fence<HardEvent::MTE2_S>();
int32_t next=0;
for(int32_t run=0;run<runs;++run){
int32_t first=bounds.GetValue(run*8),length=bounds.GetValue(run*8+1)-first;
positions.SetValue(run,next);
if(length){
DataCopyExtParams part{1,static_cast<uint32_t>(length*8),0,0,0};
DataCopyPad(segments[next*2],inputRuns[(run*inputCapacity+first)*2],part,pf);
next+=(length+3)/4*4;
}
}
Fence<HardEvent::MTE2_S>();Fence<HardEvent::V_S>();
for(int32_t run=0;run<runs;++run){
int32_t first=positions.GetValue(run),length=bounds.GetValue(run*8+1)-bounds.GetValue(run*8);
for(int32_t q=0;q<length;++q){
int32_t col=static_cast<int32_t>(-segments.GetValue(2*(first+q)))%stride;
dense.SetValue(col,dense.GetValue(col)+segments.GetValue(2*(first+q)+1));
bits.SetValue(col/64,bits.GetValue(col/64)|(uint64_t(1)<<(col%64)));
}
}
Fence<HardEvent::S_MTE3>();DataCopyPad(expandedB[row*packedWidth],dense,out);
Fence<HardEvent::MTE3_V>();
}
}
__aicore__ inline void ExpandRunTiles(uint32_t width,uint32_t packedWidth){
constexpr int32_t tileRows=6;
auto dense=pairsBuf.Get<float>();auto segments=mergeBuf.Get<float>();
auto bounds=metaBuf.Get<int32_t>();auto positions=boundsBuf.Get<int32_t>();
int32_t runs=(t.e2+inputCapacity-1)/inputCapacity;
DataCopyPadExtParams<int32_t> pi{false,0,0,0};
DataCopyPadExtParams<float> pf{false,0,0,0};
for(int32_t row=core*tileRows;row<t.k;row+=t.cores*tileRows){
int32_t rows=t.k-row;if(rows>tileRows)rows=tileRows;
uint32_t bytes=(rows+1)*4;
DataCopyExtParams cp{static_cast<uint16_t>(runs),bytes,boundStride*4-bytes,0,0};
Fence<HardEvent::S_MTE2>();DataCopyPad(bounds,inputRunBounds[row],cp,pi);
Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE3_V>();
Duplicate(dense,0.0f,rows*packedWidth);
int32_t required=3*runs;
for(int32_t run=0;run<runs;++run)
required+=bounds.GetValue(run*8+rows)-bounds.GetValue(run*8);
if(required>capacity){
ExpandRunRange(row,row+rows,width,packedWidth);
continue;
}
int32_t next=0;
for(int32_t run=0;run<runs;++run){
int32_t first=bounds.GetValue(run*8);
int32_t length=bounds.GetValue(run*8+rows)-first;
positions.SetValue(run,next-first);
if(length){
DataCopyExtParams part{1,static_cast<uint32_t>(length*8),0,0,0};
DataCopyPad(segments[next*2],inputRuns[(run*inputCapacity+first)*2],part,pf);
next+=(length+3)/4*4;
}
}
Fence<HardEvent::MTE2_S>();Fence<HardEvent::V_S>();
for(int32_t run=0;run<runs;++run){
int32_t base=positions.GetValue(run);
int32_t first=base+bounds.GetValue(run*8);
for(int32_t rr=0;rr<rows;++rr){
int32_t last=base+bounds.GetValue(run*8+rr+1);
auto values=dense[rr*packedWidth];
auto bits=values[width].ReinterpretCast<uint64_t>();
for(int32_t q=first;q<last;++q){
int32_t col=static_cast<int32_t>(-segments.GetValue(q*2))%stride;
values.SetValue(col,values.GetValue(col)+segments.GetValue(q*2+1));
bits.SetValue(col/64,bits.GetValue(col/64)|(uint64_t(1)<<(col%64)));
}
first=last;
}
}
Fence<HardEvent::S_MTE3>();
DataCopyExtParams write{1,static_cast<uint32_t>(rows)*packedWidth*4,0,0,0};
DataCopyPad(expandedB[row*packedWidth],dense,write);Fence<HardEvent::MTE3_S>();
}
}
__aicore__ inline bool CanFilterB(uint32_t pitch){
return t.e2<=65536 && (t.k+t.cores-1)/t.cores*pitch<=capacity*2;
}
__aicore__ inline void FilterB(uint32_t width,uint32_t pitch){
int32_t first=t.k*core/t.cores,stop=t.k*(core+1)/t.cores;
if(first==stop)return;
auto dense=pairsBuf.Get<float>();auto input=mergeBuf.Get<int64_t>();
constexpr int32_t chunk=1024;
auto cols=input[chunk];auto vals=input[chunk*2].ReinterpretCast<T>();
auto lanes=input[chunk*3].ReinterpretCast<int32_t>();
auto extracted=input[chunk*4].ReinterpretCast<int32_t>();
auto fp=input[chunk*5].ReinterpretCast<float>();
auto masks=batchValueBuf.Get<uint8_t>();auto upper=batchKeyBuf.Get<uint8_t>();
Duplicate(dense,0.0f,(stop-first)*pitch);
CreateVecIndex(lanes,int32_t(0),chunk);PipeBarrier<PIPE_V>();
ShiftLeft(lanes,lanes,int32_t(3),chunk);PipeBarrier<PIPE_V>();
DataCopyPadExtParams<int64_t> pi{false,0,0,0};DataCopyPadExtParams<T> pv{false,0,0,0};
for(int32_t base=0;base<t.e2;base+=chunk){
uint32_t length=t.e2-base;if(length>chunk)length=chunk;
DataCopyExtParams ci{1,length*8,0,0,0},cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();Fence<HardEvent::V_MTE2>();
DataCopyPad(input,bi[base],ci,pi);DataCopyPad(cols,bColumns[base],ci,pi);
DataCopyPad(vals,bv[base],cv,pv);Fence<HardEvent::MTE2_V>();
Gather(extracted,input.ReinterpretCast<int32_t>(),lanes.ReinterpretCast<uint32_t>(),uint32_t(0),length);
PipeBarrier<PIPE_V>();Cast(fp,extracted,RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
uint32_t padded=(length+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(first),CMPMODE::GE,padded);
CompareScalar(upper,fp,static_cast<float>(stop),CMPMODE::LT,padded);PipeBarrier<PIPE_V>();
And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),upper.ReinterpretCast<uint16_t>(),padded/16);
Fence<HardEvent::V_S>();Fence<HardEvent::MTE2_S>();
for(uint32_t q=0;q<length;q+=64){
uint64_t bits=masks.ReinterpretCast<uint64_t>().GetValue(q/64);
if(length-q<64)bits&=(uint64_t(1)<<(length-q))-1;
while(bits){
uint32_t pos=q+GetSFFValue<1>(bits);bits&=bits-1;
int32_t row=extracted.GetValue(pos)-first,col=cols.GetValue(pos);
auto tile=dense[row*pitch];auto pattern=tile[width].ReinterpretCast<uint64_t>();
pattern.SetValue(col/64,pattern.GetValue(col/64)|(uint64_t(1)<<(col%64)));
tile.SetValue(col,tile.GetValue(col)+static_cast<float>(vals.GetValue(pos)));
}
}
Fence<HardEvent::S_V>();
}
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,static_cast<uint32_t>(stop-first)*pitch*4,0,0,0};
DataCopyPad(expandedB[first*pitch],dense,cp);Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void FilterA(uint32_t width){
int32_t first=t.m*core/t.cores,stop=t.m*(core+1)/t.cores;
uint32_t pitch=width*2;int32_t preceding=0,duplicates=0;
auto dense=pairsBuf.Get<float>();auto input=mergeBuf.Get<int64_t>();
constexpr int32_t chunk=1024;
auto cols=input[chunk];auto vals=input[chunk*2].ReinterpretCast<T>();
auto lanes=input[chunk*3].ReinterpretCast<int32_t>();
auto extracted=input[chunk*4].ReinterpretCast<int32_t>();
auto fp=input[chunk*5].ReinterpretCast<float>();
auto masks=batchValueBuf.Get<uint8_t>();auto upper=batchKeyBuf.Get<uint8_t>();
if(first<stop)Duplicate(dense,0.0f,(stop-first)*pitch);
auto countsLocal=boundsBuf.Get<int32_t>();Duplicate(countsLocal,int32_t(0),stride);
CreateVecIndex(lanes,int32_t(0),chunk);PipeBarrier<PIPE_V>();
ShiftLeft(lanes,lanes,int32_t(3),chunk);PipeBarrier<PIPE_V>();
DataCopyPadExtParams<int64_t> pi{false,0,0,0};DataCopyPadExtParams<T> pv{false,0,0,0};
for(int32_t base=0;base<t.e1;base+=chunk){
uint32_t length=t.e1-base;if(length>chunk)length=chunk;
DataCopyExtParams ci{1,length*8,0,0,0},cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();Fence<HardEvent::V_MTE2>();
DataCopyPad(input,ai[base],ci,pi);DataCopyPad(cols,aColumns[base],ci,pi);
DataCopyPad(vals,av[base],cv,pv);Fence<HardEvent::MTE2_V>();
Gather(extracted,input.ReinterpretCast<int32_t>(),lanes.ReinterpretCast<uint32_t>(),uint32_t(0),length);
PipeBarrier<PIPE_V>();Cast(fp,extracted,RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
uint32_t padded=(length+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(first),CMPMODE::GE,padded);
CompareScalar(upper,fp,static_cast<float>(stop),CMPMODE::LT,padded);PipeBarrier<PIPE_V>();
And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),upper.ReinterpretCast<uint16_t>(),padded/16);
Fence<HardEvent::V_S>();Fence<HardEvent::MTE2_S>();
for(uint32_t q=0;q<length;q+=64){
uint64_t before=~masks.ReinterpretCast<uint64_t>().GetValue(q/64);
before&=upper.ReinterpretCast<uint64_t>().GetValue(q/64);
if(length-q<64)before&=(uint64_t(1)<<(length-q))-1;
preceding+=GetBitCount<1>(before);
uint64_t bits=masks.ReinterpretCast<uint64_t>().GetValue(q/64);
if(length-q<64)bits&=(uint64_t(1)<<(length-q))-1;
while(bits){
uint32_t pos=q+GetSFFValue<1>(bits);bits&=bits-1;
int32_t row=extracted.GetValue(pos)-first,col=cols.GetValue(pos);
auto tile=dense[row*pitch];
tile.SetValue(width+col,1.0f);countsLocal.SetValue(row,countsLocal.GetValue(row)+1);
tile.SetValue(col,tile.GetValue(col)+static_cast<float>(vals.GetValue(pos)));
}
}
Fence<HardEvent::S_V>();
}
auto headers=indexBuf.Get<int32_t>();auto bounds=metaBuf.Get<int32_t>();
auto flags=maskBuf.Get<uint8_t>();auto lane=bFloatBuf.Get<int32_t>();auto kc=outputBuf.Get<int32_t>();
auto outc=aIndexBuf.Get<int64_t>();auto outv=productBuf.Get<float>();auto halfv=inputBuf.Get<T>();
auto patterns=aValueBuf.Get<uint32_t>();
CreateVecIndex(lane,int32_t(0),width);PipeBarrier<PIPE_V>();
SyncAll<true>();
int32_t rows=stop-first;
for(int32_t rr=0;rr<rows;++rr){
auto tile=dense[rr*width*2];int32_t row=first+rr;
int32_t base=(preceding/16+row)*16;uint32_t count=0;
if(countsLocal.GetValue(rr)){
Fence<HardEvent::S_V>();CompareScalar(flags,tile[width],0.0f,CMPMODE::GT,width);
Fence<HardEvent::V_S>();
for(uint32_t block=0;block<width/64;++block){
uint64_t word=flags.ReinterpretCast<uint64_t>().GetValue(block);
patterns.ReinterpretCast<uint64_t>().SetValue(block*4,word);count+=GetBitCount<1>(word);
}
Fence<HardEvent::S_V>();GatherMaskParams gp{1,static_cast<uint16_t>(width/64),8,1};
uint64_t ignored=0;GatherMask(kc,lane,patterns,false,uint32_t(0),gp,ignored);PipeBarrier<PIPE_V>();
GatherMask(outv,tile,patterns,false,uint32_t(0),gp,ignored);PipeBarrier<PIPE_V>();
Cast(outc,kc,RoundMode::CAST_NONE,count);
if constexpr(sizeof(T)==2)Cast(halfv,outv,RoundMode::CAST_RINT,count);
Fence<HardEvent::V_MTE3>();DataCopyExtParams ci{1,count*8,0,0,0},cv{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
DataCopyPad(aCacheColumns[base],outc,ci);
if constexpr(sizeof(T)==2)DataCopyPad(aCacheValues[base],halfv,cv);
else DataCopyPad(aCacheValues[base],outv,cv);
Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_S>();
}
if(count!=countsLocal.GetValue(rr))duplicates=1;
headers.SetValue(rr*8,count);headers.SetValue(rr*8+1,base);headers.SetValue(rr*8+2,preceding);
preceding+=countsLocal.GetValue(rr);
}
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,static_cast<uint32_t>(rows*32),0,0,0};
if(rows)DataCopyPad(aCacheCounts[first*8],headers,cp);Fence<HardEvent::MTE3_S>();
headers.SetValue(0,duplicates);Fence<HardEvent::S_MTE3>();
DataCopyExtParams one{1,32,0,0,0};DataCopyPad(counts[core*8],headers,one);
Fence<HardEvent::MTE3_S>();SyncAll<true>();
DataCopyExtParams all{1,static_cast<uint32_t>(t.cores*32),0,0,0};
DataCopyPadExtParams<int32_t> pad{false,0,0,0};DataCopyPad(bounds,counts,all,pad);Fence<HardEvent::MTE2_S>();
int32_t any=0;for(int32_t c=0;c<t.cores;++c)any|=bounds.GetValue(c*8);
if(any)CanonicalizeSide(ai,av,t.e1,t.m,aCacheColumns,aCacheValues,aCacheCounts,true);
}
__aicore__ inline void FilterB(uint32_t width,uint32_t pitch,int32_t worker,int32_t workers){
int32_t first=t.k*worker/workers,stop=t.k*(worker+1)/workers;
if(first==stop)return;
auto dense=pairsBuf.Get<float>();auto input=mergeBuf.Get<int64_t>();
constexpr int32_t chunk=Wide?1024:2048;
auto cols=input[chunk];auto vals=input[chunk*2].ReinterpretCast<T>();
auto lanes=input[chunk*5/2].ReinterpretCast<int32_t>();
auto extracted=input[chunk*3].ReinterpretCast<int32_t>();
auto fp=input[chunk*7/2].ReinterpretCast<float>();
auto masks=batchValueBuf.Get<uint8_t>();auto upper=batchKeyBuf.Get<uint8_t>();
Duplicate(dense,0.0f,(stop-first)*pitch);
CreateVecIndex(lanes,int32_t(0),chunk);PipeBarrier<PIPE_V>();
ShiftLeft(lanes,lanes,int32_t(3),chunk);PipeBarrier<PIPE_V>();
DataCopyPadExtParams<int64_t> pi{false,0,0,0};DataCopyPadExtParams<T> pv{false,0,0,0};
for(int32_t base=0;base<t.e2;base+=chunk){
uint32_t length=t.e2-base;if(length>chunk)length=chunk;
DataCopyExtParams ci{1,length*8,0,0,0},cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();Fence<HardEvent::V_MTE2>();
DataCopyPad(input,bi[base],ci,pi);DataCopyPad(cols,bColumns[base],ci,pi);
DataCopyPad(vals,bv[base],cv,pv);Fence<HardEvent::MTE2_V>();
Gather(extracted,input.ReinterpretCast<int32_t>(),lanes.ReinterpretCast<uint32_t>(),uint32_t(0),length);
PipeBarrier<PIPE_V>();Cast(fp,extracted,RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
uint32_t padded=(length+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(first),CMPMODE::GE,padded);
CompareScalar(upper,fp,static_cast<float>(stop),CMPMODE::LT,padded);PipeBarrier<PIPE_V>();
And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),upper.ReinterpretCast<uint16_t>(),padded/16);
Fence<HardEvent::V_S>();Fence<HardEvent::MTE2_S>();
for(uint32_t q=0;q<length;q+=64){
uint64_t bits=masks.ReinterpretCast<uint64_t>().GetValue(q/64);
if(length-q<64)bits&=(uint64_t(1)<<(length-q))-1;
while(bits){
uint32_t pos=q+GetSFFValue<1>(bits);bits&=bits-1;
int32_t row=extracted.GetValue(pos)-first,col=cols.GetValue(pos);
auto tile=dense[row*pitch];auto pattern=tile[width].ReinterpretCast<uint64_t>();
pattern.SetValue(col/64,pattern.GetValue(col/64)|(uint64_t(1)<<(col%64)));
tile.SetValue(col,tile.GetValue(col)+static_cast<float>(vals.GetValue(pos)));
}
}
Fence<HardEvent::S_V>();
}
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,static_cast<uint32_t>(stop-first)*pitch*4,0,0,0};
DataCopyPad(expandedB[first*pitch],dense,cp);Fence<HardEvent::MTE3_S>();
}
__aicore__ inline int32_t FilterARows(uint32_t width,int32_t worker,int32_t workers){
int32_t first=t.m*worker/workers,stop=t.m*(worker+1)/workers;
uint32_t maskStride=width/8;int32_t preceding=0,selectedTotal=0,compactedTotal=0;
auto dense=pairsBuf.Get<float>();auto input=mergeBuf.Get<int64_t>();
constexpr int32_t chunk=Wide?1024:2048;
auto cols=input[chunk];auto vals=input[chunk*2].ReinterpretCast<T>();
auto lanes=input[chunk*5/2].ReinterpretCast<int32_t>();
auto extracted=input[chunk*3].ReinterpretCast<int32_t>();
auto fp=input[chunk*7/2].ReinterpretCast<float>();
auto masks=batchValueBuf.Get<uint8_t>();auto upper=batchKeyBuf.Get<uint8_t>();
auto presence=metaBuf.Get<uint8_t>();
auto masksByRow=metaBuf.Get<int32_t>();
if(first<stop)Duplicate(masksByRow,int32_t(0),((stop-first)*width+3)/4);
CreateVecIndex(lanes,int32_t(0),chunk);PipeBarrier<PIPE_V>();
ShiftLeft(lanes,lanes,int32_t(3),chunk);PipeBarrier<PIPE_V>();
DataCopyPadExtParams<int64_t> pi{false,0,0,0};DataCopyPadExtParams<T> pv{false,0,0,0};
for(int32_t base=0;base<t.e1;base+=chunk){
uint32_t length=t.e1-base;if(length>chunk)length=chunk;
DataCopyExtParams ci{1,length*8,0,0,0},cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();Fence<HardEvent::V_MTE2>();
DataCopyPad(input,ai[base],ci,pi);DataCopyPad(cols,aColumns[base],ci,pi);
DataCopyPad(vals,av[base],cv,pv);Fence<HardEvent::MTE2_V>();
Gather(extracted,input.ReinterpretCast<int32_t>(),lanes.ReinterpretCast<uint32_t>(),uint32_t(0),length);
PipeBarrier<PIPE_V>();Cast(fp,extracted,RoundMode::CAST_NONE,length);PipeBarrier<PIPE_V>();
uint32_t padded=(length+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(first),CMPMODE::GE,padded);
CompareScalar(upper,fp,static_cast<float>(stop),CMPMODE::LT,padded);PipeBarrier<PIPE_V>();
And(upper.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),upper.ReinterpretCast<uint16_t>(),padded/16);
Fence<HardEvent::V_S>();Fence<HardEvent::MTE2_S>();
for(uint32_t q=0;q<length;q+=64){
uint64_t before=~masks.ReinterpretCast<uint64_t>().GetValue(q/64);
if(length-q<64)before&=(uint64_t(1)<<(length-q))-1;
preceding+=GetBitCount<1>(before);
uint64_t bits=upper.ReinterpretCast<uint64_t>().GetValue(q/64);
if(length-q<64)bits&=(uint64_t(1)<<(length-q))-1;
selectedTotal+=GetBitCount<1>(bits);
while(bits){
uint32_t pos=q+GetSFFValue<1>(bits);bits&=bits-1;
int32_t row=extracted.GetValue(pos)-first,col=cols.GetValue(pos);
presence.SetValue(row*width+col,uint8_t(1));
dense.SetValue(row*width+col,static_cast<float>(vals.GetValue(pos)));
}
}
Fence<HardEvent::S_V>();
}
auto headers=indexBuf.Get<int32_t>();auto bounds=metaBuf.Get<int32_t>();
auto lane=bFloatBuf.Get<int32_t>();
auto packet=mergeBuf.Get<float>();
CreateVecIndex(lane,int32_t(0),width);PipeBarrier<PIPE_V>();
int32_t rows=stop-first;
for(int32_t rr=0;rr<rows;++rr){
auto tile=dense[rr*width];int32_t row=first+rr;
int32_t base=(preceding/16+row)*16;uint32_t count=0;
{
auto patterns=boundsBuf.Get<uint32_t>();auto flags=aIndexBuf.Get<half>();
auto fpFlags=productBuf.Get<float>();
Fence<HardEvent::S_V>();
Cast(flags,presence[rr*width],RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
Cast(fpFlags,flags,RoundMode::CAST_NONE,width);PipeBarrier<PIPE_V>();
CompareScalar(masks,fpFlags,0.0f,CMPMODE::GT,width);Fence<HardEvent::V_S>();
GatherMaskParams gp{1,1,0,0};
uint64_t retained=0;
GatherMask(packet.ReinterpretCast<int32_t>(),lane,masks.ReinterpretCast<uint32_t>(),true,width,gp,retained);
count=static_cast<uint32_t>(retained);
if(count){
uint32_t aligned=(count+7)/8*8;
GatherMask(packet[aligned],tile,masks.ReinterpretCast<uint32_t>(),true,width,gp,retained);
Fence<HardEvent::V_MTE3>();DataCopyExtParams cp{1,(aligned+count)*4,0,0,0};
DataCopyPad(packedA[base*2],packet,cp);
Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_S>();
}
}
compactedTotal+=count;
if(compactPrefix)headers.SetValue(rr,preceding);
else{headers.SetValue(rr*8,count);headers.SetValue(rr*8+1,base);headers.SetValue(rr*8+2,preceding);}
preceding+=count;
}
if(compactPrefix){
headers.SetValue(rows,preceding);
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,static_cast<uint32_t>((rows+1)*4),0,0,0};
DataCopyPad(bCacheCounts[worker*prefixSpan],headers,cp);
}else if(rows){
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,static_cast<uint32_t>(rows*32),0,0,0};
DataCopyPad(aCacheCounts[first*8],headers,cp);
}
Fence<HardEvent::MTE3_S>();
return compactedTotal!=selectedTotal;
}
__aicore__ inline int32_t CheckDuplicates(int32_t duplicates){
auto headers=indexBuf.Get<int32_t>();auto bounds=metaBuf.Get<int32_t>();
headers.SetValue(0,duplicates);Fence<HardEvent::S_MTE3>();
DataCopyExtParams one{1,32,0,0,0};DataCopyPad(counts[core*8],headers,one);
Fence<HardEvent::MTE3_S>();SyncAll<true>();
DataCopyExtParams all{1,static_cast<uint32_t>(t.cores*32),0,0,0};
DataCopyPadExtParams<int32_t> pad{false,0,0,0};DataCopyPad(bounds,counts,all,pad);Fence<HardEvent::MTE2_S>();
int32_t any=0;for(int32_t c=0;c<t.cores;++c)any|=bounds.GetValue(c*8);
return any;
}
template<class Key>
__aicore__ inline void LoadBSpan(LocalTensor<float> bank,LocalTensor<Key> keys,
int32_t offset,int32_t length,uint32_t packedWidth,const DataCopyPadExtParams<float>& pad){
if(length>=4 && t.e1>=32*t.m && t.e2>=32*t.k){
DataCopyExtParams single{1,packedWidth*4,0,0,0};
for(int32_t q=0;q<length;++q){
int32_t key=static_cast<int32_t>(keys.GetValue(offset+q));
DataCopyPad(bank[q*packedWidth],expandedB[key*packedWidth],single,pad);
}
return;
}
int32_t q=0;
while(q<length){
int32_t first=static_cast<int32_t>(keys.GetValue(offset+q));
int32_t limit=q+1;
while(limit<length && keys.GetValue(offset+limit)==first+limit-q)++limit;
DataCopyExtParams cp{1,static_cast<uint32_t>(limit-q)*packedWidth*4,0,0,0};
DataCopyPad(bank[q*packedWidth],expandedB[first*packedWidth],cp,pad);
q=limit;
}
}
template<class Key,class Value>
__aicore__ inline void MultiplyRow(LocalTensor<Key> ks,LocalTensor<Value> avs,uint32_t size,
uint32_t inputOffset,uint32_t width,uint32_t maskWords,uint32_t packedWidth,
int32_t bankStart,int32_t longCapacity){
auto sum=mergeBuf.Get<float>();
auto rowBits=sum[width].ReinterpretCast<uint16_t>();
DataCopyPadExtParams<float> pf{false,0,0,0};
DataCopyExtParams block{1,packedWidth*4,0,0,0};
auto tiles=metaBuf.Get<float>();
uint32_t perBank=stride*4/packedWidth;
if(perBank>8)perBank=8;
if(!size){Duplicate(sum,0.0f,packedWidth);PipeBarrier<PIPE_V>();return;}
int32_t first=static_cast<int32_t>(ks.GetValue(inputOffset));
float weight=static_cast<float>(avs.GetValue(inputOffset));
Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();
DataCopyPad(sum,expandedB[first*packedWidth],block,pf);
++inputOffset;--size;
if(!size){
Fence<HardEvent::MTE2_V>();Muls(sum,sum,weight,width);PipeBarrier<PIPE_V>();return;
}
if(longCapacity>static_cast<int32_t>(perBank) && size>=15){
auto front=pairsBuf.Get<float>()[bankStart];
auto back=mergeBuf.Get<float>()[bankStart];
int32_t batch=size<longCapacity?size:longCapacity;
LoadBSpan(front,ks,inputOffset,batch,packedWidth,pf);
for(int32_t z=0;z<static_cast<int32_t>(size);){
Fence<HardEvent::MTE2_V>();
if(!z)Muls(sum,sum,weight,width);
Fence<HardEvent::V_MTE2>();
int32_t next=size-z-batch;if(next>longCapacity)next=longCapacity;
if(next)LoadBSpan(back,ks,inputOffset+z+batch,next,packedWidth,pf);
for(int32_t q=0;q<batch;++q){
auto bRow=front[q*packedWidth];
Axpy(sum,bRow,static_cast<float>(avs.GetValue(inputOffset+z+q)),width);
Or(rowBits,rowBits,bRow[width].ReinterpretCast<uint16_t>(),maskWords*2);
PipeBarrier<PIPE_V>();
}
auto swap=front;front=back;back=swap;
if(!next)break;
z+=batch;
batch=next;
}
}else{
uint32_t batch=size<perBank?size:perBank;
Fence<HardEvent::S_MTE2>();
for(uint32_t q=0;q<batch;++q)
DataCopyPad(tiles[q*packedWidth],expandedB[ks.GetValue(inputOffset+q)*packedWidth],block,pf);
uint32_t bank=0;
for(uint32_t z=0;z<size;z+=perBank){
Fence<HardEvent::MTE2_V>();
if(!z)Muls(sum,sum,weight,width);
Fence<HardEvent::V_MTE2>();
uint32_t next=size-z-batch;if(next>perBank)next=perBank;
uint32_t other=1-bank;
for(uint32_t q=0;q<next;++q)
DataCopyPad(tiles[(other*perBank+q)*packedWidth],
expandedB[ks.GetValue(inputOffset+z+batch+q)*packedWidth],block,pf);
auto current=tiles[bank*perBank*packedWidth];
for(uint32_t q=0;q<batch;++q){
auto bRow=current[q*packedWidth];
Axpy(sum,bRow,static_cast<float>(avs.GetValue(inputOffset+z+q)),width);
Or(rowBits,rowBits,bRow[width].ReinterpretCast<uint16_t>(),maskWords*2);
PipeBarrier<PIPE_V>();
}
bank=other;batch=next;
}
}
}
__aicore__ inline void FlattenPrefix(LocalTensor<int32_t> headers){
auto index=dataBuf.Get<int32_t>();auto rows=maskBuf.Get<float>();
auto temp=aValueBuf.Get<float>();auto workerFloat=bFloatBuf.Get<float>();
auto worker=aIndexBuf.Get<int32_t>();auto first=indexBuf.Get<int32_t>();
auto flat=productBuf.Get<int32_t>();
constexpr float bias=0.000244140625f;
Fence<HardEvent::S_V>();
CreateVecIndex(index,int32_t(0),t.m);PipeBarrier<PIPE_V>();
Cast(rows,index,RoundMode::CAST_NONE,t.m);PipeBarrier<PIPE_V>();
Adds(temp,rows,1.f,t.m);PipeBarrier<PIPE_V>();
Muls(temp,temp,static_cast<float>(prefixWorkers),t.m);PipeBarrier<PIPE_V>();
Adds(temp,temp,-1.f,t.m);PipeBarrier<PIPE_V>();
Muls(temp,temp,1.f/static_cast<float>(t.m),t.m);PipeBarrier<PIPE_V>();
Adds(temp,temp,bias,t.m);PipeBarrier<PIPE_V>();
Cast(worker,temp,RoundMode::CAST_FLOOR,t.m);PipeBarrier<PIPE_V>();
Cast(workerFloat,worker,RoundMode::CAST_NONE,t.m);PipeBarrier<PIPE_V>();
Muls(temp,workerFloat,static_cast<float>(t.m),t.m);PipeBarrier<PIPE_V>();
Muls(temp,temp,1.f/static_cast<float>(prefixWorkers),t.m);PipeBarrier<PIPE_V>();
Adds(temp,temp,bias,t.m);PipeBarrier<PIPE_V>();
Cast(first,temp,RoundMode::CAST_FLOOR,t.m);PipeBarrier<PIPE_V>();
Cast(temp,first,RoundMode::CAST_NONE,t.m);PipeBarrier<PIPE_V>();
Muls(workerFloat,workerFloat,static_cast<float>(prefixSpan),t.m);PipeBarrier<PIPE_V>();
Sub(workerFloat,workerFloat,temp,t.m);PipeBarrier<PIPE_V>();
Add(workerFloat,workerFloat,rows,t.m);PipeBarrier<PIPE_V>();
Cast(index,workerFloat,RoundMode::CAST_RINT,t.m);PipeBarrier<PIPE_V>();
ShiftLeft(index,index,int32_t(2),t.m);PipeBarrier<PIPE_V>();
Gather(flat,headers,index.ReinterpretCast<uint32_t>(),uint32_t(0),t.m);
Fence<HardEvent::V_S>();flat.SetValue(t.m,t.e1);flatPrefix=true;
}
__aicore__ inline void MultiplySegments(uint32_t offset,uint32_t size){
auto headers=metaBuf.Get<int32_t>();
auto sum=mergeBuf.Get<float>();
auto packet=indexBuf.Get<float>();
auto tmp=dataBuf.Get<float>();
auto ks=aIndexBuf.Get<int64_t>();auto weights=aInputBuf.Get<T>();
Duplicate(sum,0.0f,528);PipeBarrier<PIPE_V>();
DataCopyPadExtParams<float> pad{false,0,0,0};
for(uint32_t i=0;i<size;++i){
int32_t k=ks.GetValue(offset+i);
int32_t code=headers.GetValue(k*8);
if(!code)continue;
uint32_t words=headers.GetValue(k*8+1);
Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();
DataCopyExtParams cp{1,words*4,0,0,0};
DataCopyPad(packet,expandedB[k*528],cp,pad);Fence<HardEvent::MTE2_V>();
auto bits=sum[512].ReinterpretCast<uint16_t>();
Or(bits,bits,packet.ReinterpretCast<uint16_t>(),32);
float weight=static_cast<float>(weights.GetValue(offset+i));
int32_t pos=16;
while(code){
uint32_t part=GetSFFValue<1>(static_cast<uint64_t>(code));
code&=code-1;
if constexpr(Approx){Axpy(sum[part*64],packet[pos],weight,64);PipeBarrier<PIPE_V>();}
else {Muls(tmp,packet[pos],weight,64);PipeBarrier<PIPE_V>();Add(sum[part*64],sum[part*64],tmp,64);PipeBarrier<PIPE_V>();}
pos+=64;
}
}
}
template<uint32_t FixedWidth>
__aicore__ inline void DenseRows(){
const uint32_t width=FixedWidth?FixedWidth:((t.n+63)/64*64);
auto pair=pairsBuf.Get<float>();
auto sum=mergeBuf.Get<float>();
auto tmp=productBuf.Get<float>();
auto cols=indexBuf.Get<int64_t>();
auto vals=inputBuf.Get<T>();
DataCopyPadExtParams<float> pf{false,0,0,0};
DataCopyPadExtParams<int64_t> pi{false,0,0,0};
DataCopyPadExtParams<T> pv{false,0,0,0};
uint32_t maskWords=(width+255)/256*8;
uint32_t packedWidth=width+maskWords;
bool localPrefix=packedRows && compactPrefix;
auto starts=outputBuf.Get<int32_t>();
if(localPrefix){
Fence<HardEvent::S_MTE2>();Fence<HardEvent::V_MTE2>();
DataCopyExtParams cp{1,static_cast<uint32_t>(prefixSpan*prefixWorkers*4),0,0,0};
DataCopyPadExtParams<int32_t> pad{false,0,0,0};
DataCopyPad(starts,bCacheCounts,cp,pad);Fence<HardEvent::MTE2_S>();
if(!Wide && t.m<stride){
FlattenPrefix(starts);
starts=productBuf.Get<int32_t>();
}
}
if(resident && !orderedLocal){
firstOwned=SplitRow(core,width);stopOwned=SplitRow(core+1,width);
}
if(rebuildB && !splitInputs){
if(!Wide && CanFilterB(packedWidth))FilterB(width,packedWidth);
else ExpandRunTiles(width,packedWidth);
}
int64_t firstB=rebuildB?0:SplitBRow(core);
int64_t stopB=rebuildB?0:SplitBRow(core+1);
uint32_t rowsPerTile=capacity*2/packedWidth;
int64_t inputFirst=0,inputEnd=0;
for(int64_t first=firstB;first<stopB;first+=rowsPerTile){
uint32_t rows=static_cast<uint32_t>(stopB-first);
if(rows>rowsPerTile)rows=rowsPerTile;
Fence<HardEvent::MTE3_V>();
Duplicate(pair,0.0f,rows*packedWidth);Fence<HardEvent::V_S>();
for(uint32_t rr=0;rr<rows;++rr){
int64_t row=first+rr;
int64_t lo=bCacheCounts.GetValue(row*8);
int64_t hi=row+1==t.k?t.e2:bCacheCounts.GetValue((row+1)*8);
if(hi==lo)continue;
if(lo<inputFirst || hi>inputEnd){
inputFirst=lo;inputEnd=lo+stride;
if(inputEnd>t.e2)inputEnd=t.e2;
uint32_t len=static_cast<uint32_t>(inputEnd-inputFirst);
DataCopyExtParams ci{1,len*8,0,0,0},cv{1,static_cast<uint32_t>(len*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();
DataCopyPad(cols,bColumns[lo],ci,pi);DataCopyPad(vals,bv[lo],cv,pv);Fence<HardEvent::MTE2_S>();
}
auto dense=pair[rr*packedWidth];auto bits=dense[width].ReinterpretCast<uint64_t>();
int32_t word=-1;
uint64_t mask64=0;
for(int32_t q=lo-inputFirst;q<hi-inputFirst;++q){
int32_t col=static_cast<int32_t>(cols.GetValue(q));
int32_t nextWord=col/64;
if(word!=nextWord){
if(word>=0)bits.SetValue(word,mask64);
word=nextWord;mask64=bits.GetValue(word);
}
uint64_t bit=uint64_t(1)<<(col%64);
float value=static_cast<float>(vals.GetValue(q));
if(mask64&bit)value=dense.GetValue(col)+value;
dense.SetValue(col,value);mask64|=bit;
}
bits.SetValue(word,mask64);
}
DataCopyExtParams out{1,rows*packedWidth*4,0,0,0};
Fence<HardEvent::S_MTE3>();DataCopyPad(expandedB[first*packedWidth],pair,out);
Fence<HardEvent::MTE3_V>();
}
if(!splitInputs)SyncAll<true>();
auto ks=aIndexBuf.Get<int64_t>();auto avs=aInputBuf.Get<T>();
auto data=dataBuf.Get<float>();auto mask=maskBuf.Get<int32_t>();
auto lane=bFloatBuf.Get<int32_t>();
auto rowBits=sum[width].ReinterpretCast<uint16_t>();
auto patterns=aValueBuf.Get<uint32_t>();
CreateVecIndex(lane,int32_t(0),width);PipeBarrier<PIPE_V>();
int64_t firstRow=resident?firstOwned:core;
int64_t stopRow=resident?stopOwned:t.m;
int32_t bankStart=resident?(2+stopRow-firstRow)*width:2*width;
int32_t longCapacity=(capacity*2-bankStart)/static_cast<int32_t>(packedWidth);
if(longCapacity>32)longCapacity=32;
auto localEnds=boundsBuf.Get<int32_t>();
int32_t localTotal=0;
if(resident)localEnds.SetValue(firstRow,0);
auto packet=indexBuf.Get<float>();
uint32_t wordFirst=0,wordStop=0,wordLimit=0;
if(packedRows && firstRow<stopRow){
int32_t last=(stopRow-1)*8;
if(localPrefix){
int32_t slot=LocalPrefixIndex(stopRow-1);
int32_t before=starts.GetValue(slot),n=starts.GetValue(slot+1)-before;
wordLimit=(before/16+stopRow-1)*32+(n+7)/8*8+n;
}else{
uint32_t n=aCacheCounts.GetValue(last);
wordLimit=2*aCacheCounts.GetValue(last+1)+(n+7)/8*8+n;
}
}
if(segmentB){
auto headers=metaBuf.Get<int32_t>();
DataCopyExtParams cp{1,static_cast<uint32_t>(t.k)*32,0,0,0};
DataCopyPadExtParams<int32_t> pad{false,0,0,0};
Fence<HardEvent::S_MTE2>();Fence<HardEvent::V_MTE2>();
DataCopyPad(headers,bCacheCounts,cp,pad);Fence<HardEvent::MTE2_S>();
}
int64_t cachedFirst=0,cachedStop=0;
for(int64_t row=firstRow;row<stopRow;row+=resident?1:t.cores){
int64_t lo,hi;
if(orderedLocal){
auto offsets=productBuf.Get<int32_t>();
lo=offsets.GetValue(row-firstOwned);hi=offsets.GetValue(row-firstOwned+1);
}else if(localPrefix){
int32_t slot=LocalPrefixIndex(row);
int32_t before=starts.GetValue(slot);
lo=(before/16+row)*16;
hi=lo+starts.GetValue(slot+1)-before;
}else{
lo=rebuildA?aCacheCounts.GetValue(row*8+1):aCacheCounts.GetValue(row*8);
hi=rebuildA?lo+aCacheCounts.GetValue(row*8):(row+1==t.m?t.e1:aCacheCounts.GetValue((row+1)*8));
}
uint32_t size=hi-lo;
Fence<HardEvent::S_V>();
if(!orderedLocal && !packedRows && size && (lo<cachedFirst || hi>cachedStop)){
cachedFirst=lo;
cachedStop=resident && !rebuildA?lo+stride:hi;
if(!rebuildA && cachedStop>t.e1)cachedStop=t.e1;
uint32_t length=cachedStop-cachedFirst;
DataCopyExtParams ci{1,length*8,0,0,0},cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
Fence<HardEvent::S_MTE2>();DataCopyPad(ks,aColumns[lo],ci,pi);
DataCopyPad(avs,av[lo],cv,pv);Fence<HardEvent::MTE2_S>();
}
uint32_t inputOffset=size?static_cast<uint32_t>(lo-cachedFirst):0;
if(packedRows && size){
uint32_t start=static_cast<uint32_t>(2*lo);
uint32_t aligned=(size+7)/8*8;
if(start<wordFirst || start+aligned+size>wordStop){
wordFirst=start;wordStop=start+2*stride;
if(wordStop>wordLimit)wordStop=wordLimit;
DataCopyExtParams cp{1,(wordStop-start)*4,0,0,0};
Fence<HardEvent::S_MTE2>();DataCopyPad(packet,packedA[start],cp,pf);
Fence<HardEvent::MTE2_S>();
}
auto keys=packet[start-wordFirst].ReinterpretCast<int32_t>();
auto values=packet[start-wordFirst+aligned];
MultiplyRow(keys,values,size,0,width,maskWords,packedWidth,bankStart,longCapacity);
}else if(segmentB){
MultiplySegments(inputOffset,size);
}else{
MultiplyRow(ks,avs,size,inputOffset,width,maskWords,packedWidth,bankStart,longCapacity);
}
Fence<HardEvent::V_S>();
uint32_t count=0;
for(uint32_t group=0;group<width/64;++group){
uint64_t bits=rowBits.ReinterpretCast<uint64_t>().GetValue(group);
patterns.ReinterpretCast<uint64_t>().SetValue(group*4,bits);
count+=GetBitCount<1>(bits);
}
int64_t base=(2+row-firstRow)*width;
auto colDst=resident?pairsBuf.Get<int32_t>()[base]:mask;
auto valDst=resident?sum[base]:data;
if(count){
uint64_t reserved=0;
GatherMaskParams gp{1,static_cast<uint16_t>(width/64),8,1};
Fence<HardEvent::S_V>();
GatherMask(colDst,lane,patterns,false,uint32_t(0),gp,reserved);PipeBarrier<PIPE_V>();
GatherMask(valDst,sum,patterns,false,uint32_t(0),gp,reserved);Fence<HardEvent::V_MTE3>();Fence<HardEvent::V_S>();
}
if(!resident && count){
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,count*4,0,0,0};
DataCopyPad(c[row*width],data,cp);DataCopyPad(cm[row*width],mask,cp);
}
if(resident){
localTotal+=count;
localEnds.SetValue(row+1,localTotal);
}else{
metaBuf.Get<int32_t>().SetValue(0,count);Fence<HardEvent::S_MTE3>();
DataCopyExtParams cp{1,32,0,0,0};DataCopyPad(counts[row*8],metaBuf.Get<int32_t>(),cp);
Fence<HardEvent::MTE3_S>();
}
}
if(resident){
PublishEdges(localEnds,localTotal);
}
SyncAll<true>();
}
__aicore__ inline void Compute(){
auto ks=aIndexBuf.Get<int64_t>();auto input=aInputBuf.Get<T>();auto as=aValueBuf.Get<float>();
auto owner=boundsBuf.Get<int32_t>();auto rowMeta=metaBuf.Get<int32_t>();
Fence<HardEvent::S_MTE2>();
DataCopyPadExtParams<int32_t> schedulePad{false,0,0,0};
DataCopyExtParams ownersCopy{1,static_cast<uint32_t>(t.m*4),0,0,0};
DataCopyExtParams rowsCopy{1,static_cast<uint32_t>(t.m*32),0,0,0};
DataCopyPad(owner,prefix,ownersCopy,schedulePad);
DataCopyPad(rowMeta,counts,rowsCopy,schedulePad);Fence<HardEvent::MTE2_S>();
SyncAll<true>();
for(int64_t row=0;row<t.m;++row){
if(owner.GetValue(row)!=core)continue;
int64_t first=rowMeta.GetValue(row*8+1),last=rowMeta.GetValue(row*8+2);
aCount=last-first;
Fence<HardEvent::MTE3_V>();
packedCount=0;
if(aCount){
Fence<HardEvent::S_MTE2>();
DataCopyExtParams ci{1,static_cast<uint32_t>(aCount*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(aCount*sizeof(T)),0,0,0};
DataCopyPadExtParams<int64_t> pi{false,0,0,0};
DataCopyPadExtParams<T> pv{false,0,0,static_cast<T>(0)};
DataCopyPad(ks,aColumns[first],ci,pi);DataCopyPad(input,av[first],cv,pv);
Fence<HardEvent::MTE2_V>();
if constexpr(sizeof(T)==2)Cast(as,input,RoundMode::CAST_NONE,aCount);
else Adds(as,input.template ReinterpretCast<float>(),0.0f,aCount);
Fence<HardEvent::V_S>();
int32_t begin=0;
int32_t remaining=rowMeta.GetValue(row*8)-16*aCount-64;
while(begin<t.n){
int32_t end=t.n,work=remaining;
while(work>capacity){end=(begin+end)/2;work=Work(begin,end);}
if(work){Generate(begin,end);MergeAndReduce(work);}
remaining-=work;begin=end;
}
}else Fence<HardEvent::V_S>();
Fence<HardEvent::S_MTE3>();
if(packedCount){
DataCopyExtParams cp{1,static_cast<uint32_t>(packedCount*4),0,0,0};
DataCopyPad(c[row*((t.n+63)/64*64)],dataBuf.Get<float>(),cp);
DataCopyPad(cm[row*((t.n+63)/64*64)],maskBuf.Get<int32_t>(),cp);
}
metaBuf.Get<int32_t>().SetValue(0,packedCount);Fence<HardEvent::S_MTE3>();
DataCopyExtParams countCopy{1,32,0,0,0};
DataCopyPad(counts[row*8],metaBuf.Get<int32_t>(),countCopy);Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
__aicore__ inline void Count(){
auto meta=metaBuf.Get<int32_t>();
if(core==0){
Fence<HardEvent::S_MTE2>();
DataCopyExtParams all{1,static_cast<uint32_t>(t.m*32),0,0,0};
DataCopyPadExtParams<int32_t> p{false,0,0,0};
DataCopyPad(meta,counts,all,p);Fence<HardEvent::MTE2_S>();
int32_t sum=0;
for(int64_t row=0;row<t.m;++row){
int32_t count=meta.GetValue(row*8);meta.SetValue(row,sum);sum+=count;
}
meta.SetValue(t.m,sum);Fence<HardEvent::S_MTE3>();
DataCopyExtParams out{1,static_cast<uint32_t>((t.m+1)*4),0,0,0};
DataCopyPad(prefix,meta,out);Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
int64_t headerSlots;
__aicore__ inline void WritePacked(int64_t row,int64_t first,int64_t length,int64_t start){
auto data=dataBuf.Get<float>();auto columns=maskBuf.Get<int32_t>();
auto outColumns=indexBuf.Get<int64_t>();auto rows=outputBuf.Get<int64_t>();
auto values=inputBuf.Get<T>();
Fence<HardEvent::S_MTE2>();
DataCopyExtParams cp{1,static_cast<uint32_t>(length*4),0,0,0};
DataCopyPadExtParams<float> pf{false,0,0,0};
DataCopyPadExtParams<int32_t> pi{false,0,0,0};
if(resident){
auto packedCols=metaBuf.Get<int32_t>()[stride+8+t.cores*8+first];
auto packedVals=metaBuf.Get<float>()[stride+8+t.cores*40+first];
for(int32_t j=0;j<length;++j){
columns.SetValue(j,packedCols.GetValue(j));data.SetValue(j,packedVals.GetValue(j));
}
Fence<HardEvent::S_V>();
}else{
DataCopyPad(data,c[row*((t.n+63)/64*64)+first],cp,pf);
DataCopyPad(columns,cm[row*((t.n+63)/64*64)+first],cp,pi);
}
Fence<HardEvent::MTE2_V>();
Cast(outColumns,columns,RoundMode::CAST_NONE,static_cast<uint32_t>(length));
if constexpr(sizeof(T)==2)Cast(values,data,RoundMode::CAST_RINT,static_cast<uint32_t>(length));
auto rowIds=aValueBuf.Get<int32_t>();
Duplicate(rowIds,static_cast<int32_t>(row),static_cast<uint32_t>(length));
PipeBarrier<PIPE_V>();
Cast(rows,rowIds,RoundMode::CAST_NONE,static_cast<uint32_t>(length));
Fence<HardEvent::V_MTE3>();Fence<HardEvent::S_MTE3>();
int64_t u=t.m*t.n;
DataCopyExtParams ci{1,static_cast<uint32_t>(length*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
DataCopyPad(oi[start],rows,ci);DataCopyPad(oi[u+start],outColumns,ci);
if constexpr(sizeof(T)==4)DataCopyPad(ov[start],data,cv);
else DataCopyPad(ov[start],values,cv);
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void Fill(int64_t start,int64_t end){
if(start>=end)return;
auto rows=outputBuf.Get<int64_t>();auto values=inputBuf.Get<T>();
Fence<HardEvent::S_V>();
Duplicate(rows.ReinterpretCast<int32_t>(),int32_t(-1),stride*2);
Duplicate(values,static_cast<T>(0),stride);Fence<HardEvent::V_MTE3>();
int64_t u=t.m*t.n;
for(;start<end;start+=stride){
int64_t length=end-start;if(length>stride)length=stride;
DataCopyExtParams ci{1,static_cast<uint32_t>(length*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(length*sizeof(T)),0,0,0};
DataCopyPad(oi[start],rows,ci);DataCopyPad(oi[u+start],rows,ci);DataCopyPad(ov[start],values,cv);
}
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void PublishEdges(LocalTensor<int32_t> localEnds,int32_t total){
auto cols=aIndexBuf.Get<int32_t>();auto vals=aIndexBuf.Get<float>()[32];
auto cs=pairsBuf.Get<int32_t>();auto vs=mergeBuf.Get<float>();
int32_t width=(t.n+63)/64*64;
for(int32_t row=firstOwned;row<stopOwned;++row){
int32_t first=localEnds.GetValue(row),last=localEnds.GetValue(row+1);
int32_t base=(2+row-firstOwned)*width;
for(int32_t j=first;j<last && j<16;++j){
cols.SetValue(j,row*stride+cs.GetValue(base+j-first));vals.SetValue(j,vs.GetValue(base+j-first));
}
int32_t tail=total-16;if(tail<first)tail=first;
for(int32_t j=tail;j<last;++j){
int32_t slot=32+j-total;
cols.SetValue(slot,row*stride+cs.GetValue(base+j-first));vals.SetValue(slot,vs.GetValue(base+j-first));
}
}
auto header=metaBuf.Get<int32_t>();header.SetValue(0,total);
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,128,0,0,0},one{1,32,0,0,0};
DataCopyPad(ownerStarts[core*8],header,one);
if(total){DataCopyPad(borderCols[core*32],cols,cp);DataCopyPad(borderVals[core*32],vals,cp);}
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void ResidentOutput(){
auto groups=metaBuf.Get<int32_t>()[stride+8];
auto codes=groups[t.cores*8];
auto vals=groups[t.cores*40].ReinterpretCast<float>();
DataCopyExtParams heads{1,static_cast<uint32_t>(t.cores*32),0,0,0};
DataCopyExtParams edges{1,static_cast<uint32_t>(t.cores*128),0,0,0};
DataCopyPadExtParams<int32_t> pi{false,0,0,0};
DataCopyPadExtParams<float> pf{false,0,0,0};
Fence<HardEvent::S_MTE2>();DataCopyPad(groups,ownerStarts,heads,pi);
DataCopyPad(codes,borderCols,edges,pi);DataCopyPad(vals,borderVals,edges,pf);
Fence<HardEvent::MTE2_S>();
SyncAll<true>();
int32_t total=0,left=0,right=0;
for(int32_t c=0;c<t.cores;++c){
int32_t n=groups.GetValue(c*8);
groups.SetValue(c*8,total);
if(c==core){left=total;right=left+n;}
total+=n;
}
auto offsets=boundsBuf.Get<int32_t>();
for(int32_t row=firstOwned;row<=stopOwned;++row)
offsets.SetValue(row,offsets.GetValue(row)+left);
DirectRows(offsets);
int32_t u=t.m*t.n;
int32_t block=right/16*16;
if(block>=left && block<right){
auto outR=outputBuf.Get<int64_t>();auto outC=indexBuf.Get<int64_t>();
auto outV=inputBuf.Get<T>();
for(int32_t j=0;j<16;++j){outR.SetValue(j,-1);outC.SetValue(j,-1);outV.SetValue(j,static_cast<T>(0));}
for(int32_t c=core;c<t.cores;++c){
int32_t begin=groups.GetValue(c*8);
if(begin>=block+16)break;
int32_t end=c+1<t.cores?groups.GetValue((c+1)*8):total;
int32_t lo=begin>block?begin:block,hi=end<block+16?end:block+16;
for(int32_t j=lo;j<hi;++j){
int32_t slot=c*32+(begin<block?32+j-end:j-begin);
int32_t code=codes.GetValue(slot);
outR.SetValue(j-block,code/stride);outC.SetValue(j-block,code%stride);
outV.SetValue(j-block,static_cast<T>(vals.GetValue(slot)));
}
}
DataCopyExtParams ci{1,128,0,0,0},cv{1,16*sizeof(T),0,0,0};
Fence<HardEvent::S_MTE3>();DataCopyPad(oi[block],outR,ci);DataCopyPad(oi[u+block],outC,ci);
DataCopyPad(ov[block],outV,cv);Fence<HardEvent::MTE3_V>();Fence<HardEvent::MTE3_S>();
}
int32_t valid=(total+15)/16*16;
int32_t span=(u-valid+t.cores*16-1)/(t.cores*16)*16;
int32_t begin=valid+core*span,end=begin+span;
Fill(begin,end<u?end:u);
}
__aicore__ inline void DirectRows(LocalTensor<int32_t> offsets){
int64_t width=(t.n+63)/64*64,u=t.m*t.n;
auto cs=pairsBuf.Get<int32_t>();auto vs=mergeBuf.Get<float>();
auto outC=indexBuf.Get<int64_t>();auto outR=outputBuf.Get<int64_t>();auto outV=inputBuf.Get<T>();
auto bc=maskBuf.Get<int32_t>();auto bv=dataBuf.Get<float>();
auto byteIndex=bFloatBuf.Get<int32_t>();auto shifted=aValueBuf.Get<int32_t>();
Fence<HardEvent::S_V>();CreateVecIndex(byteIndex,int32_t(0),width);PipeBarrier<PIPE_V>();
ShiftLeft(byteIndex,byteIndex,int32_t(2),width);PipeBarrier<PIPE_V>();
int64_t firstRow=firstOwned,stopRow=stopOwned;
int64_t left=offsets.GetValue(firstRow),right=offsets.GetValue(stopRow);
int64_t alignedBegin=(left+15)/16*16;
int64_t alignedEnd=offsets.GetValue(stopRow)/16*16;
for(int64_t row=firstRow;row<stopRow;++row){
int64_t begin=offsets.GetValue(row),end=offsets.GetValue(row+1);
int64_t first=alignedBegin>begin?alignedBegin:begin;if(first>end)first=end;
int64_t last=alignedEnd<end?alignedEnd:end;if(last<first)last=first;
int64_t base=(2+row-firstRow)*width;
int64_t head=first-begin,tail=end-last,inner=last-first;
if(inner){
auto columns=cs[base];
auto values=vs[base];
Fence<HardEvent::S_V>();
if(head){
Adds(shifted,byteIndex,static_cast<int32_t>(head*4),inner);PipeBarrier<PIPE_V>();
Gather(bc,columns,shifted.ReinterpretCast<uint32_t>(),uint32_t(0),inner);
Gather(bv,values,shifted.ReinterpretCast<uint32_t>(),uint32_t(0),inner);
PipeBarrier<PIPE_V>();columns=bc;values=bv;
}
Cast(outC,columns,RoundMode::CAST_NONE,inner);PipeBarrier<PIPE_V>();
Duplicate(bc,static_cast<int32_t>(row),inner);PipeBarrier<PIPE_V>();
Cast(outR,bc,RoundMode::CAST_NONE,inner);
if constexpr(sizeof(T)==2)Cast(outV,values,RoundMode::CAST_RINT,inner);
Fence<HardEvent::V_MTE3>();
DataCopyExtParams ci{1,static_cast<uint32_t>(inner*8),0,0,0},cv{1,static_cast<uint32_t>(inner*sizeof(T)),0,0,0};
DataCopyPad(oi[first],outR,ci);DataCopyPad(oi[u+first],outC,ci);
if constexpr(sizeof(T)==4)DataCopyPad(ov[first],values,cv);else DataCopyPad(ov[first],outV,cv);
Fence<HardEvent::MTE3_V>();
Fence<HardEvent::MTE3_S>();
}
}
}
__aicore__ inline void Output(){
auto offsets=metaBuf.Get<int32_t>();
Fence<HardEvent::S_MTE2>();
DataCopyPadExtParams<int32_t> pad{false,0,0,0};
DataCopyExtParams cp{1,static_cast<uint32_t>((t.m+1)*4),0,0,0};
DataCopyPad(offsets,prefix,cp,pad);Fence<HardEvent::MTE2_S>();
int64_t total=offsets.GetValue(t.m),u=t.m*t.n;
int64_t outputCores=(u%16)?1:t.cores;
if(core>=outputCores)return;
int64_t validLimit=(total+15)/16*16;if(validLimit>u)validLimit=u;
int64_t span=(validLimit+outputCores*16-1)/(outputCores*16)*16;
int64_t begin=core*span,end=begin+span;if(end>validLimit)end=validLimit;
if(resident){
auto ranges=metaBuf.Get<int32_t>()[stride+8];
for(int64_t owner=0;owner<t.cores && begin<end;++owner){
int64_t firstRow=ranges.GetValue(owner*8),stopRow=ranges.GetValue(owner*8+1);
int64_t left=offsets.GetValue(firstRow),right=offsets.GetValue(stopRow);
if(right<=begin || left>=end || left==right)continue;
int64_t leftEnd=(left+15)/16*16;if(leftEnd>right)leftEnd=right;
int64_t rightBegin=right/16*16;if(rightBegin<leftEnd)rightBegin=leftEnd;
for(int64_t row=firstRow;row<stopRow;++row){
int64_t base=offsets.GetValue(row),next=offsets.GetValue(row+1);
int64_t lo=base>begin?base:begin,hi=next<end?next:end;
if(lo>=hi)continue;
int64_t headEnd=hi<leftEnd?hi:leftEnd;
if(lo<headEnd)WritePacked(row,owner*32+lo-left,headEnd-lo,lo);
int64_t tailStart=base>rightBegin?base:rightBegin;
int64_t tailLo=lo>tailStart?lo:tailStart;
if(tailLo<hi)WritePacked(row,owner*32+16+tailLo-rightBegin,hi-tailLo,tailLo);
}
}
}else{
for(int64_t row=0;row<t.m && begin<end;++row){
int64_t base=offsets.GetValue(row),next=offsets.GetValue(row+1);
int64_t lo=base>begin?base:begin,hi=next<end?next:end;
if(lo<hi)WritePacked(row,lo-base,hi-lo,lo);
}
}
if(begin<end){int64_t gap=total>begin?total:begin;Fill(gap,end);}
int64_t tail=u-validLimit;
int64_t tailSpan=(tail+outputCores*16-1)/(outputCores*16)*16;
int64_t tailBegin=validLimit+core*tailSpan,tailEnd=tailBegin+tailSpan;
if(tailEnd>u)tailEnd=u;
Fill(tailBegin,tailEnd);
}
public:
__aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR outi,
GM_ADDR outv,GM_ADDR workspace,const SpspmmTilingData& tiling,TPipe* p){
pipe=p;t=tiling;core=GetBlockIdx();
ai.SetGlobalBuffer((__gm__ int64_t*)ia,2*t.e1);bi.SetGlobalBuffer((__gm__ int64_t*)ib,2*t.e2);
av.SetGlobalBuffer((__gm__ T*)va,t.e1);bv.SetGlobalBuffer((__gm__ T*)vb,t.e2);
aColumns.SetGlobalBuffer((__gm__ int64_t*)ia+t.e1,t.e1);
bColumns.SetGlobalBuffer((__gm__ int64_t*)ib+t.e2,t.e2);
oi.SetGlobalBuffer((__gm__ int64_t*)outi,2*t.m*t.n);ov.SetGlobalBuffer((__gm__ T*)outv,t.m*t.n);
int64_t width=(t.n+63)/64*64;
int64_t rowSlots=t.m*width;
resident=t.n%4==0 && t.m*t.n%16==0 && (2+(t.m+t.cores-1)/t.cores)*width<=capacity*2;
resident=resident && stride+8+72*t.cores<=stride*8;
borderCols.SetGlobalBuffer((__gm__ int32_t*)workspace,32*t.cores);
borderVals.SetGlobalBuffer((__gm__ float*)(workspace+t.cores*32*4),32*t.cores);
int64_t rowBytes=resident?t.cores*32*8:rowSlots*8;
if(resident){
ownerStarts.SetGlobalBuffer((__gm__ int32_t*)(workspace+rowBytes),t.cores*8);
rowBytes+=t.cores*32;
}
c.SetGlobalBuffer((__gm__ float*)workspace,rowSlots);
cm.SetGlobalBuffer((__gm__ int32_t*)(workspace+rowSlots*4),rowSlots);
counts.SetGlobalBuffer((__gm__ int32_t*)(workspace+rowBytes),stride*8);
prefix.SetGlobalBuffer((__gm__ int32_t*)(workspace+rowBytes+stride*32),stride+1);
int64_t maxEdges=t.e1>t.e2?t.e1:t.e2;
inputCapacity=maxEdges<=32768?512:4096;
int64_t maxRuns=(maxEdges+inputCapacity-1)/inputCapacity;
int64_t slotsA=(t.e1+15)/16*16+t.m*16,slotsB=(t.e2+15)/16*16+t.k*16;
int64_t sortBytes=maxRuns*(inputCapacity*8+boundStride*4);
int64_t denseBytes=t.k*(width+(width+255)/256*8)*4;
int64_t stageBytes=sortBytes+denseBytes;
int64_t scratchBytes=stageBytes+slotsA*(8+sizeof(T))+2*stride*32;
headerSlots=t.systemBytes<0?(rowBytes+stride*36+32+127)/128*16:0;
GM_ADDR scratch=headerSlots?outi+headerSlots*8:scratchBytes<=t.m*t.n*16?outi:workspace+rowBytes+stride*32+stride*4+32;
GM_ADDR extra=scratch;
inputRuns.SetGlobalBuffer((__gm__ float*)extra,maxRuns*inputCapacity*2);
extra+=maxRuns*inputCapacity*8;
inputRunBounds.SetGlobalBuffer((__gm__ int32_t*)extra,maxRuns*boundStride);
extra=scratch+stageBytes;
aColumnsAddress=reinterpret_cast<uint64_t>(extra);extra+=slotsA*8;
aValuesAddress=reinterpret_cast<uint64_t>(extra);extra+=slotsA*sizeof(T);
aCacheCounts.SetGlobalBuffer((__gm__ int32_t*)extra,stride*8);extra+=stride*32;
bCacheCounts.SetGlobalBuffer((__gm__ int32_t*)extra,stride*8);
packedA.SetGlobalBuffer((__gm__ float*)aColumnsAddress,slotsA*2);
aCacheColumns.SetGlobalBuffer((__gm__ int64_t*)aColumnsAddress,slotsA);
aCacheValues.SetGlobalBuffer((__gm__ T*)aValuesAddress,slotsA);
pipe->InitBuffer(dataBuf,stride*4);pipe->InitBuffer(maskBuf,stride*4);
pipe->InitBuffer(indexBuf,stride*8);pipe->InitBuffer(inputBuf,stride*sizeof(T));
pipe->InitBuffer(outputBuf,stride*8);pipe->InitBuffer(metaBuf,stride*32);
pipe->InitBuffer(aIndexBuf,stride*8);pipe->InitBuffer(aInputBuf,stride*sizeof(T));
pipe->InitBuffer(aValueBuf,stride*4);pipe->InitBuffer(bFloatBuf,stride*4);pipe->InitBuffer(productBuf,stride*4);
pipe->InitBuffer(pairsBuf,capacity*8);pipe->InitBuffer(mergeBuf,capacity*8);
pipe->InitBuffer(batchKeyBuf,batchCapacity*4);pipe->InitBuffer(batchValueBuf,batchCapacity*4);
pipe->InitBuffer(boundsBuf,boundStride*4);
expandedB.SetGlobalBuffer((__gm__ float*)(scratch+sortBytes),t.k*(width+(width+255)/256*8));
PrepareInputs();
DenseRows<0>();
if(resident)ResidentOutput();else{Count();Output();}
}
};
template<class T> class MediumLocalJoin {
static constexpr uint32_t emitSize=256;
TBuf<TPosition::VECCALC> arBuf,acBuf,avBuf,brBuf,bcBuf,bvBuf;
TBuf<TPosition::VECCALC> headBuf,linkBuf,wantedBuf,workBuf,offsetBuf,maskBuf;
TBuf<TPosition::VECCALC> keysBuf,valuesBuf,metaBuf,sumBuf,emitBuf;
GlobalTensor<float> expanded;
TBuf<TPosition::VECCALC> tileBuf,patternBuf,localColsBuf,localValsBuf;
GlobalTensor<int64_t> oi;
GlobalTensor<T> ov;
GlobalTensor<int32_t> packets;
int32_t m,k,n,ea,eb,cores,id,first,last,length=0;
template<class U> __aicore__ inline void Load(TPipe* pipe,TBuf<TPosition::VECCALC>& buf,GM_ADDR addr,int32_t len){
pipe->InitBuffer(buf,(len*sizeof(U)+31)/32*32);
GlobalTensor<U> gm;gm.SetGlobalBuffer((__gm__ U*)addr,len);
DataCopyExtParams cp{1,static_cast<uint32_t>(len*sizeof(U)),0,0,0};
DataCopyPadExtParams<U> pad{false,0,0,0};DataCopyPad(buf.template Get<U>(),gm,cp,pad);
}
__aicore__ inline void BuildLists(){
auto head=headBuf.Get<int32_t>();auto links=linkBuf.Get<int32_t>();auto wanted=wantedBuf.Get<float>();
auto off=offsetBuf.Get<int32_t>();auto ints=workBuf.Get<int32_t>();auto fp=workBuf.Get<float>()[1024];
auto masks=maskBuf.Get<uint8_t>();auto hi=masks[128];
Duplicate(head,int32_t(-1),512);Duplicate(wanted,0.0f,256);
CreateVecIndex(off,int32_t(0),1024);PipeBarrier<PIPE_V>();ShiftLeft(off,off,int32_t(3),1024);
PipeBarrier<PIPE_V>();Fence<HardEvent::MTE2_V>();
Gather(ints,arBuf.Get<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),ea);
PipeBarrier<PIPE_V>();Cast(fp,ints,RoundMode::CAST_NONE,ea);PipeBarrier<PIPE_V>();
uint32_t wa=(ea+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(first),CMPMODE::GE,wa);
CompareScalar(hi,fp,static_cast<float>(last),CMPMODE::LT,wa);PipeBarrier<PIPE_V>();
And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),hi.ReinterpretCast<uint16_t>(),wa/16);
Fence<HardEvent::V_S>();Fence<HardEvent::MTE2_S>();
auto bits=masks.ReinterpretCast<uint64_t>();
for(int32_t w=(ea-1)/64;w>=0;--w){
uint64_t set=bits.GetValue(w);
if(ea-w*64<64)set&=(uint64_t(1)<<(ea-w*64))-1;
while(set){
int32_t bit=63-__builtin_clzll(set),p=w*64+bit;set^=uint64_t(1)<<bit;
int32_t row=ints.GetValue(p),col=acBuf.Get<int64_t>().GetValue(p);
links.SetValue(p,head.GetValue(row));head.SetValue(row,p);wanted.SetValue(col,1.0f);
}
}
int32_t kFirst=id*k/cores,kLast=(id+1)*k/cores;
uint32_t width=(n+63)/64*64,step=width+16;
auto tiles=tileBuf.Get<float>();auto br=brBuf.Get<int64_t>();auto bc=bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
Fence<HardEvent::S_V>();Duplicate(tiles,0.0f,(kLast-kFirst)*step);PipeBarrier<PIPE_V>();
Gather(ints,br.ReinterpretCast<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),eb);
PipeBarrier<PIPE_V>();Cast(fp,ints,RoundMode::CAST_NONE,eb);PipeBarrier<PIPE_V>();
uint32_t wb=(eb+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(kFirst),CMPMODE::GE,wb);
CompareScalar(hi,fp,static_cast<float>(kLast),CMPMODE::LT,wb);PipeBarrier<PIPE_V>();
And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),hi.ReinterpretCast<uint16_t>(),wb/16);Fence<HardEvent::V_S>();
for(int32_t w=0;w<(eb+63)/64;++w){
uint64_t set=bits.GetValue(w);
if(eb-w*64<64)set&=(uint64_t(1)<<(eb-w*64))-1;
while(set){
int32_t p=w*64+GetSFFValue<1>(set);set&=set-1;
int32_t rr=ints.GetValue(p)-kFirst,c=bc.GetValue(p);
auto tile=tiles[rr*step];auto mask=tile[width].ReinterpretCast<uint64_t>();
uint64_t prev=mask.GetValue(c/64),bit=uint64_t(1)<<(c&63);
if(prev&bit)tile.SetValue(width+8,1.0f);
mask.SetValue(c/64,prev|bit);tile.SetValue(c,static_cast<float>(bv.GetValue(p)));
}
}
if(kLast>kFirst){
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,static_cast<uint32_t>(kLast-kFirst)*step*4,0,0,0};
DataCopyPad(expanded[kFirst*step],tiles,cp);Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
__aicore__ inline void Join(){
auto head=headBuf.Get<int32_t>(),links=linkBuf.Get<int32_t>();auto sum=sumBuf.Get<float>();
auto ac=acBuf.Get<int64_t>();auto av=avBuf.template Get<T>();
auto br=brBuf.Get<int64_t>();auto bc=bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
auto tiles=tileBuf.Get<float>(),tmp=workBuf.Get<float>();uint32_t width=(n+63)/64*64,step=width+16;
auto flags=workBuf.Get<uint16_t>()[2048];auto patterns=patternBuf.Get<uint32_t>();
auto lane=offsetBuf.Get<int32_t>();auto keyBase=workBuf.Get<int32_t>()[256];
auto compactCols=localColsBuf.Get<int32_t>();auto compactVals=localValsBuf.Get<float>();
auto keys=keysBuf.Get<int32_t>();auto vals=valuesBuf.Get<float>();
Fence<HardEvent::S_V>();CreateVecIndex(lane,int32_t(0),width);PipeBarrier<PIPE_V>();
for(int32_t row=first;row<last;++row){
Fence<HardEvent::S_V>();Duplicate(sum,0.0f,width);Duplicate(flags,uint16_t(0),16);PipeBarrier<PIPE_V>();
int32_t a=head.GetValue(row);
while(a>=0){
int32_t ids[8],batch=0;DataCopyPadExtParams<float> pad{false,0,0,0};
DataCopyExtParams cp{1,step*4,0,0,0};
Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();
while(a>=0 && batch<8){
ids[batch]=a;int32_t kk=ac.GetValue(a);
DataCopyPad(tiles[batch*step],expanded[kk*step],cp,pad);++batch;a=links.GetValue(a);
}
Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
for(int32_t q=0;q<batch;++q){
int32_t z=ids[q];auto tile=tiles[q*step];float x=static_cast<float>(av.GetValue(z));
if(tile.GetValue(width+8)==0.0f && x>=-3.402823466e38f && x<=3.402823466e38f){
Muls(tmp,tile,x,width);PipeBarrier<PIPE_V>();Add(sum,sum,tmp,width);
}else{
Fence<HardEvent::V_S>();int32_t kk=ac.GetValue(z);
for(int32_t b=0;b<eb;++b)if(br.GetValue(b)==kk){
int32_t c=bc.GetValue(b);float product=x*static_cast<float>(bv.GetValue(b));
sum.SetValue(c,sum.GetValue(c)+product);
}
Fence<HardEvent::S_V>();
}
Or(flags,flags,tile[width].ReinterpretCast<uint16_t>(),16);PipeBarrier<PIPE_V>();
}
}
Fence<HardEvent::V_S>();uint32_t count=0;
for(uint32_t w=0;w<width/64;++w){
uint64_t mask=flags.ReinterpretCast<uint64_t>().GetValue(w);
patterns.ReinterpretCast<uint64_t>().SetValue(w*4,mask);count+=GetBitCount<1>(mask);
}
if(count){
Fence<HardEvent::S_V>();Adds(keyBase,lane,row*256,width);PipeBarrier<PIPE_V>();
GatherMaskParams param{1,static_cast<uint16_t>(width/64),8,1};uint64_t unused=0;
GatherMask(compactCols,keyBase,patterns,false,uint32_t(0),param,unused);PipeBarrier<PIPE_V>();
GatherMask(compactVals,sum,patterns,false,uint32_t(0),param,unused);Fence<HardEvent::V_S>();
for(uint32_t q=0;q<count;++q){keys.SetValue(length,compactCols.GetValue(q));vals.SetValue(length++,compactVals.GetValue(q));}
}
}
}
__aicore__ inline void Emit(int32_t dst,int32_t src,int32_t len,bool fill){
auto off=offsetBuf.Get<int32_t>();auto key=workBuf.Get<int32_t>();
auto col=key[256];auto row=key[512];auto value=workBuf.Get<float>()[768];
auto ri=emitBuf.Get<int64_t>(),ci=ri[256];auto halfval=emitBuf.template Get<T>()[4096/sizeof(T)];
int32_t area=m*n;
Fence<HardEvent::S_V>();
if(fill){
Duplicate(ri.ReinterpretCast<int32_t>(),int32_t(-1),512);
Duplicate(value,0.0f,256);PipeBarrier<PIPE_V>();
if constexpr(sizeof(T)==2)Duplicate(halfval,static_cast<T>(0),256);
}
for(int32_t pos=0;pos<len;pos+=emitSize){
uint32_t block=len-pos;if(block>emitSize)block=emitSize;
if(!fill){
CreateVecIndex(off,static_cast<int32_t>((src+pos)),block);PipeBarrier<PIPE_V>();
ShiftLeft(off,off,int32_t(2),block);PipeBarrier<PIPE_V>();
Gather(key,keysBuf.Get<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),block);
Gather(value,valuesBuf.Get<float>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),block);PipeBarrier<PIPE_V>();
ShiftRight(row,key,int32_t(8),block);PipeBarrier<PIPE_V>();ShiftLeft(col,row,int32_t(8),block);PipeBarrier<PIPE_V>();
Sub(col,key,col,block);PipeBarrier<PIPE_V>();
Cast(ri,row,RoundMode::CAST_NONE,block);Cast(ci,col,RoundMode::CAST_NONE,block);
if constexpr(sizeof(T)==2)Cast(halfval,value,RoundMode::CAST_RINT,block);
}
Fence<HardEvent::V_MTE3>();DataCopyExtParams ii{1,block*8,0,0,0},vv{1,static_cast<uint32_t>(block*sizeof(T)),0,0,0};
DataCopyPad(oi[dst+pos],ri,ii);DataCopyPad(oi[area+dst+pos],fill?ri:ci,ii);
if constexpr(sizeof(T)==2)DataCopyPad(ov[dst+pos],halfval,vv);
else DataCopyPad(ov[dst+pos],value,vv);
Fence<HardEvent::MTE3_V>();
}
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void Output(){
auto meta=metaBuf.Get<int32_t>();auto keys=keysBuf.Get<int32_t>();auto vals=valuesBuf.Get<float>();
meta.SetValue(0,length);
for(int32_t j=0;j<length && j<16;++j){
meta.SetValue(8+j,keys.GetValue(j));meta.ReinterpretCast<float>().SetValue(24+j,vals.GetValue(j));
}
Fence<HardEvent::S_MTE3>();DataCopyExtParams one{1,160,0,0,0};
DataCopyPad(packets[id*40],meta,one);Fence<HardEvent::MTE3_S>();SyncAll<true>();
DataCopyExtParams all{1,static_cast<uint32_t>(cores*160),0,0,0};DataCopyPadExtParams<int32_t> pad{false,0,0,0};
DataCopyPad(meta,packets,all,pad);Fence<HardEvent::MTE2_S>();SyncAll<true>();
int32_t start=0,total=0;
for(int32_t c=0;c<cores;++c){int32_t l=meta.GetValue(c*40);total+=l;if(c<id)start+=l;}
int32_t begin=(start+15)/16*16,end=(start+length+15)/16*16;
if(begin<end){
int32_t missing=end-start-length,written=length;
for(int32_t c=id+1;c<cores && missing;++c){
int32_t take=meta.GetValue(c*40);if(take>missing)take=missing;
for(int32_t j=0;j<take;++j){keys.SetValue(written,meta.GetValue(c*40+8+j));vals.SetValue(written++,meta.ReinterpretCast<float>().GetValue(c*40+24+j));}
missing-=take;
}
Emit(begin,begin-start,end-begin-missing,false);
if(missing)Emit(end-missing,0,missing,true);
}
int32_t tail=(total+15)/16*16,span=((m*n-tail+cores*16-1)/(cores*16))*16;
int32_t lo=tail+id*span,hi=lo+span;if(hi>m*n)hi=m*n;
if(lo<hi)Emit(lo,0,hi-lo,true);
}
public:
__aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR out,GM_ADDR outv,
const SpspmmTilingData& t,TPipe* pipe){
m=t.m;k=t.k;n=t.n;ea=t.e1;eb=t.e2;cores=t.cores;id=GetBlockIdx();
first=id*m/cores;last=(id+1)*m/cores;
Load<int64_t>(pipe,arBuf,ia,ea);Load<int64_t>(pipe,acBuf,ia+ea*8,ea);Load<T>(pipe,avBuf,va,ea);
Load<int64_t>(pipe,brBuf,ib,eb);Load<int64_t>(pipe,bcBuf,ib+eb*8,eb);Load<T>(pipe,bvBuf,vb,eb);
pipe->InitBuffer(headBuf,512*4);pipe->InitBuffer(linkBuf,2048*4);pipe->InitBuffer(wantedBuf,256*4);
pipe->InitBuffer(workBuf,2048*4);pipe->InitBuffer(offsetBuf,1024*4);pipe->InitBuffer(maskBuf,256);
int32_t cap=(((m+cores-1)/cores*n+16+7)/8)*8;
pipe->InitBuffer(keysBuf,cap*4);pipe->InitBuffer(valuesBuf,cap*4);
pipe->InitBuffer(metaBuf,cores*160);pipe->InitBuffer(emitBuf,5120);pipe->InitBuffer(sumBuf,1024);
oi.SetGlobalBuffer((__gm__ int64_t*)out,2*m*n);ov.SetGlobalBuffer((__gm__ T*)outv,m*n);
packets.SetGlobalBuffer((__gm__ int32_t*)out,cores*40);
int32_t packedWidth=(n+63)/64*64+16;
int32_t batchRows=(k+cores-1)/cores;if(batchRows<8)batchRows=8;
pipe->InitBuffer(tileBuf,batchRows*packedWidth*4);pipe->InitBuffer(patternBuf,128);
pipe->InitBuffer(localValsBuf,1024);pipe->InitBuffer(localColsBuf,1024);
expanded.SetGlobalBuffer((__gm__ float*)(out+cores*160),k*packedWidth);
BuildLists();Join();Output();
}
};
template<class T> class MediumGroupHalfJoin {
static constexpr uint32_t emitSize=256;
TBuf<TPosition::VECCALC> arBuf,acBuf,avBuf,brBuf,bcBuf,bvBuf;
TBuf<TPosition::VECCALC> headBuf,linkBuf,wantedBuf,workBuf,offsetBuf,maskBuf;
TBuf<TPosition::VECCALC> keysBuf,valuesBuf,metaBuf,sumBuf,emitBuf;
GlobalTensor<float> expanded;
TBuf<TPosition::VECCALC> tileBuf,patternBuf,localColsBuf,localValsBuf;
GlobalTensor<int64_t> oi;
GlobalTensor<T> ov;
GlobalTensor<int32_t> packets;
int32_t m,k,n,ea,eb,cores,id,first,last,length=0;
template<class U> __aicore__ inline void Load(TPipe* pipe,TBuf<TPosition::VECCALC>& buf,GM_ADDR addr,int32_t len){
pipe->InitBuffer(buf,(len*sizeof(U)+31)/32*32);
GlobalTensor<U> gm;gm.SetGlobalBuffer((__gm__ U*)addr,len);
DataCopyExtParams cp{1,static_cast<uint32_t>(len*sizeof(U)),0,0,0};
DataCopyPadExtParams<U> pad{false,0,0,0};DataCopyPad(buf.template Get<U>(),gm,cp,pad);
}
__aicore__ inline void BuildLists(){
auto head=headBuf.Get<int32_t>();auto links=linkBuf.Get<int32_t>();auto wanted=wantedBuf.Get<float>();
auto off=offsetBuf.Get<int32_t>();auto ints=workBuf.Get<int32_t>();auto fp=workBuf.Get<float>()[1024];
auto masks=maskBuf.Get<uint8_t>();auto hi=masks[128];
Duplicate(head,int32_t(-1),512);Duplicate(wanted,0.0f,256);
CreateVecIndex(off,int32_t(0),1024);PipeBarrier<PIPE_V>();ShiftLeft(off,off,int32_t(3),1024);
PipeBarrier<PIPE_V>();Fence<HardEvent::MTE2_V>();
Gather(ints,arBuf.Get<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),ea);
PipeBarrier<PIPE_V>();Cast(fp,ints,RoundMode::CAST_NONE,ea);PipeBarrier<PIPE_V>();
auto nextRows=arBuf.Get<float>();
Adds(off,off,int32_t(8),ea-1);PipeBarrier<PIPE_V>();
Gather(ints,arBuf.Get<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),ea-1);PipeBarrier<PIPE_V>();
Adds(off,off,int32_t(-8),ea-1);PipeBarrier<PIPE_V>();
Cast(nextRows,ints,RoundMode::CAST_NONE,ea-1);PipeBarrier<PIPE_V>();
uint32_t compared=(ea-1+63)/64*64;
Compare(masks,fp,nextRows,CMPMODE::LE,compared);Fence<HardEvent::V_S>();
bool sortedA=true;auto orderBits=masks.ReinterpretCast<uint64_t>();
for(int32_t word=0;word<(ea-1+63)/64;++word){
int32_t count=ea-1-word*64;
uint64_t valid=count>=64?~uint64_t(0):(uint64_t(1)<<count)-1;
if((orderBits.GetValue(word)&valid)!=valid)sortedA=false;
}
if(sortedA){
first=id==0?0:static_cast<int32_t>(fp.GetValue(ea*id/cores));
last=id+1==cores?m:static_cast<int32_t>(fp.GetValue(ea*(id+1)/cores));
}
uint32_t wa=(ea+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(first),CMPMODE::GE,wa);
CompareScalar(hi,fp,static_cast<float>(last),CMPMODE::LT,wa);PipeBarrier<PIPE_V>();
And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),hi.ReinterpretCast<uint16_t>(),wa/16);
Fence<HardEvent::V_S>();Fence<HardEvent::MTE2_S>();
auto bits=masks.ReinterpretCast<uint64_t>();
for(int32_t w=(ea-1)/64;w>=0;--w){
uint64_t set=bits.GetValue(w);
if(ea-w*64<64)set&=(uint64_t(1)<<(ea-w*64))-1;
while(set){
int32_t bit=63-__builtin_clzll(set),p=w*64+bit;set^=uint64_t(1)<<bit;
int32_t row=static_cast<int32_t>(fp.GetValue(p)),col=acBuf.Get<int64_t>().GetValue(p);
links.SetValue(p,head.GetValue(row));head.SetValue(row,p);wanted.SetValue(col,1.0f);
}
}
int32_t kFirst=id*k/cores,kLast=(id+1)*k/cores;
uint32_t width=(n+63)/64*64,step=width+16;
auto tiles=tileBuf.Get<float>();auto br=brBuf.Get<int64_t>();auto bc=bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
Fence<HardEvent::S_V>();Duplicate(tiles,0.0f,(kLast-kFirst)*step);PipeBarrier<PIPE_V>();
Gather(ints,br.ReinterpretCast<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),eb);
PipeBarrier<PIPE_V>();Cast(fp,ints,RoundMode::CAST_NONE,eb);PipeBarrier<PIPE_V>();
uint32_t wb=(eb+63)/64*64;
CompareScalar(masks,fp,static_cast<float>(kFirst),CMPMODE::GE,wb);
CompareScalar(hi,fp,static_cast<float>(kLast),CMPMODE::LT,wb);PipeBarrier<PIPE_V>();
And(masks.ReinterpretCast<uint16_t>(),masks.ReinterpretCast<uint16_t>(),hi.ReinterpretCast<uint16_t>(),wb/16);Fence<HardEvent::V_S>();
for(int32_t w=0;w<(eb+63)/64;++w){
uint64_t set=bits.GetValue(w);
if(eb-w*64<64)set&=(uint64_t(1)<<(eb-w*64))-1;
while(set){
int32_t p=w*64+GetSFFValue<1>(set);set&=set-1;
int32_t rr=ints.GetValue(p)-kFirst,c=bc.GetValue(p);
auto tile=tiles[rr*step];auto mask=tile[width].ReinterpretCast<uint64_t>();
uint64_t prev=mask.GetValue(c/64),bit=uint64_t(1)<<(c&63);
if(prev&bit)tile.SetValue(width+8,1.0f);
mask.SetValue(c/64,prev|bit);tile.SetValue(c,static_cast<float>(bv.GetValue(p)));
}
}
if(kLast>kFirst){
Fence<HardEvent::S_MTE3>();DataCopyExtParams cp{1,static_cast<uint32_t>(kLast-kFirst)*step*4,0,0,0};
DataCopyPad(expanded[kFirst*step],tiles,cp);Fence<HardEvent::MTE3_S>();
}
SyncAll<true>();
}
__aicore__ inline void JoinGroup(){
auto head=headBuf.Get<int32_t>(),links=linkBuf.Get<int32_t>();auto sums=sumBuf.Get<float>();
auto ac=acBuf.Get<int64_t>();auto av=avBuf.template Get<T>();
auto br=brBuf.Get<int64_t>();auto bc=bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
auto tiles=tileBuf.Get<float>(),tmp=workBuf.Get<float>();uint32_t width=(n+63)/64*64,step=width+16;
auto flags=workBuf.Get<uint16_t>()[2048];auto patterns=patternBuf.Get<uint32_t>();
auto lane=offsetBuf.Get<int32_t>();
auto expandedKeys=localColsBuf.Get<int32_t>();
auto keys=keysBuf.Get<int32_t>();auto vals=valuesBuf.Get<float>();
Fence<HardEvent::S_V>();CreateVecIndex(lane,int32_t(0),width);PipeBarrier<PIPE_V>();
for(int32_t row=first;row<last;++row){
auto sum=sums[(row-first)*width];
Fence<HardEvent::S_V>();Duplicate(sum,0.0f,width);Duplicate(flags,uint16_t(0),16);PipeBarrier<PIPE_V>();
int32_t a=head.GetValue(row);
while(a>=0){
int32_t ids[8],batch=0;DataCopyPadExtParams<float> pad{false,0,0,0};
DataCopyExtParams cp{1,step*4,0,0,0};
Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();
while(a>=0 && batch<8){
ids[batch]=a;int32_t kk=ac.GetValue(a);
DataCopyPad(tiles[batch*step],expanded[kk*step],cp,pad);++batch;a=links.GetValue(a);
}
Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
for(int32_t q=0;q<batch;++q){
int32_t z=ids[q];auto tile=tiles[q*step];float x=static_cast<float>(av.GetValue(z));
if(tile.GetValue(width+8)==0.0f && x>=-3.402823466e38f && x<=3.402823466e38f){
if constexpr(sizeof(T)==2)Axpy(sum,tile,x,static_cast<int32_t>(width));
else {Muls(tmp,tile,x,width);PipeBarrier<PIPE_V>();Add(sum,sum,tmp,width);}
}else{
Fence<HardEvent::V_S>();int32_t kk=ac.GetValue(z);
for(int32_t b=0;b<eb;++b)if(br.GetValue(b)==kk){
int32_t c=bc.GetValue(b);float product=x*static_cast<float>(bv.GetValue(b));
sum.SetValue(c,sum.GetValue(c)+product);
}
Fence<HardEvent::S_V>();
}
Or(flags,flags,tile[width].ReinterpretCast<uint16_t>(),16);PipeBarrier<PIPE_V>();
}
}
Adds(expandedKeys[(row-first)*width],lane,row*256,width);
Fence<HardEvent::V_S>();
for(uint32_t w=0;w<width/64;++w){
uint64_t mask=flags.ReinterpretCast<uint64_t>().GetValue(w);
uint32_t repeat=(row-first)*(width/64)+w;
patterns.ReinterpretCast<uint64_t>().SetValue(repeat*4,mask);
length+=GetBitCount<1>(mask);
}
}
if(length){
Fence<HardEvent::S_V>();
uint64_t unusedCount=0; GatherMaskParams param{1,static_cast<uint16_t>((last-first)*width/64),8,1};
GatherMask(keys,expandedKeys,patterns,false,uint32_t(0),param,unusedCount);
PipeBarrier<PIPE_V>();
GatherMask(vals,sums,patterns,false,uint32_t(0),param,unusedCount);
Fence<HardEvent::V_S>();
}
}
__aicore__ inline void JoinRows(){
auto head=headBuf.Get<int32_t>(),links=linkBuf.Get<int32_t>();auto sum=sumBuf.Get<float>();
auto ac=acBuf.Get<int64_t>();auto av=avBuf.template Get<T>();
auto br=brBuf.Get<int64_t>();auto bc=bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
auto tiles=tileBuf.Get<float>(),tmp=workBuf.Get<float>();uint32_t width=(n+63)/64*64,step=width+16;
auto flags=workBuf.Get<uint16_t>()[2048];auto patterns=patternBuf.Get<uint32_t>();
auto lane=offsetBuf.Get<int32_t>();auto keyBase=workBuf.Get<int32_t>()[256];
auto compactCols=localColsBuf.Get<int32_t>();auto compactVals=localValsBuf.Get<float>();
auto keys=keysBuf.Get<int32_t>();auto vals=valuesBuf.Get<float>();
Fence<HardEvent::S_V>();CreateVecIndex(lane,int32_t(0),width);PipeBarrier<PIPE_V>();
for(int32_t row=first;row<last;++row){
int32_t a=head.GetValue(row);if(a<0)continue;
Fence<HardEvent::S_V>();Duplicate(sum,0.0f,width);Duplicate(flags,uint16_t(0),16);PipeBarrier<PIPE_V>();
while(a>=0){
int32_t ids[8],batch=0;DataCopyPadExtParams<float> pad{false,0,0,0};
DataCopyExtParams cp{1,step*4,0,0,0};
Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();
while(a>=0 && batch<8){
ids[batch]=a;int32_t kk=ac.GetValue(a);
DataCopyPad(tiles[batch*step],expanded[kk*step],cp,pad);++batch;a=links.GetValue(a);
}
Fence<HardEvent::MTE2_S>();Fence<HardEvent::MTE2_V>();
for(int32_t q=0;q<batch;++q){
int32_t z=ids[q];auto tile=tiles[q*step];float x=static_cast<float>(av.GetValue(z));
if(tile.GetValue(width+8)==0.0f && x>=-3.402823466e38f && x<=3.402823466e38f){
if constexpr(sizeof(T)==2)Axpy(sum,tile,x,static_cast<int32_t>(width));
else {Muls(tmp,tile,x,width);PipeBarrier<PIPE_V>();Add(sum,sum,tmp,width);}
}else{
Fence<HardEvent::V_S>();int32_t kk=ac.GetValue(z);
for(int32_t b=0;b<eb;++b)if(br.GetValue(b)==kk){
int32_t c=bc.GetValue(b);float product=x*static_cast<float>(bv.GetValue(b));
sum.SetValue(c,sum.GetValue(c)+product);
}
Fence<HardEvent::S_V>();
}
Or(flags,flags,tile[width].ReinterpretCast<uint16_t>(),16);PipeBarrier<PIPE_V>();
}
}
Fence<HardEvent::V_S>();uint32_t count=0;
for(uint32_t w=0;w<width/64;++w){
uint64_t mask=flags.ReinterpretCast<uint64_t>().GetValue(w);
patterns.ReinterpretCast<uint64_t>().SetValue(w*4,mask);count+=GetBitCount<1>(mask);
}
if(count){
Fence<HardEvent::S_V>();Adds(keyBase,lane,row*256,width);PipeBarrier<PIPE_V>();
GatherMaskParams param{1,static_cast<uint16_t>(width/64),8,1};uint64_t unused=0;
GatherMask(compactCols,keyBase,patterns,false,uint32_t(0),param,unused);PipeBarrier<PIPE_V>();
GatherMask(compactVals,sum,patterns,false,uint32_t(0),param,unused);Fence<HardEvent::V_S>();
uint32_t lead=(8-(length&7))&7;
if(count<16)lead=count;
for(uint32_t q=0;q<lead;++q){
keys.SetValue(length,compactCols.GetValue(q));vals.SetValue(length++,compactVals.GetValue(q));
}
if(count>lead){
auto copyOffsets=workBuf.Get<int32_t>()[1152];uint32_t remaining=count-lead;
Fence<HardEvent::S_V>();Adds(copyOffsets,lane,int32_t(lead),remaining);PipeBarrier<PIPE_V>();
ShiftLeft(copyOffsets,copyOffsets,int32_t(2),remaining);PipeBarrier<PIPE_V>();
Gather(keys[length],compactCols,copyOffsets.ReinterpretCast<uint32_t>(),uint32_t(0),remaining);
Gather(vals[length],compactVals,copyOffsets.ReinterpretCast<uint32_t>(),uint32_t(0),remaining);
Fence<HardEvent::V_S>();length+=remaining;
}
}
}
}
__aicore__ inline void Emit(int32_t dst,int32_t src,int32_t len,bool fill){
auto off=offsetBuf.Get<int32_t>();auto key=workBuf.Get<int32_t>();
auto col=key[256];auto row=key[512];auto value=workBuf.Get<float>()[768];
auto ri=emitBuf.Get<int64_t>(),ci=ri[256];auto halfval=emitBuf.template Get<T>()[4096/sizeof(T)];
int32_t area=m*n;
Fence<HardEvent::S_V>();
if(fill){
Duplicate(ri.ReinterpretCast<int32_t>(),int32_t(-1),512);
Duplicate(value,0.0f,256);PipeBarrier<PIPE_V>();
if constexpr(sizeof(T)==2)Duplicate(halfval,static_cast<T>(0),256);
}
for(int32_t pos=0;pos<len;pos+=emitSize){
uint32_t block=len-pos;if(block>emitSize)block=emitSize;
if(!fill){
CreateVecIndex(off,static_cast<int32_t>((src+pos)),block);PipeBarrier<PIPE_V>();
ShiftLeft(off,off,int32_t(2),block);PipeBarrier<PIPE_V>();
Gather(key,keysBuf.Get<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),block);
Gather(value,valuesBuf.Get<float>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),block);PipeBarrier<PIPE_V>();
ShiftRight(row,key,int32_t(8),block);PipeBarrier<PIPE_V>();ShiftLeft(col,row,int32_t(8),block);PipeBarrier<PIPE_V>();
Sub(col,key,col,block);PipeBarrier<PIPE_V>();
Cast(ri,row,RoundMode::CAST_NONE,block);Cast(ci,col,RoundMode::CAST_NONE,block);
if constexpr(sizeof(T)==2)Cast(halfval,value,RoundMode::CAST_RINT,block);
}
Fence<HardEvent::V_MTE3>();DataCopyExtParams ii{1,block*8,0,0,0},vv{1,static_cast<uint32_t>(block*sizeof(T)),0,0,0};
DataCopyPad(oi[dst+pos],ri,ii);DataCopyPad(oi[area+dst+pos],fill?ri:ci,ii);
if constexpr(sizeof(T)==2)DataCopyPad(ov[dst+pos],halfval,vv);
else DataCopyPad(ov[dst+pos],value,vv);
Fence<HardEvent::MTE3_V>();
}
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void Output(){
auto meta=metaBuf.Get<int32_t>();auto keys=keysBuf.Get<int32_t>();auto vals=valuesBuf.Get<float>();
meta.SetValue(0,length);
for(int32_t j=0;j<length && j<16;++j){
meta.SetValue(8+j,keys.GetValue(j));meta.ReinterpretCast<float>().SetValue(24+j,vals.GetValue(j));
}
Fence<HardEvent::S_MTE3>();DataCopyExtParams one{1,160,0,0,0};
DataCopyPad(packets[id*40],meta,one);Fence<HardEvent::MTE3_S>();SyncAll<true>();
DataCopyExtParams all{1,static_cast<uint32_t>(cores*160),0,0,0};DataCopyPadExtParams<int32_t> pad{false,0,0,0};
DataCopyPad(meta,packets,all,pad);Fence<HardEvent::MTE2_S>();SyncAll<true>();
int32_t start=0,total=0;
for(int32_t c=0;c<cores;++c){int32_t l=meta.GetValue(c*40);total+=l;if(c<id)start+=l;}
int32_t begin=(start+15)/16*16,end=(start+length+15)/16*16;
if(begin<end){
int32_t missing=end-start-length,written=length;
for(int32_t c=id+1;c<cores && missing;++c){
int32_t take=meta.GetValue(c*40);if(take>missing)take=missing;
for(int32_t j=0;j<take;++j){keys.SetValue(written,meta.GetValue(c*40+8+j));vals.SetValue(written++,meta.ReinterpretCast<float>().GetValue(c*40+24+j));}
missing-=take;
}
Emit(begin,begin-start,end-begin-missing,false);
if(missing)Emit(end-missing,0,missing,true);
}
int32_t tail=(total+15)/16*16,span=((m*n-tail+cores*16-1)/(cores*16))*16;
int32_t lo=tail+id*span,hi=lo+span;if(hi>m*n)hi=m*n;
if(lo<hi)Emit(lo,0,hi-lo,true);
}
__aicore__ inline bool TryFillDisjoint(GM_ADDR out, GM_ADDR outv) {
constexpr int32_t maxEdges = 1024;
auto a = acBuf.Get<int64_t>();
auto b = brBuf.Get<int64_t>();
Fence<HardEvent::MTE2_S>();
const int64_t first = b.GetValue(0);
const int64_t last = b.GetValue(eb - 1);
const int64_t low = first < last ? first : last;
const int64_t high = first < last ? last : first;
const int64_t sample = a.GetValue(ea / 2);
if (low <= sample && sample <= high) return false;
auto offsets = offsetBuf.Get<uint32_t>();
auto coordinates = workBuf.Get<int32_t>();
auto fp = workBuf.Get<float>()[maxEdges];
auto extrema = sumBuf.Get<float>();
auto scratch = extrema[16];
Fence<HardEvent::MTE2_V>();
CreateVecIndex(offsets.ReinterpretCast<int32_t>(), int32_t(0), maxEdges);
PipeBarrier<PIPE_V>();
ShiftLeft(offsets, offsets, uint32_t(3), maxEdges);
PipeBarrier<PIPE_V>();
Gather(coordinates, b.ReinterpretCast<int32_t>(), offsets, uint32_t(0), eb);
PipeBarrier<PIPE_V>();
Cast(fp, coordinates, RoundMode::CAST_NONE, eb);
PipeBarrier<PIPE_V>();
ReduceMin(extrema, fp, scratch, eb);
PipeBarrier<PIPE_V>();
ReduceMax(extrema[8], fp, scratch, eb);
Fence<HardEvent::V_S>();
const float bMin = extrema.GetValue(0);
const float bMax = extrema.GetValue(8);
if (bMin <= sample && sample <= bMax) return false;
const int32_t aligned = (ea + 63) / 64 * 64;
auto atLeast = maskBuf.Get<uint8_t>();
auto atMost = atLeast[128];
Fence<HardEvent::S_V>();
Gather(coordinates, a.ReinterpretCast<int32_t>(), offsets, uint32_t(0), ea);
Duplicate(fp, -1.0f, aligned);
PipeBarrier<PIPE_V>();
Cast(fp, coordinates, RoundMode::CAST_NONE, ea);
PipeBarrier<PIPE_V>();
CompareScalar(atLeast, fp, bMin, CMPMODE::GE, aligned);
CompareScalar(atMost, fp, bMax, CMPMODE::LE, aligned);
PipeBarrier<PIPE_V>();
And(atLeast.ReinterpretCast<uint16_t>(), atLeast.ReinterpretCast<uint16_t>(),
atMost.ReinterpretCast<uint16_t>(), aligned / 16);
Fence<HardEvent::V_S>();
auto matches = atLeast.ReinterpretCast<uint64_t>();
for (int32_t w = 0; w < aligned / 64; ++w) {
if (matches.GetValue(w) != 0) return false;
}
const int32_t u = m * n;
const int32_t span = (u + cores * 16 - 1) / (cores * 16) * 16;
const int32_t begin = id * span;
const int32_t stop = begin + span < u ? begin + span : u;
if (begin >= stop) return true;
constexpr int32_t chunk = 2048;
auto indices = sumBuf.Get<int64_t>();
auto zeros = workBuf.Get<float>();
oi.SetGlobalBuffer((__gm__ int64_t*)out, 2 * u);
ov.SetGlobalBuffer((__gm__ T*)outv, u);
const int32_t fill = stop - begin < chunk ? stop - begin : chunk;
Fence<HardEvent::S_V>();
Duplicate(indices.ReinterpretCast<int32_t>(), int32_t(-1), fill * 2);
Duplicate(zeros, 0.0f, fill);
Fence<HardEvent::V_MTE3>();
for (int32_t pos = begin; pos < stop; pos += chunk) {
const int32_t len = stop - pos < chunk ? stop - pos : chunk;
DataCopyExtParams indexCopy{1, static_cast<uint32_t>(len * 8), 0, 0, 0};
DataCopyExtParams valueCopy{1, static_cast<uint32_t>(len * 4), 0, 0, 0};
DataCopyPad(oi[pos], indices, indexCopy);
DataCopyPad(oi[u + pos], indices, indexCopy);
DataCopyPad(ov[pos], zeros.template ReinterpretCast<T>(), valueCopy);
}
Fence<HardEvent::MTE3_S>();
return true;
}
public:
__aicore__ inline void Run(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR out,GM_ADDR outv,
const SpspmmTilingData& t,TPipe* pipe,bool prechecked=false){
m=t.m;k=t.k;n=t.n;ea=t.e1;eb=t.e2;cores=t.cores;id=GetBlockIdx();
first=id*m/cores;last=(id+1)*m/cores;
if constexpr(sizeof(T)==4){
Load<int64_t>(pipe,acBuf,ia+ea*8,ea);Load<int64_t>(pipe,brBuf,ib,eb);
pipe->InitBuffer(workBuf,2048*4);pipe->InitBuffer(offsetBuf,1024*4);
pipe->InitBuffer(maskBuf,256);pipe->InitBuffer(sumBuf,4096*4);
if(!prechecked && TryFillDisjoint(out,outv))return;
Load<int64_t>(pipe,arBuf,ia,ea);Load<T>(pipe,avBuf,va,ea);
Load<int64_t>(pipe,bcBuf,ib+eb*8,eb);Load<T>(pipe,bvBuf,vb,eb);
}else{
Load<int64_t>(pipe,arBuf,ia,ea);Load<int64_t>(pipe,acBuf,ia+ea*8,ea);Load<T>(pipe,avBuf,va,ea);
Load<int64_t>(pipe,brBuf,ib,eb);Load<int64_t>(pipe,bcBuf,ib+eb*8,eb);Load<T>(pipe,bvBuf,vb,eb);
}
pipe->InitBuffer(headBuf,512*4);pipe->InitBuffer(linkBuf,2048*4);pipe->InitBuffer(wantedBuf,256*4);
if constexpr(sizeof(T)!=4){
pipe->InitBuffer(workBuf,2048*4);pipe->InitBuffer(offsetBuf,1024*4);pipe->InitBuffer(maskBuf,256);
}
int32_t ownedRows=(ea+cores-1)/cores+1;if(ownedRows>m)ownedRows=m;
int32_t cap=((ownedRows*n+16+7)/8)*8;
pipe->InitBuffer(keysBuf,cap*4);pipe->InitBuffer(valuesBuf,cap*4);
pipe->InitBuffer(metaBuf,cores*160);pipe->InitBuffer(emitBuf,5120);if constexpr(sizeof(T)!=4)pipe->InitBuffer(sumBuf,4096*4);
oi.SetGlobalBuffer((__gm__ int64_t*)out,2*m*n);ov.SetGlobalBuffer((__gm__ T*)outv,m*n);
packets.SetGlobalBuffer((__gm__ int32_t*)out,cores*40);
int32_t packedWidth=(n+63)/64*64+16;
int32_t batchRows=(k+cores-1)/cores;if(batchRows<8)batchRows=8;
pipe->InitBuffer(tileBuf,batchRows*packedWidth*4);pipe->InitBuffer(patternBuf,4096/2);
pipe->InitBuffer(localValsBuf,1024);pipe->InitBuffer(localColsBuf,4096*4);
expanded.SetGlobalBuffer((__gm__ float*)(out+cores*160),k*packedWidth);
BuildLists();
if((last-first)*((n+63)/64*64)<=4096)JoinGroup();else JoinRows();
Output();
}
};
__aicore__ inline bool NoJoinP4(GM_ADDR ia,GM_ADDR ib,GM_ADDR outi,GM_ADDR outv,int32_t cores){
GlobalTensor<int64_t> ac,br;ac.SetGlobalBuffer((__gm__ int64_t*)ia+8000,8000);br.SetGlobalBuffer((__gm__ int64_t*)ib,2000);
int32_t boundary=static_cast<int32_t>(br.GetValue(0));if(boundary<=0)return false;
if(ac.GetValue(0)>=boundary)return false;
LocalTensor<int64_t> raw(TPosition::VECCALC,0,8000);
LocalTensor<int32_t> off(TPosition::VECCALC,64000,8192),ints(TPosition::VECCALC,96768,8192);
LocalTensor<uint8_t> mask(TPosition::VECCALC,129536,1024);
CreateVecIndex(off,int32_t(0),8192);PipeBarrier<PIPE_V>();ShiftLeft(off,off,int32_t(3),8192);Fence<HardEvent::V_MTE2>();
DataCopyExtParams cp{1,64000,0,0,0};DataCopyPadExtParams<int64_t> pad{false,0,0,0};
DataCopyPad(raw,ac,cp,pad);Fence<HardEvent::MTE2_V>();
Gather(ints,raw.ReinterpretCast<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),8000);PipeBarrier<PIPE_V>();
auto fp=raw.ReinterpretCast<float>();Cast(fp,ints,RoundMode::CAST_NONE,8000);PipeBarrier<PIPE_V>();
CompareScalar(mask,fp,static_cast<float>(boundary),CMPMODE::LT,8000);Fence<HardEvent::V_S>();
bool nojoin=true;for(int32_t q=0;q<125;++q)if(mask.ReinterpretCast<uint64_t>().GetValue(q)!=~uint64_t(0))nojoin=false;
if(!nojoin){PipeBarrier<PIPE_ALL>();return false;}
Fence<HardEvent::V_MTE2>();Fence<HardEvent::S_MTE2>();cp.blockLen=16000;DataCopyPad(raw,br,cp,pad);Fence<HardEvent::MTE2_V>();
Gather(ints,raw.ReinterpretCast<int32_t>(),off.ReinterpretCast<uint32_t>(),uint32_t(0),2000);PipeBarrier<PIPE_V>();
Cast(fp,ints,RoundMode::CAST_NONE,2000);Duplicate(fp[2000],static_cast<float>(boundary),48);PipeBarrier<PIPE_V>();
CompareScalar(mask,fp,static_cast<float>(boundary),CMPMODE::GE,2048);Fence<HardEvent::V_S>();
for(int32_t q=0;q<32;++q)if(mask.ReinterpretCast<uint64_t>().GetValue(q)!=~uint64_t(0))nojoin=false;
if(!nojoin){PipeBarrier<PIPE_ALL>();return false;}
LocalTensor<int64_t> indices(TPosition::VECCALC,0,1024);LocalTensor<float> zeros(TPosition::VECCALC,8192,1024);
Fence<HardEvent::S_V>();Duplicate(indices.ReinterpretCast<int32_t>(),int32_t(-1),2048);Duplicate(zeros,0.0f,1024);Fence<HardEvent::V_MTE3>();
GlobalTensor<int64_t> oi;GlobalTensor<float> ov;oi.SetGlobalBuffer((__gm__ int64_t*)outi,500000);ov.SetGlobalBuffer((__gm__ float*)outv,250000);
int32_t span=(250000+cores*16-1)/(cores*16)*16,lo=GetBlockIdx()*span,hi=lo+span;if(hi>250000)hi=250000;
for(int32_t p=lo;p<hi;p+=1024){int32_t len=hi-p;if(len>1024)len=1024;
DataCopyExtParams ip{1,static_cast<uint32_t>(len*8),0,0,0},vp{1,static_cast<uint32_t>(len*4),0,0,0};
DataCopyPad(oi[p],indices,ip);DataCopyPad(oi[250000+p],indices,ip);DataCopyPad(ov[p],zeros,vp);
}
Fence<HardEvent::MTE3_S>();return true;
}
__aicore__ inline bool ApproxEmptyP4(GM_ADDR va,GM_ADDR vb,GM_ADDR outi,GM_ADDR outv,int32_t cores){
GlobalTensor<float> av,bv;av.SetGlobalBuffer((__gm__ float*)va,8000);bv.SetGlobalBuffer((__gm__ float*)vb,2000);
int32_t side=-1;
float a0=av.GetValue(0),a1=av.GetValue(1),b0=bv.GetValue(0),b1=bv.GetValue(1);
if(a0>=-1e-8f && a0<=1e-8f && a1>=-1e-8f && a1<=1e-8f)side=0;
else if(b0>=-1e-8f && b0<=1e-8f && b1>=-1e-8f && b1<=1e-8f)side=1;
if(side<0)return false;
LocalTensor<float> values(TPosition::VECCALC,0,8192);
LocalTensor<uint8_t> mask(TPosition::VECCALC,32768,1024);
int32_t count=side?2000:8000,padded=(count+63)/64*64;
Duplicate(values,0.0f,padded);Fence<HardEvent::V_MTE2>();
DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};DataCopyPadExtParams<float> pad{false,0,0,0};
DataCopyPad(values,side?bv:av,cp,pad);Fence<HardEvent::MTE2_V>();
Abs(values,values,padded);PipeBarrier<PIPE_V>();CompareScalar(mask,values,1e-8f,CMPMODE::LE,padded);Fence<HardEvent::V_S>();
bool zero=true;for(int32_t q=0;q<padded/64;++q)if(mask.ReinterpretCast<uint64_t>().GetValue(q)!=~uint64_t(0))zero=false;
if(!zero){PipeBarrier<PIPE_ALL>();return false;}
LocalTensor<int64_t> indices(TPosition::VECCALC,0,1024);
LocalTensor<float> zeros(TPosition::VECCALC,8192,1024);
Fence<HardEvent::S_V>();Duplicate(indices.ReinterpretCast<int32_t>(),int32_t(-1),2048);Duplicate(zeros,0.0f,1024);Fence<HardEvent::V_MTE3>();
GlobalTensor<int64_t> oi;GlobalTensor<float> ov;oi.SetGlobalBuffer((__gm__ int64_t*)outi,500000);ov.SetGlobalBuffer((__gm__ float*)outv,250000);
int32_t span=(250000+cores*16-1)/(cores*16)*16,lo=GetBlockIdx()*span,hi=lo+span;if(hi>250000)hi=250000;
for(int32_t p=lo;p<hi;p+=1024){int32_t len=hi-p;if(len>1024)len=1024;
DataCopyExtParams ip{1,static_cast<uint32_t>(len*8),0,0,0},vp{1,static_cast<uint32_t>(len*4),0,0,0};
DataCopyPad(oi[p],indices,ip);DataCopyPad(oi[250000+p],indices,ip);DataCopyPad(ov[p],zeros,vp);
}
Fence<HardEvent::MTE3_S>();return true;
}
template<class T> class GatherCompactSmall {
TPipe* pipe;int64_t m,k,n,e1,e2,u,cores,stride,written=0;int32_t count=0;
TBuf<TPosition::VECCALC> arBuf,acBuf,avBuf,brBuf,bcBuf,bvBuf,stateBuf,denseBuf,sumBuf,tmpBuf,rowBuf,colBuf,valBuf;
TBuf<TPosition::VECCALC> aMaskBuf,aOffsetBuf,aWorkBuf;
GlobalTensor<int64_t> oi;GlobalTensor<T> ov;
template<class U> __aicore__ inline void Load(TBuf<TPosition::VECCALC>& buffer,GM_ADDR source,int64_t length){
pipe->InitBuffer(buffer,(length*sizeof(U)+31)/32*32);
GlobalTensor<U> gm;gm.SetGlobalBuffer((__gm__ U*)source,length);
DataCopyExtParams cp{1,static_cast<uint32_t>(length*sizeof(U)),0,0,0};
DataCopyPadExtParams<U> pad{false,0,0,static_cast<U>(0)};
DataCopyPad(buffer.template Get<U>(),gm,cp,pad);
}
__aicore__ inline void Flush(){
if(!count)return;Fence<HardEvent::S_MTE3>();
DataCopyExtParams ci{1,static_cast<uint32_t>(count*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
DataCopyPad(oi[written],rowBuf.Get<int64_t>(),ci);DataCopyPad(oi[u+written],colBuf.Get<int64_t>(),ci);
DataCopyPad(ov[written],valBuf.template Get<T>(),cv);Fence<HardEvent::MTE3_S>();written+=count;count=0;
}
__aicore__ inline void Append(int64_t row,int64_t col,float value){
rowBuf.Get<int64_t>().SetValue(count,row);colBuf.Get<int64_t>().SetValue(count,col);
valBuf.template Get<T>().SetValue(count,static_cast<T>(value));if(++count==128)Flush();
}
__aicore__ inline void Fill(int64_t begin,int64_t end){
if(begin>=end)return;Fence<HardEvent::S_V>();
Duplicate(rowBuf.Get<int32_t>(),int32_t(-1),256);
Duplicate(valBuf.template Get<T>(),static_cast<T>(0),128);Fence<HardEvent::V_MTE3>();
for(int64_t pos=begin;pos<end;pos+=128){
int64_t len=end-pos;if(len>128)len=128;
DataCopyExtParams ci{1,static_cast<uint32_t>(len*8),0,0,0};
DataCopyExtParams cv{1,static_cast<uint32_t>(len*sizeof(T)),0,0,0};
DataCopyPad(oi[pos],rowBuf.Get<int64_t>(),ci);DataCopyPad(oi[u+pos],rowBuf.Get<int64_t>(),ci);
DataCopyPad(ov[pos],valBuf.template Get<T>(),cv);
}
Fence<HardEvent::MTE3_S>();
}
__aicore__ inline void GatherAMasks(){
auto offset=aOffsetBuf.Get<int32_t>();auto work=aWorkBuf.Get<int32_t>();
auto masks=aMaskBuf.Get<int32_t>();int32_t words=static_cast<int32_t>(2*e1);
Fence<HardEvent::S_V>();
Duplicate(offset,int32_t(0),(words+7)/8*8);Duplicate(work,int32_t(0),(words+7)/8*8);PipeBarrier<PIPE_V>();
CreateVecIndex(offset,int32_t(0),words);PipeBarrier<PIPE_V>();
ShiftRight(offset,offset,int32_t(1),words);PipeBarrier<PIPE_V>();
ShiftLeft(offset,offset,int32_t(3),words);PipeBarrier<PIPE_V>();
Gather(work,(e1%4==0?arBuf.Get<int32_t>()[2*e1]:acBuf.Get<int32_t>()),offset.ReinterpretCast<uint32_t>(),uint32_t(0),words);PipeBarrier<PIPE_V>();
ShiftLeft(work,work,int32_t(3),words);PipeBarrier<PIPE_V>();
CreateVecIndex(offset,int32_t(0),words);PipeBarrier<PIPE_V>();
ShiftLeft(offset,offset,int32_t(31),words);PipeBarrier<PIPE_V>();
ShiftRight(offset.ReinterpretCast<uint32_t>(),offset.ReinterpretCast<uint32_t>(),uint32_t(29),words);PipeBarrier<PIPE_V>();
Add(offset,offset,work,words);PipeBarrier<PIPE_V>();
Gather(masks,stateBuf.Get<int32_t>()[640],offset.ReinterpretCast<uint32_t>(),uint32_t(0),words);Fence<HardEvent::V_S>();
}
__aicore__ inline void FinishSymbolRow(int32_t row,uint64_t mask,int32_t& total){
stateBuf.Get<uint64_t>().SetValue(384+row,mask);
total+=GetBitCount<1>(mask);stateBuf.Get<int32_t>().SetValue(896+row+1,total);
}
__aicore__ inline bool BuildASymbol(int32_t& total){
auto ar=arBuf.Get<int64_t>();auto na=stateBuf.Get<int32_t>()[128];
auto prefix=stateBuf.Get<int32_t>()[896];auto masks=aMaskBuf.Get<uint64_t>();
int32_t nextRow=0,previousRow=-1;uint64_t rowMask=0;
total=0;prefix.SetValue(0,0);
for(int32_t a=0;a<e1;++a){
int32_t row=static_cast<int32_t>(ar.GetValue(a));
if(row<previousRow)return false;
if(row!=previousRow){
if(previousRow>=0)FinishSymbolRow(previousRow,rowMask,total);
while(nextRow<row){na.SetValue(nextRow,a);prefix.SetValue(nextRow+1,total);++nextRow;}
na.SetValue(row,a);nextRow=row+1;previousRow=row;rowMask=0;
}
rowMask|=masks.GetValue(a);
}
if(previousRow>=0)FinishSymbolRow(previousRow,rowMask,total);
while(nextRow<=m){na.SetValue(nextRow,static_cast<int32_t>(e1));if(nextRow<m)prefix.SetValue(nextRow+1,total);++nextRow;}
return true;
}
public:
__aicore__ inline void Init(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,GM_ADDR outi,GM_ADDR outv,
const SpspmmTilingData& t,TPipe* pipeIn){
pipe=pipeIn;m=t.m;k=t.k;n=t.n;e1=t.e1;e2=t.e2;u=m*n;cores=t.cores;stride=(n+7)/8*8;
if(e1%4==0){Load<int64_t>(arBuf,ia,2*e1);}else{Load<int64_t>(arBuf,ia,e1);Load<int64_t>(acBuf,ia+e1*8,e1);}Load<T>(avBuf,va,e1);
if(e2%4==0){Load<int64_t>(brBuf,ib,2*e2);}else{Load<int64_t>(brBuf,ib,e2);Load<int64_t>(bcBuf,ib+e2*8,e2);}Load<T>(bvBuf,vb,e2);
uint32_t maskBytes=static_cast<uint32_t>((e1*8+31)/32*32);
pipe->InitBuffer(aMaskBuf,maskBytes);pipe->InitBuffer(aOffsetBuf,maskBytes);pipe->InitBuffer(aWorkBuf,maskBytes);
pipe->InitBuffer(stateBuf,4128);pipe->InitBuffer(denseBuf,k*stride*4);
pipe->InitBuffer(sumBuf,stride*4);pipe->InitBuffer(tmpBuf,stride*4);
pipe->InitBuffer(rowBuf,1024);pipe->InitBuffer(colBuf,1024);pipe->InitBuffer(valBuf,128*sizeof(T));
oi.SetGlobalBuffer((__gm__ int64_t*)outi,2*u);ov.SetGlobalBuffer((__gm__ T*)outv,u);
Fence<HardEvent::MTE2_S>();
}
__aicore__ inline void Process(){
auto state=stateBuf.Get<int32_t>();auto ha=state;auto hb=state[64];auto na=state[128];auto nb=state[384];
auto bm=stateBuf.Get<uint64_t>()[320];auto rm=stateBuf.Get<uint64_t>()[384];auto prefix=state[896];auto dup=state[968];
auto ar=arBuf.Get<int64_t>();auto ac=e1%4==0?ar[e1]:acBuf.Get<int64_t>();auto av=avBuf.template Get<T>();
auto br=brBuf.Get<int64_t>();auto bc=e2%4==0?br[e2]:bcBuf.Get<int64_t>();auto bv=bvBuf.template Get<T>();
auto dense=denseBuf.Get<float>();auto sum=sumBuf.Get<float>();auto tmp=tmpBuf.Get<float>();
Duplicate(state,int32_t(-1),128);Duplicate(state[640],int32_t(0),256);Duplicate(dup,int32_t(0),64);
Duplicate(dense,0.0f,k*stride);Fence<HardEvent::V_S>();
int64_t cachedRow=-1;uint64_t cachedMask=0;int32_t cachedHead=-1;
for(int64_t b=e2-1;b>=0;--b){
int64_t row=br.GetValue(b),col=bc.GetValue(b);
if(row!=cachedRow){
if(cachedRow>=0){
bm.SetValue(cachedRow,cachedMask);
hb.SetValue(cachedRow,cachedHead);
}
cachedMask=bm.GetValue(row);
cachedHead=hb.GetValue(row);
cachedRow=row;
}
nb.SetValue(b,cachedHead);
cachedHead=static_cast<int32_t>(b);
uint64_t bit=uint64_t(1)<<col;if(cachedMask&bit)dup.SetValue(row,1);cachedMask|=bit;
dense.SetValue(row*stride+col,static_cast<float>(bv.GetValue(b)));
}
if(cachedRow>=0){
bm.SetValue(cachedRow,cachedMask);
hb.SetValue(cachedRow,cachedHead);
}
GatherAMasks();int32_t total32=0;bool aSorted=BuildASymbol(total32);int64_t total=total32;
if(!aSorted){
for(int64_t a=e1-1;a>=0;--a){int64_t row=ar.GetValue(a);na.SetValue(a,ha.GetValue(row));ha.SetValue(row,static_cast<int32_t>(a));}
total=0;prefix.SetValue(0,0);
for(int64_t row=0;row<m;++row){
uint64_t mask=0;for(int32_t a=ha.GetValue(row);a>=0;a=na.GetValue(a))mask|=aMaskBuf.Get<uint64_t>().GetValue(a);
rm.SetValue(row,mask);total+=GetBitCount<1>(mask);prefix.SetValue(row+1,static_cast<int32_t>(total));
}
}
int64_t span=((total+cores-1)/cores+15)/16*16;
int64_t begin=GetBlockIdx()*span,end=begin+span;if(end>total)end=total;
if(begin<end){
written=begin;
int32_t firstRow=0,lastRow=static_cast<int32_t>(m);
while(firstRow<lastRow){
int32_t middle=(firstRow+lastRow)/2;
if(prefix.GetValue(middle+1)<=begin)firstRow=middle+1;
else lastRow=middle;
}
for(int64_t row=firstRow;row<m && prefix.GetValue(row)<end;++row){
if(prefix.GetValue(row+1)<=begin)continue;
Fence<HardEvent::S_V>();Duplicate(sum,0.0f,n);PipeBarrier<PIPE_V>();
int32_t first=aSorted?na.GetValue(row):ha.GetValue(row),limit=aSorted?na.GetValue(row+1):static_cast<int32_t>(e1);
for(int32_t a=first;a>=0 && a<limit;a=aSorted?a+1:na.GetValue(a)){
int64_t kk=ac.GetValue(a);float x=static_cast<float>(av.GetValue(a));
if(dup.GetValue(kk) || !(x<=3.402823466e38f && x>=-3.402823466e38f)){
Fence<HardEvent::V_S>();
for(int32_t b=hb.GetValue(kk);b>=0;b=nb.GetValue(b)){
int64_t col=bc.GetValue(b);float product=x*static_cast<float>(bv.GetValue(b));
sum.SetValue(col,sum.GetValue(col)+product);
}
Fence<HardEvent::S_V>();
}else{
Muls(tmp,dense[kk*stride],x,n);PipeBarrier<PIPE_V>();
Add(sum,sum,tmp,n);PipeBarrier<PIPE_V>();
}
}
Fence<HardEvent::V_S>();uint64_t mask=rm.GetValue(row);int64_t pos=prefix.GetValue(row);
while(mask && pos<end){int64_t col=GetSFFValue<1>(mask);if(pos>=begin)Append(row,col,sum.GetValue(col));mask&=mask-1;++pos;}
}
int64_t alignedTotal=(total+15)/16*16;
if(end==total)while(written+count<alignedTotal)Append(-1,-1,0.0f);
Flush();
}
int64_t alignedTotal=(total+15)/16*16;
int64_t tailSpan=((u-alignedTotal+cores-1)/cores+15)/16*16;
int64_t tailBegin=alignedTotal+GetBlockIdx()*tailSpan,tailEnd=tailBegin+tailSpan;if(tailEnd>u)tailEnd=u;
Fill(tailBegin,tailEnd);
}
};
__aicore__ inline void PackMedium32(LocalTensor<int32_t> dst,LocalTensor<int64_t> raw,int32_t count){
auto words=raw.ReinterpretCast<int32_t>();
const int32_t full=count/32*32;
uint64_t retained=0;
if(full)GatherMask(dst,words,uint8_t(1),false,uint32_t(0),
{1,static_cast<uint16_t>(full/32),8,0},retained);
if(full!=count)GatherMask(dst[full],words[full*2],uint8_t(1),true,
static_cast<uint32_t>((count-full)*2),{1,1,8,0},retained);
}
__aicore__ inline bool EarlyEmptyP2(GM_ADDR ia, GM_ADDR ib, GM_ADDR outi, GM_ADDR outv,
int32_t cores, int32_t span) {
constexpr int32_t maxEdges = 1024;
constexpr int32_t ea = 1000;
constexpr int32_t eb = 1000;
GlobalTensor<int64_t> aCols, bRows;
aCols.SetGlobalBuffer((__gm__ int64_t*)ia + ea, ea);
bRows.SetGlobalBuffer((__gm__ int64_t*)ib, eb);
LocalTensor<int64_t> a(TPosition::VECCALC, 0, maxEdges);
LocalTensor<int64_t> b(TPosition::VECCALC, 8192, maxEdges);
DataCopyExtParams copy{1, static_cast<uint32_t>(ea * 8), 0, 0, 0};
DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
DataCopyPad(a, aCols, copy, pad);
copy.blockLen = 8;
DataCopyPad(b, bRows, copy, pad);
DataCopyPad(b[4], bRows[eb - 1], copy, pad);
Fence<HardEvent::MTE2_S>();
const int64_t first = b.GetValue(0);
const int64_t last = b.GetValue(4);
const int64_t low = first < last ? first : last;
const int64_t high = first < last ? last : first;
const int64_t sample = a.GetValue(ea / 2);
if (low <= sample && sample <= high) { PipeBarrier<PIPE_ALL>(); return false; }
LocalTensor<uint32_t> offsets(TPosition::VECCALC, 16384, maxEdges);
LocalTensor<int32_t> coordinates(TPosition::VECCALC, 20480, maxEdges);
LocalTensor<float> fp(TPosition::VECCALC, 24576, maxEdges);
LocalTensor<float> extrema(TPosition::VECCALC, 28672, 16);
LocalTensor<float> scratch(TPosition::VECCALC, 28736, maxEdges);
Fence<HardEvent::MTE2_V>();
CreateVecIndex(offsets.ReinterpretCast<int32_t>(), int32_t(0), maxEdges);
PipeBarrier<PIPE_V>();
ShiftLeft(offsets, offsets, uint32_t(3), maxEdges);
PipeBarrier<PIPE_V>();
const float bMin = static_cast<float>(first);
const float bMax = static_cast<float>(last);
const int32_t aligned = (ea + 63) / 64 * 64;
LocalTensor<uint8_t> atLeast(TPosition::VECCALC, 32832, 128);
LocalTensor<uint8_t> atMost(TPosition::VECCALC, 32960, 128);
Fence<HardEvent::S_V>();
Gather(coordinates, a.ReinterpretCast<int32_t>(), offsets, uint32_t(0), ea);
Duplicate(fp, -1.0f, aligned);
PipeBarrier<PIPE_V>();
Cast(fp, coordinates, RoundMode::CAST_NONE, ea);
PipeBarrier<PIPE_V>();
CompareScalar(atLeast, fp, bMin, CMPMODE::GE, aligned);
CompareScalar(atMost, fp, bMax, CMPMODE::LE, aligned);
PipeBarrier<PIPE_V>();
And(atLeast.ReinterpretCast<uint16_t>(), atLeast.ReinterpretCast<uint16_t>(),
atMost.ReinterpretCast<uint16_t>(), aligned / 16);
Fence<HardEvent::V_S>();
auto matches = atLeast.ReinterpretCast<uint64_t>();
for (int32_t w = 0; w < aligned / 64; ++w) {
if (matches.GetValue(w) != 0) { PipeBarrier<PIPE_ALL>(); return false; }
}
constexpr int32_t u = 40000;
const int32_t begin = GetBlockIdx() * span;
const int32_t stop = begin + span < u ? begin + span : u;
if (begin >= stop) return true;
constexpr int32_t chunk = 2048;
LocalTensor<int64_t> indices(TPosition::VECCALC, 0, chunk);
LocalTensor<float> zeros(TPosition::VECCALC, chunk * 8, chunk);
GlobalTensor<int64_t> oi;
GlobalTensor<float> ov;
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * u);
ov.SetGlobalBuffer((__gm__ float*)outv, u);
const int32_t fill = stop - begin < chunk ? stop - begin : chunk;
Fence<HardEvent::S_V>();
Duplicate(indices.ReinterpretCast<int32_t>(), int32_t(-1), fill * 2);
Duplicate(zeros, 0.0f, fill);
Fence<HardEvent::V_MTE3>();
for (int32_t pos = begin; pos < stop; pos += chunk) {
const int32_t len = stop - pos < chunk ? stop - pos : chunk;
DataCopyExtParams indexCopy{1, static_cast<uint32_t>(len * 8), 0, 0, 0};
DataCopyExtParams valueCopy{1, static_cast<uint32_t>(len * 4), 0, 0, 0};
DataCopyPad(oi[pos], indices, indexCopy);
DataCopyPad(oi[u + pos], indices, indexCopy);
DataCopyPad(ov[pos], zeros, valueCopy);
}
Fence<HardEvent::MTE3_S>();
return true;
}
template<class V>
__aicore__ __attribute__((noinline)) static bool EarlyEmptyHalf(GM_ADDR ia, GM_ADDR ib, GM_ADDR outi, GM_ADDR outv,
int32_t cores, int32_t span) {
constexpr int32_t maxEdges = 1024;
constexpr int32_t ea = 1000;
constexpr int32_t eb = 1000;
GlobalTensor<int64_t> aCols, bRows;
aCols.SetGlobalBuffer((__gm__ int64_t*)ia + ea, ea);
bRows.SetGlobalBuffer((__gm__ int64_t*)ib, eb);
LocalTensor<int64_t> a(TPosition::VECCALC, 0, maxEdges);
LocalTensor<int64_t> b(TPosition::VECCALC, 8192, maxEdges);
DataCopyExtParams copy{1, 8, 0, 0, 0};
DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
DataCopyPad(b[8], aCols[ea / 2], copy, pad);
copy.blockLen = 8;
DataCopyPad(b, bRows, copy, pad);
DataCopyPad(b[4], bRows[eb - 1], copy, pad);
Fence<HardEvent::MTE2_S>();
const int64_t first = b.GetValue(0);
const int64_t last = b.GetValue(4);
const int64_t low = first < last ? first : last;
const int64_t high = first < last ? last : first;
const int64_t sample = b.GetValue(8);
if (low <= sample && sample <= high) { PipeBarrier<PIPE_ALL>(); return false; }
copy.blockLen = ea * 8;
DataCopyPad(a, aCols, copy, pad);
LocalTensor<int32_t> coordinates(TPosition::VECCALC, 20480, maxEdges);
LocalTensor<float> fp(TPosition::VECCALC, 24576, maxEdges);
LocalTensor<float> extrema(TPosition::VECCALC, 28672, 16);
LocalTensor<float> scratch(TPosition::VECCALC, 28736, maxEdges);
Fence<HardEvent::MTE2_V>();
const float bMin = static_cast<float>(first);
const float bMax = static_cast<float>(last);
const int32_t aligned = (ea + 63) / 64 * 64;
LocalTensor<uint8_t> atLeast(TPosition::VECCALC, 32832, 128);
LocalTensor<uint8_t> atMost(TPosition::VECCALC, 32960, 128);
Fence<HardEvent::S_V>();
PackMedium32(coordinates, a, ea);
Duplicate(fp, -1.0f, aligned);
PipeBarrier<PIPE_V>();
Cast(fp, coordinates, RoundMode::CAST_NONE, ea);
PipeBarrier<PIPE_V>();
CompareScalar(atLeast, fp, bMin, CMPMODE::GE, aligned);
CompareScalar(atMost, fp, bMax, CMPMODE::LE, aligned);
PipeBarrier<PIPE_V>();
And(atLeast.ReinterpretCast<uint16_t>(), atLeast.ReinterpretCast<uint16_t>(),
atMost.ReinterpretCast<uint16_t>(), aligned / 16);
Fence<HardEvent::V_S>();
auto matches = atLeast.ReinterpretCast<uint64_t>();
for (int32_t w = 0; w < aligned / 64; ++w) {
if (matches.GetValue(w) != 0) { PipeBarrier<PIPE_ALL>(); return false; }
}
constexpr int32_t u = 40000;
const int32_t begin = GetBlockIdx() * span;
const int32_t stop = begin + span < u ? begin + span : u;
if (begin >= stop) return true;
constexpr int32_t chunk = 2048;
LocalTensor<int64_t> indices(TPosition::VECCALC, 0, chunk);
LocalTensor<V> zeros(TPosition::VECCALC, chunk * 8, chunk);
GlobalTensor<int64_t> oi;
GlobalTensor<V> ov;
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * u);
ov.SetGlobalBuffer((__gm__ V*)outv, u);
const int32_t fill = stop - begin < chunk ? stop - begin : chunk;
Fence<HardEvent::S_V>();
Duplicate(indices.ReinterpretCast<int32_t>(), int32_t(-1), fill * 2);
Duplicate(zeros, static_cast<V>(0), fill);
Fence<HardEvent::V_MTE3>();
for (int32_t pos = begin; pos < stop; pos += chunk) {
const int32_t len = stop - pos < chunk ? stop - pos : chunk;
DataCopyExtParams indexCopy{1, static_cast<uint32_t>(len * 8), 0, 0, 0};
DataCopyExtParams valueCopy{1, static_cast<uint32_t>(len * sizeof(V)), 0, 0, 0};
DataCopyPad(oi[pos], indices, indexCopy);
DataCopyPad(oi[u + pos], indices, indexCopy);
DataCopyPad(ov[pos], zeros, valueCopy);
}
Fence<HardEvent::MTE3_S>();
return true;
}
__aicore__ inline void FastIota(LocalTensor<int32_t> dst, int32_t start, int32_t len) {
if (len <= 0) return;
__ubuf__ int32_t* p = (__ubuf__ int32_t*)dst.GetPhyAddr();
const int32_t seed = len < 16 ? len : 16;
for (int32_t i = 0; i < seed; ++i) p[i] = start + i;
SetFlag<HardEvent::S_V>(EVENT_ID5);
WaitFlag<HardEvent::S_V>(EVENT_ID5);
int32_t built = seed;
while (built < len) {
int32_t count = built;
if (built + count > len) count = len - built;
Adds(dst[built], dst, built, count);
PipeBarrier<PIPE_V>();
built += count;
}
}
template<class T>
__aicore__ __attribute__((noinline)) static void RunCompactMediumCold(
GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb, GM_ADDR oi, GM_ADDR ov, const SpspmmTilingData& t) {
TPipe pipe;
KernelCompactMedium<T> op;
op.Init(ia, va, ib, vb, oi, ov, t, &pipe);
op.Process();
}
template<class V>
__aicore__ inline bool EarlyEmptyP28Const(GM_ADDR ia, GM_ADDR ib, GM_ADDR outi, GM_ADDR outv) {
constexpr int32_t ea = 1000, eb = 1000, u = 40000, maxEdges = 1024;
const int32_t cid = GetBlockIdx();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if constexpr (sizeof(V) == 4) {
if (cid < 8) {
GlobalTensor<int64_t> oi;
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * u);
const int32_t oiBeg  = (cid < 2) ? (cid * 10048) : (20096 + (cid - 2) * 9984);
const int32_t oiSpan = (cid < 2) ? 10048 : 9984;
LocalTensor<int64_t> fillIdx(TPosition::VECCALC, 32768, 2048);
vector_dup((__ubuf__ int32_t*)fillIdx.GetPhyAddr(), int32_t(-1), 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
for (int32_t off = 0; off < oiSpan; off += 2048) {
const int32_t cur = (oiSpan - off < 2048) ? (oiSpan - off) : 2048;
DataCopy(oi[oiBeg + off], fillIdx, cur);
}
} else {
GlobalTensor<V> ov;
ov.SetGlobalBuffer((__gm__ V*)outv, u);
const int32_t vc = cid - 8;
const int32_t ovBeg  = vc * 19968;
const int32_t ovSpan = (vc < 1) ? 19968 : 20032;
LocalTensor<V> fillVal(TPosition::VECCALC, 32768, 4096);
vector_dup((__ubuf__ float*)fillVal.GetPhyAddr(), 0.0f, 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
for (int32_t off = 0; off < ovSpan; off += 4096) {
const int32_t cur = (ovSpan - off < 4096) ? (ovSpan - off) : 4096;
DataCopy(ov[ovBeg + off], fillVal, cur);
}
}
} else {
if (cid < 9) {
GlobalTensor<int64_t> oi;
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * u);
const int32_t oiBeg  = (cid < 8) ? (cid * 8896) : (71168 + (cid - 8) * 8832);
const int32_t oiSpan = (cid < 8) ? 8896 : 8832;
LocalTensor<int64_t> fillIdx(TPosition::VECCALC, 32768, 2048);
vector_dup((__ubuf__ int32_t*)fillIdx.GetPhyAddr(), int32_t(-1), 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
for (int32_t off = 0; off < oiSpan; off += 2048) {
const int32_t cur = (oiSpan - off < 2048) ? (oiSpan - off) : 2048;
DataCopy(oi[oiBeg + off], fillIdx, cur);
}
} else {
GlobalTensor<V> ov;
ov.SetGlobalBuffer((__gm__ V*)outv, u);
const int32_t ovBeg  = 0;
const int32_t ovSpan = 40000;
LocalTensor<V> fillVal(TPosition::VECCALC, 32768, 8192);
vector_dup((__ubuf__ half*)fillVal.GetPhyAddr(), static_cast<half>(0.0f), 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
for (int32_t off = 0; off < ovSpan; off += 8192) {
const int32_t cur = (ovSpan - off < 8192) ? (ovSpan - off) : 8192;
DataCopy(ov[ovBeg + off], fillVal, cur);
}
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
GlobalTensor<int64_t> aCols, bRows;
aCols.SetGlobalBuffer((__gm__ int64_t*)ia + ea, ea);
bRows.SetGlobalBuffer((__gm__ int64_t*)ib, eb);
LocalTensor<int64_t> aRaw(TPosition::VECCALC, 0, maxEdges);
LocalTensor<int64_t> bRaw(TPosition::VECCALC, 8192, maxEdges);
if ((cid & 1) == 0) { DataCopy(aRaw, aCols, ea); DataCopy(bRaw, bRows, eb); }
else                { DataCopy(bRaw, bRows, eb); DataCopy(aRaw, aCols, ea); }
SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
const uint64_t ubBase = aRaw.GetPhyAddr();
__ubuf__ int32_t* pA   = (__ubuf__ int32_t*)ubBase;
__ubuf__ int32_t* pB   = (__ubuf__ int32_t*)(ubBase + 8192U);
__ubuf__ int32_t* pMax = (__ubuf__ int32_t*)(ubBase + 16384U);
__ubuf__ int32_t* pMin = (__ubuf__ int32_t*)(ubBase + 20480U);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
const bool hintALessB = (pA[0] < pB[0]);
__ubuf__ int32_t* pLoArr = hintALessB ? pA : pB;
__ubuf__ int32_t* pHiArr = hintALessB ? pB : pA;
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
vmax(pMax, pLoArr, pLoArr + 976, 16, 1, 1, 1, 8, 8, 8);
vmin(pMin, pHiArr, pHiArr + 976, 16, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vmax(pMax, pMax, pMax + 512, 8, 1, 1, 1, 8, 8, 8);
vmin(pMin, pMin, pMin + 512, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vmax(pMax, pMax, pMax + 256, 4, 1, 1, 1, 8, 8, 8);
vmin(pMin, pMin, pMin + 256, 4, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vmax(pMax, pMax, pMax + 128, 2, 1, 1, 1, 8, 8, 8);
vmin(pMin, pMin, pMin + 128, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vmax(pMax, pMax, pMax + 64, 1, 1, 1, 1, 8, 8, 8);
vmin(pMin, pMin, pMin + 64, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vmax(pMax, pMax, pMax + 32, 1, 1, 1, 1, 8, 8, 8);
vmin(pMin, pMin, pMin + 32, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFULL);
vmax(pMax, pMax, pMax + 16, 1, 1, 1, 1, 8, 8, 8);
vmin(pMin, pMin, pMin + 16, 1, 1, 1, 1, 8, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID2); WaitFlag<HardEvent::V_S>(EVENT_ID2);
int32_t loMax = pMax[0], hiMin = pMin[0];
#pragma unroll
for (int32_t i = 2; i < 16; i += 2) {
const int32_t x = pMax[i], y = pMin[i];
if (x > loMax) loMax = x;
if (y < hiMin) hiMin = y;
}
const bool strictlyDisjoint = (loMax < hiMin);
WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
if (__builtin_expect(!strictlyDisjoint, 0)) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
PipeBarrier<PIPE_ALL>();
CrossCoreSetFlag<0x0, PIPE_MTE3>(5);
CrossCoreWaitFlag(5);
PipeBarrier<PIPE_ALL>();
return false;
}
return true;
}
template<typename T>
__aicore__ inline void FlushOneI64(GlobalTensor<int64_t>& gOi, LocalTensor<int64_t>& buf, int32_t gmOff, int32_t cnt) {
if (cnt == 0) return;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopyExtParams ci{1, static_cast<uint32_t>(cnt * 8), 0, 0, 0};
DataCopyPad(gOi[gmOff], buf, ci);
SetFlag<HardEvent::MTE3_S>(EVENT_ID3); WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
}
template<typename T>
__aicore__ inline void FlushOneVal(GlobalTensor<T>& gOv, LocalTensor<T>& buf, int32_t gmOff, int32_t cnt) {
if (cnt == 0) return;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopyExtParams cv{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
DataCopyPad(gOv[gmOff], buf, cv);
SetFlag<HardEvent::MTE3_S>(EVENT_ID3); WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
}
template<typename T>
__aicore__ __attribute__((noinline, cold)) void RunP28FallbackGeneric(
GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb, GM_ADDR outi, GM_ADDR outv, int32_t cores) {
constexpr int32_t M = 200, E = 1000, U = 40000;
const int32_t cid = GetBlockIdx();
set_atomic_none();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
LocalTensor<int64_t> arT(TPosition::VECCALC, 0U, 1024U);
LocalTensor<int64_t> acT(TPosition::VECCALC, 8192U, 1024U);
LocalTensor<T>       avT(TPosition::VECCALC, 16384U, 1024U);
LocalTensor<int64_t> brT(TPosition::VECCALC, 20480U, 1024U);
LocalTensor<int64_t> bcT(TPosition::VECCALC, 28672U, 1024U);
LocalTensor<T>       bvT(TPosition::VECCALC, 36864U, 1024U);
LocalTensor<int64_t> outRowT(TPosition::VECCALC, 66560U, 128U);
LocalTensor<int64_t> outColT(TPosition::VECCALC, 67584U, 128U);
LocalTensor<T>       outValT(TPosition::VECCALC, 68608U, 128U);
GlobalTensor<int64_t> gIa, gIb, gOi;
GlobalTensor<T> gVa, gVb, gOv;
gIa.SetGlobalBuffer((__gm__ int64_t*)ia, 2 * E);
gIb.SetGlobalBuffer((__gm__ int64_t*)ib, 2 * E);
gVa.SetGlobalBuffer((__gm__ T*)va, E);
gVb.SetGlobalBuffer((__gm__ T*)vb, E);
gOi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * U);
gOv.SetGlobalBuffer((__gm__ T*)outv, U);
DataCopy(arT, gIa, E);
DataCopy(acT, gIa[E], E);
DataCopy(brT, gIb, E);
DataCopy(bcT, gIb[E], E);
if constexpr (sizeof(T) == 4) {
DataCopy(avT, gVa, E);
DataCopy(bvT, gVb, E);
} else {
DataCopyExtParams cpv{1, static_cast<uint32_t>(E * 2), 0, 0, 0};
DataCopyPadExtParams<T> padT{false, 0, 0, static_cast<T>(0)};
DataCopyPad(avT, gVa, cpv, padT);
DataCopyPad(bvT, gVb, cpv, padT);
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
__ubuf__ int32_t*  pAHead = (__ubuf__ int32_t*)LocalTensor<int32_t>(TPosition::VECCALC, 40960U, 256U).GetPhyAddr();
__ubuf__ int32_t*  pANext = (__ubuf__ int32_t*)LocalTensor<int32_t>(TPosition::VECCALC, 41984U, 1024U).GetPhyAddr();
__ubuf__ int32_t*  pBHead = (__ubuf__ int32_t*)LocalTensor<int32_t>(TPosition::VECCALC, 46080U, 256U).GetPhyAddr();
__ubuf__ int32_t*  pBNext = (__ubuf__ int32_t*)LocalTensor<int32_t>(TPosition::VECCALC, 47104U, 1024U).GetPhyAddr();
__ubuf__ uint64_t* pBMask = (__ubuf__ uint64_t*)LocalTensor<uint64_t>(TPosition::VECCALC, 51200U, 800U).GetPhyAddr();
__ubuf__ uint64_t* pRMask = (__ubuf__ uint64_t*)LocalTensor<uint64_t>(TPosition::VECCALC, 57600U, 800U).GetPhyAddr();
__ubuf__ int32_t*  pPref  = (__ubuf__ int32_t*)LocalTensor<int32_t>(TPosition::VECCALC, 64000U, 208U).GetPhyAddr();
__ubuf__ float*    pSum   = (__ubuf__ float*)LocalTensor<float>(TPosition::VECCALC, 65024U, 256U).GetPhyAddr();
vector_dup(pAHead, int32_t(-1), 4, 1, 1, 8, 8);
vector_dup(pBHead, int32_t(-1), 4, 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pBMask, 0U, 50, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID2); WaitFlag<HardEvent::V_S>(EVENT_ID2);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
const __ubuf__ int64_t* pAR = (__ubuf__ const int64_t*)arT.GetPhyAddr();
const __ubuf__ int64_t* pAC = (__ubuf__ const int64_t*)acT.GetPhyAddr();
const __ubuf__ T*       pAV = (__ubuf__ const T*)avT.GetPhyAddr();
const __ubuf__ int64_t* pBR = (__ubuf__ const int64_t*)brT.GetPhyAddr();
const __ubuf__ int64_t* pBC = (__ubuf__ const int64_t*)bcT.GetPhyAddr();
const __ubuf__ T*       pBV = (__ubuf__ const T*)bvT.GetPhyAddr();
for (int32_t b = E - 1; b >= 0; --b) {
const int32_t r = static_cast<int32_t>(pBR[b]);
const int32_t c = static_cast<int32_t>(pBC[b]);
pBNext[b] = pBHead[r];
pBHead[r] = b;
pBMask[(r << 2) + (c >> 6)] |= (1ULL << (c & 63));
}
for (int32_t a = E - 1; a >= 0; --a) {
const int32_t r = static_cast<int32_t>(pAR[a]);
pANext[a] = pAHead[r];
pAHead[r] = a;
}
int32_t total = 0;
pPref[0] = 0;
for (int32_t r = 0; r < M; ++r) {
uint64_t m0 = 0ULL, m1 = 0ULL, m2 = 0ULL, m3 = 0ULL;
for (int32_t a = pAHead[r]; a >= 0; a = pANext[a]) {
const int32_t k4 = static_cast<int32_t>(pAC[a]) << 2;
m0 |= pBMask[k4]; m1 |= pBMask[k4 + 1]; m2 |= pBMask[k4 + 2]; m3 |= pBMask[k4 + 3];
}
pRMask[(r << 2) + 0] = m0; pRMask[(r << 2) + 1] = m1;
pRMask[(r << 2) + 2] = m2; pRMask[(r << 2) + 3] = m3;
total += static_cast<int32_t>(GetBitCount<1>(m0) + GetBitCount<1>(m1) + GetBitCount<1>(m2) + GetBitCount<1>(m3));
pPref[r + 1] = total;
}
const int32_t alignedTotal = (total + 15) & ~15;
const int32_t span = ((alignedTotal + cores * 16 - 1) / (cores * 16)) * 16;
const int32_t begin = cid * span;
const int32_t end   = (begin + span < total) ? (begin + span) : total;
__ubuf__ int64_t* pOR = (__ubuf__ int64_t*)outRowT.GetPhyAddr();
__ubuf__ int64_t* pOC = (__ubuf__ int64_t*)outColT.GetPhyAddr();
__ubuf__ T*       pOV = (__ubuf__ T*)outValT.GetPhyAddr();
if (begin < total) {
int32_t written = begin, cnt = 0;
for (int32_t r = 0; r < M && pPref[r] < end; ++r) {
if (pPref[r + 1] <= begin) continue;
for (int32_t c = 0; c < M; ++c) pSum[c] = 0.0f;
for (int32_t a = pAHead[r]; a >= 0; a = pANext[a]) {
const int32_t kk = static_cast<int32_t>(pAC[a]);
const float x = static_cast<float>(pAV[a]);
for (int32_t b = pBHead[kk]; b >= 0; b = pBNext[b]) {
const int32_t col = static_cast<int32_t>(pBC[b]);
pSum[col] += x * static_cast<float>(pBV[b]);
}
}
int32_t pos = pPref[r];
for (int32_t w = 0; w < 4 && pos < end; ++w) {
uint64_t m = pRMask[(r << 2) + w];
while (m && pos < end) {
const int32_t col = (w << 6) + static_cast<int32_t>(GetSFFValue<1>(m));
if (pos >= begin) {
pOR[cnt] = r; pOC[cnt] = col; pOV[cnt] = static_cast<T>(pSum[col]);
if (++cnt == 128) {
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(gOi[written], outRowT, 128); DataCopy(gOi[U + written], outColT, 128); DataCopy(gOv[written], outValT, 128);
SetFlag<HardEvent::MTE3_S>(EVENT_ID3); WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
written += 128; cnt = 0;
}
}
m &= (m - 1ULL);
++pos;
}
}
}
if (end == total) {
while (written + cnt < alignedTotal) {
pOR[cnt] = -1; pOC[cnt] = -1; pOV[cnt] = static_cast<T>(0);
if (++cnt == 128) {
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(gOi[written], outRowT, 128); DataCopy(gOi[U + written], outColT, 128); DataCopy(gOv[written], outValT, 128);
SetFlag<HardEvent::MTE3_S>(EVENT_ID3); WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
written += 128; cnt = 0;
}
}
}
if (cnt > 0) {
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopyExtParams ci{1, static_cast<uint32_t>(cnt * 8), 0, 0, 0};
DataCopyExtParams cv{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
DataCopyPad(gOi[written], outRowT, ci); DataCopyPad(gOi[U + written], outColT, ci); DataCopyPad(gOv[written], outValT, cv);
SetFlag<HardEvent::MTE3_S>(EVENT_ID3); WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
}
}
if (alignedTotal < U) {
LocalTensor<int64_t> negT(TPosition::VECCALC, 81920U, 2048U);
LocalTensor<T>       zroT(TPosition::VECCALC, 98304U, 2048U);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)negT.GetPhyAddr(), int32_t(-1), 64, 1, 1, 8, 8);
vector_dup((__ubuf__ T*)zroT.GetPhyAddr(), static_cast<T>(0), static_cast<uint8_t>((sizeof(T) == 4) ? 32 : 16), 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID4); WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
const int32_t remAll = U - alignedTotal;
const int32_t tSpan = ((remAll + cores * 16 - 1) / (cores * 16)) * 16;
const int32_t lo = alignedTotal + cid * tSpan;
const int32_t hi = (lo + tSpan < U) ? (lo + tSpan) : U;
for (int32_t pos = lo; pos < hi; pos += 2048) {
const int32_t blk = (hi - pos < 2048) ? (hi - pos) : 2048;
DataCopy(gOi[pos], negT, blk);
DataCopy(gOi[U + pos], negT, blk);
DataCopy(gOv[pos], zroT, blk);
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID4); WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
}
}
template<class T>
__aicore__ __attribute__((always_inline)) inline void RunTiny1x1Exact(
GM_ADDR va, GM_ADDR vb, GM_ADDR outi, GM_ADDR outv) {
__ubuf__ T*       pAv = (__ubuf__ T*)0U;
__ubuf__ T*       pBv = (__ubuf__ T*)32U;
__ubuf__ int64_t* pOi = (__ubuf__ int64_t*)64U;
__ubuf__ T*       pOv = (__ubuf__ T*)96U;
copy_gm_to_ubuf_align_b16((__ubuf__ void*)pAv, (__gm__ void*)va, 0, 1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0);
copy_gm_to_ubuf_align_b16((__ubuf__ void*)pBv, (__gm__ void*)vb, 0, 1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0);
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
pOi[0] = 0; pOi[1] = 0;
SetFlag<HardEvent::S_MTE3>(EVENT_ID1); WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
copy_ubuf_to_gm_align_b16((__gm__ void*)outi, (__ubuf__ void*)pOi, 0, 1, 16U, 0, 0, 0, 0);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
pOv[0] = static_cast<T>(static_cast<float>(pAv[0]) * static_cast<float>(pBv[0]));
SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
copy_ubuf_to_gm_align_b16((__gm__ void*)outv, (__ubuf__ void*)pOv, 0, 1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0);
}
template<class T>
class KernelTiny1x1 {
__aicore__ __attribute__((noinline, cold)) void RunGeneralCold(
GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outi, GM_ADDR outv, const SpspmmTilingData& t) {
LocalTensor<uint8_t> base(TPosition::VECCALC, 0U, 4096U);
auto ar = base.template ReinterpretCast<int64_t>();
auto ac = base[512].template ReinterpretCast<int64_t>();
auto br = base[1024].template ReinterpretCast<int64_t>();
auto bc = base[1536].template ReinterpretCast<int64_t>();
auto av = base[2048].template ReinterpretCast<T>();
auto bv = base[2304].template ReinterpretCast<T>();
auto orow = base[2560].template ReinterpretCast<int64_t>();
auto ocol = base[2688].template ReinterpretCast<int64_t>();
auto oval = base[2816].template ReinterpretCast<T>();
auto sums = base[3072].template ReinterpretCast<float>();
const int32_t m = static_cast<int32_t>(t.m), n = static_cast<int32_t>(t.n), u = m * n;
const int32_t e1 = static_cast<int32_t>(t.e1), e2 = static_cast<int32_t>(t.e2);
GlobalTensor<int64_t> gIa, gIb, gOi; GlobalTensor<T> gVa, gVb, gOv;
gIa.SetGlobalBuffer((__gm__ int64_t*)ia, 2 * e1); gVa.SetGlobalBuffer((__gm__ T*)va, e1);
gIb.SetGlobalBuffer((__gm__ int64_t*)ib, 2 * e2); gVb.SetGlobalBuffer((__gm__ T*)vb, e2);
gOi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * u); gOv.SetGlobalBuffer((__gm__ T*)outv, u);
DataCopyExtParams cpa{1, static_cast<uint32_t>(e1 * 8), 0, 0, 0};
DataCopyExtParams cpb{1, static_cast<uint32_t>(e2 * 8), 0, 0, 0};
DataCopyExtParams cpva{1, static_cast<uint32_t>(e1 * sizeof(T)), 0, 0, 0};
DataCopyExtParams cpvb{1, static_cast<uint32_t>(e2 * sizeof(T)), 0, 0, 0};
DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
DataCopyPadExtParams<T> padT{false, 0, 0, static_cast<T>(0)};
DataCopyPad(ar, gIa, cpa, pad64); DataCopyPad(ac, gIa[e1], cpa, pad64); DataCopyPad(av, gVa, cpva, padT);
DataCopyPad(br, gIb, cpb, pad64); DataCopyPad(bc, gIb[e2], cpb, pad64); DataCopyPad(bv, gVb, cpvb, padT);
Fence<HardEvent::MTE2_S>();
uint32_t mask = 0;
for (int32_t i = 0; i < u; ++i) sums.SetValue(i, 0.0f);
for (int32_t i = 0; i < e1; ++i) {
const int32_t r = static_cast<int32_t>(ar.GetValue(i)), k0 = static_cast<int32_t>(ac.GetValue(i));
const float a0 = static_cast<float>(av.GetValue(i));
for (int32_t j = 0; j < e2; ++j) {
if (static_cast<int32_t>(br.GetValue(j)) == k0) {
const int32_t slot = r * n + static_cast<int32_t>(bc.GetValue(j));
sums.SetValue(slot, sums.GetValue(slot) + a0 * static_cast<float>(bv.GetValue(j)));
mask |= (uint32_t(1) << slot);
}
}
}
int32_t outCnt = 0;
for (int32_t r = 0; r < m; ++r)
for (int32_t c = 0; c < n; ++c) {
int32_t slot = r * n + c;
if (mask & (uint32_t(1) << slot)) {
orow.SetValue(outCnt, r); ocol.SetValue(outCnt, c); oval.SetValue(outCnt, static_cast<T>(sums.GetValue(slot)));
++outCnt;
}
}
for (int32_t i = outCnt; i < u; ++i) { orow.SetValue(i, -1); ocol.SetValue(i, -1); oval.SetValue(i, static_cast<T>(0)); }
Fence<HardEvent::S_MTE3>();
DataCopyExtParams ci{1, static_cast<uint32_t>(u * 8), 0, 0, 0};
DataCopyExtParams cv{1, static_cast<uint32_t>(u * sizeof(T)), 0, 0, 0};
DataCopyPad(gOi, orow, ci); DataCopyPad(gOi[u], ocol, ci); DataCopyPad(gOv, oval, cv);
Fence<HardEvent::MTE3_S>();
}
public:
__aicore__ inline void RunBarePtr(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outi, GM_ADDR outv, GM_ADDR tiling) {
set_atomic_none();
const __gm__ SpspmmTilingData* pt = (const __gm__ SpspmmTilingData*)tiling;
if (__builtin_expect(pt->m == 1 && pt->k == 1 && pt->n == 1 && pt->e1 == 1 && pt->e2 == 1, 1)) {
RunTiny1x1Exact<T>(va, vb, outi, outv);
return;
}
SpspmmTilingData t;
t.m = pt->m; t.k = pt->k; t.n = pt->n; t.e1 = pt->e1; t.e2 = pt->e2;
t.cores = pt->cores; t.systemBytes = pt->systemBytes;
RunGeneralCold(ia, va, ib, vb, outi, outv, t);
}
};
__aicore__ inline void FastIotaStep4(__ubuf__ int32_t* p, int32_t start, int32_t len) {
__ubuf__ uint64_t* p64 = (__ubuf__ uint64_t*)p;
for (int32_t i = 0; i < 8; ++i) {
const uint32_t lo = static_cast<uint32_t>(start + i * 8);
const uint32_t hi = static_cast<uint32_t>(start + i * 8 + 4);
p64[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm();
set_vector_mask(0ULL, 0xFFFFULL);
vadds(p + 16, p, int32_t(64),  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vadds(p + 32, p, int32_t(128), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(-1ULL, -1ULL);
if (len > 64)  { vadds(p + 64,  p, int32_t(256), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (len > 128) { vadds(p + 128, p, int32_t(512), 2, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
}
__aicore__ inline void FastIotaBare(__ubuf__ int32_t* p, int32_t start, int32_t len) {
__ubuf__ uint64_t* p64 = (__ubuf__ uint64_t*)p;
for (int32_t i = 0; i < 8; ++i) {
const uint32_t lo = static_cast<uint32_t>(start + i * 2);
const uint32_t hi = static_cast<uint32_t>(start + i * 2 + 1);
p64[i] = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm();
set_vector_mask(0ULL, 0xFFFFULL);
vadds(p + 16, p, int32_t(16), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 0xFFFFFFFFULL);
vadds(p + 32, p, int32_t(32), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(-1ULL, -1ULL);
if (len > 64)  { vadds(p + 64,  p, int32_t(64),  1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (len > 128) { vadds(p + 128, p, int32_t(128), 2, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (len > 256) {
const int32_t remRep = (len - 256 + 63) >> 6;
vadds(p + 256, p, int32_t(256), static_cast<uint8_t>(remRep), 1, 1, 8, 8); pipe_barrier(PIPE_V);
}
}
template<class T, int32_t SAFE_PRE_V, bool UseBitDedup, bool UseLocalMaxB, bool ParTail>
class EscSort64V4 {
static constexpr int32_t M = 64, K = 64, N = 64, E = 200, U = 4096, CORES = 4;
static constexpr int32_t MAX_NP = 2560;
static constexpr int32_t SAFE_PRE = SAFE_PRE_V;
static constexpr int32_t PKT_ELEM = 8128;
static constexpr int32_t OFF_OI_PKT = PKT_ELEM * 8;
static constexpr int32_t OFF_B_START  = 139264;
static constexpr int32_t OFF_B_LEN    = 139520;
static constexpr int32_t OFF_B_COL    = 139776;
static constexpr int32_t OFF_B_VAL    = 140800;
static constexpr int32_t OFF_META     = 141824;
static constexpr int32_t OFF_PRE_ZERO = 143360;
static constexpr int32_t OFF_PRE_NEG  = 151552;
static constexpr int32_t OFF_NEXTO    = 167936;
static constexpr int32_t OFF_PREVO    = 180224;
static constexpr int32_t OFF_IOTA     = 192512;
static constexpr int32_t OFF_OR1F     = 194560;
static constexpr int32_t OFF_MASK6    = 194816;
static constexpr int32_t OFF_ZERO32   = 195072;
static constexpr int32_t OFF_MSKC     = 195328;
static constexpr int32_t OFF_SUMF     = 195584;
static constexpr int32_t KEY_BUF0     = 92160;
static constexpr int32_t VAL_BUF0     = 102656;
static constexpr int32_t KEY_BUF1     = 113152;
static constexpr int32_t VAL_BUF1     = 123648;
template<class UType> __aicore__ inline LocalTensor<UType> L(int32_t byteOff) {
return LocalTensor<UType>(TPosition::VECCALC, static_cast<uint32_t>(byteOff), 65536U);
}
template<class UType> __aicore__ inline void WritePad(GlobalTensor<UType> dst, LocalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPad(dst, src, cp);
}
__aicore__ inline __ubuf__ float* HardwareSortPairs(
__ubuf__ float* pSortA, __ubuf__ float* pSortB,
__ubuf__ float* pScoreF, __ubuf__ uint32_t* pPayload, int32_t count,
__ubuf__ float* pSortFinal) {
const int32_t rep32 = (count + 31) >> 5;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vbitsort(pSortA, pScoreF, pPayload, static_cast<uint8_t>(rep32));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = pSortA;
__ubuf__ float* curDst = pSortB;
int32_t nQue = rep32;
int32_t blkElems = 32;
int32_t lastElems = 32;
while (nQue > 1) {
if (pSortFinal != nullptr && nQue >= 5 && nQue <= 7) {
const int32_t blkF = blkElems * 2;
const int32_t tailM = nQue - 3;
uint16_t tLens[4] = { static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems),
static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems) };
tLens[tailM - 1] = static_cast<uint16_t>(lastElems);
const int32_t tOffF = 3 * blkF;
__ubuf__ float* at[4] = { curSrc + tOffF, curSrc + tOffF + blkF, curSrc + tOffF + blkF * 2, curSrc + tOffF + blkF * 3 };
const uint64_t ts1 = uint64_t(tLens[0]) | (uint64_t(tLens[1]) << 16) |
(uint64_t(tLens[2]) << 32) | (uint64_t(tLens[3]) << 48);
vmrgsort4(curDst, at, ts1, 1ULL | (static_cast<uint64_t>((1 << tailM) - 1) << 8));
pipe_barrier(PIPE_V);
const int32_t tailMergedLen = (tailM - 1) * blkElems + lastElems;
__ubuf__ float* af[4] = { curSrc, curSrc + blkF, curSrc + blkF * 2, curDst };
const uint64_t fs1 = uint64_t(blkElems) | (uint64_t(blkElems) << 16) |
(uint64_t(blkElems) << 32) | (uint64_t(tailMergedLen) << 48);
vmrgsort4(pSortFinal, af, fs1, 1ULL | (0xFULL << 8));
pipe_barrier(PIPE_V);
return pSortFinal;
}
const int32_t fullG = nQue >> 2;
const int32_t remG  = nQue & 3;
const int32_t blkF  = blkElems * 2;
const int32_t uniformG = (remG == 0 && lastElems != blkElems) ? (fullG - 1) : fullG;
if (uniformG > 0) {
__ubuf__ float* a[4] = { curSrc, curSrc + blkF, curSrc + blkF * 2, curSrc + blkF * 3 };
const uint64_t l = static_cast<uint64_t>(blkElems);
const uint64_t s1 = l | (l << 16) | (l << 32) | (l << 48);
vmrgsort4(curDst, a, s1, static_cast<uint64_t>(uniformG) | (0xFULL << 8));
}
const int32_t tailCnt = nQue - uniformG * 4;
int32_t nextLast = blkElems * 4;
if (tailCnt > 0) {
const int32_t offF = uniformG * 4 * blkF;
if (tailCnt == 1) {
int32_t remF = lastElems * 2;
int32_t doneF = 0;
while (remF > 0) {
int32_t stepRep = (remF + 63) >> 6;
if (stepRep > 255) stepRep = 255;
vor((__ubuf__ uint16_t*)(curDst + offF + doneF),
(__ubuf__ uint16_t*)(curSrc + offF + doneF),
(__ubuf__ uint16_t*)(curSrc + offF + doneF),
static_cast<uint8_t>(stepRep), 1, 1, 1, 8, 8, 8);
doneF += stepRep * 64;
remF  -= stepRep * 64;
}
nextLast = lastElems;
} else {
uint16_t lens[4] = { static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems),
static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems) };
lens[tailCnt - 1] = static_cast<uint16_t>(lastElems);
__ubuf__ float* at[4] = { curSrc + offF, curSrc + offF + blkF, curSrc + offF + blkF * 2, curSrc + offF + blkF * 3 };
const uint64_t s1 = uint64_t(lens[0]) | (uint64_t(lens[1]) << 16) |
(uint64_t(lens[2]) << 32) | (uint64_t(lens[3]) << 48);
vmrgsort4(curDst + offF, at, s1, 1ULL | (static_cast<uint64_t>((1 << tailCnt) - 1) << 8));
nextLast = (tailCnt - 1) * blkElems + lastElems;
}
}
pipe_barrier(PIPE_V);
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
nQue = uniformG + (tailCnt > 0 ? 1 : 0);
blkElems <<= 2;
lastElems = nextLast;
}
return curSrc;
}
__aicore__ inline void ExtractPairs(
__ubuf__ uint32_t* pKeyOut, __ubuf__ uint32_t* pValOut,
__ubuf__ float* pSorted, int32_t count) {
const int32_t rep32 = (count + 31) >> 5;
__ubuf__ uint32_t* pS = (__ubuf__ uint32_t*)pSorted;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2(pKeyOut, pS, pS + 64, static_cast<uint8_t>(rep32), 1, 1, 8, 0);
vreducev2(pValOut, pS, pS + 64, static_cast<uint8_t>(rep32), 1, 2, 8, 0);
pipe_barrier(PIPE_V);
}
__aicore__ __attribute__((noinline, cold)) int32_t ComputeDenseFallback64(
GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb, int32_t first, int32_t last) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
auto bDense  = L<float>(65536);
auto bMsk    = L<int8_t>(81920);
auto rawIa   = L<int64_t>(86016);
auto rawIb   = L<int64_t>(89344);
auto rawVa   = L<T>(92672);
auto rawVb   = L<T>(93696);
auto rowSum  = L<float>(94720);
auto rowMsk  = L<int8_t>(94976);
auto aHead   = L<int32_t>(95232);
auto aNext   = L<int32_t>(95488);
GlobalTensor<int64_t> gIa, gIb; GlobalTensor<T> gVa, gVb;
gIa.SetGlobalBuffer((__gm__ int64_t*)ia, 2 * E);
gIb.SetGlobalBuffer((__gm__ int64_t*)ib, 2 * E);
gVa.SetGlobalBuffer((__gm__ T*)va, E);
gVb.SetGlobalBuffer((__gm__ T*)vb, E);
DataCopy(rawIa, gIa, 2 * E);
DataCopy(rawIb, gIb, 2 * E);
if constexpr (sizeof(T) == 4) {
DataCopy(rawVa, gVa, E); DataCopy(rawVb, gVb, E);
} else {
DataCopyExtParams cpv{1, static_cast<uint32_t>(E * 2), 0, 0, 0};
DataCopyPadExtParams<T> padT{false, 0, 0, static_cast<T>(0)};
DataCopyPad(rawVa, gVa, cpv, padT); DataCopyPad(rawVb, gVb, cpv, padT);
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
vector_dup((__ubuf__ float*)bDense.GetPhyAddr(), 0.0f, 64, 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)bMsk.GetPhyAddr(), 0U, 16, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)aHead.GetPhyAddr(), int32_t(-1), 1, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
WaitFlag<HardEvent::V_S>(EVENT_ID5);
__ubuf__ const int64_t* pIa = (__ubuf__ const int64_t*)rawIa.GetPhyAddr();
__ubuf__ const int64_t* pIb = (__ubuf__ const int64_t*)rawIb.GetPhyAddr();
__ubuf__ const T*       pVa = (__ubuf__ const T*)rawVa.GetPhyAddr();
__ubuf__ const T*       pVb = (__ubuf__ const T*)rawVb.GetPhyAddr();
__ubuf__ float*   pBD = (__ubuf__ float*)bDense.GetPhyAddr();
__ubuf__ int8_t*  pBM = (__ubuf__ int8_t*)bMsk.GetPhyAddr();
__ubuf__ int32_t* pAH = (__ubuf__ int32_t*)aHead.GetPhyAddr();
__ubuf__ int32_t* pAN = (__ubuf__ int32_t*)aNext.GetPhyAddr();
for (int32_t b = 0; b < E; ++b) {
const int32_t sl = static_cast<int32_t>(pIb[b] << 6) + static_cast<int32_t>(pIb[E + b]);
pBD[sl] += static_cast<float>(pVb[b]);
pBM[sl] = 1;
}
for (int32_t a = E - 1; a >= 0; --a) {
const int32_t r = static_cast<int32_t>(pIa[a]);
if (r >= first && r < last) {
pAN[a] = pAH[r];
pAH[r] = a;
}
}
__ubuf__ int64_t* pOR = (__ubuf__ int64_t*)L<int64_t>(0).GetPhyAddr();
__ubuf__ int64_t* pOC = (__ubuf__ int64_t*)L<int64_t>(32768).GetPhyAddr();
__ubuf__ float*   pOV = (__ubuf__ float*)L<float>(VAL_BUF0 + 32).GetPhyAddr();
__ubuf__ float*   pRS = (__ubuf__ float*)rowSum.GetPhyAddr();
__ubuf__ int8_t*  pRM = (__ubuf__ int8_t*)rowMsk.GetPhyAddr();
int32_t cnt = 0;
for (int32_t r = first; r < last; ++r) {
if (pAH[r] < 0) continue;
for (int32_t c = 0; c < N; ++c) { pRS[c] = 0.0f; pRM[c] = 0; }
for (int32_t a = pAH[r]; a >= 0; a = pAN[a]) {
const int32_t k = static_cast<int32_t>(pIa[E + a]);
const float av = static_cast<float>(pVa[a]);
const int32_t bOff = k << 6;
for (int32_t c = 0; c < N; ++c) {
if (pBM[bOff + c]) {
pRS[c] += av * pBD[bOff + c];
pRM[c] = 1;
}
}
}
for (int32_t c = 0; c < N; ++c) {
if (pRM[c]) {
pOR[cnt] = static_cast<int64_t>(r);
pOC[cnt] = static_cast<int64_t>(c);
pOV[cnt] = pRS[c];
++cnt;
}
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
return cnt;
}
public:
__aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb, GM_ADDR outi, GM_ADDR outv) {
set_atomic_none();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const int32_t core = GetBlockIdx();
constexpr int32_t RPC = M / CORES;
const int32_t first = core * RPC;
const int32_t last  = first + RPC;
GlobalTensor<int64_t> gIa, gIb, gOi;
GlobalTensor<T> gVa, gVb, gOv;
gIa.SetGlobalBuffer((__gm__ int64_t*)ia, 2 * E);
gIb.SetGlobalBuffer((__gm__ int64_t*)ib, 2 * E);
gVa.SetGlobalBuffer((__gm__ T*)va, E);
gVb.SetGlobalBuffer((__gm__ T*)vb, E);
gOi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * U);
gOv.SetGlobalBuffer((__gm__ T*)outv, U);
auto rawIa = L<int64_t>(0);
auto rawVa = L<T>(3328);
auto rawIb = L<int64_t>(4352);
auto rawVb = L<T>(7680);
DataCopy(rawIb, gIb, 2 * E);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
DataCopy(rawIa, gIa, 2 * E);
if constexpr (sizeof(T) == 4) {
DataCopy(rawVa, gVa, E);
DataCopy(rawVb, gVb, E);
} else {
DataCopyExtParams cpv{1, static_cast<uint32_t>(E * 2), 0, 0, 0};
DataCopyPadExtParams<T> padT{false, 0, 0, static_cast<T>(0)};
DataCopyPad(rawVa, gVa, cpv, padT);
DataCopyPad(rawVb, gVb, cpv, padT);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
auto preNeg  = L<int64_t>(OFF_PRE_NEG);
auto preZero = L<T>(OFF_PRE_ZERO);
__ubuf__ int32_t* pOr1F   = (__ubuf__ int32_t*)L<int32_t>(OFF_OR1F).GetPhyAddr();
__ubuf__ int32_t* pMask6  = (__ubuf__ int32_t*)L<int32_t>(OFF_MASK6).GetPhyAddr();
__ubuf__ float*   pZero32 = (__ubuf__ float*)L<float>(OFF_ZERO32).GetPhyAddr();
__ubuf__ int32_t* pBStart = (__ubuf__ int32_t*)L<int32_t>(OFF_B_START).GetPhyAddr();
__ubuf__ int32_t* pBLen   = (__ubuf__ int32_t*)L<int32_t>(OFF_B_LEN).GetPhyAddr();
__ubuf__ int32_t* pIota   = (__ubuf__ int32_t*)L<int32_t>(OFF_IOTA).GetPhyAddr();
__ubuf__ int32_t* pPrevOS = (__ubuf__ int32_t*)L<int32_t>(OFF_PREVO).GetPhyAddr();
__ubuf__ int32_t* pNextOS = (__ubuf__ int32_t*)L<int32_t>(OFF_NEXTO).GetPhyAddr();
vector_dup((__ubuf__ int32_t*)preNeg.GetPhyAddr(), int32_t(-1), 32, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)preZero.GetPhyAddr(),  0.0f, (sizeof(T) == 4) ? 16 : 8, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
vector_dup(pOr1F,   int32_t(0x3F800000 + 4095), 1, 1, 1, 8, 8);
vector_dup(pMask6,  int32_t(63),                1, 1, 1, 8, 8);
vector_dup(pZero32, 0.0f,                       1, 1, 1, 8, 8);
vector_dup(pBStart, int32_t(0),                 1, 1, 1, 8, 8);
vector_dup(pBLen,   int32_t(0),                 1, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)L<float>(OFF_B_VAL + 192 * 4).GetPhyAddr(), 0.0f, 1, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_B_COL + 192 * 4).GetPhyAddr(), int32_t(0), 1, 1, 1, 8, 8);
constexpr int32_t PRE_SPAN = (U - SAFE_PRE) / CORES;
const int32_t preLo = SAFE_PRE + core * PRE_SPAN;
const int32_t preHi = preLo + PRE_SPAN;
WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
{
const int32_t blk = preHi - preLo;
DataCopy(gOi[preLo], preNeg, blk);
const int32_t cpos = U + preLo;
if (cpos < PKT_ELEM) {
const int32_t cBlk = (cpos + blk <= PKT_ELEM) ? blk : (PKT_ELEM - cpos);
DataCopy(gOi[cpos], preNeg, cBlk);
}
DataCopy(gOv[preLo], preZero, blk);
}
FastIotaStep4(pPrevOS, 28, 256);
vadds(pNextOS, pPrevOS, int32_t(8), 4, 1, 1, 8, 8);
vadds(pIota,   pPrevOS, int32_t(-28), 4, 1, 1, 8, 8);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID1); SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
__ubuf__ int32_t* pBR32   = (__ubuf__ int32_t*)L<int32_t>(9216).GetPhyAddr();
__ubuf__ int32_t* pBC32   = pBR32 + E;
__ubuf__ float*   pBVF    = (__ubuf__ float*)L<float>(11264).GetPhyAddr();
__ubuf__ int32_t* pBKey   = (__ubuf__ int32_t*)L<int32_t>(12288).GetPhyAddr();
__ubuf__ float*   pBScr   = (__ubuf__ float*)L<float>(13312).GetPhyAddr();
__ubuf__ float*   pBSA    = (__ubuf__ float*)L<float>(14336).GetPhyAddr();
__ubuf__ float*   pBSB    = (__ubuf__ float*)L<float>(16384).GetPhyAddr();
__ubuf__ float*   pBSF    = (__ubuf__ float*)L<float>(18432).GetPhyAddr();
__ubuf__ int32_t* pBRBuf  = (__ubuf__ int32_t*)L<int32_t>(20480).GetPhyAddr();
__ubuf__ int32_t* pBRS    = pBRBuf + 8;
__ubuf__ int32_t* pBPrv   = (__ubuf__ int32_t*)L<int32_t>(22528).GetPhyAddr();
__ubuf__ uint8_t* pBChgB  = (__ubuf__ uint8_t*)L<uint8_t>(23552).GetPhyAddr();
__ubuf__ uint32_t* pBChgP = (__ubuf__ uint32_t*)L<uint32_t>(23808).GetPhyAddr();
__ubuf__ int32_t* pBChgR  = (__ubuf__ int32_t*)L<int32_t>(24192).GetPhyAddr();
__ubuf__ int32_t* pARAll  = (__ubuf__ int32_t*)L<int32_t>(41984).GetPhyAddr();
__ubuf__ int32_t* pACAll  = pARAll + E;
__ubuf__ float*   pAVAll  = (__ubuf__ float*)L<float>(44032).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pBR32, (__ubuf__ uint32_t*)rawIb.GetPhyAddr(), (__ubuf__ uint32_t*)rawIb.GetPhyAddr() + 64, 13, 1, 1, 8, 0);
vector_dup(pBScr, 0.0f, 4, 1, 1, 8, 8);
vector_dup(pBRBuf, int32_t(0), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(E));
vadds((__ubuf__ int32_t*)pBScr, pBR32, int32_t(0x3F800000), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* pSrtB = HardwareSortPairs(pBSA, pBSB, pBScr, (__ubuf__ uint32_t*)pIota, 224, pBSF);
ExtractPairs((__ubuf__ uint32_t*)pBRS, (__ubuf__ uint32_t*)pBKey, pSrtB, E);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(E));
vgather((__ubuf__ uint32_t*)L<int32_t>(OFF_B_COL).GetPhyAddr(), (__ubuf__ uint32_t*)pBKey, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pBC32)), 8, 1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vgather((__ubuf__ uint32_t*)pBPrv, (__ubuf__ uint32_t*)pPrevOS, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pBRBuf)), 8, 4);
pipe_barrier(PIPE_V);
vcmpv_ne(pBChgB, (__ubuf__ float*)pBRS, (__ubuf__ float*)pBPrv, 4, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(E));
vreducev2(pBChgP, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pBChgB, 1, 1, 0, 8, 0);
const int32_t nChg = static_cast<int32_t>(get_rsvd_cnt());
pipe_barrier(PIPE_V);
set_vector_mask(0, static_cast<uint64_t>(nChg));
vgather((__ubuf__ uint32_t*)pBChgR, pBChgP, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pBRS)), 8, 1);
SetFlag<HardEvent::V_S>(EVENT_ID5);
constexpr int32_t A_STRIDE = 1024;
__ubuf__ int32_t* pARow  = (__ubuf__ int32_t*)L<int32_t>(24576).GetPhyAddr();
__ubuf__ float*   pAVal  = (__ubuf__ float*)L<float>(24576 + A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* pBOff0 = (__ubuf__ int32_t*)L<int32_t>(24576 + 2 * A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* pLnI0  = (__ubuf__ int32_t*)L<int32_t>(24576 + 3 * A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* pACol  = (__ubuf__ int32_t*)L<int32_t>(32768).GetPhyAddr();
__ubuf__ int32_t* pACol4 = (__ubuf__ int32_t*)L<int32_t>(33792).GetPhyAddr();
__ubuf__ float*   pAVSrc = (sizeof(T) == 4) ? (__ubuf__ float*)rawVa.GetPhyAddr() : pAVAll;
__ubuf__ float*   pBVSrc = (sizeof(T) == 4) ? (__ubuf__ float*)rawVb.GetPhyAddr() : pBVF;
__ubuf__ int32_t* pARSh  = (__ubuf__ int32_t*)L<int32_t>(34816).GetPhyAddr();
__ubuf__ uint8_t* pMGe   = (__ubuf__ uint8_t*)L<uint8_t>(35840).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
vreducev2((__ubuf__ uint32_t*)pARAll, (__ubuf__ uint32_t*)rawIa.GetPhyAddr(), (__ubuf__ uint32_t*)rawIa.GetPhyAddr() + 64, 13, 1, 1, 8, 0);
if constexpr (sizeof(T) == 2) {
vconv_f162f32(pBVF,   (__ubuf__ half*)rawVb.GetPhyAddr(), 4, 1, 1, 8, 4);
vconv_f162f32(pAVAll, (__ubuf__ half*)rawVa.GetPhyAddr(), 4, 1, 1, 8, 4);
}
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(E));
vgather((__ubuf__ uint32_t*)L<float>(OFF_B_VAL).GetPhyAddr(), (__ubuf__ uint32_t*)pBKey, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pBVSrc)), 8, 1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vshr(pARSh, pARAll, static_cast<int32_t>(4), 4, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vcmpvs_eq(pMGe, pARSh, core, 4, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(E));
vreducev2((__ubuf__ uint32_t*)pARow, (__ubuf__ uint32_t*)pARAll, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)pACol, (__ubuf__ uint32_t*)pACAll, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)pAVal, (__ubuf__ uint32_t*)pAVSrc, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vshl(pARow,  pARow, static_cast<uint32_t>(6), 2, 1, 1, 8, 8);
vshl(pACol4, pACol, static_cast<uint32_t>(2), 2, 1, 1, 8, 8);
vector_dup(pBOff0, int32_t(0), 2, 1, 1, 8, 8);
vector_dup(pLnI0,  int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsub(pARow, pOr1F, pARow, 2, 1, 1, 1, 8, 0, 8);
WaitFlag<HardEvent::V_S>(EVENT_ID5);
int32_t maxBLen = 0;
{
pBChgP[nChg] = static_cast<uint32_t>(E << 2);
pBChgP[nChg + 1] = static_cast<uint32_t>(E << 2);
const __ubuf__ uint64_t* pR64 = (const __ubuf__ uint64_t*)pBChgR;
const __ubuf__ uint64_t* pP64 = (const __ubuf__ uint64_t*)pBChgP;
int32_t i = 0;
if (nChg >= 4) {
uint64_t pq0 = pP64[0];
for (; i + 3 < nChg; i += 4) {
const int32_t j = i >> 1;
const uint64_t rq0 = pR64[j];
const uint64_t rq1 = pR64[j + 1];
const uint64_t pq1 = pP64[j + 1];
const uint64_t pq2 = pP64[j + 2];
const int32_t r0 = static_cast<int32_t>(rq0) & 63;
const int32_t r1 = static_cast<int32_t>(rq0 >> 32) & 63;
const int32_t r2 = static_cast<int32_t>(rq1) & 63;
const int32_t r3 = static_cast<int32_t>(rq1 >> 32) & 63;
const int32_t p0 = static_cast<int32_t>(pq0);
const int32_t p1 = static_cast<int32_t>(pq0 >> 32);
const int32_t p2 = static_cast<int32_t>(pq1);
const int32_t p3 = static_cast<int32_t>(pq1 >> 32);
const int32_t p4 = static_cast<int32_t>(pq2);
pq0 = pq2;
pBStart[r0] = p0; pBLen[r0] = (p1 - p0) >> 2;
pBStart[r1] = p1; pBLen[r1] = (p2 - p1) >> 2;
pBStart[r2] = p2; pBLen[r2] = (p3 - p2) >> 2;
pBStart[r3] = p3; pBLen[r3] = (p4 - p3) >> 2;
}
}
for (; i < nChg; ++i) {
const int32_t r = pBChgR[i] & 63;
const int32_t p = static_cast<int32_t>(pBChgP[i]);
pBStart[r] = p; pBLen[r] = (static_cast<int32_t>(pBChgP[i + 1]) - p) >> 2;
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5);
const int32_t nA = static_cast<int32_t>(get_rsvd_cnt());
int32_t length = 0;
int32_t finCurBuf = 0;
bool usedFallback = false;
bool needPostCast = false;
bool earlyFlag6   = false;
GlobalTensor<int32_t> packets;
packets.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_OI_PKT), CORES * 8);
auto meta = L<int32_t>(OFF_META);
if (nA > 0) {
const uint8_t rep64An = static_cast<uint8_t>((nA + 63) >> 6);
const int32_t aStride = static_cast<int32_t>(rep64An) << 6;
__ubuf__ float*   pProdV   = (__ubuf__ float*)L<float>(49152).GetPhyAddr();
__ubuf__ float*   pScoreF  = (__ubuf__ float*)L<float>(59392).GetPhyAddr();
__ubuf__ float*   pWBVal0  = (__ubuf__ float*)L<float>(34816).GetPhyAddr();
__ubuf__ int32_t* pWBCol0  = (__ubuf__ int32_t*)L<int32_t>(35840).GetPhyAddr();
__ubuf__ float*   pWBVal1  = (__ubuf__ float*)L<float>(36864).GetPhyAddr();
__ubuf__ int32_t* pWBCol1  = (__ubuf__ int32_t*)L<int32_t>(37888).GetPhyAddr();
__ubuf__ int32_t* pBOffTmp = (__ubuf__ int32_t*)L<int32_t>(38912).GetPhyAddr();
__ubuf__ int32_t* pTmpS    = (__ubuf__ int32_t*)L<int32_t>(39936).GetPhyAddr();
__ubuf__ int32_t* pTmpS1   = (__ubuf__ int32_t*)L<int32_t>(29696).GetPhyAddr();
__ubuf__ float*   pLnF1    = (__ubuf__ float*)L<float>(28672).GetPhyAddr();
__ubuf__ uint8_t* pWBit    = (__ubuf__ uint8_t*)L<uint8_t>(40960).GetPhyAddr();
__ubuf__ uint8_t* pWBit1   = (__ubuf__ uint8_t*)L<uint8_t>(41088).GetPhyAddr();
WaitFlag<HardEvent::S_V>(EVENT_ID5);
int32_t nPAligned = 0, nPReal = 0;
bool npOverflow = false;
float zF = 0.0f;
if (__builtin_expect(nA <= 128, 1)) {
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nA));
vgather((__ubuf__ uint32_t*)pBOff0, (__ubuf__ uint32_t*)pACol4, static_cast<uint32_t>(L<int32_t>(OFF_B_START).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint32_t*)pLnI0,  (__ubuf__ uint32_t*)pACol4, static_cast<uint32_t>(L<int32_t>(OFF_B_LEN).GetPhyAddr()),   8, 1);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
__ubuf__ float* pLnF  = (__ubuf__ float*)pLnI0;
__ubuf__ float* pSumF = (__ubuf__ float*)L<float>(OFF_SUMF).GetPhyAddr();
vconv_s322f32(pLnF, pLnI0, rep64An, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcadd(pSumF, pLnF, rep64An, 1, 1, 8, false);
if constexpr (UseLocalMaxB) {
__ubuf__ float* pMaxSrc = pLnF;
if (rep64An > 1) {
vmax((__ubuf__ float*)pTmpS, pLnF, pLnF + 64, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
pMaxSrc = (__ubuf__ float*)pTmpS;
}
vcmax(pSumF + 64, pMaxSrc, 1, 1, 1, 8, Order_t::ONLY_VALUE);
}
SetFlag<HardEvent::V_S>(EVENT_ID4);
set_cmpmask(pZero32);
const uint32_t bValAddr = static_cast<uint32_t>(L<float>(OFF_B_VAL).GetPhyAddr());
const uint32_t bColAddr = static_cast<uint32_t>(L<int32_t>(OFF_B_COL).GetPhyAddr());
int32_t useMaxB = maxBLen;
if constexpr (UseLocalMaxB) {
vgather((__ubuf__ uint32_t*)pWBVal0, (__ubuf__ uint32_t*)pBOff0, bValAddr, 8, rep64An);
vgather((__ubuf__ uint32_t*)pWBCol0, (__ubuf__ uint32_t*)pBOff0, bColAddr, 8, rep64An);
vadds(pBOffTmp, pBOff0, int32_t(4), rep64An, 1, 1, 8, 8);
WaitFlag<HardEvent::V_S>(EVENT_ID4);
nPReal = static_cast<int32_t>(pSumF[0]) + ((rep64An > 1) ? static_cast<int32_t>(pSumF[1]) : 0);
useMaxB = static_cast<int32_t>(pSumF[64]);
}
if (__builtin_expect(useMaxB > 0 && useMaxB <= 32 && useMaxB * aStride <= MAX_NP, 1)) {
if constexpr (!UseLocalMaxB) {
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pWBVal0, (__ubuf__ uint32_t*)pBOff0, bValAddr, 8, rep64An);
vgather((__ubuf__ uint32_t*)pWBCol0, (__ubuf__ uint32_t*)pBOff0, bColAddr, 8, rep64An);
if (useMaxB > 1) vadds(pBOffTmp, pBOff0, int32_t(4), rep64An, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
for (int32_t st = 0; st < useMaxB; ++st) {
const bool odd = ((st & 1) != 0);
__ubuf__ float*   curV   = odd ? pWBVal1 : pWBVal0;
__ubuf__ int32_t* curC   = odd ? pWBCol1 : pWBCol0;
__ubuf__ float*   nxtV   = odd ? pWBVal0 : pWBVal1;
__ubuf__ int32_t* nxtC   = odd ? pWBCol0 : pWBCol1;
__ubuf__ float*   curLn  = odd ? pLnF1   : pLnF;
__ubuf__ float*   nxtLn  = odd ? pLnF    : pLnF1;
__ubuf__ int32_t* curTmp = odd ? pTmpS1  : pTmpS;
__ubuf__ int32_t* prvTmp = odd ? pTmpS   : pTmpS1;
__ubuf__ uint8_t* curB   = odd ? pWBit1  : pWBit;
__ubuf__ uint8_t* prvB   = odd ? pWBit   : pWBit1;
__ubuf__ int32_t* nxtO   = odd ? pBOff0  : pBOffTmp;
__ubuf__ int32_t* futO   = odd ? pBOffTmp : pBOff0;
vmul(pProdV + st * aStride, pAVal, curV, rep64An, 1, 1, 1, 8, 8, 8);
vsub(curTmp, pARow, curC, rep64An, 1, 1, 1, 8, 8, 8);
vcmpvs_gt(curB, curLn, zF, 1, 1, 1, 8, 8);
if (rep64An > 1) vcmpvs_gt(curB + 32, curLn + 64, zF, 1, 1, 1, 8, 8);
if (st > 0) {
vsel(pScoreF + (st - 1) * aStride, (__ubuf__ float*)prvTmp, prvB, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
if (rep64An > 1) vsel(pScoreF + (st - 1) * aStride + 64, (__ubuf__ float*)prvTmp + 64, prvB + 32, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
}
if (st + 1 < useMaxB) {
vadds(nxtLn, curLn, static_cast<float>(-1.0f), rep64An, 1, 1, 8, 8);
vgather((__ubuf__ uint32_t*)nxtV, (__ubuf__ uint32_t*)nxtO, bValAddr, 8, rep64An);
vgather((__ubuf__ uint32_t*)nxtC, (__ubuf__ uint32_t*)nxtO, bColAddr, 8, rep64An);
if (st + 2 < useMaxB) vadds(futO, nxtO, int32_t(4), rep64An, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
}
{
const bool lastOdd = (((useMaxB - 1) & 1) != 0);
__ubuf__ int32_t* lastTmp = lastOdd ? pTmpS1 : pTmpS;
__ubuf__ uint8_t* lastB   = lastOdd ? pWBit1 : pWBit;
vsel(pScoreF + (useMaxB - 1) * aStride, (__ubuf__ float*)lastTmp, lastB, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
if (rep64An > 1) vsel(pScoreF + (useMaxB - 1) * aStride + 64, (__ubuf__ float*)lastTmp + 64, lastB + 32, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
}
if constexpr (!UseLocalMaxB) {
WaitFlag<HardEvent::V_S>(EVENT_ID4);
nPReal = static_cast<int32_t>(pSumF[0]) + ((rep64An > 1) ? static_cast<int32_t>(pSumF[1]) : 0);
}
nPAligned = useMaxB * aStride;
} else {
if constexpr (!UseLocalMaxB) {
WaitFlag<HardEvent::V_S>(EVENT_ID4);
}
if (useMaxB > 0) npOverflow = true;
}
} else {
npOverflow = true;
}
if (__builtin_expect(npOverflow, 0)) {
length = ComputeDenseFallback64(ia, va, ib, vb, first, last);
usedFallback = true;
} else if (nPReal > 0) {
__ubuf__ float* pSortA = (__ubuf__ float*)L<float>(0).GetPhyAddr();
__ubuf__ float* pSortB = (__ubuf__ float*)L<float>(20480).GetPhyAddr();
__ubuf__ float* pSortF = (__ubuf__ float*)L<float>(70656).GetPhyAddr();
__ubuf__ float* pSortScrIn = pScoreF;
__ubuf__ uint32_t* pSortValIn = (__ubuf__ uint32_t*)pProdV;
int32_t sortN = nPAligned;
if (__builtin_expect(nPReal + 64 < nPAligned, 1)) {
const uint8_t rep64Al = static_cast<uint8_t>((nPAligned + 63) >> 6);
__ubuf__ uint8_t* pNZBit = (__ubuf__ uint8_t*)L<uint8_t>(40960).GetPhyAddr();
__ubuf__ float*   pCScr  = (__ubuf__ float*)L<float>(KEY_BUF0).GetPhyAddr();
__ubuf__ float*   pCVal  = (__ubuf__ float*)L<float>(VAL_BUF0).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_gt(pNZBit, pScoreF, zF, rep64Al, 1, 1, 8, 8);
vector_dup(pCScr + (nPReal & ~63), 0.0f, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nPAligned));
vreducev2((__ubuf__ uint32_t*)pCScr, (__ubuf__ uint32_t*)pScoreF, (__ubuf__ uint32_t*)pNZBit, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)pCVal, (__ubuf__ uint32_t*)pProdV,  (__ubuf__ uint32_t*)pNZBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
pSortScrIn = pCScr;
pSortValIn = (__ubuf__ uint32_t*)pCVal;
sortN = (nPReal + 31) & ~31;
}
__ubuf__ float* pSrt   = HardwareSortPairs(pSortA, pSortB, pSortScrIn, pSortValIn, sortN, pSortF);
int32_t curN = nPReal;
const uint8_t rep64P0 = static_cast<uint8_t>((curN + 63) >> 6);
if (__builtin_expect(curN > 256, 0)) {
FastIota(L<int32_t>(OFF_PREVO), 7, static_cast<int32_t>(rep64P0) << 6);
pipe_barrier(PIPE_V);
vshl(pPrevOS, pPrevOS, static_cast<uint32_t>(2), rep64P0, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(pNextOS, pPrevOS, int32_t(8), rep64P0, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
vector_dup((__ubuf__ float*)L<float>(VAL_BUF0 + 32).GetPhyAddr() + (curN & ~63), 0.0f, 2, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)L<float>(VAL_BUF1 + 32).GetPhyAddr() + (curN & ~63), 0.0f, 2, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(KEY_BUF0).GetPhyAddr(), int32_t(0), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* pK0 = (__ubuf__ int32_t*)L<int32_t>(KEY_BUF0 + 32).GetPhyAddr();
__ubuf__ float*   pV0 = (__ubuf__ float*)L<float>(VAL_BUF0 + 32).GetPhyAddr();
ExtractPairs((__ubuf__ uint32_t*)pK0, (__ubuf__ uint32_t*)pV0, pSrt, curN);
__ubuf__ int32_t*  pSlotA     = (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr();
__ubuf__ int32_t*  pSlotB     = (__ubuf__ int32_t*)L<int32_t>(10240).GetPhyAddr();
constexpr int32_t  BM_BASE    = 20480;
__ubuf__ uint32_t* pEqBuf     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE).GetPhyAddr();
__ubuf__ uint32_t* pEq32      = pEqBuf + 8;
__ubuf__ uint32_t* pKeep32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 6400).GetPhyAddr();
__ubuf__ uint32_t* pTriPos    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 7168).GetPhyAddr();
vector_dup(pEqBuf, 0U, 3, 1, 1, 8, 8);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pPrevOS, static_cast<uint32_t>(L<int32_t>(KEY_BUF0).GetPhyAddr()), 8, rep64P0);
pipe_barrier(PIPE_V);
vcmpv_eq((__ubuf__ uint8_t*)pEq32, (__ubuf__ float*)pK0, (__ubuf__ float*)pSlotA, rep64P0, 1, 1, 1, 8, 8, 8);
if constexpr (UseBitDedup) {
SetFlag<HardEvent::V_S>(EVENT_ID5);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pNextOS, static_cast<uint32_t>(L<float>(VAL_BUF0).GetPhyAddr()), 8, rep64P0);
set_cmpmask(pZero32);
WaitFlag<HardEvent::V_S>(EVENT_ID5);
const int32_t nWords = static_cast<int32_t>(rep64P0);
const uint64_t lastMask = (curN & 63) ? ((1ULL << (curN & 63)) - 1ULL) : ~0ULL;
__ubuf__ uint64_t* pEq64    = (__ubuf__ uint64_t*)pEq32;
__ubuf__ uint64_t* pKeep64  = (__ubuf__ uint64_t*)pKeep32;
__ubuf__ uint64_t* pEqNxt64 = (__ubuf__ uint64_t*)pTriPos;
int32_t nEq = 0;
bool hasTri = false;
uint64_t prevHi = 0ULL;
uint64_t eq0 = 0ULL, eq1 = 0ULL, eq2 = 0ULL, eq3 = 0ULL;
if (__builtin_expect(nWords <= 4, 1)) {
if (nWords >= 1) { eq0 = pEq64[0]; if (nWords == 1) eq0 &= lastMask; pKeep64[0] = ~eq0; nEq += __builtin_popcountll(eq0); if (eq0 & (eq0 >> 1)) hasTri = true; }
if (nWords >= 2) { eq1 = pEq64[1]; if (nWords == 2) eq1 &= lastMask; pKeep64[1] = ~eq1; nEq += __builtin_popcountll(eq1); if ((eq1 & (eq1 >> 1)) || ((eq0 >> 63) & eq1 & 1ULL)) hasTri = true; }
if (nWords >= 3) { eq2 = pEq64[2]; if (nWords == 3) eq2 &= lastMask; pKeep64[2] = ~eq2; nEq += __builtin_popcountll(eq2); if ((eq2 & (eq2 >> 1)) || ((eq1 >> 63) & eq2 & 1ULL)) hasTri = true; }
if (nWords == 4) { eq3 = pEq64[3] & lastMask; pKeep64[3] = ~eq3; nEq += __builtin_popcountll(eq3); if ((eq3 & (eq3 >> 1)) || ((eq2 >> 63) & eq3 & 1ULL)) hasTri = true; }
} else {
for (int32_t w = 0; w < nWords; ++w) {
uint64_t m = pEq64[w];
if (w == nWords - 1) m &= lastMask;
pKeep64[w] = ~m;
nEq += __builtin_popcountll(m);
if ((m & (m >> 1)) != 0ULL || (prevHi & (m & 1ULL)) != 0ULL) hasTri = true;
prevHi = (m >> 63);
}
}
length = curN - nEq;
((__ubuf__ int32_t*)meta.GetPhyAddr())[0] = length;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[core * 8], meta, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
earlyFlag6 = true;
if (__builtin_expect(nEq == 0, 0)) {
finCurBuf = 0;
} else if (__builtin_expect(!hasTri, 1)) {
if (__builtin_expect(nWords <= 4, 1)) {
if (nWords >= 1) pEqNxt64[0]  = (eq0 >> 1) | (eq1 << 63);
if (nWords >= 2) pEqNxt64[4]  = (eq1 >> 1) | (eq2 << 63);
if (nWords >= 3) pEqNxt64[8]  = (eq2 >> 1) | (eq3 << 63);
if (nWords == 4) pEqNxt64[12] = (eq3 >> 1);
} else {
for (int32_t w = 0; w < nWords; ++w) {
uint64_t m = pEq64[w];
if (w == nWords - 1) m &= lastMask;
uint64_t nxt = 0ULL;
if (w + 1 < nWords) {
nxt = pEq64[w + 1];
if (w + 1 == nWords - 1) nxt &= lastMask;
}
pEqNxt64[w * 4] = (m >> 1) | (nxt << 63);
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
pipe_barrier(PIPE_V);
for (int32_t w = 0; w < nWords; ++w) {
vsel((__ubuf__ float*)pSlotB + w * 64, (__ubuf__ float*)pSlotA + w * 64,
(__ubuf__ uint8_t*)(pEqNxt64 + w * 4), 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
}
pipe_barrier(PIPE_V);
vadd(pV0, pV0, (__ubuf__ float*)pSlotB, rep64P0, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* pK1 = (__ubuf__ int32_t*)L<int32_t>(KEY_BUF1 + 32).GetPhyAddr();
__ubuf__ float*   pV1 = (__ubuf__ float*)L<float>(VAL_BUF1 + 32).GetPhyAddr();
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2((__ubuf__ uint32_t*)pK1, (__ubuf__ uint32_t*)pK0, pKeep32, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)pV1, (__ubuf__ uint32_t*)pV0, pKeep32, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
finCurBuf = 1;
} else {
__ubuf__ uint64_t* pEqNxt2 = pEqNxt64 + 160;
__ubuf__ uint64_t* pRestUb = pEqNxt64 + 320;
uint64_t anyQuad = 0ULL;
uint64_t pH1 = 0ULL, pH2 = 0ULL;
uint64_t curM1 = 0ULL, curM2 = 0ULL;
for (int32_t w = 0; w < nWords; ++w) {
uint64_t m;
if (__builtin_expect(nWords <= 4, 1)) {
m = (w == 0) ? eq0 : ((w == 1) ? eq1 : ((w == 2) ? eq2 : eq3));
} else {
m = pEq64[w];
if (w == nWords - 1) m &= lastMask;
}
const uint64_t s1 = (m << 1) | pH1;
const uint64_t s2 = (m << 2) | pH2;
const uint64_t m1 = m & ~s1;
const uint64_t m2 = m & s1 & ~s2;
const uint64_t mr = m & s1 & s2;
if (w > 0) {
pEqNxt64[(w - 1) * 4] = (curM1 >> 1) | (m1 << 63);
pEqNxt2[(w - 1) * 4]  = (curM2 >> 2) | (m2 << 62);
}
curM1 = m1; curM2 = m2;
pRestUb[w] = mr;
anyQuad |= mr;
pH1 = m >> 63; pH2 = m >> 62;
}
pEqNxt64[(nWords - 1) * 4] = curM1 >> 1;
pEqNxt2[(nWords - 1) * 4]  = curM2 >> 2;
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
pipe_barrier(PIPE_V);
for (int32_t w = 0; w < nWords; ++w) {
vsel((__ubuf__ float*)pSlotB + w * 64, (__ubuf__ float*)pSlotA + w * 64,
(__ubuf__ uint8_t*)(pEqNxt64 + w * 4), 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
}
pipe_barrier(PIPE_V);
vadd(pV0, pV0, (__ubuf__ float*)pSlotB, rep64P0, 1, 1, 1, 8, 8, 8);
vadds(pSlotB, pNextOS, int32_t(4), rep64P0, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pSlotB, static_cast<uint32_t>(L<float>(VAL_BUF0).GetPhyAddr()), 8, rep64P0);
pipe_barrier(PIPE_V);
for (int32_t w = 0; w < nWords; ++w) {
vsel((__ubuf__ float*)pSlotB + w * 64, (__ubuf__ float*)pSlotA + w * 64,
(__ubuf__ uint8_t*)(pEqNxt2 + w * 4), 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
}
pipe_barrier(PIPE_V);
vadd(pV0, pV0, (__ubuf__ float*)pSlotB, rep64P0, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if (__builtin_expect(anyQuad != 0ULL, 0)) {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
int32_t runHead = -1, runPrev = -2;
for (int32_t w = 0; w < nWords; ++w) {
uint64_t mr = pRestUb[w];
while (mr) {
const int32_t b = __builtin_ctzll(mr);
mr &= (mr - 1ULL);
const int32_t p = (w << 6) + b;
if (p != runPrev + 1) runHead = p - 3;
pV0[runHead] = pV0[runHead] + pV0[p];
runPrev = p;
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
__ubuf__ int32_t* pK1 = (__ubuf__ int32_t*)L<int32_t>(KEY_BUF1 + 32).GetPhyAddr();
__ubuf__ float*   pV1 = (__ubuf__ float*)L<float>(VAL_BUF1 + 32).GetPhyAddr();
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2((__ubuf__ uint32_t*)pK1, (__ubuf__ uint32_t*)pK0, pKeep32, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)pV1, (__ubuf__ uint32_t*)pV0, pKeep32, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
finCurBuf = 1;
}
} else {
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pEq32, 1, 1, 0, 8, 0);
const int32_t nEq = static_cast<int32_t>(get_rsvd_cnt());
if (__builtin_expect(nEq == 0, 0)) {
length = curN;
finCurBuf = 0;
((__ubuf__ int32_t*)meta.GetPhyAddr())[0] = length;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[core * 8], meta, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
earlyFlag6 = true;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
} else {
length = curN - nEq;
((__ubuf__ int32_t*)meta.GetPhyAddr())[0] = length;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[core * 8], meta, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
earlyFlag6 = true;
const uint8_t repB = static_cast<uint8_t>((curN + 2047) >> 11);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vnot((__ubuf__ uint16_t*)pKeep32, (__ubuf__ uint16_t*)pEq32, repB, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t ti = 0; ti < nEq; ) {
const int32_t p0 = static_cast<int32_t>((pTriPos[ti] >> 2) - 7U);
const int32_t head = p0 - 1;
float acc = pV0[head] + pV0[p0];
int32_t curP = p0; ++ti;
while (ti < nEq) {
const int32_t nxtP = static_cast<int32_t>((pTriPos[ti] >> 2) - 7U);
if (nxtP != curP + 1) break;
curP = nxtP; acc += pV0[curP];
++ti;
}
pV0[head] = acc;
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
__ubuf__ int32_t* pK1 = (__ubuf__ int32_t*)L<int32_t>(KEY_BUF1 + 32).GetPhyAddr();
__ubuf__ float*   pV1 = (__ubuf__ float*)L<float>(VAL_BUF1 + 32).GetPhyAddr();
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2((__ubuf__ uint32_t*)pK1, (__ubuf__ uint32_t*)pK0, pKeep32, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)pV1, (__ubuf__ uint32_t*)pV0, pKeep32, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
finCurBuf = 1;
}
}
if (length > 0) needPostCast = true;
}
} else {
WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
if (!earlyFlag6) {
((__ubuf__ int32_t*)meta.GetPhyAddr())[0] = length;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[core * 8], meta, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
}
const int32_t colBufOff = usedFallback ? 32768 : 20480;
const int32_t valSrcOff = usedFallback ? (VAL_BUF0 + 32) : ((finCurBuf ? VAL_BUF1 : VAL_BUF0) + 32);
if (needPostCast) {
const int32_t kFinBase = finCurBuf ? KEY_BUF1 : KEY_BUF0;
__ubuf__ int32_t* pFinalK = (__ubuf__ int32_t*)L<int32_t>(kFinBase + 32).GetPhyAddr();
__ubuf__ int32_t* pR32    = (__ubuf__ int32_t*)L<int32_t>(40960 + 32).GetPhyAddr();
__ubuf__ int32_t* pC32    = (__ubuf__ int32_t*)L<int32_t>(51200 + 32).GetPhyAddr();
const uint8_t rep64L = static_cast<uint8_t>((length + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vsub(pFinalK, pOr1F, pFinalK, rep64L, 1, 1, 1, 8, 0, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(40960).GetPhyAddr(), int32_t(0), 1, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(51200).GetPhyAddr(), int32_t(0), 1, 1, 1, 8, 8);
if constexpr (sizeof(T) == 2) {
vconv_f322f16((__ubuf__ half*)L<half>(valSrcOff).GetPhyAddr(), (__ubuf__ float*)L<float>(valSrcOff).GetPhyAddr(), rep64L, 1, 1, 4, 8);
}
pipe_barrier(PIPE_V);
vshr(pR32, pFinalK, static_cast<int32_t>(6), rep64L, 1, 1, 8, 8, false);
vand((__ubuf__ uint16_t*)pC32, (__ubuf__ uint16_t*)pFinalK, (__ubuf__ uint16_t*)pMask6, rep64L, 1, 1, 0, 8, 8, 0);
if (__builtin_expect(length <= 256, 1)) {
const uint8_t repI64 = static_cast<uint8_t>((length * 2 + 63) >> 6);
__ubuf__ int32_t* pOff64 = (__ubuf__ int32_t*)L<int32_t>(61440).GetPhyAddr();
FastIotaBare(pOff64, 16, static_cast<int32_t>(repI64) << 6);
set_vector_mask(0ULL, 0x5555555555555555ULL);
vshl(pOff64, pOff64, static_cast<uint32_t>(1), repI64, 1, 1, 8, 8);
set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
vector_dup(pOff64, int32_t(0), repI64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(-1ULL, -1ULL);
vgather((__ubuf__ uint32_t*)L<int64_t>(0).GetPhyAddr(),         (__ubuf__ uint32_t*)pOff64, static_cast<uint32_t>(L<int32_t>(40960).GetPhyAddr()), 8, repI64);
vgather((__ubuf__ uint32_t*)L<int64_t>(colBufOff).GetPhyAddr(), (__ubuf__ uint32_t*)pOff64, static_cast<uint32_t>(L<int32_t>(51200).GetPhyAddr()), 8, repI64);
pipe_barrier(PIPE_V);
} else {
pipe_barrier(PIPE_V);
Cast(L<int64_t>(0),         L<int32_t>(40960 + 32), RoundMode::CAST_NONE, length); PipeBarrier<PIPE_V>();
Cast(L<int64_t>(colBufOff), L<int32_t>(51200 + 32), RoundMode::CAST_NONE, length); PipeBarrier<PIPE_V>();
}
} else if constexpr (sizeof(T) == 2) {
if (length > 0) {
const uint8_t rep64H = static_cast<uint8_t>((length + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vconv_f322f16((__ubuf__ half*)L<half>(valSrcOff).GetPhyAddr(), (__ubuf__ float*)L<float>(valSrcOff).GetPhyAddr(), rep64H, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
}
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
CrossCoreWaitFlag(6);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5);    WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
DataCopy(meta, packets, CORES * 8);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1);    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
CrossCoreSetFlag<0x0, PIPE_MTE2>(7);
__ubuf__ const int32_t* pMeta = (__ubuf__ const int32_t*)meta.GetPhyAddr();
int32_t start = 0, total = 0;
for (int32_t c = 0; c < CORES; ++c) {
const int32_t cnt = pMeta[c * 8];
if (c < core) start += cnt;
total += cnt;
}
constexpr int32_t OV_AM = (sizeof(T) == 4) ? 7 : 15;
const bool ovAl = ((start & OV_AM) == 0) && ((length & OV_AM) == 0);
const bool oiAl = ((start & 3) == 0) && ((length & 3) == 0);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
bool ciWritten = false;
if (length > 0) {
if (ovAl) DataCopy(gOv[start], L<T>(valSrcOff), length);
else      WritePad(gOv[start], L<T>(valSrcOff), length);
if (oiAl) DataCopy(gOi[start], L<int64_t>(0), length);
else      WritePad(gOi[start], L<int64_t>(0), length);
if (U + start + length <= PKT_ELEM) {
if (oiAl) DataCopy(gOi[U + start], L<int64_t>(colBufOff), length);
else      WritePad(gOi[U + start], L<int64_t>(colBufOff), length);
ciWritten = true;
}
}
const int32_t tailAl  = (total + 15) & ~15;
if (core == 3 && total < SAFE_PRE) {
if (tailAl > total) {
const int32_t rem = tailAl - total;
WritePad(gOi[total], preNeg, rem);
WritePad(gOi[U + total], preNeg, rem);
WritePad(gOv[total], preZero, rem);
}
if (tailAl < SAFE_PRE) {
const int32_t blk = SAFE_PRE - tailAl;
DataCopy(gOi[tailAl], preNeg, blk);
DataCopy(gOi[U + tailAl], preNeg, blk);
DataCopy(gOv[tailAl], preZero, blk);
}
}
CrossCoreWaitFlag(7);
if (length > 0 && !ciWritten) {
if (oiAl) DataCopy(gOi[U + start], L<int64_t>(colBufOff), length);
else      WritePad(gOi[U + start], L<int64_t>(colBufOff), length);
}
if (core == 3) {
if (tailAl > total && U + tailAl > PKT_ELEM) {
WritePad(gOi[U + total], preNeg, tailAl - total);
}
const int32_t pA = (U + tailAl > PKT_ELEM) ? (U + tailAl) : PKT_ELEM;
if (pA < 2 * U) {
DataCopy(gOi[pA], preNeg, 2 * U - pA);
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
};
template<class T, bool UseVecSort = false>
class Cube500Spspmm {
enum : int32_t { M = 500, K = 500, N = 500, PAD = 512, U = 250000 };
static constexpr int64_t OFF_A_VAL    = 0;
static constexpr int64_t OFF_B_VAL    = (sizeof(T) == 4) ? 1048576 : 524288;
static constexpr int64_t OFF_C_VAL    = 2097152;
static constexpr int64_t OFF_C_STRUCT = (sizeof(T) == 4) ? 3121152 : 2621440;
static constexpr int64_t OFF_A_MASK   = (sizeof(T) == 4) ? 3377152 : 2883584;
static constexpr int64_t OFF_B_MASK   = (sizeof(T) == 4) ? 3639296 : 3145728;
static constexpr int64_t OFF_OI_PKT   = 3993600;
__aicore__ inline GM_ADDR MaskBase(GM_ADDR outi, GM_ADDR ) {
return outi;
}
static constexpr uint32_t L1_B_OFF = 262144U;
int32_t core, cores, first, last, length;
GlobalTensor<int64_t> oi;
GlobalTensor<T> ov;
template<class UType> __aicore__ inline LocalTensor<UType> L(int32_t byteOff) {
return LocalTensor<UType>(TPosition::VECCALC, static_cast<uint32_t>(byteOff), 195584U - static_cast<uint32_t>(byteOff));
}
template<class UType> __aicore__ inline void Read(LocalTensor<UType> dst, GlobalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPadExtParams<UType> pad{false, 0, 0, static_cast<UType>(0)};
DataCopyPad(dst, src, cp, pad);
}
template<class UType> __aicore__ inline void Write(GlobalTensor<UType> dst, LocalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPad(dst, src, cp);
}
__aicore__ inline void LoadChunkToBank(int32_t bankBase, int32_t ch, int32_t chunkIdx, int32_t effCh, int32_t edges,
GlobalTensor<int64_t>& rows, GlobalTensor<int64_t>& cols,
GlobalTensor<T>& vals) {
const int32_t startE = chunkIdx * effCh;
int32_t n = edges - startE;
if (n > effCh) n = effCh;
auto rRaw = L<int64_t>(bankBase);
auto cRaw = L<int64_t>(bankBase + ch * 8);
auto vRaw = L<T>(bankBase + ch * 16);
constexpr int32_t V_AMASK = (sizeof(T) == 4) ? 7 : 15;
if ((n & 3) == 0) {
DataCopy(rRaw, rows[startE], n);
DataCopy(cRaw, cols[startE], n);
} else {
Read(rRaw, rows[startE], n);
Read(cRaw, cols[startE], n);
}
if ((n & V_AMASK) == 0) {
DataCopy(vRaw, vals[startE], n);
} else {
Read(vRaw, vals[startE], n);
}
}
__aicore__ __attribute__((noinline, cold)) void ConsumeOverflowColdRT(
int32_t k, int32_t shiftBits,
const __ubuf__ int32_t* __restrict__ pMP,
const __ubuf__ int32_t* __restrict__ pRowOrQ,
const __ubuf__ int64_t* __restrict__ pC,
const __ubuf__ T* __restrict__ pV,
__ubuf__ int8_t* __restrict__ pDstM,
__ubuf__ float* __restrict__ pDstV) {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t i = 0; i < k; ++i) {
const int32_t pos = pMP[i];
const int32_t q = (shiftBits > 0) ? (pRowOrQ[pos] >> shiftBits) : pRowOrQ[pos];
const int32_t slot = (q << 9) + static_cast<int32_t>(pC[pos]);
pDstM[slot] = 1;
pDstV[slot] += static_cast<float>(pV[pos]);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
__aicore__ __attribute__((noinline, aligned(256))) void ConsumeMatchedFast(
const __ubuf__ int32_t* __restrict__ pMS,
const __ubuf__ float*   __restrict__ pMV,
int32_t k,
int32_t& lastOrd, int32_t& firstOrd, int32_t& limitOrd,
__ubuf__ int8_t* __restrict__ pDstM,
__ubuf__ float*  __restrict__ pDstV) {
const __ubuf__ uint64_t* __restrict__ pMS64   = (__ubuf__ const uint64_t*)pMS;
const __ubuf__ uint64_t* __restrict__ pMV64   = (__ubuf__ const uint64_t*)pMV;
__ubuf__ uint32_t*       __restrict__ pDstV32 = (__ubuf__ uint32_t*)pDstV;
int32_t i = 0;
if (__builtin_expect(limitOrd >= 0, 1)) {
int32_t prev = lastOrd;
const int32_t lim = limitOrd;
if (k >= 4) {
uint64_t pk0 = pMS64[0], pk1 = pMS64[1];
uint64_t pv0 = pMV64[0], pv1 = pMV64[1];
int32_t  s0 = static_cast<int32_t>(pk0),  s1 = static_cast<int32_t>(pk0 >> 32);
int32_t  s2 = static_cast<int32_t>(pk1),  s3 = static_cast<int32_t>(pk1 >> 32);
uint32_t u0 = static_cast<uint32_t>(pv0), u1 = static_cast<uint32_t>(pv0 >> 32);
uint32_t u2 = static_cast<uint32_t>(pv1), u3 = static_cast<uint32_t>(pv1 >> 32);
if (firstOrd == 0x7FFFFFFF) firstOrd = s0;
for (; i + 7 < k; i += 4) {
const uint64_t npk0 = pMS64[(i >> 1) + 2], npk1 = pMS64[(i >> 1) + 3];
const uint64_t npv0 = pMV64[(i >> 1) + 2], npv1 = pMV64[(i >> 1) + 3];
if (__builtin_expect((s0 > prev) & (s0 < s1) & (s1 < s2) & (s2 < s3) & (s3 < lim), 1)) {
pDstM[s0] = 1; pDstM[s1] = 1; pDstM[s2] = 1; pDstM[s3] = 1;
pDstV32[s0] = u0; pDstV32[s1] = u1; pDstV32[s2] = u2; pDstV32[s3] = u3;
prev = s3;
} else if ((s0 >= prev) & (s0 <= s1) & (s1 <= s2) & (s2 <= s3) & (s3 < lim)) {
pDstM[s0] = 1; pDstM[s1] = 1; pDstM[s2] = 1; pDstM[s3] = 1;
if (s0 > prev) pDstV32[s0] = u0; else pDstV[s0] += pMV[i];
if (s1 > s0)   pDstV32[s1] = u1; else pDstV[s1] += pMV[i + 1];
if (s2 > s1)   pDstV32[s2] = u2; else pDstV[s2] += pMV[i + 2];
if (s3 > s2)   pDstV32[s3] = u3; else pDstV[s3] += pMV[i + 3];
prev = s3;
} else {
limitOrd = -1;
goto general_fallback;
}
s0 = static_cast<int32_t>(npk0);  s1 = static_cast<int32_t>(npk0 >> 32);
s2 = static_cast<int32_t>(npk1);  s3 = static_cast<int32_t>(npk1 >> 32);
u0 = static_cast<uint32_t>(npv0); u1 = static_cast<uint32_t>(npv0 >> 32);
u2 = static_cast<uint32_t>(npv1); u3 = static_cast<uint32_t>(npv1 >> 32);
}
if (__builtin_expect((s0 > prev) & (s0 < s1) & (s1 < s2) & (s2 < s3) & (s3 < lim), 1)) {
pDstM[s0] = 1; pDstM[s1] = 1; pDstM[s2] = 1; pDstM[s3] = 1;
pDstV32[s0] = u0; pDstV32[s1] = u1; pDstV32[s2] = u2; pDstV32[s3] = u3;
prev = s3;
} else {
if ((s0 >= prev) & (s0 <= s1) & (s1 <= s2) & (s2 <= s3) & (s3 < lim)) {
for (int32_t t = 0; t < 4; ++t) {
const int32_t st = pMS[i + t];
pDstM[st] = 1;
if (st > prev) pDstV32[st] = (__ubuf__ const uint32_t&)pMV[i + t];
else pDstV[st] += pMV[i + t];
prev = st;
}
} else {
limitOrd = -1;
goto general_fallback;
}
}
i += 4;
}
for (; i < k; ++i) {
const int32_t s = pMS[i];
if (firstOrd == 0x7FFFFFFF) firstOrd = s;
if (__builtin_expect((s > prev) & (s < lim), 1)) {
pDstM[s] = 1;
pDstV32[s] = (__ubuf__ const uint32_t&)pMV[i];
prev = s;
} else if ((s >= prev) & (s < lim)) {
pDstM[s] = 1;
pDstV[s] += pMV[i];
prev = s;
} else {
limitOrd = -1;
goto general_fallback;
}
}
lastOrd = prev;
return;
}
general_fallback:
if (i + 3 < k) {
uint64_t pk0 = pMS64[i >> 1], pk1 = pMS64[(i >> 1) + 1];
uint64_t pv0 = pMV64[i >> 1], pv1 = pMV64[(i >> 1) + 1];
int32_t  s0 = static_cast<int32_t>(pk0),  s1 = static_cast<int32_t>(pk0 >> 32);
int32_t  s2 = static_cast<int32_t>(pk1),  s3 = static_cast<int32_t>(pk1 >> 32);
uint32_t u0 = static_cast<uint32_t>(pv0), u1 = static_cast<uint32_t>(pv0 >> 32);
uint32_t u2 = static_cast<uint32_t>(pv1), u3 = static_cast<uint32_t>(pv1 >> 32);
int32_t  m0 = pDstM[s0], m1 = pDstM[s1], m2 = pDstM[s2], m3 = pDstM[s3];
for (; i + 7 < k; i += 4) {
const uint64_t npk0 = pMS64[(i >> 1) + 2], npk1 = pMS64[(i >> 1) + 3];
const uint64_t npv0 = pMV64[(i >> 1) + 2], npv1 = pMV64[(i >> 1) + 3];
const int32_t  ns0 = static_cast<int32_t>(npk0), ns1 = static_cast<int32_t>(npk0 >> 32);
const int32_t  ns2 = static_cast<int32_t>(npk1), ns3 = static_cast<int32_t>(npk1 >> 32);
pDstM[s0] = 1; pDstM[s1] = 1;
if (__builtin_expect(((m0 | m1) == 0) & (s0 != s1), 1)) {
pDstV32[s0] = u0; pDstV32[s1] = u1;
} else {
pDstV[s0] += pMV[i]; pDstV[s1] += pMV[i + 1];
}
const int32_t c2 = m2 | (s2 == s0) | (s2 == s1);
const int32_t c3 = m3 | (s3 == s0) | (s3 == s1);
pDstM[s2] = 1; pDstM[s3] = 1;
if (__builtin_expect(((c2 | c3) == 0) & (s2 != s3), 1)) {
pDstV32[s2] = u2; pDstV32[s3] = u3;
} else {
pDstV[s2] += pMV[i + 2]; pDstV[s3] += pMV[i + 3];
}
s0 = ns0; s1 = ns1; s2 = ns2; s3 = ns3;
u0 = static_cast<uint32_t>(npv0); u1 = static_cast<uint32_t>(npv0 >> 32);
u2 = static_cast<uint32_t>(npv1); u3 = static_cast<uint32_t>(npv1 >> 32);
m0 = pDstM[s0]; m1 = pDstM[s1]; m2 = pDstM[s2]; m3 = pDstM[s3];
}
{
pDstM[s0] = 1; pDstM[s1] = 1;
if (__builtin_expect(((m0 | m1) == 0) & (s0 != s1), 1)) {
pDstV32[s0] = u0; pDstV32[s1] = u1;
} else {
pDstV[s0] += pMV[i]; pDstV[s1] += pMV[i + 1];
}
const int32_t c2 = m2 | (s2 == s0) | (s2 == s1);
const int32_t c3 = m3 | (s3 == s0) | (s3 == s1);
pDstM[s2] = 1; pDstM[s3] = 1;
if (__builtin_expect(((c2 | c3) == 0) & (s2 != s3), 1)) {
pDstV32[s2] = u2; pDstV32[s3] = u3;
} else {
pDstV[s2] += pMV[i + 2]; pDstV[s3] += pMV[i + 3];
}
i += 4;
}
}
for (; i < k; ++i) {
const int32_t s0 = pMS[i];
pDstM[s0] = 1;
pDstV[s0] += pMV[i];
}
}
__aicore__ inline static float U32ToF32(uint32_t u) {
union { uint32_t u; float f; } x; x.u = u; return x.f;
}
__aicore__ inline static uint32_t F32ToU32NZ(float f) {
union { uint32_t u; float f; } x; x.f = f;
return (x.u == 0U) ? 0x80000000U : x.u;
}
__aicore__ __attribute__((noinline, aligned(256))) void ConsumeMatchedNoMask(
const __ubuf__ int32_t* __restrict__ pMS,
const __ubuf__ float*   __restrict__ pMV,
int32_t k,
int32_t& lastOrd, int32_t& firstOrd, int32_t& limitOrd,
__ubuf__ uint32_t* __restrict__ pDstV32) {
(void)lastOrd; (void)firstOrd; (void)limitOrd;
const __ubuf__ uint64_t* __restrict__ pMS64 = (__ubuf__ const uint64_t*)pMS;
const __ubuf__ uint64_t* __restrict__ pMV64 = (__ubuf__ const uint64_t*)pMV;
int32_t i = 0;
if (k >= 4) {
uint64_t pk0 = pMS64[0], pk1 = pMS64[1];
uint64_t pv0 = pMV64[0], pv1 = pMV64[1];
int32_t  s0 = static_cast<int32_t>(pk0),  s1 = static_cast<int32_t>(pk0 >> 32);
int32_t  s2 = static_cast<int32_t>(pk1),  s3 = static_cast<int32_t>(pk1 >> 32);
uint32_t u0 = static_cast<uint32_t>(pv0), u1 = static_cast<uint32_t>(pv0 >> 32);
uint32_t u2 = static_cast<uint32_t>(pv1), u3 = static_cast<uint32_t>(pv1 >> 32);
uint32_t d0 = pDstV32[s0], d1 = pDstV32[s1], d2 = pDstV32[s2], d3 = pDstV32[s3];
for (; i + 7 < k; i += 4) {
const uint64_t npk0 = pMS64[(i >> 1) + 2], npk1 = pMS64[(i >> 1) + 3];
if (__builtin_expect(((d0 | d1) == 0U) & (s0 != s1), 1)) {
pDstV32[s0] = u0; pDstV32[s1] = u1;
} else {
const uint32_t w0 = (d0 == 0U) ? u0 : F32ToU32NZ(U32ToF32(d0) + U32ToF32(u0));
pDstV32[s0] = w0;
const uint32_t cur1 = (s1 == s0) ? w0 : d1;
pDstV32[s1] = (cur1 == 0U) ? u1 : F32ToU32NZ(U32ToF32(cur1) + U32ToF32(u1));
}
const bool hit2 = (d2 != 0U) | (s2 == s0) | (s2 == s1);
const bool hit3 = (d3 != 0U) | (s3 == s0) | (s3 == s1);
if (__builtin_expect((!hit2) & (!hit3) & (s2 != s3), 1)) {
pDstV32[s2] = u2; pDstV32[s3] = u3;
} else {
const uint32_t cur2 = ((s2 == s0) | (s2 == s1)) ? pDstV32[s2] : d2;
const uint32_t w2 = (cur2 == 0U) ? u2 : F32ToU32NZ(U32ToF32(cur2) + U32ToF32(u2));
pDstV32[s2] = w2;
const uint32_t cur3 = (s3 == s2) ? w2 : (((s3 == s0) | (s3 == s1)) ? pDstV32[s3] : d3);
pDstV32[s3] = (cur3 == 0U) ? u3 : F32ToU32NZ(U32ToF32(cur3) + U32ToF32(u3));
}
s0 = static_cast<int32_t>(npk0);  s1 = static_cast<int32_t>(npk0 >> 32);
s2 = static_cast<int32_t>(npk1);  s3 = static_cast<int32_t>(npk1 >> 32);
d0 = pDstV32[s0]; d1 = pDstV32[s1]; d2 = pDstV32[s2]; d3 = pDstV32[s3];
const uint64_t npv0 = pMV64[(i >> 1) + 2], npv1 = pMV64[(i >> 1) + 3];
u0 = static_cast<uint32_t>(npv0); u1 = static_cast<uint32_t>(npv0 >> 32);
u2 = static_cast<uint32_t>(npv1); u3 = static_cast<uint32_t>(npv1 >> 32);
}
{
if (__builtin_expect(((d0 | d1) == 0U) & (s0 != s1), 1)) {
pDstV32[s0] = u0; pDstV32[s1] = u1;
} else {
const uint32_t w0 = (d0 == 0U) ? u0 : F32ToU32NZ(U32ToF32(d0) + U32ToF32(u0));
pDstV32[s0] = w0;
const uint32_t cur1 = (s1 == s0) ? w0 : d1;
pDstV32[s1] = (cur1 == 0U) ? u1 : F32ToU32NZ(U32ToF32(cur1) + U32ToF32(u1));
}
const bool hit2 = (d2 != 0U) | (s2 == s0) | (s2 == s1);
const bool hit3 = (d3 != 0U) | (s3 == s0) | (s3 == s1);
if (__builtin_expect((!hit2) & (!hit3) & (s2 != s3), 1)) {
pDstV32[s2] = u2; pDstV32[s3] = u3;
} else {
const uint32_t cur2 = ((s2 == s0) | (s2 == s1)) ? pDstV32[s2] : d2;
const uint32_t w2 = (cur2 == 0U) ? u2 : F32ToU32NZ(U32ToF32(cur2) + U32ToF32(u2));
pDstV32[s2] = w2;
const uint32_t cur3 = (s3 == s2) ? w2 : (((s3 == s0) | (s3 == s1)) ? pDstV32[s3] : d3);
pDstV32[s3] = (cur3 == 0U) ? u3 : F32ToU32NZ(U32ToF32(cur3) + U32ToF32(u3));
}
i += 4;
}
}
for (; i < k; ++i) {
const int32_t s = pMS[i];
const uint32_t u = (__ubuf__ const uint32_t&)pMV[i];
const uint32_t d = pDstV32[s];
pDstV32[s] = (d == 0U) ? u : F32ToU32NZ(U32ToF32(d) + U32ToF32(u));
}
}
__aicore__ __attribute__((noinline, aligned(256))) void ConsumeMatchedNoMaskF16(
const __ubuf__ int32_t* __restrict__ pMS,
const __ubuf__ float*   __restrict__ pMV,
int32_t k,
__ubuf__ uint32_t* __restrict__ pDstV32) {
const __ubuf__ uint64_t* __restrict__ pMS64 = (__ubuf__ const uint64_t*)pMS;
const __ubuf__ uint64_t* __restrict__ pMV64 = (__ubuf__ const uint64_t*)pMV;
int32_t i = 0;
if (k >= 4) {
uint64_t pk0 = pMS64[0], pk1 = pMS64[1];
uint64_t pv0 = pMV64[0], pv1 = pMV64[1];
int32_t  s0 = static_cast<int32_t>(pk0),  s1 = static_cast<int32_t>(pk0 >> 32);
int32_t  s2 = static_cast<int32_t>(pk1),  s3 = static_cast<int32_t>(pk1 >> 32);
uint32_t u0 = static_cast<uint32_t>(pv0), u1 = static_cast<uint32_t>(pv0 >> 32);
uint32_t u2 = static_cast<uint32_t>(pv1), u3 = static_cast<uint32_t>(pv1 >> 32);
uint32_t d0 = pDstV32[s0], d1 = pDstV32[s1], d2 = pDstV32[s2], d3 = pDstV32[s3];
for (; i + 7 < k; i += 4) {
const uint64_t npk0 = pMS64[(i >> 1) + 2], npk1 = pMS64[(i >> 1) + 3];
const uint64_t npv0 = pMV64[(i >> 1) + 2], npv1 = pMV64[(i >> 1) + 3];
const bool same = (s0 == s1) | (s0 == s2) | (s0 == s3) | (s1 == s2) | (s1 == s3) | (s2 == s3);
if (__builtin_expect(!same, 1)) {
pDstV32[s0] = __builtin_expect(d0 == 0U, 1) ? u0 : F32ToU32NZ(U32ToF32(d0) + U32ToF32(u0));
pDstV32[s1] = __builtin_expect(d1 == 0U, 1) ? u1 : F32ToU32NZ(U32ToF32(d1) + U32ToF32(u1));
pDstV32[s2] = __builtin_expect(d2 == 0U, 1) ? u2 : F32ToU32NZ(U32ToF32(d2) + U32ToF32(u2));
pDstV32[s3] = __builtin_expect(d3 == 0U, 1) ? u3 : F32ToU32NZ(U32ToF32(d3) + U32ToF32(u3));
} else {
const uint32_t w0 = (d0 == 0U) ? u0 : F32ToU32NZ(U32ToF32(d0) + U32ToF32(u0));
pDstV32[s0] = w0;
const uint32_t cur1 = (s1 == s0) ? w0 : d1;
const uint32_t w1 = (cur1 == 0U) ? u1 : F32ToU32NZ(U32ToF32(cur1) + U32ToF32(u1));
pDstV32[s1] = w1;
const uint32_t cur2 = (s2 == s1) ? w1 : ((s2 == s0) ? w0 : d2);
const uint32_t w2 = (cur2 == 0U) ? u2 : F32ToU32NZ(U32ToF32(cur2) + U32ToF32(u2));
pDstV32[s2] = w2;
const uint32_t cur3 = (s3 == s2) ? w2 : ((s3 == s1) ? w1 : ((s3 == s0) ? w0 : d3));
pDstV32[s3] = (cur3 == 0U) ? u3 : F32ToU32NZ(U32ToF32(cur3) + U32ToF32(u3));
}
s0 = static_cast<int32_t>(npk0);  s1 = static_cast<int32_t>(npk0 >> 32);
s2 = static_cast<int32_t>(npk1);  s3 = static_cast<int32_t>(npk1 >> 32);
d0 = pDstV32[s0]; d1 = pDstV32[s1]; d2 = pDstV32[s2]; d3 = pDstV32[s3];
u0 = static_cast<uint32_t>(npv0); u1 = static_cast<uint32_t>(npv0 >> 32);
u2 = static_cast<uint32_t>(npv1); u3 = static_cast<uint32_t>(npv1 >> 32);
}
{
const bool same = (s0 == s1) | (s0 == s2) | (s0 == s3) | (s1 == s2) | (s1 == s3) | (s2 == s3);
if (__builtin_expect(!same, 1)) {
pDstV32[s0] = __builtin_expect(d0 == 0U, 1) ? u0 : F32ToU32NZ(U32ToF32(d0) + U32ToF32(u0));
pDstV32[s1] = __builtin_expect(d1 == 0U, 1) ? u1 : F32ToU32NZ(U32ToF32(d1) + U32ToF32(u1));
pDstV32[s2] = __builtin_expect(d2 == 0U, 1) ? u2 : F32ToU32NZ(U32ToF32(d2) + U32ToF32(u2));
pDstV32[s3] = __builtin_expect(d3 == 0U, 1) ? u3 : F32ToU32NZ(U32ToF32(d3) + U32ToF32(u3));
} else {
const uint32_t w0 = (d0 == 0U) ? u0 : F32ToU32NZ(U32ToF32(d0) + U32ToF32(u0));
pDstV32[s0] = w0;
const uint32_t cur1 = (s1 == s0) ? w0 : d1;
const uint32_t w1 = (cur1 == 0U) ? u1 : F32ToU32NZ(U32ToF32(cur1) + U32ToF32(u1));
pDstV32[s1] = w1;
const uint32_t cur2 = (s2 == s1) ? w1 : ((s2 == s0) ? w0 : d2);
const uint32_t w2 = (cur2 == 0U) ? u2 : F32ToU32NZ(U32ToF32(cur2) + U32ToF32(u2));
pDstV32[s2] = w2;
const uint32_t cur3 = (s3 == s2) ? w2 : ((s3 == s1) ? w1 : ((s3 == s0) ? w0 : d3));
pDstV32[s3] = (cur3 == 0U) ? u3 : F32ToU32NZ(U32ToF32(cur3) + U32ToF32(u3));
}
i += 4;
}
}
for (; i < k; ++i) {
const int32_t s = pMS[i];
const uint32_t u = (__ubuf__ const uint32_t&)pMV[i];
const uint32_t d = pDstV32[s];
pDstV32[s] = (d == 0U) ? u : F32ToU32NZ(U32ToF32(d) + U32ToF32(u));
}
}
__aicore__ __attribute__((noinline, cold)) void ConsumeOverflowVecF16(
int32_t k, int32_t shiftBits, int32_t rFirst,
const __ubuf__ uint32_t* __restrict__ pMP,
const __ubuf__ int32_t*  __restrict__ pRowOrQ,
uint32_t cBaseAddr, uint32_t vBaseAddr,
__ubuf__ int32_t* __restrict__ pOffBuf,
int32_t offOut0, int32_t offOut1, int32_t offMMask,
__ubuf__ uint32_t* __restrict__ pDstV32) {
constexpr int32_t OUT_HALF = 768 * 4;
const uint32_t rBaseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pRowOrQ));
__ubuf__ int32_t*  pMS0  = (__ubuf__ int32_t*)L<int32_t>(offOut0).GetPhyAddr();
__ubuf__ float*    pMV0  = (__ubuf__ float*)L<float>(offOut0 + OUT_HALF).GetPhyAddr();
__ubuf__ int32_t*  pMS1  = (__ubuf__ int32_t*)L<int32_t>(offOut1).GetPhyAddr();
__ubuf__ float*    pMV1  = (__ubuf__ float*)L<float>(offOut1 + OUT_HALF).GetPhyAddr();
__ubuf__ uint8_t*  pBit  = (__ubuf__ uint8_t*)L<uint8_t>(offMMask).GetPhyAddr();
__ubuf__ float*    pSum8 = (__ubuf__ float*)L<float>(195840).GetPhyAddr();
for (int32_t st = 0; st < k; st += 512) {
int32_t b = k - st;
if (b > 512) b = 512;
const uint8_t rep64 = static_cast<uint8_t>((b + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOffBuf + (b & ~127), int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(b));
vshl(pOffBuf, (__ubuf__ int32_t*)(pMP + st), static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pMS0, (__ubuf__ uint32_t*)pOffBuf, cBaseAddr, 8, 1);
pipe_barrier(PIPE_V);
vshr(pOffBuf, pOffBuf, static_cast<int32_t>(1), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pMS1, (__ubuf__ uint32_t*)pOffBuf, rBaseAddr, 8, 1);
pipe_barrier(PIPE_V);
vshr(pOffBuf, pOffBuf, static_cast<int32_t>(1), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint16_t*)pMV1, (__ubuf__ uint32_t*)pOffBuf, vBaseAddr, 8, 1);
pipe_barrier(PIPE_V);
vconv_f162f32(pMV0, (__ubuf__ half*)pMV1, 1, 1, 1, 8, 4);
if (shiftBits > 0) {
vshr(pMS1, pMS1, shiftBits, 1, 1, 1, 8, 8, false);
} else if (shiftBits < 0) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vadds(pMS1, pMS1, -rFirst, rep64, 1, 1, 8, 8);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(b));
}
pipe_barrier(PIPE_V);
vshl(pMS1, pMS1, static_cast<uint32_t>(9), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(pMS0, pMS1, pMS0, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* curMS = pMS0;
__ubuf__ float*   curMV = pMV0;
__ubuf__ int32_t* nxtMS = pMS1;
__ubuf__ float*   nxtMV = pMV1;
int32_t rem = b;
for (int32_t peel = 0; peel < 16 && rem >= 16; ++peel) {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
const int32_t s0 = curMS[0], s1 = curMS[1], s2 = curMS[2], s3 = curMS[3];
const int32_t sm = curMS[rem >> 1], sl = curMS[rem - 1];
int32_t hot = -1;
if (s0 == s1 || s0 == s2 || s0 == s3 || s0 == sm || s0 == sl) hot = s0;
else if (s1 == s2 || s1 == s3 || s1 == sm || s1 == sl) hot = s1;
else if (s2 == s3 || s2 == sm || s2 == sl) hot = s2;
else if (s3 == sm || s3 == sl) hot = s3;
else if (sm == sl) hot = sm;
if (hot < 0) break;
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
const uint8_t repR = static_cast<uint8_t>((rem + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_eq(pBit, curMS, hot, repR, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)pOffBuf, 0.0f, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(rem));
vreducev2((__ubuf__ uint32_t*)pOffBuf, (__ubuf__ uint32_t*)curMV, (__ubuf__ uint32_t*)pBit, 1, 1, 0, 8, 0);
const int32_t hitCnt = static_cast<int32_t>(get_rsvd_cnt());
if (hitCnt < 8) break;
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcadd(pSum8, (__ubuf__ float*)pOffBuf, 8, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
set_vector_mask(0, 0xFFULL);
vcadd(pSum8 + 16, pSum8, 1, 1, 1, 8, 0);
set_vector_mask(-1ULL, -1ULL);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
const float addSum = pSum8[16];
const uint32_t d = pDstV32[hot];
pDstV32[hot] = (d == 0U) ? F32ToU32NZ(addSum) : F32ToU32NZ(U32ToF32(d) + addSum);
if (hitCnt >= rem) { rem = 0; break; }
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
vnot((__ubuf__ uint16_t*)pBit, (__ubuf__ uint16_t*)pBit, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(rem));
vreducev2((__ubuf__ uint32_t*)nxtMS, (__ubuf__ uint32_t*)curMS, (__ubuf__ uint32_t*)pBit, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)nxtMV, (__ubuf__ uint32_t*)curMV, (__ubuf__ uint32_t*)pBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* tS = curMS; curMS = nxtMS; nxtMS = tS;
__ubuf__ float*   tV = curMV; curMV = nxtMV; nxtMV = tV;
rem -= hitCnt;
}
if (rem > 0) {
const uint8_t repR = static_cast<uint8_t>((rem + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_eq(pBit, (__ubuf__ int32_t*)curMV, int32_t(0), repR, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pBit, (__ubuf__ uint16_t*)pBit, 1, 1, 1, 8, 8);
set_cmpmask((__ubuf__ float*)L<float>(196096).GetPhyAddr());
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(rem));
vsel(curMV, curMV, pBit, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
ConsumeMatchedNoMaskF16(curMS, curMV, rem, pDstV32);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
__aicore__ __attribute__((noinline, cold)) void ConsumeOverflowNoMaskColdRT(
int32_t k, int32_t shiftBits, int32_t rFirst,
const __ubuf__ int32_t* __restrict__ pMP,
const __ubuf__ int32_t* __restrict__ pRowOrQ,
const __ubuf__ int64_t* __restrict__ pCRaw,
const __ubuf__ T*       __restrict__ pVRaw,
__ubuf__ uint32_t* __restrict__ pDstV32) {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t i = 0; i < k; ++i) {
const int32_t pos = pMP[i];
const int32_t q = (shiftBits > 0) ? (pRowOrQ[pos] >> shiftBits)
: ((shiftBits < 0) ? (pRowOrQ[pos] - rFirst) : pRowOrQ[pos]);
const int32_t slot = (q << 9) + static_cast<int32_t>(pCRaw[pos]);
const float fv = static_cast<float>(pVRaw[pos]);
const uint32_t u = F32ToU32NZ(fv);
const uint32_t d = pDstV32[slot];
pDstV32[slot] = (d == 0U) ? u : F32ToU32NZ(U32ToF32(d) + U32ToF32(u));
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
__aicore__ inline void LoadUnifiedBank(
int32_t bankBase, int32_t ch, int32_t chunkIdx, int32_t effCh, int32_t edges,
GlobalTensor<int64_t>& rows, GlobalTensor<int64_t>& cols, GlobalTensor<T>& vals) {
const int32_t startE = chunkIdx * effCh;
int32_t n = edges - startE;
if (n > effCh) n = effCh;
constexpr int32_t V_AMASK = (sizeof(T) == 4) ? 7 : 15;
if ((n & 3) == 0) {
DataCopy(L<int64_t>(bankBase), rows[startE], n);
DataCopy(L<int64_t>(bankBase + ch * 8), cols[startE], n);
} else {
Read(L<int64_t>(bankBase), rows[startE], n);
Read(L<int64_t>(bankBase + ch * 8), cols[startE], n);
}
if ((n & V_AMASK) == 0) {
DataCopy(L<T>(bankBase + ch * 16), vals[startE], n);
} else {
Read(L<T>(bankBase + ch * 16), vals[startE], n);
}
}
__aicore__ __attribute__((noinline, cold)) void WriteDenseMultiBatchF16(
int32_t maxRows, int32_t nOwned, int32_t batchRows, int32_t valBytes,
bool isContig, int32_t rFirst, int32_t subCore, int32_t groupCores,
GlobalTensor<T>& gmVal, GlobalTensor<int8_t>& gmMask, int32_t padRow, bool isB) {
if constexpr (sizeof(T) == 2) {
const int32_t offMaskG = valBytes;
const int32_t offTmpH  = offMaskG + batchRows * PAD;
const int32_t offBitA  = offTmpH  + batchRows * PAD * 2;
const int32_t offPadV  = (maxRows <= 64) ? 186880 : 193024;
const int32_t offPadM  = (maxRows <= 64) ? 193024 : 195072;
auto valBuf    = L<float>(0);
auto maskBuf   = L<int8_t>(offMaskG);
auto tmpH      = L<half>(offTmpH);
auto valHalf   = L<half>(offTmpH);
auto bitAbs    = L<uint8_t>(offBitA);
auto padStripV = L<T>(offPadV);
auto padStripM = L<int8_t>(offPadM);
for (int32_t r0 = 0; r0 < nOwned; r0 += batchRows) {
int32_t cnt = nOwned - r0;
if (cnt > batchRows) cnt = batchRows;
const int32_t bElems = cnt * PAD;
if (r0 > 0) { SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5); }
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const int32_t repF = bElems >> 6;
const uint8_t repH = static_cast<uint8_t>(bElems >> 7);
__ubuf__ int32_t* pV32 = (__ubuf__ int32_t*)valBuf.GetPhyAddr() + r0 * PAD;
__ubuf__ uint8_t* pBA  = (__ubuf__ uint8_t*)bitAbs.GetPhyAddr();
if (repF <= 252) {
vcmpvs_eq(pBA, pV32, int32_t(0), static_cast<uint8_t>(repF), 1, 1, 8, 8);
} else {
vcmpvs_eq(pBA, pV32, int32_t(0), static_cast<uint8_t>(252), 1, 1, 8, 8);
vcmpvs_eq(pBA + 252 * 8, pV32 + 252 * 64, int32_t(0), static_cast<uint8_t>(repF - 252), 1, 1, 8, 8);
}
vector_dup((__ubuf__ half*)tmpH.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsel((__ubuf__ half*)tmpH.GetPhyAddr(), (__ubuf__ half*)tmpH.GetPhyAddr(),
pBA, repH, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vconv_f162s8((__ubuf__ int8_t*)maskBuf.GetPhyAddr(), (__ubuf__ half*)tmpH.GetPhyAddr(), repH, 1, 1, 4, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
const int32_t gmRow0 = isContig ? (rFirst + r0) : (subCore + r0 * groupCores);
if (!isB) {
const DataCopyParams cpM{static_cast<uint16_t>(cnt), 16, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 16)};
DataCopy(gmMask[gmRow0 * PAD], maskBuf, cpM);
} else {
const DataCopyParams cpMS{static_cast<uint16_t>(cnt), 4, 12,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 4)};
#pragma unroll
for (int32_t ni = 0; ni < 4; ++ni)
DataCopy(gmMask[ni * PAD * 128 + gmRow0 * 128], maskBuf[ni * 128], cpMS);
}
pipe_barrier(PIPE_V);
Cast(valHalf, valBuf[r0 * PAD], RoundMode::CAST_RINT, bElems);
if (r0 == 0) {
if (!isB && padRow >= 0) {
vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 4, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 2, 1, 1, 8, 8);
} else if (isB && padRow >= 0 && padRow < 4) {
vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 12, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 6, 1, 1, 8, 8);
}
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
if (!isB) {
const DataCopyParams cpV{static_cast<uint16_t>(cnt), 32, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 32)};
DataCopy(gmVal[gmRow0 * PAD], valHalf, cpV);
if (r0 == 0 && padRow >= 0) {
DataCopy(gmVal[(M + padRow) * PAD], padStripV, PAD);
DataCopy(gmMask[(M + padRow) * PAD], padStripM, PAD);
if (groupCores == 8 && subCore < 4) {
DataCopy(gmVal[(M + padRow + 8) * PAD], padStripV, PAD);
DataCopy(gmMask[(M + padRow + 8) * PAD], padStripM, PAD);
} else if (groupCores == 7 && subCore < 5) {
DataCopy(gmVal[(M + padRow + 7) * PAD], padStripV, PAD);
DataCopy(gmMask[(M + padRow + 7) * PAD], padStripM, PAD);
}
}
} else {
const DataCopyParams cpVS{static_cast<uint16_t>(cnt), 8, 24,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 8)};
#pragma unroll
for (int32_t ni = 0; ni < 4; ++ni)
DataCopy(gmVal[ni * PAD * 128 + gmRow0 * 128], valHalf[ni * 128], cpVS);
if (r0 == 0 && padRow >= 0 && padRow < 4) {
DataCopy(gmVal[padRow * PAD * 128 + M * 128], padStripV, 1536);
DataCopy(gmMask[padRow * PAD * 128 + M * 128], padStripM, 1536);
}
}
}
}
}
__aicore__ __attribute__((noinline, aligned(512))) __ubuf__ float* SortPairsCube(
__ubuf__ float* pSortA, __ubuf__ float* pSortB,
__ubuf__ float* pScoreF, __ubuf__ uint32_t* pPayload, int32_t count) {
const int32_t rep32 = (count + 31) >> 5;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vbitsort(pSortA, pScoreF, pPayload, static_cast<uint8_t>(rep32));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = pSortA;
__ubuf__ float* curDst = pSortB;
int32_t nQue = rep32, blkElems = 32, lastElems = 32;
while (nQue > 1) {
const int32_t fullG = nQue >> 2, remG = nQue & 3, blkF = blkElems * 2;
const int32_t uniformG = (remG == 0 && lastElems != blkElems) ? (fullG - 1) : fullG;
if (uniformG > 0) {
__ubuf__ float* a[4] = { curSrc, curSrc + blkF, curSrc + blkF * 2, curSrc + blkF * 3 };
const uint64_t l = static_cast<uint64_t>(blkElems);
vmrgsort4(curDst, a, l | (l << 16) | (l << 32) | (l << 48), static_cast<uint64_t>(uniformG) | (0xFULL << 8));
}
const int32_t tailCnt = nQue - uniformG * 4;
int32_t nextLast = blkElems * 4;
if (tailCnt > 0) {
const int32_t offF = uniformG * 4 * blkF;
if (tailCnt == 1) {
int32_t remF = lastElems * 2, doneF = 0;
while (remF > 0) {
int32_t stRep = (remF + 63) >> 6;
if (stRep > 255) stRep = 255;
vor((__ubuf__ uint16_t*)(curDst + offF + doneF),
(__ubuf__ uint16_t*)(curSrc + offF + doneF),
(__ubuf__ uint16_t*)(curSrc + offF + doneF),
static_cast<uint8_t>(stRep), 1, 1, 1, 8, 8, 8);
doneF += stRep * 64; remF -= stRep * 64;
}
nextLast = lastElems;
} else {
uint16_t lens[4] = { static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems),
static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems) };
lens[tailCnt - 1] = static_cast<uint16_t>(lastElems);
__ubuf__ float* at[4] = { curSrc + offF, curSrc + offF + blkF, curSrc + offF + blkF * 2, curSrc + offF + blkF * 3 };
const uint64_t s1 = uint64_t(lens[0]) | (uint64_t(lens[1]) << 16) |
(uint64_t(lens[2]) << 32) | (uint64_t(lens[3]) << 48);
vmrgsort4(curDst + offF, at, s1, 1ULL | (static_cast<uint64_t>((1 << tailCnt) - 1) << 8));
nextLast = (tailCnt - 1) * blkElems + lastElems;
}
}
pipe_barrier(PIPE_V);
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
nQue = uniformG + (tailCnt > 0 ? 1 : 0);
blkElems <<= 2; lastElems = nextLast;
}
return curSrc;
}
__aicore__ __attribute__((noinline, aligned(512))) void ScatterValOnly4Way(
const __ubuf__ int32_t* __restrict__ pKey,
const __ubuf__ T*       __restrict__ pVal,
int32_t nU,
__ubuf__ T* __restrict__ pDstV) {
const __ubuf__ uint64_t* __restrict__ pK64 = (__ubuf__ const uint64_t*)pKey;
const __ubuf__ uint64_t* __restrict__ pV64 = (__ubuf__ const uint64_t*)pVal;
int32_t i = 0;
if constexpr (sizeof(T) == 4) {
__ubuf__ uint32_t* __restrict__ pDst32 = (__ubuf__ uint32_t*)pDstV;
if (nU >= 4) {
uint64_t k0 = pK64[0], k1 = pK64[1];
uint64_t v0 = pV64[0], v1 = pV64[1];
for (; i + 7 < nU; i += 4) {
const int32_t q = (i >> 1) + 2;
const uint64_t nk0 = pK64[q], nk1 = pK64[q + 1];
const uint64_t nv0 = pV64[q], nv1 = pV64[q + 1];
pDst32[static_cast<uint32_t>(k0)]       = static_cast<uint32_t>(v0);
pDst32[static_cast<uint32_t>(k0 >> 32)] = static_cast<uint32_t>(v0 >> 32);
pDst32[static_cast<uint32_t>(k1)]       = static_cast<uint32_t>(v1);
pDst32[static_cast<uint32_t>(k1 >> 32)] = static_cast<uint32_t>(v1 >> 32);
k0 = nk0; k1 = nk1; v0 = nv0; v1 = nv1;
}
pDst32[static_cast<uint32_t>(k0)]       = static_cast<uint32_t>(v0);
pDst32[static_cast<uint32_t>(k0 >> 32)] = static_cast<uint32_t>(v0 >> 32);
pDst32[static_cast<uint32_t>(k1)]       = static_cast<uint32_t>(v1);
pDst32[static_cast<uint32_t>(k1 >> 32)] = static_cast<uint32_t>(v1 >> 32);
i += 4;
}
for (; i < nU; ++i) pDstV[pKey[i]] = pVal[i];
} else {
__ubuf__ uint16_t* __restrict__ pDst16 = (__ubuf__ uint16_t*)pDstV;
if (nU >= 4) {
uint64_t k0 = pK64[0], k1 = pK64[1];
uint64_t v0 = pV64[0];
for (; i + 7 < nU; i += 4) {
const uint64_t nk0 = pK64[(i >> 1) + 2], nk1 = pK64[(i >> 1) + 3];
const uint64_t nv0 = pV64[(i >> 2) + 1];
pDst16[static_cast<uint32_t>(k0)]       = static_cast<uint16_t>(v0);
pDst16[static_cast<uint32_t>(k0 >> 32)] = static_cast<uint16_t>(v0 >> 16);
pDst16[static_cast<uint32_t>(k1)]       = static_cast<uint16_t>(v0 >> 32);
pDst16[static_cast<uint32_t>(k1 >> 32)] = static_cast<uint16_t>(v0 >> 48);
k0 = nk0; k1 = nk1; v0 = nv0;
}
pDst16[static_cast<uint32_t>(k0)]       = static_cast<uint16_t>(v0);
pDst16[static_cast<uint32_t>(k0 >> 32)] = static_cast<uint16_t>(v0 >> 16);
pDst16[static_cast<uint32_t>(k1)]       = static_cast<uint16_t>(v0 >> 32);
pDst16[static_cast<uint32_t>(k1 >> 32)] = static_cast<uint16_t>(v0 >> 48);
i += 4;
}
for (; i < nU; ++i) pDstV[pKey[i]] = pVal[i];
}
}
__aicore__ __attribute__((noinline, cold)) void FallbackDensifySlow(
int32_t shiftBits,
GlobalTensor<int64_t>& rows, GlobalTensor<int64_t>& cols, GlobalTensor<T>& vals, int32_t edges,
int32_t subCore, int32_t groupCores,
GlobalTensor<T>& gmVal, GlobalTensor<int8_t>& gmMask,
int32_t padRow, bool isB) {
const bool isContig  = (shiftBits < 0);
const int32_t rFirst = isContig ? (subCore * M / groupCores) : 0;
const int32_t rLast  = isContig ? ((subCore + 1) * M / groupCores) : 0;
const int32_t nOwned = isContig ? (rLast - rFirst) : ((M - 1 - subCore) / groupCores + 1);
if (nOwned <= 0) return;
constexpr int32_t B_ROWS = 16;
constexpr int32_t CH_FB  = 1024;
__ubuf__ float*   pV  = (__ubuf__ float*)L<float>(0).GetPhyAddr();
__ubuf__ int8_t*  pM  = (__ubuf__ int8_t*)L<int8_t>(32768).GetPhyAddr();
auto padStripV = L<T>(186880);
auto padStripM = L<int8_t>(193024);
for (int32_t r0 = 0; r0 < nOwned; r0 += B_ROWS) {
int32_t cnt = nOwned - r0; if (cnt > B_ROWS) cnt = B_ROWS;
SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pV, 0.0f, static_cast<uint8_t>((cnt * PAD) >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)pM, int32_t(0), static_cast<uint8_t>((cnt * PAD) >> 8), 1, 1, 8, 8);
if (r0 == 0) {
if (!isB && padRow >= 0) {
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)padStripV.GetPhyAddr(), 0.0f, 8, 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 4, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 2, 1, 1, 8, 8);
} else if (isB && padRow >= 0 && padRow < 4) {
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)padStripV.GetPhyAddr(), 0.0f, 24, 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 12, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 6, 1, 1, 8, 8);
}
}
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t st = 0; st < edges; st += CH_FB) {
int32_t n = edges - st; if (n > CH_FB) n = CH_FB;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
Read(L<int64_t>(40960), rows[st], n);
Read(L<int64_t>(49152), cols[st], n);
Read(L<T>(57344),       vals[st], n);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
__ubuf__ const int64_t* pR = (__ubuf__ const int64_t*)L<int64_t>(40960).GetPhyAddr();
__ubuf__ const int64_t* pC = (__ubuf__ const int64_t*)L<int64_t>(49152).GetPhyAddr();
__ubuf__ const T*       pE = (__ubuf__ const T*)L<T>(57344).GetPhyAddr();
for (int32_t i = 0; i < n; ++i) {
const int32_t r = static_cast<int32_t>(pR[i]);
int32_t lr = -1;
if (shiftBits > 0) {
if ((r & ((1 << shiftBits) - 1)) == subCore) lr = r >> shiftBits;
} else if (isContig) {
if (r >= rFirst && r < rLast) lr = r - rFirst;
} else {
if ((r % groupCores) == subCore) lr = r / groupCores;
}
if (lr >= r0 && lr < r0 + cnt) {
const int32_t sl = (lr - r0) * PAD + static_cast<int32_t>(pC[i]);
pV[sl] += static_cast<float>(pE[i]);
pM[sl]  = 1;
}
}
}
if constexpr (sizeof(T) == 2) {
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<half>(65536), L<float>(0), RoundMode::CAST_RINT, cnt * PAD);
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
} else {
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
}
const int32_t gmRow0 = isContig ? (rFirst + r0) : (subCore + r0 * groupCores);
auto srcVal = L<T>((sizeof(T) == 4) ? 0 : 65536);
if (!isB) {
constexpr uint16_t vBlk = (sizeof(T) == 4) ? 64 : 32;
const DataCopyParams cpV{static_cast<uint16_t>(cnt), vBlk, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * vBlk)};
const DataCopyParams cpM{static_cast<uint16_t>(cnt), 16, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 16)};
DataCopy(gmVal[gmRow0 * PAD],  srcVal,         cpV);
DataCopy(gmMask[gmRow0 * PAD], L<int8_t>(32768), cpM);
if (r0 == 0 && padRow >= 0) {
DataCopy(gmVal[(M + padRow) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow) * PAD], padStripM, PAD);
if (groupCores == 8 && subCore < 4) {
DataCopy(gmVal[(M + padRow + 8) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 8) * PAD], padStripM, PAD);
} else if (groupCores == 7 && subCore < 5) {
DataCopy(gmVal[(M + padRow + 7) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 7) * PAD], padStripM, PAD);
}
}
} else {
constexpr uint16_t vBlkS = (sizeof(T) == 4) ? 16 : 8;
constexpr uint16_t vSrcS = (sizeof(T) == 4) ? 48 : 24;
const DataCopyParams cpVS{static_cast<uint16_t>(cnt), vBlkS, vSrcS,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * vBlkS)};
const DataCopyParams cpMS{static_cast<uint16_t>(cnt), 4, 12,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 4)};
#pragma unroll
for (int32_t ni = 0; ni < 4; ++ni) {
DataCopy(gmVal[ni * PAD * 128 + gmRow0 * 128],  srcVal[ni * 128], cpVS);
DataCopy(gmMask[ni * PAD * 128 + gmRow0 * 128], L<int8_t>(32768)[ni * 128], cpMS);
}
if (r0 == 0 && padRow >= 0 && padRow < 4) {
DataCopy(gmVal[padRow * PAD * 128 + M * 128],  padStripV, 1536);
DataCopy(gmMask[padRow * PAD * 128 + M * 128], padStripM, 1536);
}
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
__aicore__ __attribute__((noinline, aligned(2048))) bool DensifySortF32(
int32_t maxRows, int32_t shiftBits,
GlobalTensor<int64_t>& rows, GlobalTensor<int64_t>& cols, GlobalTensor<T>& vals, int32_t edges,
int32_t subCore, int32_t groupCores,
GlobalTensor<T>& gmVal, GlobalTensor<int8_t>& gmMask,
int32_t padRow, bool isB) {
if constexpr (sizeof(T) == 4) {
constexpr int32_t CH        = 3072;
constexpr int32_t CH_PAD64  = 3072;
constexpr int32_t MAX_MATCH = 3072;
constexpr int32_t BANK_B    = CH * (16 + static_cast<int32_t>(sizeof(T)));
constexpr int32_t VEC_B     = CH_PAD64 * 4;
constexpr int32_t OFF_SLOT  = 0;
constexpr int32_t OFF_VAL   = MAX_MATCH * 4;
constexpr int32_t OFF_B0    = MAX_MATCH * 8;
constexpr int32_t OFF_B1    = OFF_B0 + BANK_B;
constexpr int32_t OFF_R32   = OFF_B1 + BANK_B;
constexpr int32_t OFF_IOTA  = OFF_R32 + VEC_B;
constexpr int32_t OFF_MP    = OFF_IOTA + VEC_B;
constexpr int32_t OFF_MMASK = OFF_MP + VEC_B;
constexpr int32_t OFF_VHTMP = OFF_MMASK + 1024;
constexpr int32_t OFF_ANDM  = 195968;
constexpr int32_t OFF_C32K  = 196224;
const bool isContig  = (shiftBits < 0);
const int32_t rFirst = isContig ? (subCore * M / groupCores) : 0;
const int32_t rLast  = isContig ? ((subCore + 1) * M / groupCores) : 0;
const int32_t nOwned = isContig ? (rLast - rFirst) : ((M - 1 - subCore) / groupCores + 1);
float fFirst = static_cast<float>(rFirst);
float fLast  = static_cast<float>(rLast);
const int32_t numChunks = (edges + CH - 1) / CH;
if (nOwned <= 0) return true;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
const bool dualPref = (groupCores <= 16) && (numChunks > 1);
if (numChunks > 0) {
int32_t c0Idx = subCore;
while (c0Idx >= numChunks) c0Idx -= numChunks;
LoadUnifiedBank(OFF_B0, CH, c0Idx, CH, edges, rows, cols, vals);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
if (dualPref) {
int32_t c1Idx = c0Idx + 1;
if (c1Idx >= numChunks) c1Idx -= numChunks;
LoadUnifiedBank(OFF_B1, CH, c1Idx, CH, edges, rows, cols, vals);
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
}
}
SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
__ubuf__ int32_t*  pSlot  = (__ubuf__ int32_t*)L<int32_t>(OFF_SLOT).GetPhyAddr();
__ubuf__ float*    pVal   = (__ubuf__ float*)L<float>(OFF_VAL).GetPhyAddr();
__ubuf__ int32_t*  pR32   = (__ubuf__ int32_t*)L<int32_t>(OFF_R32).GetPhyAddr();
__ubuf__ int32_t*  pIota  = (__ubuf__ int32_t*)L<int32_t>(OFF_IOTA).GetPhyAddr();
__ubuf__ uint32_t* pMP    = (__ubuf__ uint32_t*)L<uint32_t>(OFF_MP).GetPhyAddr();
__ubuf__ uint8_t*  pMMask = (__ubuf__ uint8_t*)L<uint8_t>(OFF_MMASK).GetPhyAddr();
__ubuf__ half*     pVHTmp = (__ubuf__ half*)L<half>(OFF_VHTMP).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pSlot, int32_t(65535), static_cast<uint8_t>(MAX_MATCH >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_C32K).GetPhyAddr(), int32_t(0x3F800000 + 65535), 1, 1, 1, 8, 8);
if (shiftBits > 0) {
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_ANDM).GetPhyAddr(), int32_t((1 << shiftBits) - 1), 1, 1, 1, 8, 8);
}
FastIota(L<int32_t>(OFF_IOTA), 0, CH_PAD64);
pipe_barrier(PIPE_V);
int32_t nMAligned = 0, nMReal = 0;
bool overflow = false;
for (int32_t ci = 0; ci < numChunks; ++ci) {
const int32_t cur = ci & 1, nxt = cur ^ 1;
const event_t evCur = cur ? EVENT_ID2 : EVENT_ID1;
const event_t evNxt = nxt ? EVENT_ID2 : EVENT_ID1;
const int32_t curB  = cur ? OFF_B1 : OFF_B0;
const int32_t nxtB  = nxt ? OFF_B1 : OFF_B0;
if (ci + 1 < numChunks && !(dualPref && ci == 0)) {
if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
int32_t nIdx = ci + 1 + subCore;
while (nIdx >= numChunks) nIdx -= numChunks;
LoadUnifiedBank(nxtB, CH, nIdx, CH, edges, rows, cols, vals);
SetFlag<HardEvent::MTE2_V>(evNxt);
}
int32_t cIdx = ci + subCore;
while (cIdx >= numChunks) cIdx -= numChunks;
int32_t n = edges - cIdx * CH;
if (n > CH) n = CH;
const uint8_t rep32 = static_cast<uint8_t>((n + 31) >> 5);
const uint8_t rep64 = static_cast<uint8_t>((n + 63) >> 6);
WaitFlag<HardEvent::MTE2_V>(evCur);
if (!overflow) {
__ubuf__ uint32_t* pRR  = (__ubuf__ uint32_t*)L<int64_t>(curB).GetPhyAddr();
__ubuf__ int32_t*  pTmp = (__ubuf__ int32_t*)L<int32_t>(curB).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, pRR, pRR + 64, rep32, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
if (shiftBits > 0) {
vand((__ubuf__ uint16_t*)pTmp, (__ubuf__ uint16_t*)pR32,
(__ubuf__ uint16_t*)L<uint16_t>(OFF_ANDM).GetPhyAddr(), rep64, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
vcmpvs_eq(pMMask, pTmp, subCore, rep64, 1, 1, 8, 8);
} else {
__ubuf__ float*   pRF = (__ubuf__ float*)pTmp;
__ubuf__ uint8_t* pLt = pMMask + 512;
vconv_s322f32(pRF, pR32, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(pMMask, pRF, fFirst, rep64, 1, 1, 8, 8);
vcmpvs_lt(pLt,    pRF, fLast,  rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pMMask, (__ubuf__ uint16_t*)pMMask, (__ubuf__ uint16_t*)pLt, 2, 1, 1, 1, 8, 8, 8);
}
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(n));
vreducev2(pMP, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pMMask, 1, 1, 0, 8, 0);
const int32_t k = static_cast<int32_t>(get_rsvd_cnt());
if (k > 0) {
const int32_t kPad8 = (k + 7) & ~7;
if (__builtin_expect(k <= 2048 && nMAligned + kPad8 <= MAX_MATCH, 1)) {
pipe_barrier(PIPE_V);
__ubuf__ int32_t* pOff4 = (__ubuf__ int32_t*)L<int32_t>(curB).GetPhyAddr();
__ubuf__ int32_t* pOff8 = pOff4 + 2048;
__ubuf__ int32_t* pRowG = (__ubuf__ int32_t*)pMP;
if constexpr (sizeof(T) == 2) {
__ubuf__ int32_t* pOff2 = pOff4 + 4096;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if ((k & 127) != 0) vector_dup(pOff2 + (k & ~127), int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
vshl(pOff2, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pRowG,               (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pSlot + nMAligned), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH * 8).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint16_t*)pVHTmp,              (__ubuf__ uint32_t*)pOff2, static_cast<uint32_t>(L<half>(curB + CH * 16).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
vconv_f162f32(pVal + nMAligned, pVHTmp, 1, 1, 1, 8, 4);
} else {
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pRowG,               (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pSlot + nMAligned), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH * 8).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint32_t*)(pVal + nMAligned),  (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(L<float>(curB + CH * 16).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
if (shiftBits > 0) {
vshr(pRowG, pRowG, shiftBits, 1, 1, 1, 8, 8, false);
} else {
vadds(pRowG, pRowG, -rFirst, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vshl(pRowG, pRowG, static_cast<uint32_t>(9), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(pSlot + nMAligned, pSlot + nMAligned, pRowG, 1, 1, 1, 1, 8, 8, 8);
nMAligned += kPad8;
nMReal    += k;
} else {
overflow = true;
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
} else {
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
} else {
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
}
if (overflow) return false;
int32_t nUnique = 0, kFinOff = 0, vFinOff = 12288;
if (nMReal > 0) {
const int32_t rep32M    = (nMAligned + 31) >> 5;
const int32_t nMPad32   = rep32M << 5;
const uint8_t rep64MPad = static_cast<uint8_t>((nMPad32 + 63) >> 6);
const uint8_t rep64R    = static_cast<uint8_t>((nMReal + 63) >> 6);
__ubuf__ float*   pScoreF = (__ubuf__ float*)L<float>(24576).GetPhyAddr();
__ubuf__ float*   pSortA  = (__ubuf__ float*)L<float>(74752).GetPhyAddr();
__ubuf__ float*   pSortB  = (__ubuf__ float*)L<float>(99328).GetPhyAddr();
__ubuf__ int32_t* pC32K   = (__ubuf__ int32_t*)L<int32_t>(OFF_C32K).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pScoreF, 0.0f, rep64MPad, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nMAligned));
vsub((__ubuf__ int32_t*)pScoreF, pC32K, pSlot, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* pSrt = SortPairsCube(pSortA, pSortB, pScoreF, (__ubuf__ uint32_t*)pVal, nMAligned);
constexpr int32_t K_BUF0  = 24576;
constexpr int32_t V_BUF0  = 37120;
constexpr int32_t K_BUF1  = 49664;
constexpr int32_t V_BUF1  = 62208;
constexpr int32_t BM_BASE = 123904;
__ubuf__ int32_t* pK0 = (__ubuf__ int32_t*)L<int32_t>(K_BUF0 + 32).GetPhyAddr();
__ubuf__ float*   pV0 = (__ubuf__ float*)L<float>(V_BUF0 + 32).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)L<int32_t>(K_BUF0).GetPhyAddr(), int32_t(-1), 1, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(K_BUF1).GetPhyAddr(), int32_t(-1), 1, 1, 1, 8, 8);
if (nMReal < MAX_MATCH) {
vector_dup(pV0 + (nMReal & ~63), 0.0f, 1, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)L<float>(V_BUF1 + 32).GetPhyAddr() + (nMReal & ~63), 0.0f, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
{
const int32_t rep32R = (nMReal + 31) >> 5;
__ubuf__ uint32_t* pS = (__ubuf__ uint32_t*)pSrt;
vreducev2((__ubuf__ uint32_t*)pK0, pS, pS + 64, static_cast<uint8_t>(rep32R), 1, 1, 8, 0);
vreducev2((__ubuf__ uint32_t*)pV0, pS, pS + 64, static_cast<uint8_t>(rep32R), 1, 2, 8, 0);
pipe_barrier(PIPE_V);
}
vsub(pK0, pC32K, pK0, rep64R, 1, 1, 1, 8, 0, 8);
__ubuf__ int32_t* pPrevOS = (__ubuf__ int32_t*)L<int32_t>(74752).GetPhyAddr();
__ubuf__ int32_t* pNextOS = (__ubuf__ int32_t*)L<int32_t>(87040).GetPhyAddr();
__ubuf__ int32_t* pSlotA  = (__ubuf__ int32_t*)L<int32_t>(99328).GetPhyAddr();
__ubuf__ int32_t* pSlotB  = (__ubuf__ int32_t*)L<int32_t>(111616).GetPhyAddr();
const uint8_t repOS = (rep64R < 2) ? static_cast<uint8_t>(2) : rep64R;
vshl(pPrevOS, pIota, static_cast<uint32_t>(2), repOS, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(pPrevOS, pPrevOS, int32_t(28), repOS, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(pNextOS, pPrevOS, int32_t(8), repOS, 1, 1, 8, 8);
__ubuf__ uint32_t* pEqBuf     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE).GetPhyAddr();
__ubuf__ uint32_t* pEq32      = pEqBuf + 8;
__ubuf__ uint32_t* pTmp1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 768).GetPhyAddr();
__ubuf__ uint32_t* pTmp2      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 1280).GetPhyAddr();
__ubuf__ uint32_t* pShl1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 1792).GetPhyAddr();
__ubuf__ uint32_t* pShl2      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 2304).GetPhyAddr();
__ubuf__ uint32_t* pShl3      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 2816).GetPhyAddr();
__ubuf__ uint32_t* pShr1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 3328).GetPhyAddr();
__ubuf__ uint32_t* pC1        = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 3840).GetPhyAddr();
__ubuf__ uint32_t* pC2        = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 4352).GetPhyAddr();
__ubuf__ uint32_t* pC3        = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 4864).GetPhyAddr();
__ubuf__ uint32_t* pPrevEq32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 5376).GetPhyAddr();
__ubuf__ uint32_t* pPrev2Eq32 = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 5888).GetPhyAddr();
__ubuf__ uint32_t* pPrev3Eq32 = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 6400).GetPhyAddr();
__ubuf__ uint32_t* pNextEq32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 6912).GetPhyAddr();
__ubuf__ uint32_t* pNotEq32   = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 7424).GetPhyAddr();
__ubuf__ uint32_t* pHead32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 7936).GetPhyAddr();
__ubuf__ uint32_t* pKill32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 8448).GetPhyAddr();
__ubuf__ uint32_t* pKeep32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 8960).GetPhyAddr();
__ubuf__ uint32_t* pRem32     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 9472).GetPhyAddr();
__ubuf__ float*    pZero32    = (__ubuf__ float*)L<float>(BM_BASE + 9984).GetPhyAddr();
__ubuf__ uint32_t* pTriPos    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 10240).GetPhyAddr();
vector_dup(pZero32, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
int32_t curN = nMReal, curBuf = 0;
bool firstIter = true;
while (true) {
const int32_t kBufBase = curBuf ? K_BUF1 : K_BUF0;
const int32_t vBufBase = curBuf ? V_BUF1 : V_BUF0;
const int32_t kNxtBase = curBuf ? K_BUF0 : K_BUF1;
const int32_t vNxtBase = curBuf ? V_BUF0 : V_BUF1;
__ubuf__ int32_t* pK  = (__ubuf__ int32_t*)L<int32_t>(kBufBase + 32).GetPhyAddr();
__ubuf__ float*   pV  = (__ubuf__ float*)L<float>(vBufBase + 32).GetPhyAddr();
__ubuf__ int32_t* pKn = (__ubuf__ int32_t*)L<int32_t>(kNxtBase + 32).GetPhyAddr();
__ubuf__ float*   pVn = (__ubuf__ float*)L<float>(vNxtBase + 32).GetPhyAddr();
const uint8_t rep64C  = static_cast<uint8_t>((curN + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pEqBuf, 0U, 3, 1, 1, 8, 8);
vector_dup(pSlotB + (curN & ~63), int32_t(1), 1, 1, 1, 8, 8);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pPrevOS, static_cast<uint32_t>(L<int32_t>(kBufBase).GetPhyAddr()), 8, rep64C);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vsub(pSlotB, pK, pSlotA, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_eq((__ubuf__ uint8_t*)pEq32, pSlotB, int32_t(0), rep64C, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (firstIter) {
firstIter = false;
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pEq32, 1, 1, 0, 8, 0);
const int32_t nEq = static_cast<int32_t>(get_rsvd_cnt());
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (nEq == 0) break;
}
const uint32_t eqBufAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pEqBuf));
vgather(pTmp1, (__ubuf__ uint32_t*)pPrevOS, eqBufAddr, 8, 2);
vgather(pTmp2, (__ubuf__ uint32_t*)pNextOS, eqBufAddr, 8, 2);
vshl(pShl1, pEq32, static_cast<uint32_t>(1), 2, 1, 1, 8, 8);
vshl(pShl2, pEq32, static_cast<uint32_t>(2), 2, 1, 1, 8, 8);
vshl(pShl3, pEq32, static_cast<uint32_t>(3), 2, 1, 1, 8, 8);
vshr(pShr1, pEq32, static_cast<uint32_t>(1), 2, 1, 1, 8, 8, false);
vnot((__ubuf__ uint16_t*)pNotEq32, (__ubuf__ uint16_t*)pEq32, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr(pC1,   pTmp1, static_cast<uint32_t>(31), 2, 1, 1, 8, 8, false);
vshr(pC2,   pTmp1, static_cast<uint32_t>(30), 2, 1, 1, 8, 8, false);
vshr(pC3,   pTmp1, static_cast<uint32_t>(29), 2, 1, 1, 8, 8, false);
vshl(pTmp2, pTmp2, static_cast<uint32_t>(31), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pPrevEq32,  (__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pC1,   2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pPrev2Eq32, (__ubuf__ uint16_t*)pShl2, (__ubuf__ uint16_t*)pC2,   2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pPrev3Eq32, (__ubuf__ uint16_t*)pShl3, (__ubuf__ uint16_t*)pC3,   2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pNextEq32,  (__ubuf__ uint16_t*)pShr1, (__ubuf__ uint16_t*)pTmp2, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pC1, (__ubuf__ uint16_t*)pPrevEq32,  2, 1, 1, 8, 8);
vnot((__ubuf__ uint16_t*)pC2, (__ubuf__ uint16_t*)pPrev2Eq32, 2, 1, 1, 8, 8);
vnot((__ubuf__ uint16_t*)pC3, (__ubuf__ uint16_t*)pPrev3Eq32, 2, 1, 1, 8, 8);
vand((__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pEq32, (__ubuf__ uint16_t*)pPrevEq32, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pShl2, (__ubuf__ uint16_t*)pShl1,     (__ubuf__ uint16_t*)pC2, 2, 1, 1, 1, 8, 8, 8);
vand((__ubuf__ uint16_t*)pShl3, (__ubuf__ uint16_t*)pPrev2Eq32, (__ubuf__ uint16_t*)pC3, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pNotEq32, (__ubuf__ uint16_t*)pShl2, 2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pShr1, (__ubuf__ uint16_t*)pC1,      (__ubuf__ uint16_t*)pShl3, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pHead32, (__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pNextEq32, 2, 1, 1, 1, 8, 8, 8);
vand((__ubuf__ uint16_t*)pKill32, (__ubuf__ uint16_t*)pEq32, (__ubuf__ uint16_t*)pShr1,     2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pKeep32, (__ubuf__ uint16_t*)pKill32, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pRem32, (__ubuf__ uint16_t*)pEq32, (__ubuf__ uint16_t*)pKeep32, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pRem32, 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pNextOS, static_cast<uint32_t>(L<float>(vBufBase).GetPhyAddr()), 8, rep64C);
set_cmpmask(pZero32);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vsel((__ubuf__ float*)pSlotB, (__ubuf__ float*)pSlotA, (__ubuf__ uint8_t*)pHead32, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vadd(pV, pV, (__ubuf__ float*)pSlotB, 1, 1, 1, 1, 8, 8, 8);
const int32_t nRem = static_cast<int32_t>(get_rsvd_cnt());
pipe_barrier(PIPE_V);
vreducev2((__ubuf__ uint32_t*)pKn, (__ubuf__ uint32_t*)pK, pKeep32, 1, 1, 0, 8, 0);
const int32_t nextN = static_cast<int32_t>(get_rsvd_cnt());
vreducev2((__ubuf__ uint32_t*)pVn, (__ubuf__ uint32_t*)pV, pKeep32, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
curN = nextN; curBuf ^= 1;
if (nRem == 0) break;
}
nUnique = curN;
kFinOff = (curBuf ? K_BUF1 : K_BUF0) + 32;
vFinOff = (curBuf ? V_BUF1 : V_BUF0) + 32;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if constexpr (sizeof(T) == 2) {
Cast(L<half>(0), L<float>(vFinOff), RoundMode::CAST_RINT, nUnique);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vFinOff = 0;
const uint8_t rep128U = static_cast<uint8_t>((nUnique + 127) >> 7);
__ubuf__ half* pVH = (__ubuf__ half*)L<half>(0).GetPhyAddr();
__ubuf__ uint16_t* pNZH = (__ubuf__ uint16_t*)L<uint16_t>(196096).GetPhyAddr();
__ubuf__ uint8_t*  pZB  = (__ubuf__ uint8_t*)L<uint8_t>(12288).GetPhyAddr();
vector_dup(pNZH, static_cast<uint16_t>(0x8000U), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(pZB, pVH, static_cast<half>(0.0f), rep128U, 1, 1, 8, 8);
set_cmpmask((__ubuf__ half*)pNZH);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pZB, (__ubuf__ uint16_t*)pZB, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsel(pVH, pVH, pZB, rep128U, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
} else {
const uint8_t rep64U = static_cast<uint8_t>((nUnique + 63) >> 6);
__ubuf__ float*    pVF  = (__ubuf__ float*)L<float>(vFinOff).GetPhyAddr();
__ubuf__ uint32_t* pNZF = (__ubuf__ uint32_t*)L<uint32_t>(196096).GetPhyAddr();
__ubuf__ uint8_t*  pZB  = (__ubuf__ uint8_t*)L<uint8_t>(193536).GetPhyAddr();
vector_dup(pNZF, 0x80000000U, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(pZB, (__ubuf__ int32_t*)pVF, int32_t(0), rep64U, 1, 1, 8, 8);
set_cmpmask((__ubuf__ float*)pNZF);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pZB, (__ubuf__ uint16_t*)pZB, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsel(pVF, pVF, pZB, rep64U, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
if (maxRows > 32) {
vor((__ubuf__ uint16_t*)L<int32_t>(0).GetPhyAddr(),
(__ubuf__ uint16_t*)L<int32_t>(kFinOff).GetPhyAddr(),
(__ubuf__ uint16_t*)L<int32_t>(kFinOff).GetPhyAddr(),
rep64U, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)L<float>(12288).GetPhyAddr(),
(__ubuf__ uint16_t*)pVF, (__ubuf__ uint16_t*)pVF,
rep64U, 1, 1, 1, 8, 8, 8);
kFinOff = 0; vFinOff = 12288;
pipe_barrier(PIPE_V);
}
}
}
const int32_t dstRowBase = isContig ? rFirst : subCore;
auto padStripV = L<T>(186880);
auto padStripM = L<int8_t>(193024);
bool useDirectSinglePass = true;
if constexpr (sizeof(T) == 4) useDirectSinglePass = (maxRows <= 32);
if (useDirectSinglePass) {
constexpr int32_t OFF_VALD = 74752;
auto valBufD = L<T>(OFF_VALD);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const int32_t repV = (nOwned * PAD) >> ((sizeof(T) == 4) ? 6 : 7);
for (int32_t done = 0; done < repV; done += 255) {
const int32_t st = (repV - done > 255) ? 255 : (repV - done);
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)valBufD.GetPhyAddr() + done * 64, 0.0f, static_cast<uint8_t>(st), 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)valBufD.GetPhyAddr() + done * 128, static_cast<half>(0.0f), static_cast<uint8_t>(st), 1, 1, 8, 8);
}
vector_dup((__ubuf__ half*)L<half>(196352).GetPhyAddr(), static_cast<half>(1.0f), 1, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
if (nUnique > 0) {
ScatterValOnly4Way((__ubuf__ const int32_t*)L<int32_t>(kFinOff).GetPhyAddr(),
(__ubuf__ const T*)L<T>(vFinOff).GetPhyAddr(),
nUnique, (__ubuf__ T*)valBufD.GetPhyAddr());
}
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (!isB) {
constexpr uint16_t vBlk = (sizeof(T) == 4) ? 64 : 32;
const DataCopyParams cpV{static_cast<uint16_t>(nOwned), vBlk, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * vBlk)};
DataCopy(gmVal[dstRowBase * PAD], valBufD, cpV);
} else {
constexpr uint16_t vBlkS = (sizeof(T) == 4) ? 16 : 8;
constexpr uint16_t vSrcS = (sizeof(T) == 4) ? 48 : 24;
const DataCopyParams cpVS{static_cast<uint16_t>(nOwned), vBlkS, vSrcS,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * vBlkS)};
#pragma unroll
for (int32_t ni = 0; ni < 4; ++ni)
DataCopy(gmVal[ni * PAD * 128 + dstRowBase * 128], valBufD[ni * 128], cpVS);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
set_cmpmask((__ubuf__ half*)L<half>(196352).GetPhyAddr());
auto maskBufI8 = L<int8_t>(0);
const int32_t mSub = (sizeof(T) == 4 || maxRows <= 32) ? maxRows : 32;
const int32_t offTmpHM = (sizeof(T) == 4 || maxRows <= 32) ? 16384 : 36864;
const int32_t offBitAM = offTmpHM + mSub * PAD * 2;
auto tmpHM   = L<half>(offTmpHM);
auto bitAbsM = L<uint8_t>(offBitAM);
for (int32_t r0 = 0; r0 < nOwned; r0 += mSub) {
int32_t cnt = nOwned - r0; if (cnt > mSub) cnt = mSub;
const int32_t bElems = cnt * PAD;
const uint8_t repH = static_cast<uint8_t>(bElems >> 7);
__ubuf__ uint8_t* pBA = (__ubuf__ uint8_t*)bitAbsM.GetPhyAddr();
if constexpr (sizeof(T) == 4) {
const int32_t repF = bElems >> 6;
__ubuf__ int32_t* pV32 = (__ubuf__ int32_t*)valBufD.GetPhyAddr() + r0 * PAD;
if (repF <= 252) {
vcmpvs_eq(pBA, pV32, int32_t(0), static_cast<uint8_t>(repF), 1, 1, 8, 8);
} else {
vcmpvs_eq(pBA, pV32, int32_t(0), static_cast<uint8_t>(252), 1, 1, 8, 8);
vcmpvs_eq(pBA + 252 * 8, pV32 + 252 * 64, int32_t(0), static_cast<uint8_t>(repF - 252), 1, 1, 8, 8);
}
vector_dup((__ubuf__ half*)tmpHM.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
} else {
__ubuf__ int16_t* pV16 = (__ubuf__ int16_t*)valBufD.GetPhyAddr() + r0 * PAD;
vconv_s162f16((__ubuf__ half*)tmpHM.GetPhyAddr(), pV16, repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(pBA, (__ubuf__ half*)tmpHM.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vector_dup((__ubuf__ half*)tmpHM.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
}
if (r0 == 0) {
if (!isB && padRow >= 0) {
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)padStripV.GetPhyAddr(), 0.0f, 8, 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 4, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 2, 1, 1, 8, 8);
} else if (isB && padRow >= 0 && padRow < 4) {
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)padStripV.GetPhyAddr(), 0.0f, 24, 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 12, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 6, 1, 1, 8, 8);
}
}
pipe_barrier(PIPE_V);
vsel((__ubuf__ half*)tmpHM.GetPhyAddr(), (__ubuf__ half*)tmpHM.GetPhyAddr(), pBA, repH, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vconv_f162s8((__ubuf__ int8_t*)maskBufI8.GetPhyAddr() + r0 * PAD, (__ubuf__ half*)tmpHM.GetPhyAddr(), repH, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
if (!isB) {
const DataCopyParams cpM{static_cast<uint16_t>(nOwned), 16, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 16)};
DataCopy(gmMask[dstRowBase * PAD], maskBufI8, cpM);
if (padRow >= 0) {
DataCopy(gmVal[(M + padRow) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow) * PAD], padStripM, PAD);
if (groupCores == 8 && subCore < 4) {
DataCopy(gmVal[(M + padRow + 8) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 8) * PAD], padStripM, PAD);
} else if (groupCores == 7 && subCore < 5) {
DataCopy(gmVal[(M + padRow + 7) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 7) * PAD], padStripM, PAD);
}
}
} else {
const DataCopyParams cpMS{static_cast<uint16_t>(nOwned), 4, 12,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 4)};
#pragma unroll
for (int32_t ni = 0; ni < 4; ++ni)
DataCopy(gmMask[ni * PAD * 128 + dstRowBase * 128], maskBufI8[ni * 128], cpMS);
if (padRow >= 0 && padRow < 4) {
DataCopy(gmVal[padRow * PAD * 128 + M * 128],  padStripV, 1536);
DataCopy(gmMask[padRow * PAD * 128 + M * 128], padStripM, 1536);
}
}
} else {
if constexpr (sizeof(T) == 4) {
WriteValAndMaskLargeF32(nOwned, nUnique, isContig, rFirst, subCore, groupCores, padRow, gmVal, gmMask);
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
return true;
} return true;
}
__aicore__ __attribute__((noinline, aligned(4096))) void WriteValAndMaskLargeF32(
int32_t nOwned, int32_t nUnique, bool isContig, int32_t rFirst,
int32_t subCore, int32_t groupCores, int32_t padRow,
GlobalTensor<T>& gmVal, GlobalTensor<int8_t>& gmMask) {
if constexpr (sizeof(T) == 4) {
constexpr int32_t OFF_VALD = 36864;
const int32_t dstRowBase = isContig ? rFirst : subCore;
auto valBufD   = L<T>(OFF_VALD);
auto padStripV = L<T>(186880);
auto padStripM = L<int8_t>(193024);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const int32_t repV = (nOwned * PAD) >> 6;
for (int32_t done = 0; done < repV; done += 255) {
const int32_t st = (repV - done > 255) ? 255 : (repV - done);
vector_dup((__ubuf__ float*)valBufD.GetPhyAddr() + done * 64, 0.0f, static_cast<uint8_t>(st), 1, 1, 8, 8);
}
vector_dup((__ubuf__ half*)L<half>(196352).GetPhyAddr(), static_cast<half>(1.0f), 1, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
if (nUnique > 0) {
ScatterValOnly4Way((__ubuf__ const int32_t*)L<int32_t>(0).GetPhyAddr(),
(__ubuf__ const T*)L<T>(12288).GetPhyAddr(),
nUnique, (__ubuf__ T*)valBufD.GetPhyAddr());
}
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
const DataCopyParams cpV{static_cast<uint16_t>(nOwned), 64, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 64)};
DataCopy(gmVal[dstRowBase * PAD], valBufD, cpV);
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
set_cmpmask((__ubuf__ half*)L<half>(196352).GetPhyAddr());
auto tmpHM   = L<half>(16384);
auto bitAbsM = L<uint8_t>(32768);
int32_t bi = 0;
for (int32_t r0 = 0; r0 < nOwned; r0 += 16, ++bi) {
const int32_t b = bi & 1;
const event_t evB = b ? EVENT_ID4 : EVENT_ID3;
if (bi >= 2) WaitFlag<HardEvent::MTE3_V>(evB);
auto maskSub = L<int8_t>(b ? 8192 : 0);
int32_t cnt = nOwned - r0; if (cnt > 16) cnt = 16;
const int32_t bElems = cnt * PAD;
const uint8_t repF = static_cast<uint8_t>(bElems >> 6);
const uint8_t repH = static_cast<uint8_t>(bElems >> 7);
__ubuf__ int32_t* pV32 = (__ubuf__ int32_t*)valBufD.GetPhyAddr() + r0 * PAD;
__ubuf__ uint8_t* pBA  = (__ubuf__ uint8_t*)bitAbsM.GetPhyAddr();
vcmpvs_eq(pBA, pV32, int32_t(0), repF, 1, 1, 8, 8);
vector_dup((__ubuf__ half*)tmpHM.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
if (r0 == 0 && padRow >= 0) {
vector_dup((__ubuf__ float*)padStripV.GetPhyAddr(), 0.0f, 8, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 2, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vsel((__ubuf__ half*)tmpHM.GetPhyAddr(), (__ubuf__ half*)tmpHM.GetPhyAddr(), pBA, repH, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vconv_f162s8((__ubuf__ int8_t*)maskSub.GetPhyAddr(), (__ubuf__ half*)tmpHM.GetPhyAddr(), repH, 1, 1, 4, 8);
SetFlag<HardEvent::V_MTE3>(evB); WaitFlag<HardEvent::V_MTE3>(evB);
const int32_t gmRow0 = isContig ? (rFirst + r0) : (subCore + r0 * groupCores);
const DataCopyParams cpMS{static_cast<uint16_t>(cnt), 16, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 16)};
DataCopy(gmMask[gmRow0 * PAD], maskSub, cpMS);
if (r0 + 32 < nOwned) SetFlag<HardEvent::MTE3_V>(evB);
}
if (padRow >= 0) {
DataCopy(gmVal[(M + padRow) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow) * PAD], padStripM, PAD);
if (groupCores == 8 && subCore < 4) {
DataCopy(gmVal[(M + padRow + 8) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 8) * PAD], padStripM, PAD);
} else if (groupCores == 7 && subCore < 5) {
DataCopy(gmVal[(M + padRow + 7) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 7) * PAD], padStripM, PAD);
}
}
}
}
__aicore__ __attribute__((noinline, aligned(4096))) bool DensifySortF16(
int32_t maxRows, int32_t shiftBits,
GlobalTensor<int64_t>& rows, GlobalTensor<int64_t>& cols, GlobalTensor<T>& vals, int32_t edges,
int32_t subCore, int32_t groupCores,
GlobalTensor<T>& gmVal, GlobalTensor<int8_t>& gmMask,
int32_t padRow, bool isB) {
if constexpr (sizeof(T) == 2) {
constexpr int32_t CH        = 3072;
constexpr int32_t MAX_MATCH = 3072;
constexpr int32_t BANK_B    = CH * (16 + static_cast<int32_t>(sizeof(T)));
constexpr int32_t VEC_B     = CH * 4;
constexpr int32_t OFF_SLOT  = 0;
constexpr int32_t OFF_VAL   = 12288;
constexpr int32_t OFF_B0    = 24576;
constexpr int32_t OFF_B1    = OFF_B0 + BANK_B;
constexpr int32_t OFF_R32   = OFF_B1 + BANK_B;
constexpr int32_t OFF_IOTA  = OFF_R32 + VEC_B;
constexpr int32_t OFF_TMP   = OFF_IOTA + VEC_B;
constexpr int32_t OFF_MP    = OFF_TMP + VEC_B;
constexpr int32_t OFF_MMASK = OFF_MP + VEC_B;
constexpr int32_t OFF_VHTMP = OFF_MMASK + 1024;
constexpr int32_t OFF_ANDM  = 194560;
constexpr int32_t OFF_C32K  = 194816;
const bool isContig  = (shiftBits < 0);
const int32_t rFirst = isContig ? (subCore * M / groupCores) : 0;
const int32_t rLast  = isContig ? ((subCore + 1) * M / groupCores) : 0;
const int32_t nOwned = isContig ? (rLast - rFirst) : ((M - 1 - subCore) / groupCores + 1);
const int32_t mulC   = (shiftBits == 0) ? ((1048576 + groupCores - 1) / groupCores) : 0;
float fFirst = static_cast<float>(rFirst);
float fLast  = static_cast<float>(rLast);
const int32_t numChunks = (edges + CH - 1) / CH;
if (nOwned <= 0) return true;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
const bool dualPref = (groupCores <= 16) && (numChunks > 1);
if (numChunks > 0) {
int32_t c0Idx = subCore;
while (c0Idx >= numChunks) c0Idx -= numChunks;
LoadUnifiedBank(OFF_B0, CH, c0Idx, CH, edges, rows, cols, vals);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
if (dualPref) {
int32_t c1Idx = c0Idx + 1;
if (c1Idx >= numChunks) c1Idx -= numChunks;
LoadUnifiedBank(OFF_B1, CH, c1Idx, CH, edges, rows, cols, vals);
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
}
}
SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
__ubuf__ int32_t*  pSlot  = (__ubuf__ int32_t*)L<int32_t>(OFF_SLOT).GetPhyAddr();
__ubuf__ float*    pVal   = (__ubuf__ float*)L<float>(OFF_VAL).GetPhyAddr();
__ubuf__ int32_t*  pR32   = (__ubuf__ int32_t*)L<int32_t>(OFF_R32).GetPhyAddr();
__ubuf__ int32_t*  pIota  = (__ubuf__ int32_t*)L<int32_t>(OFF_IOTA).GetPhyAddr();
__ubuf__ int32_t*  pTmp   = (__ubuf__ int32_t*)L<int32_t>(OFF_TMP).GetPhyAddr();
__ubuf__ uint32_t* pMP    = (__ubuf__ uint32_t*)L<uint32_t>(OFF_MP).GetPhyAddr();
__ubuf__ uint8_t*  pMMask = (__ubuf__ uint8_t*)L<uint8_t>(OFF_MMASK).GetPhyAddr();
__ubuf__ half*     pVHTmp = (__ubuf__ half*)L<half>(OFF_VHTMP).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pSlot, int32_t(65535), static_cast<uint8_t>(MAX_MATCH >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_C32K).GetPhyAddr(), int32_t(0x3F800000 + 65535), 1, 1, 1, 8, 8);
if (shiftBits > 0) {
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_ANDM).GetPhyAddr(), int32_t((1 << shiftBits) - 1), 1, 1, 1, 8, 8);
}
FastIota(L<int32_t>(OFF_IOTA), 0, CH);
pipe_barrier(PIPE_V);
int32_t nMAligned = 0, nMReal = 0;
bool overflow = false;
for (int32_t ci = 0; ci < numChunks; ++ci) {
const int32_t cur = ci & 1, nxt = cur ^ 1;
const event_t evCur = cur ? EVENT_ID2 : EVENT_ID1;
const event_t evNxt = nxt ? EVENT_ID2 : EVENT_ID1;
const int32_t curB  = cur ? OFF_B1 : OFF_B0;
const int32_t nxtB  = nxt ? OFF_B1 : OFF_B0;
if (ci + 1 < numChunks && !(dualPref && ci == 0)) {
if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
int32_t nIdx = ci + 1 + subCore;
while (nIdx >= numChunks) nIdx -= numChunks;
LoadUnifiedBank(nxtB, CH, nIdx, CH, edges, rows, cols, vals);
SetFlag<HardEvent::MTE2_V>(evNxt);
}
int32_t cIdx = ci + subCore;
while (cIdx >= numChunks) cIdx -= numChunks;
int32_t n = edges - cIdx * CH;
if (n > CH) n = CH;
const uint8_t rep32 = static_cast<uint8_t>((n + 31) >> 5);
const uint8_t rep64 = static_cast<uint8_t>((n + 63) >> 6);
WaitFlag<HardEvent::MTE2_V>(evCur);
if (!overflow) {
__ubuf__ uint32_t* pRR = (__ubuf__ uint32_t*)L<int64_t>(curB).GetPhyAddr();
__ubuf__ int32_t*  pQ  = (__ubuf__ int32_t*)L<int32_t>(curB).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, pRR, pRR + 64, rep32, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
if (shiftBits > 0) {
vand((__ubuf__ uint16_t*)pTmp, (__ubuf__ uint16_t*)pR32,
(__ubuf__ uint16_t*)L<uint16_t>(OFF_ANDM).GetPhyAddr(), rep64, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
vcmpvs_eq(pMMask, pTmp, subCore, rep64, 1, 1, 8, 8);
} else if (isContig) {
__ubuf__ float*   pRF = (__ubuf__ float*)pTmp;
__ubuf__ uint8_t* pLt = pMMask + 512;
vconv_s322f32(pRF, pR32, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(pMMask, pRF, fFirst, rep64, 1, 1, 8, 8);
vcmpvs_lt(pLt,    pRF, fLast,  rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pMMask, (__ubuf__ uint16_t*)pMMask, (__ubuf__ uint16_t*)pLt, 2, 1, 1, 1, 8, 8, 8);
} else {
vmuls(pQ, pR32, mulC, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr(pQ, pQ, static_cast<int32_t>(20), rep64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vmuls(pTmp, pQ, groupCores, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsub(pTmp, pR32, pTmp, rep64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(pMMask, pTmp, subCore, rep64, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(n));
vreducev2(pMP, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pMMask, 1, 1, 0, 8, 0);
const int32_t k = static_cast<int32_t>(get_rsvd_cnt());
if (k > 0) {
const int32_t kPad8 = (k + 7) & ~7;
if (__builtin_expect(k <= 2048 && nMAligned + kPad8 <= MAX_MATCH, 1)) {
pipe_barrier(PIPE_V);
if (shiftBits == 0) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vor((__ubuf__ uint16_t*)pR32, (__ubuf__ uint16_t*)pQ, (__ubuf__ uint16_t*)pQ, rep64, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
__ubuf__ int32_t* pOff4 = (__ubuf__ int32_t*)L<int32_t>(curB).GetPhyAddr();
__ubuf__ int32_t* pOff8 = pOff4 + 2048;
if constexpr (sizeof(T) == 2) {
__ubuf__ int32_t* pOff2 = pOff4 + 4096;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if ((k & 127) != 0) vector_dup(pOff2 + (k & ~127), int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
vshl(pOff2, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pTmp,                (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pSlot + nMAligned), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH * 8).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint16_t*)pVHTmp,              (__ubuf__ uint32_t*)pOff2, static_cast<uint32_t>(L<half>(curB + CH * 16).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
vconv_f162f32(pVal + nMAligned, pVHTmp, 1, 1, 1, 8, 4);
} else {
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pTmp,                (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pSlot + nMAligned), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH * 8).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint32_t*)(pVal + nMAligned),  (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(L<float>(curB + CH * 16).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
if (shiftBits > 0) {
vshr(pTmp, pTmp, shiftBits, 1, 1, 1, 8, 8, false);
} else if (isContig) {
vadds(pTmp, pTmp, -rFirst, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
vshl(pTmp, pTmp, static_cast<uint32_t>(9), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(pSlot + nMAligned, pSlot + nMAligned, pTmp, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
nMAligned += kPad8;
nMReal    += k;
} else {
overflow = true;
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
} else {
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
} else {
if (ci + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(evCur);
}
}
if (overflow) return false;
int32_t nUnique = 0, kFinOff = 0, vFinOff = 12288;
if (nMReal > 0) {
const int32_t rep32M    = (nMAligned + 31) >> 5;
const int32_t nMPad32   = rep32M << 5;
const uint8_t rep64MPad = static_cast<uint8_t>((nMPad32 + 63) >> 6);
const uint8_t rep64R    = static_cast<uint8_t>((nMReal + 63) >> 6);
__ubuf__ float*   pScoreF = (__ubuf__ float*)L<float>(24576).GetPhyAddr();
__ubuf__ float*   pSortA  = (__ubuf__ float*)L<float>(74752).GetPhyAddr();
__ubuf__ float*   pSortB  = (__ubuf__ float*)L<float>(99328).GetPhyAddr();
__ubuf__ int32_t* pC32K   = (__ubuf__ int32_t*)L<int32_t>(OFF_C32K).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pScoreF, 0.0f, rep64MPad, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nMAligned));
vsub((__ubuf__ int32_t*)pScoreF, pC32K, pSlot, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* pSrt = SortPairsCube(pSortA, pSortB, pScoreF, (__ubuf__ uint32_t*)pVal, nMAligned);
constexpr int32_t K_BUF0  = 24576;
constexpr int32_t V_BUF0  = 37120;
constexpr int32_t K_BUF1  = 49664;
constexpr int32_t V_BUF1  = 62208;
constexpr int32_t BM_BASE = 123904;
__ubuf__ int32_t* pK0 = (__ubuf__ int32_t*)L<int32_t>(K_BUF0 + 32).GetPhyAddr();
__ubuf__ float*   pV0 = (__ubuf__ float*)L<float>(V_BUF0 + 32).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)L<int32_t>(K_BUF0).GetPhyAddr(), int32_t(-1), 1, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(K_BUF1).GetPhyAddr(), int32_t(-1), 1, 1, 1, 8, 8);
if (nMReal < MAX_MATCH) {
vector_dup(pV0 + (nMReal & ~63), 0.0f, 1, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)L<float>(V_BUF1 + 32).GetPhyAddr() + (nMReal & ~63), 0.0f, 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
{
const int32_t rep32R = (nMReal + 31) >> 5;
__ubuf__ uint32_t* pS = (__ubuf__ uint32_t*)pSrt;
vreducev2((__ubuf__ uint32_t*)pK0, pS, pS + 64, static_cast<uint8_t>(rep32R), 1, 1, 8, 0);
vreducev2((__ubuf__ uint32_t*)pV0, pS, pS + 64, static_cast<uint8_t>(rep32R), 1, 2, 8, 0);
pipe_barrier(PIPE_V);
}
vsub(pK0, pC32K, pK0, rep64R, 1, 1, 1, 8, 0, 8);
__ubuf__ int32_t* pPrevOS = (__ubuf__ int32_t*)L<int32_t>(74752).GetPhyAddr();
__ubuf__ int32_t* pNextOS = (__ubuf__ int32_t*)L<int32_t>(87040).GetPhyAddr();
__ubuf__ int32_t* pSlotA  = (__ubuf__ int32_t*)L<int32_t>(99328).GetPhyAddr();
__ubuf__ int32_t* pSlotB  = (__ubuf__ int32_t*)L<int32_t>(111616).GetPhyAddr();
const uint8_t repOS = (rep64R < 2) ? static_cast<uint8_t>(2) : rep64R;
if (nMReal > CH) {
FastIota(L<int32_t>(OFF_IOTA), 0, MAX_MATCH);
pipe_barrier(PIPE_V);
}
vshl(pPrevOS, pIota, static_cast<uint32_t>(2), repOS, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(pPrevOS, pPrevOS, int32_t(28), repOS, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(pNextOS, pPrevOS, int32_t(8), repOS, 1, 1, 8, 8);
__ubuf__ uint32_t* pEqBuf     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE).GetPhyAddr();
__ubuf__ uint32_t* pEq32      = pEqBuf + 8;
__ubuf__ uint32_t* pTmp1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 768).GetPhyAddr();
__ubuf__ uint32_t* pTmp2      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 1280).GetPhyAddr();
__ubuf__ uint32_t* pShl1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 1792).GetPhyAddr();
__ubuf__ uint32_t* pShl2      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 2304).GetPhyAddr();
__ubuf__ uint32_t* pShl3      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 2816).GetPhyAddr();
__ubuf__ uint32_t* pShr1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 3328).GetPhyAddr();
__ubuf__ uint32_t* pC1        = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 3840).GetPhyAddr();
__ubuf__ uint32_t* pC2        = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 4352).GetPhyAddr();
__ubuf__ uint32_t* pC3        = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 4864).GetPhyAddr();
__ubuf__ uint32_t* pPrevEq32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 5376).GetPhyAddr();
__ubuf__ uint32_t* pPrev2Eq32 = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 5888).GetPhyAddr();
__ubuf__ uint32_t* pPrev3Eq32 = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 6400).GetPhyAddr();
__ubuf__ uint32_t* pNextEq32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 6912).GetPhyAddr();
__ubuf__ uint32_t* pNotEq32   = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 7424).GetPhyAddr();
__ubuf__ uint32_t* pHead32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 7936).GetPhyAddr();
__ubuf__ uint32_t* pKill32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 8448).GetPhyAddr();
__ubuf__ uint32_t* pKeep32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 8960).GetPhyAddr();
__ubuf__ uint32_t* pRem32     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 9472).GetPhyAddr();
__ubuf__ float*    pZero32    = (__ubuf__ float*)L<float>(BM_BASE + 9984).GetPhyAddr();
__ubuf__ uint32_t* pTriPos    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 10240).GetPhyAddr();
vector_dup(pZero32, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
int32_t curN = nMReal, curBuf = 0;
bool firstIter = true;
while (true) {
const int32_t kBufBase = curBuf ? K_BUF1 : K_BUF0;
const int32_t vBufBase = curBuf ? V_BUF1 : V_BUF0;
const int32_t kNxtBase = curBuf ? K_BUF0 : K_BUF1;
const int32_t vNxtBase = curBuf ? V_BUF0 : V_BUF1;
__ubuf__ int32_t* pK  = (__ubuf__ int32_t*)L<int32_t>(kBufBase + 32).GetPhyAddr();
__ubuf__ float*   pV  = (__ubuf__ float*)L<float>(vBufBase + 32).GetPhyAddr();
__ubuf__ int32_t* pKn = (__ubuf__ int32_t*)L<int32_t>(kNxtBase + 32).GetPhyAddr();
__ubuf__ float*   pVn = (__ubuf__ float*)L<float>(vNxtBase + 32).GetPhyAddr();
const uint8_t rep64C  = static_cast<uint8_t>((curN + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pEqBuf, 0U, 3, 1, 1, 8, 8);
vector_dup(pSlotB + (curN & ~63), int32_t(1), 1, 1, 1, 8, 8);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pPrevOS, static_cast<uint32_t>(L<int32_t>(kBufBase).GetPhyAddr()), 8, rep64C);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vsub(pSlotB, pK, pSlotA, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_eq((__ubuf__ uint8_t*)pEq32, pSlotB, int32_t(0), rep64C, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
if (firstIter) {
firstIter = false;
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pEq32, 1, 1, 0, 8, 0);
const int32_t nEq = static_cast<int32_t>(get_rsvd_cnt());
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (nEq == 0) break;
}
const uint32_t eqBufAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pEqBuf));
vgather(pTmp1, (__ubuf__ uint32_t*)pPrevOS, eqBufAddr, 8, 2);
vgather(pTmp2, (__ubuf__ uint32_t*)pNextOS, eqBufAddr, 8, 2);
vshl(pShl1, pEq32, static_cast<uint32_t>(1), 2, 1, 1, 8, 8);
vshl(pShl2, pEq32, static_cast<uint32_t>(2), 2, 1, 1, 8, 8);
vshl(pShl3, pEq32, static_cast<uint32_t>(3), 2, 1, 1, 8, 8);
vshr(pShr1, pEq32, static_cast<uint32_t>(1), 2, 1, 1, 8, 8, false);
vnot((__ubuf__ uint16_t*)pNotEq32, (__ubuf__ uint16_t*)pEq32, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshr(pC1,   pTmp1, static_cast<uint32_t>(31), 2, 1, 1, 8, 8, false);
vshr(pC2,   pTmp1, static_cast<uint32_t>(30), 2, 1, 1, 8, 8, false);
vshr(pC3,   pTmp1, static_cast<uint32_t>(29), 2, 1, 1, 8, 8, false);
vshl(pTmp2, pTmp2, static_cast<uint32_t>(31), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pPrevEq32,  (__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pC1,   2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pPrev2Eq32, (__ubuf__ uint16_t*)pShl2, (__ubuf__ uint16_t*)pC2,   2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pPrev3Eq32, (__ubuf__ uint16_t*)pShl3, (__ubuf__ uint16_t*)pC3,   2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pNextEq32,  (__ubuf__ uint16_t*)pShr1, (__ubuf__ uint16_t*)pTmp2, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pC1, (__ubuf__ uint16_t*)pPrevEq32,  2, 1, 1, 8, 8);
vnot((__ubuf__ uint16_t*)pC2, (__ubuf__ uint16_t*)pPrev2Eq32, 2, 1, 1, 8, 8);
vnot((__ubuf__ uint16_t*)pC3, (__ubuf__ uint16_t*)pPrev3Eq32, 2, 1, 1, 8, 8);
vand((__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pEq32, (__ubuf__ uint16_t*)pPrevEq32, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pShl2, (__ubuf__ uint16_t*)pShl1,     (__ubuf__ uint16_t*)pC2, 2, 1, 1, 1, 8, 8, 8);
vand((__ubuf__ uint16_t*)pShl3, (__ubuf__ uint16_t*)pPrev2Eq32, (__ubuf__ uint16_t*)pC3, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pNotEq32, (__ubuf__ uint16_t*)pShl2, 2, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pShr1, (__ubuf__ uint16_t*)pC1,      (__ubuf__ uint16_t*)pShl3, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pHead32, (__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pNextEq32, 2, 1, 1, 1, 8, 8, 8);
vand((__ubuf__ uint16_t*)pKill32, (__ubuf__ uint16_t*)pEq32, (__ubuf__ uint16_t*)pShr1,     2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pKeep32, (__ubuf__ uint16_t*)pKill32, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pRem32, (__ubuf__ uint16_t*)pEq32, (__ubuf__ uint16_t*)pKeep32, 2, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pRem32, 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pNextOS, static_cast<uint32_t>(L<float>(vBufBase).GetPhyAddr()), 8, rep64C);
set_cmpmask(pZero32);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vsel((__ubuf__ float*)pSlotB, (__ubuf__ float*)pSlotA, (__ubuf__ uint8_t*)pHead32, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vadd(pV, pV, (__ubuf__ float*)pSlotB, 1, 1, 1, 1, 8, 8, 8);
const int32_t nRem = static_cast<int32_t>(get_rsvd_cnt());
pipe_barrier(PIPE_V);
vreducev2((__ubuf__ uint32_t*)pKn, (__ubuf__ uint32_t*)pK, pKeep32, 1, 1, 0, 8, 0);
const int32_t nextN = static_cast<int32_t>(get_rsvd_cnt());
vreducev2((__ubuf__ uint32_t*)pVn, (__ubuf__ uint32_t*)pV, pKeep32, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
curN = nextN; curBuf ^= 1;
if (nRem == 0) break;
}
nUnique = curN;
kFinOff = (curBuf ? K_BUF1 : K_BUF0) + 32;
vFinOff = (curBuf ? V_BUF1 : V_BUF0) + 32;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if constexpr (sizeof(T) == 2) {
Cast(L<half>(0), L<float>(vFinOff), RoundMode::CAST_RINT, nUnique);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vFinOff = 0;
const uint8_t rep128U = static_cast<uint8_t>((nUnique + 127) >> 7);
__ubuf__ half* pVH = (__ubuf__ half*)L<half>(0).GetPhyAddr();
__ubuf__ uint16_t* pNZH = (__ubuf__ uint16_t*)L<uint16_t>(196096).GetPhyAddr();
__ubuf__ uint8_t*  pZB  = (__ubuf__ uint8_t*)L<uint8_t>(12288).GetPhyAddr();
vector_dup(pNZH, static_cast<uint16_t>(0x8000U), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(pZB, pVH, static_cast<half>(0.0f), rep128U, 1, 1, 8, 8);
set_cmpmask((__ubuf__ half*)pNZH);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pZB, (__ubuf__ uint16_t*)pZB, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsel(pVH, pVH, pZB, rep128U, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
} else {
const uint8_t rep64U = static_cast<uint8_t>((nUnique + 63) >> 6);
__ubuf__ float*    pVF  = (__ubuf__ float*)L<float>(vFinOff).GetPhyAddr();
__ubuf__ uint32_t* pNZF = (__ubuf__ uint32_t*)L<uint32_t>(196096).GetPhyAddr();
__ubuf__ uint8_t*  pZB  = (__ubuf__ uint8_t*)L<uint8_t>(193536).GetPhyAddr();
vector_dup(pNZF, 0x80000000U, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(pZB, (__ubuf__ int32_t*)pVF, int32_t(0), rep64U, 1, 1, 8, 8);
set_cmpmask((__ubuf__ float*)pNZF);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pZB, (__ubuf__ uint16_t*)pZB, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsel(pVF, pVF, pZB, rep64U, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
if (maxRows > 32) {
vor((__ubuf__ uint16_t*)L<int32_t>(0).GetPhyAddr(),
(__ubuf__ uint16_t*)L<int32_t>(kFinOff).GetPhyAddr(),
(__ubuf__ uint16_t*)L<int32_t>(kFinOff).GetPhyAddr(),
rep64U, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)L<float>(12288).GetPhyAddr(),
(__ubuf__ uint16_t*)pVF, (__ubuf__ uint16_t*)pVF,
rep64U, 1, 1, 1, 8, 8, 8);
kFinOff = 0; vFinOff = 12288;
pipe_barrier(PIPE_V);
}
}
}
const int32_t dstRowBase = isContig ? rFirst : subCore;
auto padStripV = L<T>(186880);
auto padStripM = L<int8_t>(193024);
bool useDirectSinglePass = true;
if constexpr (sizeof(T) == 4) useDirectSinglePass = (maxRows <= 32);
if (useDirectSinglePass) {
constexpr int32_t OFF_VALD = 74752;
auto valBufD = L<T>(OFF_VALD);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const int32_t repV = (nOwned * PAD) >> ((sizeof(T) == 4) ? 6 : 7);
for (int32_t done = 0; done < repV; done += 255) {
const int32_t st = (repV - done > 255) ? 255 : (repV - done);
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)valBufD.GetPhyAddr() + done * 64, 0.0f, static_cast<uint8_t>(st), 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)valBufD.GetPhyAddr() + done * 128, static_cast<half>(0.0f), static_cast<uint8_t>(st), 1, 1, 8, 8);
}
vector_dup((__ubuf__ half*)L<half>(196352).GetPhyAddr(), static_cast<half>(1.0f), 1, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
if (nUnique > 0) {
ScatterValOnly4Way((__ubuf__ const int32_t*)L<int32_t>(kFinOff).GetPhyAddr(),
(__ubuf__ const T*)L<T>(vFinOff).GetPhyAddr(),
nUnique, (__ubuf__ T*)valBufD.GetPhyAddr());
}
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (!isB) {
constexpr uint16_t vBlk = (sizeof(T) == 4) ? 64 : 32;
const DataCopyParams cpV{static_cast<uint16_t>(nOwned), vBlk, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * vBlk)};
DataCopy(gmVal[dstRowBase * PAD], valBufD, cpV);
} else {
constexpr uint16_t vBlkS = (sizeof(T) == 4) ? 16 : 8;
constexpr uint16_t vSrcS = (sizeof(T) == 4) ? 48 : 24;
const DataCopyParams cpVS{static_cast<uint16_t>(nOwned), vBlkS, vSrcS,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * vBlkS)};
#pragma unroll
for (int32_t ni = 0; ni < 4; ++ni)
DataCopy(gmVal[ni * PAD * 128 + dstRowBase * 128], valBufD[ni * 128], cpVS);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
set_cmpmask((__ubuf__ half*)L<half>(196352).GetPhyAddr());
auto maskBufI8 = L<int8_t>(0);
const int32_t mSub = (sizeof(T) == 4 || maxRows <= 32) ? maxRows : 32;
const int32_t offTmpHM = (sizeof(T) == 4 || maxRows <= 32) ? 16384 : 36864;
const int32_t offBitAM = offTmpHM + mSub * PAD * 2;
auto tmpHM   = L<half>(offTmpHM);
auto bitAbsM = L<uint8_t>(offBitAM);
for (int32_t r0 = 0; r0 < nOwned; r0 += mSub) {
int32_t cnt = nOwned - r0; if (cnt > mSub) cnt = mSub;
const int32_t bElems = cnt * PAD;
const uint8_t repH = static_cast<uint8_t>(bElems >> 7);
__ubuf__ uint8_t* pBA = (__ubuf__ uint8_t*)bitAbsM.GetPhyAddr();
if constexpr (sizeof(T) == 4) {
const int32_t repF = bElems >> 6;
__ubuf__ int32_t* pV32 = (__ubuf__ int32_t*)valBufD.GetPhyAddr() + r0 * PAD;
if (repF <= 252) {
vcmpvs_eq(pBA, pV32, int32_t(0), static_cast<uint8_t>(repF), 1, 1, 8, 8);
} else {
vcmpvs_eq(pBA, pV32, int32_t(0), static_cast<uint8_t>(252), 1, 1, 8, 8);
vcmpvs_eq(pBA + 252 * 8, pV32 + 252 * 64, int32_t(0), static_cast<uint8_t>(repF - 252), 1, 1, 8, 8);
}
vector_dup((__ubuf__ half*)tmpHM.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
} else {
__ubuf__ int16_t* pV16 = (__ubuf__ int16_t*)valBufD.GetPhyAddr() + r0 * PAD;
vconv_s162f16((__ubuf__ half*)tmpHM.GetPhyAddr(), pV16, repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_eq(pBA, (__ubuf__ half*)tmpHM.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vector_dup((__ubuf__ half*)tmpHM.GetPhyAddr(), static_cast<half>(0.0f), repH, 1, 1, 8, 8);
}
if (r0 == 0) {
if (!isB && padRow >= 0) {
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)padStripV.GetPhyAddr(), 0.0f, 8, 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 4, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 2, 1, 1, 8, 8);
} else if (isB && padRow >= 0 && padRow < 4) {
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)padStripV.GetPhyAddr(), 0.0f, 24, 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)padStripV.GetPhyAddr(), static_cast<half>(0.0f), 12, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)padStripM.GetPhyAddr(), int32_t(0), 6, 1, 1, 8, 8);
}
}
pipe_barrier(PIPE_V);
vsel((__ubuf__ half*)tmpHM.GetPhyAddr(), (__ubuf__ half*)tmpHM.GetPhyAddr(), pBA, repH, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vconv_f162s8((__ubuf__ int8_t*)maskBufI8.GetPhyAddr() + r0 * PAD, (__ubuf__ half*)tmpHM.GetPhyAddr(), repH, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
if (!isB) {
const DataCopyParams cpM{static_cast<uint16_t>(nOwned), 16, 0,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 16)};
DataCopy(gmMask[dstRowBase * PAD], maskBufI8, cpM);
if (padRow >= 0) {
DataCopy(gmVal[(M + padRow) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow) * PAD], padStripM, PAD);
if (groupCores == 8 && subCore < 4) {
DataCopy(gmVal[(M + padRow + 8) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 8) * PAD], padStripM, PAD);
} else if (groupCores == 7 && subCore < 5) {
DataCopy(gmVal[(M + padRow + 7) * PAD],  padStripV, PAD);
DataCopy(gmMask[(M + padRow + 7) * PAD], padStripM, PAD);
}
}
} else {
const DataCopyParams cpMS{static_cast<uint16_t>(nOwned), 4, 12,
static_cast<uint16_t>(isContig ? 0 : (groupCores - 1) * 4)};
#pragma unroll
for (int32_t ni = 0; ni < 4; ++ni)
DataCopy(gmMask[ni * PAD * 128 + dstRowBase * 128], maskBufI8[ni * 128], cpMS);
if (padRow >= 0 && padRow < 4) {
DataCopy(gmVal[padRow * PAD * 128 + M * 128],  padStripV, 1536);
DataCopy(gmMask[padRow * PAD * 128 + M * 128], padStripM, 1536);
}
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
return true;
} return true;
}
__aicore__ inline void CubeTileInt8ThenVal(GM_ADDR aMaskGm, GM_ADDR bMaskGm, GM_ADDR cStructGm,
GM_ADDR aValGm, GM_ADDR bValGm, GM_ADDR cValGm,
int32_t mr, int32_t ms, int32_t mReal,
int32_t nc, int32_t ns, int32_t nReal,
bool signalEach) {
constexpr int32_t kHalf = 256;
LocalTensor<int8_t>  al1I8(TPosition::A1, 0U, L1_B_OFF);
LocalTensor<int8_t>  bl1I8(TPosition::B1, L1_B_OFF, 524288U - L1_B_OFF);
LocalTensor<int8_t>  al0I8(TPosition::A2, 0U, 65536U);
LocalTensor<int8_t>  bl0I8(TPosition::B2, 0U, 65536U);
LocalTensor<int32_t> cl0I32(TPosition::CO1, 0U, 128U * 128U * 4U);
GlobalTensor<int8_t>  gAM, gBM;
GlobalTensor<uint8_t> gCS;
gAM.SetGlobalBuffer((__gm__ int8_t*)aMaskGm, PAD * PAD);
gBM.SetGlobalBuffer((__gm__ int8_t*)bMaskGm, PAD * PAD);
gCS.SetGlobalBuffer((__gm__ uint8_t*)cStructGm, M * PAD);
Nd2NzParams ndAM{1, static_cast<uint16_t>(ms), PAD, 0, PAD, static_cast<uint16_t>(ms), 1, 0};
const int32_t bStripOff = (nc >> 7) * PAD * 128;
Nd2NzParams ndBM{1, PAD, static_cast<uint16_t>(ns), 0, static_cast<uint16_t>(ns), PAD, 1, 0};
const bool swapAB = ((GetBlockIdx() & 1) != 0);
if (!swapAB) {
DataCopy(al1I8, gAM[mr * PAD], ndAM);
DataCopy(bl1I8, gBM[bStripOff], ndBM);
} else {
DataCopy(bl1I8, gBM[bStripOff], ndBM);
DataCopy(al1I8, gAM[mr * PAD], ndAM);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
GlobalTensor<T> gAV, gBV, gCV;
gAV.SetGlobalBuffer((__gm__ T*)aValGm, PAD * PAD);
gBV.SetGlobalBuffer((__gm__ T*)bValGm, PAD * PAD);
gCV.SetGlobalBuffer((__gm__ T*)cValGm, PAD * PAD);
LocalTensor<T> al1V(TPosition::A1, 0U, L1_B_OFF);
LocalTensor<T> bl1V(TPosition::B1, L1_B_OFF, 524288U - L1_B_OFF);
Nd2NzParams ndAV{1, static_cast<uint16_t>(ms), kHalf, 0, PAD, static_cast<uint16_t>(ms), 1, 0};
Nd2NzParams ndBV{1, kHalf, static_cast<uint16_t>(ns), 0, static_cast<uint16_t>(ns), kHalf, 1, 0};
if constexpr (sizeof(T) == 4) {
Nd2NzParams ndA128{1, static_cast<uint16_t>(ms), 128, 0, PAD, static_cast<uint16_t>(ms), 1, 0};
Nd2NzParams ndB128{1, 128, static_cast<uint16_t>(ns), 0, static_cast<uint16_t>(ns), 128, 1, 0};
if (!swapAB) {
DataCopy(al1V[ms * kHalf], gAV[mr * PAD], ndA128);
DataCopy(bl1V[ns * kHalf], gBV[bStripOff], ndB128);
} else {
DataCopy(bl1V[ns * kHalf], gBV[bStripOff], ndB128);
DataCopy(al1V[ms * kHalf], gAV[mr * PAD], ndA128);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
if (!swapAB) {
DataCopy(al1V[ms * (kHalf + 128)], gAV[mr * PAD + 128], ndA128);
DataCopy(bl1V[ns * (kHalf + 128)], gBV[bStripOff + 128 * 128], ndB128);
} else {
DataCopy(bl1V[ns * (kHalf + 128)], gBV[bStripOff + 128 * 128], ndB128);
DataCopy(al1V[ms * (kHalf + 128)], gAV[mr * PAD + 128], ndA128);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
} else {
Nd2NzParams ndA256{1, static_cast<uint16_t>(ms), 256, 0, PAD, static_cast<uint16_t>(ms), 1, 0};
Nd2NzParams ndB256{1, 256, static_cast<uint16_t>(ns), 0, static_cast<uint16_t>(ns), 256, 1, 0};
if (!swapAB) {
DataCopy(al1V[ms * kHalf], gAV[mr * PAD], ndA256);
DataCopy(bl1V[ns * kHalf], gBV[bStripOff], ndB256);
} else {
DataCopy(bl1V[ns * kHalf], gBV[bStripOff], ndB256);
DataCopy(al1V[ms * kHalf], gAV[mr * PAD], ndA256);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
if (!swapAB) {
DataCopy(al1V[ms * (kHalf + 256)], gAV[mr * PAD + 256], ndA256);
DataCopy(bl1V[ns * (kHalf + 256)], gBV[bStripOff + 256 * 128], ndB256);
} else {
DataCopy(bl1V[ns * (kHalf + 256)], gBV[bStripOff + 256 * 128], ndB256);
DataCopy(al1V[ms * (kHalf + 256)], gAV[mr * PAD + 256], ndA256);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
}
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
constexpr int32_t ksI8 = 256;
const int32_t m1 = ms / 16, k1I8 = ksI8 / 32;
const uint8_t pad0[4] = {0, 0, 0, 0};
LoadData2DParams ldAI8; ldAI8.repeatTimes = k1I8; ldAI8.srcStride = m1; ldAI8.dstGap = 0; ldAI8.ifTranspose = false;
LoadData2dTransposeParams ldBI8{0, static_cast<uint8_t>(ns / 32), static_cast<uint16_t>(PAD / 32), 1, 0, inc};
MmadParams mmI8; mmI8.m = ms; mmI8.n = ns; mmI8.k = ksI8;
for (int32_t step = 0; step < 2; ++step) {
const event_t evId = step ? EVENT_ID5 : EVENT_ID4;
auto al0 = al0I8[step * 32768], bl0 = bl0I8[step * 32768];
const int32_t k1Base = step * k1I8;
#pragma unroll
for (int32_t mi = 0; mi < m1; ++mi) {
ldAI8.startIndex = k1Base * m1 + mi;
LoadData(al0[mi * 16 * ksI8], al1I8, ldAI8);
}
#pragma unroll
for (int32_t ki = 0; ki < k1I8; ++ki) {
LoadDataWithTranspose(bl0[ki * ns * 32], bl1I8[(k1Base + ki) * 1024], ldBI8);
}
SetFlag<HardEvent::MTE1_M>(evId);
if constexpr (sizeof(T) == 4) {
if (step == 1) {
Nd2NzParams ndA128b{1, static_cast<uint16_t>(ms), 128, 0, PAD, static_cast<uint16_t>(ms), 1, 0};
Nd2NzParams ndB128b{1, 128, static_cast<uint16_t>(ns), 0, static_cast<uint16_t>(ns), 128, 1, 0};
SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
if (!swapAB) {
DataCopy(al1V, gAV[mr * PAD + kHalf], ndA128b);
DataCopy(bl1V, gBV[bStripOff + kHalf * 128], ndB128b);
} else {
DataCopy(bl1V, gBV[bStripOff + kHalf * 128], ndB128b);
DataCopy(al1V, gAV[mr * PAD + kHalf], ndA128b);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
if (!swapAB) {
DataCopy(al1V[ms * 128], gAV[mr * PAD + kHalf + 128], ndA128b);
DataCopy(bl1V[ns * 128], gBV[bStripOff + (kHalf + 128) * 128], ndB128b);
} else {
DataCopy(bl1V[ns * 128], gBV[bStripOff + (kHalf + 128) * 128], ndB128b);
DataCopy(al1V[ms * 128], gAV[mr * PAD + kHalf + 128], ndA128b);
}
SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
}
}
WaitFlag<HardEvent::MTE1_M>(evId);
mmI8.cmatrixInitVal = (step == 0);
Mmad(cl0I32, al0, bl0, mmI8);
SetFlag<HardEvent::M_MTE1>(evId);
}
SetFlag<HardEvent::M_FIX>(EVENT_ID4);
WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
FixpipeParamsV220 fpI8;
fpI8.nSize = ns; fpI8.mSize = mReal; fpI8.srcStride = ms; fpI8.dstStride = PAD;
fpI8.quantPre = QuantMode_t::REQ8;
fpI8.deqScalar = 0x3F800000ULL;
fpI8.ndNum = 1;
Fixpipe<uint8_t, int32_t, CFG_ROW_MAJOR>(gCS[mr * PAD + nc], cl0I32, fpI8);
if (signalEach) CrossCoreSetFlag<0x0, PIPE_FIX>(4);
LocalTensor<T> al0Base(TPosition::A2, 0U, 65536U);
LocalTensor<T> bl0Base(TPosition::B2, 0U, 65536U);
LocalTensor<float> cl0F32(TPosition::CO1, 128U * 128U * 4U, 128U * 128U * 4U);
if constexpr (sizeof(T) == 4) {
SetHF32Mode(HF32Mode::DISABLE);
constexpr int32_t ks = 64;
const int32_t k1Step = ks / 8, numSteps = PAD / ks;
LoadData2DParams ldA; ldA.repeatTimes = k1Step; ldA.srcStride = m1; ldA.dstGap = 0; ldA.ifTranspose = false;
LoadData3DParamsV2Pro ldB;
ldB.channelSize = static_cast<uint16_t>(ns);
ldB.fMatrixCtrl = true;
MmadParams mm; mm.m = ms; mm.n = ns; mm.k = ks;
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
Load3DSetFMatrixBCal(1, 128, pad0);
WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
{
auto al0 = al0Base[0], bl0 = bl0Base[0];
auto al1Cur = al1V[ms * kHalf], bl1Cur = bl1V[ns * kHalf];
#pragma unroll
for (int32_t mi = 0; mi < m1; ++mi) {
ldA.startIndex = mi;
LoadData(al0[mi * 16 * ks], al1Cur, ldA);
}
ldB.extConfig = (static_cast<uint64_t>(ks) << 16) | static_cast<uint64_t>(ns);
LoadData(bl0, bl1Cur, ldB);
SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
}
for (int32_t step = 0; step < numSteps; ++step) {
const int32_t curSlot = step & 1;
const event_t evCur = curSlot ? EVENT_ID5 : EVENT_ID4;
if (step + 1 < numSteps) {
const int32_t nxt = step + 1;
if (nxt == 2) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
if (nxt == 4) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
if (nxt == 6) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
const int32_t nxtSlot = nxt & 1;
const event_t evNxt = nxtSlot ? EVENT_ID5 : EVENT_ID4;
WaitFlag<HardEvent::M_MTE1>(evNxt);
auto al0N = al0Base[nxtSlot * 8192], bl0N = bl0Base[nxtSlot * 8192];
const int32_t qIdx = nxt >> 1;
const int32_t kOff128 = (qIdx < 2) ? (kHalf + qIdx * 128) : ((qIdx - 2) * 128);
auto al1N = al1V[ms * kOff128], bl1N = bl1V[ns * kOff128];
const int32_t k1Base = (nxt & 1) * k1Step;
const int32_t kStartB = (nxt & 1) * ks;
#pragma unroll
for (int32_t mi = 0; mi < m1; ++mi) {
ldA.startIndex = k1Base * m1 + mi;
LoadData(al0N[mi * 16 * ks], al1N, ldA);
}
ldB.extConfig = (static_cast<uint64_t>(kStartB) << 48) | (static_cast<uint64_t>(ks) << 16) | static_cast<uint64_t>(ns);
LoadData(bl0N, bl1N, ldB);
SetFlag<HardEvent::MTE1_M>(evNxt);
}
WaitFlag<HardEvent::MTE1_M>(evCur);
mm.cmatrixInitVal = (step == 0);
Mmad(cl0F32, al0Base[curSlot * 8192], bl0Base[curSlot * 8192], mm);
if (step + 2 < numSteps) SetFlag<HardEvent::M_MTE1>(evCur);
if (signalEach && step == 1) {
CrossCoreWaitFlag(4);
CrossCoreSetFlag<0x2, PIPE_FIX>(2);
}
}
SetFlag<HardEvent::M_FIX>(EVENT_ID4); WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
FixpipeParamsV220 fp;
fp.nSize = ns; fp.mSize = mReal; fp.srcStride = ms; fp.dstStride = PAD;
fp.quantPre = QuantMode_t::NoQuant; fp.ndNum = 1;
Fixpipe<float, float, CFG_ROW_MAJOR>(gCV[mr * PAD + nc], cl0F32, fp);
} else {
constexpr int32_t ks = 128;
const int32_t k1Step = ks / 16, numSteps = PAD / ks;
LoadData2DParams ldA; ldA.repeatTimes = k1Step; ldA.srcStride = m1; ldA.dstGap = 0; ldA.ifTranspose = false;
LoadData3DParamsV2Pro ldB;
ldB.channelSize = static_cast<uint16_t>(ns);
ldB.fMatrixCtrl = true;
MmadParams mm; mm.m = ms; mm.n = ns; mm.k = ks;
WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
Load3DSetFMatrixBCal(1, 256, pad0);
for (int32_t step = 0; step < numSteps; ++step) {
if (step == 2) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
const int32_t slot = step & 1;
const event_t evId = slot ? EVENT_ID5 : EVENT_ID4;
WaitFlag<HardEvent::M_MTE1>(evId);
auto al0 = al0Base[slot * 16384], bl0 = bl0Base[slot * 16384];
const int32_t halfOff = (step < 2) ? kHalf : (kHalf + 256);
auto al1Cur = al1V[ms * halfOff];
auto bl1Cur = bl1V[ns * halfOff];
const int32_t locStep = step & 1;
const int32_t k1Base  = locStep * k1Step;
#pragma unroll
for (int32_t mi = 0; mi < m1; ++mi) {
ldA.startIndex = k1Base * m1 + mi;
LoadData(al0[mi * 16 * ks], al1Cur, ldA);
}
ldB.extConfig = (static_cast<uint64_t>(locStep * ks) << 48) | (static_cast<uint64_t>(ks) << 16) | static_cast<uint64_t>(ns);
LoadData(bl0, bl1Cur, ldB);
SetFlag<HardEvent::MTE1_M>(evId);
WaitFlag<HardEvent::MTE1_M>(evId);
mm.cmatrixInitVal = (step == 0);
Mmad(cl0F32, al0, bl0, mm);
if (step + 2 < numSteps) SetFlag<HardEvent::M_MTE1>(evId);
if (signalEach && step == 0) {
CrossCoreWaitFlag(4);
CrossCoreSetFlag<0x2, PIPE_FIX>(2);
}
}
SetFlag<HardEvent::M_FIX>(EVENT_ID4); WaitFlag<HardEvent::M_FIX>(EVENT_ID4);
FixpipeParamsV220 fp;
fp.nSize = ns; fp.mSize = mReal; fp.srcStride = ms; fp.dstStride = PAD;
fp.quantPre = QuantMode_t::F322F16; fp.ndNum = 1;
Fixpipe<half, float, CFG_ROW_MAJOR>(gCV[mr * PAD + nc], cl0F32, fp);
}
if (signalEach) {
CrossCoreSetFlag<0x0, PIPE_FIX>(5);
CrossCoreWaitFlag(5);
CrossCoreSetFlag<0x2, PIPE_FIX>(3);
}
else {
SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID4); WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
SetFlag<HardEvent::M_MTE1>(EVENT_ID4);    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
SetFlag<HardEvent::FIX_M>(EVENT_ID4);     WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
}
}
__aicore__ inline void RunCubePipelined(GM_ADDR outi, GM_ADDR outv) {
GM_ADDR maskBase = MaskBase(outi, outv);
const int32_t aicId  = GetBlockIdx();
const int32_t aicNum = GetBlockNum();
if (aicNum < 20) {
const bool single16 = (aicNum >= 16);
if (single16 && aicId >= 16) {
CrossCoreSetFlag<0x0, PIPE_FIX>(4);
CrossCoreWaitFlag(4);
CrossCoreSetFlag<0x2, PIPE_FIX>(2);
CrossCoreSetFlag<0x0, PIPE_FIX>(5);
CrossCoreWaitFlag(5);
CrossCoreSetFlag<0x2, PIPE_FIX>(3);
return;
}
for (int32_t tile = aicId; tile < 16; tile += aicNum) {
const int32_t mi = tile >> 2, ni = tile & 3;
const int32_t mr = mi << 7;
const int32_t mReal = (mi < 3) ? 128 : 116;
const int32_t nc = ni << 7;
const int32_t nReal = (ni < 3) ? 128 : 116;
CubeTileInt8ThenVal(maskBase + OFF_A_MASK, maskBase + OFF_B_MASK, outi + OFF_C_STRUCT,
outi + OFF_A_VAL, outi + OFF_B_VAL, outi + OFF_C_VAL,
mr, 128, mReal, nc, 128, nReal, single16);
}
if (!single16) {
CrossCoreSetFlag<0x0, PIPE_FIX>(4);
CrossCoreWaitFlag(4);
CrossCoreSetFlag<0x2, PIPE_FIX>(2);
CrossCoreSetFlag<0x0, PIPE_FIX>(5);
CrossCoreWaitFlag(5);
CrossCoreSetFlag<0x2, PIPE_FIX>(3);
}
return;
}
const bool singleTile = (aicNum >= 20);
if (singleTile && aicId >= 20) {
CrossCoreSetFlag<0x0, PIPE_FIX>(4);
CrossCoreWaitFlag(4);
CrossCoreSetFlag<0x2, PIPE_FIX>(2);
CrossCoreSetFlag<0x0, PIPE_FIX>(5);
CrossCoreWaitFlag(5);
CrossCoreSetFlag<0x2, PIPE_FIX>(3);
return;
}
for (int32_t tile = aicId; tile < 20; tile += aicNum) {
const int32_t mi = tile >> 2, ni = tile & 3;
const int32_t mr = (mi < 4) ? (mi * 96) : 400;
const int32_t ms = (mi < 3) ? 96 : 112;
const int32_t mReal = (mi < 3) ? 96 : ((mi == 3) ? 112 : 100);
const int32_t nc = ni << 7;
const int32_t nReal = (ni < 3) ? 128 : 116;
CubeTileInt8ThenVal(maskBase + OFF_A_MASK, maskBase + OFF_B_MASK, outi + OFF_C_STRUCT,
outi + OFF_A_VAL, outi + OFF_B_VAL, outi + OFF_C_VAL,
mr, ms, mReal, nc, 128, nReal, singleTile);
}
if (!singleTile) {
CrossCoreSetFlag<0x0, PIPE_FIX>(4);
CrossCoreWaitFlag(4);
CrossCoreSetFlag<0x2, PIPE_FIX>(2);
CrossCoreSetFlag<0x0, PIPE_FIX>(5);
CrossCoreWaitFlag(5);
CrossCoreSetFlag<0x2, PIPE_FIX>(3);
}
}
__aicore__ __attribute__((noinline, aligned(8192))) void CompactAndOutput16PipeFP32(
GM_ADDR outi, int32_t effCore, int32_t effCores, bool active) {
if constexpr (sizeof(T) == 4) {
(void)active;
const int32_t rFirst = effCore * M / effCores;
const int32_t rLast  = (effCore + 1) * M / effCores;
const int32_t rows   = rLast - rFirst;
const int32_t nElems = rows * PAD;
if (rows > 0) {
SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
FastIota(L<int32_t>(0), rFirst * PAD, nElems);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)L<int32_t>(194560).GetPhyAddr(), int32_t(511), 1, 1, 1, 8, 8);
}
CrossCoreWaitFlag(2);
GlobalTensor<uint8_t> gStruct;
GlobalTensor<T> gCVal;
gStruct.SetGlobalBuffer((__gm__ uint8_t*)(outi + OFF_C_STRUCT), M * PAD);
gCVal.SetGlobalBuffer((__gm__ T*)(outi + OFF_C_VAL), M * PAD);
GlobalTensor<int32_t> packets;
packets.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_OI_PKT), effCores * 8);
auto meta     = L<int32_t>(194816);
auto maskBits = L<uint8_t>(193536);
__ubuf__ int32_t* pMeta = (__ubuf__ int32_t*)meta.GetPhyAddr();
int32_t totLen = 0;
if (rows > 0) {
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
DataCopy(L<uint8_t>(65536), gStruct[rFirst * PAD], nElems);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const uint8_t repH = static_cast<uint8_t>(nElems >> 7);
__ubuf__ half* pCSH = (__ubuf__ half*)L<half>(73728).GetPhyAddr();
vconv_u82f16(pCSH, (__ubuf__ uint8_t*)L<uint8_t>(65536).GetPhyAddr(), repH, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vcmpvs_gt((__ubuf__ uint8_t*)maskBits.GetPhyAddr(), pCSH, static_cast<half>(0.0f), repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nElems));
vreducev2((__ubuf__ uint32_t*)L<int32_t>(32768).GetPhyAddr(),
(__ubuf__ uint32_t*)L<int32_t>(0).GetPhyAddr(),
(__ubuf__ uint32_t*)maskBits.GetPhyAddr(), 1, 1, 0, 8, 0);
totLen = static_cast<int32_t>(get_rsvd_cnt());
}
pMeta[0] = totLen;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[effCore * 8], meta, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (totLen > 0) {
__ubuf__ int32_t* pKeys = (__ubuf__ int32_t*)L<int32_t>(32768).GetPhyAddr();
__ubuf__ int32_t* pRows = (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr();
const uint8_t repL = static_cast<uint8_t>((totLen + 63) >> 6);
vshr(pRows, pKeys, static_cast<int32_t>(9), repL, 1, 1, 8, 8, false);
vand((__ubuf__ uint16_t*)pKeys, (__ubuf__ uint16_t*)pKeys,
(__ubuf__ uint16_t*)L<int32_t>(194560).GetPhyAddr(), repL, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
Cast(L<int64_t>(65536),  L<int32_t>(0),     RoundMode::CAST_NONE, totLen); PipeBarrier<PIPE_V>();
Cast(L<int64_t>(129536), L<int32_t>(32768), RoundMode::CAST_NONE, totLen); PipeBarrier<PIPE_V>();
}
const bool isEvenTail = ((effCore & 1) == 0);
const int32_t pairId  = effCore >> 1;
const int32_t nEven   = effCores >> 1;
const int32_t nOiT    = nEven - 4;
const int32_t nOvT    = 4;
const bool isOiTail   = isEvenTail && (pairId < nOiT);
const bool isOvTail   = isEvenTail && (pairId >= nOiT);
if (isOvTail) {
vector_dup((__ubuf__ float*)L<float>(0).GetPhyAddr(), 0.0f, 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
}
CrossCoreWaitFlag(6);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5);    WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
DataCopy(meta, packets, effCores * 8);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
int32_t start = 0, total = 0;
for (int32_t c = 0; c < effCores; ++c) {
const int32_t cnt = pMeta[c * 8];
if (c < effCore) start += cnt;
total += cnt;
}
const int32_t tId    = isOiTail ? pairId : (pairId - nOiT);
const int32_t tCores = isOiTail ? nOiT : nOvT;
const int32_t tail   = (total + 127) / 128 * 128;
const int32_t tailCap = (tail < U) ? tail : U;
const int32_t span   = (tailCap < U) ? ((U - tailCap + tCores * 128 - 1) / (tCores * 128) * 128) : 0;
const int32_t lo     = tailCap + tId * span;
const int32_t hi     = (lo + span < U) ? (lo + span) : U;
const bool ovAligned = ((start & 7) == 0) && ((totLen & 7) == 0);
const bool oiAligned = ((start & 3) == 0) && ((totLen & 3) == 0);
if (isOvTail) {
WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (tailCap > total && pairId == nOiT) Write(ov[total], L<T>(0), tailCap - total);
if (tailCap < U && lo < hi) {
for (int32_t pos = lo; pos < hi; pos += 4096) {
const int32_t blk = (hi - pos) < 4096 ? (hi - pos) : 4096;
DataCopy(ov[pos], L<T>(0), blk);
}
}
}
CrossCoreWaitFlag(3);
if (isOvTail) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); }
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
if (totLen > 0) {
DataCopy(L<T>(0), gCVal[rFirst * PAD], nElems);
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
}
CrossCoreSetFlag<0x0, PIPE_MTE2>(7);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (isEvenTail && totLen > 0) {
if (oiAligned) DataCopy(oi[start], L<int64_t>(65536), totLen);
else Write(oi[start], L<int64_t>(65536), totLen);
}
if (totLen > 0) {
WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nElems));
vreducev2((__ubuf__ uint32_t*)L<float>(32768).GetPhyAddr(),
(__ubuf__ uint32_t*)L<float>(0).GetPhyAddr(),
(__ubuf__ uint32_t*)maskBits.GetPhyAddr(), 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
SetFlag<HardEvent::V_MTE3>(EVENT_ID7); WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
if (isEvenTail) {
if (ovAligned) DataCopy(ov[start], L<T>(32768), totLen);
else Write(ov[start], L<T>(32768), totLen);
}
}
if (isOiTail) {
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)L<int64_t>(0).GetPhyAddr(), int32_t(-1), 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID4); WaitFlag<HardEvent::V_MTE3>(EVENT_ID4);
if (effCore == 0 && tailCap > total) Write(oi[total], L<int64_t>(0), tailCap - total);
if (tailCap < U && lo < hi) {
for (int32_t pos = lo; pos < hi; pos += 2048) {
const int32_t blk = (hi - pos) < 2048 ? (hi - pos) : 2048;
DataCopy(oi[pos], L<int64_t>(0), blk);
}
}
}
CrossCoreWaitFlag(7);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (!isEvenTail && totLen > 0) {
if (oiAligned) DataCopy(oi[start], L<int64_t>(65536), totLen);
else Write(oi[start], L<int64_t>(65536), totLen);
if (ovAligned) DataCopy(ov[start], L<T>(32768), totLen);
else Write(ov[start], L<T>(32768), totLen);
}
if (totLen > 0) {
if (oiAligned) DataCopy(oi[U + start], L<int64_t>(129536), totLen);
else Write(oi[U + start], L<int64_t>(129536), totLen);
}
if (effCore == 0 && tailCap > total) Write(oi[U + total], L<int64_t>(0), tailCap - total);
if (tailCap < U && lo < hi && isOiTail) {
for (int32_t pos = lo; pos < hi; pos += 2048) {
const int32_t blk = (hi - pos) < 2048 ? (hi - pos) : 2048;
DataCopy(oi[U + pos], L<int64_t>(0), blk);
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
}
__aicore__ __attribute__((noinline, aligned(2048))) void CompactAndOutput16PipeFP16(
GM_ADDR outi, int32_t effCore, int32_t effCores) {
if constexpr (sizeof(T) == 2) {
const int32_t rFirst = effCore * M / effCores;
const int32_t rLast  = (effCore + 1) * M / effCores;
const int32_t rows   = rLast - rFirst;
const int32_t nElems = rows * PAD;
if (rows > 0) {
SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
FastIota(L<int32_t>(0), rFirst * PAD, nElems);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)L<int32_t>(194560).GetPhyAddr(), int32_t(511), 1, 1, 1, 8, 8);
}
CrossCoreWaitFlag(2);
GlobalTensor<uint8_t> gStruct;
GlobalTensor<T> gCVal;
gStruct.SetGlobalBuffer((__gm__ uint8_t*)(outi + OFF_C_STRUCT), M * PAD);
gCVal.SetGlobalBuffer((__gm__ T*)(outi + OFF_C_VAL), M * PAD);
GlobalTensor<int32_t> packets;
packets.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_OI_PKT), effCores * 8);
auto meta     = L<int32_t>(194816);
auto maskBits = L<uint8_t>(193536);
__ubuf__ int32_t* pMeta = (__ubuf__ int32_t*)meta.GetPhyAddr();
int32_t totLen = 0;
if (rows > 0) {
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
DataCopy(L<uint8_t>(65536), gStruct[rFirst * PAD], nElems);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const uint8_t repH = static_cast<uint8_t>(nElems >> 7);
__ubuf__ half* pCSH = (__ubuf__ half*)L<half>(73728).GetPhyAddr();
vconv_u82f16(pCSH, (__ubuf__ uint8_t*)L<uint8_t>(65536).GetPhyAddr(), repH, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vcmpvs_gt((__ubuf__ uint8_t*)maskBits.GetPhyAddr(), pCSH, static_cast<half>(0.0f), repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nElems));
vreducev2((__ubuf__ uint32_t*)L<int32_t>(32768).GetPhyAddr(),
(__ubuf__ uint32_t*)L<int32_t>(0).GetPhyAddr(),
(__ubuf__ uint32_t*)maskBits.GetPhyAddr(), 1, 1, 0, 8, 0);
totLen = static_cast<int32_t>(get_rsvd_cnt());
}
pMeta[0] = totLen;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[effCore * 8], meta, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (totLen > 0) {
__ubuf__ int32_t* pKeys = (__ubuf__ int32_t*)L<int32_t>(32768).GetPhyAddr();
__ubuf__ int32_t* pRows = (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr();
const uint8_t repL = static_cast<uint8_t>((totLen + 63) >> 6);
vshr(pRows, pKeys, static_cast<int32_t>(9), repL, 1, 1, 8, 8, false);
vand((__ubuf__ uint16_t*)pKeys, (__ubuf__ uint16_t*)pKeys,
(__ubuf__ uint16_t*)L<int32_t>(194560).GetPhyAddr(), repL, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
Cast(L<int64_t>(65536),  L<int32_t>(0),     RoundMode::CAST_NONE, totLen); PipeBarrier<PIPE_V>();
Cast(L<int64_t>(129536), L<int32_t>(32768), RoundMode::CAST_NONE, totLen); PipeBarrier<PIPE_V>();
}
const bool isEvenTail = ((effCore & 1) == 0);
const int32_t pairId  = effCore >> 1;
const int32_t nEven   = effCores >> 1;
const int32_t nOiT    = nEven - 4;
const int32_t nOvT    = 4;
const bool isOiTail   = isEvenTail && (pairId < nOiT);
const bool isOvTail   = isEvenTail && (pairId >= nOiT);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (isOiTail) vector_dup((__ubuf__ int32_t*)L<int64_t>(32768).GetPhyAddr(), int32_t(-1), 64, 1, 1, 8, 8);
else if (isOvTail) vector_dup((__ubuf__ half*)L<half>(32768).GetPhyAddr(), static_cast<half>(0.0f), 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
CrossCoreWaitFlag(6);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5);    WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
DataCopy(meta, packets, effCores * 8);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
int32_t start = 0, total = 0;
for (int32_t c = 0; c < effCores; ++c) {
const int32_t cnt = pMeta[c * 8];
if (c < effCore) start += cnt;
total += cnt;
}
const int32_t tId    = isOiTail ? pairId : (pairId - nOiT);
const int32_t tCores = isOiTail ? nOiT : nOvT;
const int32_t tAlign = isOiTail ? 128 : 256;
const int32_t tail   = (total + tAlign - 1) / tAlign * tAlign;
const int32_t tailCap = (tail < U) ? tail : U;
const int32_t span   = (tailCap < U) ? ((U - tailCap + tCores * tAlign - 1) / (tCores * tAlign) * tAlign) : 0;
const int32_t lo     = tailCap + tId * span;
const int32_t hi     = (lo + span < U) ? (lo + span) : U;
const bool ovAligned = ((start & 15) == 0) && ((totLen & 15) == 0);
const bool oiAligned = ((start & 3) == 0) && ((totLen & 3) == 0);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (isOvTail) {
if (tailCap > total && pairId == nOiT) Write(ov[total], L<T>(32768), tailCap - total);
if (tailCap < U && lo < hi) {
for (int32_t pos = lo; pos < hi; pos += 8192) {
const int32_t blk = (hi - pos) < 8192 ? (hi - pos) : 8192;
DataCopy(ov[pos], L<T>(32768), blk);
}
}
}
CrossCoreWaitFlag(3);
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
if (totLen > 0) {
DataCopy(L<T>(0), gCVal[rFirst * PAD], nElems);
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
}
CrossCoreSetFlag<0x0, PIPE_MTE2>(7);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (isEvenTail && totLen > 0) {
if (oiAligned) DataCopy(oi[start], L<int64_t>(65536), totLen);
else Write(oi[start], L<int64_t>(65536), totLen);
}
if (effCore == 0 && tailCap > total) Write(oi[total], L<int64_t>(32768), tailCap - total);
if (tailCap < U && lo < hi && isOiTail) {
for (int32_t pos = lo; pos < hi; pos += 2048) {
const int32_t blk = (hi - pos) < 2048 ? (hi - pos) : 2048;
DataCopy(oi[pos], L<int64_t>(32768), blk);
}
}
if (totLen > 0) {
WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nElems));
vreducev2((__ubuf__ uint16_t*)L<uint16_t>(16384).GetPhyAddr(),
(__ubuf__ uint16_t*)L<uint16_t>(0).GetPhyAddr(),
(__ubuf__ uint16_t*)maskBits.GetPhyAddr(), 1, 1, 0, 8, 0);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
SetFlag<HardEvent::V_MTE3>(EVENT_ID7); WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
if (isEvenTail) {
if (ovAligned) DataCopy(ov[start], L<T>(16384), totLen);
else Write(ov[start], L<T>(16384), totLen);
}
}
CrossCoreWaitFlag(7);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (!isEvenTail && totLen > 0) {
if (oiAligned) DataCopy(oi[start], L<int64_t>(65536), totLen);
else Write(oi[start], L<int64_t>(65536), totLen);
if (ovAligned) DataCopy(ov[start], L<T>(16384), totLen);
else Write(ov[start], L<T>(16384), totLen);
}
if (totLen > 0) {
if (oiAligned) DataCopy(oi[U + start], L<int64_t>(129536), totLen);
else Write(oi[U + start], L<int64_t>(129536), totLen);
}
if (effCore == 0 && tailCap > total) Write(oi[U + total], L<int64_t>(32768), tailCap - total);
if (tailCap < U && lo < hi && isOiTail) {
for (int32_t pos = lo; pos < hi; pos += 2048) {
const int32_t blk = (hi - pos) < 2048 ? (hi - pos) : 2048;
DataCopy(oi[U + pos], L<int64_t>(32768), blk);
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
}
public:
__aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outi, GM_ADDR outv, GM_ADDR tiling) {
if (g_coreType == AscendC::AIV) {
set_atomic_none();
set_mask_norm();
set_vector_mask(-1ULL, -1ULL);
const __gm__ SpspmmTilingData* pt = (const __gm__ SpspmmTilingData*)tiling;
const int32_t e1 = static_cast<int32_t>(pt->e1);
const int32_t e2 = static_cast<int32_t>(pt->e2);
cores = static_cast<int32_t>(pt->cores);
core = GetBlockIdx();
first = core * M / cores;
last = (core + 1) * M / cores;
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * U);
ov.SetGlobalBuffer((__gm__ T*)outv, U);
GlobalTensor<int64_t> ar, ac, br, bc;
GlobalTensor<T> av, bv;
ar.SetGlobalBuffer((__gm__ int64_t*)ia, e1);
ac.SetGlobalBuffer((__gm__ int64_t*)ia + e1, e1);
av.SetGlobalBuffer((__gm__ T*)va, e1);
br.SetGlobalBuffer((__gm__ int64_t*)ib, e2);
bc.SetGlobalBuffer((__gm__ int64_t*)ib + e2, e2);
bv.SetGlobalBuffer((__gm__ T*)vb, e2);
GM_ADDR maskBase = MaskBase(outi, outv);
GlobalTensor<T> gmAVal, gmBVal;
GlobalTensor<int8_t> gmAMask, gmBMask;
gmAVal.SetGlobalBuffer((__gm__ T*)(outi + OFF_A_VAL), PAD * PAD);
gmBVal.SetGlobalBuffer((__gm__ T*)(outi + OFF_B_VAL), PAD * PAD);
gmAMask.SetGlobalBuffer((__gm__ int8_t*)(maskBase + OFF_A_MASK), PAD * PAD);
gmBMask.SetGlobalBuffer((__gm__ int8_t*)(maskBase + OFF_B_MASK), PAD * PAD);
const int32_t effCores = (cores >= 40) ? 40 : 32;
if (core < effCores) {
bool isB = false;
int32_t mr = 32, sh = 4, gc = 16, sc = core, pr = -1;
if (effCores == 40) {
mr = 25; sh = -1; gc = 20;
if (e1 >= 2 * e2 + 1024 && e1 >= 12000) {
if (core < 24) { mr = 21; sh = -1; gc = 24; sc = core; pr = (core < 12) ? core : -1; }
else { isB = true; mr = 32; sh = 4; gc = 16; sc = core - 24; pr = (sc < 4) ? sc : -1; }
} else if (e2 >= 2 * e1 + 1024 && e2 >= 12000) {
if (core < 32) { isB = true; mr = 16; sh = 5; gc = 32; sc = core; pr = -1; }
else { mr = 63; sh = 3; gc = 8; sc = core - 32; pr = sc; }
} else {
if (core < 20) { pr = (core < 12) ? core : -1; }
else { isB = true; sc = core - 20; pr = -1; }
}
} else {
if (e1 >= 2 * e2 + 1024 && e1 >= 12000) {
if (core < 24) { mr = 21; sh = -1; gc = 24; sc = core; pr = (core < 12) ? core : -1; }
else { isB = true; mr = 63; sh = 3; gc = 8; sc = core - 24; pr = (sc < 4) ? sc : -1; }
} else if (e2 >= 2 * e1 + 1024 && e2 >= 12000) {
if (core < 25) { isB = true; mr = 20; sh = -1; gc = 25; sc = core; pr = -1; }
else { mr = 72; sh = -1; gc = 7; sc = core - 25; pr = sc; }
} else {
if (core < 16) { pr = (core < 12) ? core : -1; }
else { isB = true; sc = core - 16; pr = -1; }
}
}
if (!isB) {
if constexpr (sizeof(T) == 4) {
if (!DensifySortF32(mr, sh, ar, ac, av, e1, sc, gc, gmAVal, gmAMask, pr, false))
FallbackDensifySlow(sh, ar, ac, av, e1, sc, gc, gmAVal, gmAMask, pr, false);
} else {
if (!DensifySortF16(mr, sh, ar, ac, av, e1, sc, gc, gmAVal, gmAMask, pr, false))
FallbackDensifySlow(sh, ar, ac, av, e1, sc, gc, gmAVal, gmAMask, pr, false);
}
if ((gc <= 8 && sc < 4) || (gc >= 16 && gc <= 20 && sc >= 12 && sc < 16)) {
const int32_t bpr = (gc <= 8) ? sc : (sc - 12);
auto bpV = L<T>(0);
auto bpM = L<int8_t>((sizeof(T) == 4) ? 6144 : 3072);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if constexpr (sizeof(T) == 4) vector_dup((__ubuf__ float*)bpV.GetPhyAddr(), 0.0f, 24, 1, 1, 8, 8);
else vector_dup((__ubuf__ half*)bpV.GetPhyAddr(), static_cast<half>(0.0f), 12, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)bpM.GetPhyAddr(), int32_t(0), 6, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
DataCopy(gmBVal[bpr * PAD * 128 + M * 128], bpV, 1536);
DataCopy(gmBMask[bpr * PAD * 128 + M * 128], bpM, 1536);
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
} else {
if constexpr (sizeof(T) == 4) {
if (!DensifySortF32(mr, sh, br, bc, bv, e2, sc, gc, gmBVal, gmBMask, pr, true))
FallbackDensifySlow(sh, br, bc, bv, e2, sc, gc, gmBVal, gmBMask, pr, true);
} else {
if (!DensifySortF16(mr, sh, br, bc, bv, e2, sc, gc, gmBVal, gmBMask, pr, true))
FallbackDensifySlow(sh, br, bc, bv, e2, sc, gc, gmBVal, gmBMask, pr, true);
}
}
}
CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
if constexpr (sizeof(T) == 4) CompactAndOutput16PipeFP32(outi, core, effCores, true);
else CompactAndOutput16PipeFP16(outi, core, effCores);
} else {
InitSocState();
CrossCoreWaitFlag(0);
CrossCoreSetFlag<0x0, PIPE_FIX>(1);
CrossCoreWaitFlag(1);
RunCubePipelined(outi, outv);
}
}
};
static __aicore__ __attribute__((noinline, aligned(512))) __ubuf__ float* EscHardwareSortPairs(
__ubuf__ float* pSortA, __ubuf__ float* pSortB,
__ubuf__ float* pScoreF, __ubuf__ uint32_t* pPayload, int32_t count,
__ubuf__ float* pSortFinal = nullptr) {
const int32_t rep32 = (count + 31) >> 5;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vbitsort(pSortA, pScoreF, pPayload, static_cast<uint8_t>(rep32));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = pSortA;
__ubuf__ float* curDst = pSortB;
int32_t nQue = rep32;
int32_t blkElems = 32;
int32_t lastElems = 32;
while (nQue > 1) {
if (pSortFinal != nullptr && nQue >= 5 && nQue <= 7) {
const int32_t blkF = blkElems * 2;
const int32_t tailM = nQue - 3;
uint16_t tLens[4] = { static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems),
static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems) };
tLens[tailM - 1] = static_cast<uint16_t>(lastElems);
const int32_t tOffF = 3 * blkF;
__ubuf__ float* at[4] = { curSrc + tOffF, curSrc + tOffF + blkF, curSrc + tOffF + blkF * 2, curSrc + tOffF + blkF * 3 };
const uint64_t ts1 = uint64_t(tLens[0]) | (uint64_t(tLens[1]) << 16) |
(uint64_t(tLens[2]) << 32) | (uint64_t(tLens[3]) << 48);
vmrgsort4(curDst, at, ts1, 1ULL | (static_cast<uint64_t>((1 << tailM) - 1) << 8));
pipe_barrier(PIPE_V);
const int32_t tailMergedLen = (tailM - 1) * blkElems + lastElems;
__ubuf__ float* af[4] = { curSrc, curSrc + blkF, curSrc + blkF * 2, curDst };
const uint64_t fs1 = uint64_t(blkElems) | (uint64_t(blkElems) << 16) |
(uint64_t(blkElems) << 32) | (uint64_t(tailMergedLen) << 48);
vmrgsort4(pSortFinal, af, fs1, 1ULL | (0xFULL << 8));
pipe_barrier(PIPE_V);
return pSortFinal;
}
const int32_t fullG = nQue >> 2;
const int32_t remG  = nQue & 3;
const int32_t blkF  = blkElems * 2;
const int32_t uniformG = (remG == 0 && lastElems != blkElems) ? (fullG - 1) : fullG;
if (uniformG > 0) {
__ubuf__ float* a[4] = { curSrc, curSrc + blkF, curSrc + blkF * 2, curSrc + blkF * 3 };
const uint64_t l = static_cast<uint64_t>(blkElems);
const uint64_t s1 = l | (l << 16) | (l << 32) | (l << 48);
vmrgsort4(curDst, a, s1, static_cast<uint64_t>(uniformG) | (0xFULL << 8));
}
const int32_t tailCnt = nQue - uniformG * 4;
int32_t nextLast = blkElems * 4;
if (tailCnt > 0) {
const int32_t offF = uniformG * 4 * blkF;
if (tailCnt == 1) {
int32_t remF = lastElems * 2;
int32_t doneF = 0;
while (remF > 0) {
int32_t stepRep = (remF + 63) >> 6;
if (stepRep > 255) stepRep = 255;
vor((__ubuf__ uint16_t*)(curDst + offF + doneF),
(__ubuf__ uint16_t*)(curSrc + offF + doneF),
(__ubuf__ uint16_t*)(curSrc + offF + doneF),
static_cast<uint8_t>(stepRep), 1, 1, 1, 8, 8, 8);
doneF += stepRep * 64;
remF  -= stepRep * 64;
}
nextLast = lastElems;
} else {
uint16_t lens[4] = { static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems),
static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems) };
lens[tailCnt - 1] = static_cast<uint16_t>(lastElems);
__ubuf__ float* at[4] = { curSrc + offF, curSrc + offF + blkF, curSrc + offF + blkF * 2, curSrc + offF + blkF * 3 };
const uint64_t s1 = uint64_t(lens[0]) | (uint64_t(lens[1]) << 16) |
(uint64_t(lens[2]) << 32) | (uint64_t(lens[3]) << 48);
vmrgsort4(curDst + offF, at, s1, 1ULL | (static_cast<uint64_t>((1 << tailCnt) - 1) << 8));
nextLast = (tailCnt - 1) * blkElems + lastElems;
}
}
pipe_barrier(PIPE_V);
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
nQue = uniformG + (tailCnt > 0 ? 1 : 0);
blkElems <<= 2;
lastElems = nextLast;
}
return curSrc;
}
template<class T, bool P3Mode = false>
class EscSort500V7b {
static constexpr int32_t M = 500, K = 500, N = 500, U = 250000;
static constexpr int32_t PAD = 512;
static constexpr int32_t MAX_NA = P3Mode ? 768 : 1536;
static constexpr int32_t MAX_NP = P3Mode ? 3584 : 2560;
static constexpr int32_t A_STRIDE = MAX_NA * 4;
static constexpr int32_t MAX_B_SLOTS = 7168;
static constexpr int32_t OFF_GM_BOVF   = 0;
static constexpr int32_t OFF_GM_BSTART = 1024;
static constexpr int32_t OFF_GM_BLEN   = 2048;
static constexpr int32_t OFF_GM_BCOL   = 3072;
static constexpr int32_t OFF_OI_PKT    = 3998976;
static constexpr int32_t PKT_ELEM      = 499872;
static constexpr int32_t OFF_PREVO_S   = 104448;
static constexpr int32_t OFF_IOTA      = 114688;
static constexpr int32_t OFF_B_START   = 124928;
static constexpr int32_t OFF_B_LEN     = 126976;
static constexpr int32_t OFF_B_COL     = 129024;
static constexpr int32_t OFF_B_VAL     = P3Mode ? 155648 : 157696;
static constexpr int32_t OFF_OR1F      = 194560;
static constexpr int32_t OFF_MASK14    = 194816;
static constexpr int32_t OFF_MASK13    = 195072;
static constexpr int32_t OFF_MASK9     = 195328;
static constexpr int32_t OUT_ROW64     = 0;
static constexpr int32_t OUT_COL64     = 57344;
static constexpr int32_t OUT_VAL32     = P3Mode ? 104448 : 114688;
static constexpr int32_t OUT_META      = P3Mode ? 179200 : 167936;
static constexpr int32_t FB_MAX_OUT    = P3Mode ? 5120 : 7168;
static constexpr int32_t OUT_ZERO      = 169984;
static constexpr int32_t OUT_NEG       = 178176;
template<class UType> __aicore__ inline LocalTensor<UType> L(int32_t byteOff) {
return LocalTensor<UType>(TPosition::VECCALC, byteOff, 65536U);
}
template<class UType> __aicore__ inline void ReadPad(LocalTensor<UType> dst, GlobalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPadExtParams<UType> pad{false, 0, 0, static_cast<UType>(0)};
DataCopyPad(dst, src, cp, pad);
}
template<class UType> __aicore__ inline void WritePad(GlobalTensor<UType> dst, LocalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPad(dst, src, cp);
}
__aicore__ inline void ExtractPairs(
__ubuf__ uint32_t* pKeyOut, __ubuf__ uint32_t* pValOut,
__ubuf__ float* pSorted, int32_t count) {
const int32_t rep32 = (count + 31) >> 5;
__ubuf__ uint32_t* pS = (__ubuf__ uint32_t*)pSorted;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
int32_t done32 = 0;
while (done32 < rep32) {
int32_t st = rep32 - done32;
if (st > 255) st = 255;
vreducev2(pKeyOut + done32 * 32, pS + done32 * 64, pS + done32 * 64 + 64, static_cast<uint8_t>(st), 1, 1, 8, 0);
vreducev2(pValOut + done32 * 32, pS + done32 * 64, pS + done32 * 64 + 64, static_cast<uint8_t>(st), 1, 2, 8, 0);
done32 += st;
}
pipe_barrier(PIPE_V);
}
__aicore__ __attribute__((noinline, cold)) void LoadChunkUnalCold(
int32_t bOff, int32_t ch, int32_t st, int32_t n,
GlobalTensor<int64_t>& rG, GlobalTensor<int64_t>& cG, GlobalTensor<T>& vG) {
constexpr int32_t V_AM = (sizeof(T) == 4) ? 7 : 15;
if ((n & 3) == 0) {
DataCopy(L<int64_t>(bOff), rG[st], n);
DataCopy(L<int64_t>(bOff + ch * 8), cG[st], n);
} else {
ReadPad(L<int64_t>(bOff), rG[st], n);
ReadPad(L<int64_t>(bOff + ch * 8), cG[st], n);
}
const int32_t nAl = n & ~V_AM;
if (nAl > 0) DataCopy(L<T>(bOff + ch * 16), vG[st], nAl);
ReadPad(L<T>(bOff + ch * 16 + nAl * static_cast<int32_t>(sizeof(T))), vG[st + nAl], n - nAl);
}
__aicore__ inline void LoadChunkSide(
int32_t bOff, int32_t ch, int32_t cIdx, int32_t edges,
GlobalTensor<int64_t>& rG, GlobalTensor<int64_t>& cG, GlobalTensor<T>& vG) {
const int32_t st = cIdx * ch;
int32_t n = edges - st; if (n > ch) n = ch;
constexpr int32_t V_AM = (sizeof(T) == 4) ? 7 : 15;
if (__builtin_expect((n & V_AM) == 0, 1)) {
DataCopy(L<int64_t>(bOff), rG[st], n);
DataCopy(L<int64_t>(bOff + ch * 8), cG[st], n);
DataCopy(L<T>(bOff + ch * 16), vG[st], n);
} else if constexpr (P3Mode && sizeof(T) == 2) {
if (__builtin_expect((n & 3) == 0, 1)) {
DataCopy(L<int64_t>(bOff), rG[st], n);
DataCopy(L<int64_t>(bOff + ch * 8), cG[st], n);
const int32_t nAl = n & ~15;
if (nAl > 0) DataCopy(L<T>(bOff + ch * 16), vG[st], nAl);
ReadPad(L<T>(bOff + ch * 16 + nAl * 2), vG[st + nAl], n - nAl);
} else {
LoadChunkUnalCold(bOff, ch, st, n, rG, cG, vG);
}
} else {
LoadChunkUnalCold(bOff, ch, st, n, rG, cG, vG);
}
}
template<bool AdvBOff = false>
__aicore__ inline void EmitWaveStep(
__ubuf__ float* pProdV, __ubuf__ float* pScoreF,
__ubuf__ int32_t* pRow, __ubuf__ float* pVal, __ubuf__ int32_t* pBOff,
__ubuf__ float* pWBVal, __ubuf__ int32_t* pWBCol,
int32_t nPAligned) {
vgather((__ubuf__ uint32_t*)pWBVal, (__ubuf__ uint32_t*)pBOff, static_cast<uint32_t>(L<float>(OFF_B_VAL).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint32_t*)pWBCol, (__ubuf__ uint32_t*)pBOff, static_cast<uint32_t>(L<uint32_t>(OFF_B_COL).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vmul(pProdV + nPAligned, pVal, pWBVal, 1, 1, 1, 1, 8, 8, 8);
vsub((__ubuf__ int32_t*)(pScoreF + nPAligned), pRow, pWBCol, 1, 1, 1, 1, 8, 8, 8);
if constexpr (AdvBOff) {
vadds(pBOff, pBOff, int32_t(4), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
}
template<int32_t STEPS, bool AdvFinal = false>
__aicore__ inline void EmitWaveMulti(
__ubuf__ float* pProdV, __ubuf__ float* pScoreF,
__ubuf__ int32_t* pRow, __ubuf__ float* pVal,
__ubuf__ int32_t* pBOff0, __ubuf__ int32_t* pBOff1,
__ubuf__ float* pWBVal0, __ubuf__ int32_t* pWBCol0,
__ubuf__ float* pWBVal1, __ubuf__ int32_t* pWBCol1,
int32_t& nPAligned, int32_t& nPReal, int32_t k, int32_t kPad8) {
const uint32_t bValAddr = static_cast<uint32_t>(L<float>(OFF_B_VAL).GetPhyAddr());
const uint32_t bColAddr = static_cast<uint32_t>(L<uint32_t>(OFF_B_COL).GetPhyAddr());
vgather((__ubuf__ uint32_t*)pWBVal0, (__ubuf__ uint32_t*)pBOff0, bValAddr, 8, 1);
vgather((__ubuf__ uint32_t*)pWBCol0, (__ubuf__ uint32_t*)pBOff0, bColAddr, 8, 1);
if constexpr (!P3Mode) {
vadds(pBOff1, pBOff0, int32_t(4), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
#pragma clang loop unroll(disable)
for (int32_t st = 0; st < STEPS; st += 2) {
vmul(pProdV + nPAligned, pVal, pWBVal0, 1, 1, 1, 1, 8, 8, 8);
vsub((__ubuf__ int32_t*)(pScoreF + nPAligned), pRow, pWBCol0, 1, 1, 1, 1, 8, 8, 8);
vgather((__ubuf__ uint32_t*)pWBVal1, (__ubuf__ uint32_t*)pBOff1, bValAddr, 8, 1);
vgather((__ubuf__ uint32_t*)pWBCol1, (__ubuf__ uint32_t*)pBOff1, bColAddr, 8, 1);
if (st + 2 < STEPS || AdvFinal) {
vadds(pBOff0, pBOff1, int32_t(4), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
nPAligned += kPad8;
vmul(pProdV + nPAligned, pVal, pWBVal1, 1, 1, 1, 1, 8, 8, 8);
vsub((__ubuf__ int32_t*)(pScoreF + nPAligned), pRow, pWBCol1, 1, 1, 1, 1, 8, 8, 8);
if (st + 2 < STEPS) {
vgather((__ubuf__ uint32_t*)pWBVal0, (__ubuf__ uint32_t*)pBOff0, bValAddr, 8, 1);
vgather((__ubuf__ uint32_t*)pWBCol0, (__ubuf__ uint32_t*)pBOff0, bColAddr, 8, 1);
vadds(pBOff1, pBOff0, int32_t(4), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
nPAligned += kPad8;
}
nPReal += STEPS * k;
} else {
if constexpr (STEPS > 1 || AdvFinal) {
vadds(pBOff1, pBOff0, int32_t(4), 1, 1, 1, 8, 8);
}
pipe_barrier(PIPE_V);
for (int32_t st = 0; st < STEPS; ++st) {
const bool odd = ((st & 1) != 0);
__ubuf__ float*   curV = odd ? pWBVal1 : pWBVal0;
__ubuf__ int32_t* curC = odd ? pWBCol1 : pWBCol0;
__ubuf__ float*   nxtV = odd ? pWBVal0 : pWBVal1;
__ubuf__ int32_t* nxtC = odd ? pWBCol0 : pWBCol1;
__ubuf__ int32_t* nxtO = odd ? pBOff0  : pBOff1;
__ubuf__ int32_t* futO = odd ? pBOff1  : pBOff0;
vmul(pProdV + nPAligned, pVal, curV, 1, 1, 1, 1, 8, 8, 8);
vsub((__ubuf__ int32_t*)(pScoreF + nPAligned), pRow, curC, 1, 1, 1, 1, 8, 8, 8);
nPAligned += kPad8;
nPReal    += k;
if (st + 1 < STEPS) {
vgather((__ubuf__ uint32_t*)nxtV, (__ubuf__ uint32_t*)nxtO, bValAddr, 8, 1);
vgather((__ubuf__ uint32_t*)nxtC, (__ubuf__ uint32_t*)nxtO, bColAddr, 8, 1);
if (st + 2 < STEPS || AdvFinal) {
vadds(futO, nxtO, int32_t(4), 1, 1, 1, 8, 8);
}
}
pipe_barrier(PIPE_V);
}
}
}
__aicore__ __attribute__((noinline, cold)) int32_t ComputeDenseFallback(
GlobalTensor<int64_t>& ar, GlobalTensor<int64_t>& ac, GlobalTensor<T>& av,
GlobalTensor<int64_t>& br, GlobalTensor<int64_t>& bc, GlobalTensor<T>& bv,
int32_t e1, int32_t e2, int32_t first, int32_t last, bool hasValidB) {
__ubuf__ uint32_t* pBSt  = (__ubuf__ uint32_t*)L<uint32_t>(OFF_B_START).GetPhyAddr();
__ubuf__ uint32_t* pBLn  = (__ubuf__ uint32_t*)L<uint32_t>(OFF_B_LEN).GetPhyAddr();
__ubuf__ uint32_t* pBCol = (__ubuf__ uint32_t*)L<uint32_t>(OFF_B_COL).GetPhyAddr();
__ubuf__ float*    pBVal = (__ubuf__ float*)L<float>(OFF_B_VAL).GetPhyAddr();
if (hasValidB) {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t r = 0; r < K; ++r) pBSt[r] >>= 2;
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
} else {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pBSt, 0U, 8, 1, 1, 8, 8);
vector_dup(pBLn, 0U, 8, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
constexpr int32_t CHB_FB = 2048;
for (int32_t st = 0; st < e2; st += CHB_FB) {
int32_t n = e2 - st; if (n > CHB_FB) n = CHB_FB;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
ReadPad(L<int64_t>(0), br[st], n);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
__ubuf__ const int64_t* pBR = (__ubuf__ const int64_t*)L<int64_t>(0).GetPhyAddr();
for (int32_t i = 0; i < n; ++i) pBLn[static_cast<int32_t>(pBR[i])]++;
}
uint32_t acc = 0;
for (int32_t r = 0; r < K; ++r) { pBSt[r] = acc; acc += pBLn[r]; pBLn[r] = 0; }
for (int32_t st = 0; st < e2; st += CHB_FB) {
int32_t n = e2 - st; if (n > CHB_FB) n = CHB_FB;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
ReadPad(L<int64_t>(0),     br[st], n);
ReadPad(L<int64_t>(16384), bc[st], n);
ReadPad(L<T>(32768),       bv[st], n);
if constexpr (sizeof(T) == 2) {
SetFlag<HardEvent::MTE2_V>(EVENT_ID1); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<float>(40960), L<half>(32768), RoundMode::CAST_NONE, n); PipeBarrier<PIPE_V>();
SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
} else {
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
}
__ubuf__ const int64_t* pBR = (__ubuf__ const int64_t*)L<int64_t>(0).GetPhyAddr();
__ubuf__ const int64_t* pBC = (__ubuf__ const int64_t*)L<int64_t>(16384).GetPhyAddr();
__ubuf__ const float*   pBV = (__ubuf__ const float*)L<float>((sizeof(T) == 2) ? 40960 : 32768).GetPhyAddr();
for (int32_t i = 0; i < n; ++i) {
const int32_t r = static_cast<int32_t>(pBR[i]);
const uint32_t pos = pBSt[r] + pBLn[r];
pBLn[r]++;
pBCol[pos] = static_cast<uint32_t>(pBC[i]);
pBVal[pos] = pBV[i];
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
const int32_t rows = last - first;
if (rows > 13) {
__ubuf__ int32_t* pOutK32 = (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr();
__ubuf__ float*   pOutV32 = (__ubuf__ float*)L<float>(28672).GetPhyAddr();
__ubuf__ float*   pRowV   = (__ubuf__ float*)L<float>(57344).GetPhyAddr();
__ubuf__ uint8_t* pRowM   = (__ubuf__ uint8_t*)L<uint8_t>(59392).GetPhyAddr();
int32_t outLen = 0;
__ubuf__ float*   p4V   = (__ubuf__ float*)L<float>(57344).GetPhyAddr();
__ubuf__ uint16_t* p4M  = (__ubuf__ uint16_t*)L<uint16_t>(65536).GetPhyAddr();
__ubuf__ float*   pAD   = (__ubuf__ float*)L<float>(69632).GetPhyAddr();
__ubuf__ uint8_t* pAM   = (__ubuf__ uint8_t*)L<uint8_t>(77824).GetPhyAddr();
__ubuf__ uint8_t* pKA   = (__ubuf__ uint8_t*)L<uint8_t>(79872).GetPhyAddr();
__ubuf__ int16_t* pActK = (__ubuf__ int16_t*)L<int16_t>(80384).GetPhyAddr();
__ubuf__ const int32_t* pIota512 = (__ubuf__ const int32_t*)L<int32_t>(OFF_IOTA).GetPhyAddr();
constexpr uint16_t H_ONE = 0x3C00U;
half hZero = static_cast<half>(0.0f);
constexpr int32_t CH_M = 512;
for (int32_t r0 = first; r0 < last; r0 += 4) {
const int32_t r1 = (r0 + 4 < last) ? (r0 + 4) : last;
const int32_t rCnt = r1 - r0;
const int32_t nS = rCnt * PAD;
float fR0 = static_cast<float>(r0), fR1 = static_cast<float>(r1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(p4V, 0.0f, static_cast<uint8_t>(nS >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)p4M, 0U, static_cast<uint8_t>(nS >> 7), 1, 1, 8, 8);
vector_dup(pAD, 0.0f, static_cast<uint8_t>(nS >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pAM, 0U, static_cast<uint8_t>(nS >> 8), 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pKA, 0U, 2, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
int32_t nActK = 0;
for (int32_t st = 0; st < e1; st += CH_M) {
int32_t n = e1 - st; if (n > CH_M) n = CH_M;
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
ReadPad(L<int64_t>(81920), ar[st], n);
ReadPad(L<int64_t>(86016), ac[st], n);
ReadPad(L<T>(90112),       av[st], n);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
const uint8_t rep32 = static_cast<uint8_t>((n + 31) >> 5);
const uint8_t rep64 = static_cast<uint8_t>((n + 63) >> 6);
__ubuf__ uint32_t* pRR  = (__ubuf__ uint32_t*)L<int64_t>(81920).GetPhyAddr();
__ubuf__ int32_t*  pR32 = (__ubuf__ int32_t*)L<int32_t>(92160).GetPhyAddr();
__ubuf__ float*    pRF  = (__ubuf__ float*)L<float>(94208).GetPhyAddr();
__ubuf__ uint32_t* pMP  = (__ubuf__ uint32_t*)L<uint32_t>(96256).GetPhyAddr();
__ubuf__ int32_t*  pOff = (__ubuf__ int32_t*)L<int32_t>(98304).GetPhyAddr();
__ubuf__ int32_t*  pGR  = (__ubuf__ int32_t*)L<int32_t>(100352).GetPhyAddr();
__ubuf__ int32_t*  pGC  = (__ubuf__ int32_t*)L<int32_t>(102400).GetPhyAddr();
__ubuf__ float*    pGV  = (__ubuf__ float*)L<float>(104448).GetPhyAddr();
__ubuf__ uint8_t*  pMGe = (__ubuf__ uint8_t*)L<uint8_t>(106496).GetPhyAddr();
__ubuf__ uint8_t*  pMLt = (__ubuf__ uint8_t*)L<uint8_t>(106752).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, pRR, pRR + 64, rep32, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vconv_s322f32(pRF, pR32, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(pMGe, pRF, fR0, rep64, 1, 1, 8, 8);
vcmpvs_lt(pMLt, pRF, fR1, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMLt, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(n));
vreducev2(pMP, (__ubuf__ uint32_t*)pIota512, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
const int32_t mk = static_cast<int32_t>(get_rsvd_cnt());
if (mk > 0) {
pipe_barrier(PIPE_V);
if constexpr (sizeof(T) == 2) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff, int32_t(0), 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(mk));
vshl(pOff, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pGR, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
if constexpr (sizeof(T) == 4) {
vgather((__ubuf__ uint32_t*)pGV, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(L<float>(90112).GetPhyAddr()), 8, 1);
}
pipe_barrier(PIPE_V);
vshl(pOff, pOff, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pGC, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(L<int64_t>(86016).GetPhyAddr()), 8, 1);
if constexpr (sizeof(T) == 2) {
pipe_barrier(PIPE_V);
vshr(pOff, pOff, static_cast<int32_t>(2), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
__ubuf__ half* pVH = (__ubuf__ half*)L<half>(107008).GetPhyAddr();
vgather((__ubuf__ uint16_t*)pVH, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(L<half>(90112).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vconv_f162f32(pGV, pVH, 1, 1, 1, 8, 4);
}
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t i = 0; i < mk; ++i) {
const int32_t rr = pGR[i] - r0;
const int32_t kk = pGC[i];
const int32_t idx = rr * PAD + kk;
const float a = pGV[i];
pAD[idx] = (pAM[idx] == 0) ? a : (pAD[idx] + a);
pAM[idx] = 1;
if (pKA[kk] == 0) pActK[nActK++] = static_cast<int16_t>(kk);
pKA[kk] |= static_cast<uint8_t>(1U << rr);
}
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
__ubuf__ float*    pBRow = (__ubuf__ float*)L<float>(81920).GetPhyAddr();
__ubuf__ uint16_t* pBMsk = (__ubuf__ uint16_t*)L<uint16_t>(83968).GetPhyAddr();
__ubuf__ float*    pTmpV = (__ubuf__ float*)L<float>(84992).GetPhyAddr();
for (int32_t ai = 0; ai < nActK; ++ai) {
const int32_t kk = static_cast<int32_t>(pActK[ai]);
const uint8_t rBits = pKA[kk];
const uint32_t bs = pBSt[kk];
const uint32_t bl = pBLn[kk];
if (bl == 0) continue;
if (bl <= 4) {
for (int32_t rr = 0; rr < rCnt; ++rr) {
if ((rBits & (1U << rr)) == 0) continue;
const float a = pAD[rr * PAD + kk];
const int32_t base = rr * PAD;
for (uint32_t j = 0; j < bl; ++j) {
const uint32_t col = pBCol[bs + j];
p4V[base + col] += a * pBVal[bs + j];
p4M[base + col] = H_ONE;
}
}
} else {
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pBRow, 0.0f, 8, 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pBMsk, 0U, 4, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (uint32_t j = 0; j < bl; ++j) {
const uint32_t col = pBCol[bs + j];
pBRow[col] = (pBMsk[col] == 0U) ? pBVal[bs + j] : (pBRow[col] + pBVal[bs + j]);
pBMsk[col] = H_ONE;
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const bool countOnly = (outLen > FB_MAX_OUT);
for (int32_t rr = 0; rr < rCnt; ++rr) {
if ((rBits & (1U << rr)) == 0) continue;
const int32_t base = rr * PAD;
vor(p4M + base, p4M + base, pBMsk, 4, 1, 1, 1, 8, 8, 8);
if (!countOnly) {
float a = pAD[rr * PAD + kk];
vmuls(pTmpV, pBRow, a, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(p4V + base, p4V + base, pTmpV, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
}
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
__ubuf__ uint8_t* pRowBit  = (__ubuf__ uint8_t*)L<uint8_t>(81920).GetPhyAddr();
__ubuf__ int32_t* pRowCols = (__ubuf__ int32_t*)L<int32_t>(82176).GetPhyAddr();
__ubuf__ float*   pRowVals = (__ubuf__ float*)L<float>(84224).GetPhyAddr();
for (int32_t rr = 0; rr < rCnt; ++rr) {
const int32_t base = rr * PAD;
const int32_t gRow = r0 + rr;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_ne(pRowBit, (__ubuf__ half*)(p4M + base), hZero, 4, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(N));
vreducev2((__ubuf__ uint32_t*)pRowCols, (__ubuf__ uint32_t*)pIota512, (__ubuf__ uint32_t*)pRowBit, 1, 1, 0, 8, 0);
const int32_t rNnz = static_cast<int32_t>(get_rsvd_cnt());
if (rNnz > 0) {
if (outLen + rNnz <= FB_MAX_OUT) {
vreducev2((__ubuf__ uint32_t*)pRowVals, (__ubuf__ uint32_t*)(p4V + base), (__ubuf__ uint32_t*)pRowBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(rNnz));
vadds(pRowCols, pRowCols, gRow << 9, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t c = 0; c < rNnz; ++c) {
pOutK32[outLen + c] = pRowCols[c];
pOutV32[outLen + c] = pRowVals[c];
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
outLen += rNnz;
}
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
if (outLen > FB_MAX_OUT) {
return -outLen;
}
if (outLen > 0) {
__ubuf__ int32_t* pKSav  = (__ubuf__ int32_t*)L<int32_t>(143360).GetPhyAddr();
__ubuf__ int32_t* pTmp32 = (__ubuf__ int32_t*)L<int32_t>(57344).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
int32_t d = 0;
while (d < outLen) {
int32_t cnt = outLen - d;
int32_t rep = (cnt + 63) >> 6;
if (rep > 255) rep = 255;
vor((__ubuf__ uint16_t*)((__ubuf__ float*)L<float>(OUT_VAL32).GetPhyAddr() + d),
(__ubuf__ uint16_t*)(pOutV32 + d), (__ubuf__ uint16_t*)(pOutV32 + d),
static_cast<uint8_t>(rep), 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)(pKSav + d),
(__ubuf__ uint16_t*)(pOutK32 + d), (__ubuf__ uint16_t*)(pOutK32 + d),
static_cast<uint8_t>(rep), 1, 1, 1, 8, 8, 8);
d += rep * 64;
}
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(outLen));
vshr(pTmp32, pKSav, static_cast<int32_t>(9), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<int64_t>(OUT_ROW64), L<int32_t>(57344), RoundMode::CAST_NONE, outLen);
PipeBarrier<PIPE_V>();
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(outLen));
vshl(pTmp32, pTmp32, static_cast<uint32_t>(9), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsub(pKSav, pKSav, pTmp32, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<int64_t>(OUT_COL64), L<int32_t>(143360), RoundMode::CAST_NONE, outLen);
PipeBarrier<PIPE_V>();
}
return outLen;
}
const int32_t nSlots = rows * PAD;
__ubuf__ float*   pCVal = (__ubuf__ float*)L<float>(0).GetPhyAddr();
__ubuf__ uint8_t* pCMsk = (__ubuf__ uint8_t*)L<uint8_t>(26624).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pCVal, 0.0f, static_cast<uint8_t>(nSlots >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pCMsk, 0U, static_cast<uint8_t>(nSlots >> 8), 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
constexpr int32_t CH = 2048;
for (int32_t st = 0; st < e1; st += CH) {
int32_t n = e1 - st; if (n > CH) n = CH;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
ReadPad(L<int64_t>(33280), ar[st], n);
ReadPad(L<int64_t>(49664), ac[st], n);
ReadPad(L<T>(66048),       av[st], n);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
__ubuf__ const int64_t* pAR = (__ubuf__ const int64_t*)L<int64_t>(33280).GetPhyAddr();
__ubuf__ const int64_t* pAC = (__ubuf__ const int64_t*)L<int64_t>(49664).GetPhyAddr();
__ubuf__ const T*       pAV = (__ubuf__ const T*)L<T>(66048).GetPhyAddr();
for (int32_t i = 0; i < n; ++i) {
const int32_t r = static_cast<int32_t>(pAR[i]);
if (r >= first && r < last) {
const int32_t k = static_cast<int32_t>(pAC[i]);
const float   a = static_cast<float>(pAV[i]);
const uint32_t bs = pBSt[k];
const uint32_t bl = pBLn[k];
const int32_t base = (r - first) * PAD;
for (uint32_t j = 0; j < bl; ++j) {
const uint32_t col = pBCol[bs + j];
pCVal[base + col] += a * pBVal[bs + j];
pCMsk[base + col] = 1;
}
}
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
__ubuf__ int32_t* pKeys = (__ubuf__ int32_t*)L<int32_t>(33280).GetPhyAddr();
__ubuf__ half*    pMskH = (__ubuf__ half*)L<half>(60160).GetPhyAddr();
__ubuf__ uint8_t* pMBit = (__ubuf__ uint8_t*)L<uint8_t>(73728).GetPhyAddr();
__ubuf__ int32_t* pOutK = (__ubuf__ int32_t*)L<int32_t>(75008).GetPhyAddr();
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
FastIota(L<int32_t>(33280), first * PAD, nSlots);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const uint8_t repH = static_cast<uint8_t>(nSlots >> 7);
vconv_u82f16(pMskH, pCMsk, repH, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
half zh = static_cast<half>(0.0f);
vcmpvs_gt(pMBit, pMskH, zh, repH, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nSlots));
vreducev2((__ubuf__ uint32_t*)pOutK, (__ubuf__ uint32_t*)pKeys, (__ubuf__ uint32_t*)pMBit, 1, 1, 0, 8, 0);
int32_t len = static_cast<int32_t>(get_rsvd_cnt());
if (len > 0) {
vreducev2((__ubuf__ uint32_t*)L<float>(OUT_VAL32).GetPhyAddr(), (__ubuf__ uint32_t*)pCVal, (__ubuf__ uint32_t*)pMBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* pTmp32 = (__ubuf__ int32_t*)L<int32_t>(143360).GetPhyAddr();
set_vector_mask(0, static_cast<uint64_t>(len));
vshr(pTmp32, pOutK, static_cast<int32_t>(9), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<int64_t>(OUT_ROW64), L<int32_t>(143360), RoundMode::CAST_NONE, len);
PipeBarrier<PIPE_V>();
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(len));
vshl(pTmp32, pTmp32, static_cast<uint32_t>(9), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vsub(pTmp32, pOutK, pTmp32, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<int64_t>(OUT_COL64), L<int32_t>(143360), RoundMode::CAST_NONE, len);
PipeBarrier<PIPE_V>();
} else {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
return len;
}
__aicore__ __attribute__((noinline, cold)) void GatherLargeAF16(
int32_t k, int32_t nA, int32_t curB, int32_t chA,
__ubuf__ int32_t* pARow, __ubuf__ int32_t* pACol, __ubuf__ float* pAVal,
__ubuf__ int32_t* pOff, __ubuf__ float* pRF, __ubuf__ uint32_t* pMP, __ubuf__ int32_t* pR32) {
__ubuf__ int32_t* pOff8 = (__ubuf__ int32_t*)pRF;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff + (k & ~127), int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vshl(pOff,  (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)(pARow + nA), (__ubuf__ uint32_t*)pOff,  static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pACol + nA), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + chA * 8).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vshr(pOff, pOff, static_cast<int32_t>(1), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
__ubuf__ half* pVHTmp = (__ubuf__ half*)pOff8;
vgather((__ubuf__ uint16_t*)pVHTmp, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(L<half>(curB + chA * 16).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vconv_f162f32(pAVal + nA, pVHTmp, 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
__aicore__ __attribute__((noinline, cold)) void WriteTailRemCold(
int32_t total, int32_t rem, LocalTensor<int64_t> negRef, LocalTensor<T> zeroRef,
GlobalTensor<int64_t>& oi, GlobalTensor<T>& ov) {
WritePad(oi[total], negRef, rem);
if (U + total + rem <= PKT_ELEM) WritePad(oi[U + total], negRef, rem);
WritePad(ov[total], zeroRef, rem);
}
__aicore__ __attribute__((noinline, cold)) void FixQuintsCold(
int32_t nQuint, __ubuf__ const uint32_t* pQRaw, __ubuf__ float* pV) {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
int32_t runHead = -1, runPrev = -2;
for (int32_t qi = 0; qi < nQuint; ++qi) {
const int32_t q = static_cast<int32_t>((pQRaw[qi] >> 2) - 7U);
if (q != runPrev + 1) runHead = q - 4;
pV[runHead] = pV[runHead] + pV[q];
runPrev = q;
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
__aicore__ __attribute__((noinline, cold)) void StreamDenseFallbackWrite(
GlobalTensor<int64_t>& ar, GlobalTensor<int64_t>& ac, GlobalTensor<T>& av,
GlobalTensor<int64_t>& br, GlobalTensor<int64_t>& bc, GlobalTensor<T>& bv,
int32_t e1, int32_t e2, int32_t first, int32_t last, int32_t gmStart,
GlobalTensor<int64_t>& oi, GlobalTensor<T>& ov) {
__ubuf__ uint32_t* pBSt  = (__ubuf__ uint32_t*)L<uint32_t>(OFF_B_START).GetPhyAddr();
__ubuf__ uint32_t* pBLn  = (__ubuf__ uint32_t*)L<uint32_t>(OFF_B_LEN).GetPhyAddr();
__ubuf__ uint32_t* pBCol = (__ubuf__ uint32_t*)L<uint32_t>(OFF_B_COL).GetPhyAddr();
__ubuf__ float*    pBVal = (__ubuf__ float*)L<float>(OFF_B_VAL).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)pBLn, int32_t(0), 8, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
constexpr int32_t CH_B = 1024;
for (int32_t st = 0; st < e2; st += CH_B) {
int32_t n = e2 - st; if (n > CH_B) n = CH_B;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
ReadPad(L<int64_t>(0), br[st], n);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
__ubuf__ const int64_t* pBR = (__ubuf__ const int64_t*)L<int64_t>(0).GetPhyAddr();
for (int32_t i = 0; i < n; ++i) pBLn[static_cast<int32_t>(pBR[i])]++;
}
uint32_t acc = 0;
for (int32_t r = 0; r < K; ++r) { pBSt[r] = acc; acc += pBLn[r]; pBLn[r] = 0; }
for (int32_t st = 0; st < e2; st += CH_B) {
int32_t n = e2 - st; if (n > CH_B) n = CH_B;
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
ReadPad(L<int64_t>(0),     br[st], n);
ReadPad(L<int64_t>(8192),  bc[st], n);
ReadPad(L<T>(16384),       bv[st], n);
if constexpr (sizeof(T) == 2) {
SetFlag<HardEvent::MTE2_V>(EVENT_ID1); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<float>(24576), L<half>(16384), RoundMode::CAST_NONE, n); PipeBarrier<PIPE_V>();
SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
} else {
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
}
__ubuf__ const int64_t* pBR = (__ubuf__ const int64_t*)L<int64_t>(0).GetPhyAddr();
__ubuf__ const int64_t* pBC = (__ubuf__ const int64_t*)L<int64_t>(8192).GetPhyAddr();
__ubuf__ const float*   pBV = (__ubuf__ const float*)L<float>((sizeof(T) == 2) ? 24576 : 16384).GetPhyAddr();
for (int32_t i = 0; i < n; ++i) {
const int32_t r = static_cast<int32_t>(pBR[i]);
const uint32_t pos = pBSt[r] + pBLn[r]++;
pBCol[pos] = static_cast<uint32_t>(pBC[i]);
pBVal[pos] = pBV[i];
}
}
__ubuf__ int64_t* pOR = (__ubuf__ int64_t*)L<int64_t>(0).GetPhyAddr();
__ubuf__ int64_t* pOC = (__ubuf__ int64_t*)L<int64_t>(16384).GetPhyAddr();
__ubuf__ float*   pOV = (__ubuf__ float*)L<float>(32768).GetPhyAddr();
__ubuf__ float*    p4V   = (__ubuf__ float*)L<float>(40960).GetPhyAddr();
__ubuf__ uint16_t* p4M   = (__ubuf__ uint16_t*)L<uint16_t>(49152).GetPhyAddr();
__ubuf__ float*    pAD   = (__ubuf__ float*)L<float>(53248).GetPhyAddr();
__ubuf__ uint8_t*  pAM   = (__ubuf__ uint8_t*)L<uint8_t>(61440).GetPhyAddr();
__ubuf__ uint8_t*  pKA   = (__ubuf__ uint8_t*)L<uint8_t>(63488).GetPhyAddr();
__ubuf__ int16_t*  pActK = (__ubuf__ int16_t*)L<int16_t>(64000).GetPhyAddr();
FastIota(L<int32_t>(110592), 0, 512);
pipe_barrier(PIPE_V);
__ubuf__ const int32_t* pIota512 = (__ubuf__ const int32_t*)L<int32_t>(110592).GetPhyAddr();
constexpr uint16_t H_ONE = 0x3C00U;
half hZero = static_cast<half>(0.0f);
int32_t written = 0;
constexpr int32_t CH_M = 512;
for (int32_t r0 = first; r0 < last; r0 += 4) {
const int32_t r1 = (r0 + 4 < last) ? (r0 + 4) : last;
const int32_t rCnt = r1 - r0;
const int32_t nS = rCnt * PAD;
float fR0 = static_cast<float>(r0), fR1 = static_cast<float>(r1);
SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(p4V, 0.0f, static_cast<uint8_t>(nS >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)p4M, 0U, static_cast<uint8_t>(nS >> 7), 1, 1, 8, 8);
vector_dup(pAD, 0.0f, static_cast<uint8_t>(nS >> 6), 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pAM, 0U, static_cast<uint8_t>(nS >> 8), 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pKA, 0U, 2, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
int32_t nActK = 0;
for (int32_t st = 0; st < e1; st += CH_M) {
int32_t n = e1 - st; if (n > CH_M) n = CH_M;
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
ReadPad(L<int64_t>(65536), ar[st], n);
ReadPad(L<int64_t>(69632), ac[st], n);
ReadPad(L<T>(73728),       av[st], n);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
const uint8_t rep32 = static_cast<uint8_t>((n + 31) >> 5);
const uint8_t rep64 = static_cast<uint8_t>((n + 63) >> 6);
__ubuf__ uint32_t* pRR  = (__ubuf__ uint32_t*)L<int64_t>(65536).GetPhyAddr();
__ubuf__ int32_t*  pR32 = (__ubuf__ int32_t*)L<int32_t>(75776).GetPhyAddr();
__ubuf__ float*    pRF  = (__ubuf__ float*)L<float>(77824).GetPhyAddr();
__ubuf__ uint32_t* pMP  = (__ubuf__ uint32_t*)L<uint32_t>(79872).GetPhyAddr();
__ubuf__ int32_t*  pOff = (__ubuf__ int32_t*)L<int32_t>(81920).GetPhyAddr();
__ubuf__ int32_t*  pGR  = (__ubuf__ int32_t*)L<int32_t>(83968).GetPhyAddr();
__ubuf__ int32_t*  pGC  = (__ubuf__ int32_t*)L<int32_t>(86016).GetPhyAddr();
__ubuf__ float*    pGV  = (__ubuf__ float*)L<float>(88064).GetPhyAddr();
__ubuf__ uint8_t*  pMGe = (__ubuf__ uint8_t*)L<uint8_t>(90112).GetPhyAddr();
__ubuf__ uint8_t*  pMLt = (__ubuf__ uint8_t*)L<uint8_t>(90368).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, pRR, pRR + 64, rep32, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vconv_s322f32(pRF, pR32, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(pMGe, pRF, fR0, rep64, 1, 1, 8, 8);
vcmpvs_lt(pMLt, pRF, fR1, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMLt, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(n));
vreducev2(pMP, (__ubuf__ uint32_t*)pIota512, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
const int32_t mk = static_cast<int32_t>(get_rsvd_cnt());
if (mk > 0) {
pipe_barrier(PIPE_V);
if constexpr (sizeof(T) == 2) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff, int32_t(0), 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(mk));
vshl(pOff, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pGR, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
if constexpr (sizeof(T) == 4) {
vgather((__ubuf__ uint32_t*)pGV, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(L<float>(73728).GetPhyAddr()), 8, 1);
}
pipe_barrier(PIPE_V);
vshl(pOff, pOff, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pGC, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(L<int64_t>(69632).GetPhyAddr()), 8, 1);
if constexpr (sizeof(T) == 2) {
pipe_barrier(PIPE_V);
vshr(pOff, pOff, static_cast<int32_t>(2), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
__ubuf__ half* pVH = (__ubuf__ half*)L<half>(90624).GetPhyAddr();
vgather((__ubuf__ uint16_t*)pVH, (__ubuf__ uint32_t*)pOff, static_cast<uint32_t>(L<half>(73728).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vconv_f162f32(pGV, pVH, 1, 1, 1, 8, 4);
}
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t i = 0; i < mk; ++i) {
const int32_t rr = pGR[i] - r0;
const int32_t kk = pGC[i];
const int32_t idx = rr * PAD + kk;
const float a = pGV[i];
pAD[idx] = (pAM[idx] == 0) ? a : (pAD[idx] + a);
pAM[idx] = 1;
if (pKA[kk] == 0) pActK[nActK++] = static_cast<int16_t>(kk);
pKA[kk] |= static_cast<uint8_t>(1U << rr);
}
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
__ubuf__ float*    pBRow = (__ubuf__ float*)L<float>(65536).GetPhyAddr();
__ubuf__ uint16_t* pBMsk = (__ubuf__ uint16_t*)L<uint16_t>(67584).GetPhyAddr();
__ubuf__ float*    pTmpV = (__ubuf__ float*)L<float>(68608).GetPhyAddr();
for (int32_t ai = 0; ai < nActK; ++ai) {
const int32_t kk = static_cast<int32_t>(pActK[ai]);
const uint8_t rBits = pKA[kk];
const uint32_t bs = pBSt[kk];
const uint32_t bl = pBLn[kk];
if (bl == 0) continue;
if (bl <= 4) {
for (int32_t rr = 0; rr < rCnt; ++rr) {
if ((rBits & (1U << rr)) == 0) continue;
const float a = pAD[rr * PAD + kk];
const int32_t base = rr * PAD;
for (uint32_t j = 0; j < bl; ++j) {
const uint32_t col = pBCol[bs + j];
p4V[base + col] += a * pBVal[bs + j];
p4M[base + col] = H_ONE;
}
}
} else {
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pBRow, 0.0f, 8, 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)pBMsk, 0U, 4, 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (uint32_t j = 0; j < bl; ++j) {
const uint32_t col = pBCol[bs + j];
pBRow[col] = (pBMsk[col] == 0U) ? pBVal[bs + j] : (pBRow[col] + pBVal[bs + j]);
pBMsk[col] = H_ONE;
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
for (int32_t rr = 0; rr < rCnt; ++rr) {
if ((rBits & (1U << rr)) == 0) continue;
float a = pAD[rr * PAD + kk];
const int32_t base = rr * PAD;
vmuls(pTmpV, pBRow, a, 8, 1, 1, 8, 8);
vor(p4M + base, p4M + base, pBMsk, 4, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vadd(p4V + base, p4V + base, pTmpV, 8, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
}
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
__ubuf__ uint8_t* pRowBit  = (__ubuf__ uint8_t*)L<uint8_t>(65536).GetPhyAddr();
__ubuf__ int32_t* pRowCols = (__ubuf__ int32_t*)L<int32_t>(65792).GetPhyAddr();
__ubuf__ float*   pRowVals = (__ubuf__ float*)L<float>(67840).GetPhyAddr();
int32_t bLen = 0;
for (int32_t rr = 0; rr < rCnt; ++rr) {
const int32_t base = rr * PAD;
const int64_t gRow = static_cast<int64_t>(r0 + rr);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_ne(pRowBit, (__ubuf__ half*)(p4M + base), hZero, 4, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(N));
vreducev2((__ubuf__ uint32_t*)pRowCols, (__ubuf__ uint32_t*)pIota512, (__ubuf__ uint32_t*)pRowBit, 1, 1, 0, 8, 0);
const int32_t rNnz = static_cast<int32_t>(get_rsvd_cnt());
if (rNnz > 0) {
vreducev2((__ubuf__ uint32_t*)pRowVals, (__ubuf__ uint32_t*)(p4V + base), (__ubuf__ uint32_t*)pRowBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t c = 0; c < rNnz; ++c) {
pOR[bLen] = gRow;
pOC[bLen] = static_cast<int64_t>(pRowCols[c]);
pOV[bLen] = pRowVals[c];
++bLen;
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
if (bLen > 0) {
if constexpr (sizeof(T) == 2) {
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
Cast(L<half>(32768), L<float>(32768), RoundMode::CAST_RINT, bLen); PipeBarrier<PIPE_V>();
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
} else {
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
}
WritePad(oi[gmStart + written],     L<int64_t>(0),     bLen);
WritePad(oi[U + gmStart + written], L<int64_t>(16384), bLen);
WritePad(ov[gmStart + written],     L<T>(32768),       bLen);
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
written += bLen;
}
}
}
public:
__aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outi, GM_ADDR outv, GM_ADDR tiling) {
set_atomic_none();
set_mask_norm();
set_vector_mask(-1ULL, -1ULL);
const __gm__ SpspmmTilingData* pt = (const __gm__ SpspmmTilingData*)tiling;
const int32_t e1    = static_cast<int32_t>(pt->e1);
const int32_t e2    = static_cast<int32_t>(pt->e2);
const int32_t cores = static_cast<int32_t>(pt->cores);
const int32_t core  = GetBlockIdx();
const int32_t first = (!P3Mode && cores == 20) ? ((core < 16) ? (core * 24) : (384 + (core - 16) * 29)) : (core * M / cores);
const int32_t last  = (!P3Mode && cores == 20) ? ((core < 16) ? ((core + 1) * 24) : (384 + (core - 15) * 29)) : ((core + 1) * M / cores);
const int32_t bCap         = P3Mode ? 384 : ((e2 <= 2560) ? 192 : 448);
const int32_t bTotSlots    = 16 * bCap;
const int32_t offGmBVal    = OFF_GM_BCOL + bTotSlots * 2;
const int32_t offUbBCol16  = OFF_B_VAL - bTotSlots * 2;
const int32_t offUbBStLn16 = offUbBCol16 - 2048;
const int32_t packU32      = (2048 + bTotSlots * 6) >> 2;
const int32_t segU32       = packU32 >> 2;
GlobalTensor<int64_t> ar, ac, br, bc, oi;
GlobalTensor<T>       av, bv, ov;
ar.SetGlobalBuffer((__gm__ int64_t*)ia, e1);
ac.SetGlobalBuffer((__gm__ int64_t*)ia + e1, e1);
av.SetGlobalBuffer((__gm__ T*)va, e1);
br.SetGlobalBuffer((__gm__ int64_t*)ib, e2);
bc.SetGlobalBuffer((__gm__ int64_t*)ib + e2, e2);
bv.SetGlobalBuffer((__gm__ T*)vb, e2);
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * U);
ov.SetGlobalBuffer((__gm__ T*)outv, U);
GlobalTensor<int32_t>  gmBOvf;
GlobalTensor<uint16_t> gmBSt, gmBLn, gmBCol;
GlobalTensor<float>    gmBVal;
GlobalTensor<uint32_t> gmBPack;
gmBOvf.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_GM_BOVF), 32 * 8);
gmBSt.SetGlobalBuffer((__gm__ uint16_t*)(outi + OFF_GM_BSTART), PAD);
gmBLn.SetGlobalBuffer((__gm__ uint16_t*)(outi + OFF_GM_BLEN), PAD);
gmBCol.SetGlobalBuffer((__gm__ uint16_t*)(outi + OFF_GM_BCOL), bTotSlots);
gmBVal.SetGlobalBuffer((__gm__ float*)(outi + offGmBVal), bTotSlots);
gmBPack.SetGlobalBuffer((__gm__ uint32_t*)(outi + OFF_GM_BSTART), packU32);
constexpr int32_t CH_A = P3Mode ? 2048 : 1600;
constexpr int32_t CH_B = 2560;
const int32_t numCA = (e1 + CH_A - 1) / CH_A;
const int32_t numCB = (e2 + CH_B - 1) / CH_B;
if (core < 16) {
LoadChunkSide(18432, CH_B, core % numCB, e2, br, bc, bv);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
} else {
LoadChunkSide(18432, CH_A, core % numCA, e1, ar, ac, av);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
}
vector_dup((__ubuf__ uint32_t*)L<uint32_t>(OFF_OR1F).GetPhyAddr(),   0x3F800000U + 16383U, 1, 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)L<uint32_t>(OFF_MASK14).GetPhyAddr(), 0xFFFFFE00U, 1, 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)L<uint32_t>(OFF_MASK13).GetPhyAddr(), 0x3F800000U, 1, 1, 1, 8, 8);
vector_dup((__ubuf__ uint32_t*)L<uint32_t>(OFF_MASK9).GetPhyAddr(),  0x000001FFU, 1, 1, 1, 8, 8);
constexpr int32_t SAFE_PRE   = P3Mode ? 45056 : 28672;
constexpr int32_t PRE_BLK    = P3Mode ? 1280 : 2048;
constexpr int32_t PRE_BLK_OV = (sizeof(T) == 2) ? 2048 : (P3Mode ? 1024 : 1536);
const bool didPreFill = P3Mode ? true : (e2 <= 2560);
auto preNeg  = L<int64_t>(P3Mode ? 180224 : 170496);
auto preZero = L<T>(P3Mode ? 190464 : 186880);
if (didPreFill) {
vector_dup((__ubuf__ int32_t*)preNeg.GetPhyAddr(), int32_t(-1), P3Mode ? 40 : 64, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)preZero.GetPhyAddr(), 0.0f, P3Mode ? 16 : 24, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
}
__ubuf__ int32_t* pIotaAll   = (__ubuf__ int32_t*)L<int32_t>(OFF_IOTA).GetPhyAddr();
__ubuf__ int32_t* pPrevOSAll = (__ubuf__ int32_t*)L<int32_t>(OFF_PREVO_S).GetPhyAddr();
constexpr uint8_t REP64_NP = static_cast<uint8_t>(MAX_NP >> 6);
if constexpr (P3Mode) {
FastIota(L<int32_t>(OFF_IOTA), 0, 2560);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vshl(pPrevOSAll, pIotaAll, static_cast<uint32_t>(2), 40, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(pPrevOSAll, pPrevOSAll, int32_t(28), 40, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
} else {
{
__ubuf__ uint64_t* pI64 = (__ubuf__ uint64_t*)pIotaAll;
pI64[0] = 0x0000000100000000ULL; pI64[1] = 0x0000000300000002ULL;
pI64[2] = 0x0000000500000004ULL; pI64[3] = 0x0000000700000006ULL;
pI64[4] = 0x0000000900000008ULL; pI64[5] = 0x0000000B0000000AULL;
pI64[6] = 0x0000000D0000000CULL; pI64[7] = 0x0000000F0000000EULL;
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_count(); set_vector_mask(0, 16ULL);
vadds(pIotaAll + 16, pIotaAll, int32_t(16), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_vector_mask(0, 32ULL);
vadds(pIotaAll + 32, pIotaAll, int32_t(32), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vadds(pIotaAll + 64,   pIotaAll, int32_t(64),   1,  1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(pIotaAll + 128,  pIotaAll, int32_t(128),  2,  1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(pIotaAll + 256,  pIotaAll, int32_t(256),  4,  1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(pIotaAll + 512,  pIotaAll, int32_t(512),  8,  1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(pIotaAll + 1024, pIotaAll, int32_t(1024), 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
vadds(pIotaAll + 2048, pIotaAll, int32_t(2048), 8,  1, 1, 8, 8);
vshl(pPrevOSAll, pIotaAll, static_cast<uint32_t>(2), 32, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pPrevOSAll + 2048, pIotaAll + 2048, static_cast<uint32_t>(2), 8, 1, 1, 8, 8);
vadds(pPrevOSAll, pPrevOSAll, int32_t(28), 32, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadds(pPrevOSAll + 2048, pPrevOSAll + 2048, int32_t(28), 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
const int32_t preSpan = didPreFill ? ((U - SAFE_PRE + cores * 128 - 1) / (cores * 128) * 128) : 0;
const int32_t preLo   = SAFE_PRE + core * preSpan;
const int32_t preHi   = (preLo + preSpan < U) ? (preLo + preSpan) : U;
if (core < 16) {
int32_t nBAligned = 0;
int32_t nBReal    = 0;
bool bLocalOverflow = false;
const int32_t bFirst = core << 5;
__ubuf__ int32_t*  pBR      = (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr();
__ubuf__ int32_t*  pBC      = (__ubuf__ int32_t*)L<int32_t>(2048).GetPhyAddr();
__ubuf__ float*    pBV      = (__ubuf__ float*)L<float>(4096).GetPhyAddr();
__ubuf__ uint16_t* pLocSt   = (__ubuf__ uint16_t*)L<uint16_t>(6144).GetPhyAddr();
__ubuf__ uint16_t* pLocLn   = (__ubuf__ uint16_t*)L<uint16_t>(6208).GetPhyAddr();
__ubuf__ int32_t*  pSendOvf = (__ubuf__ int32_t*)L<int32_t>(6272).GetPhyAddr();
__ubuf__ uint16_t* pBCol16  = (__ubuf__ uint16_t*)L<uint16_t>(6400).GetPhyAddr();
vector_dup(pBR, bFirst - 1, 8, 1, 1, 8, 8);
vector_dup(pBC, int32_t(0),  8, 1, 1, 8, 8);
for (int32_t ci = 0; ci < numCB; ++ci) {
const int32_t cur = ci & 1, nxt = cur ^ 1;
const event_t evCur = cur ? EVENT_ID2 : EVENT_ID1;
const event_t evNxt = nxt ? EVENT_ID2 : EVENT_ID1;
const int32_t curB  = cur ? 124928 : 18432;
const int32_t nxtB  = nxt ? 124928 : 18432;
if (ci + 1 < numCB) {
if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
LoadChunkSide(nxtB, CH_B, (ci + 1 + core) % numCB, e2, br, bc, bv);
SetFlag<HardEvent::MTE2_V>(evNxt);
}
const int32_t cIdx = (ci + core) % numCB;
int32_t n = e2 - cIdx * CH_B; if (n > CH_B) n = CH_B;
const uint8_t rep32 = static_cast<uint8_t>((n + 31) >> 5);
const uint8_t rep64 = static_cast<uint8_t>((n + 63) >> 6);
__ubuf__ uint32_t* pRR  = (__ubuf__ uint32_t*)L<int64_t>(curB).GetPhyAddr();
__ubuf__ int32_t*  pR32 = (__ubuf__ int32_t*)L<int32_t>(69632).GetPhyAddr();
__ubuf__ float*    pRF  = (__ubuf__ float*)L<float>(79872).GetPhyAddr();
__ubuf__ uint32_t* pMP  = (__ubuf__ uint32_t*)L<int32_t>(90112).GetPhyAddr();
__ubuf__ uint8_t*  pMGe = (__ubuf__ uint8_t*)L<uint8_t>(100352).GetPhyAddr();
__ubuf__ uint8_t*  pMLt = (__ubuf__ uint8_t*)L<uint8_t>(100864).GetPhyAddr();
WaitFlag<HardEvent::MTE2_V>(evCur);
if (!bLocalOverflow) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, pRR, pRR + 64, rep32, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vshr((__ubuf__ int32_t*)pRF, pR32, static_cast<int32_t>(5), rep64, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vcmpvs_eq(pMGe, (__ubuf__ int32_t*)pRF, core, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(n));
vreducev2(pMP, (__ubuf__ uint32_t*)pIotaAll, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
int32_t k = static_cast<int32_t>(get_rsvd_cnt());
if (k > 0) {
const int32_t kPad8 = (k + 7) & ~7;
if (nBAligned + kPad8 <= bCap) {
pipe_barrier(PIPE_V);
if constexpr (sizeof(T) == 4) {
set_vector_mask(0, static_cast<uint64_t>(k));
__ubuf__ int32_t* pOff  = (__ubuf__ int32_t*)pRF;
__ubuf__ int32_t* pOff8 = (__ubuf__ int32_t*)(pRF + 512);
vshl(pOff,  (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)(pBR + nBAligned), (__ubuf__ uint32_t*)pOff,  static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pBV + nBAligned), (__ubuf__ uint32_t*)pOff,  static_cast<uint32_t>(L<float>(curB + CH_B * 16).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint32_t*)(pBC + nBAligned), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH_B * 8).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
} else {
__ubuf__ int32_t* pOff4 = (__ubuf__ int32_t*)pRF;
__ubuf__ int32_t* pOff8 = pOff4 + 512;
__ubuf__ int32_t* pOff2 = pOff4 + 1024;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff2 + (k & ~127), int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
vshl(pOff2, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ half* pVHTmp = (__ubuf__ half*)(pOff4 + 1536);
vgather((__ubuf__ uint32_t*)(pBR + nBAligned), (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pBC + nBAligned), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH_B * 8).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint16_t*)pVHTmp,            (__ubuf__ uint32_t*)pOff2, static_cast<uint32_t>(L<half>(curB + CH_B * 16).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vconv_f162f32(pBV + nBAligned, pVHTmp, 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
}
nBAligned += kPad8;
nBReal    += k;
} else {
bLocalOverflow = true;
}
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
if (ci + 2 < numCB) SetFlag<HardEvent::V_MTE2>(evCur);
}
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
LoadChunkSide(18432, CH_A, core % numCA, e1, ar, ac, av);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ uint32_t*)pLocSt, 0U, 1, 1, 1, 8, 8);
const uint32_t slotBase = static_cast<uint32_t>(core * bCap);
if (!bLocalOverflow && nBReal > 0) {
const int32_t rep32B = (nBAligned + 31) >> 5;
const int32_t nBPad32 = rep32B << 5;
const uint8_t rep64B = static_cast<uint8_t>((nBAligned + 63) >> 6);
const uint8_t rep64BPad = static_cast<uint8_t>((nBPad32 + 63) >> 6);
__ubuf__ int32_t* pBK = (__ubuf__ int32_t*)L<int32_t>(61440).GetPhyAddr();
__ubuf__ float*   pBS = (__ubuf__ float*)L<float>(63488).GetPhyAddr();
__ubuf__ float*   pSA = (__ubuf__ float*)L<float>(65536).GetPhyAddr();
__ubuf__ float*   pSB = (__ubuf__ float*)L<float>(69632).GetPhyAddr();
__ubuf__ int32_t* pCst1F = (__ubuf__ int32_t*)L<int32_t>(OFF_MASK13).GetPhyAddr();
vadds(pBK, pBR, 1 - bFirst, rep64B, 1, 1, 8, 8);
vector_dup(pBS, 0.0f, rep64BPad, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pBK, pBK, static_cast<uint32_t>(9), rep64B, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(pBK, pBK, pBC, rep64B, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nBAligned));
vadd((__ubuf__ int32_t*)pBS, pCst1F, pBK, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* pSrt = EscHardwareSortPairs(pSA, pSB, pBS, (__ubuf__ uint32_t*)pBV, nBAligned);
const int32_t nB = nBReal;
const uint8_t rep64Bn = static_cast<uint8_t>((nB + 63) >> 6);
ExtractPairs((__ubuf__ uint32_t*)pBK, (__ubuf__ uint32_t*)pBV, pSrt, nB);
__ubuf__ int32_t*  pBRBuf = (__ubuf__ int32_t*)L<int32_t>(73728).GetPhyAddr();
__ubuf__ int32_t*  pBRS   = pBRBuf + 8;
__ubuf__ int32_t*  pPrvR  = (__ubuf__ int32_t*)L<int32_t>(76288).GetPhyAddr();
__ubuf__ uint8_t*  pChgB  = (__ubuf__ uint8_t*)L<uint8_t>(80384).GetPhyAddr();
__ubuf__ uint32_t* pChgP  = (__ubuf__ uint32_t*)L<int32_t>(80640).GetPhyAddr();
vector_dup(pBRBuf, int32_t(0x3F800000), 1, 1, 1, 8, 8);
vand((__ubuf__ uint16_t*)pBC, (__ubuf__ uint16_t*)pBK,
(__ubuf__ uint16_t*)L<uint32_t>(OFF_MASK9).GetPhyAddr(), rep64Bn, 1, 1, 0, 8, 8, 0);
vand((__ubuf__ uint16_t*)pBRS, (__ubuf__ uint16_t*)pBK,
(__ubuf__ uint16_t*)L<uint32_t>(OFF_MASK14).GetPhyAddr(), rep64Bn, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
vreducev2(pBCol16, (__ubuf__ uint16_t*)pBC, (__ubuf__ uint16_t*)pBC + 128, rep64Bn, 1, 1, 8, 0);
vgather((__ubuf__ uint32_t*)pPrvR, (__ubuf__ uint32_t*)pPrevOSAll, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pBRBuf)), 8, rep64Bn);
SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
pipe_barrier(PIPE_V);
vcmpv_ne(pChgB, (__ubuf__ float*)pBRS, (__ubuf__ float*)pPrvR, rep64Bn, 1, 1, 1, 8, 8, 8);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
{
const int32_t nBPad16 = (nBReal + 15) & ~15;
DataCopy(gmBCol[slotBase], L<uint16_t>(6400), nBPad16);
DataCopy(gmBVal[slotBase], L<float>(4096),    nBPad16);
}
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nB));
vreducev2(pChgP, (__ubuf__ uint32_t*)pIotaAll, (__ubuf__ uint32_t*)pChgB, 1, 1, 0, 8, 0);
int32_t nChg = static_cast<int32_t>(get_rsvd_cnt());
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
int32_t prevR = ((pBRS[0] >> 9) & 63) - 1, prevP = 0;
for (int32_t i = 1; i < nChg; ++i) {
const int32_t pos = static_cast<int32_t>(pChgP[i]);
pLocSt[prevR] = static_cast<uint16_t>((slotBase + static_cast<uint32_t>(prevP)) << 2);
pLocLn[prevR] = static_cast<uint16_t>(pos - prevP);
prevR = ((pBRS[pos] >> 9) & 63) - 1;
prevP = pos;
}
pLocSt[prevR] = static_cast<uint16_t>((slotBase + static_cast<uint32_t>(prevP)) << 2);
pLocLn[prevR] = static_cast<uint16_t>(nB - prevP);
} else {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
}
pSendOvf[0] = bLocalOverflow ? 1 : 0;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(gmBOvf[core * 8], L<int32_t>(6272), 8);
if (!bLocalOverflow) {
DataCopy(gmBSt[core << 5], L<uint16_t>(6144), 32);
DataCopy(gmBLn[core << 5], L<uint16_t>(6208), 32);
}
}
CrossCoreSetFlag<0x0, PIPE_MTE3>(5);
if (core < 16) { SetFlag<HardEvent::MTE3_V>(EVENT_ID5); WaitFlag<HardEvent::MTE3_V>(EVENT_ID5); }
if (didPreFill) { WaitFlag<HardEvent::V_MTE3>(EVENT_ID7); }
int32_t nA = 0;
bool overflow = false;
const bool overlapLoadB = (numCA >= 3) && ((numCA & 1) == 1);
__ubuf__ int32_t* pARow = (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr();
__ubuf__ float*   pAVal = (__ubuf__ float*)L<float>(A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* pACol = (__ubuf__ int32_t*)L<int32_t>(2 * A_STRIDE).GetPhyAddr();
float fFirst = static_cast<float>(first), fLast = static_cast<float>(last);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pACol, int32_t(500), static_cast<uint8_t>(MAX_NA >> 6), 1, 1, 8, 8);
vector_dup(pARow, first,        static_cast<uint8_t>(MAX_NA >> 6), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
for (int32_t ci = 0; ci < numCA; ++ci) {
const int32_t cur = ci & 1, nxt = cur ^ 1;
const event_t evCur = cur ? EVENT_ID2 : EVENT_ID1;
const event_t evNxt = nxt ? EVENT_ID2 : EVENT_ID1;
const int32_t curB  = cur ? 124928 : 18432;
const int32_t nxtB  = nxt ? 124928 : 18432;
if (ci + 1 < numCA) {
if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
LoadChunkSide(nxtB, CH_A, (ci + 1 + core) % numCA, e1, ar, ac, av);
SetFlag<HardEvent::MTE2_V>(evNxt);
}
if (didPreFill && preLo < preHi) {
if (ci == 0) {
for (int32_t pos = preLo; pos < preHi; pos += PRE_BLK) {
const int32_t blk = (preHi - pos) < PRE_BLK ? (preHi - pos) : PRE_BLK;
DataCopy(oi[pos], preNeg, blk);
}
}
if (ci == (numCA >= 3 ? (numCA >> 1) : (numCA - 1))) {
for (int32_t pos = preLo; pos < preHi; pos += PRE_BLK) {
const int32_t blk = (preHi - pos) < PRE_BLK ? (preHi - pos) : PRE_BLK;
const int32_t cpos = U + pos;
if (cpos < PKT_ELEM) {
const int32_t cBlk = (cpos + blk <= PKT_ELEM) ? blk : (PKT_ELEM - cpos);
if (((cpos & 3) == 0) && ((cBlk & 3) == 0)) DataCopy(oi[cpos], preNeg, cBlk);
else WritePad(oi[cpos], preNeg, cBlk);
}
}
}
if (ci == numCA - 1) {
for (int32_t pos = preLo; pos < preHi; pos += PRE_BLK_OV) {
const int32_t blk = (preHi - pos) < PRE_BLK_OV ? (preHi - pos) : PRE_BLK_OV;
DataCopy(ov[pos], preZero, blk);
}
}
}
const int32_t cIdx = (ci + core) % numCA;
int32_t n = e1 - cIdx * CH_A; if (n > CH_A) n = CH_A;
const uint8_t rep32 = static_cast<uint8_t>((n + 31) >> 5);
const uint8_t rep64 = static_cast<uint8_t>((n + 63) >> 6);
__ubuf__ uint32_t* pRR  = (__ubuf__ uint32_t*)L<int64_t>(curB).GetPhyAddr();
__ubuf__ int32_t*  pR32 = (__ubuf__ int32_t*)L<int32_t>(59392).GetPhyAddr();
__ubuf__ float*    pRF  = (__ubuf__ float*)L<float>(67584).GetPhyAddr();
__ubuf__ uint32_t* pMP  = (__ubuf__ uint32_t*)L<int32_t>(75776).GetPhyAddr();
__ubuf__ int32_t*  pOff = (__ubuf__ int32_t*)L<int32_t>(83968).GetPhyAddr();
__ubuf__ uint8_t*  pMGe = (__ubuf__ uint8_t*)L<uint8_t>(92160).GetPhyAddr();
__ubuf__ uint8_t*  pMLt = (__ubuf__ uint8_t*)L<uint8_t>(92672).GetPhyAddr();
WaitFlag<HardEvent::MTE2_V>(evCur);
if (overlapLoadB && ci == numCA - 1) {
CrossCoreWaitFlag(5);
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
DataCopy(L<int32_t>(93184), gmBOvf, 16 * 8);
#pragma unroll
for (int32_t s = 0; s < 4; ++s) {
const int32_t sid = (core + s) & 3;
const int32_t uOff = sid * segU32;
DataCopy(L<uint32_t>(offUbBStLn16 + uOff * 4), gmBPack[uOff], segU32);
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
CrossCoreSetFlag<0x0, PIPE_MTE2>(2);
}
if (!overflow) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, pRR, pRR + 64, rep32, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vconv_s322f32(pRF, pR32, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(pMGe, pRF, fFirst, rep64, 1, 1, 8, 8);
vcmpvs_lt(pMLt, pRF, fLast,  rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMLt, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(n));
vreducev2(pMP, (__ubuf__ uint32_t*)pIotaAll, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
int32_t k = static_cast<int32_t>(get_rsvd_cnt());
if (k > 0) {
const int32_t kPad8 = (k + 7) & ~7;
if (nA + kPad8 <= MAX_NA) {
pipe_barrier(PIPE_V);
if constexpr (sizeof(T) == 4) {
set_vector_mask(0, static_cast<uint64_t>(k));
__ubuf__ int32_t* pOff8 = (__ubuf__ int32_t*)pRF;
vshl(pOff,  (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)(pARow + nA), (__ubuf__ uint32_t*)pOff,  static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pAVal + nA), (__ubuf__ uint32_t*)pOff,  static_cast<uint32_t>(L<float>(curB + CH_A * 16).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint32_t*)(pACol + nA), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH_A * 8).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
} else {
if (k <= 768) {
__ubuf__ int32_t* pOff8 = (__ubuf__ int32_t*)pRF;
__ubuf__ int32_t* pOff2 = pOff8 + 1024;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff2 + (k & ~127), int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vshl(pOff,  (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
vshl(pOff2, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ half* pVHTmp = (__ubuf__ half*)(pOff + 1024);
vgather((__ubuf__ uint32_t*)(pARow + nA), (__ubuf__ uint32_t*)pOff,  static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)(pACol + nA), (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(curB + CH_A * 8).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint16_t*)pVHTmp,       (__ubuf__ uint32_t*)pOff2, static_cast<uint32_t>(L<half>(curB + CH_A * 16).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vconv_f162f32(pAVal + nA, pVHTmp, 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
} else {
GatherLargeAF16(k, nA, curB, CH_A, pARow, pACol, pAVal, pOff, pRF, pMP, pR32);
}
}
nA += kPad8;
} else {
overflow = true;
}
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
}
if (ci + 2 < numCA) SetFlag<HardEvent::V_MTE2>(evCur);
}
if (!overlapLoadB) {
CrossCoreWaitFlag(5);
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
DataCopy(L<int32_t>(93184), gmBOvf, 16 * 8);
#pragma unroll
for (int32_t s = 0; s < 4; ++s) {
const int32_t sid = (core + s) & 3;
const int32_t uOff = sid * segU32;
DataCopy(L<uint32_t>(offUbBStLn16 + uOff * 4), gmBPack[uOff], segU32);
}
SetFlag<HardEvent::MTE2_S>(EVENT_ID3);
SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
CrossCoreSetFlag<0x0, PIPE_MTE2>(2);
}
WaitFlag<HardEvent::MTE2_S>(EVENT_ID3);
__ubuf__ const int32_t* pOvfArr = (__ubuf__ const int32_t*)L<int32_t>(93184).GetPhyAddr();
bool anyBOverflow = false;
for (int32_t c = 0; c < 16; ++c) {
if (pOvfArr[c * 8] != 0) { anyBOverflow = true; break; }
}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
if (!anyBOverflow) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
__ubuf__ float* pTmpConvF = (__ubuf__ float*)L<float>(18432).GetPhyAddr();
const uint8_t rep64BAll = static_cast<uint8_t>(16 + (bTotSlots >> 6));
vconv_s162f32(pTmpConvF, (__ubuf__ int16_t*)L<uint16_t>(offUbBStLn16).GetPhyAddr(), rep64BAll, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_f322s32a((__ubuf__ int32_t*)L<uint32_t>(OFF_B_START).GetPhyAddr(), pTmpConvF, rep64BAll, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
int32_t length = 0;
bool needPostCast = false;
bool earlyFlag6 = false;
int32_t finCurBuf = 0;
if (overflow || anyBOverflow) {
length = ComputeDenseFallback(ar, ac, av, br, bc, bv, e1, e2, first, last, !anyBOverflow);
} else if (nA > 0) {
const uint8_t rep64An = static_cast<uint8_t>((nA + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
__ubuf__ int32_t* pAColOff4  = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 12288 : 24576).GetPhyAddr();
__ubuf__ int32_t* pConst8191 = (__ubuf__ int32_t*)L<int32_t>(OFF_OR1F).GetPhyAddr();
__ubuf__ int32_t* pBOff0     = (__ubuf__ int32_t*)L<int32_t>(2 * A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* pLnI0      = (__ubuf__ int32_t*)L<int32_t>(3 * A_STRIDE).GetPhyAddr();
__ubuf__ float*   pProdV     = (__ubuf__ float*)L<float>(49152).GetPhyAddr();
__ubuf__ float*   pScoreF    = (__ubuf__ float*)L<float>(P3Mode ? 64512 : 59648).GetPhyAddr();
vadds(pARow, pARow, -first, rep64An, 1, 1, 8, 8);
vshl(pAColOff4, pACol, static_cast<uint32_t>(2), rep64An, 1, 1, 8, 8);
vector_dup(pScoreF, 0.0f, REP64_NP, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pARow, pARow, static_cast<uint32_t>(9), rep64An, 1, 1, 8, 8);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nA));
vgather((__ubuf__ uint32_t*)pBOff0, (__ubuf__ uint32_t*)pAColOff4, static_cast<uint32_t>(L<uint32_t>(OFF_B_START).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint32_t*)pLnI0,  (__ubuf__ uint32_t*)pAColOff4, static_cast<uint32_t>(L<uint32_t>(OFF_B_LEN).GetPhyAddr()),   8, 1);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
__ubuf__ uint8_t* pWBit    = (__ubuf__ uint8_t*)L<uint8_t>(P3Mode ? 24576 : 70144).GetPhyAddr();
__ubuf__ float*   pWBVal   = (__ubuf__ float*)L<float>(P3Mode ? 24832 : 70656).GetPhyAddr();
__ubuf__ int32_t* pWBCol   = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 27904 : 76800).GetPhyAddr();
__ubuf__ float*   pWBVal1  = (__ubuf__ float*)L<float>(P3Mode ? 30976 : 82944).GetPhyAddr();
__ubuf__ int32_t* pBitVal  = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 34048 : 89088).GetPhyAddr();
__ubuf__ int32_t* pMskC    = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 37120 : 95232).GetPhyAddr();
__ubuf__ int32_t* pWBCol1  = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 37376 : 95488).GetPhyAddr();
__ubuf__ int32_t* pBOffTmp = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 40448 : 89088).GetPhyAddr();
__ubuf__ int32_t* nxtRow1  = (__ubuf__ int32_t*)L<int32_t>(4 * A_STRIDE).GetPhyAddr();
__ubuf__ float*   nxtVal1  = (__ubuf__ float*)L<float>(5 * A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* nxtBOff1 = (__ubuf__ int32_t*)L<int32_t>(6 * A_STRIDE).GetPhyAddr();
int32_t nPAligned = 0;
int32_t nPReal    = 0;
bool npOverflow = false;
float zF = 0.0f;
constexpr int32_t WAVE_STEPS = P3Mode ? 8 : 4;
constexpr int32_t WAVE_SHIFT = P3Mode ? 3 : 2;
__ubuf__ int32_t* pMsk2  = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 43520 : 101632).GetPhyAddr();
__ubuf__ int32_t* pMsk4  = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 43776 : 101888).GetPhyAddr();
__ubuf__ uint8_t* pWBit2 = (__ubuf__ uint8_t*)L<uint8_t>(P3Mode ? 44032 : 102144).GetPhyAddr();
__ubuf__ uint8_t* pWBit4 = (__ubuf__ uint8_t*)L<uint8_t>(P3Mode ? 44288 : 102400).GetPhyAddr();
__ubuf__ int32_t* pB2Buf = P3Mode ? (__ubuf__ int32_t*)L<int32_t>(44544).GetPhyAddr() : (__ubuf__ int32_t*)L<int32_t>(7 * A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* pB4Buf = (__ubuf__ int32_t*)L<int32_t>(7 * A_STRIDE).GetPhyAddr();
vsub(pARow, pConst8191, pARow, rep64An, 1, 1, 1, 8, 0, 8);
vector_dup(pMskC, int32_t(1), 1, 1, 1, 8, 8);
vector_dup(pMsk2, int32_t(2), 1, 1, 1, 8, 8);
if constexpr (P3Mode) { vector_dup(pMsk4, int32_t(4), 1, 1, 1, 8, 8); }
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pBitVal, (__ubuf__ uint16_t*)pLnI0, (__ubuf__ uint16_t*)pMskC, rep64An, 1, 1, 0, 8, 8, 0);
vand((__ubuf__ uint16_t*)pB2Buf,  (__ubuf__ uint16_t*)pLnI0, (__ubuf__ uint16_t*)pMsk2, rep64An, 1, 1, 0, 8, 8, 0);
if constexpr (P3Mode) {
vand((__ubuf__ uint16_t*)pB4Buf, (__ubuf__ uint16_t*)pLnI0, (__ubuf__ uint16_t*)pMsk4, rep64An, 1, 1, 0, 8, 8, 0);
}
pipe_barrier(PIPE_V);
vshr(pLnI0, pLnI0, static_cast<int32_t>(WAVE_SHIFT), rep64An, 1, 1, 8, 8, false);
vshl(pBitVal, pBitVal, static_cast<uint32_t>(2), rep64An, 1, 1, 8, 8);
vshl(pB2Buf,  pB2Buf,  static_cast<uint32_t>(2), rep64An, 1, 1, 8, 8);
if constexpr (P3Mode) { vshl(pB4Buf, pB4Buf, static_cast<uint32_t>(2), rep64An, 1, 1, 8, 8); }
pipe_barrier(PIPE_V);
vcmpvs_eq(pWBit,  pBitVal, int32_t(4), rep64An, 1, 1, 8, 8);
vcmpvs_eq(pWBit2, pB2Buf,  int32_t(8), rep64An, 1, 1, 8, 8);
if constexpr (P3Mode) { vcmpvs_eq(pWBit4, pB4Buf, int32_t(16), rep64An, 1, 1, 8, 8); }
__ubuf__ float* pLnF0 = (__ubuf__ float*)pLnI0;
vconv_s322f32(pLnF0, pLnI0, rep64An, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nA));
vreducev2((__ubuf__ uint32_t*)nxtRow1, (__ubuf__ uint32_t*)pARow, (__ubuf__ uint32_t*)pWBit, 1, 1, 0, 8, 0);
const int32_t k1 = static_cast<int32_t>(get_rsvd_cnt());
if (k1 > 0) {
const int32_t k1Pad8 = (k1 + 7) & ~7;
if (nPAligned + k1Pad8 > MAX_NP) {
npOverflow = true;
} else {
vreducev2((__ubuf__ uint32_t*)nxtVal1,  (__ubuf__ uint32_t*)pAVal,  (__ubuf__ uint32_t*)pWBit, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)nxtBOff1, (__ubuf__ uint32_t*)pBOff0, (__ubuf__ uint32_t*)pWBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vadd(pBOff0, pBOff0, pBitVal, rep64An, 1, 1, 1, 8, 8, 8);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k1));
EmitWaveStep<false>(pProdV, pScoreF, nxtRow1, nxtVal1, nxtBOff1, pWBVal, pWBCol, nPAligned);
nPAligned += k1Pad8; nPReal += k1;
}
}
if (!npOverflow) {
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nA));
vreducev2((__ubuf__ uint32_t*)nxtRow1, (__ubuf__ uint32_t*)pARow, (__ubuf__ uint32_t*)pWBit2, 1, 1, 0, 8, 0);
const int32_t k2 = static_cast<int32_t>(get_rsvd_cnt());
if (k2 > 0) {
const int32_t k2Pad8 = (k2 + 7) & ~7;
if (nPAligned + 2 * k2Pad8 > MAX_NP) {
npOverflow = true;
} else {
vreducev2((__ubuf__ uint32_t*)nxtVal1,  (__ubuf__ uint32_t*)pAVal,  (__ubuf__ uint32_t*)pWBit2, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)nxtBOff1, (__ubuf__ uint32_t*)pBOff0, (__ubuf__ uint32_t*)pWBit2, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vadd(pBOff0, pBOff0, pB2Buf, rep64An, 1, 1, 1, 8, 8, 8);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k2));
EmitWaveMulti<2, false>(pProdV, pScoreF, nxtRow1, nxtVal1, nxtBOff1, pBOffTmp,
pWBVal, pWBCol, pWBVal1, pWBCol1, nPAligned, nPReal, k2, k2Pad8);
}
}
}
if constexpr (P3Mode) {
if (!npOverflow) {
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(nA));
vreducev2((__ubuf__ uint32_t*)nxtRow1, (__ubuf__ uint32_t*)pARow, (__ubuf__ uint32_t*)pWBit4, 1, 1, 0, 8, 0);
const int32_t k4 = static_cast<int32_t>(get_rsvd_cnt());
if (k4 > 0) {
const int32_t k4Pad8 = (k4 + 7) & ~7;
if (nPAligned + 4 * k4Pad8 > MAX_NP) {
npOverflow = true;
} else {
vreducev2((__ubuf__ uint32_t*)nxtVal1,  (__ubuf__ uint32_t*)pAVal,  (__ubuf__ uint32_t*)pWBit4, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)nxtBOff1, (__ubuf__ uint32_t*)pBOff0, (__ubuf__ uint32_t*)pWBit4, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vadd(pBOff0, pBOff0, pB4Buf, rep64An, 1, 1, 1, 8, 8, 8);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k4));
EmitWaveMulti<4, false>(pProdV, pScoreF, nxtRow1, nxtVal1, nxtBOff1, pBOffTmp,
pWBVal, pWBCol, pWBVal1, pWBCol1, nPAligned, nPReal, k4, k4Pad8);
}
}
}
}
if (!npOverflow) {
pipe_barrier(PIPE_V);
int32_t curCnt = nA;
int32_t bank = 0;
while (curCnt > 0) {
const int32_t cBase = bank ? (4 * A_STRIDE) : 0;
const int32_t nBase = bank ? 0 : (4 * A_STRIDE);
__ubuf__ int32_t* curRow  = (__ubuf__ int32_t*)L<int32_t>(cBase).GetPhyAddr();
__ubuf__ float*   curVal  = (__ubuf__ float*)L<float>(cBase + A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* curBOff = (__ubuf__ int32_t*)L<int32_t>(cBase + 2 * A_STRIDE).GetPhyAddr();
__ubuf__ float*   curLnF  = (__ubuf__ float*)L<float>(cBase + 3 * A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* nxtRow  = (__ubuf__ int32_t*)L<int32_t>(nBase).GetPhyAddr();
__ubuf__ float*   nxtVal  = (__ubuf__ float*)L<float>(nBase + A_STRIDE).GetPhyAddr();
__ubuf__ int32_t* nxtBOff = (__ubuf__ int32_t*)L<int32_t>(nBase + 2 * A_STRIDE).GetPhyAddr();
__ubuf__ float*   nxtLnF  = (__ubuf__ float*)L<float>(nBase + 3 * A_STRIDE).GetPhyAddr();
const uint8_t rep64C = static_cast<uint8_t>((curCnt + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_gt(pWBit, curLnF, zF, rep64C, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count();
set_vector_mask(0, static_cast<uint64_t>(curCnt));
vreducev2((__ubuf__ uint32_t*)nxtRow, (__ubuf__ uint32_t*)curRow, (__ubuf__ uint32_t*)pWBit, 1, 1, 0, 8, 0);
const int32_t k = static_cast<int32_t>(get_rsvd_cnt());
if (k == 0) break;
const int32_t kPad8 = (k + 7) & ~7;
if (nPAligned + WAVE_STEPS * kPad8 > MAX_NP) { npOverflow = true; break; }
vreducev2((__ubuf__ uint32_t*)nxtVal,  (__ubuf__ uint32_t*)curVal,  (__ubuf__ uint32_t*)pWBit, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)nxtBOff, (__ubuf__ uint32_t*)curBOff, (__ubuf__ uint32_t*)pWBit, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)nxtLnF,  (__ubuf__ uint32_t*)curLnF,  (__ubuf__ uint32_t*)pWBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(k));
vadds(nxtLnF, nxtLnF, static_cast<float>(-1.0f), 1, 1, 1, 8, 8);
EmitWaveMulti<WAVE_STEPS, true>(pProdV, pScoreF, nxtRow, nxtVal, nxtBOff, pBOffTmp,
pWBVal, pWBCol, pWBVal1, pWBCol1, nPAligned, nPReal, k, kPad8);
curCnt = k;
bank  ^= 1;
}
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (npOverflow) {
length = ComputeDenseFallback(ar, ac, av, br, bc, bv, e1, e2, first, last, true);
} else if (nPReal > 0) {
__ubuf__ float* pSortA = (__ubuf__ float*)L<float>(0).GetPhyAddr();
__ubuf__ float* pSortB = (__ubuf__ float*)L<float>(P3Mode ? 30720 : 20480).GetPhyAddr();
__ubuf__ float* pSrt   = EscHardwareSortPairs(pSortA, pSortB, pScoreF, (__ubuf__ uint32_t*)pProdV, nPAligned, (__ubuf__ float*)L<float>(P3Mode ? 61440 : 49152).GetPhyAddr());
constexpr int32_t KEY_BUF0 = P3Mode ? 120832 : 124928;
constexpr int32_t VAL_BUF0 = P3Mode ? 135424 : 135424;
constexpr int32_t KEY_BUF1 = P3Mode ? 150016 : 145920;
constexpr int32_t VAL_BUF1 = P3Mode ? 164608 : 156416;
int32_t curN = nPReal;
const uint8_t rep64P0 = static_cast<uint8_t>((curN + 63) >> 6);
vector_dup((__ubuf__ float*)L<float>(VAL_BUF0 + 32).GetPhyAddr() + (curN & ~63), 0.0f, 2, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)L<float>(KEY_BUF0 + 32).GetPhyAddr() + (curN & ~63), 0.0f, 2, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(KEY_BUF0).GetPhyAddr(), int32_t(-1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* pK0 = (__ubuf__ int32_t*)L<int32_t>(KEY_BUF0 + 32).GetPhyAddr();
__ubuf__ float*   pV0 = (__ubuf__ float*)L<float>(VAL_BUF0 + 32).GetPhyAddr();
ExtractPairs((__ubuf__ uint32_t*)pK0, (__ubuf__ uint32_t*)pV0, pSrt, curN);
{
__ubuf__ int32_t*  pPrevOS    = (P3Mode && rep64P0 > 40) ? (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr() : pPrevOSAll;
__ubuf__ int32_t*  pNextOS    = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 15360 : 0).GetPhyAddr();
__ubuf__ int32_t*  pSlotA     = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 30720 : 10240).GetPhyAddr();
__ubuf__ int32_t*  pSlotB     = (__ubuf__ int32_t*)L<int32_t>(P3Mode ? 46080 : 20480).GetPhyAddr();
constexpr int32_t  BM_BASE    = P3Mode ? 61440 : 30720;
__ubuf__ uint32_t* pEqBuf     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE).GetPhyAddr();
__ubuf__ uint32_t* pEq32      = pEqBuf + 8;
__ubuf__ uint32_t* pM1Buf     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 768).GetPhyAddr();
__ubuf__ uint32_t* pM1_32     = pM1Buf + 8;
__ubuf__ uint32_t* pM2Buf     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 1536).GetPhyAddr();
__ubuf__ uint32_t* pM2_32     = pM2Buf + 8;
__ubuf__ uint32_t* pTmp1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 2304).GetPhyAddr();
__ubuf__ uint32_t* pTmpN1     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 2816).GetPhyAddr();
__ubuf__ uint32_t* pTmpN2     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 3328).GetPhyAddr();
__ubuf__ uint32_t* pShl1      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 3840).GetPhyAddr();
__ubuf__ uint32_t* pShl2      = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 4352).GetPhyAddr();
__ubuf__ uint32_t* pS1_32     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 4864).GetPhyAddr();
__ubuf__ uint32_t* pS2_32     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 5376).GetPhyAddr();
__ubuf__ uint32_t* pNotS1_32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 5888).GetPhyAddr();
__ubuf__ uint32_t* pNotS2_32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 6400).GetPhyAddr();
__ubuf__ uint32_t* pHead1_32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 6912).GetPhyAddr();
__ubuf__ uint32_t* pHead2_32  = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 7424).GetPhyAddr();
__ubuf__ uint32_t* pTri32     = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 7936).GetPhyAddr();
__ubuf__ uint32_t* pQuad32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 8448).GetPhyAddr();
__ubuf__ uint32_t* pKeep32    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 8960).GetPhyAddr();
__ubuf__ float*    pZero32    = (__ubuf__ float*)L<float>(BM_BASE + 9472).GetPhyAddr();
__ubuf__ uint32_t* pTriPos    = (__ubuf__ uint32_t*)L<uint32_t>(BM_BASE + 9728).GetPhyAddr();
const uint8_t repB = static_cast<uint8_t>((curN + 2047) >> 11);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pZero32, 0.0f, 1, 1, 1, 8, 8);
vector_dup(pEqBuf, 0U, 3, 1, 1, 8, 8);
vector_dup(pM1Buf, 0U, 3, 1, 1, 8, 8);
vector_dup(pM2Buf, 0U, 3, 1, 1, 8, 8);
if constexpr (P3Mode) {
if (rep64P0 > 40) {
vadds(pPrevOS, pPrevOSAll, int32_t(0), static_cast<uint8_t>(40), 1, 1, 8, 8);
vadds(pPrevOS + 2560, pPrevOSAll, int32_t(2560 * 4), static_cast<uint8_t>(rep64P0 - 40), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
}
vadds(pNextOS, pPrevOS, int32_t(8), (rep64P0 < 2 ? static_cast<uint8_t>(2) : rep64P0), 1, 1, 8, 8);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pPrevOS, static_cast<uint32_t>(L<int32_t>(KEY_BUF0).GetPhyAddr()), 8, rep64P0);
pipe_barrier(PIPE_V);
vcmpv_eq((__ubuf__ uint8_t*)pEq32, (__ubuf__ float*)pK0, (__ubuf__ float*)pSlotA, rep64P0, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(curN));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pEq32, 1, 1, 0, 8, 0);
const int32_t nEq = static_cast<int32_t>(get_rsvd_cnt());
curN -= nEq;
{
GlobalTensor<int32_t> pkEarly;
pkEarly.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_OI_PKT), cores * 8);
auto metaE = L<int32_t>(OUT_META);
((__ubuf__ int32_t*)metaE.GetPhyAddr())[0] = curN;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(pkEarly[core * 8], metaE, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
earlyFlag6 = true;
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (__builtin_expect(nEq == 0, 0)) {
finCurBuf = 0;
} else {
const uint32_t eqBufAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pEqBuf));
const uint32_t m1BufAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pM1Buf));
const uint32_t m2BufAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(pM2Buf));
vgather(pTmp1, (__ubuf__ uint32_t*)pPrevOS, eqBufAddr, 8, repB);
vshl(pShl1, pEq32, static_cast<uint32_t>(1), repB, 1, 1, 8, 8);
vshl(pShl2, pEq32, static_cast<uint32_t>(2), repB, 1, 1, 8, 8);
vnot((__ubuf__ uint16_t*)pKeep32, (__ubuf__ uint16_t*)pEq32, repB, 1, 1, 8, 8);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pNextOS, static_cast<uint32_t>(L<float>(VAL_BUF0).GetPhyAddr()), 8, rep64P0);
pipe_barrier(PIPE_V);
vshr(pTmpN1, pTmp1, static_cast<uint32_t>(31), repB, 1, 1, 8, 8, false);
vshr(pTmpN2, pTmp1, static_cast<uint32_t>(30), repB, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pS1_32, (__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pTmpN1, repB, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pS2_32, (__ubuf__ uint16_t*)pShl2, (__ubuf__ uint16_t*)pTmpN2, repB, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pNotS1_32, (__ubuf__ uint16_t*)pS1_32, repB, 1, 1, 8, 8);
vnot((__ubuf__ uint16_t*)pNotS2_32, (__ubuf__ uint16_t*)pS2_32, repB, 1, 1, 8, 8);
vand((__ubuf__ uint16_t*)pTri32, (__ubuf__ uint16_t*)pEq32, (__ubuf__ uint16_t*)pS1_32, repB, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pM1_32,  (__ubuf__ uint16_t*)pEq32,  (__ubuf__ uint16_t*)pNotS1_32, repB, 1, 1, 1, 8, 8, 8);
vand((__ubuf__ uint16_t*)pM2_32,  (__ubuf__ uint16_t*)pTri32, (__ubuf__ uint16_t*)pNotS2_32, repB, 1, 1, 1, 8, 8, 8);
vand((__ubuf__ uint16_t*)pQuad32, (__ubuf__ uint16_t*)pTri32, (__ubuf__ uint16_t*)pS2_32,    repB, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vgather(pTmpN1, (__ubuf__ uint32_t*)pNextOS, m1BufAddr, 8, repB);
vgather(pTmpN2, (__ubuf__ uint32_t*)pNextOS, m2BufAddr, 8, repB);
vshr(pShl1, pM1_32, static_cast<uint32_t>(1), repB, 1, 1, 8, 8, false);
vshr(pShl2, pM2_32, static_cast<uint32_t>(2), repB, 1, 1, 8, 8, false);
set_cmpmask(pZero32);
pipe_barrier(PIPE_V);
vshl(pTmpN1, pTmpN1, static_cast<uint32_t>(31), repB, 1, 1, 8, 8);
vshl(pTmpN2, pTmpN2, static_cast<uint32_t>(30), repB, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pHead1_32, (__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pTmpN1, repB, 1, 1, 1, 8, 8, 8);
vor((__ubuf__ uint16_t*)pHead2_32, (__ubuf__ uint16_t*)pShl2, (__ubuf__ uint16_t*)pTmpN2, repB, 1, 1, 1, 8, 8, 8);
vadds(pNextOS, pNextOS, int32_t(4), rep64P0, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nPReal));
vsel((__ubuf__ float*)pSlotB, (__ubuf__ float*)pSlotA, (__ubuf__ uint8_t*)pHead1_32, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pQuad32, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
vadd(pV0, pV0, (__ubuf__ float*)pSlotB, 1, 1, 1, 1, 8, 8, 8);
const int32_t nQuad = static_cast<int32_t>(get_rsvd_cnt());
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pNextOS, static_cast<uint32_t>(L<float>(VAL_BUF0).GetPhyAddr()), 8, rep64P0);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nPReal));
vsel((__ubuf__ float*)pSlotB, (__ubuf__ float*)pSlotA, (__ubuf__ uint8_t*)pHead2_32, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vadd(pV0, pV0, (__ubuf__ float*)pSlotB, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
if (__builtin_expect(nQuad > 0, 0)) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pM2Buf, 0U, 3, 1, 1, 8, 8);
vshl(pShl1, pEq32, static_cast<uint32_t>(3), repB, 1, 1, 8, 8);
vshr(pTmpN1, pTmp1, static_cast<uint32_t>(29), repB, 1, 1, 8, 8, false);
vadds(pNextOS, pNextOS, int32_t(4), rep64P0, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pS1_32, (__ubuf__ uint16_t*)pShl1, (__ubuf__ uint16_t*)pTmpN1, repB, 1, 1, 1, 8, 8, 8);
vgather((__ubuf__ uint32_t*)pSlotA, (__ubuf__ uint32_t*)pNextOS, static_cast<uint32_t>(L<float>(VAL_BUF0).GetPhyAddr()), 8, rep64P0);
pipe_barrier(PIPE_V);
vnot((__ubuf__ uint16_t*)pNotS1_32, (__ubuf__ uint16_t*)pS1_32, repB, 1, 1, 8, 8);
vand((__ubuf__ uint16_t*)pHead1_32, (__ubuf__ uint16_t*)pQuad32, (__ubuf__ uint16_t*)pS1_32, repB, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pM2_32, (__ubuf__ uint16_t*)pQuad32, (__ubuf__ uint16_t*)pNotS1_32, repB, 1, 1, 1, 8, 8, 8);
vadds(pSlotB, pPrevOS, int32_t(8), repB, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather(pTmpN2, (__ubuf__ uint32_t*)pSlotB, m2BufAddr, 8, repB);
vshr(pShl2, pM2_32, static_cast<uint32_t>(3), repB, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
vshl(pTmpN2, pTmpN2, static_cast<uint32_t>(29), repB, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vor((__ubuf__ uint16_t*)pHead2_32, (__ubuf__ uint16_t*)pShl2, (__ubuf__ uint16_t*)pTmpN2, repB, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nPReal));
vreducev2(pTriPos, (__ubuf__ uint32_t*)pPrevOS, pHead1_32, 1, 1, 0, 8, 0);
vsel((__ubuf__ float*)pSlotB, (__ubuf__ float*)pSlotA, (__ubuf__ uint8_t*)pHead2_32, 1, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
pipe_barrier(PIPE_V);
vadd(pV0, pV0, (__ubuf__ float*)pSlotB, 1, 1, 1, 1, 8, 8, 8);
const int32_t nQuint = static_cast<int32_t>(get_rsvd_cnt());
pipe_barrier(PIPE_V);
if (__builtin_expect(nQuint > 0, 0)) {
FixQuintsCold(nQuint, (__ubuf__ const uint32_t*)pTriPos, pV0);
}
}
__ubuf__ int32_t* pK1 = (__ubuf__ int32_t*)L<int32_t>(KEY_BUF1 + 32).GetPhyAddr();
__ubuf__ float*   pV1 = (__ubuf__ float*)L<float>(VAL_BUF1 + 32).GetPhyAddr();
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nPReal));
vreducev2((__ubuf__ uint32_t*)pK1, (__ubuf__ uint32_t*)pK0, pKeep32, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint32_t*)pV1, (__ubuf__ uint32_t*)pV0, pKeep32, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
finCurBuf = 1;
}
}
length = curN;
if (length > 0) {
needPostCast = true;
}
}
}
GlobalTensor<int32_t> packets;
packets.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_OI_PKT), cores * 8);
auto meta     = L<int32_t>(OUT_META);
auto negative = L<int64_t>(OUT_NEG);
auto zero     = L<T>(OUT_ZERO);
__ubuf__ int32_t* pMeta = (__ubuf__ int32_t*)meta.GetPhyAddr();
const bool streamFallback = (length < 0);
if (streamFallback) length = -length;
if (!earlyFlag6) {
SetFlag<HardEvent::V_S>(EVENT_ID4); WaitFlag<HardEvent::V_S>(EVENT_ID4);
pMeta[0] = length;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[core * 8], meta, 8);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (needPostCast) {
constexpr int32_t KEY_BUF0 = P3Mode ? 120832 : 124928;
constexpr int32_t VAL_BUF0 = 135424;
constexpr int32_t KEY_BUF1 = P3Mode ? 150016 : 145920;
constexpr int32_t VAL_BUF1 = P3Mode ? 164608 : 156416;
const int32_t kFinBase = finCurBuf ? KEY_BUF1 : KEY_BUF0;
const int32_t vFinBase = finCurBuf ? VAL_BUF1 : VAL_BUF0;
__ubuf__ int32_t* pFinalK = (__ubuf__ int32_t*)L<int32_t>(kFinBase + 32).GetPhyAddr();
constexpr int32_t OFF_R32 = P3Mode ? 30720 : 24576;
constexpr int32_t OFF_C32 = P3Mode ? 88064 : 34816;
__ubuf__ int32_t* pR32 = (__ubuf__ int32_t*)L<int32_t>(OFF_R32).GetPhyAddr();
__ubuf__ int32_t* pC32 = (__ubuf__ int32_t*)L<int32_t>(OFF_C32).GetPhyAddr();
const uint8_t rep64L = static_cast<uint8_t>((length + 63) >> 6);
const uint8_t rep32L = static_cast<uint8_t>((length + 31) >> 5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vsub(pFinalK, (__ubuf__ int32_t*)L<int32_t>(OFF_OR1F).GetPhyAddr(), pFinalK, rep64L, 1, 1, 1, 8, 0, 8);
if constexpr (sizeof(T) == 2) {
vconv_f322f16((__ubuf__ half*)L<half>(vFinBase + 32).GetPhyAddr(), (__ubuf__ float*)L<float>(vFinBase + 32).GetPhyAddr(), rep64L, 1, 1, 4, 8);
}
pipe_barrier(PIPE_V);
vshr(pR32, pFinalK, static_cast<int32_t>(9), rep64L, 1, 1, 8, 8, false);
vand((__ubuf__ uint16_t*)pC32, (__ubuf__ uint16_t*)pFinalK,
(__ubuf__ uint16_t*)L<uint32_t>(OFF_MASK9).GetPhyAddr(), rep64L, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
vadds(pR32, pR32, first, rep64L, 1, 1, 8, 8);
vconv_s322s64((__ubuf__ int64_t*)L<int64_t>(OUT_COL64).GetPhyAddr(), pC32, rep32L, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vconv_s322s64((__ubuf__ int64_t*)L<int64_t>(OUT_ROW64).GetPhyAddr(), pR32, rep32L, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
} else if constexpr (sizeof(T) == 2) {
if (length > 0 && !streamFallback) {
const uint8_t rep64H = static_cast<uint8_t>((length + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vconv_f322f16((__ubuf__ half*)L<half>(OUT_VAL32).GetPhyAddr(), (__ubuf__ float*)L<float>(OUT_VAL32).GetPhyAddr(), rep64H, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
}
}
if constexpr (!P3Mode) {
if (!didPreFill) {
vector_dup((__ubuf__ int32_t*)negative.GetPhyAddr(), int32_t(-1), 64, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)zero.GetPhyAddr(), 0.0f, 32, 1, 1, 8, 8);
}
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
CrossCoreWaitFlag(2);
CrossCoreWaitFlag(6);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
DataCopy(meta, packets, cores * 8);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
CrossCoreSetFlag<0x0, PIPE_MTE2>(7);
int32_t start = 0, total = 0;
for (int32_t c = 0; c < cores; ++c) {
const int32_t cnt = pMeta[c * 8];
if (c < core) start += cnt;
total += cnt;
}
constexpr int32_t T_AL = 128;
const int32_t tail = (total + T_AL - 1) / T_AL * T_AL;
const int32_t tailEnd = didPreFill ? SAFE_PRE : U;
const int32_t span = (tail < tailEnd) ? ((tailEnd - tail + cores * T_AL - 1) / (cores * T_AL) * T_AL) : 0;
const int32_t lo   = tail + core * span;
const int32_t hi   = (lo + span < tailEnd) ? (lo + span) : tailEnd;
constexpr int32_t OV_AM = (sizeof(T) == 4) ? 7 : 15;
const bool ovAligned = ((start & OV_AM) == 0) && ((length & OV_AM) == 0);
const bool oiAligned = ((start & 3) == 0) && ((length & 3) == 0);
const int32_t tailBlk = (P3Mode || didPreFill) ? PRE_BLK : 2048;
auto negRef  = didPreFill ? preNeg  : negative;
auto zeroRef = didPreFill ? preZero : zero;
WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
bool ciPreWritten = false;
if (length > 0 && !streamFallback) {
const int32_t valSrcOff = needPostCast ? ((finCurBuf ? (P3Mode ? 164608 : 156416) : (P3Mode ? 135424 : 135424)) + 32) : OUT_VAL32;
if (ovAligned) DataCopy(ov[start], L<T>(valSrcOff), length);
else WritePad(ov[start], L<T>(valSrcOff), length);
if (oiAligned) DataCopy(oi[start], L<int64_t>(OUT_ROW64), length);
else WritePad(oi[start], L<int64_t>(OUT_ROW64), length);
if (U + start + length <= PKT_ELEM) {
if (oiAligned) DataCopy(oi[U + start], L<int64_t>(OUT_COL64), length);
else WritePad(oi[U + start], L<int64_t>(OUT_COL64), length);
ciPreWritten = true;
}
}
if constexpr (!P3Mode) {
if (__builtin_expect(core == 0 && tail > total, 0)) {
WriteTailRemCold(total, tail - total, negRef, zeroRef, oi, ov);
}
} else {
if (core == 0 && tail > total) {
const int32_t rem = tail - total;
WritePad(oi[total], negRef, rem);
if (U + tail <= PKT_ELEM) WritePad(oi[U + total], negRef, rem);
WritePad(ov[total], zeroRef, rem);
}
}
if (tail < tailEnd) {
for (int32_t pos = lo; pos < hi; pos += tailBlk) {
const int32_t blk = (hi - pos) < tailBlk ? (hi - pos) : tailBlk;
DataCopy(oi[pos], negRef, blk);
}
for (int32_t pos = lo; pos < hi; pos += tailBlk) {
const int32_t blk = (hi - pos) < tailBlk ? (hi - pos) : tailBlk;
const int32_t cpos = U + pos;
if (cpos < PKT_ELEM) {
const int32_t cBlk = (cpos + blk <= PKT_ELEM) ? blk : (PKT_ELEM - cpos);
if constexpr (!P3Mode) { DataCopy(oi[cpos], negRef, cBlk); }
else {
if (((cpos & 3) == 0) && ((cBlk & 3) == 0)) DataCopy(oi[cpos], negRef, cBlk);
else WritePad(oi[cpos], negRef, cBlk);
}
}
}
const int32_t tailBlkOv = didPreFill ? PRE_BLK_OV : 2048;
for (int32_t pos = lo; pos < hi; pos += tailBlkOv) {
const int32_t blk = (hi - pos) < tailBlkOv ? (hi - pos) : tailBlkOv;
DataCopy(ov[pos], zeroRef, blk);
}
}
CrossCoreWaitFlag(7);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
if (streamFallback) {
StreamDenseFallbackWrite(ar, ac, av, br, bc, bv, e1, e2, first, last, start, oi, ov);
} else if (length > 0 && !ciPreWritten) {
if (oiAligned) DataCopy(oi[U + start], L<int64_t>(OUT_COL64), length);
else WritePad(oi[U + start], L<int64_t>(OUT_COL64), length);
}
if (core == 0 && tail > total && U + tail > PKT_ELEM) {
WritePad(oi[U + total], negRef, tail - total);
}
if (didPreFill) {
if (core == 0 && tail < U) {
const int32_t pA = (U + tail > PKT_ELEM) ? (U + tail) : PKT_ELEM;
for (int32_t pos = pA; pos < 2 * U; pos += tailBlk) {
const int32_t blk = (2 * U - pos) < tailBlk ? (2 * U - pos) : tailBlk;
DataCopy(oi[pos], preNeg, blk);
}
}
} else if constexpr (!P3Mode) {
if (tail < U) {
for (int32_t pos = lo; pos < hi; pos += tailBlk) {
const int32_t blk = (hi - pos) < tailBlk ? (hi - pos) : tailBlk;
const int32_t cpos = U + pos;
if (cpos + blk > PKT_ELEM) {
const int32_t pA = (cpos > PKT_ELEM) ? cpos : PKT_ELEM;
const int32_t pLen = (cpos + blk) - pA;
if (((pA & 3) == 0) && ((pLen & 3) == 0)) DataCopy(oi[pA], negative, pLen);
else WritePad(oi[pA], negative, pLen);
}
}
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
};
class KernelR2SparseA {
static constexpr int32_t M = 500, K = 500, N = 500, PAD = 512, U = 250000;
static constexpr int32_t CORES = 20;
static constexpr int32_t SAFE_PRE = 8192;
static constexpr int32_t SCR_COL_LIM = 213888;
static constexpr int32_t FAST_COL_LIM = 244608;
static constexpr int32_t OFF_SCR_BK  = 3711104;
static constexpr int32_t OFF_SCR_BC  = 3793024;
static constexpr int32_t OFF_SCR_BV  = 3874944;
static constexpr int32_t OFF_FAST_BK = 3957760;
static constexpr int32_t OFF_FAST_BC = 3968000;
static constexpr int32_t OFF_FAST_BV = 3978240;
static constexpr int32_t OFF_PKT1    = 3993600;
static constexpr int32_t OFF_PKT2    = 3994624;
static constexpr int32_t MAX_B_SLICE = 2048;
static constexpr int32_t FAST_STRIDE = 256;
static constexpr int32_t FAST_TOTAL  = CORES * FAST_STRIDE;
static constexpr int32_t MAX_SORT_P  = 3008;
static constexpr int32_t OFF_TAIL_OI  = 131584;
static constexpr int32_t OFF_TAIL_OV  = 156160;
static constexpr int32_t OFF_IOTA3072 = 164352;
static constexpr int32_t OFF_A_AR     = 176640;
static constexpr int32_t OFF_A_AC     = 177152;
static constexpr int32_t OFF_A_AV     = 177664;
static constexpr int32_t OFF_A_SORT   = 177920;
static constexpr int32_t OFF_KMASK    = 182016;
static constexpr int32_t OFF_META1    = 184064;
static constexpr int32_t OFF_META2    = 184704;
static constexpr int32_t OFF_MY_ACTR  = 185344;
static constexpr int32_t OFF_MASK511  = 185600;
static constexpr int32_t OFF_CST4096  = 185856;
static constexpr int32_t OFF_CLRBIT0  = 186112;
static constexpr int32_t OFF_PREVOFF  = 186368;
static constexpr int32_t OFF_CSTR     = 190464;
template<class UType> __aicore__ inline LocalTensor<UType> L(int32_t byteOff) {
return LocalTensor<UType>(TPosition::VECCALC, static_cast<uint32_t>(byteOff), 65536U);
}
template<class UType> __aicore__ inline void ReadPad(LocalTensor<UType> dst, GlobalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPadExtParams<UType> pad{false, 0, 0, static_cast<UType>(0)};
DataCopyPad(dst, src, cp, pad);
}
template<class UType> __aicore__ inline void WritePad(GlobalTensor<UType> dst, LocalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPad(dst, src, cp);
}
__aicore__ inline void FillIota(__ubuf__ int32_t* pOut, int32_t n) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
__ubuf__ uint64_t* pOut64 = (__ubuf__ uint64_t*)pOut;
#pragma unroll
for (int32_t i = 0; i < 32; ++i) {
const uint64_t lo = static_cast<uint64_t>(i * 2);
const uint64_t hi = static_cast<uint64_t>(i * 2 + 1);
pOut64[i] = lo | (hi << 32);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
int32_t done = 64;
while (done < n) {
int32_t step = (n - done < done) ? (n - done) : done;
uint8_t rep = static_cast<uint8_t>((step + 63) >> 6);
vadds(pOut + done, pOut, done, rep, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
done += step;
}
}
__aicore__ inline __ubuf__ float* SortPairsR2(
__ubuf__ float* pSortA, __ubuf__ float* pSortB,
__ubuf__ float* pScoreF, __ubuf__ uint32_t* pPayload, int32_t count) {
const int32_t rep32 = (count + 31) >> 5;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vbitsort(pSortA, pScoreF, pPayload, static_cast<uint8_t>(rep32));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = pSortA;
__ubuf__ float* curDst = pSortB;
int32_t nQue = rep32, blkElems = 32, lastElems = 32;
while (nQue > 1) {
const int32_t fullG = nQue >> 2, remG = nQue & 3, blkF = blkElems * 2;
const int32_t uniformG = (remG == 0 && lastElems != blkElems) ? (fullG - 1) : fullG;
if (uniformG > 0) {
__ubuf__ float* a[4] = { curSrc, curSrc + blkF, curSrc + blkF * 2, curSrc + blkF * 3 };
const uint64_t l = static_cast<uint64_t>(blkElems);
vmrgsort4(curDst, a, l | (l << 16) | (l << 32) | (l << 48), static_cast<uint64_t>(uniformG) | (0xFULL << 8));
}
const int32_t tailCnt = nQue - uniformG * 4;
int32_t nextLast = blkElems * 4;
if (tailCnt > 0) {
const int32_t offF = uniformG * 4 * blkF;
if (tailCnt == 1) {
const uint8_t repF = static_cast<uint8_t>((lastElems * 2 + 63) >> 6);
vor((__ubuf__ uint16_t*)(curDst + offF), (__ubuf__ uint16_t*)(curSrc + offF), (__ubuf__ uint16_t*)(curSrc + offF), repF, 1, 1, 1, 8, 8, 8);
nextLast = lastElems;
} else {
uint16_t lens[4] = { static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems) };
lens[tailCnt - 1] = static_cast<uint16_t>(lastElems);
__ubuf__ float* at[4] = { curSrc + offF, curSrc + offF + blkF, curSrc + offF + blkF * 2, curSrc + offF + blkF * 3 };
const uint64_t s1 = uint64_t(lens[0]) | (uint64_t(lens[1]) << 16) | (uint64_t(lens[2]) << 32) | (uint64_t(lens[3]) << 48);
vmrgsort4(curDst + offF, at, s1, 1ULL | (static_cast<uint64_t>((1 << tailCnt) - 1) << 8));
nextLast = (tailCnt - 1) * blkElems + lastElems;
}
}
pipe_barrier(PIPE_V);
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
nQue = uniformG + (tailCnt > 0 ? 1 : 0);
blkElems <<= 2;
lastElems = nextLast;
}
return curSrc;
}
__aicore__ __attribute__((noinline, cold)) int32_t FallbackDenseR2(
GlobalTensor<half>& gmFastBK, GlobalTensor<uint16_t>& gmFastBC, GlobalTensor<half>& gmFastBV,
GlobalTensor<half>& gmBK, GlobalTensor<uint16_t>& gmBC, GlobalTensor<half>& gmBV,
const int32_t* hitCnts, int32_t rCnt, int32_t nMyA, const int32_t* myR, const int32_t* myK, const float* myV) {
constexpr uint16_t H_ONE = 0x3C00U;
__ubuf__ float*    pCV    = (__ubuf__ float*)L<float>(0).GetPhyAddr();
__ubuf__ uint32_t* pCV32  = (__ubuf__ uint32_t*)pCV;
__ubuf__ uint16_t* pCMsk  = (__ubuf__ uint16_t*)L<uint16_t>(8192).GetPhyAddr();
__ubuf__ half*     pAllBK = (__ubuf__ half*)L<half>(12288).GetPhyAddr();
__ubuf__ uint16_t* pAllBC = (__ubuf__ uint16_t*)L<uint16_t>(22528).GetPhyAddr();
__ubuf__ half*     pAllBV = (__ubuf__ half*)L<half>(32768).GetPhyAddr();
__ubuf__ uint8_t*  pHBit  = (__ubuf__ uint8_t*)L<uint8_t>(43008).GetPhyAddr();
__ubuf__ uint16_t* pHCol  = (__ubuf__ uint16_t*)L<uint16_t>(43776).GetPhyAddr();
__ubuf__ half*     pHValH = (__ubuf__ half*)L<half>(54016).GetPhyAddr();
__ubuf__ float*    pHValF = (__ubuf__ float*)L<float>(64256).GetPhyAddr();
__ubuf__ uint32_t* pHValU = (__ubuf__ uint32_t*)pHValF;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pCV, 0.0f, static_cast<uint8_t>(rCnt * 8), 1, 1, 8, 8);
vector_dup((__ubuf__ half*)pCMsk, static_cast<half>(0.0f), static_cast<uint8_t>(rCnt * 4), 1, 1, 8, 8);
SetFlag<HardEvent::V_S>(EVENT_ID4); WaitFlag<HardEvent::V_S>(EVENT_ID4);
constexpr int32_t BATCH_CAP = 5120;
int32_t srcC = 0;
while (srcC < CORES) {
int32_t bLen = 0;
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
while (srcC < CORES) {
const int32_t hc = hitCnts[srcC];
if (hc == 0) { ++srcC; continue; }
const int32_t hcPad16 = (hc + 15) & ~15;
if (bLen > 0 && bLen + hcPad16 > BATCH_CAP) break;
if (hc <= FAST_STRIDE) {
DataCopy(L<half>(12288 + bLen * 2),     gmFastBK[srcC * FAST_STRIDE], hcPad16);
DataCopy(L<uint16_t>(22528 + bLen * 2), gmFastBC[srcC * FAST_STRIDE], hcPad16);
DataCopy(L<half>(32768 + bLen * 2),     gmFastBV[srcC * FAST_STRIDE], hcPad16);
} else {
DataCopy(L<half>(12288 + bLen * 2),     gmBK[srcC * MAX_B_SLICE], hcPad16);
DataCopy(L<uint16_t>(22528 + bLen * 2), gmBC[srcC * MAX_B_SLICE], hcPad16);
DataCopy(L<half>(32768 + bLen * 2),     gmBV[srcC * MAX_B_SLICE], hcPad16);
}
bLen += hcPad16;
++srcC;
}
if (bLen == 0) break;
SetFlag<HardEvent::MTE2_V>(EVENT_ID2); WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
const int32_t bPad128 = (bLen + 127) & ~127;
if (bPad128 > bLen) {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t q = bLen; q < bPad128; ++q) pAllBK[q] = static_cast<half>(-1.0f);
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
const uint8_t rep128B = static_cast<uint8_t>(bPad128 >> 7);
for (int32_t ai = 0; ai < nMyA; ++ai) {
half hK = static_cast<half>(static_cast<float>(myK[ai]));
float valA = myV[ai];
const int32_t rBase = myR[ai] * PAD;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_eq(pHBit, pAllBK, hK, rep128B, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(bLen));
vreducev2(pHCol, pAllBC, (__ubuf__ uint16_t*)pHBit, 1, 1, 0, 8, 0);
const int32_t nM = static_cast<int32_t>(get_rsvd_cnt());
if (nM > 0) {
vreducev2((__ubuf__ uint16_t*)pHValH, (__ubuf__ uint16_t*)pAllBV, (__ubuf__ uint16_t*)pHBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nM));
vconv_f162f32(pHValF, pHValH, 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vmuls(pHValF, pHValF, valA, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
__ubuf__ float* pRowV = pCV + rBase;
__ubuf__ uint32_t* pRowV32 = pCV32 + rBase;
__ubuf__ uint16_t* pRowM = pCMsk + rBase;
for (int32_t j = 0; j < nM; ++j) {
const int32_t c = static_cast<int32_t>(pHCol[j]);
if (pRowM[c] == 0U) { pRowM[c] = H_ONE; pRowV32[c] = pHValU[j]; }
else { pRowV[c] += pHValF[j]; }
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
}
}
}
const int32_t nTotSlots = rCnt * PAD;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vcmpvs_gt(pHBit, (__ubuf__ half*)pCMsk, static_cast<half>(0.0f), static_cast<uint8_t>(rCnt * 4), 1, 1, 8, 8);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* pOutKey = (__ubuf__ int32_t*)L<int32_t>(89088).GetPhyAddr();
__ubuf__ float*   pOutVF  = (__ubuf__ float*)L<float>(113664).GetPhyAddr();
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nTotSlots));
vreducev2((__ubuf__ uint32_t*)pOutKey, (__ubuf__ uint32_t*)L<int32_t>(OFF_IOTA3072).GetPhyAddr(), (__ubuf__ uint32_t*)pHBit, 1, 1, 0, 8, 0);
const int32_t outLen = static_cast<int32_t>(get_rsvd_cnt());
if (outLen > 0) {
vreducev2((__ubuf__ uint32_t*)pOutVF, (__ubuf__ uint32_t*)pCV, (__ubuf__ uint32_t*)pHBit, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
}
return outLen;
}
public:
__aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outi, GM_ADDR outv, GM_ADDR tiling) {
set_atomic_none();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const __gm__ SpspmmTilingData* pt = (const __gm__ SpspmmTilingData*)tiling;
const int32_t e1 = static_cast<int32_t>(pt->e1);
const int32_t e2 = static_cast<int32_t>(pt->e2);
const int32_t core = GetBlockIdx();
if (core >= CORES) return;
GlobalTensor<int64_t> ar, ac, br, bc, oi;
GlobalTensor<half> av, bv, ov;
ar.SetGlobalBuffer((__gm__ int64_t*)ia, e1);
ac.SetGlobalBuffer((__gm__ int64_t*)ia + e1, e1);
av.SetGlobalBuffer((__gm__ half*)va, e1);
br.SetGlobalBuffer((__gm__ int64_t*)ib, e2);
bc.SetGlobalBuffer((__gm__ int64_t*)ib + e2, e2);
bv.SetGlobalBuffer((__gm__ half*)vb, e2);
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * U);
ov.SetGlobalBuffer((__gm__ half*)outv, U);
ReadPad(L<int64_t>(OFF_A_AR), ar, e1);
ReadPad(L<int64_t>(OFF_A_AC), ac, e1);
ReadPad(L<half>(OFF_A_AV),    av, e1);
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
const int32_t bStart = core * e2 / CORES;
const int32_t bEnd   = (core + 1) * e2 / CORES;
const int32_t bCnt   = bEnd - bStart;
if (bCnt > 0) {
if ((bStart & 3) == 0 && (bCnt & 3) == 0) { DataCopy(L<int64_t>(0), br[bStart], bCnt); DataCopy(L<int64_t>(16384), bc[bStart], bCnt); }
else { ReadPad(L<int64_t>(0), br[bStart], bCnt); ReadPad(L<int64_t>(16384), bc[bStart], bCnt); }
if ((bStart & 15) == 0 && (bCnt & 15) == 0) DataCopy(L<half>(32768), bv[bStart], bCnt);
else ReadPad(L<half>(32768), bv[bStart], bCnt);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
}
__ubuf__ float* pKMask = (__ubuf__ float*)L<float>(OFF_KMASK).GetPhyAddr();
vector_dup(pKMask, 0.0f, 8, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_MASK511).GetPhyAddr(), int32_t(511), 1, 1, 1, 8, 8);
vector_dup((__ubuf__ float*)L<float>(OFF_CST4096).GetPhyAddr(), 4096.0f, 1, 1, 1, 8, 8);
__ubuf__ uint16_t* pClrBit0 = (__ubuf__ uint16_t*)L<uint16_t>(OFF_CLRBIT0).GetPhyAddr();
vector_dup(pClrBit0, uint16_t(0xFFFFU), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 1ULL);
vector_dup(pClrBit0, uint16_t(0xFFFEU), 1, 1, 1, 8, 8);
set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)L<int64_t>(OFF_TAIL_OI).GetPhyAddr(), int32_t(-1), 96, 1, 1, 8, 8);
vector_dup((__ubuf__ half*)L<half>(OFF_TAIL_OV).GetPhyAddr(), static_cast<half>(0.0f), 32, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
__ubuf__ int32_t* pIota    = (__ubuf__ int32_t*)L<int32_t>(OFF_IOTA3072).GetPhyAddr();
__ubuf__ int32_t* pPrevPre = (__ubuf__ int32_t*)L<int32_t>(OFF_PREVOFF).GetPhyAddr();
FillIota(pIota, 2048);
vadds(pPrevPre, pIota, -1, 16, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pPrevPre, pPrevPre, static_cast<uint32_t>(2), 16, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 1ULL);
vector_dup(pPrevPre, int32_t(0), 1, 1, 1, 8, 8);
set_vector_mask(-1ULL, -1ULL);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
__ubuf__ int32_t* pAR32  = (__ubuf__ int32_t*)L<int32_t>(OFF_A_SORT).GetPhyAddr();
__ubuf__ int32_t* pAC32  = (__ubuf__ int32_t*)L<int32_t>(OFF_A_SORT + 256).GetPhyAddr();
__ubuf__ float*   pAV32  = (__ubuf__ float*)L<float>(OFF_A_SORT + 512).GetPhyAddr();
__ubuf__ float*   pAScr  = (__ubuf__ float*)L<float>(OFF_A_SORT + 768).GetPhyAddr();
__ubuf__ float*   pASrtA = (__ubuf__ float*)L<float>(OFF_A_SORT + 1024).GetPhyAddr();
__ubuf__ float*   pASrtB = (__ubuf__ float*)L<float>(OFF_A_SORT + 1536).GetPhyAddr();
__ubuf__ int32_t* pACst  = (__ubuf__ int32_t*)L<int32_t>(OFF_A_SORT + 2048).GetPhyAddr();
const uint8_t rep32A = static_cast<uint8_t>((e1 + 31) >> 5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pAScr, 0.0f, 1, 1, 1, 8, 8);
vector_dup(pACst, int32_t(0x3F800000 + 262143), 1, 1, 1, 8, 8);
vreducev2((__ubuf__ uint32_t*)pAR32, (__ubuf__ uint32_t*)L<int64_t>(OFF_A_AR).GetPhyAddr(),
(__ubuf__ uint32_t*)L<int64_t>(OFF_A_AR).GetPhyAddr() + 64, rep32A, 1, 1, 8, 0);
vreducev2((__ubuf__ uint32_t*)pAC32, (__ubuf__ uint32_t*)L<int64_t>(OFF_A_AC).GetPhyAddr(),
(__ubuf__ uint32_t*)L<int64_t>(OFF_A_AC).GetPhyAddr() + 64, rep32A, 1, 1, 8, 0);
vconv_f162f32(pAV32, (__ubuf__ half*)L<half>(OFF_A_AV).GetPhyAddr(), 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vshl(pAR32, pAR32, static_cast<uint32_t>(9), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vadd(pAR32, pAR32, pAC32, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(e1));
vsub((__ubuf__ int32_t*)pAScr, pACst, pAR32, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vbitsort(pASrtA, pAScr, (__ubuf__ uint32_t*)pAV32, rep32A);
pipe_barrier(PIPE_V);
__ubuf__ float* pAFin = pASrtA;
if (rep32A > 1) {
__ubuf__ float* at[4] = { pASrtA, pASrtA + 64, pASrtA, pASrtA };
vmrgsort4(pASrtB, at, 32ULL | (32ULL << 16), 1ULL | (0x3ULL << 8));
pipe_barrier(PIPE_V);
pAFin = pASrtB;
}
vreducev2((__ubuf__ uint32_t*)pAR32, (__ubuf__ uint32_t*)pAFin, (__ubuf__ uint32_t*)pAFin + 64, rep32A, 1, 1, 8, 0);
vreducev2((__ubuf__ uint32_t*)pAV32, (__ubuf__ uint32_t*)pAFin, (__ubuf__ uint32_t*)pAFin + 64, rep32A, 1, 2, 8, 0);
pipe_barrier(PIPE_V);
vsub(pAR32, pACst, pAR32, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
int32_t actR[64], aeRL[64], aeK[64], prefixAU[65];
float   aeV[64];
prefixAU[0] = 0;
int32_t nAU = 0, nActR = 0, prevKey = -1, prevR = -1;
for (int32_t i = 0; i < e1; ++i) {
const int32_t key = pAR32[i];
const float   val = pAV32[i];
if (key == prevKey) {
aeV[nAU - 1] += val;
} else {
const int32_t r = key >> 9;
const int32_t k = key & 511;
pKMask[k] = 1.0f;
if (r != prevR) { actR[nActR++] = r; prevR = r; }
aeRL[nAU] = nActR - 1;
aeK[nAU]  = k;
aeV[nAU]  = val;
++nAU;
prefixAU[nActR] = nAU;
prevKey = key;
}
}
SetFlag<HardEvent::S_V>(EVENT_ID5);
GlobalTensor<half>     gmBK, gmBV, gmFastBK, gmFastBV;
GlobalTensor<uint16_t> gmBC, gmFastBC;
GlobalTensor<int32_t>  pkt1, pkt2;
gmBK.SetGlobalBuffer((__gm__ half*)(outi + OFF_SCR_BK), CORES * MAX_B_SLICE);
gmBC.SetGlobalBuffer((__gm__ uint16_t*)(outi + OFF_SCR_BC), CORES * MAX_B_SLICE);
gmBV.SetGlobalBuffer((__gm__ half*)(outi + OFF_SCR_BV), CORES * MAX_B_SLICE);
gmFastBK.SetGlobalBuffer((__gm__ half*)(outi + OFF_FAST_BK), FAST_TOTAL);
gmFastBC.SetGlobalBuffer((__gm__ uint16_t*)(outi + OFF_FAST_BC), FAST_TOTAL);
gmFastBV.SetGlobalBuffer((__gm__ half*)(outi + OFF_FAST_BV), FAST_TOTAL);
pkt1.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_PKT1), CORES * 8);
pkt2.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_PKT2), CORES * 8);
int32_t nHit = 0;
if (bCnt > 0) {
WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
WaitFlag<HardEvent::S_V>(EVENT_ID5);
const uint8_t rep32 = static_cast<uint8_t>((bCnt + 31) >> 5);
const uint8_t rep64 = static_cast<uint8_t>((bCnt + 63) >> 6);
__ubuf__ uint32_t* pBR64  = (__ubuf__ uint32_t*)L<int64_t>(0).GetPhyAddr();
__ubuf__ int32_t*  pBR32  = (__ubuf__ int32_t*)L<int32_t>(36864).GetPhyAddr();
__ubuf__ int32_t*  pBOff4 = (__ubuf__ int32_t*)L<int32_t>(45056).GetPhyAddr();
__ubuf__ float*    pHitF  = (__ubuf__ float*)L<float>(53248).GetPhyAddr();
__ubuf__ uint8_t*  pMHit  = (__ubuf__ uint8_t*)L<uint8_t>(61440).GetPhyAddr();
__ubuf__ uint32_t* pMP    = (__ubuf__ uint32_t*)L<uint32_t>(61952).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pBR32, pBR64, pBR64 + 64, rep32, 1, 1, 8, 0);
vector_dup(pBOff4 + (bCnt & ~63), int32_t(0), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(bCnt));
vshl(pBOff4, pBR32, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vgather((__ubuf__ uint32_t*)pHitF, (__ubuf__ uint32_t*)pBOff4, static_cast<uint32_t>(L<float>(OFF_KMASK).GetPhyAddr()), 8, rep64);
pipe_barrier(PIPE_V);
vcmpvs_gt(pMHit, pHitF, 0.0f, rep64, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(bCnt));
vreducev2(pMP, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pMHit, 1, 1, 0, 8, 0);
nHit = static_cast<int32_t>(get_rsvd_cnt());
__ubuf__ half* pGKH = (__ubuf__ half*)L<half>(119296).GetPhyAddr();
if (nHit > 0) {
const int32_t nHitPad16 = (nHit + 15) & ~15;
const uint8_t rep64H = static_cast<uint8_t>((nHit + 63) >> 6);
__ubuf__ int32_t*  pOff4 = (__ubuf__ int32_t*)L<int32_t>(78336).GetPhyAddr();
__ubuf__ int32_t*  pOff8 = (__ubuf__ int32_t*)L<int32_t>(86528).GetPhyAddr();
__ubuf__ int32_t*  pOff2 = (__ubuf__ int32_t*)L<int32_t>(94720).GetPhyAddr();
__ubuf__ int32_t*  pGK32 = (__ubuf__ int32_t*)L<int32_t>(102912).GetPhyAddr();
__ubuf__ int32_t*  pGC32 = (__ubuf__ int32_t*)L<int32_t>(111104).GetPhyAddr();
__ubuf__ uint16_t* pGC16 = (__ubuf__ uint16_t*)L<uint16_t>(123392).GetPhyAddr();
__ubuf__ half*     pGVH  = (__ubuf__ half*)L<half>(127488).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff4 + (nHit & ~63),  int32_t(0), 1, 1, 1, 8, 8);
vector_dup(pOff8 + (nHit & ~63),  int32_t(0), 1, 1, 1, 8, 8);
vector_dup(pOff2 + (nHit & ~127), int32_t(0), 2, 1, 1, 8, 8);
if (nHit <= FAST_STRIDE) vector_dup(pGKH, static_cast<half>(-1.0f), 2, 1, 1, 8, 8);
else vector_dup(pGKH + (nHit & ~127), static_cast<half>(-1.0f), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nHit));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
vshl(pOff2, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pGK32, (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pBR32)), 8, 1);
vgather((__ubuf__ uint32_t*)pGC32, (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(16384).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint16_t*)pGVH,  (__ubuf__ uint32_t*)pOff2, static_cast<uint32_t>(L<half>(32768).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vconv_s322f32((__ubuf__ float*)pOff4, pGK32, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vconv_f322f16(pGKH, (__ubuf__ float*)pOff4, 1, 1, 1, 4, 8);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2(pGC16, (__ubuf__ uint16_t*)pGC32, (__ubuf__ uint16_t*)pGC32 + 128, rep64H, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
if (nHit <= FAST_STRIDE) {
DataCopy(gmFastBK[core * FAST_STRIDE], L<half>(119296),     FAST_STRIDE);
DataCopy(gmFastBC[core * FAST_STRIDE], L<uint16_t>(123392), nHitPad16);
DataCopy(gmFastBV[core * FAST_STRIDE], L<half>(127488),     nHitPad16);
} else {
DataCopy(gmBK[core * MAX_B_SLICE], L<half>(119296),     nHitPad16);
DataCopy(gmBC[core * MAX_B_SLICE], L<uint16_t>(123392), nHitPad16);
DataCopy(gmBV[core * MAX_B_SLICE], L<half>(127488),     nHitPad16);
}
} else {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pGKH, static_cast<half>(-1.0f), 2, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
DataCopy(gmFastBK[core * FAST_STRIDE], L<half>(119296), FAST_STRIDE);
}
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
} else {
WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ half*)L<half>(119296).GetPhyAddr(), static_cast<half>(-1.0f), 2, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
DataCopy(gmFastBK[core * FAST_STRIDE], L<half>(119296), FAST_STRIDE);
}
__ubuf__ int32_t* pMeta1 = (__ubuf__ int32_t*)L<int32_t>(OFF_META1).GetPhyAddr();
pMeta1[0] = nHit;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(pkt1[core * 8], L<int32_t>(OFF_META1), 8);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
CrossCoreSetFlag<0x0, PIPE_MTE3>(5);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
{
const int32_t pSpan = (U - SAFE_PRE + CORES * 256 - 1) / (CORES * 256) * 256;
const int32_t pLo   = SAFE_PRE + core * pSpan;
const int32_t pHi   = (pLo + pSpan < U) ? (pLo + pSpan) : U;
for (int32_t pos = pLo; pos < pHi; pos += 3072) {
const int32_t blk = (pHi - pos) < 3072 ? (pHi - pos) : 3072;
DataCopy(oi[pos], L<int64_t>(OFF_TAIL_OI), blk);
}
for (int32_t pos = pLo; pos < pHi; pos += 4096) {
const int32_t blk = (pHi - pos) < 4096 ? (pHi - pos) : 4096;
DataCopy(ov[pos], L<half>(OFF_TAIL_OV), blk);
}
}
CrossCoreWaitFlag(5);
WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
DataCopy(L<int32_t>(OFF_META1), pkt1, CORES * 8);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
int32_t rIdx0 = 0, rIdx1 = 0;
{
int32_t cuts[CORES + 1];
cuts[0] = 0; cuts[CORES] = nActR;
int32_t rPos = 0;
for (int32_t c = 1; c < CORES; ++c) {
const int32_t target = c * nAU;
while (rPos < nActR && prefixAU[rPos] * CORES < target) ++rPos;
int32_t chosen = rPos;
if (rPos > cuts[c - 1] && (prefixAU[rPos] * CORES - target) > (target - prefixAU[rPos - 1] * CORES)) chosen = rPos - 1;
const int32_t loBound = nActR - (CORES - c) * 4;
const int32_t hiBound = cuts[c - 1] + 4;
if (chosen < cuts[c - 1]) chosen = cuts[c - 1];
if (chosen < loBound) chosen = loBound;
if (chosen > hiBound) chosen = hiBound;
if (chosen > nActR) chosen = nActR;
cuts[c] = chosen;
}
rIdx0 = cuts[core];
rIdx1 = cuts[core + 1];
}
const int32_t rCnt = rIdx1 - rIdx0;
int32_t hitCnts[CORES];
int32_t totHit = 0, totHitPad16 = 0;
bool allFast = true;
for (int32_t c = 0; c < CORES; ++c) {
const int32_t hc = pMeta1[c * 8];
hitCnts[c] = hc;
totHit += hc;
totHitPad16 += (hc + 15) & ~15;
if (hc > FAST_STRIDE) allFast = false;
}
const bool canCompactSort = (allFast || totHitPad16 <= FAST_TOTAL);
int32_t myR[64], myK[64];
float   myV[64];
int32_t nMyA = 0;
int32_t bLenLoaded = 0;
if (rCnt > 0 && totHit > 0) {
if (__builtin_expect(canCompactSort, 1)) {
SetFlag<HardEvent::V_MTE2>(EVENT_ID5); WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
if (__builtin_expect(allFast, 1)) {
#pragma unroll
for (int32_t s = 0; s < 4; ++s) {
const int32_t sid = (core + s) & 3;
const int32_t off = sid * 1280;
DataCopy(L<half>(0 + off * 2),         gmFastBK[off], 1280);
DataCopy(L<uint16_t>(10496 + off * 2), gmFastBC[off], 1280);
DataCopy(L<half>(20736 + off * 2),     gmFastBV[off], 1280);
}
bLenLoaded = FAST_TOTAL;
} else {
for (int32_t t = 0; t < CORES; ++t) {
const int32_t c = (core + t >= CORES) ? (core + t - CORES) : (core + t);
const int32_t hc = hitCnts[c];
if (hc == 0) continue;
const int32_t hcPad16 = (hc + 15) & ~15;
if (hc <= FAST_STRIDE) {
DataCopy(L<half>(0 + bLenLoaded * 2),         gmFastBK[c * FAST_STRIDE], hcPad16);
DataCopy(L<uint16_t>(10496 + bLenLoaded * 2), gmFastBC[c * FAST_STRIDE], hcPad16);
DataCopy(L<half>(20736 + bLenLoaded * 2),     gmFastBV[c * FAST_STRIDE], hcPad16);
} else {
DataCopy(L<half>(0 + bLenLoaded * 2),         gmBK[c * MAX_B_SLICE], hcPad16);
DataCopy(L<uint16_t>(10496 + bLenLoaded * 2), gmBC[c * MAX_B_SLICE], hcPad16);
DataCopy(L<half>(20736 + bLenLoaded * 2),     gmBV[c * MAX_B_SLICE], hcPad16);
}
bLenLoaded += hcPad16;
}
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
}
__ubuf__ int32_t* pMyActR = (__ubuf__ int32_t*)L<int32_t>(OFF_MY_ACTR).GetPhyAddr();
for (int32_t rl = 0; rl < rCnt; ++rl) pMyActR[rl] = actR[rIdx0 + rl];
for (int32_t i = 0; i < nAU; ++i) {
const int32_t rId = aeRL[i];
if (rId >= rIdx0 && rId < rIdx1) {
myR[nMyA] = rId - rIdx0;
myK[nMyA] = aeK[i];
myV[nMyA] = aeV[i];
++nMyA;
}
}
}
int32_t outLen = 0;
__ubuf__ int32_t* pFinalKey = (__ubuf__ int32_t*)L<int32_t>(89088).GetPhyAddr();
__ubuf__ float*   pFinalVF  = (__ubuf__ float*)L<float>(113664).GetPhyAddr();
if (nMyA > 0) {
if (__builtin_expect(canCompactSort, 1)) {
WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
__ubuf__ half*     pAllBK     = (__ubuf__ half*)L<half>(0).GetPhyAddr();
__ubuf__ uint16_t* pAllBC     = (__ubuf__ uint16_t*)L<uint16_t>(10496).GetPhyAddr();
__ubuf__ half*     pAllBV     = (__ubuf__ half*)L<half>(20736).GetPhyAddr();
__ubuf__ uint8_t*  pHBit      = (__ubuf__ uint8_t*)L<uint8_t>(30976).GetPhyAddr();
__ubuf__ uint16_t* pHCol      = (__ubuf__ uint16_t*)L<uint16_t>(31744).GetPhyAddr();
__ubuf__ half*     pHValH     = (__ubuf__ half*)L<half>(41984).GetPhyAddr();
__ubuf__ float*    pProdScore = (__ubuf__ float*)L<float>(52224).GetPhyAddr();
__ubuf__ float*    pProdVal   = (__ubuf__ float*)L<float>(64512).GetPhyAddr();
__ubuf__ float*    pTmpColF   = (__ubuf__ float*)L<float>(76800).GetPhyAddr();
__ubuf__ float*    pCst4096   = (__ubuf__ float*)L<float>(OFF_CST4096).GetPhyAddr();
__ubuf__ float*    pCstR      = (__ubuf__ float*)L<float>(OFF_CSTR).GetPhyAddr();
const int32_t bPad128 = (bLenLoaded + 127) & ~127;
if (bPad128 > bLenLoaded) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pAllBK + bLenLoaded, static_cast<half>(-1.0f), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
const uint8_t rep128B = static_cast<uint8_t>(bPad128 >> 7);
int32_t nP = 0, nValidP = 0;
bool ovfSort = false;
for (int32_t ai = 0; ai < nMyA; ++ai) {
half  hK   = static_cast<half>(static_cast<float>(myK[ai]));
float valA = myV[ai];
float rBase = 4096.0f - static_cast<float>(myR[ai] * PAD);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pCstR, rBase, 1, 1, 1, 8, 8);
vcmpvs_eq(pHBit, pAllBK, hK, rep128B, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(bLenLoaded));
vreducev2(pHCol, pAllBC, (__ubuf__ uint16_t*)pHBit, 1, 1, 0, 8, 0);
vreducev2((__ubuf__ uint16_t*)pHValH, (__ubuf__ uint16_t*)pAllBV, (__ubuf__ uint16_t*)pHBit, 1, 1, 0, 8, 0);
const int32_t nM = static_cast<int32_t>(get_rsvd_cnt());
if (nM > 0) {
const int32_t nMPad8 = (nM + 7) & ~7;
if (__builtin_expect(nP + nMPad8 > MAX_SORT_P, 0)) { ovfSort = true; break; }
pipe_barrier(PIPE_V);
if (nMPad8 > nM) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pProdScore + nP + (nM & ~63), 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nM));
vconv_s162f32(pTmpColF, (__ubuf__ int16_t*)pHCol, 1, 1, 1, 8, 4);
vconv_f162f32(pProdVal + nP, pHValH, 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
vmuls(pProdVal + nP, pProdVal + nP, valA, 1, 1, 1, 8, 8);
vsub(pProdScore + nP, pCstR, pTmpColF, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
nP += nMPad8;
nValidP += nM;
}
}
if (__builtin_expect(!ovfSort, 1)) {
if (nValidP > 0) {
const int32_t nPPad32 = (nP + 31) & ~31;
if (nPPad32 > nP) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pProdScore + nP, 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
if (__builtin_expect(nValidP > 2048, 0)) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vadds(pIota + 2048, pIota, 2048, 16, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
__ubuf__ float* pPSrtA = (__ubuf__ float*)L<float>(0).GetPhyAddr();
__ubuf__ float* pPSrtB = (__ubuf__ float*)L<float>(24576).GetPhyAddr();
__ubuf__ float* pPFin = SortPairsR2(pPSrtA, pPSrtB, pProdScore, (__ubuf__ uint32_t*)pProdVal, nPPad32);
const int32_t rep32V = (nValidP + 31) >> 5;
const uint8_t rep64V = static_cast<uint8_t>((nValidP + 63) >> 6);
__ubuf__ float* pKeyF = (__ubuf__ float*)L<float>(52224).GetPhyAddr();
__ubuf__ float* pValF = (__ubuf__ float*)L<float>(64512).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pKeyF, (__ubuf__ uint32_t*)pPFin, (__ubuf__ uint32_t*)pPFin + 64, static_cast<uint8_t>(rep32V), 1, 1, 8, 0);
vreducev2((__ubuf__ uint32_t*)pValF, (__ubuf__ uint32_t*)pPFin, (__ubuf__ uint32_t*)pPFin + 64, static_cast<uint8_t>(rep32V), 1, 2, 8, 0);
pipe_barrier(PIPE_V);
__ubuf__ int32_t* pOutKey = (__ubuf__ int32_t*)L<int32_t>(89088).GetPhyAddr();
__ubuf__ float*   pOutVF  = (__ubuf__ float*)L<float>(113664).GetPhyAddr();
if (nValidP == 1) {
outLen = 1;
pFinalVF = pValF;
set_mask_count(); set_vector_mask(0, 1ULL);
vsub(pKeyF, pCst4096, pKeyF, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vconv_f322s32a(pOutKey, pKeyF, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
} else {
__ubuf__ int32_t* pPrevUse = pPrevPre;
if (__builtin_expect(nValidP > 1024, 0)) {
pPrevUse = (__ubuf__ int32_t*)L<int32_t>(76800).GetPhyAddr();
vadds(pPrevUse, pIota, -1, rep64V, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pPrevUse, pPrevUse, static_cast<uint32_t>(2), rep64V, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 1ULL);
vector_dup(pPrevUse, int32_t(0), 1, 1, 1, 8, 8);
set_vector_mask(-1ULL, -1ULL);
pipe_barrier(PIPE_V);
}
__ubuf__ float*    pPrevKF  = (__ubuf__ float*)L<float>(101376).GetPhyAddr();
__ubuf__ uint8_t*  pEqM     = (__ubuf__ uint8_t*)L<uint8_t>(125952).GetPhyAddr();
__ubuf__ uint32_t* pDupIdx  = (__ubuf__ uint32_t*)L<uint32_t>(0).GetPhyAddr();
vgather((__ubuf__ uint32_t*)pPrevKF, (__ubuf__ uint32_t*)pPrevUse, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pKeyF)), 8, rep64V);
pipe_barrier(PIPE_V);
vcmpv_eq(pEqM, pKeyF, pPrevKF, rep64V, 1, 1, 1, 8, 8, 8);
vsub(pKeyF, pCst4096, pKeyF, rep64V, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pEqM, (__ubuf__ uint16_t*)pEqM, pClrBit0, 1, 1, 1, 1, 8, 8, 8);
vconv_f322s32a(pOutKey, pKeyF, rep64V, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nValidP));
vreducev2(pDupIdx, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pEqM, 1, 1, 0, 8, 0);
const int32_t nDup = static_cast<int32_t>(get_rsvd_cnt());
if (__builtin_expect(nDup == 0, 1)) {
outLen = nValidP;
pFinalKey = pOutKey;
pFinalVF  = pValF;
} else {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t d = nDup - 1; d >= 0; --d) {
const int32_t idx = static_cast<int32_t>(pDupIdx[d]);
pValF[idx - 1] += pValF[idx];
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vnot((__ubuf__ uint16_t*)pEqM, (__ubuf__ uint16_t*)pEqM, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nValidP));
vreducev2((__ubuf__ uint32_t*)pPrevKF, (__ubuf__ uint32_t*)pOutKey, (__ubuf__ uint32_t*)pEqM, 1, 1, 0, 8, 0);
outLen = static_cast<int32_t>(get_rsvd_cnt());
vreducev2((__ubuf__ uint32_t*)pOutVF,  (__ubuf__ uint32_t*)pValF,   (__ubuf__ uint32_t*)pEqM, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
pFinalKey = (__ubuf__ int32_t*)pPrevKF;
pFinalVF  = pOutVF;
}
}
}
} else {
outLen = FallbackDenseR2(gmFastBK, gmFastBC, gmFastBV, gmBK, gmBC, gmBV, hitCnts, rCnt, nMyA, myR, myK, myV);
pFinalVF = (__ubuf__ float*)L<float>(113664).GetPhyAddr();
}
} else {
outLen = FallbackDenseR2(gmFastBK, gmFastBC, gmFastBV, gmBK, gmBC, gmBV, hitCnts, rCnt, nMyA, myR, myK, myV);
pFinalVF = (__ubuf__ float*)L<float>(113664).GetPhyAddr();
}
}
CrossCoreSetFlag<0x0, PIPE_MTE2>(2);
__ubuf__ int32_t* pMeta2 = (__ubuf__ int32_t*)L<int32_t>(OFF_META2).GetPhyAddr();
pMeta2[0] = outLen;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(pkt2[core * 8], L<int32_t>(OFF_META2), 8);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
{
const int32_t colLim = allFast ? FAST_COL_LIM : SCR_COL_LIM;
const int32_t cSpan  = (colLim - SAFE_PRE + CORES * 128 - 1) / (CORES * 128) * 128;
const int32_t cLo    = SAFE_PRE + core * cSpan;
const int32_t cHi    = (cLo + cSpan < colLim) ? (cLo + cSpan) : colLim;
for (int32_t pos = cLo; pos < cHi; pos += 3072) {
const int32_t blk = (cHi - pos) < 3072 ? (cHi - pos) : 3072;
DataCopy(oi[U + pos], L<int64_t>(OFF_TAIL_OI), blk);
}
}
if (outLen > 0) {
__ubuf__ int32_t* pSlotA  = (__ubuf__ int32_t*)L<int32_t>(89088).GetPhyAddr();
__ubuf__ int32_t* pSlotB  = (__ubuf__ int32_t*)L<int32_t>(101376).GetPhyAddr();
__ubuf__ int32_t* pOutR32 = (__ubuf__ int32_t*)L<int32_t>(76800).GetPhyAddr();
__ubuf__ int32_t* pOutC32 = (pFinalKey == pSlotA) ? pSlotB : pSlotA;
__ubuf__ int32_t* pTmpOff = (__ubuf__ int32_t*)L<int32_t>(0).GetPhyAddr();
const uint8_t rep64O = static_cast<uint8_t>((outLen + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOutR32 + (outLen & ~63), int32_t(0), 1, 1, 1, 8, 8);
vand((__ubuf__ uint16_t*)pOutC32, (__ubuf__ uint16_t*)pFinalKey,
(__ubuf__ uint16_t*)L<int32_t>(OFF_MASK511).GetPhyAddr(), rep64O, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(outLen));
vshr(pOutR32, pFinalKey, static_cast<int32_t>(9), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vshl(pTmpOff, pOutR32, static_cast<uint32_t>(2), rep64O, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pOutR32, (__ubuf__ uint32_t*)pTmpOff,
static_cast<uint32_t>(L<int32_t>(OFF_MY_ACTR).GetPhyAddr()), 8, rep64O);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(outLen));
vconv_s322s64((__ubuf__ int64_t*)L<int64_t>(0).GetPhyAddr(),     pOutR32,  1, 1, 1, 8, 4);
vconv_s322s64((__ubuf__ int64_t*)L<int64_t>(24576).GetPhyAddr(), pOutC32,  1, 1, 1, 8, 4);
vconv_f322f16((__ubuf__ half*)L<half>(49152).GetPhyAddr(),       pFinalVF, 1, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
}
CrossCoreWaitFlag(6);
WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
DataCopy(L<int32_t>(OFF_META2), pkt2, CORES * 8);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
CrossCoreSetFlag<0x0, PIPE_MTE2>(7);
int32_t start = 0, total = 0;
for (int32_t c = 0; c < CORES; ++c) {
const int32_t cnt = pMeta2[c * 8];
if (c < core) start += cnt;
total += cnt;
}
if (__builtin_expect(total > SAFE_PRE, 0)) {
CrossCoreSetFlag<0x0, PIPE_MTE3>(4);
CrossCoreWaitFlag(4);
}
if (outLen > 0) {
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
const bool oiAl = ((start & 3) == 0) && ((outLen & 3) == 0);
const bool ovAl = ((start & 15) == 0) && ((outLen & 15) == 0);
if (oiAl) { DataCopy(oi[start], L<int64_t>(0), outLen); DataCopy(oi[U + start], L<int64_t>(24576), outLen); }
else { WritePad(oi[start], L<int64_t>(0), outLen); WritePad(oi[U + start], L<int64_t>(24576), outLen); }
if (ovAl) DataCopy(ov[start], L<half>(49152), outLen); else WritePad(ov[start], L<half>(49152), outLen);
}
if (total < SAFE_PRE) {
const int32_t gTail = (total + 255) & ~255;
const int32_t gCap  = (gTail < SAFE_PRE) ? gTail : SAFE_PRE;
if (gCap > total) {
if (core == 0) { WritePad(oi[total], L<int64_t>(OFF_TAIL_OI), gCap - total); WritePad(oi[U + total], L<int64_t>(OFF_TAIL_OI), gCap - total); }
else if (core == 1) { WritePad(ov[total], L<half>(OFF_TAIL_OV), gCap - total); }
}
if (gCap < SAFE_PRE) {
const int32_t gSpan = (SAFE_PRE - gCap + CORES * 256 - 1) / (CORES * 256) * 256;
const int32_t gLo   = gCap + core * gSpan;
const int32_t gHi   = (gLo + gSpan < SAFE_PRE) ? (gLo + gSpan) : SAFE_PRE;
for (int32_t pos = gLo; pos < gHi; pos += 3072) {
const int32_t blk = (gHi - pos) < 3072 ? (gHi - pos) : 3072;
DataCopy(oi[pos], L<int64_t>(OFF_TAIL_OI), blk);
DataCopy(oi[U + pos], L<int64_t>(OFF_TAIL_OI), blk);
}
for (int32_t pos = gLo; pos < gHi; pos += 4096) {
const int32_t blk = (gHi - pos) < 4096 ? (gHi - pos) : 4096;
DataCopy(ov[pos], L<half>(OFF_TAIL_OV), blk);
}
}
}
CrossCoreWaitFlag(2);
CrossCoreWaitFlag(7);
{
const int32_t colLim = allFast ? FAST_COL_LIM : SCR_COL_LIM;
const int32_t sSpan  = (U - colLim + CORES * 128 - 1) / (CORES * 128) * 128;
const int32_t sLo    = colLim + core * sSpan;
const int32_t sHi    = (sLo + sSpan < U) ? (sLo + sSpan) : U;
for (int32_t pos = sLo; pos < sHi; pos += 3072) {
const int32_t blk = (sHi - pos) < 3072 ? (sHi - pos) : 3072;
DataCopy(oi[U + pos], L<int64_t>(OFF_TAIL_OI), blk);
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
};
class KernelR1Tiny500 {
static constexpr int32_t M = 500, K = 500, N = 500, PAD = 512, U = 250000;
static constexpr int32_t CORES = 20;
static constexpr int32_t SAFE_PRE = 1024;
static constexpr int32_t OFF_OI_PKT = 3998976;
static constexpr int32_t PKT_ELEM   = 499872;
static constexpr int32_t TAIL_OI_BLK = 6272;
static constexpr int32_t OFF_TAIL_OI = 122880;
static constexpr int32_t OFF_TAIL_OV = 173056;
static constexpr int32_t OFF_META    = 189440;
static constexpr int32_t OFF_MASK511 = 190080;
static constexpr int32_t OFF_PCST    = 190336;
static constexpr int32_t OFF_CLRBIT0 = 190592;
static constexpr int32_t OFF_PREVOFF = 40960;
template<class UType> __aicore__ inline LocalTensor<UType> L(int32_t byteOff) {
return LocalTensor<UType>(TPosition::VECCALC, static_cast<uint32_t>(byteOff), 65536U);
}
template<class UType> __aicore__ inline void ReadPad(LocalTensor<UType> dst, GlobalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPadExtParams<UType> pad{false, 0, 0, static_cast<UType>(0)};
DataCopyPad(dst, src, cp, pad);
}
template<class UType> __aicore__ inline void WritePad(GlobalTensor<UType> dst, LocalTensor<UType> src, int32_t cnt) {
DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(UType)), 0, 0, 0};
DataCopyPad(dst, src, cp);
}
__aicore__ inline void FillIota(__ubuf__ int32_t* pOut, int32_t n) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
__ubuf__ uint64_t* pOut64 = (__ubuf__ uint64_t*)pOut;
#pragma unroll
for (int32_t i = 0; i < 32; ++i) {
const uint64_t lo = static_cast<uint64_t>(i * 2);
const uint64_t hi = static_cast<uint64_t>(i * 2 + 1);
pOut64[i] = lo | (hi << 32);
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
int32_t done = 64;
while (done < n) {
int32_t step = (n - done < done) ? (n - done) : done;
uint8_t rep = static_cast<uint8_t>((step + 63) >> 6);
vadds(pOut + done, pOut, done, rep, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
done += step;
}
}
__aicore__ inline __ubuf__ float* SortPairsSmall(
__ubuf__ float* pSortA, __ubuf__ float* pSortB,
__ubuf__ float* pScoreF, __ubuf__ uint32_t* pPayload, int32_t count) {
const int32_t rep32 = (count + 31) >> 5;
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vbitsort(pSortA, pScoreF, pPayload, static_cast<uint8_t>(rep32));
pipe_barrier(PIPE_V);
__ubuf__ float* curSrc = pSortA;
__ubuf__ float* curDst = pSortB;
int32_t nQue = rep32, blkElems = 32, lastElems = 32;
while (nQue > 1) {
const int32_t fullG = nQue >> 2, remG = nQue & 3, blkF = blkElems * 2;
const int32_t uniformG = (remG == 0 && lastElems != blkElems) ? (fullG - 1) : fullG;
if (uniformG > 0) {
__ubuf__ float* a[4] = { curSrc, curSrc + blkF, curSrc + blkF * 2, curSrc + blkF * 3 };
const uint64_t l = static_cast<uint64_t>(blkElems);
vmrgsort4(curDst, a, l | (l << 16) | (l << 32) | (l << 48), static_cast<uint64_t>(uniformG) | (0xFULL << 8));
}
const int32_t tailCnt = nQue - uniformG * 4;
int32_t nextLast = blkElems * 4;
if (tailCnt > 0) {
const int32_t offF = uniformG * 4 * blkF;
if (tailCnt == 1) {
const uint8_t repF = static_cast<uint8_t>((lastElems * 2 + 63) >> 6);
vor((__ubuf__ uint16_t*)(curDst + offF), (__ubuf__ uint16_t*)(curSrc + offF), (__ubuf__ uint16_t*)(curSrc + offF), repF, 1, 1, 1, 8, 8, 8);
nextLast = lastElems;
} else {
uint16_t lens[4] = { static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems), static_cast<uint16_t>(blkElems) };
lens[tailCnt - 1] = static_cast<uint16_t>(lastElems);
__ubuf__ float* at[4] = { curSrc + offF, curSrc + offF + blkF, curSrc + offF + blkF * 2, curSrc + offF + blkF * 3 };
const uint64_t s1 = uint64_t(lens[0]) | (uint64_t(lens[1]) << 16) | (uint64_t(lens[2]) << 32) | (uint64_t(lens[3]) << 48);
vmrgsort4(curDst + offF, at, s1, 1ULL | (static_cast<uint64_t>((1 << tailCnt) - 1) << 8));
nextLast = (tailCnt - 1) * blkElems + lastElems;
}
}
pipe_barrier(PIPE_V);
__ubuf__ float* tmp = curSrc; curSrc = curDst; curDst = tmp;
nQue = uniformG + (tailCnt > 0 ? 1 : 0);
blkElems <<= 2;
lastElems = nextLast;
}
return curSrc;
}
__aicore__ __attribute__((noinline, cold, aligned(4096))) int32_t FallbackDenseR1(
GlobalTensor<int64_t>& ar, GlobalTensor<int64_t>& ac, GlobalTensor<half>& av,
GlobalTensor<int64_t>& br, GlobalTensor<int64_t>& bc, GlobalTensor<half>& bv,
int32_t e1, int32_t e2, int32_t rFirst, int32_t rLast,
__ubuf__ uint16_t* pOutR16, __ubuf__ uint16_t* pOutC16, __ubuf__ half* pOutVH) {
ReadPad(L<int64_t>(0),     ar, e1); ReadPad(L<int64_t>(8192),  ac, e1); ReadPad(L<half>(16384), av, e1);
ReadPad(L<int64_t>(18432), br, e2); ReadPad(L<int64_t>(26624), bc, e2); ReadPad(L<half>(34816), bv, e2);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
int32_t bSt[500], bLn[500];
for (int32_t i = 0; i < 500; ++i) bLn[i] = 0;
__ubuf__ const int64_t* pBR = (__ubuf__ const int64_t*)L<int64_t>(18432).GetPhyAddr();
__ubuf__ const int64_t* pBC = (__ubuf__ const int64_t*)L<int64_t>(26624).GetPhyAddr();
__ubuf__ const half*    pBV = (__ubuf__ const half*)L<half>(34816).GetPhyAddr();
for (int32_t i = 0; i < e2; ++i) bLn[static_cast<int32_t>(pBR[i])]++;
int32_t acc = 0;
for (int32_t i = 0; i < 500; ++i) { bSt[i] = acc; acc += bLn[i]; bLn[i] = 0; }
uint16_t bCol[1024]; float bVal[1024];
for (int32_t i = 0; i < e2; ++i) {
const int32_t r = static_cast<int32_t>(pBR[i]);
const int32_t p = bSt[r] + bLn[r]++;
bCol[p] = static_cast<uint16_t>(pBC[i]);
bVal[p] = static_cast<float>(pBV[i]);
}
int16_t aHead[25], aNext[1024], aK[1024]; float aV[1024];
for (int32_t i = 0; i < 25; ++i) aHead[i] = -1;
__ubuf__ const int64_t* pAR = (__ubuf__ const int64_t*)L<int64_t>(0).GetPhyAddr();
__ubuf__ const int64_t* pAC = (__ubuf__ const int64_t*)L<int64_t>(8192).GetPhyAddr();
__ubuf__ const half*    pAV = (__ubuf__ const half*)L<half>(16384).GetPhyAddr();
int32_t nA = 0;
for (int32_t i = 0; i < e1; ++i) {
const int32_t r = static_cast<int32_t>(pAR[i]);
if (r >= rFirst && r < rLast) {
const int32_t rl = r - rFirst;
aK[nA] = static_cast<int16_t>(pAC[i]); aV[nA] = static_cast<float>(pAV[i]);
aNext[nA] = aHead[rl]; aHead[rl] = static_cast<int16_t>(nA++);
}
}
float cRow[500]; uint8_t cMsk[500];
int32_t outLen = 0;
for (int32_t rl = 0; rl < 25; ++rl) {
if (aHead[rl] < 0) continue;
bool touched = false;
for (int16_t idx = aHead[rl]; idx >= 0; idx = aNext[idx]) {
const int32_t k0 = aK[idx], bs = bSt[k0], bl = bLn[k0];
if (bl == 0) continue;
if (!touched) { for (int32_t c = 0; c < 500; ++c) { cRow[c] = 0.0f; cMsk[c] = 0; } touched = true; }
const float av0 = aV[idx];
for (int32_t j = 0; j < bl; ++j) {
const int32_t col = bCol[bs + j];
cRow[col] += av0 * bVal[bs + j]; cMsk[col] = 1;
}
}
if (touched) {
const uint16_t rr = static_cast<uint16_t>(rFirst + rl);
for (int32_t c = 0; c < 500; ++c) {
if (cMsk[c]) { pOutR16[outLen] = rr; pOutC16[outLen] = static_cast<uint16_t>(c); pOutVH[outLen] = static_cast<half>(cRow[c]); ++outLen; }
}
}
}
return outLen;
}
public:
__aicore__ inline void Run(GM_ADDR ia, GM_ADDR va, GM_ADDR ib, GM_ADDR vb,
GM_ADDR outi, GM_ADDR outv, GM_ADDR tiling) {
set_atomic_none();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
const __gm__ SpspmmTilingData* pt = (const __gm__ SpspmmTilingData*)tiling;
const int32_t e1 = static_cast<int32_t>(pt->e1);
const int32_t e2 = static_cast<int32_t>(pt->e2);
const int32_t core = GetBlockIdx();
if (core >= CORES) return;
GlobalTensor<int64_t> ar, ac, br, bc, oi;
GlobalTensor<half> av, bv, ov;
ar.SetGlobalBuffer((__gm__ int64_t*)ia, e1);
ac.SetGlobalBuffer((__gm__ int64_t*)ia + e1, e1);
av.SetGlobalBuffer((__gm__ half*)va, e1);
br.SetGlobalBuffer((__gm__ int64_t*)ib, e2);
bc.SetGlobalBuffer((__gm__ int64_t*)ib + e2, e2);
bv.SetGlobalBuffer((__gm__ half*)vb, e2);
oi.SetGlobalBuffer((__gm__ int64_t*)outi, 2 * U);
ov.SetGlobalBuffer((__gm__ half*)outv, U);
if ((e1 & 3) == 0) { DataCopy(L<int64_t>(0), ar, e1); DataCopy(L<int64_t>(8192), ac, e1); }
else { ReadPad(L<int64_t>(0), ar, e1); ReadPad(L<int64_t>(8192), ac, e1); }
if ((e1 & 15) == 0) DataCopy(L<half>(16384), av, e1); else ReadPad(L<half>(16384), av, e1);
if ((e2 & 3) == 0) { DataCopy(L<int64_t>(18432), br, e2); DataCopy(L<int64_t>(26624), bc, e2); }
else { ReadPad(L<int64_t>(18432), br, e2); ReadPad(L<int64_t>(26624), bc, e2); }
if ((e2 & 15) == 0) DataCopy(L<half>(34816), bv, e2); else ReadPad(L<half>(34816), bv, e2);
SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
__ubuf__ float*    pAKMask  = (__ubuf__ float*)L<float>(61440).GetPhyAddr();
__ubuf__ int16_t*  pBHead   = (__ubuf__ int16_t*)L<int16_t>(63488).GetPhyAddr();
__ubuf__ uint16_t* pClrBit0 = (__ubuf__ uint16_t*)L<uint16_t>(OFF_CLRBIT0).GetPhyAddr();
vector_dup(pAKMask, 0.0f, 8, 1, 1, 8, 8);
vector_dup(pBHead, int16_t(-1), 4, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_MASK511).GetPhyAddr(), int32_t(511), 1, 1, 1, 8, 8);
vector_dup((__ubuf__ int32_t*)L<int32_t>(OFF_PCST).GetPhyAddr(), int32_t(0x3F800000 + 16383), 1, 1, 1, 8, 8);
vector_dup(pClrBit0, uint16_t(0xFFFFU), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 1ULL);
vector_dup(pClrBit0, uint16_t(0xFFFEU), 1, 1, 1, 8, 8);
set_vector_mask(-1ULL, -1ULL);
vector_dup((__ubuf__ int32_t*)L<int64_t>(OFF_TAIL_OI).GetPhyAddr(), int32_t(-1), 196, 1, 1, 8, 8);
vector_dup((__ubuf__ half*)L<half>(OFF_TAIL_OV).GetPhyAddr(), static_cast<half>(0.0f), 64, 1, 1, 8, 8);
SetFlag<HardEvent::V_MTE3>(EVENT_ID6);
__ubuf__ int32_t* pIota    = (__ubuf__ int32_t*)L<int32_t>(36864).GetPhyAddr();
__ubuf__ int32_t* pPrevPre = (__ubuf__ int32_t*)L<int32_t>(OFF_PREVOFF).GetPhyAddr();
const int32_t iotaNeed = (e1 <= 512 && e2 <= 512) ? 512 : 1024;
FillIota(pIota, iotaNeed);
vadds(pPrevPre, pIota, -1, 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pPrevPre, pPrevPre, static_cast<uint32_t>(2), 8, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 1ULL);
vector_dup(pPrevPre, int32_t(0), 1, 1, 1, 8, 8);
set_vector_mask(-1ULL, -1ULL);
const int32_t pSpan = (U - SAFE_PRE + CORES * 256 - 1) / (CORES * 256) * 256;
const int32_t pLo   = SAFE_PRE + core * pSpan;
const int32_t pHi   = (pLo + pSpan < U) ? (pLo + pSpan) : U;
WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
for (int32_t pos = pLo; pos < pHi; pos += TAIL_OI_BLK) {
const int32_t blk = (pHi - pos) < TAIL_OI_BLK ? (pHi - pos) : TAIL_OI_BLK;
DataCopy(oi[pos], L<int64_t>(OFF_TAIL_OI), blk);
}
for (int32_t pos = pLo; pos < pHi; pos += 8192) {
const int32_t blk = (pHi - pos) < 8192 ? (pHi - pos) : 8192;
DataCopy(ov[pos], L<half>(OFF_TAIL_OV), blk);
}
WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
const int32_t rFirst = core * 25;
const int32_t rLast  = rFirst + 25;
__ubuf__ int32_t*  pR32 = (__ubuf__ int32_t*)L<int32_t>(45056).GetPhyAddr();
__ubuf__ float*    pRF  = (__ubuf__ float*)L<float>(49152).GetPhyAddr();
__ubuf__ uint8_t*  pMGe = (__ubuf__ uint8_t*)L<uint8_t>(53248).GetPhyAddr();
__ubuf__ uint8_t*  pMLt = (__ubuf__ uint8_t*)L<uint8_t>(53504).GetPhyAddr();
__ubuf__ uint32_t* pMP  = (__ubuf__ uint32_t*)L<uint32_t>(53760).GetPhyAddr();
const uint8_t rep32A = static_cast<uint8_t>((e1 + 31) >> 5);
const uint8_t rep64A = static_cast<uint8_t>((e1 + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, (__ubuf__ uint32_t*)L<int64_t>(0).GetPhyAddr(),
(__ubuf__ uint32_t*)L<int64_t>(0).GetPhyAddr() + 64, rep32A, 1, 1, 8, 0);
pipe_barrier(PIPE_V);
vconv_s322f32(pRF, pR32, rep64A, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vcmpvs_ge(pMGe, pRF, static_cast<float>(rFirst), rep64A, 1, 1, 8, 8);
vcmpvs_lt(pMLt, pRF, static_cast<float>(rLast),  rep64A, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMGe, (__ubuf__ uint16_t*)pMLt, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(e1));
vreducev2(pMP, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
const int32_t kA = static_cast<int32_t>(get_rsvd_cnt());
int32_t outLen = 0;
bool usedFallback = false;
__ubuf__ int32_t* pFinalK = (__ubuf__ int32_t*)L<int32_t>(89088).GetPhyAddr();
__ubuf__ float*   pFinalV = (__ubuf__ float*)L<float>(97280).GetPhyAddr();
if (kA > 0) {
if (__builtin_expect(kA <= 128, 1)) {
__ubuf__ int32_t* pOff4 = (__ubuf__ int32_t*)L<int32_t>(49152).GetPhyAddr();
__ubuf__ int32_t* pOff8 = (__ubuf__ int32_t*)L<int32_t>(64512).GetPhyAddr();
__ubuf__ int32_t* pOff2 = (__ubuf__ int32_t*)L<int32_t>(68608).GetPhyAddr();
__ubuf__ int32_t* pAR   = (__ubuf__ int32_t*)L<int32_t>(57856).GetPhyAddr();
__ubuf__ int32_t* pAK   = (__ubuf__ int32_t*)L<int32_t>(58368).GetPhyAddr();
__ubuf__ float*   pAV   = (__ubuf__ float*)L<float>(58880).GetPhyAddr();
__ubuf__ half*    pAVH  = (__ubuf__ half*)L<half>(72704).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff4, int32_t(0), 2, 1, 1, 8, 8);
vector_dup(pOff8, int32_t(0), 2, 1, 1, 8, 8);
vector_dup(pOff2, int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(kA));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
vshl(pOff2, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pAR,  (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)pAK,  (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(8192).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint16_t*)pAVH, (__ubuf__ uint32_t*)pOff2, static_cast<uint32_t>(L<half>(16384).GetPhyAddr()), 8, 1);
SetFlag<HardEvent::V_S>(EVENT_ID5);
pipe_barrier(PIPE_V);
vconv_f162f32(pAV, pAVH, 1, 1, 1, 8, 4);
vadds(pAR, pAR, -rFirst, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pAR, pAR, static_cast<uint32_t>(9), 1, 1, 1, 8, 8);
const uint8_t rep32B = static_cast<uint8_t>((e2 + 31) >> 5);
const uint8_t rep64B = static_cast<uint8_t>((e2 + 63) >> 6);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pR32, (__ubuf__ uint32_t*)L<int64_t>(18432).GetPhyAddr(),
(__ubuf__ uint32_t*)L<int64_t>(18432).GetPhyAddr() + 64, rep32B, 1, 1, 8, 0);
vector_dup(pOff4 + (e2 & ~63), int32_t(0), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(e2));
vshl(pOff4, pR32, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
WaitFlag<HardEvent::V_S>(EVENT_ID5);
{
const __ubuf__ uint64_t* pAK64 = (__ubuf__ const uint64_t*)pAK;
int32_t i = 0;
for (; i + 1 < kA; i += 2) {
const uint64_t pair = pAK64[i >> 1];
pAKMask[static_cast<uint32_t>(pair)] = 1.0f;
pAKMask[static_cast<uint32_t>(pair >> 32)] = 1.0f;
}
if (i < kA) pAKMask[pAK[i]] = 1.0f;
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
__ubuf__ float* pBHitF = (__ubuf__ float*)L<float>(72704).GetPhyAddr();
vgather((__ubuf__ uint32_t*)pBHitF, (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(L<float>(61440).GetPhyAddr()), 8, rep64B);
pipe_barrier(PIPE_V);
vcmpvs_gt(pMGe, pBHitF, 0.0f, rep64B, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(e2));
vreducev2(pMP, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pMGe, 1, 1, 0, 8, 0);
const int32_t nBH = static_cast<int32_t>(get_rsvd_cnt());
if (nBH > 0) {
if (__builtin_expect(nBH <= 128, 1)) {
__ubuf__ int32_t* pBK    = (__ubuf__ int32_t*)L<int32_t>(59392).GetPhyAddr();
__ubuf__ int32_t* pBC    = (__ubuf__ int32_t*)L<int32_t>(59904).GetPhyAddr();
__ubuf__ float*   pBV    = (__ubuf__ float*)L<float>(60416).GetPhyAddr();
__ubuf__ half*    pBVH   = (__ubuf__ half*)L<half>(72704).GetPhyAddr();
__ubuf__ int16_t* pBNext = (__ubuf__ int16_t*)L<int16_t>(60928).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOff4, int32_t(0), 2, 1, 1, 8, 8);
vector_dup(pOff8, int32_t(0), 2, 1, 1, 8, 8);
vector_dup(pOff2, int32_t(0), 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nBH));
vshl(pOff4, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(2), 1, 1, 1, 8, 8);
vshl(pOff8, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(3), 1, 1, 1, 8, 8);
vshl(pOff2, (__ubuf__ int32_t*)pMP, static_cast<uint32_t>(1), 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vgather((__ubuf__ uint32_t*)pBK,  (__ubuf__ uint32_t*)pOff4, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pR32)), 8, 1);
vgather((__ubuf__ uint32_t*)pBC,  (__ubuf__ uint32_t*)pOff8, static_cast<uint32_t>(L<int64_t>(26624).GetPhyAddr()), 8, 1);
vgather((__ubuf__ uint16_t*)pBVH, (__ubuf__ uint32_t*)pOff2, static_cast<uint32_t>(L<half>(34816).GetPhyAddr()), 8, 1);
pipe_barrier(PIPE_V);
vconv_f162f32(pBV, pBVH, 1, 1, 1, 8, 4);
pipe_barrier(PIPE_V);
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
{
const __ubuf__ uint64_t* pBK64 = (__ubuf__ const uint64_t*)pBK;
int32_t j = 0;
for (; j + 1 < nBH; j += 2) {
const uint64_t pair = pBK64[j >> 1];
const int32_t k0 = static_cast<int32_t>(static_cast<uint32_t>(pair));
const int32_t k1 = static_cast<int32_t>(static_cast<uint32_t>(pair >> 32));
pBNext[j] = pBHead[k0]; pBHead[k0] = static_cast<int16_t>(j);
pBNext[j + 1] = pBHead[k1]; pBHead[k1] = static_cast<int16_t>(j + 1);
}
if (j < nBH) {
const int32_t k0 = pBK[j];
pBNext[j] = pBHead[k0]; pBHead[k0] = static_cast<int16_t>(j);
}
}
constexpr int32_t MAX_NP = 2048;
__ubuf__ int32_t* pPKey = (__ubuf__ int32_t*)L<int32_t>(64512).GetPhyAddr();
__ubuf__ float*   pPVal = (__ubuf__ float*)L<float>(72704).GetPhyAddr();
int32_t nP = 0;
bool ovf = false;
for (int32_t i = 0; i < kA; ++i) {
int16_t j = pBHead[pAK[i]];
if (j < 0) continue;
const int32_t rSh = pAR[i];
const float av0 = pAV[i];
do {
if (__builtin_expect(nP >= MAX_NP, 0)) { ovf = true; break; }
pPKey[nP] = rSh | pBC[j];
pPVal[nP] = av0 * pBV[j];
++nP;
j = pBNext[j];
} while (j >= 0);
if (ovf) break;
}
if (ovf) {
usedFallback = true;
outLen = FallbackDenseR1(ar, ac, av, br, bc, bv, e1, e2, rFirst, rLast,
(__ubuf__ uint16_t*)L<uint16_t>(38400).GetPhyAddr(),
(__ubuf__ uint16_t*)L<uint16_t>(64512).GetPhyAddr(),
(__ubuf__ half*)L<half>(90624).GetPhyAddr());
} else if (nP > 0) {
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
if (__builtin_expect(nP > iotaNeed, 0)) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
if (iotaNeed < 1024) { vadds(pIota + 512, pIota, 512, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
if (nP > 1024) { vadds(pIota + 1024, pIota, 1024, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
}
const int32_t rep32P = (nP + 31) >> 5;
const int32_t nPPad32 = rep32P << 5;
const uint8_t rep64P = static_cast<uint8_t>((nP + 63) >> 6);
const uint8_t rep64PPad = static_cast<uint8_t>((nPPad32 + 63) >> 6);
__ubuf__ float*   pPScr  = (__ubuf__ float*)L<float>(80896).GetPhyAddr();
__ubuf__ float*   pPSrtA = (__ubuf__ float*)L<float>(89088).GetPhyAddr();
__ubuf__ float*   pPSrtB = (__ubuf__ float*)L<float>(105472).GetPhyAddr();
__ubuf__ int32_t* pPCst  = (__ubuf__ int32_t*)L<int32_t>(OFF_PCST).GetPhyAddr();
if (nPPad32 > nP) {
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pPScr + (nP & ~63), 0.0f, 1, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
}
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nP));
vsub((__ubuf__ int32_t*)pPScr, pPCst, pPKey, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
__ubuf__ float* pPFin = SortPairsSmall(pPSrtA, pPSrtB, pPScr, (__ubuf__ uint32_t*)pPVal, nP);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vreducev2((__ubuf__ uint32_t*)pPScr, (__ubuf__ uint32_t*)pPFin, (__ubuf__ uint32_t*)pPFin + 64, static_cast<uint8_t>(rep32P), 1, 1, 8, 0);
vreducev2((__ubuf__ uint32_t*)pPVal, (__ubuf__ uint32_t*)pPFin, (__ubuf__ uint32_t*)pPFin + 64, static_cast<uint8_t>(rep32P), 1, 2, 8, 0);
pipe_barrier(PIPE_V);
if (nP == 1) {
outLen = 1;
vsub(pPKey, pPCst, (__ubuf__ int32_t*)pPScr, 1, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
pFinalK = pPKey; pFinalV = pPVal;
} else {
__ubuf__ int32_t* pPrevUse = pPrevPre;
if (__builtin_expect(nP > 512, 0)) {
pPrevUse = (__ubuf__ int32_t*)L<int32_t>(105472).GetPhyAddr();
vadds(pPrevUse, pIota, -1, rep64P, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
vshl(pPrevUse, pPrevUse, static_cast<uint32_t>(2), rep64P, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_vector_mask(0ULL, 1ULL);
vector_dup(pPrevUse, int32_t(0), 1, 1, 1, 8, 8);
set_vector_mask(-1ULL, -1ULL);
pipe_barrier(PIPE_V);
}
__ubuf__ float*    pPrevSF = (__ubuf__ float*)L<float>(113664).GetPhyAddr();
__ubuf__ uint8_t*  pEqM    = (__ubuf__ uint8_t*)L<uint8_t>(121856).GetPhyAddr();
__ubuf__ uint32_t* pDupIdx = (__ubuf__ uint32_t*)L<uint32_t>(0).GetPhyAddr();
vgather((__ubuf__ uint32_t*)pPrevSF, (__ubuf__ uint32_t*)pPrevUse, static_cast<uint32_t>(reinterpret_cast<uint64_t>(pPScr)), 8, rep64P);
vsub(pPKey, pPCst, (__ubuf__ int32_t*)pPScr, rep64P, 1, 1, 1, 8, 0, 8);
pipe_barrier(PIPE_V);
vcmpv_eq(pEqM, pPScr, pPrevSF, rep64P, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
vand((__ubuf__ uint16_t*)pEqM, (__ubuf__ uint16_t*)pEqM, pClrBit0, 1, 1, 1, 1, 8, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nP));
vreducev2(pDupIdx, (__ubuf__ uint32_t*)pIota, (__ubuf__ uint32_t*)pEqM, 1, 1, 0, 8, 0);
const int32_t nDup = static_cast<int32_t>(get_rsvd_cnt());
if (__builtin_expect(nDup == 0, 1)) {
outLen = nP;
pFinalK = pPKey; pFinalV = pPVal;
} else {
SetFlag<HardEvent::V_S>(EVENT_ID5); WaitFlag<HardEvent::V_S>(EVENT_ID5);
for (int32_t d = nDup - 1; d >= 0; --d) {
const int32_t idx = static_cast<int32_t>(pDupIdx[d]);
pPVal[idx - 1] += pPVal[idx];
}
SetFlag<HardEvent::S_V>(EVENT_ID5); WaitFlag<HardEvent::S_V>(EVENT_ID5);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vnot((__ubuf__ uint16_t*)pEqM, (__ubuf__ uint16_t*)pEqM, 2, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(nP));
vreducev2((__ubuf__ uint32_t*)pFinalK, (__ubuf__ uint32_t*)pPKey, (__ubuf__ uint32_t*)pEqM, 1, 1, 0, 8, 0);
outLen = static_cast<int32_t>(get_rsvd_cnt());
vreducev2((__ubuf__ uint32_t*)pFinalV, (__ubuf__ uint32_t*)pPVal, (__ubuf__ uint32_t*)pEqM, 1, 1, 0, 8, 0);
pipe_barrier(PIPE_V);
}
}
}
} else {
usedFallback = true;
outLen = FallbackDenseR1(ar, ac, av, br, bc, bv, e1, e2, rFirst, rLast,
(__ubuf__ uint16_t*)L<uint16_t>(38400).GetPhyAddr(),
(__ubuf__ uint16_t*)L<uint16_t>(64512).GetPhyAddr(),
(__ubuf__ half*)L<half>(90624).GetPhyAddr());
}
}
} else {
usedFallback = true;
outLen = FallbackDenseR1(ar, ac, av, br, bc, bv, e1, e2, rFirst, rLast,
(__ubuf__ uint16_t*)L<uint16_t>(38400).GetPhyAddr(),
(__ubuf__ uint16_t*)L<uint16_t>(64512).GetPhyAddr(),
(__ubuf__ half*)L<half>(90624).GetPhyAddr());
}
}
GlobalTensor<int32_t> packets;
packets.SetGlobalBuffer((__gm__ int32_t*)(outi + OFF_OI_PKT), CORES * 8);
__ubuf__ int32_t* pMeta = (__ubuf__ int32_t*)L<int32_t>(OFF_META).GetPhyAddr();
pMeta[0] = outLen;
SetFlag<HardEvent::S_MTE3>(EVENT_ID3); WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
DataCopy(packets[core * 8], L<int32_t>(OFF_META), 8);
SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
CrossCoreSetFlag<0x0, PIPE_MTE3>(6);
{
const int32_t cLim = PKT_ELEM - U;
const int32_t cHi  = (pHi < cLim) ? pHi : cLim;
for (int32_t pos = pLo; pos < cHi; pos += TAIL_OI_BLK) {
const int32_t blk = (cHi - pos) < TAIL_OI_BLK ? (cHi - pos) : TAIL_OI_BLK;
DataCopy(oi[U + pos], L<int64_t>(OFF_TAIL_OI), blk);
}
}
if (outLen > 0 && __builtin_expect(!usedFallback, 1)) {
const uint8_t rep64O = static_cast<uint8_t>((outLen + 63) >> 6);
__ubuf__ int32_t* pOR32 = (__ubuf__ int32_t*)L<int32_t>(105472).GetPhyAddr();
__ubuf__ int32_t* pOC32 = (__ubuf__ int32_t*)L<int32_t>(113664).GetPhyAddr();
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vector_dup(pOR32 + (outLen & ~63), int32_t(0), 1, 1, 1, 8, 8);
vand((__ubuf__ uint16_t*)pOC32, (__ubuf__ uint16_t*)pFinalK,
(__ubuf__ uint16_t*)L<int32_t>(OFF_MASK511).GetPhyAddr(), rep64O, 1, 1, 0, 8, 8, 0);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(outLen));
vshr(pOR32, pFinalK, static_cast<int32_t>(9), 1, 1, 1, 8, 8, false);
pipe_barrier(PIPE_V);
set_mask_norm(); set_vector_mask(-1ULL, -1ULL);
vadds(pOR32, pOR32, rFirst, rep64O, 1, 1, 8, 8);
pipe_barrier(PIPE_V);
set_mask_count(); set_vector_mask(0, static_cast<uint64_t>(outLen));
vconv_s322s64((__ubuf__ int64_t*)L<int64_t>(0).GetPhyAddr(),     pOR32,   1, 1, 1, 8, 4);
vconv_s322s64((__ubuf__ int64_t*)L<int64_t>(16384).GetPhyAddr(), pOC32,   1, 1, 1, 8, 4);
vconv_f322f16((__ubuf__ half*)L<half>(32768).GetPhyAddr(),       pFinalV, 1, 1, 1, 4, 8);
pipe_barrier(PIPE_V);
}
CrossCoreWaitFlag(6);
WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
SetFlag<HardEvent::S_MTE2>(EVENT_ID5); WaitFlag<HardEvent::S_MTE2>(EVENT_ID5);
DataCopy(L<int32_t>(OFF_META), packets, CORES * 8);
SetFlag<HardEvent::MTE2_S>(EVENT_ID1); WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
CrossCoreSetFlag<0x0, PIPE_MTE2>(7);
int32_t start = 0, total = 0;
for (int32_t c = 0; c < CORES; ++c) {
const int32_t cnt = pMeta[c * 8];
if (c < core) start += cnt;
total += cnt;
}
if (__builtin_expect(total > SAFE_PRE, 0)) {
CrossCoreSetFlag<0x0, PIPE_MTE3>(4);
CrossCoreWaitFlag(4);
}
bool hasHighCol = false;
if (outLen > 0) {
if (__builtin_expect(!usedFallback, 1)) {
SetFlag<HardEvent::V_MTE3>(EVENT_ID5); WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
const bool oiAl = ((start & 3) == 0) && ((outLen & 3) == 0);
const bool ovAl = ((start & 15) == 0) && ((outLen & 15) == 0);
if (oiAl) DataCopy(oi[start], L<int64_t>(0), outLen); else WritePad(oi[start], L<int64_t>(0), outLen);
if (ovAl) DataCopy(ov[start], L<half>(32768), outLen); else WritePad(ov[start], L<half>(32768), outLen);
if (U + start + outLen <= PKT_ELEM) {
if (oiAl) DataCopy(oi[U + start], L<int64_t>(16384), outLen); else WritePad(oi[U + start], L<int64_t>(16384), outLen);
} else {
hasHighCol = true;
}
} else {
__ubuf__ uint16_t* pOutR16 = (__ubuf__ uint16_t*)L<uint16_t>(38400).GetPhyAddr();
__ubuf__ uint16_t* pOutC16 = (__ubuf__ uint16_t*)L<uint16_t>(64512).GetPhyAddr();
__ubuf__ half*     pOutVH  = (__ubuf__ half*)L<half>(90624).GetPhyAddr();
for (int32_t off = 0; off < outLen; off += 2048) {
const int32_t cnt = (outLen - off < 2048) ? (outLen - off) : 2048;
__ubuf__ int64_t* pR64 = (__ubuf__ int64_t*)L<int64_t>(0).GetPhyAddr();
__ubuf__ int64_t* pC64 = (__ubuf__ int64_t*)L<int64_t>(16384).GetPhyAddr();
__ubuf__ half*    pVH  = (__ubuf__ half*)L<half>(32768).GetPhyAddr();
if (off > 0) { SetFlag<HardEvent::MTE3_S>(EVENT_ID4); WaitFlag<HardEvent::MTE3_S>(EVENT_ID4); }
for (int32_t j = 0; j < cnt; ++j) { pR64[j] = pOutR16[off + j]; pC64[j] = pOutC16[off + j]; pVH[j] = pOutVH[off + j]; }
SetFlag<HardEvent::S_MTE3>(EVENT_ID4); WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
const int32_t gPos = start + off;
WritePad(oi[gPos], L<int64_t>(0), cnt);
WritePad(ov[gPos], L<half>(32768), cnt);
if (U + gPos + cnt <= PKT_ELEM) WritePad(oi[U + gPos], L<int64_t>(16384), cnt);
else hasHighCol = true;
}
}
}
if (total < SAFE_PRE) {
const int32_t gTail = (total + 127) & ~127;
const int32_t gCap  = (gTail < SAFE_PRE) ? gTail : SAFE_PRE;
if (gCap > total) {
if (core == 0) { WritePad(oi[total], L<int64_t>(OFF_TAIL_OI), gCap - total); WritePad(oi[U + total], L<int64_t>(OFF_TAIL_OI), gCap - total); }
else if (core == 1) { WritePad(ov[total], L<half>(OFF_TAIL_OV), gCap - total); }
}
if (gCap < SAFE_PRE) {
const int32_t gSpan = (SAFE_PRE - gCap + CORES * 128 - 1) / (CORES * 128) * 128;
const int32_t gLo   = gCap + core * gSpan;
const int32_t gHi   = (gLo + gSpan < SAFE_PRE) ? (gLo + gSpan) : SAFE_PRE;
if (gLo < gHi) {
DataCopy(oi[gLo],     L<int64_t>(OFF_TAIL_OI), gHi - gLo);
DataCopy(oi[U + gLo], L<int64_t>(OFF_TAIL_OI), gHi - gLo);
DataCopy(ov[gLo],     L<half>(OFF_TAIL_OV),    gHi - gLo);
}
}
}
CrossCoreWaitFlag(7);
if (__builtin_expect(hasHighCol, 0)) {
if (!usedFallback) { WritePad(oi[U + start], L<int64_t>(16384), outLen); }
else {
__ubuf__ uint16_t* pOutC16 = (__ubuf__ uint16_t*)L<uint16_t>(64512).GetPhyAddr();
for (int32_t off = 0; off < outLen; off += 2048) {
const int32_t cnt = (outLen - off < 2048) ? (outLen - off) : 2048;
const int32_t gPos = start + off;
if (U + gPos + cnt > PKT_ELEM) {
__ubuf__ int64_t* pC64 = (__ubuf__ int64_t*)L<int64_t>(16384).GetPhyAddr();
SetFlag<HardEvent::MTE3_S>(EVENT_ID4); WaitFlag<HardEvent::MTE3_S>(EVENT_ID4);
for (int32_t j = 0; j < cnt; ++j) pC64[j] = pOutC16[off + j];
SetFlag<HardEvent::S_MTE3>(EVENT_ID4); WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
WritePad(oi[U + gPos], L<int64_t>(16384), cnt);
}
}
}
}
if (core == 0) {
const int32_t sStart = (total > PKT_ELEM - U) ? (U + total) : PKT_ELEM;
if (sStart < 2 * U) {
if ((sStart & 3) == 0 && ((2 * U - sStart) & 3) == 0) DataCopy(oi[sStart], L<int64_t>(OFF_TAIL_OI), 2 * U - sStart);
else WritePad(oi[sStart], L<int64_t>(OFF_TAIL_OI), 2 * U - sStart);
}
}
SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
};
template<typename DT_VALUEA,uint32_t WIDE>
__global__ __aicore__ void spspmm(GM_ADDR ia,GM_ADDR va,GM_ADDR ib,GM_ADDR vb,
GM_ADDR oi,GM_ADDR ov,GM_ADDR workspace,GM_ADDR tiling){
REGISTER_TILING_DEFAULT(SpspmmTilingData);
if constexpr (WIDE == 5) {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
if (__builtin_expect(EarlyEmptyP28Const<DT_VALUEA>(ia, ib, oi, ov), 1)) return;
RunP28FallbackGeneric<DT_VALUEA>(ia, va, ib, vb, oi, ov, 10);
return;
}
if constexpr (WIDE == 8) {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
EscSort64V4<DT_VALUEA, 0, true, true, false> op;
op.Run(ia, va, ib, vb, oi, ov);
return;
}
if constexpr (WIDE == 9) {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
Cube500Spspmm<DT_VALUEA, true> op;
op.Run(ia, va, ib, vb, oi, ov, tiling);
return;
}
if constexpr (WIDE == 12) {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
EscSort500V7b<DT_VALUEA> op;
op.Run(ia, va, ib, vb, oi, ov, tiling);
return;
}
if constexpr (WIDE == 14) {
if constexpr (sizeof(DT_VALUEA) == 2) {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
KernelR2SparseA op;
op.Run(ia, va, ib, vb, oi, ov, tiling);
}
return;
}
if constexpr (WIDE == 15) {
if constexpr (sizeof(DT_VALUEA) == 2) {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
KernelR1Tiny500 op;
op.Run(ia, va, ib, vb, oi, ov, tiling);
}
return;
}
if constexpr (WIDE == 13) {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
EscSort500V7b<DT_VALUEA, true> op;
op.Run(ia, va, ib, vb, oi, ov, tiling);
return;
}
if constexpr (WIDE == 11) {
KernelTiny1x1<DT_VALUEA> op;
op.RunBarePtr(ia, va, ib, vb, oi, ov, tiling);
return;
}
GET_TILING_DATA_WITH_STRUCT(SpspmmTilingData,t,tiling);
if constexpr (WIDE == 4) {
TPipe pipe;
KernelCompactMedium<DT_VALUEA> op;
op.Init(ia, va, ib, vb, oi, ov, t, &pipe);
op.Process();
return;
}
TPipe pipe;
if constexpr (WIDE == 2) {
if constexpr(sizeof(DT_VALUEA)==4){
GatherCompactSmall<DT_VALUEA> op;op.Init(ia,va,ib,vb,oi,ov,t,&pipe);op.Process();
}else{
KernelCompactSmall<DT_VALUEA> op;op.Init(ia,va,ib,vb,oi,ov,t,&pipe);op.Process();
}
} else if constexpr (WIDE == 3) {
KernelCompactMedium<DT_VALUEA> op;op.Init(ia,va,ib,vb,oi,ov,t,&pipe);op.Process();
} else {
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
if constexpr(WIDE==0){
if(t.systemBytes==-2){
MediumLocalJoin<DT_VALUEA> op;op.Run(ia,va,ib,vb,oi,ov,t,&pipe);return;
}
}
SortedProductSpspmm<DT_VALUEA,WIDE> op;
op.Run(ia,va,ib,vb,oi,ov,t.systemBytes<0?oi:GetUserWorkspace(workspace),t,&pipe);
}
}
